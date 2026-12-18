"""Shared single-shot Cartesian EPI readout for prepared EPI sequences.

The diffusion-weighted and arterial-spin-labelling builders prepend their own
magnetization preparation to the same bipolar EPI train as
:func:`.pulseq_builders.make_pulseq_epi`: read/phase prephasers, ``n_y``
alternating read lobes with phase blips between them, and rewinders. The
receiver frequency and phase follow the EPI builder, so the shared Cartesian
acquisition inference and the reconstruction treat the result identically.
"""

from __future__ import annotations

from dataclasses import dataclass

from .bssfp_phase import pulseq_phase_offset_rad
from .encoding import EncodingFrame, logical_gradient_area, make_role_trapezoid
from .pulseq_builders import (
    _ceil_to_raster,
    _centered_adc_dwell,
    _readout_rise_time,
    _shortest_common_lobe_duration,
)


@dataclass
class EpiReadout:
    """Events and timing of one single-shot bipolar EPI train."""

    gx: object
    gx_reverse: object
    adc: object
    gx_pre: object
    gy_pre: object
    gx_post: object
    gy_post: object
    gy_blip: object
    n_x: int
    n_y: int
    dwell_s: float
    delta_ky: float
    read_frequency_hz: float
    phase_offset_m: float
    pre_time_s: float
    readout_block_s: float
    blip_s: float
    adc_center_s: float

    @property
    def center_line(self) -> int:
        return self.n_y // 2

    @property
    def echo_from_start_s(self) -> float:
        """Time from the prephaser block start to the k-space centre sample."""
        return (
            self.pre_time_s
            + self.center_line * (self.readout_block_s + self.blip_s)
            + self.adc_center_s
        )

    @property
    def train_duration_s(self) -> float:
        return self.n_y * self.readout_block_s + (self.n_y - 1) * self.blip_s

    @property
    def duration_s(self) -> float:
        """Prephaser, train and rewinder blocks together."""
        return 2.0 * self.pre_time_s + self.train_duration_s

    def add(
        self, pp, sequence, *, phase_deg: float = 0.0, pre_events=(), acquire=True
    ) -> None:
        """Append prephaser, EPI train and rewinders to ``sequence``.

        ``phase_deg`` is the excitation phase the receiver follows;
        ``pre_events`` are played together with the prephasers (for example
        a slice rephaser of the same duration). ``acquire=False`` plays the
        same gradients without ADC (dummy scans).
        """
        sequence.add_block(self.gx_pre, self.gy_pre, *pre_events)
        adc = self.adc
        for line in range(self.n_y):
            reverse = line % 2 == 1
            readout = self.gx_reverse if reverse else self.gx
            adc.freq_offset = (
                -self.read_frequency_hz if reverse else self.read_frequency_hz
            )
            adc.phase_offset = pulseq_phase_offset_rad(
                phase_deg
                + 360.0 * (-self.n_y / 2 + line) * self.delta_ky * self.phase_offset_m,
                frequency_offset_hz=adc.freq_offset,
                event_center_s=self.adc_center_s,
            )
            if acquire:
                sequence.add_block(readout, adc)
            else:
                sequence.add_block(readout, pp.make_delay(self.readout_block_s))
            if line < self.n_y - 1:
                sequence.add_block(self.gy_blip)
        sequence.add_block(self.gx_post, self.gy_post)


def make_epi_readout(
    pp,
    system,
    frame: EncodingFrame,
    *,
    fov_m: tuple[float, float],
    matrix: tuple[int, int],
    sampling_bandwidth_hz: float,
    read_offset_m: float = 0.0,
    phase_offset_m: float = 0.0,
    extra_lobe_areas=(),
    minimum_lobe_s: float = 0.8e-3,
) -> EpiReadout:
    """Design a bipolar single-shot EPI train on ``frame``.

    ``extra_lobe_areas`` lengthens the common prephaser duration so other
    lobes played with the prephasers (a slice rephaser) fit as well.
    """
    fov_x, fov_y = (float(value) for value in fov_m)
    n_x, n_y = (int(value) for value in matrix)
    if n_x < 2 or n_y < 2:
        raise ValueError("EPI matrix must be at least 2 x 2")
    if fov_x <= 0 or fov_y <= 0:
        raise ValueError("fov_m must be positive")
    if not sampling_bandwidth_hz > 0:
        raise ValueError("sampling_bandwidth_hz must be positive")
    dwell = _centered_adc_dwell(1.0 / float(sampling_bandwidth_hz), n_x, system)
    delta_kx, delta_ky = 1.0 / fov_x, 1.0 / fov_y
    adc_duration = n_x * dwell
    flat_time = _ceil_to_raster(adc_duration, system.grad_raster_time)
    amplitude = (n_x * delta_kx) / adc_duration
    rise = _readout_rise_time(system, amplitude)
    gx = make_role_trapezoid(
        pp,
        frame,
        "read",
        amplitude=amplitude,
        flat_time=flat_time,
        rise_time=rise,
        system=system,
    )
    gx_reverse = make_role_trapezoid(
        pp,
        frame,
        "read",
        amplitude=-amplitude,
        flat_time=flat_time,
        rise_time=rise,
        system=system,
    )
    adc = pp.make_adc(
        num_samples=n_x,
        dwell=dwell,
        delay=gx.rise_time + flat_time / 2 - adc_duration / 2,
        system=system,
    )
    read_area = logical_gradient_area(gx, frame, "read")
    relative_x_end = -read_area / 2 + (read_area if n_y % 2 else 0.0)
    relative_y_end = (-n_y / 2 + max(n_y - 1, 0)) * delta_ky
    pre_time = _shortest_common_lobe_duration(
        pp,
        system,
        [
            read_area / 2,
            n_y / 2 * delta_ky,
            relative_x_end,
            relative_y_end,
            *extra_lobe_areas,
        ],
        minimum_s=minimum_lobe_s,
    )

    def lobe(role, area):
        return make_role_trapezoid(
            pp, frame, role, area=area, duration=pre_time, system=system
        )

    gy_blip = make_role_trapezoid(pp, frame, "phase", area=delta_ky, system=system)
    return EpiReadout(
        gx=gx,
        gx_reverse=gx_reverse,
        adc=adc,
        gx_pre=lobe("read", -read_area / 2),
        gy_pre=lobe("phase", -n_y / 2 * delta_ky),
        gx_post=lobe("read", -relative_x_end),
        gy_post=lobe("phase", -relative_y_end),
        gy_blip=gy_blip,
        n_x=n_x,
        n_y=n_y,
        dwell_s=float(dwell),
        delta_ky=delta_ky,
        read_frequency_hz=float(read_offset_m) * amplitude,
        phase_offset_m=float(phase_offset_m),
        pre_time_s=float(pre_time),
        readout_block_s=float(pp.calc_duration(gx, adc)),
        blip_s=float(pp.calc_duration(gy_blip)),
        adc_center_s=float(adc.delay + adc_duration / 2.0),
    )
