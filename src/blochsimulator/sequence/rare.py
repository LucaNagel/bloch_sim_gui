"""Multi-slice 2D RARE / turbo spin-echo (TSE, FSE) sequence."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping, Sequence

import numpy as np

from .bssfp_phase import pulseq_phase_offset_rad
from .encoding import (
    EncodingFrame,
    logical_gradient_area,
    make_role_trapezoid,
    resolve_encoding_frame,
    set_pulseq_encoding_definitions,
    slice_package_positions,
)
from .pulseq_builders import (
    PRESS_REFOCUSING_PULSE_TYPES,
    _ceil_to_raster,
    _centered_adc_dwell,
    _feasible_role_trapezoid,
    _make_scanner_system,
    _make_slice_selective_rf_events,
    _normalized_choice,
    _normalized_slice_order,
    _positive_integer,
    _positive_values,
    _pypulseq,
    _raise_for_timing_errors,
    _readout_rise_time,
    _remap_gradient_event,
    _sequence_duration_s,
    _set_acquisition_interval_definitions,
    _set_rf_definitions,
    _set_slice_order_definitions,
    _slice_rephase_area,
    slice_acquisition_order,
)
from .rf_pulses import (
    make_pulseq_rf_events,
    normalize_rf_pulse_type,
    set_rf_definitions,
)
from .scanner import ScannerParameters


RARE_PHASE_ENCODING_ORDERS = ("linear", "centric")
RARE_REFOCUSING_PULSE_TYPES = PRESS_REFOCUSING_PULSE_TYPES
RARE_SLICE_ORDERS = ("sequential", "interleaved")
_ORDER_ALIASES = {
    "linear": "linear",
    "sequential": "linear",
    "centric": "centric",
    "center out": "centric",
    "centre out": "centric",
}


@dataclass(frozen=True)
class RareTimingPlan:
    """Shortest feasible RARE timing for the requested parameters.

    ``minimum_echo_spacing_s`` is the shortest spacing between successive
    echoes (and refocusing pulses). ``train_duration_s`` and
    ``minimum_repetition_time_s`` use the requested echo spacing when it is
    feasible and the minimum otherwise. ``effective_echo`` is 1-based.
    """

    sampling_bandwidth_hz: float
    dwell_s: float
    echo_train_length: int
    shots: int
    effective_echo: int
    minimum_echo_spacing_s: float
    echo_spacing_s: float
    effective_echo_time_s: float
    train_duration_s: float
    minimum_repetition_time_s: float


def normalized_rare_phase_encoding_order(order) -> str:
    """Return the canonical RARE phase-encoding order name."""
    return _normalized_choice(order, _ORDER_ALIASES, "phase_encoding_order")


def rare_echo_segments(
    echo_train_length: int, n_phase: int, order: str, effective_echo: int
) -> tuple[int, ...]:
    """Return the k-space segment acquired by every echo of the train.

    k-space is split into ``echo_train_length`` contiguous segments of
    ``n_phase / echo_train_length`` lines, ordered from -ky to +ky. Echo ``e``
    of every shot acquires one line of segment ``segments[e]``, so the T2
    weighting changes smoothly between segments.

    ``'linear'`` keeps the segments in ky order and rotates them so that the
    segment holding ky = 0 lands on ``effective_echo`` (1-based); the
    effective echo time is that echo's time. ``'centric'`` acquires the
    centre segment first and then alternates outwards, which needs
    ``effective_echo == 1``.
    """
    etl = _positive_integer(echo_train_length, "echo_train_length")
    n_phase = _positive_integer(n_phase, "n_phase")
    if n_phase % etl:
        raise ValueError(
            f"the phase matrix ({n_phase}) must be a multiple of the echo train "
            f"length ({etl})"
        )
    order = normalized_rare_phase_encoding_order(order)
    effective_echo = int(effective_echo)
    if not 1 <= effective_echo <= etl:
        raise ValueError(f"effective_echo must lie between 1 and {etl}")
    shots = n_phase // etl
    center_segment = (n_phase // 2) // shots
    if order == "centric":
        if effective_echo != 1:
            raise ValueError(
                "the centric order acquires the k-space centre with the first echo; "
                "effective_echo must be 1"
            )
        return tuple(
            sorted(
                range(etl), key=lambda segment: (abs(segment - center_segment), segment)
            )
        )
    shift = center_segment - (effective_echo - 1)
    return tuple((echo + shift) % etl for echo in range(etl))


def default_rare_effective_echo(
    echo_train_length: int, n_phase: int, order: str = "linear"
) -> int:
    """Return the echo (1-based) that acquires ky = 0 without any rotation."""
    if normalized_rare_phase_encoding_order(order) == "centric":
        return 1
    etl = _positive_integer(echo_train_length, "echo_train_length")
    shots = max(1, int(n_phase) // etl)
    return min(etl, (int(n_phase) // 2) // shots + 1)


def make_pulseq_rare(
    *,
    fov_m: Sequence[float] = (0.22, 0.22),
    matrix: Sequence[int] = (64, 64),
    sampling_bandwidth_hz: float = 50_000.0,
    echo_train_length: int = 8,
    echo_spacing_s: float | None = None,
    effective_echo: int | None = None,
    effective_echo_time_s: float | None = None,
    phase_encoding_order: str = "linear",
    repetition_time_s: float | None = 2.0,
    repetitions: int = 1,
    dummy_shots: int = 0,
    flip_angle_deg: float = 90.0,
    rf_pulse_type: str = "sinc",
    rf_duration_s: float = 2e-3,
    rf_time_bandwidth_product: float = 4.0,
    rf_apodization: float = 0.5,
    rf_slr_sharpness: int = 1,
    rf_custom_waveform_hz: Sequence[complex] | None = None,
    rf_custom_raster_s: float | None = None,
    rf_custom_flip_angle_deg: float | None = None,
    rf_custom_name: str | None = None,
    rf_frequency_offset_hz: float = 0.0,
    rf_spectral_spatial_pulse=None,
    refocusing_flip_angle_deg: float = 180.0,
    refocusing_pulse_type: str = "sinc",
    refocusing_duration_s: float = 2.5e-3,
    refocusing_time_bandwidth_product: float = 4.0,
    refocusing_apodization: float = 0.5,
    refocusing_thickness_factor: float = 1.0,
    crusher_cycles_per_slice: float = 3.0,
    crusher_duration_s: float = 0.8e-3,
    slice_thickness_m: float = 3e-3,
    slice_gap_m: float = 0.0,
    n_slices: int = 1,
    slice_offset_m: float = 0.0,
    read_offset_m: float = 0.0,
    phase_offset_m: float = 0.0,
    slice_order: str = "sequential",
    spoiler_cycles_per_slice: float = 4.0,
    spoiler_cycles_per_voxel: float = 0.0,
    spoiler_duration_s: float = 2e-3,
    encoding_duration_s: float = 0.8e-3,
    encoding_axes: Sequence[str] | EncodingFrame = ("+x", "+y", "+z"),
    scanner_parameters: ScannerParameters | Mapping[str, float] | None = None,
    nucleus: str = "H1",
    timing_only: bool = False,
):
    """Build a multi-slice 2D RARE (turbo / fast spin-echo) sequence.

    Each shot excites one slice with a slice-selective pulse (phase 0°) and
    refocuses it ``echo_train_length`` times with slice-selective refocusing
    pulses at the CPMG phase (90°; Hennig et al., MRM 3:823, 1986; Meiboom
    and Gill, 1958). Refocusing pulse ``n`` is centred at ``(n - 1/2) ESP``
    and echo ``n`` at ``n ESP`` after the excitation centre.

    Every echo interval is balanced on the read and phase axes: after a
    refocusing pulse the read prephaser and the phase-encoding blip move to
    the line, the readout crosses k-space and a rewinder returns to the
    centre before the next refocusing pulse. Crushers of
    ``crusher_cycles_per_slice`` cycles across the slice bracket every
    refocusing pulse on the slice axis and dephase its FID; the first one is
    merged with the slice rephaser of the excitation. Together this keeps the
    CPMG condition for any refocusing flip angle.

    The ``n_phase`` lines are acquired in ``n_phase / echo_train_length``
    shots per slice; see :func:`rare_echo_segments` for the line order.
    ``effective_echo`` (1-based) chooses the echo that acquires ky = 0 and
    therefore the effective TE; ``effective_echo_time_s`` picks the nearest
    echo instead. ``echo_train_length=1`` gives a conventional multi-slice
    spin echo with TE = ESP.

    ``repetition_time_s`` is the time between successive excitations of the
    same slice (``None`` for the shortest); the slice trains share it
    evenly. ``dummy_shots`` plays complete shots (all slices) without ADC
    before the first repetition to approach the steady state.
    Single isochromats only see the crushers when spins are spread through
    the slice, as with PRESS.
    """
    if rf_spectral_spatial_pulse is not None:
        raise ValueError("RARE does not support spectral-spatial excitation")
    pp = _pypulseq()
    encoding_frame = resolve_encoding_frame(encoding_axes)
    if len(tuple(fov_m)) != 2:
        raise ValueError("fov_m must contain two values")
    fov_read, fov_phase = _positive_values(fov_m, "FOV")
    if len(tuple(matrix)) != 2:
        raise ValueError("matrix must contain two values")
    n_read, n_phase = (_positive_integer(value, "matrix size") for value in matrix)
    etl = _positive_integer(echo_train_length, "echo_train_length")
    n_slices = _positive_integer(n_slices, "n_slices")
    repetitions = _positive_integer(repetitions, "repetitions")
    dummy_shots = int(dummy_shots)
    if dummy_shots < 0:
        raise ValueError("dummy_shots must be non-negative")
    for name, value in {
        "sampling_bandwidth_hz": sampling_bandwidth_hz,
        "flip_angle_deg": flip_angle_deg,
        "rf_duration_s": rf_duration_s,
        "rf_time_bandwidth_product": rf_time_bandwidth_product,
        "refocusing_flip_angle_deg": refocusing_flip_angle_deg,
        "refocusing_duration_s": refocusing_duration_s,
        "refocusing_time_bandwidth_product": refocusing_time_bandwidth_product,
        "refocusing_thickness_factor": refocusing_thickness_factor,
        "crusher_duration_s": crusher_duration_s,
        "slice_thickness_m": slice_thickness_m,
        "spoiler_duration_s": spoiler_duration_s,
        "encoding_duration_s": encoding_duration_s,
    }.items():
        if not np.isfinite(value) or value <= 0:
            raise ValueError(f"{name} must be positive and finite")
    for name, value in {
        "slice_gap_m": slice_gap_m,
        "crusher_cycles_per_slice": crusher_cycles_per_slice,
        "spoiler_cycles_per_slice": spoiler_cycles_per_slice,
        "spoiler_cycles_per_voxel": spoiler_cycles_per_voxel,
    }.items():
        if not np.isfinite(value) or value < 0:
            raise ValueError(f"{name} must be non-negative and finite")
    for name, value in {
        "slice_offset_m": slice_offset_m,
        "read_offset_m": read_offset_m,
        "phase_offset_m": phase_offset_m,
        "rf_frequency_offset_hz": rf_frequency_offset_hz,
    }.items():
        if not np.isfinite(value):
            raise ValueError(f"{name} must be finite")
    for name, value in {
        "echo_spacing_s": echo_spacing_s,
        "repetition_time_s": repetition_time_s,
        "effective_echo_time_s": effective_echo_time_s,
    }.items():
        if value is not None and (not np.isfinite(value) or value <= 0):
            raise ValueError(f"{name} must be positive and finite or None")
    if effective_echo is not None and effective_echo_time_s is not None:
        raise ValueError("give either effective_echo or effective_echo_time_s")
    phase_encoding_order = normalized_rare_phase_encoding_order(phase_encoding_order)
    slice_order = _normalized_slice_order(slice_order)
    if slice_order not in RARE_SLICE_ORDERS:
        raise ValueError("slice_order must be sequential or interleaved")
    if n_phase % etl:
        raise ValueError(
            f"the phase matrix ({n_phase}) must be a multiple of the echo train "
            f"length ({etl})"
        )
    shots = n_phase // etl
    refocusing_type = normalize_rf_pulse_type(refocusing_pulse_type)
    if refocusing_type not in RARE_REFOCUSING_PULSE_TYPES:
        raise ValueError(
            "refocusing_pulse_type must be one of "
            + ", ".join(RARE_REFOCUSING_PULSE_TYPES)
        )

    system = _make_scanner_system(
        pp,
        scanner_parameters,
        legacy_kwargs={
            "max_grad": 32,
            "grad_unit": "mT/m",
            "max_slew": 130,
            "slew_unit": "T/m/s",
            "grad_raster_time": 10e-6,
            "rf_ringdown_time": 30e-6,
            "rf_dead_time": 100e-6,
            "adc_dead_time": 20e-6,
        },
        nucleus=nucleus,
    )
    raster = system.block_duration_raster
    dwell = _centered_adc_dwell(1.0 / sampling_bandwidth_hz, n_read, system)

    # Excitation (partition axis).
    raw_excitation, actual_rf_duration_s, effective_rf_tbw, rf_pulse_type = (
        _make_slice_selective_rf_events(
            pp,
            system,
            flip_angle_schedule_deg=(flip_angle_deg,),
            slice_thickness_m=slice_thickness_m,
            rf_pulse_type=rf_pulse_type,
            rf_duration_s=rf_duration_s,
            rf_time_bandwidth_product=rf_time_bandwidth_product,
            rf_apodization=rf_apodization,
            rf_slr_sharpness=rf_slr_sharpness,
            rf_custom_waveform_hz=rf_custom_waveform_hz,
            rf_custom_raster_s=rf_custom_raster_s,
            rf_custom_flip_angle_deg=rf_custom_flip_angle_deg,
            rf_frequency_offset_hz=rf_frequency_offset_hz,
            nucleus=nucleus,
        )
    )
    if rf_pulse_type == "spectral_spatial":
        raise ValueError("RARE does not support spectral-spatial excitation")
    excitation, excitation_gradient_logical = raw_excitation[0]
    excitation_gradient = _remap_gradient_event(
        excitation_gradient_logical, encoding_frame, "partition"
    )
    excitation_center, _ = pp.calc_rf_center(excitation)
    excitation_slice_hz_per_m = float(excitation_gradient_logical.amplitude)

    # Refocusing (partition axis, optionally wider slab).
    raw_refocusing, refocusing_actual_duration_s, refocusing_tbw, _ = (
        make_pulseq_rf_events(
            pp,
            system,
            flip_angles_deg=(refocusing_flip_angle_deg,),
            pulse_type=refocusing_type,
            duration_s=refocusing_duration_s,
            time_bandwidth_product=refocusing_time_bandwidth_product,
            apodization=refocusing_apodization,
            slice_thickness_m=slice_thickness_m * refocusing_thickness_factor,
            frequency_offset_hz=rf_frequency_offset_hz,
            use="refocusing",
            nucleus=nucleus,
        )
    )
    refocusing, refocusing_gradient_logical = raw_refocusing[0]
    refocusing_gradient = _remap_gradient_event(
        refocusing_gradient_logical, encoding_frame, "partition"
    )
    refocusing_center, _ = pp.calc_rf_center(refocusing)
    refocusing_slice_hz_per_m = float(refocusing_gradient_logical.amplitude)

    # Readout, prephaser/rewinder and phase encoding.
    adc_duration = n_read * dwell
    flat_time = _ceil_to_raster(adc_duration, system.grad_raster_time)
    read_amplitude = (n_read / fov_read) / adc_duration
    gx_read = make_role_trapezoid(
        pp,
        encoding_frame,
        "read",
        amplitude=read_amplitude,
        flat_time=flat_time,
        rise_time=_readout_rise_time(system, read_amplitude),
        system=system,
    )
    adc = pp.make_adc(
        num_samples=n_read,
        dwell=dwell,
        delay=gx_read.rise_time + flat_time / 2.0 - adc_duration / 2.0,
        system=system,
    )
    adc.freq_offset = float(read_offset_m) * read_amplitude
    adc_center = float(adc.delay + adc_duration / 2.0)
    logical_read_area = logical_gradient_area(gx_read, encoding_frame, "read")
    gx_half = make_role_trapezoid(
        pp,
        encoding_frame,
        "read",
        area=-logical_read_area / 2.0,
        duration=encoding_duration_s,
        system=system,
    )
    phase_areas = (np.arange(n_phase) - n_phase // 2) / fov_phase
    max_phase_area = float(np.max(np.abs(phase_areas)))
    # Every phase blip shares the duration of the largest one.
    phase_duration = _ceil_to_raster(
        max(
            float(encoding_duration_s),
            float(
                pp.calc_duration(
                    make_role_trapezoid(
                        pp,
                        encoding_frame,
                        "phase",
                        area=max(max_phase_area, 1e-9),
                        system=system,
                    )
                )
            ),
        ),
        system.grad_raster_time,
    )

    def phase_blip(area: float):
        return make_role_trapezoid(
            pp,
            encoding_frame,
            "phase",
            area=float(area),
            duration=phase_duration,
            system=system,
        )

    crusher_area = float(crusher_cycles_per_slice) / float(slice_thickness_m)
    crusher = None
    if crusher_area > 0:
        crusher = _feasible_role_trapezoid(
            pp,
            encoding_frame,
            "partition",
            area=crusher_area,
            minimum_duration_s=crusher_duration_s,
            system=system,
        )
    slice_rephase_area = _slice_rephase_area(
        excitation,
        excitation_gradient,
        encoding_frame,
        rf_pulse_type=rf_pulse_type,
        gradient_raster_s=system.grad_raster_time,
    )
    # The first left crusher and the slice rephaser share one lobe.
    gz_prepare = _feasible_role_trapezoid(
        pp,
        encoding_frame,
        "partition",
        area=slice_rephase_area + crusher_area,
        minimum_duration_s=crusher_duration_s,
        system=system,
    )

    def block_duration(*events) -> float:
        return float(
            pp.calc_duration(*[event for event in events if event is not None])
        )

    encode_block = block_duration(gx_half, phase_blip(max_phase_area), crusher)
    spoiler_events_for = {}

    def spoiler_events(phase_area: float):
        key = float(phase_area)
        if key not in spoiler_events_for:
            spoiler_events_for[key] = (
                make_role_trapezoid(
                    pp,
                    encoding_frame,
                    "read",
                    area=(
                        logical_read_area / 2.0
                        + spoiler_cycles_per_voxel / (fov_read / n_read)
                    ),
                    duration=spoiler_duration_s,
                    system=system,
                ),
                make_role_trapezoid(
                    pp,
                    encoding_frame,
                    "phase",
                    area=-key + spoiler_cycles_per_voxel / (fov_phase / n_phase),
                    duration=spoiler_duration_s,
                    system=system,
                ),
                make_role_trapezoid(
                    pp,
                    encoding_frame,
                    "partition",
                    area=max(spoiler_cycles_per_slice / slice_thickness_m, 1e-9),
                    duration=spoiler_duration_s,
                    system=system,
                ),
            )
        return spoiler_events_for[key]

    spoiler_block = block_duration(*spoiler_events(max_phase_area))

    excitation_block = block_duration(excitation, excitation_gradient)
    excitation_offset = float(excitation.delay + excitation_center)
    prepare_block = block_duration(gz_prepare)
    refocusing_block = block_duration(refocusing, refocusing_gradient)
    refocusing_offset = float(refocusing.delay + refocusing_center)
    readout_block = block_duration(gx_read, adc)
    # Fixed parts of the three half echo spacings (centre to centre).
    to_first_refocusing = (
        excitation_block - excitation_offset + prepare_block + refocusing_offset
    )
    refocusing_to_echo = (
        refocusing_block - refocusing_offset + encode_block + adc_center
    )
    echo_to_refocusing = readout_block - adc_center + encode_block + refocusing_offset
    minimum_half_spacing = max(
        to_first_refocusing, refocusing_to_echo, echo_to_refocusing
    )
    minimum_echo_spacing = _ceil_to_raster(2.0 * minimum_half_spacing, 2.0 * raster)
    if echo_spacing_s is None:
        echo_spacing = minimum_echo_spacing
    else:
        echo_spacing = float(echo_spacing_s)
        if echo_spacing < 2.0 * minimum_half_spacing - 1e-12 and not timing_only:
            raise ValueError(
                "echo_spacing_s is too short; minimum is "
                f"{minimum_echo_spacing:.9g} s"
            )
        echo_spacing = max(
            _ceil_to_raster(echo_spacing, 2.0 * raster), minimum_echo_spacing
        )

    if effective_echo_time_s is not None:
        effective_echo = int(
            np.clip(round(float(effective_echo_time_s) / echo_spacing), 1, etl)
        )
    if effective_echo is None:
        effective_echo = default_rare_effective_echo(etl, n_phase, phase_encoding_order)
    effective_echo = int(effective_echo)
    segments = rare_echo_segments(etl, n_phase, phase_encoding_order, effective_echo)

    def delay_on_raster(value: float) -> float:
        return max(0.0, round(float(value) / raster) * raster)

    half_spacing = 0.5 * echo_spacing
    first_delay = delay_on_raster(half_spacing - to_first_refocusing)
    echo_delay = delay_on_raster(half_spacing - refocusing_to_echo)
    refocusing_delay = delay_on_raster(half_spacing - echo_to_refocusing)
    echo_interval = refocusing_block + encode_block + echo_delay + readout_block
    between_echoes = refocusing_delay + encode_block
    train_duration = (
        excitation_block
        + first_delay
        + prepare_block
        + etl * echo_interval
        + (etl - 1) * between_echoes
        + spoiler_block
    )
    # Actual echo times relative to the excitation centre.
    first_refocusing_center = (
        excitation_block
        - excitation_offset
        + first_delay
        + prepare_block
        + refocusing_offset
    )
    refocusing_spacing = echo_interval + between_echoes
    echo_times = [
        first_refocusing_center
        + echo * refocusing_spacing
        + refocusing_block
        - refocusing_offset
        + encode_block
        + echo_delay
        + adc_center
        for echo in range(etl)
    ]
    minimum_repetition_time = n_slices * _ceil_to_raster(train_duration, raster)
    if timing_only:
        return RareTimingPlan(
            sampling_bandwidth_hz=1.0 / dwell,
            dwell_s=float(dwell),
            echo_train_length=etl,
            shots=shots,
            effective_echo=effective_echo,
            minimum_echo_spacing_s=float(minimum_echo_spacing),
            echo_spacing_s=float(echo_spacing),
            effective_echo_time_s=float(echo_times[effective_echo - 1]),
            train_duration_s=float(train_duration),
            minimum_repetition_time_s=float(minimum_repetition_time),
        )
    if repetition_time_s is None:
        slot = _ceil_to_raster(train_duration, raster)
    else:
        if repetition_time_s < train_duration * n_slices - 1e-12:
            raise ValueError(
                "repetition_time_s is too short; minimum is "
                f"{minimum_repetition_time:.9g} s"
            )
        slot = float(repetition_time_s) / n_slices
    slot_delay = _ceil_to_raster(max(0.0, slot - train_duration), raster)
    actual_tr = n_slices * (train_duration + slot_delay)

    slice_positions = slice_package_positions(
        n_slices, slice_thickness_m, slice_gap_m, slice_offset_m
    )
    order = slice_acquisition_order(n_slices, slice_order)
    sequence = pp.Sequence(system)
    spoiler_end_times = []
    acquisition_start_times = []
    acquisition_intervals = []
    line_order = []

    def add_train(slice_index: int, shot: int, repetition: int | None) -> None:
        position = float(slice_positions[slice_index])
        excitation_hz = rf_frequency_offset_hz + excitation_slice_hz_per_m * position
        refocusing_hz = rf_frequency_offset_hz + refocusing_slice_hz_per_m * position
        excitation.freq_offset = excitation_hz
        excitation.phase_offset = pulseq_phase_offset_rad(
            0.0, frequency_offset_hz=excitation_hz, event_center_s=excitation_center
        )
        refocusing.freq_offset = refocusing_hz
        refocusing.phase_offset = pulseq_phase_offset_rad(
            90.0, frequency_offset_hz=refocusing_hz, event_center_s=refocusing_center
        )
        sequence.add_block(excitation, excitation_gradient)
        if first_delay:
            sequence.add_block(pp.make_delay(first_delay))
        sequence.add_block(gz_prepare)
        phase_area = 0.0
        for echo in range(etl):
            if echo:
                if refocusing_delay:
                    sequence.add_block(pp.make_delay(refocusing_delay))
                sequence.add_block(
                    *[
                        event
                        for event in (gx_half, phase_blip(-phase_area), crusher)
                        if event is not None
                    ]
                )
            line = segments[echo] * shots + shot
            phase_area = float(phase_areas[line])
            sequence.add_block(refocusing, refocusing_gradient)
            sequence.add_block(
                *[
                    event
                    for event in (gx_half, phase_blip(phase_area), crusher)
                    if event is not None
                ]
            )
            if echo_delay:
                sequence.add_block(pp.make_delay(echo_delay))
            if repetition is None:
                sequence.add_block(gx_read)
            else:
                adc.phase_offset = pulseq_phase_offset_rad(
                    360.0 * phase_area * phase_offset_m,
                    frequency_offset_hz=adc.freq_offset,
                    event_center_s=adc_center,
                )
                sequence.add_block(
                    gx_read,
                    adc,
                    pp.make_label("LIN", "SET", int(line)),
                    pp.make_label("SLC", "SET", int(slice_index)),
                    pp.make_label("REP", "SET", int(repetition)),
                )
                if repetition == 0 and slice_index == order[0]:
                    line_order.append(int(line))
        sequence.add_block(*spoiler_events(phase_area))
        spoiler_end_times.append(_sequence_duration_s(sequence))
        if slot_delay:
            sequence.add_block(pp.make_delay(slot_delay))

    for _ in range(dummy_shots):
        for slice_index in order:
            add_train(slice_index, 0, None)
    for repetition in range(repetitions):
        start = _sequence_duration_s(sequence)
        acquisition_start_times.append(start)
        for shot in range(shots):
            for slice_index in order:
                add_train(slice_index, shot, repetition)
        acquisition_intervals.append(_sequence_duration_s(sequence) - start)

    _raise_for_timing_errors(sequence, "RARE")
    slice_extent = n_slices * slice_thickness_m + (n_slices - 1) * slice_gap_m
    effective_te = float(echo_times[effective_echo - 1])
    sequence.set_definition("Name", "rare_2d")
    sequence.set_definition("SequenceFamily", "rare")
    sequence.set_definition("FOV", [fov_read, fov_phase, slice_extent])
    sequence.set_definition("MatrixSize", [n_read, n_phase])
    set_pulseq_encoding_definitions(
        sequence,
        encoding_frame,
        fov_m=(fov_read, fov_phase, slice_extent),
        matrix=(n_read, n_phase, n_slices),
    )
    sequence.set_definition("SamplingBandwidth", 1.0 / dwell)
    sequence.set_definition("RequestedSamplingBandwidth", sampling_bandwidth_hz)
    sequence.set_definition("FlipAngleDeg", float(flip_angle_deg))
    sequence.set_definition("RefocusingFlipAngleDeg", float(refocusing_flip_angle_deg))
    sequence.set_definition("RefocusingPhaseDeg", 90.0)
    sequence.set_definition(
        "RefocusingThicknessFactor", float(refocusing_thickness_factor)
    )
    sequence.set_definition("EchoTrainLength", etl)
    sequence.set_definition("Shots", shots)
    sequence.set_definition("EchoSpacing", float(refocusing_spacing))
    sequence.set_definition("MinimumEchoSpacing", float(minimum_echo_spacing))
    sequence.set_definition("EchoTimes", [float(value) for value in echo_times])
    sequence.set_definition("EffectiveEcho", effective_echo)
    sequence.set_definition("TE", effective_te)
    sequence.set_definition("EffectiveEchoTime", effective_te)
    sequence.set_definition("PhaseEncodingOrder", phase_encoding_order)
    sequence.set_definition("EchoSegments", [int(value) for value in segments])
    sequence.set_definition("LineAcquisitionOrder", line_order)
    sequence.set_definition("TR", float(actual_tr))
    sequence.set_definition("MinimumRepetitionTime", float(minimum_repetition_time))
    sequence.set_definition("EchoTrainDuration", float(train_duration))
    sequence.set_definition("DummyShots", dummy_shots)
    sequence.set_definition("Repetitions", repetitions)
    sequence.set_definition("VolumeInterval", max(acquisition_intervals))
    _set_acquisition_interval_definitions(
        sequence,
        requested_interval_s=None,
        actual_intervals_s=acquisition_intervals,
        minimum_intervals_s=acquisition_intervals,
        start_times_s=acquisition_start_times,
    )
    sequence.set_definition("SliceThickness", slice_thickness_m)
    sequence.set_definition("SliceGap", slice_gap_m)
    sequence.set_definition("SliceOffset", float(slice_offset_m))
    sequence.set_definition("ReadOffset", float(read_offset_m))
    sequence.set_definition("PhaseOffset", float(phase_offset_m))
    sequence.set_definition(
        "SlicePositions", [float(value) for value in slice_positions]
    )
    _set_slice_order_definitions(sequence, slice_order, [order] * repetitions)
    sequence.set_definition("CrusherCyclesPerSlice", float(crusher_cycles_per_slice))
    sequence.set_definition("RFSpoiling", False)
    sequence.set_definition("SpoilerCyclesPerSlice", spoiler_cycles_per_slice)
    sequence.set_definition("SpoilerCyclesPerVoxel", spoiler_cycles_per_voxel)
    sequence.set_definition("SpoilerDuration", spoiler_duration_s)
    sequence.set_definition(
        "SpoilerAxes", "".join(code[-1] for code in encoding_frame.axis_codes)
    )
    sequence.set_definition("SpoilerEndTimes", spoiler_end_times)
    sequence.set_definition("IdealSpoilerEndTimes", spoiler_end_times)
    _set_rf_definitions(
        sequence,
        pulse_type=rf_pulse_type,
        requested_duration_s=rf_duration_s,
        actual_duration_s=actual_rf_duration_s,
        time_bandwidth_product=effective_rf_tbw,
        apodization=rf_apodization,
        slr_sharpness=rf_slr_sharpness,
        custom_name=rf_custom_name,
        custom_flip_angle_deg=rf_custom_flip_angle_deg,
        frequency_offset_hz=rf_frequency_offset_hz,
    )
    set_rf_definitions(
        sequence,
        pulse_type=refocusing_type,
        requested_duration_s=refocusing_duration_s,
        actual_duration_s=refocusing_actual_duration_s,
        time_bandwidth_product=refocusing_tbw,
        apodization=refocusing_apodization,
        slr_sharpness=1,
        custom_name=None,
        custom_flip_angle_deg=None,
        frequency_offset_hz=rf_frequency_offset_hz,
        prefix="Refocusing",
    )
    sequence.set_definition("Nucleus", str(nucleus))
    return sequence
