"""Diffusion-weighted spin-echo EPI (DWI / DTI) and ADC / tensor fitting.

The sequence is the Stejskal-Tanner pulsed-gradient spin echo with a
single-shot EPI readout::

    90° ─ slice rephaser ─ [δ lobe] ─ crusher ─ 180° ─ crusher ─ [δ lobe] ─ EPI

Both diffusion lobes have the same polarity; the refocusing pulse inverts the
phase of the first, so stationary spins rephase and moving spins keep the
phase ``2π q·Δr`` of their displacement. The signal of freely diffusing spins
is ``S = S0 exp(-b:D)`` with the trapezoid b-value

    b = (2π g)² [δ² (Δ - δ/3) + ε³/30 - δ ε²/6]

(``g`` in Hz/m, ``δ`` ramp-up start to ramp-down start, ``Δ`` lobe start
separation, ``ε`` the ramp time). The b-value only counts the diffusion
lobes; cross terms with the slice, crusher and EPI gradients are left out.

Diffusion directions are given in scanner (= phantom) x/y/z coordinates so a
diffusion tensor fitted from the images is expressed in phantom axes.
Simulating the intravoxel ``exp(-bD)`` attenuation needs Brownian motion
(:class:`..motion.DiffusionMotion`) and many spins per voxel.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping, Sequence

import numpy as np

from .encoding import (
    EncodingFrame,
    resolve_encoding_frame,
    set_pulseq_encoding_definitions,
    slice_package_positions,
)
from .epi_readout import make_epi_readout
from .pulseq_builders import (
    PRESS_REFOCUSING_PULSE_TYPES,
    _ceil_to_raster,
    _feasible_role_trapezoid,
    _make_scanner_system,
    _make_slice_selective_rf_events,
    _pypulseq,
    _raise_for_timing_errors,
    _remap_gradient_event,
    _sequence_duration_s,
    _set_acquisition_interval_definitions,
    _set_rf_definitions,
    _set_slice_order_definitions,
    _slice_rephase_area,
)
from .bssfp_phase import pulseq_phase_offset_rad
from .rf_pulses import make_pulseq_rf_events, normalize_rf_pulse_type
from .scanner import ScannerParameters

S_PER_MM2 = 1e6  # s/m² per s/mm²

SIX_DIRECTIONS = np.asarray(
    [
        [1.0, 1.0, 0.0],
        [1.0, -1.0, 0.0],
        [1.0, 0.0, 1.0],
        [1.0, 0.0, -1.0],
        [0.0, 1.0, 1.0],
        [0.0, 1.0, -1.0],
    ]
) / np.sqrt(2.0)

DIFFUSION_DIRECTION_SETS = {
    "x": np.asarray([[1.0, 0.0, 0.0]]),
    "y": np.asarray([[0.0, 1.0, 0.0]]),
    "z": np.asarray([[0.0, 0.0, 1.0]]),
    "xyz": np.eye(3),
    "6dir": SIX_DIRECTIONS,
}


def diffusion_directions(directions) -> np.ndarray:
    """Return unit diffusion directions ``(n, 3)`` from a name or an array."""
    if isinstance(directions, str):
        key = directions.strip().lower()
        if key not in DIFFUSION_DIRECTION_SETS:
            raise ValueError(
                "diffusion_directions must be one of "
                f"{', '.join(DIFFUSION_DIRECTION_SETS)} or an (n, 3) array"
            )
        return DIFFUSION_DIRECTION_SETS[key].copy()
    array = np.asarray(directions, dtype=float)
    if array.ndim == 1:
        array = array[None, :]
    if array.ndim != 2 or array.shape[1] != 3 or array.shape[0] == 0:
        raise ValueError("diffusion_directions must have shape (n, 3)")
    norms = np.linalg.norm(array, axis=1)
    if not np.all(np.isfinite(array)) or np.any(norms <= 0):
        raise ValueError("diffusion directions must be finite and non-zero")
    return array / norms[:, None]


def trapezoid_b_value(
    amplitude_hz_per_m: float, delta_s: float, separation_s: float, ramp_s: float
) -> float:
    """b-value in s/m² of a trapezoidal Stejskal-Tanner gradient pair."""
    g = 2.0 * np.pi * float(amplitude_hz_per_m)
    d, sep, eps = float(delta_s), float(separation_s), float(ramp_s)
    return g * g * (d * d * (sep - d / 3.0) + eps**3 / 30.0 - d * eps * eps / 6.0)


def diffusion_schedule(b_values_s_per_mm2, directions) -> tuple[np.ndarray, np.ndarray]:
    """Return per-repetition b-values (s/mm²) and unit directions.

    Every ``b = 0`` entry gives one repetition without diffusion lobes; every
    ``b > 0`` is acquired once per direction.
    """
    b_values = np.atleast_1d(np.asarray(b_values_s_per_mm2, dtype=float))
    if b_values.size == 0 or not np.all(np.isfinite(b_values)) or np.any(b_values < 0):
        raise ValueError("b_values_s_per_mm2 must be finite and non-negative")
    dirs = diffusion_directions(directions)
    schedule_b, schedule_dirs = [], []
    for b in b_values:
        if b == 0:
            schedule_b.append(0.0)
            schedule_dirs.append(np.zeros(3))
        else:
            for direction in dirs:
                schedule_b.append(float(b))
                schedule_dirs.append(direction)
    return np.asarray(schedule_b), np.asarray(schedule_dirs)


@dataclass(frozen=True)
class DiffusionEpiTimingPlan:
    echo_time_s: float
    minimum_echo_time_s: float
    repetition_time_s: float
    minimum_repetition_time_s: float
    diffusion_gradient_duration_s: float
    diffusion_gradient_separation_s: float
    diffusion_ramp_time_s: float
    diffusion_gradient_amplitude_hz_per_m: float
    b_values_s_per_mm2: tuple
    repetitions: int
    sampling_bandwidth_hz: float


def make_pulseq_diffusion_epi(
    *,
    fov_m: Sequence[float] = (0.15, 0.15),
    matrix: Sequence[int] = (32, 32),
    sampling_bandwidth_hz: float = 100_000.0,
    b_values_s_per_mm2: Sequence[float] = (0.0, 500.0, 1000.0),
    diffusion_directions: str | Sequence[Sequence[float]] = "xyz",
    diffusion_gradient_duration_s: float | None = None,
    diffusion_gradient_amplitude_fraction: float = 0.95,
    rf_pulse_type: str = "sinc",
    rf_duration_s: float = 3e-3,
    rf_time_bandwidth_product: float = 4.0,
    rf_apodization: float = 0.5,
    refocusing_pulse_type: str = "sinc",
    refocusing_duration_s: float = 4e-3,
    refocusing_time_bandwidth_product: float = 4.0,
    refocusing_apodization: float = 0.5,
    refocusing_thickness_factor: float = 1.2,
    crusher_cycles_per_slice: float = 4.0,
    crusher_duration_s: float = 1e-3,
    slice_thickness_m: float = 5e-3,
    slice_gap_m: float = 0.0,
    n_slices: int = 1,
    slice_offset_m: float = 0.0,
    read_offset_m: float = 0.0,
    phase_offset_m: float = 0.0,
    echo_time_s: float | None = None,
    repetition_time_s: float | None = 3.0,
    spoiler_cycles_per_slice: float = 4.0,
    spoiler_duration_s: float = 2e-3,
    encoding_axes: Sequence[str] | EncodingFrame = ("+x", "+y", "+z"),
    scanner_parameters: ScannerParameters | Mapping[str, float] | None = None,
    nucleus: str = "H1",
    dummy_scans: int = 1,
    timing_only: bool = False,
):
    """Build a 2D multi-slice diffusion-weighted spin-echo EPI sequence.

    One repetition (Pulseq ``REP`` label) is acquired per entry of
    :func:`diffusion_schedule`: the ``b = 0`` images first, then every
    ``b > 0`` along every direction of ``diffusion_directions`` ("x", "y",
    "z", "xyz", "6dir" or an ``(n, 3)`` array in scanner coordinates).

    Without ``diffusion_gradient_duration_s`` the shortest δ is used that
    reaches the largest b-value at ``diffusion_gradient_amplitude_fraction``
    of the scanner gradient limit; smaller b-values scale the amplitude
    (``b ∝ g²``) so δ and Δ stay fixed. ``echo_time_s=None`` gives the
    shortest echo time; the refocusing pulse sits at TE/2 and the delays are
    placed outside the diffusion lobes. ``dummy_scans`` volumes without ADC
    run first so every acquired repetition starts from the same steady state
    (otherwise the first ``b = 0`` image carries the full ``M0`` and biases
    the ADC when TR is not much longer than T1).

    Definitions ``DiffusionBValues`` (s/mm² per repetition),
    ``DiffusionDirections`` (flattened x/y/z per repetition),
    ``DiffusionBMatrix`` (flattened xx, yy, zz, xy, xz, yz per repetition,
    s/mm²), ``DiffusionGradientDuration`` (δ) and
    ``DiffusionGradientSeparation`` (Δ) describe the encoding.
    """
    pp = _pypulseq()
    frame = resolve_encoding_frame(encoding_axes)
    fov_x, fov_y = (float(v) for v in np.broadcast_to(np.asarray(fov_m, float), (2,)))
    n_x, n_y = (int(v) for v in np.broadcast_to(np.asarray(matrix), (2,)))
    for name, value in {
        "slice_thickness_m": slice_thickness_m,
        "rf_duration_s": rf_duration_s,
        "refocusing_duration_s": refocusing_duration_s,
        "refocusing_thickness_factor": refocusing_thickness_factor,
    }.items():
        if not np.isfinite(value) or value <= 0:
            raise ValueError(f"{name} must be positive and finite")
    fraction = float(diffusion_gradient_amplitude_fraction)
    if not 0 < fraction <= 1:
        raise ValueError("diffusion_gradient_amplitude_fraction must be in (0, 1]")
    dummy_scans = int(dummy_scans)
    if dummy_scans < 0:
        raise ValueError("dummy_scans must be non-negative")
    n_slices = int(n_slices)
    if n_slices < 1:
        raise ValueError("n_slices must be at least 1")
    refocusing_type = normalize_rf_pulse_type(refocusing_pulse_type)
    if refocusing_type not in PRESS_REFOCUSING_PULSE_TYPES:
        raise ValueError(
            "refocusing_pulse_type must be one of "
            + ", ".join(PRESS_REFOCUSING_PULSE_TYPES)
        )
    schedule_b, schedule_dirs = diffusion_schedule(
        b_values_s_per_mm2, diffusion_directions
    )

    system = _make_scanner_system(
        pp,
        scanner_parameters,
        legacy_kwargs={
            "max_grad": 32,
            "grad_unit": "mT/m",
            "max_slew": 130,
            "slew_unit": "T/m/s",
            "rf_ringdown_time": 30e-6,
            "rf_dead_time": 100e-6,
            "adc_dead_time": 20e-6,
        },
        nucleus=nucleus,
    )
    raster = float(system.block_duration_raster)
    grad_raster = float(system.grad_raster_time)

    # Excitation and refocusing on the partition axis.
    raw_excitation, excitation_duration, excitation_tbw, rf_type = (
        _make_slice_selective_rf_events(
            pp,
            system,
            flip_angle_schedule_deg=(90.0,),
            slice_thickness_m=slice_thickness_m,
            rf_pulse_type=rf_pulse_type,
            rf_duration_s=rf_duration_s,
            rf_time_bandwidth_product=rf_time_bandwidth_product,
            rf_apodization=rf_apodization,
            rf_slr_sharpness=1,
            rf_custom_waveform_hz=None,
            rf_custom_raster_s=None,
            rf_custom_flip_angle_deg=None,
            rf_frequency_offset_hz=0.0,
            nucleus=nucleus,
        )
    )
    if rf_type == "spectral_spatial":
        raise ValueError("diffusion EPI does not support spectral-spatial excitation")
    excitation, excitation_gz_logical = raw_excitation[0]
    excitation_gz = _remap_gradient_event(excitation_gz_logical, frame, "partition")
    excitation_center, _ = pp.calc_rf_center(excitation)
    excitation_hz_per_m = float(excitation_gz_logical.amplitude)

    raw_refocusing, _, _, _ = make_pulseq_rf_events(
        pp,
        system,
        flip_angles_deg=(180.0,),
        pulse_type=refocusing_type,
        duration_s=refocusing_duration_s,
        time_bandwidth_product=refocusing_time_bandwidth_product,
        apodization=refocusing_apodization,
        slice_thickness_m=slice_thickness_m * refocusing_thickness_factor,
        frequency_offset_hz=0.0,
        use="refocusing",
        nucleus=nucleus,
    )
    refocusing, refocusing_gz_logical = raw_refocusing[0]
    refocusing_gz = _remap_gradient_event(refocusing_gz_logical, frame, "partition")
    refocusing_center, _ = pp.calc_rf_center(refocusing)
    refocusing_hz_per_m = float(refocusing_gz_logical.amplitude)

    rephase_area = _slice_rephase_area(
        excitation,
        excitation_gz,
        frame,
        rf_pulse_type=rf_type,
        gradient_raster_s=grad_raster,
    )
    gz_rephase = _feasible_role_trapezoid(
        pp,
        frame,
        "partition",
        area=rephase_area,
        minimum_duration_s=0.5e-3,
        system=system,
    )
    crusher = None
    if crusher_cycles_per_slice > 0:
        crusher = _feasible_role_trapezoid(
            pp,
            frame,
            "partition",
            area=float(crusher_cycles_per_slice) / float(slice_thickness_m),
            minimum_duration_s=crusher_duration_s,
            system=system,
        )
    spoiler = None
    if spoiler_cycles_per_slice > 0:
        spoiler = _feasible_role_trapezoid(
            pp,
            frame,
            "partition",
            area=float(spoiler_cycles_per_slice) / float(slice_thickness_m),
            minimum_duration_s=spoiler_duration_s,
            system=system,
        )

    readout = make_epi_readout(
        pp,
        system,
        frame,
        fov_m=(fov_x, fov_y),
        matrix=(n_x, n_y),
        sampling_bandwidth_hz=sampling_bandwidth_hz,
        read_offset_m=read_offset_m,
        phase_offset_m=phase_offset_m,
    )

    def duration(*events) -> float:
        events = [event for event in events if event is not None]
        return float(pp.calc_duration(*events)) if events else 0.0

    excitation_block = duration(excitation, excitation_gz)
    excitation_offset = float(excitation.delay + excitation_center)
    rephase_block = duration(gz_rephase)
    crusher_block = duration(crusher)
    refocusing_block = duration(refocusing, refocusing_gz)
    refocusing_offset = float(refocusing.delay + refocusing_center)
    between_lobes = 2.0 * crusher_block + refocusing_block

    # Diffusion lobe timing at the largest b-value.
    b_max = float(np.max(schedule_b)) * S_PER_MM2
    available = fraction * float(system.max_grad)
    ramp = _ceil_to_raster(available / float(system.max_slew), grad_raster)

    def unit_b(flat_s: float) -> float:
        return trapezoid_b_value(
            1.0, ramp + flat_s, 2.0 * ramp + flat_s + between_lobes, ramp
        )

    if b_max <= 0:
        flat = 0.0
        amplitude_max = 0.0
        lobe = 0.0
    else:
        if diffusion_gradient_duration_s is not None:
            delta = float(diffusion_gradient_duration_s)
            if not np.isfinite(delta) or delta <= ramp:
                raise ValueError(
                    "diffusion_gradient_duration_s must exceed the ramp time "
                    f"{ramp:.6g} s"
                )
            flat = _ceil_to_raster(delta - ramp, grad_raster)
            amplitude_max = float(np.sqrt(b_max / unit_b(flat)))
            if amplitude_max > available * (1 + 1e-9):
                steps = 1
                while unit_b(steps * grad_raster) * available**2 < b_max:
                    steps *= 2
                raise ValueError(
                    "diffusion_gradient_duration_s is too short for the largest "
                    "b-value at the gradient limit; use at least about "
                    f"{ramp + steps * grad_raster:.6g} s"
                )
        else:
            low, high = 1, 1
            while unit_b(high * grad_raster) * available**2 < b_max:
                low, high = high, high * 2
                if high > 10**7:
                    raise ValueError("largest b-value cannot be reached")
            while low < high:
                middle = (low + high) // 2
                if unit_b(middle * grad_raster) * available**2 >= b_max:
                    high = middle
                else:
                    low = middle + 1
            flat = high * grad_raster
            amplitude_max = float(np.sqrt(b_max / unit_b(flat)))
        lobe = 2.0 * ramp + flat
    delta_s = ramp + flat if b_max > 0 else 0.0
    separation_s = lobe + between_lobes if b_max > 0 else 0.0

    half_before = (
        excitation_block
        - excitation_offset
        + rephase_block
        + lobe
        + crusher_block
        + refocusing_offset
    )
    half_after = (
        refocusing_block
        - refocusing_offset
        + crusher_block
        + lobe
        + readout.echo_from_start_s
    )
    minimum_half = max(half_before, half_after)
    minimum_echo_time = 2.0 * minimum_half
    if echo_time_s is None:
        half = minimum_half
    else:
        if echo_time_s < minimum_echo_time - 1e-9:
            raise ValueError(
                f"echo_time_s is too short; minimum is {minimum_echo_time:.9g} s"
            )
        half = 0.5 * float(echo_time_s)
    delay_before = _ceil_to_raster(max(0.0, half - half_before - 1e-12), raster)
    # Keep the refocusing pulse midway within one raster step.
    target = half_before + delay_before
    delay_after = max(0.0, round((target - half_after) / raster) * raster)
    actual_te = half_before + delay_before + half_after + delay_after

    slice_duration = (
        excitation_block
        + rephase_block
        + delay_before
        + lobe
        + between_lobes
        + lobe
        + delay_after
        + readout.duration_s
        + duration(spoiler)
    )
    minimum_tr = n_slices * slice_duration
    if repetition_time_s is None:
        actual_tr = _ceil_to_raster(minimum_tr, raster)
    else:
        if repetition_time_s < minimum_tr - 1e-9:
            raise ValueError(
                f"repetition_time_s is too short; minimum is {minimum_tr:.9g} s"
            )
        actual_tr = float(repetition_time_s)
    if timing_only:
        return DiffusionEpiTimingPlan(
            echo_time_s=float(actual_te),
            minimum_echo_time_s=float(minimum_echo_time),
            repetition_time_s=float(actual_tr),
            minimum_repetition_time_s=float(minimum_tr),
            diffusion_gradient_duration_s=float(delta_s),
            diffusion_gradient_separation_s=float(separation_s),
            diffusion_ramp_time_s=float(ramp),
            diffusion_gradient_amplitude_hz_per_m=float(amplitude_max),
            b_values_s_per_mm2=tuple(float(v) for v in schedule_b),
            repetitions=int(schedule_b.size),
            sampling_bandwidth_hz=1.0 / readout.dwell_s,
        )

    def diffusion_lobes(b_s_per_mm2: float, direction: np.ndarray) -> list:
        if b_s_per_mm2 <= 0 or b_max <= 0:
            return []
        amplitude = amplitude_max * np.sqrt(b_s_per_mm2 * S_PER_MM2 / b_max)
        lobes = []
        for channel, component in zip("xyz", direction):
            value = float(amplitude * component)
            if abs(value) > 1e-9 * max(amplitude, 1.0):
                lobes.append(
                    pp.make_trapezoid(
                        channel=channel,
                        amplitude=value,
                        rise_time=ramp,
                        flat_time=flat,
                        fall_time=ramp,
                        system=system,
                    )
                )
        return lobes

    def add_lobes(lobes) -> None:
        # A b = 0 repetition keeps the timing with a delay of the lobe length.
        if lobes:
            sequence.add_block(*lobes)
        else:
            sequence.add_block(pp.make_delay(lobe))

    slice_positions = slice_package_positions(
        n_slices, slice_thickness_m, slice_gap_m, slice_offset_m
    )
    sequence = pp.Sequence(system)
    spoiler_end_times = []
    start_times, intervals, minimum_intervals = [], [], []

    def add_volume(repetition: int | None, lobes) -> None:
        acquire = repetition is not None
        volume_start = _sequence_duration_s(sequence)
        for slice_index in range(n_slices):
            position = float(slice_positions[slice_index])
            excitation_hz = excitation_hz_per_m * position
            excitation.freq_offset = excitation_hz
            excitation.phase_offset = pulseq_phase_offset_rad(
                0.0, frequency_offset_hz=excitation_hz, event_center_s=excitation_center
            )
            refocusing_hz = refocusing_hz_per_m * position
            refocusing.freq_offset = refocusing_hz
            refocusing.phase_offset = pulseq_phase_offset_rad(
                90.0,
                frequency_offset_hz=refocusing_hz,
                event_center_s=refocusing_center,
            )
            labels = (
                (
                    pp.make_label("SLC", "SET", slice_index),
                    pp.make_label("REP", "SET", repetition),
                )
                if acquire
                else ()
            )
            sequence.add_block(excitation, excitation_gz, *labels)
            sequence.add_block(gz_rephase)
            if delay_before > 0:
                sequence.add_block(pp.make_delay(delay_before))
            if lobe > 0:
                add_lobes(lobes)
            if crusher is not None:
                sequence.add_block(crusher)
            sequence.add_block(refocusing, refocusing_gz)
            if crusher is not None:
                sequence.add_block(crusher)
            if lobe > 0:
                add_lobes(lobes)
            if delay_after > 0:
                sequence.add_block(pp.make_delay(delay_after))
            readout.add(pp, sequence, phase_deg=0.0, acquire=acquire)
            if spoiler is not None:
                sequence.add_block(spoiler)
                spoiler_end_times.append(_sequence_duration_s(sequence))
        acquired = _sequence_duration_s(sequence) - volume_start
        remaining = actual_tr - acquired
        if remaining > 1e-12:
            sequence.add_block(
                pp.make_delay(max(raster, round(remaining / raster) * raster))
            )
        if acquire:
            start_times.append(volume_start)
            minimum_intervals.append(acquired)
            intervals.append(_sequence_duration_s(sequence) - volume_start)

    for _ in range(dummy_scans):
        add_volume(None, diffusion_lobes(float(schedule_b[0]), schedule_dirs[0]))
    b_matrices = []
    for repetition, (b_value, direction) in enumerate(zip(schedule_b, schedule_dirs)):
        b_matrices.append(float(b_value) * np.outer(direction, direction))
        add_volume(repetition, diffusion_lobes(float(b_value), direction))

    _raise_for_timing_errors(sequence, "Diffusion EPI")
    slice_extent = n_slices * slice_thickness_m + (n_slices - 1) * slice_gap_m
    sequence.set_definition("Name", "diffusion_epi_2d")
    sequence.set_definition("TrajectoryType", "cartesian_epi")
    sequence.set_definition("ReadoutStrategy", "bipolar")
    sequence.set_definition("FOV", [fov_x, fov_y, slice_extent])
    sequence.set_definition("MatrixSize", [n_x, n_y])
    set_pulseq_encoding_definitions(
        sequence,
        frame,
        fov_m=(fov_x, fov_y, slice_extent),
        matrix=(n_x, n_y, n_slices),
    )
    sequence.set_definition("SamplingBandwidth", 1.0 / readout.dwell_s)
    sequence.set_definition("RequestedSamplingBandwidth", sampling_bandwidth_hz)
    sequence.set_definition("TE", actual_te)
    sequence.set_definition("MinimumEchoTime", minimum_echo_time)
    sequence.set_definition("FlipAngleDeg", 90.0)
    sequence.set_definition("RefocusingFlipAngleDeg", 180.0)
    _set_rf_definitions(
        sequence,
        pulse_type=rf_type,
        requested_duration_s=rf_duration_s,
        actual_duration_s=excitation_duration,
        time_bandwidth_product=excitation_tbw,
        apodization=rf_apodization,
        slr_sharpness=1,
        custom_name=None,
        custom_flip_angle_deg=None,
        frequency_offset_hz=0.0,
    )
    sequence.set_definition("SliceThickness", slice_thickness_m)
    sequence.set_definition("SliceGap", slice_gap_m)
    sequence.set_definition("SliceSpacing", slice_thickness_m + slice_gap_m)
    sequence.set_definition("SliceOffset", float(slice_offset_m))
    sequence.set_definition("ReadOffset", float(read_offset_m))
    sequence.set_definition("PhaseOffset", float(phase_offset_m))
    sequence.set_definition("SlicePositions", [float(v) for v in slice_positions])
    sequence.set_definition("Repetitions", int(schedule_b.size))
    sequence.set_definition("DummyScans", dummy_scans)
    sequence.set_definition("RepetitionTime", actual_tr)
    sequence.set_definition("MinimumRepetitionTime", max(minimum_intervals))
    sequence.set_definition("VolumeInterval", max(intervals))
    _set_acquisition_interval_definitions(
        sequence,
        requested_interval_s=repetition_time_s,
        actual_intervals_s=intervals,
        minimum_intervals_s=minimum_intervals,
        start_times_s=start_times,
    )
    sequence.set_definition("SpoilAfterSlice", spoiler is not None)
    sequence.set_definition("SpoilerCyclesPerSlice", spoiler_cycles_per_slice)
    sequence.set_definition("SpoilerDuration", spoiler_duration_s)
    sequence.set_definition("SpoilerEndTimes", spoiler_end_times)
    sequence.set_definition("IdealSpoilerEndTimes", spoiler_end_times)
    _set_slice_order_definitions(
        sequence, "sequential", [list(range(n_slices))] * int(schedule_b.size)
    )
    sequence.set_definition("DiffusionBValues", [float(v) for v in schedule_b])
    sequence.set_definition(
        "DiffusionDirections", [float(v) for v in schedule_dirs.reshape(-1)]
    )
    sequence.set_definition(
        "DiffusionBMatrix",
        [
            float(value)
            for matrix_ in b_matrices
            for value in (
                matrix_[0, 0],
                matrix_[1, 1],
                matrix_[2, 2],
                matrix_[0, 1],
                matrix_[0, 2],
                matrix_[1, 2],
            )
        ],
    )
    sequence.set_definition("DiffusionGradientDuration", float(delta_s))
    sequence.set_definition("DiffusionGradientSeparation", float(separation_s))
    sequence.set_definition("DiffusionRampTime", float(ramp))
    sequence.set_definition("DiffusionGradientAmplitude", float(amplitude_max))
    return sequence


# ---------------------------------------------------------------------------
# Analysis
# ---------------------------------------------------------------------------


def _parse_float_sequence(value) -> np.ndarray:
    """Parse a numeric sequence or a stringified array from NetCDF/Pulseq defs."""
    if isinstance(value, str):
        cleaned = value.replace("[", " ").replace("]", " ").replace(",", " ")
        tokens = cleaned.split()
        return np.asarray([float(tok) for tok in tokens], dtype=float)
    return np.atleast_1d(np.asarray(value, dtype=float))


def diffusion_schedule_from_definitions(definitions: Mapping) -> tuple:
    """Return ``(b_values_s_per_mm2, directions)`` stored by the builder."""
    lowered = {str(k).lower(): v for k, v in dict(definitions).items()}
    if "diffusionbvalues" not in lowered:
        raise ValueError("sequence carries no DiffusionBValues definition")
    b_values = _parse_float_sequence(lowered["diffusionbvalues"])
    directions = _parse_float_sequence(lowered["diffusiondirections"]).reshape(-1, 3)
    return b_values, directions


def fit_adc(images, b_values_s_per_mm2, *, mask=None, minimum_signal=None):
    """Mono-exponential ADC (mm²/s) per voxel from ``images[rep, ...]``.

    Repetitions with the same b-value are averaged (all directions for an
    isotropic trace ADC) before a weighted log-linear fit of
    ``ln S = ln S0 - b ADC``. Returns ``(adc_mm2_s, s0)``.
    """
    magnitude = np.abs(np.asarray(images, dtype=complex))
    b_values = np.asarray(b_values_s_per_mm2, dtype=float)
    if magnitude.shape[0] != b_values.size:
        raise ValueError("images must have one entry per b-value")
    unique_b = np.unique(b_values)
    if unique_b.size < 2:
        raise ValueError("at least two distinct b-values are needed")
    # Geometric mean over directions = trace-weighted image.
    means = np.stack(
        [
            np.exp(np.mean(np.log(np.maximum(magnitude[b_values == b], 1e-30)), axis=0))
            for b in unique_b
        ]
    )
    logs = np.log(np.maximum(means, 1e-30))
    weights = means**2
    sw = weights.sum(axis=0)
    shape = (-1,) + (1,) * (means.ndim - 1)
    bb = unique_b.reshape(shape)
    sb = (weights * bb).sum(axis=0)
    sbb = (weights * bb * bb).sum(axis=0)
    sy = (weights * logs).sum(axis=0)
    sby = (weights * bb * logs).sum(axis=0)
    denominator = sw * sbb - sb * sb
    with np.errstate(invalid="ignore", divide="ignore"):
        slope = (sw * sby - sb * sy) / denominator
        intercept = (sy - slope * sb) / sw
    adc = -slope
    s0 = np.exp(intercept)
    invalid = ~np.isfinite(adc)
    if minimum_signal is None:
        minimum_signal = 0.05 * float(np.nanmax(means[0])) if means[0].size else 0.0
    invalid |= means[0] < minimum_signal
    if mask is not None:
        invalid |= ~np.asarray(mask, dtype=bool)
    adc = np.where(invalid, np.nan, adc)
    s0 = np.where(invalid, np.nan, s0)
    return adc, s0


@dataclass(frozen=True)
class DtiFit:
    tensor_mm2_s: np.ndarray  # (..., 3, 3)
    eigenvalues_mm2_s: np.ndarray  # (..., 3) descending
    principal_direction: np.ndarray  # (..., 3)
    mean_diffusivity_mm2_s: np.ndarray
    fractional_anisotropy: np.ndarray
    s0: np.ndarray


def fit_dti(images, b_values_s_per_mm2, directions, *, mask=None, minimum_signal=None):
    """Linear least-squares diffusion tensor fit from ``images[rep, ...]``.

    Needs at least six non-collinear directions plus one ``b = 0`` image.
    """
    magnitude = np.abs(np.asarray(images, dtype=complex))
    b_values = np.asarray(b_values_s_per_mm2, dtype=float)
    dirs = np.asarray(directions, dtype=float).reshape(-1, 3)
    if magnitude.shape[0] != b_values.size or dirs.shape[0] != b_values.size:
        raise ValueError("images, b-values and directions must match")
    gx, gy, gz = dirs.T
    design = np.column_stack(
        [
            np.ones_like(b_values),
            -b_values * gx * gx,
            -b_values * gy * gy,
            -b_values * gz * gz,
            -2 * b_values * gx * gy,
            -2 * b_values * gx * gz,
            -2 * b_values * gy * gz,
        ]
    )
    if np.linalg.matrix_rank(design) < 7:
        raise ValueError("DTI needs b = 0 and six non-collinear directions")
    spatial = magnitude.shape[1:]
    logs = np.log(np.maximum(magnitude.reshape(magnitude.shape[0], -1), 1e-30))
    coefficients, *_ = np.linalg.lstsq(design, logs, rcond=None)
    dxx, dyy, dzz, dxy, dxz, dyz = coefficients[1:]
    tensor = np.stack(
        [
            np.stack([dxx, dxy, dxz], axis=-1),
            np.stack([dxy, dyy, dyz], axis=-1),
            np.stack([dxz, dyz, dzz], axis=-1),
        ],
        axis=-2,
    )
    eigenvalues, eigenvectors = np.linalg.eigh(tensor)
    eigenvalues = eigenvalues[..., ::-1]
    principal = eigenvectors[..., :, -1]
    md = eigenvalues.mean(axis=-1)
    with np.errstate(invalid="ignore", divide="ignore"):
        fa = np.sqrt(1.5) * np.sqrt(
            ((eigenvalues - md[..., None]) ** 2).sum(axis=-1)
            / (eigenvalues**2).sum(axis=-1)
        )
    s0 = np.exp(coefficients[0])
    b0 = magnitude[b_values == 0].mean(axis=0).reshape(-1)
    if minimum_signal is None:
        minimum_signal = 0.05 * float(np.max(b0)) if b0.size else 0.0
    invalid = b0 < minimum_signal
    if mask is not None:
        invalid |= ~np.asarray(mask, dtype=bool).reshape(-1)

    def masked(values, trailing=()):
        values = np.where(invalid.reshape((-1,) + (1,) * len(trailing)), np.nan, values)
        return values.reshape(spatial + trailing)

    return DtiFit(
        tensor_mm2_s=masked(tensor, (3, 3)),
        eigenvalues_mm2_s=masked(eigenvalues, (3,)),
        principal_direction=masked(principal, (3,)),
        mean_diffusivity_mm2_s=masked(md),
        fractional_anisotropy=masked(fa),
        s0=masked(s0),
    )
