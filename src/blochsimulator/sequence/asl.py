"""FAIR pulsed arterial spin labelling with a single-shot gradient-echo EPI.

Flow-sensitive alternating inversion recovery (FAIR) alternates two
inversions before an identical EPI readout:

* **control**: slab-selective inversion of the imaging slice package
  (``inversion_slab_factor`` × the package thickness). Spins flowing in from
  outside the slab are not inverted.
* **label (tag)**: the same inversion pulse without its slab gradient, so it
  inverts everything, including the inflowing spins.

Stationary spins inside the slab see the same inversion in both images and
cancel in ``control - label``; spins that flowed into the slice during the
inversion time ``TI`` carry the label. With the general kinetic model
(Buxton 1998) for ``TI`` longer than the arrival delay ``Δt``

    ΔM / M0 = 2 α f (TI - Δt) exp(-TI / T1b) / λ

so a perfusion map follows from ΔM, an ``M0`` image, ``TI`` and the blood
``T1``. FAIR labels from both sides of the slab.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping, Sequence

import numpy as np

from .bssfp_phase import pulseq_phase_offset_rad
from .encoding import (
    EncodingFrame,
    resolve_encoding_frame,
    set_pulseq_encoding_definitions,
    slice_package_positions,
)
from .epi_readout import make_epi_readout
from .pulseq_builders import (
    _ceil_to_raster,
    _feasible_role_trapezoid,
    _make_inversion_preparation,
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
from .scanner import ScannerParameters

ASL_IMAGE_TYPES = ("m0", "control", "label")


def fair_image_types(label_control_pairs: int, m0_scans: int = 1) -> tuple[str, ...]:
    """Image type per repetition: control/label pairs, then ``m0`` scans.

    The M0 scans come last: at the slice edges, where the excitation flip
    is below 90°, longitudinal magnetization survives into the next
    repetition, so an uninverted repetition just before a control would
    bias the first control/label difference.
    """
    pairs = int(label_control_pairs)
    m0_scans = int(m0_scans)
    if pairs < 1:
        raise ValueError("label_control_pairs must be at least 1")
    if m0_scans < 0:
        raise ValueError("m0_scans must be non-negative")
    return ("control", "label") * pairs + ("m0",) * m0_scans


@dataclass(frozen=True)
class FairAslTimingPlan:
    echo_time_s: float
    minimum_echo_time_s: float
    inversion_time_s: float
    minimum_inversion_time_s: float
    repetition_time_s: float
    minimum_repetition_time_s: float
    inversion_slab_thickness_m: float
    image_types: tuple
    repetitions: int
    sampling_bandwidth_hz: float


def make_pulseq_fair_asl(
    *,
    fov_m: Sequence[float] = (0.08, 0.08),
    matrix: Sequence[int] = (32, 32),
    sampling_bandwidth_hz: float = 100_000.0,
    inversion_time_s: float = 1.2,
    label_control_pairs: int = 2,
    m0_scans: int = 1,
    dummy_scans: int = 1,
    inversion_pulse_type: str = "hyperbolic_secant",
    inversion_duration_s: float = 10e-3,
    inversion_slab_factor: float = 2.0,
    inversion_spoiler_cycles_per_slice: float = 4.0,
    flip_angle_deg: float = 90.0,
    rf_pulse_type: str = "sinc",
    rf_duration_s: float = 2e-3,
    rf_time_bandwidth_product: float = 4.0,
    rf_apodization: float = 0.5,
    slice_thickness_m: float = 6e-3,
    slice_gap_m: float = 0.0,
    n_slices: int = 1,
    slice_offset_m: float = 0.0,
    read_offset_m: float = 0.0,
    phase_offset_m: float = 0.0,
    echo_time_s: float | None = None,
    repetition_time_s: float | None = 4.0,
    spoiler_cycles_per_slice: float = 4.0,
    spoiler_duration_s: float = 2e-3,
    encoding_axes: Sequence[str] | EncodingFrame = ("+x", "+y", "+z"),
    scanner_parameters: ScannerParameters | Mapping[str, float] | None = None,
    nucleus: str = "H1",
    timing_only: bool = False,
):
    """Build a FAIR pulsed-ASL sequence with a gradient-echo EPI readout.

    Repetitions (Pulseq ``REP`` labels) follow :func:`fair_image_types`:
    ``label_control_pairs`` control/label pairs, then ``m0_scans`` images
    without inversion (for quantification). ``dummy_scans`` control
    repetitions without ADC run first so every image starts from the same
    longitudinal state. The inversion slab is ``inversion_slab_factor`` times
    the slice package thickness along the slice axis; ``inversion_time_s``
    runs from the inversion centre to the excitation centre of the first
    slice. Later slices of a multi-slice package see longer inversion times
    (stored as ``SliceInversionTimes``).
    """
    pp = _pypulseq()
    frame = resolve_encoding_frame(encoding_axes)
    fov_x, fov_y = (float(v) for v in np.broadcast_to(np.asarray(fov_m, float), (2,)))
    n_x, n_y = (int(v) for v in np.broadcast_to(np.asarray(matrix), (2,)))
    image_types = fair_image_types(label_control_pairs, m0_scans)
    dummy_scans = int(dummy_scans)
    if dummy_scans < 0:
        raise ValueError("dummy_scans must be non-negative")
    n_slices = int(n_slices)
    if n_slices < 1:
        raise ValueError("n_slices must be at least 1")
    if not np.isfinite(inversion_time_s) or inversion_time_s <= 0:
        raise ValueError("inversion_time_s must be positive and finite")
    if not np.isfinite(inversion_slab_factor) or inversion_slab_factor < 1.0:
        raise ValueError("inversion_slab_factor must be at least 1")
    if not 0 < float(flip_angle_deg) <= 180:
        raise ValueError("flip_angle_deg must be in (0, 180]")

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
    slice_positions = slice_package_positions(
        n_slices, slice_thickness_m, slice_gap_m, slice_offset_m
    )
    package_thickness = n_slices * slice_thickness_m + (n_slices - 1) * slice_gap_m
    package_center = 0.5 * (float(slice_positions[0]) + float(slice_positions[-1]))

    # Inversion: slab-selective (control) and non-selective (label) share
    # the pulse and the block duration.
    preparation = _make_inversion_preparation(
        pp,
        system,
        inversion_times_s=(inversion_time_s,),
        pulse_type=inversion_pulse_type,
        duration_s=inversion_duration_s,
        frequency_offset_hz=0.0,
        encoding_frame=frame,
        slice_thickness_m=package_thickness,
        spoiler_cycles_per_slice=inversion_spoiler_cycles_per_slice,
        spoiler_duration_s=spoiler_duration_s,
        mode="slice_selective",
        slab_factor=inversion_slab_factor,
    )
    inversion_rf = preparation.rf
    inversion_center = preparation.center_from_block_start_s
    inversion_rf_center = inversion_center - float(inversion_rf.delay)
    slab_frequency = preparation.logical_gradient_hz_per_m * package_center

    raw_excitation, excitation_duration, excitation_tbw, rf_type = (
        _make_slice_selective_rf_events(
            pp,
            system,
            flip_angle_schedule_deg=(float(flip_angle_deg),),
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
        raise ValueError("FAIR ASL does not support spectral-spatial excitation")
    excitation, excitation_gz_logical = raw_excitation[0]
    excitation_gz = _remap_gradient_event(excitation_gz_logical, frame, "partition")
    excitation_center, _ = pp.calc_rf_center(excitation)
    excitation_hz_per_m = float(excitation_gz_logical.amplitude)
    rephase_area = _slice_rephase_area(
        excitation,
        excitation_gz,
        frame,
        rf_pulse_type=rf_type,
        gradient_raster_s=grad_raster,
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
        extra_lobe_areas=(rephase_area,),
    )
    gz_rephase = _feasible_role_trapezoid(
        pp,
        frame,
        "partition",
        area=rephase_area,
        minimum_duration_s=readout.pre_time_s,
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

    def duration(*events) -> float:
        events = [event for event in events if event is not None]
        return float(pp.calc_duration(*events)) if events else 0.0

    excitation_block = duration(excitation, excitation_gz)
    excitation_offset = float(excitation.delay + excitation_center)
    minimum_echo_time = excitation_block - excitation_offset + readout.echo_from_start_s
    if echo_time_s is None:
        te_delay = 0.0
    else:
        if echo_time_s < minimum_echo_time - 1e-9:
            raise ValueError(
                f"echo_time_s is too short; minimum is {minimum_echo_time:.9g} s"
            )
        te_delay = _ceil_to_raster(float(echo_time_s) - minimum_echo_time, raster)
    actual_te = minimum_echo_time + te_delay
    slice_duration = (
        excitation_block + te_delay + readout.duration_s + duration(spoiler)
    )

    minimum_ti = preparation.minimum_inversion_time_s(excitation_offset)
    if inversion_time_s < minimum_ti - 1e-9:
        raise ValueError(
            f"inversion_time_s is too short; minimum is {minimum_ti:.9g} s"
        )
    ti_delay = _ceil_to_raster(max(0.0, inversion_time_s - minimum_ti), raster)
    actual_ti = minimum_ti + ti_delay
    preparation_duration = preparation.fixed_duration_s + ti_delay
    minimum_tr = preparation_duration + n_slices * slice_duration
    if repetition_time_s is None:
        actual_tr = _ceil_to_raster(minimum_tr, raster)
    else:
        if repetition_time_s < minimum_tr - 1e-9:
            raise ValueError(
                f"repetition_time_s is too short; minimum is {minimum_tr:.9g} s"
            )
        actual_tr = float(repetition_time_s)
    if timing_only:
        return FairAslTimingPlan(
            echo_time_s=float(actual_te),
            minimum_echo_time_s=float(minimum_echo_time),
            inversion_time_s=float(actual_ti),
            minimum_inversion_time_s=float(minimum_ti),
            repetition_time_s=float(actual_tr),
            minimum_repetition_time_s=float(minimum_tr),
            inversion_slab_thickness_m=float(preparation.slab_thickness_m),
            image_types=image_types,
            repetitions=len(image_types),
            sampling_bandwidth_hz=1.0 / readout.dwell_s,
        )

    sequence = pp.Sequence(system)
    spoiler_end_times = []
    crusher_end_times = []
    start_times, intervals, minimum_intervals = [], [], []
    slice_inversion_times = []
    inversion_block = preparation.block_duration_s

    def add_inversion(kind: str) -> float | None:
        """Play control / label inversion or the matching delay for M0."""
        start = _sequence_duration_s(sequence)
        if kind == "control":
            inversion_rf.freq_offset = slab_frequency
            inversion_rf.phase_offset = (
                -2.0 * np.pi * slab_frequency * inversion_rf_center
            )
            sequence.add_block(inversion_rf, preparation.gradient)
        elif kind == "label":
            inversion_rf.freq_offset = 0.0
            inversion_rf.phase_offset = 0.0
            sequence.add_block(inversion_rf, pp.make_delay(inversion_block))
        else:
            sequence.add_block(pp.make_delay(inversion_block))
        if preparation.crusher is not None:
            sequence.add_block(preparation.crusher)
            crusher_end_times.append(_sequence_duration_s(sequence))
        if ti_delay > 0:
            sequence.add_block(pp.make_delay(ti_delay))
        return None if kind == "m0" else start + inversion_center

    def add_repetition(kind: str, repetition: int | None) -> None:
        acquire = repetition is not None
        start = _sequence_duration_s(sequence)
        inversion_time_center = add_inversion(kind)
        times = []
        for slice_index in range(n_slices):
            position = float(slice_positions[slice_index])
            excitation_hz = excitation_hz_per_m * position
            excitation.freq_offset = excitation_hz
            excitation.phase_offset = pulseq_phase_offset_rad(
                0.0, frequency_offset_hz=excitation_hz, event_center_s=excitation_center
            )
            labels = (
                (
                    pp.make_label("SLC", "SET", slice_index),
                    pp.make_label("REP", "SET", repetition),
                )
                if acquire
                else ()
            )
            excitation_time = _sequence_duration_s(sequence) + excitation_offset
            sequence.add_block(excitation, excitation_gz, *labels)
            if inversion_time_center is not None:
                times.append(excitation_time - inversion_time_center)
            if te_delay > 0:
                sequence.add_block(pp.make_delay(te_delay))
            readout.add(
                pp, sequence, phase_deg=0.0, pre_events=(gz_rephase,), acquire=acquire
            )
            if spoiler is not None:
                sequence.add_block(spoiler)
                spoiler_end_times.append(_sequence_duration_s(sequence))
        acquired = _sequence_duration_s(sequence) - start
        remaining = actual_tr - acquired
        if remaining > 1e-12:
            sequence.add_block(
                pp.make_delay(max(raster, round(remaining / raster) * raster))
            )
        if acquire:
            start_times.append(start)
            minimum_intervals.append(acquired)
            intervals.append(_sequence_duration_s(sequence) - start)
            slice_inversion_times.append(times if times else [0.0] * n_slices)

    for _ in range(dummy_scans):
        add_repetition("control", None)
    for repetition, kind in enumerate(image_types):
        add_repetition(kind, repetition)

    _raise_for_timing_errors(sequence, "FAIR ASL")
    sequence.set_definition("Name", "fair_asl_epi_2d")
    sequence.set_definition("TrajectoryType", "cartesian_epi")
    sequence.set_definition("ReadoutStrategy", "bipolar")
    sequence.set_definition("FOV", [fov_x, fov_y, package_thickness])
    sequence.set_definition("MatrixSize", [n_x, n_y])
    set_pulseq_encoding_definitions(
        sequence,
        frame,
        fov_m=(fov_x, fov_y, package_thickness),
        matrix=(n_x, n_y, n_slices),
    )
    sequence.set_definition("SamplingBandwidth", 1.0 / readout.dwell_s)
    sequence.set_definition("RequestedSamplingBandwidth", sampling_bandwidth_hz)
    sequence.set_definition("TE", actual_te)
    sequence.set_definition("MinimumEchoTime", minimum_echo_time)
    sequence.set_definition("FlipAngleDeg", float(flip_angle_deg))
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
    sequence.set_definition("Repetitions", len(image_types))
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
    sequence.set_definition(
        "IdealSpoilerEndTimes", sorted(spoiler_end_times + crusher_end_times)
    )
    _set_slice_order_definitions(
        sequence, "sequential", [list(range(n_slices))] * len(image_types)
    )
    sequence.set_definition("ASLLabelingType", "FAIR")
    sequence.set_definition("ASLImageTypes", " ".join(image_types))
    sequence.set_definition(
        "ASLControlFlags", [int(t == "control") for t in image_types]
    )
    sequence.set_definition("ASLLabelFlags", [int(t == "label") for t in image_types])
    sequence.set_definition("ASLM0Flags", [int(t == "m0") for t in image_types])
    sequence.set_definition("InversionRecovery", True)
    sequence.set_definition("InversionTime", float(actual_ti))
    sequence.set_definition("InversionPulseType", preparation.pulse_type)
    sequence.set_definition("InversionPulseDuration", preparation.duration_s)
    sequence.set_definition(
        "InversionSlabThickness", float(preparation.slab_thickness_m)
    )
    sequence.set_definition("InversionSlabFactor", float(inversion_slab_factor))
    sequence.set_definition(
        "SliceInversionTimes",
        [float(v) for row in slice_inversion_times for v in row],
    )
    return sequence


# ---------------------------------------------------------------------------
# Analysis
# ---------------------------------------------------------------------------


def asl_image_types_from_definitions(definitions: Mapping) -> tuple[str, ...]:
    lowered = {str(k).lower(): v for k, v in dict(definitions).items()}
    if "aslimagetypes" not in lowered:
        raise ValueError("sequence carries no ASLImageTypes definition")
    value = lowered["aslimagetypes"]
    if isinstance(value, str):
        return tuple(value.split())
    return tuple(str(v) for v in np.atleast_1d(value))


@dataclass(frozen=True)
class AslDifference:
    delta_m: np.ndarray  # mean(control) - mean(label), magnitude images
    control: np.ndarray
    label: np.ndarray
    m0: np.ndarray | None
    relative: np.ndarray | None  # ΔM / M0


def asl_difference(images, image_types) -> AslDifference:
    """Average control and label magnitude images and form ``ΔM``.

    ``images[rep, ...]`` follow ``image_types`` (``m0``, ``control``,
    ``label``); ``relative`` is ``ΔM / M0`` where an M0 image exists.
    """
    magnitude = np.abs(np.asarray(images))
    types = np.asarray(tuple(image_types))
    if magnitude.shape[0] != types.size:
        raise ValueError("images must have one entry per image type")
    if not np.any(types == "control") or not np.any(types == "label"):
        raise ValueError("ASL difference needs control and label images")
    control = magnitude[types == "control"].mean(axis=0)
    label = magnitude[types == "label"].mean(axis=0)
    delta = control - label
    m0 = magnitude[types == "m0"].mean(axis=0) if np.any(types == "m0") else None
    relative = None
    if m0 is not None:
        with np.errstate(invalid="ignore", divide="ignore"):
            relative = np.where(m0 > 0.05 * np.max(m0), delta / m0, np.nan)
    return AslDifference(delta, control, label, m0, relative)


def fair_perfusion_ml_100g_min(
    delta_m_over_m0,
    *,
    inversion_time_s: float,
    blood_t1_s: float = 1.65,
    arrival_time_s: float = 0.0,
    inversion_efficiency: float = 0.95,
    partition_coefficient_ml_g: float = 0.9,
):
    """Perfusion in ml/100 g/min from ``ΔM / M0`` (general kinetic model).

    ``f = λ ΔM / (2 α M0 (TI - Δt) exp(-TI / T1b))`` for TI beyond the
    arrival delay ``Δt`` and before the label washes out.
    """
    effective = float(inversion_time_s) - float(arrival_time_s)
    if effective <= 0:
        raise ValueError("inversion_time_s must exceed arrival_time_s")
    rate = (
        float(partition_coefficient_ml_g)
        * np.asarray(delta_m_over_m0, dtype=float)
        / (
            2.0
            * float(inversion_efficiency)
            * effective
            * np.exp(-float(inversion_time_s) / float(blood_t1_s))
        )
    )
    return rate * 6000.0
