"""Readout layout, sampling PSF and gradient waveform of a k-space trajectory.

Qt-free helpers shared by the GUI's k-Space tab and the agent API.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

import numpy as np

from .encoding import numeric_definition_array
from .kspace_trajectory import KSpaceTrajectory


@dataclass(frozen=True)
class ReadoutLayout:
    """How the ADC events of a sequence form image frames.

    ``frames`` pairs a label with the ADC event indices of every frame.
    ``fov_m`` and ``matrix`` describe the in-plane image when known.
    """

    kind: str = ""
    frames: Tuple[Tuple[str, Tuple[int, ...]], ...] = ()
    fov_m: Optional[Tuple[float, float]] = None
    matrix: Optional[Tuple[int, int]] = None
    description: str = ""


def _definition_geometry(program):
    definitions = {
        str(key).lower(): value
        for key, value in dict(program.metadata.get("definitions", {})).items()
    }
    fov = matrix = None
    try:
        values = numeric_definition_array(definitions.get("fov", ()), "FOV")
        if values.size >= 2 and np.all(values[:2] > 0):
            fov = (float(values[0]), float(values[1]))
    except (TypeError, ValueError):
        pass
    for key in ("matrixsize", "reconmatrix"):
        try:
            values = numeric_definition_array(definitions.get(key, ()), key)
        except (TypeError, ValueError):
            continue
        if values.size >= 2 and np.all(values[:2] >= 1):
            matrix = (int(values[0]), int(values[1]))
            break
    return fov, matrix


def readout_layout(program, kspace: KSpaceTrajectory) -> ReadoutLayout:
    """Group the ADC events of ``program`` into the frames reconstruction uses.

    Spiral, single Cartesian and multi-frame Cartesian inference are tried in
    turn; otherwise the layout has no frames and takes FOV and matrix from the
    definitions.
    """
    from .acquisition import (
        infer_cartesian_acquisition,
        infer_cartesian_acquisition_frames,
        infer_spiral_acquisition,
    )
    from .compiler import SequenceCompiler

    events = kspace.adc_event_index
    if events.size == 0:
        return ReadoutLayout(description="The sequence has no ADC events.")

    def event_groups(sample_indices):
        return tuple(
            tuple(int(value) for value in np.unique(events[list(indices)]))
            for indices in sample_indices
        )

    try:
        spiral = infer_spiral_acquisition(program, kspace=kspace)
    except Exception:
        spiral = None
    if spiral is not None:
        groups = event_groups(spiral.sample_indices)
        frames = tuple(
            (f"{index + 1}: {spiral.frame_label(index)}", group)
            for index, group in enumerate(groups)
        )
        return ReadoutLayout(
            kind="spiral",
            frames=frames,
            fov_m=tuple(spiral.fov_m),
            matrix=tuple(spiral.matrix),
            description=(
                f"Spiral, {spiral.num_frames} frame(s), reconstructed by "
                f"{spiral.reconstruction_label}"
            ),
        )
    try:
        compiled = SequenceCompiler().compile(program)
    except Exception:
        compiled = None
    if compiled is not None:
        try:
            single = infer_cartesian_acquisition(program, compiled=compiled)
        except Exception:
            single = None
        if single is not None:
            return ReadoutLayout(
                kind="cartesian",
                frames=(("1: single frame", tuple(range(kspace.num_adc_events))),),
                fov_m=tuple(single.fov_m),
                matrix=(int(single.read_matrix), int(single.phase_matrix)),
                description="Cartesian, 1 frame",
            )
        try:
            cartesian = infer_cartesian_acquisition_frames(program, compiled=compiled)
        except Exception:
            cartesian = None
        if cartesian is not None:
            groups = event_groups(cartesian.sample_indices)
            frames = tuple(
                (f"{index + 1}: {cartesian.frame_label(index)}", group)
                for index, group in enumerate(groups)
            )
            first = cartesian.acquisitions[0]
            return ReadoutLayout(
                kind="cartesian",
                frames=frames,
                fov_m=tuple(first.fov_m),
                matrix=(int(first.read_matrix), int(first.phase_matrix)),
                description=f"Cartesian, {cartesian.num_frames} frame(s)",
            )
    fov, matrix = _definition_geometry(program)
    return ReadoutLayout(
        fov_m=fov,
        matrix=matrix,
        description="No image frames recognised; readouts are shown one by one",
    )


@dataclass(frozen=True)
class SamplingPSF:
    """Gridding image of a unit point source sampled along the trajectory."""

    image: np.ndarray
    fov_m: Tuple[float, float]
    matrix: Tuple[int, int]
    sampling_gap: float
    nyquist_fov_m: Tuple[float, float]

    @property
    def peak(self) -> float:
        return float(np.max(np.abs(self.image))) if self.image.size else 0.0


def sampling_psf(k_cyc_per_m, fov_m, matrix) -> SamplingPSF:
    """Density-compensated NUFFT image of a point source at the FOV centre.

    ``k_cyc_per_m`` holds two in-plane coordinates per sample. The peak is
    relative to a fully sampled Cartesian k-space (1 for uniform weighting);
    a spiral covers only the disc inside ``k_max``, about pi/4 of it.
    """
    from .nufft import NUFFTOperator

    k = np.asarray(k_cyc_per_m, dtype=float)
    k = k[np.all(np.isfinite(k), axis=1)]
    if k.shape[0] < 3:
        raise ValueError("at least three finite k-space samples are needed")
    operator = NUFFTOperator(k, tuple(matrix), tuple(fov_m))
    image = operator.point_spread_function()
    return SamplingPSF(
        image=np.asarray(image),
        fov_m=tuple(float(value) for value in fov_m),
        matrix=tuple(int(value) for value in matrix),
        sampling_gap=float(operator.sampling_gap),
        nyquist_fov_m=tuple(float(value) for value in operator.nyquist_fov_m()),
    )


def step_waveform(kspace: KSpaceTrajectory, start_s: float, stop_s: float):
    """Times and played gradients (Hz/m) for a step plot of ``[start, stop]``.

    Returns ``(edges, values)`` with one more edge than values.
    """
    times, _ = kspace.timeline(start_s, stop_s)
    values = (
        kspace.gradient_hz_per_m(times[:-1]) if times.size > 1 else np.zeros((0, 3))
    )
    return times, values


def peak_slew_t_per_m_per_s(edges, values, gamma_hz_per_t) -> np.ndarray:
    """Largest per-axis slew rate of a step waveform, in T/m/s.

    Steps are taken between the centres of neighbouring raster cells; cells
    shorter than 1 ns only mark RF centres and are skipped.
    """
    durations = np.diff(edges)
    keep = durations > 1e-9
    durations, values = durations[keep], values[keep]
    if values.shape[0] < 2:
        return np.zeros(3)
    spacing = 0.5 * (durations[1:] + durations[:-1])
    slew = np.abs(np.diff(values, axis=0)) / spacing[:, None]
    return np.max(slew, axis=0) / gamma_hz_per_t
