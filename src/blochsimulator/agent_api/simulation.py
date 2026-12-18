"""Check, run and plot a sequence on a phantom without the GUI.

Three steps for an assistant:

* :func:`check_study` answers in about a second whether a phantom and a
  sequence fit together: nucleus and field, every peak inside the receiver
  bandwidth, phantom extent versus FOV and slice, hyperpolarized
  magnetization left after the excitations, bolus timing of a mouse, and an
  estimate of the simulation time.
* :func:`start_simulation` runs the simulation the GUI would run (same
  simulator call per phantom type, receiver metadata, optional noise) in a
  background thread and saves the result as NetCDF; :func:`job_status`
  reports progress and, at the end, a summary of the reconstruction.
* :func:`render_result_png` draws a saved result: spectra for FID/PRESS,
  metabolite maps and spectra for CSI, images or frames with a time course
  per metabolite for imaging, central slices for 3D.
"""

from __future__ import annotations

import json
import threading
import time
import uuid
from collections import OrderedDict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from ..units import NUCLEUS_GAMMA_HZ_PER_T
from . import mouse, sequences

# Native kernel throughput on an Apple M3 (all cores), nanoseconds per
# compiled interval × active voxel × pool.  Dynamic phantoms do the kinetics
# on top.  Measured on default designs; good to a factor of about two.
STATIC_NS_PER_UNIT = 1.0
DYNAMIC_NS_PER_UNIT = 1.4
FIXED_OVERHEAD_S = 0.5
DEFAULT_TIMESTEP_S = 2e-5
MAX_SIMULATION_ESTIMATE_S = 4 * 3600.0
STUDY_SUFFIX = ".study.json"
# SequenceReconstructionModel kinds by sequence family, for the text answer.
_STEADY_STATE = {"bssfp", "ss_bssfp", "me_bssfp", "radial_me_bssfp"}
_FID_SEQUENCES = {"csi", "slice_fid", "press", "epsi_mge"}


class StudyError(ValueError):
    """Inputs that cannot be simulated; ``errors`` holds the findings."""

    def __init__(self, errors: List[Dict[str, Any]]):
        super().__init__("; ".join(f"{e['path']}: {e['message']}" for e in errors))
        self.errors = errors


def _finding(path: str, message: str, suggestion: Optional[str] = None):
    item = {"path": path, "message": message}
    if suggestion:
        item["suggestion"] = suggestion
    return item


def _round(value, digits=4):
    return float(f"{float(value):.{digits}g}")


# --------------------------------------------------------------------------
# Inputs
# --------------------------------------------------------------------------


@dataclass
class Study:
    """A built phantom and sequence program, ready to simulate."""

    phantom: Any
    program: Any
    phantom_source: Dict[str, Any]
    sequence_source: Dict[str, Any]
    sequence_key: Optional[str]
    sequence_design: Optional[Dict[str, Any]]
    definitions: Dict[str, Any]
    sequence_summary: Dict[str, Any]
    nucleus: str
    field_strength_t: float
    sequence_reference_ppm: float
    warnings: List[Dict[str, Any]] = field(default_factory=list)
    phantom_design: Optional[Dict[str, Any]] = None
    errors: List[Dict[str, Any]] = field(default_factory=list)

    @property
    def spectral(self) -> bool:
        from ..spectral_phantom import SpectralPhantom

        return isinstance(self.phantom, SpectralPhantom) or self.dynamic

    @property
    def dynamic(self) -> bool:
        from ..dynamic_phantom import DynamicSpectralPhantom

        return isinstance(self.phantom, DynamicSpectralPhantom)


_SEQUENCE_CACHE: "OrderedDict[str, Tuple[Dict[str, Any], Any]]" = OrderedDict()
_SEQUENCE_CACHE_SIZE = 4
_CACHE_LOCK = threading.Lock()


def _validated_program(design: Mapping[str, Any]):
    """Validation report and program of a sequence design (cached: SPSP
    designs take seconds to build)."""
    key = json.dumps(sequences._json_ready(dict(design)), sort_keys=True)
    with _CACHE_LOCK:
        if key in _SEQUENCE_CACHE:
            _SEQUENCE_CACHE.move_to_end(key)
            return _SEQUENCE_CACHE[key]
    report = sequences.validate_sequence_design(design)
    program = None
    if report["valid"]:
        program = sequences._program_from_sequence(sequences.build_sequence(design))
    with _CACHE_LOCK:
        _SEQUENCE_CACHE[key] = (report, program)
        while len(_SEQUENCE_CACHE) > _SEQUENCE_CACHE_SIZE:
            _SEQUENCE_CACHE.popitem(last=False)
    return report, program


def _build_phantom(source) -> Tuple[Any, Dict[str, Any], List[Dict[str, Any]]]:
    """Phantom object, description and warnings from a design or a path."""
    if isinstance(source, Path):
        from .preview import load_phantom_object

        phantom = load_phantom_object(source)
        return phantom, {"path": str(source), "kind": type(phantom).__name__}, []
    if not isinstance(source, Mapping):
        raise StudyError([_finding("phantom", "give a design object or a file")])
    design = dict(source)
    if mouse.is_mouse_design(design):
        report = mouse.validate_mouse_phantom(design)
        if not report["valid"]:
            raise StudyError(
                [{**e, "path": f"phantom.{e['path']}"} for e in report["errors"]]
            )
        phantom = mouse.build_mouse_config(design).build()
        return phantom, {"kind": "mouse design"}, report["warnings"]
    from ..phantom_design import PhantomDesign
    from .validation import validate_phantom_design

    report = validate_phantom_design(design)
    if not report["valid"]:
        raise StudyError(
            [{**e, "path": f"phantom.{e['path']}"} for e in report["errors"]]
        )
    clean = {k: v for k, v in design.items() if k != "schema_version"}
    phantom = PhantomDesign.from_dict(clean).build()
    return phantom, {"kind": "phantom design"}, report["warnings"]


def _build_sequence(source):
    """Program, description, design, definitions, summary and warnings."""
    if isinstance(source, Path):
        report = sequences.load_sequence_report(source)
        program = sequences.load_program(source)
        definitions = dict(program.metadata.get("definitions", {}) or {})
        design = report.get("design")
        key = str((design or {}).get("sequence", "")).lower() or None
        return (
            program,
            {"path": str(source)},
            key,
            design,
            definitions,
            report["summary"],
            [],
        )
    if not isinstance(source, Mapping):
        raise StudyError([_finding("sequence", "give a design object or a file")])
    design = dict(source)
    report, program = _validated_program(design)
    if not report["valid"]:
        raise StudyError(
            [
                {**e, "path": f"sequence.{e['path']}" if e["path"] else "sequence"}
                for e in report["errors"]
            ]
        )
    key = str(design["sequence"]).strip().lower()
    definitions = dict(program.metadata.get("definitions", {}) or {})
    return (
        program,
        {"sequence": key},
        key,
        design,
        definitions,
        report["summary"],
        report["warnings"],
    )


def build_study(phantom_source, sequence_source) -> Study:
    """Build both inputs; raises :class:`StudyError` on invalid ones.

    Each source is a design (dict) or a :class:`~pathlib.Path` to a file.
    Errors that only concern the pairing (nucleus, field) are collected in
    ``study.errors`` so that :func:`check_study` can report them all.
    """
    errors: List[Dict[str, Any]] = []
    phantom = program = None
    try:
        phantom, phantom_info, phantom_warnings = _build_phantom(phantom_source)
    except StudyError as error:
        errors.extend(error.errors)
    try:
        (
            program,
            sequence_info,
            key,
            design,
            definitions,
            summary,
            sequence_warnings,
        ) = _build_sequence(sequence_source)
    except StudyError as error:
        errors.extend(error.errors)
    if errors:
        raise StudyError(errors)

    phantom_nucleus = str(getattr(phantom, "nucleus", "H1"))
    field_t = float(getattr(phantom, "field_strength", 3.0))
    sequence_nucleus = (design or {}).get("nucleus") or definitions.get("Nucleus")
    if sequence_nucleus is None and key:
        sequence_nucleus = sequences.default_nucleus(key)
    pairing: List[Dict[str, Any]] = []
    if sequence_nucleus and str(sequence_nucleus) != phantom_nucleus:
        pairing.append(
            _finding(
                "sequence.nucleus",
                f"the sequence is built for {sequence_nucleus} but the phantom "
                f"is {phantom_nucleus}: RF flip angles and gradient encoding "
                "scale with the gyromagnetic ratio",
                f"rebuild the sequence with nucleus {phantom_nucleus!r}",
            )
        )
    reference = float(getattr(phantom, "spectral_reference_ppm", 0.0))
    warnings = list(phantom_warnings) + list(sequence_warnings)
    if key == "spsp_epi":
        parameters = (design or {}).get("parameters") or {}
        seq_field = parameters.get("field_strength_t")
        if seq_field is not None and abs(float(seq_field) - field_t) > 0.01 * field_t:
            pairing.append(
                _finding(
                    "sequence.parameters.field_strength_t",
                    f"the SPSP pulses are designed for {seq_field} T, the "
                    f"phantom is at {field_t:g} T: the spectral passbands "
                    "would sit at the wrong frequencies",
                    f"set field_strength_t to {field_t:g}",
                )
            )
        seq_reference = parameters.get("reference_ppm")
        if seq_reference is not None:
            if abs(float(seq_reference) - reference) > 1e-6:
                warnings.append(
                    _finding(
                        "sequence.parameters.reference_ppm",
                        f"the sequence carrier reference is {seq_reference} ppm, "
                        f"the phantom's spectral reference {reference:g} ppm; "
                        "the simulation uses the sequence's",
                    )
                )
            reference = float(seq_reference)
    if phantom_nucleus not in NUCLEUS_GAMMA_HZ_PER_T:
        pairing.append(
            _finding("phantom.nucleus", f"unknown nucleus {phantom_nucleus}")
        )
    return Study(
        phantom=phantom,
        program=program,
        phantom_source=phantom_info,
        sequence_source=sequence_info,
        sequence_key=key,
        sequence_design=design,
        definitions=definitions,
        sequence_summary=summary,
        nucleus=phantom_nucleus,
        field_strength_t=field_t,
        sequence_reference_ppm=reference,
        warnings=warnings,
        errors=pairing,
        phantom_design=(
            dict(phantom_source) if isinstance(phantom_source, Mapping) else None
        ),
    )


# --------------------------------------------------------------------------
# Checks
# --------------------------------------------------------------------------


def _hz_per_ppm(study: Study) -> float:
    gamma = NUCLEUS_GAMMA_HZ_PER_T.get(study.nucleus, NUCLEUS_GAMMA_HZ_PER_T["H1"])
    return gamma * study.field_strength_t * 1e-6


def phantom_peaks(study: Study) -> List[Dict[str, Any]]:
    """Every pool with absolute ppm, its range from shift maps, and the
    offset from the receiver frequency in Hz."""
    phantom = study.phantom
    if not study.spectral:
        return []
    reference = float(getattr(phantom, "spectral_reference_ppm", 0.0))
    hz_per_ppm = _hz_per_ppm(study)
    mask = np.asarray(phantom.mask, dtype=bool)
    shift_maps = getattr(phantom, "chemical_shift_maps_ppm", None) or {}
    peaks = []
    for species in phantom.species:
        absolute = reference + float(species.chemical_shift_ppm)
        low = high = absolute
        values = shift_maps.get(species.name)
        if values is not None and np.any(mask):
            shifts = np.asarray(values, dtype=float)[mask]
            low, high = absolute + float(shifts.min()), absolute + float(shifts.max())
        offset = (absolute - study.sequence_reference_ppm) * hz_per_ppm
        item = {
            "name": species.name,
            "ppm": round(absolute, 4),
            "offset_hz": round(offset, 1),
        }
        if high - low > 1e-4:
            item["ppm_range"] = [round(low, 4), round(high, 4)]
        peaks.append(item)
    return peaks


def _bandwidth_findings(study: Study, peaks) -> Tuple[Dict[str, Any], List, List]:
    """Receiver bandwidth versus the peaks; chemical-shift displacement."""
    adcs = study.program.adc_events
    info: Dict[str, Any] = {}
    warnings: List[Dict[str, Any]] = []
    errors: List[Dict[str, Any]] = []
    if not adcs or not peaks:
        return info, warnings, errors
    dwell = float(adcs[0].dwell_s)
    samples = int(adcs[0].num_samples)
    bandwidth = 1.0 / dwell
    hz_per_ppm = _hz_per_ppm(study)
    info.update(
        {
            "receiver_bandwidth_hz": round(bandwidth, 1),
            "receiver_bandwidth_ppm": round(bandwidth / hz_per_ppm, 3),
            "bandwidth_per_pixel_hz": round(bandwidth / samples, 2),
        }
    )
    key = study.sequence_key
    per_metabolite = (
        key == "spsp_epi"
        and str(
            (
                ((study.sequence_design or {}).get("parameters") or {}).get("cycle")
                or {}
            ).get("center_frequency", "per_metabolite")
        )
        == "per_metabolite"
    )
    spectroscopic = key in _FID_SEQUENCES or (
        key is None and samples >= 64 and len(adcs) <= 4096 and samples * dwell > 0.02
    )
    if spectroscopic:
        half = bandwidth / 2.0
        outside = []
        for peak in peaks:
            ppm_values = peak.get("ppm_range", [peak["ppm"], peak["ppm"]])
            offsets = [
                (value - study.sequence_reference_ppm) * hz_per_ppm
                for value in ppm_values
            ]
            if max(abs(o) for o in offsets) > half:
                outside.append(peak)
                alias = ((offsets[0] + half) % bandwidth) - half
                warnings.append(
                    _finding(
                        "sequence.parameters",
                        f"{peak['name']} at {peak['ppm']:g} ppm is "
                        f"{offsets[0]:+.0f} Hz from the receiver frequency, "
                        f"outside ±{half:.0f} Hz: it folds back to "
                        f"{alias:+.0f} Hz ({study.sequence_reference_ppm + alias / hz_per_ppm:.2f} ppm)",
                        "widen the spectral bandwidth (shorter dwell) or move "
                        "the reference",
                    )
                )
        info["peaks_inside_bandwidth"] = len(peaks) - len(outside)
    elif not per_metabolite:
        # Imaging: a peak off the receiver frequency moves along the readout.
        pixel_hz = bandwidth / samples
        shifts = []
        for peak in peaks:
            pixels = peak["offset_hz"] / pixel_hz
            shifts.append(
                {"name": peak["name"], "readout_shift_pixels": round(pixels, 2)}
            )
        info["chemical_shift_displacement"] = shifts
        spread = [abs(s["readout_shift_pixels"]) for s in shifts]
        if len(peaks) > 1 and max(spread) > 1.0:
            worst = shifts[int(np.argmax(spread))]
            warnings.append(
                _finding(
                    "sequence.parameters",
                    f"{worst['name']} is shifted by "
                    f"{worst['readout_shift_pixels']:+.1f} pixels along the "
                    "readout (chemical-shift displacement); images of all "
                    "peaks overlap with offsets",
                    "for metabolite images use spsp_epi, csi or epsi_mge; "
                    "or raise the readout bandwidth",
                )
            )
    return info, warnings, errors


def _phantom_extent(study: Study) -> Optional[Dict[str, Any]]:
    phantom = study.phantom
    positions = getattr(phantom, "positions", None)
    if positions is None:
        return None
    mask = np.asarray(phantom.mask, dtype=bool).ravel()
    if not mask.any():
        return None
    active = np.asarray(positions)[mask]
    low, high = active.min(axis=0), active.max(axis=0)
    fov = np.asarray(getattr(phantom, "fov", ()), float).ravel()
    shape = np.asarray(getattr(phantom, "shape", ()), float).ravel()
    if fov.size == shape.size and fov.size:
        resolution = fov / np.maximum(shape, 1)
    else:
        resolution = np.asarray(getattr(phantom, "resolution", ()), float).ravel()
    resolution = np.pad(resolution, (0, max(0, 3 - resolution.size)))[:3]
    return {
        "signal_min_m": low,
        "signal_max_m": high,
        "voxel_size_m": resolution,
        "active_positions": active,
    }


def _geometry_findings(study: Study) -> Tuple[Dict[str, Any], List]:
    info: Dict[str, Any] = {}
    warnings: List[Dict[str, Any]] = []
    extent = _phantom_extent(study)
    if extent is None:
        return info, warnings
    low, high = extent["signal_min_m"], extent["signal_max_m"]
    info["phantom_signal_extent_mm"] = {
        axis: [round(float(lo) * 1e3, 2), round(float(hi) * 1e3, 2)]
        for axis, lo, hi in zip("xyz", low, high)
    }
    info["phantom_voxel_size_mm"] = [
        round(float(v) * 1e3, 3) for v in extent["voxel_size_m"]
    ]
    parameters = ((study.sequence_design or {}).get("parameters")) or {}
    definitions = study.definitions
    key = study.sequence_key
    active = extent["active_positions"]

    # Slice: z by default; slice_fid may choose another axis.
    thickness = parameters.get("slice_thickness_m", definitions.get("SliceThickness"))
    offset = parameters.get("slice_offset_m", definitions.get("SliceOffset", 0.0))
    axis_code = str(parameters.get("slice_axis", "+z")).lower()
    is_3d = (
        isinstance(parameters.get("fov_m"), (list, tuple))
        and len(parameters.get("fov_m")) == 3
    )
    if key == "press":
        size = parameters.get("voxel_size_m") or [0.02, 0.02, 0.02]
        centre = parameters.get("voxel_offset_m") or [0.0, 0.0, 0.0]
        inside = np.all(
            np.abs(active - np.asarray(centre, float)) <= np.asarray(size, float) / 2,
            axis=1,
        )
        info["press_voxel_active_phantom_voxels"] = int(inside.sum())
        if not inside.any():
            warnings.append(
                _finding(
                    "sequence.parameters.voxel_offset_m",
                    "the PRESS voxel contains no phantom signal",
                    "move voxel_offset_m onto the object",
                )
            )
    elif thickness and not is_3d and key not in {"bssfp"}:
        axis = "xyz".index(axis_code[-1]) if axis_code[-1] in "xyz" else 2
        sign = -1.0 if axis_code.startswith("-") else 1.0
        coordinate = sign * active[:, axis]
        # A phantom voxel counts when any part of it lies in the slab.
        voxel_half = float(extent["voxel_size_m"][axis]) / 2
        inside = (
            np.abs(coordinate - float(offset or 0.0))
            < float(thickness) / 2 + voxel_half
        )
        info["slice"] = {
            "axis": axis_code,
            "thickness_mm": round(float(thickness) * 1e3, 3),
            "offset_mm": round(float(offset or 0.0) * 1e3, 3),
            "active_phantom_voxels_in_slice": int(inside.sum()),
        }
        voxel_along = float(extent["voxel_size_m"][axis])
        if not inside.any():
            warnings.append(
                _finding(
                    "sequence.parameters.slice_offset_m",
                    "the slice contains no phantom signal",
                    f"the object spans {low[axis] * 1e3:.1f} to "
                    f"{high[axis] * 1e3:.1f} mm along {'xyz'[axis]}",
                )
            )
        elif voxel_along > 0 and float(thickness) < 2 * voxel_along:
            warnings.append(
                _finding(
                    "phantom",
                    f"the slice ({float(thickness) * 1e3:.2f} mm) is thinner than "
                    f"two phantom voxels ({voxel_along * 1e3:.2f} mm): the slice "
                    "profile is sampled by one or two voxel layers",
                    "use a finer phantom matrix along the slice axis",
                )
            )

    fov = parameters.get("fov_m", definitions.get("FOV"))
    matrix = parameters.get("matrix", definitions.get("MatrixSize"))
    if isinstance(fov, (list, tuple)) and len(fov) >= 2:
        offsets = [
            float(
                parameters.get("read_offset_m", definitions.get("ReadOffset", 0.0))
                or 0.0
            ),
            float(
                parameters.get("phase_offset_m", definitions.get("PhaseOffset", 0.0))
                or 0.0
            ),
        ]
        if len(fov) == 3:
            offsets.append(0.0)
        names = ("read (x)", "phase (y)", "partition (z)")
        info["fov_mm"] = [round(float(f) * 1e3, 2) for f in fov]
        for axis, (size, centre) in enumerate(zip(fov, offsets)):
            half = float(size) / 2
            outside = (low[axis] < centre - half - 1e-9) or (
                high[axis] > centre + half + 1e-9
            )
            if outside:
                fold = (
                    "folds back (aliasing)"
                    if axis
                    else "is cut off by the readout filter"
                )
                warnings.append(
                    _finding(
                        "sequence.parameters.fov_m",
                        f"the object spans {low[axis] * 1e3:.1f} to "
                        f"{high[axis] * 1e3:.1f} mm along {names[axis]}, the FOV "
                        f"{(centre - half) * 1e3:.1f} to {(centre + half) * 1e3:.1f} mm: "
                        f"signal outside {fold}",
                        "enlarge the FOV or move the offset",
                    )
                )
        if isinstance(matrix, (list, tuple)) and len(matrix) >= 2:
            imaging_voxel = [float(f) / float(n) for f, n in zip(fov, matrix) if n]
            info["imaging_voxel_size_mm"] = [round(v * 1e3, 3) for v in imaging_voxel]
            for axis, size in enumerate(imaging_voxel[:3]):
                phantom_voxel = float(extent["voxel_size_m"][axis])
                if phantom_voxel > 0 and phantom_voxel > size * 1.01:
                    warnings.append(
                        _finding(
                            "phantom.shape",
                            f"phantom voxels ({phantom_voxel * 1e3:.2f} mm) are "
                            f"coarser than the imaging voxels ({size * 1e3:.2f} mm) "
                            f"along {names[axis]}: images look blocky and the "
                            "encoding of edges is wrong",
                            "use at least as many phantom voxels as matrix "
                            "points across the same FOV (2× is better)",
                        )
                    )
                    break
            covered = [
                (float(high[axis] - low[axis]) + float(extent["voxel_size_m"][axis]))
                / size
                for axis, size in enumerate(imaging_voxel[:2])
            ]
            info["object_width_imaging_pixels"] = [round(c, 1) for c in covered]
            if min(covered) < (2 if key in _FID_SEQUENCES else 4):
                warnings.append(
                    _finding(
                        "sequence.parameters.fov_m",
                        f"the object covers only {covered[0]:.1f} × "
                        f"{covered[1]:.1f} imaging pixels (read × phase): the "
                        "FOV is much larger than the phantom",
                        "shrink fov_m to the object (with a margin) or raise "
                        "the matrix",
                    )
                )
    return info, warnings


def _rf_flips(study: Study) -> List[Tuple[float, float, float]]:
    """(start_s, on-carrier flip in degrees, carrier offset Hz) per RF event."""
    flips = []
    for event in study.program.rf_events:
        area = abs(complex(np.sum(event.samples_hz))) * event.raster_s
        flips.append(
            (float(event.start_s), 360.0 * area, float(event.frequency_offset_hz))
        )
    return flips


# Initial Mz above this multiple of thermal equilibrium counts as hyperpolarized.
# Every spectral phantom carries initial Mz maps (ones when thermal), and a
# field or nucleus change rescales them by a modest thermal-polarization ratio.
HYPERPOLARIZED_MZ_FACTOR = 2.0


def _hyperpolarized(study: Study) -> bool:
    """HP: X-nucleus injections (dynamic phantoms) or initial Mz above thermal."""
    maps = getattr(study.phantom, "initial_mz_maps", None) or {}
    for values in maps.values():
        values = np.asarray(values)
        if values.size and float(np.max(values)) > HYPERPOLARIZED_MZ_FACTOR:
            return True
    return study.dynamic and study.nucleus != "H1"


def _hp_budget(study: Study, peaks) -> Optional[Dict[str, Any]]:
    """Mz left after the excitation train per carrier (cos product)."""
    if not _hyperpolarized(study) or study.sequence_key in _STEADY_STATE:
        return None
    flips = _rf_flips(study)
    excitations = [f for f in flips if 0.5 < f[1] < 150.0]
    if not excitations:
        return None
    hz_per_ppm = _hz_per_ppm(study)
    groups: Dict[float, List[float]] = {}
    for _, flip, offset in excitations:
        groups.setdefault(round(offset, 0), []).append(flip)
    per_carrier = []
    for offset, values in sorted(groups.items()):
        cosines = np.abs(np.cos(np.radians(values)))
        remaining = float(np.prod(cosines))
        before_last = float(np.prod(cosines[:-1])) if len(values) > 1 else 1.0
        ppm = study.sequence_reference_ppm + offset / hz_per_ppm
        nearest = min(peaks, key=lambda p: abs(p["ppm"] - ppm), default=None)
        item = {
            "carrier_ppm": round(ppm, 3),
            "excitations": len(values),
            "mean_flip_deg": round(float(np.mean(values)), 2),
            "mz_left_fraction": round(remaining, 4),
            "mz_at_last_excitation_fraction": round(before_last, 4),
        }
        if nearest is not None and abs(nearest["ppm"] - ppm) < 1.0:
            item["metabolite"] = nearest["name"]
        per_carrier.append(item)
    return {
        "note": "Product of cos(flip) of all excitations on each carrier "
        "frequency; ignores T1 decay, inflow and conversion, which a "
        "simulation includes.",
        "per_carrier": per_carrier,
    }


def _fraction_at_last_readout(summary, courses, last_s: float) -> None:
    """Replace the preview's end fraction by the fraction at the last readout.

    curve_summary measures ``end_fraction_of_peak`` at the end of the
    phantom's preview window, which can be minutes after the acquisition.
    """
    pools = summary.get("kidney_pools_signal") or {}
    times = np.asarray(courses["times_s"], dtype=float)
    for name, value in pools.items():
        value.pop("end_fraction_of_peak", None)
        if "peak_time_s" not in value:
            continue
        curve = np.asarray(courses["kidney_pools"][name], dtype=float)
        peak = float(curve[int(np.argmax(curve))])
        at_last = float(np.interp(last_s, times, curve))
        value["fraction_of_peak_at_last_readout"] = round(at_last / peak, 3)


def _bolus_timing(study: Study) -> Tuple[Optional[Dict[str, Any]], List]:
    phantom = study.phantom
    warnings: List[Dict[str, Any]] = []
    if not hasattr(phantom, "organ_bolus_curves") or not hasattr(
        phantom, "preview_time_bounds_s"
    ):
        return None, warnings
    try:
        courses = mouse.organ_time_courses(phantom, n_times=240)
        summary = mouse.curve_summary(courses)
    except Exception:  # preview curves are optional
        return None, warnings
    duration = float(study.program.duration_s)
    adcs = study.program.adc_events
    first = float(adcs[0].start_s) if adcs else 0.0
    last = float(adcs[-1].end_s) if adcs else duration
    _fraction_at_last_readout(summary, courses, last)
    info = {
        "acquisition_window_s": [round(first, 2), round(last, 2)],
        "kidney_pools_signal": summary.get("kidney_pools_signal"),
        "organ_peaks_s": {
            name: value.get("peak_time_s")
            for name, value in summary.get("organs_mM", {}).items()
            if value.get("peak_time_s") is not None
        },
    }
    pools = summary.get("kidney_pools_signal") or {}
    for name, value in pools.items():
        peak_time = value.get("peak_time_s")
        if peak_time is None:
            continue
        if peak_time > last:
            warnings.append(
                _finding(
                    "sequence",
                    f"{name} in the kidney cortex peaks at {peak_time:g} s, "
                    f"after the last readout at {last:.1f} s",
                    "add frames or lengthen frame_time_s / repetitions",
                )
            )
        elif peak_time < first:
            warnings.append(
                _finding(
                    "phantom.injection_start_s",
                    f"{name} in the kidney cortex peaks at {peak_time:g} s, "
                    f"before the first readout at {first:.1f} s",
                    "start the injection later or the acquisition earlier",
                )
            )
    return info, warnings


def estimate_runtime(study: Study, simulation_timestep_s=DEFAULT_TIMESTEP_S):
    """Compile the program and scale its interval count by voxels and pools."""
    from ..sequence.compiler import SequenceCompiler

    started = time.perf_counter()
    compiled = SequenceCompiler().compile(
        study.program, simulation_timestep_s=simulation_timestep_s
    )
    compile_s = time.perf_counter() - started
    phantom = study.phantom
    active = int(getattr(phantom, "n_active", np.prod(getattr(phantom, "shape", (1,)))))
    pools = len(getattr(phantom, "species", ())) or 1
    units = float(compiled.n_intervals) * active * pools
    rate = DYNAMIC_NS_PER_UNIT if study.dynamic else STATIC_NS_PER_UNIT
    seconds = FIXED_OVERHEAD_S + compile_s + units * rate * 1e-9
    return {
        "estimated_s": round(seconds, 1),
        "intervals": int(compiled.n_intervals),
        "active_voxels": active,
        "pools": pools,
        "simulation_timestep_s": simulation_timestep_s,
        "note": "rough estimate (factor ~2) for this machine with all cores",
    }


def check_study(
    phantom_source, sequence_source, simulation_timestep_s=DEFAULT_TIMESTEP_S
):
    """Does this sequence suit this phantom?  ``{ok, errors, warnings, ...}``.

    ``ok`` is false when the pair cannot be simulated or would give
    meaningless results (wrong nucleus or field). Warnings name what will
    look wrong (aliasing, empty slice, FOV too small, coarse phantom,
    chemical-shift displacement, depleted hyperpolarization, bolus outside
    the acquisition window).
    """
    try:
        study = build_study(phantom_source, sequence_source)
    except StudyError as error:
        return {"ok": False, "errors": error.errors, "warnings": []}
    return _check_built(study, simulation_timestep_s)


def _check_built(study: Study, simulation_timestep_s=DEFAULT_TIMESTEP_S):
    errors = list(study.errors)
    warnings = list(study.warnings)
    summary = study.sequence_summary
    report: Dict[str, Any] = {
        "phantom": {
            **study.phantom_source,
            "nucleus": study.nucleus,
            "field_strength_t": study.field_strength_t,
            "shape": list(getattr(study.phantom, "shape", ())),
            "fov_mm": [
                round(float(v) * 1e3, 2) for v in getattr(study.phantom, "fov", ())
            ],
            "active_voxels": int(getattr(study.phantom, "n_active", 0)),
            "dynamic": study.dynamic,
            "hyperpolarized": _hyperpolarized(study),
            "motion_active": bool(getattr(study.phantom, "motion", None) is not None),
            "dce_enabled": bool(
                getattr(study.phantom, "contrast_relaxation", None) is not None
            ),
        },
        "sequence": {
            **study.sequence_source,
            "duration_s": summary.get("duration_s"),
            "rf_pulses": summary.get("rf_pulses"),
            "adc_readouts": summary.get("adc_readouts"),
            "sequence_reference_ppm": study.sequence_reference_ppm,
        },
    }
    peaks = phantom_peaks(study)
    if peaks:
        report["peaks"] = peaks
    bandwidth, more_warnings, more_errors = _bandwidth_findings(study, peaks)
    warnings.extend(more_warnings)
    errors.extend(more_errors)
    if bandwidth:
        report["receiver"] = bandwidth
    geometry, more_warnings = _geometry_findings(study)
    warnings.extend(more_warnings)
    if geometry:
        report["geometry"] = geometry
    if study.sequence_key == "spsp_epi" and peaks:
        targets = ((study.sequence_design or {}).get("parameters") or {}).get(
            "metabolites"
        ) or []
        names = {p["name"].lower() for p in peaks}
        for index, item in enumerate(targets):
            name = str(item.get("name", ""))
            if item.get("excite", True) and not any(
                name.lower() in n or n in name.lower() for n in names
            ):
                warnings.append(
                    _finding(
                        f"sequence.parameters.metabolites[{index}]",
                        f"{name} is excited but the phantom has no such pool; "
                        "its frames will show only leakage from other peaks",
                    )
                )
    budget = _hp_budget(study, peaks)
    if budget:
        report["hyperpolarization_budget"] = budget
        for item in budget["per_carrier"]:
            if item["mz_at_last_excitation_fraction"] < 0.05:
                warnings.append(
                    _finding(
                        "sequence.parameters",
                        f"{item['excitations']} excitations of "
                        f"{item['mean_flip_deg']:g}° at "
                        f"{item.get('metabolite', str(item['carrier_ppm']) + ' ppm')} "
                        "leave only "
                        f"{item['mz_at_last_excitation_fraction'] * 100:.1f} % of "
                        "the hyperpolarized magnetization for the last one",
                        "lower the flip angle or the number of excitations",
                    )
                )
    timing, more_warnings = _bolus_timing(study)
    warnings.extend(more_warnings)
    if timing:
        report["bolus_timing"] = timing

    # Diffusion SE-EPI and FAIR ASL study checks.
    lowered_defs = {str(k).lower(): v for k, v in dict(study.definitions or {}).items()}
    from ..motion import coerce_motion

    phantom_motion = coerce_motion(getattr(study.phantom, "motion", None))
    if "diffusionbvalues" in lowered_defs or study.sequence_key == "diffusion_epi":
        if phantom_motion is None or phantom_motion.diffusion is None:
            warnings.append(
                _finding(
                    "phantom",
                    "diffusion sequence on a phantom without DiffusionMotion: "
                    "diffusion attenuation will be zero (measured ADC ≈ 0)",
                    "set per-shape diffusion (mode 'isotropic' or 'anisotropic') "
                    "or start from the h1_diffusion_dti_vials example",
                )
            )
        tr_s = lowered_defs.get("repetitiontime")
        if tr_s is not None and float(tr_s) < 1.0:
            warnings.append(
                _finding(
                    "sequence.parameters.repetition_time_s",
                    f"TR {float(tr_s) * 1e3:.0f} ms is short for DWI: residual "
                    "magnetization across b-values biases ADC",
                    "increase repetition_time_s to >= 2.0 s",
                )
            )
    if "aslimagetypes" in lowered_defs or study.sequence_key == "fair_asl":
        has_vel = (
            phantom_motion is not None
            and phantom_motion.velocity is not None
            and phantom_motion.velocity.has_nonzero_motion
        )
        if not has_vel:
            warnings.append(
                _finding(
                    "phantom",
                    "FAIR ASL sequence on a phantom without VelocityFieldMotion: "
                    "control − label difference will be ~0",
                    "configure per-shape flow / fluid_fraction or start from the "
                    "h1_perfusion_asl_chamber example",
                )
            )
        ph_shape = tuple(getattr(study.phantom, "shape", ()))
        if len(ph_shape) < 3 or ph_shape[2] <= 1:
            warnings.append(
                _finding(
                    "phantom.shape",
                    "FAIR ASL requires a 3D phantom along the slice axis so "
                    "labelled fluid can flow into the imaging slice",
                    "use shape[2] >= 16 spanning the inversion slab",
                )
            )
    try:
        from ..sequence.rf_aliasing import analyze_rf_aliasing

        rf_alias = analyze_rf_aliasing(
            study.program,
            study.phantom,
            simulation_timestep_s,
            field_strength_t=study.field_strength_t,
            nucleus=study.nucleus,
            sequence_reference_ppm=study.sequence_reference_ppm,
        )
    except Exception:  # noqa: BLE001 - optional check
        rf_alias = None
    if rf_alias is not None:
        report["rf_aliasing"] = rf_alias.to_metadata()
        if rf_alias.has_aliasing:
            rec_us = (
                rf_alias.recommended_timestep_s * 1e6
                if rf_alias.recommended_timestep_s is not None
                else None
            )
            advice = (
                f"reduce simulation_timestep_s to <= {rec_us:g} us "
                "(auto-refined at runtime when rf_aliasing='auto')"
                if rec_us is not None
                else "reduce simulation_timestep_s"
            )
            warnings.append(_finding("simulation_timestep_s", rf_alias.summary, advice))
    if not errors:
        try:
            runtime = estimate_runtime(study, simulation_timestep_s)
        except Exception as error:  # noqa: BLE001 - report, do not fail the check
            warnings.append(_finding("sequence", f"runtime estimate failed: {error}"))
        else:
            report["runtime"] = runtime
            if runtime["estimated_s"] > 600:
                warnings.append(
                    _finding(
                        "phantom.shape",
                        f"the simulation would take about "
                        f"{runtime['estimated_s'] / 60:.0f} min",
                        "reduce the phantom matrix (or simulation_fov_m), the "
                        "repetitions or the matrix of the sequence",
                    )
                )
    return {"ok": not errors, "errors": errors, "warnings": warnings, **report}


# --------------------------------------------------------------------------
# Simulation jobs
# --------------------------------------------------------------------------


@dataclass
class SimulationJob:
    id: str
    output_path: Path
    estimate_s: Optional[float]
    kind: str = "simulation"
    status: str = "starting"
    done: int = 0
    total: int = 0
    message: str = ""
    started: float = field(default_factory=time.time)
    finished: Optional[float] = None
    summary: Optional[Dict[str, Any]] = None
    png_path: Optional[Path] = None
    error: Optional[str] = None
    cancel: threading.Event = field(default_factory=threading.Event)
    thread: Optional[threading.Thread] = None

    def as_dict(self) -> Dict[str, Any]:
        elapsed = (self.finished or time.time()) - self.started
        item: Dict[str, Any] = {
            "job_id": self.id,
            "kind": self.kind,
            "status": self.status,
            "elapsed_s": round(elapsed, 1),
        }
        if self.status in {"starting", "running"}:
            fraction = self.done / self.total if self.total else 0.0
            item["progress"] = round(fraction, 3)
            if fraction > 0.02:
                item["eta_s"] = round(elapsed * (1 - fraction) / fraction, 1)
            elif self.estimate_s:
                item["eta_s"] = round(max(self.estimate_s - elapsed, 0.0), 1)
            if self.message:
                item["message"] = self.message
        if self.status == "done":
            item["result_path"] = str(self.output_path)
            if self.png_path is not None:
                item["png_path"] = str(self.png_path)
            item["summary"] = self.summary
        if self.error:
            item["error"] = self.error
        return item


JOBS: "OrderedDict[str, SimulationJob]" = OrderedDict()
MAX_JOBS = 20
_JOBS_LOCK = threading.Lock()


def simulate_built(
    study: Study,
    options: Mapping[str, Any],
    *,
    progress: Optional[Callable[[int, int], None]] = None,
    cancel: Optional[Callable[[], bool]] = None,
    status: Optional[Callable[[str], None]] = None,
):
    """Simulate a built study as the GUI does: the result and notes.

    Adds receiver metadata and, with ``options["snr"]``, receiver noise.
    """
    from ..sequence.receiver import (
        ReceiverNoise,
        apply_receiver_noise,
        receiver_acquisition_metadata,
    )
    from ..simulator import BlochSimulator

    simulator = BlochSimulator()
    kwargs: Dict[str, Any] = {
        "signal_weighting": "voxel",
        "progress_callback": progress,
        "cancel_callback": cancel,
        "status_callback": status,
        "simulation_timestep_s": options.get(
            "simulation_timestep_s", DEFAULT_TIMESTEP_S
        ),
        "spoiler_mode": options.get("spoiler_mode", "ideal"),
    }
    spin_sampling_opt = options.get("spin_sampling")
    if spin_sampling_opt is not None:
        from ..sequence.spin_sampling import SpinSampling

        kwargs["spin_sampling"] = SpinSampling(
            tuple(int(v) for v in spin_sampling_opt), method="stratified"
        )
    if (
        options.get("motion_timestep_s") is not None
        or options.get("motion_seed") is not None
    ):
        from ..motion import MovingSpinConfig

        kwargs["motion_config"] = MovingSpinConfig(
            motion_timestep_s=float(options.get("motion_timestep_s") or 1e-3),
            seed=int(options.get("motion_seed", 42)),
            return_particle_snapshots=False,
        )
    if options.get("sequence_kernel") is not None:
        kwargs["sequence_kernel"] = str(options["sequence_kernel"])
    if study.spectral:
        kwargs.update(
            field_strength_t=study.field_strength_t,
            nucleus=study.nucleus,
            sequence_reference_ppm=study.sequence_reference_ppm,
        )
    if study.dynamic:
        run = simulator.simulate_dynamic_sequence
    elif study.spectral:
        run = simulator.simulate_spectral_sequence
    else:
        run = simulator.simulate_sequence
    result = run(study.program, study.phantom, **kwargs)
    result.metadata["receiver_acquisition"] = receiver_acquisition_metadata(
        study.program,
        nucleus=study.nucleus,
        field_strength_t=study.field_strength_t,
        phantom=study.phantom,
        signal_weighting="voxel",
    )
    notes = []
    if options.get("snr"):
        try:
            noise = ReceiverNoise(
                mode="relative",
                snr=float(options["snr"]),
                seed=int(options.get("noise_seed", 0)),
            )
            result = apply_receiver_noise(result, noise)
        except ValueError as error:
            notes.append(f"noise not added: {error}")
    return result, notes


def study_sidecar_path(result_path: Path) -> Path:
    return result_path.with_name(result_path.name[: -len(".nc")] + STUDY_SUFFIX)


def save_result(result, study: Study, path: Path, options, summary) -> None:
    """Save a result as NetCDF with its ``.study.json`` sidecar."""
    path.parent.mkdir(parents=True, exist_ok=True)
    result.save(path)
    sidecar = {
        "phantom": study.phantom_source,
        "phantom_design": study.phantom_design,
        "sequence": study.sequence_source,
        "sequence_design": study.sequence_design,
        "options": dict(options),
        "summary": summary,
    }
    study_sidecar_path(path).write_text(
        json.dumps(sequences._json_ready(sidecar), indent=1), encoding="utf-8"
    )


def _run_job(job: SimulationJob, work: Callable[[SimulationJob], Dict[str, Any]]):
    try:
        job.status = "running"
        summary = work(job)
        if job.cancel.is_set():
            job.status = "cancelled"
            return
        job.summary = summary
        job.status = "done"
    except Exception as error:  # noqa: BLE001 - the job reports it
        if job.cancel.is_set():
            job.status = "cancelled"
        else:
            job.status = "failed"
            job.error = f"{type(error).__name__}: {error}"
    finally:
        job.finished = time.time()


def launch_job(
    output_path: Path,
    work: Callable[[SimulationJob], Dict[str, Any]],
    *,
    kind: str = "simulation",
    estimate_s: Optional[float] = None,
) -> SimulationJob:
    """Run ``work(job)`` in a background thread; one job at a time."""
    with _JOBS_LOCK:
        running = [j for j in JOBS.values() if j.status in {"starting", "running"}]
        if running:
            raise ValueError(
                f"{running[0].kind} job {running[0].id} is still running; wait "
                "for it (simulation_status) or cancel it first"
            )
        job = SimulationJob(
            id=uuid.uuid4().hex[:8],
            output_path=output_path,
            estimate_s=estimate_s,
            kind=kind,
        )
        JOBS[job.id] = job
        while len(JOBS) > MAX_JOBS:
            JOBS.popitem(last=False)
    job.thread = threading.Thread(target=_run_job, args=(job, work), daemon=True)
    job.thread.start()
    return job


def check_simulation_options(
    spoiler_mode,
    simulation_timestep_s,
    snr,
    *,
    spin_sampling=None,
    motion_timestep_s=None,
    sequence_kernel=None,
) -> None:
    if spoiler_mode not in {"ideal", "physical"}:
        raise ValueError("spoiler_mode must be 'ideal' or 'physical'")
    if not (simulation_timestep_s > 0 and simulation_timestep_s <= 1e-3):
        raise ValueError("simulation_timestep_s must be in (0, 1 ms]")
    if snr is not None and not snr > 0:
        raise ValueError("snr must be positive")
    if spin_sampling is not None:
        if len(spin_sampling) != 3 or any(
            int(v) < 1 or int(v) > 64 for v in spin_sampling
        ):
            raise ValueError(
                "spin_sampling must be three integers [nx, ny, nz] in 1..64"
            )
    if motion_timestep_s is not None and not (0 < float(motion_timestep_s) <= 0.1):
        raise ValueError("motion_timestep_s must be in (0, 0.1 s]")
    if sequence_kernel is not None and str(sequence_kernel) not in {
        "production",
        "metal",
        "cpu_fast",
        "numpy",
        "reference",
    }:
        raise ValueError(
            "sequence_kernel must be one of production, metal, cpu_fast, numpy, reference"
        )


def start_simulation(
    study: Study,
    output_path: Path,
    *,
    simulation_timestep_s: float = DEFAULT_TIMESTEP_S,
    spoiler_mode: str = "ideal",
    snr: Optional[float] = None,
    noise_seed: int = 0,
    estimate_s: Optional[float] = None,
    spin_sampling=None,
    motion_timestep_s: Optional[float] = None,
    motion_seed: Optional[int] = None,
    sequence_kernel: Optional[str] = None,
) -> SimulationJob:
    """Run ``study`` in a background thread; returns the job at once."""
    check_simulation_options(
        spoiler_mode,
        simulation_timestep_s,
        snr,
        spin_sampling=spin_sampling,
        motion_timestep_s=motion_timestep_s,
        sequence_kernel=sequence_kernel,
    )
    options = {
        "simulation_timestep_s": float(simulation_timestep_s),
        "spoiler_mode": spoiler_mode,
        "snr": snr,
        "noise_seed": int(noise_seed),
    }
    if spin_sampling is not None:
        options["spin_sampling"] = [int(v) for v in spin_sampling]
    if motion_timestep_s is not None:
        options["motion_timestep_s"] = float(motion_timestep_s)
    if motion_seed is not None:
        options["motion_seed"] = int(motion_seed)
    if sequence_kernel is not None:
        options["sequence_kernel"] = str(sequence_kernel)

    def work(job: SimulationJob) -> Dict[str, Any]:
        def progress(done, total):
            job.done, job.total = int(done), int(total)

        def status(message):
            job.message = str(message)

        started = time.perf_counter()
        result, notes = simulate_built(
            study, options, progress=progress, cancel=job.cancel.is_set, status=status
        )
        runtime = time.perf_counter() - started
        if job.cancel.is_set():
            return {}
        job.message = "saving"
        summary = summarize_result(result, study)
        summary["runtime_s"] = round(runtime, 2)
        if notes:
            summary["notes"] = notes
        save_result(result, study, job.output_path, options, summary)
        return summary

    return launch_job(output_path, work, estimate_s=estimate_s)


def get_job(job_id: str) -> SimulationJob:
    job = JOBS.get(job_id)
    if job is None:
        raise ValueError(f"no simulation job {job_id!r} (jobs end with the server)")
    return job


def wait_for(job: SimulationJob, wait_s: float) -> Dict[str, Any]:
    if job.thread is not None and wait_s > 0:
        job.thread.join(timeout=float(wait_s))
    return job.as_dict()


# --------------------------------------------------------------------------
# Result summary
# --------------------------------------------------------------------------


def _frequency_reference(dataset) -> Optional[Tuple[float, float]]:
    attrs = dict(dataset.attrs)
    try:
        metadata = json.loads(str(attrs.get("metadata_json") or "{}"))
    except ValueError:
        metadata = {}
    if not isinstance(metadata, dict):
        metadata = {}

    def value(*names):
        for source in (attrs, metadata):
            for name in names:
                if source.get(name) is not None:
                    return source[name]
        return None

    gamma = NUCLEUS_GAMMA_HZ_PER_T.get(str(value("nucleus")))
    try:
        field_t = float(value("field_strength_t", "field_strength"))
        reference = float(
            value("sequence_reference_ppm", "spectral_reference_ppm") or 0
        )
    except (TypeError, ValueError):
        return None
    if gamma is None or not field_t > 0:
        return None
    return gamma * field_t * 1e-6, reference


def _ppm_axis(dataset) -> Optional[np.ndarray]:
    reference = _frequency_reference(dataset)
    if reference is None or "spectral_frequency_hz" not in dataset.coords:
        return None
    hz_per_ppm, ppm0 = reference
    # Same convention as the Reconstruction Explorer.
    return (
        ppm0 - np.asarray(dataset.coords["spectral_frequency_hz"], float) / hz_per_ppm
    )


def _pool_labels(model) -> List[str]:
    return [str(name) for name in model.pool_names]


def _short_pool(name: str) -> str:
    return name.split(": ", 1)[-1]


def _csi_spectra(model, selections=None):
    """Summed |spectrum| over voxels, total and per pool."""
    total = model.display_values(
        model.select(model.spectrum_name(), selections or {}, coil_mode="sum")
    )
    total = total.reshape(-1, total.shape[-1]).sum(axis=0)
    pools = {}
    if model.spectrum_name(pool=True):
        for index, name in enumerate(_pool_labels(model)):
            data = model.display_values(
                model.select(
                    model.spectrum_name(pool=True),
                    selections or {},
                    pool_index=index,
                    coil_mode="sum",
                )
            )
            pools[name] = data.reshape(-1, data.shape[-1]).sum(axis=0)
    return total, pools


def _image(model, selections=None, pool_index=None) -> np.ndarray:
    name = model.image_name(pool=pool_index is not None)
    return model.display_values(
        model.select(name, selections or {}, pool_index=pool_index)
    )


def _image_stats(values: np.ndarray) -> Dict[str, float]:
    values = np.asarray(values, float)
    peak = float(values.max()) if values.size else 0.0
    support = values >= 0.2 * peak if peak > 0 else np.zeros(values.shape, bool)
    return {
        "max": _round(peak),
        "mean_in_object": _round(values[support].mean()) if support.any() else 0.0,
        "object_pixels": int(support.sum()),
    }


def _time_course(model, limit: int = 120) -> Optional[List[Dict[str, Any]]]:
    repetition = next(
        (item for item in model.outer_dimensions if item.name == "repetition"), None
    )
    if repetition is None or model.kind not in {"cartesian_2d", "spiral_2d", "csi"}:
        return None
    times = model.outer_dimension_times_s("repetition")
    labels = model.repetition_metabolites
    values = list(repetition.values)
    step = max(1, int(np.ceil(len(values) / limit)))
    course = []
    for index in range(0, len(values), step):
        selection = {"repetition": values[index]}
        if model.kind == "csi":
            total, _ = _csi_spectra(model, selection)
            signal = float(total.max())
        else:
            signal = float(_image(model, selection).sum())
        item = {"repetition": values[index], "signal_sum": _round(signal)}
        if times is not None:
            item["t_s"] = round(float(times[index]), 3)
        if labels and index < len(labels) and labels[index]:
            item["metabolite"] = labels[index]
        course.append(item)
    return course


def summarize_result_dataset(dataset) -> Dict[str, Any]:
    """Reconstruction kind, dimensions, signal per pool, images or spectra."""
    from ..sequence.reconstruction import SequenceReconstructionModel

    model = SequenceReconstructionModel(dataset)
    ds = model.dataset
    summary: Dict[str, Any] = {
        "reconstruction": model.kind,
        "adc_samples": int(ds.sizes.get("adc", 0)),
        "pools": [_short_pool(name) for name in _pool_labels(model)],
        "outer_dimensions": {
            item.name: len(item.values) for item in model.outer_dimensions
        },
    }
    if "signal" in ds:
        summary["max_abs_signal"] = _round(np.abs(np.asarray(ds["signal"])).max())
    if "species_signal" in ds and model.pool_names:
        values = np.abs(np.asarray(ds["species_signal"]))
        summary["max_abs_signal_per_pool"] = {
            _short_pool(name): _round(values[i].max())
            for i, name in enumerate(_pool_labels(model))
        }
    if model.kind == "csi":
        axis = _ppm_axis(ds)
        total, pools = _csi_spectra(model)
        summary["spatial_matrix"] = [
            int(ds.sizes.get("phase_y", 1)),
            int(ds.sizes.get("phase_x", 1)),
        ]
        summary["spectral_points"] = int(ds.sizes.get("spectral_point", 0))
        if axis is not None:
            peaks = []
            for name, spectrum in pools.items():
                i = int(np.argmax(spectrum))
                peaks.append(
                    {
                        "pool": _short_pool(name),
                        "peak_ppm": round(float(axis[i]), 3),
                        "peak_height": _round(spectrum[i]),
                    }
                )
            if peaks:
                summary["spectral_peaks"] = peaks
            summary["ppm_window"] = [
                round(float(axis.min()), 3),
                round(float(axis.max()), 3),
            ]
    elif model.kind in {"cartesian_2d", "spiral_2d"} and "repetition" in {
        item.name for item in model.outer_dimensions
    }:
        course = _time_course(model, limit=10_000) or []
        groups: Dict[str, List[Dict[str, Any]]] = {}
        for item in course:
            groups.setdefault(item.get("metabolite", "signal"), []).append(item)
        peaks = {}
        for name, items in groups.items():
            best = max(items, key=lambda item: item["signal_sum"])
            image = _image(model, {"repetition": best["repetition"]})
            peaks[name] = {
                "peak_repetition": best["repetition"],
                "peak_t_s": best.get("t_s"),
                "peak_signal_sum": best["signal_sum"],
                "frames": len(items),
                "peak_frame": _image_stats(image),
            }
        summary["image_shape"] = list(_image(model).shape)
        summary["per_metabolite"] = peaks
    elif model.kind in {"cartesian_2d", "spiral_2d"}:
        first = _image(model)
        summary["image_shape"] = list(first.shape)
        summary["image"] = _image_stats(first)
        if model.has_pool_data() and len(model.pool_names) > 1:
            summary["image_per_pool"] = {
                _short_pool(name): _image_stats(_image(model, pool_index=i))
                for i, name in enumerate(_pool_labels(model))
            }
    elif model.kind in {"cartesian_3d", "radial_3d"}:
        volume, fov = model.scanner_volume(model.select(model.image_name()))
        volume = np.abs(volume)
        summary["volume_shape_xyz"] = list(volume.shape)
        summary["fov_mm"] = [round(float(f) * 1e3, 2) for f in fov]
        summary["image"] = _image_stats(volume)
    course = _time_course(model)
    if course:
        summary["time_course"] = course
    if model.repetition_metabolites:
        summary["repetition_metabolites"] = sorted(
            {label for label in model.repetition_metabolites if label}
        )
    return summary


def summarize_result(result, study: Optional[Study] = None) -> Dict[str, Any]:
    summary = summarize_result_dataset(result.to_xarray())
    if study is not None and study.sequence_key:
        summary["sequence"] = study.sequence_key
    return summary


def load_result_dataset(path: Path):
    from ..sequence.reconstruction import load_reconstruction_dataset

    return load_reconstruction_dataset(path)


# --------------------------------------------------------------------------
# Pictures
# --------------------------------------------------------------------------

_COLOURS = ["#2a6fdb", "#e0612b", "#2b9e5a", "#9b4fd1", "#c79a1e", "#d1457a"]


def _metabolite_colour(names: Sequence[str], name: str) -> str:
    ordered = list(dict.fromkeys(names))
    index = ordered.index(name) if name in ordered else 0
    return _COLOURS[index % len(_COLOURS)]


def _show(ax, image, title, cmap="gray", vmax=None):
    ax.imshow(
        np.asarray(image, float),
        cmap=cmap,
        origin="lower",
        interpolation="nearest",
        vmin=0 if vmax is not None else None,
        vmax=vmax,
    )
    ax.set_title(title, fontsize=9)
    ax.set_xticks([])
    ax.set_yticks([])


def _spectrum_axes(ax, axis, total, pools, title):
    x = axis if axis is not None else np.arange(total.size)
    order = np.argsort(x)
    ax.plot(x[order], total[order], color="black", lw=1.2, label="total")
    names = list(pools)
    for name, spectrum in pools.items():
        ax.plot(
            x[order],
            spectrum[order],
            lw=0.9,
            color=_metabolite_colour(names, name),
            label=_short_pool(name),
        )
        i = int(np.argmax(spectrum))
        if spectrum[i] > 0.05 * max(total.max(), 1e-30):
            ax.annotate(
                _short_pool(name),
                (x[i], spectrum[i]),
                textcoords="offset points",
                xytext=(0, 4),
                ha="center",
                fontsize=8,
            )
    if axis is not None:
        ax.set_xlabel("chemical shift (ppm)")
        ax.invert_xaxis()
    else:
        ax.set_xlabel("spectral point")
    ax.set_ylabel("|S| (a.u.)")
    ax.set_title(title, fontsize=9)
    ax.legend(fontsize=7, loc="upper right")


def render_result_png(dataset, title: str = "", repetition=None):
    """PNG bytes and a caption for a saved simulation result."""
    import io

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from ..sequence.reconstruction import SequenceReconstructionModel

    model = SequenceReconstructionModel(dataset)
    ds = model.dataset
    caption: Dict[str, Any] = {"reconstruction": model.kind}
    pools = _pool_labels(model)
    selections = {}
    if repetition is not None:
        selections["repetition"] = repetition

    if (
        model.kind == "csi"
        and ds.sizes.get("phase_x", 1) * ds.sizes.get("phase_y", 1) == 1
    ):
        # One voxel (slice FID, PRESS): FID and spectrum.
        fig, (ax_fid, ax_spec) = plt.subplots(1, 2, figsize=(11, 4))
        fid = np.asarray(model.select(model.image_name(), selections, coil_mode="sum"))
        fid = fid.reshape(-1)
        t = np.asarray(ds.coords.get("spectral_time_s", np.arange(fid.size)), float)
        ax_fid.plot(t * 1e3, fid.real, lw=0.8, label="real")
        ax_fid.plot(t * 1e3, np.abs(fid), lw=1.0, color="black", label="|S|")
        ax_fid.set_xlabel("time (ms)")
        ax_fid.set_title("FID", fontsize=9)
        ax_fid.legend(fontsize=7)
        total, pool_spectra = _csi_spectra(model, selections)
        _spectrum_axes(ax_spec, _ppm_axis(ds), total, pool_spectra, "spectrum")
    elif model.kind == "csi":
        total, pool_spectra = _csi_spectra(model, selections)
        maps = []
        if model.spectrum_name(pool=True):
            for index, name in enumerate(pools):
                data = model.display_values(
                    model.select(
                        model.spectrum_name(pool=True),
                        selections,
                        pool_index=index,
                        coil_mode="sum",
                    )
                )
                maps.append((_short_pool(name), data.sum(axis=-1)))
        else:
            data = model.display_values(
                model.select(model.spectrum_name(), selections, coil_mode="sum")
            )
            maps.append(("total", data.sum(axis=-1)))
        columns = min(len(maps), 4) + 1
        fig = plt.figure(figsize=(3.0 * columns + 2, 4))
        for i, (name, image) in enumerate(maps[:4]):
            _show(fig.add_subplot(1, columns, i + 1), image, f"{name} map", "magma")
        ax = fig.add_subplot(1, columns, columns)
        _spectrum_axes(ax, _ppm_axis(ds), total, pool_spectra, "summed spectrum")
        caption["maps"] = [name for name, _ in maps[:4]]
    elif model.kind in {"cartesian_2d", "spiral_2d"}:
        repetition_dim = next(
            (item for item in model.outer_dimensions if item.name == "repetition"),
            None,
        )
        others = [i for i in model.outer_dimensions if i.name != "repetition"]
        if repetition_dim is not None and repetition is None:
            values = list(repetition_dim.values)
            times = model.outer_dimension_times_s("repetition")
            course = _time_course(model, limit=len(values)) or []
            names = [c.get("metabolite", "signal") for c in course]
            groups: Dict[str, List[Dict[str, Any]]] = {}
            for item, name in zip(course, names):
                groups.setdefault(name, []).append(item)
            columns = 6
            rows = len(groups)
            fig = plt.figure(figsize=(2.1 * columns, 2.1 * rows + 3.0))
            grid = fig.add_gridspec(rows + 1, columns, height_ratios=[1] * rows + [1.3])
            for row, (name, items) in enumerate(groups.items()):
                sums = np.array([item["signal_sum"] for item in items])
                keep = (
                    np.flatnonzero(sums >= 0.05 * sums.max()) if sums.max() > 0 else []
                )
                lo, hi = (keep[0], keep[-1]) if len(keep) else (0, len(items) - 1)
                picks = sorted(
                    set(
                        int(round(v))
                        for v in np.linspace(lo, hi, min(columns, hi - lo + 1))
                    )
                )
                images = [
                    _image(model, {"repetition": items[k]["repetition"]}) for k in picks
                ]
                vmax = max(float(image.max()) for image in images) or 1.0
                for col, (k, image) in enumerate(zip(picks, images)):
                    ax = fig.add_subplot(grid[row, col])
                    ax.imshow(image, cmap="magma", origin="lower", vmin=0, vmax=vmax)
                    stamp = (
                        f"{items[k]['t_s']:.1f} s"
                        if "t_s" in items[k]
                        else f"#{items[k]['repetition']}"
                    )
                    ax.set_title(f"{name} {stamp}", fontsize=8)
                    ax.set_xticks([])
                    ax.set_yticks([])
            ax = fig.add_subplot(grid[rows, :])
            for name, items in groups.items():
                x = [p.get("t_s", p["repetition"]) for p in items]
                ax.plot(
                    x,
                    [p["signal_sum"] for p in items],
                    "o-",
                    ms=3,
                    color=_metabolite_colour(list(groups), name),
                    label=name,
                )
            ax.set_xlabel("time (s)" if times is not None else "repetition")
            ax.set_ylabel("Σ|image|")
            ax.legend(fontsize=7)
            caption["frames"] = len(values)
            caption["rows"] = list(groups)
            caption["note"] = (
                "each row: frames of one metabolite while its signal is above "
                "5 % of its peak, scaled to that row's brightest frame"
            )
        elif others and not selections:
            item = others[0]
            shown = list(item.values)[:12]
            columns = min(6, len(shown))
            rows = int(np.ceil(len(shown) / columns))
            fig = plt.figure(figsize=(2.4 * columns, 2.4 * rows))
            for k, value in enumerate(shown):
                ax = fig.add_subplot(rows, columns, k + 1)
                _show(ax, _image(model, {item.name: value}), f"{item.name} {value}")
            caption["dimension_shown"] = item.name
        else:
            panels = [("total", _image(model, selections))]
            if model.has_pool_data() and len(pools) > 1:
                panels += [
                    (_short_pool(name), _image(model, selections, pool_index=i))
                    for i, name in enumerate(pools[:4])
                ]
            fig = plt.figure(figsize=(3.2 * len(panels), 3.4))
            vmax = max(float(np.max(image)) for _, image in panels) or None
            for k, (name, image) in enumerate(panels):
                _show(fig.add_subplot(1, len(panels), k + 1), image, name, vmax=vmax)
            caption["panels"] = [name for name, _ in panels]
            caption["note"] = "all panels share one grey scale"
    elif model.kind in {"cartesian_3d", "radial_3d"}:
        volume, fov = model.scanner_volume(model.select(model.image_name(), selections))
        volume = np.abs(volume)
        cx, cy, cz = (n // 2 for n in volume.shape)
        fig, axes = plt.subplots(1, 3, figsize=(10, 3.6))
        _show(axes[0], volume[:, :, cz].T, f"axial z={cz}")
        _show(axes[1], volume[:, cy, :].T, f"coronal y={cy}")
        _show(axes[2], volume[cx, :, :].T, f"sagittal x={cx}")
        caption["volume_shape_xyz"] = list(volume.shape)
    else:
        fig, ax = plt.subplots(figsize=(10, 3.6))
        t = np.asarray(ds.coords.get("adc_time_s", np.arange(ds.sizes.get("adc", 0))))
        if "signal" in ds:
            ax.plot(
                t,
                np.abs(np.asarray(ds["signal"]).reshape(-1)),
                lw=0.8,
                color="black",
                label="total",
            )
        if "species_signal" in ds:
            values = np.abs(np.asarray(ds["species_signal"]))
            for i, name in enumerate(pools):
                ax.plot(
                    t,
                    values[i],
                    lw=0.7,
                    color=_metabolite_colour(pools, name),
                    label=_short_pool(name),
                )
        ax.set_xlabel("time (s)")
        ax.set_ylabel("|S|")
        ax.legend(fontsize=7)
    if title:
        fig.suptitle(title, fontsize=10)
    fig.tight_layout()
    buffer = io.BytesIO()
    fig.savefig(buffer, format="png", dpi=110)
    plt.close(fig)
    return buffer.getvalue(), caption


__all__ = [
    "Study",
    "StudyError",
    "build_study",
    "check_study",
    "estimate_runtime",
    "start_simulation",
    "get_job",
    "wait_for",
    "summarize_result_dataset",
    "load_result_dataset",
    "render_result_png",
]
