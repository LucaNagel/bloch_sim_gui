"""Dynamic spectral-spatial EPI designs (one SPSP pulse per metabolite).

The design names metabolites (absolute ppm, flip angle) and a cyclic frame
schedule; the compiler designs one metabolite-selective SPSP pulse per
excited metabolite with the same routine as the GUI's "SPSP metabolite plan"
(:func:`~blochsimulator.sequence.spectral_spatial.design_metabolite_selective_pulse`),
puts them into a pulse library and schedule, and hands everything to
:func:`~blochsimulator.sequence.pulseq_builders.make_pulseq_epi`::

    "parameters": {
      "field_strength_t": 7.0, "reference_ppm": 171.076,
      "metabolites": [{"name": "Pyruvate", "ppm": 171.076, "flip_angle_deg": 5},
                      {"name": "Alanine", "ppm": 176.5, "excite": false}],
      "cycle": {"order": ["Pyruvate"], "frames": 20, "frame_time_s": 3.0,
                "center_frequency": "per_metabolite"},
      "pulse": {"passband_half_width_hz": 20, ...},
      "fov_m": [0.032, 0.032], "matrix": [16, 16], ...   # EPI parameters
    }

One EPI repetition is one step of the cycle: ``repetitions = frames ×
len(order)`` and ``repetition_time_s = frame_time_s / len(order)``.
"""

from __future__ import annotations

import difflib
import io
import json
import math
from collections import OrderedDict
from dataclasses import dataclass, field
from typing import Any, Dict, List, Mapping, Optional, Tuple

import numpy as np

from ..units import NUCLEUS_GAMMA_HZ_PER_T

SEQUENCE_NAME = "spsp_epi"
DEFAULT_REFERENCE_PPM = {"C13": 171.076}
CENTER_FREQUENCY_MODES = ("per_metabolite", "reference")
# Fraction of a limit above which a warning is issued.
LIMIT_WARNING_FRACTION = 0.9
# Metabolites closer than this to a mouse pool count as modelled.
MOUSE_PPM_TOLERANCE = 0.3
PROFILE_POINTS = 801

# EPI arguments the SPSP design sets itself.
LOCKED_EPI_PARAMETERS = {
    "flip_angle_deg": "set flip_angle_deg per metabolite",
    "variable_flip_angle": "flip angles come from the metabolites",
    "vfa_final_flip_angle_deg": "flip angles come from the metabolites",
    "rf_pulse_type": "the pulses are spectral-spatial",
    "rf_duration_s": "the pulse duration follows from the SPSP design",
    "rf_time_bandwidth_product": "use pulse.spatial_time_bandwidth_product",
    "rf_apodization": "the pulses are spectral-spatial",
    "rf_slr_sharpness": "the pulses are spectral-spatial",
    "rf_frequency_offset_hz": "use cycle.center_frequency",
    "repetitions": "use cycle.frames (repetitions = frames × len(order))",
    "repetition_time_s": "use cycle.frame_time_s (TR = frame_time_s / len(order))",
    "inversion_times_s": "inversion preparation is not offered for SPSP-EPI",
    "inversion_pulse_type": "inversion preparation is not offered for SPSP-EPI",
    "inversion_duration_s": "inversion preparation is not offered for SPSP-EPI",
    "inversion_spoiler_cycles_per_slice": "inversion preparation is not offered",
    "inversion_mode": "inversion preparation is not offered for SPSP-EPI",
    "inversion_slab_factor": "inversion preparation is not offered for SPSP-EPI",
}

_PULSE_OPTIONS = {
    "passband_half_width_hz": {
        "type": "number",
        "default": 20.0,
        "minimum": 0.0,
        "unit": "Hz",
        "description": "Half width around the target that must be excited "
        "(covers B0 inhomogeneity and line width).",
    },
    "suppression_half_width_hz": {
        "type": "number",
        "default": 20.0,
        "minimum": 0.0,
        "unit": "Hz",
        "description": "Half width around every other metabolite that must "
        "be suppressed.",
    },
    "leak_tolerance": {
        "type": "number",
        "default": 0.05,
        "minimum": 0.0,
        "maximum": 1.0,
        "description": "Largest allowed transverse magnetization of another "
        "metabolite, as a fraction of the target's.",
    },
    "max_duration_s": {
        "type": "number",
        "default": 0.03,
        "unit": "s",
        "description": "Longest allowed pulse; longer pulses separate closer "
        "peaks but lengthen TE.",
    },
    "max_b1_ut": {
        "type": ["number", "null"],
        "default": None,
        "unit": "µT",
        "description": "B1 limit of the coil; null means no limit.",
    },
    "subpulse_duration_s": {
        "type": "number",
        "default": 0.7e-3,
        "unit": "s",
        "description": "Duration of one spatial subpulse.",
    },
    "spatial_time_bandwidth_product": {
        "type": "number",
        "default": 3.0,
        "description": "Time-bandwidth product of the spatial subpulse "
        "(slice profile sharpness).",
    },
}

_METABOLITE_SCHEMA = {
    "type": "object",
    "required": ["name", "ppm"],
    "additionalProperties": False,
    "properties": {
        "name": {"type": "string"},
        "ppm": {"type": "number", "unit": "ppm", "description": "absolute shift"},
        "flip_angle_deg": {
            "type": "number",
            "unit": "deg",
            "description": "flip angle when this metabolite is the target "
            "(required when excite is true)",
        },
        "excite": {
            "type": "boolean",
            "default": True,
            "description": "false: only a peak to suppress (never a target)",
        },
    },
}

_CYCLE_SCHEMA = {
    "type": "object",
    "required": ["order", "frames", "frame_time_s"],
    "additionalProperties": False,
    "properties": {
        "order": {
            "type": "array",
            "items": {"type": "string"},
            "description": "metabolite names excited in turn within one frame; "
            "a name may repeat",
        },
        "frames": {"type": "integer", "minimum": 1},
        "frame_time_s": {
            "type": "number",
            "unit": "s",
            "description": "time for one pass through order (temporal "
            "resolution of each metabolite)",
        },
        "center_frequency": {
            "type": "string",
            "enum": list(CENTER_FREQUENCY_MODES),
            "default": "per_metabolite",
            "description": "per_metabolite: RF and receiver sit on the target "
            "in each step (no chemical-shift displacement); reference: fixed "
            "carrier at reference_ppm",
        },
    },
}

_OWN_PARAMETERS = {
    "field_strength_t": {
        "type": "number",
        "default": 7.0,
        "unit": "T",
        "description": "Main field; converts ppm to Hz.",
    },
    "reference_ppm": {
        "type": ["number", "null"],
        "default": None,
        "unit": "ppm",
        "description": "Absolute shift of the scanner frequency (0 Hz). "
        "Default for 13C: 171.076 (pyruvate C1, as in the mouse phantom).",
    },
    "metabolites": {
        "type": "array",
        "items": _METABOLITE_SCHEMA,
        "description": "Every peak in the sample: targets (excite true, with "
        "a flip angle) and peaks that are only suppressed.",
    },
    "cycle": _CYCLE_SCHEMA,
    "pulse": {
        "type": "object",
        "additionalProperties": False,
        "properties": _PULSE_OPTIONS,
        "description": "Options of the automatic SPSP pulse design.",
    },
}


class SpspDesignError(ValueError):
    """Design problems with their field paths."""

    def __init__(self, errors: List[Dict[str, str]]):
        super().__init__("; ".join(f"{e['path']}: {e['message']}" for e in errors))
        self.errors = errors


@dataclass
class CompiledSpspEpi:
    """What the compiler made of a design."""

    epi_kwargs: Dict[str, Any]
    targets: Dict[str, Any]  # name -> MetaboliteSelectiveDesign
    metabolites: List[Dict[str, Any]]
    order: List[str]
    frames: int
    frame_time_s: float
    step_time_s: float
    center_frequency: str
    reference_ppm: float
    field_strength_t: float
    hz_per_ppm: float
    pulse_options: Dict[str, Any]
    warnings: List[Dict[str, str]] = field(default_factory=list)
    minimum_step_time_s: float = 0.0

    def offset_hz(self, name: str) -> float:
        ppm = next(m["ppm"] for m in self.metabolites if m["name"] == name)
        return (ppm - self.reference_ppm) * self.hz_per_ppm

    def carrier_hz(self, target: str) -> float:
        """RF carrier relative to the reference while ``target`` is played."""
        return (
            self.offset_hz(target) if self.center_frequency == "per_metabolite" else 0.0
        )


def _finding(path, message, suggestion=None):
    item = {"path": path, "message": message}
    if suggestion:
        item["suggestion"] = suggestion
    return item


def _is_number(value) -> bool:
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(value)
    )


def _epi_table() -> Dict[str, Dict[str, Any]]:
    from . import sequences

    return {
        name: spec
        for name, spec in sequences._builder_parameters(
            sequences.SEQUENCES["epi"].builder
        ).items()
        if name not in LOCKED_EPI_PARAMETERS
    }


def parameter_table() -> Dict[str, Dict[str, Any]]:
    """Parameters of an SPSP-EPI design: its own plus the free EPI ones."""
    table = {name: dict(spec) for name, spec in _OWN_PARAMETERS.items()}
    for name, spec in _epi_table().items():
        spec = dict(spec)
        if name == "echo_time_s":
            spec["type"] = ["number", "null"]
            spec["default"] = None
            spec["description"] = (
                "Echo time; null gives the shortest the longest SPSP pulse allows."
            )
        table[name] = spec
    defaults = default_parameters()
    for name in _OWN_PARAMETERS:
        table[name].setdefault("default", defaults.get(name))
    return table


def default_parameters(nucleus: str = "C13") -> Dict[str, Any]:
    """Hyperpolarized 13C pyruvate/lactate/alanine at 7 T in a mouse."""
    return {
        "field_strength_t": 7.0,
        "reference_ppm": DEFAULT_REFERENCE_PPM.get(nucleus, 171.076),
        "metabolites": [
            {"name": "Pyruvate", "ppm": 171.076, "flip_angle_deg": 5.0},
            {"name": "Lactate", "ppm": 183.35, "flip_angle_deg": 15.0},
            {"name": "Alanine", "ppm": 176.5, "flip_angle_deg": 15.0},
        ],
        "cycle": {
            "order": ["Pyruvate", "Lactate", "Alanine"],
            "frames": 20,
            "frame_time_s": 3.0,
            "center_frequency": "per_metabolite",
        },
        "pulse": {name: spec["default"] for name, spec in _PULSE_OPTIONS.items()},
        "fov_m": [0.032, 0.032],
        "matrix": [16, 16],
        "slice_thickness_m": 0.01,
        "n_slices": 1,
        "echo_time_s": None,
        "sampling_bandwidth_hz": 50000.0,
        "readout_strategy": "bipolar",
    }


# --------------------------------------------------------------------------
# Parameter checks
# --------------------------------------------------------------------------


def _unknown(path_prefix, key, known):
    close = difflib.get_close_matches(str(key), known, n=1)
    return _finding(
        f"{path_prefix}.{key}",
        "unknown field",
        f"did you mean {close[0]!r}?" if close else None,
    )


def _check_metabolites(value, errors) -> List[Dict[str, Any]]:
    path = "parameters.metabolites"
    if not isinstance(value, list) or not value:
        errors.append(
            _finding(path, "must be a non-empty list of {name, ppm, flip_angle_deg}")
        )
        return []
    result = []
    names = set()
    for index, item in enumerate(value):
        where = f"{path}[{index}]"
        if not isinstance(item, Mapping):
            errors.append(_finding(where, "must be an object {name, ppm, ...}"))
            continue
        for key in item:
            if key not in _METABOLITE_SCHEMA["properties"]:
                errors.append(_unknown(where, key, _METABOLITE_SCHEMA["properties"]))
        name = item.get("name")
        if not isinstance(name, str) or not name.strip():
            errors.append(_finding(f"{where}.name", "must be a non-empty string"))
            continue
        name = name.strip()
        if name in names:
            errors.append(_finding(f"{where}.name", f"duplicate metabolite {name!r}"))
            continue
        names.add(name)
        ppm = item.get("ppm")
        if not _is_number(ppm):
            errors.append(
                _finding(f"{where}.ppm", "must be a number (absolute shift in ppm)")
            )
            continue
        excite = item.get("excite", True)
        if not isinstance(excite, bool):
            errors.append(_finding(f"{where}.excite", "must be true or false"))
            continue
        flip = item.get("flip_angle_deg")
        if excite:
            if not _is_number(flip) or not 0 < flip <= 180:
                errors.append(
                    _finding(
                        f"{where}.flip_angle_deg",
                        "an excited metabolite needs a flip angle in (0, 180] degrees",
                        "set excite false for a peak that is only suppressed",
                    )
                )
                continue
        elif flip is not None and not _is_number(flip):
            errors.append(_finding(f"{where}.flip_angle_deg", "must be a number"))
            continue
        result.append(
            {
                "name": name,
                "ppm": float(ppm),
                "flip_angle_deg": float(flip) if excite else None,
                "excite": excite,
                "index": index,
            }
        )
    return result


def _check_cycle(value, metabolites, errors) -> Optional[Dict[str, Any]]:
    path = "parameters.cycle"
    if not isinstance(value, Mapping):
        errors.append(_finding(path, "must be an object {order, frames, frame_time_s}"))
        return None
    for key in value:
        if key not in _CYCLE_SCHEMA["properties"]:
            errors.append(_unknown(path, key, _CYCLE_SCHEMA["properties"]))
    ok = True
    order = value.get("order")
    by_name = {m["name"]: m for m in metabolites}
    if not isinstance(order, list) or not order:
        errors.append(_finding(f"{path}.order", "must be a non-empty list of names"))
        ok = False
        order = []
    for index, name in enumerate(order):
        where = f"{path}.order[{index}]"
        if not isinstance(name, str) or name.strip() not in by_name:
            close = difflib.get_close_matches(str(name), list(by_name), n=1)
            errors.append(
                _finding(
                    where,
                    f"{name!r} is not in parameters.metabolites",
                    f"did you mean {close[0]!r}?" if close else None,
                )
            )
            ok = False
        elif not by_name[name.strip()]["excite"]:
            errors.append(
                _finding(
                    where,
                    f"{name} has excite false and cannot be a target",
                    "set excite true and a flip_angle_deg",
                )
            )
            ok = False
    frames = value.get("frames")
    if isinstance(frames, bool) or not isinstance(frames, int) or frames < 1:
        errors.append(_finding(f"{path}.frames", "must be an integer ≥ 1"))
        ok = False
    frame_time = value.get("frame_time_s")
    if not _is_number(frame_time) or frame_time <= 0:
        errors.append(_finding(f"{path}.frame_time_s", "must be a positive number (s)"))
        ok = False
    elif frame_time > 600:
        errors.append(
            _finding(
                f"{path}.frame_time_s",
                f"{frame_time:g} s per frame is longer than 10 min",
                "frame_time_s is in seconds",
            )
        )
        ok = False
    mode = value.get("center_frequency", "per_metabolite")
    if mode not in CENTER_FREQUENCY_MODES:
        errors.append(
            _finding(
                f"{path}.center_frequency",
                f"must be one of {', '.join(CENTER_FREQUENCY_MODES)}",
            )
        )
        ok = False
    if not ok:
        return None
    return {
        "order": [name.strip() for name in order],
        "frames": int(frames),
        "frame_time_s": float(frame_time),
        "center_frequency": mode,
    }


def _check_pulse(value, errors) -> Dict[str, Any]:
    path = "parameters.pulse"
    options = {name: spec["default"] for name, spec in _PULSE_OPTIONS.items()}
    if value is None:
        return options
    if not isinstance(value, Mapping):
        errors.append(_finding(path, "must be an object"))
        return options
    for key, item in value.items():
        if key not in _PULSE_OPTIONS:
            errors.append(_unknown(path, key, _PULSE_OPTIONS))
            continue
        if item is None and key == "max_b1_ut":
            options[key] = None
            continue
        if not _is_number(item) or item < 0:
            errors.append(_finding(f"{path}.{key}", "must be a number ≥ 0"))
            continue
        options[key] = float(item)
    if not 0 < options["leak_tolerance"] <= 1:
        errors.append(_finding(f"{path}.leak_tolerance", "must be in (0, 1]"))
    for key in ("max_duration_s", "subpulse_duration_s"):
        if options[key] <= 0:
            errors.append(_finding(f"{path}.{key}", "must be positive (seconds)"))
        elif options[key] > 1:
            errors.append(
                _finding(f"{path}.{key}", f"{options[key]:g} s is too long", "seconds")
            )
    if options["spatial_time_bandwidth_product"] <= 0:
        errors.append(
            _finding(f"{path}.spatial_time_bandwidth_product", "must be positive")
        )
    if options["max_b1_ut"] is not None and options["max_b1_ut"] <= 0:
        errors.append(_finding(f"{path}.max_b1_ut", "must be positive or null"))
    return options


# --------------------------------------------------------------------------
# Compile
# --------------------------------------------------------------------------


_CACHE: "OrderedDict[str, CompiledSpspEpi]" = OrderedDict()
_CACHE_SIZE = 4


def compile_design(design: Mapping[str, Any]) -> CompiledSpspEpi:
    """Turn a design into make_pulseq_epi arguments; raises SpspDesignError.

    Pulse design takes about a second per metabolite, so the last few
    compiled designs are kept (validate followed by render or save).
    """
    try:
        key = json.dumps(design, sort_keys=True, allow_nan=True)
    except (TypeError, ValueError):
        return _compile_design(design)
    if key in _CACHE:
        _CACHE.move_to_end(key)
        return _CACHE[key]
    compiled = _compile_design(design)
    _CACHE[key] = compiled
    while len(_CACHE) > _CACHE_SIZE:
        _CACHE.popitem(last=False)
    return compiled


def _compile_design(design: Mapping[str, Any]) -> CompiledSpspEpi:
    from ..sequence.scanner import ScannerParameters
    from ..sequence.spectral_spatial import (
        SpectralSpatialPeak,
        SpectralSpatialPulseLibrary,
        SpectralSpatialSchedule,
        SpectralSpatialScheduleEntry,
        design_metabolite_selective_pulse,
    )
    from . import sequences

    errors: List[Dict[str, str]] = []
    warnings: List[Dict[str, str]] = []
    nucleus = design.get("nucleus") or "C13"
    scanner = ScannerParameters(**dict(design.get("scanner") or {}))
    parameters = dict(design.get("parameters") or {})
    table = parameter_table()
    for name in parameters:
        if name in LOCKED_EPI_PARAMETERS:
            errors.append(
                _finding(
                    f"parameters.{name}",
                    "set by the SPSP design",
                    LOCKED_EPI_PARAMETERS[name],
                )
            )
        elif name not in table:
            hidden = name in sequences._HIDDEN_PARAMETERS
            close = difflib.get_close_matches(str(name), table, n=2)
            errors.append(
                _finding(
                    f"parameters.{name}",
                    "not settable here" if hidden else f"unknown parameter {name!r}",
                    (
                        "the SPSP pulses come from parameters.metabolites"
                        if hidden
                        else (
                            f"did you mean {' or '.join(map(repr, close))}?"
                            if close
                            else None
                        )
                    ),
                )
            )
    field_strength = parameters.get("field_strength_t", 7.0)
    if not _is_number(field_strength) or not 0 < field_strength <= 30:
        errors.append(
            _finding("parameters.field_strength_t", "must be in (0, 30] tesla")
        )
        field_strength = 7.0
    reference = parameters.get("reference_ppm")
    if reference is None:
        reference = DEFAULT_REFERENCE_PPM.get(nucleus)
        if reference is None:
            errors.append(
                _finding(
                    "parameters.reference_ppm",
                    f"no default reference for {nucleus}; give the absolute "
                    "shift of the scanner frequency",
                )
            )
            reference = 0.0
    elif not _is_number(reference):
        errors.append(_finding("parameters.reference_ppm", "must be a number"))
        reference = 0.0
    metabolites = _check_metabolites(parameters.get("metabolites"), errors)
    cycle = _check_cycle(parameters.get("cycle"), metabolites, errors)
    pulse_options = _check_pulse(parameters.get("pulse"), errors)
    epi_parameters = {
        name: value
        for name, value in parameters.items()
        if name not in _OWN_PARAMETERS and name in table
    }
    for name, value in epi_parameters.items():
        if name == "echo_time_s" and value is None:
            continue
        problem = sequences._check_value(name, value, table[name])
        if problem:
            errors.append(_finding(f"parameters.{name}", problem))
    if errors:
        raise SpspDesignError(errors)

    gamma = NUCLEUS_GAMMA_HZ_PER_T[nucleus]
    hz_per_ppm = gamma * float(field_strength) * 1e-6
    reference = float(reference)
    targets = list(dict.fromkeys(cycle["order"]))
    for metabolite in metabolites:
        if metabolite["excite"] and metabolite["name"] not in targets:
            warnings.append(
                _finding(
                    f"parameters.metabolites[{metabolite['index']}]",
                    f"{metabolite['name']} is excitable but never in cycle.order",
                    "add it to the order or set excite false",
                )
            )
    slice_thickness = float(
        epi_parameters.get("slice_thickness_m", table["slice_thickness_m"]["default"])
    )
    by_name = {m["name"]: m for m in metabolites}
    designs = {}
    for target in targets:
        carrier = (
            (by_name[target]["ppm"] - reference) * hz_per_ppm
            if cycle["center_frequency"] == "per_metabolite"
            else 0.0
        )
        peaks = []
        for metabolite in metabolites:
            offset = (metabolite["ppm"] - reference) * hz_per_ppm
            peaks.append(
                SpectralSpatialPeak(
                    name=metabolite["name"],
                    absolute_ppm=metabolite["ppm"],
                    sequence_offset_hz=offset,
                    carrier_offset_hz=offset - carrier,
                    source="agent API design",
                )
            )
        where = f"parameters.metabolites[{by_name[target]['index']}]"
        try:
            designs[target] = design_metabolite_selective_pulse(
                target,
                peaks,
                flip_angle_deg=by_name[target]["flip_angle_deg"],
                slice_thickness_m=slice_thickness,
                passband_half_width_hz=pulse_options["passband_half_width_hz"],
                suppression_half_width_hz=pulse_options["suppression_half_width_hz"],
                leak_tolerance=pulse_options["leak_tolerance"],
                max_duration_s=pulse_options["max_duration_s"],
                subpulse_duration_s=pulse_options["subpulse_duration_s"],
                spatial_time_bandwidth_product=pulse_options[
                    "spatial_time_bandwidth_product"
                ],
                rf_raster_s=scanner.rf_raster_time_s,
                gradient_raster_s=scanner.grad_raster_time_s,
                max_gradient_t_per_m=scanner.max_grad_mtm / 1000.0,
                max_slew_t_per_m_s=scanner.max_slew_tms,
                max_b1_t=(
                    None
                    if pulse_options["max_b1_ut"] is None
                    else pulse_options["max_b1_ut"] * 1e-6
                ),
                nucleus=nucleus,
                name=f"{target} SPSP",
            )
        except ValueError as error:
            others = [m for m in metabolites if m["name"] != target]
            nearest = ""
            if others:
                closest = min(
                    others, key=lambda m: abs(m["ppm"] - by_name[target]["ppm"])
                )
                distance = abs(closest["ppm"] - by_name[target]["ppm"]) * hz_per_ppm
                nearest = (
                    f" (nearest peak: {closest['name']}, {distance:.0f} Hz away; "
                    f"peaks closer than passband + suppression half widths "
                    f"are not separable)"
                )
            errors.append(
                _finding(
                    where,
                    f"no SPSP pulse for {target}{nearest}: {error}",
                    "separate the peaks more (longer pulse.max_duration_s, "
                    "narrower pulse half widths) or relax scanner/B1 limits",
                )
            )
    if errors:
        raise SpspDesignError(errors)

    library = SpectralSpatialPulseLibrary()
    pulse_ids = {target: library.add(designs[target].pulse) for target in targets}
    entries = []
    for target in cycle["order"]:
        frequency = None
        if cycle["center_frequency"] == "per_metabolite":
            frequency = (by_name[target]["ppm"] - reference) * hz_per_ppm
        entries.append(
            SpectralSpatialScheduleEntry(
                pulse_id=pulse_ids[target],
                display_name=target,
                target_metabolite=target,
                flip_angle_deg=by_name[target]["flip_angle_deg"],
                frequency_offset_hz=frequency,
            )
        )
    schedule = SpectralSpatialSchedule(entries, cyclic=True, selection_level="frame")
    step_time = cycle["frame_time_s"] / len(cycle["order"])
    kwargs = dict(epi_parameters)
    for name, value in list(kwargs.items()):
        if isinstance(value, list):
            kwargs[name] = tuple(value)
    kwargs.update(
        {
            "rf_pulse_type": "spectral_spatial",
            "rf_spectral_spatial_library": library.to_dict(),
            "rf_spectral_spatial_schedule": schedule.to_dict(),
            "repetitions": cycle["frames"] * len(cycle["order"]),
            "repetition_time_s": step_time,
            "rf_frequency_offset_hz": 0.0,
            "nucleus": nucleus,
            "scanner_parameters": scanner,
        }
    )
    compiled = CompiledSpspEpi(
        epi_kwargs=kwargs,
        targets=designs,
        metabolites=metabolites,
        order=cycle["order"],
        frames=cycle["frames"],
        frame_time_s=cycle["frame_time_s"],
        step_time_s=step_time,
        center_frequency=cycle["center_frequency"],
        reference_ppm=reference,
        field_strength_t=float(field_strength),
        hz_per_ppm=hz_per_ppm,
        pulse_options=pulse_options,
        warnings=warnings,
    )
    _resolve_timing(compiled)
    return compiled


def _resolve_timing(compiled: CompiledSpspEpi) -> None:
    """Shortest TE for echo_time_s null; frame time against the minimum TR."""
    from ..sequence.pulseq_builders import make_pulseq_epi

    kwargs = compiled.epi_kwargs
    requested_te = kwargs.get("echo_time_s")
    probe = dict(kwargs, echo_time_s=requested_te or 1e-3, timing_only=True)
    try:
        plan = make_pulseq_epi(**probe)
    except (ValueError, TypeError, ArithmeticError) as error:
        from . import sequences

        message = str(error)
        raise SpspDesignError(
            [_finding(sequences._parameter_path(message, parameter_table()), message)]
        ) from None
    raster = kwargs["scanner_parameters"].block_duration_raster_s
    if requested_te is None:
        kwargs["echo_time_s"] = (
            math.ceil(plan.minimum_echo_time_s / raster - 1e-6) * raster
        )
    elif requested_te < plan.minimum_echo_time_s - 1e-12:
        raise SpspDesignError(
            [
                _finding(
                    "parameters.echo_time_s",
                    f"{requested_te * 1e3:.4g} ms is shorter than the minimum "
                    f"{plan.minimum_echo_time_s * 1e3:.4g} ms of the longest "
                    "SPSP pulse",
                    "use null for the shortest TE",
                )
            ]
        )
    if requested_te is None:
        plan = make_pulseq_epi(**dict(kwargs, timing_only=True))
    minimum_step = plan.minimum_repetition_time_s
    compiled.minimum_step_time_s = minimum_step
    if compiled.step_time_s < minimum_step - 1e-12:
        steps = len(compiled.order)
        minimum_frame = math.ceil(minimum_step * steps / raster) * raster
        raise SpspDesignError(
            [
                _finding(
                    "parameters.cycle.frame_time_s",
                    f"frame time too short: {steps} steps of "
                    f"{compiled.step_time_s * 1e3:.4g} ms, but one SPSP-EPI "
                    f"step needs {minimum_step * 1e3:.4g} ms",
                    f"use frame_time_s ≥ {minimum_frame:.4g} s, fewer slices "
                    "or a smaller matrix",
                )
            ]
        )


def build(design: Mapping[str, Any]):
    """The Pulseq sequence of an SPSP-EPI design."""
    from ..sequence.pulseq_builders import make_pulseq_epi

    return make_pulseq_epi(**dict(compile_design(design).epi_kwargs))


# --------------------------------------------------------------------------
# Checks and summary
# --------------------------------------------------------------------------


def _pulse_limits(pulse, gamma):
    gradient = np.asarray(pulse.gradient_hz_per_m, dtype=float) / gamma
    peak_gradient = float(np.max(np.abs(gradient))) if gradient.size else 0.0
    peak_slew = (
        float(np.max(np.abs(np.diff(gradient)))) / pulse.gradient_raster_s
        if gradient.size > 1
        else 0.0
    )
    return peak_gradient * 1e3, peak_slew, float(pulse.peak_b1_t) * 1e6


def _mouse_pools() -> List[Tuple[str, float]]:
    from .mouse import compound_pools, injection_compounds

    pools = []
    for name in injection_compounds("C13"):
        try:
            for pool in compound_pools("C13", name):
                pools.append((pool["name"], float(pool["ppm"])))
        except Exception:  # an unusual compound must not break validation
            continue
    return pools


def _not_modelled(compiled: CompiledSpspEpi, nucleus: str) -> List[Dict[str, Any]]:
    if nucleus != "C13":
        return []
    from .mouse import UNMODELLED

    pools = _mouse_pools()
    result = []
    for metabolite in compiled.metabolites:
        if any(abs(ppm - metabolite["ppm"]) <= MOUSE_PPM_TOLERANCE for _, ppm in pools):
            continue
        note = UNMODELLED.get(metabolite["name"].strip().lower())
        result.append(
            {
                "name": metabolite["name"],
                "ppm": metabolite["ppm"],
                "excited": metabolite["name"] in compiled.order,
                "note": note
                or f"No mouse phantom pool lies within {MOUSE_PPM_TOLERANCE} ppm "
                f"of {metabolite['ppm']:g} ppm.",
            }
        )
    return result


def _temporal_resolution(order, frame_time_s, name) -> float:
    """Longest gap between two excitations of ``name`` in the cyclic order."""
    steps = len(order)
    positions = [index for index, item in enumerate(order) if item == name]
    gaps = [
        ((positions[(k + 1) % len(positions)] - p) % steps or steps)
        for k, p in enumerate(positions)
    ]
    return max(gaps) * frame_time_s / steps


def check_and_summarize(
    compiled: CompiledSpspEpi, nucleus: str, scanner
) -> Tuple[List[Dict[str, str]], Dict[str, Any]]:
    """Warnings and the SPSP part of the summary."""
    gamma = NUCLEUS_GAMMA_HZ_PER_T[nucleus]
    warnings = list(compiled.warnings)
    by_name = {m["name"]: m for m in compiled.metabolites}
    options = compiled.pulse_options
    pulses = []
    for target, design in compiled.targets.items():
        pulse = design.pulse
        meta = dict(pulse.design_metadata.get("metabolite_selective", {}))
        where = f"parameters.metabolites[{by_name[target]['index']}]"
        target_hz = compiled.offset_hz(target)
        spectral_bw = float(meta.get("spectral_sampling_rate_hz") or 0.0)
        for other in compiled.metabolites:
            if other["name"] == target:
                continue
            distance = abs(compiled.offset_hz(other["name"]) - target_hz)
            needed = (
                options["passband_half_width_hz"] + options["suppression_half_width_hz"]
            )
            alias = distance % spectral_bw if spectral_bw else distance
            alias = min(alias, spectral_bw - alias) if spectral_bw else alias
            if distance < needed:
                warnings.append(
                    _finding(
                        where,
                        f"{target} and {other['name']} are {distance:.0f} Hz "
                        f"apart, less than passband + suppression half widths "
                        f"({needed:g} Hz): not separable",
                        "narrow pulse.passband_half_width_hz / "
                        "suppression_half_width_hz",
                    )
                )
            elif alias < needed:
                warnings.append(
                    _finding(
                        where,
                        f"{other['name']} lies {alias:.0f} Hz from an alias of "
                        f"the {target} passband (spectral bandwidth "
                        f"{spectral_bw:.0f} Hz)",
                    )
                )
        if not meta.get("meets_tolerance", True) or (
            design.worst_leak_fraction > options["leak_tolerance"]
        ):
            warnings.append(
                _finding(
                    where,
                    f"the {target} pulse leaks {design.worst_leak_fraction:.1%} "
                    f"into {design.worst_leak_peak} (tolerance "
                    f"{options['leak_tolerance']:.0%}): not cleanly separable",
                    "allow a longer pulse (pulse.max_duration_s) or a larger "
                    "pulse.leak_tolerance",
                )
            )
        if design.passband_min_fraction < 0.9:
            warnings.append(
                _finding(
                    where,
                    f"the {target} passband drops to "
                    f"{design.passband_min_fraction:.0%} of the target flip at "
                    f"±{options['passband_half_width_hz']:g} Hz",
                )
            )
        peak_grad, peak_slew, peak_b1 = _pulse_limits(pulse, gamma)
        # The designer uses the full gradient/slew budget on purpose, so
        # only an exceeded limit is a problem; B1 warns when close.
        limits = (
            ("scanner.max_grad_mtm", peak_grad, scanner.max_grad_mtm, "mT/m", 1.001),
            ("scanner.max_slew_tms", peak_slew, scanner.max_slew_tms, "T/m/s", 1.001),
            (
                "parameters.pulse.max_b1_ut",
                peak_b1,
                options["max_b1_ut"],
                "µT",
                LIMIT_WARNING_FRACTION,
            ),
        )
        for path, value, limit, unit, fraction in limits:
            if limit and value > fraction * limit:
                warnings.append(
                    _finding(
                        path,
                        f"the {target} pulse reaches {value:.3g} {unit} of the "
                        f"{limit:g} {unit} limit",
                    )
                )
        aliases = []
        if spectral_bw:
            ppms = [m["ppm"] for m in compiled.metabolites]
            target_ppm = by_name[target]["ppm"]
            for k in range(-4, 5):
                ppm = target_ppm + k * spectral_bw / compiled.hz_per_ppm
                if k and min(ppms) - 5 <= ppm <= max(ppms) + 5:
                    aliases.append(round(ppm, 2))
        pulses.append(
            {
                "target": target,
                "flip_angle_deg": by_name[target]["flip_angle_deg"],
                "duration_s": round(float(pulse.duration_s), 6),
                "subpulse_count": meta.get("subpulse_count"),
                "spectral_bandwidth_hz": round(spectral_bw, 1),
                "passband_fwhm_hz": _fwhm(pulse, compiled, target),
                "rf_carrier_hz_from_reference": round(compiled.carrier_hz(target), 1),
                "peak_b1_ut": round(peak_b1, 3),
                "peak_gradient_mtm": round(peak_grad, 2),
                "peak_slew_tms": round(peak_slew, 1),
                "worst_leak": {
                    "peak": design.worst_leak_peak,
                    "fraction": round(float(design.worst_leak_fraction), 4),
                },
                "meets_leak_tolerance": bool(meta.get("meets_tolerance", True)),
                "aliased_passbands_ppm": aliases,
                "fraction_of_limits": {
                    "gradient": round(peak_grad / scanner.max_grad_mtm, 3),
                    "slew": round(peak_slew / scanner.max_slew_tms, 3),
                    "b1": (
                        None
                        if not options["max_b1_ut"]
                        else round(peak_b1 / options["max_b1_ut"], 3)
                    ),
                },
            }
        )
    flips = {
        target: {
            name: round(float(value), 3)
            for name, value in design.peak_flip_angles_deg.items()
        }
        for target, design in compiled.targets.items()
    }
    not_modelled = _not_modelled(compiled, nucleus)
    for item in not_modelled:
        index = by_name[item["name"]]["index"]
        warnings.append(
            _finding(
                f"parameters.metabolites[{index}]",
                f"{item['name']} ({item['ppm']:g} ppm) is not modelled in the "
                "mouse phantom: "
                + (
                    "the sequence excites it, but a simulation on the mouse "
                    "shows no signal there."
                    if item["excited"]
                    else "it is only suppressed here."
                ),
            )
        )
    steps = []
    for index, target in enumerate(compiled.order):
        steps.append(
            {
                "step": index,
                "start_in_frame_s": round(index * compiled.step_time_s, 6),
                "target": target,
                "flip_angle_deg": by_name[target]["flip_angle_deg"],
                "rf_and_receiver_hz_from_reference": round(
                    compiled.carrier_hz(target), 1
                ),
            }
        )
    summary = {
        "field_strength_t": compiled.field_strength_t,
        "reference_ppm": compiled.reference_ppm,
        "center_frequency": compiled.center_frequency,
        "metabolites": [
            {
                "name": m["name"],
                "ppm": m["ppm"],
                "offset_hz": round(compiled.offset_hz(m["name"]), 1),
                "flip_angle_deg": m["flip_angle_deg"],
                "excited": m["name"] in compiled.order,
            }
            for m in compiled.metabolites
        ],
        "pulses": pulses,
        "flip_angle_matrix_deg": flips,
        "aliased_passbands_note": "the flyback SPSP pulse also excites "
        "aliased_passbands_ppm (target ± k × spectral bandwidth); a peak not "
        "in metabolites (e.g. pyruvate hydrate 179.3 ppm) lying there is "
        "excited too.",
        "flip_angle_matrix_note": "flip_angle_matrix_deg[target][metabolite]: "
        "flip angle each metabolite gets while the target's pulse plays "
        "(slice centre, relaxation-free Bloch simulation); off-diagonal "
        "values are unwanted off-resonance excitation.",
        "cycle": {
            "order": compiled.order,
            "frames": compiled.frames,
            "frame_time_s": compiled.frame_time_s,
            "step_time_s": round(compiled.step_time_s, 6),
            "minimum_step_time_s": round(compiled.minimum_step_time_s, 6),
            "steps": steps,
            "total_duration_s": round(compiled.frames * compiled.frame_time_s, 3),
        },
        "temporal_resolution_s": {
            target: round(
                _temporal_resolution(compiled.order, compiled.frame_time_s, target), 6
            )
            for target in compiled.targets
        },
        "echo_time_s": compiled.epi_kwargs["echo_time_s"],
    }
    if not_modelled:
        summary["not_modelled_in_mouse_phantom"] = not_modelled
    return warnings, summary


def _target_frequencies(compiled: CompiledSpspEpi, target: str) -> Dict[str, float]:
    """Every metabolite's frequency relative to the carrier of ``target``."""
    carrier = compiled.carrier_hz(target)
    return {
        m["name"]: compiled.offset_hz(m["name"]) - carrier for m in compiled.metabolites
    }


def spectral_profile(compiled: CompiledSpspEpi, target: str, frequencies_hz):
    """Flip angle versus frequency (relative to the pulse carrier)."""
    from ..sequence.spectral_spatial import simulate_spectral_spatial_profile

    pulse = compiled.targets[target].pulse
    result = simulate_spectral_spatial_profile(
        pulse, [pulse.reference_spatial_center_m], frequencies_hz
    )
    return np.asarray(result["flip_angle_deg"], dtype=float).reshape(-1)


def _fwhm(pulse, compiled, target) -> Optional[float]:
    """Full width at half maximum of the excited band around the target."""
    span = 0.5 * (
        pulse.design_metadata.get("metabolite_selective", {}).get(
            "spectral_sampling_rate_hz"
        )
        or 400.0
    )
    frequencies = np.linspace(-span, span, 201)
    target_hz = (
        0.0
        if compiled.center_frequency == "per_metabolite"
        else (compiled.offset_hz(target))
    )
    profile = spectral_profile(compiled, target, frequencies + target_hz)
    mxy = np.sin(np.deg2rad(profile))
    half = 0.5 * mxy[len(mxy) // 2]
    if half <= 0:
        return None
    above = mxy >= half
    centre = len(mxy) // 2
    left = centre
    while left > 0 and above[left - 1]:
        left -= 1
    right = centre
    while right < len(mxy) - 1 and above[right + 1]:
        right += 1
    if left == 0 or right == len(mxy) - 1:
        return None
    return round(float(frequencies[right] - frequencies[left]), 1)


# --------------------------------------------------------------------------
# Picture
# --------------------------------------------------------------------------


def render_png(compiled: CompiledSpspEpi, nucleus: str, title: str):
    """Frame cycle plus each pulse's spectral profile; PNG bytes and caption."""
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    targets = list(compiled.targets)
    colours = {
        m["name"]: f"C{index % 10}" for index, m in enumerate(compiled.metabolites)
    }
    figure = Figure(figsize=(10, 2.6 + 2.2 * len(targets)), dpi=110)
    FigureCanvasAgg(figure)
    grid = figure.add_gridspec(
        1 + len(targets), 1, height_ratios=[0.8] + [1.0] * len(targets)
    )
    axis = figure.add_subplot(grid[0])
    by_name = {m["name"]: m for m in compiled.metabolites}
    frames_shown = min(2, compiled.frames)
    for frame in range(frames_shown):
        for index, target in enumerate(compiled.order):
            start = frame * compiled.frame_time_s + index * compiled.step_time_s
            axis.broken_barh(
                [(start, compiled.step_time_s * 0.92)],
                (0, 1),
                color=colours[target],
                alpha=0.85 if frame == 0 else 0.4,
            )
            axis.text(
                start + compiled.step_time_s * 0.46,
                0.5,
                f"{target}\n{by_name[target]['flip_angle_deg']:g}°",
                ha="center",
                va="center",
                fontsize=8,
                color="white" if frame == 0 else "black",
            )
    axis.axvline(compiled.frame_time_s, color="k", lw=1, ls="--")
    axis.set_xlim(0, frames_shown * compiled.frame_time_s)
    axis.set_yticks([])
    axis.set_xlabel("time (s)")
    axis.set_title(
        f"{title}: frame cycle ({compiled.frame_time_s:g} s per frame, "
        f"{compiled.frames} frames, step {compiled.step_time_s * 1e3:.0f} ms; "
        f"{frames_shown} shown)",
        fontsize=10,
    )
    ppms = [m["ppm"] for m in compiled.metabolites]
    low, high = min(ppms) - 4.0, max(ppms) + 4.0
    caption_pulses = []
    for row, target in enumerate(targets):
        axis = figure.add_subplot(grid[1 + row])
        carrier = compiled.carrier_hz(target)
        ppm_axis = np.linspace(low, high, PROFILE_POINTS)
        relative = (ppm_axis - compiled.reference_ppm) * compiled.hz_per_ppm - carrier
        profile = spectral_profile(compiled, target, relative)
        axis.plot(ppm_axis, profile, color=colours[target], lw=1.4)
        flips = compiled.targets[target].peak_flip_angles_deg
        top = max(float(np.max(profile)), 1e-6)
        for m in compiled.metabolites:
            axis.axvline(m["ppm"], color=colours[m["name"]], lw=1, ls=":")
            axis.text(
                m["ppm"],
                top * 1.02,
                f"{m['name']}\n{flips.get(m['name'], 0.0):.2g}°",
                ha="center",
                va="bottom",
                fontsize=7,
                color=colours[m["name"]],
            )
        axis.set_xlim(high, low)
        axis.set_ylim(0, top * 1.35)
        axis.set_ylabel("flip (°)")
        pulse = compiled.targets[target].pulse
        axis.set_title(
            f"{target} pulse: {pulse.duration_s * 1e3:.1f} ms, carrier "
            f"{carrier:+.0f} Hz from reference",
            fontsize=9,
        )
        caption_pulses.append(
            {
                "target": target,
                "flip_at_metabolites_deg": {
                    name: round(float(value), 3) for name, value in flips.items()
                },
            }
        )
    axis.set_xlabel(f"{nucleus} chemical shift (ppm)")
    figure.tight_layout()
    buffer = io.BytesIO()
    figure.savefig(buffer, format="png")
    caption = {
        "panels": ["frame cycle"]
        + [f"spectral profile of the {target} pulse" for target in targets],
        "frame_cycle": [
            {
                "start_in_frame_s": round(index * compiled.step_time_s, 6),
                "target": target,
            }
            for index, target in enumerate(compiled.order)
        ],
        "pulses": caption_pulses,
        "note": "Profiles are flip angle versus absolute ppm at the slice "
        "centre; dotted lines mark the metabolites. Pass time_window_ms for "
        "the gradient/RF diagram instead.",
    }
    return buffer.getvalue(), caption
