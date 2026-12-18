"""Sequence designs for AI assistants: catalogue, schema, checks and files.

A *sequence design* is a small JSON object that names one of the simulator's
Pulseq builders and its keyword arguments::

    {
      "schema_version": 1,
      "sequence": "flash",
      "nucleus": "C13",
      "scanner": {"max_grad_mtm": 400, "max_slew_tms": 3000},
      "parameters": {"matrix": [32, 32], "echo_time_s": 0.004, ...}
    }

Parameter names are the builder's own (SI units in the name: ``_s``,
``_m``, ``_hz``, ``_deg``).  :func:`validate_sequence_design` runs the real
builder, so a design that validates also builds and passes Pulseq's timing
check; :func:`write_sequence_files` writes the ``.seq`` the GUI loads plus the
design next to it.
"""

from __future__ import annotations

import difflib
import importlib
import inspect
import json
import re
from dataclasses import dataclass, fields
from importlib import resources
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Tuple

import numpy as np

from ..units import NUCLEUS_GAMMA_HZ_PER_T

SEQUENCE_SCHEMA_VERSION = 1
DESIGN_SUFFIX = ".design.json"
# Builders loop over every phase-encoding step and repetition; refuse what
# would take minutes or produce gigabyte files.
MAX_ACQUISITION_STEPS = 500_000

_EXAMPLES_DIRECTORY = "sequence_examples"
_DESIGN_KEYS = ("schema_version", "sequence", "nucleus", "scanner", "parameters")

# Arguments that need Python objects or are set by the API itself.
_HIDDEN_PARAMETERS = {
    "scanner_parameters",
    "nucleus",
    "timing_only",
    "rf_custom_waveform_hz",
    "rf_custom_raster_s",
    "rf_custom_flip_angle_deg",
    "rf_custom_name",
    "rf_spectral_spatial_pulse",
    "rf_spectral_spatial_library",
    "rf_spectral_spatial_schedule",
}

_RF_PULSE_TYPES = ["sinc", "slr", "gaussian", "block"]
_ENUMS: Dict[str, List[str]] = {
    "rf_pulse_type": _RF_PULSE_TYPES,
    "refocusing_pulse_type": ["sinc", "gaussian", "block"],
    "inversion_pulse_type": ["hyperbolic_secant", "sinc", "block"],
    "inversion_mode": ["global", "slice_selective"],
    "inversion_interval": ["image", "line"],
    "slice_order": ["sequential", "interleaved", "cyclic"],
    "readout": ["epi", "gre", "turboflash"],
}


@dataclass(frozen=True)
class SequenceEntry:
    module: str
    function: str
    title: str
    kind: str
    gui_source: str
    summary: str

    @property
    def builder(self):
        return getattr(importlib.import_module(self.module), self.function)


_PB = "blochsimulator.sequence.pulseq_builders"
_AB = "blochsimulator.sequence.advanced_bssfp_builders"
SEQUENCES: Dict[str, SequenceEntry] = {
    "flash": SequenceEntry(
        _PB,
        "make_pulseq_flash",
        "FLASH (2D spoiled gradient echo)",
        "imaging",
        "FLASH (2D)",
        "Slice-selective 2D Cartesian GRE with RF spoiling; T1/PD weighting, "
        "optional IR preparation.",
    ),
    "epi": SequenceEntry(
        _PB,
        "make_pulseq_epi",
        "EPI (2D single shot)",
        "imaging",
        "EPI",
        "Single-shot Cartesian EPI per slice; fast metabolite imaging (13C).",
    ),
    "spsp_epi": SequenceEntry(
        _PB,
        "make_pulseq_epi",
        "Spectral-spatial EPI (dynamic metabolite imaging)",
        "metabolite imaging",
        "EPI",
        "Dynamic EPI that excites one metabolite per step with its own SPSP "
        "pulse and flip angle, cycling through metabolites (HP 13C).",
    ),
    "spiral": SequenceEntry(
        _PB,
        "make_pulseq_spiral",
        "Spiral (2D single shot)",
        "imaging",
        "Pulseq .seq file",
        "Single-shot centre-out spiral readout per slice.",
    ),
    "epsi_mge": SequenceEntry(
        _PB,
        "make_pulseq_epsi_mge",
        "EPSI / multi-gradient echo (2D)",
        "spectroscopic imaging",
        "EPSI / MGE (2D)",
        "Phase-encoded 2D echo train; EPSI for spectra or MGE for T2*.",
    ),
    "csi": SequenceEntry(
        _PB,
        "make_pulseq_csi",
        "CSI (2D chemical shift imaging)",
        "spectroscopic imaging",
        "CSI",
        "Slice-selective FID-CSI with 2D phase encoding; one spectrum per voxel.",
    ),
    "slice_fid": SequenceEntry(
        _PB,
        "make_pulseq_slice_fid",
        "Slice-selective FID",
        "spectroscopy",
        "Slice-selective FID (spectroscopy)",
        "Pulse-acquire from one slice; non-localized in plane.",
    ),
    "press": SequenceEntry(
        _PB,
        "make_pulseq_press",
        "PRESS (single voxel)",
        "spectroscopy",
        "PRESS (single voxel)",
        "90-180-180 single-voxel spectroscopy with crushers.",
    ),
    "bssfp": SequenceEntry(
        _PB,
        "make_pulseq_bssfp",
        "bSSFP (3D Cartesian)",
        "imaging",
        "bSSFP (3D)",
        "Fully balanced non-selective 3D bSSFP with alpha/2 preparation.",
    ),
    "ss_bssfp": SequenceEntry(
        _AB,
        "make_pulseq_spectral_selective_bssfp",
        "Spectrally selective bSSFP (3D)",
        "metabolite imaging",
        "SS-bSSFP (3D)",
        "Metabolite-selective bSSFP for hyperpolarized 13C.",
    ),
    "me_bssfp": SequenceEntry(
        _AB,
        "make_pulseq_me_bssfp",
        "Multi-echo bSSFP (3D Cartesian)",
        "metabolite imaging",
        "ME-bSSFP (3D, Cartesian)",
        "Multi-echo bSSFP with IDEAL-type chemical shift separation.",
    ),
    "radial_me_bssfp": SequenceEntry(
        _AB,
        "make_pulseq_radial_me_bssfp",
        "Radial multi-echo bSSFP (3D)",
        "metabolite imaging",
        "Radial ME-bSSFP (3D)",
        "3D radial multi-echo bSSFP.",
    ),
    "rare": SequenceEntry(
        "blochsimulator.sequence.rare",
        "make_pulseq_rare",
        "RARE / TSE (2D)",
        "imaging",
        "RARE / TSE (2D)",
        "Multi-slice turbo spin echo; T2 weighting.",
    ),
    "inversion_recovery": SequenceEntry(
        "blochsimulator.sequence.inversion_recovery",
        "make_pulseq_inversion_recovery",
        "Inversion recovery (2D, T1 mapping)",
        "imaging",
        "Inversion Recovery (2D)",
        "Inversion times series with an EPI, GRE-line or TurboFLASH readout; "
        "other parameters go to the EPI (readout 'epi') or FLASH builder.",
    ),
    "diffusion_epi": SequenceEntry(
        "blochsimulator.sequence.diffusion_epi",
        "make_pulseq_diffusion_epi",
        "Diffusion SE-EPI (2D, ADC / DTI / IVIM)",
        "diffusion",
        "Diffusion SE-EPI (2D, ADC/DTI)",
        "Stejskal-Tanner pulsed-gradient spin-echo EPI with configurable "
        "b-values and directions ('x', 'y', 'z', 'xyz', '6dir' or custom array).",
    ),
    "fair_asl": SequenceEntry(
        "blochsimulator.sequence.asl",
        "make_pulseq_fair_asl",
        "FAIR ASL (2D EPI perfusion)",
        "perfusion",
        "FAIR ASL (2D EPI)",
        "Flow-sensitive alternating inversion recovery pulsed ASL with "
        "hyperbolic-secant inversion, control/label pairs, M0 scans and EPI readout.",
    ),
    "slice_selection": SequenceEntry(
        _PB,
        "make_pulseq_slice_selection",
        "RF + slice selection",
        "pulse",
        "RF + Slice Selection",
        "One slice-selective pulse with its rephaser; for slice profiles.",
    ),
}

_COMMON_DESCRIPTIONS = {
    "fov_m": "Field of view per encoded axis (read, phase[, partition]).",
    "matrix": "Encoded matrix per axis (read, phase[, partition]); voxel size "
    "is fov_m / matrix.",
    "echo_time_s": "Echo time: excitation centre to k-space centre.",
    "repetition_time_s": "Time between successive excitations (null: shortest).",
    "flip_angle_deg": "Excitation flip angle.",
    "slice_thickness_m": "Excited slice thickness.",
    "slice_gap_m": "Gap between neighbouring slices.",
    "n_slices": "Number of slices.",
    "slice_offset_m": "Slice centre offset along the slice axis.",
    "read_offset_m": "FOV centre offset along the read axis.",
    "phase_offset_m": "FOV centre offset along the phase axis.",
    "sampling_bandwidth_hz": "Receiver bandwidth of one readout (1 / dwell).",
    "spectral_bandwidth_hz": "Spectral width of the FID (1 / dwell); must "
    "cover all peaks: Δppm × γ × B0.",
    "spectral_points": "Complex FID samples; spectral resolution is "
    "spectral_bandwidth_hz / spectral_points.",
    "repetitions": "Number of complete images/spectra (time points).",
    "acquisition_interval_s": "Start-to-start time of repetitions (null: "
    "back to back).",
    "rf_pulse_type": "Excitation pulse shape.",
    "rf_duration_s": "Excitation pulse duration.",
    "rf_time_bandwidth_product": "Time-bandwidth product of sinc/SLR pulses; "
    "higher gives sharper slice profiles.",
    "rf_apodization": "Hamming apodization of the sinc (0 none, 0.5 Hanning).",
    "rf_frequency_offset_hz": "Excitation frequency offset, e.g. to centre "
    "on a metabolite: Δppm × γ × B0.",
    "rf_spoiling": "Quadratic RF phase cycling to spoil transverse coherence.",
    "rf_spoiling_increment_deg": "RF spoiling phase increment (117° usual).",
    "spoiler_cycles_per_slice": "Spoiler dephasing in cycles across the slice.",
    "spoiler_duration_s": "Spoiler gradient duration.",
    "encoding_duration_s": "Phase-encoding/prephaser gradient duration.",
    "phase_encoding_order": "Order of phase-encoding steps (e.g. linear, "
    "centric); the builder lists the accepted values on error.",
    "encoding_axes": "Physical axes for read, phase, slice, e.g. "
    '["+x", "+y", "+z"].',
    "b_values_s_per_mm2": "Diffusion b-values in s/mm², e.g. [0, 500, 1000] (b=0 once, b>0 per direction).",
    "diffusion_directions": "Direction set ('x', 'y', 'z', 'xyz', '6dir') or an (n, 3) list of scanner-frame vectors.",
    "diffusion_gradient_duration_s": "Duration δ of each Stejskal-Tanner diffusion lobe (null: shortest).",
    "diffusion_gradient_amplitude_fraction": "Fraction of scanner max_grad used when solving shortest δ.",
    "inversion_time_s": "FAIR inversion time TI (s) from inversion centre to first slice excitation.",
    "label_control_pairs": "Number of FAIR control/label pairs acquired.",
    "m0_scans": "Number of uninverted M0 reference scans acquired at the end.",
    "inversion_slab_factor": "Control slab thickness as a multiple of the imaging slice package thickness.",
    "dummy_scans": "Unrecorded steady-state preparation volumes run before the first ADC.",
    "voxel_size_m": "PRESS voxel edge lengths (x, y, z).",
    "voxel_offset_m": "PRESS voxel centre offset (x, y, z).",
}

_IR_READOUT_BUILDERS = {"epi": "make_pulseq_epi", "gre": "make_pulseq_flash"}

_UNIT_SUFFIXES = (
    ("_hz_per_m", "Hz/m"),
    ("_mtm", "mT/m"),
    ("_tms", "T/m/s"),
    ("_khz", "kHz"),
    ("_hz", "Hz"),
    ("_deg", "degrees"),
    ("_s", "seconds"),
    ("_m", "metres"),
)


def _unit(name: str) -> Optional[str]:
    for suffix, unit in _UNIT_SUFFIXES:
        if name.endswith(suffix):
            return unit
    return None


def _entry(name: str) -> SequenceEntry:
    key = str(name).strip().lower()
    if key not in SEQUENCES:
        close = difflib.get_close_matches(key, SEQUENCES, n=3)
        hint = f"; did you mean {', '.join(close)}?" if close else ""
        raise ValueError(
            f"unknown sequence {name!r}{hint} Available: {', '.join(SEQUENCES)}"
        )
    return SEQUENCES[key]


def _json_ready(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): _json_ready(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_ready(item) for item in value]
    if isinstance(value, np.ndarray):
        return _json_ready(value.tolist())
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, float) and not np.isfinite(value):
        return None
    return value


# --------------------------------------------------------------------------
# Schema
# --------------------------------------------------------------------------


def _json_type(annotation: str, default: Any) -> Dict[str, Any]:
    text = str(annotation).replace(" ", "")
    nullable = "None" in text.split("|") or default is None
    if "EncodingFrame" in text or "Sequence[str]" in text:
        schema: Dict[str, Any] = {
            "type": "array",
            "items": {"type": "string", "enum": ["+x", "-x", "+y", "-y", "+z", "-z"]},
            "minItems": 3,
            "maxItems": 3,
        }
    elif (
        "str|Sequence[Sequence[float]]" in text
        or "Sequence[Sequence[float]]|str" in text
    ):
        schema = {
            "anyOf": [
                {"type": "string", "enum": ["x", "y", "z", "xyz", "6dir"]},
                {
                    "type": "array",
                    "items": {"type": "array", "items": {"type": "number"}},
                },
            ]
        }
    elif text.startswith("float|Sequence[float]") or text.startswith(
        "Sequence[float]|float"
    ):
        schema = {
            "anyOf": [
                {"type": "number"},
                {"type": "array", "items": {"type": "number"}},
            ]
        }
    elif "Sequence[int]" in text:
        schema = {"type": "array", "items": {"type": "integer"}}
    elif "Sequence[float]" in text:
        schema = {"type": "array", "items": {"type": "number"}}
    elif text.startswith("bool"):
        schema = {"type": "boolean"}
    elif text.startswith("int"):
        schema = {"type": "integer"}
    elif text.startswith("float"):
        schema = {"type": "number"}
    elif text.startswith("str"):
        schema = {"type": "string"}
    else:
        schema = {}
    if nullable and "type" in schema:
        schema["type"] = [schema["type"], "null"]
    return schema


def _docstring_sentences(function) -> Dict[str, str]:
    """First docstring sentence that mentions each ``name``."""
    doc = inspect.getdoc(function) or ""
    text = re.sub(r"\s+", " ", doc)
    sentences = re.split(r"(?<=[.!?])\s+(?=[A-Z`*(])", text)
    found: Dict[str, str] = {}
    for sentence in sentences:
        for name in re.findall(r"``(\w+)``", sentence):
            found.setdefault(name, sentence.strip().replace("``", "`"))
    return found


def _builder_parameters(function, exclude=()) -> Dict[str, Dict[str, Any]]:
    described = _docstring_sentences(function)
    result: Dict[str, Dict[str, Any]] = {}
    for name, parameter in inspect.signature(function).parameters.items():
        if parameter.kind is inspect.Parameter.VAR_KEYWORD:
            continue
        if name in _HIDDEN_PARAMETERS or name in exclude:
            continue
        default = parameter.default
        if default is inspect.Parameter.empty:
            default = None
        entry = _json_type(parameter.annotation, default)
        if name in _ENUMS:
            allowed = _ENUMS[name]
            entry = {"type": "string", "enum": list(allowed)}
        entry["default"] = _json_ready(default)
        unit = _unit(name)
        if unit:
            entry["unit"] = unit
        if name in described:
            entry["description"] = described[name][:400]
        elif name in _COMMON_DESCRIPTIONS:
            entry["description"] = _COMMON_DESCRIPTIONS[name]
        result[name] = entry
    return result


def _parameter_table(name: str) -> Dict[str, Dict[str, Any]]:
    entry = _entry(name)
    if str(name).strip().lower() == "spsp_epi":
        from . import spsp_epi

        return spsp_epi.parameter_table()
    builder = entry.builder
    if name != "inversion_recovery":
        return _builder_parameters(builder)
    from ..sequence.inversion_recovery import _RESERVED_PARAMETERS

    own = _builder_parameters(builder)
    readout = _builder_parameters(
        getattr(importlib.import_module(_PB), "make_pulseq_epi"),
        exclude=_RESERVED_PARAMETERS,
    )
    flash = _builder_parameters(
        getattr(importlib.import_module(_PB), "make_pulseq_flash"),
        exclude=_RESERVED_PARAMETERS,
    )
    for key, value in flash.items():
        if key not in readout:
            value = dict(value)
            value["description"] = (
                "(readout 'gre'/'turboflash' only) " + value.get("description", "")
            ).strip()
            readout[key] = value
    for key, value in readout.items():
        own.setdefault(key, value)
    return own


def _scanner_schema() -> Dict[str, Any]:
    from ..sequence.scanner import ScannerParameters

    defaults = ScannerParameters()
    properties = {}
    for item in fields(ScannerParameters):
        value = getattr(defaults, item.name)
        properties[item.name] = {
            "type": "number",
            "default": value,
            "unit": _unit(item.name),
        }
    properties["max_grad_mtm"]["description"] = (
        "Gradient amplitude limit for the imaged nucleus. Default is a "
        "preclinical system; a clinical scanner is about 40 mT/m."
    )
    properties["max_slew_tms"][
        "description"
    ] = "Slew rate limit; a clinical scanner is about 150-200 T/m/s."
    return {
        "type": "object",
        "properties": properties,
        "additionalProperties": False,
        "description": "Scanner limits; omitted keys keep the defaults.",
    }


def list_sequences() -> List[Dict[str, Any]]:
    """Every sequence the API can build, with its GUI name."""
    return [
        {
            "name": name,
            "title": entry.title,
            "kind": entry.kind,
            "summary": entry.summary,
            "gui_source": entry.gui_source,
        }
        for name, entry in SEQUENCES.items()
    ]


def sequence_design_schema(name: str) -> Dict[str, Any]:
    """JSON Schema of a design for one sequence, with units and defaults."""
    entry = _entry(name)
    key = str(name).strip().lower()
    builder = entry.builder
    doc = inspect.getdoc(builder) or ""
    if key == "spsp_epi":
        from . import spsp_epi

        doc = (inspect.getdoc(spsp_epi) or "") + "\n\nEPI builder:\n" + doc
    return {
        "$schema": "https://json-schema.org/draft/2020-12/schema",
        "title": f"Bloch simulator sequence design: {entry.title}",
        "type": "object",
        "required": ["sequence"],
        "additionalProperties": False,
        "properties": {
            "schema_version": {"const": SEQUENCE_SCHEMA_VERSION},
            "sequence": {"const": key},
            "nucleus": {
                "type": "string",
                "enum": sorted(NUCLEUS_GAMMA_HZ_PER_T),
                "default": default_nucleus(key),
            },
            "scanner": _scanner_schema(),
            "parameters": {
                "type": "object",
                "additionalProperties": False,
                "properties": _parameter_table(key),
            },
        },
        "x-builder": f"{entry.module}.{entry.function}",
        "x-builder-documentation": doc,
    }


def default_nucleus(name: str) -> str:
    """Nucleus a design of this sequence assumes when it names none."""
    return "C13" if str(name).strip().lower() == "spsp_epi" else "H1"


def default_sequence(name: str, nucleus: Optional[str] = None) -> Dict[str, Any]:
    """A complete design with every parameter at the builder default."""
    key = str(name).strip().lower()
    _entry(key)
    nucleus = nucleus or default_nucleus(key)
    if key == "spsp_epi":
        from . import spsp_epi

        parameters = spsp_epi.default_parameters(nucleus)
    else:
        parameters = {
            param: spec["default"] for param, spec in _parameter_table(key).items()
        }
    if key == "inversion_recovery":
        own = set(_builder_parameters(SEQUENCES[key].builder))
        parameters = {k: v for k, v in parameters.items() if k in own}
    return {
        "schema_version": SEQUENCE_SCHEMA_VERSION,
        "sequence": key,
        "nucleus": nucleus,
        "scanner": {},
        "parameters": parameters,
    }


# --------------------------------------------------------------------------
# Validation and building
# --------------------------------------------------------------------------


def _finding(path: str, message: str, suggestion: Optional[str] = None):
    finding = {"path": path, "message": message}
    if suggestion:
        finding["suggestion"] = suggestion
    return finding


def _check_value(name: str, value: Any, spec: Mapping[str, Any]) -> Optional[str]:
    """Message when ``value`` does not match the parameter's JSON type."""
    if "enum" in spec:
        if value not in spec["enum"]:
            return f"must be one of {', '.join(spec['enum'])}"
        return None
    kind = spec.get("type")
    kinds = kind if isinstance(kind, list) else [kind]
    if value is None:
        return None if "null" in kinds or not kind else "must not be null"
    if "anyOf" in spec:
        branches = spec["anyOf"]
        if any(_check_value(name, value, branch) is None for branch in branches):
            return None
        if any(branch.get("type") == "string" for branch in branches):
            allowed = next(
                (branch["enum"] for branch in branches if "enum" in branch), None
            )
            if allowed:
                return f"must be one of {', '.join(allowed)} or a list of 3D vectors"
            return "must be a string or a list"
        return "must be a number or a list of numbers"
    if "boolean" in kinds:
        return None if isinstance(value, bool) else "must be true or false"
    if "integer" in kinds:
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            return "must be an integer"
        return None if float(value).is_integer() else "must be an integer"
    if "number" in kinds:
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            return "must be a number"
        return None if np.isfinite(value) else "must be finite"
    if "string" in kinds:
        return None if isinstance(value, str) else "must be a string"
    if "array" in kinds:
        if not isinstance(value, (list, tuple)):
            return "must be a list"
        item_type = spec.get("items", {}).get("type")
        for item in value:
            if item_type in {"number", "integer"} and (
                isinstance(item, bool) or not isinstance(item, (int, float))
            ):
                return f"must be a list of {item_type}s"
        return None
    return None


_LENGTH_UNITS_MM_HINT = 0.5  # metres
_TIME_UNITS_MS_HINT = {
    "echo_time_s": 0.5,
    "first_echo_time_s": 0.5,
    "echo_spacing_s": 0.1,
    "rf_duration_s": 0.1,
    "refocusing_duration_s": 0.1,
    "encoding_duration_s": 0.05,
    "spoiler_duration_s": 0.1,
    "crusher_duration_s": 0.1,
    "inversion_duration_s": 0.2,
}


def _plausibility(parameters: Mapping[str, Any]) -> List[Dict[str, str]]:
    warnings = []
    for name, value in parameters.items():
        values = value if isinstance(value, (list, tuple)) else [value]
        numbers = [
            float(item)
            for item in values
            if isinstance(item, (int, float)) and not isinstance(item, bool)
        ]
        if not numbers:
            continue
        largest = max(abs(item) for item in numbers)
        if name in _TIME_UNITS_MS_HINT and largest > _TIME_UNITS_MS_HINT[name]:
            warnings.append(
                _finding(
                    f"parameters.{name}",
                    f"{largest:g} s is unusually long; times are in seconds",
                    f"if you meant {largest:g} ms use {largest / 1000:g}",
                )
            )
        if (
            name.endswith("_m")
            and not name.endswith("offset_m")
            and largest > _LENGTH_UNITS_MM_HINT
        ):
            warnings.append(
                _finding(
                    f"parameters.{name}",
                    f"{largest:g} m is larger than a scanner bore; lengths "
                    "are in metres",
                    f"if you meant {largest:g} mm use {largest / 1000:g}",
                )
            )
        if name == "flip_angle_deg" and largest > 180:
            warnings.append(
                _finding(
                    f"parameters.{name}",
                    f"flip angle {largest:g}° is above 180°",
                )
            )
        if name.endswith("bandwidth_hz") and 0 < largest < 200:
            warnings.append(
                _finding(
                    f"parameters.{name}",
                    f"{largest:g} Hz is a very narrow bandwidth; it is in Hz",
                    f"if you meant {largest:g} kHz use {largest * 1000:g}",
                )
            )
    return warnings


def _acquisition_steps(parameters: Mapping[str, Any]) -> int:
    steps = 1
    matrix = parameters.get("matrix")
    if isinstance(matrix, (list, tuple)):
        for item in matrix[1:] if len(matrix) > 1 else matrix:
            if isinstance(item, (int, float)) and item > 0:
                steps *= int(item)
    for name in ("repetitions", "n_slices"):
        value = parameters.get(name)
        if isinstance(value, (int, float)) and value and value > 0:
            steps *= int(value)
    return steps


def _parameter_path(message: str, names) -> str:
    for name in sorted(names, key=len, reverse=True):
        if re.search(rf"\b{re.escape(name)}\b", message):
            return f"parameters.{name}"
    return "parameters"


def build_sequence(design: Mapping[str, Any]):
    """Run the builder for a design (no checks); returns the Pulseq object."""
    from ..sequence.scanner import ScannerParameters

    key = str(design["sequence"]).strip().lower()
    if key == "spsp_epi":
        from . import spsp_epi

        return spsp_epi.build(design)
    scanner = ScannerParameters(**dict(design.get("scanner") or {}))
    parameters = dict(design.get("parameters") or {})
    for name, value in list(parameters.items()):
        if isinstance(value, list):
            parameters[name] = tuple(value)
    nucleus = design.get("nucleus") or "H1"
    builder = SEQUENCES[key].builder
    return builder(**parameters, nucleus=nucleus, scanner_parameters=scanner)


def validate_sequence_design(design: Any) -> Dict[str, Any]:
    """Check a design and build it; ``{valid, errors, warnings, summary}``.

    Validation always runs the builder, so a valid design builds and passes
    Pulseq's timing check.  ``summary`` reports what was built: duration,
    TE/TR as realized, voxel size, readout and peak gradient/RF values.
    """
    errors: List[Dict[str, str]] = []
    warnings: List[Dict[str, str]] = []
    if not isinstance(design, Mapping):
        return {
            "valid": False,
            "errors": [_finding("", "a sequence design must be a JSON object")],
            "warnings": [],
        }
    for key in design:
        if key not in _DESIGN_KEYS:
            close = difflib.get_close_matches(str(key), _DESIGN_KEYS, n=1)
            errors.append(
                _finding(
                    str(key),
                    "unknown top-level key",
                    f"did you mean {close[0]!r}?" if close else None,
                )
            )
    version = design.get("schema_version", SEQUENCE_SCHEMA_VERSION)
    if version != SEQUENCE_SCHEMA_VERSION:
        errors.append(
            _finding(
                "schema_version",
                f"unsupported version {version!r}; this server reads "
                f"{SEQUENCE_SCHEMA_VERSION}",
            )
        )
    name = design.get("sequence")
    try:
        _entry(name)
    except ValueError as error:
        errors.append(_finding("sequence", str(error)))
        return {"valid": False, "errors": errors, "warnings": warnings}
    key = str(name).strip().lower()
    nucleus = design.get("nucleus") or default_nucleus(key)
    if nucleus not in NUCLEUS_GAMMA_HZ_PER_T:
        errors.append(
            _finding(
                "nucleus",
                f"unknown nucleus {nucleus!r}",
                f"one of {', '.join(sorted(NUCLEUS_GAMMA_HZ_PER_T))}",
            )
        )
    scanner = design.get("scanner") or {}
    scanner_spec = _scanner_schema()["properties"]
    if not isinstance(scanner, Mapping):
        errors.append(_finding("scanner", "must be an object"))
        scanner = {}
    for item, value in scanner.items():
        if item not in scanner_spec:
            close = difflib.get_close_matches(str(item), scanner_spec, n=1)
            errors.append(
                _finding(
                    f"scanner.{item}",
                    "unknown scanner setting",
                    f"did you mean {close[0]!r}?" if close else None,
                )
            )
        elif (
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not np.isfinite(value)
            or value < 0
        ):
            errors.append(_finding(f"scanner.{item}", "must be a number ≥ 0"))
    parameters = design.get("parameters") or {}
    if not isinstance(parameters, Mapping):
        errors.append(_finding("parameters", "must be an object"))
        parameters = {}
    if key == "spsp_epi":
        if errors:
            return {"valid": False, "errors": errors, "warnings": warnings}
        return _validate_spsp_epi(design, nucleus, scanner)
    table = _parameter_table(key)
    for item, value in parameters.items():
        if item not in table:
            if item in _HIDDEN_PARAMETERS:
                hint = (
                    "set it at the top level"
                    if item in {"nucleus", "scanner_parameters"}
                    else "for spectral-spatial pulses use sequence 'spsp_epi'; "
                    "custom pulses need the GUI or Python"
                )
                errors.append(_finding(f"parameters.{item}", "not settable here", hint))
                continue
            close = difflib.get_close_matches(str(item), table, n=2)
            errors.append(
                _finding(
                    f"parameters.{item}",
                    f"{SEQUENCES[key].function} has no parameter {item!r}",
                    f"did you mean {' or '.join(map(repr, close))}?" if close else None,
                )
            )
            continue
        problem = _check_value(item, value, table[item])
        if problem:
            errors.append(_finding(f"parameters.{item}", problem))
    if errors:
        return {"valid": False, "errors": errors, "warnings": warnings}
    warnings.extend(_plausibility(parameters))
    steps = _acquisition_steps(parameters)
    if steps > MAX_ACQUISITION_STEPS:
        errors.append(
            _finding(
                "parameters",
                f"{steps:,} phase-encoding steps × repetitions × slices exceed "
                f"{MAX_ACQUISITION_STEPS:,}",
                "build very long protocols in the GUI or in Python",
            )
        )
        return {"valid": False, "errors": errors, "warnings": warnings}
    try:
        sequence = build_sequence(design)
    except (ValueError, TypeError, ArithmeticError) as error:
        message = str(error)
        errors.append(_finding(_parameter_path(message, table), message))
        return {"valid": False, "errors": errors, "warnings": warnings}
    except Exception as error:  # pypulseq raises plain Exceptions
        errors.append(_finding("parameters", f"{type(error).__name__}: {error}"))
        return {"valid": False, "errors": errors, "warnings": warnings}
    ok, report = sequence.check_timing()
    if not ok:
        errors.append(
            _finding(
                "parameters",
                "Pulseq timing check failed: " + "; ".join(map(str, report[:5])),
            )
        )
        return {"valid": False, "errors": errors, "warnings": warnings}
    program = _program_from_sequence(sequence)
    summary = summarize_sequence(sequence, program, nucleus, scanner)
    warnings.extend(summary.pop("_warnings", []))
    warnings.extend(_realized_timing_warnings(parameters, summary))
    return {"valid": True, "errors": [], "warnings": warnings, "summary": summary}


def _validate_spsp_epi(design, nucleus, scanner) -> Dict[str, Any]:
    """Validation of a spectral-spatial EPI design (see :mod:`.spsp_epi`)."""
    from ..sequence.pulseq_builders import make_pulseq_epi
    from ..sequence.scanner import ScannerParameters
    from . import spsp_epi

    parameters = design.get("parameters") or {}
    warnings = _plausibility(
        {k: v for k, v in parameters.items() if k not in spsp_epi._OWN_PARAMETERS}
    )
    try:
        compiled = spsp_epi.compile_design(design)
    except spsp_epi.SpspDesignError as error:
        return {"valid": False, "errors": error.errors, "warnings": warnings}
    steps = _acquisition_steps(compiled.epi_kwargs)
    if steps > MAX_ACQUISITION_STEPS:
        return {
            "valid": False,
            "errors": [
                _finding(
                    "parameters.cycle.frames",
                    f"{steps:,} phase-encoding steps × repetitions × slices "
                    f"exceed {MAX_ACQUISITION_STEPS:,}",
                    "fewer frames, slices or a smaller matrix",
                )
            ],
            "warnings": warnings,
        }
    try:
        sequence = make_pulseq_epi(**compiled.epi_kwargs)
    except (ValueError, TypeError, ArithmeticError) as error:
        message = str(error)
        return {
            "valid": False,
            "errors": [
                _finding(_parameter_path(message, spsp_epi.parameter_table()), message)
            ],
            "warnings": warnings,
        }
    ok, report = sequence.check_timing()
    if not ok:
        return {
            "valid": False,
            "errors": [
                _finding(
                    "parameters",
                    "Pulseq timing check failed: " + "; ".join(map(str, report[:5])),
                )
            ],
            "warnings": warnings,
        }
    program = _program_from_sequence(sequence)
    summary = summarize_sequence(sequence, program, nucleus, scanner)
    warnings.extend(summary.pop("_warnings", []))
    warnings.extend(_realized_timing_warnings(parameters, summary))
    # The EPI definitions describe the first pulse only; give the per-step view.
    for name in ("flip_angle_deg", "rf_duration_s", "rf_bandwidth_hz"):
        summary.pop(name, None)
    summary["flip_angle_deg"] = {
        m["name"]: m["flip_angle_deg"] for m in compiled.metabolites if m["excite"]
    }
    summary["repetition_time_s"] = compiled.step_time_s
    summary["rf_duration_s"] = max(
        float(d.pulse.duration_s) for d in compiled.targets.values()
    )
    spsp_warnings, spsp_summary = spsp_epi.check_and_summarize(
        compiled, nucleus, ScannerParameters(**dict(scanner or {}))
    )
    warnings.extend(spsp_warnings)
    summary["spsp"] = spsp_summary
    return {"valid": True, "errors": [], "warnings": warnings, "summary": summary}


_REALIZED_TIMING = (
    ("echo_time_s", "echo_time_s"),
    ("effective_echo_time_s", "echo_time_s"),
    ("repetition_time_s", "repetition_time_s"),
)


def _realized_timing_warnings(parameters, summary) -> List[Dict[str, str]]:
    """Requested TE/TR that the builder had to round or lengthen."""
    warnings = []
    for requested_name, built_name in _REALIZED_TIMING:
        requested = parameters.get(requested_name)
        built = summary.get(built_name)
        if not isinstance(requested, (int, float)) or isinstance(requested, bool):
            continue
        if not isinstance(built, (int, float)) or requested <= 0:
            continue
        if abs(built - requested) > 0.01 * requested:
            warnings.append(
                _finding(
                    f"parameters.{requested_name}",
                    f"requested {requested * 1e3:.3g} ms, built "
                    f"{built * 1e3:.4g} ms (raster or echo-spacing constraints)",
                )
            )
    return warnings


def _program_from_sequence(sequence):
    import tempfile

    from ..sequence.pulseq import load_pulseq

    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / "design.seq"
        sequence.write(str(path))
        return load_pulseq(path)


_SUMMARY_DEFINITIONS = {
    "Name": "name",
    "FOV": "fov_m",
    "MatrixSize": "matrix",
    "TE": "echo_time_s",
    "TR": "repetition_time_s",
    "FlipAngleDeg": "flip_angle_deg",
    "SliceThickness": "slice_thickness_m",
    "SamplingBandwidth": "sampling_bandwidth_hz",
    "SpectralBandwidth": "spectral_bandwidth_hz",
    "SpectralPoints": "spectral_points",
    "Repetitions": "repetitions",
    "AcquisitionInterval": "acquisition_interval_s",
    "RFPulseType": "rf_pulse_type",
    "RFDuration": "rf_duration_s",
    "RFBandwidth": "rf_bandwidth_hz",
    "EchoTrainLength": "echo_train_length",
    "EchoSpacing": "echo_spacing_s",
    "VoxelSize": "voxel_size_m",
    "InversionTimes": "inversion_times_s",
    "InversionTime": "inversion_time_s",
    "InversionSlabFactor": "inversion_slab_factor",
    "ASLImageTypes": "asl_image_types",
    "DiffusionBValues": "diffusion_b_values_s_per_mm2",
    "DiffusionGradientDuration": "diffusion_gradient_duration_s",
    "DiffusionGradientSeparation": "diffusion_gradient_separation_s",
}


def summarize_sequence(
    sequence, program, nucleus: str = "H1", scanner: Optional[Mapping] = None
) -> Dict[str, Any]:
    """What was built: timing, geometry, readout, peak gradient and B1."""
    from ..sequence.scanner import ScannerParameters

    definitions = dict(getattr(sequence, "definitions", {}) or {})
    return summarize_program(
        program, definitions, nucleus, ScannerParameters(**dict(scanner or {}))
    )


def summarize_program(program, definitions, nucleus, limits=None) -> Dict[str, Any]:
    gamma = NUCLEUS_GAMMA_HZ_PER_T.get(nucleus, NUCLEUS_GAMMA_HZ_PER_T["H1"])
    summary: Dict[str, Any] = {"nucleus": nucleus}
    for source, target in _SUMMARY_DEFINITIONS.items():
        if source in definitions:
            summary[target] = _json_ready(definitions[source])
    fov = definitions.get("FOV")
    matrix = definitions.get("MatrixSize")
    if (
        "voxel_size_m" not in summary
        and isinstance(fov, (list, tuple))
        and isinstance(matrix, (list, tuple))
    ):
        summary["voxel_size_m"] = [
            float(f) / float(n) for f, n in zip(fov, matrix) if n
        ]
    adcs = program.adc_events
    rfs = program.rf_events
    summary.update(
        {
            "duration_s": float(program.duration_s),
            "rf_pulses": len(rfs),
            "adc_readouts": len(adcs),
            "adc_samples_total": int(sum(event.num_samples for event in adcs)),
        }
    )
    if adcs:
        summary["samples_per_readout"] = int(adcs[0].num_samples)
        summary["readout_dwell_s"] = float(adcs[0].dwell_s)
        summary["readout_duration_s"] = float(adcs[0].num_samples * adcs[0].dwell_s)
    warnings: List[Dict[str, str]] = []
    peak_grad = {}
    peak_slew = {}
    for axis in "xyz":
        samples = [
            event
            for event in program.gradient_events
            if event.axis == axis and event.samples_hz_per_m.size
        ]
        if not samples:
            continue
        peak_grad[axis] = (
            max(float(np.max(np.abs(e.samples_hz_per_m))) for e in samples)
            / gamma
            * 1e3
        )
        slews = [
            float(np.max(np.abs(np.diff(e.samples_hz_per_m)))) / e.raster_s
            for e in samples
            if e.samples_hz_per_m.size > 1
        ]
        if slews:
            peak_slew[axis] = max(slews) / gamma
    if peak_grad:
        summary["peak_gradient_mtm"] = {k: round(v, 3) for k, v in peak_grad.items()}
    if peak_slew:
        summary["peak_slew_tms"] = {k: round(v, 1) for k, v in peak_slew.items()}
    if rfs:
        peak_b1 = max(float(np.max(np.abs(event.samples_hz))) for event in rfs)
        summary["peak_b1_ut"] = round(peak_b1 / gamma * 1e6, 3)
    if limits is not None and peak_grad:
        largest = max(peak_grad.values())
        if largest > 0.95 * limits.max_grad_mtm:
            warnings.append(
                _finding(
                    "scanner.max_grad_mtm",
                    f"gradients reach {largest:.1f} mT/m of the "
                    f"{limits.max_grad_mtm:g} mT/m limit",
                )
            )
    if summary["duration_s"] > 1800:
        warnings.append(
            _finding(
                "parameters",
                f"the sequence lasts {summary['duration_s'] / 60:.0f} min; "
                "simulations of it will be slow",
            )
        )
    summary["_warnings"] = warnings
    return summary


# --------------------------------------------------------------------------
# Files
# --------------------------------------------------------------------------


def design_path_for(seq_path: Path) -> Path:
    return seq_path.with_name(seq_path.name[: -len(".seq")] + DESIGN_SUFFIX)


def write_sequence_files(design: Mapping[str, Any], seq_path: Path) -> Path:
    """Write the ``.seq`` and the design next to it; returns the design path."""
    sequence = build_sequence(design)
    sequence.write(str(seq_path))
    target = design_path_for(seq_path)
    clean = {key: design[key] for key in _DESIGN_KEYS if key in design}
    clean.setdefault("schema_version", SEQUENCE_SCHEMA_VERSION)
    target.write_text(json.dumps(_json_ready(clean), indent=2), encoding="utf-8")
    return target


def load_sequence_report(seq_path: Path) -> Dict[str, Any]:
    """Summary of a ``.seq`` file and, when saved by the API, its design.

    A GUI project (``.blochproj``) gives the sequence program stored in it.
    """
    program = load_program(seq_path)
    if str(seq_path).lower().endswith(".blochproj"):
        from .projects import load_project_nucleus

        definitions = dict(program.metadata.get("definitions", {}) or {})
        summary = summarize_program(
            program, definitions, load_project_nucleus(seq_path)
        )
        summary.pop("_warnings", None)
        return {
            "path": str(seq_path),
            "summary": summary,
            "editable": False,
            "design": None,
            "note": "The sequence program stored in a GUI project; load_project "
            "shows its GUI settings. To change it, start from default_sequence "
            "and rebuild.",
        }
    definitions = dict(program.metadata.get("definitions", {}) or {})
    design = None
    sidecar = design_path_for(seq_path)
    if sidecar.is_file():
        design = json.loads(sidecar.read_text(encoding="utf-8"))
    nucleus = (design or {}).get("nucleus") or str(definitions.get("Nucleus", "H1"))
    summary = summarize_program(program, definitions, nucleus)
    summary.pop("_warnings", None)
    return {
        "path": str(seq_path),
        "summary": summary,
        "editable": design is not None,
        "design": design,
        "note": (
            "Edit the design, validate_sequence it, then save_sequence under a "
            "new name."
            if design is not None
            else "No design file next to this .seq: it was not written by "
            "save_sequence. You can render and inspect it, but to change it "
            "start from default_sequence and rebuild."
        ),
    }


def load_program(seq_path: Path):
    """Sequence program of a ``.seq`` file or a GUI project."""
    if str(seq_path).lower().endswith(".blochproj"):
        from .projects import load_project_program

        return load_project_program(seq_path)
    from ..sequence.pulseq import load_pulseq

    return load_pulseq(seq_path)


# --------------------------------------------------------------------------
# Examples
# --------------------------------------------------------------------------


def _examples_root():
    return resources.files("blochsimulator.agent_api").joinpath(_EXAMPLES_DIRECTORY)


def list_sequence_examples() -> List[Dict[str, Any]]:
    """Example sequence designs; the test suite builds and reloads each one."""
    entries = []
    for path in sorted(_examples_root().iterdir(), key=lambda item: item.name):
        if not path.name.endswith(".json"):
            continue
        data = json.loads(path.read_text(encoding="utf-8"))
        entries.append(
            {
                "name": path.name[: -len(".json")],
                "title": data.get("title", ""),
                "description": data.get("description", ""),
                "sequence": data.get("design", {}).get("sequence"),
            }
        )
    return entries


def get_sequence_example(name: str) -> Dict[str, Any]:
    path = _examples_root().joinpath(f"{name}.json")
    if not path.is_file():
        available = ", ".join(item["name"] for item in list_sequence_examples())
        raise ValueError(f"unknown sequence example {name!r}; available: {available}")
    return {"name": name, **json.loads(path.read_text(encoding="utf-8"))}


def program_window(program, window_s: Optional[Tuple[float, float]] = None):
    """Default plot window: start to the first RF after the first readout."""
    if window_s is not None:
        start, end = (float(value) for value in window_s)
        if not end > start >= 0:
            raise ValueError("time window must be [start, end] with end > start ≥ 0")
        return start, min(end, float(program.duration_s))
    adcs = program.adc_events
    if not adcs:
        return 0.0, float(program.duration_s)
    first = adcs[0]
    later_rf = [
        event.start_s for event in program.rf_events if event.start_s > first.end_s
    ]
    next_rf = later_rf[0] if later_rf else float(program.duration_s)
    # Stop shortly after the last readout before the next RF, not at the
    # end of a long dead time (e.g. a 2 s TR after a 0.5 s FID).
    last_adc_end = max(
        event.end_s + event.dwell_s for event in adcs if event.start_s < next_rf
    )
    if next_rf <= 2 * last_adc_end:  # short TR: show it whole, spoilers too
        end = next_rf
    else:
        end = 1.1 * last_adc_end + 1e-3
    return 0.0, float(end)


# --------------------------------------------------------------------------
# Diagram
# --------------------------------------------------------------------------

_MAX_PLOTTED_EVENTS = 4000


def render_sequence_png(
    program,
    nucleus: str = "H1",
    *,
    window_s: Optional[Tuple[float, float]] = None,
    title: Optional[str] = None,
) -> Tuple[bytes, Dict[str, Any]]:
    """Sequence diagram (RF |B1| and phase, Gx/Gy/Gz, ADC) as PNG bytes.

    Without ``window_s`` it shows the start of the sequence up to the first
    RF pulse after the first readout: one complete TR including preparation.
    """
    import io

    import matplotlib

    matplotlib.use("Agg", force=False)
    from matplotlib.figure import Figure

    gamma = NUCLEUS_GAMMA_HZ_PER_T.get(nucleus, NUCLEUS_GAMMA_HZ_PER_T["H1"])
    start, end = program_window(program, window_s)
    to_ms = 1e3

    def visible(events):
        chosen = [e for e in events if e.end_s >= start and e.start_s < end]
        return chosen[:_MAX_PLOTTED_EVENTS]

    figure = Figure(figsize=(11, 7.2), dpi=100, layout="constrained")
    axes = figure.subplots(5, 1, sharex=True, height_ratios=[1.2, 0.6, 1, 1, 1])
    rf_axis, phase_axis, *gradient_axes = axes

    rf_events = visible(program.rf_events)
    for event in rf_events:
        times = (
            event.start_s + (np.arange(event.samples_hz.size) + 0.5) * event.raster_s
        )
        amplitude = np.abs(event.samples_hz) / gamma * 1e6
        rf_axis.plot(times * to_ms, amplitude, color="tab:red", lw=1)
        rf_axis.fill_between(times * to_ms, 0, amplitude, color="tab:red", alpha=0.2)
        mask = amplitude > 0.02 * max(float(amplitude.max()), 1e-12)
        phase = np.degrees(np.angle(event.samples_hz) + event.phase_offset_rad)
        phase_axis.plot(
            times[mask] * to_ms,
            (phase[mask] + 180) % 360 - 180,
            ".",
            color="tab:red",
            ms=1.5,
        )
    rf_axis.set_ylabel("|B1| (µT)")
    phase_axis.set_ylabel("RF phase (°)")
    phase_axis.set_ylim(-190, 190)
    phase_axis.set_yticks([-180, 0, 180])

    for axis_name, plot_axis in zip("xyz", gradient_axes):
        for event in visible(
            [e for e in program.gradient_events if e.axis == axis_name]
        ):
            samples = event.samples_hz_per_m / gamma * 1e3
            edges = event.start_s + np.arange(samples.size + 1) * event.raster_s
            plot_axis.stairs(samples, edges * to_ms, color="tab:blue", lw=1)
        plot_axis.axhline(0, color="0.7", lw=0.5)
        plot_axis.set_ylabel(f"G{axis_name} (mT/m)")

    adc_events = visible(program.adc_events)
    for event in adc_events:
        for plot_axis in axes:
            plot_axis.axvspan(
                event.start_s * to_ms,
                (event.end_s + event.dwell_s) * to_ms,
                color="tab:green",
                alpha=0.12,
                lw=0,
            )
    for plot_axis in axes:
        plot_axis.grid(alpha=0.25)
    gradient_axes[-1].set_xlabel("time (ms); green = ADC")
    gradient_axes[-1].set_xlim(start * to_ms, end * to_ms)
    figure.suptitle(
        (title or "Sequence")
        + f" — {nucleus}, {start * to_ms:.2f}–{end * to_ms:.2f} ms of "
        f"{program.duration_s * to_ms:.1f} ms"
    )
    buffer = io.BytesIO()
    figure.savefig(buffer, format="png")
    caption = {
        "window_ms": [round(start * to_ms, 4), round(end * to_ms, 4)],
        "duration_ms": round(program.duration_s * to_ms, 4),
        "rf_pulses_shown": len(rf_events),
        "adc_readouts_shown": len(adc_events),
        "panels": [
            "|B1| in µT (red)",
            "RF phase in degrees",
            "Gx, Gy, Gz in mT/m (blue)",
            "ADC windows shaded green",
        ],
        "note": "pass time_window_ms to look at another part of the sequence",
    }
    return buffer.getvalue(), caption
