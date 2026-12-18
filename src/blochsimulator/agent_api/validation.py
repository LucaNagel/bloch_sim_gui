"""Check a phantom design and report every problem with the field it concerns.

``PhantomDesign.validate`` stops at the first problem and names no field.
An assistant that writes a design needs all problems at once, each with a
path such as ``shapes[0].peaks[1].t2_star_s`` and a reason, to correct it in
one step.  :func:`validate_phantom_design` therefore checks in three passes:

1. structure and value limits against :func:`phantom_design_schema`,
2. rules that span fields (unique names, curves, ppm ranges),
3. plausibility (shapes outside the FOV, peaks outside the spectral window,
   shapes thinner than a voxel, T2* above 2 T1, very large matrices).

Errors make the design unusable; warnings point at likely mistakes that the
simulator still accepts.  Finally the design is parsed with
``PhantomDesign.from_dict`` and validated as the GUI would, so a design that
passes here also loads there.
"""

from __future__ import annotations

import difflib
import json
import math
import warnings
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

import numpy as np

from ..phantom_design import PhantomDesign
from ..units import NUCLEUS_GAMMA_HZ_PER_T
from .schema import SCHEMA_VERSION, phantom_design_schema

# Above this many voxels a design is slow to rasterize and simulate.
LARGE_VOXEL_COUNT = 2_000_000
# Shapes thinner than this many voxels along an axis are poorly resolved.
MIN_VOXELS_ACROSS_SHAPE = 2.0
# ``build`` is refused above this many voxels to keep a check quick.
MAX_BUILD_VOXELS = 300_000


@dataclass
class Finding:
    severity: str
    path: str
    message: str
    value: Any = None
    suggestion: Optional[str] = None

    def as_dict(self) -> Dict[str, Any]:
        result: Dict[str, Any] = {
            "severity": self.severity,
            "path": self.path,
            "message": self.message,
        }
        if self.value is not None:
            result["value"] = self.value
        if self.suggestion is not None:
            result["suggestion"] = self.suggestion
        return result


@dataclass
class _Report:
    findings: List[Finding] = field(default_factory=list)

    def error(self, path, message, value=None, suggestion=None):
        self.findings.append(Finding("error", path, message, value, suggestion))

    def warning(self, path, message, value=None, suggestion=None):
        self.findings.append(Finding("warning", path, message, value, suggestion))

    @property
    def has_errors(self) -> bool:
        return any(item.severity == "error" for item in self.findings)


def _join(path: str, key: str) -> str:
    return key if not path else f"{path}.{key}"


def _plain(value: Any) -> Any:
    """Shorten a value for a finding: no long arrays or nested objects."""
    if isinstance(value, (dict, list, tuple)):
        text = repr(value)
        return text if len(text) <= 80 else text[:77] + "..."
    return value


# --------------------------------------------------------------------------
# Pass 1: schema
# --------------------------------------------------------------------------


class _SchemaChecker:
    """The subset of JSON Schema that :func:`phantom_design_schema` uses."""

    def __init__(self, schema: Dict[str, Any], report: _Report):
        self.definitions = schema.get("$defs", {})
        self.report = report

    def resolve(self, schema: Dict[str, Any]) -> Dict[str, Any]:
        reference = schema.get("$ref")
        if reference is None:
            return schema
        return self.definitions[reference.rsplit("/", 1)[-1]]

    def check(self, value: Any, schema: Dict[str, Any], path: str) -> None:
        schema = self.resolve(schema)
        if "anyOf" in schema:
            if value is None and any(
                option.get("type") == "null" for option in schema["anyOf"]
            ):
                return
            options = [
                option for option in schema["anyOf"] if option.get("type") != "null"
            ]
            if len(options) == 1:
                self.check(value, options[0], path)
            return
        if "enum" in schema:
            if value not in schema["enum"]:
                allowed = ", ".join(json.dumps(item) for item in schema["enum"])
                match = (
                    difflib.get_close_matches(
                        str(value), [str(item) for item in schema["enum"]], 1
                    )
                    if isinstance(value, str)
                    else []
                )
                self.report.error(
                    path,
                    f"must be one of {allowed}",
                    _plain(value),
                    f"use {match[0]!r}" if match else None,
                )
            return
        if "const" in schema and value != schema["const"]:
            self.report.error(path, f"must be {schema['const']!r}", _plain(value))
            return
        expected = schema.get("type")
        if expected is not None and not self._type_ok(value, expected, path):
            return
        if expected in {"number", "integer"}:
            self._check_number(value, schema, path)
        elif expected == "array":
            self._check_array(value, schema, path)
        elif expected == "object":
            self._check_object(value, schema, path)
        elif expected == "string" and path.endswith("name") and not value.strip():
            self.report.error(path, "must not be empty", value)

    def _type_ok(self, value: Any, expected: str, path: str) -> bool:
        if expected == "null":
            ok = value is None
        elif expected == "boolean":
            ok = isinstance(value, bool)
        elif expected == "integer":
            ok = (
                isinstance(value, (int, float))
                and not isinstance(value, bool)
                and math.isfinite(value)
                and float(value).is_integer()
            )
        elif expected == "number":
            ok = isinstance(value, (int, float)) and not isinstance(value, bool)
            if ok and not math.isfinite(value):
                self.report.error(path, "must be a finite number", repr(value))
                return False
        elif expected == "string":
            ok = isinstance(value, str)
        elif expected == "array":
            ok = isinstance(value, (list, tuple))
        elif expected == "object":
            ok = isinstance(value, dict)
        else:
            ok = True
        if not ok:
            self.report.error(
                path,
                f"must be of type {expected}",
                _plain(value),
                (
                    "give a list of three numbers [x, y, z]"
                    if expected == "array" and isinstance(value, (int, float))
                    else None
                ),
            )
        return ok

    def _check_number(self, value, schema, path) -> None:
        if "minimum" in schema and value < schema["minimum"]:
            self.report.error(path, f"must be >= {schema['minimum']}", value)
        if "exclusiveMinimum" in schema and value <= schema["exclusiveMinimum"]:
            self.report.error(path, f"must be > {schema['exclusiveMinimum']}", value)
        if "maximum" in schema and value > schema["maximum"]:
            self.report.error(path, f"must be <= {schema['maximum']}", value)

    def _check_array(self, value, schema, path) -> None:
        count = len(value)
        low = schema.get("minItems")
        high = schema.get("maxItems")
        if low is not None and low == high and count != low:
            self.report.error(path, f"must contain exactly {low} values", _plain(value))
            return
        if low is not None and count < low:
            self.report.error(path, f"must contain at least {low} item(s)", count)
        if high is not None and count > high:
            self.report.error(path, f"must contain at most {high} item(s)", count)
        item_schema = schema.get("items")
        if item_schema is not None:
            for index, item in enumerate(value):
                self.check(item, item_schema, f"{path}[{index}]")

    def _check_object(self, value, schema, path) -> None:
        properties = schema.get("properties", {})
        for name in schema.get("required", ()):
            if name not in value:
                self.report.error(_join(path, name), "is required")
        for name, item in value.items():
            if name in properties:
                self.check(item, properties[name], _join(path, name))
            elif schema.get("additionalProperties") is False:
                match = difflib.get_close_matches(name, list(properties), 1, 0.6)
                self.report.warning(
                    _join(path, name),
                    "unknown field; the loader ignores it",
                    suggestion=f"did you mean {match[0]!r}?" if match else None,
                )


# --------------------------------------------------------------------------
# Pass 2: rules across fields
# --------------------------------------------------------------------------


def _list(value) -> list:
    return value if isinstance(value, list) else []


def _dict_items(value):
    return [
        (index, item)
        for index, item in enumerate(_list(value))
        if isinstance(item, dict)
    ]


def _check_unique(items, path: str, what: str, report: _Report) -> None:
    seen: Dict[str, int] = {}
    for index, item in items:
        name = item.get("name")
        if not isinstance(name, str):
            continue
        if name in seen:
            report.error(
                f"{path}[{index}].name",
                f"duplicate {what} name (also {path}[{seen[name]}])",
                name,
                "give every entry its own name",
            )
        else:
            seen[name] = index


def _check_curve(curve, path: str, report: _Report) -> None:
    if not isinstance(curve, dict):
        return
    times = curve.get("times_s")
    values = curve.get("values")
    if isinstance(times, list) and isinstance(values, list):
        if len(times) != len(values):
            report.error(
                _join(path, "values"),
                f"must have as many entries as times_s ({len(times)})",
                len(values),
            )
        numeric = [item for item in times if isinstance(item, (int, float))]
        if len(numeric) == len(times) and any(
            later <= earlier for earlier, later in zip(numeric, numeric[1:])
        ):
            report.error(_join(path, "times_s"), "must be strictly increasing")
        if any(isinstance(item, (int, float)) and item < 0 for item in values):
            report.error(_join(path, "values"), "must not be negative")


def _check_cross_fields(data: Dict[str, Any], report: _Report) -> None:
    shapes = _dict_items(data.get("shapes"))
    _check_unique(shapes, "shapes", "shape", report)
    _check_unique(
        _dict_items(data.get("kinetic_regions")), "kinetic_regions", "region", report
    )
    for index, shape in shapes:
        path = f"shapes[{index}]"
        peaks = _dict_items(shape.get("peaks"))
        # Components are keyed "<shape>: <peak>", so a repeated peak name
        # in one shape would overwrite the earlier one.
        _check_unique(peaks, f"{path}.peaks", "peak", report)
        if shape.get("b0_hz") is not None and shape.get("b0_ppm") not in (None, 0, 0.0):
            report.error(
                f"{path}.b0_hz",
                "cannot be combined with b0_ppm",
                suggestion="remove the deprecated b0_hz",
            )
        for peak_index, peak in peaks:
            if peak.get("frequency_hz") is not None and peak.get(
                "frequency_ppm"
            ) not in (None, 0, 0.0):
                report.error(
                    f"{path}.peaks[{peak_index}].frequency_hz",
                    "cannot be combined with frequency_ppm",
                    suggestion="remove the deprecated frequency_hz",
                )
    legacy_b0 = [shape.get("b0_hz") is not None for _, shape in shapes]
    if any(legacy_b0) and not all(legacy_b0):
        report.error("shapes", "mixes ppm and deprecated Hz B0 offsets")

    ppm_range = data.get("simulation_ppm_range")
    if (
        isinstance(ppm_range, list)
        and len(ppm_range) == 2
        and all(isinstance(item, (int, float)) for item in ppm_range)
        and ppm_range[0] >= ppm_range[1]
    ):
        report.error(
            "simulation_ppm_range", "must run from low to high", _plain(ppm_range)
        )

    for name in ("pyruvate_inflow_curve", "pyruvate_inflow_polarization_curve"):
        _check_curve(data.get(name), name, report)
    if (
        data.get("pyruvate_inflow_polarization_curve") is not None
        and data.get("pyruvate_inflow_curve") is None
    ):
        report.error(
            "pyruvate_inflow_polarization_curve",
            "requires pyruvate_inflow_curve",
        )
    pyruvate = data.get("pyruvate_peak_name", "Pyruvate")
    lactate = data.get("lactate_peak_name", "Lactate")
    if isinstance(pyruvate, str) and pyruvate == lactate:
        report.error(
            "lactate_peak_name", "must differ from pyruvate_peak_name", lactate
        )
    if data.get("dce_enabled") and data.get("dynamic_enabled"):
        report.error(
            "dce_enabled",
            "cannot be combined with dynamic_enabled (13C pyruvate-lactate kinetics)",
        )
    if (
        data.get("barrier_transmission_prob", 0.0)
        and data.get("barrier_permeability_m_s") is not None
        and float(data.get("barrier_permeability_m_s") or 0.0) > 0.0
    ):
        report.error(
            "barrier_permeability_m_s",
            "cannot be combined with barrier_transmission_prob > 0",
        )
    for name in ("flow_pulsatility_curve", "dce_aif_curve"):
        _check_curve(data.get(name), name, report)
    for index, shape in shapes:
        path = f"shapes[{index}]"
        if (
            shape.get("sector_angle_deg") is not None
            and shape.get("kind") != "cylinder"
        ):
            report.error(
                f"{path}.sector_angle_deg",
                "is only supported when kind is 'cylinder'",
            )
        dce = shape.get("dce")
        if isinstance(dce, dict):
            _check_curve(
                dce.get("custom_delta_r1_curve"),
                f"{path}.dce.custom_delta_r1_curve",
                report,
            )
            _check_curve(
                dce.get("custom_delta_r2_curve"),
                f"{path}.dce.custom_delta_r2_curve",
                report,
            )
            if dce.get("mode") == "tofts":
                ve = float(dce.get("ve", 0.2))
                vp = float(dce.get("vp", 0.02))
                ktrans = float(dce.get("ktrans_min_inv", 0.0))
                if ve + vp > 1.0 + 1e-9:
                    report.error(f"{path}.dce.ve", "ve + vp must not exceed 1")
                if ktrans > 0.0 and ve <= 0.0:
                    report.error(
                        f"{path}.dce.ve", "ve must be > 0 when ktrans_min_inv > 0"
                    )


# --------------------------------------------------------------------------
# Pass 3: plausibility of the parsed design
# --------------------------------------------------------------------------


def _rotation(degrees) -> np.ndarray:
    angles = np.deg2rad(np.asarray(degrees, dtype=float))
    cx, cy, cz = np.cos(angles)
    sx, sy, sz = np.sin(angles)
    rotation_x = np.asarray(((1, 0, 0), (0, cx, -sx), (0, sx, cx)))
    rotation_y = np.asarray(((cy, 0, sy), (0, 1, 0), (-sy, 0, cy)))
    rotation_z = np.asarray(((cz, -sz, 0), (sz, cz, 0), (0, 0, 1)))
    return rotation_z @ rotation_y @ rotation_x


def _half_extent(kind: str, half_size: np.ndarray, rotation: np.ndarray) -> np.ndarray:
    """Half widths of the axis-aligned bounding box of a rotated shape."""
    scaled = rotation * half_size[None, :]
    if kind == "box":
        return np.sum(np.abs(scaled), axis=1)
    if kind == "cylinder":
        return np.hypot(scaled[:, 0], scaled[:, 1]) + np.abs(scaled[:, 2])
    return np.sqrt(np.sum(scaled**2, axis=1))


def _check_plausibility(design: PhantomDesign, report: _Report) -> Dict[str, Any]:
    nucleus = design.nucleus or ("C13" if design.dynamic_enabled else "H1")
    if design.nucleus is None:
        report.warning(
            "nucleus",
            f"not set; the simulator assumes {nucleus}",
            suggestion="set nucleus explicitly",
        )
    larmor_hz = NUCLEUS_GAMMA_HZ_PER_T[nucleus] * design.field_strength_t
    fov = np.asarray(design.fov_m, dtype=float)
    matrix = np.asarray(design.shape, dtype=float)
    voxel = fov / matrix

    simulated_matrix = design.simulation_shape
    voxel_count = int(np.prod(simulated_matrix))
    if voxel_count > LARGE_VOXEL_COUNT:
        report.warning(
            "shape",
            f"{voxel_count:,} voxels will be slow to rasterize and simulate",
            list(design.shape),
            "reduce the matrix or set simulation_fov_m to the region you need",
        )

    window_center = design.effective_spectral_window_center_ppm
    window_half = design.spectral_bandwidth_ppm / 2.0
    peak_summary = []
    included_peaks = 0
    total_amplitude = 0.0
    for index, shape in enumerate(design.shapes):
        path = f"shapes[{index}]"
        half = _half_extent(
            shape.kind, np.asarray(shape.size) / 2.0, _rotation(shape.rotation_deg)
        )
        centre = np.asarray(shape.center, dtype=float)
        if np.any(centre + half <= 0.0) or np.any(centre - half >= 1.0):
            report.error(
                path,
                "lies completely outside the phantom FOV and gets no voxels",
                suggestion="keep center within [0, 1] and size below 1",
            )
        elif np.any(centre - half < -1e-9) or np.any(centre + half > 1.0 + 1e-9):
            axes = [
                "xyz"[axis]
                for axis in range(3)
                if centre[axis] - half[axis] < -1e-9
                or centre[axis] + half[axis] > 1.0 + 1e-9
            ]
            report.warning(
                path,
                f"extends beyond the phantom FOV along {', '.join(axes)} and is cut off",
                suggestion="shrink size or move center, or enlarge fov_m",
            )
        width_voxels = np.asarray(shape.size) * matrix
        if np.any(width_voxels < MIN_VOXELS_ACROSS_SHAPE):
            report.warning(
                f"{path}.size",
                "is thinner than two voxels along an axis and will be poorly resolved",
                [round(float(item), 3) for item in width_voxels],
                "increase the matrix (shape) or the shape size",
            )
        peaks = []
        for peak_index, peak in enumerate(shape.peaks):
            peak_path = f"{path}.peaks[{peak_index}]"
            absolute = design.spectral_reference_ppm + peak.frequency_ppm
            t1 = peak.effective_t1_s(shape.t1_s)
            if peak.t2_star_s > 2.0 * t1:
                report.warning(
                    f"{peak_path}.t2_star_s",
                    f"exceeds 2·T1 ({2.0 * t1:g} s), which is physically impossible",
                    peak.t2_star_s,
                    "check units: both are seconds",
                )
            if abs(absolute - window_center) > window_half:
                looks_absolute = abs(peak.frequency_ppm - window_center) <= window_half
                relative = peak.frequency_ppm - design.spectral_reference_ppm
                report.warning(
                    f"{peak_path}.frequency_ppm",
                    (
                        f"places the peak at {absolute:g} ppm, outside the spectral "
                        f"window {window_center - window_half:g}–"
                        f"{window_center + window_half:g} ppm"
                    ),
                    peak.frequency_ppm,
                    (
                        f"this looks like an absolute shift; frequency_ppm is "
                        f"relative to spectral_reference_ppm, so use {relative:g}"
                        if looks_absolute
                        else "frequency_ppm is relative to spectral_reference_ppm; "
                        "widen spectral_bandwidth_ppm or move "
                        "spectral_window_center_ppm"
                    ),
                )
            included = design.includes_peak(peak)
            if included:
                included_peaks += 1
                total_amplitude += peak.amplitude
            peaks.append(
                {
                    "name": peak.name,
                    "absolute_ppm": round(absolute, 6),
                    "offset_hz": round(peak.frequency_ppm * 1e-6 * larmor_hz, 3),
                    "t1_s": t1,
                    "t2_star_s": peak.t2_star_s,
                    "simulated": included,
                }
            )
        peak_summary.append({"name": shape.name, "kind": shape.kind, "peaks": peaks})

    if included_peaks == 0:
        report.error(
            "simulation_ppm_range",
            "excludes every peak; nothing would be simulated",
            _plain(design.simulation_ppm_range),
        )
    elif total_amplitude == 0.0:
        report.warning("shapes", "all simulated peak amplitudes are zero; no signal")

    if design.dynamic_enabled:
        names = {peak.name for shape in design.shapes for peak in shape.peaks}
        for key in ("pyruvate_peak_name", "lactate_peak_name"):
            wanted = getattr(design, key)
            if wanted not in names:
                report.warning(
                    key,
                    f"no peak is named {wanted!r}, so this kinetic pool stays empty",
                    wanted,
                    f"name a peak {wanted!r} or change {key}",
                )

    if design.simulation_fov_m is not None:
        region = np.asarray(design.simulation_fov_m, dtype=float)
        offset = np.abs(np.asarray(design.simulation_offset_m, dtype=float))
        if np.any(offset + fov / 2.0 > region / 2.0 + 1e-12):
            report.warning(
                "simulation_fov_m",
                "is smaller than the phantom; parts of the phantom are not simulated",
                list(design.simulation_fov_m),
            )

    return {
        "nucleus": nucleus,
        "field_strength_t": design.field_strength_t,
        "larmor_mhz": round(larmor_hz / 1e6, 6),
        "matrix": list(design.shape),
        "simulated_matrix": list(simulated_matrix),
        "voxel_count": voxel_count,
        "voxel_size_mm": [round(float(item) * 1e3, 4) for item in voxel],
        "fov_mm": [round(float(item) * 1e3, 4) for item in fov],
        "spectral_window_ppm": [
            round(window_center - window_half, 6),
            round(window_center + window_half, 6),
        ],
        "shapes": peak_summary,
    }


# --------------------------------------------------------------------------
# Entry point
# --------------------------------------------------------------------------


def _parse(data: Dict[str, Any], report: _Report) -> Optional[PhantomDesign]:
    clean = {key: value for key, value in data.items() if key != "schema_version"}
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        try:
            design = PhantomDesign.from_dict(clean)
            design.validate()
        except Exception as error:  # noqa: BLE001 - reported to the caller
            if not report.has_errors:
                report.error("", f"the design does not load: {error}")
            return None
    for item in caught:
        report.warning("", str(item.message))
    return design


def validate_phantom_design(data: Any, *, build: bool = False) -> Dict[str, Any]:
    """Check a phantom design dict (as saved by the designer).

    Returns ``{"valid", "errors", "warnings", "summary"}``.  ``valid`` is
    true when there are no errors.  Every finding has ``path``, ``message``
    and, where it helps, ``value`` and ``suggestion``.  ``summary`` lists the
    parsed geometry and every peak with its absolute ppm and offset in Hz.

    With ``build=True`` the design is also rasterized, as before a
    simulation; this is refused above ``MAX_BUILD_VOXELS`` voxels.
    """
    report = _Report()
    summary: Optional[Dict[str, Any]] = None
    if not isinstance(data, dict):
        report.error("", "a phantom design must be a JSON object", _plain(data))
    else:
        version = data.get("schema_version", SCHEMA_VERSION)
        if version != SCHEMA_VERSION:
            report.error(
                "schema_version",
                f"this simulator reads schema version {SCHEMA_VERSION}",
                version,
            )
        _SchemaChecker(phantom_design_schema(), report).check(
            data, phantom_design_schema(), ""
        )
        _check_cross_fields(data, report)
        if not report.has_errors:
            design = _parse(data, report)
            if design is not None:
                summary = _check_plausibility(design, report)
                if build and not report.has_errors:
                    _check_build(design, summary, report)
    errors = [item.as_dict() for item in report.findings if item.severity == "error"]
    warnings_ = [
        item.as_dict() for item in report.findings if item.severity == "warning"
    ]
    return {
        "valid": not errors,
        "errors": errors,
        "warnings": warnings_,
        "summary": summary,
    }


def _check_build(design: PhantomDesign, summary, report: _Report) -> None:
    if summary["voxel_count"] > MAX_BUILD_VOXELS:
        report.warning(
            "shape",
            (
                f"build check skipped: {summary['voxel_count']:,} voxels exceed "
                f"the limit of {MAX_BUILD_VOXELS:,} for a quick check"
            ),
        )
        return
    try:
        phantom = design.build()
    except Exception as error:  # noqa: BLE001 - reported to the caller
        report.error("", f"the design does not build: {error}")
        return
    summary["build"] = {
        "type": type(phantom).__name__,
        "species": [species.name for species in getattr(phantom, "species", [])],
    }
