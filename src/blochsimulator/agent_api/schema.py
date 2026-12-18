"""JSON Schema of the saved phantom-design format.

The schema is generated from the dataclasses that read and write the format
(:class:`~blochsimulator.phantom_design.PhantomDesign` and the classes it
holds), so a new field shows up without editing this module.  Only the
descriptions and value limits are written here; ``tests/test_agent_api.py``
fails when a field has no description.
"""

from __future__ import annotations

import dataclasses
import types
import typing
from typing import Any, Dict, Optional, Tuple, Union

from ..dynamic_phantom import KineticRegionDefinition, TimeCurve
from ..motion import BOUNDARY_MODE_TO_CODE
from ..phantom_design import (
    DCE_CONTRAST_AGENTS,
    DCE_MODES,
    DIFFUSION_MODES,
    FLOW_MODES,
    PhantomDesign,
    ShapeDceDefinition,
    ShapeDefinition,
    ShapeDiffusionDefinition,
    ShapeFlowDefinition,
    SpectralPeakDefinition,
)
from ..units import NUCLEUS_GAMMA_HZ_PER_T

# Raised when the meaning of the format changes.  Files without the field are
# read exactly as before by ``PhantomDesign.from_dict``.
SCHEMA_VERSION = 1

SHAPE_KINDS = ("ellipsoid", "box", "cylinder")
KINETIC_REGION_KINDS = ("ellipsoid", "box")
B0_INHOMOGENEITY_MODES = (
    "none",
    "linear_x",
    "linear_y",
    "linear_z",
    "radial_xy",
    "radial_xyz",
)

_NORMALIZED = (
    "Normalized phantom coordinates: 0 and 1 are the edges of fov_m on each "
    "axis, 0.5 is the phantom centre."
)

# Description and JSON-Schema keywords (limits, enums) for every field.
FIELD_DOCS: Dict[type, Dict[str, Dict[str, Any]]] = {
    PhantomDesign: {
        "name": {"description": "Display name of the phantom."},
        "shape": {
            "description": (
                "Voxel matrix (nx, ny, nz) of the whole phantom. Voxel size is "
                "fov_m / shape. Large matrices cost memory and time: every "
                "voxel becomes one simulated spin per peak."
            ),
            "items": {"minimum": 1},
        },
        "fov_m": {
            "description": "Physical extent (x, y, z) of the whole phantom in metres.",
            "items": {"exclusiveMinimum": 0},
        },
        "field_strength_t": {
            "description": "Main field B0 in tesla, e.g. 3.0, 7.0, 9.4.",
            "exclusiveMinimum": 0,
        },
        "nucleus": {
            "description": (
                "Observed nucleus. Always set it; null falls back to C13 for "
                "dynamic designs and H1 otherwise."
            ),
            "enum": [*sorted(NUCLEUS_GAMMA_HZ_PER_T), None],
        },
        "spectral_reference_ppm": {
            "description": (
                "Absolute chemical shift (ppm) of the transmit/receive "
                "frequency. Peak frequency_ppm values are relative to it."
            ),
        },
        "spectral_window_center_ppm": {
            "description": (
                "Absolute centre (ppm) of the spectral window; null uses "
                "spectral_reference_ppm."
            ),
        },
        "spectral_bandwidth_ppm": {
            "description": "Width of the spectral window in ppm.",
            "exclusiveMinimum": 0,
        },
        "spectral_points": {
            "description": "Number of points of the designed spectrum.",
            "minimum": 2,
        },
        "supersampling_enabled": {
            "description": (
                "Average every voxel over supersampling_factor**3 sub-voxels "
                "so shape edges get partial-volume weights."
            ),
        },
        "supersampling_factor": {
            "description": "Sub-voxels per axis when supersampling is enabled.",
            "minimum": 2,
        },
        "shapes": {
            "description": (
                "Geometric compartments. Later shapes overwrite earlier ones "
                "where they overlap (B0 and kPL); peaks add up."
            ),
            "minItems": 1,
        },
        "b0_inhomogeneity_mode": {
            "description": "Analytic B0 pattern added on top of the shape offsets.",
            "enum": list(B0_INHOMOGENEITY_MODES),
        },
        "b0_inhomogeneity_ppm": {
            "description": "Amplitude of the analytic B0 pattern in ppm.",
        },
        "b0_inhomogeneity_center": {
            "description": "Zero crossing / minimum of the B0 pattern. " + _NORMALIZED,
        },
        "dynamic_enabled": {
            "description": (
                "Enable hyperpolarized pyruvate-to-lactate kinetics (13C). "
                "Requires peaks named pyruvate_peak_name and lactate_peak_name."
            ),
        },
        "pyruvate_peak_name": {
            "description": "Peak name used as the pyruvate pool when dynamic.",
        },
        "lactate_peak_name": {
            "description": "Peak name used as the lactate pool when dynamic.",
        },
        "default_kpl_s_inv": {
            "description": (
                "Pyruvate-to-lactate rate constant (1/s) where neither a shape "
                "nor a kinetic region sets one."
            ),
            "minimum": 0,
        },
        "kinetic_regions": {
            "description": "Regions that overwrite the kPL map (dynamic only).",
        },
        "pyruvate_inflow_curve": {
            "description": "Pyruvate delivery rate over time (dynamic only).",
        },
        "pyruvate_inflow_polarization_curve": {
            "description": (
                "Polarization of the delivered pyruvate over time; requires "
                "pyruvate_inflow_curve."
            ),
        },
        "conversion_start_s": {
            "description": "Time (s) at which pyruvate-to-lactate conversion starts.",
        },
        "kinetics_time_offset_s": {
            "description": "Shift (s) between kinetics time and sequence time.",
        },
        "temperature_k": {
            "description": "Sample temperature in kelvin (thermal polarization).",
            "exclusiveMinimum": 0,
        },
        "isotope_enrichment": {
            "description": (
                "Fraction of molecules carrying the observed isotope, e.g. "
                "0.011 for natural-abundance 13C, 1.0 for labelled compounds."
            ),
            "exclusiveMinimum": 0,
            "maximum": 1,
        },
        "simulation_fov_m": {
            "description": (
                "Optional box (metres, centred on the scanner isocentre) that "
                "is actually simulated, at the phantom's voxel size. null "
                "simulates the whole phantom."
            ),
            "items": {"exclusiveMinimum": 0},
        },
        "simulation_offset_m": {
            "description": (
                "Position (metres) of the phantom centre inside the simulated region."
            ),
        },
        "simulation_ppm_range": {
            "description": (
                "Optional absolute ppm range (low, high); peaks outside it are "
                "left out of the simulation."
            ),
        },
        "barrier_transmission_prob": {
            "description": (
                "Probability in [0, 1] for a diffusing spin to cross between "
                "restricted shape compartments (0 = impermeable wall)."
            ),
            "minimum": 0,
            "maximum": 1,
        },
        "barrier_permeability_m_s": {
            "description": (
                "Optional physical membrane permeability (m/s) for restricted "
                "compartments; mutually exclusive with barrier_transmission_prob > 0."
            ),
            "minimum": 0,
        },
        "flow_boundary_mode": {
            "description": "Domain boundary handling for flowing spins.",
            "enum": list(BOUNDARY_MODE_TO_CODE),
        },
        "flow_pulsatility_curve": {
            "description": "Optional dimensionless time multiplier scaling flow velocities.",
        },
        "flow_fluid_t1_s": {
            "description": "Default T1 (s) of the flowing fluid/blood fraction in hybrid voxels.",
            "exclusiveMinimum": 0,
        },
        "flow_fluid_t2_s": {
            "description": "Default T2 (s) of the flowing fluid/blood fraction in hybrid voxels.",
            "exclusiveMinimum": 0,
        },
        "flow_fluid_df_hz": {
            "description": "Off-resonance frequency offset (Hz) of the flowing fluid fraction.",
        },
        "breathing_enabled": {
            "description": "Enable periodic respiratory displacement across the phantom.",
        },
        "breathing_rate_hz": {
            "description": "Respiratory oscillation frequency in Hz.",
            "minimum": 0,
        },
        "breathing_amplitude_m": {
            "description": "Peak respiratory displacement (ax, ay, az) in metres.",
        },
        "breathing_phase_rad": {
            "description": "Initial respiratory phase in radians at t = 0.",
        },
        "dce_enabled": {
            "description": (
                "Enable 1H-DCE contrast-agent relaxation kinetics (non-mouse "
                "AIF / Extended Tofts). Mutually exclusive with dynamic_enabled."
            ),
        },
        "dce_agent": {
            "description": "Contrast agent preset determining r1 and r2 relaxivities.",
            "enum": list(DCE_CONTRAST_AGENTS),
        },
        "dce_r1_mm_s_inv": {
            "description": "Longitudinal relaxivity r1 in 1/(mM*s) when dce_agent is 'custom'.",
            "minimum": 0,
        },
        "dce_r2_mm_s_inv": {
            "description": "Transverse relaxivity r2 in 1/(mM*s) when dce_agent is 'custom'.",
            "minimum": 0,
        },
        "dce_aif_curve": {
            "description": "Optional explicit arterial plasma concentration curve Cp(t) in mM.",
        },
        "dce_bolus_arrival_s": {
            "description": "Bolus arrival time (s) for the analytical DCE AIF.",
            "minimum": 0,
        },
        "dce_bolus_duration_s": {
            "description": "First-pass bolus duration (s) for the analytical DCE AIF.",
            "exclusiveMinimum": 0,
        },
        "dce_peak_conc_mm": {
            "description": "Peak arterial plasma concentration (mM) for the analytical DCE AIF.",
            "minimum": 0,
        },
        "dce_duration_s": {
            "description": "Time horizon (s) over which DCE relaxation rates are tabulated.",
            "exclusiveMinimum": 0,
        },
        "dce_step_s": {
            "description": "Epoch step (s) for piecewise-constant DCE relaxation lookup.",
            "exclusiveMinimum": 0,
        },
    },
    ShapeDefinition: {
        "name": {"description": "Unique name of the shape."},
        "kind": {
            "description": (
                "Primitive. A cylinder's axis is local Z before rotation; its "
                "size gives the X/Y diameters and the Z length."
            ),
            "enum": list(SHAPE_KINDS),
        },
        "center": {"description": "Shape centre. " + _NORMALIZED},
        "size": {
            "description": (
                "Full extent (diameters or edge lengths) as fractions of fov_m "
                "per axis, e.g. 0.6 = 60 % of the FOV."
            ),
            "items": {"exclusiveMinimum": 0},
        },
        "t1_s": {
            "description": "Default T1 (s) for peaks of this shape without their own t1_s.",
            "exclusiveMinimum": 0,
        },
        "initial_mz": {
            "description": (
                "Default initial longitudinal magnetization relative to "
                "equilibrium (hyperpolarized designs)."
            ),
            "minimum": 0,
        },
        "b0_ppm": {"description": "Constant B0 offset of the shape in ppm."},
        "peaks": {
            "description": "Resonances present in this shape.",
            "minItems": 1,
        },
        "b0_hz": {
            "description": "Deprecated: B0 offset in Hz. Use b0_ppm.",
            "deprecated": True,
        },
        "rotation_deg": {
            "description": (
                "Euler rotations about X, then Y, then Z in degrees, applied "
                "in physical space."
            ),
        },
        "kpl_s_inv": {
            "description": (
                "Pyruvate-to-lactate rate (1/s) in this shape; null uses "
                "default_kpl_s_inv."
            ),
            "minimum": 0,
        },
        "replace_underlying": {
            "description": (
                "When true, this shape carves out earlier shapes where they "
                "overlap (physical vials, vessels, or tissue inserts)."
            ),
        },
        "sector_angle_deg": {
            "description": (
                "Optional angular sector [start_deg, end_deg] for cylinders "
                "(e.g. [0, 90] for a quadrant perfusion chamber)."
            ),
        },
        "diffusion": {
            "description": (
                "Optional Brownian diffusion, DTI tensor, IVIM, and barrier "
                "specification for this shape."
            ),
        },
        "flow": {
            "description": (
                "Optional velocity field and hybrid tissue/fluid fraction "
                "specification for this shape (ASL, TOF, flow)."
            ),
        },
        "dce": {
            "description": (
                "Optional 1H-DCE contrast-agent perfusion compartment "
                "specification (AIF, Extended Tofts, or custom curves)."
            ),
        },
    },
    ShapeDiffusionDefinition: {
        "mode": {
            "description": "Diffusion model for this shape.",
            "enum": list(DIFFUSION_MODES),
        },
        "adc_mm2_s": {
            "description": "Isotropic apparent diffusion coefficient D in mm²/s (e.g. 2.0e-3).",
            "minimum": 0,
        },
        "eigenvalues_mm2_s": {
            "description": "DTI eigenvalues [lambda1, lambda2, lambda3] in mm²/s.",
            "items": {"minimum": 0},
        },
        "principal_axis": {
            "description": "Principal fibre direction [ex, ey, ez] for anisotropic DTI.",
        },
        "axis_follows_shape_rotation": {
            "description": "Rotate principal_axis by the shape's rotation_deg when true.",
        },
        "ivim_fraction": {
            "description": "IVIM microvascular perfusion fraction f in [0, 1].",
            "minimum": 0,
            "maximum": 1,
        },
        "ivim_pseudo_adc_mm2_s": {
            "description": "IVIM pseudo-diffusivity D* in mm²/s (e.g. 15e-3).",
            "minimum": 0,
        },
        "restricted_compartment": {
            "description": "Assign a distinct compartment barrier ID to restrict diffusion at shape walls.",
        },
    },
    ShapeFlowDefinition: {
        "mode": {
            "description": "Flow profile inside this shape.",
            "enum": list(FLOW_MODES),
        },
        "velocity_m_s": {
            "description": "Uniform velocity vector [vx, vy, vz] in m/s (plug_global mode).",
        },
        "axial_speed_m_s": {
            "description": "Signed speed (m/s) along local Z axis (or peak v_max for Poiseuille).",
        },
        "fluid_fraction": {
            "description": (
                "Flowing fluid/blood volume fraction in [0, 1]; values < 1 "
                "create hybrid stationary-tissue + flowing-fluid voxels."
            ),
            "minimum": 0,
            "maximum": 1,
        },
        "fluid_t1_s": {
            "description": "Optional fluid T1 override (s) for this shape.",
            "exclusiveMinimum": 0,
        },
        "fluid_t2_s": {
            "description": "Optional fluid T2 override (s) for this shape.",
            "exclusiveMinimum": 0,
        },
    },
    ShapeDceDefinition: {
        "mode": {
            "description": "1H-DCE compartment model for this shape.",
            "enum": list(DCE_MODES),
        },
        "ktrans_min_inv": {
            "description": "Extended Tofts transfer constant Ktrans in 1/min.",
            "minimum": 0,
        },
        "ve": {
            "description": "Extravascular-extracellular volume fraction in [0, 1].",
            "minimum": 0,
            "maximum": 1,
        },
        "vp": {
            "description": "Plasma volume fraction in [0, 1].",
            "minimum": 0,
            "maximum": 1,
        },
        "arrival_delay_s": {
            "description": "Arterial arrival delay (s) relative to the global AIF.",
            "minimum": 0,
        },
        "custom_delta_r1_curve": {
            "description": "Optional explicit delta-R1(t) curve (1/s) when mode is 'custom_curve'.",
        },
        "custom_delta_r2_curve": {
            "description": "Optional explicit delta-R2(t) curve (1/s) when mode is 'custom_curve'.",
        },
    },
    SpectralPeakDefinition: {
        "name": {
            "description": (
                "Compound name, e.g. 'Pyruvate'. Dynamic designs match it "
                "against pyruvate_peak_name / lactate_peak_name."
            ),
        },
        "amplitude": {
            "description": (
                "Concentration of the molecule (linear signal weight); the "
                "observed fraction is scaled by isotope_enrichment."
            ),
            "minimum": 0,
        },
        "frequency_ppm": {
            "description": (
                "Chemical shift RELATIVE to spectral_reference_ppm: absolute "
                "shift minus spectral_reference_ppm."
            ),
        },
        "t2_star_s": {
            "description": "T2* in seconds; sets the Lorentzian linewidth 1/(pi T2*).",
            "exclusiveMinimum": 0,
        },
        "frequency_hz": {
            "description": "Deprecated: offset in Hz. Use frequency_ppm.",
            "deprecated": True,
        },
        "t1_s": {
            "description": "T1 in seconds; null uses the shape's t1_s.",
            "exclusiveMinimum": 0,
        },
        "initial_polarization": {
            "description": (
                "Initial Mz relative to equilibrium for this peak (e.g. "
                "hyperpolarization factor); null uses the shape's initial_mz."
            ),
            "minimum": 0,
        },
    },
    KineticRegionDefinition: {
        "name": {"description": "Unique name of the region."},
        "kind": {"description": "Primitive.", "enum": list(KINETIC_REGION_KINDS)},
        "center": {"description": "Region centre. " + _NORMALIZED},
        "size": {
            "description": "Full extent as fractions of fov_m per axis.",
            "items": {"exclusiveMinimum": 0},
        },
        "kpl_s_inv": {
            "description": "Pyruvate-to-lactate rate (1/s) inside the region.",
            "minimum": 0,
        },
    },
    TimeCurve: {
        "times_s": {
            "description": "Sample times in seconds, strictly increasing.",
            "minItems": 1,
        },
        "values": {
            "description": "Values at times_s (same length).",
            "minItems": 1,
        },
        "interpolation": {
            "description": "Interpolation between samples.",
            "enum": ["linear", "step"],
        },
        "outside": {
            "description": "Value outside the samples: zero, or hold the endpoint.",
            "enum": ["zero", "hold"],
        },
    },
}

CLASS_DOCS = {
    PhantomDesign: "Shape-based spectral, diffusion and perfusion phantom design.",
    ShapeDefinition: "One rotatable compartment (ellipsoid, box or cylinder).",
    ShapeDiffusionDefinition: "Per-shape Brownian diffusion, DTI tensor, IVIM and barrier settings.",
    ShapeFlowDefinition: "Per-shape velocity field and hybrid tissue/fluid perfusion settings.",
    ShapeDceDefinition: "Per-shape 1H-DCE contrast-agent perfusion compartment settings.",
    SpectralPeakDefinition: "One Lorentzian resonance inside a shape.",
    KineticRegionDefinition: "Box or ellipsoid that sets kPL (dynamic designs).",
    TimeCurve: "Scalar time course sampled at times_s.",
}


def _definition_name(cls: type) -> str:
    return cls.__name__


def _type_schema(annotation: Any) -> Dict[str, Any]:
    origin = typing.get_origin(annotation)
    args = typing.get_args(annotation)
    if origin in (Union, types.UnionType):
        options = [arg for arg in args if arg is not type(None)]
        inner = _type_schema(options[0]) if len(options) == 1 else {}
        if type(None) in args:
            return {"anyOf": [inner, {"type": "null"}]}
        return inner
    if origin in (tuple, Tuple):
        if len(args) == 2 and args[1] is Ellipsis:
            return {"type": "array", "items": _type_schema(args[0])}
        item = _type_schema(args[0]) if args else {}
        return {
            "type": "array",
            "items": item,
            "minItems": len(args),
            "maxItems": len(args),
        }
    if origin in (list, typing.List):
        return {"type": "array", "items": _type_schema(args[0])}
    if dataclasses.is_dataclass(annotation):
        return {"$ref": f"#/$defs/{_definition_name(annotation)}"}
    simple = {float: "number", int: "integer", str: "string", bool: "boolean"}
    if annotation in simple:
        return {"type": simple[annotation]}
    return {}


def _apply_keywords(schema: Dict[str, Any], keywords: Dict[str, Any]) -> None:
    """Merge limits into the non-null branch of an optional field."""
    target = schema
    if "anyOf" in schema:
        target = schema["anyOf"][0]
    for key, value in keywords.items():
        if key in {"description", "deprecated"}:
            schema[key] = value
        elif key == "enum":
            schema.pop("anyOf", None)
            schema.pop("type", None)
            schema["enum"] = value
        elif key == "items" and "items" in target:
            target["items"] = {**target["items"], **value}
        else:
            target[key] = value


def _default(field: dataclasses.Field) -> Any:
    if field.default is not dataclasses.MISSING:
        value = field.default
    elif field.default_factory is not dataclasses.MISSING:  # type: ignore[misc]
        value = field.default_factory()  # type: ignore[misc]
    else:
        return dataclasses.MISSING
    if dataclasses.is_dataclass(value):
        return dataclasses.asdict(value)
    if isinstance(value, list):
        return [
            dataclasses.asdict(item) if dataclasses.is_dataclass(item) else item
            for item in value
        ]
    if isinstance(value, tuple):
        return list(value)
    return value


def _class_schema(cls: type) -> Dict[str, Any]:
    hints = typing.get_type_hints(cls)
    docs = FIELD_DOCS[cls]
    properties: Dict[str, Any] = {}
    required = []
    for field in dataclasses.fields(cls):
        schema = _type_schema(hints[field.name])
        if field.default is None and "anyOf" not in schema:
            # e.g. ``frequency_hz: float = None``: null is the saved default.
            schema = {"anyOf": [schema, {"type": "null"}]}
        _apply_keywords(schema, docs.get(field.name, {}))
        default = _default(field)
        if default is dataclasses.MISSING:
            required.append(field.name)
        else:
            schema["default"] = default
        properties[field.name] = schema
    result: Dict[str, Any] = {
        "type": "object",
        "description": CLASS_DOCS[cls],
        "properties": properties,
        "additionalProperties": False,
    }
    if required:
        result["required"] = required
    return result


def documented_classes() -> Tuple[type, ...]:
    return tuple(FIELD_DOCS)


def phantom_design_schema() -> Dict[str, Any]:
    """Return the JSON Schema (draft 2020-12) of one phantom design."""
    root = _class_schema(PhantomDesign)
    root["properties"]["schema_version"] = {
        "type": "integer",
        "description": (
            "Format version this design was written for. Optional; files "
            "without it are read as before."
        ),
        "const": SCHEMA_VERSION,
    }
    # The loader fills a default for every field, so nothing is strictly
    # required except at least one shape; shapes must be named.
    root["required"] = ["shapes"]
    definitions = {
        _definition_name(cls): _class_schema(cls)
        for cls in documented_classes()
        if cls is not PhantomDesign
    }
    return {
        "$schema": "https://json-schema.org/draft/2020-12/schema",
        "$id": "https://blochsimulator.readthedocs.io/schemas/phantom-design.json",
        "title": "Bloch Simulator phantom design",
        **root,
        "$defs": definitions,
    }


def field_names(cls: type) -> Tuple[str, ...]:
    return tuple(field.name for field in dataclasses.fields(cls))


def optional_description(cls: type, name: str) -> Optional[str]:
    return FIELD_DOCS.get(cls, {}).get(name, {}).get("description")
