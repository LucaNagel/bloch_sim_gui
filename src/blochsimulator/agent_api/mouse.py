"""Agent reference for the procedural mouse perfusion phantom.

The mouse phantom is not built from designer shapes: a
:class:`~blochsimulator.mouse_phantom.MousePerfusionConfig` describes the
anatomy scale, the injected compound, the bolus, perfusion, conversion and
excretion.  This module describes that configuration as a schema, starts from
the same defaults as the GUI designer, checks a configuration while collecting
every problem with the field it concerns, and renders anatomy plus bolus
curves.

A mouse design is a JSON object of configuration fields.  Two convenience
fields exist only here: ``injection_polarization_percent`` (absolute
polarization, converted to the stored multiple of thermal) and
``schema_version``.
"""

from __future__ import annotations

import difflib
import io
from dataclasses import MISSING, asdict, fields
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from ..mouse_phantom import (
    CONTRAST_AGENTS,
    INJECTION_COMPOUNDS,
    MOUSE_TISSUE_COLORS,
    MOUSE_TISSUE_LABELS,
    RENAL_PH_MODELS,
    TRANSVERSE_DECAY_MODES,
    MousePerfusionConfig,
    _compound_pools,
    _tissue_water_pools,
    default_renal_excretion_s_inv,
    injection_compounds,
    uses_tissue_water,
)
from ..units import (
    NUCLEUS_GAMMA_HZ_PER_T,
    polarization_percent_to_relative,
    relative_polarization_to_percent,
)
from .schema import SCHEMA_VERSION

MOUSE_SCHEMA_VERSION = SCHEMA_VERSION
POLARIZATION_PERCENT_KEY = "injection_polarization_percent"
DEFAULT_POLARIZATION_PERCENT = 20.0
EXTRA_KEYS = ("schema_version", POLARIZATION_PERCENT_KEY)
# Fields an agent does not set: free metadata and the Tofts table only matter
# for 1H DCE and are documented as advanced.
ADVANCED_FIELDS = {"metadata", "dce_tofts_parameters"}
HP_COMPOUNDS = ("pyruvate", "lactate", "z_ompd")

# (unit, meaning) per configuration field.
FIELD_DOCS: Dict[str, Tuple[str, str]] = {
    "name": ("", "display name"),
    "shape": ("voxels", "matrix [nx, ny, nz]; z runs head (+z) to tail"),
    "fov_m": ("m", "field of view [x, y, z]"),
    "mouse_size_m": ("m", "visible body bounding box [x, y, z]"),
    "mouse_offset_m": ("m", "body centre relative to the FOV centre"),
    "field_strength_t": ("T", "B0"),
    "nucleus": ("", "C13 images the injected compound, H1 tissue water"),
    "temperature_k": ("K", "body temperature, sets thermal polarization"),
    "injection_compound": ("", "what is injected; see compounds_by_nucleus"),
    "injection_concentration_mm": ("mM", "concentration of the injected solution"),
    "injection_volume_ul": ("µl", "injected volume"),
    "injection_start_s": ("s", "start of the injection"),
    "injection_duration_s": ("s", "duration of the injection"),
    "circulation_delay_s": ("s", "tail vein → heart delay"),
    "perfusion_timestep_s": ("s", "time grid of the bolus model"),
    "injection_polarization": (
        "× thermal",
        "polarization as a multiple of thermal equilibrium; prefer "
        "injection_polarization_percent",
    ),
    "bolus_alpha": ("", "gamma-variate shape of the injection rate"),
    "bolus_beta": ("", "gamma-variate shape of the injection rate"),
    "background_perfusion_weight": ("relative", "soft tissue perfusion"),
    "renal_cortex_perfusion_weight": ("relative", "kidney cortex perfusion"),
    "renal_medulla_perfusion_weight": ("relative", "kidney medulla perfusion"),
    "liver_perfusion_weight": ("relative", "liver perfusion"),
    "heart_perfusion_weight": ("relative", "myocardium perfusion"),
    "brain_perfusion_weight": ("relative", "brain perfusion"),
    "vessel_perfusion_weight": ("relative", "blood vessels"),
    "tissue_clearance_s_inv": ("1/s", "local wash-out of the injected compound"),
    "renal_excretion_s_inv": (
        "1/s",
        "kidney → urine rate; null = per-compound default (0.0024 for "
        "pyruvate/lactate, 0.12 otherwise)",
    ),
    "renal_tubular_transit_s": ("s", "transit through the tubules"),
    "renal_pelvis_enabled": ("", "model a renal pelvis between tubules and ureter"),
    "renal_pelvis_transit_s": ("s", "transit through the renal pelvis"),
    "ureter_transit_s": ("s", "transit through the ureter to the bladder"),
    "left_cortex_kpl_s_inv": ("1/s", "pyruvate → lactate, left kidney cortex"),
    "left_medulla_kpl_s_inv": ("1/s", "pyruvate → lactate, left kidney medulla"),
    "right_cortex_kpl_s_inv": ("1/s", "pyruvate → lactate, right kidney cortex"),
    "right_medulla_kpl_s_inv": ("1/s", "pyruvate → lactate, right kidney medulla"),
    "liver_kpa_s_inv": ("1/s", "pyruvate → alanine, liver"),
    "heart_kpl_s_inv": ("1/s", "pyruvate → lactate, heart"),
    "heart_kpa_s_inv": ("1/s", "pyruvate → alanine, heart"),
    "brain_kpl_s_inv": ("1/s", "pyruvate → lactate, brain"),
    "brain_kpa_s_inv": ("1/s", "pyruvate → alanine, brain"),
    "left_cortex_ph": ("pH", "Z-OMPD shift model"),
    "left_medulla_ph": ("pH", "Z-OMPD shift model"),
    "right_cortex_ph": ("pH", "Z-OMPD shift model"),
    "right_medulla_ph": ("pH", "Z-OMPD shift model"),
    "background_ph": ("pH", "Z-OMPD shift model"),
    "blood_ph": ("pH", "Z-OMPD shift model"),
    "urine_ph": ("pH", "Z-OMPD shift model"),
    "renal_ph_model": ("", "regional or nephron (Z-OMPD only)"),
    "proximal_tubule_ph": ("pH", "nephron pH model"),
    "distal_tubule_ph": ("pH", "nephron pH model"),
    "papilla_interstitial_ph": ("pH", "nephron pH model"),
    "breathing_enabled": ("", "respiratory motion"),
    "breathing_rate_hz": ("Hz", "respiratory rate"),
    "breathing_amplitude_mm": ("mm (length)", "respiratory displacement"),
    "breathing_phase_rad": ("rad", "respiratory phase"),
    "injected_t1_s": ("s", "T1 of the injected compound (in vivo)"),
    "injected_t2_s": ("s", "T2 of the injected compound"),
    "injected_t2_star_s": ("s", "T2* of the injected compound (linewidth)"),
    "metabolite_t1_s": ("s", "T1 of the metabolites (lactate, alanine)"),
    "metabolite_t2_s": ("s", "T2 of the metabolites"),
    "metabolite_t2_star_s": ("s", "T2* of the metabolites (linewidth)"),
    "transverse_decay": (
        "",
        "t2_star for FID/gradient-echo readouts (EPI, CSI, FLASH), t2 for "
        "refocused readouts (bSSFP, spin echo)",
    ),
    "spectral_reference_ppm": ("ppm", "absolute shift of the injected compound"),
    "spectral_bandwidth_ppm": ("ppm", "width of the stored spectral window"),
    "spectral_points": ("", "points of the stored spectra"),
    "contrast_agent": ("", "1H DCE agent"),
    "contrast_r1_mm_s_inv": ("1/(mM·s)", "r1 relaxivity"),
    "contrast_r2_mm_s_inv": ("1/(mM·s)", "r2 relaxivity"),
    "body_mass_g": ("g", "sets dose per kg and the DCE blood volume"),
    "hematocrit": ("", "1H DCE"),
    "cardiac_output_ml_min": ("ml/min", "1H DCE"),
    "gfr_ml_min": ("ml/min", "1H DCE glomerular filtration"),
    "capillary_ps_ml_min": ("ml/min", "1H DCE capillary permeability"),
    "contrast_horizon_s": ("s", "1H DCE simulated duration"),
    "contrast_step_s": ("s", "1H DCE time step"),
    "metadata": ("", "free key/value pairs"),
    "dce_tofts_parameters": (
        "",
        "1H DCE extended Tofts (Ktrans 1/min, ve, vp) per tissue",
    ),
    "transport_mode": (
        "",
        "delayed_source (Eulerian local inflow) or lagrangian (moving spin particles along vessels)",
    ),
    "lagrangian_num_particles": (
        "particles",
        "number of Lagrangian bolus spin packets simulated when transport_mode is lagrangian",
    ),
    "lagrangian_velocity_profile": (
        "",
        "vessel cross-section velocity profile: poiseuille (parabolic) or plug (uniform)",
    ),
    "lagrangian_recirculation": (
        "",
        "whether venous return re-enters the right heart and recirculates",
    ),
    "lagrangian_motion_timestep_s": (
        "s",
        "maximum motion sub-step during long RF-free intervals in lagrangian mode",
    ),
    "lagrangian_idle_motion_timestep_s": (
        "s",
        "optional coarser motion sub-step during RF- and gradient-free idle intervals",
    ),
    "lagrangian_seed": (
        "",
        "deterministic Philox PRNG seed for Lagrangian particle seeding and extravasation",
    ),
}

# Metabolites a user may ask for that the mouse model has no pool for.
UNMODELLED = {
    "bicarbonate": "Bicarbonate (pyruvate dehydrogenase flux) is not modelled; "
    "the pyruvate injection gives Pyruvate, Lactate and Alanine only.",
    "pyruvate hydrate": "Pyruvate hydrate is not modelled.",
    "glutamate": "Glutamate is not modelled.",
}


def _config_fields():
    return {field.name: field for field in fields(MousePerfusionConfig)}


def _type_name(annotation) -> str:
    text = str(annotation)
    for old, new in (
        ("typing.", ""),
        ("<class '", ""),
        ("'>", ""),
    ):
        text = text.replace(old, new)
    return text


def _default(field) -> Any:
    if field.default is not MISSING:
        return field.default
    if field.default_factory is not MISSING:  # type: ignore[misc]
        return field.default_factory()  # type: ignore[misc]
    return None


def _plain(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(k): _plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(v) for v in value]
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, float) and not np.isfinite(value):
        return None
    return value


def compound_pools(nucleus: str, compound: str, **overrides) -> List[Dict[str, Any]]:
    """Pools of a compound with absolute ppm and offset in Hz."""
    config = MousePerfusionConfig(
        nucleus=nucleus, injection_compound=compound, **overrides
    )
    tissue_water = uses_tissue_water(nucleus)
    pools = _tissue_water_pools(config) if tissue_water else _compound_pools(config)
    reference = 4.7 if tissue_water else config.spectral_reference_ppm
    gamma = NUCLEUS_GAMMA_HZ_PER_T.get(nucleus, 0.0)
    result = []
    for index, pool in enumerate(pools):
        relative = float(pool.chemical_shift_ppm)
        result.append(
            {
                "name": pool.name,
                "role": (
                    "tissue water"
                    if tissue_water
                    else "injected" if index == 0 else "product or reference"
                ),
                "ppm": round(reference + relative, 3),
                "offset_ppm": round(relative, 3),
                "offset_hz": round(
                    relative * gamma * config.field_strength_t * 1e-6, 1
                ),
                "t1_s": float(pool.t1),
                "t2_star_s": float(getattr(pool, "t2_star", pool.t2) or pool.t2),
            }
        )
    return result


def mouse_phantom_schema() -> Dict[str, Any]:
    """Every configuration field with type, default, unit and meaning."""
    entries = {}
    for name, field in _config_fields().items():
        unit, meaning = FIELD_DOCS.get(name, ("", ""))
        entries[name] = {
            "type": _type_name(field.type),
            "default": _plain(_default(field)),
            "unit": unit,
            "description": meaning,
            "advanced": name in ADVANCED_FIELDS,
        }
    entries[POLARIZATION_PERCENT_KEY] = {
        "type": "float",
        "default": None,
        "unit": "%",
        "description": "absolute polarization of the injected compound at "
        "injection; replaces injection_polarization (GUI default 20 %)",
        "advanced": False,
    }
    compounds = {}
    for nucleus in ("C13", "H1"):
        compounds[nucleus] = {
            key: {
                "label": label,
                "pools": compound_pools(nucleus, key),
                "default_renal_excretion_s_inv": default_renal_excretion_s_inv(key),
            }
            for key, label in injection_compounds(nucleus).items()
        }
    return {
        "schema_version": MOUSE_SCHEMA_VERSION,
        "description": "Procedural mouse with injected bolus, perfusion, "
        "pyruvate conversion (kPL/kPA per organ), renal excretion and, for 1H, "
        "tissue water with optional Gd DCE.  Give only the fields you change; "
        "the rest keep their defaults.",
        "fields": entries,
        "enums": {
            "nucleus": ["C13", "H1"],
            "injection_compound": dict(INJECTION_COMPOUNDS),
            "transverse_decay": dict(TRANSVERSE_DECAY_MODES),
            "renal_ph_model": dict(RENAL_PH_MODELS),
            "contrast_agent": {key: value[0] for key, value in CONTRAST_AGENTS.items()},
        },
        "compounds_by_nucleus": compounds,
        "tissue_labels": {str(k): v for k, v in MOUSE_TISSUE_LABELS.items()},
        "not_modelled": UNMODELLED,
        "coordinates": "x left-right, y anterior-posterior, z head (+) to tail; "
        "origin at the FOV centre",
    }


def default_mouse_phantom(
    nucleus: str = "C13",
    compound: Optional[str] = None,
    field_strength_t: float = 7.0,
) -> Dict[str, Any]:
    """The configuration the GUI designer starts from, as a full design."""
    nucleus = str(nucleus).strip()
    if nucleus not in ("C13", "H1"):
        raise ValueError("the mouse phantom supports nucleus C13 or H1")
    offered = injection_compounds(nucleus)
    if compound is None:
        compound = "pyruvate" if nucleus == "C13" else "none"
    if compound not in offered:
        raise ValueError(
            f"compound {compound!r} is not offered for {nucleus}; choose one of "
            + ", ".join(offered)
        )
    config = MousePerfusionConfig(
        nucleus=nucleus,
        injection_compound=compound,
        field_strength_t=float(field_strength_t),
    )
    design = {"schema_version": MOUSE_SCHEMA_VERSION}
    design.update(_plain(asdict(config)))
    # null follows the compound's default when the compound is changed.
    design["renal_excretion_s_inv"] = None
    if compound in HP_COMPOUNDS:
        design[POLARIZATION_PERCENT_KEY] = DEFAULT_POLARIZATION_PERCENT
        design.pop("injection_polarization")
    return design


class _Report:
    def __init__(self):
        self.errors: List[Dict[str, str]] = []
        self.warnings: List[Dict[str, str]] = []

    def error(self, path: str, message: str, hint: str = "") -> None:
        entry = {"path": path, "message": message}
        if hint:
            entry["hint"] = hint
        self.errors.append(entry)

    def warning(self, path: str, message: str) -> None:
        self.warnings.append({"path": path, "message": message})


# Which field a ValueError of MousePerfusionConfig.validate() concerns.
_ERROR_FIELDS = (
    ("name", "name"),
    ("injection compound", "injection_compound"),
    ("transverse decay", "transverse_decay"),
    ("nucleus", "nucleus"),
    ("matrix", "shape"),
    ("FOV", "fov_m"),
    ("mouse size", "mouse_size_m"),
    ("mouse position", "mouse_offset_m"),
    ("polarization", "injection_polarization"),
    ("T2*", "injected_t2_star_s"),
    ("perfusion weight", "renal_cortex_perfusion_weight"),
    ("kPL", "left_cortex_kpl_s_inv"),
    ("pH", "left_cortex_ph"),
    ("renal pH model", "renal_ph_model"),
    ("spectral points", "spectral_points"),
    ("contrast agent", "contrast_agent"),
    ("hematocrit", "hematocrit"),
    ("excretion", "renal_excretion_s_inv"),
    ("Tofts", "dce_tofts_parameters"),
)


def _error_path(message: str) -> str:
    for needle, path in _ERROR_FIELDS:
        if needle.lower() in message.lower():
            return path
    return ""


def _field_hint(key: str, known) -> str:
    candidates = list(known) + list(EXTRA_KEYS)
    tokens = [token for token in str(key).lower().split("_") if token]
    containing = [
        name for name in candidates if tokens and all(t in name for t in tokens)
    ]
    close = containing or difflib.get_close_matches(key, candidates, n=3, cutoff=0.6)
    if not close:
        return "see get_mouse_schema for the field names"
    return "did you mean " + " or ".join(repr(name) for name in close[:4]) + "?"


def _coerce(design: Dict[str, Any], report: _Report) -> Optional[MousePerfusionConfig]:
    known = _config_fields()
    values: Dict[str, Any] = {}
    for key, value in design.items():
        if key in EXTRA_KEYS:
            continue
        if key not in known:
            report.error(key, f"unknown field {key!r}", _field_hint(key, known))
            continue
        values[key] = value
    for key in ("shape", "fov_m", "mouse_size_m", "mouse_offset_m"):
        if key in values:
            value = values[key]
            if not isinstance(value, (list, tuple)) or len(value) != 3:
                report.error(key, f"{key} needs three values [x, y, z]")
                values.pop(key)
            else:
                values[key] = tuple(value)
    version = design.get("schema_version", MOUSE_SCHEMA_VERSION)
    if version != MOUSE_SCHEMA_VERSION:
        report.error(
            "schema_version",
            f"schema_version {version!r} is not supported "
            f"(this server reads {MOUSE_SCHEMA_VERSION})",
        )
    try:
        config = MousePerfusionConfig(**values)
    except TypeError as error:
        report.error("", str(error))
        return None
    percent = design.get(POLARIZATION_PERCENT_KEY)
    if percent is not None:
        if "injection_polarization" in values:
            report.error(
                POLARIZATION_PERCENT_KEY,
                "give injection_polarization_percent or injection_polarization, "
                "not both",
            )
        else:
            try:
                config.injection_polarization = polarization_percent_to_relative(
                    float(percent),
                    config.nucleus,
                    float(config.field_strength_t),
                    float(config.temperature_k),
                )
            except (TypeError, ValueError) as error:
                report.error(POLARIZATION_PERCENT_KEY, str(error))
    return config


def _summary(config: MousePerfusionConfig) -> Dict[str, Any]:
    shape = np.asarray(config.shape, dtype=int)
    fov = np.asarray(config.fov_m, dtype=float)
    tissue_water = uses_tissue_water(config.nucleus)
    compound = config.injection_compound
    summary: Dict[str, Any] = {
        "nucleus": config.nucleus,
        "field_strength_t": config.field_strength_t,
        "matrix": shape.tolist(),
        "voxel_count": int(np.prod(shape)),
        "fov_mm": (fov * 1e3).round(3).tolist(),
        "voxel_size_mm": (fov / shape * 1e3).round(4).tolist(),
        "mouse_size_mm": (np.asarray(config.mouse_size_m) * 1e3).round(2).tolist(),
        "injection": {
            "compound": compound,
            "label": injection_compounds(config.nucleus).get(
                compound, INJECTION_COMPOUNDS.get(compound, compound)
            ),
            "dose_umol": round(config.injection_amount_umol, 4),
            "dose_mmol_per_kg": round(config.contrast_dose_mmol_per_kg, 4),
            "start_s": config.injection_start_s,
            "duration_s": config.injection_duration_s,
        },
        "transverse_decay": config.transverse_decay,
    }
    if not tissue_water and compound in HP_COMPOUNDS:
        summary["injection"]["polarization_percent"] = round(
            relative_polarization_to_percent(
                config.injection_polarization,
                config.nucleus,
                config.field_strength_t,
                config.temperature_k,
            ),
            3,
        )
        summary["injection"]["polarization_times_thermal"] = float(
            config.injection_polarization
        )
    summary["pools"] = compound_pools(
        config.nucleus,
        compound,
        field_strength_t=config.field_strength_t,
        spectral_reference_ppm=config.spectral_reference_ppm,
        injected_t1_s=config.injected_t1_s,
        injected_t2_s=config.injected_t2_s,
        injected_t2_star_s=config.injected_t2_star_s,
        metabolite_t1_s=config.metabolite_t1_s,
        metabolite_t2_s=config.metabolite_t2_s,
        metabolite_t2_star_s=config.metabolite_t2_star_s,
        renal_ph_model=config.renal_ph_model,
    )
    if compound == "pyruvate" and not tissue_water:
        summary["conversion_s_inv"] = {
            "kidney_cortex_kpl": [
                config.left_cortex_kpl_s_inv,
                config.right_cortex_kpl_s_inv,
            ],
            "kidney_medulla_kpl": [
                config.left_medulla_kpl_s_inv,
                config.right_medulla_kpl_s_inv,
            ],
            "heart_kpl": config.heart_kpl_s_inv,
            "brain_kpl": config.brain_kpl_s_inv,
            "liver_kpa": config.liver_kpa_s_inv,
            "heart_kpa": config.heart_kpa_s_inv,
            "brain_kpa": config.brain_kpa_s_inv,
        }
        summary["not_modelled"] = UNMODELLED["bicarbonate"]
    if not tissue_water:
        summary["renal_excretion_s_inv"] = config.renal_excretion_s_inv
        summary["spectral_window_ppm"] = round(config.spectral_bandwidth_ppm, 3)
    return summary


def _plausibility(config: MousePerfusionConfig, summary, report: _Report) -> None:
    fov = np.asarray(config.fov_m, dtype=float)
    size = np.asarray(config.mouse_size_m, dtype=float)
    offset = np.abs(np.asarray(config.mouse_offset_m, dtype=float))
    for axis, name in enumerate("xyz"):
        if size[axis] / 2 + offset[axis] > fov[axis] / 2 + 1e-12:
            report.warning(
                f"fov_m[{axis}]",
                f"the mouse ({size[axis] * 1e3:.1f} mm, offset "
                f"{offset[axis] * 1e3:.1f} mm) extends past the FOV in {name} "
                f"({fov[axis] * 1e3:.1f} mm) and is cut off",
            )
    voxel = fov / np.asarray(config.shape)
    if np.max(voxel) > 2e-3:
        report.warning(
            "shape",
            f"voxels up to {np.max(voxel) * 1e3:.2f} mm are coarse for a mouse; "
            "kidneys are ~4 mm across",
        )
    compound = config.injection_compound
    tissue_water = uses_tissue_water(config.nucleus)
    if compound in ("pyruvate", "lactate") and config.renal_excretion_s_inv > 0.01:
        report.warning(
            "renal_excretion_s_inv",
            f"{config.renal_excretion_s_inv:g} 1/s excretes "
            f"{compound} like a filtered tracer; it is mostly reabsorbed "
            "(default 0.0024 1/s), so the bladder lights up late",
        )
    if not tissue_water and compound in HP_COMPOUNDS:
        percent = summary["injection"].get("polarization_percent", 0.0)
        if percent < 0.01:
            report.warning(
                "injection_polarization_percent",
                f"{percent:g} % is near thermal; hyperpolarized compounds are "
                "typically 10–40 %",
            )
        elif percent > 60:
            report.warning(
                "injection_polarization_percent",
                f"{percent:g} % is above what dissolution DNP delivers (~10–40 %)",
            )
        offsets = [abs(pool["offset_ppm"]) for pool in summary["pools"]]
        centre = (
            0.5 * (config.spectral_reference_ppm + 183.35)
            - config.spectral_reference_ppm
        )
        half = config.spectral_bandwidth_ppm / 2
        outside = [
            pool["name"]
            for pool in summary["pools"]
            if abs(pool["offset_ppm"] - centre) > half
            and pool["name"] != "Spectral reference"
        ]
        if outside and max(offsets) > 0:
            report.warning(
                "spectral_bandwidth_ppm",
                "pools outside the stored spectral window: " + ", ".join(outside),
            )
    if config.perfusion_timestep_s > config.injection_duration_s / 4:
        report.warning(
            "perfusion_timestep_s",
            "the bolus time step is coarse relative to the injection duration",
        )
    if config.injected_t1_s > 60 or config.metabolite_t1_s > 60:
        report.warning(
            "injected_t1_s",
            "in vivo 13C T1 is ~20–30 s; > 60 s overestimates the signal lifetime",
        )


def validate_mouse_phantom(design: Any) -> Dict[str, Any]:
    """Check a mouse design; collect every problem with the field it concerns."""
    report = _Report()
    if not isinstance(design, dict):
        report.error("", "a mouse design is a JSON object of configuration fields")
        return {"valid": False, "errors": report.errors, "warnings": []}
    config = _coerce(design, report)
    summary: Dict[str, Any] = {}
    if config is not None:
        try:
            config.validate()
        except (TypeError, ValueError) as error:
            report.error(_error_path(str(error)), str(error))
        else:
            if config.nucleus not in ("C13", "H1"):
                report.error("nucleus", "the mouse phantom supports C13 or H1")
            elif config.injection_compound not in injection_compounds(config.nucleus):
                report.error(
                    "injection_compound",
                    f"{config.injection_compound!r} is not offered for "
                    f"{config.nucleus}",
                    "choose one of " + ", ".join(injection_compounds(config.nucleus)),
                )
            if not report.errors:
                summary = _summary(config)
                _plausibility(config, summary, report)
    return {
        "valid": not report.errors,
        "errors": report.errors,
        "warnings": report.warnings,
        "summary": summary,
    }


def build_mouse_config(design: Dict[str, Any]) -> MousePerfusionConfig:
    """A validated configuration; raises ValueError listing every error."""
    report = validate_mouse_phantom(design)
    if not report["valid"]:
        raise ValueError(
            "; ".join(
                f"{e['path'] or 'design'}: {e['message']}" for e in report["errors"]
            )
        )
    config = _coerce(design, _Report())
    config.validate()
    return config


def mouse_design_from_phantom(phantom) -> Dict[str, Any]:
    """The editable design of a loaded mouse phantom."""
    design = {"schema_version": MOUSE_SCHEMA_VERSION}
    design.update(_plain(asdict(phantom.config)))
    return design


def organ_time_courses(phantom, n_times: int = 200) -> Dict[str, Any]:
    """Mean injected concentration per organ and pool curves in a kidney voxel."""
    start, end = phantom.preview_time_bounds_s()
    times = np.linspace(start, end, n_times)
    organs = {k: np.asarray(v) for k, v in phantom.organ_bolus_curves(times).items()}
    result: Dict[str, Any] = {"times_s": times, "organs_mM": organs}
    if phantom.pyruvate_inflow is not None:
        labels = phantom.anatomy_labels
        cortex = np.argwhere(labels == 2)
        if cortex.size:
            centre = cortex.mean(axis=0)
            index = tuple(cortex[np.argmin(((cortex - centre) ** 2).sum(axis=1))])
            result["kidney_voxel"] = [int(i) for i in index]
            result["kidney_pools"] = {
                k: np.asarray(v)
                for k, v in phantom.preview_pool_curves_at(index, times).items()
            }
    return result


def curve_summary(courses: Dict[str, Any]) -> Dict[str, Any]:
    """Peak time and value per curve, for a text answer."""
    times = courses["times_s"]

    def peaks(curves):
        out = {}
        for name, values in curves.items():
            if np.max(np.abs(values)) <= 0:
                out[name] = {"peak": 0.0}
                continue
            i = int(np.argmax(values))
            out[name] = {
                "peak_time_s": round(float(times[i]), 2),
                "peak": float(f"{values[i]:.4g}"),
                "end_fraction_of_peak": round(float(values[-1] / values[i]), 3),
            }
        return out

    result = {
        "time_window_s": [round(float(times[0]), 2), round(float(times[-1]), 2)],
        "organs_mM": peaks(courses["organs_mM"]),
    }
    if "kidney_pools" in courses:
        result["kidney_cortex_voxel"] = courses["kidney_voxel"]
        result["kidney_pools_signal"] = peaks(courses["kidney_pools"])
    return result


def _label_rgb(labels: np.ndarray) -> np.ndarray:
    colours = np.asarray(MOUSE_TISSUE_COLORS, dtype=float) / 255.0
    return colours[np.clip(labels, 0, len(colours) - 1)]


def _slices(labels: np.ndarray, slice_center: Optional[Sequence[float]]):
    shape = labels.shape
    if slice_center is not None:
        if len(slice_center) != 3:
            raise ValueError("slice_center needs three values [x, y, z] in 0..1")
        values = [float(v) for v in slice_center]
        if any(not 0.0 <= v <= 1.0 for v in values):
            raise ValueError("slice_center values must lie in 0..1 of the FOV")
        return tuple(min(int(v * n), n - 1) for v, n in zip(values, shape))
    kidneys = np.argwhere(np.isin(labels, (2, 3, 4, 5)))
    if kidneys.size == 0:
        return tuple(n // 2 for n in shape)
    centre = kidneys.mean(axis=0)
    # Axial and coronal through the kidneys, sagittal through the midline.
    return (shape[0] // 2, int(round(centre[1])), int(round(centre[2])))


def render_mouse_png(
    phantom, *, slice_center: Optional[Sequence[float]] = None
) -> Tuple[bytes, Dict[str, Any]]:
    """Anatomy in three planes plus organ and kidney pool time courses."""
    import matplotlib

    matplotlib.use("Agg", force=False)
    from matplotlib.figure import Figure
    from matplotlib.patches import Patch

    labels = np.asarray(phantom.anatomy_labels)
    shape = labels.shape
    fov_mm = np.asarray(phantom.config.fov_m) * 1e3
    half = fov_mm / 2
    ix, iy, iz = _slices(labels, slice_center)
    rgb = _label_rgb(labels)
    courses = organ_time_courses(phantom)
    times = courses["times_s"]

    def centre_mm(index, axis):
        return float(fov_mm[axis] * ((index + 0.5) / shape[axis] - 0.5))

    figure = Figure(figsize=(14, 8.4), dpi=90, layout="constrained")
    grid = figure.add_gridspec(2, 3)
    views = (
        ("axial", rgb[:, :, iz], (0, 1), f"z = {centre_mm(iz, 2):.1f} mm"),
        ("coronal", rgb[:, iy, :], (0, 2), f"y = {centre_mm(iy, 1):.1f} mm"),
        ("sagittal", rgb[ix, :, :], (1, 2), f"x = {centre_mm(ix, 0):.1f} mm"),
    )
    for column, (title, plane, (a, b), where) in enumerate(views):
        axis = figure.add_subplot(grid[0, column])
        axis.imshow(
            np.transpose(plane, (1, 0, 2)),
            origin="lower",
            extent=(-half[a], half[a], -half[b], half[b]),
            interpolation="nearest",
        )
        axis.set_title(f"{title} ({where})")
        axis.set_xlabel(f"{'xyz'[a]} (mm)")
        axis.set_ylabel(f"{'xyz'[b]} (mm)")
    present = [int(v) for v in np.unique(labels) if v > 0]
    figure.legend(
        handles=[
            Patch(
                color=np.asarray(MOUSE_TISSUE_COLORS[v]) / 255.0,
                label=MOUSE_TISSUE_LABELS[v],
            )
            for v in present
        ],
        loc="outside right upper",
        fontsize=8,
    )
    organ_axis = figure.add_subplot(
        grid[1, :2] if "kidney_pools" in courses else grid[1, :]
    )
    for name, values in courses["organs_mM"].items():
        organ_axis.plot(times, values, label=name)
    organ_axis.set_xlabel("time (s)")
    organ_axis.set_ylabel(f"{phantom.config.injection_compound} (mM)")
    organ_axis.set_title("Injected compound, mean per organ (no RF depletion)")
    organ_axis.legend(fontsize=8)
    if "kidney_pools" in courses:
        pool_axis = figure.add_subplot(grid[1, 2])
        for name, values in courses["kidney_pools"].items():
            pool_axis.plot(times, values, label=name)
        pool_axis.set_xlabel("time (s)")
        pool_axis.set_ylabel("magnetization (a.u.)")
        pool_axis.set_title("Pools in a left kidney cortex voxel")
        pool_axis.legend(fontsize=8)
    figure.suptitle(
        f"{phantom.config.name} — {phantom.config.nucleus}, "
        f"{'×'.join(str(n) for n in shape)} voxels, FOV "
        f"{'×'.join(f'{v:g}' for v in fov_mm.round(2))} mm"
    )
    buffer = io.BytesIO()
    figure.savefig(buffer, format="png")
    caption = {
        "slices": {
            "axial_z_mm": round(centre_mm(iz, 2), 2),
            "coronal_y_mm": round(centre_mm(iy, 1), 2),
            "sagittal_x_mm": round(centre_mm(ix, 0), 2),
        },
        "tissues_shown": [MOUSE_TISSUE_LABELS[v] for v in present],
        "time_courses": curve_summary(courses),
        "note": "Curves are the phantom's authoring preview: perfusion, "
        "conversion and excretion without RF depletion by a sequence; "
        "simulate a sequence for the measured signal.",
    }
    return buffer.getvalue(), caption


def is_mouse_design(design: Any) -> bool:
    """Whether a JSON design is a mouse configuration rather than shapes."""
    return (
        isinstance(design, dict)
        and "shapes" not in design
        and ("injection_compound" in design or "mouse_size_m" in design)
    )


__all__ = [
    "default_mouse_phantom",
    "mouse_phantom_schema",
    "validate_mouse_phantom",
    "build_mouse_config",
    "render_mouse_png",
    "organ_time_courses",
    "curve_summary",
    "mouse_design_from_phantom",
    "compound_pools",
]
