"""Atlas-based mouse phantom configuration and procedural reference anatomy.

The phantom combines a compact editable anatomy, a directed major-vessel
scaffold, dose-conserving delayed inflow, organ perfusion previews, renal pH,
and optional respiratory displacement.  The same delayed inflow drives both
the sequence solver and the animated authoring preview.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field, replace
from functools import lru_cache
from typing import Dict, Iterable, Optional, Tuple

import numpy as np
from scipy.signal import lfilter

from .dynamic_phantom import (
    DynamicSpectralPhantom,
    PyruvateInflow,
    TimeCurve,
    VoxelWashout,
)
from .mouse_dce import (
    CONTRAST_AGENTS,
    DEFAULT_TOFTS_PARAMETERS,
    build_mouse_dce_kinetics,
    tofts_parameters,
)
from .spectral_phantom import ChemicalSpecies
from .units import NUCLEUS_SPIN


MOUSE_TISSUE_LABELS = {
    0: "Background",
    1: "Soft tissue",
    2: "Left kidney cortex",
    3: "Left kidney medulla",
    4: "Right kidney cortex",
    5: "Right kidney medulla",
    6: "Liver",
    7: "Lung",
    8: "Heart",
    9: "Arterial blood",
    10: "Venous blood",
    11: "Brain",
    12: "Urinary bladder",
    13: "Left ureter",
    14: "Right ureter",
    15: "Left renal pelvis",
    16: "Right renal pelvis",
}
# RGB display colours of the tissue labels, shared by the anatomy previews.
MOUSE_TISSUE_COLORS = (
    (38, 42, 48),
    (116, 116, 126),
    (218, 132, 91),
    (150, 78, 60),
    (226, 145, 98),
    (157, 83, 64),
    (169, 108, 45),
    (80, 135, 170),
    (210, 73, 80),
    (240, 55, 55),
    (66, 105, 220),
    (202, 174, 126),
    (236, 214, 92),
    (214, 186, 64),
    (214, 186, 64),
    (246, 206, 70),
    (246, 206, 70),
)

RENAL_LABELS = {"left": (2, 3), "right": (4, 5)}
URETER_LABELS = {"left": 13, "right": 14}
PELVIS_LABELS = {"left": 15, "right": 16}
BLADDER_LABEL = 12
URINARY_LUMEN_LABELS = (
    BLADDER_LABEL,
    *URETER_LABELS.values(),
    *PELVIS_LABELS.values(),
)


INJECTION_COMPOUNDS = {
    "pyruvate": "[1-13C]Pyruvate",
    "lactate": "[1-13C]Lactate",
    "z_ompd": "[1,5-13C2]Z-OMPD",
    "contrast_agent": "Generic contrast agent",
    "none": "None (tissue water only)",
}
# Glomerular filtration moves kidney compound into the tubules at this rate.
RENAL_FILTRATION_S_INV = 0.12
# Share of the filtered compound that stays in the urine. The proximal tubule
# reabsorbs pyruvate and lactate almost completely (sodium-coupled
# monocarboxylate transporters SMCT1/2), so their fractional excretion is a
# few percent at most; filtration markers such as Z-OMPD and contrast agents
# are not reabsorbed.
RENAL_FRACTIONAL_EXCRETION = {
    "pyruvate": 0.02,
    "lactate": 0.02,
    "z_ompd": 1.0,
    "contrast_agent": 1.0,
    "none": 1.0,
}


def default_renal_excretion_s_inv(compound: str) -> float:
    """Return the default renal excretion rate of an injected compound."""
    return RENAL_FILTRATION_S_INV * RENAL_FRACTIONAL_EXCRETION.get(compound, 1.0)


# 1H images tissue water, so only an agent that changes its relaxation, or no
# injection at all, is meaningful there; 13C needs a hyperpolarized compound.
TISSUE_WATER_COMPOUND_LABELS = {
    "contrast_agent": "Gadolinium contrast agent (DCE)",
    "none": INJECTION_COMPOUNDS["none"],
}

# How the pH, and with it the Z-OMPD chemical shift, varies inside a kidney.
RENAL_PH_MODELS = {
    "regional": "Regional (cortex / medulla / urine)",
    "nephron": "Nephron segments (Layton & Layton 2019)",
}

# Which relaxation time sets the transverse decay in the Bloch solver. The
# solver has no static intravoxel frequency spread, so FID and gradient-echo
# readouts need T2* as the decay constant, while refocused sequences (bSSFP,
# spin echo) decay with T2.
TRANSVERSE_DECAY_MODES = {
    "t2_star": "T2* (FID / gradient-echo readout)",
    "t2": "T2 (refocused readout, e.g. bSSFP)",
}


# A 1H mouse images tissue water at thermal equilibrium instead of the
# injected 13C compound. Relaxation (T1, T2, T2*) in seconds is typical of
# rodent tissue at 7 T and 37 °C; one pool per relaxation class keeps the
# solver cost close to the 13C pool count.
WATER_H1_PPM = 4.7
TISSUE_WATER_POOLS = {
    "Muscle water": (1.50, 0.028, 0.015),
    "Kidney cortex water": (1.65, 0.050, 0.025),
    "Kidney medulla water": (2.05, 0.070, 0.030),
    "Liver water": (1.20, 0.022, 0.008),
    "Lung water": (1.30, 0.018, 0.0006),
    "Blood water": (2.20, 0.035, 0.012),
    "Brain water": (1.85, 0.045, 0.025),
    "Urine": (3.00, 0.800, 0.100),
}
# Anatomy label -> (water pool, proton density relative to pure water).
# Myocardium shares the skeletal muscle relaxation class.
TISSUE_WATER_BY_LABEL = {
    1: ("Muscle water", 0.78),
    2: ("Kidney cortex water", 0.80),
    3: ("Kidney medulla water", 0.85),
    4: ("Kidney cortex water", 0.80),
    5: ("Kidney medulla water", 0.85),
    6: ("Liver water", 0.71),
    7: ("Lung water", 0.20),
    8: ("Muscle water", 0.80),
    9: ("Blood water", 0.85),
    10: ("Blood water", 0.85),
    11: ("Brain water", 0.80),
    12: ("Urine", 0.98),
    13: ("Urine", 0.98),
    14: ("Urine", 0.98),
    15: ("Urine", 0.98),
    16: ("Urine", 0.98),
}
BLOOD_WATER_DENSITY = TISSUE_WATER_BY_LABEL[9][1]


def uses_tissue_water(nucleus: str) -> bool:
    """Return whether a mouse phantom of this nucleus images tissue water."""
    return str(nucleus).strip() == "H1"


def injection_compounds(nucleus: str) -> Dict[str, str]:
    """Return the injection compounds offered for a nucleus, with labels."""
    if uses_tissue_water(nucleus):
        return dict(TISSUE_WATER_COMPOUND_LABELS)
    return {key: label for key, label in INJECTION_COMPOUNDS.items() if key != "none"}


def injection_compound_label(nucleus: str, compound: str) -> str:
    """Return the label of a compound as seen by this nucleus."""
    return injection_compounds(nucleus).get(compound, INJECTION_COMPOUNDS[compound])


# Bounds of the procedural body surface in atlas coordinates. ``mouse_size_m``
# refers to this visible bounding box, rather than to the wider abstract atlas
# coordinate cube.
MOUSE_ATLAS_BOUNDS = np.asarray(
    ((-0.62, 0.62), (-0.52, 0.52), (-1.15, 1.10)), dtype=float
)


@dataclass(frozen=True)
class VascularNode:
    """One named vascular junction in normalized mouse coordinates."""

    name: str
    position: Tuple[float, float, float]
    kind: str = "junction"

    def validate(self) -> None:
        if not self.name.strip():
            raise ValueError("vascular node name must not be empty")
        values = np.asarray(self.position, dtype=float)
        if values.shape != (3,) or not np.all(np.isfinite(values)):
            raise ValueError("vascular node position requires three finite values")
        if np.any(np.abs(values) > 1.5):
            raise ValueError("vascular node position is outside the mouse template")


@dataclass(frozen=True)
class VascularEdge:
    """Directed major-vessel segment with a piecewise-linear centerline."""

    name: str
    source: str
    destination: str
    centerline: Tuple[Tuple[float, float, float], ...]
    radius_m: float
    relative_flow: float
    kind: str = "arterial"

    def validate(self, node_names: Iterable[str]) -> None:
        known = set(node_names)
        if not self.name.strip():
            raise ValueError("vascular edge name must not be empty")
        if self.source not in known or self.destination not in known:
            raise ValueError("vascular edge references an unknown node")
        points = np.asarray(self.centerline, dtype=float)
        if points.ndim != 2 or points.shape[0] < 2 or points.shape[1] != 3:
            raise ValueError("vascular centerline requires at least two 3D points")
        if not np.all(np.isfinite(points)):
            raise ValueError("vascular centerline must be finite")
        if not np.isfinite(self.radius_m) or self.radius_m <= 0:
            raise ValueError("vascular radius must be positive and finite")
        if not np.isfinite(self.relative_flow) or self.relative_flow <= 0:
            raise ValueError("vascular relative flow must be positive and finite")
        if self.kind not in {"arterial", "venous"}:
            raise ValueError("vascular edge kind must be arterial or venous")


@dataclass(frozen=True)
class VascularGraph:
    """Small directed graph of the explicitly resolved major vessels."""

    nodes: Tuple[VascularNode, ...]
    edges: Tuple[VascularEdge, ...]

    def validate(self) -> None:
        names = [node.name for node in self.nodes]
        if not names or len(names) != len(set(names)):
            raise ValueError("vascular graph requires uniquely named nodes")
        for node in self.nodes:
            node.validate()
        edge_names = [edge.name for edge in self.edges]
        if not edge_names or len(edge_names) != len(set(edge_names)):
            raise ValueError("vascular graph requires uniquely named edges")
        for edge in self.edges:
            edge.validate(names)

    def to_dict(self) -> Dict:
        return {
            "nodes": [asdict(node) for node in self.nodes],
            "edges": [asdict(edge) for edge in self.edges],
        }

    @classmethod
    def from_dict(cls, values: Dict) -> "VascularGraph":
        graph = cls(
            nodes=tuple(VascularNode(**item) for item in values["nodes"]),
            edges=tuple(
                VascularEdge(
                    **{
                        **item,
                        "centerline": tuple(
                            tuple(point) for point in item["centerline"]
                        ),
                    }
                )
                for item in values["edges"]
            ),
        )
        graph.validate()
        return graph


@dataclass
class MousePerfusionConfig:
    """Serializable authoring configuration for the reference mouse phantom."""

    name: str = "Mouse renal perfusion phantom"
    shape: Tuple[int, int, int] = (64, 64, 105)
    fov_m: Tuple[float, float, float] = (0.032, 0.032, 0.105)
    mouse_size_m: Tuple[float, float, float] = (0.028, 0.028, 0.090)
    mouse_offset_m: Tuple[float, float, float] = (0.0, 0.0, 0.0)
    field_strength_t: float = 7.0
    injection_compound: str = "pyruvate"
    # 80 mM pyruvate at ~10 µl/g body weight is a typical mouse injection.
    injection_concentration_mm: float = 80.0
    injection_volume_ul: float = 250.0
    injection_start_s: float = 0.0
    injection_duration_s: float = 2.0
    circulation_delay_s: float = 0.6
    perfusion_timestep_s: float = 0.02
    injection_polarization: float = 10000.0
    bolus_alpha: float = 2.0
    bolus_beta: float = 5.0
    background_perfusion_weight: float = 0.15
    renal_cortex_perfusion_weight: float = 4.0
    renal_medulla_perfusion_weight: float = 2.0
    liver_perfusion_weight: float = 2.8
    # Weights roughly track tissue blood flow in ml/g/min: mouse myocardium
    # ~5.6 (ASL), whole-brain CBF ~0.8-1.0 under isoflurane, renal cortex ~4.
    heart_perfusion_weight: float = 5.5
    brain_perfusion_weight: float = 1.0
    vessel_perfusion_weight: float = 8.0
    tissue_clearance_s_inv: float = 0.18
    # None takes the compound default (default_renal_excretion_s_inv).
    renal_excretion_s_inv: Optional[float] = None
    renal_tubular_transit_s: float = 45.0
    # Urine collects in the renal pelvis before it drains into the ureter.
    renal_pelvis_enabled: bool = True
    renal_pelvis_transit_s: float = 10.0
    ureter_transit_s: float = 15.0
    left_cortex_kpl_s_inv: float = 0.08
    left_medulla_kpl_s_inv: float = 0.04
    right_cortex_kpl_s_inv: float = 0.08
    right_medulla_kpl_s_inv: float = 0.04
    liver_kpa_s_inv: float = 0.05
    # Fed C57BL/6 mouse heart (Dodd et al. 2013): kPL 0.030, kPA 0.009 s^-1.
    heart_kpl_s_inv: float = 0.03
    heart_kpa_s_inv: float = 0.009
    # Human brain (Grist et al. 2019) kPL 0.012 s^-1; transport across the
    # blood-brain barrier limits the apparent conversion in rodents as well.
    brain_kpl_s_inv: float = 0.012
    brain_kpa_s_inv: float = 0.0
    # In-vivo rat kidney pH from Z-OMPD imaging (Grashei et al.):
    # blood 7.39, cortex 7.43, medulla 6.94, renal pelvis (urine) 6.42.
    left_cortex_ph: float = 7.43
    left_medulla_ph: float = 6.94
    right_cortex_ph: float = 7.43
    right_medulla_ph: float = 6.94
    background_ph: float = 7.39
    blood_ph: float = 7.39
    urine_ph: float = 6.42
    # "regional" gives every renal region one pH. "nephron" mixes three fluid
    # spaces per kidney voxel following Layton & Layton (2019, Fig. 3F):
    # extracellular space (cortex pH, falling to the papillary interstitium),
    # proximal tubule + descending limb fluid (pH 7.4 -> ~7.0) and distal
    # nephron + collecting duct fluid (acidified towards urine pH ~6.2), each
    # weighted by the time the excreted compound spends in those segments.
    renal_ph_model: str = "regional"
    proximal_tubule_ph: float = 7.2
    distal_tubule_ph: float = 6.3
    papilla_interstitial_ph: float = 7.3
    breathing_enabled: bool = False
    breathing_rate_hz: float = 1.2
    breathing_amplitude_mm: float = 1.0
    breathing_phase_rad: float = 0.0
    # Relaxation of the injected hyperpolarized compound (all its labelled
    # carbons) and of its metabolic products (lactate and alanine).
    injected_t1_s: float = 25.0
    injected_t2_s: float = 0.300
    injected_t2_star_s: float = 0.020
    metabolite_t1_s: float = 25.0
    metabolite_t2_s: float = 0.300
    metabolite_t2_star_s: float = 0.020
    transverse_decay: str = "t2_star"
    spectral_reference_ppm: float = 171.076
    spectral_bandwidth_ppm: float = 18.0
    spectral_points: int = 257
    metadata: Dict = field(default_factory=dict)
    temperature_k: float = 310.15
    # The injection polarization is a multiple of this nucleus' thermal
    # polarization; workspace nucleus changes rebase both together.
    nucleus: str = "C13"
    # Gadolinium DCE of the 1H mouse (compound "contrast_agent"): relaxivity
    # in 1/(mM s), whole-body physiology of the arterial input function and
    # extended Tofts parameters (Ktrans 1/min, ve, vp) per tissue.
    contrast_agent: str = "gd_dota"
    contrast_r1_mm_s_inv: float = 3.0
    contrast_r2_mm_s_inv: float = 4.0
    body_mass_g: float = 25.0
    hematocrit: float = 0.45
    cardiac_output_ml_min: float = 15.0
    gfr_ml_min: float = 0.25
    capillary_ps_ml_min: float = 1.2
    contrast_horizon_s: float = 900.0
    contrast_step_s: float = 0.5
    dce_tofts_parameters: Dict = field(
        default_factory=lambda: dict(DEFAULT_TOFTS_PARAMETERS)
    )
    # Transport solver mode: "delayed_source" (Eulerian voxelwise delayed inflow)
    # or "lagrangian" (moving spin particles along VascularGraph on CPU/Metal GPU).
    transport_mode: str = "delayed_source"
    lagrangian_num_particles: int = 200_000
    lagrangian_velocity_profile: str = "poiseuille"
    lagrangian_recirculation: bool = True
    lagrangian_motion_timestep_s: float = 1e-3
    lagrangian_idle_motion_timestep_s: Optional[float] = None
    lagrangian_seed: int = 42

    @property
    def nephron_ph_active(self) -> bool:
        """Whether excreted Z-OMPD fills nephron-segment pools in the kidneys."""
        return (
            self.renal_ph_model == "nephron"
            and self.injection_compound == "z_ompd"
            and not uses_tissue_water(self.nucleus)
        )

    @property
    def dce_enabled(self) -> bool:
        return (
            uses_tissue_water(self.nucleus)
            and self.injection_compound == "contrast_agent"
        )

    def __post_init__(self) -> None:
        if self.renal_excretion_s_inv is None:
            self.renal_excretion_s_inv = default_renal_excretion_s_inv(
                self.injection_compound
            )

    def validate(self) -> None:
        self.shape = tuple(int(value) for value in self.shape)
        self.fov_m = tuple(float(value) for value in self.fov_m)
        self.mouse_size_m = tuple(float(value) for value in self.mouse_size_m)
        self.mouse_offset_m = tuple(float(value) for value in self.mouse_offset_m)
        if not self.name.strip():
            raise ValueError("mouse phantom name must not be empty")
        self.injection_compound = str(self.injection_compound).strip().lower()
        if self.injection_compound not in INJECTION_COMPOUNDS:
            raise ValueError(
                "injection compound must be one of "
                + ", ".join(sorted(INJECTION_COMPOUNDS))
            )
        if self.injection_compound == "none" and not uses_tissue_water(self.nucleus):
            raise ValueError(
                "a mouse without injection needs 1H tissue water; "
                f"{self.nucleus} needs an injected compound"
            )
        if self.renal_excretion_s_inv is None:
            self.renal_excretion_s_inv = default_renal_excretion_s_inv(
                self.injection_compound
            )
        self.transverse_decay = str(self.transverse_decay).strip().lower()
        if self.transverse_decay not in TRANSVERSE_DECAY_MODES:
            raise ValueError(
                "transverse decay must be one of "
                + ", ".join(sorted(TRANSVERSE_DECAY_MODES))
            )
        self.nucleus = str(self.nucleus).strip()
        if self.nucleus not in NUCLEUS_SPIN:
            raise ValueError(
                "nucleus must be one of " + ", ".join(sorted(NUCLEUS_SPIN))
            )
        if len(self.shape) != 3 or any(value < 8 for value in self.shape):
            raise ValueError("mouse phantom matrix requires three values >= 8")
        if (
            len(self.fov_m) != 3
            or not np.all(np.isfinite(self.fov_m))
            or np.any(np.asarray(self.fov_m) <= 0)
        ):
            raise ValueError("mouse phantom FOV requires three positive values")
        if (
            len(self.mouse_size_m) != 3
            or not np.all(np.isfinite(self.mouse_size_m))
            or np.any(np.asarray(self.mouse_size_m) <= 0)
        ):
            raise ValueError("mouse size requires three positive values")
        if len(self.mouse_offset_m) != 3 or not np.all(
            np.isfinite(self.mouse_offset_m)
        ):
            raise ValueError("mouse position requires three finite values")
        positive = {
            "field strength": self.field_strength_t,
            "temperature": self.temperature_k,
            "injection duration": self.injection_duration_s,
            "perfusion timestep": self.perfusion_timestep_s,
            "bolus alpha": self.bolus_alpha,
            "bolus beta": self.bolus_beta,
            "breathing rate": self.breathing_rate_hz,
            "injected compound T1": self.injected_t1_s,
            "injected compound T2": self.injected_t2_s,
            "injected compound T2*": self.injected_t2_star_s,
            "metabolite T1": self.metabolite_t1_s,
            "metabolite T2": self.metabolite_t2_s,
            "metabolite T2*": self.metabolite_t2_star_s,
            "spectral bandwidth": self.spectral_bandwidth_ppm,
            "tissue clearance": self.tissue_clearance_s_inv,
        }
        for label, value in positive.items():
            if not np.isfinite(value) or value <= 0:
                raise ValueError(f"{label} must be positive and finite")
        if (
            not np.isfinite(self.injection_polarization)
            or self.injection_polarization < 0
        ):
            raise ValueError("Injection polarization must be finite and non-negative")
        for label, t2, t2_star in (
            ("injected compound", self.injected_t2_s, self.injected_t2_star_s),
            ("metabolite", self.metabolite_t2_s, self.metabolite_t2_star_s),
        ):
            if t2_star > t2:
                raise ValueError(f"{label} T2* must not exceed its T2")
        injection = (self.injection_concentration_mm, self.injection_volume_ul)
        if not np.all(np.isfinite(injection)) or np.any(np.asarray(injection) < 0):
            raise ValueError(
                "injection concentration and volume must be finite and non-negative"
            )
        finite = (
            self.injection_start_s,
            self.circulation_delay_s,
            self.breathing_amplitude_mm,
            self.breathing_phase_rad,
            self.spectral_reference_ppm,
        )
        if not np.all(np.isfinite(finite)) or self.circulation_delay_s < 0:
            raise ValueError("mouse timing and spectral values must be finite")
        self.renal_pelvis_enabled = bool(self.renal_pelvis_enabled)
        excretion = (
            self.renal_excretion_s_inv,
            self.renal_tubular_transit_s,
            self.renal_pelvis_transit_s,
            self.ureter_transit_s,
        )
        if not np.all(np.isfinite(excretion)) or np.any(np.asarray(excretion) < 0):
            raise ValueError(
                "renal excretion rate and urinary transit times must be finite "
                "and non-negative"
            )
        weights = (
            self.background_perfusion_weight,
            self.renal_cortex_perfusion_weight,
            self.renal_medulla_perfusion_weight,
            self.liver_perfusion_weight,
            self.heart_perfusion_weight,
            self.brain_perfusion_weight,
            self.vessel_perfusion_weight,
        )
        if not np.all(np.isfinite(weights)) or np.any(np.asarray(weights) < 0):
            raise ValueError("perfusion weights must be finite and non-negative")
        if not any(value > 0 for value in weights):
            raise ValueError("at least one perfusion weight must be positive")
        rates = (
            self.left_cortex_kpl_s_inv,
            self.left_medulla_kpl_s_inv,
            self.right_cortex_kpl_s_inv,
            self.right_medulla_kpl_s_inv,
            self.liver_kpa_s_inv,
            self.heart_kpl_s_inv,
            self.heart_kpa_s_inv,
            self.brain_kpl_s_inv,
            self.brain_kpa_s_inv,
        )
        if not np.all(np.isfinite(rates)) or np.any(np.asarray(rates) < 0):
            raise ValueError("kPL and kPA values must be finite and non-negative")
        ph_values = (
            self.left_cortex_ph,
            self.left_medulla_ph,
            self.right_cortex_ph,
            self.right_medulla_ph,
            self.background_ph,
            self.blood_ph,
            self.urine_ph,
            self.proximal_tubule_ph,
            self.distal_tubule_ph,
            self.papilla_interstitial_ph,
        )
        if not np.all(np.isfinite(ph_values)) or np.any(
            (np.asarray(ph_values) < 0) | (np.asarray(ph_values) > 14)
        ):
            raise ValueError("pH values must lie between 0 and 14")
        self.renal_ph_model = str(self.renal_ph_model).strip().lower()
        if self.renal_ph_model not in RENAL_PH_MODELS:
            raise ValueError(
                "renal pH model must be one of " + ", ".join(sorted(RENAL_PH_MODELS))
            )
        if (
            int(self.spectral_points) != self.spectral_points
            or self.spectral_points < 2
        ):
            raise ValueError("spectral points must be an integer >= 2")
        self.contrast_agent = str(self.contrast_agent).strip().lower()
        if self.contrast_agent not in CONTRAST_AGENTS:
            raise ValueError(
                "contrast agent must be one of " + ", ".join(sorted(CONTRAST_AGENTS))
            )
        dce = {
            "contrast r1": self.contrast_r1_mm_s_inv,
            "contrast r2": self.contrast_r2_mm_s_inv,
            "capillary PS": self.capillary_ps_ml_min,
            "GFR": self.gfr_ml_min,
        }
        for label, value in dce.items():
            if not np.isfinite(value) or value < 0:
                raise ValueError(f"{label} must be finite and non-negative")
        dce_positive = {
            "body mass": self.body_mass_g,
            "cardiac output": self.cardiac_output_ml_min,
            "contrast horizon": self.contrast_horizon_s,
            "contrast step": self.contrast_step_s,
        }
        for label, value in dce_positive.items():
            if not np.isfinite(value) or value <= 0:
                raise ValueError(f"{label} must be positive and finite")
        if not 0.0 <= self.hematocrit < 1.0:
            raise ValueError("hematocrit must lie in [0, 1)")
        self.dce_tofts_parameters = tofts_parameters(self.dce_tofts_parameters)
        self.transport_mode = str(self.transport_mode).strip().lower()
        if self.transport_mode not in {"delayed_source", "lagrangian"}:
            raise ValueError("transport_mode must be 'delayed_source' or 'lagrangian'")
        if (
            int(self.lagrangian_num_particles) != self.lagrangian_num_particles
            or self.lagrangian_num_particles <= 0
        ):
            raise ValueError("lagrangian_num_particles must be a positive integer")
        self.lagrangian_num_particles = int(self.lagrangian_num_particles)
        self.lagrangian_velocity_profile = (
            str(self.lagrangian_velocity_profile).strip().lower()
        )
        if self.lagrangian_velocity_profile not in {"plug", "poiseuille"}:
            raise ValueError(
                "lagrangian_velocity_profile must be 'plug' or 'poiseuille'"
            )
        self.lagrangian_recirculation = bool(self.lagrangian_recirculation)
        self.lagrangian_motion_timestep_s = float(self.lagrangian_motion_timestep_s)
        if (
            not np.isfinite(self.lagrangian_motion_timestep_s)
            or self.lagrangian_motion_timestep_s <= 0.0
        ):
            raise ValueError("lagrangian_motion_timestep_s must be positive and finite")
        if self.lagrangian_idle_motion_timestep_s is not None:
            self.lagrangian_idle_motion_timestep_s = float(
                self.lagrangian_idle_motion_timestep_s
            )
            if (
                not np.isfinite(self.lagrangian_idle_motion_timestep_s)
                or self.lagrangian_idle_motion_timestep_s
                < self.lagrangian_motion_timestep_s
            ):
                raise ValueError(
                    "lagrangian_idle_motion_timestep_s must be finite and >= lagrangian_motion_timestep_s"
                )
        self.lagrangian_seed = int(self.lagrangian_seed) & 0xFFFFFFFF

    @property
    def injection_amount_umol(self) -> float:
        """Injected dose; mM × µl = nmol. Without a compound nothing is injected."""
        if self.injection_compound == "none":
            return 0.0
        return self.injection_concentration_mm * self.injection_volume_ul * 1e-3

    @property
    def contrast_dose_mmol_per_kg(self) -> float:
        """Injected dose per body weight; µmol/g = mmol/kg."""
        return self.injection_amount_umol / self.body_mass_g

    def solver_t2_s(self, t2_s: float, t2_star_s: float) -> float:
        """Return the transverse decay constant handed to the Bloch solver."""
        return t2_star_s if self.transverse_decay == "t2_star" else t2_s

    def to_dict(self) -> Dict:
        self.validate()
        return asdict(self)

    @classmethod
    def from_dict(cls, values: Dict) -> "MousePerfusionConfig":
        restored = dict(values)
        # Older phantoms stored the dose directly; keep it at the default
        # injection volume.
        legacy_amount = restored.pop("injection_amount_umol", None)
        if legacy_amount is not None and "injection_concentration_mm" not in restored:
            volume = float(restored.get("injection_volume_ul", cls.injection_volume_ul))
            restored["injection_volume_ul"] = volume
            restored["injection_concentration_mm"] = float(legacy_amount) / (
                volume * 1e-3
            )
        # Older phantoms named relaxation by pyruvate/lactate and used T2 as
        # both decay constant and linewidth. Equal T2* keeps their behaviour.
        legacy_relaxation = {
            key: restored.pop(key)
            for key in (
                "pyruvate_t1_s",
                "pyruvate_t2_s",
                "lactate_t1_s",
                "lactate_t2_s",
            )
            if key in restored
        }
        if legacy_relaxation:
            injected = (
                "lactate"
                if restored.get("injection_compound") == "lactate"
                else "pyruvate"
            )
            for prefix, source in (("injected", injected), ("metabolite", "lactate")):
                t1 = legacy_relaxation.get(f"{source}_t1_s")
                t2 = legacy_relaxation.get(f"{source}_t2_s")
                if t1 is not None:
                    restored.setdefault(f"{prefix}_t1_s", t1)
                if t2 is not None:
                    restored.setdefault(f"{prefix}_t2_s", t2)
                    restored.setdefault(f"{prefix}_t2_star_s", t2)
        # Older saved phantoms used the FOV as the implicit [-1, 1] atlas
        # extent. Convert that extent to the approximate visible body bounds
        # used by the current, independently editable mouse size.
        # Phantoms saved before renal excretion existed keep their kinetics.
        restored.setdefault("renal_excretion_s_inv", 0.0)
        # Phantoms saved before the renal pelvis existed drained the tubules
        # straight into the ureter.
        restored.setdefault("renal_pelvis_enabled", False)
        # Before heart and brain kinetics existed, the heart was perfused like
        # background tissue and only kidneys and liver converted pyruvate.
        restored.setdefault(
            "heart_perfusion_weight",
            restored.get(
                "background_perfusion_weight", cls.background_perfusion_weight
            ),
        )
        for key in (
            "heart_kpl_s_inv",
            "heart_kpa_s_inv",
            "brain_kpl_s_inv",
            "brain_kpa_s_inv",
        ):
            restored.setdefault(key, 0.0)
        # Before blood and urine pH existed, both followed the background.
        for key in ("blood_ph", "urine_ph"):
            restored.setdefault(key, restored.get("background_ph", cls.background_ph))
        if "mouse_size_m" not in restored:
            legacy_fov = np.asarray(restored.get("fov_m", cls.fov_m), dtype=float)
            restored["mouse_size_m"] = tuple(
                legacy_fov * 0.5 * np.ptp(MOUSE_ATLAS_BOUNDS, axis=1)
            )
        restored.setdefault("transport_mode", "delayed_source")
        restored.setdefault("lagrangian_num_particles", cls.lagrangian_num_particles)
        restored.setdefault(
            "lagrangian_velocity_profile", cls.lagrangian_velocity_profile
        )
        restored.setdefault("lagrangian_recirculation", cls.lagrangian_recirculation)
        restored.setdefault(
            "lagrangian_motion_timestep_s", cls.lagrangian_motion_timestep_s
        )
        restored.setdefault(
            "lagrangian_idle_motion_timestep_s", cls.lagrangian_idle_motion_timestep_s
        )
        restored.setdefault("lagrangian_seed", cls.lagrangian_seed)
        config = cls(**restored)
        config.shape = tuple(config.shape)
        config.fov_m = tuple(config.fov_m)
        config.mouse_size_m = tuple(config.mouse_size_m)
        config.mouse_offset_m = tuple(config.mouse_offset_m)
        return config

    def build(self) -> "MousePerfusionPhantom":
        self.validate()
        return MousePerfusionPhantom.from_config(self)


def reference_mouse_vascular_graph() -> VascularGraph:
    """Return the deterministic major-vessel scaffold of the reference mouse."""

    nodes = (
        VascularNode("tail_vein", (0.10, 0.02, -0.92), "injection"),
        VascularNode("right_heart", (0.07, 0.02, 0.42), "heart"),
        VascularNode("lungs", (0.00, 0.00, 0.52), "lung_bed"),
        VascularNode("left_heart", (-0.07, 0.02, 0.42), "heart"),
        VascularNode("renal_aorta", (-0.055, 0.00, -0.08), "bifurcation"),
        VascularNode("left_kidney", (-0.36, -0.03, -0.10), "organ_bed"),
        VascularNode("right_kidney", (0.36, -0.03, -0.10), "organ_bed"),
        VascularNode("renal_vena_cava", (0.055, 0.00, -0.08), "junction"),
        VascularNode("aortic_arch", (-0.06, 0.01, 0.48), "bifurcation"),
        VascularNode("brain", (0.00, 0.00, 0.76), "organ_bed"),
        VascularNode("liver", (0.10, 0.08, 0.18), "organ_bed"),
    )
    edges = (
        VascularEdge(
            "tail_venous_return",
            "tail_vein",
            "right_heart",
            ((0.10, 0.02, -0.92), (0.07, 0.02, 0.42)),
            0.00055,
            1.0,
            "venous",
        ),
        VascularEdge(
            "pulmonary_artery",
            "right_heart",
            "lungs",
            ((0.07, 0.02, 0.42), (0.00, 0.00, 0.52)),
            0.00065,
            1.0,
            "venous",
        ),
        VascularEdge(
            "pulmonary_vein",
            "lungs",
            "left_heart",
            ((0.00, 0.00, 0.52), (-0.07, 0.02, 0.42)),
            0.00065,
            1.0,
            "arterial",
        ),
        VascularEdge(
            "descending_aorta",
            "left_heart",
            "renal_aorta",
            ((-0.07, 0.02, 0.42), (-0.055, 0.00, -0.08)),
            0.00060,
            1.0,
            "arterial",
        ),
        VascularEdge(
            "aortic_arch",
            "left_heart",
            "aortic_arch",
            ((-0.07, 0.02, 0.42), (-0.06, 0.01, 0.48)),
            0.00055,
            1.0,
            "arterial",
        ),
        VascularEdge(
            "carotid_artery",
            "aortic_arch",
            "brain",
            ((-0.06, 0.01, 0.48), (-0.03, 0.0, 0.62), (0.0, 0.0, 0.76)),
            0.00028,
            0.16,
            "arterial",
        ),
        VascularEdge(
            "cerebral_venous_return",
            "brain",
            "right_heart",
            ((0.0, 0.0, 0.76), (0.08, 0.01, 0.58), (0.07, 0.02, 0.42)),
            0.00030,
            0.16,
            "venous",
        ),
        VascularEdge(
            "hepatic_artery",
            "renal_aorta",
            "liver",
            ((-0.055, 0.00, -0.08), (-0.06, 0.01, 0.30), (0.10, 0.08, 0.18)),
            0.00032,
            0.25,
            "arterial",
        ),
        VascularEdge(
            "hepatic_vein",
            "liver",
            "renal_vena_cava",
            ((0.10, 0.08, 0.18), (0.055, 0.00, -0.08)),
            0.00038,
            0.25,
            "venous",
        ),
        VascularEdge(
            "left_renal_artery",
            "renal_aorta",
            "left_kidney",
            ((-0.055, 0.00, -0.08), (-0.36, -0.03, -0.10)),
            0.00035,
            0.5,
            "arterial",
        ),
        VascularEdge(
            "right_renal_artery",
            "renal_aorta",
            "right_kidney",
            ((-0.055, 0.00, -0.08), (0.36, -0.03, -0.10)),
            0.00035,
            0.5,
            "arterial",
        ),
        VascularEdge(
            "left_renal_vein",
            "left_kidney",
            "renal_vena_cava",
            ((-0.36, -0.03, -0.10), (0.055, 0.00, -0.08)),
            0.00040,
            0.5,
            "venous",
        ),
        VascularEdge(
            "right_renal_vein",
            "right_kidney",
            "renal_vena_cava",
            ((0.36, -0.03, -0.10), (0.055, 0.00, -0.08)),
            0.00040,
            0.5,
            "venous",
        ),
        VascularEdge(
            "vena_cava",
            "renal_vena_cava",
            "right_heart",
            ((0.055, 0.00, -0.08), (0.07, 0.02, 0.42)),
            0.00065,
            1.0,
            "venous",
        ),
    )
    graph = VascularGraph(nodes=nodes, edges=edges)
    graph.validate()
    return graph


def _normalized_axes(shape: Tuple[int, int, int]):
    return tuple(
        (np.arange(count, dtype=float) + 0.5) / count * 2.0 - 1.0 for count in shape
    )


def _anatomy_axes(
    shape: Tuple[int, int, int],
    fov_m: Tuple[float, float, float],
    mouse_size_m: Tuple[float, float, float],
    mouse_offset_m: Tuple[float, float, float] = (0.0, 0.0, 0.0),
    grid_center_m: Tuple[float, float, float] = (0.0, 0.0, 0.0),
):
    """Return voxel centres in atlas coordinates for a physical FOV."""

    normalized_fov_axes = _normalized_axes(shape)
    atlas_centers = np.mean(MOUSE_ATLAS_BOUNDS, axis=1)
    atlas_spans = np.ptp(MOUSE_ATLAS_BOUNDS, axis=1)
    return tuple(
        atlas_center
        + (float(grid_center) + axis * 0.5 * float(fov_extent) - float(mouse_offset))
        * float(atlas_span)
        / float(mouse_extent)
        for axis, fov_extent, mouse_extent, mouse_offset, grid_center, atlas_center, atlas_span in zip(
            normalized_fov_axes,
            fov_m,
            mouse_size_m,
            mouse_offset_m,
            grid_center_m,
            atlas_centers,
            atlas_spans,
        )
    )


def _ellipsoid(x, y, z, center, radii):
    return ((x - center[0]) / radii[0]) ** 2 + ((y - center[1]) / radii[1]) ** 2 + (
        (z - center[2]) / radii[2]
    ) ** 2 <= 1.0


_BLADDER_CENTER = (0.0, 0.06, -0.68)
_BLADDER_RADII = (0.12, 0.12, 0.10)
_URETER_RADIUS_M = 0.00025
_URETER_CENTERLINES = {
    "left": ((-0.22, -0.03, -0.14), (-0.16, -0.01, -0.40), (-0.07, 0.04, -0.60)),
    "right": ((0.22, -0.03, -0.14), (0.16, -0.01, -0.40), (0.07, 0.04, -0.60)),
}
# The renal pelvis fills the medial renal sinus between medulla and hilum,
# where the ureter leaves the kidney.
_RENAL_PELVIS_CENTERS = {
    "left": (-0.235, -0.03, -0.11),
    "right": (0.235, -0.03, -0.11),
}
_RENAL_PELVIS_RADII = (0.055, 0.05, 0.10)
_RENAL_MEDULLA_CENTERS = {
    "left": (-0.36, -0.03, -0.10),
    "right": (0.36, -0.03, -0.10),
}
_RENAL_MEDULLA_RADII = (0.105, 0.09, 0.14)


def _tube(x, y, z, centerline, radius_m, atlas_to_m):
    """Return voxels within ``radius_m`` of an atlas-space polyline."""

    points = np.asarray(centerline, dtype=float) * atlas_to_m
    coordinates = np.stack((x, y, z), axis=-1) * atlas_to_m
    inside = np.zeros(x.shape, dtype=bool)
    for start, end in zip(points[:-1], points[1:]):
        direction = end - start
        parameter = np.clip(
            np.sum((coordinates - start) * direction, axis=-1)
            / float(direction @ direction),
            0.0,
            1.0,
        )
        closest = start + parameter[..., None] * direction
        inside |= np.sum((coordinates - closest) ** 2, axis=-1) <= radius_m**2
    return inside


def _rasterize_vascular_graph(
    shape: Tuple[int, int, int],
    fov_m: Tuple[float, float, float],
    graph: VascularGraph,
    mouse_size_m: Optional[Tuple[float, float, float]] = None,
    mouse_offset_m: Tuple[float, float, float] = (0.0, 0.0, 0.0),
    grid_center_m: Tuple[float, float, float] = (0.0, 0.0, 0.0),
):
    axes = _normalized_axes(shape)
    normalized = np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1)
    physical = normalized * (np.asarray(fov_m, dtype=float) / 2.0) + np.asarray(
        grid_center_m, dtype=float
    )
    voxel_spacing_m = np.asarray(fov_m, dtype=float) / np.asarray(shape, dtype=float)
    resolved_axes = np.asarray(shape, dtype=int) > 1
    minimum_resolved_radius_m = 0.6 * float(
        np.max(voxel_spacing_m[resolved_axes])
        if np.any(resolved_axes)
        else np.min(voxel_spacing_m)
    )
    arterial = np.zeros(shape, dtype=bool)
    venous = np.zeros(shape, dtype=bool)
    transit_fraction = np.full(shape, np.inf, dtype=float)
    edge_transit = {
        "tail_venous_return": (0.00, 0.32),
        "pulmonary_artery": (0.32, 0.46),
        "pulmonary_vein": (0.46, 0.58),
        "descending_aorta": (0.58, 0.78),
        "aortic_arch": (0.58, 0.68),
        "carotid_artery": (0.68, 0.92),
        "hepatic_artery": (0.72, 0.92),
        "left_renal_artery": (0.78, 0.96),
        "right_renal_artery": (0.78, 0.96),
        "cerebral_venous_return": (1.05, 1.28),
        "hepatic_vein": (1.05, 1.25),
        "left_renal_vein": (1.05, 1.22),
        "right_renal_vein": (1.05, 1.22),
        "vena_cava": (1.22, 1.38),
    }
    visible_mouse_size_m = np.asarray(
        fov_m if mouse_size_m is None else mouse_size_m, dtype=float
    )
    atlas_centers = np.mean(MOUSE_ATLAS_BOUNDS, axis=1)
    atlas_spans = np.ptp(MOUSE_ATLAS_BOUNDS, axis=1)
    for edge in graph.edges:
        points = (
            np.asarray(edge.centerline, dtype=float) - atlas_centers
        ) / atlas_spans * visible_mouse_size_m + np.asarray(mouse_offset_m, dtype=float)
        target = arterial if edge.kind == "arterial" else venous
        resolved_radius_m = max(edge.radius_m, minimum_resolved_radius_m)
        segment_lengths = np.linalg.norm(np.diff(points, axis=0), axis=1)
        total_length = float(np.sum(segment_lengths))
        cumulative_length = 0.0
        transit_start, transit_end = edge_transit.get(edge.name, (0.7, 1.0))
        for segment_index, (start, end) in enumerate(zip(points[:-1], points[1:])):
            direction = end - start
            length_squared = float(direction @ direction)
            if length_squared == 0.0:
                continue
            relative = physical - start
            parameter = np.clip(
                np.sum(relative * direction, axis=-1) / length_squared, 0.0, 1.0
            )
            closest = start + parameter[..., None] * direction
            distance_squared = np.sum((physical - closest) ** 2, axis=-1)
            inside = distance_squared <= resolved_radius_m**2
            target |= inside
            if total_length > 0.0:
                path_fraction = (
                    cumulative_length + parameter * segment_lengths[segment_index]
                ) / total_length
                candidate = transit_start + path_fraction * (
                    transit_end - transit_start
                )
                transit_fraction[inside] = np.minimum(
                    transit_fraction[inside], candidate[inside]
                )
            cumulative_length += segment_lengths[segment_index]
    return arterial, venous, transit_fraction


def build_reference_mouse_anatomy(
    shape: Tuple[int, int, int],
    fov_m: Tuple[float, float, float],
    graph: Optional[VascularGraph] = None,
    *,
    mouse_size_m: Optional[Tuple[float, float, float]] = None,
    mouse_offset_m: Tuple[float, float, float] = (0.0, 0.0, 0.0),
    grid_center_m: Tuple[float, float, float] = (0.0, 0.0, 0.0),
    return_vascular_transit: bool = False,
    renal_pelvis: bool = False,
):
    """Create a deterministic labelled mouse template and large-vessel masks."""

    graph = reference_mouse_vascular_graph() if graph is None else graph
    atlas_extent_m = fov_m if mouse_size_m is None else mouse_size_m
    x_axis, y_axis, z_axis = _anatomy_axes(
        shape,
        fov_m,
        atlas_extent_m,
        mouse_offset_m,
        grid_center_m,
    )
    x, y, z = np.meshgrid(x_axis, y_axis, z_axis, indexing="ij")
    labels = np.zeros(shape, dtype=np.uint8)

    torso = _ellipsoid(x, y, z, (0.0, 0.0, -0.10), (0.62, 0.52, 0.78))
    tail = _ellipsoid(x, y, z, (0.10, 0.02, -0.87), (0.12, 0.10, 0.28))
    head = _ellipsoid(x, y, z, (0.0, 0.0, 0.72), (0.43, 0.39, 0.30))
    snout = _ellipsoid(x, y, z, (0.0, -0.06, 0.94), (0.24, 0.25, 0.16))
    body = torso | tail | head | snout
    labels[body] = 1

    liver = _ellipsoid(x, y, z, (0.10, 0.08, 0.18), (0.42, 0.34, 0.22)) & body
    lungs = (
        _ellipsoid(x, y, z, (-0.18, 0.0, 0.46), (0.20, 0.24, 0.22))
        | _ellipsoid(x, y, z, (0.18, 0.0, 0.46), (0.20, 0.24, 0.22))
    ) & body
    heart = _ellipsoid(x, y, z, (0.0, 0.04, 0.35), (0.16, 0.18, 0.18)) & body
    brain = _ellipsoid(x, y, z, (0.0, 0.0, 0.74), (0.30, 0.27, 0.18)) & head
    labels[liver] = 6
    labels[lungs] = 7
    labels[heart] = 8
    labels[brain] = 11

    left_kidney = _ellipsoid(x, y, z, (-0.36, -0.03, -0.10), (0.19, 0.16, 0.22)) & body
    right_kidney = _ellipsoid(x, y, z, (0.36, -0.03, -0.10), (0.19, 0.16, 0.22)) & body
    left_medulla = (
        _ellipsoid(x, y, z, _RENAL_MEDULLA_CENTERS["left"], _RENAL_MEDULLA_RADII)
        & left_kidney
    )
    right_medulla = (
        _ellipsoid(x, y, z, _RENAL_MEDULLA_CENTERS["right"], _RENAL_MEDULLA_RADII)
        & right_kidney
    )
    labels[left_kidney] = 2
    labels[left_medulla] = 3
    labels[right_kidney] = 4
    labels[right_medulla] = 5

    kidneys = left_kidney | right_kidney
    bladder = _ellipsoid(x, y, z, _BLADDER_CENTER, _BLADDER_RADII) & body
    labels[bladder] = BLADDER_LABEL
    atlas_to_m = np.asarray(atlas_extent_m, dtype=float) / np.ptp(
        MOUSE_ATLAS_BOUNDS, axis=1
    )
    voxel_spacing_m = np.asarray(fov_m, dtype=float) / np.asarray(shape, dtype=float)
    resolved = np.asarray(shape, dtype=int) > 1
    if renal_pelvis:
        # Keep the pelvis at least about one voxel wide on coarse grids.
        pelvis_radii_m = np.asarray(_RENAL_PELVIS_RADII) * atlas_to_m
        pelvis_radii_m[resolved] = np.maximum(
            pelvis_radii_m[resolved], 0.6 * voxel_spacing_m[resolved]
        )
        for side, kidney in (("left", left_kidney), ("right", right_kidney)):
            pelvis = (
                _ellipsoid(
                    x, y, z, _RENAL_PELVIS_CENTERS[side], pelvis_radii_m / atlas_to_m
                )
                & kidney
            )
            labels[pelvis] = PELVIS_LABELS[side]
    ureter_radius_m = max(
        _URETER_RADIUS_M,
        0.6
        * float(
            np.max(voxel_spacing_m[resolved])
            if np.any(resolved)
            else np.min(voxel_spacing_m)
        ),
    )
    for side, centerline in _URETER_CENTERLINES.items():
        ureter = (
            _tube(x, y, z, centerline, ureter_radius_m, atlas_to_m)
            & body
            & ~kidneys
            & ~bladder
        )
        labels[ureter] = URETER_LABELS[side]

    arterial, venous, vascular_transit = _rasterize_vascular_graph(
        shape,
        fov_m,
        graph,
        atlas_extent_m,
        mouse_offset_m,
        grid_center_m,
    )
    labels[arterial & body] = 9
    labels[venous & body] = 10
    if return_vascular_transit:
        return labels, arterial & body, venous & body, vascular_transit
    return labels, arterial & body, venous & body


@lru_cache(maxsize=4)
def _cached_reference_anatomy(
    shape, fov_m, mouse_size_m, mouse_offset_m, renal_pelvis=False
):
    """Rasterize the reference anatomy once per geometry.

    Editing injection or kinetic parameters rebuilds the phantom many times
    with unchanged geometry; rasterization dominates that rebuild otherwise.
    """

    result = build_reference_mouse_anatomy(
        shape,
        fov_m,
        reference_mouse_vascular_graph(),
        mouse_size_m=mouse_size_m,
        mouse_offset_m=mouse_offset_m,
        return_vascular_transit=True,
        renal_pelvis=renal_pelvis,
    )
    for values in result:
        values.setflags(write=False)
    return result


def _dose_rate_curve(config: MousePerfusionConfig, *, delay_s: float) -> TimeCurve:
    sample_count = 65
    normalized_time = np.linspace(0.0, 1.0, sample_count)
    profile = np.power(normalized_time, config.bolus_alpha) * np.power(
        1.0 - normalized_time, config.bolus_beta
    )
    times = (
        config.injection_start_s
        + float(delay_s)
        + normalized_time * config.injection_duration_s
    )
    area = float(np.sum(0.5 * (profile[:-1] + profile[1:]) * np.diff(times)))
    if area <= 0.0:
        raise ValueError("bolus profile has zero integral")
    amount_mol = config.injection_amount_umol * 1e-6
    rates_mol_s = amount_mol * profile / area
    return TimeCurve(
        tuple(float(value) for value in times),
        tuple(float(value) for value in rates_mol_s),
        interpolation="linear",
        outside="zero",
    )


# Z-OMPD titration (Grashei et al., Supplementary Figure 3): shifts relative
# to [13C]urea follow delta(pH) = delta_min + delta / (1 + 10**(pKa - pH)).
# C5 moves downfield by 3.30 ppm on deprotonation; C1 moves upfield by
# 0.46 ppm, which is why it serves as an internal reference.
UREA_C13_PPM = 163.5
Z_OMPD_PKA = 6.5450
Z_OMPD_TITRATION_PPM = {
    "C5": (12.4801, 3.2975),
    "C1": (8.4919, -0.4644),
}
Z_OMPD_REFERENCE_PH = 7.4
Z_OMPD_C5_POOL = "Z-OMPD C5"
Z_OMPD_C1_POOL = "Z-OMPD C1 reference"
# Nephron pH model: excreted Z-OMPD moves into tubular fluid pools of its
# own pH. Proximal tubule and descending limb fluid stays near plasma pH; the
# distal nephron and collecting duct acidify it towards urine, and the distal
# pools carry on as urine through renal pelvis, ureters and bladder.
Z_OMPD_TUBULAR_POOLS = {
    "proximal": {"C5": "Z-OMPD C5 proximal tubule", "C1": "Z-OMPD C1 proximal tubule"},
    "distal": {
        "C5": "Z-OMPD C5 distal tubule and urine",
        "C1": "Z-OMPD C1 distal tubule and urine",
    },
}
Z_OMPD_CARBON_POOLS = {"C5": Z_OMPD_C5_POOL, "C1": Z_OMPD_C1_POOL}
_TUBULAR_POOL_NAMES = frozenset(
    name for carbons in Z_OMPD_TUBULAR_POOLS.values() for name in carbons.values()
)

# Nephron segments of the Layton & Layton (2019) epithelial transport model:
# (segment, share of the tubular transit time, tubular fluid group, share of
# the segment in cortex, outer medulla and inner medulla). Transit shares
# follow segment length over mean luminal flow velocity, which falls along
# the nephron as water is reabsorbed, so the collecting duct holds the
# longest residence. Loops of Henle of short (cortical) nephrons turn in the
# outer medulla, those of long (juxtamedullary) nephrons in the papilla.
NEPHRON_SEGMENTS = (
    ("proximal tubule", 0.167, "proximal", (0.85, 0.15, 0.0)),
    ("descending limb", 0.031, "proximal", (0.0, 0.6, 0.4)),
    ("thick ascending limb", 0.116, "distal", (0.5, 0.5, 0.0)),
    ("distal convoluted tubule", 0.017, "distal", (1.0, 0.0, 0.0)),
    ("connecting tubule", 0.082, "distal", (1.0, 0.0, 0.0)),
    ("cortical collecting duct", 0.083, "distal", (1.0, 0.0, 0.0)),
    ("outer medullary collecting duct", 0.182, "distal", (0.0, 1.0, 0.0)),
    ("inner medullary collecting duct", 0.322, "distal", (0.0, 0.0, 1.0)),
)
RENAL_REGIONS = ("cortex", "outer_medulla", "inner_medulla")
# Tubular fluid of a region without voxels (coarse grids, cropped FOVs) is
# shown in the nearest region that has voxels.
_RENAL_REGION_FALLBACK = {
    "cortex": ("outer_medulla", "inner_medulla"),
    "outer_medulla": ("inner_medulla", "cortex"),
    "inner_medulla": ("outer_medulla", "cortex"),
}
# Normalized medulla radius below which the medulla counts as inner medulla
# (papilla); the extracellular pH falls from cortex to papilla towards it.
_INNER_MEDULLA_RADIUS = 0.6


def z_ompd_shift_ppm(carbon: str, ph):
    """Return the absolute 13C shift of one Z-OMPD carbon at the given pH."""
    minimum, delta = Z_OMPD_TITRATION_PPM[carbon]
    deprotonated = 1.0 / (1.0 + 10.0 ** (Z_OMPD_PKA - np.asarray(ph, dtype=float)))
    return UREA_C13_PPM + minimum + delta * deprotonated


def _z_ompd_shift_maps(
    ph_map: np.ndarray, tubular_ph_maps: Optional[Dict[str, np.ndarray]] = None
) -> Dict[str, np.ndarray]:
    """Return pool shift maps relative to the reference-pH pool shifts.

    ``tubular_ph_maps`` (keyed by tubular group) adds the nephron pools.
    """
    pool_ph = {name: (carbon, ph_map) for carbon, name in Z_OMPD_CARBON_POOLS.items()}
    for group, values in (tubular_ph_maps or {}).items():
        for carbon, name in Z_OMPD_TUBULAR_POOLS[group].items():
            pool_ph[name] = (carbon, values)
    return {
        name: z_ompd_shift_ppm(carbon, values)
        - z_ompd_shift_ppm(carbon, Z_OMPD_REFERENCE_PH)
        for name, (carbon, values) in pool_ph.items()
    }


def _renal_medulla_radius(config: MousePerfusionConfig, labels: np.ndarray):
    """Return each kidney voxel's normalized radius around its medulla centre.

    Zero is the papilla, one the corticomedullary border; voxels outside the
    kidneys are NaN.
    """
    axes = _anatomy_axes(
        config.shape, config.fov_m, config.mouse_size_m, config.mouse_offset_m
    )
    x, y, z = np.meshgrid(*axes, indexing="ij")
    radius = np.full(labels.shape, np.nan, dtype=np.float64)
    radii = np.asarray(_RENAL_MEDULLA_RADII)
    for side, kidney_labels in RENAL_LABELS.items():
        mask = np.isin(labels, kidney_labels)
        center = np.asarray(_RENAL_MEDULLA_CENTERS[side])
        radius[mask] = np.sqrt(
            ((x[mask] - center[0]) / radii[0]) ** 2
            + ((y[mask] - center[1]) / radii[1]) ** 2
            + ((z[mask] - center[2]) / radii[2]) ** 2
        )
    return radius


def _renal_region_masks(labels: np.ndarray, medulla_radius: np.ndarray):
    """Return ``{side: {region: mask}}`` for cortex, outer and inner medulla."""
    regions = {}
    for side, (cortex, medulla) in RENAL_LABELS.items():
        inner = (labels == medulla) & (medulla_radius < _INNER_MEDULLA_RADIUS)
        regions[side] = {
            "cortex": labels == cortex,
            "outer_medulla": (labels == medulla) & ~inner,
            "inner_medulla": inner,
        }
    return regions


def _nephron_region_weights(region_counts: Dict[str, int]):
    """Return ``{(region, group): segment weights}`` for one kidney.

    Segment shares in empty regions move along the fallback chain, so the
    weights of every segment still sum to one when the kidney has voxels.
    """
    target = {}
    for region in RENAL_REGIONS:
        candidates = (region, *_RENAL_REGION_FALLBACK[region])
        target[region] = next(
            (name for name in candidates if region_counts.get(name, 0) > 0), None
        )
    weights = {}
    for index, (_, _, group, shares) in enumerate(NEPHRON_SEGMENTS):
        for region, share in zip(RENAL_REGIONS, shares):
            if share <= 0.0 or target[region] is None:
                continue
            key = (target[region], group)
            weights.setdefault(key, np.zeros(len(NEPHRON_SEGMENTS)))[index] += share
    return weights


def _compound_pools(config: MousePerfusionConfig) -> Tuple[ChemicalSpecies, ...]:
    """Return the spectral pools associated with the selected injection.

    Pool zero is always the injected source because this is the convention of
    :class:`DynamicSpectralPhantom`.  Non-pyruvate presets deliberately have
    zero conversion and use their second resonance only as a spectral
    reference component for now.  Every pool keeps T2* as its linewidth; the
    solver decay constant (``pool.t2``) follows ``config.transverse_decay``.
    """

    def species(name, shift_ppm, *, metabolite=False):
        t1, t2, t2_star = (
            (
                config.metabolite_t1_s,
                config.metabolite_t2_s,
                config.metabolite_t2_star_s,
            )
            if metabolite
            else (config.injected_t1_s, config.injected_t2_s, config.injected_t2_star_s)
        )
        return ChemicalSpecies(
            name, shift_ppm, t1, config.solver_t2_s(t2, t2_star), t2_star=t2_star
        )

    if config.injection_compound == "pyruvate":
        return (
            species("Pyruvate", 0.0),
            species("Lactate", 183.35 - config.spectral_reference_ppm, metabolite=True),
            species("Alanine", 176.5 - config.spectral_reference_ppm, metabolite=True),
        )
    if config.injection_compound == "lactate":
        return (
            species("Lactate", 0.0),
            species("Spectral reference", -12.274),
        )
    if config.injection_compound == "z_ompd":
        pools = [(carbon, name) for carbon, name in Z_OMPD_CARBON_POOLS.items()]
        if config.nephron_ph_active:
            pools += [
                (carbon, name)
                for carbons in Z_OMPD_TUBULAR_POOLS.values()
                for carbon, name in carbons.items()
            ]
        return tuple(
            species(
                name,
                z_ompd_shift_ppm(carbon, Z_OMPD_REFERENCE_PH)
                - config.spectral_reference_ppm,
            )
            for carbon, name in pools
        )
    return (
        species("Contrast agent", 0.0),
        species("Spectral reference", 0.5 * config.spectral_bandwidth_ppm),
    )


def _tissue_water_pools(config: MousePerfusionConfig) -> Tuple[ChemicalSpecies, ...]:
    """Return the 1H tissue water pools, all on the water resonance."""
    return tuple(
        ChemicalSpecies(name, 0.0, t1, config.solver_t2_s(t2, t2_star), t2_star=t2_star)
        for name, (t1, t2, t2_star) in TISSUE_WATER_POOLS.items()
    )


def _tissue_water_density_maps(labels, vessels) -> Dict[str, np.ndarray]:
    """Return per-pool proton density maps of the labelled anatomy."""
    maps = {
        name: np.zeros(labels.shape, dtype=np.float64) for name in TISSUE_WATER_POOLS
    }
    for label, (name, density) in TISSUE_WATER_BY_LABEL.items():
        maps[name][labels == label] = density
    # Major vessels run through other tissue labels and carry blood there.
    vessels = vessels & (labels > 0)
    for name, values in maps.items():
        values[vessels] = BLOOD_WATER_DENSITY if name == "Blood water" else 0.0
    return maps


def _cumulative_trapezoid(values: np.ndarray, times: np.ndarray) -> np.ndarray:
    result = np.zeros_like(values, dtype=float)
    result[1:] = np.cumsum(0.5 * (values[1:] + values[:-1]) * np.diff(times))
    return result


def _well_mixed_stage(
    times: np.ndarray,
    inflow: np.ndarray,
    transit_s: float,
    relaxation_s_inv: float = 0.0,
):
    """Return the amount in, and the outflow of, a well-mixed compartment.

    The compartment empties at ``1 / transit_s`` and its content decays at
    ``relaxation_s_inv``; ``inflow`` is piecewise linear on ``times``. A zero
    transit time passes the inflow straight through.
    """

    if transit_s <= 0.0:
        return np.zeros_like(inflow), inflow.copy()
    amount = _decaying_amount(times, inflow, 1.0 / transit_s + relaxation_s_inv)
    return amount, amount / transit_s


def _decaying_amount(times: np.ndarray, inflow: np.ndarray, rate: float):
    """Return the amount fed by piecewise-linear ``inflow`` decaying at ``rate``."""

    if rate <= 0.0:
        return _cumulative_trapezoid(inflow, times)
    steps = np.diff(times)
    x = rate * steps
    decay = np.exp(-x)
    forcing = inflow[:-1] * (-np.expm1(-x) / rate) + np.diff(inflow) / steps * (
        (x + np.expm1(-x)) / rate**2
    )
    amount = np.zeros_like(inflow)
    if steps.size and np.allclose(steps, steps[0], rtol=1e-9, atol=0.0):
        amount[1:] = lfilter([1.0], [1.0, -decay[0]], forcing)
    else:
        for index in range(1, amount.size):
            amount[index] = amount[index - 1] * decay[index - 1] + forcing[index - 1]
    return amount


def _nephron_segment_amounts(
    times: np.ndarray,
    excreted_rate: np.ndarray,
    tubular_transit_s: float,
    relaxation_s_inv: float = 0.0,
    quadrature_points: int = 32,
) -> np.ndarray:
    """Return the excreted amount inside each of ``NEPHRON_SEGMENTS``.

    Uses the transit model of :func:`_urinary_transport`: a nephron's transit
    time is uniform between 0.5 and 1.5 times the mean, and the fluid spends
    each segment's share of it in that segment. The segment amounts sum to
    the ``"tubular"`` amount of :func:`_urinary_transport`; ``relaxation_s_inv``
    decays them during transit. Returns an array of shape (segments, times).
    """

    times = np.asarray(times, dtype=float)
    excreted_rate = np.asarray(excreted_rate, dtype=float)
    # Amount excreted since the start and decayed since excretion; the part
    # excreted more than d seconds ago is exp(-R d) * cumulative(t - d).
    cumulative = _decaying_amount(times, excreted_rate, relaxation_s_inv)
    fractions = 0.5 + (np.arange(quadrature_points) + 0.5) / quadrature_points
    boundaries = np.concatenate(
        ([0.0], np.cumsum([segment[1] for segment in NEPHRON_SEGMENTS]))
    )
    boundaries /= boundaries[-1]
    older = np.zeros((boundaries.size, times.size))
    for fraction in fractions:
        for index, boundary in enumerate(boundaries):
            delay = tubular_transit_s * fraction * boundary
            older[index] += np.exp(-relaxation_s_inv * delay) * np.interp(
                times - delay, times, cumulative, left=0.0
            )
    older /= quadrature_points
    # Linear interpolation of the decaying cumulative amount can leave
    # round-off-sized negative amounts in late segments.
    return np.maximum(older[:-1] - older[1:], 0.0)


def _urinary_transport(
    times: np.ndarray,
    excreted_rate: np.ndarray,
    tubular_transit_s: float,
    ureter_transit_s: float,
    relaxation_s_inv: float = 0.0,
    quadrature_points: int = 32,
    *,
    pelvis_transit_s: float = 0.0,
):
    """Move an excreted rate through tubules, pelvis and ureter to the bladder.

    Tubular transit times are uniformly distributed between 0.5 and 1.5 times
    the configured mean; renal pelvis and ureter are well-mixed compartments
    emptying at ``1 / pelvis_transit_s`` and ``1 / ureter_transit_s`` (a zero
    transit skips the stage). ``relaxation_s_inv`` additionally decays the
    transported quantity (T1 decay of hyperpolarized excess magnetization).
    Rates are piecewise linear on ``times``. Returns the tubular, pelvis,
    ureter and bladder amounts plus the pelvis, ureter and bladder inflow
    rates; without relaxation the four amounts sum to the cumulative excreted
    amount.
    """

    times = np.asarray(times, dtype=float)
    excreted_rate = np.asarray(excreted_rate, dtype=float)
    fractions = 0.5 + (np.arange(quadrature_points) + 0.5) / quadrature_points
    pelvis_inflow = np.zeros_like(excreted_rate)
    for fraction in fractions:
        delay = tubular_transit_s * fraction
        pelvis_inflow += np.exp(-relaxation_s_inv * delay) * np.interp(
            times - delay, times, excreted_rate, left=0.0
        )
    pelvis_inflow /= quadrature_points
    left_tubules = _cumulative_trapezoid(pelvis_inflow, times)
    pelvis, ureter_inflow = _well_mixed_stage(
        times, pelvis_inflow, pelvis_transit_s, relaxation_s_inv
    )
    ureter, bladder_inflow = _well_mixed_stage(
        times, ureter_inflow, ureter_transit_s, relaxation_s_inv
    )
    return {
        "tubular": _cumulative_trapezoid(excreted_rate, times) - left_tubules,
        "pelvis": pelvis,
        "ureter": ureter,
        "bladder": left_tubules - pelvis - ureter,
        "pelvis_inflow": pelvis_inflow,
        "ureter_inflow": ureter_inflow,
        "bladder_inflow": bladder_inflow,
    }


class MousePerfusionPhantom(DynamicSpectralPhantom):
    """Reference mouse anatomy compiled to the existing dynamic MRI model.

    The sequence solver consumes a dose-conserving delivery map with voxelwise
    arrival delays. This produces a moving, dispersing source without claiming
    to be the later graph-based advection/exchange solver.
    """

    @classmethod
    def from_config(cls, config: MousePerfusionConfig) -> "MousePerfusionPhantom":
        config.validate()
        graph = reference_mouse_vascular_graph()
        labels, arterial, venous, vascular_transit = (
            values.copy()
            for values in _cached_reference_anatomy(
                tuple(config.shape),
                tuple(config.fov_m),
                tuple(config.mouse_size_m),
                tuple(config.mouse_offset_m),
                config.renal_pelvis_enabled,
            )
        )
        if not np.any(labels > 0):
            raise ValueError("mouse position and FOV do not overlap")

        kpl = np.zeros(config.shape, dtype=np.float64)
        kpl[labels == 2] = config.left_cortex_kpl_s_inv
        kpl[labels == 3] = config.left_medulla_kpl_s_inv
        kpl[labels == 4] = config.right_cortex_kpl_s_inv
        kpl[labels == 5] = config.right_medulla_kpl_s_inv
        kpl[labels == 8] = config.heart_kpl_s_inv
        kpl[labels == 11] = config.brain_kpl_s_inv
        tissue_water = uses_tissue_water(config.nucleus)
        if config.injection_compound != "pyruvate" or tissue_water:
            kpl.fill(0.0)

        kpa = np.zeros(config.shape, dtype=np.float64)
        if config.injection_compound == "pyruvate" and not tissue_water:
            kpa[labels == 6] = config.liver_kpa_s_inv
            kpa[labels == 8] = config.heart_kpa_s_inv
            kpa[labels == 11] = config.brain_kpa_s_inv

        ph_map = np.full(config.shape, config.background_ph, dtype=np.float64)
        ph_map[labels == 2] = config.left_cortex_ph
        ph_map[labels == 3] = config.left_medulla_ph
        ph_map[labels == 4] = config.right_cortex_ph
        ph_map[labels == 5] = config.right_medulla_ph
        ph_map[np.isin(labels, (9, 10)) | arterial | venous] = config.blood_ph
        ph_map[np.isin(labels, URINARY_LUMEN_LABELS)] = config.urine_ph
        tubular_ph_maps = None
        if config.nephron_ph_active:
            # ``ph_map`` is the extracellular pH; it falls from the cortex
            # value at the corticomedullary border to the papillary
            # interstitium. Tubular fluid carries its own pH in its own pools.
            medulla_radius = _renal_medulla_radius(config, labels)
            for side, (_, medulla) in RENAL_LABELS.items():
                cortex_ph = getattr(config, f"{side}_cortex_ph")
                mask = labels == medulla
                ph_map[mask] = config.papilla_interstitial_ph + (
                    cortex_ph - config.papilla_interstitial_ph
                ) * np.clip(medulla_radius[mask], 0.0, 1.0)
            distal_ph = np.full(config.shape, config.distal_tubule_ph)
            distal_ph[np.isin(labels, URINARY_LUMEN_LABELS)] = config.urine_ph
            tubular_ph_maps = {
                "proximal": np.full(config.shape, config.proximal_tubule_ph),
                "distal": distal_ph,
            }

        perfusion_weight = np.zeros(config.shape, dtype=np.float64)
        body = labels > 0
        perfusion_weight[body] = config.background_perfusion_weight
        perfusion_weight[np.isin(labels, (2, 4))] = config.renal_cortex_perfusion_weight
        perfusion_weight[np.isin(labels, (3, 5))] = (
            config.renal_medulla_perfusion_weight
        )
        perfusion_weight[labels == 6] = config.liver_perfusion_weight
        perfusion_weight[labels == 8] = config.heart_perfusion_weight
        perfusion_weight[labels == 11] = config.brain_perfusion_weight
        perfusion_weight[arterial | venous] = config.vessel_perfusion_weight
        # Urine in the ureters and bladder is reached only through renal
        # excretion, never directly by the vascular bolus.
        perfusion_weight[np.isin(labels, URINARY_LUMEN_LABELS)] = 0.0
        voxel_volume_m3 = float(np.prod(np.asarray(config.fov_m) / config.shape))
        spatial_integral = float(np.sum(perfusion_weight) * voxel_volume_m3)
        if spatial_integral <= 0.0:
            raise ValueError("mouse delivery map has zero volume integral")
        # Integral(delivery_map dV) = 1. Multiplication by the mol/s curve
        # therefore yields mol/m^3/s and conserves the configured injected dose.
        delivery_map = perfusion_weight / spatial_integral

        relative_z = _anatomy_axes(
            config.shape,
            config.fov_m,
            config.mouse_size_m,
            config.mouse_offset_m,
        )[2][None, None, :]
        arrival_time_map = np.full(config.shape, np.nan, dtype=np.float64)
        arrival_variation = 0.08 * (relative_z + 0.25)
        arrival_time_map[body] = (
            config.injection_start_s
            + config.circulation_delay_s
            + np.broadcast_to(arrival_variation, config.shape)[body]
        )
        arrival_time_map[np.isin(labels, (2, 3, 4, 5))] += 0.08
        arrival_time_map[labels == 6] += 0.04
        arrival_time_map[labels == 11] += 0.12
        vascular_support = np.isfinite(vascular_transit) & body
        arrival_time_map[vascular_support] = (
            config.injection_start_s
            + config.circulation_delay_s * vascular_transit[vascular_support]
        )
        arrival_time_map[body] = np.maximum(
            arrival_time_map[body], config.injection_start_s
        )

        pools = _tissue_water_pools(config) if tissue_water else _compound_pools(config)
        zeros = np.zeros(config.shape, dtype=np.float64)
        rate_curve = _dose_rate_curve(config, delay_s=0.0)
        polarization_curve = TimeCurve(
            (rate_curve.times_s[0], rate_curve.times_s[-1]),
            (config.injection_polarization, config.injection_polarization),
            interpolation="linear",
            outside="hold",
        )
        metadata = dict(config.metadata)
        metadata.update(
            {
                "phantom_family": "mouse_perfusion",
                "mouse_perfusion_config": config.to_dict(),
                "mouse_tissue_labels": {
                    str(key): value for key, value in MOUSE_TISSUE_LABELS.items()
                },
                "vascular_graph": graph.to_dict(),
                "concentration_units": "mol/m^3 (numerically mM)",
                "temperature_k": config.temperature_k,
                "injection_amount_mol": config.injection_amount_umol * 1e-6,
                "injection_compound": config.injection_compound,
                "injection_compound_label": injection_compound_label(
                    config.nucleus, config.injection_compound
                ),
                "transport_solver": (
                    "lagrangian_moving_spins"
                    if config.transport_mode == "lagrangian"
                    else "voxelwise_arrival_delay"
                ),
                "transport_preview": "matches_sequence_source_timing",
                "perfusion_preview_model": "delayed_inflow_with_exponential_clearance",
                "renal_excretion_model": (
                    "solver_first_order_washout_with_nephron_segment_and_"
                    "urinary_compartment_sources"
                    if config.nephron_ph_active
                    else "solver_first_order_washout_with_urinary_compartment_sources"
                ),
                "breathing_model": (
                    (
                        "active_bloch"
                        if config.transport_mode == "lagrangian"
                        else "preview_only"
                    )
                    if config.breathing_enabled
                    else "disabled"
                ),
                "ph_model": (
                    "z_ompd_nephron_segment_pools"
                    if config.nephron_ph_active
                    else (
                        "z_ompd_grashei_titration_shift_maps"
                        if config.injection_compound == "z_ompd"
                        else "ground_truth_map_only"
                    )
                ),
                "alanine_conversion_model": (
                    "liver_heart_brain_kpa_dynamic_third_pool"
                    if config.injection_compound == "pyruvate" and not tissue_water
                    else "disabled"
                ),
                "tissue_water_model": (
                    "h1_thermal_tissue_water_7t" if tissue_water else "disabled"
                ),
            }
        )
        dce_kinetics = None
        contrast_relaxation = None
        if config.dce_enabled:
            dce_kinetics = build_mouse_dce_kinetics(
                config,
                labels,
                arterial,
                venous,
                arrival_time_map,
                float(np.prod(np.asarray(config.fov_m) / config.shape)),
                rate_curve,
            )
            contrast_relaxation = dce_kinetics.relaxation(config.contrast_step_s)
            metadata["contrast_model"] = (
                "three_compartment_aif_extended_tofts_fast_exchange"
            )
            metadata["contrast_agent"] = CONTRAST_AGENTS[config.contrast_agent][0]
        if tissue_water:
            # A 13C injection is invisible to 1H and stays a preview only; a
            # contrast agent acts through the tissue water relaxation rates.
            metadata["transport_solver"] = "disabled"
            metadata["renal_excretion_model"] = (
                "contrast_glomerular_filtration" if config.dce_enabled else "disabled"
            )
            initial_maps = _tissue_water_density_maps(labels, arterial | venous)
        else:
            initial_maps = {pool.name: zeros.copy() for pool in pools}
        bolus_inflow = PyruvateInflow(
            rate_curve_s_inv=rate_curve,
            delivery_map=delivery_map,
            polarization_curve=polarization_curve,
            arrival_delay_map_s=(arrival_time_map - config.injection_start_s),
            max_step_s=config.perfusion_timestep_s,
            colabelled_pools=(
                (Z_OMPD_C1_POOL,)
                if config.injection_compound == "z_ompd" and not tissue_water
                else ()
            ),
        )
        reference_ppm = WATER_H1_PPM if tissue_water else config.spectral_reference_ppm
        phantom = cls(
            shape=config.shape,
            fov=config.fov_m,
            pools=pools,
            initial_concentration_maps={
                name: values.copy() for name, values in initial_maps.items()
            },
            initial_spin_density_maps={
                name: values.copy() for name, values in initial_maps.items()
            },
            equilibrium_polarization=1.0,
            kpl_map_s_inv=kpl,
            b0_map_ppm=np.zeros(config.shape, dtype=np.float64),
            field_strength=config.field_strength_t,
            nucleus=config.nucleus,
            spectral_reference_ppm=reference_ppm,
            spectral_window_center_ppm=(
                WATER_H1_PPM
                if tissue_water
                else 0.5 * (config.spectral_reference_ppm + 183.35)
            ),
            spectral_bandwidth_ppm=config.spectral_bandwidth_ppm,
            spectral_points=config.spectral_points,
            name=config.name,
            pyruvate_inflow=None if tissue_water else bolus_inflow,
            conversion_start_s=config.injection_start_s,
            metadata=metadata,
            chemical_shift_maps_ppm=(
                _z_ompd_shift_maps(ph_map, tubular_ph_maps)
                if config.injection_compound == "z_ompd" and not tissue_water
                else None
            ),
            contrast_relaxation=contrast_relaxation,
        )
        phantom.config = config
        phantom.dce_kinetics = dce_kinetics
        phantom.bolus_inflow = bolus_inflow
        phantom.anatomy_labels = labels
        phantom.ph_map = ph_map
        phantom.kpa_map_s_inv = kpa
        phantom.arterial_mask = arterial
        phantom.venous_mask = venous
        phantom.perfusion_arrival_time_s = arrival_time_map
        phantom.vascular_graph = graph
        phantom.vascular_transit_fraction = vascular_transit
        phantom.preview_bolus_time_s = (
            config.injection_start_s - 0.1 * config.injection_duration_s
        )
        if not tissue_water:
            washout = phantom._build_voxel_washout()
            washout.validate(phantom.shape, len(phantom.pools))
            phantom.voxel_washout = washout
        return phantom

    @classmethod
    def from_dynamic_phantom(
        cls, phantom: DynamicSpectralPhantom
    ) -> "MousePerfusionPhantom":
        config_values = phantom.metadata.get("mouse_perfusion_config")
        if config_values is None:
            raise ValueError("dynamic phantom has no mouse perfusion configuration")
        # Configurations saved before the nucleus was stored follow the
        # phantom, which a workspace nucleus change may have rebased.
        config = MousePerfusionConfig.from_dict(
            {"nucleus": phantom.nucleus, **config_values}
        )
        template = cls.from_config(config)
        if uses_tissue_water(config.nucleus) != _has_tissue_water(phantom):
            # Saved under the other nucleus: the pools themselves differ.
            return template
        result = cls.__new__(cls)
        result.__dict__.update(phantom.__dict__)
        for name in (
            "config",
            "anatomy_labels",
            "ph_map",
            "kpa_map_s_inv",
            "arterial_mask",
            "venous_mask",
            "perfusion_arrival_time_s",
            "vascular_graph",
            "vascular_transit_fraction",
            "preview_bolus_time_s",
            "bolus_inflow",
            "dce_kinetics",
            "contrast_relaxation",
        ):
            setattr(result, name, getattr(template, name))
        if (
            config.injection_compound == "z_ompd"
            and result.metadata.get("ph_model") != template.metadata["ph_model"]
        ):
            # Z-OMPD phantoms saved before the titration model carried fixed
            # pool shifts, no pH shift maps and no inflow into C1.
            result.pools = template.pools
            result.chemical_shift_maps_ppm = template.chemical_shift_maps_ppm
            result.pyruvate_inflow = replace(
                result.pyruvate_inflow,
                colabelled_pools=template.pyruvate_inflow.colabelled_pools,
            )
            result.metadata = dict(result.metadata)
            result.metadata["ph_model"] = template.metadata["ph_model"]
            result.metadata["mouse_perfusion_config"] = config.to_dict()
        return result

    @classmethod
    def load(cls, filename) -> "MousePerfusionPhantom":
        return cls.from_dynamic_phantom(DynamicSpectralPhantom.load(filename))

    @property
    def tissue_label_names(self) -> Dict[int, str]:
        return dict(MOUSE_TISSUE_LABELS)

    def bolus_rate_map(self, time_s: float) -> np.ndarray:
        """Return the spatially delayed preview source in mol/m^3/s.

        This uses the same curve, delay map, and delivery map as the sequence
        solver and is therefore suitable for UI previews of the injected source.
        """

        base_curve = _dose_rate_curve(self.config, delay_s=0.0)
        relative_delay = self.perfusion_arrival_time_s - self.config.injection_start_s
        result = np.zeros(self.shape, dtype=np.float64)
        active = np.isfinite(relative_delay) & (
            np.asarray(self.bolus_inflow.delivery_map) > 0
        )
        flat_delays = relative_delay[active]
        result[active] = (
            np.asarray(
                [base_curve.value_at(float(time_s) - value) for value in flat_delays]
            )
            * np.asarray(self.bolus_inflow.delivery_map)[active]
        )
        return result

    @property
    def injection_compound_label(self) -> str:
        return injection_compound_label(
            self.config.nucleus, self.config.injection_compound
        )

    def preview_time_bounds_s(self) -> Tuple[float, float]:
        """Return a useful time interval containing arrival and wash-out."""

        if getattr(self, "dce_kinetics", None) is not None:
            return (
                self.config.injection_start_s - 0.15 * self.config.injection_duration_s,
                float(self.dce_kinetics.times_s[-1]),
            )
        finite = self.perfusion_arrival_time_s[
            np.isfinite(self.perfusion_arrival_time_s)
        ]
        earliest = (
            self.config.injection_start_s if finite.size == 0 else float(np.min(finite))
        )
        latest = (
            self.config.injection_start_s + self.config.injection_duration_s
            if finite.size == 0
            else float(np.max(finite)) + self.config.injection_duration_s
        )
        end = latest + 4.0 / self.config.tissue_clearance_s_inv
        if self._renal_excretion_active:
            # Show the excreted bolus until the bladder has nearly plateaued.
            end = max(
                end,
                latest
                + 1.5 * self.config.renal_tubular_transit_s
                + self._pelvis_transit_s
                + self.config.ureter_transit_s
                + 4.0 / self._renal_loss_s_inv,
            )
        return (earliest - 0.15 * self.config.injection_duration_s, end)

    @property
    def _renal_excretion_active(self) -> bool:
        return self.config.renal_excretion_s_inv > 0.0 and bool(
            np.any(np.isin(self.anatomy_labels, (2, 3, 4, 5)))
        )

    @property
    def _pelvis_transit_s(self) -> float:
        """Mean renal pelvis residence; zero drains tubules into the ureter."""
        if not self.config.renal_pelvis_enabled:
            return 0.0
        return self.config.renal_pelvis_transit_s

    @property
    def _renal_loss_s_inv(self) -> float:
        return self.config.tissue_clearance_s_inv + self.config.renal_excretion_s_inv

    @property
    def _nephron_ph_active(self) -> bool:
        return self.config.nephron_ph_active and self.pyruvate_inflow is not None

    def nephron_regions(self) -> Dict[str, Dict[str, np.ndarray]]:
        """Return ``{side: {region: mask}}`` of cortex, outer and inner medulla."""

        cached = self.__dict__.get("_nephron_region_cache")
        if cached is None:
            cached = _renal_region_masks(
                self.anatomy_labels,
                _renal_medulla_radius(self.config, self.anatomy_labels),
            )
            self._nephron_region_cache = cached
        return cached

    def _nephron_region_weights(self, side: str):
        return _nephron_region_weights(
            {
                region: int(np.count_nonzero(mask))
                for region, mask in self.nephron_regions()[side].items()
            }
        )

    def _urine_pool(self, name: str) -> str:
        """Return the pool that carries the urine excreted from pool ``name``."""

        if not self._nephron_ph_active:
            return name
        carbon = next(
            carbon for carbon, pool in Z_OMPD_CARBON_POOLS.items() if pool == name
        )
        return Z_OMPD_TUBULAR_POOLS["distal"][carbon]

    def _local_loss_map_s_inv(self) -> np.ndarray:
        loss = np.full(self.shape, self.config.tissue_clearance_s_inv, dtype=float)
        loss[np.isin(self.anatomy_labels, (2, 3, 4, 5))] = self._renal_loss_s_inv
        return loss

    def _response_lookup(self, loss_s_inv: float):
        """Return the source convolved with ``exp(-loss t)`` on a fine grid."""

        cache = self.__dict__.setdefault("_perfusion_response_lookups", {})
        key = float(loss_s_inv)
        if key in cache:
            return cache[key]
        curve = self.bolus_inflow.rate_curve_s_inv
        start = float(curve.times_s[0])
        end = float(curve.times_s[-1]) + 6.0 / key
        step = min(
            self.config.perfusion_timestep_s,
            self.config.injection_duration_s / 128.0,
        )
        count = max(2, int(np.ceil((end - start) / step)) + 1)
        lookup_t = np.linspace(start, end, count)
        rate = np.interp(
            lookup_t,
            np.asarray(curve.times_s, dtype=float),
            np.asarray(curve.values, dtype=float),
            left=0.0,
            right=0.0,
        )
        response = np.zeros_like(lookup_t)
        for index in range(1, lookup_t.size):
            dt = lookup_t[index] - lookup_t[index - 1]
            decay = np.exp(-key * dt)
            response[index] = (
                response[index - 1] * decay
                + 0.5 * (rate[index - 1] * decay + rate[index]) * dt
            )
        cache[key] = (lookup_t, response)
        return cache[key]

    def _urinary_grid_s(self) -> np.ndarray:
        curve = self.bolus_inflow.rate_curve_s_inv
        start = float(curve.times_s[0])
        # Long enough for the well-mixed pelvis and ureters to drain into the
        # bladder.
        end = (
            self.preview_time_bounds_s()[1]
            + 2.0 / self._renal_loss_s_inv
            + 8.0 * (self._pelvis_transit_s + self.config.ureter_transit_s)
        )
        step = min(0.1, self.config.injection_duration_s / 16.0)
        count = min(20001, max(2, int(np.ceil((end - start) / step)) + 1))
        return np.linspace(start, end, count)

    def _renal_groups(self, side: str):
        """Group one kidney's voxels by identical source delay and kinetics."""

        delays = self.bolus_inflow.arrival_delay_map_s
        delivery = np.asarray(self.bolus_inflow.delivery_map)
        mask = (
            np.isin(self.anatomy_labels, RENAL_LABELS[side])
            & np.isfinite(delays)
            & (delivery > 0)
        )
        keys = np.column_stack(
            (
                np.round(delays[mask], 9),
                self.kpl_map_s_inv[mask] if len(self.pools) > 1 else 0 * delays[mask],
                self.kpa_map_s_inv[mask],
            )
        )
        if keys.shape[0] == 0:
            return keys, np.zeros(0)
        unique, inverse = np.unique(keys, axis=0, return_inverse=True)
        weights = np.bincount(inverse.ravel(), weights=delivery[mask])
        return unique, weights

    def _urinary_lookup(self):
        """Return excreted injected compound in tubules, pelvis, ureters, bladder.

        Kidney tissue loses tracer at ``renal_excretion_s_inv`` in addition to
        tissue clearance. The excreted amount spends a uniformly distributed
        tubular transit time (0.5–1.5 × the configured mean) in the medulla,
        then drains through a well-mixed renal pelvis and ureter (mean
        residences ``renal_pelvis_transit_s`` and ``ureter_transit_s``) and
        accumulates in the bladder. Amounts are in mol and conserve the
        excreted dose.
        """

        cached = self.__dict__.get("_urinary_lookup_cache")
        if cached is not None:
            return cached
        times = self._urinary_grid_s()
        lookup_t, response = self._response_lookup(self._renal_loss_s_inv)
        voxel_volume = self.voxel_volume_m3
        result = {"times_s": times, "bladder": np.zeros_like(times)}
        for side in RENAL_LABELS:
            groups, weights = self._renal_groups(side)
            flux = np.zeros_like(times)
            for delay, weight in zip(groups[:, 0], weights):
                flux += weight * np.interp(
                    times - delay, lookup_t, response, left=0.0, right=0.0
                )
            flux *= self.config.renal_excretion_s_inv * voxel_volume
            transport = _urinary_transport(
                times,
                flux,
                self.config.renal_tubular_transit_s,
                self.config.ureter_transit_s,
                pelvis_transit_s=self._pelvis_transit_s,
            )
            for stage in ("tubular", "pelvis", "ureter"):
                result[f"{side}_{stage}"] = transport[stage]
            result["bladder"] += transport["bladder"]
            if self._nephron_ph_active:
                segments = _nephron_segment_amounts(
                    times, flux, self.config.renal_tubular_transit_s
                )
                for region in RENAL_REGIONS:
                    result[f"{side}_{region}"] = np.zeros_like(times)
                for (region, _), weights in self._nephron_region_weights(side).items():
                    result[f"{side}_{region}"] += weights @ segments
        self._urinary_lookup_cache = result
        return result

    def _urinary_compartments(self):
        """Return ``(name, mask)`` pairs that display excreted amounts."""

        labels = self.anatomy_labels
        compartments = []
        for side, (cortex, medulla) in RENAL_LABELS.items():
            if self._nephron_ph_active:
                compartments.extend(
                    (f"{side}_{region}", mask)
                    for region, mask in self.nephron_regions()[side].items()
                )
            else:
                tubules = labels == medulla
                if not np.any(tubules):
                    tubules = labels == cortex
                compartments.append((f"{side}_tubular", tubules))
            compartments.append((f"{side}_pelvis", labels == PELVIS_LABELS[side]))
            compartments.append((f"{side}_ureter", labels == URETER_LABELS[side]))
        compartments.append(("bladder", labels == BLADDER_LABEL))
        return compartments

    def _add_urinary_concentration(self, result, amounts_at):
        for name, mask in self._urinary_compartments():
            count = int(np.count_nonzero(mask))
            if count:
                result[mask] += amounts_at(name) / (count * self.voxel_volume_m3)

    def injected_concentration_map(self, time_s: float) -> np.ndarray:
        """Return locally present injected compound in mol/m^3 (numerically mM).

        The result convolves the exact configured source curve with a local
        mono-exponential clearance and, in the kidneys, renal excretion into
        the tubules, ureters and bladder.  It is an authoring/visualization
        model, not an additional advection compartment in the Bloch solver.
        A DCE phantom returns the contrast agent concentration that sets the
        solver relaxation rates.
        """

        if getattr(self, "dce_kinetics", None) is not None:
            return self.dce_kinetics.concentration_map(time_s)
        delays = self.perfusion_arrival_time_s - self.config.injection_start_s
        delivery = np.asarray(self.bolus_inflow.delivery_map)
        active = np.isfinite(delays) & (delivery > 0)
        result = np.zeros(self.shape, dtype=np.float64)
        if not np.any(active):
            return result
        loss = self._local_loss_map_s_inv()
        for value in np.unique(loss[active]):
            selected = active & (loss == value)
            lookup_t, response = self._response_lookup(value)
            result[selected] = (
                np.interp(
                    float(time_s) - delays[selected],
                    lookup_t,
                    response,
                    left=0.0,
                    right=0.0,
                )
                * delivery[selected]
            )
        if self._renal_excretion_active:
            urinary = self._urinary_lookup()
            self._add_urinary_concentration(
                result,
                lambda name: float(
                    np.interp(
                        float(time_s),
                        urinary["times_s"],
                        urinary[name],
                        left=0.0,
                        right=float(urinary[name][-1]),
                    )
                ),
            )
        return result

    def organ_bolus_curves(self, times_s) -> Dict[str, np.ndarray]:
        """Return mean injected concentration curves for major organ regions."""

        times = np.asarray(times_s, dtype=float)
        regions = {
            "Brain": self.anatomy_labels == 11,
            "Heart": self.anatomy_labels == 8,
            "Liver": self.anatomy_labels == 6,
            "Kidneys": np.isin(
                self.anatomy_labels, (2, 3, 4, 5, *PELVIS_LABELS.values())
            ),
        }
        if np.any(self.anatomy_labels == BLADDER_LABEL):
            regions["Bladder"] = self.anatomy_labels == BLADDER_LABEL
        if getattr(self, "dce_kinetics", None) is not None:
            compartments = self.dce_kinetics.compartment_map
            concentration = self.dce_kinetics.concentrations_at(times)
            curves = {}
            for name, mask in regions.items():
                counts = np.bincount(
                    compartments[mask & (compartments >= 0)],
                    minlength=concentration.shape[1],
                )
                total = max(int(np.count_nonzero(mask)), 1)
                curves[name] = concentration @ counts / total
            return curves
        delays = self.perfusion_arrival_time_s - self.config.injection_start_s
        delivery = np.asarray(self.bolus_inflow.delivery_map)
        active = np.isfinite(delays) & (delivery > 0)
        loss = self._local_loss_map_s_inv()
        urinary = self._urinary_lookup() if self._renal_excretion_active else None
        compartments = () if urinary is None else self._urinary_compartments()
        curves = {}
        # Same model as ``injected_concentration_map`` averaged over each
        # region, but evaluated once per distinct (delay, loss) group instead
        # of once per voxel and time point.
        for name, mask in regions.items():
            values = np.zeros(times.shape, dtype=float)
            count = int(np.count_nonzero(mask))
            if count == 0:
                curves[name] = values
                continue
            selected = mask & active
            for loss_value in np.unique(loss[selected]):
                group = selected & (loss == loss_value)
                group_delays, inverse = np.unique(delays[group], return_inverse=True)
                weights = np.bincount(inverse.ravel(), weights=delivery[group])
                lookup_t, response = self._response_lookup(loss_value)
                values += weights @ np.interp(
                    times[None, :] - group_delays[:, None],
                    lookup_t,
                    response,
                    left=0.0,
                    right=0.0,
                )
            for compartment, compartment_mask in compartments:
                overlap = int(np.count_nonzero(compartment_mask & mask))
                if overlap:
                    amount = np.interp(
                        times,
                        urinary["times_s"],
                        urinary[compartment],
                        left=0.0,
                        right=float(urinary[compartment][-1]),
                    )
                    values += (
                        overlap
                        * amount
                        / (np.count_nonzero(compartment_mask) * self.voxel_volume_m3)
                    )
            curves[name] = values / count
        return curves

    def preview_pool_curves_at(self, index, times_s) -> Dict[str, np.ndarray]:
        """Return local perfusion/conversion preview curves for one voxel.

        This compact authoring preview applies the configured delayed source,
        tissue clearance, renal/cardiac/cerebral kPL, liver/cardiac kPA and renal
        excretion into the
        urinary tract. It intentionally does not include RF pulses or readout
        effects from a sequence simulation.
        """

        index = tuple(int(value) for value in index)
        if len(index) != 3 or any(
            value < 0 or value >= extent for value, extent in zip(index, self.shape)
        ):
            raise IndexError("mouse preview voxel is outside the phantom")
        times = np.asarray(times_s, dtype=float)
        if times.ndim != 1 or np.any(~np.isfinite(times)):
            raise ValueError("preview times must be a finite one-dimensional array")
        if times.size > 1 and np.any(np.diff(times) < 0):
            raise ValueError("preview times must be monotonically increasing")
        names = [pool.name for pool in self.pools]
        curves = {name: np.zeros(times.shape, dtype=np.float64) for name in names}
        if times.size == 0 or self.anatomy_labels[index] == 0:
            return curves
        if self.pyruvate_inflow is None:
            # Thermal tissue water does not change during the preview.
            for name in names:
                curves[name][:] = self.initial_spin_density_maps[name][index]
            return curves

        delay = float(self.pyruvate_inflow.arrival_delay_map_s[index])
        delivery = float(self.pyruvate_inflow.delivery_map[index])
        if np.isfinite(delay) and delivery > 0.0:
            local = self._pool_kinetics(
                times,
                np.asarray([delay]),
                np.asarray([delivery]),
                np.asarray([self.kpl_map_s_inv[index] if len(self.pools) > 1 else 0]),
                np.asarray([self.kpa_map_s_inv[index] if len(self.pools) > 2 else 0]),
                float(self._local_loss_map_s_inv()[index]),
            )
            for name in names:
                curves[name] += local[name][0]

        if self._renal_excretion_active:
            compartment = next(
                (
                    (name, mask)
                    for name, mask in self._urinary_compartments()
                    if mask[index]
                ),
                None,
            )
            if compartment is not None:
                name, mask = compartment
                volume = np.count_nonzero(mask) * self.voxel_volume_m3
                pools = self._urinary_pool_lookup()
                for pool in names:
                    curves[pool] += (
                        np.interp(
                            times,
                            pools["times_s"],
                            pools[name][pool],
                            left=0.0,
                            right=float(pools[name][pool][-1]),
                        )
                        / volume
                    )
        return curves

    def _pool_kinetics(
        self,
        times,
        delays,
        deliveries,
        kpl,
        kpa,
        loss_s_inv,
        relaxation_s_inv=None,
        source_scale=1.0,
    ):
        """Integrate delayed source, conversion and loss for voxel groups.

        Pool zero receives the source and converts into pool one (kPL) and
        pool two (kPA), matching the sequence solver. Co-labelled pools
        receive the same source without conversion. ``relaxation_s_inv``
        adds per-pool T1 decay, which together with a ``source_scale`` of
        ``polarization - equilibrium`` yields the hyperpolarized excess
        magnetization instead of the concentration.
        """

        relaxation = np.zeros(len(self.pools))
        if relaxation_s_inv is not None:
            relaxation[:] = relaxation_s_inv
        source_curve = self.pyruvate_inflow.rate_curve_s_inv
        source = (
            source_scale
            * deliveries[:, None]
            * source_curve.values_at(times[None, :] - delays[:, None]).reshape(
                delays.size, times.size
            )
        )
        names = [pool.name for pool in self.pools]
        curves = {name: np.zeros(source.shape, dtype=np.float64) for name in names}
        precursor = curves[names[0]]
        colabelled = [
            (curves[name], relaxation[names.index(name)])
            for name in self.pyruvate_inflow.colabelled_pools
        ]
        products = [
            (curves[names[index]], rate, relaxation[index])
            for index, rate in ((1, kpl), (2, kpa))
            if index < len(names)
            and names[index] not in self.pyruvate_inflow.colabelled_pools
            and names[index] not in _TUBULAR_POOL_NAMES
        ]
        for sample in range(1, times.size):
            dt = float(times[sample] - times[sample - 1])
            precursor_decay = np.exp(-(loss_s_inv + kpl + kpa + relaxation[0]) * dt)
            precursor[:, sample] = (
                precursor[:, sample - 1] * precursor_decay
                + 0.5
                * (source[:, sample - 1] * precursor_decay + source[:, sample])
                * dt
            )
            for pool, pool_relaxation in colabelled:
                decay = np.exp(-(loss_s_inv + pool_relaxation) * dt)
                pool[:, sample] = (
                    pool[:, sample - 1] * decay
                    + 0.5 * (source[:, sample - 1] * decay + source[:, sample]) * dt
                )
            for product, rate, product_relaxation in products:
                product_decay = np.exp(-(loss_s_inv + product_relaxation) * dt)
                product[:, sample] = (
                    product[:, sample - 1] * product_decay
                    + 0.5
                    * rate
                    * (precursor[:, sample - 1] * product_decay + precursor[:, sample])
                    * dt
                )
        return curves

    def _urinary_pool_lookup(self):
        """Return excreted amounts and inflow rates per pool and compartment.

        Amounts (mol) are keyed by compartment and pool. ``"rates"`` holds the
        pelvis, ureter and bladder inflow rates in mol/s (``"concentration"``)
        and the matching no-RF longitudinal magnetization rates
        (``"magnetization"``): kidney tissue is polarized by the injection and
        relaxes with T1, and its excess magnetization keeps relaxing during
        tubular, pelvic and ureteral transit, so urine reaches the bladder
        T1-attenuated.

        With the nephron pH model the excreted compound fills the proximal and
        distal tubular pools of its carbon in each kidney's cortex, outer and
        inner medulla (``"{side}_{region}"``) and stays in the distal pools as
        urine. The region rates also replace what the kidney's voxel loss
        removes from the tubular pools, so the solver follows the segment
        transport.
        """

        cached = self.__dict__.get("_urinary_pool_lookup_cache")
        if cached is not None:
            return cached
        times = self._urinary_grid_s()
        names = [pool.name for pool in self.pools]
        nephron = self._nephron_ph_active

        def pool_curves():
            return {name: np.zeros_like(times) for name in names}

        result = {"times_s": times, "rates": {}}
        for compartment, _ in self._urinary_compartments():
            result[compartment] = pool_curves()
            if compartment.endswith("_tubular"):
                continue
            result["rates"][compartment] = {
                "concentration": pool_curves(),
                "magnetization": pool_curves(),
            }
        equilibrium = self.equilibrium_polarization
        polarization = self.config.injection_polarization
        relaxation = np.asarray([1.0 / pool.t1 for pool in self.pools])
        scale = self.config.renal_excretion_s_inv * self.voxel_volume_m3
        transit = self.config.renal_tubular_transit_s
        loss = self._renal_loss_s_inv
        for side in RENAL_LABELS:
            groups, weights = self._renal_groups(side)
            if not weights.size:
                continue
            arguments = (
                times,
                groups[:, 0],
                weights,
                groups[:, 1],
                groups[:, 2],
                loss,
            )
            kinetics = self._pool_kinetics(*arguments)
            excess = self._pool_kinetics(
                *arguments,
                relaxation_s_inv=relaxation,
                source_scale=polarization - equilibrium,
            )
            region_weights = self._nephron_region_weights(side) if nephron else {}
            for index, name in enumerate(names):
                if name in _TUBULAR_POOL_NAMES:
                    continue
                flux = scale * np.sum(kinetics[name], axis=0)
                excess_flux = scale * np.sum(excess[name], axis=0)
                transport = _urinary_transport(
                    times,
                    flux,
                    transit,
                    self.config.ureter_transit_s,
                    pelvis_transit_s=self._pelvis_transit_s,
                )
                excess_transport = _urinary_transport(
                    times,
                    excess_flux,
                    transit,
                    self.config.ureter_transit_s,
                    relaxation_s_inv=float(relaxation[index]),
                    pelvis_transit_s=self._pelvis_transit_s,
                )
                urine = self._urine_pool(name)
                if not nephron:
                    result[f"{side}_tubular"][name] += transport["tubular"]
                for stage in ("pelvis", "ureter"):
                    result[f"{side}_{stage}"][urine] += transport[stage]
                result["bladder"][urine] += transport["bladder"]
                for compartment, key in (
                    (f"{side}_pelvis", "pelvis_inflow"),
                    (f"{side}_ureter", "ureter_inflow"),
                    ("bladder", "bladder_inflow"),
                ):
                    concentration = transport[key]
                    rates = result["rates"][compartment]
                    rates["concentration"][urine] += concentration
                    rates["magnetization"][urine] += np.maximum(
                        equilibrium * concentration + excess_transport[key], 0.0
                    )
                if not region_weights:
                    continue
                carbon = next(
                    carbon
                    for carbon, pool in Z_OMPD_CARBON_POOLS.items()
                    if pool == name
                )
                segments = _nephron_segment_amounts(times, flux, transit)
                excess_segments = _nephron_segment_amounts(
                    times, excess_flux, transit, float(relaxation[index])
                )
                for (region, group), segment_weights in region_weights.items():
                    pool = Z_OMPD_TUBULAR_POOLS[group][carbon]
                    compartment = f"{side}_{region}"
                    amount = segment_weights @ segments
                    excess_amount = segment_weights @ excess_segments
                    result[compartment][pool] += amount
                    # Sources that hold the region's amount and excess
                    # magnetization on the transport against the voxel loss
                    # and T1 relaxation of the solver.
                    concentration = np.maximum(
                        np.gradient(amount, times) + loss * amount, 0.0
                    )
                    excess_rate = (
                        np.gradient(excess_amount, times)
                        + (loss + relaxation[names.index(pool)]) * excess_amount
                    )
                    rates = result["rates"][compartment]
                    rates["concentration"][pool] += concentration
                    rates["magnetization"][pool] += np.maximum(
                        equilibrium * concentration + excess_rate, 0.0
                    )
        self._urinary_pool_lookup_cache = result
        return result

    def _build_voxel_washout(self) -> VoxelWashout:
        """Return the solver's clearance, excretion and urinary-source model.

        Every perfused voxel loses compound at its preview clearance rate
        (plus renal excretion in the kidneys), renal pelvis and ureter voxels
        drain at ``1 / renal_pelvis_transit_s`` and ``1 / ureter_transit_s``,
        and pelvis, ureters and bladder receive the excreted urine as
        compartment sources. Tubular transit is a delay that the solver does
        not image inside the medulla, unless the nephron pH model places the
        tubular fluid in cortex, outer and inner medulla. A stage with zero
        transit holds no urine and passes its inflow straight on.
        """

        labels = self.anatomy_labels
        loss = np.where(labels > 0, self._local_loss_map_s_inv(), 0.0)
        loss[np.isin(labels, URINARY_LUMEN_LABELS)] = 0.0
        if not self._renal_excretion_active:
            return VoxelWashout(loss_map_s_inv=loss)
        lookup = self._urinary_pool_lookup()
        names = [pool.name for pool in self.pools]
        compartments = []
        for side in RENAL_LABELS:
            if self._nephron_ph_active:
                # Kidney voxels keep their renal loss; the region sources
                # carry the tubular fluid.
                compartments.extend(
                    (f"{side}_{region}", mask, True)
                    for region, mask in self.nephron_regions()[side].items()
                )
            for stage, stage_labels, transit in (
                ("pelvis", PELVIS_LABELS, self._pelvis_transit_s),
                ("ureter", URETER_LABELS, self.config.ureter_transit_s),
            ):
                mask = labels == stage_labels[side]
                if transit > 0.0:
                    loss[mask] = 1.0 / transit
                compartments.append((f"{side}_{stage}", mask, transit > 0.0))
        compartments.append(("bladder", labels == BLADDER_LABEL, True))
        compartment_map = np.full(self.shape, -1, dtype=np.int32)
        concentration = []
        magnetization = []
        for index, (name, mask, holds_urine) in enumerate(compartments):
            volume = max(1, int(np.count_nonzero(mask))) * self.voxel_volume_m3
            compartment_map[mask] = index
            rates = lookup["rates"][name]
            scale = 1.0 / volume if holds_urine else 0.0
            concentration.append(
                [rates["concentration"][pool] * scale for pool in names]
            )
            magnetization.append(
                [rates["magnetization"][pool] * scale for pool in names]
            )
        return VoxelWashout(
            loss_map_s_inv=loss,
            compartment_map=compartment_map,
            times_s=lookup["times_s"],
            concentration_rates=np.asarray(concentration),
            magnetization_rates=np.asarray(magnetization),
            compartment_names=tuple(name for name, _, _ in compartments),
        )

    def displacement_map_m(self, time_s: float) -> np.ndarray:
        """Return the configured smooth breathing preview displacement field."""

        result = np.zeros(self.shape + (3,), dtype=np.float64)
        if not self.config.breathing_enabled:
            return result
        phase = (
            2.0 * np.pi * self.config.breathing_rate_hz * float(time_s)
            + self.config.breathing_phase_rad
        )
        z = _anatomy_axes(
            self.shape,
            self.config.fov_m,
            self.config.mouse_size_m,
            self.config.mouse_offset_m,
        )[2][None, None, :]
        envelope = np.exp(-(((z - 0.08) / 0.55) ** 2))
        envelope = np.broadcast_to(envelope, self.shape) * (self.anatomy_labels > 0)
        amplitude_m = self.config.breathing_amplitude_mm * 1e-3
        result[..., 2] = amplitude_m * np.sin(phase) * envelope
        return result

    def build_breathing_motion(self):
        """Return an active :class:`BreathingMotion` matching ``displacement_map_m``."""
        if (
            not self.config.breathing_enabled
            or self.config.breathing_amplitude_mm == 0.0
        ):
            return None
        from .motion import BreathingMotion

        atlas_center_z = float(np.mean(MOUSE_ATLAS_BOUNDS[2]))
        atlas_span_z = float(np.ptp(MOUSE_ATLAS_BOUNDS[2]))
        mouse_size_z = float(self.config.mouse_size_m[2])
        mouse_offset_z = float(self.config.mouse_offset_m[2])
        env_center_m = (
            mouse_offset_z + (0.08 - atlas_center_z) * mouse_size_z / atlas_span_z
        )
        env_sigma_m = 0.55 * mouse_size_z / atlas_span_z
        return BreathingMotion(
            rate_hz=float(self.config.breathing_rate_hz),
            amplitude_m=(0.0, 0.0, float(self.config.breathing_amplitude_mm) * 1e-3),
            phase_rad=float(self.config.breathing_phase_rad),
            envelope_axis=2,
            envelope_center_m=env_center_m,
            envelope_sigma_m=env_sigma_m,
        )

    def build_moving_config(self, *, return_particle_snapshots: bool = False):
        """Return a :class:`MovingSpinConfig` derived from ``self.config``."""
        from .motion import MovingSpinConfig

        return MovingSpinConfig(
            motion_timestep_s=float(self.config.lagrangian_motion_timestep_s),
            idle_motion_timestep_s=self.config.lagrangian_idle_motion_timestep_s,
            seed=int(self.config.lagrangian_seed),
            return_particle_snapshots=bool(return_particle_snapshots),
            num_particles=int(self.config.lagrangian_num_particles),
        )

    def build_vascular_motion(self):
        """Compile ``self.vascular_graph`` and organ masks into ``CompositeMotion``.

        Edge velocities are calibrated to match the phantom's physiological
        circulation transit fractions and ``config.circulation_delay_s``.
        """
        from .motion import CompositeMotion, VascularPerfusionMotion

        cfg = self.config
        graph = self.vascular_graph
        atlas_centers = np.mean(MOUSE_ATLAS_BOUNDS, axis=1)
        atlas_spans = np.ptp(MOUSE_ATLAS_BOUNDS, axis=1)
        mouse_size = np.asarray(cfg.mouse_size_m, dtype=np.float64)
        mouse_offset = np.asarray(cfg.mouse_offset_m, dtype=np.float64)

        def atlas_to_phys(pt):
            return (
                np.asarray(pt, dtype=np.float64) - atlas_centers
            ) / atlas_spans * mouse_size + mouse_offset

        edge_transit = {
            "tail_venous_return": (0.00, 0.32),
            "pulmonary_artery": (0.32, 0.46),
            "pulmonary_vein": (0.46, 0.58),
            "descending_aorta": (0.58, 0.78),
            "aortic_arch": (0.58, 0.68),
            "carotid_artery": (0.68, 0.92),
            "hepatic_artery": (0.72, 0.92),
            "left_renal_artery": (0.78, 0.96),
            "right_renal_artery": (0.78, 0.96),
            "cerebral_venous_return": (1.05, 1.28),
            "hepatic_vein": (1.05, 1.25),
            "left_renal_vein": (1.05, 1.22),
            "right_renal_vein": (1.05, 1.22),
            "vena_cava": (1.22, 1.38),
        }

        node_index = {node.name: idx for idx, node in enumerate(graph.nodes)}
        n_nodes = len(graph.nodes)
        n_edges = len(graph.edges)
        circ_s = max(float(cfg.circulation_delay_s), 0.05)

        seg_p0 = []
        seg_dir = []
        seg_len = []
        seg_cum = []
        edge_seg_offset = np.zeros(n_edges, dtype=np.int32)
        edge_seg_count = np.zeros(n_edges, dtype=np.int32)
        edge_dst_node = np.zeros(n_edges, dtype=np.int32)
        edge_kind = np.zeros(n_edges, dtype=np.int32)
        edge_total_len = np.zeros(n_edges, dtype=np.float64)
        edge_radius = np.zeros(n_edges, dtype=np.float64)
        edge_vel = np.zeros(n_edges, dtype=np.float64)
        profile_exp_val = (
            2.0 if cfg.lagrangian_velocity_profile == "poiseuille" else 0.0
        )
        edge_profile_exp = np.full(n_edges, profile_exp_val, dtype=np.float64)

        outgoing_by_node: list[list[tuple[int, float]]] = [[] for _ in range(n_nodes)]

        # Physiological flow weighting at systemic bifurcations
        organ_flow_weights = {
            "aortic_arch": max(1e-6, 0.16 * float(cfg.brain_perfusion_weight)),
            "descending_aorta": max(
                1e-6,
                0.25 * float(cfg.liver_perfusion_weight)
                + 0.5
                * float(
                    cfg.renal_cortex_perfusion_weight
                    + cfg.renal_medulla_perfusion_weight
                ),
            ),
            "hepatic_artery": max(1e-6, 0.25 * float(cfg.liver_perfusion_weight)),
            "left_renal_artery": max(
                1e-6,
                0.25
                * float(
                    cfg.renal_cortex_perfusion_weight
                    + cfg.renal_medulla_perfusion_weight
                ),
            ),
            "right_renal_artery": max(
                1e-6,
                0.25
                * float(
                    cfg.renal_cortex_perfusion_weight
                    + cfg.renal_medulla_perfusion_weight
                ),
            ),
        }

        for e_idx, edge in enumerate(graph.edges):
            pts = np.asarray(
                [atlas_to_phys(p) for p in edge.centerline], dtype=np.float64
            )
            edge_seg_offset[e_idx] = len(seg_len)
            cum = 0.0
            cnt = 0
            for p_start, p_end in zip(pts[:-1], pts[1:]):
                vec = p_end - p_start
                length = float(np.linalg.norm(vec))
                if length <= 1e-12:
                    continue
                seg_p0.append(p_start)
                seg_dir.append(vec / length)
                seg_len.append(length)
                seg_cum.append(cum)
                cum += length
                cnt += 1
            if cnt == 0:
                seg_p0.append(pts[0])
                seg_dir.append(np.array([0.0, 0.0, 1.0]))
                seg_len.append(1e-6)
                seg_cum.append(0.0)
                cum = 1e-6
                cnt = 1
            edge_seg_count[e_idx] = cnt
            edge_dst_node[e_idx] = node_index[edge.destination]
            edge_kind[e_idx] = 0 if edge.kind == "arterial" else 1
            edge_total_len[e_idx] = cum
            edge_radius[e_idx] = float(edge.radius_m)

            t0_frac, t1_frac = edge_transit.get(edge.name, (0.7, 0.9))
            transit_s = max(1e-3, (t1_frac - t0_frac) * circ_s)
            edge_vel[e_idx] = cum / transit_s

            src_idx = node_index[edge.source]
            w_flow = organ_flow_weights.get(edge.name, float(edge.relative_flow))
            outgoing_by_node[src_idx].append((e_idx, max(w_flow, 1e-9)))

        # Build CSR outgoing routing table per node
        node_out_offset = np.zeros(n_nodes, dtype=np.int32)
        node_out_count = np.zeros(n_nodes, dtype=np.int32)
        out_edges_list = []
        out_cdf_list = []
        for n_idx in range(n_nodes):
            items = outgoing_by_node[n_idx]
            node_out_offset[n_idx] = len(out_edges_list)
            node_out_count[n_idx] = len(items)
            if items:
                total_w = sum(w for _, w in items)
                acc = 0.0
                for e_idx, w in items:
                    acc += w / total_w
                    out_edges_list.append(e_idx)
                    out_cdf_list.append(min(1.0, acc))
                out_cdf_list[-1] = 1.0

        # Build organ capillary voxel tables for organ_bed & lung_bed nodes
        labels = np.asarray(self.anatomy_labels)
        positions_3d = self.positions.reshape((*self.shape, 3))
        organ_label_weights = {
            "left_kidney": {
                2: float(cfg.renal_cortex_perfusion_weight),
                3: float(cfg.renal_medulla_perfusion_weight),
            },
            "right_kidney": {
                4: float(cfg.renal_cortex_perfusion_weight),
                5: float(cfg.renal_medulla_perfusion_weight),
            },
            "liver": {6: float(cfg.liver_perfusion_weight)},
            "brain": {11: float(cfg.brain_perfusion_weight)},
            "lungs": {7: 1.0},
        }

        node_organ_id = np.full(n_nodes, -1, dtype=np.int32)
        node_pos_m = np.zeros((n_nodes, 3), dtype=np.float64)
        node_capillary_mtt = np.zeros(n_nodes, dtype=np.float64)
        node_extrav_rate = np.zeros(n_nodes, dtype=np.float64)
        node_washout_rate = np.zeros(n_nodes, dtype=np.float64)

        organ_names = []
        organ_voxel_offset = []
        organ_voxel_count = []
        organ_voxel_pos_chunks = []
        organ_voxel_cdf_chunks = []
        vox_cursor = 0

        for n_idx, node in enumerate(graph.nodes):
            node_pos_m[n_idx] = atlas_to_phys(node.position)
            if node.name in organ_label_weights:
                label_map = organ_label_weights[node.name]
                w_vol = np.zeros(self.shape, dtype=np.float64)
                for lbl, weight in label_map.items():
                    w_vol[labels == lbl] = max(weight, 0.0)
                flat_idx = np.flatnonzero(w_vol.ravel() > 0.0)
                if flat_idx.size > 0:
                    org_id = len(organ_names)
                    node_organ_id[n_idx] = org_id
                    organ_names.append(node.name)
                    organ_voxel_offset.append(vox_cursor)
                    organ_voxel_count.append(int(flat_idx.size))
                    vox_cursor += int(flat_idx.size)
                    w_sel = w_vol.ravel()[flat_idx]
                    cdf = np.cumsum(w_sel) / float(np.sum(w_sel))
                    cdf[-1] = 1.0
                    organ_voxel_pos_chunks.append(positions_3d.reshape(-1, 3)[flat_idx])
                    organ_voxel_cdf_chunks.append(cdf)

                    if node.kind == "lung_bed":
                        # Pulmonary transit: fast pass-through without tissue trapping
                        node_capillary_mtt[n_idx] = max(0.05, 0.12 * circ_s)
                        node_extrav_rate[n_idx] = 0.0
                        node_washout_rate[n_idx] = 0.0
                    else:
                        # Organ capillary bed: extravasation into tissue + tissue clearance
                        node_capillary_mtt[n_idx] = max(0.15, 0.35 * circ_s)
                        node_extrav_rate[n_idx] = 1.5
                        node_washout_rate[n_idx] = float(cfg.tissue_clearance_s_inv)

        inj_node_idx = next(
            (i for i, nd in enumerate(graph.nodes) if nd.kind == "injection"), 0
        )
        inj_edge_idx = (
            outgoing_by_node[inj_node_idx][0][0]
            if outgoing_by_node[inj_node_idx]
            else 0
        )

        rate_curve = (
            self.pyruvate_inflow.rate_curve_s_inv
            if self.pyruvate_inflow is not None
            else _dose_rate_curve(cfg, delay_s=0.0)
        )
        pol_curve = (
            self.pyruvate_inflow.polarization_curve
            if self.pyruvate_inflow is not None
            else None
        )

        is_tissue_water = uses_tissue_water(cfg.nucleus)
        prefill_blood_amount = None
        blood_pool_name = None
        if is_tissue_water and "Blood water" in self.initial_concentration_maps:
            blood_pool_name = "Blood water"
            bmap = (
                self.initial_spin_density_maps["Blood water"]
                if self.initial_spin_density_maps is not None
                and "Blood water" in self.initial_spin_density_maps
                else self.initial_concentration_maps["Blood water"]
            )
            prefill_blood_amount = float(np.sum(bmap) * self.voxel_volume_m3)

        vascular = VascularPerfusionMotion(
            seg_p0=np.asarray(seg_p0, dtype=np.float64),
            seg_dir=np.asarray(seg_dir, dtype=np.float64),
            seg_len_m=np.asarray(seg_len, dtype=np.float64),
            seg_cum_s_m=np.asarray(seg_cum, dtype=np.float64),
            edge_seg_offset=edge_seg_offset,
            edge_seg_count=edge_seg_count,
            edge_dst_node=edge_dst_node,
            edge_kind=edge_kind,
            edge_total_len_m=edge_total_len,
            edge_radius_m=edge_radius,
            edge_mean_vel_m_s=edge_vel,
            edge_profile_exp=edge_profile_exp,
            edge_names=tuple(e.name for e in graph.edges),
            node_out_offset=node_out_offset,
            node_out_count=node_out_count,
            node_organ_id=node_organ_id,
            node_pos_m=node_pos_m,
            node_capillary_mtt_s=node_capillary_mtt,
            node_extrav_rate_s_inv=node_extrav_rate,
            node_washout_rate_s_inv=node_washout_rate,
            node_names=tuple(nd.name for nd in graph.nodes),
            out_edges=np.asarray(out_edges_list, dtype=np.int32),
            out_cdf=np.asarray(out_cdf_list, dtype=np.float64),
            organ_voxel_offset=np.asarray(organ_voxel_offset, dtype=np.int32),
            organ_voxel_count=np.asarray(organ_voxel_count, dtype=np.int32),
            organ_voxel_pos_m=(
                np.concatenate(organ_voxel_pos_chunks, axis=0)
                if organ_voxel_pos_chunks
                else np.zeros((0, 3), dtype=np.float64)
            ),
            organ_voxel_cdf=(
                np.concatenate(organ_voxel_cdf_chunks, axis=0)
                if organ_voxel_cdf_chunks
                else np.zeros(0, dtype=np.float64)
            ),
            organ_names=tuple(organ_names),
            injection_node_idx=int(inj_node_idx),
            injection_edge_idx=int(inj_edge_idx),
            rate_curve_s_inv=rate_curve,
            polarization_curve=pol_curve,
            injection_amount_mol=float(cfg.injection_amount_umol) * 1e-6,
            velocity_profile=cfg.lagrangian_velocity_profile,
            recirculation=bool(cfg.lagrangian_recirculation),
            num_particles=int(cfg.lagrangian_num_particles),
            include_stationary_tissue=bool(is_tissue_water),
            prefill_vessels=bool(is_tissue_water),
            blood_pool_name=blood_pool_name,
            prefill_blood_amount=prefill_blood_amount,
            stationary_exclude_vessels=bool(is_tissue_water),
            timeline_offset_s=-float(self.kinetics_time_offset_s),
        )
        return CompositeMotion(
            vascular=vascular,
            breathing=self.build_breathing_motion(),
        )


def _has_tissue_water(phantom) -> bool:
    return any(pool.name in TISSUE_WATER_POOLS for pool in phantom.pools)


def is_mouse_perfusion_phantom(phantom) -> bool:
    return isinstance(phantom, MousePerfusionPhantom) or bool(
        getattr(phantom, "metadata", {}).get("phantom_family") == "mouse_perfusion"
    )
