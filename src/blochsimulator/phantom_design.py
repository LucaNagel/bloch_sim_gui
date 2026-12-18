"""Serializable shape-based spectral phantom designs."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Dict, List, Optional, Tuple
import warnings

import numpy as np

from .spectral_phantom import ChemicalSpecies, SpectralPhantom
from .dynamic_phantom import (
    ContrastRelaxation,
    DynamicSpectralPhantom,
    KineticRegionDefinition,
    PyruvateInflow,
    TimeCurve,
)
from .motion import (
    BOUNDARY_MODE_TO_CODE,
    BreathingMotion,
    CompositeMotion,
    DiffusionMotion,
    HybridTissueBloodSpec,
    VelocityFieldMotion,
)
from .units import NUCLEUS_GAMMA_HZ_PER_T, hz_to_ppm

S_PER_MM2 = 1e6  # D[m²/s] * 1e6 = D[mm²/s]

DIFFUSION_MODES = ("none", "isotropic", "anisotropic")
FLOW_MODES = ("none", "plug_global", "plug_local_axis", "poiseuille_local_axis")
DCE_MODES = ("none", "aif", "tofts", "custom_curve")

# Relaxivities in plasma (1 / (mM * s)) matching mouse_dce.CONTRAST_AGENTS.
DCE_CONTRAST_AGENTS: Dict[str, Tuple[str, Optional[float], Optional[float]]] = {
    "gd_dota": ("Gd-DOTA (gadoterate)", 3.0, 4.0),
    "gadobutrol": ("Gadobutrol (Gadovist)", 4.5, 5.5),
    "prohance": ("Gadoteridol (ProHance)", 3.1, 3.7),
    "custom": ("Custom relaxivity", None, None),
}


def _euler_rotation_matrix(rotation_deg: Tuple[float, float, float]) -> np.ndarray:
    """Return 3x3 rotation matrix R = Rz @ Ry @ Rx mapping local -> world."""
    angles = np.deg2rad(np.asarray(rotation_deg, dtype=float))
    if np.all(angles == 0.0):
        return np.eye(3, dtype=float)
    cx, cy, cz = np.cos(angles)
    sx, sy, sz = np.sin(angles)
    rx = np.asarray(((1.0, 0.0, 0.0), (0.0, cx, -sx), (0.0, sx, cx)), dtype=float)
    ry = np.asarray(((cy, 0.0, sy), (0.0, 1.0, 0.0), (-sy, 0.0, cy)), dtype=float)
    rz = np.asarray(((cz, -sz, 0.0), (sz, cz, 0.0), (0.0, 0.0, 1.0)), dtype=float)
    return rz @ ry @ rx


def _first_order_response_1d(
    times: np.ndarray, inputs: np.ndarray, rate: float
) -> np.ndarray:
    """Integrate ``y' = -rate * y + inputs`` exactly for piecewise-linear ``inputs``."""
    result = np.zeros_like(inputs, dtype=float)
    rate = float(rate)
    for index, step in enumerate(np.diff(times), start=1):
        if step <= 0.0:
            result[index] = result[index - 1]
            continue
        x = rate * step
        if rate > 0.0:
            decay = np.exp(-x)
            f0 = -np.expm1(-x) / rate
            f1 = (x + np.expm1(-x)) / (rate * rate)
        else:
            decay = 1.0
            f0 = step
            f1 = 0.5 * step * step
        slope = (inputs[index] - inputs[index - 1]) / step
        result[index] = result[index - 1] * decay + inputs[index - 1] * f0 + slope * f1
    return result


def _sector_mask_2d(
    l0: np.ndarray, l1: np.ndarray, sector_angle_deg: Tuple[float, float]
) -> np.ndarray:
    """Boolean mask selecting azimuths inside ``[start_deg, end_deg]``."""
    start = float(sector_angle_deg[0])
    end = float(sector_angle_deg[1])
    span = end - start
    if span >= 360.0 - 1e-9:
        return np.ones_like(l0, dtype=bool)
    angle = np.degrees(np.arctan2(l1, l0))
    rel = (angle - start) % 360.0
    # Include the origin so sector tips meet cleanly without missing a center voxel.
    at_origin = (l0 == 0.0) & (l1 == 0.0)
    return (rel <= span + 1e-9) | at_origin


def analytic_b0_pattern(
    mode: str,
    amplitude_ppm: float,
    center: Tuple[float, float, float],
    full_shape: Tuple[int, int, int],
    sampled_axes: Optional[List[np.ndarray]] = None,
) -> np.ndarray:
    """Sample an analytic B0 inhomogeneity pattern in ppm.

    ``full_shape`` is the matrix whose FOV sets the pattern scale and
    ``sampled_axes`` the normalized (0..1) voxel centres to sample; it
    defaults to the centres of ``full_shape``.  Linear patterns change by
    ``amplitude_ppm`` per half FOV and cross zero at ``center``; radial
    patterns run from ``-amplitude/2`` at the centre to ``+amplitude/2`` at
    the distance of the FOV corner.
    """
    full_shape = tuple(int(count) for count in full_shape)
    if sampled_axes is None:
        sampled_axes = [
            (np.arange(count, dtype=float) + 0.5) / count for count in full_shape
        ]
    sampled_shape = tuple(len(axis) for axis in sampled_axes)
    amplitude = float(amplitude_ppm)
    if mode == "none" or amplitude == 0.0:
        return np.zeros(sampled_shape, dtype=float)
    unshifted_axes = [
        2.0 * (np.arange(count, dtype=float) + 0.5) / count - 1.0
        for count in full_shape
    ]
    shift = 2.0 * np.asarray(center, dtype=float) - 1.0
    x, y, z = np.meshgrid(
        *(
            2.0 * np.asarray(axis, dtype=float) - 1.0 - offset
            for axis, offset in zip(sampled_axes, shift)
        ),
        indexing="ij",
    )
    if mode == "linear_x":
        normalized = x
    elif mode == "linear_y":
        normalized = y
    elif mode == "linear_z":
        normalized = z
    else:
        radial_axes = 2 if mode == "radial_xy" else 3
        radial_distance = np.sqrt(
            sum(axis * axis for axis in (x, y, z)[:radial_axes]) / radial_axes
        )
        edge_distance = float(
            np.sqrt(
                sum(np.max(axis * axis) for axis in unshifted_axes[:radial_axes])
                / radial_axes
            )
        )
        normalized = (
            radial_distance / edge_distance - 0.5
            if edge_distance > 0.0
            else np.zeros(sampled_shape, dtype=float)
        )
    return amplitude * normalized


@dataclass
class SpectralPeakDefinition:
    """One Lorentzian peak assigned to a spatial shape."""

    name: str = "Compound"
    amplitude: float = 1.0
    frequency_ppm: float = 0.0
    t2_star_s: float = 0.050
    frequency_hz: float = None
    t1_s: Optional[float] = None
    initial_polarization: Optional[float] = None

    def validate(self) -> None:
        if not self.name.strip():
            raise ValueError("peak name must not be empty")
        if not np.isfinite(self.amplitude) or self.amplitude < 0:
            raise ValueError("peak amplitude must be finite and non-negative")
        if not np.isfinite(self.frequency_ppm):
            raise ValueError("peak frequency must be finite")
        if self.frequency_hz is not None and not np.isfinite(self.frequency_hz):
            raise ValueError("legacy peak frequency must be finite")
        if not np.isfinite(self.t2_star_s) or self.t2_star_s <= 0:
            raise ValueError("peak T2* must be positive and finite")
        if self.t1_s is not None and (not np.isfinite(self.t1_s) or self.t1_s <= 0):
            raise ValueError("peak T1 must be positive and finite")
        if self.initial_polarization is not None and (
            not np.isfinite(self.initial_polarization) or self.initial_polarization < 0
        ):
            raise ValueError(
                "peak initial polarization must be finite and non-negative"
            )

    def effective_t1_s(self, fallback_t1_s: float) -> float:
        """Return this metabolite's T1 or the enclosing shape default."""
        return float(fallback_t1_s if self.t1_s is None else self.t1_s)

    def effective_initial_polarization(self, fallback: float) -> float:
        """Return this metabolite's polarization or the enclosing shape default."""
        return float(
            fallback if self.initial_polarization is None else self.initial_polarization
        )


@dataclass(frozen=True)
class CompoundPeakPreset:
    """Editable starting values for one resonance of a compound preset."""

    name: str
    amplitude: float
    absolute_ppm: float
    t1_s: float
    t2_s: float


@dataclass(frozen=True)
class CompoundPreset:
    """Nucleus-specific compound preset for the spectral phantom designer."""

    identifier: str
    label: str
    nucleus: str
    peaks: Tuple[CompoundPeakPreset, ...]
    window_center_ppm: float
    bandwidth_ppm: float

    def peak_definitions(self, reference_ppm: float) -> List[SpectralPeakDefinition]:
        """Create independent, subsequently editable peak definitions."""
        return [
            SpectralPeakDefinition(
                name=peak.name,
                amplitude=peak.amplitude,
                frequency_ppm=peak.absolute_ppm - float(reference_ppm),
                t1_s=peak.t1_s,
                t2_star_s=peak.t2_s,
            )
            for peak in self.peaks
        ]


METABOLITE_CS_PPM = {
    "pyruvate": 171.076,
    "lactate": 183.35,
    "alanine": 176.5,
    "pyruvatehydrate": 179.5,
    "fumarate": 175.4,
    "malate1": 181.7,
    "malate4": 180.5,
    "bicarbonate": 161.0,
    "urea": 163.5,
    "co2": 124.5,
    "aspartate1": 176.92,
    "aspartate4": 180.20,
}

_C13_METABOLITE_NAMES = {
    "pyruvate": "Pyruvate",
    "lactate": "Lactate",
    "alanine": "Alanine",
    "pyruvatehydrate": "Pyruvate hydrate",
    "fumarate": "Fumarate",
    "malate1": "Malate C1",
    "malate4": "Malate C4",
    "bicarbonate": "Bicarbonate",
    "urea": "Urea",
    "co2": "CO2",
    "aspartate1": "Aspartate C1",
    "aspartate4": "Aspartate C4",
}


def _c13_metabolite_presets() -> Tuple[CompoundPreset, ...]:
    """Build editable single-resonance presets from the shared ppm table."""
    return tuple(
        CompoundPreset(
            f"{identifier}_c13",
            f"{_C13_METABOLITE_NAMES[identifier]} (13C)",
            "C13",
            (
                CompoundPeakPreset(
                    _C13_METABOLITE_NAMES[identifier],
                    1.0,
                    chemical_shift_ppm,
                    25.0,
                    0.300,
                ),
            ),
            chemical_shift_ppm,
            10.0,
        )
        for identifier, chemical_shift_ppm in METABOLITE_CS_PPM.items()
    )


COMPOUND_PRESETS: Tuple[CompoundPreset, ...] = (
    (
        CompoundPreset(
            "water_h1",
            "Water (1H)",
            "H1",
            (CompoundPeakPreset("Water", 1.0, 4.70, 1.5, 0.080),),
            4.70,
            10.0,
        ),
        CompoundPreset(
            "ethanol_h1",
            "Ethanol (1H)",
            "H1",
            (
                CompoundPeakPreset("Ethanol CH3", 1.0, 1.18, 1.5, 0.300),
                CompoundPeakPreset("Ethanol CH2", 2.0 / 3.0, 3.65, 1.5, 0.300),
            ),
            2.4,
            6.0,
        ),
        CompoundPreset(
            "naa_h1",
            "N-acetylaspartate (1H)",
            "H1",
            (CompoundPeakPreset("NAA", 1.0, 2.01, 1.4, 0.250),),
            2.5,
            5.0,
        ),
        CompoundPreset(
            "creatine_h1",
            "Creatine (1H)",
            "H1",
            (CompoundPeakPreset("Creatine", 1.0, 3.03, 1.3, 0.150),),
            3.0,
            5.0,
        ),
        CompoundPreset(
            "choline_h1",
            "Choline (1H)",
            "H1",
            (CompoundPeakPreset("Choline", 1.0, 3.22, 1.1, 0.200),),
            3.0,
            5.0,
        ),
        CompoundPreset(
            "ethanol_c13",
            "Ethanol (13C)",
            "C13",
            (
                CompoundPeakPreset("Ethanol C1", 1.0, 58.3, 10.0, 0.300),
                CompoundPeakPreset("Ethanol C2", 1.0, 18.3, 10.0, 0.300),
            ),
            38.3,
            50.0,
        ),
    )
    + _c13_metabolite_presets()
    + (
        CompoundPreset(
            "pyruvate_lactate_c13",
            "[1-13C] Pyruvate + Lactate",
            "C13",
            (
                CompoundPeakPreset(
                    "Pyruvate", 1.0, METABOLITE_CS_PPM["pyruvate"], 25.0, 0.300
                ),
                CompoundPeakPreset(
                    "Lactate", 1.0, METABOLITE_CS_PPM["lactate"], 25.0, 0.300
                ),
            ),
            (METABOLITE_CS_PPM["pyruvate"] + METABOLITE_CS_PPM["lactate"]) / 2.0,
            18.0,
        ),
    )
)


def compound_preset(identifier: str) -> CompoundPreset:
    """Return one compound preset by its stable identifier."""
    for preset in COMPOUND_PRESETS:
        if preset.identifier == identifier:
            return preset
    raise KeyError(f"unknown compound preset {identifier!r}")


@dataclass
class ShapeDiffusionDefinition:
    """Brownian diffusion, DTI tensor, IVIM and barrier properties of one shape."""

    mode: str = "none"
    adc_mm2_s: float = 0.0
    eigenvalues_mm2_s: Tuple[float, float, float] = (1.7e-3, 0.3e-3, 0.3e-3)
    principal_axis: Tuple[float, float, float] = (0.0, 0.0, 1.0)
    axis_follows_shape_rotation: bool = True
    ivim_fraction: float = 0.0
    ivim_pseudo_adc_mm2_s: float = 15.0e-3
    restricted_compartment: bool = False

    def validate(self) -> None:
        if self.mode not in DIFFUSION_MODES:
            raise ValueError(
                f"diffusion mode must be one of {', '.join(DIFFUSION_MODES)}"
            )
        if not np.isfinite(self.adc_mm2_s) or self.adc_mm2_s < 0.0:
            raise ValueError("diffusion ADC must be finite and non-negative")
        if len(self.eigenvalues_mm2_s) != 3 or not np.all(
            np.isfinite(self.eigenvalues_mm2_s)
        ):
            raise ValueError("diffusion eigenvalues must contain three finite values")
        if np.any(np.asarray(self.eigenvalues_mm2_s, dtype=float) < 0.0):
            raise ValueError("diffusion eigenvalues must be non-negative")
        if len(self.principal_axis) != 3 or not np.all(
            np.isfinite(self.principal_axis)
        ):
            raise ValueError(
                "diffusion principal_axis must contain three finite values"
            )
        if float(np.linalg.norm(self.principal_axis)) <= 0.0:
            raise ValueError("diffusion principal_axis must be non-zero")
        if not np.isfinite(self.ivim_fraction) or not (
            0.0 <= self.ivim_fraction <= 1.0
        ):
            raise ValueError("ivim_fraction must be finite and within [0, 1]")
        if (
            not np.isfinite(self.ivim_pseudo_adc_mm2_s)
            or self.ivim_pseudo_adc_mm2_s < 0.0
        ):
            raise ValueError("ivim_pseudo_adc_mm2_s must be finite and non-negative")

    @property
    def is_active(self) -> bool:
        if self.mode == "isotropic" and self.adc_mm2_s > 0.0:
            return True
        if self.mode == "anisotropic" and any(v > 0.0 for v in self.eigenvalues_mm2_s):
            return True
        if self.ivim_fraction > 0.0 and self.ivim_pseudo_adc_mm2_s > 0.0:
            return True
        return bool(self.restricted_compartment)

    def mean_diffusivity_mm2_s(self) -> float:
        if self.mode == "isotropic":
            return float(self.adc_mm2_s)
        if self.mode == "anisotropic":
            return float(np.mean(self.eigenvalues_mm2_s))
        return 0.0

    def fractional_anisotropy(self) -> float:
        if self.mode != "anisotropic":
            return 0.0
        eig = np.asarray(self.eigenvalues_mm2_s, dtype=float)
        norm = float(np.linalg.norm(eig))
        if norm <= 0.0:
            return 0.0
        md = float(np.mean(eig))
        return float(np.sqrt(1.5) * np.linalg.norm(eig - md) / norm)

    def effective_principal_axis(
        self, shape_rotation_deg: Tuple[float, float, float] = (0.0, 0.0, 0.0)
    ) -> np.ndarray:
        axis = np.asarray(self.principal_axis, dtype=float)
        axis = axis / float(np.linalg.norm(axis))
        if self.axis_follows_shape_rotation:
            axis = _euler_rotation_matrix(shape_rotation_deg) @ axis
            axis = axis / float(np.linalg.norm(axis))
        return axis

    def tensor_m2_s(
        self, shape_rotation_deg: Tuple[float, float, float] = (0.0, 0.0, 0.0)
    ) -> np.ndarray:
        """Return symmetric 3x3 diffusion tensor in m²/s in scanner coordinates."""
        if self.mode == "none":
            return np.zeros((3, 3), dtype=float)
        if self.mode == "isotropic":
            return np.eye(3, dtype=float) * (float(self.adc_mm2_s) / S_PER_MM2)
        e1 = self.effective_principal_axis(shape_rotation_deg)
        helper = (
            np.array([0.0, 0.0, 1.0])
            if abs(float(e1[2])) < 0.9
            else np.array([1.0, 0.0, 0.0])
        )
        e2 = np.cross(e1, helper)
        e2 /= float(np.linalg.norm(e2))
        e3 = np.cross(e1, e2)
        basis = np.column_stack((e1, e2, e3))
        eig = np.asarray(self.eigenvalues_mm2_s, dtype=float) / S_PER_MM2
        tensor = basis @ np.diag(eig) @ basis.T
        return 0.5 * (tensor + tensor.T)

    @classmethod
    def from_dict(cls, data: Optional[Dict]) -> Optional["ShapeDiffusionDefinition"]:
        if data is None:
            return None
        return cls(
            mode=str(data.get("mode", "none")),
            adc_mm2_s=float(data.get("adc_mm2_s", 0.0)),
            eigenvalues_mm2_s=tuple(
                float(v)
                for v in data.get("eigenvalues_mm2_s", (1.7e-3, 0.3e-3, 0.3e-3))
            ),
            principal_axis=tuple(
                float(v) for v in data.get("principal_axis", (0.0, 0.0, 1.0))
            ),
            axis_follows_shape_rotation=bool(
                data.get("axis_follows_shape_rotation", True)
            ),
            ivim_fraction=float(data.get("ivim_fraction", 0.0)),
            ivim_pseudo_adc_mm2_s=float(data.get("ivim_pseudo_adc_mm2_s", 15.0e-3)),
            restricted_compartment=bool(data.get("restricted_compartment", False)),
        )


@dataclass
class ShapeFlowDefinition:
    """Flow and hybrid tissue/fluid perfusion properties of one shape."""

    mode: str = "none"
    velocity_m_s: Tuple[float, float, float] = (0.0, 0.0, 0.0)
    axial_speed_m_s: float = 0.0
    fluid_fraction: float = 1.0
    fluid_t1_s: Optional[float] = None
    fluid_t2_s: Optional[float] = None

    def validate(self) -> None:
        if self.mode not in FLOW_MODES:
            raise ValueError(f"flow mode must be one of {', '.join(FLOW_MODES)}")
        if len(self.velocity_m_s) != 3 or not np.all(np.isfinite(self.velocity_m_s)):
            raise ValueError("flow velocity_m_s must contain three finite values")
        if not np.isfinite(self.axial_speed_m_s):
            raise ValueError("flow axial_speed_m_s must be finite")
        if not np.isfinite(self.fluid_fraction) or not (
            0.0 <= self.fluid_fraction <= 1.0
        ):
            raise ValueError("flow fluid_fraction must be finite and within [0, 1]")
        if self.fluid_t1_s is not None and (
            not np.isfinite(self.fluid_t1_s) or self.fluid_t1_s <= 0.0
        ):
            raise ValueError("flow fluid_t1_s must be positive and finite")
        if self.fluid_t2_s is not None and (
            not np.isfinite(self.fluid_t2_s) or self.fluid_t2_s <= 0.0
        ):
            raise ValueError("flow fluid_t2_s must be positive and finite")

    @property
    def is_active(self) -> bool:
        if self.mode == "none":
            return False
        if self.mode == "plug_global":
            return any(abs(v) > 0.0 for v in self.velocity_m_s) or (
                0.0 < self.fluid_fraction < 1.0
            )
        return abs(self.axial_speed_m_s) > 0.0 or (0.0 < self.fluid_fraction < 1.0)

    def effective_speed_m_s(self) -> float:
        if self.mode == "none":
            return 0.0
        if self.mode == "plug_global":
            return float(np.linalg.norm(self.velocity_m_s))
        return abs(float(self.axial_speed_m_s))

    @classmethod
    def from_dict(cls, data: Optional[Dict]) -> Optional["ShapeFlowDefinition"]:
        if data is None:
            return None
        return cls(
            mode=str(data.get("mode", "none")),
            velocity_m_s=tuple(
                float(v) for v in data.get("velocity_m_s", (0.0, 0.0, 0.0))
            ),
            axial_speed_m_s=float(data.get("axial_speed_m_s", 0.0)),
            fluid_fraction=float(data.get("fluid_fraction", 1.0)),
            fluid_t1_s=(
                None if data.get("fluid_t1_s") is None else float(data["fluid_t1_s"])
            ),
            fluid_t2_s=(
                None if data.get("fluid_t2_s") is None else float(data["fluid_t2_s"])
            ),
        )


@dataclass
class ShapeDceDefinition:
    """1H-DCE contrast-agent perfusion compartment parameters of one shape."""

    mode: str = "none"
    ktrans_min_inv: float = 0.0
    ve: float = 0.2
    vp: float = 0.02
    arrival_delay_s: float = 0.0
    custom_delta_r1_curve: Optional[TimeCurve] = None
    custom_delta_r2_curve: Optional[TimeCurve] = None

    def validate(self) -> None:
        if self.mode not in DCE_MODES:
            raise ValueError(f"DCE mode must be one of {', '.join(DCE_MODES)}")
        if not np.isfinite(self.ktrans_min_inv) or self.ktrans_min_inv < 0.0:
            raise ValueError("DCE Ktrans must be finite and non-negative")
        if not np.isfinite(self.ve) or not (0.0 <= self.ve <= 1.0):
            raise ValueError("DCE ve must be finite and within [0, 1]")
        if not np.isfinite(self.vp) or not (0.0 <= self.vp <= 1.0):
            raise ValueError("DCE vp must be finite and within [0, 1]")
        if self.mode == "tofts":
            if self.ve + self.vp > 1.0 + 1e-9:
                raise ValueError("DCE ve + vp must not exceed 1")
            if self.ktrans_min_inv > 0.0 and self.ve <= 0.0:
                raise ValueError("DCE Tofts requires ve > 0 when Ktrans > 0")
        if not np.isfinite(self.arrival_delay_s) or self.arrival_delay_s < 0.0:
            raise ValueError("DCE arrival_delay_s must be finite and non-negative")
        if self.custom_delta_r1_curve is not None and np.any(
            np.asarray(self.custom_delta_r1_curve.values) < 0.0
        ):
            raise ValueError("custom DCE delta_r1 values must be non-negative")
        if self.custom_delta_r2_curve is not None and np.any(
            np.asarray(self.custom_delta_r2_curve.values) < 0.0
        ):
            raise ValueError("custom DCE delta_r2 values must be non-negative")

    @property
    def is_active(self) -> bool:
        return self.mode != "none"

    @classmethod
    def from_dict(cls, data: Optional[Dict]) -> Optional["ShapeDceDefinition"]:
        if data is None:
            return None
        return cls(
            mode=str(data.get("mode", "none")),
            ktrans_min_inv=float(data.get("ktrans_min_inv", 0.0)),
            ve=float(data.get("ve", 0.2)),
            vp=float(data.get("vp", 0.02)),
            arrival_delay_s=float(data.get("arrival_delay_s", 0.0)),
            custom_delta_r1_curve=(
                None
                if data.get("custom_delta_r1_curve") is None
                else TimeCurve.from_dict(data["custom_delta_r1_curve"])
            ),
            custom_delta_r2_curve=(
                None
                if data.get("custom_delta_r2_curve") is None
                else TimeCurve.from_dict(data["custom_delta_r2_curve"])
            ),
        )


@dataclass
class ShapeDefinition:
    """Rotatable primitive in normalized phantom coordinates ``[0, 1]``.

    ``rotation_deg`` contains Euler rotations about X, Y, and Z.  The rotations
    are applied in that order in physical space.  A cylinder's unrotated local
    axis is Z; ``size`` specifies its X/Y diameters and Z length.
    """

    name: str
    kind: str = "cylinder"
    center: Tuple[float, float, float] = (0.5, 0.5, 0.5)
    size: Tuple[float, float, float] = (0.5, 0.5, 0.5)
    t1_s: float = 1.0
    initial_mz: float = 1.0
    b0_ppm: float = 0.0
    peaks: List[SpectralPeakDefinition] = field(
        default_factory=lambda: [SpectralPeakDefinition()]
    )
    b0_hz: float = None
    rotation_deg: Tuple[float, float, float] = (0.0, 0.0, 0.0)
    kpl_s_inv: Optional[float] = None
    replace_underlying: bool = False
    sector_angle_deg: Optional[Tuple[float, float]] = None
    diffusion: Optional[ShapeDiffusionDefinition] = None
    flow: Optional[ShapeFlowDefinition] = None
    dce: Optional[ShapeDceDefinition] = None

    def validate(self) -> None:
        if self.kind not in {"ellipsoid", "box", "cylinder"}:
            raise ValueError("shape kind must be 'ellipsoid', 'box', or 'cylinder'")
        if not self.name.strip():
            raise ValueError("shape name must not be empty")
        if len(self.center) != 3 or not np.all(np.isfinite(self.center)):
            raise ValueError("shape center must contain three finite values")
        if len(self.size) != 3 or not np.all(np.isfinite(self.size)):
            raise ValueError("shape size must contain three finite values")
        if np.any(np.asarray(self.size) <= 0):
            raise ValueError("shape size must be positive")
        if len(self.rotation_deg) != 3 or not np.all(np.isfinite(self.rotation_deg)):
            raise ValueError("shape rotation must contain three finite angles")
        if not np.isfinite(self.t1_s) or self.t1_s <= 0:
            raise ValueError("shape T1 must be positive and finite")
        if not np.isfinite(self.initial_mz) or self.initial_mz < 0:
            raise ValueError("shape initial Mz must be finite and non-negative")
        if not np.isfinite(self.b0_ppm):
            raise ValueError("shape B0 offset must be finite")
        if self.b0_hz is not None and not np.isfinite(self.b0_hz):
            raise ValueError("legacy shape B0 offset must be finite")
        if self.kpl_s_inv is not None and (
            not np.isfinite(self.kpl_s_inv) or self.kpl_s_inv < 0
        ):
            raise ValueError("shape kPL must be finite and non-negative")
        if self.sector_angle_deg is not None:
            if self.kind != "cylinder":
                raise ValueError("sector_angle_deg is only supported for cylinders")
            if len(self.sector_angle_deg) != 2 or not np.all(
                np.isfinite(self.sector_angle_deg)
            ):
                raise ValueError("sector_angle_deg must contain two finite angles")
            start_deg, end_deg = (
                float(self.sector_angle_deg[0]),
                float(self.sector_angle_deg[1]),
            )
            if end_deg <= start_deg or (end_deg - start_deg) > 360.0 + 1e-9:
                raise ValueError("sector_angle_deg must satisfy 0 < end - start <= 360")
        if self.diffusion is not None:
            self.diffusion.validate()
        if self.flow is not None:
            self.flow.validate()
        if self.dce is not None:
            self.dce.validate()
        if not self.peaks:
            raise ValueError("each shape requires at least one spectral peak")
        for peak in self.peaks:
            peak.validate()

    def effective_kpl_s_inv(self, fallback: float) -> float:
        """Return this shape's kPL or a legacy design-wide fallback."""
        return float(fallback if self.kpl_s_inv is None else self.kpl_s_inv)


@dataclass
class PhantomDesign:
    """Editable geometry which can be rasterized to a :class:`SpectralPhantom`."""

    name: str = "Designed spectral phantom"
    shape: Tuple[int, int, int] = (128, 128, 128)
    fov_m: Tuple[float, float, float] = (0.22, 0.22, 0.22)
    field_strength_t: float = 3.0
    nucleus: Optional[str] = None
    spectral_reference_ppm: float = 0.0
    spectral_window_center_ppm: Optional[float] = None
    spectral_bandwidth_ppm: float = 20.0
    spectral_points: int = 1024
    supersampling_enabled: bool = True
    supersampling_factor: int = 4
    shapes: List[ShapeDefinition] = field(default_factory=list)
    b0_inhomogeneity_mode: str = "none"
    b0_inhomogeneity_ppm: float = 0.0
    b0_inhomogeneity_center: Tuple[float, float, float] = (0.5, 0.5, 0.5)
    dynamic_enabled: bool = False
    pyruvate_peak_name: str = "Pyruvate"
    lactate_peak_name: str = "Lactate"
    default_kpl_s_inv: float = 0.0
    kinetic_regions: List[KineticRegionDefinition] = field(default_factory=list)
    pyruvate_inflow_curve: Optional[TimeCurve] = None
    pyruvate_inflow_polarization_curve: Optional[TimeCurve] = None
    conversion_start_s: float = 0.0
    kinetics_time_offset_s: float = 0.0
    temperature_k: float = 310.15
    # Observed isotope fraction; peak amplitudes are molecule concentrations.
    isotope_enrichment: float = 1.0
    # Optional simulated region. ``fov_m`` and ``shape`` describe the whole
    # phantom; when ``simulation_fov_m`` is set only that box, centred on the
    # scanner isocentre, is rasterized at the phantom's voxel size, and the
    # phantom centre sits at ``simulation_offset_m`` inside it.
    simulation_fov_m: Optional[Tuple[float, float, float]] = None
    simulation_offset_m: Tuple[float, float, float] = (0.0, 0.0, 0.0)
    # Optional absolute ppm range (low, high); peaks outside it are left out.
    simulation_ppm_range: Optional[Tuple[float, float]] = None
    # Global diffusion barrier, flow/perfusion, breathing and 1H-DCE settings.
    barrier_transmission_prob: float = 0.0
    barrier_permeability_m_s: Optional[float] = None
    flow_boundary_mode: str = "periodic"
    flow_pulsatility_curve: Optional[TimeCurve] = None
    flow_fluid_t1_s: float = 1.65
    flow_fluid_t2_s: float = 0.15
    flow_fluid_df_hz: float = 0.0
    breathing_enabled: bool = False
    breathing_rate_hz: float = 0.25
    breathing_amplitude_m: Tuple[float, float, float] = (0.0, 0.0, 0.0)
    breathing_phase_rad: float = 0.0
    dce_enabled: bool = False
    dce_agent: str = "gd_dota"
    dce_r1_mm_s_inv: float = 3.0
    dce_r2_mm_s_inv: float = 4.0
    dce_aif_curve: Optional[TimeCurve] = None
    dce_bolus_arrival_s: float = 10.0
    dce_bolus_duration_s: float = 15.0
    dce_peak_conc_mm: float = 4.0
    dce_duration_s: float = 180.0
    dce_step_s: float = 0.5

    def validate(self) -> None:
        if len(self.shape) != 3 or any(
            int(value) != value or value <= 0 for value in self.shape
        ):
            raise ValueError("design matrix must contain three positive integers")
        if len(self.fov_m) != 3 or not np.all(np.isfinite(self.fov_m)):
            raise ValueError("design FOV must contain three finite values")
        if np.any(np.asarray(self.fov_m) <= 0):
            raise ValueError("design FOV must be positive")
        if not np.isfinite(self.field_strength_t) or self.field_strength_t <= 0:
            raise ValueError("design field strength must be positive and finite")
        if not np.isfinite(self.temperature_k) or self.temperature_k <= 0:
            raise ValueError("design temperature must be positive and finite")
        if not 0 < self.isotope_enrichment <= 1:
            raise ValueError("isotope enrichment must be in (0, 1]")
        if self.simulation_fov_m is not None and (
            len(self.simulation_fov_m) != 3
            or not np.all(np.isfinite(self.simulation_fov_m))
            or np.any(np.asarray(self.simulation_fov_m) <= 0)
        ):
            raise ValueError("simulated FOV must contain three positive values")
        if len(self.simulation_offset_m) != 3 or not np.all(
            np.isfinite(self.simulation_offset_m)
        ):
            raise ValueError("phantom position must contain three finite values")
        if self.simulation_ppm_range is not None:
            if len(self.simulation_ppm_range) != 2 or not np.all(
                np.isfinite(self.simulation_ppm_range)
            ):
                raise ValueError("simulated ppm range must contain two finite values")
            if self.simulation_ppm_range[0] >= self.simulation_ppm_range[1]:
                raise ValueError("simulated ppm range must run from low to high")
        if self.nucleus is not None and self.nucleus not in NUCLEUS_GAMMA_HZ_PER_T:
            raise ValueError(f"unsupported nucleus {self.nucleus!r}")
        if not np.isfinite(self.spectral_reference_ppm):
            raise ValueError("spectral reference must be finite")
        if self.spectral_window_center_ppm is not None and not np.isfinite(
            self.spectral_window_center_ppm
        ):
            raise ValueError("spectral window center must be finite")
        if (
            not np.isfinite(self.spectral_bandwidth_ppm)
            or self.spectral_bandwidth_ppm <= 0
        ):
            raise ValueError("spectral bandwidth must be positive and finite")
        if (
            int(self.spectral_points) != self.spectral_points
            or self.spectral_points < 2
        ):
            raise ValueError("spectral points must be an integer >= 2")
        if (
            int(self.supersampling_factor) != self.supersampling_factor
            or self.supersampling_factor < 2
        ):
            raise ValueError("supersampling factor must be an integer >= 2")
        if self.b0_inhomogeneity_mode not in {
            "none",
            "linear_x",
            "linear_y",
            "linear_z",
            "radial_xy",
            "radial_xyz",
        }:
            raise ValueError("unsupported B0 inhomogeneity mode")

        if not np.isfinite(self.b0_inhomogeneity_ppm):
            raise ValueError("B0 inhomogeneity amplitude must be finite")
        if len(self.b0_inhomogeneity_center) != 3 or not np.all(
            np.isfinite(self.b0_inhomogeneity_center)
        ):
            raise ValueError("B0 inhomogeneity centre must contain three finite values")
        if not np.isfinite(self.default_kpl_s_inv) or self.default_kpl_s_inv < 0:
            raise ValueError("default kPL must be finite and non-negative")
        if not np.isfinite(self.conversion_start_s):
            raise ValueError("conversion start time must be finite")
        if not np.isfinite(self.kinetics_time_offset_s):
            raise ValueError("kinetics time offset must be finite")
        if self.pyruvate_inflow_curve is not None and np.any(
            np.asarray(self.pyruvate_inflow_curve.values) < 0
        ):
            raise ValueError("pyruvate inflow rates must be non-negative")
        if self.pyruvate_inflow_polarization_curve is not None and np.any(
            np.asarray(self.pyruvate_inflow_polarization_curve.values) < 0
        ):
            raise ValueError("pyruvate inflow polarization must be non-negative")
        if (
            self.pyruvate_inflow_polarization_curve is not None
            and self.pyruvate_inflow_curve is None
        ):
            raise ValueError("pyruvate inflow polarization requires an inflow rate")
        if not self.pyruvate_peak_name.strip() or not self.lactate_peak_name.strip():
            raise ValueError("dynamic pool peak names must not be empty")
        if self.pyruvate_peak_name == self.lactate_peak_name:
            raise ValueError("pyruvate and lactate peak names must differ")
        region_names = [region.name for region in self.kinetic_regions]
        if len(region_names) != len(set(region_names)):
            raise ValueError("kinetic region names must be unique")
        for region in self.kinetic_regions:
            region.validate()
        if not self.shapes:
            raise ValueError("design requires at least one shape")
        names = [shape.name for shape in self.shapes]
        if len(set(names)) != len(names):
            raise ValueError("shape names must be unique")
        for item in self.shapes:
            item.validate()
        if not np.isfinite(self.barrier_transmission_prob) or not (
            0.0 <= self.barrier_transmission_prob <= 1.0
        ):
            raise ValueError(
                "barrier_transmission_prob must be finite and within [0, 1]"
            )
        if self.barrier_permeability_m_s is not None:
            if (
                not np.isfinite(self.barrier_permeability_m_s)
                or self.barrier_permeability_m_s < 0.0
            ):
                raise ValueError(
                    "barrier_permeability_m_s must be finite and non-negative"
                )
            if (
                self.barrier_transmission_prob > 0.0
                and self.barrier_permeability_m_s > 0.0
            ):
                raise ValueError(
                    "specify either barrier_transmission_prob or "
                    "barrier_permeability_m_s, not both"
                )
        if self.flow_boundary_mode not in BOUNDARY_MODE_TO_CODE:
            raise ValueError(
                "flow_boundary_mode must be one of " + ", ".join(BOUNDARY_MODE_TO_CODE)
            )
        if not np.isfinite(self.flow_fluid_t1_s) or self.flow_fluid_t1_s <= 0.0:
            raise ValueError("flow_fluid_t1_s must be positive and finite")
        if not np.isfinite(self.flow_fluid_t2_s) or self.flow_fluid_t2_s <= 0.0:
            raise ValueError("flow_fluid_t2_s must be positive and finite")
        if not np.isfinite(self.flow_fluid_df_hz):
            raise ValueError("flow_fluid_df_hz must be finite")
        if not np.isfinite(self.breathing_rate_hz) or self.breathing_rate_hz < 0.0:
            raise ValueError("breathing_rate_hz must be finite and non-negative")
        if len(self.breathing_amplitude_m) != 3 or not np.all(
            np.isfinite(self.breathing_amplitude_m)
        ):
            raise ValueError("breathing_amplitude_m must contain three finite values")
        if not np.isfinite(self.breathing_phase_rad):
            raise ValueError("breathing_phase_rad must be finite")
        if self.dce_agent not in DCE_CONTRAST_AGENTS:
            raise ValueError(
                "dce_agent must be one of " + ", ".join(DCE_CONTRAST_AGENTS)
            )
        if not np.isfinite(self.dce_r1_mm_s_inv) or self.dce_r1_mm_s_inv < 0.0:
            raise ValueError("dce_r1_mm_s_inv must be finite and non-negative")
        if not np.isfinite(self.dce_r2_mm_s_inv) or self.dce_r2_mm_s_inv < 0.0:
            raise ValueError("dce_r2_mm_s_inv must be finite and non-negative")
        if self.dce_aif_curve is not None and np.any(
            np.asarray(self.dce_aif_curve.values) < 0.0
        ):
            raise ValueError("dce_aif_curve values must be non-negative")
        if not np.isfinite(self.dce_bolus_arrival_s) or self.dce_bolus_arrival_s < 0.0:
            raise ValueError("dce_bolus_arrival_s must be finite and non-negative")
        if (
            not np.isfinite(self.dce_bolus_duration_s)
            or self.dce_bolus_duration_s <= 0.0
        ):
            raise ValueError("dce_bolus_duration_s must be positive and finite")
        if not np.isfinite(self.dce_peak_conc_mm) or self.dce_peak_conc_mm < 0.0:
            raise ValueError("dce_peak_conc_mm must be finite and non-negative")
        if not np.isfinite(self.dce_duration_s) or self.dce_duration_s <= 0.0:
            raise ValueError("dce_duration_s must be positive and finite")
        if not np.isfinite(self.dce_step_s) or self.dce_step_s <= 0.0:
            raise ValueError("dce_step_s must be positive and finite")
        if self.dce_enabled and self.dynamic_enabled:
            raise ValueError(
                "dce_enabled (1H contrast perfusion) cannot be combined with "
                "dynamic_enabled (13C pyruvate-lactate conversion)"
            )

    @property
    def simulated_fov_m(self) -> Tuple[float, float, float]:
        """FOV of the rasterized phantom: the simulated region or the whole."""
        if self.simulation_fov_m is None:
            return tuple(float(value) for value in self.fov_m)
        return tuple(float(value) for value in self.simulation_fov_m)

    @property
    def simulation_shape(self) -> Tuple[int, int, int]:
        """Matrix of the rasterized phantom at the phantom's voxel size."""
        if self.simulation_fov_m is None:
            return tuple(int(value) for value in self.shape)
        return tuple(
            max(1, int(round(int(count) * float(region) / float(fov))))
            for count, region, fov in zip(self.shape, self.simulation_fov_m, self.fov_m)
        )

    def _normalized_axes(self, offset=(0.5, 0.5, 0.5)) -> List[np.ndarray]:
        """Normalized design coordinates of the rasterized voxel (sub)centres."""
        if self.simulation_fov_m is None:
            return [
                (np.arange(count, dtype=float) + offset[axis]) / count
                for axis, count in enumerate(self.shape)
            ]
        axes = []
        for axis, count in enumerate(self.simulation_shape):
            region = float(self.simulation_fov_m[axis])
            physical = (
                (np.arange(count, dtype=float) + offset[axis]) / count - 0.5
            ) * region - float(self.simulation_offset_m[axis])
            axes.append(physical / float(self.fov_m[axis]) + 0.5)
        return axes

    def includes_peak(self, peak: SpectralPeakDefinition) -> bool:
        """Return whether a peak lies in the simulated ppm range."""
        if self.simulation_ppm_range is None:
            return True
        low, high = (float(value) for value in self.simulation_ppm_range)
        position = float(self.spectral_reference_ppm) + float(peak.frequency_ppm)
        return low <= position <= high

    @property
    def effective_spectral_window_center_ppm(self) -> float:
        """Absolute center of the spectral sampling/preview window."""
        if self.spectral_window_center_ppm is None:
            return float(self.spectral_reference_ppm)
        return float(self.spectral_window_center_ppm)

    def rasterize_mask(self, item: ShapeDefinition) -> np.ndarray:
        """Rasterize a shape, optionally returning subvoxel volume fractions.

        With supersampling disabled this preserves the original boolean
        voxel-centre rasterization.  When enabled, every output voxel is sampled
        on a regular ``factor ** 3`` subvoxel grid and the samples are averaged.
        Voxels guaranteed to lie completely inside or outside the shape are
        classified directly from exact interval bounds so supersampling only
        evaluates boundary voxels, keeping memory bounded and large 3D grids
        fast while producing the exact same result.
        """
        item.validate()
        grid = self.simulation_shape
        nx, ny, nz = grid
        centre = np.asarray(item.center, dtype=float)
        fov = np.asarray(self.fov_m, dtype=float)
        angles = np.deg2rad(np.asarray(item.rotation_deg, dtype=float))
        is_unrotated = bool(np.all(angles == 0.0))
        if is_unrotated:
            rotation = np.eye(3, dtype=float)
        else:
            cx, cy, cz = np.cos(angles)
            sx, sy, sz = np.sin(angles)
            rotation_x = np.asarray(((1, 0, 0), (0, cx, -sx), (0, sx, cx)))
            rotation_y = np.asarray(((cy, 0, sy), (0, 1, 0), (-sy, 0, cy)))
            rotation_z = np.asarray(((cz, -sz, 0), (sz, cz, 0), (0, 0, 1)))
            # R maps local coordinates to world coordinates.  Multiplication by
            # R on row-vector world coordinates therefore applies the inverse
            # R.T.
            rotation = rotation_z @ rotation_y @ rotation_x
        half_size = np.asarray(item.size, dtype=float) * fov / 2.0
        inv_half = 1.0 / half_size

        center_axes = [
            (normalized - centre[axis]) * fov[axis]
            for axis, normalized in enumerate(self._normalized_axes((0.5, 0.5, 0.5)))
        ]
        wx_1d, wy_1d, wz_1d = center_axes

        if not self.supersampling_enabled:
            mask = np.empty(grid, dtype=bool)
            if is_unrotated:
                x2 = (wx_1d * inv_half[0]) ** 2
                y2 = (wy_1d * inv_half[1]) ** 2
                z2 = (wz_1d * inv_half[2]) ** 2
                if item.kind == "box":
                    bx = np.abs(wx_1d) <= half_size[0]
                    by = np.abs(wy_1d) <= half_size[1]
                    bz = np.abs(wz_1d) <= half_size[2]
                    mask[:] = bx[:, None, None] & by[None, :, None] & bz[None, None, :]
                elif item.kind == "cylinder":
                    radial_xy = (x2[:, None] + y2[None, :]) <= 1.0
                    if item.sector_angle_deg is not None:
                        radial_xy = radial_xy & _sector_mask_2d(
                            wx_1d[:, None], wy_1d[None, :], item.sector_angle_deg
                        )
                    bz = np.abs(wz_1d) <= half_size[2]
                    mask[:] = radial_xy[:, :, None] & bz[None, None, :]
                else:
                    xy2 = x2[:, None] + y2[None, :]
                    for iz in range(nz):
                        mask[:, :, iz] = (xy2 + z2[iz]) <= 1.0
            else:
                wx_col = wx_1d[:, None]
                wy_row = wy_1d[None, :]
                base0 = wx_col * rotation[0, 0] + wy_row * rotation[1, 0]
                base1 = wx_col * rotation[0, 1] + wy_row * rotation[1, 1]
                base2 = wx_col * rotation[0, 2] + wy_row * rotation[1, 2]
                for iz in range(nz):
                    wz = wz_1d[iz]
                    l0 = base0 + wz * rotation[2, 0]
                    l1 = base1 + wz * rotation[2, 1]
                    l2 = base2 + wz * rotation[2, 2]
                    if item.kind == "box":
                        mask[:, :, iz] = (
                            (np.abs(l0) <= half_size[0])
                            & (np.abs(l1) <= half_size[1])
                            & (np.abs(l2) <= half_size[2])
                        )
                    elif item.kind == "cylinder":
                        cyl_xy = (l0 * inv_half[0]) ** 2 + (
                            l1 * inv_half[1]
                        ) ** 2 <= 1.0
                        if item.sector_angle_deg is not None:
                            cyl_xy = cyl_xy & _sector_mask_2d(
                                l0, l1, item.sector_angle_deg
                            )
                        mask[:, :, iz] = cyl_xy & (np.abs(l2) <= half_size[2])
                    else:
                        mask[:, :, iz] = (l0 * inv_half[0]) ** 2 + (
                            l1 * inv_half[1]
                        ) ** 2 + (l2 * inv_half[2]) ** 2 <= 1.0
            return mask

        factor = int(self.supersampling_factor)
        subvoxel_centres = (np.arange(factor, dtype=float) + 0.5) / factor
        subvoxel_deltas = subvoxel_centres - 0.5
        region_fov = np.asarray(self.simulated_fov_m, dtype=float)
        step = region_fov / np.asarray(grid, dtype=float)
        # Exact conservative bound on local-coordinate excursion across all
        # subvoxel samples within one voxel (with tiny FP safety margin).
        dl = 0.5 * (np.abs(rotation).T @ step) * (1.0 + 1e-12) + 1e-15
        du = dl * inv_half
        inv_subvoxels = 1.0 / float(factor**3)
        world_deltas = [subvoxel_deltas * step[axis] for axis in range(3)]

        coverage = np.zeros(grid, dtype=float)

        if is_unrotated and item.kind == "box":
            # Axis-aligned box is completely separable along x, y, z.
            axis_cov = []
            for axis in range(3):
                c = np.zeros(grid[axis], dtype=float)
                w = center_axes[axis]
                for dw in world_deltas[axis]:
                    c += np.abs(w + dw) <= half_size[axis]
                axis_cov.append(c / float(factor))
            coverage[:] = (
                axis_cov[0][:, None, None]
                * axis_cov[1][None, :, None]
                * axis_cov[2][None, None, :]
            )
            return coverage

        if is_unrotated:
            ux_1d = np.abs(wx_1d) * inv_half[0]
            uy_1d = np.abs(wy_1d) * inv_half[1]
            uz_1d = np.abs(wz_1d) * inv_half[2]
            xy_max = (ux_1d + du[0])[:, None] ** 2 + (uy_1d + du[1])[None, :] ** 2
            xy_min = (
                np.maximum(0.0, ux_1d - du[0])[:, None] ** 2
                + np.maximum(0.0, uy_1d - du[1])[None, :] ** 2
            )
            if item.kind == "cylinder":
                # 2D radial coverage is identical across z; multiply by 1D z coverage.
                z_cov = np.zeros(nz, dtype=float)
                for dwz in world_deltas[2]:
                    z_cov += np.abs(wz_1d + dwz) <= half_size[2]
                z_cov /= float(factor)
                if not np.any(z_cov > 0.0):
                    return coverage
                xy_cov = np.zeros((nx, ny), dtype=float)
                if item.sector_angle_deg is None:
                    inside_xy = xy_max <= 1.0
                    xy_cov[inside_xy] = 1.0
                    boundary_xy = (~inside_xy) & (xy_min <= 1.0)
                else:
                    # Sector radial walls cut through the interior, so evaluate
                    # all candidate pixels inside the bounding disk.
                    boundary_xy = xy_min <= 1.0
                bi, bj = np.nonzero(boundary_xy)
                if bi.size:
                    bx = wx_1d[bi]
                    by = wy_1d[bj]
                    counts = np.zeros(bi.size, dtype=np.int32)
                    for dwx in world_deltas[0]:
                        sx_s = bx + dwx
                        rx2 = (sx_s * inv_half[0]) ** 2
                        for dwy in world_deltas[1]:
                            sy_s = by + dwy
                            hit = (rx2 + (sy_s * inv_half[1]) ** 2) <= 1.0
                            if item.sector_angle_deg is not None:
                                hit = hit & _sector_mask_2d(
                                    sx_s, sy_s, item.sector_angle_deg
                                )
                            counts += hit
                    xy_cov[bi, bj] = counts / float(factor**2)
                for iz in range(nz):
                    if z_cov[iz] > 0.0:
                        coverage[:, :, iz] = xy_cov * z_cov[iz]
                return coverage

            # Unrotated ellipsoid: slice-by-slice with boundary-only supersampling.
            z_max = (uz_1d + du[2]) ** 2
            z_min = np.maximum(0.0, uz_1d - du[2]) ** 2
            for iz in range(nz):
                if z_min[iz] > 1.0:
                    continue
                inside_all = (xy_max + z_max[iz]) <= 1.0
                outside_all = (xy_min + z_min[iz]) > 1.0
                slice_cov = coverage[:, :, iz]
                slice_cov[inside_all] = 1.0
                boundary = ~(inside_all | outside_all)
                bi, bj = np.nonzero(boundary)
                if bi.size:
                    bx = wx_1d[bi]
                    by = wy_1d[bj]
                    bz = wz_1d[iz]
                    counts = np.zeros(bi.size, dtype=np.int32)
                    z_terms = [
                        ((bz + dwz) * inv_half[2]) ** 2 for dwz in world_deltas[2]
                    ]
                    for dwx in world_deltas[0]:
                        rx2 = ((bx + dwx) * inv_half[0]) ** 2
                        for dwy in world_deltas[1]:
                            rxy2 = rx2 + ((by + dwy) * inv_half[1]) ** 2
                            for rz2 in z_terms:
                                counts += (rxy2 + rz2) <= 1.0
                    slice_cov[bi, bj] = counts * inv_subvoxels
            return coverage

        # Rotated shape: slice-by-slice exact interval classification + boundary-only
        # supersampling.
        wx_col = wx_1d[:, None]
        wy_row = wy_1d[None, :]
        base0 = wx_col * rotation[0, 0] + wy_row * rotation[1, 0]
        base1 = wx_col * rotation[0, 1] + wy_row * rotation[1, 1]
        base2 = wx_col * rotation[0, 2] + wy_row * rotation[1, 2]
        world_offsets = [
            (dwx, dwy, dwz)
            for dwx in world_deltas[0]
            for dwy in world_deltas[1]
            for dwz in world_deltas[2]
        ]

        for iz in range(nz):
            wz = wz_1d[iz]
            l0 = base0 + wz * rotation[2, 0]
            l1 = base1 + wz * rotation[2, 1]
            l2 = base2 + wz * rotation[2, 2]
            a0 = np.abs(l0)
            a1 = np.abs(l1)
            a2 = np.abs(l2)
            if item.kind == "box":
                inside_all = (
                    (a0 <= half_size[0] - dl[0])
                    & (a1 <= half_size[1] - dl[1])
                    & (a2 <= half_size[2] - dl[2])
                )
                outside_all = (
                    (a0 > half_size[0] + dl[0])
                    | (a1 > half_size[1] + dl[1])
                    | (a2 > half_size[2] + dl[2])
                )
            elif item.kind == "cylinder":
                u0 = a0 * inv_half[0]
                u1 = a1 * inv_half[1]
                if item.sector_angle_deg is None:
                    inside_all = ((u0 + du[0]) ** 2 + (u1 + du[1]) ** 2 <= 1.0) & (
                        a2 <= half_size[2] - dl[2]
                    )
                else:
                    inside_all = np.zeros((nx, ny), dtype=bool)
                outside_all = (
                    np.maximum(0.0, u0 - du[0]) ** 2 + np.maximum(0.0, u1 - du[1]) ** 2
                    > 1.0
                ) | (a2 > half_size[2] + dl[2])
            else:
                u0 = a0 * inv_half[0]
                u1 = a1 * inv_half[1]
                u2 = a2 * inv_half[2]
                inside_all = (u0 + du[0]) ** 2 + (u1 + du[1]) ** 2 + (
                    u2 + du[2]
                ) ** 2 <= 1.0
                outside_all = (
                    np.maximum(0.0, u0 - du[0]) ** 2
                    + np.maximum(0.0, u1 - du[1]) ** 2
                    + np.maximum(0.0, u2 - du[2]) ** 2
                    > 1.0
                )

            slice_cov = coverage[:, :, iz]
            slice_cov[inside_all] = 1.0
            boundary = ~(inside_all | outside_all)
            bi, bj = np.nonzero(boundary)
            if bi.size:
                bx = wx_1d[bi]
                by = wy_1d[bj]
                counts = np.zeros(bi.size, dtype=np.int32)
                for dwx, dwy, dwz in world_offsets:
                    sx_b = bx + dwx
                    sy_b = by + dwy
                    sz_b = wz + dwz
                    bl0 = (
                        sx_b * rotation[0, 0]
                        + sy_b * rotation[1, 0]
                        + sz_b * rotation[2, 0]
                    )
                    bl1 = (
                        sx_b * rotation[0, 1]
                        + sy_b * rotation[1, 1]
                        + sz_b * rotation[2, 1]
                    )
                    bl2 = (
                        sx_b * rotation[0, 2]
                        + sy_b * rotation[1, 2]
                        + sz_b * rotation[2, 2]
                    )
                    if item.kind == "box":
                        counts += (
                            (np.abs(bl0) <= half_size[0])
                            & (np.abs(bl1) <= half_size[1])
                            & (np.abs(bl2) <= half_size[2])
                        )
                    elif item.kind == "cylinder":
                        cyl_hit = (
                            (bl0 * inv_half[0]) ** 2 + (bl1 * inv_half[1]) ** 2 <= 1.0
                        ) & (np.abs(bl2) <= half_size[2])
                        if item.sector_angle_deg is not None:
                            cyl_hit = cyl_hit & _sector_mask_2d(
                                bl0, bl1, item.sector_angle_deg
                            )
                        counts += cyl_hit
                    else:
                        counts += (bl0 * inv_half[0]) ** 2 + (
                            bl1 * inv_half[1]
                        ) ** 2 + (bl2 * inv_half[2]) ** 2 <= 1.0
                slice_cov[bi, bj] = counts * inv_subvoxels
        return coverage

    def rasterize_b0_inhomogeneity(self) -> np.ndarray:
        """Return an analytic 2D/3D B0 map centred on the reference in ppm.

        ``b0_inhomogeneity_center`` (normalized like shape centres) translates
        the pattern: linear maps cross zero there and radial maps have their
        minimum there.  The scale is that of the unshifted pattern, so moving
        the centre never changes the gradient or curvature.
        """
        # The pattern scale belongs to the whole phantom; a simulated region
        # samples the same pattern at its own voxel centres.
        return analytic_b0_pattern(
            self.b0_inhomogeneity_mode,
            self.b0_inhomogeneity_ppm,
            self.b0_inhomogeneity_center,
            self.shape,
            self._normalized_axes(),
        )

    def rasterize_kpl(self) -> np.ndarray:
        """Rasterize per-shape kPL values, followed by optional overrides.

        Designs written before shapes carried kPL retain their design-wide
        fallback. Later shapes win in overlaps, matching the other shape
        properties in the designer, and explicit kinetic regions remain the
        final, highest-priority override.
        """
        result = np.full(
            self.simulation_shape, float(self.default_kpl_s_inv), dtype=float
        )
        for item in self.shapes:
            if item.kpl_s_inv is None:
                continue
            support = np.asarray(self.rasterize_mask(item)) > 0.0
            result[support] = float(item.kpl_s_inv)
        coordinates = self._normalized_axes()
        for region in self.kinetic_regions:
            result[region.rasterize(self.simulation_shape, coordinates)] = (
                region.kpl_s_inv
            )
        return result

    @property
    def has_diffusion(self) -> bool:
        return any(
            item.diffusion is not None and item.diffusion.is_active
            for item in self.shapes
        )

    @property
    def has_flow(self) -> bool:
        return any(
            item.flow is not None and item.flow.is_active for item in self.shapes
        )

    @property
    def has_breathing(self) -> bool:
        return bool(
            self.breathing_enabled
            and self.breathing_rate_hz > 0.0
            and any(abs(a) > 0.0 for a in self.breathing_amplitude_m)
        )

    @property
    def has_motion(self) -> bool:
        return self.has_diffusion or self.has_flow or self.has_breathing

    @property
    def has_dce(self) -> bool:
        return bool(self.dce_enabled) and any(
            item.dce is not None and item.dce.is_active for item in self.shapes
        )

    def effective_dce_relaxivities(self) -> Tuple[float, float]:
        """Return ``(r1, r2)`` in 1 / (mM * s) for the configured DCE agent."""
        _, r1, r2 = DCE_CONTRAST_AGENTS.get(self.dce_agent, ("Custom", None, None))
        return (
            float(self.dce_r1_mm_s_inv if r1 is None else r1),
            float(self.dce_r2_mm_s_inv if r2 is None else r2),
        )

    def dce_aif_samples(self, times_s: np.ndarray) -> np.ndarray:
        """Evaluate the arterial plasma concentration ``Cp(t)`` in mM."""
        times = np.asarray(times_s, dtype=float)
        if self.dce_aif_curve is not None:
            return np.maximum(0.0, self.dce_aif_curve.values_at(times))
        arrival = float(self.dce_bolus_arrival_s)
        dur = max(float(self.dce_bolus_duration_s), 1e-3)
        peak = float(self.dce_peak_conc_mm)
        if peak <= 0.0:
            return np.zeros_like(times, dtype=float)
        tau = np.maximum(0.0, times - arrival)
        active = times >= arrival
        # Smooth gamma-variate first pass + slow plasma clearance tail.
        t_peak = 0.35 * dur
        alpha = 2.5
        beta = t_peak / alpha
        with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
            ratio = np.where(active & (t_peak > 0.0), tau / t_peak, 0.0)
            first_pass = np.where(
                active & (tau > 0.0),
                np.power(ratio, alpha) * np.exp(alpha * (1.0 - ratio)),
                0.0,
            )
        # Recirculation / steady-state plasma tail (~18% of peak, ~120 s clearance).
        tail = np.where(
            active,
            0.18 * (1.0 - np.exp(-tau / max(beta * 2.0, 0.5))) * np.exp(-tau / 120.0),
            0.0,
        )
        raw = first_pass + tail
        raw_max = float(np.max(raw)) if raw.size else 0.0
        if raw_max > 0.0:
            raw = raw * (peak / raw_max)
        return np.where(active, np.maximum(0.0, raw), 0.0)

    def dce_shape_kinetics(
        self, item: ShapeDefinition, times_s: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return ``(concentration_mm, delta_r1_s_inv, delta_r2_s_inv)`` for one shape."""
        times = np.asarray(times_s, dtype=float)
        zeros = np.zeros_like(times, dtype=float)
        dce = item.dce
        if not self.dce_enabled or dce is None or dce.mode == "none":
            return zeros, zeros, zeros
        r1, r2 = self.effective_dce_relaxivities()
        if dce.mode == "custom_curve":
            dr1 = (
                np.maximum(0.0, dce.custom_delta_r1_curve.values_at(times))
                if dce.custom_delta_r1_curve is not None
                else zeros.copy()
            )
            dr2 = (
                np.maximum(0.0, dce.custom_delta_r2_curve.values_at(times))
                if dce.custom_delta_r2_curve is not None
                else zeros.copy()
            )
            conc = dr1 / r1 if r1 > 0.0 else zeros.copy()
            return conc, dr1, dr2
        delay = float(dce.arrival_delay_s)
        cp = self.dce_aif_samples(times - delay)
        if dce.mode == "aif":
            return cp, r1 * cp, r2 * cp
        # Extended Tofts: Ct(t) = vp * Cp(t) + Ktrans * conv(Cp, exp(-kep * t))
        ktrans_s = float(dce.ktrans_min_inv) / 60.0
        ve = float(dce.ve)
        vp = float(dce.vp)
        if ktrans_s > 0.0 and ve > 0.0:
            kep = ktrans_s / ve
            ees = _first_order_response_1d(times, ktrans_s * cp, kep)
        else:
            ees = zeros.copy()
        conc = np.maximum(0.0, vp * cp + ees)
        return conc, r1 * conc, r2 * conc

    def _effective_shape_masks(self) -> List[Tuple[ShapeDefinition, np.ndarray]]:
        """Return ``(shape, support_mask)`` after applying ``replace_underlying``."""
        grid = self.simulation_shape
        masks: List[Tuple[ShapeDefinition, np.ndarray]] = []
        for item in self.shapes:
            raw = np.asarray(self.rasterize_mask(item)) > 0.0
            if item.replace_underlying:
                for prev_idx, (prev_item, prev_mask) in enumerate(masks):
                    masks[prev_idx] = (prev_item, prev_mask & (~raw))
            masks.append((item, raw))
        return masks

    def rasterize_diffusion_motion(self) -> Optional[DiffusionMotion]:
        """Rasterize shape diffusion/DTI/IVIM/barrier specs into ``DiffusionMotion``."""
        if not self.has_diffusion:
            return None
        grid = self.simulation_shape
        any_aniso = any(
            item.diffusion is not None and item.diffusion.mode == "anisotropic"
            for item in self.shapes
        )
        any_ivim = any(
            item.diffusion is not None
            and item.diffusion.ivim_fraction > 0.0
            and item.diffusion.ivim_pseudo_adc_mm2_s > 0.0
            for item in self.shapes
        )
        any_barrier = any(
            item.diffusion is not None and item.diffusion.restricted_compartment
            for item in self.shapes
        )
        tensor_map = np.zeros((*grid, 3, 3), dtype=np.float64) if any_aniso else None
        iso_map = None if any_aniso else np.zeros(grid, dtype=np.float64)
        ivim_f_map = np.zeros(grid, dtype=np.float64) if any_ivim else None
        ivim_dstar_map = np.zeros(grid, dtype=np.float64) if any_ivim else None
        restricted_mask = np.zeros(grid, dtype=np.int32) if any_barrier else None

        next_barrier_id = 1
        for item in self.shapes:
            support = np.asarray(self.rasterize_mask(item)) > 0.0
            if not np.any(support):
                continue
            diff = item.diffusion
            if diff is None or diff.mode == "none":
                if item.replace_underlying:
                    if tensor_map is not None:
                        tensor_map[support] = 0.0
                    elif iso_map is not None:
                        iso_map[support] = 0.0
                    if ivim_f_map is not None:
                        ivim_f_map[support] = 0.0
                        ivim_dstar_map[support] = 0.0
            else:
                if tensor_map is not None:
                    tensor_map[support] = diff.tensor_m2_s(item.rotation_deg)
                elif iso_map is not None:
                    iso_map[support] = float(diff.adc_mm2_s) / S_PER_MM2
                if ivim_f_map is not None:
                    ivim_f_map[support] = float(diff.ivim_fraction)
                    ivim_dstar_map[support] = (
                        float(diff.ivim_pseudo_adc_mm2_s) / S_PER_MM2
                    )
            if restricted_mask is not None:
                if diff is not None and diff.restricted_compartment:
                    restricted_mask[support] = next_barrier_id
                    next_barrier_id += 1
                elif item.replace_underlying:
                    restricted_mask[support] = 0

        kwargs = {
            "restricted_mask": restricted_mask,
            "barrier_transmission_prob": float(self.barrier_transmission_prob),
            "barrier_permeability_m_s": self.barrier_permeability_m_s,
        }
        if any_ivim:
            kwargs["perfusion_fraction"] = ivim_f_map
            kwargs["pseudo_diffusivity_m2_s"] = ivim_dstar_map
        if tensor_map is not None:
            return DiffusionMotion(diffusion_tensor_m2_s=tensor_map, **kwargs)
        return DiffusionMotion(diffusivity_m2_s=iso_map, **kwargs)

    def _local_coords_for_shape(self, item: ShapeDefinition):
        """Return ``(l0, l1, l2, half_size, rotation)`` on ``simulation_shape``."""
        centre = np.asarray(item.center, dtype=float)
        fov = np.asarray(self.fov_m, dtype=float)
        rotation = _euler_rotation_matrix(item.rotation_deg)
        half_size = np.asarray(item.size, dtype=float) * fov / 2.0
        axes = [
            (normalized - centre[axis]) * fov[axis]
            for axis, normalized in enumerate(self._normalized_axes((0.5, 0.5, 0.5)))
        ]
        wx, wy, wz = np.meshgrid(*axes, indexing="ij")
        l0 = wx * rotation[0, 0] + wy * rotation[1, 0] + wz * rotation[2, 0]
        l1 = wx * rotation[0, 1] + wy * rotation[1, 1] + wz * rotation[2, 1]
        l2 = wx * rotation[0, 2] + wy * rotation[1, 2] + wz * rotation[2, 2]
        return l0, l1, l2, half_size, rotation

    def rasterize_velocity_motion(self) -> Optional[VelocityFieldMotion]:
        """Rasterize shape flow/hybrid-fluid specs into ``VelocityFieldMotion``."""
        if not self.has_flow:
            return None
        from scipy.ndimage import binary_dilation

        grid = self.simulation_shape
        velocity_map = np.zeros((*grid, 3), dtype=np.float64)
        fluid_fraction_map = np.zeros(grid, dtype=np.float64)
        any_hybrid = False
        occupied = np.zeros(grid, dtype=bool)
        fluid_t1 = float(self.flow_fluid_t1_s)
        fluid_t2 = float(self.flow_fluid_t2_s)
        halo_entries: List[Tuple[np.ndarray, np.ndarray]] = []

        for item in self.shapes:
            support = np.asarray(self.rasterize_mask(item)) > 0.0
            if not np.any(support):
                continue
            flow = item.flow
            if flow is None or not flow.is_active:
                if item.replace_underlying:
                    velocity_map[support] = 0.0
                    fluid_fraction_map[support] = 0.0
                occupied |= support
                continue

            if flow.fluid_t1_s is not None:
                fluid_t1 = float(flow.fluid_t1_s)
            if flow.fluid_t2_s is not None:
                fluid_t2 = float(flow.fluid_t2_s)
            frac = float(flow.fluid_fraction)
            fluid_fraction_map[support] = frac
            if 0.0 < frac < 1.0:
                any_hybrid = True

            rotation = _euler_rotation_matrix(item.rotation_deg)
            local_z = rotation @ np.array([0.0, 0.0, 1.0], dtype=float)
            if flow.mode == "plug_global":
                vec = np.asarray(flow.velocity_m_s, dtype=np.float64)
                velocity_map[support] = vec
                halo_entries.append((support, vec))
            elif flow.mode == "plug_local_axis":
                vec = float(flow.axial_speed_m_s) * local_z
                velocity_map[support] = vec
                halo_entries.append((support, vec))
            elif flow.mode == "poiseuille_local_axis":
                l0, l1, _, half_size, _ = self._local_coords_for_shape(item)
                r2 = (l0 / max(half_size[0], 1e-12)) ** 2 + (
                    l1 / max(half_size[1], 1e-12)
                ) ** 2
                profile = np.clip(1.0 - r2, 0.0, 1.0)
                speed = float(flow.axial_speed_m_s) * profile[support]
                velocity_map[support] = speed[:, None] * local_z[None, :]
            occupied |= support

        # Extend plug velocity 1 voxel into empty background so trilinear
        # sampling does not artificially slow spins near chamber/tube walls.
        for support, vec in halo_entries:
            halo = binary_dilation(support) & (~occupied)
            if np.any(halo):
                velocity_map[halo] = vec

        hybrid_spec = None
        if any_hybrid:
            hybrid_spec = HybridTissueBloodSpec(
                blood_volume_fraction=fluid_fraction_map,
                blood_t1_s=fluid_t1,
                blood_t2_s=fluid_t2,
                blood_df_hz=float(self.flow_fluid_df_hz),
            )
        return VelocityFieldMotion(
            velocity_map_m_s=velocity_map,
            pulsatility_curve=self.flow_pulsatility_curve,
            boundary_mode=str(self.flow_boundary_mode),
            hybrid_blood=hybrid_spec,
        )

    def rasterize_breathing_motion(self) -> Optional[BreathingMotion]:
        if not self.has_breathing:
            return None
        return BreathingMotion(
            rate_hz=float(self.breathing_rate_hz),
            amplitude_m=tuple(float(a) for a in self.breathing_amplitude_m),
            phase_rad=float(self.breathing_phase_rad),
        )

    def rasterize_motion(self) -> Optional[CompositeMotion]:
        """Build the combined ``CompositeMotion`` for this design, or ``None``."""
        vel = self.rasterize_velocity_motion()
        diff = self.rasterize_diffusion_motion()
        br = self.rasterize_breathing_motion()
        if vel is None and diff is None and br is None:
            return None
        return CompositeMotion(velocity=vel, diffusion=diff, breathing=br)

    def rasterize_contrast_relaxation(self) -> Optional[ContrastRelaxation]:
        """Build 1H-DCE ``ContrastRelaxation`` from shape DCE definitions."""
        if not self.has_dce:
            return None
        grid = self.simulation_shape
        step_s = float(self.dce_step_s)
        dt_grid = min(0.1, step_s)
        count = max(2, int(np.ceil(float(self.dce_duration_s) / dt_grid)) + 1)
        times = dt_grid * np.arange(count, dtype=np.float64)

        compartment_map = np.full(grid, -1, dtype=np.int32)
        names: List[str] = []
        dr1_cols: List[np.ndarray] = []
        dr2_cols: List[np.ndarray] = []

        for item in self.shapes:
            support = np.asarray(self.rasterize_mask(item)) > 0.0
            if not np.any(support):
                continue
            if item.dce is None or not item.dce.is_active:
                if item.replace_underlying:
                    compartment_map[support] = -1
                continue
            _, dr1, dr2 = self.dce_shape_kinetics(item, times)
            col_idx = len(names)
            names.append(item.name)
            dr1_cols.append(dr1)
            dr2_cols.append(dr2)
            compartment_map[support] = col_idx

        if not names:
            return None
        return ContrastRelaxation(
            compartment_map=compartment_map,
            times_s=times,
            delta_r1_s_inv=np.column_stack(dr1_cols),
            delta_r2_s_inv=np.column_stack(dr2_cols),
            step_s=step_s,
            compartment_names=tuple(names),
        )

    def shape_regions(self) -> Tuple[Dict, ...]:
        """Return per-shape effective masks and ground-truth properties."""
        regions = []
        for item, mask in self._effective_shape_masks():
            props: Dict[str, object] = {
                "kind": item.kind,
                "t1_s": float(item.t1_s),
            }
            if item.peaks:
                props["t2_s"] = float(item.peaks[0].t2_star_s)
                props["t1_s"] = float(item.peaks[0].effective_t1_s(item.t1_s))
            if item.diffusion is not None and item.diffusion.is_active:
                props["adc_mm2_s"] = item.diffusion.mean_diffusivity_mm2_s()
                props["fractional_anisotropy"] = item.diffusion.fractional_anisotropy()
                if item.diffusion.mode == "anisotropic":
                    props["eigenvalues_mm2_s"] = tuple(
                        float(v) for v in item.diffusion.eigenvalues_mm2_s
                    )
                    props["direction"] = tuple(
                        float(v)
                        for v in item.diffusion.effective_principal_axis(
                            item.rotation_deg
                        )
                    )
                if item.diffusion.ivim_fraction > 0.0:
                    props["ivim_fraction"] = float(item.diffusion.ivim_fraction)
                    props["ivim_pseudo_adc_mm2_s"] = float(
                        item.diffusion.ivim_pseudo_adc_mm2_s
                    )
            if item.flow is not None and item.flow.is_active:
                props["fluid_fraction"] = float(item.flow.fluid_fraction)
                props["pore_velocity_m_s"] = item.flow.effective_speed_m_s()
                props["flux_m_s"] = (
                    float(item.flow.fluid_fraction) * item.flow.effective_speed_m_s()
                )
            if item.dce is not None and item.dce.is_active:
                props["dce_mode"] = item.dce.mode
                if item.dce.mode == "tofts":
                    props["ktrans_min_inv"] = float(item.dce.ktrans_min_inv)
                    props["ve"] = float(item.dce.ve)
                    props["vp"] = float(item.dce.vp)
            regions.append({"name": item.name, "mask": mask, "properties": props})
        return tuple(regions)

    def build(self):
        """Build independent spectral components from all shapes and peaks."""
        self.validate()
        effective_nucleus = self.nucleus or ("C13" if self.dynamic_enabled else "H1")
        species = []
        concentration_maps: Dict[str, np.ndarray] = {}
        initial_mz_maps: Dict[str, np.ndarray] = {}
        uses_legacy_b0 = any(item.b0_hz is not None for item in self.shapes)
        if uses_legacy_b0 and any(item.b0_hz is None for item in self.shapes):
            raise ValueError("cannot mix ppm and legacy Hz B0 shape definitions")
        if uses_legacy_b0 and self.b0_inhomogeneity_mode != "none":
            raise ValueError("cannot add a ppm B0 inhomogeneity to legacy Hz B0 data")
        grid = self.simulation_shape
        b0_map: Optional[np.ndarray] = None
        for item in self.shapes:
            region = self.rasterize_mask(item)
            b0_value = float(item.b0_hz if uses_legacy_b0 else item.b0_ppm)
            if b0_value != 0.0 or b0_map is not None:
                if b0_map is None:
                    b0_map = np.zeros(grid, dtype=float)
                if region.dtype == np.bool_:
                    b0_map[region] = b0_value
                else:
                    # Preserve the documented later-shape overwrite order while
                    # blending partially occupied boundary voxels by volume.
                    b0_map *= 1.0 - region
                    if b0_value != 0.0:
                        b0_map += b0_value * region
            region_float = (
                region if region.dtype == np.float64 else region.astype(np.float64)
            )
            if item.replace_underlying:
                keep = 1.0 - region_float
                for prev_name in list(concentration_maps):
                    concentration_maps[prev_name] = concentration_maps[prev_name] * keep
            included_peaks = [peak for peak in item.peaks if self.includes_peak(peak)]
            if not included_peaks:
                continue
            single_peak = len(included_peaks) == 1
            for peak in included_peaks:
                component_name = f"{item.name}: {peak.name}"
                species.append(
                    ChemicalSpecies(
                        name=component_name,
                        chemical_shift_ppm=peak.frequency_ppm,
                        t1=peak.effective_t1_s(item.t1_s),
                        t2=peak.t2_star_s,
                        t2_star=peak.t2_star_s,
                        frequency_offset_hz=peak.frequency_hz,
                    )
                )
                if peak.amplitude == 1.0 and single_peak:
                    concentration_maps[component_name] = region_float.copy()
                else:
                    concentration_maps[component_name] = region_float * float(
                        peak.amplitude
                    )
                initial_polarization = peak.effective_initial_polarization(
                    item.initial_mz
                )
                if initial_polarization == 1.0:
                    initial_mz_maps[component_name] = np.broadcast_to(
                        np.float64(1.0), grid
                    )
                else:
                    initial_mz_maps[component_name] = 1.0 + region_float * (
                        initial_polarization - 1.0
                    )
        if not uses_legacy_b0 and (
            self.b0_inhomogeneity_mode != "none" and self.b0_inhomogeneity_ppm != 0.0
        ):
            inhom = self.rasterize_b0_inhomogeneity()
            if b0_map is None:
                b0_map = inhom
            else:
                b0_map += inhom
        if b0_map is None:
            b0_map = np.broadcast_to(np.float64(0.0), grid)

        motion = self.rasterize_motion()
        metadata = {
            "phantom_design": self.to_dict(),
            "temperature_k": self.temperature_k,
            "isotope_enrichment": self.isotope_enrichment,
        }

        if self.dynamic_enabled:
            if uses_legacy_b0:
                raise ValueError("dynamic designs require ppm-based B0 maps")
            kinetic_names = (self.pyruvate_peak_name, self.lactate_peak_name)
            additional_names = []
            for item in self.shapes:
                for peak in item.peaks:
                    # Pyruvate and lactate stay: the kinetics need both pools.
                    if (
                        peak.name not in kinetic_names
                        and peak.name not in additional_names
                        and self.includes_peak(peak)
                    ):
                        additional_names.append(peak.name)
            target_names = kinetic_names + tuple(additional_names)
            maps = {name: np.zeros(grid, dtype=float) for name in target_names}
            spin_density_maps = {
                name: np.zeros(grid, dtype=float) for name in target_names
            }
            definitions = {name: [] for name in target_names}
            for item in self.shapes:
                region = self.rasterize_mask(item).astype(float)
                if item.replace_underlying:
                    keep = 1.0 - region
                    for pool_name in target_names:
                        spin_density_maps[pool_name] *= keep
                        maps[pool_name] *= keep
                for peak in item.peaks:
                    if peak.name in maps:
                        spin_density_maps[peak.name] += region * peak.amplitude
                        maps[peak.name] += (
                            region
                            * peak.amplitude
                            * peak.effective_initial_polarization(item.initial_mz)
                        )
                        definitions[peak.name].append((item, peak))
            missing = [name for name in target_names if not definitions[name]]
            if missing:
                raise ValueError(
                    "dynamic design is missing peak definition(s): "
                    + ", ".join(missing)
                )
            pools = []
            for name in target_names:
                first_shape, first_peak = definitions[name][0]
                first_t1_s = first_peak.effective_t1_s(first_shape.t1_s)
                for item, peak in definitions[name][1:]:
                    if (
                        not np.isclose(peak.effective_t1_s(item.t1_s), first_t1_s)
                        or not np.isclose(peak.t2_star_s, first_peak.t2_star_s)
                        or not np.isclose(peak.frequency_ppm, first_peak.frequency_ppm)
                    ):
                        raise ValueError(
                            f"all {name!r} peaks require identical T1, T2*, and frequency"
                        )
                pools.append(
                    ChemicalSpecies(
                        name=name,
                        chemical_shift_ppm=first_peak.frequency_ppm,
                        t1=first_t1_s,
                        t2=first_peak.t2_star_s,
                        t2_star=first_peak.t2_star_s,
                    )
                )
            delivery_map = np.zeros(grid, dtype=float)
            for item in self.shapes:
                if any(peak.name == self.pyruvate_peak_name for peak in item.peaks):
                    delivery_map += self.rasterize_mask(item).astype(float)
            return DynamicSpectralPhantom(
                shape=grid,
                fov=self.simulated_fov_m,
                pools=tuple(pools),
                initial_concentration_maps=maps,
                initial_spin_density_maps=spin_density_maps,
                equilibrium_polarization=1.0,
                kpl_map_s_inv=self.rasterize_kpl(),
                b0_map_ppm=b0_map,
                field_strength=float(self.field_strength_t),
                nucleus=effective_nucleus,
                spectral_reference_ppm=float(self.spectral_reference_ppm),
                spectral_window_center_ppm=(self.effective_spectral_window_center_ppm),
                spectral_bandwidth_ppm=float(self.spectral_bandwidth_ppm),
                spectral_points=int(self.spectral_points),
                name=self.name,
                kinetic_regions=tuple(self.kinetic_regions),
                pyruvate_inflow=(
                    None
                    if self.pyruvate_inflow_curve is None
                    else PyruvateInflow(
                        rate_curve_s_inv=self.pyruvate_inflow_curve,
                        delivery_map=delivery_map,
                        polarization_curve=self.pyruvate_inflow_polarization_curve,
                    )
                ),
                conversion_start_s=float(self.conversion_start_s),
                kinetics_time_offset_s=float(self.kinetics_time_offset_s),
                metadata=metadata,
                motion=motion,
            )

        if self.has_dce:
            if uses_legacy_b0:
                raise ValueError("DCE designs require ppm-based B0 maps")
            if not species:
                raise ValueError("no peak lies inside the simulated ppm range")
            contrast_relaxation = self.rasterize_contrast_relaxation()
            dce_pools = list(species)
            dce_conc = {}
            dce_spin = {}
            for sp in dce_pools:
                cmap = np.asarray(concentration_maps[sp.name], dtype=np.float64)
                mz = np.asarray(initial_mz_maps[sp.name], dtype=np.float64)
                dce_spin[sp.name] = cmap
                dce_conc[sp.name] = cmap * mz
            if len(dce_pools) == 1:
                placeholder = ChemicalSpecies(
                    name="_dce_empty_pool",
                    chemical_shift_ppm=dce_pools[0].chemical_shift_ppm,
                    t1=dce_pools[0].t1,
                    t2=dce_pools[0].t2,
                    t2_star=dce_pools[0].t2_star,
                )
                dce_pools.append(placeholder)
                zeros = np.zeros(grid, dtype=np.float64)
                dce_spin[placeholder.name] = zeros
                dce_conc[placeholder.name] = zeros.copy()
            metadata["contrast_model"] = "shape_dce_extended_tofts_fast_exchange"
            metadata["contrast_agent"] = DCE_CONTRAST_AGENTS[self.dce_agent][0]
            return DynamicSpectralPhantom(
                shape=grid,
                fov=self.simulated_fov_m,
                pools=tuple(dce_pools),
                initial_concentration_maps=dce_conc,
                initial_spin_density_maps=dce_spin,
                equilibrium_polarization=1.0,
                kpl_map_s_inv=np.zeros(grid, dtype=np.float64),
                b0_map_ppm=b0_map,
                field_strength=float(self.field_strength_t),
                nucleus=effective_nucleus,
                spectral_reference_ppm=float(self.spectral_reference_ppm),
                spectral_window_center_ppm=self.effective_spectral_window_center_ppm,
                spectral_bandwidth_ppm=float(self.spectral_bandwidth_ppm),
                spectral_points=int(self.spectral_points),
                name=self.name,
                kinetics_time_offset_s=float(self.kinetics_time_offset_s),
                metadata=metadata,
                contrast_relaxation=contrast_relaxation,
                motion=motion,
            )

        if not species:
            raise ValueError("no peak lies inside the simulated ppm range")

        # When motion is active and all shapes represent one shared resonance
        # (typical 1H diffusion/perfusion phantom), merge disjoint components
        # into one species with voxelwise T1/T2 maps so the moving-spin kernel
        # runs in a single dispatch and spins cross boundaries seamlessly.
        t1_maps = None
        t2_star_maps = None
        if motion is not None and len(species) > 1:
            first_sp = species[0]
            same_shift = all(
                np.isclose(sp.chemical_shift_ppm, first_sp.chemical_shift_ppm)
                and sp.frequency_offset_hz == first_sp.frequency_offset_hz
                for sp in species[1:]
            )
            unit_mz = all(np.allclose(initial_mz_maps[sp.name], 1.0) for sp in species)
            if same_shift and unit_mz:
                combined_conc = np.zeros(grid, dtype=np.float64)
                t1_num = np.zeros(grid, dtype=np.float64)
                t2_num = np.zeros(grid, dtype=np.float64)
                for sp in species:
                    w = np.asarray(concentration_maps[sp.name], dtype=np.float64)
                    combined_conc += w
                    t1_num += w * float(sp.t1)
                    t2_num += w * float(sp.t2_star)
                active = combined_conc > 0.0
                merged_t1 = np.full(grid, float(first_sp.t1), dtype=np.float64)
                merged_t2 = np.full(grid, float(first_sp.t2_star), dtype=np.float64)
                merged_t1[active] = t1_num[active] / combined_conc[active]
                merged_t2[active] = t2_num[active] / combined_conc[active]
                peak_label = first_sp.name.split(": ", 1)[-1]
                merged_species = ChemicalSpecies(
                    name=peak_label,
                    chemical_shift_ppm=first_sp.chemical_shift_ppm,
                    t1=float(first_sp.t1),
                    t2=float(first_sp.t2),
                    t2_star=float(first_sp.t2_star),
                    frequency_offset_hz=first_sp.frequency_offset_hz,
                )
                species = [merged_species]
                concentration_maps = {peak_label: combined_conc}
                initial_mz_maps = {peak_label: np.broadcast_to(np.float64(1.0), grid)}
                t1_maps = {peak_label: merged_t1}
                t2_star_maps = {peak_label: merged_t2}

        return SpectralPhantom(
            shape=grid,
            fov=self.simulated_fov_m,
            species=species,
            concentration_maps=concentration_maps,
            initial_mz_maps=initial_mz_maps,
            b0_map=b0_map if uses_legacy_b0 else None,
            b0_map_ppm=None if uses_legacy_b0 else b0_map,
            field_strength=float(self.field_strength_t),
            nucleus=effective_nucleus,
            spectral_reference_ppm=float(self.spectral_reference_ppm),
            spectral_window_center_ppm=self.effective_spectral_window_center_ppm,
            spectral_bandwidth_ppm=float(self.spectral_bandwidth_ppm),
            spectral_points=int(self.spectral_points),
            name=self.name,
            metadata=metadata,
            t1_maps=t1_maps,
            t2_star_maps=t2_star_maps,
            motion=motion,
        )

    def to_dict(self) -> Dict:
        return asdict(self)

    @classmethod
    def from_dict(
        cls,
        data: Dict,
        *,
        legacy_field_strength_t: float = 3.0,
        legacy_nucleus: str = "H1",
    ) -> "PhantomDesign":
        if data.get("dynamic_b0_curve") is not None:
            warnings.warn(
                "the saved phantom design contains a time-dependent B0 drift; "
                "dynamic B0 is no longer supported and the drift was dropped",
                UserWarning,
                stacklevel=2,
            )
        shapes = []
        for item in data.get("shapes", []):
            peaks = []
            for peak in item.get("peaks", []):
                amplitude = float(peak.get("amplitude", 1.0))
                initial_polarization = peak.get("initial_polarization")
                if (
                    bool(data.get("dynamic_enabled", False))
                    and "initial_polarization" not in peak
                ):
                    # Older dynamic designs called amplitude an initial pool
                    # weight and multiplied it by the shape-wide HP Mz scale.
                    # Re-express the same product using the now-separate terms.
                    initial_polarization = (
                        float(item.get("initial_mz", 1.0)) * amplitude
                    )
                    amplitude = 1.0
                frequency_ppm = peak.get("frequency_ppm")
                legacy_frequency_hz = peak.get("frequency_hz")
                if legacy_frequency_hz is not None:
                    if frequency_ppm not in (None, 0, 0.0):
                        raise ValueError(
                            "peak metadata cannot combine ppm and legacy Hz frequency"
                        )
                    frequency_ppm = float(
                        hz_to_ppm(
                            legacy_frequency_hz,
                            legacy_field_strength_t,
                            legacy_nucleus,
                        )
                    )
                elif frequency_ppm is None:
                    frequency_ppm = 0.0
                peaks.append(
                    SpectralPeakDefinition(
                        name=str(peak.get("name", "Water")),
                        amplitude=amplitude,
                        frequency_ppm=float(frequency_ppm),
                        t2_star_s=float(peak.get("t2_star_s", 0.050)),
                        t1_s=(
                            None if peak.get("t1_s") is None else float(peak["t1_s"])
                        ),
                        initial_polarization=(
                            None
                            if initial_polarization is None
                            else float(initial_polarization)
                        ),
                    )
                )
            b0_ppm = item.get("b0_ppm")
            legacy_b0_hz = item.get("b0_hz")
            if legacy_b0_hz is not None:
                if b0_ppm not in (None, 0, 0.0):
                    raise ValueError(
                        "shape metadata cannot combine ppm and legacy Hz B0"
                    )
                b0_ppm = float(
                    hz_to_ppm(
                        legacy_b0_hz,
                        legacy_field_strength_t,
                        legacy_nucleus,
                    )
                )
            elif b0_ppm is None:
                b0_ppm = 0.0
            shapes.append(
                ShapeDefinition(
                    name=item["name"],
                    kind=item.get("kind", "ellipsoid"),
                    center=tuple(item.get("center", (0.5, 0.5, 0.5))),
                    size=tuple(item.get("size", (0.5, 0.5, 0.5))),
                    t1_s=float(item.get("t1_s", 1.0)),
                    initial_mz=float(item.get("initial_mz", 1.0)),
                    b0_ppm=float(b0_ppm),
                    peaks=peaks or [SpectralPeakDefinition()],
                    rotation_deg=tuple(item.get("rotation_deg", (0.0, 0.0, 0.0))),
                    kpl_s_inv=(
                        None
                        if item.get("kpl_s_inv") is None
                        else float(item["kpl_s_inv"])
                    ),
                    replace_underlying=bool(item.get("replace_underlying", False)),
                    sector_angle_deg=(
                        None
                        if item.get("sector_angle_deg") is None
                        else tuple(float(v) for v in item["sector_angle_deg"])
                    ),
                    diffusion=ShapeDiffusionDefinition.from_dict(item.get("diffusion")),
                    flow=ShapeFlowDefinition.from_dict(item.get("flow")),
                    dce=ShapeDceDefinition.from_dict(item.get("dce")),
                )
            )
        return cls(
            name=str(data.get("name", "Designed spectral phantom")),
            temperature_k=float(data.get("temperature_k", 310.15)),
            isotope_enrichment=float(data.get("isotope_enrichment", 1.0)),
            shape=tuple(int(value) for value in data.get("shape", (128, 128, 128))),
            fov_m=tuple(
                float(value) for value in data.get("fov_m", (0.22, 0.22, 0.22))
            ),
            field_strength_t=float(
                data.get("field_strength_t", legacy_field_strength_t)
            ),
            nucleus=(
                None
                if data.get("nucleus") is None and "nucleus" in data
                else str(data.get("nucleus", legacy_nucleus))
            ),
            spectral_reference_ppm=float(data.get("spectral_reference_ppm", 0.0)),
            spectral_window_center_ppm=(
                None
                if data.get("spectral_window_center_ppm") is None
                else float(data["spectral_window_center_ppm"])
            ),
            spectral_bandwidth_ppm=float(data.get("spectral_bandwidth_ppm", 20.0)),
            spectral_points=int(data.get("spectral_points", 1024)),
            # Preserve the voxel-centre rasterization used by designs saved
            # before supersampling metadata existed. New designs use the
            # dataclass default above and therefore start with it enabled.
            supersampling_enabled=bool(data.get("supersampling_enabled", False)),
            supersampling_factor=int(data.get("supersampling_factor", 4)),
            shapes=shapes,
            b0_inhomogeneity_mode=str(data.get("b0_inhomogeneity_mode", "none")),
            b0_inhomogeneity_ppm=float(data.get("b0_inhomogeneity_ppm", 0.0)),
            b0_inhomogeneity_center=tuple(
                float(value)
                for value in data.get("b0_inhomogeneity_center", (0.5, 0.5, 0.5))
            ),
            dynamic_enabled=bool(data.get("dynamic_enabled", False)),
            pyruvate_peak_name=str(data.get("pyruvate_peak_name", "Pyruvate")),
            lactate_peak_name=str(data.get("lactate_peak_name", "Lactate")),
            default_kpl_s_inv=float(data.get("default_kpl_s_inv", 0.0)),
            kinetic_regions=[
                KineticRegionDefinition(
                    name=item["name"],
                    kind=item.get("kind", "ellipsoid"),
                    center=tuple(item.get("center", (0.5, 0.5, 0.5))),
                    size=tuple(item.get("size", (0.5, 0.5, 0.5))),
                    kpl_s_inv=float(item.get("kpl_s_inv", 0.0)),
                )
                for item in data.get("kinetic_regions", [])
            ],
            pyruvate_inflow_curve=(
                None
                if data.get("pyruvate_inflow_curve") is None
                else TimeCurve.from_dict(data["pyruvate_inflow_curve"])
            ),
            pyruvate_inflow_polarization_curve=(
                None
                if data.get("pyruvate_inflow_polarization_curve") is None
                else TimeCurve.from_dict(data["pyruvate_inflow_polarization_curve"])
            ),
            conversion_start_s=float(data.get("conversion_start_s", 0.0)),
            kinetics_time_offset_s=float(data.get("kinetics_time_offset_s", 0.0)),
            simulation_fov_m=(
                None
                if data.get("simulation_fov_m") is None
                else tuple(float(value) for value in data["simulation_fov_m"])
            ),
            simulation_offset_m=tuple(
                float(value)
                for value in data.get("simulation_offset_m", (0.0, 0.0, 0.0))
            ),
            simulation_ppm_range=(
                None
                if data.get("simulation_ppm_range") is None
                else tuple(float(value) for value in data["simulation_ppm_range"])
            ),
            barrier_transmission_prob=float(data.get("barrier_transmission_prob", 0.0)),
            barrier_permeability_m_s=(
                None
                if data.get("barrier_permeability_m_s") is None
                else float(data["barrier_permeability_m_s"])
            ),
            flow_boundary_mode=str(data.get("flow_boundary_mode", "periodic")),
            flow_pulsatility_curve=(
                None
                if data.get("flow_pulsatility_curve") is None
                else TimeCurve.from_dict(data["flow_pulsatility_curve"])
            ),
            flow_fluid_t1_s=float(data.get("flow_fluid_t1_s", 1.65)),
            flow_fluid_t2_s=float(data.get("flow_fluid_t2_s", 0.15)),
            flow_fluid_df_hz=float(data.get("flow_fluid_df_hz", 0.0)),
            breathing_enabled=bool(data.get("breathing_enabled", False)),
            breathing_rate_hz=float(data.get("breathing_rate_hz", 0.25)),
            breathing_amplitude_m=tuple(
                float(v) for v in data.get("breathing_amplitude_m", (0.0, 0.0, 0.0))
            ),
            breathing_phase_rad=float(data.get("breathing_phase_rad", 0.0)),
            dce_enabled=bool(data.get("dce_enabled", False)),
            dce_agent=str(data.get("dce_agent", "gd_dota")),
            dce_r1_mm_s_inv=float(data.get("dce_r1_mm_s_inv", 3.0)),
            dce_r2_mm_s_inv=float(data.get("dce_r2_mm_s_inv", 4.0)),
            dce_aif_curve=(
                None
                if data.get("dce_aif_curve") is None
                else TimeCurve.from_dict(data["dce_aif_curve"])
            ),
            dce_bolus_arrival_s=float(data.get("dce_bolus_arrival_s", 10.0)),
            dce_bolus_duration_s=float(data.get("dce_bolus_duration_s", 15.0)),
            dce_peak_conc_mm=float(data.get("dce_peak_conc_mm", 4.0)),
            dce_duration_s=float(data.get("dce_duration_s", 180.0)),
            dce_step_s=float(data.get("dce_step_s", 0.5)),
        )

    @classmethod
    def from_phantom(cls, phantom: SpectralPhantom) -> "PhantomDesign":
        data = phantom.metadata.get("phantom_design")
        if data is None:
            raise ValueError(
                "spectral phantom does not contain editable shape metadata"
            )
        return cls.from_dict(
            data,
            legacy_field_strength_t=phantom.field_strength,
            legacy_nucleus=phantom.nucleus,
        )
