"""Serializable shape-based spectral phantom designs."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Dict, List, Optional, Tuple
import warnings

import numpy as np

from .spectral_phantom import ChemicalSpecies, SpectralPhantom
from .dynamic_phantom import (
    DynamicSpectralPhantom,
    KineticRegionDefinition,
    PyruvateInflow,
    TimeCurve,
)
from .units import NUCLEUS_GAMMA_HZ_PER_T, hz_to_ppm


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
                        mask[:, :, iz] = (
                            (l0 * inv_half[0]) ** 2 + (l1 * inv_half[1]) ** 2 <= 1.0
                        ) & (np.abs(l2) <= half_size[2])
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
                inside_xy = xy_max <= 1.0
                xy_cov[inside_xy] = 1.0
                boundary_xy = (~inside_xy) & (xy_min <= 1.0)
                bi, bj = np.nonzero(boundary_xy)
                if bi.size:
                    bx = wx_1d[bi]
                    by = wy_1d[bj]
                    counts = np.zeros(bi.size, dtype=np.int32)
                    for dwx in world_deltas[0]:
                        rx2 = ((bx + dwx) * inv_half[0]) ** 2
                        for dwy in world_deltas[1]:
                            counts += (rx2 + ((by + dwy) * inv_half[1]) ** 2) <= 1.0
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
                inside_all = ((u0 + du[0]) ** 2 + (u1 + du[1]) ** 2 <= 1.0) & (
                    a2 <= half_size[2] - dl[2]
                )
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
                        counts += (
                            (bl0 * inv_half[0]) ** 2 + (bl1 * inv_half[1]) ** 2 <= 1.0
                        ) & (np.abs(bl2) <= half_size[2])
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
            included_peaks = [peak for peak in item.peaks if self.includes_peak(peak)]
            if not included_peaks:
                continue
            region_float = (
                region if region.dtype == np.float64 else region.astype(np.float64)
            )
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
                    concentration_maps[component_name] = region_float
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
                region = self.rasterize_mask(item)
                for peak in item.peaks:
                    if peak.name in maps:
                        spin_density_maps[peak.name] += (
                            region.astype(float) * peak.amplitude
                        )
                        maps[peak.name] += (
                            region.astype(float)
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
                metadata={
                    "phantom_design": self.to_dict(),
                    "temperature_k": self.temperature_k,
                    "isotope_enrichment": self.isotope_enrichment,
                },
            )
        if not species:
            raise ValueError("no peak lies inside the simulated ppm range")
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
            metadata={
                "phantom_design": self.to_dict(),
                "temperature_k": self.temperature_k,
                "isotope_enrichment": self.isotope_enrichment,
            },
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
