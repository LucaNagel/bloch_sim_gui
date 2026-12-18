"""Default phantoms for the moving-spin engine: diffusion and perfusion.

``make_diffusion_phantom``
    Water cylinder with vials of different, isotropic ADC and one
    anisotropic (fibre-like) vial. Diffusion is modelled by
    :class:`~blochsimulator.motion.DiffusionMotion` with a per-voxel
    tensor map, so the DTI fit of the diffusion EPI recovers the eigenvalues
    and the principal direction.

``make_perfusion_flow_phantom``
    Circulating flow phantom for arterial spin labelling: fluid is pumped
    upward (+z) through a cylindrical perfusion chamber of porous gel split
    into four sectors of different fluid (blood) volume fraction and returns
    downward through a tube beside it. Periodic boundaries along z close the
    loop; fluid that leaves the field of view re-enters fresh. Each voxel of
    the chamber holds stationary gel spins and flowing fluid spins
    (:class:`~blochsimulator.motion.HybridTissueBloodSpec`).

For plug flow at the pore velocity ``v`` with fluid fraction ``φ`` the
volumetric flux per area is ``q = φ v`` and the perfusion of an imaged slice
of thickness ``w`` is ``f = q / w``. FAIR measures (inversion efficiency α,
slab margin ``m`` beyond the slice on the inflow side, arrival delay
``Δt = m / v``)

    ΔM / M0 = 2 α φ clip((v TI - m) / w, 0, 1) exp(-TI / T1_fluid)

which equals the general kinetic model ``2 α f (TI - Δt) exp(-TI/T1b)``
(λ = 1) until the labelled fluid fills the slice.

The returned :class:`MotionPhantom` carries the static
:class:`~blochsimulator.phantom.Phantom` (also with ``phantom.motion`` set)
and the motion model for ``simulate_sequence(..., motion=...)``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Sequence

import numpy as np

from .motion import DiffusionMotion, HybridTissueBloodSpec, VelocityFieldMotion
from .phantom import Phantom

S_PER_MM2 = 1e6  # D[m²/s] * 1e6 = D[mm²/s]


@dataclass(frozen=True)
class PhantomRegion:
    name: str
    mask: np.ndarray
    properties: dict = field(default_factory=dict)


@dataclass
class MotionPhantom:
    phantom: Phantom
    motion: object
    regions: tuple
    description: str

    def region(self, name: str) -> PhantomRegion:
        for region in self.regions:
            if region.name == name:
                return region
        raise KeyError(name)


def _grid(shape, fov):
    axes = [(np.arange(n) - (n - 1) / 2.0) * (f / n) for n, f in zip(shape, fov)]
    return np.meshgrid(*axes, indexing="ij")


def _tensor_along(eigenvalues_m2_s, direction) -> np.ndarray:
    """Axially symmetric tensor with ``eigenvalues[0]`` along ``direction``."""
    e1 = np.asarray(direction, dtype=float)
    e1 = e1 / np.linalg.norm(e1)
    helper = (
        np.array([0.0, 0.0, 1.0]) if abs(e1[2]) < 0.9 else np.array([1.0, 0.0, 0.0])
    )
    e2 = np.cross(e1, helper)
    e2 /= np.linalg.norm(e2)
    e3 = np.cross(e1, e2)
    basis = np.stack((e1, e2, e3), axis=1)
    return basis @ np.diag(np.asarray(eigenvalues_m2_s, dtype=float)) @ basis.T


# ---------------------------------------------------------------------------
# Diffusion phantom
# ---------------------------------------------------------------------------

DEFAULT_VIAL_ADC_MM2_S = (0.3e-3, 0.6e-3, 0.9e-3, 1.2e-3, 1.5e-3, 1.8e-3)
DEFAULT_VIAL_T2_S = (0.10, 0.13, 0.16, 0.20, 0.25, 0.30)


def make_diffusion_phantom(
    *,
    shape: Sequence[int] = (48, 48),
    fov_m: Sequence[float] = (0.15, 0.15),
    cylinder_diameter_m: float = 0.13,
    background_adc_mm2_s: float = 2.0e-3,
    background_t1_s: float = 1.0,
    background_t2_s: float = 0.35,
    vial_adc_mm2_s: Sequence[float] = DEFAULT_VIAL_ADC_MM2_S,
    vial_t1_s: float = 1.0,
    vial_t2_s: Sequence[float] | None = None,
    vial_diameter_m: float = 0.028,
    vial_ring_radius_m: float = 0.04,
    anisotropic_eigenvalues_mm2_s: Sequence[float] | None = (1.7e-3, 0.3e-3, 0.3e-3),
    anisotropic_direction: Sequence[float] = (1.0, 0.0, 0.0),
    anisotropic_t2_s: float = 0.12,
) -> MotionPhantom:
    """Water cylinder with ADC vials and an optional anisotropic centre vial.

    The isotropic vials sit on a ring (counter-clockwise from +x) and span
    0.3–1.8 × 10⁻³ mm²/s by default, like polymer (PVP-type) solutions; the
    surrounding water has 2.0 × 10⁻³ mm²/s (about 20 °C). The centre vial is
    axially symmetric with its fast eigenvalue along
    ``anisotropic_direction`` (scanner x by default, FA ≈ 0.8). All
    compartments share T1; T2 differs moderately so TE does not erase any
    vial. Pass ``anisotropic_eigenvalues_mm2_s=None`` for an isotropic
    centre vial of background water.
    """
    shape = tuple(int(n) for n in shape)
    fov = tuple(float(f) for f in fov_m)
    if len(shape) != 2 or len(fov) != 2:
        raise ValueError("the diffusion phantom is 2D: shape and fov_m need two values")
    vial_adc = tuple(float(v) for v in vial_adc_mm2_s)
    if vial_t2_s is None:
        if len(vial_adc) == len(DEFAULT_VIAL_T2_S):
            vial_t2 = np.asarray(DEFAULT_VIAL_T2_S, dtype=float)
        else:
            vial_t2 = np.linspace(0.10, 0.30, max(1, len(vial_adc)), dtype=float)
    else:
        vial_t2 = np.broadcast_to(np.asarray(vial_t2_s, dtype=float), (len(vial_adc),))
    x, y = _grid(shape, fov)
    radius = np.hypot(x, y)

    cylinder = radius <= 0.5 * cylinder_diameter_m
    pd = np.where(cylinder, 1.0, 0.0)
    t1 = np.where(cylinder, background_t1_s, 1.0)
    t2 = np.where(cylinder, background_t2_s, 0.1)
    tensor = np.zeros((*shape, 3, 3), dtype=float)
    tensor[cylinder] = np.eye(3) * background_adc_mm2_s / S_PER_MM2

    regions = []
    background = cylinder.copy()
    for index, (adc, t2_value) in enumerate(zip(vial_adc, vial_t2)):
        angle = 2.0 * np.pi * index / len(vial_adc)
        cx = vial_ring_radius_m * np.cos(angle)
        cy = vial_ring_radius_m * np.sin(angle)
        mask = np.hypot(x - cx, y - cy) <= 0.5 * vial_diameter_m
        tensor[mask] = np.eye(3) * adc / S_PER_MM2
        t1[mask] = vial_t1_s
        t2[mask] = t2_value
        background &= ~mask
        regions.append(
            PhantomRegion(
                f"vial_{index + 1}",
                mask,
                {
                    "adc_mm2_s": adc,
                    "t1_s": vial_t1_s,
                    "t2_s": float(t2_value),
                    "center_m": (cx, cy),
                },
            )
        )
    centre = radius <= 0.5 * vial_diameter_m
    if anisotropic_eigenvalues_mm2_s is not None:
        eig = np.asarray(anisotropic_eigenvalues_mm2_s, dtype=float)
        tensor[centre] = _tensor_along(eig / S_PER_MM2, anisotropic_direction)
        t1[centre] = vial_t1_s
        t2[centre] = anisotropic_t2_s
        md = float(eig.mean())
        fa = float(np.sqrt(1.5) * np.linalg.norm(eig - md) / np.linalg.norm(eig))
        background &= ~centre
        regions.append(
            PhantomRegion(
                "anisotropic",
                centre,
                {
                    "eigenvalues_mm2_s": tuple(float(v) for v in eig),
                    "direction": tuple(float(v) for v in anisotropic_direction),
                    "adc_mm2_s": md,
                    "fractional_anisotropy": fa,
                    "t1_s": vial_t1_s,
                    "t2_s": anisotropic_t2_s,
                },
            )
        )
    regions.insert(
        0,
        PhantomRegion(
            "water",
            background,
            {
                "adc_mm2_s": background_adc_mm2_s,
                "t1_s": background_t1_s,
                "t2_s": background_t2_s,
            },
        ),
    )
    phantom = Phantom(
        shape=shape,
        fov=fov,
        pd_map=pd,
        t1_map=t1,
        t2_map=t2,
        b0_map=np.zeros(shape),
    )
    motion = DiffusionMotion(diffusion_tensor_m2_s=tensor)
    phantom.motion = motion
    return MotionPhantom(
        phantom=phantom,
        motion=motion,
        regions=tuple(regions),
        description=(
            "Diffusion phantom: water cylinder "
            f"({background_adc_mm2_s * 1e3:.1f}e-3 mm²/s) with "
            f"{len(vial_adc)} ADC vials "
            + ", ".join(f"{v * 1e3:.1f}" for v in vial_adc)
            + " e-3 mm²/s"
            + (
                " and an anisotropic centre vial"
                if anisotropic_eigenvalues_mm2_s is not None
                else ""
            )
        ),
    )


# ---------------------------------------------------------------------------
# Perfusion flow phantom
# ---------------------------------------------------------------------------

DEFAULT_SECTOR_FLUID_FRACTIONS = (0.03, 0.06, 0.09, 0.12)


def make_perfusion_flow_phantom(
    *,
    shape: Sequence[int] = (32, 32, 20),
    fov_m: Sequence[float] = (0.08, 0.08, 0.06),
    chamber_radius_m: float = 0.024,
    sector_fluid_fractions: Sequence[float] = DEFAULT_SECTOR_FLUID_FRACTIONS,
    pore_velocity_m_s: float = 6e-3,
    return_tube_center_m: Sequence[float] = (0.033, 0.0),
    return_tube_radius_m: float = 0.004,
    gel_t1_s: float = 1.4,
    gel_t2_s: float = 0.09,
    fluid_t1_s: float = 1.65,
    fluid_t2_s: float = 0.15,
) -> MotionPhantom:
    """Circulating ASL flow phantom with four perfusion sectors.

    The chamber is a vertical gel cylinder through the whole z field of
    view; its quadrants (counter-clockwise from +x/+y) hold the fluid
    fractions ``sector_fluid_fractions``. All fluid moves upward with the
    same pore velocity, so the sectors differ in perfusion ``q = φ v`` while
    the arrival delay is the same everywhere. The return tube carries the
    whole flux back down (velocity from flux conservation). Image a
    transverse (z) slice through the chamber; the FAIR labelling slab then
    sees fresh fluid from below the slice in the chamber and from above in
    the tube.
    """
    shape = tuple(int(n) for n in shape)
    fov = tuple(float(f) for f in fov_m)
    if len(shape) != 3 or len(fov) != 3:
        raise ValueError(
            "the perfusion phantom is 3D: shape and fov_m need three values"
        )
    fractions = tuple(float(v) for v in sector_fluid_fractions)
    if len(fractions) != 4:
        raise ValueError("sector_fluid_fractions needs four values (one per quadrant)")
    if any(not 0.0 <= value < 1.0 for value in fractions):
        raise ValueError("sector fluid fractions must lie in [0, 1)")
    x, y, z = _grid(shape, fov)
    voxel = min(f / n for f, n in zip(fov[:2], shape[:2]))
    radius = np.hypot(x, y)
    chamber = radius <= chamber_radius_m
    tx, ty = (float(v) for v in return_tube_center_m)
    tube_distance = np.hypot(x - tx, y - ty)
    tube = tube_distance <= return_tube_radius_m
    if np.any(chamber & tube):
        raise ValueError("the return tube overlaps the perfusion chamber")

    quadrant = (np.arctan2(y, x) % (2.0 * np.pi)) // (0.5 * np.pi)
    fluid_fraction = np.zeros(shape)
    regions = []
    for index, value in enumerate(fractions):
        mask = chamber & (quadrant == index)
        fluid_fraction[mask] = value
        regions.append(
            PhantomRegion(
                f"sector_{index + 1}",
                mask,
                {
                    "fluid_fraction": value,
                    "pore_velocity_m_s": float(pore_velocity_m_s),
                    "flux_m_s": value * float(pore_velocity_m_s),
                },
            )
        )
    fluid_fraction[tube] = 1.0

    # Flux conservation: what flows up through the chamber returns in the tube.
    voxel_area = (fov[0] / shape[0]) * (fov[1] / shape[1])
    up_flux = float(np.sum(fluid_fraction[..., 0][chamber[..., 0]])) * voxel_area
    tube_area = float(np.count_nonzero(tube[..., 0])) * voxel_area
    tube_velocity = up_flux * float(pore_velocity_m_s) / tube_area

    # Velocity also one voxel beyond each region so trilinear sampling does
    # not slow fluid spins near the walls.
    velocity = np.zeros((*shape, 3))
    velocity[radius <= chamber_radius_m + voxel, 2] = float(pore_velocity_m_s)
    velocity[tube_distance <= return_tube_radius_m + voxel, 2] = -tube_velocity
    regions.append(
        PhantomRegion(
            "return_tube",
            tube,
            {"fluid_fraction": 1.0, "velocity_m_s": -tube_velocity},
        )
    )

    pd = np.where(chamber | tube, 1.0, 0.0)
    t1 = np.where(tube, fluid_t1_s, gel_t1_s)
    t2 = np.where(tube, fluid_t2_s, gel_t2_s)
    phantom = Phantom(
        shape=shape,
        fov=fov,
        pd_map=pd,
        t1_map=t1,
        t2_map=t2,
        b0_map=np.zeros(shape),
    )
    motion = VelocityFieldMotion(
        velocity_map_m_s=velocity,
        boundary_mode="periodic",
        hybrid_blood=HybridTissueBloodSpec(
            blood_volume_fraction=fluid_fraction,
            blood_t1_s=fluid_t1_s,
            blood_t2_s=fluid_t2_s,
        ),
    )
    phantom.motion = motion
    return MotionPhantom(
        phantom=phantom,
        motion=motion,
        regions=tuple(regions),
        description=(
            "Circulating perfusion phantom: gel chamber with fluid fractions "
            + ", ".join(f"{v:.2f}" for v in fractions)
            + f" at {pore_velocity_m_s * 1e3:.1f} mm/s upward, return tube "
            f"{tube_velocity * 1e3:.1f} mm/s downward"
        ),
    )


def expected_fair_delta_m(
    fluid_fraction,
    *,
    pore_velocity_m_s: float,
    inversion_time_s: float,
    slice_thickness_m: float,
    slab_thickness_m: float,
    fluid_t1_s: float = 1.65,
    inversion_efficiency: float = 1.0,
):
    """Plug-flow FAIR signal ``ΔM / M0`` of a sector (see module docstring)."""
    margin = 0.5 * (float(slab_thickness_m) - float(slice_thickness_m))
    fill = np.clip(
        (abs(float(pore_velocity_m_s)) * float(inversion_time_s) - margin)
        / float(slice_thickness_m),
        0.0,
        1.0,
    )
    return (
        2.0
        * float(inversion_efficiency)
        * np.asarray(fluid_fraction, dtype=float)
        * fill
        * np.exp(-float(inversion_time_s) / float(fluid_t1_s))
    )


# ---------------------------------------------------------------------------
# Editable PhantomDesign templates (Diffusion / DTI, ASL Perfusion, 1H DCE, IVIM)
# ---------------------------------------------------------------------------


def _water_peak(t1_s: float, t2_s: float, amplitude: float = 1.0):
    from .phantom_design import SpectralPeakDefinition

    return [
        SpectralPeakDefinition(
            name="Water",
            amplitude=float(amplitude),
            frequency_ppm=0.0,
            t1_s=float(t1_s),
            t2_star_s=float(t2_s),
        )
    ]


def make_diffusion_phantom_design(
    *,
    shape: Sequence[int] = (48, 48, 1),
    fov_m: Sequence[float] = (0.15, 0.15, 0.02),
    field_strength_t: float = 3.0,
    cylinder_diameter_m: float = 0.13,
    background_adc_mm2_s: float = 2.0e-3,
    background_t1_s: float = 1.0,
    background_t2_s: float = 0.35,
    vial_adc_mm2_s: Sequence[float] = DEFAULT_VIAL_ADC_MM2_S,
    vial_t1_s: float = 1.0,
    vial_t2_s: Sequence[float] | None = None,
    vial_diameter_m: float = 0.028,
    vial_ring_radius_m: float = 0.04,
    anisotropic_eigenvalues_mm2_s: Sequence[float] | None = (1.7e-3, 0.3e-3, 0.3e-3),
    anisotropic_direction: Sequence[float] = (1.0, 0.0, 0.0),
    anisotropic_t2_s: float = 0.12,
    restricted_vials: bool = False,
):
    """Build an editable :class:`PhantomDesign` of the ADC/DTI vial phantom."""
    from .phantom_design import (
        PhantomDesign,
        ShapeDefinition,
        ShapeDiffusionDefinition,
    )

    shape3 = tuple(int(v) for v in shape)
    fov3 = tuple(float(v) for v in fov_m)
    if len(shape3) != 3 or len(fov3) != 3:
        raise ValueError("shape and fov_m must have three entries (x, y, z)")
    vial_adc = tuple(float(v) for v in vial_adc_mm2_s)
    if vial_t2_s is None:
        if len(vial_adc) == len(DEFAULT_VIAL_T2_S):
            vial_t2 = np.asarray(DEFAULT_VIAL_T2_S, dtype=float)
        else:
            vial_t2 = np.linspace(0.10, 0.30, max(1, len(vial_adc)), dtype=float)
    else:
        vial_t2 = np.broadcast_to(np.asarray(vial_t2_s, dtype=float), (len(vial_adc),))

    shapes = [
        ShapeDefinition(
            name="Water bath",
            kind="cylinder",
            center=(0.5, 0.5, 0.5),
            size=(
                cylinder_diameter_m / fov3[0],
                cylinder_diameter_m / fov3[1],
                1.0,
            ),
            t1_s=float(background_t1_s),
            peaks=_water_peak(background_t1_s, background_t2_s),
            replace_underlying=False,
            diffusion=ShapeDiffusionDefinition(
                mode="isotropic",
                adc_mm2_s=float(background_adc_mm2_s),
                restricted_compartment=bool(restricted_vials),
            ),
        )
    ]
    for index, (adc, t2_val) in enumerate(zip(vial_adc, vial_t2)):
        angle = 2.0 * np.pi * index / len(vial_adc)
        cx = 0.5 + (vial_ring_radius_m * np.cos(angle)) / fov3[0]
        cy = 0.5 + (vial_ring_radius_m * np.sin(angle)) / fov3[1]
        shapes.append(
            ShapeDefinition(
                name=f"Vial {index + 1} ({adc * 1e3:.1f}e-3)",
                kind="cylinder",
                center=(float(cx), float(cy), 0.5),
                size=(
                    vial_diameter_m / fov3[0],
                    vial_diameter_m / fov3[1],
                    1.0,
                ),
                t1_s=float(vial_t1_s),
                peaks=_water_peak(vial_t1_s, float(t2_val)),
                replace_underlying=True,
                diffusion=ShapeDiffusionDefinition(
                    mode="isotropic",
                    adc_mm2_s=float(adc),
                    restricted_compartment=bool(restricted_vials),
                ),
            )
        )
    if anisotropic_eigenvalues_mm2_s is not None:
        eig = tuple(float(v) for v in anisotropic_eigenvalues_mm2_s)
        direction = tuple(float(v) for v in anisotropic_direction)
        shapes.append(
            ShapeDefinition(
                name="Anisotropic fibre vial",
                kind="cylinder",
                center=(0.5, 0.5, 0.5),
                size=(
                    vial_diameter_m / fov3[0],
                    vial_diameter_m / fov3[1],
                    1.0,
                ),
                t1_s=float(vial_t1_s),
                peaks=_water_peak(vial_t1_s, float(anisotropic_t2_s)),
                replace_underlying=True,
                diffusion=ShapeDiffusionDefinition(
                    mode="anisotropic",
                    eigenvalues_mm2_s=eig,
                    principal_axis=direction,
                    axis_follows_shape_rotation=True,
                    restricted_compartment=bool(restricted_vials),
                ),
            )
        )
    return PhantomDesign(
        name="Diffusion ADC/DTI Vial Phantom",
        shape=shape3,
        fov_m=fov3,
        field_strength_t=float(field_strength_t),
        nucleus="H1",
        spectral_reference_ppm=4.7,
        spectral_window_center_ppm=4.7,
        spectral_bandwidth_ppm=5.0,
        spectral_points=257,
        supersampling_enabled=False,
        shapes=shapes,
        temperature_k=293.15,
    )


def make_perfusion_flow_phantom_design(
    *,
    shape: Sequence[int] = (32, 32, 20),
    fov_m: Sequence[float] = (0.08, 0.08, 0.06),
    field_strength_t: float = 3.0,
    chamber_radius_m: float = 0.024,
    sector_fluid_fractions: Sequence[float] = DEFAULT_SECTOR_FLUID_FRACTIONS,
    pore_velocity_m_s: float = 6e-3,
    return_tube_center_m: Sequence[float] = (0.033, 0.0),
    return_tube_radius_m: float = 0.004,
    gel_t1_s: float = 1.4,
    gel_t2_s: float = 0.09,
    fluid_t1_s: float = 1.65,
    fluid_t2_s: float = 0.15,
):
    """Build an editable :class:`PhantomDesign` of the circulating ASL flow phantom."""
    from .phantom_design import (
        PhantomDesign,
        ShapeDefinition,
        ShapeFlowDefinition,
    )

    shape3 = tuple(int(v) for v in shape)
    fov3 = tuple(float(v) for v in fov_m)
    fractions = tuple(float(v) for v in sector_fluid_fractions)
    if len(fractions) != 4:
        raise ValueError("sector_fluid_fractions needs four values")

    chamber_diam = 2.0 * float(chamber_radius_m)
    mean_fraction = float(np.mean(fractions))
    chamber_area = np.pi * float(chamber_radius_m) ** 2
    tube_area = np.pi * float(return_tube_radius_m) ** 2
    tube_velocity = mean_fraction * chamber_area * float(pore_velocity_m_s) / tube_area

    shapes = []
    for index, frac in enumerate(fractions):
        start_deg = float(index * 90.0)
        end_deg = float((index + 1) * 90.0)
        shapes.append(
            ShapeDefinition(
                name=f"Sector {index + 1} ({int(round(frac * 100))}% fluid)",
                kind="cylinder",
                center=(0.5, 0.5, 0.5),
                size=(chamber_diam / fov3[0], chamber_diam / fov3[1], 1.0),
                t1_s=float(gel_t1_s),
                peaks=_water_peak(gel_t1_s, gel_t2_s),
                replace_underlying=True,
                sector_angle_deg=(start_deg, end_deg),
                flow=ShapeFlowDefinition(
                    mode="plug_local_axis",
                    axial_speed_m_s=float(pore_velocity_m_s),
                    fluid_fraction=float(frac),
                ),
            )
        )
    tx, ty = (float(v) for v in return_tube_center_m)
    tube_diam = 2.0 * float(return_tube_radius_m)
    shapes.append(
        ShapeDefinition(
            name="Return tube",
            kind="cylinder",
            center=(0.5 + tx / fov3[0], 0.5 + ty / fov3[1], 0.5),
            size=(tube_diam / fov3[0], tube_diam / fov3[1], 1.0),
            t1_s=float(fluid_t1_s),
            peaks=_water_peak(fluid_t1_s, fluid_t2_s),
            replace_underlying=True,
            flow=ShapeFlowDefinition(
                mode="plug_local_axis",
                axial_speed_m_s=-float(tube_velocity),
                fluid_fraction=1.0,
            ),
        )
    )
    return PhantomDesign(
        name="Circulating Perfusion Phantom (ASL)",
        shape=shape3,
        fov_m=fov3,
        field_strength_t=float(field_strength_t),
        nucleus="H1",
        spectral_reference_ppm=4.7,
        spectral_window_center_ppm=4.7,
        spectral_bandwidth_ppm=5.0,
        spectral_points=257,
        supersampling_enabled=False,
        shapes=shapes,
        flow_boundary_mode="periodic",
        flow_fluid_t1_s=float(fluid_t1_s),
        flow_fluid_t2_s=float(fluid_t2_s),
        temperature_k=293.15,
    )


def make_dce_perfusion_phantom_design(
    *,
    shape: Sequence[int] = (32, 32, 8),
    fov_m: Sequence[float] = (0.12, 0.12, 0.04),
    field_strength_t: float = 3.0,
    dce_agent: str = "gd_dota",
    bolus_arrival_s: float = 8.0,
    bolus_duration_s: float = 14.0,
    peak_conc_mm: float = 4.0,
    duration_s: float = 120.0,
):
    """Build an editable 1H-DCE perfusion phantom (non-mouse, Extended Tofts)."""
    from .phantom_design import (
        PhantomDesign,
        ShapeDceDefinition,
        ShapeDefinition,
    )

    shape3 = tuple(int(v) for v in shape)
    fov3 = tuple(float(v) for v in fov_m)
    shapes = [
        ShapeDefinition(
            name="Background tissue",
            kind="cylinder",
            center=(0.5, 0.5, 0.5),
            size=(0.82, 0.82, 0.90),
            t1_s=1.20,
            peaks=_water_peak(1.20, 0.060),
            replace_underlying=False,
            dce=ShapeDceDefinition(mode="tofts", ktrans_min_inv=0.05, ve=0.12, vp=0.01),
        ),
        ShapeDefinition(
            name="Arterial vessel (AIF)",
            kind="cylinder",
            center=(0.50, 0.72, 0.5),
            size=(0.14, 0.14, 0.90),
            t1_s=1.65,
            peaks=_water_peak(1.65, 0.150),
            replace_underlying=True,
            dce=ShapeDceDefinition(mode="aif", arrival_delay_s=0.0),
        ),
        ShapeDefinition(
            name="Low perfusion (Ktrans 0.15)",
            kind="cylinder",
            center=(0.32, 0.42, 0.5),
            size=(0.20, 0.20, 0.90),
            t1_s=1.35,
            peaks=_water_peak(1.35, 0.080),
            replace_underlying=True,
            dce=ShapeDceDefinition(
                mode="tofts", ktrans_min_inv=0.15, ve=0.20, vp=0.02, arrival_delay_s=2.0
            ),
        ),
        ShapeDefinition(
            name="High perfusion (Ktrans 0.60)",
            kind="cylinder",
            center=(0.68, 0.42, 0.5),
            size=(0.20, 0.20, 0.90),
            t1_s=1.45,
            peaks=_water_peak(1.45, 0.090),
            replace_underlying=True,
            dce=ShapeDceDefinition(
                mode="tofts", ktrans_min_inv=0.60, ve=0.30, vp=0.06, arrival_delay_s=1.5
            ),
        ),
        ShapeDefinition(
            name="Static reference",
            kind="cylinder",
            center=(0.50, 0.25, 0.5),
            size=(0.16, 0.16, 0.90),
            t1_s=1.00,
            peaks=_water_peak(1.00, 0.080),
            replace_underlying=True,
            dce=ShapeDceDefinition(mode="none"),
        ),
    ]
    return PhantomDesign(
        name="1H DCE Perfusion Phantom (Tofts)",
        shape=shape3,
        fov_m=fov3,
        field_strength_t=float(field_strength_t),
        nucleus="H1",
        spectral_reference_ppm=4.7,
        spectral_window_center_ppm=4.7,
        spectral_bandwidth_ppm=5.0,
        spectral_points=257,
        supersampling_enabled=False,
        shapes=shapes,
        dce_enabled=True,
        dce_agent=str(dce_agent),
        dce_bolus_arrival_s=float(bolus_arrival_s),
        dce_bolus_duration_s=float(bolus_duration_s),
        dce_peak_conc_mm=float(peak_conc_mm),
        dce_duration_s=float(duration_s),
        dce_step_s=0.5,
        temperature_k=310.15,
    )


def make_ivim_barrier_phantom_design(
    *,
    shape: Sequence[int] = (32, 32, 1),
    fov_m: Sequence[float] = (0.14, 0.14, 0.02),
    field_strength_t: float = 3.0,
):
    """Build an editable IVIM + semi-permeable barrier diffusion phantom."""
    from .phantom_design import (
        PhantomDesign,
        ShapeDefinition,
        ShapeDiffusionDefinition,
    )

    shape3 = tuple(int(v) for v in shape)
    fov3 = tuple(float(v) for v in fov_m)
    shapes = [
        ShapeDefinition(
            name="Water bath",
            kind="cylinder",
            center=(0.5, 0.5, 0.5),
            size=(0.86, 0.86, 1.0),
            t1_s=1.2,
            peaks=_water_peak(1.2, 0.25),
            replace_underlying=False,
            diffusion=ShapeDiffusionDefinition(mode="isotropic", adc_mm2_s=2.0e-3),
        ),
        ShapeDefinition(
            name="Tissue (no IVIM)",
            kind="cylinder",
            center=(0.30, 0.50, 0.5),
            size=(0.24, 0.24, 1.0),
            t1_s=1.0,
            peaks=_water_peak(1.0, 0.10),
            replace_underlying=True,
            diffusion=ShapeDiffusionDefinition(
                mode="isotropic",
                adc_mm2_s=0.8e-3,
                ivim_fraction=0.0,
                restricted_compartment=True,
            ),
        ),
        ShapeDefinition(
            name="Perfused IVIM (f=15%)",
            kind="cylinder",
            center=(0.50, 0.68, 0.5),
            size=(0.24, 0.24, 1.0),
            t1_s=1.0,
            peaks=_water_peak(1.0, 0.10),
            replace_underlying=True,
            diffusion=ShapeDiffusionDefinition(
                mode="isotropic",
                adc_mm2_s=0.8e-3,
                ivim_fraction=0.15,
                ivim_pseudo_adc_mm2_s=15.0e-3,
                restricted_compartment=True,
            ),
        ),
        ShapeDefinition(
            name="High IVIM (f=30%)",
            kind="cylinder",
            center=(0.70, 0.50, 0.5),
            size=(0.24, 0.24, 1.0),
            t1_s=1.0,
            peaks=_water_peak(1.0, 0.10),
            replace_underlying=True,
            diffusion=ShapeDiffusionDefinition(
                mode="isotropic",
                adc_mm2_s=0.8e-3,
                ivim_fraction=0.30,
                ivim_pseudo_adc_mm2_s=20.0e-3,
                restricted_compartment=True,
            ),
        ),
    ]
    return PhantomDesign(
        name="IVIM & Restricted Diffusion Phantom",
        shape=shape3,
        fov_m=fov3,
        field_strength_t=float(field_strength_t),
        nucleus="H1",
        spectral_reference_ppm=4.7,
        spectral_window_center_ppm=4.7,
        spectral_bandwidth_ppm=5.0,
        spectral_points=257,
        supersampling_enabled=False,
        shapes=shapes,
        barrier_transmission_prob=0.0,
        temperature_k=310.15,
    )


PHANTOM_DESIGN_TEMPLATES = (
    (
        "diffusion_dti_vials",
        "Diffusion ADC / DTI Vials",
        "Water cylinder with 6 isotropic ADC vials (0.3–1.8e-3 mm²/s) and an anisotropic FA=0.8 fibre vial.",
        make_diffusion_phantom_design,
    ),
    (
        "perfusion_asl_chamber",
        "Circulating Perfusion Phantom (ASL)",
        "4-sector porous gel chamber (3–12% fluid fraction) with upward pore flow and flux-conserving return tube.",
        make_perfusion_flow_phantom_design,
    ),
    (
        "perfusion_dce_tofts",
        "1H DCE Perfusion Phantom (Tofts)",
        "Non-mouse 1H DCE phantom with arterial input vessel (AIF) and Extended Tofts compartments.",
        make_dce_perfusion_phantom_design,
    ),
    (
        "diffusion_ivim_barriers",
        "IVIM & Restricted Barriers Phantom",
        "Water bath with restricted compartments and graded IVIM pseudo-diffusion fractions (0%, 15%, 30%).",
        make_ivim_barrier_phantom_design,
    ),
)


def make_phantom_design_template(key: str, **kwargs):
    """Instantiate a built-in editable :class:`PhantomDesign` template by key."""
    for tpl_key, _, _, builder in PHANTOM_DESIGN_TEMPLATES:
        if tpl_key == key:
            return builder(**kwargs)
    known = ", ".join(k for k, _, _, _ in PHANTOM_DESIGN_TEMPLATES)
    raise KeyError(f"unknown phantom design template {key!r}; expected one of {known}")
