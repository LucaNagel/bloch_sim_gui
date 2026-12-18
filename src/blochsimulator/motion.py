"""Spatial spin motion models for Lagrangian moving-spin sequence simulation.

Provides backend-neutral, serializable motion specifications consumed by both
the strict Float64 CPU moving-spin oracle (``bloch_moving_cpu.c``) and the
native Apple Silicon Metal GPU kernel (``bloch_moving_metal.m``):

* :class:`VelocityFieldMotion` — constant plug flow, analytic Poiseuille
  laminar tube flow, or arbitrary 3D voxelized velocity fields with optional
  pulsatility and periodic/absorbing/reflective boundaries.
* :class:`DiffusionMotion` — isotropic (scalar or spatial 3D map) Brownian
  motion with exact correlated Wiener-integral gradient phase and optional
  compartment-boundary restriction.
* :class:`BreathingMotion` — smooth periodic displacement field with optional
  spatial Gaussian envelope (matching ``MousePerfusionPhantom``).
* :class:`VascularPerfusionMotion` — directed vascular-graph centerline
  advection, bolus particle birth (stratified inverse-CDF with exact dose
  conservation), organ capillary extravasation, tissue metabolism, and venous
  return / recirculation.
* :class:`CompositeMotion` — combines multiple motion components cleanly.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Optional, Sequence, Tuple, Union

import numpy as np

from .dynamic_phantom import TimeCurve

# Motion capability bitmask flags (must match bloch_moving.h)
MOTION_FLAG_VELOCITY = 1 << 0
MOTION_FLAG_DIFFUSION = 1 << 1
MOTION_FLAG_BREATHING = 1 << 2
MOTION_FLAG_VASCULAR = 1 << 3

# Boundary modes (must match bloch_moving.h)
BOUNDARY_OPEN = 0
BOUNDARY_PERIODIC = 1
BOUNDARY_ABSORB = 2
BOUNDARY_REFLECT = 3

BOUNDARY_MODE_TO_CODE = {
    "open": BOUNDARY_OPEN,
    "periodic": BOUNDARY_PERIODIC,
    "absorb": BOUNDARY_ABSORB,
    "reflect": BOUNDARY_REFLECT,
}

# Particle compartments (must match bloch_moving.h)
PARTICLE_UNBORN = 0
PARTICLE_VESSEL = 1
PARTICLE_CAPILLARY = 2
PARTICLE_TISSUE = 3
PARTICLE_EXITED = 4
PARTICLE_STATIC = 5


@dataclass(frozen=True)
class MovingSpinConfig:
    """Execution settings for moving-spin Lagrangian simulations."""

    motion_timestep_s: float = 1e-3
    seed: int = 42
    return_particle_snapshots: bool = False
    splat_mode: str = "nearest"
    num_particles: Optional[int] = None

    def __post_init__(self) -> None:
        dt = float(self.motion_timestep_s)
        if not np.isfinite(dt) or dt <= 0.0:
            raise ValueError("motion_timestep_s must be finite and positive")
        object.__setattr__(self, "motion_timestep_s", dt)
        object.__setattr__(self, "seed", int(self.seed) & 0xFFFFFFFF)
        mode = str(self.splat_mode).strip().lower()
        if mode not in {"nearest", "trilinear"}:
            raise ValueError("splat_mode must be 'nearest' or 'trilinear'")
        object.__setattr__(self, "splat_mode", mode)
        if self.num_particles is not None:
            n = int(self.num_particles)
            if n <= 0:
                raise ValueError("num_particles must be a positive integer")
            object.__setattr__(self, "num_particles", n)


@dataclass(frozen=True)
class ParticleSnapshot:
    """Raw Lagrangian particle states captured at checkpoints or sequence end."""

    times_s: np.ndarray
    positions_m: np.ndarray  # (n_snaps, n_particles, 3)
    magnetization: np.ndarray  # (n_snaps, n_pools, n_particles, 3)
    concentration: Optional[np.ndarray]  # (n_snaps, n_pools, n_particles) or None
    compartment: np.ndarray  # (n_snaps, n_particles) int32
    weights: np.ndarray  # (n_particles,) float64


@dataclass(frozen=True)
class VelocityFieldMotion:
    """Bulk / laminar / 3D-gridded deterministic spin velocity field."""

    constant_velocity_m_s: Optional[Tuple[float, float, float]] = None
    velocity_map_m_s: Optional[np.ndarray] = None
    poiseuille_axis: Optional[int] = None
    poiseuille_center_m: Tuple[float, float] = (0.0, 0.0)
    poiseuille_radius_m: float = 0.0
    poiseuille_vmax_m_s: float = 0.0
    pulsatility_curve: Optional[TimeCurve] = None
    boundary_mode: str = "periodic"
    bounds_min_m: Optional[Tuple[float, float, float]] = None
    bounds_max_m: Optional[Tuple[float, float, float]] = None

    def __post_init__(self) -> None:
        if self.constant_velocity_m_s is not None:
            vel = tuple(float(v) for v in self.constant_velocity_m_s)
            if len(vel) != 3 or not np.all(np.isfinite(vel)):
                raise ValueError(
                    "constant_velocity_m_s requires three finite values (vx, vy, vz)"
                )
            object.__setattr__(self, "constant_velocity_m_s", vel)

        if self.velocity_map_m_s is not None:
            vmap = np.ascontiguousarray(self.velocity_map_m_s, dtype=np.float64)
            if vmap.ndim not in (2, 3, 4) or vmap.shape[-1] != 3:
                raise ValueError("velocity_map_m_s must have shape (*phantom_shape, 3)")
            if not np.all(np.isfinite(vmap)):
                raise ValueError("velocity_map_m_s must be finite")
            vmap.setflags(write=False)
            object.__setattr__(self, "velocity_map_m_s", vmap)

        if self.poiseuille_axis is not None:
            axis = int(self.poiseuille_axis)
            if axis not in (0, 1, 2):
                raise ValueError("poiseuille_axis must be 0 (x), 1 (y), or 2 (z)")
            object.__setattr__(self, "poiseuille_axis", axis)
            center = tuple(float(c) for c in self.poiseuille_center_m)
            if len(center) != 2 or not np.all(np.isfinite(center)):
                raise ValueError("poiseuille_center_m requires two finite values")
            object.__setattr__(self, "poiseuille_center_m", center)
            rad = float(self.poiseuille_radius_m)
            vmax = float(self.poiseuille_vmax_m_s)
            if not np.isfinite(rad) or rad <= 0.0:
                raise ValueError("poiseuille_radius_m must be finite and positive")
            if not np.isfinite(vmax):
                raise ValueError("poiseuille_vmax_m_s must be finite")
            object.__setattr__(self, "poiseuille_radius_m", rad)
            object.__setattr__(self, "poiseuille_vmax_m_s", vmax)

        bmode = str(self.boundary_mode).strip().lower()
        if bmode not in BOUNDARY_MODE_TO_CODE:
            accepted = ", ".join(repr(k) for k in BOUNDARY_MODE_TO_CODE)
            raise ValueError(f"boundary_mode must be one of {accepted}, got {bmode!r}")
        object.__setattr__(self, "boundary_mode", bmode)

        for name in ("bounds_min_m", "bounds_max_m"):
            val = getattr(self, name)
            if val is not None:
                tup = tuple(float(v) for v in val)
                if len(tup) != 3 or not np.all(np.isfinite(tup)):
                    raise ValueError(f"{name} requires three finite values")
                object.__setattr__(self, name, tup)

        if self.bounds_min_m is not None and self.bounds_max_m is not None:
            if any(lo >= hi for lo, hi in zip(self.bounds_min_m, self.bounds_max_m)):
                raise ValueError("bounds_min_m must be strictly less than bounds_max_m")

    @property
    def boundary_code(self) -> int:
        return BOUNDARY_MODE_TO_CODE[self.boundary_mode]

    @property
    def has_nonzero_motion(self) -> bool:
        if self.constant_velocity_m_s is not None and any(
            v != 0.0 for v in self.constant_velocity_m_s
        ):
            return True
        if self.velocity_map_m_s is not None and np.any(self.velocity_map_m_s != 0.0):
            return True
        if self.poiseuille_axis is not None and self.poiseuille_vmax_m_s != 0.0:
            return True
        return False


@dataclass(frozen=True)
class DiffusionMotion:
    """Isotropic Brownian spin diffusion with optional barrier restriction."""

    diffusivity_m2_s: Union[float, np.ndarray]
    restricted_mask: Optional[np.ndarray] = None

    def __post_init__(self) -> None:
        if isinstance(self.diffusivity_m2_s, np.ndarray):
            dmap = np.ascontiguousarray(self.diffusivity_m2_s, dtype=np.float64)
            if not np.all(np.isfinite(dmap)) or np.any(dmap < 0.0):
                raise ValueError("diffusivity map must be finite and non-negative")
            dmap.setflags(write=False)
            object.__setattr__(self, "diffusivity_m2_s", dmap)
        else:
            val = float(self.diffusivity_m2_s)
            if not np.isfinite(val) or val < 0.0:
                raise ValueError("diffusivity_m2_s must be finite and non-negative")
            object.__setattr__(self, "diffusivity_m2_s", val)

        if self.restricted_mask is not None:
            rmask = np.ascontiguousarray(self.restricted_mask, dtype=np.int32)
            rmask.setflags(write=False)
            object.__setattr__(self, "restricted_mask", rmask)

    @property
    def is_spatial(self) -> bool:
        return isinstance(self.diffusivity_m2_s, np.ndarray)

    @property
    def scalar_diffusivity(self) -> float:
        if isinstance(self.diffusivity_m2_s, np.ndarray):
            return 0.0
        return float(self.diffusivity_m2_s)


@dataclass(frozen=True)
class BreathingMotion:
    """Smooth periodic respiratory deformation field.

    Computes displacement
    ``u(r, t) = amplitude_m * sin(2*pi*rate_hz*t + phase_rad) * env(r)``
    where ``env(r) = exp(-((r[axis] - center) / sigma)^2)`` if ``envelope_sigma_m``
    is provided, otherwise ``1.0``.
    """

    rate_hz: float = 1.2
    amplitude_m: Tuple[float, float, float] = (0.0, 0.0, 1e-3)
    phase_rad: float = 0.0
    envelope_axis: int = 2
    envelope_center_m: float = 0.0
    envelope_sigma_m: Optional[float] = None

    def __post_init__(self) -> None:
        rate = float(self.rate_hz)
        if not np.isfinite(rate) or rate < 0.0:
            raise ValueError("rate_hz must be finite and non-negative")
        object.__setattr__(self, "rate_hz", rate)
        amp = tuple(float(a) for a in self.amplitude_m)
        if len(amp) != 3 or not np.all(np.isfinite(amp)):
            raise ValueError("amplitude_m requires three finite values (ax, ay, az)")
        object.__setattr__(self, "amplitude_m", amp)
        phase = float(self.phase_rad)
        if not np.isfinite(phase):
            raise ValueError("phase_rad must be finite")
        object.__setattr__(self, "phase_rad", phase)
        axis = int(self.envelope_axis)
        if axis not in (0, 1, 2):
            raise ValueError("envelope_axis must be 0, 1, or 2")
        object.__setattr__(self, "envelope_axis", axis)
        center = float(self.envelope_center_m)
        if not np.isfinite(center):
            raise ValueError("envelope_center_m must be finite")
        object.__setattr__(self, "envelope_center_m", center)
        if self.envelope_sigma_m is not None:
            sigma = float(self.envelope_sigma_m)
            if not np.isfinite(sigma) or sigma <= 0.0:
                raise ValueError("envelope_sigma_m must be finite and positive")
            object.__setattr__(self, "envelope_sigma_m", sigma)

    def displacement_at(self, positions_m: np.ndarray, time_s: float) -> np.ndarray:
        """Evaluate respiratory displacement vector (m) at ``positions_m`` and ``time_s``."""
        pos = np.asarray(positions_m, dtype=np.float64)
        s = np.sin(2.0 * np.pi * self.rate_hz * float(time_s) + self.phase_rad)
        if self.envelope_sigma_m is not None:
            coord = pos[..., self.envelope_axis]
            env = np.exp(
                -(((coord - self.envelope_center_m) / self.envelope_sigma_m) ** 2)
            )
            scale = s * env[..., None]
        else:
            scale = s
        return scale * np.asarray(self.amplitude_m, dtype=np.float64)


@dataclass(frozen=True)
class VascularPerfusionMotion:
    """Compiled vascular-graph & organ capillary perfusion transport model.

    Arrays use flat C-contiguous layouts matching ``bloch_moving.h`` so both
    the CPU Float64 oracle and Metal GPU kernel execute the exact same graph.
    """

    # Polyline segments of all vascular edges
    seg_p0: np.ndarray  # (n_segs, 3) float64
    seg_dir: np.ndarray  # (n_segs, 3) float64 unit tangent
    seg_len_m: np.ndarray  # (n_segs,) float64
    seg_cum_s_m: np.ndarray  # (n_segs,) float64

    # Directed vascular edges
    edge_seg_offset: np.ndarray  # (n_edges,) int32
    edge_seg_count: np.ndarray  # (n_edges,) int32
    edge_dst_node: np.ndarray  # (n_edges,) int32
    edge_kind: np.ndarray  # (n_edges,) int32 (0=arterial, 1=venous)
    edge_total_len_m: np.ndarray  # (n_edges,) float64
    edge_radius_m: np.ndarray  # (n_edges,) float64
    edge_mean_vel_m_s: np.ndarray  # (n_edges,) float64
    edge_profile_exp: np.ndarray  # (n_edges,) float64 (0=plug, 2=Poiseuille)
    edge_names: Tuple[str, ...] = ()

    # Vascular graph nodes (junctions, injection site, organ capillary beds)
    node_out_offset: np.ndarray = field(
        default_factory=lambda: np.zeros(0, dtype=np.int32)
    )
    node_out_count: np.ndarray = field(
        default_factory=lambda: np.zeros(0, dtype=np.int32)
    )
    node_organ_id: np.ndarray = field(
        default_factory=lambda: np.zeros(0, dtype=np.int32)
    )
    node_pos_m: np.ndarray = field(
        default_factory=lambda: np.zeros((0, 3), dtype=np.float64)
    )
    node_capillary_mtt_s: np.ndarray = field(
        default_factory=lambda: np.zeros(0, dtype=np.float64)
    )
    node_extrav_rate_s_inv: np.ndarray = field(
        default_factory=lambda: np.zeros(0, dtype=np.float64)
    )
    node_washout_rate_s_inv: np.ndarray = field(
        default_factory=lambda: np.zeros(0, dtype=np.float64)
    )
    node_names: Tuple[str, ...] = ()

    # CSR outgoing edge routing table per node
    out_edges: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.int32))
    out_cdf: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.float64))

    # Organ capillary voxel tables (CSR per organ_id)
    organ_voxel_offset: np.ndarray = field(
        default_factory=lambda: np.zeros(0, dtype=np.int32)
    )
    organ_voxel_count: np.ndarray = field(
        default_factory=lambda: np.zeros(0, dtype=np.int32)
    )
    organ_voxel_pos_m: np.ndarray = field(
        default_factory=lambda: np.zeros((0, 3), dtype=np.float64)
    )
    organ_voxel_cdf: np.ndarray = field(
        default_factory=lambda: np.zeros(0, dtype=np.float64)
    )
    organ_names: Tuple[str, ...] = ()

    # Injection bolus specification
    injection_node_idx: int = 0
    injection_edge_idx: int = 0
    rate_curve_s_inv: Optional[TimeCurve] = None
    polarization_curve: Optional[TimeCurve] = None
    injection_amount_mol: float = 0.0
    velocity_profile: str = "poiseuille"
    recirculation: bool = True
    num_particles: int = 200_000
    include_stationary_tissue: bool = False
    timeline_offset_s: float = 0.0

    def __post_init__(self) -> None:
        prof = str(self.velocity_profile).strip().lower()
        if prof not in {"plug", "poiseuille"}:
            raise ValueError("velocity_profile must be 'plug' or 'poiseuille'")
        object.__setattr__(self, "velocity_profile", prof)
        if int(self.num_particles) <= 0:
            raise ValueError("num_particles must be positive")
        object.__setattr__(self, "num_particles", int(self.num_particles))

    def seed_bolus_particles(
        self,
        num_particles: Optional[int] = None,
        *,
        seed: int = 42,
        duration_s: Optional[float] = None,
        voxel_volume_m3: float = 1.0,
    ) -> Dict[str, np.ndarray]:
        """Deterministically seed Lagrangian bolus particles via stratified inverse-CDF.

        Guarantees exact dose conservation: the sum of particle weights over
        particles born before ``t`` matches ``integral(rate_curve, 0, t)``.
        """
        n = int(self.num_particles if num_particles is None else num_particles)
        if n <= 0:
            raise ValueError("num_particles must be positive")

        rng = np.random.default_rng(int(seed) ^ 0xA5A55A5A)

        if self.rate_curve_s_inv is None:
            birth_times = np.zeros(n, dtype=np.float64)
            total_dose = float(self.injection_amount_mol)
            if total_dose <= 0.0:
                total_dose = 1.0
        else:
            curve = self.rate_curve_s_inv.shifted(self.timeline_offset_s)
            times = np.asarray(curve.times_s, dtype=np.float64)
            vals = np.asarray(curve.values, dtype=np.float64)
            if times.size < 2:
                birth_times = np.full(n, float(times[0]), dtype=np.float64)
                total_dose = float(self.injection_amount_mol)
            else:
                # Exact piecewise-linear or step CDF over knot intervals
                dt_seg = np.diff(times)
                if curve.interpolation == "step":
                    seg_area = vals[:-1] * dt_seg
                else:
                    seg_area = 0.5 * (vals[:-1] + vals[1:]) * dt_seg
                seg_area = np.maximum(seg_area, 0.0)
                cum_area = np.concatenate(([0.0], np.cumsum(seg_area)))
                total_dose = float(cum_area[-1])
                if total_dose <= 0.0:
                    birth_times = np.full(n, float(times[0]), dtype=np.float64)
                else:
                    # Stratified quantiles in (0, 1) for low-discrepancy dose matching
                    u = (np.arange(n, dtype=np.float64) + 0.5) / float(n)
                    target = u * total_dose
                    idx = np.clip(
                        np.searchsorted(cum_area, target, side="right") - 1,
                        0,
                        dt_seg.size - 1,
                    )
                    rem = np.maximum(target - cum_area[idx], 0.0)
                    t0 = times[idx]
                    h = dt_seg[idx]
                    v0 = vals[idx]
                    if curve.interpolation == "step":
                        frac = np.where(seg_area[idx] > 0.0, rem / seg_area[idx], 0.0)
                        birth_times = t0 + np.clip(frac, 0.0, 1.0) * h
                    else:
                        v1 = vals[idx + 1]
                        dv = v1 - v0
                        # Solve v0*tau + 0.5*(dv/h)*tau^2 = rem for tau in [0, h]
                        slope = np.where(h > 0.0, dv / h, 0.0)
                        linear_mask = np.abs(slope) <= 1e-15 * np.maximum(
                            1.0, np.abs(v0)
                        )
                        tau = np.zeros(n, dtype=np.float64)
                        lin_v = np.where(v0 > 0.0, v0, 1.0)
                        tau[linear_mask] = np.where(
                            v0[linear_mask] > 0.0,
                            rem[linear_mask] / lin_v[linear_mask],
                            0.0,
                        )
                        q_mask = ~linear_mask
                        if np.any(q_mask):
                            a = 0.5 * slope[q_mask]
                            b = v0[q_mask]
                            c = -rem[q_mask]
                            disc = np.maximum(b * b - 4.0 * a * c, 0.0)
                            # Numerically stable positive root
                            sqrt_d = np.sqrt(disc)
                            tau_q = np.where(
                                b >= 0.0,
                                (2.0 * rem[q_mask]) / np.maximum(b + sqrt_d, 1e-30),
                                (-b + sqrt_d) / (2.0 * a),
                            )
                            tau[q_mask] = tau_q
                        birth_times = t0 + np.clip(tau, 0.0, h)

        # Permute birth order deterministically so chunks sample the whole bolus uniformly
        perm = rng.permutation(n)
        birth_times = np.ascontiguousarray(birth_times[perm], dtype=np.float64)

        if self.polarization_curve is not None:
            pol_curve = self.polarization_curve.shifted(self.timeline_offset_s)
            init_pol = np.ascontiguousarray(
                pol_curve.values_at(birth_times), dtype=np.float64
            )
        else:
            init_pol = np.ones(n, dtype=np.float64)

        # Each particle carries molar weight w_i (mol) divided by voxel volume when
        # expressing concentration in mol/m^3, OR molar weight directly so signal
        # units match the phantom's voxel_volume weighting.
        # In DynamicSpectralPhantom, concentration is in mol/m^3 (mM) and each voxel
        # contributes C_voxel * V_voxel (or C_voxel under signal_weighting='voxel').
        # Therefore particle concentration weight per voxel is (total_dose / n) / V_voxel.
        dose_per_particle_mol = total_dose / float(n)
        conc_per_particle = (
            dose_per_particle_mol / float(voxel_volume_m3)
            if voxel_volume_m3 > 0.0
            else dose_per_particle_mol
        )
        weights = np.full(n, conc_per_particle, dtype=np.float64)

        # Uniform area sampling over circular vessel cross-section: r/R = sqrt(U)
        radial_norm = np.sqrt(rng.uniform(0.0, 1.0, size=n)).astype(np.float64)
        azimuth = rng.uniform(0.0, 2.0 * np.pi, size=n).astype(np.float64)

        inj_edge = int(self.injection_edge_idx)
        seg0 = int(self.edge_seg_offset[inj_edge])
        start_pos = np.tile(self.seg_p0[seg0], (n, 1)).astype(np.float64)

        return {
            "positions_m": start_pos,
            "birth_time_s": birth_times,
            "init_polarization": init_pol,
            "weights": weights,
            "dose_per_particle_mol": np.float64(dose_per_particle_mol),
            "total_dose_mol": np.float64(total_dose),
            "edge_id": np.full(n, inj_edge, dtype=np.int32),
            "edge_s_m": np.zeros(n, dtype=np.float64),
            "radial_norm": radial_norm,
            "azimuth": azimuth,
            "compartment": np.full(n, PARTICLE_UNBORN, dtype=np.int32),
        }


@dataclass(frozen=True)
class CompositeMotion:
    """Combine multiple spatial motion models in one unified simulation."""

    velocity: Optional[VelocityFieldMotion] = None
    diffusion: Optional[DiffusionMotion] = None
    breathing: Optional[BreathingMotion] = None
    vascular: Optional[VascularPerfusionMotion] = None

    @property
    def flags(self) -> int:
        bits = 0
        if self.velocity is not None and self.velocity.has_nonzero_motion:
            bits |= MOTION_FLAG_VELOCITY
        if self.diffusion is not None:
            bits |= MOTION_FLAG_DIFFUSION
        if self.breathing is not None and any(
            a != 0.0 for a in self.breathing.amplitude_m
        ):
            bits |= MOTION_FLAG_BREATHING
        if self.vascular is not None:
            bits |= MOTION_FLAG_VASCULAR
        return bits

    @property
    def is_active(self) -> bool:
        return self.flags != 0


MotionSpec = Union[
    VelocityFieldMotion,
    DiffusionMotion,
    BreathingMotion,
    VascularPerfusionMotion,
    CompositeMotion,
]


def coerce_motion(motion: Optional[MotionSpec]) -> Optional[CompositeMotion]:
    """Normalize any single motion model or ``CompositeMotion`` into ``CompositeMotion``."""
    if motion is None:
        return None
    if isinstance(motion, CompositeMotion):
        return motion
    if isinstance(motion, VelocityFieldMotion):
        return CompositeMotion(velocity=motion)
    if isinstance(motion, DiffusionMotion):
        return CompositeMotion(diffusion=motion)
    if isinstance(motion, BreathingMotion):
        return CompositeMotion(breathing=motion)
    if isinstance(motion, VascularPerfusionMotion):
        return CompositeMotion(vascular=motion)
    raise TypeError(
        "motion must be VelocityFieldMotion, DiffusionMotion, BreathingMotion, "
        f"VascularPerfusionMotion, or CompositeMotion, got {type(motion)}"
    )
