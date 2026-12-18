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
PARTICLE_FLOW = 6
PARTICLE_IVIM_PSEUDO = 7


def _voigt6_to_cholesky6(voigt: np.ndarray) -> np.ndarray:
    """Compute lower-triangular Cholesky factors ``[L00, L10, L11, L20, L21, L22]``
    from Voigt symmetric 3x3 diffusion tensors ``[Dxx, Dyy, Dzz, Dxy, Dxz, Dyz]``.

    Handles arbitrary symmetric positive semi-definite (including rank-1 and
    rank-2 degenerate) tensors in strict Float64 without NaNs.
    """
    dxx = voigt[..., 0]
    dyy = voigt[..., 1]
    dzz = voigt[..., 2]
    dxy = voigt[..., 3]
    dxz = voigt[..., 4]
    dyz = voigt[..., 5]

    trace_scale = np.sqrt(np.maximum(dxx + dyy + dzz, 0.0))
    eps = 1e-14 * np.maximum(trace_scale, 1e-12)

    l00 = np.sqrt(np.maximum(dxx, 0.0))
    safe_l00 = np.where(l00 > eps, l00, 1.0)
    l10 = np.where(l00 > eps, dxy / safe_l00, 0.0)
    l20 = np.where(l00 > eps, dxz / safe_l00, 0.0)

    l11 = np.sqrt(np.maximum(dyy - l10 * l10, 0.0))
    safe_l11 = np.where(l11 > eps, l11, 1.0)
    l21 = np.where(l11 > eps, (dyz - l20 * l10) / safe_l11, 0.0)

    l22 = np.sqrt(np.maximum(dzz - l20 * l20 - l21 * l21, 0.0))

    return np.ascontiguousarray(
        np.stack((l00, l10, l11, l20, l21, l22), axis=-1), dtype=np.float64
    )


def _normalize_diffusion_tensor_to_voigt6(tensor: np.ndarray) -> np.ndarray:
    """Validate a symmetric PSD 3x3 or Voigt-6 diffusion tensor (uniform or spatial)
    and return a read-only C-contiguous float64 Voigt-6 array ``(..., 6)``.
    """
    arr = np.ascontiguousarray(tensor, dtype=np.float64)
    if not np.all(np.isfinite(arr)):
        raise ValueError("diffusion_tensor_m2_s must be finite")

    if arr.ndim >= 2 and arr.shape[-2:] == (3, 3):
        if arr.ndim not in (2, 3, 4, 5):
            raise ValueError(
                "diffusion_tensor_m2_s with (3, 3) trailing shape must have ndim in 2..5"
            )
        asym = np.max(np.abs(arr - np.swapaxes(arr, -1, -2)))
        scale = max(float(np.max(np.abs(arr))), 1e-18)
        if asym > 1e-6 * scale:
            raise ValueError("diffusion_tensor_m2_s must be symmetric")
        sym = 0.5 * (arr + np.swapaxes(arr, -1, -2))
        eigvals = np.linalg.eigvalsh(sym)
        tol = -1e-8 * np.maximum(np.sum(np.abs(eigvals), axis=-1), 1e-18)
        if np.any(eigvals[..., 0] < tol):
            raise ValueError("diffusion_tensor_m2_s must be positive semi-definite")
        voigt = np.stack(
            (
                sym[..., 0, 0],
                sym[..., 1, 1],
                sym[..., 2, 2],
                sym[..., 0, 1],
                sym[..., 0, 2],
                sym[..., 1, 2],
            ),
            axis=-1,
        )
    elif arr.ndim >= 1 and arr.shape[-1] == 6:
        if arr.ndim not in (1, 2, 3, 4):
            raise ValueError(
                "diffusion_tensor_m2_s in Voigt-6 form must have ndim in 1..4"
            )
        mat = np.zeros((*arr.shape[:-1], 3, 3), dtype=np.float64)
        mat[..., 0, 0] = arr[..., 0]
        mat[..., 1, 1] = arr[..., 1]
        mat[..., 2, 2] = arr[..., 2]
        mat[..., 0, 1] = mat[..., 1, 0] = arr[..., 3]
        mat[..., 0, 2] = mat[..., 2, 0] = arr[..., 4]
        mat[..., 1, 2] = mat[..., 2, 1] = arr[..., 5]
        eigvals = np.linalg.eigvalsh(mat)
        tol = -1e-8 * np.maximum(np.sum(np.abs(eigvals), axis=-1), 1e-18)
        if np.any(eigvals[..., 0] < tol):
            raise ValueError("diffusion_tensor_m2_s must be positive semi-definite")
        voigt = arr.copy()
    else:
        raise ValueError(
            "diffusion_tensor_m2_s must have trailing shape (3, 3) or (6,)"
        )

    voigt = np.ascontiguousarray(voigt, dtype=np.float64)
    voigt.setflags(write=False)
    return voigt


@dataclass(frozen=True)
class MovingSpinConfig:
    """Execution settings for moving-spin Lagrangian simulations."""

    motion_timestep_s: float = 1e-3
    idle_motion_timestep_s: Optional[float] = None
    seed: int = 42
    return_particle_snapshots: bool = False
    splat_mode: str = "nearest"
    num_particles: Optional[int] = None

    def __post_init__(self) -> None:
        dt = float(self.motion_timestep_s)
        if not np.isfinite(dt) or dt <= 0.0:
            raise ValueError("motion_timestep_s must be finite and positive")
        object.__setattr__(self, "motion_timestep_s", dt)
        if self.idle_motion_timestep_s is not None:
            idt = float(self.idle_motion_timestep_s)
            if not np.isfinite(idt) or idt <= 0.0:
                raise ValueError("idle_motion_timestep_s must be finite and positive")
            if idt < dt:
                raise ValueError("idle_motion_timestep_s must be >= motion_timestep_s")
            object.__setattr__(self, "idle_motion_timestep_s", idt)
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
class HybridTissueBloodSpec:
    """Partial-volume stationary-tissue + flowing-blood mixture for single-pool TOF/ASL.

    For every voxel with ``0 < blood_volume_fraction < 1``, the moving-spin runner
    spawns both a stationary tissue spin (weight ``(1 - f_b) * pd_tissue``) and a
    flowing blood spin (weight ``f_b * pd_blood``, with blood T1/T2/df) so rapid
    short-TR TOF saturation or upstream ASL inversion accurately mixes with
    stationary background tissue.
    """

    blood_volume_fraction: Union[float, np.ndarray]
    blood_t1_s: float = 1.65
    blood_t2_s: float = 0.15
    blood_pd: Optional[float] = None
    blood_df_hz: float = 0.0
    blood_equilibrium_mz: Optional[float] = None

    def __post_init__(self) -> None:
        if isinstance(self.blood_volume_fraction, np.ndarray):
            fmap = np.ascontiguousarray(self.blood_volume_fraction, dtype=np.float64)
            if (
                not np.all(np.isfinite(fmap))
                or np.any(fmap < 0.0)
                or np.any(fmap > 1.0)
            ):
                raise ValueError(
                    "blood_volume_fraction map must be finite and within [0, 1]"
                )
            fmap.setflags(write=False)
            object.__setattr__(self, "blood_volume_fraction", fmap)
        else:
            fval = float(self.blood_volume_fraction)
            if not np.isfinite(fval) or fval < 0.0 or fval > 1.0:
                raise ValueError(
                    "blood_volume_fraction must be finite and within [0, 1]"
                )
            object.__setattr__(self, "blood_volume_fraction", fval)

        t1 = float(self.blood_t1_s)
        t2 = float(self.blood_t2_s)
        df = float(self.blood_df_hz)
        if not np.isfinite(t1) or t1 <= 0.0:
            raise ValueError("blood_t1_s must be finite and positive")
        if not np.isfinite(t2) or t2 <= 0.0:
            raise ValueError("blood_t2_s must be finite and positive")
        if not np.isfinite(df):
            raise ValueError("blood_df_hz must be finite")
        object.__setattr__(self, "blood_t1_s", t1)
        object.__setattr__(self, "blood_t2_s", t2)
        object.__setattr__(self, "blood_df_hz", df)

        if self.blood_pd is not None:
            bpd = float(self.blood_pd)
            if not np.isfinite(bpd) or bpd < 0.0:
                raise ValueError("blood_pd must be finite and non-negative")
            object.__setattr__(self, "blood_pd", bpd)

        if self.blood_equilibrium_mz is not None:
            beq = float(self.blood_equilibrium_mz)
            if not np.isfinite(beq):
                raise ValueError("blood_equilibrium_mz must be finite")
            object.__setattr__(self, "blood_equilibrium_mz", beq)

    @property
    def is_spatial(self) -> bool:
        return isinstance(self.blood_volume_fraction, np.ndarray)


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
    stationary_mask: Optional[np.ndarray] = None
    hybrid_blood: Optional[HybridTissueBloodSpec] = None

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

        if self.stationary_mask is not None:
            smask = np.ascontiguousarray(self.stationary_mask, dtype=bool)
            smask.setflags(write=False)
            object.__setattr__(self, "stationary_mask", smask)

        if self.hybrid_blood is not None and not isinstance(
            self.hybrid_blood, HybridTissueBloodSpec
        ):
            raise TypeError(
                "hybrid_blood must be a HybridTissueBloodSpec instance or None"
            )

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
    """Brownian spin diffusion supporting isotropic ADC, 3x3 DTI tensors,
    semi-permeable compartment barriers, and bi-exponential IVIM perfusion.
    """

    diffusivity_m2_s: Union[float, np.ndarray] = 0.0
    restricted_mask: Optional[np.ndarray] = None
    diffusion_tensor_m2_s: Optional[np.ndarray] = None
    barrier_transmission_prob: float = 0.0
    barrier_permeability_m_s: Optional[float] = None
    pseudo_diffusivity_m2_s: Optional[Union[float, np.ndarray]] = None
    perfusion_fraction: Union[float, np.ndarray] = 0.0

    def __post_init__(self) -> None:
        has_iso = False
        if isinstance(self.diffusivity_m2_s, np.ndarray):
            dmap = np.ascontiguousarray(self.diffusivity_m2_s, dtype=np.float64)
            if not np.all(np.isfinite(dmap)) or np.any(dmap < 0.0):
                raise ValueError("diffusivity map must be finite and non-negative")
            dmap.setflags(write=False)
            object.__setattr__(self, "diffusivity_m2_s", dmap)
            has_iso = bool(np.any(dmap > 0.0))
        else:
            val = float(self.diffusivity_m2_s)
            if not np.isfinite(val) or val < 0.0:
                raise ValueError("diffusivity_m2_s must be finite and non-negative")
            object.__setattr__(self, "diffusivity_m2_s", val)
            has_iso = val > 0.0

        if self.diffusion_tensor_m2_s is not None:
            if has_iso:
                raise ValueError(
                    "specify either diffusivity_m2_s or diffusion_tensor_m2_s, not both"
                )
            voigt = _normalize_diffusion_tensor_to_voigt6(self.diffusion_tensor_m2_s)
            object.__setattr__(self, "diffusion_tensor_m2_s", voigt)

        if self.restricted_mask is not None:
            rmask = np.ascontiguousarray(self.restricted_mask, dtype=np.int32)
            rmask.setflags(write=False)
            object.__setattr__(self, "restricted_mask", rmask)

        p_trans = float(self.barrier_transmission_prob)
        if not np.isfinite(p_trans) or p_trans < 0.0 or p_trans > 1.0:
            raise ValueError(
                "barrier_transmission_prob must be finite and within [0, 1]"
            )
        object.__setattr__(self, "barrier_transmission_prob", p_trans)

        if self.barrier_permeability_m_s is not None:
            perm = float(self.barrier_permeability_m_s)
            if not np.isfinite(perm) or perm < 0.0:
                raise ValueError(
                    "barrier_permeability_m_s must be finite and non-negative"
                )
            if p_trans > 0.0 and perm > 0.0:
                raise ValueError(
                    "specify either barrier_transmission_prob or "
                    "barrier_permeability_m_s, not both"
                )
            object.__setattr__(self, "barrier_permeability_m_s", perm)

        if self.pseudo_diffusivity_m2_s is not None:
            if isinstance(self.pseudo_diffusivity_m2_s, np.ndarray):
                pmap = np.ascontiguousarray(
                    self.pseudo_diffusivity_m2_s, dtype=np.float64
                )
                if not np.all(np.isfinite(pmap)) or np.any(pmap < 0.0):
                    raise ValueError(
                        "pseudo_diffusivity_m2_s map must be finite and non-negative"
                    )
                pmap.setflags(write=False)
                object.__setattr__(self, "pseudo_diffusivity_m2_s", pmap)
            else:
                pval = float(self.pseudo_diffusivity_m2_s)
                if not np.isfinite(pval) or pval < 0.0:
                    raise ValueError(
                        "pseudo_diffusivity_m2_s must be finite and non-negative"
                    )
                object.__setattr__(self, "pseudo_diffusivity_m2_s", pval)

        if isinstance(self.perfusion_fraction, np.ndarray):
            fmap = np.ascontiguousarray(self.perfusion_fraction, dtype=np.float64)
            if (
                not np.all(np.isfinite(fmap))
                or np.any(fmap < 0.0)
                or np.any(fmap > 1.0)
            ):
                raise ValueError(
                    "perfusion_fraction map must be finite and within [0, 1]"
                )
            fmap.setflags(write=False)
            object.__setattr__(self, "perfusion_fraction", fmap)
            has_f = bool(np.any(fmap > 0.0))
        else:
            fval = float(self.perfusion_fraction)
            if not np.isfinite(fval) or fval < 0.0 or fval > 1.0:
                raise ValueError("perfusion_fraction must be finite and within [0, 1]")
            object.__setattr__(self, "perfusion_fraction", fval)
            has_f = fval > 0.0

        if has_f and self.pseudo_diffusivity_m2_s is None:
            raise ValueError(
                "pseudo_diffusivity_m2_s must be provided when perfusion_fraction > 0"
            )

    @classmethod
    def from_eigenvalues(
        cls,
        eigenvalues_m2_s: Sequence[float],
        principal_axis: Sequence[float] = (0.0, 0.0, 1.0),
        secondary_axis: Optional[Sequence[float]] = None,
        **kwargs,
    ) -> "DiffusionMotion":
        """Construct an anisotropic DTI ``DiffusionMotion`` from eigenvalues
        ``(lambda1, lambda2, lambda3)`` and fiber orientation ``principal_axis``.
        """
        lams = np.asarray(eigenvalues_m2_s, dtype=np.float64)
        if lams.shape != (3,) or not np.all(np.isfinite(lams)) or np.any(lams < 0.0):
            raise ValueError(
                "eigenvalues_m2_s must contain three finite non-negative values"
            )
        e1 = np.asarray(principal_axis, dtype=np.float64)
        if e1.shape != (3,) or not np.all(np.isfinite(e1)):
            raise ValueError("principal_axis must be a finite 3-vector")
        n1 = float(np.linalg.norm(e1))
        if n1 <= 0.0:
            raise ValueError("principal_axis must be non-zero")
        e1 = e1 / n1

        if secondary_axis is not None:
            v2 = np.asarray(secondary_axis, dtype=np.float64)
            v2 = v2 - float(np.dot(v2, e1)) * e1
            n2 = float(np.linalg.norm(v2))
            if n2 <= 1e-12:
                raise ValueError(
                    "secondary_axis must not be collinear with principal_axis"
                )
            e2 = v2 / n2
        else:
            ref = (
                np.array([1.0, 0.0, 0.0])
                if abs(float(e1[0])) < 0.9
                else np.array([0.0, 1.0, 0.0])
            )
            e2 = np.cross(e1, ref)
            e2 = e2 / float(np.linalg.norm(e2))
        e3 = np.cross(e1, e2)
        rot = np.column_stack((e1, e2, e3))
        tensor = rot @ np.diag(lams) @ rot.T
        tensor = 0.5 * (tensor + tensor.T)
        return cls(diffusion_tensor_m2_s=tensor, **kwargs)

    @property
    def is_spatial(self) -> bool:
        return isinstance(self.diffusivity_m2_s, np.ndarray)

    @property
    def scalar_diffusivity(self) -> float:
        if isinstance(self.diffusivity_m2_s, np.ndarray):
            return 0.0
        return float(self.diffusivity_m2_s)

    @property
    def is_anisotropic(self) -> bool:
        return self.diffusion_tensor_m2_s is not None

    @property
    def is_spatial_tensor(self) -> bool:
        return (
            self.diffusion_tensor_m2_s is not None
            and self.diffusion_tensor_m2_s.ndim > 1
        )

    @property
    def scalar_cholesky(self) -> Tuple[float, float, float, float, float, float]:
        if self.diffusion_tensor_m2_s is None or self.is_spatial_tensor:
            return (0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
        chol = _voigt6_to_cholesky6(self.diffusion_tensor_m2_s)
        return tuple(float(v) for v in chol)

    def spatial_cholesky_soa(self, shape3: Tuple[int, int, int]) -> np.ndarray:
        """Return spatial Cholesky map packed as C-contiguous ``(6, *shape3)``."""
        if not self.is_spatial_tensor or self.diffusion_tensor_m2_s is None:
            raise ValueError("DiffusionMotion does not carry a spatial tensor map")
        chol = _voigt6_to_cholesky6(self.diffusion_tensor_m2_s)  # (*shape, 6)
        nvox = int(np.prod(shape3))
        if chol.size != nvox * 6:
            raise ValueError(
                f"spatial diffusion tensor has {chol.size // 6} voxels, "
                f"expected {nvox} for shape {shape3}"
            )
        return np.ascontiguousarray(
            np.moveaxis(chol.reshape((*shape3, 6)), -1, 0), dtype=np.float64
        )

    @property
    def has_ivim(self) -> bool:
        if self.pseudo_diffusivity_m2_s is None:
            return False
        if isinstance(self.perfusion_fraction, np.ndarray):
            return bool(np.any(self.perfusion_fraction > 0.0))
        return float(self.perfusion_fraction) > 0.0

    @property
    def is_spatial_pseudo(self) -> bool:
        return isinstance(self.pseudo_diffusivity_m2_s, np.ndarray)

    @property
    def scalar_pseudo_diffusivity(self) -> float:
        if self.pseudo_diffusivity_m2_s is None or isinstance(
            self.pseudo_diffusivity_m2_s, np.ndarray
        ):
            return 0.0
        return float(self.pseudo_diffusivity_m2_s)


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
    prefill_vessels: bool = False
    blood_pool_name: Optional[str] = None
    prefill_blood_amount: Optional[float] = None
    stationary_exclude_vessels: bool = True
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

    def seed_prefilled_vessels(
        self,
        num_particles: Optional[int] = None,
        *,
        seed: int = 42,
        voxel_volume_m3: float = 1.0,
        total_blood_amount: Optional[float] = None,
    ) -> Dict[str, np.ndarray]:
        """Deterministically seed steady-state circulating blood particles along
        all vascular edges at ``t = 0`` (for 1H TOF angiography and ASL).

        Particles are distributed across edges proportionally to lumen volume
        ``pi * R^2 * L`` with uniform arc-length and area-uniform circular
        cross-section sampling.
        """
        n = int(self.num_particles if num_particles is None else num_particles)
        if n <= 0:
            raise ValueError("num_particles must be positive")
        n_edges = int(self.edge_total_len_m.size)
        if n_edges == 0:
            raise ValueError("VascularPerfusionMotion has no edges to prefill")

        rng = np.random.default_rng(int(seed) ^ 0x5A5AA5A5)
        edge_len = np.asarray(self.edge_total_len_m, dtype=np.float64)
        edge_rad = np.asarray(self.edge_radius_m, dtype=np.float64)
        edge_vol = np.pi * (edge_rad**2) * edge_len
        if float(np.sum(edge_vol)) <= 0.0:
            edge_vol = np.maximum(edge_len, 1e-12)
        total_vol = float(np.sum(edge_vol))
        cdf = np.cumsum(edge_vol) / total_vol
        cdf[-1] = 1.0

        # Stratified edge selection for low-discrepancy vascular coverage
        u_edge = (np.arange(n, dtype=np.float64) + 0.5) / float(n)
        edge_id = np.clip(
            np.searchsorted(cdf, u_edge, side="right"), 0, n_edges - 1
        ).astype(np.int32)
        perm = rng.permutation(n)
        edge_id = np.ascontiguousarray(edge_id[perm], dtype=np.int32)

        edge_s_m = rng.uniform(0.0, 1.0, size=n) * edge_len[edge_id]
        radial_norm = np.sqrt(rng.uniform(0.0, 1.0, size=n)).astype(np.float64)
        azimuth = rng.uniform(0.0, 2.0 * np.pi, size=n).astype(np.float64)

        # Reconstruct 3D physical coordinates matching bloch_moving_cpu.c / metal.m
        positions = np.empty((n, 3), dtype=np.float64)
        seg_p0 = np.asarray(self.seg_p0, dtype=np.float64)
        seg_dir = np.asarray(self.seg_dir, dtype=np.float64)
        seg_len = np.asarray(self.seg_len_m, dtype=np.float64)
        seg_cum = np.asarray(self.seg_cum_s_m, dtype=np.float64)
        e_off = np.asarray(self.edge_seg_offset, dtype=np.int32)
        e_cnt = np.asarray(self.edge_seg_count, dtype=np.int32)

        for eid in range(n_edges):
            sel = np.flatnonzero(edge_id == eid)
            if sel.size == 0:
                continue
            off = int(e_off[eid])
            cnt = int(e_cnt[eid])
            s_vals = edge_s_m[sel]
            cum_end = seg_cum[off : off + cnt] + seg_len[off : off + cnt]
            loc_idx = np.clip(np.searchsorted(cum_end, s_vals, side="left"), 0, cnt - 1)
            sidx = off + loc_idx
            local_s = np.clip(s_vals - seg_cum[sidx], 0.0, seg_len[sidx])
            dvec = seg_dir[sidx]  # (m, 3)
            dx, dy, dz = dvec[:, 0], dvec[:, 1], dvec[:, 2]
            use_x = np.abs(dx) < 0.9
            rx = np.where(use_x, 1.0, 0.0)
            ry = np.where(use_x, 0.0, 1.0)
            ux = -dz * ry
            uy = dz * rx
            uz = dx * ry - dy * rx
            un = np.sqrt(ux * ux + uy * uy + uz * uz)
            good = un > 1e-12
            ux = np.where(good, ux / np.where(good, un, 1.0), 0.0)
            uy = np.where(good, uy / np.where(good, un, 1.0), 1.0)
            uz = np.where(good, uz / np.where(good, un, 1.0), 0.0)
            vx = dy * uz - dz * uy
            vy = dz * ux - dx * uz
            vz = dx * uy - dy * ux

            rad = radial_norm[sel] * edge_rad[eid]
            ca = np.cos(azimuth[sel])
            sa = np.sin(azimuth[sel])
            p0 = seg_p0[sidx]
            positions[sel, 0] = p0[:, 0] + local_s * dx + rad * (ca * ux + sa * vx)
            positions[sel, 1] = p0[:, 1] + local_s * dy + rad * (ca * uy + sa * vy)
            positions[sel, 2] = p0[:, 2] + local_s * dz + rad * (ca * uz + sa * vz)

        if total_blood_amount is not None:
            amount = float(total_blood_amount)
        elif self.prefill_blood_amount is not None:
            amount = float(self.prefill_blood_amount)
        elif self.injection_amount_mol > 0.0:
            amount = float(self.injection_amount_mol)
        else:
            amount = total_vol

        amount_per_particle = amount / float(n)
        conc_per_particle = (
            amount_per_particle / float(voxel_volume_m3)
            if voxel_volume_m3 > 0.0
            else amount_per_particle
        )
        weights = np.full(n, conc_per_particle, dtype=np.float64)

        return {
            "positions_m": np.ascontiguousarray(positions, dtype=np.float64),
            "birth_time_s": np.full(n, -1e30, dtype=np.float64),
            "init_polarization": np.ones(n, dtype=np.float64),
            "weights": weights,
            "dose_per_particle_mol": np.float64(amount_per_particle),
            "total_dose_mol": np.float64(amount),
            "edge_id": edge_id,
            "edge_s_m": np.ascontiguousarray(edge_s_m, dtype=np.float64),
            "radial_norm": radial_norm,
            "azimuth": azimuth,
            "compartment": np.full(n, PARTICLE_VESSEL, dtype=np.int32),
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
