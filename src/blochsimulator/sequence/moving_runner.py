"""Moving-spin Lagrangian sequence runner for Apple Metal GPU and Float64 CPU.

Handles both:
* Single-pool :class:`~blochsimulator.phantom.Phantom` simulations with
  velocity fields, Poiseuille flow, Brownian diffusion, and breathing.
* Multi-pool :class:`~blochsimulator.dynamic_phantom.DynamicSpectralPhantom` /
  :class:`~blochsimulator.mouse_phantom.MousePerfusionPhantom` simulations with
  Lagrangian bolus injection, vascular-graph advection, organ capillary
  extravasation, tissue metabolism (kPL/kPA), venous return, and breathing.
"""

from __future__ import annotations

from time import perf_counter
import warnings

import numpy as np

from ..kernel_capabilities import KernelFallbackWarning
from ..motion import (
    MOTION_FLAG_VASCULAR,
    PARTICLE_EXITED,
    PARTICLE_FLOW,
    PARTICLE_IVIM_PSEUDO,
    PARTICLE_STATIC,
    PARTICLE_UNBORN,
    PARTICLE_VESSEL,
    CompositeMotion,
    MovingSpinConfig,
    ParticleSnapshot,
    VascularPerfusionMotion,
    coerce_motion,
)
from ..static_spin_major import StaticComponentOutput
from .bytecode import compile_bytecode
from .result import SequenceSimulationResult
from .spin_sampling import phantom_voxel_basis_m

_DEFAULT_CHUNK_PARTICLES_INTERACTIVE = 262_144
_DEFAULT_CHUNK_PARTICLES_BATCH = 2_097_152


def _estimate_bytecode_substeps_per_particle(
    bytecode,
    *,
    motion_active: bool = True,
    motion_timestep_s: float = 1e-3,
    idle_motion_timestep_s: float | None = None,
) -> int:
    """Estimate actual per-particle Bloch/motion substeps executed by moving kernels."""
    ops = bytecode.ops
    n_rf_halfsteps = 2 * int(bytecode.n_rf_steps)
    if ops.size == 0:
        return max(1, n_rf_halfsteps)

    kinds = ops["kind"]
    free_mask = (kinds == 0) & (ops["dt"] > 0.0)
    n_free = int(np.count_nonzero(free_mask))
    non_free_ops = int(ops.size) - n_free

    if n_free == 0:
        free_substeps = 0
    elif not motion_active:
        free_substeps = n_free
    else:
        free_dt = ops["dt"][free_mask]
        max_dt = max(1e-9, float(motion_timestep_s))
        idle_dt = (
            max(max_dt, float(idle_motion_timestep_s))
            if (idle_motion_timestep_s is not None and idle_motion_timestep_s > 0.0)
            else max_dt
        )
        is_idle = (
            (ops["gx"][free_mask] == 0.0)
            & (ops["gy"][free_mask] == 0.0)
            & (ops["gz"][free_mask] == 0.0)
        )
        caps = np.where(is_idle, idle_dt, max_dt)
        free_substeps = int(np.sum(np.maximum(1.0, np.ceil(free_dt / caps - 1e-5))))

    return max(1, free_substeps + non_free_ops + n_rf_halfsteps)


def _compute_moving_chunk_size(
    n_items: int,
    *,
    bytecode,
    effective_npools: int,
    actual_backend: str,
    interactive: bool,
    spins_per_voxel: int = 1,
    motion_active: bool = True,
    motion_timestep_s: float = 1e-3,
    idle_motion_timestep_s: float | None = None,
    track_conc: bool = False,
    n_checkpoints: int = 0,
) -> int:
    """Choose chunk size balancing GPU saturation, memory, and responsive progress."""
    if n_items <= 0:
        return 1
    max_part = (
        _DEFAULT_CHUNK_PARTICLES_INTERACTIVE
        if interactive
        else _DEFAULT_CHUNK_PARTICLES_BATCH
    )

    substeps = _estimate_bytecode_substeps_per_particle(
        bytecode,
        motion_active=motion_active,
        motion_timestep_s=motion_timestep_s,
        idle_motion_timestep_s=idle_motion_timestep_s,
    )
    npools_eff = max(1, int(effective_npools))
    conc_mult = 2 if (track_conc or npools_eff > 1) else 1
    ops_per_part = max(1, substeps * npools_eff * conc_mult)

    if interactive:
        # Target ~0.4-0.8 s per particle chunk for smooth GUI progress & cancellation
        # (inside each chunk, bloch_moving_metal.m further slices command buffers
        # to ~50 ms so macOS WindowServer stays responsive).
        target_work = 400_000_000 if actual_backend == "metal" else 80_000_000
        min_part = 2_048 if actual_backend == "metal" else 1_024
    else:
        target_work = 3_000_000_000 if actual_backend == "metal" else 600_000_000
        min_part = 4_096 if actual_backend == "metal" else 1_024

    max_part = max(min_part, min(max_part, int(target_work // ops_per_part)))

    # Bound per-chunk temporary checkpoint buffers (host FP64 + Metal shared buffers)
    # to <= 256 MiB so Unified Memory never thrashes on multi-checkpoint runs.
    if n_checkpoints > 0:
        bytes_per_part_ckpt = int(n_checkpoints) * (npools_eff * 48 + 44)
        ckpt_cap = max(1_024, (256 * 1024 * 1024) // max(1, bytes_per_part_ckpt))
        max_part = min(max_part, ckpt_cap)

    chunk_items = max(1, max_part // max(1, int(spins_per_voxel)))
    return min(int(n_items), chunk_items)


def _load_moving_backend(requested: str):
    """Return ``(actual_backend, runner_fn, device_info, fallback_reason)``."""
    req = str(requested).strip().lower()
    if req == "metal":
        try:
            from ..moving_metal_cy import (
                is_metal_available,
                metal_device_info,
                run_moving_metal,
            )

            if is_metal_available():
                return "metal", run_moving_metal, metal_device_info() or {}, None
            metal_reason = "no Apple Metal GPU device detected"
        except (ImportError, OSError) as exc:
            metal_reason = f"Moving Metal extension is unavailable: {exc}"
        try:
            from ..moving_cpu_cy import run_moving_cpu

            warnings.warn(
                f"Moving-spin Metal backend unavailable ({metal_reason}); "
                "falling back to Float64 CPU moving-spin backend",
                KernelFallbackWarning,
                stacklevel=3,
            )
            return "moving_cpu", run_moving_cpu, {}, metal_reason
        except (ImportError, OSError) as exc2:
            raise RuntimeError(
                f"neither moving Metal ({metal_reason}) nor moving CPU ({exc2}) "
                "backend is available"
            ) from exc2

    try:
        from ..moving_cpu_cy import run_moving_cpu

        return "moving_cpu", run_moving_cpu, {}, None
    except (ImportError, OSError) as exc:
        raise RuntimeError(f"moving_cpu_cy extension is unavailable: {exc}") from exc


def _phantom_grid_geometry(phantom):
    """Return ``(shape3, fov3, affine4x4, inv_affine_3x4, voxel_size3, bounds_min, bounds_max)``."""
    raw_shape = tuple(int(s) for s in phantom.shape)
    raw_fov = tuple(float(f) for f in phantom.fov)
    if len(raw_shape) == 1:
        shape3 = (raw_shape[0], 1, 1)
        fov3 = (raw_fov[0], 1.0, 1.0)
    elif len(raw_shape) == 2:
        shape3 = (raw_shape[0], raw_shape[1], 1)
        fov3 = (raw_fov[0], raw_fov[1], 1.0)
    else:
        shape3 = (raw_shape[0], raw_shape[1], raw_shape[2])
        fov3 = (raw_fov[0], raw_fov[1], raw_fov[2])

    affine = getattr(phantom, "affine_ijk_to_xyz_m", None)
    if affine is None:
        affine4 = np.eye(4, dtype=np.float64)
        for ax in range(3):
            vs = fov3[ax] / shape3[ax]
            affine4[ax, ax] = vs
            affine4[ax, 3] = -0.5 * fov3[ax] + 0.5 * vs
    else:
        affine4 = np.asarray(affine, dtype=np.float64)
        if affine4.shape != (4, 4):
            affine4 = np.eye(4, dtype=np.float64)
            for ax in range(3):
                vs = fov3[ax] / shape3[ax]
                affine4[ax, ax] = vs
                affine4[ax, 3] = -0.5 * fov3[ax] + 0.5 * vs

    inv_affine4 = np.linalg.inv(affine4)
    inv_affine_12 = np.ascontiguousarray(
        inv_affine4[:3, :].reshape(12), dtype=np.float64
    )
    voxel_size3 = tuple(float(np.linalg.norm(affine4[:3, ax])) for ax in range(3))

    # Compute axis-aligned physical bounding box from voxel corners
    corners_ijk = np.array(
        [
            [i, j, k, 1.0]
            for i in (-0.5, shape3[0] - 0.5)
            for j in (-0.5, shape3[1] - 0.5)
            for k in (-0.5, shape3[2] - 0.5)
        ],
        dtype=np.float64,
    )
    corners_xyz = (affine4 @ corners_ijk.T).T[:, :3]
    bounds_min = tuple(float(v) for v in np.min(corners_xyz, axis=0))
    bounds_max = tuple(float(v) for v in np.max(corners_xyz, axis=0))
    return shape3, fov3, affine4, inv_affine_12, voxel_size3, bounds_min, bounds_max


def _reshape_3d(arr: np.ndarray | None, shape3: tuple[int, int, int], dtype=np.float64):
    if arr is None:
        return None
    out = np.ascontiguousarray(arr, dtype=dtype)
    if out.size == int(np.prod(shape3)):
        return out.reshape(shape3)
    return out


def _build_motion_dict(
    motion: CompositeMotion,
    *,
    config: MovingSpinConfig,
    bounds_min: tuple[float, float, float],
    bounds_max: tuple[float, float, float],
    particle_id_offset: int = 0,
    vessel_arrays: dict | None = None,
    blood_pool_idx: int = 0,
) -> dict:
    mdict: dict = {
        "motion_flags": int(motion.flags),
        "seed": int(config.seed),
        "particle_id_offset": int(particle_id_offset),
        "max_motion_dt_s": float(config.motion_timestep_s),
        "idle_max_motion_dt_s": (
            float(config.idle_motion_timestep_s)
            if config.idle_motion_timestep_s is not None
            else 0.0
        ),
        "blood_pool_idx": int(blood_pool_idx),
        "bounds_min": bounds_min,
        "bounds_max": bounds_max,
    }

    vel = motion.velocity
    if vel is not None:
        mdict["boundary_mode"] = int(vel.boundary_code)
        if vel.bounds_min_m is not None:
            mdict["bounds_min"] = vel.bounds_min_m
        if vel.bounds_max_m is not None:
            mdict["bounds_max"] = vel.bounds_max_m
        if vel.constant_velocity_m_s is not None:
            mdict["const_vel"] = vel.constant_velocity_m_s
        if vel.poiseuille_axis is not None:
            mdict["poiseuille_axis"] = int(vel.poiseuille_axis)
            mdict["poiseuille_center"] = vel.poiseuille_center_m
            mdict["poiseuille_radius_m"] = float(vel.poiseuille_radius_m)
            mdict["poiseuille_vmax_m_s"] = float(vel.poiseuille_vmax_m_s)
        if vel.pulsatility_curve is not None:
            pc = vel.pulsatility_curve
            mdict["pulse_n_knots"] = len(pc.times_s)
            mdict["pulse_step"] = 1 if pc.interpolation == "step" else 0
            mdict["pulse_hold"] = 1 if pc.outside == "hold" else 0
            mdict["pulse_times_s"] = np.asarray(pc.times_s, dtype=np.float64)
            mdict["pulse_values"] = np.asarray(pc.values, dtype=np.float64)

    diff = motion.diffusion
    if diff is not None:
        if diff.is_anisotropic:
            mdict["diff_is_anisotropic"] = True
            if not diff.is_spatial_tensor:
                mdict["scalar_diff_chol"] = diff.scalar_cholesky
        elif not diff.is_spatial:
            mdict["scalar_diffusivity_m2_s"] = float(diff.scalar_diffusivity)
        mdict["barrier_transmission_prob"] = float(diff.barrier_transmission_prob)
        mdict["barrier_permeability_m_s"] = (
            float(diff.barrier_permeability_m_s)
            if diff.barrier_permeability_m_s is not None
            else 0.0
        )
        if diff.has_ivim and not diff.is_spatial_pseudo:
            mdict["scalar_pseudo_diffusivity_m2_s"] = float(
                diff.scalar_pseudo_diffusivity
            )

    br = motion.breathing
    if br is not None:
        mdict["breath_rate_hz"] = float(br.rate_hz)
        mdict["breath_amp"] = br.amplitude_m
        mdict["breath_phase_rad"] = float(br.phase_rad)
        mdict["breath_env_axis"] = int(br.envelope_axis)
        mdict["breath_env_center_m"] = float(br.envelope_center_m)
        mdict["breath_env_sigma_m"] = (
            float(br.envelope_sigma_m) if br.envelope_sigma_m is not None else 0.0
        )

    if vessel_arrays is not None:
        mdict.update(vessel_arrays)

    return mdict


def _populate_diffusion_grid(
    grid_dict: dict, diff, shape3: tuple[int, int, int]
) -> None:
    """Populate 3D diffusion, DTI Cholesky, IVIM D*, and barrier maps into grid_dict."""
    if diff is None:
        return
    if diff.is_anisotropic and diff.is_spatial_tensor:
        grid_dict["diff_chol"] = diff.spatial_cholesky_soa(shape3)
    elif diff.is_spatial:
        grid_dict["diffusivity"] = _reshape_3d(diff.diffusivity_m2_s, shape3)
    if diff.has_ivim and diff.is_spatial_pseudo:
        grid_dict["pseudo_diffusivity"] = _reshape_3d(
            diff.pseudo_diffusivity_m2_s, shape3
        )
    if diff.restricted_mask is not None:
        grid_dict["restricted_mask"] = _reshape_3d(
            diff.restricted_mask, shape3, dtype=np.int32
        )


def _lookup_voxel_map(arr, voxel_indices: np.ndarray, nvox: int, name: str, dtype):
    """Extract per-spin values from a scalar or phantom-shaped array."""
    if isinstance(arr, np.ndarray):
        flat = np.asarray(arr, dtype=dtype).ravel()
        if flat.size != nvox:
            raise ValueError(
                f"{name} has {flat.size} elements, expected {nvox} matching phantom grid"
            )
        return flat[voxel_indices]
    return np.full(voxel_indices.size, arr, dtype=dtype)


def _expand_single_pool_chunk(
    *,
    c_pos: np.ndarray,
    c_r1: np.ndarray,
    c_r2: np.ndarray,
    c_df: np.ndarray,
    c_subw: np.ndarray,
    c_pd: np.ndarray,
    c_tx: np.ndarray | None,
    c_rx: np.ndarray | None,
    c_m0: np.ndarray,
    c_eq: np.ndarray | None,
    parent_local_idx: np.ndarray,
    vox_indices: np.ndarray,
    nvox: int,
    voxel_volume_scale: float,
    comp_motion: CompositeMotion,
):
    """Assign compartments and perform variance-reduced hybrid / IVIM particle splitting."""
    n_base = int(c_pos.shape[0])
    vel = comp_motion.velocity
    diff = comp_motion.diffusion
    has_vel = bool(vel is not None and vel.has_nonzero_motion)

    # 1. Velocity / Hybrid Tissue-Blood expansion
    if has_vel and vel.hybrid_blood is not None:
        hb = vel.hybrid_blood
        fb = _lookup_voxel_map(
            hb.blood_volume_fraction,
            vox_indices,
            nvox,
            "blood_volume_fraction",
            np.float64,
        )
        if vel.stationary_mask is not None:
            smask = _lookup_voxel_map(
                vel.stationary_mask, vox_indices, nvox, "stationary_mask", bool
            )
            fb = np.where(smask, 0.0, fb)

        t_sel = np.flatnonzero(fb < 1.0)
        b_sel = np.flatnonzero(fb > 0.0)
        parts_idx = np.concatenate((t_sel, b_sel))
        ft = 1.0 - fb[t_sel]
        fb_pos = fb[b_sel]

        pos = c_pos[parts_idx]
        r1 = np.concatenate(
            (c_r1[t_sel], np.full(b_sel.size, 1.0 / hb.blood_t1_s, dtype=np.float64))
        )
        r2 = np.concatenate(
            (c_r2[t_sel], np.full(b_sel.size, 1.0 / hb.blood_t2_s, dtype=np.float64))
        )
        df = np.concatenate((c_df[t_sel], c_df[b_sel] + float(hb.blood_df_hz)))
        if hb.blood_pd is not None:
            b_pd_vals = float(hb.blood_pd) * voxel_volume_scale * c_subw[b_sel] * fb_pos
        else:
            b_pd_vals = c_pd[b_sel] * fb_pos
        t_pd_vals = c_pd[t_sel] * ft
        pd = np.concatenate((t_pd_vals, b_pd_vals))
        splat_w = np.concatenate((c_subw[t_sel] * ft, c_subw[b_sel] * fb_pos))
        if hb.blood_pd is not None:
            splat_w = np.where(pd > 0.0, pd, splat_w)

        tx = None if c_tx is None else c_tx[parts_idx]
        rx = None if c_rx is None else c_rx[:, parts_idx]
        m0 = c_m0[parts_idx].copy()
        if hb.blood_equilibrium_mz is not None:
            beq = float(hb.blood_equilibrium_mz)
            if b_sel.size > 0:
                m0[t_sel.size :, 2] = beq
            base_eq = np.ones(n_base, dtype=np.float64) if c_eq is None else c_eq
            eq = np.concatenate(
                (base_eq[t_sel], np.full(b_sel.size, beq, dtype=np.float64))
            )
        else:
            eq = None if c_eq is None else c_eq[parts_idx]

        comp = np.concatenate(
            (
                np.full(t_sel.size, PARTICLE_STATIC, dtype=np.int32),
                np.full(b_sel.size, PARTICLE_FLOW, dtype=np.int32),
            )
        )
        p_parent = parent_local_idx[parts_idx]
        p_vox = vox_indices[parts_idx]
    else:
        pos = c_pos
        r1 = c_r1
        r2 = c_r2
        df = c_df
        pd = c_pd
        splat_w = c_subw
        tx = c_tx
        rx = c_rx
        m0 = c_m0
        eq = c_eq
        p_parent = parent_local_idx
        p_vox = vox_indices
        if has_vel:
            if vel.stationary_mask is not None:
                smask = _lookup_voxel_map(
                    vel.stationary_mask, vox_indices, nvox, "stationary_mask", bool
                )
                comp = np.where(smask, PARTICLE_STATIC, PARTICLE_FLOW).astype(np.int32)
            else:
                comp = np.full(n_base, PARTICLE_FLOW, dtype=np.int32)
        else:
            comp = np.full(n_base, PARTICLE_STATIC, dtype=np.int32)

    # 2. Variance-reduced IVIM splitting on STATIC particles
    if diff is not None and diff.has_ivim:
        f_ivim = _lookup_voxel_map(
            diff.perfusion_fraction, p_vox, nvox, "perfusion_fraction", np.float64
        )
        is_static = comp == PARTICLE_STATIC
        keep_tissue = (~is_static) | (f_ivim < 1.0)
        spawn_pseudo = is_static & (f_ivim > 0.0)
        t_idx = np.flatnonzero(keep_tissue)
        p_idx = np.flatnonzero(spawn_pseudo)
        if p_idx.size > 0:
            all_idx = np.concatenate((t_idx, p_idx))
            scale_t = np.where(is_static[t_idx], 1.0 - f_ivim[t_idx], 1.0)
            scale_p = f_ivim[p_idx]
            scale_all = np.concatenate((scale_t, scale_p))

            pos = pos[all_idx]
            r1 = r1[all_idx]
            r2 = r2[all_idx]
            df = df[all_idx]
            pd = pd[all_idx] * scale_all
            splat_w = splat_w[all_idx] * scale_all
            tx = None if tx is None else tx[all_idx]
            rx = None if rx is None else rx[:, all_idx]
            m0 = m0[all_idx]
            eq = None if eq is None else eq[all_idx]
            comp = np.concatenate(
                (comp[t_idx], np.full(p_idx.size, PARTICLE_IVIM_PSEUDO, dtype=np.int32))
            )
            p_parent = p_parent[all_idx]

    return pos, r1, r2, df, pd, splat_w, tx, rx, m0, eq, comp, p_parent


def _pack_vascular_arrays(vascular: VascularPerfusionMotion) -> dict:
    """Pack VascularPerfusionMotion into structured arrays matching bloch_moving.h."""
    from ..moving_cpu_cy import VESSEL_EDGE_DTYPE, VESSEL_NODE_DTYPE, VESSEL_SEG_DTYPE

    n_segs = int(vascular.seg_len_m.size)
    segs = np.zeros(n_segs, dtype=VESSEL_SEG_DTYPE)
    if n_segs > 0:
        segs["p0"] = np.asarray(vascular.seg_p0, dtype=np.float32)
        segs["seg_len_m"] = np.asarray(vascular.seg_len_m, dtype=np.float32)
        segs["dir"] = np.asarray(vascular.seg_dir, dtype=np.float32)
        segs["cum_s_m"] = np.asarray(vascular.seg_cum_s_m, dtype=np.float32)

    n_edges = int(vascular.edge_total_len_m.size)
    edges = np.zeros(n_edges, dtype=VESSEL_EDGE_DTYPE)
    if n_edges > 0:
        edges["seg_offset"] = np.asarray(vascular.edge_seg_offset, dtype=np.int32)
        edges["seg_count"] = np.asarray(vascular.edge_seg_count, dtype=np.int32)
        edges["dst_node"] = np.asarray(vascular.edge_dst_node, dtype=np.int32)
        edges["kind"] = np.asarray(vascular.edge_kind, dtype=np.int32)
        edges["total_len_m"] = np.asarray(vascular.edge_total_len_m, dtype=np.float32)
        edges["radius_m"] = np.asarray(vascular.edge_radius_m, dtype=np.float32)
        edges["mean_vel_m_s"] = np.asarray(vascular.edge_mean_vel_m_s, dtype=np.float32)
        edges["profile_exp"] = np.asarray(vascular.edge_profile_exp, dtype=np.float32)

    n_nodes = int(vascular.node_out_offset.size)
    nodes = np.zeros(n_nodes, dtype=VESSEL_NODE_DTYPE)
    if n_nodes > 0:
        nodes["out_edge_offset"] = np.asarray(vascular.node_out_offset, dtype=np.int32)
        nodes["out_edge_count"] = np.asarray(vascular.node_out_count, dtype=np.int32)
        nodes["organ_id"] = np.asarray(vascular.node_organ_id, dtype=np.int32)
        # Mark heart/venous-return node (typically node 1 = right_heart or injection dst)
        return_sinks = np.zeros(n_nodes, dtype=np.int32)
        if n_edges > 0 and vascular.injection_edge_idx < n_edges:
            return_sinks[int(vascular.edge_dst_node[vascular.injection_edge_idx])] = 1
        nodes["is_return_sink"] = return_sinks
        nodes["pos_m"] = np.asarray(vascular.node_pos_m, dtype=np.float32)
        nodes["capillary_mtt_s"] = np.asarray(
            vascular.node_capillary_mtt_s, dtype=np.float32
        )
        nodes["extrav_rate_s_inv"] = np.asarray(
            vascular.node_extrav_rate_s_inv, dtype=np.float32
        )
        nodes["washout_rate_s_inv"] = np.asarray(
            vascular.node_washout_rate_s_inv, dtype=np.float32
        )

    return {
        "segs": segs,
        "edges": edges,
        "nodes": nodes,
        "out_edges": np.ascontiguousarray(vascular.out_edges, dtype=np.int32),
        "out_cdf": np.ascontiguousarray(vascular.out_cdf, dtype=np.float64),
        "organ_voxel_offset": np.ascontiguousarray(
            vascular.organ_voxel_offset, dtype=np.int32
        ),
        "organ_voxel_count": np.ascontiguousarray(
            vascular.organ_voxel_count, dtype=np.int32
        ),
        "organ_voxel_pos_m": np.ascontiguousarray(
            vascular.organ_voxel_pos_m, dtype=np.float64
        ),
        "organ_voxel_cdf": np.ascontiguousarray(
            vascular.organ_voxel_cdf, dtype=np.float64
        ),
        "recirculation": bool(vascular.recirculation),
        "injection_edge_idx": int(vascular.injection_edge_idx),
    }


def _splat_particles_to_grid(
    px: np.ndarray,
    py: np.ndarray,
    pz: np.ndarray,
    values: np.ndarray,  # (..., nparticles)
    comp: np.ndarray | None,
    inv_affine_12: np.ndarray,
    shape3: tuple[int, int, int],
    *,
    weights: np.ndarray | None = None,
    average: bool = False,
) -> np.ndarray:
    """Project particle states onto a 3D voxel grid via nearest-voxel splatting."""
    nx, ny, nz = shape3
    nvox = nx * ny * nz
    A = inv_affine_12.reshape(3, 4)
    fi = A[0, 0] * px + A[0, 1] * py + A[0, 2] * pz + A[0, 3]
    fj = A[1, 0] * px + A[1, 1] * py + A[1, 2] * pz + A[1, 3]
    fk = A[2, 0] * px + A[2, 1] * py + A[2, 2] * pz + A[2, 3]

    ii = np.floor(fi + 0.5).astype(np.int64)
    jj = np.floor(fj + 0.5).astype(np.int64)
    kk = np.floor(fk + 0.5).astype(np.int64)
    valid = (ii >= 0) & (ii < nx) & (jj >= 0) & (jj < ny) & (kk >= 0) & (kk < nz)
    if comp is not None:
        valid &= (comp != PARTICLE_UNBORN) & (comp != PARTICLE_EXITED)

    lead_shape = values.shape[:-1]
    n_lead = int(np.prod(lead_shape)) if lead_shape else 1
    out = np.zeros((n_lead, nvox), dtype=np.float64)
    if not np.any(valid):
        return out.reshape((*lead_shape, *shape3))

    flat_idx = (ii[valid] * ny + jj[valid]) * nz + kk[valid]
    flat_vals = values.reshape(n_lead, -1)[:, valid]
    if weights is not None:
        w = weights[valid]
        for row in range(n_lead):
            np.add.at(out[row], flat_idx, flat_vals[row] * w)
        if average:
            w_sum = np.zeros(nvox, dtype=np.float64)
            np.add.at(w_sum, flat_idx, w)
            nz_mask = w_sum > 0.0
            out[:, nz_mask] /= w_sum[nz_mask]
    else:
        for row in range(n_lead):
            np.add.at(out[row], flat_idx, flat_vals[row])
        if average:
            cnt = np.zeros(nvox, dtype=np.float64)
            np.add.at(cnt, flat_idx, 1.0)
            nz_mask = cnt > 0.0
            out[:, nz_mask] /= cnt[nz_mask]

    return out.reshape((*lead_shape, *shape3))


def run_moving_sequence_backend(
    compiled,
    phantom,
    props: dict,
    motion,
    *,
    backend: str = "metal",
    config: MovingSpinConfig | None = None,
    signal_weighting: str = "voxel",
    equilibrium_active: np.ndarray | None = None,
    sampling=None,
    spoiler_mode: str = "ideal",
    checkpoint_dtype=np.float64,
    num_threads: int = 1,
    sequence_compile_s: float = 0.0,
    progress_callback=None,
    preview_callback=None,
    cancel_callback=None,
    status_callback=None,
):
    """Run a single-pool moving-spin sequence simulation on Metal GPU or CPU Float64.

    Returns ``(StaticComponentOutput, metadata_dict)``.
    """
    comp_motion = coerce_motion(motion)
    if comp_motion is None:
        raise ValueError("motion must not be None for run_moving_sequence_backend")
    if comp_motion.vascular is not None:
        raise ValueError(
            "VascularPerfusionMotion requires simulate_dynamic_sequence "
            "or run_moving_dynamic_backend"
        )
    cfg = MovingSpinConfig() if config is None else config
    actual_backend, runner_fn, device_info, fallback_reason = _load_moving_backend(
        backend
    )

    bc_started = perf_counter()
    bytecode = compile_bytecode(
        compiled,
        ideal_crush=(spoiler_mode == "ideal"),
        motion_active=True,
    )
    bytecode_compile_s = perf_counter() - bc_started

    shape3, _, _, inv_affine_12, voxel_size3, bmin, bmax = _phantom_grid_geometry(
        phantom
    )
    n_active = int(props["indices"].size)
    n_adc = int(compiled.adc_times_s.size)
    n_checkpoints = int(compiled.checkpoint_times_s.size)
    n_rx_coils = int(props["rx_sensitivities"].shape[0])
    spins_per_voxel = 1 if sampling is None else int(sampling.spins_per_voxel)
    sampling_enabled = bool(sampling is not None and sampling.enabled)
    checkpoint_dtype = np.dtype(checkpoint_dtype)

    positions = np.ascontiguousarray(props["positions"], dtype=np.float64)
    r1_all = np.ascontiguousarray(1.0 / props["t1"], dtype=np.float64)
    r2_all = np.ascontiguousarray(1.0 / props["t2"], dtype=np.float64)
    df_all = np.ascontiguousarray(props["df"], dtype=np.float64)
    pd_all = np.ascontiguousarray(props["pd"], dtype=np.float64)
    if signal_weighting == "voxel_volume":
        pd_all = pd_all * float(phantom.voxel_volume_m3)
    tx_all = np.ascontiguousarray(props["tx_sensitivity"], dtype=np.complex128)
    has_spatial_tx = not bool(np.all(tx_all == 1.0))
    rx_all = np.ascontiguousarray(props["rx_sensitivities"], dtype=np.complex128)
    has_spatial_rx = not bool(np.all(rx_all == 1.0))
    m0_all = np.ascontiguousarray(props["m0"], dtype=np.float64)

    demod_re = np.ascontiguousarray(compiled.adc_demodulation.real, dtype=np.float64)
    demod_im = np.ascontiguousarray(compiled.adc_demodulation.imag, dtype=np.float64)

    # Build 3D field grid descriptor for spatial sampling along moving trajectories
    has_grid_fields = not getattr(phantom, "has_explicit_positions", False)
    grid_dict: dict = {
        "nx": shape3[0],
        "ny": shape3[1],
        "nz": shape3[2],
        "inv_affine": inv_affine_12,
        "voxel_size_m": voxel_size3,
    }
    if has_grid_fields:
        df_map = _reshape_3d(phantom.effective_df_map, shape3)
        if df_map is not None and np.any(df_map != 0.0):
            grid_dict["b0_hz"] = df_map
        if has_spatial_tx:
            tx_map = np.ascontiguousarray(
                phantom.tx_sensitivity_map, dtype=np.complex128
            ).reshape(shape3)
            grid_dict["tx_re"] = np.ascontiguousarray(tx_map.real, dtype=np.float64)
            grid_dict["tx_im"] = np.ascontiguousarray(tx_map.imag, dtype=np.float64)
        if has_spatial_rx:
            rx_map = np.ascontiguousarray(
                phantom.rx_sensitivity_maps, dtype=np.complex128
            ).reshape((n_rx_coils, *shape3))
            grid_dict["rx_re"] = np.ascontiguousarray(rx_map.real, dtype=np.float64)
            grid_dict["rx_im"] = np.ascontiguousarray(rx_map.imag, dtype=np.float64)

    if (
        comp_motion.velocity is not None
        and comp_motion.velocity.velocity_map_m_s is not None
    ):
        vmap = np.asarray(
            comp_motion.velocity.velocity_map_m_s, dtype=np.float64
        ).reshape((*shape3, 3))
        grid_dict["vel_x"] = np.ascontiguousarray(vmap[..., 0], dtype=np.float64)
        grid_dict["vel_y"] = np.ascontiguousarray(vmap[..., 1], dtype=np.float64)
        grid_dict["vel_z"] = np.ascontiguousarray(vmap[..., 2], dtype=np.float64)

    _populate_diffusion_grid(grid_dict, comp_motion.diffusion, shape3)

    voxel_basis_m = None
    subvoxel_offsets_m = None
    subvoxel_weights = None
    active_voxel_indices = np.asarray(props["indices"], dtype=np.int64)
    if sampling_enabled:
        voxel_basis_m = phantom_voxel_basis_m(phantom)
        subvoxel_offsets_m, subvoxel_weights = sampling.offsets_m(voxel_basis_m)

    interactive = progress_callback is not None or preview_callback is not None
    chunk_voxels = _compute_moving_chunk_size(
        n_active,
        bytecode=bytecode,
        effective_npools=1,
        actual_backend=actual_backend,
        interactive=interactive,
        spins_per_voxel=spins_per_voxel,
        motion_active=bool(comp_motion.flags != 0),
        motion_timestep_s=cfg.motion_timestep_s,
        idle_motion_timestep_s=cfg.idle_motion_timestep_s,
        track_conc=False,
        n_checkpoints=n_checkpoints,
    )

    coil_signal = np.zeros((n_rx_coils, n_adc), dtype=np.complex128)
    # Accumulate voxel-splatted final & checkpoint magnetization across chunks
    nvox = int(np.prod(shape3))
    splat_final_num = np.zeros((3, nvox), dtype=np.float64)
    splat_final_den = np.zeros(nvox, dtype=np.float64)
    splat_ckpt_num = np.zeros((n_checkpoints, 3, nvox), dtype=np.float64)
    splat_ckpt_den = np.zeros((n_checkpoints, nvox), dtype=np.float64)

    # Also keep direct per-active-voxel arrays when explicit positions are used
    explicit_pos = bool(getattr(phantom, "has_explicit_positions", False))
    final_active = np.empty((n_active, 3), dtype=np.float64)
    checkpoints_active = np.empty((n_checkpoints, n_active, 3), dtype=checkpoint_dtype)

    snap_pos_chunks = []
    snap_mag_chunks = []
    snap_comp_chunks = []
    snap_w_chunks = []

    if status_callback is not None:
        dev_label = (
            f"Apple Metal Moving-Spin ({device_info.get('device_name', 'GPU')})"
            if actual_backend == "metal"
            else f"Float64 CPU Moving-Spin ({num_threads} thread(s))"
        )
        status_callback(
            f"Running {bytecode.n_ops:,} motion-aware ops across "
            f"{n_active * spins_per_voxel:,} moving spins on {dev_label}…"
        )
    if progress_callback is not None:
        progress_callback(0, n_active)

    kernel_total_s = 0.0
    gpu_total_s = 0.0
    chunks_executed = 0
    particle_offset = 0

    for start in range(0, n_active, chunk_voxels):
        if cancel_callback is not None and cancel_callback():
            raise RuntimeError("sequence simulation cancelled")
        end = min(n_active, start + chunk_voxels)
        parent_count = end - start

        if sampling_enabled:
            if sampling.varies_per_voxel:
                chunk_offsets_m = sampling.voxel_offsets_m(
                    voxel_basis_m, active_voxel_indices[start:end]
                )
            else:
                chunk_offsets_m = np.tile(subvoxel_offsets_m, (parent_count, 1))
            c_pos = (
                np.repeat(positions[start:end], spins_per_voxel, axis=0)
                + chunk_offsets_m
            )
            c_r1 = np.repeat(r1_all[start:end], spins_per_voxel)
            c_r2 = np.repeat(r2_all[start:end], spins_per_voxel)
            c_df = np.repeat(df_all[start:end], spins_per_voxel)
            c_subw = np.tile(subvoxel_weights, parent_count)
            c_pd = np.repeat(pd_all[start:end], spins_per_voxel) * c_subw
            c_tx = (
                np.repeat(tx_all[start:end], spins_per_voxel)
                if has_spatial_tx
                else None
            )
            c_rx = (
                np.repeat(rx_all[:, start:end], spins_per_voxel, axis=1)
                if has_spatial_rx
                else None
            )
            c_m0 = np.repeat(m0_all[start:end], spins_per_voxel, axis=0)
            c_eq = (
                None
                if equilibrium_active is None
                else np.repeat(equilibrium_active[start:end], spins_per_voxel)
            )
            c_parent_local = np.repeat(
                np.arange(parent_count, dtype=np.int64), spins_per_voxel
            )
            c_vox_idx = np.repeat(active_voxel_indices[start:end], spins_per_voxel)
        else:
            c_pos = positions[start:end]
            c_r1 = r1_all[start:end]
            c_r2 = r2_all[start:end]
            c_df = df_all[start:end]
            c_subw = np.ones(parent_count, dtype=np.float64)
            c_pd = pd_all[start:end]
            c_tx = tx_all[start:end] if has_spatial_tx else None
            c_rx = rx_all[:, start:end] if has_spatial_rx else None
            c_m0 = m0_all[start:end]
            c_eq = None if equilibrium_active is None else equilibrium_active[start:end]
            c_parent_local = np.arange(parent_count, dtype=np.int64)
            c_vox_idx = active_voxel_indices[start:end]

        (
            c_pos,
            c_r1,
            c_r2,
            c_df,
            c_pd,
            c_splat_w,
            c_tx,
            c_rx,
            c_m0,
            c_eq,
            comp,
            c_parent_local,
        ) = _expand_single_pool_chunk(
            c_pos=c_pos,
            c_r1=c_r1,
            c_r2=c_r2,
            c_df=c_df,
            c_subw=c_subw,
            c_pd=c_pd,
            c_tx=c_tx,
            c_rx=c_rx,
            c_m0=c_m0,
            c_eq=c_eq,
            parent_local_idx=c_parent_local,
            vox_indices=c_vox_idx,
            nvox=nvox,
            voxel_volume_scale=(
                float(phantom.voxel_volume_m3)
                if signal_weighting == "voxel_volume"
                else 1.0
            ),
            comp_motion=comp_motion,
        )

        n_part = int(c_pos.shape[0])
        px = np.ascontiguousarray(c_pos[:, 0], dtype=np.float64)
        py = np.ascontiguousarray(c_pos[:, 1], dtype=np.float64)
        pz = np.ascontiguousarray(c_pos[:, 2], dtype=np.float64)
        mx = np.ascontiguousarray(c_m0[:, 0].reshape(1, n_part), dtype=np.float64)
        my = np.ascontiguousarray(c_m0[:, 1].reshape(1, n_part), dtype=np.float64)
        mz = np.ascontiguousarray(c_m0[:, 2].reshape(1, n_part), dtype=np.float64)
        comp = np.ascontiguousarray(comp, dtype=np.int32)
        fin_px = np.empty(n_part, dtype=np.float64)
        fin_py = np.empty(n_part, dtype=np.float64)
        fin_pz = np.empty(n_part, dtype=np.float64)

        sig_re = np.zeros((1, n_rx_coils, n_adc), dtype=np.float64)
        sig_im = np.zeros((1, n_rx_coils, n_adc), dtype=np.float64)

        if n_checkpoints > 0:
            ckpt_mx = np.empty((n_checkpoints, 1, n_part), dtype=np.float64)
            ckpt_my = np.empty((n_checkpoints, 1, n_part), dtype=np.float64)
            ckpt_mz = np.empty((n_checkpoints, 1, n_part), dtype=np.float64)
            ckpt_px = np.empty((n_checkpoints, n_part), dtype=np.float64)
            ckpt_py = np.empty((n_checkpoints, n_part), dtype=np.float64)
            ckpt_pz = np.empty((n_checkpoints, n_part), dtype=np.float64)
            ckpt_comp = np.empty((n_checkpoints, n_part), dtype=np.int32)
        else:
            ckpt_mx = ckpt_my = ckpt_mz = None
            ckpt_px = ckpt_py = ckpt_pz = ckpt_comp = None

        motion_dict = _build_motion_dict(
            comp_motion,
            config=cfg,
            bounds_min=bmin,
            bounds_max=bmax,
            particle_id_offset=particle_offset,
        )
        # If grid has b0_hz, don't double-count per-spin df!
        per_spin_df = None if ("b0_hz" in grid_dict and has_grid_fields) else c_df

        payload = {
            "npools": 1,
            "track_conc": False,
            "ncoils": n_rx_coils,
            "use_grid_fields": has_grid_fields,
            "equilibrium": 1.0,
            "num_threads": max(1, int(num_threads)),
            "px": px,
            "py": py,
            "pz": pz,
            "r1": c_r1,
            "r2": c_r2,
            "df": per_spin_df,
            "weight": c_pd,
            "eq_mz": c_eq,
            "tx_re": (
                None
                if (has_grid_fields or c_tx is None)
                else np.ascontiguousarray(c_tx.real, dtype=np.float64)
            ),
            "tx_im": (
                None
                if (has_grid_fields or c_tx is None)
                else np.ascontiguousarray(c_tx.imag, dtype=np.float64)
            ),
            "rx_re": (
                None
                if (has_grid_fields or c_rx is None)
                else np.ascontiguousarray(c_rx.real, dtype=np.float64)
            ),
            "rx_im": (
                None
                if (has_grid_fields or c_rx is None)
                else np.ascontiguousarray(c_rx.imag, dtype=np.float64)
            ),
            "compartment": comp,
            "mx": mx,
            "my": my,
            "mz": mz,
            "ops": bytecode.ops,
            "op_t_start_s": bytecode.op_t_start_s,
            "rf_steps": bytecode.rf_steps,
            "nadc": n_adc,
            "adc_demod_re": demod_re,
            "adc_demod_im": demod_im,
            "sig_re": sig_re,
            "sig_im": sig_im,
            "ncheckpoints": n_checkpoints,
            "ckpt_mx": ckpt_mx,
            "ckpt_my": ckpt_my,
            "ckpt_mz": ckpt_mz,
            "ckpt_px": ckpt_px,
            "ckpt_py": ckpt_py,
            "ckpt_pz": ckpt_pz,
            "ckpt_comp": ckpt_comp,
            "final_phys_px": fin_px,
            "final_phys_py": fin_py,
            "final_phys_pz": fin_pz,
            "grid": grid_dict,
            "motion": motion_dict,
        }

        k_started = perf_counter()
        if actual_backend == "metal":
            gpu_s = runner_fn(payload)
            gpu_total_s += float(gpu_s)
        else:
            runner_fn(payload)
        kernel_total_s += perf_counter() - k_started
        chunks_executed += 1
        particle_offset += n_part

        coil_signal += sig_re[0] + 1j * sig_im[0]

        if explicit_pos:
            if n_part == parent_count:
                final_active[start:end] = np.column_stack((mx[0], my[0], mz[0]))
                if n_checkpoints > 0:
                    checkpoints_active[:, start:end] = np.stack(
                        (ckpt_mx[:, 0, :], ckpt_my[:, 0, :], ckpt_mz[:, 0, :]), axis=-1
                    ).astype(checkpoint_dtype, copy=False)
            else:
                num_f = np.zeros((parent_count, 3), dtype=np.float64)
                den_f = np.zeros(parent_count, dtype=np.float64)
                ok_e = (comp != PARTICLE_UNBORN) & (comp != PARTICLE_EXITED)
                if np.any(ok_e):
                    pidx = c_parent_local[ok_e]
                    we = c_splat_w[ok_e]
                    np.add.at(num_f[:, 0], pidx, mx[0, ok_e] * we)
                    np.add.at(num_f[:, 1], pidx, my[0, ok_e] * we)
                    np.add.at(num_f[:, 2], pidx, mz[0, ok_e] * we)
                    np.add.at(den_f, pidx, we)
                    nz_e = den_f > 0.0
                    num_f[nz_e] /= den_f[nz_e, None]
                final_active[start:end] = num_f
                for cidx in range(n_checkpoints):
                    num_c = np.zeros((parent_count, 3), dtype=np.float64)
                    den_c = np.zeros(parent_count, dtype=np.float64)
                    cc = ckpt_comp[cidx]
                    ok_c = (cc != PARTICLE_UNBORN) & (cc != PARTICLE_EXITED)
                    if np.any(ok_c):
                        pidx = c_parent_local[ok_c]
                        we = c_splat_w[ok_c]
                        np.add.at(num_c[:, 0], pidx, ckpt_mx[cidx, 0, ok_c] * we)
                        np.add.at(num_c[:, 1], pidx, ckpt_my[cidx, 0, ok_c] * we)
                        np.add.at(num_c[:, 2], pidx, ckpt_mz[cidx, 0, ok_c] * we)
                        np.add.at(den_c, pidx, we)
                        nz_c = den_c > 0.0
                        num_c[nz_c] /= den_c[nz_c, None]
                    checkpoints_active[cidx, start:end] = num_c.astype(
                        checkpoint_dtype, copy=False
                    )
        else:
            # Splat final particle states to 3D grid (weighted average per voxel)
            A = inv_affine_12.reshape(3, 4)
            nx, ny, nz = shape3
            fi = np.floor(
                A[0, 0] * fin_px + A[0, 1] * fin_py + A[0, 2] * fin_pz + A[0, 3] + 0.5
            ).astype(np.int64)
            fj = np.floor(
                A[1, 0] * fin_px + A[1, 1] * fin_py + A[1, 2] * fin_pz + A[1, 3] + 0.5
            ).astype(np.int64)
            fk = np.floor(
                A[2, 0] * fin_px + A[2, 1] * fin_py + A[2, 2] * fin_pz + A[2, 3] + 0.5
            ).astype(np.int64)
            ok = (
                (fi >= 0)
                & (fi < nx)
                & (fj >= 0)
                & (fj < ny)
                & (fk >= 0)
                & (fk < nz)
                & (comp != PARTICLE_UNBORN)
                & (comp != PARTICLE_EXITED)
            )
            if np.any(ok):
                fidx = (fi[ok] * ny + fj[ok]) * nz + fk[ok]
                w = c_splat_w[ok]
                np.add.at(splat_final_num[0], fidx, mx[0, ok] * w)
                np.add.at(splat_final_num[1], fidx, my[0, ok] * w)
                np.add.at(splat_final_num[2], fidx, mz[0, ok] * w)
                np.add.at(splat_final_den, fidx, w)

            for cidx in range(n_checkpoints):
                cpx, cpy, cpz = ckpt_px[cidx], ckpt_py[cidx], ckpt_pz[cidx]
                cc = ckpt_comp[cidx]
                cfi = np.floor(
                    A[0, 0] * cpx + A[0, 1] * cpy + A[0, 2] * cpz + A[0, 3] + 0.5
                ).astype(np.int64)
                cfj = np.floor(
                    A[1, 0] * cpx + A[1, 1] * cpy + A[1, 2] * cpz + A[1, 3] + 0.5
                ).astype(np.int64)
                cfk = np.floor(
                    A[2, 0] * cpx + A[2, 1] * cpy + A[2, 2] * cpz + A[2, 3] + 0.5
                ).astype(np.int64)
                cok = (
                    (cfi >= 0)
                    & (cfi < nx)
                    & (cfj >= 0)
                    & (cfj < ny)
                    & (cfk >= 0)
                    & (cfk < nz)
                    & (cc != PARTICLE_UNBORN)
                    & (cc != PARTICLE_EXITED)
                )
                if np.any(cok):
                    cfidx = (cfi[cok] * ny + cfj[cok]) * nz + cfk[cok]
                    w = c_splat_w[cok]
                    np.add.at(splat_ckpt_num[cidx, 0], cfidx, ckpt_mx[cidx, 0, cok] * w)
                    np.add.at(splat_ckpt_num[cidx, 1], cfidx, ckpt_my[cidx, 0, cok] * w)
                    np.add.at(splat_ckpt_num[cidx, 2], cfidx, ckpt_mz[cidx, 0, cok] * w)
                    np.add.at(splat_ckpt_den[cidx], cfidx, w)

        if cfg.return_particle_snapshots:
            # Capture checkpoints + final state
            if n_checkpoints > 0:
                pos_c = np.concatenate(
                    (
                        np.stack((ckpt_px, ckpt_py, ckpt_pz), axis=-1),
                        np.stack((fin_px, fin_py, fin_pz), axis=-1)[None, :, :],
                    ),
                    axis=0,
                )
                mag_c = np.concatenate(
                    (
                        np.stack((ckpt_mx, ckpt_my, ckpt_mz), axis=-1),
                        np.stack((mx, my, mz), axis=-1)[None, :, :, :],
                    ),
                    axis=0,
                )
                comp_c = np.concatenate((ckpt_comp, comp[None, :]), axis=0)
            else:
                pos_c = np.stack((fin_px, fin_py, fin_pz), axis=-1)[None, :, :]
                mag_c = np.stack((mx, my, mz), axis=-1)[None, :, :, :]
                comp_c = comp[None, :]
            snap_pos_chunks.append(pos_c)
            snap_mag_chunks.append(mag_c)
            snap_comp_chunks.append(comp_c)
            snap_w_chunks.append(c_pd)

        if progress_callback is not None:
            progress_callback(end, n_active)
        if preview_callback is not None:
            partial = coil_signal[0] if n_rx_coils == 1 else coil_signal
            preview_callback(end / n_active, np.array(partial, copy=True))

    if not explicit_pos:
        nz_f = splat_final_den > 0.0
        splat_final = np.zeros((nvox, 3), dtype=np.float64)
        splat_final[nz_f, 0] = splat_final_num[0, nz_f] / splat_final_den[nz_f]
        splat_final[nz_f, 1] = splat_final_num[1, nz_f] / splat_final_den[nz_f]
        splat_final[nz_f, 2] = splat_final_num[2, nz_f] / splat_final_den[nz_f]
        final_active = splat_final[active_voxel_indices]

        if n_checkpoints > 0:
            for cidx in range(n_checkpoints):
                nz_c = splat_ckpt_den[cidx] > 0.0
                grid_c = np.zeros((nvox, 3), dtype=np.float64)
                grid_c[nz_c, 0] = (
                    splat_ckpt_num[cidx, 0, nz_c] / splat_ckpt_den[cidx, nz_c]
                )
                grid_c[nz_c, 1] = (
                    splat_ckpt_num[cidx, 1, nz_c] / splat_ckpt_den[cidx, nz_c]
                )
                grid_c[nz_c, 2] = (
                    splat_ckpt_num[cidx, 2, nz_c] / splat_ckpt_den[cidx, nz_c]
                )
                checkpoints_active[cidx] = grid_c[active_voxel_indices].astype(
                    checkpoint_dtype, copy=False
                )

    output = StaticComponentOutput(
        signal=coil_signal,
        final_active=final_active,
        checkpoints_active=checkpoints_active,
    )
    metadata = {
        "sequence_kernel": actual_backend,
        "native_sequence_kernel": actual_backend,
        "motion_active": True,
        "motion_flags": int(comp_motion.flags),
        "motion_timestep_s": float(cfg.motion_timestep_s),
        "idle_motion_timestep_s": cfg.idle_motion_timestep_s,
        "motion_seed": int(cfg.seed),
        "numerical_contract": (
            "mixed-ds" if actual_backend == "metal" else "strict-float64"
        ),
        "sequence_compile_s": float(sequence_compile_s),
        "bytecode_compile_s": float(bytecode_compile_s),
        "moving_kernel_s": float(kernel_total_s),
        "moving_chunks": int(chunks_executed),
        **bytecode.to_metadata(),
    }
    if actual_backend == "metal":
        metadata["metal_gpu_s"] = float(gpu_total_s)
        metadata["metal_device"] = device_info
    if fallback_reason is not None:
        metadata["moving_backend_fallback_reason"] = fallback_reason
    if cfg.return_particle_snapshots:
        t_snaps = np.concatenate(
            (
                np.asarray(compiled.checkpoint_times_s, dtype=np.float64),
                [float(compiled.duration_s)],
            )
        )
        metadata["particle_snapshot"] = ParticleSnapshot(
            times_s=t_snaps,
            positions_m=np.concatenate(snap_pos_chunks, axis=1),
            magnetization=np.concatenate(snap_mag_chunks, axis=2),
            concentration=None,
            compartment=np.concatenate(snap_comp_chunks, axis=1),
            weights=np.concatenate(snap_w_chunks, axis=0),
        )
    return output, metadata


def run_moving_dynamic_backend(
    program,
    compiled,
    phantom,
    motion: CompositeMotion,
    *,
    backend: str = "metal",
    config: MovingSpinConfig | None = None,
    signal_weighting: str = "voxel",
    spoiler_mode: str = "ideal",
    checkpoint_dtype=np.float64,
    num_threads: int = 1,
    sequence_compile_s: float = 0.0,
    progress_callback=None,
    preview_callback=None,
    cancel_callback=None,
    status_callback=None,
) -> SequenceSimulationResult:
    """Run a multi-pool Lagrangian moving-spin simulation on Metal GPU or CPU Float64."""
    cfg = MovingSpinConfig() if config is None else config
    actual_backend, runner_fn, device_info, fallback_reason = _load_moving_backend(
        backend
    )

    bc_started = perf_counter()
    bytecode = compile_bytecode(
        compiled,
        ideal_crush=(spoiler_mode == "ideal"),
        motion_active=True,
    )
    bytecode_compile_s = perf_counter() - bc_started

    shape3, _, _, inv_affine_12, voxel_size3, bmin, bmax = _phantom_grid_geometry(
        phantom
    )
    nx, ny, nz = shape3
    nvox = nx * ny * nz
    npools = int(len(phantom.pools))
    if npools > 8:
        raise ValueError(
            f"moving multi-pool backend supports at most 8 pools, got {npools}"
        )

    n_adc = int(compiled.adc_times_s.size)
    n_checkpoints = int(compiled.checkpoint_times_s.size)
    checkpoint_dtype = np.dtype(checkpoint_dtype)

    pool_names = tuple(pool.name for pool in phantom.pools)
    pool_r1 = [1.0 / float(pool.t1) for pool in phantom.pools]
    pool_r2 = [1.0 / float(pool.t2) for pool in phantom.pools]
    pool_offsets = [
        float(phantom.get_frequency_offset(pool.name)) for pool in phantom.pools
    ]

    # Spatial Tx / Rx / B0 / chemical shift / conversion maps on 3D grid
    tx_map = getattr(phantom, "tx_sensitivity_map", None)
    rx_maps = getattr(phantom, "rx_sensitivity_maps", None)
    n_rx_coils = 1 if rx_maps is None else int(np.asarray(rx_maps).shape[0])

    grid_dict: dict = {
        "nx": nx,
        "ny": ny,
        "nz": nz,
        "inv_affine": inv_affine_12,
        "voxel_size_m": voxel_size3,
    }
    b0_hz = phantom.b0_offset_hz() if hasattr(phantom, "b0_offset_hz") else None
    if b0_hz is not None and np.any(b0_hz != 0.0):
        grid_dict["b0_hz"] = np.ascontiguousarray(b0_hz, dtype=np.float64).reshape(
            shape3
        )

    chem_hz = (
        phantom.pool_shift_offsets_hz()
        if hasattr(phantom, "pool_shift_offsets_hz")
        else None
    )
    if chem_hz is not None and np.any(chem_hz != 0.0):
        grid_dict["pool_chem_hz"] = np.ascontiguousarray(
            chem_hz, dtype=np.float64
        ).reshape((npools, *shape3))

    if tx_map is not None:
        tx_arr = np.ascontiguousarray(tx_map, dtype=np.complex128).reshape(shape3)
        if not np.all(tx_arr == 1.0):
            grid_dict["tx_re"] = np.ascontiguousarray(tx_arr.real, dtype=np.float64)
            grid_dict["tx_im"] = np.ascontiguousarray(tx_arr.imag, dtype=np.float64)

    if rx_maps is not None:
        rx_arr = np.ascontiguousarray(rx_maps, dtype=np.complex128).reshape(
            (n_rx_coils, *shape3)
        )
        if not np.all(rx_arr == 1.0):
            grid_dict["rx_re"] = np.ascontiguousarray(rx_arr.real, dtype=np.float64)
            grid_dict["rx_im"] = np.ascontiguousarray(rx_arr.imag, dtype=np.float64)

    if npools > 1:
        conv_maps = np.zeros((npools - 1, *shape3), dtype=np.float64)
        conv_maps[0] = np.asarray(phantom.kpl_map_s_inv, dtype=np.float64).reshape(
            shape3
        )
        if npools >= 3 and hasattr(phantom, "kpa_map_s_inv"):
            kpa = getattr(phantom, "kpa_map_s_inv")
            if kpa is not None:
                conv_maps[1] = np.asarray(kpa, dtype=np.float64).reshape(shape3)
        if np.any(conv_maps != 0.0):
            grid_dict["conv_maps"] = np.ascontiguousarray(conv_maps, dtype=np.float64)

    if motion.velocity is not None and motion.velocity.velocity_map_m_s is not None:
        vmap = np.asarray(motion.velocity.velocity_map_m_s, dtype=np.float64).reshape(
            (*shape3, 3)
        )
        grid_dict["vel_x"] = np.ascontiguousarray(vmap[..., 0], dtype=np.float64)
        grid_dict["vel_y"] = np.ascontiguousarray(vmap[..., 1], dtype=np.float64)
        grid_dict["vel_z"] = np.ascontiguousarray(vmap[..., 2], dtype=np.float64)

    _populate_diffusion_grid(grid_dict, motion.diffusion, shape3)

    # Time- and compartment-dependent DCE contrast relaxation (1H Gd-DOTA, etc.)
    contrast_active = False
    contrast_n_epochs = 0
    contrast_n_compartments = 0
    contrast_epoch0 = 0
    contrast_arterial_comp = -1
    contrast_venous_comp = -1
    contrast_t_offset_s = 0.0
    contrast_step_s = 0.0
    contrast_table = None
    contrast_obj = getattr(phantom, "contrast_relaxation", None)
    if contrast_obj is not None:
        cmap = np.ascontiguousarray(
            contrast_obj.compartment_map, dtype=np.int32
        ).reshape(shape3)
        t_offset = float(getattr(phantom, "kinetics_time_offset_s", 0.0))
        step_s = float(contrast_obj.step_s)
        dur_s = float(compiled.duration_s)
        ep0 = int(np.floor((0.0 + t_offset) / step_s))
        ep1 = int(np.floor((dur_s + t_offset) / step_s))
        epochs = np.arange(ep0, ep1 + 1, dtype=np.float64)
        table = np.ascontiguousarray(
            contrast_obj.rates_at((epochs + 0.5) * step_s), dtype=np.float64
        )
        if np.any(cmap >= 0) and table.size > 0 and np.any(table != 0.0):
            contrast_active = True
            contrast_n_epochs = int(table.shape[0])
            contrast_n_compartments = int(table.shape[1])
            contrast_epoch0 = int(ep0)
            contrast_t_offset_s = t_offset
            contrast_step_s = step_s
            contrast_table = table
            grid_dict["contrast_compartment_map"] = cmap
            for idx, cname in enumerate(getattr(contrast_obj, "compartment_names", ())):
                low = str(cname).strip().lower()
                if contrast_arterial_comp < 0 and "arterial" in low:
                    contrast_arterial_comp = int(idx)
                elif contrast_venous_comp < 0 and "venous" in low:
                    contrast_venous_comp = int(idx)

    # Resolve vascular blood pool index (default 0, or matching blood_pool_name / "Blood water")
    vascular = motion.vascular
    blood_pool_idx = 0
    if vascular is not None and vascular.blood_pool_name is not None:
        if vascular.blood_pool_name not in pool_names:
            raise ValueError(
                f"vascular.blood_pool_name={vascular.blood_pool_name!r} not in phantom pools {pool_names}"
            )
        blood_pool_idx = pool_names.index(vascular.blood_pool_name)
    elif "Blood water" in pool_names:
        blood_pool_idx = pool_names.index("Blood water")

    # Seed particles from vascular bolus/prefill (and/or stationary tissue background)
    vessel_arrays = _pack_vascular_arrays(vascular) if vascular is not None else None
    voxel_volume_m3 = float(phantom.voxel_volume_m3)
    n_stationary_particles = 0
    n_vascular_particles = 0

    def _extract_initial_tissue_particles(*, exclude_blood_pool: bool):
        init_m = np.stack(
            [
                np.asarray(
                    phantom.initial_concentration_maps[name], dtype=np.float64
                ).ravel()
                for name in pool_names
            ],
            axis=0,
        )
        if phantom.initial_spin_density_maps is not None:
            init_c = np.stack(
                [
                    np.asarray(
                        phantom.initial_spin_density_maps[name], dtype=np.float64
                    ).ravel()
                    for name in pool_names
                ],
                axis=0,
            )
        else:
            init_c = init_m.copy()
        if exclude_blood_pool:
            if npools > 1:
                init_m[blood_pool_idx, :] = 0.0
                init_c[blood_pool_idx, :] = 0.0
            elif hasattr(phantom, "vessel_mask") and phantom.vessel_mask is not None:
                vmask = np.asarray(phantom.vessel_mask, dtype=bool).ravel()
                if vmask.size == init_m.shape[1]:
                    init_m[:, vmask] = 0.0
                    init_c[:, vmask] = 0.0
        active_mask = np.any(init_m > 0.0, axis=0) | np.any(init_c > 0.0, axis=0)
        active_idx = np.flatnonzero(active_mask)
        return init_m, init_c, active_idx

    if vascular is not None:
        n_bolus = int(
            cfg.num_particles
            if cfg.num_particles is not None
            else vascular.num_particles
        )
        if vascular.prefill_vessels:
            seeded = vascular.seed_prefilled_vessels(
                n_bolus,
                seed=cfg.seed,
                voxel_volume_m3=voxel_volume_m3,
            )
            v_mx = np.zeros((npools, n_bolus), dtype=np.float64)
            v_my = np.zeros((npools, n_bolus), dtype=np.float64)
            v_mz = np.zeros((npools, n_bolus), dtype=np.float64)
            v_mc = np.zeros((npools, n_bolus), dtype=np.float64)
            eq_pol = float(phantom.equilibrium_polarization)
            v_mc[blood_pool_idx, :] = seeded["weights"]
            v_mz[blood_pool_idx, :] = seeded["weights"] * eq_pol
        else:
            seeded = vascular.seed_bolus_particles(
                n_bolus,
                seed=cfg.seed,
                duration_s=float(compiled.duration_s),
                voxel_volume_m3=voxel_volume_m3,
            )
            v_mx = np.zeros((npools, n_bolus), dtype=np.float64)
            v_my = np.zeros((npools, n_bolus), dtype=np.float64)
            v_mz = np.zeros((npools, n_bolus), dtype=np.float64)
            v_mc = np.zeros((npools, n_bolus), dtype=np.float64)

        n_vascular_particles = n_bolus
        total_dose_mol = float(seeded["total_dose_mol"])

        if vascular.include_stationary_tissue:
            init_m, init_c, s_idx = _extract_initial_tissue_particles(
                exclude_blood_pool=bool(
                    vascular.prefill_vessels and vascular.stationary_exclude_vessels
                )
            )
            n_stat = int(s_idx.size)
            n_stationary_particles = n_stat
            if n_stat > 0:
                s_pos = np.ascontiguousarray(phantom.positions[s_idx], dtype=np.float64)
                s_birth = np.full(n_stat, -1e30, dtype=np.float64)
                s_pol = np.ones(n_stat, dtype=np.float64)
                s_w = np.ones(n_stat, dtype=np.float64)
                s_eid = np.zeros(n_stat, dtype=np.int32)
                s_es = np.zeros(n_stat, dtype=np.float64)
                s_rn = np.zeros(n_stat, dtype=np.float64)
                s_az = np.zeros(n_stat, dtype=np.float64)
                s_comp = np.full(n_stat, PARTICLE_STATIC, dtype=np.int32)
                s_mx = np.zeros((npools, n_stat), dtype=np.float64)
                s_my = np.zeros((npools, n_stat), dtype=np.float64)
                s_mz = np.ascontiguousarray(init_m[:, s_idx], dtype=np.float64)
                s_mc = np.ascontiguousarray(init_c[:, s_idx], dtype=np.float64)

                all_pos = np.concatenate((s_pos, seeded["positions_m"]), axis=0)
                all_birth = np.concatenate((s_birth, seeded["birth_time_s"]), axis=0)
                all_pol = np.concatenate((s_pol, seeded["init_polarization"]), axis=0)
                all_w = np.concatenate((s_w, seeded["weights"]), axis=0)
                all_edge_id = np.concatenate((s_eid, seeded["edge_id"]), axis=0)
                all_edge_s = np.concatenate((s_es, seeded["edge_s_m"]), axis=0)
                all_rnorm = np.concatenate((s_rn, seeded["radial_norm"]), axis=0)
                all_azim = np.concatenate((s_az, seeded["azimuth"]), axis=0)
                all_comp = np.concatenate((s_comp, seeded["compartment"]), axis=0)
                all_mx = np.concatenate((s_mx, v_mx), axis=1)
                all_my = np.concatenate((s_my, v_my), axis=1)
                all_mz = np.concatenate((s_mz, v_mz), axis=1)
                all_mc = np.concatenate((s_mc, v_mc), axis=1)
            else:
                all_pos = seeded["positions_m"]
                all_birth = seeded["birth_time_s"]
                all_pol = seeded["init_polarization"]
                all_w = seeded["weights"]
                all_edge_id = seeded["edge_id"]
                all_edge_s = seeded["edge_s_m"]
                all_rnorm = seeded["radial_norm"]
                all_azim = seeded["azimuth"]
                all_comp = seeded["compartment"]
                all_mx, all_my, all_mz, all_mc = v_mx, v_my, v_mz, v_mc
        else:
            all_pos = seeded["positions_m"]
            all_birth = seeded["birth_time_s"]
            all_pol = seeded["init_polarization"]
            all_w = seeded["weights"]
            all_edge_id = seeded["edge_id"]
            all_edge_s = seeded["edge_s_m"]
            all_rnorm = seeded["radial_norm"]
            all_azim = seeded["azimuth"]
            all_comp = seeded["compartment"]
            all_mx, all_my, all_mz, all_mc = v_mx, v_my, v_mz, v_mc
    else:
        # Non-vascular dynamic moving-spin run (e.g. diffusing/flowing multi-pool phantom)
        init_m, init_c, active_idx = _extract_initial_tissue_particles(
            exclude_blood_pool=False
        )
        if active_idx.size == 0:
            raise ValueError("dynamic moving-spin phantom has no active voxels")
        n_part_total = int(active_idx.size)
        all_pos = np.ascontiguousarray(phantom.positions[active_idx], dtype=np.float64)
        all_birth = None
        all_pol = None
        all_w = np.ones(n_part_total, dtype=np.float64)
        all_edge_id = None
        all_edge_s = None
        all_rnorm = None
        all_azim = None
        if motion.velocity is not None and motion.velocity.has_nonzero_motion:
            if motion.velocity.stationary_mask is not None:
                smask = _lookup_voxel_map(
                    motion.velocity.stationary_mask,
                    active_idx,
                    nvox,
                    "stationary_mask",
                    bool,
                )
                all_comp = np.where(smask, PARTICLE_STATIC, PARTICLE_FLOW).astype(
                    np.int32
                )
            else:
                all_comp = np.full(n_part_total, PARTICLE_FLOW, dtype=np.int32)
        else:
            all_comp = np.full(n_part_total, PARTICLE_STATIC, dtype=np.int32)
        all_mx = np.zeros((npools, n_part_total), dtype=np.float64)
        all_my = np.zeros((npools, n_part_total), dtype=np.float64)
        all_mz = np.ascontiguousarray(init_m[:, active_idx], dtype=np.float64)
        all_mc = np.ascontiguousarray(init_c[:, active_idx], dtype=np.float64)

        if motion.diffusion is not None and motion.diffusion.has_ivim:
            f_ivim = _lookup_voxel_map(
                motion.diffusion.perfusion_fraction,
                active_idx,
                nvox,
                "perfusion_fraction",
                np.float64,
            )
            is_stat = all_comp == PARTICLE_STATIC
            t_idx = np.flatnonzero((~is_stat) | (f_ivim < 1.0))
            p_idx = np.flatnonzero(is_stat & (f_ivim > 0.0))
            if p_idx.size > 0:
                idx_all = np.concatenate((t_idx, p_idx))
                sc_t = np.where(is_stat[t_idx], 1.0 - f_ivim[t_idx], 1.0)
                sc_p = f_ivim[p_idx]
                sc_all = np.concatenate((sc_t, sc_p))
                all_pos = all_pos[idx_all]
                all_w = all_w[idx_all]
                all_comp = np.concatenate(
                    (
                        all_comp[t_idx],
                        np.full(p_idx.size, PARTICLE_IVIM_PSEUDO, dtype=np.int32),
                    )
                )
                all_mx = all_mx[:, idx_all] * sc_all[None, :]
                all_my = all_my[:, idx_all] * sc_all[None, :]
                all_mz = all_mz[:, idx_all] * sc_all[None, :]
                all_mc = all_mc[:, idx_all] * sc_all[None, :]

        n_stationary_particles = int(np.sum(all_comp == PARTICLE_STATIC))
        total_dose_mol = float(np.sum(all_mc) * voxel_volume_m3)

    n_total = int(all_pos.shape[0])
    signal_scale = voxel_volume_m3 if signal_weighting == "voxel_volume" else 1.0
    demod_re = np.ascontiguousarray(compiled.adc_demodulation.real, dtype=np.float64)
    demod_im = np.ascontiguousarray(compiled.adc_demodulation.imag, dtype=np.float64)

    # Disjoint single-pool fast path: when there is zero inter-pool conversion
    # (kPL == kPA == 0, e.g. 8-pool 1H MousePerfusionPhantom) and every particle
    # occupies at most one pool, group particles by pool and execute the lean
    # FC_NPOOLS=1 kernel (~8-12x faster on Metal GPU and 8x less snapshot RAM).
    can_use_disjoint_single_pool = False
    pool_groups: list[tuple[int | None, np.ndarray]] = []
    if npools > 1 and "conv_maps" not in grid_dict:
        active_pools_per_part = np.sum((all_mc != 0.0) | (all_mz != 0.0), axis=0)
        if int(np.max(active_pools_per_part)) <= 1:
            can_use_disjoint_single_pool = True
            mag_score = np.abs(all_mc) + np.abs(all_mz)
            has_any = np.any(mag_score > 0.0, axis=0)
            part_pool_id = np.where(
                has_any, np.argmax(mag_score, axis=0), blood_pool_idx
            ).astype(np.int32)
            for pid in range(npools):
                p_sel = np.flatnonzero(part_pool_id == pid)
                if p_sel.size > 0:
                    pool_groups.append((pid, p_sel))
    if not can_use_disjoint_single_pool:
        pool_groups.append((None, np.arange(n_total, dtype=np.int64)))

    interactive = progress_callback is not None or preview_callback is not None
    eff_npools = 1 if can_use_disjoint_single_pool else npools
    chunk_size = _compute_moving_chunk_size(
        n_total,
        bytecode=bytecode,
        effective_npools=eff_npools,
        actual_backend=actual_backend,
        interactive=interactive,
        spins_per_voxel=1,
        motion_active=bool(motion.flags != 0),
        motion_timestep_s=cfg.motion_timestep_s,
        idle_motion_timestep_s=cfg.idle_motion_timestep_s,
        track_conc=True,
        n_checkpoints=n_checkpoints,
    )

    species_signal_full = np.zeros((npools, n_rx_coils, n_adc), dtype=np.complex128)
    final_pool_grid = np.zeros((npools, 3, *shape3), dtype=np.float64)
    final_conc_grid = np.zeros((npools, *shape3), dtype=np.float64)
    ckpt_pool_grid = np.zeros((n_checkpoints, npools, 3, *shape3), dtype=np.float64)
    ckpt_conc_grid = np.zeros((n_checkpoints, npools, *shape3), dtype=np.float64)

    snap_pos_chunks = []
    snap_mag_chunks = []
    snap_conc_chunks = []
    snap_comp_chunks = []
    snap_w_chunks = []

    if status_callback is not None:
        dev_label = (
            f"Apple Metal Moving-Spin ({device_info.get('device_name', 'GPU')})"
            if actual_backend == "metal"
            else f"Float64 CPU Moving-Spin ({num_threads} thread(s))"
        )
        fast_note = (
            f", disjoint 1-pool fast path across {len(pool_groups)} active pool(s)"
            if can_use_disjoint_single_pool
            else ""
        )
        status_callback(
            f"Running {bytecode.n_ops:,} ops across {n_total:,} Lagrangian particles "
            f"({npools} pool(s){fast_note}) on {dev_label}…"
        )
    if progress_callback is not None:
        progress_callback(0, n_total)

    kernel_total_s = 0.0
    gpu_total_s = 0.0
    chunks_executed = 0
    completed_particles = 0
    full_pool_chem_hz = grid_dict.get("pool_chem_hz")

    for group_pid, group_idx in pool_groups:
        g_len = int(group_idx.size)
        g_chunk = min(g_len, chunk_size)
        run_npools = 1 if group_pid is not None else npools
        if group_pid is not None:
            run_pool_r1 = [pool_r1[group_pid]]
            run_pool_r2 = [pool_r2[group_pid]]
            run_pool_offsets = [pool_offsets[group_pid]]
            run_blood_pool_idx = 0
            if full_pool_chem_hz is not None:
                run_grid_dict = {
                    **grid_dict,
                    "pool_chem_hz": np.ascontiguousarray(
                        full_pool_chem_hz[group_pid : group_pid + 1], dtype=np.float64
                    ),
                }
            else:
                run_grid_dict = grid_dict
        else:
            run_pool_r1 = pool_r1
            run_pool_r2 = pool_r2
            run_pool_offsets = pool_offsets
            run_blood_pool_idx = blood_pool_idx
            run_grid_dict = grid_dict

        for g_start in range(0, g_len, g_chunk):
            if cancel_callback is not None and cancel_callback():
                raise RuntimeError("sequence simulation cancelled")
            g_end = min(g_len, g_start + g_chunk)
            sel = group_idx[g_start:g_end]
            nc = int(sel.size)

            px = np.ascontiguousarray(all_pos[sel, 0], dtype=np.float64)
            py = np.ascontiguousarray(all_pos[sel, 1], dtype=np.float64)
            pz = np.ascontiguousarray(all_pos[sel, 2], dtype=np.float64)
            if group_pid is not None:
                mx = np.ascontiguousarray(
                    all_mx[group_pid : group_pid + 1, sel], dtype=np.float64
                )
                my = np.ascontiguousarray(
                    all_my[group_pid : group_pid + 1, sel], dtype=np.float64
                )
                mz = np.ascontiguousarray(
                    all_mz[group_pid : group_pid + 1, sel], dtype=np.float64
                )
                mc = np.ascontiguousarray(
                    all_mc[group_pid : group_pid + 1, sel], dtype=np.float64
                )
            else:
                mx = np.ascontiguousarray(all_mx[:, sel], dtype=np.float64)
                my = np.ascontiguousarray(all_my[:, sel], dtype=np.float64)
                mz = np.ascontiguousarray(all_mz[:, sel], dtype=np.float64)
                mc = np.ascontiguousarray(all_mc[:, sel], dtype=np.float64)
            comp = np.ascontiguousarray(all_comp[sel], dtype=np.int32)
            fin_px = np.empty(nc, dtype=np.float64)
            fin_py = np.empty(nc, dtype=np.float64)
            fin_pz = np.empty(nc, dtype=np.float64)

            sig_re = np.zeros((run_npools, n_rx_coils, n_adc), dtype=np.float64)
            sig_im = np.zeros((run_npools, n_rx_coils, n_adc), dtype=np.float64)

            if n_checkpoints > 0:
                ckpt_mx = np.empty((n_checkpoints, run_npools, nc), dtype=np.float64)
                ckpt_my = np.empty((n_checkpoints, run_npools, nc), dtype=np.float64)
                ckpt_mz = np.empty((n_checkpoints, run_npools, nc), dtype=np.float64)
                ckpt_mc = np.empty((n_checkpoints, run_npools, nc), dtype=np.float64)
                ckpt_px = np.empty((n_checkpoints, nc), dtype=np.float64)
                ckpt_py = np.empty((n_checkpoints, nc), dtype=np.float64)
                ckpt_pz = np.empty((n_checkpoints, nc), dtype=np.float64)
                ckpt_comp = np.empty((n_checkpoints, nc), dtype=np.int32)
            else:
                ckpt_mx = ckpt_my = ckpt_mz = ckpt_mc = None
                ckpt_px = ckpt_py = ckpt_pz = ckpt_comp = None

            motion_dict = _build_motion_dict(
                motion,
                config=cfg,
                bounds_min=bmin,
                bounds_max=bmax,
                particle_id_offset=completed_particles,
                vessel_arrays=vessel_arrays,
                blood_pool_idx=run_blood_pool_idx,
            )

            payload = {
                "npools": run_npools,
                "track_conc": True,
                "ncoils": n_rx_coils,
                "use_grid_fields": True,
                "conversion_start_s": float(
                    phantom.conversion_start_on_sequence_timeline_s
                ),
                "pool_r1": run_pool_r1,
                "pool_r2": run_pool_r2,
                "pool_offset_hz": run_pool_offsets,
                "equilibrium": float(phantom.equilibrium_polarization),
                "num_threads": max(1, int(num_threads)),
                "px": px,
                "py": py,
                "pz": pz,
                "weight": np.ascontiguousarray(all_w[sel], dtype=np.float64),
                "birth_time_s": (
                    None
                    if all_birth is None
                    else np.ascontiguousarray(all_birth[sel], dtype=np.float64)
                ),
                "init_pol": (
                    None
                    if all_pol is None
                    else np.ascontiguousarray(all_pol[sel], dtype=np.float64)
                ),
                "edge_id": (
                    None
                    if all_edge_id is None
                    else np.ascontiguousarray(all_edge_id[sel], dtype=np.int32)
                ),
                "edge_s_m": (
                    None
                    if all_edge_s is None
                    else np.ascontiguousarray(all_edge_s[sel], dtype=np.float64)
                ),
                "radial_norm": (
                    None
                    if all_rnorm is None
                    else np.ascontiguousarray(all_rnorm[sel], dtype=np.float64)
                ),
                "azimuth": (
                    None
                    if all_azim is None
                    else np.ascontiguousarray(all_azim[sel], dtype=np.float64)
                ),
                "compartment": comp,
                "mx": mx,
                "my": my,
                "mz": mz,
                "mc": mc,
                "ops": bytecode.ops,
                "op_t_start_s": bytecode.op_t_start_s,
                "rf_steps": bytecode.rf_steps,
                "nadc": n_adc,
                "adc_demod_re": demod_re,
                "adc_demod_im": demod_im,
                "sig_re": sig_re,
                "sig_im": sig_im,
                "ncheckpoints": n_checkpoints,
                "ckpt_mx": ckpt_mx,
                "ckpt_my": ckpt_my,
                "ckpt_mz": ckpt_mz,
                "ckpt_mc": ckpt_mc,
                "ckpt_px": ckpt_px,
                "ckpt_py": ckpt_py,
                "ckpt_pz": ckpt_pz,
                "ckpt_comp": ckpt_comp,
                "final_phys_px": fin_px,
                "final_phys_py": fin_py,
                "final_phys_pz": fin_pz,
                "contrast_n_epochs": contrast_n_epochs,
                "contrast_n_compartments": contrast_n_compartments,
                "contrast_epoch0": contrast_epoch0,
                "contrast_arterial_comp": contrast_arterial_comp,
                "contrast_venous_comp": contrast_venous_comp,
                "contrast_t_offset_s": contrast_t_offset_s,
                "contrast_step_s": contrast_step_s,
                "contrast_table": contrast_table,
                "grid": run_grid_dict,
                "motion": motion_dict,
            }

            k_started = perf_counter()
            if actual_backend == "metal":
                gpu_s = runner_fn(payload)
                gpu_total_s += float(gpu_s)
            else:
                runner_fn(payload)
            kernel_total_s += perf_counter() - k_started
            chunks_executed += 1
            completed_particles += nc

            if group_pid is not None:
                species_signal_full[group_pid] += (
                    sig_re[0] + 1j * sig_im[0]
                ) * signal_scale
                m_stack = np.stack((mx[0], my[0], mz[0]), axis=0)  # (3, nc)
                final_pool_grid[group_pid] += _splat_particles_to_grid(
                    fin_px,
                    fin_py,
                    fin_pz,
                    m_stack,
                    comp,
                    inv_affine_12,
                    shape3,
                    average=False,
                )
                final_conc_grid[group_pid] += _splat_particles_to_grid(
                    fin_px,
                    fin_py,
                    fin_pz,
                    mc[0],
                    comp,
                    inv_affine_12,
                    shape3,
                    average=False,
                )
                for cidx in range(n_checkpoints):
                    cm_stack = np.stack(
                        (ckpt_mx[cidx, 0], ckpt_my[cidx, 0], ckpt_mz[cidx, 0]), axis=0
                    )
                    ckpt_pool_grid[cidx, group_pid] += _splat_particles_to_grid(
                        ckpt_px[cidx],
                        ckpt_py[cidx],
                        ckpt_pz[cidx],
                        cm_stack,
                        ckpt_comp[cidx],
                        inv_affine_12,
                        shape3,
                        average=False,
                    )
                    ckpt_conc_grid[cidx, group_pid] += _splat_particles_to_grid(
                        ckpt_px[cidx],
                        ckpt_py[cidx],
                        ckpt_pz[cidx],
                        ckpt_mc[cidx, 0],
                        ckpt_comp[cidx],
                        inv_affine_12,
                        shape3,
                        average=False,
                    )
            else:
                species_signal_full += (sig_re + 1j * sig_im) * signal_scale
                m_stack = np.stack((mx, my, mz), axis=1)  # (npools, 3, nc)
                final_pool_grid += _splat_particles_to_grid(
                    fin_px,
                    fin_py,
                    fin_pz,
                    m_stack,
                    comp,
                    inv_affine_12,
                    shape3,
                    average=False,
                )
                final_conc_grid += _splat_particles_to_grid(
                    fin_px,
                    fin_py,
                    fin_pz,
                    mc,
                    comp,
                    inv_affine_12,
                    shape3,
                    average=False,
                )
                for cidx in range(n_checkpoints):
                    cm_stack = np.stack(
                        (ckpt_mx[cidx], ckpt_my[cidx], ckpt_mz[cidx]), axis=1
                    )
                    ckpt_pool_grid[cidx] += _splat_particles_to_grid(
                        ckpt_px[cidx],
                        ckpt_py[cidx],
                        ckpt_pz[cidx],
                        cm_stack,
                        ckpt_comp[cidx],
                        inv_affine_12,
                        shape3,
                        average=False,
                    )
                    ckpt_conc_grid[cidx] += _splat_particles_to_grid(
                        ckpt_px[cidx],
                        ckpt_py[cidx],
                        ckpt_pz[cidx],
                        ckpt_mc[cidx],
                        ckpt_comp[cidx],
                        inv_affine_12,
                        shape3,
                        average=False,
                    )

            if cfg.return_particle_snapshots:
                if n_checkpoints > 0:
                    pos_c = np.concatenate(
                        (
                            np.stack((ckpt_px, ckpt_py, ckpt_pz), axis=-1),
                            np.stack((fin_px, fin_py, fin_pz), axis=-1)[None, :, :],
                        ),
                        axis=0,
                    )
                    mag_1 = np.concatenate(
                        (
                            np.stack((ckpt_mx, ckpt_my, ckpt_mz), axis=-1),
                            np.stack((mx, my, mz), axis=-1)[None, :, :, :],
                        ),
                        axis=0,
                    )
                    conc_1 = np.concatenate((ckpt_mc, mc[None, :, :]), axis=0)
                    comp_c = np.concatenate((ckpt_comp, comp[None, :]), axis=0)
                else:
                    pos_c = np.stack((fin_px, fin_py, fin_pz), axis=-1)[None, :, :]
                    mag_1 = np.stack((mx, my, mz), axis=-1)[None, :, :, :]
                    conc_1 = mc[None, :, :]
                    comp_c = comp[None, :]
                if group_pid is not None:
                    n_sn = pos_c.shape[0]
                    mag_c = np.zeros((n_sn, npools, nc, 3), dtype=np.float64)
                    conc_c = np.zeros((n_sn, npools, nc), dtype=np.float64)
                    mag_c[:, group_pid, :, :] = mag_1[:, 0, :, :]
                    conc_c[:, group_pid, :] = conc_1[:, 0, :]
                else:
                    mag_c = mag_1
                    conc_c = conc_1
                snap_pos_chunks.append(pos_c)
                snap_mag_chunks.append(mag_c)
                snap_conc_chunks.append(conc_c)
                snap_comp_chunks.append(comp_c)
                snap_w_chunks.append(all_w[sel])

            if progress_callback is not None:
                progress_callback(completed_particles, n_total)
            if preview_callback is not None:
                comb = species_signal_full.sum(axis=0)
                preview_callback(
                    completed_particles / n_total,
                    np.array(comb[0] if n_rx_coils == 1 else comb, copy=True),
                )

    # Transpose (npools, 3, nx, ny, nz) -> (npools, nx, ny, nz, 3) to match SequenceSimulationResult
    final_pool = np.moveaxis(final_pool_grid, 1, -1)
    final_mag = final_pool.sum(axis=0)
    if n_checkpoints > 0:
        ckpt_pool = np.moveaxis(ckpt_pool_grid, 2, -1).astype(
            checkpoint_dtype, copy=False
        )
        ckpt_mag = ckpt_pool.sum(axis=1)
    else:
        ckpt_pool = None
        ckpt_mag = None

    species_sig = (
        species_signal_full[:, 0, :] if n_rx_coils == 1 else species_signal_full
    )
    total_sig = species_sig.sum(axis=0)

    from . import physical_b1_field_arrays, physical_sequence_waveforms
    from .acquisition import AcquisitionDimensions, detect_acquisitions

    dimensions = AcquisitionDimensions.from_program(program)
    detected_acquisitions = detect_acquisitions(program, compiled=compiled)
    sequence_waveforms = physical_sequence_waveforms(program, str(phantom.nucleus))
    physical_field_maps = physical_b1_field_arrays(phantom, sequence_waveforms)

    metadata = {
        **(getattr(program, "metadata", None) or {}),
        "dynamic_phantom": True,
        "phantom_metadata": dict(getattr(phantom, "metadata", None) or {}),
        "phantom_family": (getattr(phantom, "metadata", None) or {}).get(
            "phantom_family"
        ),
        "phantom_name": getattr(phantom, "name", "Dynamic moving-spin phantom"),
        "phantom_shape": list(shape3),
        "phantom_fov_m": [float(v) for v in phantom.fov],
        "phantom_voxel_volume_m3": (
            float(phantom.voxel_volume_m3) if len(phantom.shape) == 3 else None
        ),
        "duration_s": float(compiled.duration_s),
        "acquisition_dimensions": dimensions.to_metadata(),
        **detected_acquisitions,
        "sequence_definitions": dict(
            (getattr(program, "metadata", None) or {}).get("definitions", {})
        ),
        "nucleus": phantom.nucleus,
        "field_strength_t": float(phantom.field_strength),
        "signal_weighting": signal_weighting,
        "spoiler_mode": spoiler_mode,
        "sequence_kernel": "metal" if actual_backend == "metal" else "production",
        "dynamic_kernel_path": actual_backend,
        "requested_sequence_kernel": "metal" if backend == "metal" else "production",
        "transport_solver": "lagrangian_moving_spins",
        "motion_active": True,
        "motion_flags": int(motion.flags),
        "motion_timestep_s": float(cfg.motion_timestep_s),
        "idle_motion_timestep_s": cfg.idle_motion_timestep_s,
        "motion_seed": int(cfg.seed),
        "n_simulated_spins": int(n_total),
        "n_lagrangian_particles": int(n_total),
        "n_stationary_particles": int(n_stationary_particles),
        "n_vascular_particles": int(n_vascular_particles),
        "blood_pool_index": int(blood_pool_idx),
        "total_injected_dose_mol": float(total_dose_mol),
        "pool_names": pool_names,
        "pool_frequency_offsets_hz": tuple(pool_offsets),
        "numerical_contract": (
            "mixed-ds" if actual_backend == "metal" else "strict-float64"
        ),
        "sequence_compile_s": float(sequence_compile_s),
        "bytecode_compile_s": float(bytecode_compile_s),
        "moving_kernel_s": float(kernel_total_s),
        "moving_chunks": int(chunks_executed),
        "disjoint_single_pool_fast_path": bool(can_use_disjoint_single_pool),
        "contrast_relaxation_active": bool(contrast_active),
        "contrast_n_epochs": int(contrast_n_epochs),
        "contrast_n_compartments": int(contrast_n_compartments),
        "contrast_vascular_mapping": (
            "arterial_venous_edge"
            if (
                contrast_active
                and (contrast_arterial_comp >= 0 or contrast_venous_comp >= 0)
            )
            else ("spatial_voxel" if contrast_active else "disabled")
        ),
        "final_pool_concentration": final_conc_grid,
        "checkpoint_pool_concentration": ckpt_conc_grid if n_checkpoints > 0 else None,
        "breathing_model": (
            "active_bloch"
            if (
                motion.breathing is not None
                and any(a != 0.0 for a in motion.breathing.amplitude_m)
            )
            else "disabled"
        ),
        **bytecode.to_metadata(),
    }
    if actual_backend == "metal":
        metadata["metal_gpu_s"] = float(gpu_total_s)
        metadata["metal_device"] = device_info
    if fallback_reason is not None:
        metadata["moving_backend_fallback_reason"] = fallback_reason
    if cfg.return_particle_snapshots:
        t_snaps = np.concatenate(
            (
                np.asarray(compiled.checkpoint_times_s, dtype=np.float64),
                [float(compiled.duration_s)],
            )
        )
        metadata["particle_snapshot"] = ParticleSnapshot(
            times_s=t_snaps,
            positions_m=np.concatenate(snap_pos_chunks, axis=1),
            magnetization=np.concatenate(snap_mag_chunks, axis=2),
            concentration=np.concatenate(snap_conc_chunks, axis=2),
            compartment=np.concatenate(snap_comp_chunks, axis=1),
            weights=np.concatenate(snap_w_chunks, axis=0),
        )

    return SequenceSimulationResult(
        signal=total_sig,
        adc_times_s=np.asarray(compiled.adc_times_s, dtype=np.float64),
        final_magnetization=final_mag,
        checkpoint_magnetization=ckpt_mag,
        checkpoint_times_s=np.asarray(compiled.checkpoint_times_s, dtype=np.float64),
        metadata=metadata,
        adc_gradient_moment_cyc_per_m=np.asarray(
            compiled.adc_gradient_moment_cyc_per_m, dtype=np.float64
        ),
        pool_names=pool_names,
        species_signal=species_sig,
        final_pool_magnetization=final_pool,
        checkpoint_pool_magnetization=ckpt_pool,
        sequence_waveforms=sequence_waveforms,
        physical_field_maps=physical_field_maps,
    )
