"""Physics & CPU<->Metal parity tests for Milestone 3.4a extended diffusion
and adaptive idle motion substepping.

Validates:
- Anisotropic 3x3 DTI tensors (rotated with off-diagonal components, 6-direction
  PGSE recovering exact exp(-b:D), coarse-timestep invariance, rank-1 stick
  diffusion, and spatial 3D tensor maps)
- Semi-permeable compartment barriers (p=0 reflection, p=1 free diffusion,
  intermediate transmission, and timestep-invariant physical permeability kappa
  matching the Karger barrier-limited exchange rate k = kappa / L)
- Bi-exponential IVIM perfusion (scalar, spatial 3D f / D* maps, and IVIM-DTI)
- Adaptive idle motion substepping accuracy & CPU<->Metal parity
"""

from __future__ import annotations

import numpy as np
import pytest

from blochsimulator import (
    ADCEvent,
    BlochSimulator,
    CompositeMotion,
    DiffusionMotion,
    GradientEvent,
    MousePerfusionConfig,
    MovingSpinConfig,
    RFEvent,
    SequenceProgram,
)
from blochsimulator.dynamic_phantom import simulate_dynamic_sequence
from blochsimulator.motion import PARTICLE_IVIM_PSEUDO, PARTICLE_STATIC
from blochsimulator.phantom import Phantom
from blochsimulator.sequence.spin_sampling import SpinSampling

try:
    from blochsimulator.moving_metal_cy import is_metal_available

    HAS_METAL = bool(is_metal_available())
except Exception:
    HAS_METAL = False

BACKENDS = ["production", "metal"] if HAS_METAL else ["production"]


def _hard_90_rf(start_s: float = 0.0, duration_s: float = 1e-4) -> RFEvent:
    return RFEvent(
        start_s=start_s,
        samples_hz=np.array([0.25 / duration_s], dtype=np.complex128),
        raster_s=duration_s,
        phase_offset_rad=0.0,
    )


def _hard_180_rf(start_s: float, duration_s: float = 1e-4) -> RFEvent:
    return RFEvent(
        start_s=start_s,
        samples_hz=np.array([0.5 / duration_s], dtype=np.complex128),
        raster_s=duration_s,
        phase_offset_rad=0.5 * np.pi,
    )


def _make_3d_pgse_program(
    g_vec_hz_per_m: tuple[float, float, float],
    delta_s: float = 5e-3,
    big_delta_s: float = 15e-3,
) -> tuple[SequenceProgram, np.ndarray]:
    """Stejskal-Tanner 3D PGSE along arbitrary direction ``g_vec_hz_per_m``.

    Returns ``(program, b_matrix_3x3_s_per_m2)``.
    """
    rf90 = 1e-4
    rf180 = 1e-4
    t_g1 = rf90 + 0.5e-3
    t_180 = t_g1 + 0.5 * (big_delta_s + delta_s) - 0.5 * rf180
    t_g2 = t_g1 + big_delta_s
    t_adc = t_g2 + delta_s + 0.5e-3

    g = np.asarray(g_vec_hz_per_m, dtype=np.float64)
    q = 2.0 * np.pi * g * delta_s
    b_mat = np.outer(q, q) * (big_delta_s - delta_s / 3.0)

    events = [
        _hard_90_rf(0.0, rf90),
        _hard_180_rf(t_180, rf180),
        ADCEvent(start_s=t_adc, num_samples=1, dwell_s=1e-5),
    ]
    for axis, val in zip(("x", "y", "z"), g):
        if val != 0.0:
            events.extend(
                [
                    GradientEvent(
                        axis=axis,
                        start_s=t_g1,
                        samples_hz_per_m=np.array([val], dtype=np.float64),
                        raster_s=delta_s,
                    ),
                    GradientEvent(
                        axis=axis,
                        start_s=t_g2,
                        samples_hz_per_m=np.array([val], dtype=np.float64),
                        raster_s=delta_s,
                    ),
                ]
            )
    return SequenceProgram(events=events, duration_s=t_adc + 2e-5), b_mat


def _make_uniform_cube_phantom(
    shape=(1, 1, 1), fov=(0.02, 0.02, 0.02), t1=10.0, t2=10.0
) -> Phantom:
    return Phantom(
        shape=shape,
        fov=fov,
        pd_map=np.ones(shape, dtype=np.float64),
        t1_map=np.full(shape, t1, dtype=np.float64),
        t2_map=np.full(shape, t2, dtype=np.float64),
        b0_map=np.zeros(shape, dtype=np.float64),
    )


def _make_ensemble_phantom(n_spins: int = 8000, t1: float = 10.0, t2: float = 10.0):
    """Single-point ensemble phantom with ``n_spins`` independent trajectories."""
    shape = (n_spins, 1, 1)
    return Phantom(
        shape=shape,
        fov=(0.02, 0.02, 0.02),
        pd_map=np.ones(shape, dtype=np.float64),
        t1_map=np.full(shape, t1, dtype=np.float64),
        t2_map=np.full(shape, t2, dtype=np.float64),
        b0_map=np.zeros(shape, dtype=np.float64),
    )


# ---------------------------------------------------------------------------
# 1. Anisotropic 3x3 DTI diffusion tensors
# ---------------------------------------------------------------------------
def test_dti_rotated_tensor_6_directions_and_metal_parity():
    """Rotated 3x3 DTI tensor recovers exact exp(-b:D) across 6 directions on CPU & Metal."""
    sim = BlochSimulator()
    phantom = _make_ensemble_phantom(n_spins=6000)

    # Fiber oriented diagonally in 3D with strong anisotropy (off-diagonal terms!)
    lams = (2.4e-9, 0.6e-9, 0.3e-9)
    axis1 = (1.0, 1.0, 1.0)
    axis2 = (1.0, -1.0, 0.0)
    diff = DiffusionMotion.from_eigenvalues(
        lams, principal_axis=axis1, secondary_axis=axis2
    )
    voigt = diff.diffusion_tensor_m2_s
    D_mat = np.array(
        [
            [voigt[0], voigt[3], voigt[4]],
            [voigt[3], voigt[1], voigt[5]],
            [voigt[4], voigt[5], voigt[2]],
        ],
        dtype=np.float64,
    )
    assert abs(D_mat[0, 1]) > 1e-10 and abs(D_mat[0, 2]) > 1e-10

    # Target b ~ 800 s/mm^2 = 8e8 s/m^2 (delta=5ms, Delta=15ms -> g = 7.8e6 Hz/m)
    g_mag = 7.8e6  # Hz/m
    directions = [
        (1.0, 0.0, 0.0),
        (0.0, 1.0, 0.0),
        (0.0, 0.0, 1.0),
        (1.0 / np.sqrt(2.0), 1.0 / np.sqrt(2.0), 0.0),
        (1.0 / np.sqrt(2.0), 0.0, 1.0 / np.sqrt(2.0)),
        (1.0 / np.sqrt(3.0), 1.0 / np.sqrt(3.0), 1.0 / np.sqrt(3.0)),
    ]

    prog0, _ = _make_3d_pgse_program((0.0, 0.0, 0.0))
    # Coarse timestep (5 ms == full gradient lobe) verifies exact Wiener-bridge invariance!
    cfg = MovingSpinConfig(motion_timestep_s=5e-3, seed=123)

    s0_by_backend = {}
    for bk in BACKENDS:
        r0 = sim.simulate_sequence(
            prog0, phantom, sequence_kernel=bk, motion=diff, motion_config=cfg
        )
        s0_by_backend[bk] = float(np.abs(r0.signal[0]))

    for dvec in directions:
        gvec = tuple(g_mag * c for c in dvec)
        prog, b_mat = _make_3d_pgse_program(gvec)
        expected = float(np.exp(-np.sum(b_mat * D_mat)))

        ratios = {}
        for bk in BACKENDS:
            res = sim.simulate_sequence(
                prog, phantom, sequence_kernel=bk, motion=diff, motion_config=cfg
            )
            ratio = float(np.abs(res.signal[0])) / s0_by_backend[bk]
            ratios[bk] = ratio
            assert (
                abs(ratio - expected) < 0.025
            ), f"backend={bk} dir={dvec}: got {ratio:.4f}, expected {expected:.4f}"
        if HAS_METAL:
            assert abs(ratios["production"] - ratios["metal"]) < 2e-3


def test_dti_rank1_stick_tensor():
    """Rank-1 degenerate PSD tensor attenuates only parallel to fiber axis."""
    sim = BlochSimulator()
    phantom = _make_ensemble_phantom(n_spins=4000)

    # Pure 1D stick diffusion along (0, 1/sqrt(2), 1/sqrt(2)) (Dxx = 0!)
    diff = DiffusionMotion.from_eigenvalues(
        (2.0e-9, 0.0, 0.0), principal_axis=(0.0, 1.0, 1.0)
    )
    cfg = MovingSpinConfig(motion_timestep_s=5e-3, seed=77)
    prog0, _ = _make_3d_pgse_program((0.0, 0.0, 0.0))
    # Orthogonal gradient along x -> zero attenuation!
    prog_orth, _ = _make_3d_pgse_program((7.8e6, 0.0, 0.0))
    # Parallel gradient along (0, 1, 1)/sqrt(2) -> full exp(-b * 2e-9) attenuation!
    g_par = 7.8e6 / np.sqrt(2.0)
    prog_par, b_par = _make_3d_pgse_program((0.0, g_par, g_par))
    expected_par = float(np.exp(-np.trace(b_par) * 2.0e-9))

    for bk in BACKENDS:
        s0 = float(
            np.abs(
                sim.simulate_sequence(
                    prog0, phantom, sequence_kernel=bk, motion=diff, motion_config=cfg
                ).signal[0]
            )
        )
        s_orth = float(
            np.abs(
                sim.simulate_sequence(
                    prog_orth,
                    phantom,
                    sequence_kernel=bk,
                    motion=diff,
                    motion_config=cfg,
                ).signal[0]
            )
        )
        s_par = float(
            np.abs(
                sim.simulate_sequence(
                    prog_par,
                    phantom,
                    sequence_kernel=bk,
                    motion=diff,
                    motion_config=cfg,
                ).signal[0]
            )
        )
        assert abs(s_orth / s0 - 1.0) < 1e-4
        assert abs(s_par / s0 - expected_par) < 0.03


def test_dti_spatial_3d_tensor_map_and_metal_parity():
    """Spatial 3D DTI tensor map produces region-specific directional attenuation."""
    sim = BlochSimulator()
    # 2 voxels along x: voxel 0 has fiber along x, voxel 1 has fiber along z
    shape = (2, 1, 1)
    phantom = _make_uniform_cube_phantom(shape=shape, fov=(0.04, 0.02, 0.02))
    tmap = np.zeros((*shape, 3, 3), dtype=np.float64)
    tmap[0, 0, 0] = np.diag([2.5e-9, 0.2e-9, 0.2e-9])
    tmap[1, 0, 0] = np.diag([0.2e-9, 0.2e-9, 2.5e-9])
    diff = DiffusionMotion(diffusion_tensor_m2_s=tmap)
    sampling = SpinSampling(counts_xyz=(32, 32, 1), method="stratified")
    cfg = MovingSpinConfig(motion_timestep_s=5e-3, seed=99)

    # Gradient along z (b ~ 800 s/mm^2): voxel 1 (fiber || z) attenuates strongly, voxel 0 weakly
    prog_z, b_z = _make_3d_pgse_program((0.0, 0.0, 7.8e6))
    b_zz = float(b_z[2, 2])
    exp_v0 = float(np.exp(-b_zz * 0.2e-9))
    exp_v1 = float(np.exp(-b_zz * 2.5e-9))

    mags = {}
    for bk in BACKENDS:
        res = sim.simulate_sequence(
            prog_z,
            phantom,
            sequence_kernel=bk,
            motion=diff,
            motion_config=cfg,
            spin_sampling=sampling,
        )
        mxy = np.hypot(
            res.final_magnetization[:, 0, 0, 0], res.final_magnetization[:, 0, 0, 1]
        )
        mags[bk] = mxy
        # Voxel 0 (perpendicular: ~0.85) must remain much brighter than Voxel 1 (parallel: ~0.13)
        assert mxy[0] > 4.0 * mxy[1]
        assert abs(mxy[0] - exp_v0) < 0.08
        assert abs(mxy[1] - exp_v1) < 0.08
    if HAS_METAL:
        np.testing.assert_allclose(mags["production"], mags["metal"], atol=5e-3)


# ---------------------------------------------------------------------------
# 2. Semi-permeable compartment barriers
# ---------------------------------------------------------------------------
def test_semi_permeable_barrier_transmission_prob_and_karger_permeability():
    """Semi-permeable barriers interpolate cleanly between reflection (p=0) and free
    crossing (p=1), and physical permeability kappa is timestep-invariant in the
    Karger exchange regime with CPU<->Metal parity.
    """
    sim = BlochSimulator()
    # Two adjacent 1D compartments along x: left half (label 1), right half (label 2)
    # 8 voxels across 80 um -> 10 um voxels, each compartment L = 40 um (cell scale)
    nx = 8
    fov_x = 80.0e-6
    left_mask = np.arange(nx)[:, None, None] < nx // 2
    phantom = Phantom(
        shape=(nx, 1, 1),
        fov=(fov_x, 0.01, 0.01),
        pd_map=np.where(left_mask, 1.0, 0.0),
        t1_map=np.full((nx, 1, 1), 10.0, dtype=np.float64),
        t2_map=np.full((nx, 1, 1), 10.0, dtype=np.float64),
        b0_map=np.zeros((nx, 1, 1), dtype=np.float64),
        mask=left_mask,
    )
    mask = np.where(np.arange(nx)[:, None, None] < nx // 2, 1, 2).astype(np.int32)

    # Pure diffusion over T = 0.2 s (rms disp ~ 28 um ~ 0.7 L)
    T_diff = 0.2
    prog = SequenceProgram(events=[], duration_s=T_diff)
    sampling = SpinSampling(counts_xyz=(64, 8, 1), method="stratified")
    D = 2.0e-9  # m^2/s

    def _right_fraction(diff_motion: DiffusionMotion, dt_s: float, bk: str) -> float:
        cfg = MovingSpinConfig(
            motion_timestep_s=dt_s, seed=42, return_particle_snapshots=True
        )
        res = sim.simulate_sequence(
            prog,
            phantom,
            sequence_kernel=bk,
            motion=diff_motion,
            motion_config=cfg,
            spin_sampling=sampling,
        )
        snap = res.metadata["particle_snapshot"]
        final_x = snap.positions_m[-1, :, 0]
        return float(np.mean(final_x >= 0.0))

    # A. Direct transmission probability monotonicity: p=0 < p=0.05 < p=1.0
    for bk in BACKENDS:
        f0 = _right_fraction(
            DiffusionMotion(D, restricted_mask=mask, barrier_transmission_prob=0.0),
            0.5e-3,
            bk,
        )
        f_mid = _right_fraction(
            DiffusionMotion(D, restricted_mask=mask, barrier_transmission_prob=0.05),
            0.5e-3,
            bk,
        )
        f1 = _right_fraction(
            DiffusionMotion(D, restricted_mask=mask, barrier_transmission_prob=1.0),
            0.5e-3,
            bk,
        )
        assert f0 == 0.0
        assert 0.03 < f_mid < f1 - 0.05
        assert f1 > 0.20

    # B. Physical permeability kappa (m/s): timestep-invariant across dt=0.25ms vs dt=1ms
    # and bit-compatible CPU<->Metal parity (Karger barrier-limited exchange)
    kappa = 3.0e-5  # m/s
    diff_perm = DiffusionMotion(D, restricted_mask=mask, barrier_permeability_m_s=kappa)
    fracs = {}
    for bk in BACKENDS:
        f_fine = _right_fraction(diff_perm, 0.25e-3, bk)
        f_coarse = _right_fraction(diff_perm, 1.0e-3, bk)
        fracs[bk] = (f_fine, f_coarse)
        assert f_fine > 0.05
        # Timestep invariance across 4x dt change!
        assert (
            abs(f_fine - f_coarse) < 0.03
        ), f"backend={bk}: permeability exchange varied with dt: {f_fine:.4f} vs {f_coarse:.4f}"
    if HAS_METAL:
        assert abs(fracs["production"][0] - fracs["metal"][0]) < 1e-2
        assert abs(fracs["production"][1] - fracs["metal"][1]) < 1e-2


# ---------------------------------------------------------------------------
# 3. Bi-exponential IVIM & IVIM-DTI
# ---------------------------------------------------------------------------
def test_ivim_biexponential_curve_and_metal_parity():
    """IVIM recovers S(b)/S0 = (1-f)*exp(-b*D) + f*exp(-b*D*) across multiple b-values."""
    sim = BlochSimulator()
    phantom = _make_ensemble_phantom(n_spins=4000)

    D_tissue = 1.0e-9  # 1.0e-3 mm^2/s
    D_star = 20.0e-9  # 20.0e-3 mm^2/s
    f_perf = 0.25
    diff = DiffusionMotion(
        diffusivity_m2_s=D_tissue,
        pseudo_diffusivity_m2_s=D_star,
        perfusion_fraction=f_perf,
    )
    cfg = MovingSpinConfig(
        motion_timestep_s=5e-3, seed=314, return_particle_snapshots=True
    )

    prog0, _ = _make_3d_pgse_program((0.0, 0.0, 0.0))
    # Gradient amplitudes spanning b ~ 50, 150, 400, 1000 s/mm^2
    g_vals = [1.95e6, 3.38e6, 5.51e6, 8.72e6]

    s0_map = {}
    for bk in BACKENDS:
        r0 = sim.simulate_sequence(
            prog0, phantom, sequence_kernel=bk, motion=diff, motion_config=cfg
        )
        s0_map[bk] = float(np.abs(r0.signal[0]))
        snap = r0.metadata["particle_snapshot"]
        comps = snap.compartment[-1]
        assert np.sum(comps == PARTICLE_STATIC) == 4000
        assert np.sum(comps == PARTICLE_IVIM_PSEUDO) == 4000

    for g_val in g_vals:
        prog, b_mat = _make_3d_pgse_program((0.0, 0.0, g_val))
        b_s_m2 = float(b_mat[2, 2])
        expected = (1.0 - f_perf) * np.exp(-b_s_m2 * D_tissue) + f_perf * np.exp(
            -b_s_m2 * D_star
        )
        ratios = {}
        for bk in BACKENDS:
            res = sim.simulate_sequence(
                prog,
                phantom,
                sequence_kernel=bk,
                motion=diff,
                motion_config=MovingSpinConfig(motion_timestep_s=5e-3, seed=314),
            )
            ratios[bk] = float(np.abs(res.signal[0])) / s0_map[bk]
            assert abs(ratios[bk] - expected) < 0.02, (
                f"backend={bk}, b={b_s_m2*1e-6:.0f} s/mm^2: "
                f"got {ratios[bk]:.4f}, expected {expected:.4f}"
            )
        if HAS_METAL:
            assert abs(ratios["production"] - ratios["metal"]) < 2e-3


def test_ivim_dti_combined_and_spatial_maps():
    """IVIM combines cleanly with anisotropic DTI tensors and spatial f/D* maps."""
    sim = BlochSimulator()
    # 2 voxels: voxel 0 has f=0 (pure DTI), voxel 1 has f=0.4 (DTI + high D*)
    shape = (2, 1, 1)
    phantom = _make_uniform_cube_phantom(shape=shape, fov=(0.04, 0.02, 0.02))
    D_dti = np.diag([2.0e-9, 0.5e-9, 0.5e-9])
    f_map = np.array([[[0.0]], [[0.4]]], dtype=np.float64)
    dstar_map = np.array([[[15.0e-9]], [[25.0e-9]]], dtype=np.float64)
    diff = DiffusionMotion(
        diffusion_tensor_m2_s=D_dti,
        pseudo_diffusivity_m2_s=dstar_map,
        perfusion_fraction=f_map,
    )
    sampling = SpinSampling(counts_xyz=(16, 16, 1), method="stratified")
    cfg = MovingSpinConfig(motion_timestep_s=5e-3, seed=17)

    # Low b ~ 150 s/mm^2 along z (orthogonal to Dxx, so tissue attenuation is weak
    # while D* attenuation in voxel 1 is strong!)
    prog, b_mat = _make_3d_pgse_program((0.0, 0.0, 3.38e6))
    b_zz = float(b_mat[2, 2])
    exp_v0 = float(np.exp(-b_zz * 0.5e-9))
    exp_v1 = float(0.6 * np.exp(-b_zz * 0.5e-9) + 0.4 * np.exp(-b_zz * 25.0e-9))

    for bk in BACKENDS:
        res = sim.simulate_sequence(
            prog,
            phantom,
            sequence_kernel=bk,
            motion=diff,
            motion_config=cfg,
            spin_sampling=sampling,
        )
        mxy = np.hypot(
            res.final_magnetization[:, 0, 0, 0], res.final_magnetization[:, 0, 0, 1]
        )
        assert mxy[0] > mxy[1] + 0.25
        assert abs(mxy[0] - exp_v0) < 0.08
        assert abs(mxy[1] - exp_v1) < 0.08


# ---------------------------------------------------------------------------
# 4. Adaptive idle motion substepping
# ---------------------------------------------------------------------------
def test_adaptive_idle_motion_substepping_accuracy_and_parity():
    """Coarser idle_motion_timestep_s during RF/gradient-free waits preserves
    vascular perfusion & metabolic conversion accuracy with CPU<->Metal parity.
    """
    cfg_mouse = MousePerfusionConfig(
        shape=(12, 12, 20),
        fov_m=(0.032, 0.032, 0.105),
        mouse_size_m=(0.028, 0.028, 0.090),
        injection_compound="pyruvate",
        injection_start_s=0.0,
        injection_duration_s=0.6,
        circulation_delay_s=0.5,
        transport_mode="lagrangian",
        lagrangian_num_particles=20_000,
        lagrangian_motion_timestep_s=2e-3,
        lagrangian_seed=42,
    )
    phantom = cfg_mouse.build()

    # 3 acquisitions separated by 0.6 s gradient/RF-free idle waits
    events = []
    for rep in range(3):
        t0 = rep * 0.6
        events.append(
            RFEvent(
                start_s=t0,
                samples_hz=np.array([0.05 / 2e-4], dtype=np.complex128),
                raster_s=2e-4,
                phase_offset_rad=0.0,
            )
        )
        events.append(ADCEvent(start_s=t0 + 1e-3, num_samples=1, dwell_s=1e-5))
    prog = SequenceProgram(events=events, duration_s=1.8)

    motion = phantom.build_vascular_motion()
    cfg_fine = MovingSpinConfig(
        motion_timestep_s=2e-3,
        idle_motion_timestep_s=None,
        seed=42,
        num_particles=20_000,
    )
    cfg_adapt = MovingSpinConfig(
        motion_timestep_s=2e-3,
        idle_motion_timestep_s=20e-3,
        seed=42,
        num_particles=20_000,
    )

    sigs_adapt = {}
    for bk in BACKENDS:
        res_fine = simulate_dynamic_sequence(
            prog, phantom, sequence_kernel=bk, motion=motion, motion_config=cfg_fine
        )
        res_adapt = simulate_dynamic_sequence(
            prog, phantom, sequence_kernel=bk, motion=motion, motion_config=cfg_adapt
        )
        assert res_adapt.metadata["idle_motion_timestep_s"] == pytest.approx(20e-3)
        # Dose conservation exact
        dose_fine = float(np.sum(res_fine.metadata["final_pool_concentration"]))
        dose_adapt = float(np.sum(res_adapt.metadata["final_pool_concentration"]))
        assert abs(dose_adapt - dose_fine) / max(dose_fine, 1e-12) < 0.03
        # Species signal magnitudes remain closely aligned across 10x idle step ratio
        for p_idx in range(len(phantom.pools)):
            sf = float(np.linalg.norm(res_fine.species_signal[p_idx]))
            sa = float(np.linalg.norm(res_adapt.species_signal[p_idx]))
            if sf > 1e-9:
                assert abs(sa - sf) / sf < 0.06
        sigs_adapt[bk] = res_adapt.species_signal

    if HAS_METAL:
        np.testing.assert_allclose(
            sigs_adapt["metal"], sigs_adapt["production"], rtol=2e-2, atol=1e-5
        )
