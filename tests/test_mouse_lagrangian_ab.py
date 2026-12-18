"""End-to-end A/B validation & plumbing tests for MousePerfusionPhantom.

Exercises:
- Matched delayed_source vs. lagrangian runs under realistic Pulseq 3D bSSFP
  and multi-slice 2D FLASH sequences with full Cartesian reconstruction.
- Apple Metal GPU vs. Float64 CPU parity on 3D bSSFP.
- Safe RF timestep error estimation on Lagrangian MousePerfusionPhantom.
- Motion forwarding through BlochSimulator.simulate_spectral_sequence.
- Lossless .blochproj save/load roundtrip of ParticleSnapshot metadata.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from benchmarks.benchmark_mouse_lagrangian_ab import (
    build_2d_flash_program,
    build_3d_bssfp_program,
    build_mouse_ab_pair,
    run_single_case,
)
from blochsimulator import (
    ADCEvent,
    BlochSimulator,
    BreathingMotion,
    MovingSpinConfig,
    RFEvent,
    SequenceProgram,
    VelocityFieldMotion,
)
from blochsimulator.spectral_phantom import ChemicalSpecies, SpectralPhantom
from blochsimulator.motion import (
    PARTICLE_CAPILLARY,
    PARTICLE_TISSUE,
    PARTICLE_VESSEL,
    ParticleSnapshot,
)
from blochsimulator.project_io import load_project, save_project
from blochsimulator.sequence.convergence import estimate_dynamic_timestep_error

try:
    from blochsimulator.moving_metal_cy import is_metal_available

    HAS_METAL = bool(is_metal_available())
except Exception:
    HAS_METAL = False

DEFAULT_KERNEL = "metal" if HAS_METAL else "production"


def test_mouse_3d_bssfp_ab_delayed_vs_lagrangian():
    """3D Cartesian bSSFP runs end-to-end in both modes with valid 3D recons & compartments."""
    euler_phantom, lag_phantom = build_mouse_ab_pair(
        shape=(16, 16, 24),
        num_particles=12_000,
        velocity_profile="poiseuille",
        motion_timestep_s=5e-3,
    )
    program = build_3d_bssfp_program(
        euler_phantom,
        matrix=(8, 8, 4),
        flip_angle_deg=20.0,
        repetition_time_s=6e-3,
        repetitions=3,
        acquisition_interval_s=0.75,
    )
    ckpts = (0.4, 1.0, 1.8)

    euler_res, euler_recon, euler_sum = run_single_case(
        "3d_bssfp",
        program,
        euler_phantom,
        kernel=DEFAULT_KERNEL,
        checkpoints_s=ckpts,
        simulation_timestep_s=100e-6,
        capture_snapshots=False,
    )
    lag_res, lag_recon, lag_sum = run_single_case(
        "3d_bssfp",
        program,
        lag_phantom,
        kernel=DEFAULT_KERNEL,
        checkpoints_s=ckpts,
        simulation_timestep_s=100e-6,
        capture_snapshots=True,
    )

    assert euler_recon.shape == lag_recon.shape
    assert np.all(np.isfinite(euler_recon))
    assert np.all(np.isfinite(lag_recon))
    assert euler_sum.recon_max_abs > 0.0
    assert lag_sum.recon_max_abs > 0.0

    # Both modes must produce Pyruvate, Lactate, and Alanine signal
    for pname in ("Pyruvate", "Lactate", "Alanine"):
        assert euler_sum.species_signal_l2[pname] > 0.0
        assert lag_sum.species_signal_l2[pname] > 0.0

    # ParticleSnapshot must capture Vessel, Capillary, and Tissue across time
    snap = lag_res.metadata.get("particle_snapshot")
    assert isinstance(snap, ParticleSnapshot)
    assert snap.times_s.size == len(ckpts) + 1
    assert snap.positions_m.shape == (len(ckpts) + 1, 12_000, 3)
    assert snap.concentration is not None
    all_comps = set(np.unique(snap.compartment).tolist())
    assert PARTICLE_VESSEL in all_comps
    assert PARTICLE_CAPILLARY in all_comps
    assert PARTICLE_TISSUE in all_comps
    assert lag_res.metadata["final_pool_concentration"] is not None
    assert lag_res.metadata["checkpoint_pool_concentration"] is not None


def test_mouse_2d_flash_ab_reconstructs_and_differs_physically():
    """Multi-slice 2D FLASH completes in both modes and captures Lagrangian transport physics."""
    euler_phantom, lag_phantom = build_mouse_ab_pair(
        shape=(16, 16, 24),
        num_particles=12_000,
        velocity_profile="plug",
        motion_timestep_s=5e-3,
    )
    program = build_2d_flash_program(
        euler_phantom,
        matrix=(8, 8),
        n_slices=3,
        slice_thickness_m=12e-3,
        slice_gap_m=4e-3,
        slice_offset_m=6e-3,
        flip_angle_deg=45.0,
        echo_time_s=3.5e-3,
        repetition_time_s=12e-3,
        repetitions=3,
        acquisition_interval_s=0.8,
    )
    ckpts = (0.5, 1.3)

    euler_res, euler_recon, euler_sum = run_single_case(
        "2d_flash",
        program,
        euler_phantom,
        kernel=DEFAULT_KERNEL,
        checkpoints_s=ckpts,
        simulation_timestep_s=100e-6,
        capture_snapshots=False,
    )
    lag_res, lag_recon, lag_sum = run_single_case(
        "2d_flash",
        program,
        lag_phantom,
        kernel=DEFAULT_KERNEL,
        checkpoints_s=ckpts,
        simulation_timestep_s=100e-6,
        capture_snapshots=True,
    )

    assert euler_recon.shape == lag_recon.shape
    assert np.all(np.isfinite(euler_recon))
    assert np.all(np.isfinite(lag_recon))
    assert euler_sum.total_signal_l2 > 0.0
    assert lag_sum.total_signal_l2 > 0.0
    # Lagrangian moving spins and Eulerian delayed_source produce distinct ADC signals
    rel_diff = np.linalg.norm(lag_res.signal - euler_res.signal) / max(
        np.linalg.norm(euler_res.signal), 1e-30
    )
    assert rel_diff > 1e-2


@pytest.mark.skipif(not HAS_METAL, reason="Apple Metal GPU unavailable")
def test_mouse_3d_bssfp_metal_vs_cpu_parity():
    """Realistic 3D bSSFP on Lagrangian MousePerfusionPhantom matches CPU Float64 vs Metal GPU."""
    _, lag_phantom = build_mouse_ab_pair(
        shape=(16, 16, 24),
        num_particles=8_000,
        velocity_profile="poiseuille",
        motion_timestep_s=5e-3,
    )
    program = build_3d_bssfp_program(
        lag_phantom,
        matrix=(6, 6, 4),
        flip_angle_deg=20.0,
        repetition_time_s=6e-3,
        repetitions=2,
        acquisition_interval_s=0.9,
    )
    res_cpu, _, _ = run_single_case(
        "3d_bssfp",
        program,
        lag_phantom,
        kernel="production",
        checkpoints_s=(0.8,),
        simulation_timestep_s=100e-6,
        capture_snapshots=False,
    )
    res_gpu, _, _ = run_single_case(
        "3d_bssfp",
        program,
        lag_phantom,
        kernel="metal",
        checkpoints_s=(0.8,),
        simulation_timestep_s=100e-6,
        capture_snapshots=False,
    )

    nrmse = np.linalg.norm(res_gpu.signal - res_cpu.signal) / np.linalg.norm(
        res_cpu.signal
    )
    assert nrmse < 2e-3, f"3D bSSFP Metal vs CPU NRMSE={nrmse:.3e}"


def test_dynamic_timestep_error_safe_on_lagrangian_mouse_phantom():
    """estimate_dynamic_timestep_error evaluates RF step cleanly without Lagrangian 6D crash."""
    _, lag_phantom = build_mouse_ab_pair(
        shape=(12, 12, 18),
        num_particles=4_000,
        motion_timestep_s=5e-3,
    )
    rf_dur = 2e-4
    amp_hz = (20.0 / 360.0) / rf_dur
    prog = SequenceProgram(
        events=[
            RFEvent(
                start_s=0.0,
                samples_hz=np.array([amp_hz], dtype=np.complex128),
                raster_s=rf_dur,
            ),
            ADCEvent(start_s=1e-3, num_samples=1, dwell_s=1e-5),
        ],
        duration_s=2e-3,
    )
    est = estimate_dynamic_timestep_error(
        prog,
        lag_phantom,
        simulation_timestep_s=50e-6,
        max_voxels=4,
    )
    assert est.status in {"checked", "truncated"}
    assert np.isfinite(est.max_vector_error)
    assert est.worst_probe.get("motion_excluded") is True


def test_simulate_spectral_sequence_forwards_motion():
    """BlochSimulator.simulate_spectral_sequence runs moving-spin motion on SpectralPhantom."""
    shape = (4, 4, 4)
    fov = (0.04, 0.04, 0.04)
    conc_a = np.ones(shape, dtype=float)
    conc_b = np.full(shape, 0.5, dtype=float)
    phantom = SpectralPhantom(
        shape=shape,
        fov=fov,
        species=[
            ChemicalSpecies(name="PeakA", chemical_shift_ppm=0.0, t1=1.0, t2=0.05),
            ChemicalSpecies(name="PeakB", chemical_shift_ppm=5.0, t1=1.0, t2=0.05),
        ],
        concentration_maps={"PeakA": conc_a, "PeakB": conc_b},
        field_strength=7.0,
        nucleus="C13",
    )
    rf_dur = 1e-4
    amp_hz = (90.0 / 360.0) / rf_dur
    prog = SequenceProgram(
        events=[
            RFEvent(
                start_s=0.0,
                samples_hz=np.array([amp_hz], dtype=np.complex128),
                raster_s=rf_dur,
            ),
            ADCEvent(start_s=2e-3, num_samples=8, dwell_s=5e-5),
        ],
        duration_s=5e-3,
    )
    sim = BlochSimulator(use_parallel=False)
    motion = VelocityFieldMotion(
        constant_velocity_m_s=(0.0, 0.0, 0.1), boundary_mode="periodic"
    )
    cfg = MovingSpinConfig(motion_timestep_s=5e-4, return_particle_snapshots=True)
    res = sim.simulate_spectral_sequence(
        prog, phantom, motion=motion, motion_config=cfg, checkpoints_s=(2.5e-3,)
    )
    assert res.species_signal.shape == (2, 8)
    assert np.all(np.isfinite(res.signal))
    assert res.metadata.get("motion_active") is True
    assert isinstance(res.metadata.get("particle_snapshot"), ParticleSnapshot)


def test_project_io_roundtrips_particle_snapshot(tmp_path: Path):
    """Saving and loading a .blochproj preserves ParticleSnapshot arrays losslessly."""
    _, lag_phantom = build_mouse_ab_pair(
        shape=(10, 10, 14),
        num_particles=1_500,
        motion_timestep_s=5e-3,
    )
    prog = SequenceProgram(
        events=[ADCEvent(start_s=0.6, num_samples=2, dwell_s=1e-5)],
        duration_s=0.65,
    )
    sim = BlochSimulator(use_parallel=False)
    res = sim.simulate_dynamic_sequence(
        prog,
        lag_phantom,
        checkpoints_s=(0.3,),
        motion_config=lag_phantom.build_moving_config(return_particle_snapshots=True),
    )
    orig_snap = res.metadata["particle_snapshot"]
    assert isinstance(orig_snap, ParticleSnapshot)

    proj_path = tmp_path / "lagrangian_snapshot.blochproj"
    save_project(
        proj_path,
        state={},
        phantom=lag_phantom,
        program=prog,
        sequence_result=res,
    )
    loaded = load_project(proj_path)
    restored_snap = loaded["sequence_result"].metadata["particle_snapshot"]
    assert isinstance(restored_snap, ParticleSnapshot)
    np.testing.assert_allclose(restored_snap.times_s, orig_snap.times_s)
    np.testing.assert_allclose(restored_snap.positions_m, orig_snap.positions_m)
    np.testing.assert_allclose(restored_snap.magnetization, orig_snap.magnetization)
    np.testing.assert_allclose(restored_snap.concentration, orig_snap.concentration)
    np.testing.assert_array_equal(restored_snap.compartment, orig_snap.compartment)
    np.testing.assert_allclose(restored_snap.weights, orig_snap.weights)
