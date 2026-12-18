"""Tests for 1H-DCE contrast_relaxation in the Lagrangian moving-spin engine.

Validates:
1. Exact numerical parity between Lagrangian (CPU & Metal, stationary spins)
   and Eulerian dynamic_spin_major across multiple contrast epochs and nonzero
   kinetics_time_offset_s.
2. Strict CPU <-> Metal parity for full 1H-DCE MousePerfusionPhantom with
   circulating vascular blood particles (prefill_vessels + include_stationary_tissue),
   disjoint single-pool fast path, and active respiratory motion.
3. Physical T1-weighted DCE enhancement (kidney cortex & arterial blood signal
   increases with Gd-DOTA relative to contrast-free control).
4. Multi-pool non-disjoint fallback with contrast_relaxation (CPU <-> Metal parity).
"""

from __future__ import annotations

import numpy as np
import pytest

from blochsimulator import (
    ADCEvent,
    BreathingMotion,
    CompositeMotion,
    MousePerfusionConfig,
    MovingSpinConfig,
    RFEvent,
    SequenceProgram,
)
from blochsimulator.dynamic_phantom import (
    ContrastRelaxation,
    DynamicSpectralPhantom,
    simulate_dynamic_sequence,
)
from blochsimulator.spectral_phantom import ChemicalSpecies

try:
    from blochsimulator.moving_metal_cy import is_metal_available

    HAS_METAL = bool(is_metal_available())
except Exception:
    HAS_METAL = False

BACKENDS = ["production", "metal"] if HAS_METAL else ["production"]
RASTER = 20e-6


def _make_spgr_dce_sequence(
    *,
    n_bursts: int = 3,
    tr_burst_s: float = 0.6,
    pulses_per_burst: int = 4,
    tr_inner_s: float = 15e-3,
    flip_deg: float = 25.0,
    rf_duration_s: float = 200e-6,
    te_s: float = 2.0e-3,
) -> SequenceProgram:
    """Short spoiled-GRE train spanning multiple contrast epochs."""
    n_samp = int(round(rf_duration_s / RASTER))
    amp_hz = np.deg2rad(flip_deg) / (2.0 * np.pi * rf_duration_s)
    events = []
    spoilers = []
    for b in range(n_bursts):
        t_burst = b * tr_burst_s
        for p in range(pulses_per_burst):
            t0 = t_burst + p * tr_inner_s
            events.append(
                RFEvent(t0, np.full(n_samp, amp_hz + 0j, dtype=np.complex128), RASTER)
            )
            events.append(ADCEvent(t0 + te_s, 1, RASTER))
            spoilers.append(t0 + te_s + 2.0e-3)
    duration_s = (n_bursts - 1) * tr_burst_s + pulses_per_burst * tr_inner_s + 5e-3
    return SequenceProgram(
        tuple(events),
        duration_s=duration_s,
        metadata={"definitions": {"IdealSpoilerEndTimes": spoilers}},
    )


def _build_h1_dce_mouse(
    *,
    shape=(8, 8, 14),
    transport_mode: str = "lagrangian",
    injection_compound: str = "contrast_agent",
    kinetics_time_offset_s: float = 0.0,
    breathing_enabled: bool = False,
    breathing_amplitude_mm: float = 1.5,
    num_particles: int = 1200,
):
    cfg = MousePerfusionConfig(
        shape=shape,
        nucleus="H1",
        injection_compound=injection_compound,
        injection_concentration_mm=80.0,
        injection_volume_ul=50.0,
        injection_start_s=0.2,
        injection_duration_s=1.0,
        contrast_step_s=0.5,
        transport_mode=transport_mode,
        lagrangian_num_particles=num_particles,
        lagrangian_motion_timestep_s=5e-3,
        lagrangian_idle_motion_timestep_s=50e-3,
        breathing_enabled=breathing_enabled,
        breathing_amplitude_mm=breathing_amplitude_mm,
        breathing_rate_hz=1.0,
    )
    phantom = cfg.build()
    phantom.kinetics_time_offset_s = float(kinetics_time_offset_s)
    return phantom


@pytest.mark.parametrize("kinetics_offset_s", [0.0, 1.2])
@pytest.mark.parametrize("backend", BACKENDS)
def test_lagrangian_stationary_matches_eulerian_dce_contrast(
    kinetics_offset_s: float, backend: str
):
    """Stationary Lagrangian 1H-DCE matches Eulerian dynamic kernel tightly."""
    phantom = _build_h1_dce_mouse(
        shape=(8, 8, 14),
        transport_mode="delayed_source",
        kinetics_time_offset_s=kinetics_offset_s,
    )
    program = _make_spgr_dce_sequence(n_bursts=4, tr_burst_s=0.6, pulses_per_burst=4)

    res_euler = simulate_dynamic_sequence(
        program,
        phantom,
        sequence_kernel="production",
        simulation_timestep_s=RASTER,
        use_parallel=False,
    )

    # Zero-amplitude active breathing keeps all spins stationary while exercising
    # the full Lagrangian moving-spin path (with disjoint 1-pool fast path).
    zero_motion = CompositeMotion(
        breathing=BreathingMotion(rate_hz=1.0, amplitude_m=(0.0, 0.0, 1e-15))
    )
    mov_cfg = MovingSpinConfig(
        motion_timestep_s=10e-3,
        idle_motion_timestep_s=100e-3,
        seed=42,
    )
    res_lag = simulate_dynamic_sequence(
        program,
        phantom,
        sequence_kernel=backend,
        simulation_timestep_s=RASTER,
        motion=zero_motion,
        motion_config=mov_cfg,
        use_parallel=False,
    )

    assert res_lag.metadata["transport_solver"] == "lagrangian_moving_spins"
    assert res_lag.metadata["contrast_relaxation_active"] is True
    assert res_lag.metadata["disjoint_single_pool_fast_path"] is True

    rtol = 1e-4 if backend == "metal" else 1e-8
    atol = 1e-4 if backend == "metal" else 1e-8
    np.testing.assert_allclose(res_lag.signal, res_euler.signal, rtol=rtol, atol=atol)
    np.testing.assert_allclose(
        res_lag.species_signal, res_euler.species_signal, rtol=rtol, atol=atol
    )
    np.testing.assert_allclose(
        res_lag.final_pool_magnetization,
        res_euler.final_pool_magnetization,
        rtol=rtol,
        atol=atol,
    )


def test_lagrangian_h1_dce_mouse_vascular_and_breathing_enhancement_and_parity():
    """Full 1H-DCE mouse (vascular blood + stationary organs + breathing):
    1. Gd-DOTA enhances T1-weighted SPGR signal vs contrast-free control.
    2. Strict CPU <-> Metal parity across signal, pools, and checkpoints.
    """
    phantom_dce = _build_h1_dce_mouse(
        shape=(8, 8, 14),
        transport_mode="lagrangian",
        injection_compound="contrast_agent",
        kinetics_time_offset_s=0.5,
        breathing_enabled=True,
        breathing_amplitude_mm=1.5,
        num_particles=1200,
    )
    phantom_ctrl = _build_h1_dce_mouse(
        shape=(8, 8, 14),
        transport_mode="lagrangian",
        injection_compound="pyruvate",  # invisible to 1H -> no contrast_relaxation
        kinetics_time_offset_s=0.5,
        breathing_enabled=True,
        breathing_amplitude_mm=1.5,
        num_particles=1200,
    )
    assert phantom_dce.contrast_relaxation is not None
    assert phantom_ctrl.contrast_relaxation is None

    # Rapid short-TR SPGR train with 35 deg flip angle so T1 shortening gives
    # strong longitudinal recovery enhancement.
    program = _make_spgr_dce_sequence(
        n_bursts=3,
        tr_burst_s=0.8,
        pulses_per_burst=8,
        tr_inner_s=12e-3,
        flip_deg=35.0,
    )
    ckpts = (0.5, 1.2)

    res_cpu = simulate_dynamic_sequence(
        program,
        phantom_dce,
        sequence_kernel="production",
        simulation_timestep_s=RASTER,
        checkpoints_s=ckpts,
        use_parallel=False,
    )
    res_ctrl = simulate_dynamic_sequence(
        program,
        phantom_ctrl,
        sequence_kernel="production",
        simulation_timestep_s=RASTER,
        checkpoints_s=ckpts,
        use_parallel=False,
    )

    assert res_cpu.metadata["contrast_relaxation_active"] is True
    assert res_cpu.metadata["contrast_vascular_mapping"] == "arterial_venous_edge"
    assert res_cpu.metadata["disjoint_single_pool_fast_path"] is True
    assert res_ctrl.metadata["contrast_relaxation_active"] is False

    # Check strong T1 enhancement in late burst for Kidney cortex & Blood water
    pool_names = list(res_cpu.pool_names)
    blood_idx = pool_names.index("Blood water")
    cortex_idx = next(i for i, n in enumerate(pool_names) if "cortex" in n.lower())
    late_adc = slice(-4, None)

    blood_dce = float(np.mean(np.abs(res_cpu.species_signal[blood_idx, late_adc])))
    blood_ctrl = float(np.mean(np.abs(res_ctrl.species_signal[blood_idx, late_adc])))
    cortex_dce = float(np.mean(np.abs(res_cpu.species_signal[cortex_idx, late_adc])))
    cortex_ctrl = float(np.mean(np.abs(res_ctrl.species_signal[cortex_idx, late_adc])))

    assert blood_dce > 1.25 * blood_ctrl
    assert cortex_dce > 1.10 * cortex_ctrl

    # Strict CPU <-> Metal parity
    if HAS_METAL:
        res_metal = simulate_dynamic_sequence(
            program,
            phantom_dce,
            sequence_kernel="metal",
            simulation_timestep_s=RASTER,
            checkpoints_s=ckpts,
            use_parallel=False,
        )
        assert res_metal.metadata["contrast_relaxation_active"] is True
        assert res_metal.metadata["dynamic_kernel_path"] == "metal"
        # Metal float32 vascular positions & epoch math match FP64 CPU closely
        np.testing.assert_allclose(
            res_metal.signal, res_cpu.signal, rtol=2e-3, atol=2e-3
        )
        np.testing.assert_allclose(
            res_metal.species_signal, res_cpu.species_signal, rtol=2e-3, atol=2e-3
        )
        np.testing.assert_allclose(
            res_metal.final_pool_magnetization,
            res_cpu.final_pool_magnetization,
            rtol=3e-3,
            atol=3e-3,
        )


def test_non_disjoint_multipool_contrast_cpu_metal_parity():
    """Verify contrast_relaxation works on the general N-pool path (no fast path)."""
    shape = (3, 3, 3)
    fov = (0.015, 0.015, 0.015)
    p0 = ChemicalSpecies(name="Water A", t1=1.4, t2=0.06, chemical_shift_ppm=0.0)
    p1 = ChemicalSpecies(name="Water B", t1=0.9, t2=0.05, chemical_shift_ppm=1.5)
    ones = np.ones(shape, dtype=np.float64)
    cmap = np.zeros(shape, dtype=np.int32)
    cmap[1:, :, :] = 1
    times = np.array([0.0, 0.5, 1.0, 2.0], dtype=np.float64)
    dr1 = np.array([[0.0, 0.0], [2.0, 5.0], [3.0, 8.0], [1.0, 3.0]], dtype=np.float64)
    dr2 = 1.4 * dr1
    contrast = ContrastRelaxation(
        compartment_map=cmap,
        times_s=times,
        delta_r1_s_inv=dr1,
        delta_r2_s_inv=dr2,
        step_s=0.5,
        compartment_names=("Compartment 0", "Compartment 1"),
    )
    phantom = DynamicSpectralPhantom(
        shape=shape,
        fov=fov,
        pools=(p0, p1),
        initial_concentration_maps={"Water A": ones.copy(), "Water B": 0.5 * ones},
        initial_spin_density_maps={"Water A": ones.copy(), "Water B": 0.5 * ones},
        equilibrium_polarization=1.0,
        kpl_map_s_inv=np.zeros(shape, dtype=np.float64),
        nucleus="H1",
        field_strength=7.0,
        contrast_relaxation=contrast,
    )
    program = _make_spgr_dce_sequence(
        n_bursts=3, tr_burst_s=0.5, pulses_per_burst=5, tr_inner_s=15e-3, flip_deg=30.0
    )
    motion = CompositeMotion(
        breathing=BreathingMotion(rate_hz=1.0, amplitude_m=(0.0, 0.0, 1e-3))
    )
    mov_cfg = MovingSpinConfig(motion_timestep_s=5e-3, idle_motion_timestep_s=50e-3)

    res_cpu = simulate_dynamic_sequence(
        program,
        phantom,
        sequence_kernel="production",
        simulation_timestep_s=RASTER,
        motion=motion,
        motion_config=mov_cfg,
        use_parallel=False,
    )
    assert res_cpu.metadata["disjoint_single_pool_fast_path"] is False
    assert res_cpu.metadata["contrast_relaxation_active"] is True
    assert res_cpu.metadata["contrast_vascular_mapping"] == "spatial_voxel"

    # Compartment 1 has much higher dR1 than compartment 0 -> stronger Mz recovery
    mz_a = res_cpu.final_pool_magnetization[0, :, :, :, 2]
    assert float(np.mean(mz_a[cmap == 1])) > float(np.mean(mz_a[cmap == 0])) + 0.05

    if HAS_METAL:
        res_metal = simulate_dynamic_sequence(
            program,
            phantom,
            sequence_kernel="metal",
            simulation_timestep_s=RASTER,
            motion=motion,
            motion_config=mov_cfg,
            use_parallel=False,
        )
        np.testing.assert_allclose(
            res_metal.signal, res_cpu.signal, rtol=1e-4, atol=1e-4
        )
        np.testing.assert_allclose(
            res_metal.species_signal, res_cpu.species_signal, rtol=1e-4, atol=1e-4
        )
        np.testing.assert_allclose(
            res_metal.final_pool_magnetization,
            res_cpu.final_pool_magnetization,
            rtol=1e-4,
            atol=1e-4,
        )
