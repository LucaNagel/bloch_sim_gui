"""Physics & Metal-vs-CPU parity tests for Milestone 3.2/3.3 Lagrangian perfusion.

Validates:
- Exact dose / mass conservation in closed-loop recirculation (R1=0, kPL=kPA=0)
- Physiological vascular transit order (tail vein -> heart/lungs -> kidneys)
- RF-tagging / downstream saturation test (slice-selective 90 deg pulse on aorta
  depletes downstream renal signal in Lagrangian mode, unlike Eulerian delayed_source)
- Multi-pool metabolic balance (Pyruvate -> Lactate in kidneys, Alanine in liver)
  and Apple Metal GPU vs Float64 CPU parity
- Active breathing deformation in MousePerfusionPhantom
- Backwards-compatible MousePerfusionConfig serialization
"""

from __future__ import annotations

import numpy as np
import pytest

from blochsimulator import (
    ADCEvent,
    GradientEvent,
    MousePerfusionConfig,
    MousePerfusionPhantom,
    MovingSpinConfig,
    RFEvent,
    SequenceProgram,
)
from blochsimulator.dynamic_phantom import simulate_dynamic_sequence

try:
    from blochsimulator.moving_metal_cy import is_metal_available

    HAS_METAL = bool(is_metal_available())
except Exception:
    HAS_METAL = False

BACKENDS = ["production", "metal"] if HAS_METAL else ["production"]


def _small_mouse_config(**overrides) -> MousePerfusionConfig:
    defaults = dict(
        shape=(20, 20, 32),
        fov_m=(0.032, 0.032, 0.105),
        mouse_size_m=(0.028, 0.028, 0.090),
        injection_compound="pyruvate",
        injection_start_s=0.0,
        injection_duration_s=1.0,
        circulation_delay_s=0.6,
        transport_mode="lagrangian",
        lagrangian_num_particles=12_000,
        lagrangian_velocity_profile="plug",
        lagrangian_recirculation=True,
        lagrangian_motion_timestep_s=5e-3,
        lagrangian_seed=42,
    )
    defaults.update(overrides)
    return MousePerfusionConfig(**defaults)


def _multi_readout_program(times_s, flip_deg: float = 10.0) -> SequenceProgram:
    """Simple multi-timepoint non-selective excitation + ADC probe sequence."""
    rf_dur = 1e-4
    amp_hz = (flip_deg / 360.0) / rf_dur
    events = []
    crush_times = []
    for t in times_s:
        events.append(
            RFEvent(
                start_s=float(t),
                samples_hz=np.array([amp_hz], dtype=np.complex128),
                raster_s=rf_dur,
            )
        )
        events.append(
            ADCEvent(start_s=float(t) + rf_dur + 1e-5, num_samples=1, dwell_s=1e-5)
        )
        crush_times.append(float(t) + rf_dur + 5e-5)
    return SequenceProgram(
        events=events,
        duration_s=float(max(times_s)) + 2e-3,
        metadata={"definitions": {"IdealSpoilerEndTimes": crush_times}},
    )


@pytest.mark.parametrize("kernel", BACKENDS)
def test_lagrangian_perfusion_exact_dose_conservation(kernel):
    """With R1~0, kPL=kPA=0 and recirculation=True, total dose is conserved exactly."""
    cfg = _small_mouse_config(
        injected_t1_s=1e6,
        metabolite_t1_s=1e6,
        left_cortex_kpl_s_inv=0.0,
        left_medulla_kpl_s_inv=0.0,
        right_cortex_kpl_s_inv=0.0,
        right_medulla_kpl_s_inv=0.0,
        liver_kpa_s_inv=0.0,
        heart_kpl_s_inv=0.0,
        heart_kpa_s_inv=0.0,
        brain_kpl_s_inv=0.0,
        brain_kpa_s_inv=0.0,
        lagrangian_recirculation=True,
        lagrangian_num_particles=8_000,
    )
    phantom = cfg.build()
    ckpts = (0.3, 0.6, 1.0, 2.0)
    prog = SequenceProgram(
        events=[ADCEvent(start_s=2.5, num_samples=1, dwell_s=1e-5)],
        duration_s=2.51,
    )
    res = simulate_dynamic_sequence(
        prog,
        phantom,
        sequence_kernel=kernel,
        checkpoints_s=ckpts,
        motion_config=phantom.build_moving_config(return_particle_snapshots=True),
    )

    snap = res.metadata["particle_snapshot"]
    curve = phantom.pyruvate_inflow.rate_curve_s_inv
    vox_vol = phantom.voxel_volume_m3

    for idx, t in enumerate(ckpts):
        expected_mol = curve.integral(0.0, t)
        # Sum concentration over all pools & particles * voxel_volume = total moles
        actual_mol = float(np.sum(snap.concentration[idx]) * vox_vol)
        rel_err = abs(actual_mol - expected_mol) / max(expected_mol, 1e-12)
        assert (
            rel_err < 1e-3
        ), f"kernel={kernel}, t={t}s: actual={actual_mol:.6e} mol vs expected={expected_mol:.6e} mol"

    # Final dose must match full injected dose
    full_dose = float(cfg.injection_amount_umol) * 1e-6
    final_mol = float(np.sum(snap.concentration[-1]) * vox_vol)
    assert abs(final_mol - full_dose) / full_dose < 1e-4


@pytest.mark.parametrize("kernel", BACKENDS)
def test_vascular_transit_reaches_kidneys_after_circulation_delay(kernel):
    """Short bolus injected at tail vein arrives in kidneys near circulation_delay_s."""
    cfg = _small_mouse_config(
        injection_duration_s=0.1,
        circulation_delay_s=0.6,
        lagrangian_num_particles=10_000,
        lagrangian_velocity_profile="plug",
    )
    phantom = cfg.build()
    ckpts = (0.15, 0.35, 0.75, 1.2)
    prog = SequenceProgram(
        events=[ADCEvent(start_s=1.25, num_samples=1, dwell_s=1e-5)],
        duration_s=1.26,
    )
    res = simulate_dynamic_sequence(
        prog, phantom, sequence_kernel=kernel, checkpoints_s=ckpts
    )
    conc_ckpts = res.metadata[
        "checkpoint_pool_concentration"
    ]  # (n_ckpt, npools, nx, ny, nz)
    kidney_mask = np.isin(phantom.anatomy_labels, (2, 3, 4, 5))

    renal_conc = [
        float(np.sum(conc_ckpts[i, :, kidney_mask])) for i in range(len(ckpts))
    ]
    # At t=0.15s and t=0.35s, bolus is still in tail vein / heart / lungs -> kidney ~ 0
    assert renal_conc[0] == 0.0
    assert renal_conc[1] < 0.01 * max(renal_conc)
    # By t=0.75s..1.2s, bolus has arrived in kidneys
    assert max(renal_conc[2], renal_conc[3]) > 0.0


@pytest.mark.parametrize("kernel", BACKENDS)
def test_rf_tagging_saturates_downstream_kidneys(kernel):
    """Slice-selective 90 deg tagging on descending aorta reduces downstream kidney Mz."""
    cfg = _small_mouse_config(
        injection_duration_s=0.25,
        circulation_delay_s=0.6,
        injected_t1_s=30.0,
        left_cortex_kpl_s_inv=0.0,
        left_medulla_kpl_s_inv=0.0,
        right_cortex_kpl_s_inv=0.0,
        right_medulla_kpl_s_inv=0.0,
        liver_kpa_s_inv=0.0,
        lagrangian_num_particles=15_000,
        lagrangian_velocity_profile="plug",
        lagrangian_recirculation=True,
    )
    phantom = cfg.build()

    # Descending aorta spans z_atlas in [-0.08, +0.42] -> physical z in [+0.00, +0.018 m].
    # Place a thick selective 90 deg tagging band centered at z = +0.010 m (above kidneys,
    # which sit at z_atlas ~ -0.10 -> z_phys ~ -0.003 m).
    rf_dur = 1e-3
    n_rf = 40
    t_rf = np.linspace(-0.5, 0.5, n_rf)
    sinc_w = np.sinc(2.0 * t_rf) * (0.5 + 0.5 * np.cos(2.0 * np.pi * t_rf))
    area_s = float(np.sum(sinc_w) * (rf_dur / n_rf))
    amp_90 = 0.25 / area_s  # 90 deg
    # BW ~ 2000 Hz; for 12 mm slab -> Gz = 166,667 Hz/m; offset for z0=+10 mm -> +1667 Hz
    gz_tag = 166_667.0
    df_tag = gz_tag * 0.010

    # Tag repeatedly during t = 0.35..0.65 s while bolus passes through aorta/heart
    tag_events = []
    crush_times = []
    for t_tag in np.linspace(0.35, 0.65, 8):
        tag_events.append(
            RFEvent(
                start_s=float(t_tag),
                samples_hz=(amp_90 * sinc_w).astype(np.complex128),
                raster_s=rf_dur / n_rf,
                frequency_offset_hz=df_tag,
            )
        )
        tag_events.append(
            GradientEvent(
                axis="z",
                start_s=float(t_tag),
                samples_hz_per_m=np.array([gz_tag], dtype=np.float64),
                raster_s=rf_dur,
            )
        )
        crush_times.append(float(t_tag) + rf_dur + 1e-5)

    tag_events.append(ADCEvent(start_s=1.2, num_samples=1, dwell_s=1e-5))
    prog_tagged = SequenceProgram(
        events=tag_events,
        duration_s=1.21,
        metadata={"definitions": {"IdealSpoilerEndTimes": crush_times}},
    )
    prog_control = SequenceProgram(
        events=[ADCEvent(start_s=1.2, num_samples=1, dwell_s=1e-5)],
        duration_s=1.21,
    )

    res_ctrl = simulate_dynamic_sequence(
        prog_control, phantom, sequence_kernel=kernel, simulation_timestep_s=25e-6
    )
    res_tag = simulate_dynamic_sequence(
        prog_tagged, phantom, sequence_kernel=kernel, simulation_timestep_s=25e-6
    )

    kidney_mask = np.isin(phantom.anatomy_labels, (2, 3, 4, 5))
    mz_ctrl = float(np.sum(res_ctrl.final_pool_magnetization[0, kidney_mask, 2]))
    mz_tag = float(np.sum(res_tag.final_pool_magnetization[0, kidney_mask, 2]))
    assert mz_ctrl > 0.0
    # Downstream kidney Mz must be significantly depleted by upstream aortic tagging!
    assert mz_tag < 0.7 * mz_ctrl, (
        f"Expected strong downstream RF-tag saturation in kidneys: "
        f"tagged={mz_tag:.4e} vs control={mz_ctrl:.4e}"
    )


@pytest.mark.skipif(not HAS_METAL, reason="Apple Metal GPU unavailable")
def test_multipool_metabolism_cpu_vs_metal_parity():
    """Pyruvate -> Lactate (kidney) & Alanine (liver): CPU Float64 vs Metal GPU agreement."""
    cfg = _small_mouse_config(
        injection_duration_s=0.5,
        circulation_delay_s=0.5,
        left_cortex_kpl_s_inv=0.25,
        right_cortex_kpl_s_inv=0.25,
        liver_kpa_s_inv=0.20,
        lagrangian_num_particles=12_000,
        lagrangian_velocity_profile="poiseuille",
        lagrangian_motion_timestep_s=5e-3,
    )
    phantom = cfg.build()
    prog = _multi_readout_program(np.linspace(0.5, 4.0, 8), flip_deg=15.0)

    res_cpu = simulate_dynamic_sequence(
        prog, phantom, sequence_kernel="production", checkpoints_s=(2.0, 4.0)
    )
    res_gpu = simulate_dynamic_sequence(
        prog, phantom, sequence_kernel="metal", checkpoints_s=(2.0, 4.0)
    )

    assert res_gpu.metadata["transport_solver"] == "lagrangian_moving_spins"
    assert res_gpu.metadata["sequence_kernel"] == "metal"
    assert len(res_gpu.pool_names) == 3  # Pyruvate, Lactate, Alanine

    # Verify metabolic products actually formed
    lac_sig = np.linalg.norm(res_gpu.species_signal[1])
    ala_sig = np.linalg.norm(res_gpu.species_signal[2])
    assert lac_sig > 0.0, "Expected Lactate signal in kidneys"
    assert ala_sig > 0.0, "Expected Alanine signal in liver"

    # Verify Metal vs Float64 CPU agreement across total and per-pool signals
    nrmse_total = np.linalg.norm(res_gpu.signal - res_cpu.signal) / np.linalg.norm(
        res_cpu.signal
    )
    assert nrmse_total < 1e-3, f"Total signal NRMSE={nrmse_total:.3e}"
    for p_idx, pname in enumerate(res_cpu.pool_names):
        denom = np.linalg.norm(res_cpu.species_signal[p_idx])
        if denom > 0:
            err_p = (
                np.linalg.norm(
                    res_gpu.species_signal[p_idx] - res_cpu.species_signal[p_idx]
                )
                / denom
            )
            assert err_p < 2e-3, f"Pool {pname} NRMSE={err_p:.3e}"


def test_mouse_config_roundtrip_and_active_breathing_metadata():
    """MousePerfusionConfig roundtrips Lagrangian fields and defaults legacy configs."""
    legacy = MousePerfusionConfig.from_dict({"name": "Legacy mouse"})
    assert legacy.transport_mode == "delayed_source"

    cfg = _small_mouse_config(
        breathing_enabled=True,
        breathing_amplitude_mm=1.5,
        lagrangian_num_particles=5_000,
    )
    restored = MousePerfusionConfig.from_dict(cfg.to_dict())
    assert restored.transport_mode == "lagrangian"
    assert restored.lagrangian_num_particles == 5_000

    phantom = restored.build()
    assert phantom.metadata["transport_solver"] == "lagrangian_moving_spins"
    assert phantom.metadata["breathing_model"] == "active_bloch"

    prog = _multi_readout_program([0.8, 1.5], flip_deg=10.0)
    res = simulate_dynamic_sequence(
        prog,
        phantom,
        sequence_kernel="metal" if HAS_METAL else "production",
    )
    assert res.metadata["breathing_model"] == "active_bloch"
    assert np.all(np.isfinite(res.signal))


@pytest.mark.skipif(not HAS_METAL, reason="Apple Metal GPU unavailable")
def test_13c_pyruvate_ss_3d_bssfp_sliced_metal_parity_and_chunking(tmp_path):
    """13C pyruvate mouse + 3D SS-bSSFP slices Metal command buffers cleanly and matches CPU."""
    from blochsimulator.sequence import (
        SequenceCompiler,
        load_pulseq,
        make_pulseq_spectral_selective_bssfp,
    )
    from blochsimulator.sequence.bytecode import compile_bytecode
    from blochsimulator.sequence.moving_runner import _compute_moving_chunk_size

    cfg = _small_mouse_config(
        injection_duration_s=0.6,
        circulation_delay_s=0.4,
        left_cortex_kpl_s_inv=0.20,
        right_cortex_kpl_s_inv=0.20,
        liver_kpa_s_inv=0.15,
        breathing_enabled=True,
        breathing_amplitude_mm=1.0,
        lagrangian_num_particles=10_000,
        lagrangian_motion_timestep_s=1e-3,
    )
    phantom = cfg.build()

    # Compact 3D SS-bSSFP with an acquisition interval gap so both multi-op
    # command-buffer slicing and long-OP_FREE substep slicing are exercised.
    pulseq_obj = make_pulseq_spectral_selective_bssfp(
        matrix=(16, 4, 4),
        fov_m=(0.056, 0.028, 0.021),
        repetitions=2,
        acquisition_interval_s=0.8,
        nucleus="C13",
        field_strength_t=7.0,
    )
    seq_path = tmp_path / "ss_3d_bssfp_13c.seq"
    pulseq_obj.write(str(seq_path), v141_compat=True)
    prog = load_pulseq(seq_path)

    # Verify interactive chunk sizing accounts for fine motion substeps + 3 pools
    comp_seq = SequenceCompiler().compile(prog, simulation_timestep_s=25e-6)
    bc = compile_bytecode(comp_seq, ideal_crush=True, motion_active=True)
    chunk_sz = _compute_moving_chunk_size(
        200_000,
        bytecode=bc,
        effective_npools=3,
        actual_backend="metal",
        interactive=True,
        motion_active=True,
        motion_timestep_s=1e-4,
        track_conc=True,
    )
    assert 2_048 <= chunk_sz < 16_384

    progress_steps = []
    res_gpu = simulate_dynamic_sequence(
        prog,
        phantom,
        sequence_kernel="metal",
        checkpoints_s=(0.5,),
        progress_callback=lambda done, total: progress_steps.append((done, total)),
    )
    res_cpu = simulate_dynamic_sequence(
        prog,
        phantom,
        sequence_kernel="production",
        checkpoints_s=(0.5,),
    )

    assert len(progress_steps) >= 2
    assert np.linalg.norm(res_cpu.signal) > 0.0
    # 3D phase-encoded outer k-space lines cancel ~1000x vs Mz, magnifying
    # FP32 transverse bucket summation rounding (~1e-6 of M0) to ~4e-3 of ||S||.
    nrmse = np.linalg.norm(res_gpu.signal - res_cpu.signal) / np.linalg.norm(
        res_cpu.signal
    )
    assert nrmse < 6e-3, f"3D SS-bSSFP sliced Metal vs CPU NRMSE={nrmse:.3e}"
    ckpt_nrmse = np.linalg.norm(
        res_gpu.checkpoint_magnetization - res_cpu.checkpoint_magnetization
    ) / max(1e-30, np.linalg.norm(res_cpu.checkpoint_magnetization))
    assert ckpt_nrmse < 5e-4, f"Checkpoint NRMSE={ckpt_nrmse:.3e}"
