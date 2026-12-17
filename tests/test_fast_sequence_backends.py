"""Comprehensive accuracy, feature-parity, determinism, and regression tests
for the Phase 1/2 fast bytecode backends (``cpu_fast`` and ``metal``).
"""

from pathlib import Path

import numpy as np
import pytest

from blochsimulator import BlochSimulator, detect_kernel_capabilities
from blochsimulator.phantom import Phantom
from blochsimulator.sequence import (
    ADCEvent,
    GradientEvent,
    RFEvent,
    SequenceProgram,
    SpinSampling,
    load_pulseq,
)

pytest.importorskip("blochsimulator.fast_cpu_cy")

CAPS = detect_kernel_capabilities()["sequence"]
METAL_AVAILABLE = CAPS["metal"].available

ALL_BACKENDS = [
    pytest.param("cpu_fast", "fast_fp32", id="cpu_fast-fp32"),
    pytest.param("cpu_fast", "mixed_ds", id="cpu_fast-mixed_ds"),
    pytest.param(
        "metal",
        "fast_fp32",
        id="metal-fp32",
        marks=pytest.mark.skipif(not METAL_AVAILABLE, reason="Apple Metal unavailable"),
    ),
    pytest.param(
        "metal",
        "mixed_ds",
        id="metal-mixed_ds",
        marks=pytest.mark.skipif(not METAL_AVAILABLE, reason="Apple Metal unavailable"),
    ),
]


def _nrmse(a, b) -> float:
    a = np.asarray(a, dtype=np.complex128 if np.iscomplexobj(a) else np.float64)
    b = np.asarray(b, dtype=np.complex128 if np.iscomplexobj(b) else np.float64)
    denom = float(np.linalg.norm(b))
    diff = float(np.linalg.norm(a - b))
    return diff / denom if denom > 0.0 else diff


def _gre_program(n_tr=16, n_ro=32, tr_s=6e-3, raster=20e-6, ideal_spoilers=False):
    rf = (45.0 * np.sinc(np.linspace(-2.0, 2.0, 20))).astype(np.complex128)
    g_ss = np.full(20, 1.5e5, dtype=np.float64)
    g_ro = np.full(n_ro, 2.0e5, dtype=np.float64)
    events = []
    spoiler_times = []
    phi_inc = np.deg2rad(117.0)
    for idx in range(n_tr):
        t0 = idx * tr_s
        ph = 0.5 * phi_inc * idx * (idx + 1)
        events.append(RFEvent(t0, rf, raster, phase_offset_rad=ph))
        events.append(GradientEvent("z", t0, g_ss, raster))
        t_ro = t0 + 2e-3
        events.append(GradientEvent("x", t_ro, g_ro, raster))
        events.append(ADCEvent(t_ro, n_ro, raster, phase_offset_rad=ph))
        if ideal_spoilers:
            spoiler_times.append(t0 + tr_s - 2e-4)
    metadata = (
        {"definitions": {"IdealSpoilerEndTimes": spoiler_times}}
        if ideal_spoilers
        else {}
    )
    return SequenceProgram(tuple(events), duration_s=n_tr * tr_s, metadata=metadata)


def _rich_phantom(shape=(8, 8, 4), continuous=True, multi_coil=True, spatial_tx=True):
    rng = np.random.default_rng(2026)
    if continuous:
        t1 = rng.uniform(0.5, 2.5, shape)
        t2 = rng.uniform(0.03, 0.15, shape)
    else:
        idx = np.arange(int(np.prod(shape))).reshape(shape) % 3
        t1 = np.array([0.8, 1.2, 2.0])[idx]
        t2 = np.array([0.04, 0.08, 0.14])[idx]
    pd = rng.uniform(0.4, 1.4, shape)
    df = rng.normal(0.0, 30.0, shape)
    tx = (
        rng.uniform(0.75, 1.25, shape) * np.exp(1j * rng.uniform(-0.3, 0.3, shape))
        if spatial_tx
        else None
    )
    rx = (
        rng.uniform(0.5, 1.5, (2,) + shape)
        * np.exp(1j * rng.uniform(-0.5, 0.5, (2,) + shape))
        if multi_coil
        else None
    )
    mask = np.ones(shape, dtype=bool)
    mask[0, 0, 0] = False  # verify inactive voxel handling
    return Phantom(
        shape=shape,
        fov=(0.20, 0.20, 0.02),
        t1_map=t1,
        t2_map=t2,
        pd_map=pd,
        b0_map=df,
        tx_sensitivity_map=tx,
        rx_sensitivity_maps=rx,
        mask=mask,
        name="rich_test_phantom",
    )


@pytest.mark.parametrize("kernel,precision", ALL_BACKENDS)
def test_full_feature_parity_vs_production(kernel, precision):
    """Verify continuous T1/T2, spatial B1+ Tx, multi-coil Rx, custom eq_mz,
    inactive voxels, voxel_volume weighting, and checkpoints (including t=0)."""
    phantom = _rich_phantom(
        shape=(8, 8, 4), continuous=True, multi_coil=True, spatial_tx=True
    )
    prog = _gre_program(n_tr=16, n_ro=32)
    eq_map = np.linspace(0.01, 1.0, phantom.nvoxels).reshape(phantom.shape)
    ckpts = (0.0, 0.024, 0.080)

    sim = BlochSimulator(use_parallel=True, num_threads=4)
    ref = sim.simulate_sequence(
        prog,
        phantom,
        checkpoints_s=ckpts,
        equilibrium_mz=eq_map,
        signal_weighting="voxel_volume",
        spoiler_mode="gradient",
        checkpoint_dtype=np.float32,
        sequence_kernel="production",
    )
    res = sim.simulate_sequence(
        prog,
        phantom,
        checkpoints_s=ckpts,
        equilibrium_mz=eq_map,
        signal_weighting="voxel_volume",
        spoiler_mode="gradient",
        checkpoint_dtype=np.float32,
        sequence_kernel=kernel,
        precision=precision,
    )

    assert res.signal.shape == ref.signal.shape
    assert res.final_magnetization.shape == ref.final_magnetization.shape
    assert res.checkpoint_magnetization.shape == ref.checkpoint_magnetization.shape
    assert res.checkpoint_magnetization.dtype == np.float32
    assert res.metadata["sequence_kernel"] == kernel
    assert res.metadata["precision_mode"] == precision
    # Inactive voxel remains exactly zero
    assert np.all(res.final_magnetization[0, 0, 0] == 0.0)

    tol = 1e-10 if (kernel == "cpu_fast" and precision == "mixed_ds") else 1e-4
    assert _nrmse(res.signal, ref.signal) < tol
    assert _nrmse(res.final_magnetization, ref.final_magnetization) < tol
    assert _nrmse(res.checkpoint_magnetization, ref.checkpoint_magnetization) < tol


@pytest.mark.parametrize("kernel,precision", ALL_BACKENDS)
def test_ideal_crushers_and_subvoxel_spin_sampling(kernel, precision):
    phantom = _rich_phantom(
        shape=(4, 4, 2), continuous=False, multi_coil=False, spatial_tx=False
    )
    sim = BlochSimulator(use_parallel=True, num_threads=4)

    # Ideal crushers
    prog_ideal = _gre_program(n_tr=8, n_ro=16, ideal_spoilers=True)
    ref_ideal = sim.simulate_sequence(prog_ideal, phantom, spoiler_mode="ideal")
    res_ideal = sim.simulate_sequence(
        prog_ideal,
        phantom,
        spoiler_mode="ideal",
        sequence_kernel=kernel,
        precision=precision,
    )
    assert _nrmse(res_ideal.signal, ref_ideal.signal) < 1e-4
    assert _nrmse(res_ideal.final_magnetization, ref_ideal.final_magnetization) < 1e-4

    # Subvoxel stratified sampling with gradient spoiling
    prog_grad = _gre_program(n_tr=8, n_ro=16, ideal_spoilers=False)
    sampling = SpinSampling((2, 2, 2), method="stratified")
    ref_sub = sim.simulate_sequence(
        prog_grad, phantom, spoiler_mode="gradient", spin_sampling=sampling
    )
    res_sub = sim.simulate_sequence(
        prog_grad,
        phantom,
        spoiler_mode="gradient",
        spin_sampling=sampling,
        sequence_kernel=kernel,
        precision=precision,
    )
    assert (
        res_sub.metadata["n_simulated_spins"] == ref_sub.metadata["n_simulated_spins"]
    )
    assert _nrmse(res_sub.signal, ref_sub.signal) < 1e-4
    assert _nrmse(res_sub.final_magnetization, ref_sub.final_magnetization) < 1e-4


@pytest.mark.parametrize("kernel,precision", ALL_BACKENDS)
def test_long_t1_13c_no_fp32_cancellation(kernel, precision):
    """Verify 1 - exp(-dt/T1) has no FP32 catastrophic cancellation for C13 T1 = 30 s, dt = 10 us."""
    shape = (2, 2, 2)
    phantom = Phantom(
        shape=shape,
        fov=(0.04, 0.04, 0.04),
        t1_map=np.full(shape, 30.0),
        t2_map=np.full(shape, 1.0),
        pd_map=np.ones(shape),
        m0_map=np.broadcast_to(np.array([0.0, 0.0, 0.0]), shape + (3,)).copy(),
    )
    # 5000 steps of 10 us = 50 ms total free recovery from Mz=0 toward eq=1.0
    # Exact analytical Mz = 1 - exp(-0.05 / 30.0) = 1.6652785e-3
    dt = 10e-6
    prog = SequenceProgram((ADCEvent(0.0, 5000, dt),), duration_s=5000 * dt)
    sim = BlochSimulator(use_parallel=False, num_threads=1)
    res = sim.simulate_sequence(
        prog,
        phantom,
        simulation_timestep_s=dt,
        sequence_kernel=kernel,
        precision=precision,
    )
    exact_mz = 1.0 - np.exp(-0.05 / 30.0)
    got_mz = float(np.mean(res.final_magnetization[..., 2]))
    assert abs(got_mz - exact_mz) / exact_mz < 1e-4


@pytest.mark.parametrize("kernel,precision", ALL_BACKENDS)
def test_adc_at_time_zero_and_callbacks(kernel, precision):
    phantom = _rich_phantom(
        shape=(4, 4, 2), continuous=False, multi_coil=False, spatial_tx=False
    )
    prog = SequenceProgram((ADCEvent(0.0, 8, 20e-6),), duration_s=8 * 20e-6)
    sim = BlochSimulator(use_parallel=False, num_threads=1)
    ref = sim.simulate_sequence(prog, phantom, sequence_kernel="strict_reference")

    progress_calls = []
    preview_calls = []
    res = sim.simulate_sequence(
        prog,
        phantom,
        sequence_kernel=kernel,
        precision=precision,
        progress_callback=lambda d, t: progress_calls.append((d, t)),
        preview_callback=lambda f, s: preview_calls.append((f, s.shape)),
    )
    assert _nrmse(res.signal, ref.signal) < 1e-4
    assert progress_calls[0][0] == 0
    assert progress_calls[-1][0] == progress_calls[-1][1]
    assert len(preview_calls) >= 1

    with pytest.raises(RuntimeError, match="cancelled"):
        sim.simulate_sequence(
            prog,
            phantom,
            sequence_kernel=kernel,
            precision=precision,
            cancel_callback=lambda: True,
        )


def test_cpu_fast_thread_count_determinism():
    phantom = _rich_phantom(
        shape=(16, 16, 2), continuous=True, multi_coil=True, spatial_tx=True
    )
    prog = _gre_program(n_tr=8, n_ro=16)
    r1 = BlochSimulator(use_parallel=False, num_threads=1).simulate_sequence(
        prog,
        phantom,
        spoiler_mode="gradient",
        sequence_kernel="cpu_fast",
        precision="fast_fp32",
    )
    r4 = BlochSimulator(use_parallel=True, num_threads=4).simulate_sequence(
        prog,
        phantom,
        spoiler_mode="gradient",
        sequence_kernel="cpu_fast",
        precision="fast_fp32",
    )
    np.testing.assert_array_equal(r1.signal, r4.signal)
    np.testing.assert_array_equal(r1.final_magnetization, r4.final_magnetization)


@pytest.mark.skipif(not METAL_AVAILABLE, reason="Apple Metal unavailable")
def test_metal_determinism_and_skinner_bssfp_precision():
    """Verify bitwise repeatability on Metal AND precision on the 1-volume Skinner
    spectral-selective bSSFP sequence that failed the Aug-2026 study."""
    seq_path = (
        Path(__file__).resolve().parents[1]
        / "sequences"
        / "sequences"
        / "bssfp_3d_spectral_selective_skinner.seq"
    )
    if not seq_path.exists():
        pytest.skip("bssfp_3d_spectral_selective_skinner.seq not present")

    full_prog = load_pulseq(seq_path)
    cut_t = (
        full_prog.adc_events[191].end_s + 1e-6
    )  # 1 full 3D volume (192 TRs, 6144 ADCs)
    sub_events = tuple(ev for ev in full_prog.events if ev.end_s <= cut_t)
    sub_prog = SequenceProgram(sub_events, duration_s=cut_t)

    phantom = _rich_phantom(
        shape=(4, 4, 4), continuous=False, multi_coil=False, spatial_tx=False
    )
    sim = BlochSimulator(use_parallel=True, num_threads=8)
    ref = sim.simulate_sequence(
        sub_prog,
        phantom,
        spoiler_mode="gradient",
        simulation_timestep_s=10e-6,
        sequence_kernel="production",
    )
    m1 = sim.simulate_sequence(
        sub_prog,
        phantom,
        spoiler_mode="gradient",
        simulation_timestep_s=10e-6,
        sequence_kernel="metal",
        precision="mixed_ds",
    )
    m2 = sim.simulate_sequence(
        sub_prog,
        phantom,
        spoiler_mode="gradient",
        simulation_timestep_s=10e-6,
        sequence_kernel="metal",
        precision="mixed_ds",
    )
    # Bitwise deterministic across repeated GPU runs
    np.testing.assert_array_equal(m1.signal, m2.signal)
    np.testing.assert_array_equal(m1.final_magnetization, m2.final_magnetization)
    # Passes precision gate cleanly (< 1e-3, empirically ~3e-4)
    assert _nrmse(m1.signal, ref.signal) < 1e-3
    assert _nrmse(m1.final_magnetization, ref.final_magnetization) < 1e-3
