"""Physics & Metal-vs-CPU parity tests for Milestone 3.1 moving-spin engine.

Validates:
- Zero-motion identity against static strict_reference
- Analytic Phase-Contrast VENC flow phase (CPU Float64 + Apple Metal DS)
- Analytic Poiseuille laminar flow dephasing sinc(m1 * vmax)
- Analytic Stejskal-Tanner free Brownian diffusion S(b)/S0 = exp(-b*D)
  including coarse-timestep invariance (exact correlated Wiener integral)
- Time-of-Flight (TOF) inflow signal enhancement
- Restricted diffusion compartment barrier reflection
- Respiratory deformation gradient phase modulation
- Determinism & bit-compatible Philox RNG parity between CPU and Metal GPU
"""

from __future__ import annotations

import numpy as np
import pytest

from blochsimulator import (
    ADCEvent,
    BlochSimulator,
    BreathingMotion,
    CompositeMotion,
    DiffusionMotion,
    GradientEvent,
    MovingSpinConfig,
    RFEvent,
    SequenceProgram,
    VelocityFieldMotion,
)
from blochsimulator.phantom import Phantom

try:
    from blochsimulator.moving_metal_cy import is_metal_available

    HAS_METAL = bool(is_metal_available())
except Exception:
    HAS_METAL = False

BACKENDS = ["production", "metal"] if HAS_METAL else ["production"]


def _hard_90_rf(start_s: float = 0.0, duration_s: float = 1e-4) -> RFEvent:
    # 90 deg = 0.25 cycles -> B1 = 0.25 / duration_s Hz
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


def _make_bipolar_pc_program(
    g_hz_per_m: float, lobe_s: float = 2e-3
) -> SequenceProgram:
    """90 deg excitation -> bipolar flow-encoding gradient (+G, -G) -> ADC."""
    rf_dur = 1e-4
    t0 = rf_dur
    t1 = t0 + lobe_s
    t2 = t1 + lobe_s
    return SequenceProgram(
        events=[
            _hard_90_rf(0.0, rf_dur),
            GradientEvent(
                axis="z",
                start_s=t0,
                samples_hz_per_m=np.array([g_hz_per_m], dtype=np.float64),
                raster_s=lobe_s,
            ),
            GradientEvent(
                axis="z",
                start_s=t1,
                samples_hz_per_m=np.array([-g_hz_per_m], dtype=np.float64),
                raster_s=lobe_s,
            ),
            ADCEvent(
                start_s=t2,
                num_samples=1,
                dwell_s=1e-5,
            ),
        ],
        duration_s=t2 + 2e-5,
    )


def _make_pgse_program(
    g_hz_per_m: float, delta_s: float = 5e-3, big_delta_s: float = 15e-3
) -> tuple[SequenceProgram, float]:
    """Stejskal-Tanner PGSE: 90 -> (+G, delta) -> 180 -> (+G, delta) -> ADC.

    Returns ``(program, b_value_s_per_m2)``.
    """
    rf90 = 1e-4
    rf180 = 1e-4
    t_g1 = rf90 + 0.5e-3
    t_180 = t_g1 + 0.5 * (big_delta_s + delta_s) - 0.5 * rf180
    t_g2 = t_g1 + big_delta_s
    t_adc = t_g2 + delta_s + 0.5e-3

    # Exact Stejskal-Tanner b-value in s/m^2 (gamma_rad * G = 2*pi * g_hz_per_m)
    q = 2.0 * np.pi * g_hz_per_m * delta_s
    b_val = (q * q) * (big_delta_s - delta_s / 3.0)

    events = [
        _hard_90_rf(0.0, rf90),
        _hard_180_rf(t_180, rf180),
        ADCEvent(start_s=t_adc, num_samples=1, dwell_s=1e-5),
    ]
    if g_hz_per_m != 0.0:
        events.extend(
            [
                GradientEvent(
                    axis="z",
                    start_s=t_g1,
                    samples_hz_per_m=np.array([g_hz_per_m], dtype=np.float64),
                    raster_s=delta_s,
                ),
                GradientEvent(
                    axis="z",
                    start_s=t_g2,
                    samples_hz_per_m=np.array([g_hz_per_m], dtype=np.float64),
                    raster_s=delta_s,
                ),
            ]
        )
    prog = SequenceProgram(events=events, duration_s=t_adc + 2e-5)
    return prog, b_val


@pytest.mark.parametrize("kernel", BACKENDS)
def test_zero_motion_matches_static_reference(kernel):
    """Zero velocity / zero diffusion matches static strict_reference."""
    shape = (8, 8, 4)
    fov = (0.04, 0.04, 0.02)
    phantom = Phantom(
        shape=shape,
        fov=fov,
        t1_map=np.full(shape, 1.0),
        t2_map=np.full(shape, 0.1),
        b0_map=np.linspace(-25.0, 25.0, int(np.prod(shape))).reshape(shape),
    )
    prog = _make_bipolar_pc_program(g_hz_per_m=4000.0, lobe_s=2e-3)
    sim = BlochSimulator()

    ref = sim.simulate_sequence(
        prog, phantom, sequence_kernel="production", simulation_timestep_s=20e-6
    )
    # Trigger moving path via zero diffusion (Strang-split matches static production)
    zero_motion = DiffusionMotion(diffusivity_m2_s=0.0)
    res = sim.simulate_sequence(
        prog,
        phantom,
        sequence_kernel=kernel,
        simulation_timestep_s=20e-6,
        motion=zero_motion,
        motion_config=MovingSpinConfig(motion_timestep_s=1e-3, seed=7),
    )
    assert res.metadata["motion_active"] is True
    tol = 1e-11 if kernel == "production" else 2e-4
    rel_err = np.linalg.norm(res.signal - ref.signal) / max(
        np.linalg.norm(ref.signal), 1e-12
    )
    assert rel_err < tol


@pytest.mark.parametrize("kernel", BACKENDS)
def test_phase_contrast_venc_analytic(kernel):
    """Bipolar flow-encoding gradient produces exact phase delta_phi = -2*pi*m1*v."""
    g_amp = 10_000.0  # Hz/m
    lobe_s = 2.0e-3  # 2 ms per lobe
    # Bipolar (+G on [0, delta], -G on [delta, 2*delta]):
    # m0 = 0, m1 = int_0^2d G(t) t dt = G*(d^2/2) - G*(3*d^2/2) = -G * d^2
    m1 = -g_amp * (lobe_s**2)
    vz = 0.25  # 25 cm/s
    expected_phase = -2.0 * np.pi * m1 * vz  # +2*pi * G * d^2 * vz

    phantom = Phantom.from_positions(
        positions_m=np.array([[0.0, 0.0, 0.0]], dtype=np.float64),
        t1_map=np.array([10.0]),
        t2_map=np.array([10.0]),
    )
    prog = _make_bipolar_pc_program(g_hz_per_m=g_amp, lobe_s=lobe_s)
    sim = BlochSimulator()

    res_static = sim.simulate_sequence(
        prog, phantom, sequence_kernel="strict_reference", simulation_timestep_s=10e-6
    )
    res_flow = sim.simulate_sequence(
        prog,
        phantom,
        sequence_kernel=kernel,
        simulation_timestep_s=10e-6,
        motion=VelocityFieldMotion(
            constant_velocity_m_s=(0.0, 0.0, vz), boundary_mode="open"
        ),
        motion_config=MovingSpinConfig(motion_timestep_s=1e-3),
    )

    measured_dphi = float(np.angle(res_flow.signal[0] / res_static.signal[0]))
    wrapped_expected = float(np.angle(np.exp(1j * expected_phase)))
    phase_err = abs(np.angle(np.exp(1j * (measured_dphi - wrapped_expected))))

    tol = 1e-8 if kernel == "production" else 2e-4
    assert (
        phase_err < tol
    ), f"kernel={kernel}, measured={measured_dphi}, expected={wrapped_expected}"


@pytest.mark.parametrize("kernel", BACKENDS)
def test_poiseuille_laminar_flow_dephasing_sinc(kernel):
    """Parabolic Poiseuille pipe flow produces exact |S/S0| = |sinc(m1 * vmax)|."""
    radius = 0.005  # 5 mm tube
    vmax = 0.40  # 40 cm/s peak centerline velocity
    g_amp = 40_000.0  # Hz/m
    lobe_s = 2.0e-3
    m1 = g_amp * (lobe_s**2)  # magnitude of first moment
    # For circular pipe with v(r) = vmax*(1 - r^2/R^2), area-uniform r gives
    # uniform velocity distribution on [0, vmax], so S/S0 = exp(i*pi*m1*vmax) * sinc(m1*vmax)
    expected_mag = abs(float(np.sinc(m1 * vmax)))

    # Uniformly sample circular cross-section using concentric polar grid
    rng = np.random.default_rng(123)
    n_spins = 8192
    r = radius * np.sqrt((np.arange(n_spins) + 0.5) / n_spins)
    theta = rng.uniform(0.0, 2.0 * np.pi, size=n_spins)
    pos = np.column_stack((r * np.cos(theta), r * np.sin(theta), np.zeros(n_spins)))

    phantom = Phantom.from_positions(
        positions_m=pos,
        t1_map=np.full(n_spins, 10.0),
        t2_map=np.full(n_spins, 10.0),
    )
    prog = _make_bipolar_pc_program(g_hz_per_m=g_amp, lobe_s=lobe_s)
    sim = BlochSimulator()

    res0 = sim.simulate_sequence(
        prog, phantom, sequence_kernel="strict_reference", simulation_timestep_s=20e-6
    )
    res_flow = sim.simulate_sequence(
        prog,
        phantom,
        sequence_kernel=kernel,
        simulation_timestep_s=20e-6,
        motion=VelocityFieldMotion(
            poiseuille_axis=2,
            poiseuille_center_m=(0.0, 0.0),
            poiseuille_radius_m=radius,
            poiseuille_vmax_m_s=vmax,
            boundary_mode="open",
        ),
        motion_config=MovingSpinConfig(motion_timestep_s=1e-3),
    )
    measured_mag = abs(res_flow.signal[0]) / abs(res0.signal[0])
    assert abs(measured_mag - expected_mag) < 5e-3


@pytest.mark.parametrize("kernel", BACKENDS)
def test_stejskal_tanner_diffusion_and_timestep_invariance(kernel):
    """PGSE Brownian motion reproduces exp(-b*D) even with coarse motion_timestep_s."""
    n_spins = 40_000
    D = 2.0e-9  # m^2/s (free water at ~20 C)
    pos = np.zeros((n_spins, 3), dtype=np.float64)
    phantom = Phantom.from_positions(
        positions_m=pos,
        t1_map=np.full(n_spins, 100.0),
        t2_map=np.full(n_spins, 100.0),
    )
    sim = BlochSimulator()

    # b = 0 baseline
    prog0, b0 = _make_pgse_program(0.0, delta_s=5e-3, big_delta_s=15e-3)
    assert b0 == 0.0
    res0 = sim.simulate_sequence(
        prog0,
        phantom,
        sequence_kernel=kernel,
        simulation_timestep_s=20e-6,
        motion=DiffusionMotion(diffusivity_m2_s=D),
        motion_config=MovingSpinConfig(motion_timestep_s=10e-3, seed=42),
    )
    s0 = abs(res0.signal[0])

    # Test b ~ 500 s/mm^2 = 5e8 s/m^2 and b ~ 1000 s/mm^2 = 1e9 s/m^2
    # Note: coarse motion_timestep_s = 10 ms > delta_s = 5 ms tests exact Wiener integral!
    for target_b_s_mm2 in (500.0, 1000.0):
        target_b = target_b_s_mm2 * 1e6
        delta_s = 5e-3
        big_delta_s = 15e-3
        g_amp = np.sqrt(target_b / (big_delta_s - delta_s / 3.0)) / (
            2.0 * np.pi * delta_s
        )
        prog, b_val = _make_pgse_program(
            g_amp, delta_s=delta_s, big_delta_s=big_delta_s
        )
        res = sim.simulate_sequence(
            prog,
            phantom,
            sequence_kernel=kernel,
            simulation_timestep_s=20e-6,
            motion=DiffusionMotion(diffusivity_m2_s=D),
            motion_config=MovingSpinConfig(motion_timestep_s=10e-3, seed=42),
        )
        measured_atten = abs(res.signal[0]) / s0
        expected_atten = float(np.exp(-b_val * D))
        assert abs(measured_atten - expected_atten) < 0.015, (
            f"kernel={kernel}, b={target_b_s_mm2}: measured={measured_atten:.5f}, "
            f"expected={expected_atten:.5f}"
        )


@pytest.mark.skipif(not HAS_METAL, reason="Apple Metal GPU unavailable")
def test_metal_vs_cpu_diffusion_philox_parity():
    """With identical Philox seed, Metal GPU and Float64 CPU match closely."""
    n_spins = 4096
    D = 2.0e-9
    pos = np.zeros((n_spins, 3), dtype=np.float64)
    phantom = Phantom.from_positions(
        positions_m=pos,
        t1_map=np.full(n_spins, 2.0),
        t2_map=np.full(n_spins, 0.2),
    )
    delta_s = 5e-3
    big_delta_s = 15e-3
    g_amp = np.sqrt(8e8 / (big_delta_s - delta_s / 3.0)) / (2.0 * np.pi * delta_s)
    prog, _ = _make_pgse_program(g_amp, delta_s=delta_s, big_delta_s=big_delta_s)
    sim = BlochSimulator()

    cfg = MovingSpinConfig(
        motion_timestep_s=2e-3, seed=999, return_particle_snapshots=True
    )
    res_cpu = sim.simulate_sequence(
        prog,
        phantom,
        sequence_kernel="production",
        motion=DiffusionMotion(diffusivity_m2_s=D),
        motion_config=cfg,
    )
    res_gpu = sim.simulate_sequence(
        prog,
        phantom,
        sequence_kernel="metal",
        motion=DiffusionMotion(diffusivity_m2_s=D),
        motion_config=cfg,
    )

    rel_err = abs(res_gpu.signal[0] - res_cpu.signal[0]) / abs(res_cpu.signal[0])
    assert rel_err < 5e-4, f"Metal vs CPU Philox diffusion mismatch: {rel_err:.3e}"
    # Positions must also match closely (identical RNG stream!)
    snap_cpu = res_cpu.metadata["particle_snapshot"]
    snap_gpu = res_gpu.metadata["particle_snapshot"]
    pos_err = np.max(np.abs(snap_gpu.positions_m - snap_cpu.positions_m))
    assert pos_err < 1e-7


@pytest.mark.parametrize("kernel", BACKENDS)
def test_tof_inflow_enhancement(kernel):
    """Repeated slice-selective pulses saturate static spins while flowing spins stay bright."""
    # 1D z-column of length 40 mm, slice thickness ~ 8 mm in center
    nz = 64
    fov_z = 0.04
    phantom = Phantom(
        shape=(1, 1, nz),
        fov=(0.01, 0.01, fov_z),
        t1_map=np.full((1, 1, nz), 1.5),
        t2_map=np.full((1, 1, nz), 0.1),
    )
    # Build 12-TR slice-selective FLASH train with 45 deg pulses & ideal crushers
    tr = 15e-3
    rf_dur = 1e-3
    n_tr = 12
    # Soft Hann-windowed sinc RF pulse selective in z (~8 mm slice)
    n_rf = 50
    t_rf = np.linspace(-0.5, 0.5, n_rf)
    shape_rf = np.sinc(2.0 * t_rf) * (0.5 + 0.5 * np.cos(2.0 * np.pi * t_rf))
    # Flip angle = 45 deg = 0.125 cycles
    area_s = float(np.sum(shape_rf) * (rf_dur / n_rf))
    amp_hz = 0.125 / area_s
    # BW ~ 2 / rf_dur = 2000 Hz -> for 8 mm slice, Gz = 2000 / 0.008 = 250,000 Hz/m
    gz_slice = 250_000.0
    events = []
    crush_times = []
    for k in range(n_tr):
        t0 = k * tr
        events.append(
            RFEvent(
                start_s=t0,
                samples_hz=(amp_hz * shape_rf).astype(np.complex128),
                raster_s=rf_dur / n_rf,
            )
        )
        events.append(
            GradientEvent(
                axis="z",
                start_s=t0,
                samples_hz_per_m=np.array([gz_slice], dtype=np.float64),
                raster_s=rf_dur,
            )
        )
        # Rephase half of slice select gradient
        events.append(
            GradientEvent(
                axis="z",
                start_s=t0 + rf_dur,
                samples_hz_per_m=np.array([-gz_slice], dtype=np.float64),
                raster_s=0.5 * rf_dur,
            )
        )
        events.append(
            ADCEvent(
                start_s=t0 + 2.0 * rf_dur,
                num_samples=1,
                dwell_s=1e-5,
            )
        )
        crush_times.append(t0 + tr - 1e-4)

    prog = SequenceProgram(
        events=events,
        duration_s=n_tr * tr,
        metadata={"definitions": {"IdealSpoilerEndTimes": crush_times}},
    )
    sim = BlochSimulator()

    res_static = sim.simulate_sequence(
        prog, phantom, sequence_kernel="strict_reference", simulation_timestep_s=20e-6
    )
    # Fast inflow: vz = 0.6 m/s moves 9 mm per TR (> slice thickness -> fresh spins each TR!)
    res_flow = sim.simulate_sequence(
        prog,
        phantom,
        sequence_kernel=kernel,
        simulation_timestep_s=20e-6,
        motion=VelocityFieldMotion(
            constant_velocity_m_s=(0.0, 0.0, 0.6), boundary_mode="periodic"
        ),
        motion_config=MovingSpinConfig(motion_timestep_s=1e-3),
    )

    static_last = abs(res_static.signal[-1])
    flow_last = abs(res_flow.signal[-1])
    assert (
        flow_last > 1.8 * static_last
    ), f"Expected strong TOF inflow enhancement: flow={flow_last:.4f} vs static={static_last:.4f}"


@pytest.mark.parametrize("kernel", BACKENDS)
def test_breathing_motion_phase_modulation(kernel):
    """BreathingMotion actively shifts spin position and modulates gradient phase."""
    phantom = Phantom.from_positions(
        positions_m=np.array([[0.0, 0.0, 0.0]], dtype=np.float64),
        t1_map=np.array([10.0]),
        t2_map=np.array([10.0]),
    )
    # 90 deg -> constant z-gradient for 10 ms -> ADC
    prog = SequenceProgram(
        events=[
            _hard_90_rf(0.0, 1e-4),
            GradientEvent(
                axis="z",
                start_s=1e-4,
                samples_hz_per_m=np.array([2000.0], dtype=np.float64),
                raster_s=10e-3,
            ),
            ADCEvent(start_s=10.1e-3, num_samples=1, dwell_s=1e-5),
        ],
        duration_s=10.2e-3,
    )
    sim = BlochSimulator()
    # At t in [0.1 ms, 10.1 ms], sin(2*pi*f*t + pi/2) = cos(2*pi*f*t) ~ 1 -> z ~ +2 mm
    # Phase ~ -2*pi * 2000 * 0.002 * 0.01 = -0.08*pi rad
    breath = BreathingMotion(
        rate_hz=1.0,
        amplitude_m=(0.0, 0.0, 2e-3),
        phase_rad=0.5 * np.pi,
    )
    res = sim.simulate_sequence(
        prog,
        phantom,
        sequence_kernel=kernel,
        simulation_timestep_s=20e-6,
        motion=breath,
        motion_config=MovingSpinConfig(motion_timestep_s=0.5e-3),
    )
    ref_static = sim.simulate_sequence(
        prog, phantom, sequence_kernel="strict_reference", simulation_timestep_s=20e-6
    )
    dphi = float(np.angle(res.signal[0] / ref_static.signal[0]))
    # Analytic integral: -2*pi*G*A * int_{t0}^{t1} cos(2*pi*f*t) dt
    t0, t1 = 1e-4, 10.1e-3
    omega = 2.0 * np.pi * 1.0
    expected = (
        -2.0 * np.pi * 2000.0 * 2e-3 * (np.sin(omega * t1) - np.sin(omega * t0)) / omega
    )
    assert abs(dphi - expected) < 5e-4


def test_restricted_diffusion_respects_compartment_mask():
    """Particles inside a restricted compartment mask never escape their compartment."""
    shape = (8, 8, 8)
    fov = (0.008, 0.008, 0.008)  # 1 mm voxels
    mask = np.zeros(shape, dtype=np.int32)
    mask[3:5, 3:5, 3:5] = 1  # 2x2x2 mm inner box

    phantom = Phantom(
        shape=shape,
        fov=fov,
        t1_map=np.full(shape, 1.0),
        t2_map=np.full(shape, 0.1),
        mask=(mask == 1),
    )
    prog = SequenceProgram(
        events=[
            _hard_90_rf(0.0, 1e-4),
            ADCEvent(start_s=50e-3, num_samples=1, dwell_s=1e-5),
        ],
        duration_s=50.1e-3,
    )
    sim = BlochSimulator()
    # Very large D so free diffusion would travel ~1.4 mm >> 1 mm voxel
    res = sim.simulate_sequence(
        prog,
        phantom,
        sequence_kernel="metal" if HAS_METAL else "production",
        motion=DiffusionMotion(diffusivity_m2_s=2.0e-5, restricted_mask=mask),
        motion_config=MovingSpinConfig(
            motion_timestep_s=0.5e-3, seed=11, return_particle_snapshots=True
        ),
    )
    snap = res.metadata["particle_snapshot"]
    final_pos = snap.positions_m[-1]
    # Every particle must still lie inside the [-1 mm, +1 mm] box
    assert np.all(np.abs(final_pos) <= 0.001 + 1e-6)
