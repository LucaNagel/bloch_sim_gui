"""Tests for analytical RF-discretization aliasing detection and auto-refinement."""

from __future__ import annotations

import warnings

import numpy as np
import pytest

from blochsimulator import (
    ADCEvent,
    BlochSimulator,
    BreathingMotion,
    CompositeMotion,
    GradientEvent,
    MousePerfusionConfig,
    RFEvent,
    SequenceProgram,
)
from blochsimulator.phantom import Phantom
from blochsimulator.dynamic_phantom import simulate_dynamic_sequence
from blochsimulator.sequence import (
    RFAliasingWarning,
    analyze_rf_aliasing,
    resolve_rf_timestep,
)


def _make_slice_selective_program(
    *,
    slice_thickness_m: float = 3e-3,
    slice_offset_m: float = 0.0,
    rf_duration_s: float = 1.0e-3,
    tbw: float = 4.0,
    raster_s: float = 1e-6,
    flip_deg: float = 20.0,
    use_frequency_offset: bool = True,
) -> tuple[SequenceProgram, float]:
    """Build a 1-pulse slice-selective excitation + rephaser + ADC program."""
    n = int(round(rf_duration_s / raster_s))
    bw_hz = tbw / rf_duration_s
    gz = bw_hz / slice_thickness_m  # Hz/m
    f_off = gz * slice_offset_m

    t = (np.arange(n, dtype=np.float64) + 0.5) * raster_s - 0.5 * rf_duration_s
    env = np.sinc(bw_hz * t) * np.hamming(n)
    env *= (flip_deg / 360.0) / float(np.sum(env) * raster_s)
    if use_frequency_offset:
        rf_ev = RFEvent(
            start_s=0.0,
            samples_hz=env.astype(np.complex128),
            raster_s=raster_s,
            frequency_offset_hz=f_off,
        )
    else:
        rf_mod = env * np.exp(1j * 2.0 * np.pi * f_off * t)
        rf_ev = RFEvent(
            start_s=0.0,
            samples_hz=rf_mod.astype(np.complex128),
            raster_s=raster_s,
            frequency_offset_hz=0.0,
        )
    g_ss = GradientEvent(
        axis="z",
        start_s=0.0,
        samples_hz_per_m=np.full(n, gz, dtype=np.float64),
        raster_s=raster_s,
    )
    # Half-area slice rephaser immediately after RF
    reph_dur = 1.0e-3
    g_reph = GradientEvent(
        axis="z",
        start_s=rf_duration_s,
        samples_hz_per_m=np.array([-0.5 * gz * rf_duration_s / reph_dur]),
        raster_s=reph_dur,
    )
    adc = ADCEvent(
        start_s=rf_duration_s + reph_dur + 0.1e-3, num_samples=1, dwell_s=10e-6
    )
    program = SequenceProgram(
        (rf_ev, g_ss, g_reph, adc),
        duration_s=rf_duration_s + reph_dur + 0.5e-3,
    )
    return program, gz


def _make_1d_z_phantom(nz: int = 105, fov_z_m: float = 0.105) -> Phantom:
    shape = (1, 1, nz)
    fov = (0.002, 0.002, fov_z_m)
    return Phantom(
        shape=shape,
        fov=fov,
        pd_map=np.ones(shape, dtype=np.float64),
        t1_map=np.full(shape, 1.5, dtype=np.float64),
        t2_map=np.full(shape, 0.08, dtype=np.float64),
        b0_map=np.zeros(shape, dtype=np.float64),
    )


def test_mouse_like_2d_flash_ghost_slice_detected_and_eliminated():
    """Reproduce the 105 mm mouse / 3 mm slice / 20 us aliasing bug and verify fix."""
    # G_z = (4 / 1 ms) / 3 mm = 1,333,333 Hz/m (matches live GUI 1,329,220 Hz/m)
    program, gz = _make_slice_selective_program(
        slice_thickness_m=3e-3,
        slice_offset_m=0.0,
        rf_duration_s=1.0e-3,
        tbw=4.0,
        raster_s=1e-6,
        flip_deg=20.0,
    )
    phantom = _make_1d_z_phantom(nz=105, fov_z_m=0.105)

    # 1. Analytical check at 20 us detects ghost slice at +/-37.5 mm inside +/-52.5 mm
    report = analyze_rf_aliasing(program, phantom, 20e-6)
    assert report.has_aliasing is True
    assert report.aliasing_inside_phantom is True
    assert report.min_alias_distance_m == pytest.approx(50e3 / gz, rel=1e-3)
    assert report.recommended_timestep_s is not None
    assert report.recommended_timestep_s <= 11.2e-6
    assert report.recommended_timestep_s == pytest.approx(10e-6, rel=1e-6)

    sim = BlochSimulator(use_parallel=False)

    # 2. Unprotected run at 20 us excites inverted-phase ghost slices at +/-37.5 mm
    res_aliased = sim.simulate_sequence(
        program, phantom, simulation_timestep_s=20e-6, rf_aliasing="ignore"
    )
    z_m = phantom.positions[:, 2]
    mxy_aliased = (
        res_aliased.final_magnetization[0, 0, :, 0]
        + 1j * res_aliased.final_magnetization[0, 0, :, 1]
    )
    true_slice = np.abs(z_m) <= 2e-3
    ghost_zone = (np.abs(z_m) >= 34e-3) & (np.abs(z_m) <= 41e-3)
    peak_true = float(np.max(np.abs(mxy_aliased[true_slice])))
    peak_ghost = float(np.max(np.abs(mxy_aliased[ghost_zone])))
    assert peak_ghost > 0.5 * peak_true  # Severe ghost slice present!
    # Two 180°-inverted ghost slices (+37.5 mm & -37.5 mm) over-cancel and flip
    # the sign of the integrated slice signal!
    true_sum_im = float(np.sum(np.imag(mxy_aliased[true_slice])))
    ghost_sum_im = float(np.sum(np.imag(mxy_aliased[ghost_zone])))
    assert true_sum_im > 0.0
    assert ghost_sum_im < -true_sum_im
    assert float(np.imag(res_aliased.signal[0])) < 0.0

    # 3. Protected run (default rf_aliasing="auto") warns, refines to 10 us, kills ghosts
    with pytest.warns(RFAliasingWarning):
        res_clean = sim.simulate_sequence(program, phantom, simulation_timestep_s=20e-6)
    assert res_clean.metadata["requested_simulation_timestep_s"] == pytest.approx(20e-6)
    assert res_clean.metadata["simulation_timestep_s"] == pytest.approx(10e-6)
    assert res_clean.metadata["rf_aliasing_check"]["was_refined"] is True

    mxy_clean = (
        res_clean.final_magnetization[0, 0, :, 0]
        + 1j * res_clean.final_magnetization[0, 0, :, 1]
    )
    peak_true_clean = float(np.max(np.abs(mxy_clean[true_slice])))
    peak_ghost_clean = float(np.max(np.abs(mxy_clean[ghost_zone])))
    assert peak_ghost_clean < 5e-3 * peak_true_clean
    assert float(np.imag(res_clean.signal[0])) > 0.8 * true_sum_im
    assert abs(res_aliased.signal[0] - res_clean.signal[0]) > 1.5 * abs(
        res_clean.signal[0]
    )


def test_off_center_slice_requires_finer_timestep_for_both_carrier_encodings():
    """An off-center slice at +20 mm has 72.5 mm max distance to the -52.5 mm edge."""
    phantom = _make_1d_z_phantom(nz=105, fov_z_m=0.105)
    prog_centered, _ = _make_slice_selective_program(slice_offset_m=0.0)
    prog_off_freq, _ = _make_slice_selective_program(
        slice_offset_m=0.020, use_frequency_offset=True
    )
    prog_off_baked, _ = _make_slice_selective_program(
        slice_offset_m=0.020, use_frequency_offset=False
    )

    rep_c = analyze_rf_aliasing(prog_centered, phantom, 20e-6)
    rep_f = analyze_rf_aliasing(prog_off_freq, phantom, 20e-6)
    rep_b = analyze_rf_aliasing(prog_off_baked, phantom, 20e-6)

    assert rep_f.has_aliasing and rep_b.has_aliasing
    assert rep_f.critical_sampling_freq_hz > rep_c.critical_sampling_freq_hz
    assert rep_b.critical_sampling_freq_hz == pytest.approx(
        rep_f.critical_sampling_freq_hz, rel=0.05
    )
    assert rep_f.recommended_timestep_s < rep_c.recommended_timestep_s
    assert rep_b.recommended_timestep_s < rep_c.recommended_timestep_s


def test_hard_pulse_without_gradient_has_no_false_positive():
    """Non-selective hard pulse with G=0 must never trigger aliasing warnings."""
    phantom = _make_1d_z_phantom(nz=64, fov_z_m=0.10)
    rf = RFEvent(
        start_s=0.0,
        samples_hz=np.full(10, 500.0 + 0j, dtype=np.complex128),
        raster_s=20e-6,
    )
    program = SequenceProgram((rf,), duration_s=1e-3)
    report = analyze_rf_aliasing(program, phantom, 20e-6)
    assert report.has_aliasing is False
    assert report.recommended_timestep_s == pytest.approx(20e-6)


def test_breathing_motion_expands_effective_phantom_bounds():
    """Active breathing extends the spatial extent checked for RF aliasing."""
    # Choose phantom just inside safe margin at 10 us, pushed over by 15 mm breathing
    program, _ = _make_slice_selective_program(
        slice_thickness_m=3e-3, slice_offset_m=0.0, rf_duration_s=1.0e-3
    )
    # At 10 us, fs = 100 kHz; 100 / 1.25 = 80 kHz; Gz = 1.333 MHz/m -> r_max ~ 58 mm
    phantom = _make_1d_z_phantom(nz=55, fov_z_m=0.110)  # z in [-55, +55] mm
    rep_static = analyze_rf_aliasing(program, phantom, 10e-6)
    assert rep_static.has_aliasing is False

    motion = CompositeMotion(
        breathing=BreathingMotion(rate_hz=1.0, amplitude_m=(0.0, 0.0, 0.015))
    )
    rep_breath = analyze_rf_aliasing(program, phantom, 10e-6, motion=motion)
    assert rep_breath.has_aliasing is True
    assert rep_breath.recommended_timestep_s < 10e-6


def test_warn_and_ignore_policies_preserve_timestep():
    program, _ = _make_slice_selective_program(slice_thickness_m=3e-3)
    phantom = _make_1d_z_phantom(nz=105, fov_z_m=0.105)

    with pytest.warns(RFAliasingWarning):
        dt_warn, rep_warn = resolve_rf_timestep(program, phantom, 20e-6, policy="warn")
    assert dt_warn == pytest.approx(20e-6)
    assert rep_warn.has_aliasing is True
    assert rep_warn.was_refined is False

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        dt_ign, rep_ign = resolve_rf_timestep(program, phantom, 20e-6, policy="ignore")
    assert len(caught) == 0
    assert dt_ign == pytest.approx(20e-6)
    assert rep_ign.has_aliasing is False


def test_dynamic_mouse_path_auto_refines_rf_timestep():
    """Dynamic Eulerian and Lagrangian paths both apply RF aliasing protection."""
    phantom = MousePerfusionConfig(
        shape=(8, 8, 20),
        fov_m=(0.032, 0.032, 0.105),
        nucleus="H1",
        injection_compound="contrast_agent",
    ).build()
    program, _ = _make_slice_selective_program(slice_thickness_m=3e-3)

    with pytest.warns(RFAliasingWarning):
        res_euler = simulate_dynamic_sequence(
            program,
            phantom,
            sequence_kernel="production",
            simulation_timestep_s=20e-6,
            use_parallel=False,
        )
    assert res_euler.metadata["requested_simulation_timestep_s"] == pytest.approx(20e-6)
    assert res_euler.metadata["simulation_timestep_s"] <= 11.2e-6
    assert res_euler.metadata["rf_aliasing_check"]["was_refined"] is True
