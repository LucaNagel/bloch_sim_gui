"""Diffusion SE-EPI builder, ADC/DTI fits and the diffusion default phantom."""

from __future__ import annotations

import numpy as np
import pytest

from blochsimulator.motion import DiffusionMotion, MovingSpinConfig
from blochsimulator.motion_phantoms import make_diffusion_phantom
from blochsimulator.phantom import Phantom
from blochsimulator.sequence.acquisition import infer_cartesian_acquisition_frames
from blochsimulator.sequence.compiler import SequenceCompiler
from blochsimulator.sequence.diffusion_epi import (
    SIX_DIRECTIONS,
    diffusion_schedule,
    diffusion_schedule_from_definitions,
    fit_adc,
    fit_dti,
    make_pulseq_diffusion_epi,
    trapezoid_b_value,
)
from blochsimulator.sequence.pulseq import load_pulseq
from blochsimulator.sequence.spin_sampling import SpinSampling
from blochsimulator.simulator import BlochSimulator

try:
    from blochsimulator.moving_metal_cy import is_metal_available

    HAS_METAL = bool(is_metal_available())
except Exception:
    HAS_METAL = False


def _load(seq, tmp_path):
    path = tmp_path / "dwi.seq"
    seq.write(str(path))
    return load_pulseq(str(path))


def test_trapezoid_b_value_matches_numeric_integration():
    amp, delta, sep, ramp = 1.2e6, 20e-3, 30e-3, 0.3e-3
    dt = 1e-6
    t = np.arange(0.0, sep + delta + 2 * ramp, dt)

    def lobe(t0):
        rel = t - t0
        g = np.clip(rel / ramp, 0, 1) * (rel <= ramp + delta)
        fall = (rel > ramp + delta) & (rel <= 2 * ramp + delta)
        g = np.where(fall, 1.0 - (rel - ramp - delta) / ramp, g)
        return amp * np.where(rel >= 0, g, 0.0)

    # Effective gradient after the 180° pulse: both lobes add with the same sign
    # in the dephasing integral when the second is played with the same polarity.
    k = np.cumsum(lobe(0.0) - lobe(sep)) * dt  # cycles/m
    b_numeric = np.sum((2 * np.pi * k) ** 2) * dt
    # δ in the formula is the flat time plus one ramp
    assert trapezoid_b_value(amp, delta + ramp, sep, ramp) == pytest.approx(
        b_numeric, rel=2e-3
    )


def test_schedule_and_definitions_roundtrip(tmp_path):
    b, dirs = diffusion_schedule((0, 500, 1000), "xyz")
    assert b.tolist() == [0, 500, 500, 500, 1000, 1000, 1000]
    seq = make_pulseq_diffusion_epi(matrix=(16, 16), b_values_s_per_mm2=(0, 500, 1000))
    b_def, dirs_def = diffusion_schedule_from_definitions(seq.definitions)
    np.testing.assert_allclose(b_def, b)
    np.testing.assert_allclose(dirs_def, dirs)
    bmatrix = np.asarray(seq.get_definition("DiffusionBMatrix"), float).reshape(-1, 6)
    np.testing.assert_allclose(bmatrix[:, :3].sum(axis=1), b, rtol=1e-9)

    prog = _load(seq, tmp_path)
    compiled = SequenceCompiler().compile_acquisition(prog)
    frames = infer_cartesian_acquisition_frames(prog, compiled=compiled)
    assert frames.num_frames == len(b)


def test_timing_plan_and_validation():
    plan = make_pulseq_diffusion_epi(timing_only=True)
    assert plan.echo_time_s == pytest.approx(plan.minimum_echo_time_s)
    with pytest.raises(ValueError):
        make_pulseq_diffusion_epi(echo_time_s=plan.minimum_echo_time_s * 0.5)
    with pytest.raises(ValueError):
        make_pulseq_diffusion_epi(diffusion_gradient_duration_s=1e-3)


def test_fit_adc_and_dti_recover_synthetic_tensor():
    tensor = np.array([[1.5, 0.2, 0.0], [0.2, 0.6, 0.1], [0.0, 0.1, 0.4]]) * 1e-3
    b, dirs = diffusion_schedule((0, 1000), "6dir")
    signal = np.exp(-b * np.einsum("ni,ij,nj->n", dirs, tensor, dirs))
    images = np.broadcast_to(signal[:, None, None], (b.size, 2, 2)) * 100.0
    fit = fit_dti(images, b, dirs)
    np.testing.assert_allclose(fit.tensor_mm2_s[0, 0], tensor, atol=1e-9)
    np.testing.assert_allclose(fit.mean_diffusivity_mm2_s, np.trace(tensor) / 3)
    eig = np.linalg.eigvalsh(tensor)
    md = eig.mean()
    fa = np.sqrt(1.5) * np.linalg.norm(eig - md) / np.linalg.norm(eig)
    np.testing.assert_allclose(fit.fractional_anisotropy, fa, rtol=1e-9)

    adc, s0 = fit_adc(images[:, :1, :1], b)
    # ADC of the six directions: geometric mean → trace / 3 for this set
    assert adc[0, 0] == pytest.approx(np.trace(tensor) / 3, rel=1e-6)
    assert s0[0, 0] == pytest.approx(100.0)
    assert len(SIX_DIRECTIONS) == 6


def test_diffusion_phantom_layout():
    mp = make_diffusion_phantom()
    assert isinstance(mp.motion, DiffusionMotion)
    assert mp.phantom.motion is mp.motion
    masks = [r.mask for r in mp.regions]
    assert sum(m.astype(int) for m in masks).max() == 1  # disjoint
    tensor = mp.motion.diffusion_tensor_m2_s
    for region in mp.regions:
        md = np.trace(tensor[region.mask], axis1=-2, axis2=-1) / 3 * 1e6
        np.testing.assert_allclose(md, region.properties["adc_mm2_s"], rtol=1e-12)
    aniso = mp.region("anisotropic")
    assert aniso.properties["fractional_anisotropy"] == pytest.approx(0.799, abs=1e-3)
    centre = tensor[aniso.mask][0]
    assert np.argmax(np.diag(centre)) == 0


def _two_compartment_phantom():
    shape = (12, 12)
    d = np.where(np.arange(12)[None, :] < 6, 0.7e-9, 2.0e-9) * np.ones(shape)
    ph = Phantom(
        shape=shape,
        fov=(0.06, 0.06),
        pd_map=np.ones(shape),
        t1_map=np.full(shape, 0.8),
        t2_map=np.full(shape, 0.2),
        b0_map=np.zeros(shape),
    )
    return ph, DiffusionMotion(diffusivity_m2_s=d)


def _simulate_adc(tmp_path, backend):
    phantom, motion = _two_compartment_phantom()
    seq = make_pulseq_diffusion_epi(
        fov_m=(0.06, 0.06),
        matrix=(12, 12),
        b_values_s_per_mm2=(0, 800),
        diffusion_directions="x",
        sampling_bandwidth_hz=50e3,
        repetition_time_s=1.0,
    )
    prog = _load(seq, tmp_path)
    res = BlochSimulator().simulate_sequence(
        prog,
        phantom,
        sequence_kernel=backend,
        motion=motion,
        motion_config=MovingSpinConfig(motion_timestep_s=1e-3, seed=3),
        spin_sampling=SpinSampling(counts_xyz=(16, 16, 1), method="stratified"),
    )
    frames = res.cartesian_acquisition_frames
    images = np.array([frames.reconstruct(res, k) for k in range(frames.num_frames)])
    b, _ = diffusion_schedule_from_definitions(seq.definitions)
    adc, _ = fit_adc(images, b)
    return adc  # [y, x]: phantom axis 1 runs along the image rows


def test_simulated_adc_two_compartments_production(tmp_path):
    adc = _simulate_adc(tmp_path, "production")
    slow = np.nanmean(adc[1:5, 2:10])
    fast = np.nanmean(adc[7:11, 2:10])
    assert slow == pytest.approx(0.7e-3, rel=0.1)
    assert fast == pytest.approx(2.0e-3, rel=0.1)


@pytest.mark.skipif(not HAS_METAL, reason="Metal backend unavailable")
def test_simulated_adc_metal_matches_production(tmp_path):
    cpu = _simulate_adc(tmp_path, "production")
    gpu = _simulate_adc(tmp_path, "metal")
    np.testing.assert_allclose(gpu, cpu, rtol=2e-3, atol=1e-6)
