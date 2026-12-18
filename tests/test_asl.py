"""FAIR ASL builder, analysis helpers and the circulating perfusion phantom."""

from __future__ import annotations

import numpy as np
import pytest
from scipy.ndimage import binary_erosion

from blochsimulator.motion import MovingSpinConfig, VelocityFieldMotion
from blochsimulator.motion_phantoms import (
    expected_fair_delta_m,
    make_perfusion_flow_phantom,
)
from blochsimulator.phantom import Phantom
from blochsimulator.sequence.acquisition import infer_cartesian_acquisition_frames
from blochsimulator.sequence.asl import (
    asl_difference,
    asl_image_types_from_definitions,
    fair_image_types,
    fair_perfusion_ml_100g_min,
    make_pulseq_fair_asl,
)
from blochsimulator.sequence.compiler import SequenceCompiler
from blochsimulator.sequence.pulseq import load_pulseq
from blochsimulator.sequence.spin_sampling import SpinSampling
from blochsimulator.simulator import BlochSimulator

try:
    from blochsimulator.moving_metal_cy import is_metal_available

    HAS_METAL = bool(is_metal_available())
except Exception:
    HAS_METAL = False


def _load(seq, tmp_path, name="asl.seq"):
    path = tmp_path / name
    seq.write(str(path))
    return load_pulseq(str(path))


def test_image_type_order():
    assert fair_image_types(2, 1) == ("control", "label", "control", "label", "m0")
    with pytest.raises(ValueError):
        fair_image_types(0)


def test_builder_timing_definitions_and_frames(tmp_path):
    plan = make_pulseq_fair_asl(timing_only=True)
    assert plan.inversion_time_s == pytest.approx(1.2)
    assert plan.inversion_slab_thickness_m == pytest.approx(12e-3)
    seq = make_pulseq_fair_asl(matrix=(16, 16), label_control_pairs=2, m0_scans=1)
    types = asl_image_types_from_definitions(seq.definitions)
    assert types == fair_image_types(2, 1)
    assert seq.get_definition("ASLLabelingType") == "FAIR"
    ti = np.asarray(seq.get_definition("SliceInversionTimes"), float)
    np.testing.assert_allclose(ti, [1.2, 1.2, 1.2, 1.2, 0.0], atol=1e-9)
    # dummy + 5 repetitions of TR 4 s
    assert seq.duration()[0] == pytest.approx(24.0)
    prog = _load(seq, tmp_path)
    frames = infer_cartesian_acquisition_frames(
        prog, compiled=SequenceCompiler().compile_acquisition(prog)
    )
    assert frames.num_frames == len(types)
    with pytest.raises(ValueError):
        make_pulseq_fair_asl(inversion_time_s=1e-3)


def test_asl_difference_and_quantification():
    m0 = np.full((2, 2), 2.0)
    images = np.stack([m0 * 0.6, m0 * 0.5, m0 * 0.62, m0 * 0.52, m0])
    diff = asl_difference(images, fair_image_types(2, 1))
    np.testing.assert_allclose(diff.delta_m, 0.2)
    np.testing.assert_allclose(diff.relative, 0.1)
    # general kinetic model, λ = α = 1: f = ΔM/M0 / (2 (TI - Δt) e^{-TI/T1b})
    f = fair_perfusion_ml_100g_min(
        0.1,
        inversion_time_s=1.0,
        arrival_time_s=0.5,
        blood_t1_s=1.0,
        inversion_efficiency=1.0,
        partition_coefficient_ml_g=1.0,
    )
    assert f == pytest.approx(0.1 / (2 * 0.5 * np.exp(-1.0)) * 6000)


def test_perfusion_phantom_layout():
    mp = make_perfusion_flow_phantom()
    assert isinstance(mp.motion, VelocityFieldMotion)
    assert mp.motion.boundary_mode == "periodic"
    vz = mp.motion.velocity_map_m_s[..., 2]
    fb = np.asarray(mp.motion.hybrid_blood.blood_volume_fraction)
    voxel_area = (0.08 / 32) ** 2
    # flux up through the chamber equals flux down the return tube
    net = np.sum((fb * vz)[..., 0][mp.phantom.pd_map[..., 0] > 0]) * voxel_area
    assert abs(net) < 1e-12
    fractions = [
        mp.region(f"sector_{i}").properties["fluid_fraction"] for i in range(1, 5)
    ]
    assert fractions == sorted(fractions)
    assert mp.region("return_tube").properties["velocity_m_s"] < 0


def _small_flow_phantom():
    return make_perfusion_flow_phantom(
        shape=(16, 16, 20), sector_fluid_fractions=(0.0, 0.04, 0.08, 0.12)
    )


def _simulate_fair(tmp_path, backend):
    mp = _small_flow_phantom()
    seq = make_pulseq_fair_asl(
        fov_m=(0.08, 0.08), matrix=(16, 16), label_control_pairs=1
    )
    prog = _load(seq, tmp_path, f"asl_{backend}.seq")
    res = BlochSimulator().simulate_sequence(
        prog,
        mp.phantom,
        sequence_kernel=backend,
        motion=mp.motion,
        motion_config=MovingSpinConfig(motion_timestep_s=1e-3, seed=5),
        spin_sampling=SpinSampling(counts_xyz=(1, 1, 4), method="stratified"),
    )
    frames = res.cartesian_acquisition_frames
    images = np.array([frames.reconstruct(res, k) for k in range(frames.num_frames)])
    return mp, asl_difference(images, asl_image_types_from_definitions(seq.definitions))


def _sector_values(mp, diff):
    centre = mp.phantom.shape[2] // 2
    values = {}
    for region in mp.regions:
        mask = region.mask[..., centre].T  # images are [y, x]
        if region.name.startswith("sector"):
            mask = binary_erosion(mask)
        values[region.name] = float(np.nanmean(diff.relative[mask]))
    return values


def test_fair_flow_phantom_production(tmp_path):
    mp, diff = _simulate_fair(tmp_path, "production")
    values = _sector_values(mp, diff)
    # stationary gel cancels
    assert abs(values["sector_1"]) < 0.01
    # ΔM grows linearly with the fluid fraction
    s2, s3, s4 = values["sector_2"], values["sector_3"], values["sector_4"]
    assert 0 < s2 < s3 < s4
    assert s4 / s2 == pytest.approx(3.0, rel=0.2)
    expected = expected_fair_delta_m(
        0.12,
        pore_velocity_m_s=6e-3,
        inversion_time_s=1.2,
        slice_thickness_m=6e-3,
        slab_thickness_m=12e-3,
    )
    assert s4 == pytest.approx(expected, rel=0.25)
    # the return tube carries fully labelled fluid from above the slab
    assert values["return_tube"] > 0.6


@pytest.mark.skipif(not HAS_METAL, reason="Metal backend unavailable")
def test_fair_flow_phantom_metal_matches_production(tmp_path):
    _, cpu = _simulate_fair(tmp_path, "production")
    _, gpu = _simulate_fair(tmp_path, "metal")
    scale = np.nanmax(np.abs(cpu.control))
    np.testing.assert_allclose(gpu.delta_m, cpu.delta_m, atol=1e-3 * scale)
    np.testing.assert_allclose(gpu.m0, cpu.m0, atol=1e-3 * scale)


def test_fair_requires_flow_for_signal(tmp_path):
    """A stationary phantom gives no ASL signal (sanity check of the subtraction)."""
    # 2 mm z voxels: with 6 mm voxels the static voxel centres would sit on the slice edge
    shape = (8, 8, 30)
    ph = Phantom(
        shape=shape,
        fov=(0.08, 0.08, 0.06),
        pd_map=np.ones(shape),
        t1_map=np.full(shape, 1.4),
        t2_map=np.full(shape, 0.09),
        b0_map=np.zeros(shape),
    )
    seq = make_pulseq_fair_asl(fov_m=(0.08, 0.08), matrix=(8, 8), label_control_pairs=1)
    prog = _load(seq, tmp_path, "static.seq")
    res = BlochSimulator().simulate_sequence(
        prog,
        ph,
        sequence_kernel="production",
    )
    frames = res.cartesian_acquisition_frames
    images = np.array([frames.reconstruct(res, k) for k in range(frames.num_frames)])
    diff = asl_difference(images, asl_image_types_from_definitions(seq.definitions))
    assert np.nanmax(np.abs(diff.relative[2:6, 2:6])) < 1e-3
