"""Tests for the native Apple Metal GPU multi-pool dynamic Bloch backend."""

from __future__ import annotations

from pathlib import Path
import tempfile
import warnings

import numpy as np
import pytest

import blochsimulator.dynamic_phantom as dynamic_phantom_mod
from blochsimulator import BlochSimulator
from blochsimulator.dynamic_phantom import (
    ContrastRelaxation,
    DynamicSpectralPhantom,
    PyruvateInflow,
    TimeCurve,
    VoxelWashout,
    simulate_dynamic_sequence,
)
from blochsimulator.kernel_capabilities import KernelFallbackWarning
from blochsimulator.mouse_phantom import MousePerfusionConfig
from blochsimulator.sequence import (
    ADCEvent,
    GradientEvent,
    RFEvent,
    SequenceProgram,
    SpinSampling,
    load_pulseq,
    make_pulseq_flash,
)
from blochsimulator.spectral_phantom import ChemicalSpecies

try:
    from blochsimulator import dynamic_metal_cy

    METAL_AVAILABLE = bool(dynamic_metal_cy.is_metal_available())
except (ImportError, OSError):
    dynamic_metal_cy = None
    METAL_AVAILABLE = False

requires_metal = pytest.mark.skipif(
    not METAL_AVAILABLE, reason="Apple Metal GPU dynamic backend unavailable"
)


def _nrmse(actual: np.ndarray, reference: np.ndarray) -> float:
    denom = float(np.linalg.norm(reference))
    diff = float(np.linalg.norm(actual - reference))
    return diff / denom if denom > 0.0 else diff


def _make_spoiled_gre_program(repetitions=20, tr_s=0.015, n_adc=16):
    """Build a multi-TR spoiled GRE program exercising RF caching + readouts."""
    rf_t = np.linspace(-2.0, 2.0, 100)
    rf_hz = (20.0 / 360.0 / 1e-3 / np.mean(np.sinc(rf_t))) * np.sinc(rf_t)
    events = []
    for rep in range(repetitions):
        t0 = rep * tr_s
        phase = np.deg2rad(117.0 * rep * (rep + 1) / 2.0)
        events.append(RFEvent(t0, rf_hz * np.exp(1j * phase), 10e-6))
        events.append(GradientEvent("z", t0, np.full(10, 8.0e4), 100e-6))
        events.append(GradientEvent("z", t0 + 1.0e-3, np.full(5, -8.0e4), 100e-6))
        pe = -4.0e4 + 8.0e4 * (rep / max(1, repetitions - 1))
        events.append(GradientEvent("y", t0 + 1.5e-3, np.full(10, pe), 100e-6))
        events.append(GradientEvent("x", t0 + 1.5e-3, np.full(10, -6.0e4), 100e-6))
        events.append(GradientEvent("x", t0 + 3.0e-3, np.full(20, 6.0e4), 100e-6))
        events.append(ADCEvent(t0 + 3.2e-3, n_adc, 100e-6, phase_offset_rad=phase))
        events.append(GradientEvent("z", t0 + 6.0e-3, np.full(20, 1.5e5), 100e-6))
    return SequenceProgram(
        tuple(events),
        repetitions * tr_s,
        metadata={"definitions": {"IdealSpoiler": "1"}},
    )


@requires_metal
def test_dynamic_metal_device_info():
    info = dynamic_metal_cy.metal_device_info()
    assert info["available"] is True
    assert isinstance(info["device_name"], str) and len(info["device_name"]) > 0
    assert info["max_threads_per_threadgroup"] >= 256


@requires_metal
def test_dynamic_metal_two_pool_hyperpolarized_and_coupled_inflow():
    shape = (8, 8, 4)
    rng = np.random.default_rng(42)
    ones = np.ones(shape, dtype=np.float64)
    zeros = np.zeros(shape, dtype=np.float64)
    kpl = rng.uniform(0.01, 0.12, size=shape)
    b0 = rng.uniform(-120.0, 120.0, size=shape)

    phantom = DynamicSpectralPhantom(
        shape=shape,
        fov=(0.04, 0.04, 0.02),
        pools=(
            ChemicalSpecies("Pyruvate", 0.0, 30.0, 0.5),
            ChemicalSpecies("Lactate", 12.0, 25.0, 0.2),
        ),
        initial_concentration_maps={"Pyruvate": 0.4 * ones, "Lactate": zeros},
        initial_spin_density_maps={"Pyruvate": 0.4 * ones, "Lactate": zeros},
        kpl_map_s_inv=kpl,
        b0_map=b0,
        equilibrium_polarization=1e-3,
        pyruvate_inflow=PyruvateInflow(
            rate_curve_s_inv=TimeCurve(
                (0.0, 0.05, 0.15, 0.4),
                (0.0, 2.0, 1.2, 0.1),
                interpolation="linear",
                outside="zero",
            ),
            polarization_curve=TimeCurve(
                (0.0, 0.4),
                (1.0, 0.85),
                interpolation="linear",
                outside="hold",
            ),
            delivery_map=rng.uniform(0.2, 1.0, size=shape),
        ),
        field_strength=3.0,
        nucleus="C13",
    )
    program = _make_spoiled_gre_program(repetitions=20)
    checkpoints = (0.05, 0.15, 0.28)

    with warnings.catch_warnings():
        warnings.simplefilter("error", KernelFallbackWarning)
        res_cpu = simulate_dynamic_sequence(
            program,
            phantom,
            checkpoints_s=checkpoints,
            sequence_kernel="production",
            simulation_timestep_s=20e-6,
        )
        res_gpu = simulate_dynamic_sequence(
            program,
            phantom,
            checkpoints_s=checkpoints,
            sequence_kernel="metal",
            simulation_timestep_s=20e-6,
        )

    assert res_gpu.metadata["sequence_kernel"] == "metal"
    assert res_gpu.metadata["numerical_contract"] == "mixed-ds"
    assert res_gpu.metadata["metal_gpu_s"] > 0.0
    assert res_gpu.metadata["native_spin_major_rf_propagator_enabled"] is True

    for p in range(phantom.n_species):
        assert _nrmse(res_gpu.species_signal[p], res_cpu.species_signal[p]) < 1e-4
        assert (
            _nrmse(
                res_gpu.final_pool_magnetization[p],
                res_cpu.final_pool_magnetization[p],
            )
            < 1e-4
        )
        assert (
            _nrmse(
                res_gpu.checkpoint_pool_magnetization[:, p],
                res_cpu.checkpoint_pool_magnetization[:, p],
            )
            < 1e-4
        )


@requires_metal
def test_dynamic_metal_four_pool_spatial_tx_multicoil_rx_and_determinism():
    shape = (6, 6, 4)
    rng = np.random.default_rng(7)
    ones = np.ones(shape, dtype=np.float64)
    zeros = np.zeros(shape, dtype=np.float64)
    kpl = rng.uniform(0.02, 0.09, size=shape)
    kpa = rng.uniform(0.01, 0.05, size=shape)
    tx_map = rng.uniform(0.7, 1.3, size=shape) * np.exp(
        1j * rng.uniform(-0.5, 0.5, size=shape)
    )
    rx_maps = np.stack(
        [
            rng.uniform(0.5, 1.2, size=shape)
            * np.exp(1j * rng.uniform(-1.0, 1.0, size=shape)),
            rng.uniform(0.5, 1.2, size=shape)
            * np.exp(1j * rng.uniform(-1.0, 1.0, size=shape)),
        ],
        axis=0,
    )

    phantom = DynamicSpectralPhantom(
        shape=shape,
        fov=(0.04, 0.04, 0.02),
        pools=(
            ChemicalSpecies("Pyruvate", 0.0, 30.0, 0.5),
            ChemicalSpecies("Lactate", 12.0, 25.0, 0.2),
            ChemicalSpecies("Alanine", 6.0, 20.0, 0.15),
            ChemicalSpecies("Bicarbonate", -10.0, 15.0, 0.1),
        ),
        initial_concentration_maps={
            "Pyruvate": ones,
            "Lactate": 0.1 * ones,
            "Alanine": zeros,
            "Bicarbonate": 0.05 * ones,
        },
        kpl_map_s_inv=kpl,
        field_strength=3.0,
        nucleus="C13",
    )
    phantom.kpa_map_s_inv = kpa
    phantom.tx_sensitivity_map = tx_map
    phantom.rx_sensitivity_maps = rx_maps
    program = _make_spoiled_gre_program(repetitions=18, n_adc=8)

    res_cpu = simulate_dynamic_sequence(
        program, phantom, sequence_kernel="production", simulation_timestep_s=20e-6
    )
    res_gpu_1 = simulate_dynamic_sequence(
        program, phantom, sequence_kernel="metal", simulation_timestep_s=20e-6
    )
    res_gpu_2 = simulate_dynamic_sequence(
        program, phantom, sequence_kernel="metal", simulation_timestep_s=20e-6
    )

    assert np.array_equal(res_gpu_1.species_signal, res_gpu_2.species_signal)
    assert np.array_equal(
        res_gpu_1.final_pool_magnetization, res_gpu_2.final_pool_magnetization
    )
    for p in range(phantom.n_species):
        assert _nrmse(res_gpu_1.species_signal[p], res_cpu.species_signal[p]) < 1e-4
        assert (
            _nrmse(
                res_gpu_1.final_pool_magnetization[p],
                res_cpu.final_pool_magnetization[p],
            )
            < 1e-4
        )


@requires_metal
def test_dynamic_metal_mouse_perfusion_phantom_multislice_flash():
    phantom = MousePerfusionConfig(shape=(20, 14, 28), injection_start_s=0.0).build()
    phantom.kinetics_time_offset_s = 2.0
    seq = make_pulseq_flash(
        fov_m=(0.045, 0.032),
        matrix=(12, 12),
        sampling_bandwidth_hz=10000.0,
        repetition_time_s=0.04,
        echo_time_s=0.008,
        encoding_duration_s=0.002,
        flip_angle_deg=15.0,
        slice_thickness_m=0.01,
        n_slices=3,
        repetitions=3,
        nucleus="C13",
    )
    with tempfile.TemporaryDirectory() as td:
        seq_path = Path(td) / "mouse_flash.seq"
        seq.write(str(seq_path))
        program = load_pulseq(seq_path)

    checkpoints = (0.5 * program.duration_s,)
    res_cpu = simulate_dynamic_sequence(
        program,
        phantom,
        checkpoints_s=checkpoints,
        sequence_kernel="production",
        simulation_timestep_s=20e-6,
    )
    res_gpu = simulate_dynamic_sequence(
        program,
        phantom,
        checkpoints_s=checkpoints,
        sequence_kernel="metal",
        simulation_timestep_s=20e-6,
    )

    assert res_gpu.metadata["sequence_kernel"] == "metal"
    assert res_gpu.metadata["metal_gpu_s"] > 0.0
    for p in range(phantom.n_species):
        assert _nrmse(res_gpu.species_signal[p], res_cpu.species_signal[p]) < 1e-4
        assert (
            _nrmse(
                res_gpu.final_pool_magnetization[p],
                res_cpu.final_pool_magnetization[p],
            )
            < 1e-4
        )
        assert (
            _nrmse(
                res_gpu.checkpoint_pool_magnetization[:, p],
                res_cpu.checkpoint_pool_magnetization[:, p],
            )
            < 1e-4
        )


@requires_metal
def test_dynamic_metal_contrast_relaxation_and_subvoxel_chunking():
    shape = (6, 6, 4)
    ones = np.ones(shape, dtype=np.float64)
    zeros = np.zeros(shape, dtype=np.float64)
    comp_map = np.full(shape, -1, dtype=np.int32)
    comp_map[:3, :, :] = 0
    comp_map[3:, :, :] = 1
    contrast = ContrastRelaxation(
        compartment_map=comp_map,
        delta_r1_s_inv=np.asarray(
            [[0.0, 0.0], [2.0, 0.5], [1.0, 1.5]], dtype=np.float64
        ),
        delta_r2_s_inv=np.asarray(
            [[0.0, 0.0], [5.0, 1.0], [2.0, 3.0]], dtype=np.float64
        ),
        times_s=np.asarray([0.0, 0.05, 0.2], dtype=np.float64),
    )
    phantom = DynamicSpectralPhantom(
        shape=shape,
        fov=(0.04, 0.04, 0.02),
        pools=(
            ChemicalSpecies("Water", 0.0, 1.2, 0.08),
            ChemicalSpecies("Dummy", 3.5, 1.0, 0.05),
        ),
        initial_concentration_maps={"Water": ones, "Dummy": zeros},
        initial_spin_density_maps={"Water": ones, "Dummy": zeros},
        equilibrium_polarization=1.0,
        kpl_map_s_inv=zeros,
        contrast_relaxation=contrast,
        field_strength=3.0,
        nucleus="H1",
    )
    program = _make_spoiled_gre_program(repetitions=8, tr_s=0.02, n_adc=8)

    res_cpu = simulate_dynamic_sequence(
        program,
        phantom,
        sequence_kernel="production",
        spoiler_mode="gradient",
        spin_sampling=SpinSampling(counts_xyz=(2, 2, 1)),
        simulation_timestep_s=20e-6,
    )
    res_gpu = simulate_dynamic_sequence(
        program,
        phantom,
        sequence_kernel="metal",
        spoiler_mode="gradient",
        spin_sampling=SpinSampling(counts_xyz=(2, 2, 1)),
        parent_voxel_chunk_size=48,
        simulation_timestep_s=20e-6,
    )

    assert res_gpu.metadata["sequence_kernel"] == "metal"
    assert res_gpu.metadata["numerical_contract"] == "mixed-ds"
    assert res_gpu.metadata["metal_gpu_s"] > 0.0
    assert _nrmse(res_gpu.species_signal[0], res_cpu.species_signal[0]) < 1e-4
    assert (
        _nrmse(
            res_gpu.final_pool_magnetization[0],
            res_cpu.final_pool_magnetization[0],
        )
        < 1e-4
    )


@requires_metal
def test_dynamic_metal_colabelled_and_washout():
    shape = (4, 4, 4)
    ones = np.ones(shape, dtype=np.float64)
    zeros = np.zeros(shape, dtype=np.float64)
    comp_map = np.full(shape, -1, dtype=np.int32)
    comp_map[0, :, :] = 0
    washout = VoxelWashout(
        loss_map_s_inv=np.full(shape, 0.08, dtype=np.float64),
        compartment_map=comp_map,
        times_s=np.asarray([0.0, 0.25], dtype=np.float64),
        concentration_rates=np.asarray([[[0.5, 0.5], [0.1, 0.1], [0.2, 0.2]]]),
        magnetization_rates=np.asarray([[[0.4, 0.4], [0.08, 0.08], [0.15, 0.15]]]),
    )
    kpl = np.full(shape, 0.04, dtype=np.float64)
    kpl[0, :, :] = 0.0
    phantom = DynamicSpectralPhantom(
        shape=shape,
        fov=(0.03, 0.03, 0.03),
        pools=(
            ChemicalSpecies("Pyruvate", 0.0, 30.0, 0.5),
            ChemicalSpecies("Lactate", 12.0, 25.0, 0.2),
            ChemicalSpecies("Colabel", -5.0, 20.0, 0.25),
        ),
        initial_concentration_maps={
            "Pyruvate": 0.5 * ones,
            "Lactate": zeros,
            "Colabel": 0.2 * ones,
        },
        initial_spin_density_maps={
            "Pyruvate": 0.5 * ones,
            "Lactate": zeros,
            "Colabel": 0.2 * ones,
        },
        kpl_map_s_inv=kpl,
        pyruvate_inflow=PyruvateInflow(
            rate_curve_s_inv=TimeCurve((0.0, 0.3), (0.8, 0.4), interpolation="linear"),
            delivery_map=ones,
            colabelled_pools=("Colabel",),
        ),
        voxel_washout=washout,
        field_strength=3.0,
        nucleus="C13",
    )
    program = _make_spoiled_gre_program(repetitions=10, n_adc=8)

    res_cpu = simulate_dynamic_sequence(
        program, phantom, sequence_kernel="production", simulation_timestep_s=20e-6
    )
    res_gpu = simulate_dynamic_sequence(
        program, phantom, sequence_kernel="metal", simulation_timestep_s=20e-6
    )

    assert res_gpu.metadata["sequence_kernel"] == "metal"
    assert res_gpu.metadata["metal_gpu_s"] > 0.0
    for p in range(phantom.n_species):
        assert _nrmse(res_gpu.species_signal[p], res_cpu.species_signal[p]) < 1e-4


@requires_metal
def test_dynamic_metal_five_volume_skinner_13c_bssfp():
    """Verify both Pyruvate and Lactate pass < 1e-3 on 5-volume 13C bSSFP."""
    seq_path = (
        Path(__file__).resolve().parents[1]
        / "sequences"
        / "sequences"
        / "bssfp_3d_spectral_selective_skinner.seq"
    )
    if not seq_path.exists():
        pytest.skip("bssfp_3d_spectral_selective_skinner.seq not present")

    program = load_pulseq(seq_path)
    shape = (6, 6, 6)
    ones = np.ones(shape, dtype=np.float64)
    zeros = np.zeros(shape, dtype=np.float64)
    phantom = DynamicSpectralPhantom(
        shape=shape,
        fov=(0.12, 0.12, 0.12),
        pools=(
            ChemicalSpecies("Pyruvate", 0.0, 30.0, 0.5),
            ChemicalSpecies("Lactate", 12.0, 25.0, 0.2),
        ),
        initial_concentration_maps={"Pyruvate": ones, "Lactate": zeros},
        kpl_map_s_inv=np.full(shape, 0.05, dtype=np.float64),
        field_strength=3.0,
        nucleus="C13",
    )

    res_cpu = simulate_dynamic_sequence(
        program, phantom, sequence_kernel="production", simulation_timestep_s=20e-6
    )
    res_gpu = simulate_dynamic_sequence(
        program, phantom, sequence_kernel="metal", simulation_timestep_s=20e-6
    )

    assert res_gpu.metadata["sequence_kernel"] == "metal"
    for p in range(2):
        assert _nrmse(res_gpu.species_signal[p], res_cpu.species_signal[p]) < 1e-3
        # Final Pyruvate Mz decays to ~1e-7 after 5 bSSFP volumes; normalize
        # against max(initial Mz norm, final norm) so tiny residuals aren't
        # amplified by dividing by ~0.
        diff = float(
            np.linalg.norm(
                res_gpu.final_pool_magnetization[p]
                - res_cpu.final_pool_magnetization[p]
            )
        )
        scale = max(float(np.linalg.norm(res_cpu.final_pool_magnetization[p])), 1e-3)
        assert diff / scale < 1e-3


def test_dynamic_metal_unavailable_falls_back_safely(monkeypatch):
    monkeypatch.setattr(dynamic_phantom_mod, "_dynamic_metal_module", lambda: None)
    shape = (2, 2, 2)
    ones = np.ones(shape, dtype=np.float64)
    zeros = np.zeros(shape, dtype=np.float64)
    phantom = DynamicSpectralPhantom(
        shape=shape,
        fov=(0.02, 0.02, 0.02),
        pools=(
            ChemicalSpecies("Pyruvate", 0.0, 30.0, 0.5),
            ChemicalSpecies("Lactate", 12.0, 25.0, 0.2),
        ),
        initial_concentration_maps={"Pyruvate": ones, "Lactate": zeros},
        kpl_map_s_inv=np.full(shape, 0.05, dtype=np.float64),
        field_strength=3.0,
        nucleus="C13",
    )
    program = _make_spoiled_gre_program(repetitions=2, n_adc=4)
    sim = BlochSimulator(dynamic_sequence_kernel="metal")

    with pytest.warns(KernelFallbackWarning, match="metal"):
        res = sim.simulate_dynamic_sequence(
            program, phantom, simulation_timestep_s=20e-6
        )

    assert res.metadata["requested_sequence_kernel"] == "metal"
    assert res.metadata["sequence_kernel"] == "production"
