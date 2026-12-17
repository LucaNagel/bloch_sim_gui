"""Unit tests for SequenceBytecode IR lowering and edge cases."""

import numpy as np

from blochsimulator.sequence import (
    ADCEvent,
    GradientEvent,
    RFEvent,
    SequenceCompiler,
    SequenceProgram,
)
from blochsimulator.sequence.bytecode import (
    BLOCH_OP_DTYPE,
    BLOCH_RF_STEP_DTYPE,
    OP_ADC,
    OP_CHECKPOINT,
    OP_CRUSH,
    OP_FREE,
    OP_READOUT_TRAIN,
    OP_RF_BLOCK,
    OP_RF_PROP_APPLY,
    OP_RF_PROP_BUILD,
    compile_bytecode,
)


def _gre_train(n_tr=8, n_ro=16, rf_spoiling=True):
    raster = 20e-6
    rf_wave = (50.0 * np.sinc(np.linspace(-2, 2, 16))).astype(np.complex128)
    g_slice = np.full(16, 1.0e5)
    g_ro = np.full(n_ro, 2.0e5)
    events = []
    phi_inc = np.deg2rad(117.0)
    for idx in range(n_tr):
        t0 = idx * 0.005
        phase = 0.5 * phi_inc * idx * (idx + 1) if rf_spoiling else 0.0
        events.append(RFEvent(t0, rf_wave, raster, phase_offset_rad=phase))
        events.append(GradientEvent("z", t0, g_slice, raster))
        t_ro = t0 + 0.002
        events.append(GradientEvent("x", t_ro, g_ro, raster))
        events.append(ADCEvent(t_ro, n_ro, raster, phase_offset_rad=phase))
    return SequenceProgram(
        tuple(events),
        duration_s=n_tr * 0.005,
        metadata={"definitions": {"IdealSpoilerEndTimes": [0.004, 0.009]}},
    )


def test_bytecode_struct_sizes_match_c_abi():
    assert BLOCH_OP_DTYPE.itemsize == 64
    assert BLOCH_RF_STEP_DTYPE.itemsize == 48


def test_gre_train_fuses_readouts_and_caches_phase_cycled_rf():
    prog = _gre_train(n_tr=8, n_ro=16, rf_spoiling=True)
    compiled = SequenceCompiler().compile(prog, simulation_timestep_s=20e-6)
    bc = compile_bytecode(compiled, ideal_crush=True)

    assert bc.n_intervals_source == compiled.n_intervals
    assert bc.n_adc == 8 * 16
    assert bc.n_rf_prop_builds == 1
    assert bc.n_rf_prop_applies == 8
    assert bc.n_rf_blocks_direct == 0
    assert bc.n_prop_slots == 1
    assert bc.n_readout_trains == 8

    # Count total ADC emissions across OP_ADC and OP_READOUT_TRAIN
    adc_emitted = 0
    for op in bc.ops:
        if op["kind"] == OP_ADC:
            adc_emitted += 1
        elif op["kind"] == OP_READOUT_TRAIN:
            adc_emitted += int(op["count"])
    assert adc_emitted == compiled.adc_times_s.size

    # Ideal crushers emitted when ideal_crush=True, omitted when False
    assert np.count_nonzero(bc.ops["kind"] == OP_CRUSH) == 2
    bc_grad = compile_bytecode(compiled, ideal_crush=False)
    assert np.count_nonzero(bc_grad.ops["kind"] == OP_CRUSH) == 0


def test_motion_active_disables_static_caches():
    prog = _gre_train(n_tr=8, n_ro=16)
    compiled = SequenceCompiler().compile(prog, simulation_timestep_s=20e-6)
    bc = compile_bytecode(compiled, ideal_crush=False, motion_active=True)

    assert bc.n_rf_prop_builds == 0
    assert bc.n_rf_prop_applies == 0
    assert bc.n_rf_blocks_direct == 8
    assert bc.n_readout_trains == 0
    assert np.count_nonzero(bc.ops["kind"] == OP_ADC) == 8 * 16


def test_state_zero_boundary_ordering_and_interior_checkpoints():
    # ADC + crusher + checkpoint all at t=0, plus checkpoint mid-readout
    raster = 20e-6
    prog = SequenceProgram(
        (
            GradientEvent("x", 0.0, np.full(16, 1.0e5), raster),
            ADCEvent(0.0, 16, raster),
        ),
        duration_s=16 * raster,
        metadata={"definitions": {"IdealSpoilerEndTimes": [0.0]}},
    )
    compiled = SequenceCompiler().compile(
        prog, checkpoints_s=(0.0, 8 * raster), simulation_timestep_s=20e-6
    )
    bc = compile_bytecode(compiled, ideal_crush=True)

    # First 3 ops must be state-0 actions in order: CRUSH -> ADC(0) -> CHECKPOINT(0)
    assert bc.ops[0]["kind"] == OP_CRUSH
    assert bc.ops[1]["kind"] == OP_ADC and bc.ops[1]["arg0"] == 0
    assert bc.ops[2]["kind"] == OP_CHECKPOINT and bc.ops[2]["arg0"] == 0

    # All 16 ADCs and both checkpoints must be emitted exactly once
    adcs_seen = []
    ckpts_seen = []
    for op in bc.ops:
        if op["kind"] == OP_ADC:
            adcs_seen.append(int(op["arg0"]))
        elif op["kind"] == OP_READOUT_TRAIN:
            adcs_seen.extend(range(int(op["arg0"]), int(op["arg0"]) + int(op["count"])))
        elif op["kind"] == OP_CHECKPOINT:
            ckpts_seen.append(int(op["arg0"]))
    assert adcs_seen == list(range(16))
    assert ckpts_seen == [0, 1]


def test_time_varying_gradient_readout_is_not_fused():
    # Ramp/spiral gradient changing every sample must NOT become OP_READOUT_TRAIN
    raster = 20e-6
    g_ramp = np.linspace(1e4, 2e5, 16)
    prog = SequenceProgram(
        (
            GradientEvent("x", 0.0, g_ramp, raster),
            ADCEvent(0.0, 16, raster),
        ),
        duration_s=16 * raster,
    )
    compiled = SequenceCompiler().compile(prog, simulation_timestep_s=20e-6)
    bc = compile_bytecode(compiled, ideal_crush=False)

    assert bc.n_readout_trains == 0
    assert np.count_nonzero(bc.ops["kind"] == OP_FREE) == compiled.n_intervals
    assert np.count_nonzero(bc.ops["kind"] == OP_ADC) == 16
