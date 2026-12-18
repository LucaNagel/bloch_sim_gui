"""Backend-neutral compact bytecode IR for accelerated sequence execution.

Translates a :class:`~blochsimulator.sequence.compiler.CompiledSequence` into a
flat, C-aligned instruction stream consumed identically by:

* the fast CPU SIMD/Accelerate backend (``cpu_fast``),
* the native Apple Metal GPU backend (``metal``),
* future CUDA / moving-spin (diffusion & perfusion) backends.

Key lowering optimizations performed once per sequence:
1. Explicit boundary ops (``OP_CRUSH``, ``OP_ADC``, ``OP_CHECKPOINT``) in the
   simulator's exact boundary order (crusher -> ADC -> checkpoint), supporting
   state 0 and multiple actions per boundary.
2. RF-free intervals execute as single full steps (no double half-step).
3. Constant-gradient, constant-dwell ADC trains collapse into a single
   ``OP_READOUT_TRAIN`` instruction (enabling phasor recurrence and collapsed
   longitudinal T1 recovery across the readout).
4. Repeated RF pulses (identical up to a constant RF phase offset, e.g., RF
   spoiling or bSSFP phase cycling) compile into per-spin affine propagator
   slots (``OP_RF_PROP_BUILD`` + ``OP_RF_PROP_APPLY`` with $R_z(\\phi) A R_z(-\\phi)$),
   automatically disabled when spin motion is active.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np

from .compiler import CompiledSequence

# Opcodes (must match src/blochsimulator/bloch_bytecode.h)
OP_FREE = 0
OP_READOUT_TRAIN = 1
OP_RF_BLOCK = 2
OP_CRUSH = 3
OP_RF_PROP_BUILD = 4
OP_RF_PROP_APPLY = 5
OP_ADC = 6
OP_CHECKPOINT = 7

# Precision contracts (must match src/blochsimulator/bloch_bytecode.h)
PREC_FAST_FP32 = 0
PREC_MIXED_DS = 1

PRECISION_NAME_TO_CODE = {
    "fast_fp32": PREC_FAST_FP32,
    "mixed_ds": PREC_MIXED_DS,
}

# Exact C-aligned structured dtypes matching bloch_bytecode.h
BLOCH_OP_DTYPE = np.dtype(
    [
        ("kind", np.int32),
        ("count", np.int32),
        ("arg0", np.int32),
        ("arg1", np.int32),
        ("dt", np.float64),
        ("gx", np.float64),
        ("gy", np.float64),
        ("gz", np.float64),
        ("p0", np.float64),
        ("p1", np.float64),
    ],
    align=True,
)

BLOCH_RF_STEP_DTYPE = np.dtype(
    [
        ("dt", np.float64),
        ("rf_re", np.float64),
        ("rf_im", np.float64),
        ("gx", np.float64),
        ("gy", np.float64),
        ("gz", np.float64),
    ],
    align=True,
)


@dataclass(frozen=True)
class SequenceBytecode:
    """Immutable, backend-neutral sequence instruction stream."""

    ops: np.ndarray  # structured array of BLOCH_OP_DTYPE
    rf_steps: np.ndarray  # structured array of BLOCH_RF_STEP_DTYPE
    n_prop_slots: int
    n_intervals_source: int
    n_adc: int
    n_checkpoints: int
    n_readout_trains: int
    n_rf_prop_builds: int
    n_rf_prop_applies: int
    n_rf_blocks_direct: int
    op_t_start_s: np.ndarray | None = None

    def __post_init__(self) -> None:
        ops = np.ascontiguousarray(self.ops, dtype=BLOCH_OP_DTYPE)
        ops.setflags(write=False)
        object.__setattr__(self, "ops", ops)
        rf_steps = np.ascontiguousarray(self.rf_steps, dtype=BLOCH_RF_STEP_DTYPE)
        rf_steps.setflags(write=False)
        object.__setattr__(self, "rf_steps", rf_steps)
        if self.op_t_start_s is not None:
            t_arr = np.ascontiguousarray(self.op_t_start_s, dtype=np.float64)
            if t_arr.shape != (ops.size,):
                raise ValueError("op_t_start_s must have length equal to ops.size")
            t_arr.setflags(write=False)
            object.__setattr__(self, "op_t_start_s", t_arr)

    @property
    def n_ops(self) -> int:
        return int(self.ops.size)

    @property
    def n_rf_steps(self) -> int:
        return int(self.rf_steps.size)

    def to_metadata(self) -> dict:
        return {
            "bytecode_n_ops": self.n_ops,
            "bytecode_n_rf_steps": self.n_rf_steps,
            "bytecode_n_prop_slots": self.n_prop_slots,
            "bytecode_n_readout_trains": self.n_readout_trains,
            "bytecode_n_rf_prop_builds": self.n_rf_prop_builds,
            "bytecode_n_rf_prop_applies": self.n_rf_prop_applies,
            "bytecode_n_rf_blocks_direct": self.n_rf_blocks_direct,
        }


def _match_rf_phasor(rf: np.ndarray, ref: np.ndarray) -> complex | None:
    """Return unit phasor u with rf == u * ref (within float64 tolerance), else None."""
    scale = float(np.max(np.abs(ref)))
    if scale == 0.0:
        return 1.0 + 0.0j if not np.any(rf) else None
    overlap = complex(np.sum(rf * np.conj(ref)))
    mag = abs(overlap)
    if mag == 0.0:
        return None
    phasor = overlap / mag
    # Strict tolerance: 1e-10 relative to peak RF amplitude (matches float64
    # pulse-relative compilation without false matches on distinct waveforms).
    if float(np.max(np.abs(rf - phasor * ref))) > 1e-10 * scale:
        return None
    return phasor


def _build_boundary_maps(
    compiled: CompiledSequence, ideal_crush: bool
) -> Tuple[Dict[int, bool], Dict[int, List[int]], Dict[int, List[int]]]:
    """Group boundary actions by state index in [0, n_intervals]."""
    crushes: Dict[int, bool] = {}
    if ideal_crush:
        for state_idx in compiled.transverse_crush_state_indices.tolist():
            crushes[int(state_idx)] = True

    adcs: Dict[int, List[int]] = {}
    for adc_idx, state_idx in enumerate(compiled.adc_state_indices.tolist()):
        adcs.setdefault(int(state_idx), []).append(adc_idx)

    checkpoints: Dict[int, List[int]] = {}
    for ckpt_idx, state_idx in enumerate(compiled.checkpoint_state_indices.tolist()):
        checkpoints.setdefault(int(state_idx), []).append(ckpt_idx)

    return crushes, adcs, checkpoints


def compile_bytecode(
    compiled: CompiledSequence,
    *,
    ideal_crush: bool = True,
    enable_rf_propagator: bool = True,
    enable_readout_fusion: bool = True,
    max_prop_slots: int = 8,
    min_prop_occurrences: int = 5,
    min_readout_train: int = 4,
    motion_active: bool = False,
) -> SequenceBytecode:
    """Lower a :class:`CompiledSequence` into a compact :class:`SequenceBytecode`.

    Parameters
    ----------
    compiled : CompiledSequence
        Output of :meth:`SequenceCompiler.compile`.
    ideal_crush : bool
        If True, emit ``OP_CRUSH`` at declared ideal spoiler state indices.
        Set False for ``spoiler_mode='gradient'``.
    enable_rf_propagator : bool
        Cache repeated RF segments as per-spin affine propagators (automatically
        disabled when ``motion_active=True``).
    enable_readout_fusion : bool
        Fuse contiguous constant-gradient, constant-dwell ADC intervals into
        ``OP_READOUT_TRAIN`` (automatically disabled when ``motion_active=True``).
    max_prop_slots : int
        Maximum number of cached RF propagator slots per spin.
    min_prop_occurrences : int
        Minimum repetitions required before building a 4-column affine propagator.
    min_readout_train : int
        Minimum contiguous constant ADC steps to fuse into ``OP_READOUT_TRAIN``.
    motion_active : bool
        Must be True when spins move between intervals (diffusion/perfusion).
        Disables static-position assumptions (RF propagator caching and readout
        phasor fusion).
    """
    if motion_active:
        enable_rf_propagator = False
        enable_readout_fusion = False

    n = compiled.n_intervals
    dt = compiled.dt_s
    rf = compiled.rf_hz
    grad = compiled.gradient_hz_per_m
    interval_end_s = np.asarray(compiled.interval_end_s, dtype=np.float64)
    interval_start_s = (
        np.concatenate(([0.0], interval_end_s[:-1]))
        if interval_end_s.size
        else np.zeros(0, dtype=np.float64)
    )

    crushes, adcs, checkpoints = _build_boundary_maps(compiled, ideal_crush)

    # First pass: locate all contiguous RF blocks (no interior boundary actions)
    # and identify which distinct RF shapes repeat frequently enough to cache.
    rf_blocks: Dict[int, int] = {}  # start_interval -> end_interval
    rf_key_of_block: Dict[int, int] = {}
    rf_ref_of_key: Dict[int, np.ndarray] = {}
    rf_key_counts: Dict[int, int] = {}

    if enable_rf_propagator and max_prop_slots > 0 and n > 0:
        buckets: Dict[bytes, List[Tuple[int, np.ndarray]]] = {}
        next_key = 0
        i = 0
        while i < n:
            if rf[i] == 0.0:
                i += 1
                continue
            start = i
            while i < n and rf[i] != 0.0:
                state_after = i + 1
                i += 1
                # Stop at any boundary action (only the end of a block may have actions)
                if (
                    state_after in crushes
                    or state_after in adcs
                    or state_after in checkpoints
                ):
                    break
            end = i
            length = end - start
            rf_blocks[start] = end
            if length < 4:
                continue
            rf_slice = rf[start:end]
            energy = float(
                np.sum(rf_slice.real * rf_slice.real + rf_slice.imag * rf_slice.imag)
            )
            bucket_id = b"".join(
                (
                    np.int64(length).tobytes(),
                    np.float64(float(f"{energy:.9e}")).tobytes(),
                    np.round(dt[start:end], 13).tobytes(),
                    np.round(grad[start:end], 6).tobytes(),
                )
            )
            candidates = buckets.setdefault(bucket_id, [])
            matched_key = None
            for key, ref_rf in candidates:
                if _match_rf_phasor(rf_slice, ref_rf) is not None:
                    matched_key = key
                    break
            if matched_key is None:
                matched_key = next_key
                next_key += 1
                candidates.append((matched_key, rf_slice))
                rf_ref_of_key[matched_key] = rf_slice
            rf_key_of_block[start] = matched_key
            rf_key_counts[matched_key] = rf_key_counts.get(matched_key, 0) + 1

    # Assign propagator slots to the top-K most frequent qualifying RF keys
    # (weighted by total RF intervals saved = (count - 4) * block_length).
    slot_of_key: Dict[int, int] = {}
    if rf_key_counts:
        # Compute savings per key
        key_length: Dict[int, int] = {}
        for start, key in rf_key_of_block.items():
            key_length[key] = rf_blocks[start] - start
        eligible_keys = [
            key for key, cnt in rf_key_counts.items() if cnt >= min_prop_occurrences
        ]
        eligible_keys.sort(
            key=lambda k: (rf_key_counts[k] - 4) * key_length[k], reverse=True
        )
        for slot, key in enumerate(eligible_keys[:max_prop_slots]):
            slot_of_key[key] = slot

    ops_list: List[tuple] = []
    op_t_start_list: List[float] = []
    rf_steps_list: List[tuple] = []
    built_slots: set[int] = set()
    n_readout_trains = 0
    n_rf_prop_builds = 0
    n_rf_prop_applies = 0
    n_rf_blocks_direct = 0

    def emit_boundary(state_idx: int) -> None:
        # Exact boundary order: crusher -> ADC(s) -> checkpoint(s)
        t_boundary = 0.0 if state_idx == 0 else float(interval_end_s[state_idx - 1])
        if state_idx in crushes:
            ops_list.append((OP_CRUSH, 0, 0, 0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0))
            op_t_start_list.append(t_boundary)
        if state_idx in adcs:
            for adc_idx in adcs[state_idx]:
                ops_list.append((OP_ADC, 1, adc_idx, 0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0))
                op_t_start_list.append(t_boundary)
        if state_idx in checkpoints:
            for ckpt_idx in checkpoints[state_idx]:
                ops_list.append(
                    (OP_CHECKPOINT, 1, ckpt_idx, 0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
                )
                op_t_start_list.append(t_boundary)

    # State 0 actions (before any interval)
    emit_boundary(0)

    i = 0
    while i < n:
        if rf[i] != 0.0:
            # Contiguous RF block without interior actions
            if i in rf_blocks:
                end = rf_blocks[i]
            else:
                end = i
                while end < n and rf[end] != 0.0:
                    state_after = end + 1
                    end += 1
                    if (
                        state_after in crushes
                        or state_after in adcs
                        or state_after in checkpoints
                    ):
                        break
            count = end - i
            key = rf_key_of_block.get(i)
            slot = slot_of_key.get(key) if key is not None else None
            if slot is not None:
                ref_rf = rf_ref_of_key[key]
                if slot not in built_slots:
                    rf_base = len(rf_steps_list)
                    for j in range(i, end):
                        rf_steps_list.append(
                            (
                                float(dt[j]),
                                float(ref_rf[j - i].real),
                                float(ref_rf[j - i].imag),
                                float(grad[j, 0]),
                                float(grad[j, 1]),
                                float(grad[j, 2]),
                            )
                        )
                    ops_list.append(
                        (
                            OP_RF_PROP_BUILD,
                            count,
                            rf_base,
                            slot,
                            0.0,
                            0.0,
                            0.0,
                            0.0,
                            0.0,
                            0.0,
                        )
                    )
                    op_t_start_list.append(float(interval_start_s[i]))
                    built_slots.add(slot)
                    n_rf_prop_builds += 1
                phasor = _match_rf_phasor(rf[i:end], ref_rf)
                assert phasor is not None
                # Match dynamic_spin_major.c convention: R_z(phi) A R_z(-phi)
                # with (cos, sin) = (phasor.real, -phasor.imag) for rf = phasor * ref.
                # Note: rotating transverse input by -phi means (c, +s) in
                # ix = mx*c + my*s, iy = -mx*s + my*c; with Bloch sign convention
                # rotx = -2pi*Re(rf)*dt, roty = +2pi*Im(rf)*dt, an RF phase
                # advance by +alpha corresponds to z-rotation by -alpha!
                # Therefore (p0, p1) = (phasor.real, -phasor.imag).
                ops_list.append(
                    (
                        OP_RF_PROP_APPLY,
                        count,
                        0,
                        slot,
                        0.0,
                        0.0,
                        0.0,
                        0.0,
                        float(phasor.real),
                        float(-phasor.imag),
                    )
                )
                op_t_start_list.append(float(interval_start_s[i]))
                n_rf_prop_applies += 1
            else:
                rf_base = len(rf_steps_list)
                for j in range(i, end):
                    rf_steps_list.append(
                        (
                            float(dt[j]),
                            float(rf[j].real),
                            float(rf[j].imag),
                            float(grad[j, 0]),
                            float(grad[j, 1]),
                            float(grad[j, 2]),
                        )
                    )
                ops_list.append(
                    (OP_RF_BLOCK, count, rf_base, 0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
                )
                op_t_start_list.append(float(interval_start_s[i]))
                n_rf_blocks_direct += 1
            emit_boundary(end)
            i = end
            continue

        # RF-free interval: check if it starts a constant-gradient, constant-dt ADC train
        if enable_readout_fusion:
            state_after = i + 1
            adc_list = adcs.get(state_after)
            if (
                adc_list is not None
                and len(adc_list) == 1
                and state_after not in crushes
                and state_after not in checkpoints
            ):
                dt0 = float(dt[i])
                gx0 = float(grad[i, 0])
                gy0 = float(grad[i, 1])
                gz0 = float(grad[i, 2])
                adc0 = adc_list[0]
                dt_tol = 1e-11 * max(1.0, abs(dt0))
                g_tol_x = 1e-9 * max(1.0, abs(gx0))
                g_tol_y = 1e-9 * max(1.0, abs(gy0))
                g_tol_z = 1e-9 * max(1.0, abs(gz0))

                j = i + 1
                while j < n and rf[j] == 0.0:
                    st_j = j + 1
                    adc_j = adcs.get(st_j)
                    if (
                        adc_j is None
                        or len(adc_j) != 1
                        or adc_j[0] != adc0 + (j - i)
                        or st_j in crushes
                        or abs(float(dt[j]) - dt0) > dt_tol
                        or abs(float(grad[j, 0]) - gx0) > g_tol_x
                        or abs(float(grad[j, 1]) - gy0) > g_tol_y
                        or abs(float(grad[j, 2]) - gz0) > g_tol_z
                    ):
                        break
                    j += 1
                    # A checkpoint at the very end of the train is allowed and
                    # emitted right after the train, so stop extending here.
                    if st_j in checkpoints:
                        break
                run_len = j - i
                if run_len >= min_readout_train:
                    ops_list.append(
                        (
                            OP_READOUT_TRAIN,
                            run_len,
                            adc0,
                            0,
                            dt0,
                            gx0,
                            gy0,
                            gz0,
                            0.0,
                            0.0,
                        )
                    )
                    op_t_start_list.append(float(interval_start_s[i]))
                    n_readout_trains += 1
                    # ADCs for states (i+1)..j were emitted inside OP_READOUT_TRAIN;
                    # only emit any trailing checkpoint at state j.
                    if j in checkpoints:
                        t_ckpt = float(interval_end_s[j - 1])
                        for ckpt_idx in checkpoints[j]:
                            ops_list.append(
                                (
                                    OP_CHECKPOINT,
                                    1,
                                    ckpt_idx,
                                    0,
                                    0.0,
                                    0.0,
                                    0.0,
                                    0.0,
                                    0.0,
                                    0.0,
                                )
                            )
                            op_t_start_list.append(t_ckpt)
                    i = j
                    continue

        # Ordinary single RF-free step
        ops_list.append(
            (
                OP_FREE,
                1,
                0,
                0,
                float(dt[i]),
                float(grad[i, 0]),
                float(grad[i, 1]),
                float(grad[i, 2]),
                0.0,
                0.0,
            )
        )
        op_t_start_list.append(float(interval_start_s[i]))
        emit_boundary(i + 1)
        i += 1

    ops_arr = np.array(ops_list, dtype=BLOCH_OP_DTYPE)
    rf_arr = np.array(rf_steps_list, dtype=BLOCH_RF_STEP_DTYPE)
    op_t_start_arr = np.array(op_t_start_list, dtype=np.float64)
    return SequenceBytecode(
        ops=ops_arr,
        rf_steps=rf_arr,
        n_prop_slots=len(built_slots),
        n_intervals_source=n,
        n_adc=int(compiled.adc_times_s.size),
        n_checkpoints=int(compiled.checkpoint_times_s.size),
        n_readout_trains=n_readout_trains,
        n_rf_prop_builds=n_rf_prop_builds,
        n_rf_prop_applies=n_rf_prop_applies,
        n_rf_blocks_direct=n_rf_blocks_direct,
        op_t_start_s=op_t_start_arr,
    )
