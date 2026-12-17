"""Fast bytecode sequence runner for ``cpu_fast`` (SIMD/Accelerate) and ``metal`` (Apple GPU)."""

from __future__ import annotations

from time import perf_counter
import warnings

import numpy as np

from ..kernel_capabilities import KernelFallbackWarning
from ..static_spin_major import StaticComponentOutput
from .bytecode import (
    PRECISION_NAME_TO_CODE,
    compile_bytecode,
)
from .spin_sampling import phantom_voxel_basis_m

# Max spins per backend call when progress/cancel is requested or memory is bounded.
_DEFAULT_CHUNK_SPINS_INTERACTIVE = 262_144
_DEFAULT_MAX_CHUNK_SPINS = 4_194_304


def _resolve_precision(backend: str, precision: str | None) -> tuple[str, int]:
    if precision is None:
        # Metal defaults to mixed_ds (double-single phase + accurate small-x T1,
        # passing 5-volume bSSFP with ~14% overhead vs raw FP32).
        # CPU fast defaults to fast_fp32 for maximum SIMD throughput.
        name = "mixed_ds" if backend == "metal" else "fast_fp32"
    else:
        name = str(precision).strip().lower()
    if name not in PRECISION_NAME_TO_CODE:
        accepted = ", ".join(repr(k) for k in PRECISION_NAME_TO_CODE)
        raise ValueError(f"precision must be one of {accepted}, got {precision!r}")
    return name, PRECISION_NAME_TO_CODE[name]


def _load_backend(requested: str):
    """Return (actual_backend, runner_fn, device_info_dict, fallback_reason)."""
    if requested == "metal":
        try:
            from ..metal_backend_cy import (
                is_metal_available,
                metal_device_info,
                run_metal_bytecode,
            )

            if is_metal_available():
                return "metal", run_metal_bytecode, metal_device_info() or {}, None
            metal_reason = "no Apple Metal GPU device detected"
        except (ImportError, OSError) as exc:
            metal_reason = f"Metal extension is unavailable: {exc}"
        # Fall back cleanly to cpu_fast if available
        try:
            from ..fast_cpu_cy import run_fast_cpu_bytecode

            warnings.warn(
                f"Metal sequence backend unavailable ({metal_reason}); "
                "falling back to cpu_fast backend",
                KernelFallbackWarning,
                stacklevel=3,
            )
            return "cpu_fast", run_fast_cpu_bytecode, {}, metal_reason
        except (ImportError, OSError) as exc2:
            raise RuntimeError(
                f"neither Metal ({metal_reason}) nor cpu_fast ({exc2}) backend is available"
            ) from exc2

    if requested == "cpu_fast":
        try:
            from ..fast_cpu_cy import run_fast_cpu_bytecode

            return "cpu_fast", run_fast_cpu_bytecode, {}, None
        except (ImportError, OSError) as exc:
            raise RuntimeError(f"cpu_fast extension is unavailable: {exc}") from exc

    raise ValueError(f"unsupported fast sequence backend: {requested!r}")


def run_fast_sequence_backend(
    compiled,
    phantom,
    props: dict,
    *,
    backend: str,
    precision: str | None = None,
    signal_weighting: str = "voxel",
    equilibrium_active: np.ndarray | None = None,
    sampling=None,
    spoiler_mode: str = "ideal",
    checkpoint_dtype=np.float64,
    num_threads: int = 1,
    sequence_compile_s: float = 0.0,
    progress_callback=None,
    preview_callback=None,
    cancel_callback=None,
    status_callback=None,
    enable_rf_propagator: bool = True,
    enable_readout_fusion: bool = True,
):
    """Run a compiled static sequence on ``cpu_fast`` or ``metal``.

    Returns ``(StaticComponentOutput, metadata_dict)``.
    """
    actual_backend, runner_fn, device_info, fallback_reason = _load_backend(backend)
    precision_name, precision_code = _resolve_precision(actual_backend, precision)

    bc_started = perf_counter()
    bytecode = compile_bytecode(
        compiled,
        ideal_crush=(spoiler_mode == "ideal"),
        enable_rf_propagator=enable_rf_propagator,
        enable_readout_fusion=enable_readout_fusion,
    )
    bytecode_compile_s = perf_counter() - bc_started

    n_active = int(props["indices"].size)
    n_adc = int(compiled.adc_times_s.size)
    n_checkpoints = int(compiled.checkpoint_times_s.size)
    n_rx_coils = int(props["rx_sensitivities"].shape[0])
    spins_per_voxel = 1 if sampling is None else int(sampling.spins_per_voxel)
    sampling_enabled = bool(sampling is not None and sampling.enabled)
    checkpoint_dtype = np.dtype(checkpoint_dtype)

    positions = np.ascontiguousarray(props["positions"], dtype=np.float64)
    r1_all = np.ascontiguousarray(1.0 / props["t1"], dtype=np.float64)
    r2_all = np.ascontiguousarray(1.0 / props["t2"], dtype=np.float64)
    df_all = np.ascontiguousarray(props["df"], dtype=np.float64)
    pd_all = np.ascontiguousarray(props["pd"], dtype=np.float64)
    if signal_weighting == "voxel_volume":
        pd_all = pd_all * float(phantom.voxel_volume_m3)
    tx_all = np.ascontiguousarray(props["tx_sensitivity"], dtype=np.complex128)
    has_spatial_tx = not bool(np.all(tx_all == 1.0))
    rx_all = np.ascontiguousarray(props["rx_sensitivities"], dtype=np.complex128)
    m0_all = np.ascontiguousarray(props["m0"], dtype=np.float64)

    demod_re = np.ascontiguousarray(compiled.adc_demodulation.real, dtype=np.float64)
    demod_im = np.ascontiguousarray(compiled.adc_demodulation.imag, dtype=np.float64)

    voxel_basis_m = None
    subvoxel_offsets_m = None
    subvoxel_weights = None
    active_voxel_indices = np.asarray(props["indices"], dtype=np.int64)
    if sampling_enabled:
        voxel_basis_m = phantom_voxel_basis_m(phantom)
        subvoxel_offsets_m, subvoxel_weights = sampling.offsets_m(voxel_basis_m)

    # Determine parent-voxel chunking for progress/cancel responsiveness and
    # bounded working memory on multi-million-spin runs.
    interactive = progress_callback is not None or preview_callback is not None
    max_spins_per_chunk = (
        _DEFAULT_CHUNK_SPINS_INTERACTIVE if interactive else _DEFAULT_MAX_CHUNK_SPINS
    )
    chunk_voxels = max(1, max_spins_per_chunk // max(1, spins_per_voxel))
    chunk_voxels = min(chunk_voxels, n_active)

    coil_signal = np.zeros((n_rx_coils, n_adc), dtype=np.complex128)
    final_active = np.empty((n_active, 3), dtype=np.float64)
    checkpoints_active = np.empty((n_checkpoints, n_active, 3), dtype=checkpoint_dtype)

    if status_callback is not None:
        dev_label = (
            f"Apple Metal ({device_info.get('device_name', 'GPU')})"
            if actual_backend == "metal"
            else f"Fast CPU ({num_threads} thread(s))"
        )
        status_callback(
            f"Running {bytecode.n_ops:,} bytecode ops across "
            f"{n_active * spins_per_voxel:,} spins on {dev_label} [{precision_name}]…"
        )
    if progress_callback is not None:
        progress_callback(0, n_active)

    kernel_total_s = 0.0
    gpu_total_s = 0.0
    chunks_executed = 0

    for start in range(0, n_active, chunk_voxels):
        if cancel_callback is not None and cancel_callback():
            raise RuntimeError("sequence simulation cancelled")
        end = min(n_active, start + chunk_voxels)
        parent_count = end - start

        if sampling_enabled:
            if sampling.varies_per_voxel:
                chunk_offsets_m = sampling.voxel_offsets_m(
                    voxel_basis_m, active_voxel_indices[start:end]
                )
            else:
                chunk_offsets_m = np.tile(subvoxel_offsets_m, (parent_count, 1))
            c_pos = (
                np.repeat(positions[start:end], spins_per_voxel, axis=0)
                + chunk_offsets_m
            )
            c_r1 = np.repeat(r1_all[start:end], spins_per_voxel)
            c_r2 = np.repeat(r2_all[start:end], spins_per_voxel)
            c_df = np.repeat(df_all[start:end], spins_per_voxel)
            c_pd = np.repeat(pd_all[start:end], spins_per_voxel) * np.tile(
                subvoxel_weights, parent_count
            )
            c_tx = (
                np.repeat(tx_all[start:end], spins_per_voxel)
                if has_spatial_tx
                else None
            )
            c_rx = np.repeat(rx_all[:, start:end], spins_per_voxel, axis=1)
            c_m0 = np.repeat(m0_all[start:end], spins_per_voxel, axis=0)
            c_eq = (
                None
                if equilibrium_active is None
                else np.repeat(equilibrium_active[start:end], spins_per_voxel)
            )
        else:
            c_pos = positions[start:end]
            c_r1 = r1_all[start:end]
            c_r2 = r2_all[start:end]
            c_df = df_all[start:end]
            c_pd = pd_all[start:end]
            c_tx = tx_all[start:end] if has_spatial_tx else None
            c_rx = rx_all[:, start:end]
            c_m0 = m0_all[start:end]
            c_eq = None if equilibrium_active is None else equilibrium_active[start:end]

        n_chunk_spins = int(c_pos.shape[0])
        px = np.ascontiguousarray(c_pos[:, 0], dtype=np.float64)
        py = np.ascontiguousarray(c_pos[:, 1], dtype=np.float64)
        pz = np.ascontiguousarray(c_pos[:, 2], dtype=np.float64)
        r1 = np.ascontiguousarray(c_r1, dtype=np.float64)
        r2 = np.ascontiguousarray(c_r2, dtype=np.float64)
        df = np.ascontiguousarray(c_df, dtype=np.float64)
        pd = np.ascontiguousarray(c_pd, dtype=np.float64)
        tx_re = (
            np.ascontiguousarray(c_tx.real, dtype=np.float64)
            if c_tx is not None
            else None
        )
        tx_im = (
            np.ascontiguousarray(c_tx.imag, dtype=np.float64)
            if c_tx is not None
            else None
        )
        rx_re = np.ascontiguousarray(c_rx.real, dtype=np.float64)
        rx_im = np.ascontiguousarray(c_rx.imag, dtype=np.float64)
        mx = np.ascontiguousarray(c_m0[:, 0], dtype=np.float64)
        my = np.ascontiguousarray(c_m0[:, 1], dtype=np.float64)
        mz = np.ascontiguousarray(c_m0[:, 2], dtype=np.float64)

        sig_re = np.zeros((n_rx_coils, n_adc), dtype=np.float64)
        sig_im = np.zeros((n_rx_coils, n_adc), dtype=np.float64)
        if n_checkpoints > 0:
            ckpt_mx = np.empty((n_checkpoints, n_chunk_spins), dtype=np.float64)
            ckpt_my = np.empty((n_checkpoints, n_chunk_spins), dtype=np.float64)
            ckpt_mz = np.empty((n_checkpoints, n_chunk_spins), dtype=np.float64)
        else:
            ckpt_mx = ckpt_my = ckpt_mz = None

        k_started = perf_counter()
        if actual_backend == "metal":
            gpu_s = runner_fn(
                px,
                py,
                pz,
                r1,
                r2,
                df,
                pd,
                c_eq,
                tx_re,
                tx_im,
                rx_re,
                rx_im,
                mx,
                my,
                mz,
                bytecode.ops,
                bytecode.rf_steps,
                bytecode.n_prop_slots,
                demod_re,
                demod_im,
                sig_re,
                sig_im,
                ckpt_mx,
                ckpt_my,
                ckpt_mz,
                precision_code,
            )
            gpu_total_s += float(gpu_s)
        else:
            runner_fn(
                px,
                py,
                pz,
                r1,
                r2,
                df,
                pd,
                c_eq,
                tx_re,
                tx_im,
                rx_re,
                rx_im,
                mx,
                my,
                mz,
                bytecode.ops,
                bytecode.rf_steps,
                bytecode.n_prop_slots,
                demod_re,
                demod_im,
                sig_re,
                sig_im,
                ckpt_mx,
                ckpt_my,
                ckpt_mz,
                precision_code,
                max(1, int(num_threads)),
            )
        kernel_total_s += perf_counter() - k_started
        chunks_executed += 1

        coil_signal += sig_re + 1j * sig_im
        chunk_final = np.column_stack((mx, my, mz))
        if sampling_enabled:
            final_active[start:end] = np.einsum(
                "s,vsd->vd",
                subvoxel_weights,
                chunk_final.reshape(parent_count, spins_per_voxel, 3),
                optimize=True,
            )
            if n_checkpoints > 0:
                chunk_ck = np.stack((ckpt_mx, ckpt_my, ckpt_mz), axis=-1)
                checkpoints_active[:, start:end] = np.einsum(
                    "s,cvsd->cvd",
                    subvoxel_weights,
                    chunk_ck.reshape(n_checkpoints, parent_count, spins_per_voxel, 3),
                    optimize=True,
                ).astype(checkpoint_dtype, copy=False)
        else:
            final_active[start:end] = chunk_final
            if n_checkpoints > 0:
                checkpoints_active[:, start:end] = np.stack(
                    (ckpt_mx, ckpt_my, ckpt_mz), axis=-1
                ).astype(checkpoint_dtype, copy=False)

        if progress_callback is not None:
            progress_callback(end, n_active)
        if preview_callback is not None:
            partial = coil_signal[0] if n_rx_coils == 1 else coil_signal
            preview_callback(end / n_active, np.array(partial, copy=True))

    output = StaticComponentOutput(
        signal=coil_signal,
        final_active=final_active,
        checkpoints_active=checkpoints_active,
    )
    numerical_contract = "mixed-ds" if precision_name == "mixed_ds" else "fast-fp32"
    metadata = {
        "sequence_kernel": actual_backend,
        "native_sequence_kernel": actual_backend,
        "precision_mode": precision_name,
        "numerical_contract": numerical_contract,
        "sequence_compile_s": float(sequence_compile_s),
        "bytecode_compile_s": float(bytecode_compile_s),
        "fast_kernel_s": float(kernel_total_s),
        "fast_chunks": int(chunks_executed),
        **bytecode.to_metadata(),
    }
    if actual_backend == "metal":
        metadata["metal_gpu_s"] = float(gpu_total_s)
        metadata["metal_device"] = device_info
    if fallback_reason is not None:
        metadata["fast_backend_fallback_reason"] = fallback_reason
    return output, metadata
