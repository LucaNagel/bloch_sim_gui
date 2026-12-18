"""Analytical RF-discretization aliasing detection and time-step protection.

Piecewise-constant compilation of RF pulses with step ``dt_eff`` (and symmetric
Strang splitting ``dt/2 - RF - dt/2``) replicates the RF excitation profile
periodically in frequency every ``f_s = 1 / dt_eff`` (with a 180-degree phase
inversion on the first +/-1 replicas). When a slice-select gradient and/or
off-resonance spreads active spins beyond ``f_s`` from the RF passband, a ghost
slice excites spins inside the phantom and corrupts 2D/3D imaging (for example,
cancelling the center of a 2D slice when a ghost slice lands in the mouse head
and tail).

This module performs a fast (< 1 ms) analytical check over the active phantom
bounding box (optionally expanded by active motion such as breathing or
vascular geometry) and can automatically refine ``simulation_timestep_s`` with
a configurable safety margin.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Optional
import warnings

import numpy as np

from .compiler import SequenceCompiler
from .model import SequenceProgram

DEFAULT_RF_ALIASING_SAFETY_FACTOR = 1.25
DEFAULT_RF_CARRIER_MAX_CYCLES_PER_STEP = 0.2
DEFAULT_RF_ALIASING_POLICY = "auto"
VALID_RF_ALIASING_POLICIES = ("auto", "warn", "ignore")
_MIN_REFINED_TIMESTEP_S = 1e-7  # 0.1 us (matches GUI minimum)


class RFAliasingWarning(UserWarning):
    """Warning emitted when an RF simulation time step risks discretization aliasing."""


@dataclass(frozen=True)
class RFAliasingReport:
    """Result of the analytical RF-discretization aliasing analysis."""

    has_aliasing: bool
    aliasing_inside_phantom: bool
    carrier_undersampled: bool
    policy: str
    was_refined: bool
    requested_timestep_s: Optional[float]
    recommended_timestep_s: Optional[float]
    effective_timestep_s: Optional[float]
    safety_factor: float
    max_relative_freq_hz: float
    critical_sampling_freq_hz: float
    sampling_freq_hz: float
    rf_half_bandwidth_hz: float
    worst_gradient_hz_per_m: float
    min_alias_distance_m: Optional[float]
    phantom_max_distance_m: Optional[float]
    worst_rf_event_index: Optional[int]
    checked_rf_events: int
    summary: str

    def to_metadata(self) -> dict:
        return {
            "has_aliasing": bool(self.has_aliasing),
            "aliasing_inside_phantom": bool(self.aliasing_inside_phantom),
            "carrier_undersampled": bool(self.carrier_undersampled),
            "policy": str(self.policy),
            "was_refined": bool(self.was_refined),
            "requested_timestep_s": (
                None
                if self.requested_timestep_s is None
                else float(self.requested_timestep_s)
            ),
            "recommended_timestep_s": (
                None
                if self.recommended_timestep_s is None
                else float(self.recommended_timestep_s)
            ),
            "effective_timestep_s": (
                None
                if self.effective_timestep_s is None
                else float(self.effective_timestep_s)
            ),
            "safety_factor": float(self.safety_factor),
            "max_relative_freq_hz": float(self.max_relative_freq_hz),
            "critical_sampling_freq_hz": float(self.critical_sampling_freq_hz),
            "sampling_freq_hz": float(self.sampling_freq_hz),
            "rf_half_bandwidth_hz": float(self.rf_half_bandwidth_hz),
            "worst_gradient_hz_per_m": float(self.worst_gradient_hz_per_m),
            "min_alias_distance_m": (
                None
                if self.min_alias_distance_m is None
                else float(self.min_alias_distance_m)
            ),
            "phantom_max_distance_m": (
                None
                if self.phantom_max_distance_m is None
                else float(self.phantom_max_distance_m)
            ),
            "worst_rf_event_index": (
                None
                if self.worst_rf_event_index is None
                else int(self.worst_rf_event_index)
            ),
            "checked_rf_events": int(self.checked_rf_events),
            "summary": str(self.summary),
        }


def _phantom_spatial_bounds_m(
    phantom, motion=None
) -> tuple[np.ndarray, np.ndarray] | None:
    """Return axis-aligned ``(r_min_m, r_max_m)`` covering all active spins."""
    if phantom is None:
        return None

    r_min = None
    r_max = None

    positions = getattr(phantom, "positions", None)
    if positions is not None:
        pos = np.asarray(positions, dtype=np.float64).reshape(-1, 3)
        mask = None
        if hasattr(phantom, "mask"):
            raw_mask = getattr(phantom, "mask", None)
            if raw_mask is not None:
                mask = np.asarray(raw_mask, dtype=bool).ravel()
        elif hasattr(phantom, "get_total_concentration"):
            try:
                mask = (
                    np.asarray(
                        phantom.get_total_concentration(), dtype=np.float64
                    ).ravel()
                    > 0.0
                )
            except Exception:
                mask = None
        elif hasattr(phantom, "pd_map"):
            raw_pd = getattr(phantom, "pd_map", None)
            if raw_pd is not None:
                mask = np.asarray(raw_pd, dtype=np.float64).ravel() > 0.0

        if mask is not None and mask.size == pos.shape[0] and np.any(mask):
            active_pos = pos[mask]
        else:
            active_pos = pos

        if active_pos.size > 0 and np.all(np.isfinite(active_pos)):
            r_min = np.min(active_pos, axis=0)
            r_max = np.max(active_pos, axis=0)
            if not getattr(phantom, "has_explicit_positions", False):
                shape = getattr(phantom, "shape", None)
                fov = getattr(phantom, "fov", None)
                if shape is not None and fov is not None:
                    pad = np.zeros(3, dtype=np.float64)
                    for ax in range(min(3, len(shape), len(fov))):
                        if int(shape[ax]) > 0 and float(fov[ax]) > 0.0:
                            pad[ax] = 0.5 * float(fov[ax]) / float(shape[ax])
                    r_min = r_min - pad
                    r_max = r_max + pad

    if r_min is None:
        fov = getattr(phantom, "fov", None)
        if fov is not None:
            half = np.zeros(3, dtype=np.float64)
            for ax, val in enumerate(np.ravel(fov)[:3]):
                if np.isfinite(val) and float(val) > 0.0:
                    half[ax] = 0.5 * float(val)
            r_min = -half
            r_max = half

    if r_min is None or r_max is None:
        return None

    # Expand bounds for active motion (breathing amplitude, vascular geometry)
    eff_motion = motion if motion is not None else getattr(phantom, "motion", None)
    if eff_motion is None and hasattr(phantom, "config"):
        if getattr(
            phantom.config, "transport_mode", "delayed_source"
        ) == "lagrangian" and hasattr(phantom, "build_breathing_motion"):
            try:
                eff_motion = phantom.build_breathing_motion()
            except Exception:
                eff_motion = None
    if eff_motion is not None:
        try:
            from ..motion import coerce_motion

            comp = coerce_motion(eff_motion)
        except Exception:
            comp = None
        if comp is not None:
            if comp.breathing is not None:
                amp = np.abs(np.asarray(comp.breathing.amplitude_m, dtype=np.float64))
                r_min = r_min - amp
                r_max = r_max + amp
            if comp.vascular is not None and comp.vascular.seg_p0.size > 0:
                seg_p0 = np.asarray(comp.vascular.seg_p0, dtype=np.float64)
                max_rad = (
                    float(np.max(comp.vascular.edge_radius_m))
                    if comp.vascular.edge_radius_m.size > 0
                    else 0.0
                )
                r_min = np.minimum(r_min, np.min(seg_p0, axis=0) - max_rad)
                r_max = np.maximum(r_max, np.max(seg_p0, axis=0) + max_rad)

    return r_min, r_max


def _phantom_static_freq_bounds_hz(
    phantom,
    *,
    field_strength_t: float | None = None,
    nucleus: str | None = None,
    sequence_reference_ppm: float | None = None,
) -> tuple[float, float]:
    """Return ``(df_min_hz, df_max_hz)`` of static off-resonance across active spins."""
    if phantom is None:
        return 0.0, 0.0

    # DynamicSpectralPhantom (or MousePerfusionPhantom)
    if hasattr(phantom, "pools") and hasattr(phantom, "b0_offset_hz"):
        try:
            from ..units import ppm_to_hz

            field = (
                float(phantom.field_strength)
                if field_strength_t is None
                else float(field_strength_t)
            )
            eff_nuc = str(phantom.nucleus) if nucleus is None else str(nucleus)
            ref_ppm = (
                float(phantom.spectral_reference_ppm)
                if sequence_reference_ppm is None
                else float(sequence_reference_ppm)
            )
            b0 = np.asarray(phantom.b0_offset_hz(field, eff_nuc), dtype=np.float64)
            mask = getattr(phantom, "mask", None)
            if mask is not None and np.any(mask):
                b0_active = b0[np.asarray(mask, dtype=bool)]
            else:
                b0_active = b0.ravel()
            b0_min = float(np.min(b0_active)) if b0_active.size else 0.0
            b0_max = float(np.max(b0_active)) if b0_active.size else 0.0
            ref_shift = float(
                ppm_to_hz(phantom.spectral_reference_ppm - ref_ppm, field, eff_nuc)
            )
            pool_offsets = [
                float(pool.get_frequency_offset(field, eff_nuc)) + ref_shift
                for pool in phantom.pools
            ]
            lo = b0_min + (min(pool_offsets) if pool_offsets else 0.0)
            hi = b0_max + (max(pool_offsets) if pool_offsets else 0.0)
            pool_shifts = (
                phantom.pool_shift_offsets_hz(field, eff_nuc)
                if hasattr(phantom, "pool_shift_offsets_hz")
                else None
            )
            if pool_shifts is not None:
                ps = np.asarray(pool_shifts, dtype=np.float64)
                if ps.size > 0 and np.all(np.isfinite(ps)):
                    lo += float(np.min(ps))
                    hi += float(np.max(ps))
            if np.isfinite(lo) and np.isfinite(hi):
                return lo, hi
        except Exception:
            pass

    # SpectralPhantom
    if hasattr(phantom, "peaks") and hasattr(phantom, "b0_map"):
        try:
            from ..units import ppm_to_hz

            field = (
                float(phantom.field_strength)
                if field_strength_t is None
                else float(field_strength_t)
            )
            eff_nuc = str(phantom.nucleus) if nucleus is None else str(nucleus)
            ref_ppm = (
                float(phantom.spectral_reference_ppm)
                if sequence_reference_ppm is None
                else float(sequence_reference_ppm)
            )
            b0 = np.asarray(phantom.b0_map, dtype=np.float64)
            mask = phantom.get_total_concentration() > 0
            b0_act = b0[mask] if np.any(mask) else b0.ravel()
            b0_min = float(np.min(b0_act)) if b0_act.size else 0.0
            b0_max = float(np.max(b0_act)) if b0_act.size else 0.0
            ref_shift = float(
                ppm_to_hz(phantom.spectral_reference_ppm - ref_ppm, field, eff_nuc)
            )
            offsets = [
                float(peak.get_frequency_offset(field, eff_nuc)) + ref_shift
                for peak in phantom.peaks
            ]
            lo = b0_min + (min(offsets) if offsets else 0.0)
            hi = b0_max + (max(offsets) if offsets else 0.0)
            if np.isfinite(lo) and np.isfinite(hi):
                return lo, hi
        except Exception:
            pass

    # Static Phantom
    df_map = getattr(phantom, "effective_df_map", None)
    if df_map is None:
        df_map = getattr(phantom, "df_map", None)
    if df_map is not None:
        arr = np.asarray(df_map, dtype=np.float64)
        pd_map = getattr(phantom, "pd_map", None)
        if pd_map is not None:
            mask = np.asarray(pd_map, dtype=np.float64) > 0
            if mask.shape == arr.shape and np.any(mask):
                arr = arr[mask]
        arr = arr[np.isfinite(arr)]
        if arr.size > 0:
            return float(np.min(arr)), float(np.max(arr))

    return 0.0, 0.0


def _rf_spectral_support_hz(
    samples_hz: np.ndarray, raster_s: float, cache: dict
) -> tuple[float, float]:
    """Return ``(f_lo_hz, f_hi_hz)`` of the RF envelope spectrum (10% threshold)."""
    n = int(samples_hz.size)
    if n <= 1:
        return 0.0, 0.0
    key = (samples_hz.tobytes(), float(raster_s))
    cached = cache.get(key)
    if cached is not None:
        return cached
    peak_time = float(np.max(np.abs(samples_hz)))
    if peak_time <= 0.0:
        cache[key] = (0.0, 0.0)
        return 0.0, 0.0
    n_fft = min(4096, max(256, 1 << int(np.ceil(np.log2(4 * n)))))
    spec = np.abs(np.fft.fft(samples_hz, n=n_fft))
    peak = float(np.max(spec))
    if peak <= 0.0:
        cache[key] = (0.0, 0.0)
        return 0.0, 0.0
    freqs = np.fft.fftfreq(n_fft, d=float(raster_s))
    above = freqs[spec >= 0.10 * peak]
    if above.size == 0:
        res = (0.0, 0.0)
    else:
        res = (float(np.min(above)), float(np.max(above)))
    cache[key] = res
    return res


def _snap_safe_timestep_s(
    dt_limit_s: float,
    *,
    raster_s: float,
    pulse_duration_s: float,
    requested_dt_s: Optional[float],
) -> float:
    """Snap a maximum safe RF timestep down to a clean, uniform compiler step."""
    limit = float(dt_limit_s)
    if requested_dt_s is not None:
        limit = min(limit, float(requested_dt_s))
    if not np.isfinite(limit) or limit <= 0.0:
        return _MIN_REFINED_TIMESTEP_S
    limit = max(limit, _MIN_REFINED_TIMESTEP_S)

    raster = float(raster_s)
    if limit < raster * (1.0 - 1e-9):
        # Subdivide each RF sample into equal integer parts
        parts = max(2, int(np.ceil(raster / limit * (1.0 - 1e-9))))
        cand = raster / parts
        return max(_MIN_REFINED_TIMESTEP_S, cand)

    # Prefer a clean 1-2-2.5-4-5-10 * 10^k value <= limit that is also an
    # integer multiple of raster_s (and ideally divides pulse_duration_s cleanly).
    exp10 = int(np.floor(np.log10(limit)))
    nice_candidates: list[float] = []
    for power in (exp10 - 1, exp10):
        scale = 10.0**power
        for mult in (1.0, 2.0, 2.5, 4.0, 5.0, 8.0, 10.0):
            val = mult * scale
            if raster * (1.0 - 1e-9) <= val <= limit * (1.0 + 1e-9):
                # Keep multiples of raster_s (within FP tolerance)
                ratio = val / raster
                if abs(ratio - round(ratio)) <= 1e-6:
                    nice_candidates.append(round(ratio) * raster)

    if nice_candidates:
        nice_candidates = sorted(set(nice_candidates), reverse=True)
        # Prefer the largest nice candidate that evenly divides pulse_duration_s
        for cand in nice_candidates:
            if cand >= 0.5 * limit:
                n_steps = pulse_duration_s / cand
                if abs(n_steps - round(n_steps)) <= 1e-6:
                    return float(cand)
        return float(nice_candidates[0])

    # Fallback: largest integer multiple of raster_s <= limit
    k = max(1, int(np.floor(limit / raster * (1.0 + 1e-9))))
    return float(max(_MIN_REFINED_TIMESTEP_S, k * raster))


def analyze_rf_aliasing(
    program: SequenceProgram,
    phantom,
    simulation_timestep_s: Optional[float],
    *,
    motion=None,
    field_strength_t: Optional[float] = None,
    nucleus: Optional[str] = None,
    sequence_reference_ppm: Optional[float] = None,
    safety_factor: float = DEFAULT_RF_ALIASING_SAFETY_FACTOR,
    carrier_max_cycles: float = DEFAULT_RF_CARRIER_MAX_CYCLES_PER_STEP,
    policy: str = DEFAULT_RF_ALIASING_POLICY,
) -> RFAliasingReport:
    """Analytically check for RF discretization aliasing over the active phantom.

    Runs in < 1 ms even for sequences with thousands of RF pulses by scanning
    only overlapping gradient intervals and caching per-shape spectral widths.
    """
    safety = float(safety_factor)
    if not np.isfinite(safety) or safety < 1.0:
        raise ValueError("safety_factor must be finite and >= 1.0")

    rf_events = program.rf_events
    bounds = _phantom_spatial_bounds_m(phantom, motion=motion)
    if not rf_events or bounds is None:
        return RFAliasingReport(
            has_aliasing=False,
            aliasing_inside_phantom=False,
            carrier_undersampled=False,
            policy=policy,
            was_refined=False,
            requested_timestep_s=simulation_timestep_s,
            recommended_timestep_s=simulation_timestep_s,
            effective_timestep_s=simulation_timestep_s,
            safety_factor=safety,
            max_relative_freq_hz=0.0,
            critical_sampling_freq_hz=0.0,
            sampling_freq_hz=0.0,
            rf_half_bandwidth_hz=0.0,
            worst_gradient_hz_per_m=0.0,
            min_alias_distance_m=None,
            phantom_max_distance_m=None,
            worst_rf_event_index=None,
            checked_rf_events=0,
            summary="No active RF events or spatial phantom bounds to check.",
        )

    r_min, r_max = bounds
    df_min, df_max = _phantom_static_freq_bounds_hz(
        phantom,
        field_strength_t=field_strength_t,
        nucleus=nucleus,
        sequence_reference_ppm=sequence_reference_ppm,
    )

    # Pre-index gradient events by axis for O(log N_grad) overlap lookup
    grad_by_axis = {0: [], 1: [], 2: []}
    axis_map = {"x": 0, "y": 1, "z": 2}
    for gev in program.gradient_events:
        grad_by_axis[axis_map[gev.axis]].append(gev)
    grad_starts = {}
    grad_max_ends = {}
    for ax in (0, 1, 2):
        evs = sorted(grad_by_axis[ax], key=lambda ev: ev.start_s)
        grad_by_axis[ax] = evs
        if evs:
            grad_starts[ax] = np.fromiter(
                (ev.start_s for ev in evs), dtype=np.float64, count=len(evs)
            )
            ends = np.fromiter(
                (ev.end_s for ev in evs), dtype=np.float64, count=len(evs)
            )
            grad_max_ends[ax] = np.maximum.accumulate(ends)
        else:
            grad_starts[ax] = np.zeros(0, dtype=np.float64)
            grad_max_ends[ax] = np.zeros(0, dtype=np.float64)

    fft_cache: dict = {}
    checked = 0
    worst_ratio = 0.0  # (required_fs / actual_fs)
    worst_aliasing_inside = False
    worst_carrier_under = False
    worst_max_rel_hz = 0.0
    worst_crit_fs_hz = 0.0
    worst_actual_fs_hz = 0.0
    worst_bw_half_hz = 0.0
    worst_grad_mag = 0.0
    worst_alias_dist_m: Optional[float] = None
    worst_phantom_dist_m: Optional[float] = None
    worst_rf_idx: Optional[int] = None
    recommended_dt_s: Optional[float] = simulation_timestep_s
    global_dt_limit: Optional[float] = None
    limiting_raster_s: float = 1e-6
    limiting_duration_s: float = 1e-3

    for rf_idx, rf_ev in enumerate(rf_events):
        if not np.any(rf_ev.samples_hz != 0.0):
            continue
        checked += 1

        dt_eff = float(SequenceCompiler._rf_step(rf_ev, simulation_timestep_s))
        fs = 1.0 / dt_eff
        duration_s = float(rf_ev.samples_hz.size) * float(rf_ev.raster_s)
        is_multi_step = duration_s > dt_eff * (1.0 + 1e-9)

        # Find min/max gradient on each axis over [rf_ev.start_s, rf_ev.end_s]
        g_min = [0.0, 0.0, 0.0]
        g_max = [0.0, 0.0, 0.0]
        for ax in (0, 1, 2):
            evs = grad_by_axis[ax]
            if not evs:
                continue
            first_idx = int(
                np.searchsorted(grad_max_ends[ax], rf_ev.start_s, side="right")
            )
            lo_val = None
            hi_val = None
            for gi in range(first_idx, len(evs)):
                gev = evs[gi]
                if gev.start_s >= rf_ev.end_s:
                    break
                ov_start = max(rf_ev.start_s, gev.start_s)
                ov_end = min(rf_ev.end_s, gev.end_s)
                if ov_end <= ov_start:
                    continue
                i0 = max(0, int(np.floor((ov_start - gev.start_s) / gev.raster_s)))
                i1 = min(
                    gev.samples_hz_per_m.size,
                    int(np.ceil((ov_end - gev.start_s) / gev.raster_s)),
                )
                if i1 <= i0:
                    continue
                seg = gev.samples_hz_per_m[i0:i1]
                s_min = float(np.min(seg))
                s_max = float(np.max(seg))
                lo_val = s_min if lo_val is None else min(lo_val, s_min)
                hi_val = s_max if hi_val is None else max(hi_val, s_max)
            if lo_val is not None and hi_val is not None:
                g_min[ax] = lo_val
                g_max[ax] = hi_val

        # Exact min/max of G . r across the 3D active bounding box
        f_grad_min = 0.0
        f_grad_max = 0.0
        g_peak = [0.0, 0.0, 0.0]
        for ax in (0, 1, 2):
            g_peak[ax] = max(abs(g_min[ax]), abs(g_max[ax]))
            corners = (
                g_min[ax] * r_min[ax],
                g_min[ax] * r_max[ax],
                g_max[ax] * r_min[ax],
                g_max[ax] * r_max[ax],
            )
            f_grad_min += min(corners)
            f_grad_max += max(corners)

        f_spin_min = f_grad_min + df_min
        f_spin_max = f_grad_max + df_max

        env_lo, env_hi = _rf_spectral_support_hz(
            rf_ev.samples_hz, rf_ev.raster_s, fft_cache
        )
        f_rf = float(rf_ev.frequency_offset_hz)
        f_lo = env_lo + f_rf
        f_hi = env_hi + f_rf
        f_center = 0.5 * (f_lo + f_hi)
        bw_half = 0.5 * (f_hi - f_lo)

        max_rel_hz = max(abs(f_spin_max - f_center), abs(f_spin_min - f_center))

        # Exact critical f_s where the +/-1 periodic replicas reach spins outside
        # the intended passband [f_lo, f_hi].
        crit_fs_hz = 0.0
        if is_multi_step:
            if f_spin_max > f_hi:
                crit_fs_hz = max(crit_fs_hz, f_spin_max - f_lo)
            if f_spin_min < f_lo:
                crit_fs_hz = max(crit_fs_hz, f_hi - f_spin_min)

        # Check carrier undersampling when dt_eff coarsens a frequency-offset pulse
        carrier_limit_fs = 0.0
        carrier_under = False
        if abs(f_rf) > 0.0:
            max_cyc = (
                float(carrier_max_cycles)
                if dt_eff > float(rf_ev.raster_s) * (1.0 + 1e-9)
                else max(float(carrier_max_cycles), 0.35)
            )
            if abs(f_rf) * dt_eff > max_cyc:
                carrier_under = True
                carrier_limit_fs = abs(f_rf) / max_cyc

        req_fs_hz = max(safety * crit_fs_hz, carrier_limit_fs)
        ratio = req_fs_hz / fs if fs > 0.0 else 0.0
        aliasing_inside = bool(is_multi_step and crit_fs_hz > 0.0 and fs <= crit_fs_hz)

        if req_fs_hz > 0.0 and req_fs_hz > fs * (1.0 + 1e-9):
            dt_lim = 1.0 / req_fs_hz
            if global_dt_limit is None or dt_lim < global_dt_limit:
                global_dt_limit = dt_lim
                limiting_raster_s = float(rf_ev.raster_s)
                limiting_duration_s = duration_s

        g_mag = float(np.sqrt(g_peak[0] ** 2 + g_peak[1] ** 2 + g_peak[2] ** 2))
        if ratio > worst_ratio or worst_rf_idx is None:
            worst_ratio = ratio
            worst_aliasing_inside = aliasing_inside
            worst_carrier_under = carrier_under
            worst_max_rel_hz = max_rel_hz
            worst_crit_fs_hz = crit_fs_hz
            worst_actual_fs_hz = fs
            worst_bw_half_hz = bw_half
            worst_grad_mag = g_mag
            worst_rf_idx = rf_idx
            if g_mag > 0.0:
                worst_alias_dist_m = fs / g_mag
                worst_phantom_dist_m = max_rel_hz / g_mag
            else:
                worst_alias_dist_m = None
                worst_phantom_dist_m = None

    has_aliasing = global_dt_limit is not None
    if has_aliasing and global_dt_limit is not None:
        recommended_dt_s = _snap_safe_timestep_s(
            global_dt_limit,
            raster_s=limiting_raster_s,
            pulse_duration_s=limiting_duration_s,
            requested_dt_s=simulation_timestep_s,
        )
    else:
        recommended_dt_s = simulation_timestep_s

    if has_aliasing:
        req_us = (
            1e6 / worst_actual_fs_hz
            if simulation_timestep_s is None
            else 1e6 * float(simulation_timestep_s)
        )
        rec_us = (
            1e6 * float(recommended_dt_s) if recommended_dt_s is not None else req_us
        )
        parts = []
        if (
            worst_aliasing_inside
            and worst_alias_dist_m is not None
            and worst_phantom_dist_m is not None
        ):
            parts.append(
                f"RF time step {req_us:g} µs (fs={worst_actual_fs_hz / 1e3:.1f} kHz) "
                f"creates a ghost slice at ±{worst_alias_dist_m * 1e3:.1f} mm "
                f"inside the phantom extent (±{worst_phantom_dist_m * 1e3:.1f} mm, "
                f"|G_RF|={worst_grad_mag / 1e3:.1f} kHz/m)"
            )
        elif worst_carrier_under:
            parts.append(
                f"RF time step {req_us:g} µs undersamples the RF carrier frequency offset"
            )
        else:
            parts.append(
                f"RF time step {req_us:g} µs (fs={worst_actual_fs_hz / 1e3:.1f} kHz) "
                f"is within the {int(round((safety - 1.0) * 100))}% aliasing margin "
                f"(critical {worst_crit_fs_hz / 1e3:.1f} kHz)"
            )
        parts.append(f"recommended <= {rec_us:g} µs")
        summary = "; ".join(parts) + "."
    else:
        summary = "No RF discretization aliasing detected."

    return RFAliasingReport(
        has_aliasing=has_aliasing,
        aliasing_inside_phantom=worst_aliasing_inside,
        carrier_undersampled=worst_carrier_under,
        policy=policy,
        was_refined=False,
        requested_timestep_s=simulation_timestep_s,
        recommended_timestep_s=recommended_dt_s,
        effective_timestep_s=simulation_timestep_s,
        safety_factor=safety,
        max_relative_freq_hz=worst_max_rel_hz,
        critical_sampling_freq_hz=worst_crit_fs_hz,
        sampling_freq_hz=worst_actual_fs_hz,
        rf_half_bandwidth_hz=worst_bw_half_hz,
        worst_gradient_hz_per_m=worst_grad_mag,
        min_alias_distance_m=worst_alias_dist_m,
        phantom_max_distance_m=worst_phantom_dist_m,
        worst_rf_event_index=worst_rf_idx,
        checked_rf_events=checked,
        summary=summary,
    )


def resolve_rf_timestep(
    program: SequenceProgram,
    phantom,
    simulation_timestep_s: Optional[float],
    *,
    policy: str = DEFAULT_RF_ALIASING_POLICY,
    motion=None,
    field_strength_t: Optional[float] = None,
    nucleus: Optional[str] = None,
    sequence_reference_ppm: Optional[float] = None,
    safety_factor: float = DEFAULT_RF_ALIASING_SAFETY_FACTOR,
    status_callback: Optional[Callable[[str], None]] = None,
    warn_stacklevel: int = 3,
) -> tuple[Optional[float], RFAliasingReport]:
    """Check for RF aliasing and optionally auto-refine ``simulation_timestep_s``.

    Parameters
    ----------
    policy : {"auto", "warn", "ignore"}
        - ``"auto"`` (default): automatically refine ``simulation_timestep_s`` to
          ``report.recommended_timestep_s`` when aliasing is detected and emit an
          :class:`RFAliasingWarning`.
        - ``"warn"``: emit :class:`RFAliasingWarning` without modifying the step.
        - ``"ignore"``: skip refinement and warning (used e.g. by explicit
          convergence benchmarks comparing coarse vs. fine time steps).
    """
    norm_policy = str(policy or DEFAULT_RF_ALIASING_POLICY).strip().lower()
    if norm_policy not in VALID_RF_ALIASING_POLICIES:
        raise ValueError(
            f"rf_aliasing must be one of {VALID_RF_ALIASING_POLICIES}, got {policy!r}"
        )

    if norm_policy == "ignore":
        return simulation_timestep_s, RFAliasingReport(
            has_aliasing=False,
            aliasing_inside_phantom=False,
            carrier_undersampled=False,
            policy="ignore",
            was_refined=False,
            requested_timestep_s=simulation_timestep_s,
            recommended_timestep_s=simulation_timestep_s,
            effective_timestep_s=simulation_timestep_s,
            safety_factor=float(safety_factor),
            max_relative_freq_hz=0.0,
            critical_sampling_freq_hz=0.0,
            sampling_freq_hz=0.0,
            rf_half_bandwidth_hz=0.0,
            worst_gradient_hz_per_m=0.0,
            min_alias_distance_m=None,
            phantom_max_distance_m=None,
            worst_rf_event_index=None,
            checked_rf_events=0,
            summary="RF aliasing check skipped (policy='ignore').",
        )

    report = analyze_rf_aliasing(
        program,
        phantom,
        simulation_timestep_s,
        motion=motion,
        field_strength_t=field_strength_t,
        nucleus=nucleus,
        sequence_reference_ppm=sequence_reference_ppm,
        safety_factor=safety_factor,
        policy=norm_policy,
    )
    if not report.has_aliasing:
        return simulation_timestep_s, report

    effective_dt = simulation_timestep_s
    was_refined = False
    if norm_policy == "auto" and report.recommended_timestep_s is not None:
        if (
            simulation_timestep_s is None
            or report.recommended_timestep_s < simulation_timestep_s * (1.0 - 1e-9)
        ):
            effective_dt = float(report.recommended_timestep_s)
            was_refined = True

    if was_refined:
        req_str = (
            "native raster"
            if simulation_timestep_s is None
            else f"{1e6 * float(simulation_timestep_s):g} µs"
        )
        msg = (
            f"RF aliasing protection: auto-refined RF time step from {req_str} "
            f"to {1e6 * float(effective_dt):g} µs ({report.summary})"
        )
    else:
        msg = f"RF aliasing risk: {report.summary}"

    final_report = RFAliasingReport(
        has_aliasing=report.has_aliasing,
        aliasing_inside_phantom=report.aliasing_inside_phantom,
        carrier_undersampled=report.carrier_undersampled,
        policy=norm_policy,
        was_refined=was_refined,
        requested_timestep_s=report.requested_timestep_s,
        recommended_timestep_s=report.recommended_timestep_s,
        effective_timestep_s=effective_dt,
        safety_factor=report.safety_factor,
        max_relative_freq_hz=report.max_relative_freq_hz,
        critical_sampling_freq_hz=report.critical_sampling_freq_hz,
        sampling_freq_hz=report.sampling_freq_hz,
        rf_half_bandwidth_hz=report.rf_half_bandwidth_hz,
        worst_gradient_hz_per_m=report.worst_gradient_hz_per_m,
        min_alias_distance_m=report.min_alias_distance_m,
        phantom_max_distance_m=report.phantom_max_distance_m,
        worst_rf_event_index=report.worst_rf_event_index,
        checked_rf_events=report.checked_rf_events,
        summary=msg,
    )

    warnings.warn(msg, RFAliasingWarning, stacklevel=warn_stacklevel)
    if status_callback is not None:
        status_callback(msg)
    return effective_dt, final_report


__all__ = [
    "DEFAULT_RF_ALIASING_POLICY",
    "DEFAULT_RF_ALIASING_SAFETY_FACTOR",
    "RFAliasingReport",
    "RFAliasingWarning",
    "VALID_RF_ALIASING_POLICIES",
    "analyze_rf_aliasing",
    "resolve_rf_timestep",
]
