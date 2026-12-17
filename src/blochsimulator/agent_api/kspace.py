"""k-space trajectory of a sequence: report and picture for the MCP server.

The calculation is the GUI's k-Space tab: :func:`calculate_kspace` integrates
the played gradients from every excitation, :func:`readout_layout` groups the
ADC events into the frames reconstruction uses, and :func:`sampling_psf`
grids a point source sampled along the trajectory.
"""

from __future__ import annotations

from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from ..sequence.kspace_layout import (
    peak_slew_t_per_m_per_s,
    readout_layout,
    sampling_psf,
    step_waveform,
)
from ..sequence.kspace_trajectory import (
    AXES,
    GradientImperfections,
    calculate_kspace,
    classify_readout,
)
from ..units import NUCLEUS_GAMMA_HZ_PER_T
from .simulation import _round

PLANES = {"xy": (0, 1), "xz": (0, 2), "yz": (1, 2)}
# Readouts drawn at once; more are thinned evenly (as in the GUI).
MAX_DRAWN_READOUTS = 400
# Larger sample sets skip the sampling PSF unless it is asked for.
AUTO_PSF_SAMPLES = 40_000
MAX_LISTED_FRAMES = 12
NOMINAL_COLOR = "#0f766e"
IDEAL_COLOR = "#94a3b8"
AXIS_COLORS = {"x": "#dc2626", "y": "#16a34a", "z": "#2563eb"}
ROLE_COLORS = {"excitation": "#15803d", "refocusing": "#d97706", "inversion": "#7c3aed"}


def imperfections_from(values: Optional[Mapping[str, Any]]) -> GradientImperfections:
    """Gradient imperfections from a JSON mapping; unknown keys are errors."""
    if values is None:
        return GradientImperfections()
    known = {"delay_s", "scale", "eddy_amplitudes", "eddy_time_constants_s"}
    unknown = sorted(set(values) - known)
    if unknown:
        raise ValueError(
            f"unknown imperfections {', '.join(unknown)}; use "
            f"{', '.join(sorted(known))}"
        )
    values = dict(values)
    for key in ("delay_s", "scale", "eddy_amplitudes", "eddy_time_constants_s"):
        if isinstance(values.get(key), (int, float)):
            # One number: the same delay/scale on every axis, one eddy term.
            count = 3 if key in ("delay_s", "scale") else 1
            values[key] = [float(values[key])] * count
    try:
        return GradientImperfections.from_mapping(values)
    except (TypeError, ValueError) as error:
        raise ValueError(f"imperfections: {error}") from None


def _selection(layout, kspace, frame, readouts) -> Tuple[Tuple[int, ...], str]:
    count = kspace.num_adc_events
    if frame is not None and readouts is not None:
        raise ValueError("give frame or readouts, not both")
    if readouts is not None:
        if len(readouts) != 2:
            raise ValueError("readouts must be [first, last] (1-based, inclusive)")
        first, last = int(readouts[0]), int(readouts[1])
        if not 1 <= first <= last <= count:
            raise ValueError(f"readouts must lie in 1..{count} with first <= last")
        return tuple(range(first - 1, last)), f"readouts {first}–{last}"
    if frame is not None:
        if not layout.frames:
            raise ValueError(
                "no image frames were recognised; use readouts=[first, last]"
            )
        if not 0 <= int(frame) < len(layout.frames):
            raise ValueError(f"frame must lie in 0..{len(layout.frames) - 1}")
        label, events = layout.frames[int(frame)]
        return tuple(events), f"frame {label}"
    if layout.frames:
        label, events = layout.frames[0]
        return tuple(events), f"frame {label}"
    return tuple(range(count)), "all readouts"


def _drawn(events: Sequence[int]) -> Tuple[int, ...]:
    if len(events) <= MAX_DRAWN_READOUTS:
        return tuple(events)
    keep = np.unique(np.linspace(0, len(events) - 1, MAX_DRAWN_READOUTS).astype(int))
    return tuple(events[index] for index in keep)


def _time_window(kspace, events) -> Tuple[float, float]:
    """From the excitation before the first readout to the last readout."""
    first = kspace.adc_event_slice(events[0])
    last = kspace.adc_event_slice(events[-1])
    start = float(kspace.adc_times_s[first.start])
    stop = float(kspace.adc_times_s[last.stop - 1])
    before = [
        pulse.start_s
        for pulse in kspace.rf_pulses
        if pulse.role == "excitation" and pulse.center_s <= start
    ]
    if before:
        start = before[-1]
    margin = 0.05 * max(stop - start, 1e-4)
    return max(start - margin, 0.0), min(stop + margin, float(kspace.duration_s))


def _auto_plane(k: np.ndarray) -> Tuple[int, int]:
    """The two axes with the largest k extent, in xyz order."""
    extent = np.nan_to_num(np.nanmax(np.abs(k), axis=0)) if k.size else np.zeros(3)
    axes = sorted(int(axis) for axis in np.argsort(-extent, kind="stable")[:2])
    return axes[0], axes[1]


def kspace_trajectory_report(
    program,
    nucleus: str,
    *,
    plane: Optional[str] = None,
    frame: Optional[int] = None,
    readouts: Optional[Sequence[int]] = None,
    imperfections: Optional[Mapping[str, Any]] = None,
    psf: Optional[bool] = None,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Report and plot data of the k-space trajectory of ``program``.

    ``psf`` None computes the sampling PSF up to AUTO_PSF_SAMPLES samples,
    True always, False never.
    """
    gamma = float(NUCLEUS_GAMMA_HZ_PER_T.get(nucleus, NUCLEUS_GAMMA_HZ_PER_T["H1"]))
    errors = imperfections_from(imperfections)
    kspace = calculate_kspace(program, imperfections=errors)
    ideal = None if errors.is_ideal else calculate_kspace(program)
    if kspace.num_adc_events == 0:
        raise ValueError("the sequence has no ADC events, so it samples no k-space")
    layout = readout_layout(program, kspace)
    events, selection = _selection(layout, kspace, frame, readouts)
    k_selected = np.concatenate([kspace.event_k(event) for event in events])
    if plane is None:
        horizontal, vertical = _auto_plane(k_selected)
    else:
        key = str(plane).strip().lower().replace("k", "").replace(" ", "")
        if key not in PLANES:
            raise ValueError(f"plane must be one of {', '.join(PLANES)}")
        horizontal, vertical = PLANES[key]
    plane_name = f"{AXES[horizontal]}{AXES[vertical]}"

    report: Dict[str, Any] = {
        "nucleus": nucleus,
        "gamma_mhz_per_t": _round(gamma / 1e6),
    }
    acquisition: Dict[str, Any] = {
        "detected": layout.description,
        "kind": layout.kind or None,
        "frames": len(layout.frames),
    }
    if layout.frames:
        acquisition["frame_labels"] = [
            label for label, _ in layout.frames[:MAX_LISTED_FRAMES]
        ]
        if len(layout.frames) > MAX_LISTED_FRAMES:
            acquisition["frame_labels"].append(
                f"… {len(layout.frames) - MAX_LISTED_FRAMES} more"
            )
    if layout.fov_m is not None:
        acquisition["fov_mm"] = [_round(value * 1e3) for value in layout.fov_m]
    if layout.matrix is not None:
        acquisition["matrix"] = list(layout.matrix)
    report["acquisition"] = acquisition
    roles = [pulse.role for pulse in kspace.rf_pulses]
    report["rf_pulses"] = {role: roles.count(role) for role in dict.fromkeys(roles)}
    report["adc_events"] = int(kspace.num_adc_events)
    drawn = _drawn(events)
    report["shown"] = {
        "selection": selection,
        "readouts": len(events),
        "samples": int(k_selected.shape[0]),
        "plane": f"k{AXES[horizontal]} × k{AXES[vertical]}",
    }
    if len(drawn) < len(events):
        report["shown"]["drawn_readouts"] = len(drawn)

    first = events[0]
    summary = kspace.event_summary(first)
    samples = summary["samples"]
    dwell = summary["readout_duration_s"] / max(samples - 1, 1) if samples > 1 else None
    report["first_readout"] = {
        "index": first + 1,
        "shape": classify_readout(kspace.event_k(first)),
        "samples": samples,
        "dwell_us": _round(dwell * 1e6) if dwell else None,
        "duration_ms": _round(summary["readout_duration_s"] * 1e3),
        "start_after_excitation_ms": _round(summary["readout_start_s"] * 1e3),
        "k_centre_after_excitation_ms": _round(summary["echo_time_s"] * 1e3),
        "k_centre_sample": summary["k_centre_sample"],
    }
    shapes = [classify_readout(kspace.event_k(event)) for event in drawn]
    report["readout_shapes"] = {
        shape: shapes.count(shape) for shape in dict.fromkeys(shapes)
    }
    # Phase-encoded spectroscopy (CSI): every readout samples one k point.
    points = all(shape == "point" for shape in shapes)

    extent = np.nan_to_num(np.nanmax(np.abs(k_selected), axis=0))
    k_report: Dict[str, Any] = {
        "max_abs_k_cyc_per_m": {
            f"k{axis}": _round(value) for axis, value in zip(AXES, extent)
        }
    }
    nominal = None
    in_plane = (horizontal, vertical) == (0, 1)
    if in_plane and layout.fov_m is not None and layout.matrix is not None:
        nominal = tuple(
            n / (2.0 * width) for n, width in zip(layout.matrix, layout.fov_m)
        )
        k_report["nominal_kmax_cyc_per_m"] = {
            "kx": _round(nominal[0]),
            "ky": _round(nominal[1]),
        }
        k_report["coverage_of_nominal"] = {
            "kx": _round(extent[0] / nominal[0]),
            "ky": _round(extent[1] / nominal[1]),
        }
        k_report["note"] = (
            "coverage ≈ 1 reaches the nominal k_max = matrix / (2 FOV); "
            "Cartesian grids reach 1 - 1/N to 1 depending on N and centring"
        )
    report["k"] = k_report

    start, stop = _time_window(kspace, events[:1])
    edges, values = step_waveform(kspace, start, stop)
    to_mt = 1e3 / gamma
    peak = np.max(np.abs(values), axis=0) * to_mt if values.size else np.zeros(3)
    slew = peak_slew_t_per_m_per_s(edges, values, gamma)
    report["gradients_first_readout"] = {
        "window_ms": [_round(start * 1e3), _round(stop * 1e3)],
        "peak_mt_per_m": {axis: _round(value) for axis, value in zip(AXES, peak)},
        "peak_slew_t_per_m_per_s": {
            axis: _round(value) for axis, value in zip(AXES, slew)
        },
    }

    if not errors.is_ideal:
        k_ideal = np.concatenate([ideal.event_k(event) for event in events])
        deviation = float(np.nanmax(np.linalg.norm(k_selected - k_ideal, axis=1)))
        entry: Dict[str, Any] = {
            "max_deviation_cyc_per_m": _round(deviation),
            "applied": {
                "delay_s": list(errors.delay_s),
                "scale": list(errors.scale),
                "eddy_amplitudes": list(errors.eddy_amplitudes),
                "eddy_time_constants_s": list(errors.eddy_time_constants_s),
            },
        }
        if layout.fov_m is not None:
            entry["max_deviation_k_cells"] = _round(deviation * layout.fov_m[0])
        report["imperfections"] = entry

    psf_result = None
    k_psf = k_selected
    if points:
        k_psf = np.array(
            [np.nanmean(kspace.event_k(event), axis=0) for event in events]
        )
        report["shown"]["note"] = "every readout samples one k point (CSI)"
    if psf is not False:
        if not in_plane or layout.fov_m is None or layout.matrix is None:
            if psf:
                raise ValueError(
                    "the sampling PSF needs the in-plane FOV and matrix of a "
                    "detected image and plane xy"
                )
        elif k_psf.shape[0] > AUTO_PSF_SAMPLES and psf is None:
            report["sampling_psf"] = {
                "computed": False,
                "note": (
                    f"{k_psf.shape[0]:,} samples; pass psf=true to compute "
                    "it (slower)"
                ),
            }
        else:
            psf_result = sampling_psf(k_psf[:, [0, 1]], layout.fov_m, layout.matrix)
            entry = {"computed": True, "peak": _round(psf_result.peak)}
            if layout.kind != "cartesian" and not points:
                # The gap metric reads 0.5 for Nyquist-spaced lines or spiral
                # turns but sqrt(2)/2 at the cells of a full Cartesian grid.
                entry["largest_gap_per_fov"] = _round(psf_result.sampling_gap)
                entry["alias_free_fov_mm"] = [
                    _round(value * 1e3) for value in psf_result.nyquist_fov_m
                ]
                entry["note"] = (
                    "largest_gap_per_fov <= 0.5 is Nyquist; peak is relative "
                    "to a fully sampled grid (a spiral disc reaches about π/4)"
                )
            else:
                entry["note"] = "peak is relative to a fully sampled grid (1)"
            report["sampling_psf"] = entry

    plot = {
        "kspace": kspace,
        "ideal": ideal,
        "drawn": drawn,
        "points": points,
        "axes": (horizontal, vertical),
        "plane": plane_name,
        "nominal": nominal,
        "edges": edges,
        "values": values * to_mt,
        "window": (start, stop),
        "psf": psf_result,
    }
    return report, plot


def render_kspace_png(
    report: Mapping[str, Any], plot: Mapping[str, Any], title: str
) -> bytes:
    from .analysis import _png, _pyplot

    plt = _pyplot()
    kspace = plot["kspace"]
    horizontal, vertical = plot["axes"]
    panels = 3 if plot["psf"] is not None else 2
    fig, axes = plt.subplots(
        1, panels, figsize=(5.2 * panels, 4.6), gridspec_kw={"wspace": 0.32}
    )
    ax = axes[0]
    drawn = plot["drawn"]
    colors = plt.get_cmap("viridis")(np.linspace(0, 1, max(len(drawn), 1)))
    ideal = plot["ideal"]
    if plot["points"]:
        k = np.array([np.nanmean(kspace.event_k(event), axis=0) for event in drawn])
        ax.scatter(k[:, horizontal], k[:, vertical], c=colors[: len(k)], s=12)
        order = "colour: first (purple) → last (yellow) readout"
    elif len(drawn) == 1:
        k = kspace.event_k(drawn[0])
        ax.plot(k[:, horizontal], k[:, vertical], color="#334155", lw=0.6)
        ax.scatter(
            k[:, horizontal],
            k[:, vertical],
            c=np.arange(k.shape[0]),
            cmap="viridis",
            s=6,
        )
        order = "colour: start (purple) → end (yellow) of the readout"
    else:
        for index, event in enumerate(drawn):
            k = kspace.event_k(event)
            ax.plot(k[:, horizontal], k[:, vertical], color=colors[index], lw=0.9)
        order = "colour: first (purple) → last (yellow) readout"
    if ideal is not None:
        for index, event in enumerate(drawn):
            k0 = ideal.event_k(event)
            ax.plot(
                k0[:, horizontal],
                k0[:, vertical],
                color=IDEAL_COLOR,
                lw=0.8,
                ls="--",
                zorder=3,
                label="ideal (no imperfections)" if index == 0 else None,
            )
    if plot["nominal"] is not None:
        kx, ky = plot["nominal"]
        ax.plot(
            [-kx, kx, kx, -kx, -kx],
            [-ky, -ky, ky, ky, -ky],
            color=NOMINAL_COLOR,
            ls="--",
            lw=1.2,
            label="nominal k_max",
        )
    if ideal is not None or plot["nominal"] is not None:
        ax.legend(loc="upper right", fontsize=8)
    ax.set_xlabel(f"k{AXES[horizontal]} [1/m]")
    ax.set_ylabel(f"k{AXES[vertical]} [1/m]")
    ax.set_aspect("equal", adjustable="datalim")
    shown = report["shown"]
    ax.set_title(
        f"k-space · {shown['selection']} · {shown['readouts']} readouts\n{order}",
        fontsize=9,
    )
    ax.grid(alpha=0.25)

    ax = axes[1]
    edges, values = plot["edges"], plot["values"]
    for index, axis in enumerate(AXES):
        if values.size:
            ax.stairs(
                values[:, index],
                edges * 1e3,
                color=AXIS_COLORS[axis],
                lw=1.2,
                label=f"G{axis}",
            )
    start, stop = plot["window"]
    for pulse in kspace.rf_pulses:
        if start <= pulse.center_s <= stop:
            ax.axvline(
                pulse.center_s * 1e3,
                color=ROLE_COLORS.get(pulse.role, "#64748b"),
                lw=1.0,
                ls=":",
            )
    first = report["first_readout"]["index"] - 1
    span = kspace.adc_event_slice(first)
    ax.axvspan(
        kspace.adc_times_s[span.start] * 1e3,
        kspace.adc_times_s[span.stop - 1] * 1e3,
        color="#facc15",
        alpha=0.25,
        label="ADC",
    )
    ax.set_xlabel("time [ms]")
    ax.set_ylabel("gradient [mT/m]")
    ax.legend(loc="upper right", fontsize=8)
    ax.set_title(f"readout {first + 1}: gradients (dotted: RF centres)", fontsize=9)
    ax.grid(alpha=0.25)

    if plot["psf"] is not None:
        ax = axes[2]
        psf = plot["psf"]
        image = np.abs(psf.image)
        peak = max(float(image.max()), 1e-30)
        decibel = 20 * np.log10(np.maximum(image / peak, 1e-2))
        fov_x, fov_y = (value * 1e3 for value in psf.fov_m)
        shown_image = ax.imshow(
            decibel.T,
            origin="lower",
            cmap="magma",
            vmin=-40,
            vmax=0,
            extent=(-fov_x / 2, fov_x / 2, -fov_y / 2, fov_y / 2),
        )
        fig.colorbar(shown_image, ax=ax, fraction=0.046, label="dB")
        ax.set_xlabel("x [mm]")
        ax.set_ylabel("y [mm]")
        ax.set_title(f"sampling PSF · peak {psf.peak:.2f}", fontsize=9)
    if title:
        fig.suptitle(title, fontsize=11)
    return _png(fig)
