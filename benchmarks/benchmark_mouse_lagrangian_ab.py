"""End-to-End Mouse Phantom A/B Validation: Eulerian delayed_source vs. Lagrangian.

Runs matched MousePerfusionPhantom simulations (hyperpolarized [1-13C]Pyruvate
at 7 T) under two realistic Pulseq imaging protocols:

1. **3D Cartesian bSSFP** (``make_pulseq_bssfp``): dynamic multi-repetition 3D
   acquisition spanning bolus arrival, organ perfusion, and Pyruvate -> Lactate
   / Alanine metabolism.
2. **Multi-slice 2D FLASH** (``make_pulseq_flash``): slice-selective abdominal
   and thoracic slices demonstrating downstream RF-saturation / inflow-refresh
   contrast between Eulerian ``delayed_source`` and Lagrangian moving spins.

Usage (Apple M3 Metal GPU example)::

    python benchmarks/benchmark_mouse_lagrangian_ab.py
    python benchmarks/benchmark_mouse_lagrangian_ab.py --quick
    python benchmarks/benchmark_mouse_lagrangian_ab.py --breathing --save-dir /tmp/mouse_ab
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import json
from pathlib import Path
import tempfile
from time import perf_counter
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from blochsimulator import MousePerfusionConfig, MousePerfusionPhantom
from blochsimulator.dynamic_phantom import simulate_dynamic_sequence
from blochsimulator.sequence import load_pulseq, make_pulseq_bssfp, make_pulseq_flash
from blochsimulator.motion import (
    PARTICLE_CAPILLARY,
    PARTICLE_EXITED,
    PARTICLE_TISSUE,
    PARTICLE_UNBORN,
    PARTICLE_VESSEL,
    ParticleSnapshot,
)
from blochsimulator.sequence.scanner import ScannerParameters

try:
    from blochsimulator.moving_metal_cy import is_metal_available

    HAS_METAL = bool(is_metal_available())
except Exception:
    HAS_METAL = False


ORGAN_ROI_LABELS: Dict[str, Tuple[int, ...]] = {
    "Heart": (8,),
    "Kidney Cortex": (2, 4),
    "Kidney Medulla": (3, 5),
    "Liver": (6,),
    "Arterial Blood": (9,),
    "Venous Blood": (10,),
}


@dataclass
class RunSummary:
    protocol: str
    transport_mode: str
    kernel: str
    wall_s: float
    metal_gpu_s: Optional[float]
    n_adc: int
    pool_names: Tuple[str, ...]
    total_signal_l2: float
    species_signal_l2: Dict[str, float]
    organ_final_mz_sum: Dict[str, Dict[str, float]]
    organ_final_conc_mean: Dict[str, Dict[str, float]]
    recon_shape: Tuple[int, ...]
    recon_max_abs: float
    compartment_final_pct: Dict[str, float]
    final_dose_umol: Optional[float]
    expected_dose_umol: float
    breathing_model: str


def build_mouse_ab_pair(
    *,
    shape: Tuple[int, int, int] = (24, 24, 40),
    num_particles: int = 80_000,
    velocity_profile: str = "poiseuille",
    breathing_enabled: bool = False,
    breathing_amplitude_mm: float = 1.5,
    motion_timestep_s: float = 2e-3,
    seed: int = 42,
) -> Tuple[MousePerfusionPhantom, MousePerfusionPhantom]:
    """Build matched ``(delayed_source, lagrangian)`` MousePerfusionPhantom pair."""
    common = dict(
        shape=tuple(int(v) for v in shape),
        fov_m=(0.032, 0.032, 0.105),
        mouse_size_m=(0.028, 0.028, 0.090),
        injection_compound="pyruvate",
        injection_start_s=0.0,
        injection_duration_s=1.0,
        circulation_delay_s=0.6,
        left_cortex_kpl_s_inv=0.22,
        right_cortex_kpl_s_inv=0.22,
        left_medulla_kpl_s_inv=0.14,
        right_medulla_kpl_s_inv=0.14,
        liver_kpa_s_inv=0.18,
        breathing_enabled=bool(breathing_enabled),
        breathing_amplitude_mm=float(breathing_amplitude_mm),
        lagrangian_num_particles=int(num_particles),
        lagrangian_velocity_profile=str(velocity_profile),
        lagrangian_recirculation=True,
        lagrangian_motion_timestep_s=float(motion_timestep_s),
        lagrangian_seed=int(seed),
    )
    euler = MousePerfusionConfig(transport_mode="delayed_source", **common).build()
    lag = MousePerfusionConfig(transport_mode="lagrangian", **common).build()
    return euler, lag


def _pulseq_to_program(sequence, filename: str):
    with tempfile.TemporaryDirectory(prefix="mouse_ab_") as tmpdir:
        seq_path = Path(tmpdir) / filename
        sequence.write(str(seq_path), v141_compat=True)
        return load_pulseq(seq_path)


def build_3d_bssfp_program(
    phantom: MousePerfusionPhantom,
    *,
    matrix: Tuple[int, int, int] = (16, 16, 8),
    flip_angle_deg: float = 20.0,
    repetition_time_s: float = 6e-3,
    repetitions: int = 4,
    acquisition_interval_s: float = 0.75,
):
    """Build a realistic multi-repetition 3D Cartesian bSSFP SequenceProgram."""
    min_interval = (int(matrix[1]) * int(matrix[2]) + 2) * float(repetition_time_s)
    eff_interval = max(float(acquisition_interval_s), min_interval)
    seq = make_pulseq_bssfp(
        fov_m=tuple(float(v) for v in phantom.fov),
        matrix=tuple(int(v) for v in matrix),
        flip_angle_deg=float(flip_angle_deg),
        rf_pulse_type="block",
        rf_duration_s=0.4e-3,
        sampling_bandwidth_hz=40_000.0,
        encoding_duration_s=0.8e-3,
        repetition_time_s=float(repetition_time_s),
        dummy_repetitions=0,
        repetitions=int(repetitions),
        acquisition_interval_s=eff_interval,
        use_alpha_half=True,
        scanner_parameters=ScannerParameters(),
        nucleus=str(phantom.nucleus),
    )
    return _pulseq_to_program(seq, "mouse_3d_bssfp.seq")


def build_2d_flash_program(
    phantom: MousePerfusionPhantom,
    *,
    matrix: Tuple[int, int] = (16, 16),
    n_slices: int = 3,
    slice_thickness_m: float = 12e-3,
    slice_gap_m: float = 4e-3,
    slice_offset_m: float = 6e-3,
    flip_angle_deg: float = 35.0,
    echo_time_s: float = 3.5e-3,
    repetition_time_s: float = 12e-3,
    repetitions: int = 3,
    acquisition_interval_s: float = 0.85,
):
    """Build a realistic multi-slice 2D spoiled FLASH SequenceProgram."""
    min_interval = (int(matrix[1]) * int(n_slices) + 2) * float(repetition_time_s)
    eff_interval = max(float(acquisition_interval_s), min_interval)
    seq = make_pulseq_flash(
        fov_m=(float(phantom.fov[0]), float(phantom.fov[1])),
        matrix=tuple(int(v) for v in matrix),
        sampling_bandwidth_hz=40_000.0,
        flip_angle_deg=float(flip_angle_deg),
        rf_pulse_type="sinc",
        rf_duration_s=1.0e-3,
        slice_thickness_m=float(slice_thickness_m),
        slice_gap_m=float(slice_gap_m),
        n_slices=int(n_slices),
        slice_offset_m=float(slice_offset_m),
        echo_time_s=float(echo_time_s),
        repetition_time_s=float(repetition_time_s),
        repetitions=int(repetitions),
        acquisition_interval_s=eff_interval,
        rf_spoiling=True,
        spoiler_cycles_per_slice=4.0,
        spoiler_duration_s=1.5e-3,
        encoding_duration_s=0.8e-3,
        scanner_parameters=ScannerParameters(),
        nucleus=str(phantom.nucleus),
    )
    return _pulseq_to_program(seq, "mouse_2d_flash.seq")


def _reconstruct_result(result, protocol: str) -> np.ndarray:
    if protocol == "3d_bssfp" and result.cartesian_acquisition_volumes is not None:
        return np.asarray(result.reconstruct_cartesian_3d())
    if result.cartesian_acquisition_frames is not None:
        frames = result.cartesian_acquisition_frames
        return np.stack(
            [frames.reconstruct(result, f) for f in range(frames.num_frames)],
            axis=0,
        )
    if result.cartesian_acquisition is not None:
        return np.asarray(result.reconstruct_cartesian(result.cartesian_acquisition))
    return np.asarray(result.signal)


def _organ_metrics(
    result, phantom: MousePerfusionPhantom
) -> Tuple[Dict[str, Dict[str, float]], Dict[str, Dict[str, float]]]:
    labels = phantom.anatomy_labels
    pool_names = tuple(result.pool_names)
    mz_by_organ: Dict[str, Dict[str, float]] = {}
    conc_by_organ: Dict[str, Dict[str, float]] = {}
    final_conc = result.metadata.get("final_pool_concentration")
    final_pool_mag = result.final_pool_magnetization

    for organ, ids in ORGAN_ROI_LABELS.items():
        mask = np.isin(labels, ids)
        if not np.any(mask):
            continue
        mz_by_organ[organ] = {}
        conc_by_organ[organ] = {}
        for p_idx, pname in enumerate(pool_names):
            if final_pool_mag is not None:
                mz_by_organ[organ][pname] = float(
                    np.sum(final_pool_mag[p_idx, mask, 2])
                )
            if final_conc is not None:
                conc_by_organ[organ][pname] = float(np.mean(final_conc[p_idx, mask]))
    return mz_by_organ, conc_by_organ


def _compartment_stats(
    result, phantom: MousePerfusionPhantom
) -> Tuple[Dict[str, float], Optional[float]]:
    snap = result.metadata.get("particle_snapshot")
    if not isinstance(snap, ParticleSnapshot):
        return {}, None
    comp_final = np.asarray(snap.compartment[-1], dtype=np.int32)
    n_total = max(int(comp_final.size), 1)
    pct = {
        "Unborn": float(np.sum(comp_final == PARTICLE_UNBORN)) * 100.0 / n_total,
        "Vessel": float(np.sum(comp_final == PARTICLE_VESSEL)) * 100.0 / n_total,
        "Capillary": float(np.sum(comp_final == PARTICLE_CAPILLARY)) * 100.0 / n_total,
        "Tissue": float(np.sum(comp_final == PARTICLE_TISSUE)) * 100.0 / n_total,
        "Exited": float(np.sum(comp_final == PARTICLE_EXITED)) * 100.0 / n_total,
    }
    final_dose_umol = None
    if snap.concentration is not None:
        final_dose_umol = float(
            np.sum(snap.concentration[-1]) * phantom.voxel_volume_m3 * 1e6
        )
    return pct, final_dose_umol


def run_single_case(
    protocol: str,
    program,
    phantom: MousePerfusionPhantom,
    *,
    kernel: str,
    checkpoints_s: Sequence[float],
    simulation_timestep_s: float = 50e-6,
    capture_snapshots: bool = True,
) -> Tuple[Any, np.ndarray, RunSummary]:
    is_lag = phantom.config.transport_mode == "lagrangian"
    kwargs: Dict[str, Any] = dict(
        sequence_kernel=kernel,
        checkpoints_s=tuple(float(t) for t in checkpoints_s),
        simulation_timestep_s=float(simulation_timestep_s),
        signal_weighting="voxel_volume",
    )
    if is_lag:
        kwargs["motion_config"] = phantom.build_moving_config(
            return_particle_snapshots=capture_snapshots
        )
    t0 = perf_counter()
    result = simulate_dynamic_sequence(program, phantom, **kwargs)
    wall_s = perf_counter() - t0
    recon = _reconstruct_result(result, protocol)

    pool_names = tuple(result.pool_names)
    species_l2 = {
        pname: float(np.linalg.norm(result.species_signal[idx]))
        for idx, pname in enumerate(pool_names)
    }
    mz_org, conc_org = _organ_metrics(result, phantom)
    comp_pct, final_dose_umol = _compartment_stats(result, phantom)
    expected_dose_umol = float(
        phantom.pyruvate_inflow.rate_curve_s_inv.integral(0.0, program.duration_s) * 1e6
    )

    summary = RunSummary(
        protocol=protocol,
        transport_mode=str(phantom.config.transport_mode),
        kernel=str(result.metadata.get("sequence_kernel", kernel)),
        wall_s=float(wall_s),
        metal_gpu_s=(
            float(result.metadata["metal_gpu_s"])
            if result.metadata.get("metal_gpu_s") is not None
            else None
        ),
        n_adc=int(result.adc_times_s.size),
        pool_names=pool_names,
        total_signal_l2=float(np.linalg.norm(result.signal)),
        species_signal_l2=species_l2,
        organ_final_mz_sum=mz_org,
        organ_final_conc_mean=conc_org,
        recon_shape=tuple(int(s) for s in recon.shape),
        recon_max_abs=float(np.max(np.abs(recon))) if recon.size else 0.0,
        compartment_final_pct=comp_pct,
        final_dose_umol=final_dose_umol,
        expected_dose_umol=expected_dose_umol,
        breathing_model=str(result.metadata.get("breathing_model", "disabled")),
    )
    return result, recon, summary


def _save_ab_figure(
    save_path: Path,
    protocol: str,
    euler_res,
    euler_recon: np.ndarray,
    lag_res,
    lag_recon: np.ndarray,
    phantom: MousePerfusionPhantom,
) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 3, figsize=(13, 8))
    fig.suptitle(
        f"Mouse Phantom A/B Validation ({protocol.upper()}): "
        f"delayed_source vs. lagrangian ({phantom.config.lagrangian_velocity_profile})",
        fontsize=12,
        fontweight="bold",
    )

    # Row 0: Coronal (XZ) final Pyruvate Mz maps (Euler vs Lagrangian vs Diff)
    mid_y = phantom.shape[1] // 2
    mz_e = np.asarray(euler_res.final_pool_magnetization[0, :, mid_y, :, 2]).T
    mz_l = np.asarray(lag_res.final_pool_magnetization[0, :, mid_y, :, 2]).T
    vmax = max(float(np.max(np.abs(mz_e))), float(np.max(np.abs(mz_l))), 1e-12)
    diff = mz_l - mz_e
    dmax = max(float(np.max(np.abs(diff))), 1e-12)

    for ax, img, title, cmap, lo, hi in (
        (
            axes[0, 0],
            mz_e,
            "Eulerian delayed_source (Pyr Mz, XZ)",
            "viridis",
            0.0,
            vmax,
        ),
        (
            axes[0, 1],
            mz_l,
            "Lagrangian moving spins (Pyr Mz, XZ)",
            "viridis",
            0.0,
            vmax,
        ),
        (
            axes[0, 2],
            diff,
            "Difference (Lagrangian − Eulerian)",
            "coolwarm",
            -dmax,
            dmax,
        ),
    ):
        im = ax.imshow(img, origin="lower", aspect="auto", cmap=cmap, vmin=lo, vmax=hi)
        ax.set_title(title, fontsize=10)
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    # Row 1 Col 0: ADC magnitude envelope comparison (Pyruvate & Lactate)
    ax_sig = axes[1, 0]
    t_adc = np.asarray(euler_res.adc_times_s)
    stride = max(1, t_adc.size // 400)
    for p_idx, pname in enumerate(euler_res.pool_names[:2]):
        ax_sig.plot(
            t_adc[::stride],
            np.abs(euler_res.species_signal[p_idx, ::stride]),
            "--",
            alpha=0.8,
            label=f"Euler {pname}",
        )
        ax_sig.plot(
            t_adc[::stride],
            np.abs(lag_res.species_signal[p_idx, ::stride]),
            "-",
            alpha=0.85,
            label=f"Lag {pname}",
        )
    ax_sig.set_title("ADC Signal Magnitude (Pyruvate & Lactate)", fontsize=10)
    ax_sig.set_xlabel("Time [s]")
    ax_sig.set_ylabel("|S(t)|")
    ax_sig.legend(fontsize=8)
    ax_sig.grid(alpha=0.25)

    # Row 1 Col 1: Reconstructed image magnitude (last repetition / center slice)
    ax_rec = axes[1, 1]
    img_lag = np.abs(lag_recon)
    while img_lag.ndim > 2:
        img_lag = img_lag[-1]
    im_r = ax_rec.imshow(img_lag.T, origin="lower", aspect="auto", cmap="inferno")
    ax_rec.set_title("Lagrangian Reconstructed |Image| (last frame)", fontsize=10)
    fig.colorbar(im_r, ax=ax_rec, fraction=0.046, pad=0.04)

    # Row 1 Col 2: Compartment time course from ParticleSnapshot
    ax_comp = axes[1, 2]
    snap = lag_res.metadata.get("particle_snapshot")
    if isinstance(snap, ParticleSnapshot):
        times = np.asarray(snap.times_s)
        comp = np.asarray(snap.compartment, dtype=np.int32)
        n_part = max(int(comp.shape[1]), 1)
        for code, label, color in (
            (PARTICLE_VESSEL, "Vessel", "#f03737"),
            (PARTICLE_CAPILLARY, "Capillary", "#f28e2b"),
            (PARTICLE_TISSUE, "Tissue", "#59a14f"),
            (PARTICLE_EXITED, "Exited", "#4e79a7"),
        ):
            pct = np.sum(comp == code, axis=1) * 100.0 / n_part
            ax_comp.plot(times, pct, "o-", color=color, label=label, linewidth=2)
        ax_comp.set_title("Lagrangian Compartment Evolution", fontsize=10)
        ax_comp.set_xlabel("Time [s]")
        ax_comp.set_ylabel("Particles [%]")
        ax_comp.legend(fontsize=8)
        ax_comp.grid(alpha=0.25)
    else:
        ax_comp.text(0.5, 0.5, "No ParticleSnapshot", ha="center", va="center")

    fig.tight_layout()
    fig.savefig(save_path, dpi=150)
    plt.close(fig)


def print_ab_table(protocol: str, euler_sum: RunSummary, lag_sum: RunSummary) -> None:
    print(
        f"\n=== {protocol.upper()} A/B Validation ({euler_sum.kernel} vs {lag_sum.kernel}) ==="
    )
    print(
        f"  Wall time      : delayed_source={euler_sum.wall_s:.3f} s  |  "
        f"lagrangian={lag_sum.wall_s:.3f} s"
        + (
            f" (Metal GPU={lag_sum.metal_gpu_s * 1e3:.1f} ms)"
            if lag_sum.metal_gpu_s is not None
            else ""
        )
    )
    print(
        f"  Recon shape    : {euler_sum.recon_shape}  |  "
        f"max|I| Euler={euler_sum.recon_max_abs:.3e} vs Lag={lag_sum.recon_max_abs:.3e}"
    )
    print("  Species |S|_2  :")
    for pname in euler_sum.pool_names:
        se = euler_sum.species_signal_l2.get(pname, 0.0)
        sl = lag_sum.species_signal_l2.get(pname, 0.0)
        ratio = sl / se if se > 0 else float("nan")
        print(
            f"    {pname:10s} : Euler={se:.4e}  |  Lag={sl:.4e}  (Lag/Euler={ratio:.3f})"
        )
    print("  Kidney Cortex final Mz sum (Pyruvate / Lactate):")
    kc_e = euler_sum.organ_final_mz_sum.get("Kidney Cortex", {})
    kc_l = lag_sum.organ_final_mz_sum.get("Kidney Cortex", {})
    for pname in euler_sum.pool_names[:2]:
        print(
            f"    {pname:10s} : Euler={kc_e.get(pname, 0.0):.4e}  |  "
            f"Lag={kc_l.get(pname, 0.0):.4e}"
        )
    if lag_sum.compartment_final_pct:
        comp_str = ", ".join(
            f"{k}={v:.1f}%" for k, v in lag_sum.compartment_final_pct.items() if v > 0.0
        )
        print(f"  Final compartments : {comp_str}")
    if lag_sum.final_dose_umol is not None:
        err_pct = (
            abs(lag_sum.final_dose_umol - lag_sum.expected_dose_umol)
            / max(lag_sum.expected_dose_umol, 1e-12)
            * 100.0
        )
        print(
            f"  Dose conservation  : actual={lag_sum.final_dose_umol:.4f} µmol vs "
            f"expected={lag_sum.expected_dose_umol:.4f} µmol (err={err_pct:.3f}%)"
        )


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="End-to-end MousePerfusionPhantom A/B validation (3D bSSFP & 2D FLASH)."
    )
    parser.add_argument(
        "--quick",
        action="store_true",
        help="Fast smoke preset (16x16x24, 20k particles)",
    )
    parser.add_argument(
        "--high-res",
        action="store_true",
        help="High-res preset (36x36x60, 200k particles)",
    )
    parser.add_argument(
        "--profile",
        choices=("poiseuille", "plug"),
        default="poiseuille",
        help="Lagrangian vascular flow profile",
    )
    parser.add_argument(
        "--breathing", action="store_true", help="Enable active respiratory motion"
    )
    parser.add_argument(
        "--kernel",
        choices=("auto", "metal", "production"),
        default="auto",
        help="Execution kernel ('auto' uses Metal when available)",
    )
    parser.add_argument(
        "--save-dir",
        type=Path,
        default=None,
        help="Optional directory to save JSON metrics and PNG comparison plots",
    )
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    if args.quick:
        shape = (16, 16, 24)
        n_particles = 20_000
        bssfp_mat = (12, 12, 6)
        flash_mat = (12, 12)
        sim_dt = 100e-6
    elif args.high_res:
        shape = (36, 36, 60)
        n_particles = 200_000
        bssfp_mat = (24, 24, 12)
        flash_mat = (24, 24)
        sim_dt = 40e-6
    else:
        shape = (24, 24, 40)
        n_particles = 80_000
        bssfp_mat = (16, 16, 8)
        flash_mat = (16, 16)
        sim_dt = 50e-6

    kernel = (
        ("metal" if HAS_METAL else "production")
        if args.kernel == "auto"
        else args.kernel
    )
    print(
        f"Building MousePerfusionPhantom A/B pair: shape={shape}, particles={n_particles:,}, "
        f"profile={args.profile}, breathing={args.breathing}, kernel={kernel}"
    )
    euler_phantom, lag_phantom = build_mouse_ab_pair(
        shape=shape,
        num_particles=n_particles,
        velocity_profile=args.profile,
        breathing_enabled=args.breathing,
    )

    protocols = (
        ("3d_bssfp", build_3d_bssfp_program(euler_phantom, matrix=bssfp_mat)),
        ("2d_flash", build_2d_flash_program(euler_phantom, matrix=flash_mat)),
    )

    report: Dict[str, Any] = {
        "shape": list(shape),
        "num_particles": n_particles,
        "velocity_profile": args.profile,
        "breathing_enabled": bool(args.breathing),
        "kernel": kernel,
        "protocols": {},
    }

    if args.save_dir is not None:
        args.save_dir.mkdir(parents=True, exist_ok=True)

    for proto_name, program in protocols:
        ckpts = tuple(float(t) for t in np.linspace(0.25, program.duration_s * 0.92, 6))
        euler_res, euler_recon, euler_sum = run_single_case(
            proto_name,
            program,
            euler_phantom,
            kernel=kernel,
            checkpoints_s=ckpts,
            simulation_timestep_s=sim_dt,
            capture_snapshots=False,
        )
        lag_res, lag_recon, lag_sum = run_single_case(
            proto_name,
            program,
            lag_phantom,
            kernel=kernel,
            checkpoints_s=ckpts,
            simulation_timestep_s=sim_dt,
            capture_snapshots=True,
        )
        print_ab_table(proto_name, euler_sum, lag_sum)
        report["protocols"][proto_name] = {
            "duration_s": float(program.duration_s),
            "delayed_source": asdict(euler_sum),
            "lagrangian": asdict(lag_sum),
        }
        if args.save_dir is not None:
            _save_ab_figure(
                args.save_dir / f"mouse_ab_{proto_name}.png",
                proto_name,
                euler_res,
                euler_recon,
                lag_res,
                lag_recon,
                lag_phantom,
            )

    if args.save_dir is not None:
        json_path = args.save_dir / "mouse_ab_report.json"
        json_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(f"\nSaved A/B report & figures to {args.save_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
