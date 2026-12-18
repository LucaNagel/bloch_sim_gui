"""MCP server that lets AI assistants build, check and simulate phantoms and sequences.

Run it with ``blochsim-mcp`` (stdio).  It needs the optional ``mcp`` package:
``pip install "blochsimulator[mcp]"``.

Files are only written by the ``save_*``, ``render_*``, ``simulate``,
``load_project`` (``extract_result``) and ``export_simulation`` tools, and only
into one directory: ``$BLOCHSIM_MCP_OUTPUT_DIR`` or, without it,
``./blochsim_phantoms``.  ``load_phantom``, ``load_sequence`` and
``load_project`` read files by name from that directory or by absolute path;
a GUI project (``.blochproj``) also serves as phantom or sequence file.
"""

from __future__ import annotations

import functools
import json
import os
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np

from . import catalog, mouse, sequences
from .preview import (
    LOADABLE_SUFFIXES,
    load_phantom_object,
    load_phantom_report,
    render_phantom_png,
)
from .schema import SCHEMA_VERSION, phantom_design_schema
from .validation import validate_phantom_design

OUTPUT_DIR_ENV = "BLOCHSIM_MCP_OUTPUT_DIR"
DEFAULT_OUTPUT_DIR = "blochsim_phantoms"
PHANTOM_SUFFIXES = (".npz", ".h5", ".hdf5")
# Building rasterizes every voxel; refuse what would take minutes.
MAX_SAVE_VOXELS = 8_000_000

INSTRUCTIONS = f"""\
Bloch Simulator: reference, checks and Bloch simulation for MRI/MRS
phantom and sequence designs.

PHANTOMS

A phantom design is a JSON object (schema version {SCHEMA_VERSION}, see the
get_phantom_schema tool or the blochsim://schema/phantom-design resource):
a voxel matrix `shape`, a physical `fov_m` in metres, `field_strength_t`,
`nucleus`, and `shapes` (ellipsoid, box, cylinder) in normalized coordinates
0..1 of the FOV, each holding Lorentzian `peaks`.

Workflow:
1. list_nuclei / list_compounds for shifts and relaxation times with sources.
2. Start from default_phantom or get_example instead of writing from scratch.
3. validate_phantom after every change; fix every error at its `path`,
   then look at the warnings and the summary (absolute ppm, offset in Hz).
4. render_phantom to look at the geometry before you hand it over.
5. save_phantom when the user wants a file the GUI can load.
To change an existing file: load_phantom gives its design; edit, validate,
save under a new name.

Pitfalls: peak `frequency_ppm` is RELATIVE to `spectral_reference_ppm`;
times are seconds; lengths are metres; `size` is the full width as a fraction
of the FOV; 13C at natural abundance needs `isotope_enrichment` 0.011.

MOUSE PHANTOMS
For in-vivo studies (hyperpolarized 13C pyruvate/lactate/Z-OMPD, 1H tissue
water, 1H Gd DCE) use the procedural mouse instead of shapes: a mouse design
is a flat JSON object of configuration fields (anatomy scale, injection,
perfusion per organ, kPL/kPA per organ, renal excretion, relaxation).
1. get_mouse_schema: fields with unit and default, compounds per nucleus
   with their pools (absolute ppm, offset Hz) and what is NOT modelled
   (e.g. bicarbonate).
2. default_mouse_phantom(nucleus, compound) and change only what you need.
3. validate_mouse_phantom; render_mouse_phantom shows anatomy plus bolus
   and kidney pool curves (peak times in the caption).
4. save_mouse_phantom writes the .npz the GUI loads.
Use injection_polarization_percent (absolute %) for HP compounds, and
transverse_decay "t2" for bSSFP readouts, "t2_star" for EPI/CSI/FLASH.

SEQUENCES
A sequence design names one of the simulator's Pulseq builders and its
keyword arguments: {{"sequence": "flash", "nucleus": "H1", "scanner": {{...}},
"parameters": {{...}}}}. Parameter names carry their SI unit (_s seconds,
_m metres, _hz Hz, _deg degrees).

Workflow:
1. list_sequences, then get_sequence_schema for the one you need (types,
   defaults, units, builder documentation).
2. Start from get_sequence_example or default_sequence; set only the
   parameters you change.
3. validate_sequence builds the sequence and runs the Pulseq timing check;
   fix errors at their `path`, read the warnings (e.g. TE that had to be
   lengthened) and the summary (realized TE/TR, voxel size, duration,
   peak gradient and B1).
4. render_sequence to look at one TR of the diagram.
5. save_sequence writes a .seq the GUI loads (sequence source
   "Pulseq .seq file") plus the design next to it.

Dynamic metabolite-selective imaging (HP 13C, sequence "spsp_epi"):
1. get_sequence_example("c13_spsp_epi_mouse_7t") or
   default_sequence("spsp_epi"). parameters.metabolites lists every peak
   with ABSOLUTE ppm: targets get flip_angle_deg, peaks only to suppress
   get "excite": false. parameters.cycle: order (metabolite per step),
   frames, frame_time_s (one pass through order), center_frequency
   "per_metabolite" (RF and receiver on the target; default) or
   "reference". The other parameters are EPI ones; TR, repetitions, flip
   and RF pulse type follow from the design. echo_time_s null = shortest.
2. validate_sequence designs one SPSP pulse per target (about 1 s each).
   Errors at parameters.metabolites[i] mean no pulse separates the peaks;
   at parameters.cycle.frame_time_s the frame is too short. Read
   summary.spsp: pulses (duration, spectral bandwidth, B1, leak, aliased
   passbands), flip_angle_matrix_deg (off-resonance excitation),
   temporal_resolution_s and not_modelled_in_mouse_phantom.
3. render_sequence shows the frame cycle and each pulse's spectral
   profile; save_sequence as usual (the GUI loads the .seq).
Bicarbonate is not modelled in the mouse phantom: a design may excite it,
the simulation then shows no signal there.

Pitfalls: the default scanner is a preclinical system (400 mT/m,
3000 T/m/s); for a clinical scanner set scanner max_grad_mtm ≈ 40 and
max_slew_tms ≈ 150-200. Pass null for TR to get the shortest possible.

render_kspace(design or path) draws the k-space trajectory the readouts
sample (coloured per readout, nominal k_max box), the gradients of the
first readout and the sampling PSF in dB. Report: readout shape, coverage
of the nominal k_max, largest gap per 1/FOV (> 0.5 aliases inside the
FOV; alias_free_fov_mm), peak slew. frame (0-based) or readouts [first,
last] (1-based) select what is shown; imperfections {{"delay_s": 2e-6,
"scale": [x, y, z], "eddy_amplitudes": [...], "eddy_time_constants_s":
[...]}} adds the distorted path next to the ideal one (dashed).

GUI PROJECTS
load_project(path) reads a .blochproj saved by the GUI: its phantom (with
an editable design for shape phantoms), the stored sequence program with
the GUI settings, the stored result and simulate options that reproduce
the GUI run. Pass the project as phantom_path and/or sequence_path to
check_study, simulate or render_sequence; extract_result="name.nc" writes
its stored result for render_simulation, analyze_simulation and
export_simulation. The GUI form is not a sequence design: to change the
sequence, rebuild it from default_sequence with the GUI settings.

SIMULATION
Phantom and sequence are each given as a design or as a file (bare name in
the output directory, or absolute path).
1. check_study(phantom, sequence) first (about a second): nucleus and field
   must match (errors); warnings name peaks outside the receiver bandwidth
   (they fold back), chemical-shift displacement in imaging, an empty slice,
   an object larger than the FOV (aliasing) or far smaller, phantom voxels
   coarser than imaging voxels, HP magnetization used up before the last
   excitation, a bolus peak outside the acquisition window, bicarbonate or
   other targets missing from the phantom. runtime.estimated_s says how
   long simulate takes. Fix what matters before simulating.
2. simulate(..., filename="name.nc") runs the Bloch simulation the GUI
   runs and saves the result (open it in the GUI's Reconstruction Explorer
   or with SequenceReconstructionModel.from_file). It waits up to wait_s;
   longer runs return a job_id: call simulation_status(job_id) until
   status is "done". snr adds receiver noise as the GUI's relative mode:
   the single-scan SNR of the whole object's ideal 90-degree FID, so one
   image voxel sees far less.
   The answer summarizes the reconstruction: images per pool, spectral
   peaks in ppm, a time course per repetition/metabolite.
3. render_simulation(path or job_id) draws the result: FID and spectrum
   (slice_fid, PRESS), metabolite maps and summed spectrum (CSI), images
   per pool, frames with a time course per metabolite (dynamic/SPSP), or
   three central slices (3D).
4. analyze_simulation(path or job_id, roi) gives numbers instead of a
   picture: roi {{"region": "kidney"}} (mouse/head organ or design shape
   name), {{"box_mm": {{"x": [lo, hi], ...}}}} in scanner mm or {{"voxel":
   [row, col]}}; omitted = whole image. Returns the ROI time course per
   metabolite (peak, peak_t_s, auc, auc ratio to the first, purity), ROI
   spectrum peaks for CSI, mean/std/max for images, SNR with noise. Use it
   for quantitative answers ("lactate/pyruvate AUC in the kidney").
5. sweep_study(filename="name.sweep.json", parameter, values, ...) runs the
   study for up to 12 values of one design field ("sequence.parameters.
   flip_angle_deg", "phantom.left_cortex_kpl_s_inv") and tabulates the ROI
   metrics per value: use it to optimize a parameter.
6. point_spread_function(filename="name.psf.json", sequence, ...) simulates
   a point source: FWHM per axis in mm and voxels, broadening from T2*/HP
   decay over k-space, sidelobes, and the slice profile of 2D sequences.
   Use it for "what is the real resolution / slice thickness".
7. export_simulation(path, formats) writes the result as the GUI's
   Export dialog: netcdf, notebook (Jupyter, loads the NetCDF), hdf5, npz,
   bruker (ParaVision study, paravision_version 7.0.0/6.0.1/5.1/360.3.6),
   dicom, nifti; into a folder of the output directory.
Sweeps and PSFs run as jobs like simulate (simulation_status, one job at a
time); keep phantoms small (tens of thousands of active voxels) unless the
user wants the full model.
"""

PHANTOM_GUIDE = """\
# Building a phantom design

Coordinates: `center` and `size` are fractions of `fov_m` on each axis.
`center = [0.5, 0.5, 0.5]` is the phantom centre; `size = [0.6, 0.6, 0.6]`
is a sphere (ellipsoid) 60 % as wide as the FOV.  Voxel size is
`fov_m / shape`.  Later shapes overwrite earlier ones for B0 and kPL; peaks of
overlapping shapes add up.

Spectra: `spectral_reference_ppm` is the absolute shift of the scanner
frequency.  A peak at absolute shift `s` has `frequency_ppm = s - reference`.
The spectral window is `spectral_window_center_ppm` ± `spectral_bandwidth_ppm`/2
(centre defaults to the reference).

Relaxation: each peak has `t2_star_s` and optionally `t1_s`; without `t1_s`
it uses the shape's `t1_s`.  T2* must not exceed 2·T1.

Hyperpolarized 13C: set `nucleus` "C13", `initial_polarization` per peak
(relative to thermal equilibrium) and, for pyruvate-to-lactate kinetics,
`dynamic_enabled` true with peaks named like `pyruvate_peak_name` and
`lactate_peak_name` and a rate `kpl_s_inv` per shape or `default_kpl_s_inv`.

Size: 64³ voxels are quick; above ~2 million voxels simulations get slow.
Use `simulation_fov_m` to simulate only part of a large phantom.
"""


SEQUENCE_GUIDE = """\
# Building a sequence design

Every sequence is one builder function of `blochsimulator.sequence`; the
design's `parameters` are its keyword arguments, `nucleus` and `scanner`
are passed separately.  A parameter you leave out keeps the builder default
(see get_sequence_schema).  Lists stand for tuples: `fov_m` [read, phase]
for 2D sequences, [x, y, z] for 3D ones.

Choosing a sequence:
- anatomy, T1/PD: `flash`; T2: `rare`; fast or dynamic: `epi`, `spiral`
- spectra per voxel: `csi` (phase-encoded FID), `epsi_mge` (echo train)
- one voxel: `press`; whole slice: `slice_fid`
- hyperpolarized 13C metabolite imaging: `spsp_epi` (one SPSP pulse and
  flip angle per metabolite, cycled frame by frame), `ss_bssfp`,
  `me_bssfp`, `radial_me_bssfp`, `epi`
- T1 mapping: `inversion_recovery` (EPI readout default; with `readout`
  "gre" or "turboflash" the FLASH parameters apply)
- diffusion (ADC / DTI / IVIM): `diffusion_epi` (Stejskal-Tanner SE-EPI;
  pair with per-shape `diffusion` in `PhantomDesign` and `spin_sampling`)
- arterial spin labelling perfusion: `fair_asl` (FAIR pulsed ASL + EPI;
  pair with 3D per-shape `flow` / `fluid_fraction` in `PhantomDesign`)
- slice profile of one pulse: `slice_selection`

Spectral bandwidth must cover every peak: Δppm × γ/2π × B0 (13C at 7 T:
75 Hz/ppm, so pyruvate to lactate, 12 ppm, is 900 Hz).  Off-resonance
pulses use `rf_frequency_offset_hz` in Hz.

Timing: the builders lengthen nothing silently except where the summary
shows it; too-short TE/TR are errors with the minimum in the message.
"""


def _load_server_class():
    try:  # mcp >= 2
        from mcp.server.mcpserver import MCPServer
    except ImportError:
        try:  # mcp 1.x
            from mcp.server.fastmcp import FastMCP as MCPServer
        except ImportError as error:
            raise SystemExit(
                "blochsim-mcp needs the MCP SDK: pip install 'blochsimulator[mcp]'"
            ) from error
    return MCPServer


def output_directory() -> Path:
    return Path(os.environ.get(OUTPUT_DIR_ENV) or DEFAULT_OUTPUT_DIR).resolve()


def save_phantom_file(
    design: Dict[str, Any], filename: str, overwrite: bool = False
) -> Dict[str, Any]:
    """Validate, build and save ``design`` into :func:`output_directory`."""
    name = Path(filename).name
    if name != filename or name in {"", ".", ".."}:
        raise ValueError("filename must be a bare file name without directories")
    if not name.lower().endswith(PHANTOM_SUFFIXES):
        raise ValueError(f"filename must end in one of {', '.join(PHANTOM_SUFFIXES)}")
    report = validate_phantom_design(design)
    if not report["valid"]:
        return {"saved": False, **report}
    if report["summary"]["voxel_count"] > MAX_SAVE_VOXELS:
        raise ValueError(
            f"{report['summary']['voxel_count']:,} voxels exceed the limit of "
            f"{MAX_SAVE_VOXELS:,}; build large phantoms in the GUI or in Python"
        )
    directory = output_directory()
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / name
    if path.exists() and not overwrite:
        raise ValueError(f"{path} exists; pass overwrite=true to replace it")

    from ..phantom_design import PhantomDesign

    clean = {key: value for key, value in design.items() if key != "schema_version"}
    phantom = PhantomDesign.from_dict(clean).build()
    phantom.save(path)
    return {
        "saved": True,
        "path": str(path),
        "how_to_open": 'GUI: Phantom tab, type "Load from File..." → Load Phantom...; Python: '
        f"{type(phantom).__name__}.load(path)",
        "warnings": report["warnings"],
        "summary": report["summary"],
    }


def save_mouse_phantom_file(
    design: Dict[str, Any], filename: str, overwrite: bool = False
) -> Dict[str, Any]:
    """Validate, build and save a mouse design into :func:`output_directory`."""
    name = _bare_name(filename, ".npz")
    report = mouse.validate_mouse_phantom(design)
    if not report["valid"]:
        return {"saved": False, **report}
    if report["summary"]["voxel_count"] > MAX_SAVE_VOXELS:
        raise ValueError(
            f"{report['summary']['voxel_count']:,} voxels exceed the limit of "
            f"{MAX_SAVE_VOXELS:,}"
        )
    directory = output_directory()
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / name
    if path.exists() and not overwrite:
        raise ValueError(f"{path} exists; pass overwrite=true to replace it")
    phantom = mouse.build_mouse_config(design).build()
    phantom.save(path)
    return {
        "saved": True,
        "path": str(path),
        "how_to_open": 'GUI: Phantom tab, type "Load from File..." → Load '
        "Phantom...; Python: blochsimulator.mouse_phantom."
        "MousePerfusionPhantom.load(path)",
        "warnings": report["warnings"],
        "summary": report["summary"],
    }


def render_mouse_file(
    design: Optional[Dict[str, Any]] = None,
    path: Optional[str] = None,
    slice_center: Optional[List[float]] = None,
    png_filename: Optional[str] = None,
):
    """PNG bytes and caption of a mouse design or file; png None on errors."""
    if (design is None) == (path is None):
        raise ValueError("give either design or path")
    if png_filename is not None:
        _bare_name(png_filename, ".png")
    info: Dict[str, Any] = {}
    if design is not None:
        report = mouse.validate_mouse_phantom(design)
        if not report["valid"]:
            return None, {"rendered": False, **report}
        if report["summary"]["voxel_count"] > MAX_SAVE_VOXELS:
            raise ValueError(
                f"{report['summary']['voxel_count']:,} voxels exceed the limit "
                f"of {MAX_SAVE_VOXELS:,}"
            )
        phantom = mouse.build_mouse_config(design).build()
        info["warnings"] = report["warnings"]
    else:
        source = resolve_phantom_path(path)
        phantom = load_phantom_object(source)
        if not hasattr(phantom, "anatomy_labels"):
            raise ValueError(f"{source} is not a mouse phantom; use render_phantom")
        info["path"] = str(source)
    png, caption = mouse.render_mouse_png(phantom, slice_center=slice_center)
    info.update({"rendered": True, **caption})
    if png_filename is not None:
        directory = output_directory()
        directory.mkdir(parents=True, exist_ok=True)
        target = directory / png_filename
        target.write_bytes(png)
        info["png_path"] = str(target)
    return png, info


def resolve_phantom_path(path: str) -> Path:
    """A bare or relative name is looked up in :func:`output_directory`."""
    candidate = Path(path).expanduser()
    if not candidate.is_absolute():
        candidate = output_directory() / candidate
    if not candidate.name.lower().endswith(LOADABLE_SUFFIXES):
        raise ValueError(f"phantom files end in one of {', '.join(LOADABLE_SUFFIXES)}")
    if not candidate.is_file():
        raise ValueError(f"{candidate} does not exist")
    return candidate


def render_phantom_file(
    design: Optional[Dict[str, Any]] = None,
    path: Optional[str] = None,
    slice_center: Optional[List[float]] = None,
    png_filename: Optional[str] = None,
):
    """PNG bytes and caption for a design or a phantom file.

    Returns ``(png, info)``; ``png`` is None when the design has errors, and
    ``info`` then holds the validation report.
    """
    if (design is None) == (path is None):
        raise ValueError("give either design or path")
    if png_filename is not None:
        name = Path(png_filename).name
        if name != png_filename or not name.lower().endswith(".png"):
            raise ValueError("png_filename must be a bare name ending in .png")
    info: Dict[str, Any] = {}
    if design is not None:
        report = validate_phantom_design(design)
        if not report["valid"]:
            return None, {"rendered": False, **report}
        if report["summary"]["voxel_count"] > MAX_SAVE_VOXELS:
            raise ValueError(
                f"{report['summary']['voxel_count']:,} voxels exceed the limit "
                f"of {MAX_SAVE_VOXELS:,}"
            )
        from ..phantom_design import PhantomDesign

        clean = {k: v for k, v in design.items() if k != "schema_version"}
        phantom = PhantomDesign.from_dict(clean).build()
        info["warnings"] = report["warnings"]
    else:
        source = resolve_phantom_path(path)
        phantom = load_phantom_object(source)
        phantom.name = source.stem
        info["path"] = str(source)
    png, caption = render_phantom_png(phantom, slice_center=slice_center)
    info.update({"rendered": True, **caption})
    if png_filename is not None:
        directory = output_directory()
        directory.mkdir(parents=True, exist_ok=True)
        target = directory / png_filename
        target.write_bytes(png)
        info["png_path"] = str(target)
    return png, info


def _bare_name(filename: str, suffix: str) -> str:
    name = Path(filename).name
    if name != filename or name in {"", ".", ".."}:
        raise ValueError("filename must be a bare file name without directories")
    if not name.lower().endswith(suffix):
        raise ValueError(f"filename must end in {suffix}")
    return name


def save_sequence_file(
    design: Dict[str, Any], filename: str, overwrite: bool = False
) -> Dict[str, Any]:
    """Validate and write ``design`` as ``.seq`` plus design into the output dir."""
    name = _bare_name(filename, ".seq")
    report = sequences.validate_sequence_design(design)
    if not report["valid"]:
        return {"saved": False, **report}
    directory = output_directory()
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / name
    if path.exists() and not overwrite:
        raise ValueError(f"{path} exists; pass overwrite=true to replace it")
    design_path = sequences.write_sequence_files(design, path)
    return {
        "saved": True,
        "path": str(path),
        "design_path": str(design_path),
        "how_to_open": 'GUI: sequence source "Pulseq .seq file" → Load Pulseq '
        ".seq file…; Python: blochsimulator.sequence.pulseq.load_pulseq(path)",
        "warnings": report["warnings"],
        "summary": report["summary"],
    }


def resolve_result_path(path: str) -> Path:
    candidate = Path(path).expanduser()
    if not candidate.is_absolute():
        candidate = output_directory() / candidate
    if not candidate.name.lower().endswith(".nc"):
        raise ValueError("simulation results end in .nc")
    if not candidate.is_file():
        raise ValueError(f"{candidate} does not exist")
    return candidate


def _study_inputs(phantom, phantom_path, sequence, sequence_path):
    """Phantom and sequence source: a design dict or a resolved Path."""
    if (phantom is None) == (phantom_path is None):
        raise ValueError("give either phantom (a design) or phantom_path")
    if (sequence is None) == (sequence_path is None):
        raise ValueError("give either sequence (a design) or sequence_path")
    if phantom is not None and "shape" in phantom:
        shape = phantom.get("shape") or []
        try:
            voxels = int(np.prod([int(v) for v in shape]))
        except (TypeError, ValueError):
            voxels = 0
        if voxels > MAX_SAVE_VOXELS:
            raise ValueError(
                f"{voxels:,} voxels exceed the limit of {MAX_SAVE_VOXELS:,}"
            )
    phantom_source = (
        phantom if phantom is not None else resolve_phantom_path(phantom_path)
    )
    sequence_source = (
        sequence if sequence is not None else resolve_sequence_path(sequence_path)
    )
    return phantom_source, sequence_source


def check_study_report(
    phantom=None, phantom_path=None, sequence=None, sequence_path=None
) -> Dict[str, Any]:
    from . import simulation

    return simulation.check_study(
        *_study_inputs(phantom, phantom_path, sequence, sequence_path)
    )


def simulate_study(
    filename: str,
    phantom=None,
    phantom_path=None,
    sequence=None,
    sequence_path=None,
    snr: Optional[float] = None,
    noise_seed: int = 0,
    spoiler_mode: str = "ideal",
    simulation_timestep_s: float = 2e-5,
    wait_s: float = 50.0,
    overwrite: bool = False,
    spin_sampling: Optional[List[int]] = None,
    motion_timestep_s: Optional[float] = None,
    motion_seed: Optional[int] = None,
    sequence_kernel: Optional[str] = None,
) -> Dict[str, Any]:
    """Check, then start a simulation job and wait up to ``wait_s``."""
    from . import simulation

    name = _bare_name(filename, ".nc")
    path = output_directory() / name
    if path.exists() and not overwrite:
        raise ValueError(f"{path} exists; pass overwrite=true to replace it")
    sources = _study_inputs(phantom, phantom_path, sequence, sequence_path)
    try:
        study = simulation.build_study(*sources)
    except simulation.StudyError as error:
        return {"started": False, "ok": False, "errors": error.errors}
    report = simulation._check_built(study, simulation_timestep_s)
    if not report["ok"]:
        return {"started": False, **report}
    estimate = (report.get("runtime") or {}).get("estimated_s")
    if estimate and estimate > simulation.MAX_SIMULATION_ESTIMATE_S:
        return {
            "started": False,
            "ok": False,
            "errors": [
                {
                    "path": "phantom.shape",
                    "message": f"the simulation would take about "
                    f"{estimate / 3600:.1f} h; run it in the GUI or reduce "
                    "the phantom",
                }
            ],
            "runtime": report.get("runtime"),
        }
    job = simulation.start_simulation(
        study,
        path,
        simulation_timestep_s=simulation_timestep_s,
        spoiler_mode=spoiler_mode,
        snr=snr,
        noise_seed=noise_seed,
        estimate_s=estimate,
        spin_sampling=spin_sampling,
        motion_timestep_s=motion_timestep_s,
        motion_seed=motion_seed,
        sequence_kernel=sequence_kernel,
    )
    status = simulation.wait_for(job, max(0.0, min(float(wait_s), 240.0)))
    status["started"] = True
    status["check_warnings"] = report["warnings"]
    if estimate is not None:
        status["estimated_s"] = estimate
    if status["status"] == "running" or status["status"] == "starting":
        status["next"] = "call simulation_status(job_id) until status is done"
    return status


def simulation_status_report(job_id: str, wait_s: float = 30.0) -> Dict[str, Any]:
    from . import simulation

    job = simulation.get_job(job_id)
    return simulation.wait_for(job, max(0.0, min(float(wait_s), 240.0)))


def cancel_simulation_job(job_id: str) -> Dict[str, Any]:
    from . import simulation

    job = simulation.get_job(job_id)
    job.cancel.set()
    return simulation.wait_for(job, 10.0)


def render_simulation_file(
    path: Optional[str] = None,
    job_id: Optional[str] = None,
    repetition: Optional[int] = None,
    png_filename: Optional[str] = None,
):
    """PNG bytes and caption of a saved simulation result."""
    from . import simulation

    if (path is None) == (job_id is None):
        raise ValueError("give either path or job_id")
    if png_filename is not None:
        _bare_name(png_filename, ".png")
    if job_id is not None:
        job = simulation.get_job(job_id)
        if job.status != "done":
            return None, job.as_dict()
        source = job.output_path
    else:
        source = resolve_result_path(path)
    dataset = simulation.load_result_dataset(source)
    png, caption = simulation.render_result_png(
        dataset, title=source.name, repetition=repetition
    )
    info: Dict[str, Any] = {"rendered": True, "path": str(source), **caption}
    if png_filename is not None:
        directory = output_directory()
        directory.mkdir(parents=True, exist_ok=True)
        target = directory / png_filename
        target.write_bytes(png)
        info["png_path"] = str(target)
    return png, info


def _wait_s(wait_s) -> float:
    return max(0.0, min(float(wait_s), 240.0))


def _job_reply(job, wait_s, extra=None) -> Dict[str, Any]:
    from . import simulation

    status = simulation.wait_for(job, _wait_s(wait_s))
    status["started"] = True
    status.update(extra or {})
    if status["status"] in {"starting", "running"}:
        status["next"] = "call simulation_status(job_id) until status is done"
    return status


def _png_reply(png, info, png_filename):
    if png is not None and png_filename is not None:
        directory = output_directory()
        directory.mkdir(parents=True, exist_ok=True)
        target = directory / png_filename
        target.write_bytes(png)
        info["png_path"] = str(target)
    return png, info


def analyze_simulation_file(
    path: Optional[str] = None,
    job_id: Optional[str] = None,
    roi: Optional[Dict[str, Any]] = None,
    slice_index: int = 0,
    phantom_path: Optional[str] = None,
    png_filename: Optional[str] = None,
):
    """ROI report and PNG of a saved simulation result."""
    from . import analysis, simulation

    if (path is None) == (job_id is None):
        raise ValueError("give either path or job_id")
    if png_filename is not None:
        _bare_name(png_filename, ".png")
    if job_id is not None:
        job = simulation.get_job(job_id)
        if job.kind != "simulation":
            raise ValueError(f"job {job_id} is a {job.kind}, not a simulation")
        if job.status != "done":
            return None, job.as_dict()
        source = job.output_path
    else:
        source = resolve_result_path(path)
    dataset = simulation.load_result_dataset(source)
    if phantom_path is not None:
        phantom = simulation._build_phantom(resolve_phantom_path(phantom_path))[0]
    else:
        phantom = analysis.result_phantom(source, dataset)
    if phantom is None and roi and ("region" in roi or "box_mm" in roi):
        raise ValueError(
            "the phantom of this result is unknown (results saved before the "
            "phantom design was recorded); give phantom_path or use voxel"
        )
    report, plot = analysis.analyze_dataset(dataset, phantom, roi, int(slice_index))
    report = {"path": str(source), **report}
    png = analysis.render_analysis_png(report, plot, title=source.name)
    return _png_reply(png, report, png_filename)


def sweep_study_start(
    filename: str,
    parameter: str,
    values: List[Any],
    phantom=None,
    phantom_path=None,
    sequence=None,
    sequence_path=None,
    roi: Optional[Dict[str, Any]] = None,
    slice_index: int = 0,
    save_results: bool = False,
    snr: Optional[float] = None,
    noise_seed: int = 0,
    spoiler_mode: str = "ideal",
    simulation_timestep_s: float = 2e-5,
    wait_s: float = 50.0,
    overwrite: bool = False,
) -> Dict[str, Any]:
    """Check the first study, then simulate every value in a background job."""
    from . import analysis, simulation

    name = _bare_name(filename, ".sweep.json")
    path = output_directory() / name
    if path.exists() and not overwrite:
        raise ValueError(f"{path} exists; pass overwrite=true to replace it")
    simulation.check_simulation_options(spoiler_mode, simulation_timestep_s, snr)
    sources = _study_inputs(phantom, phantom_path, sequence, sequence_path)
    pairs = analysis.sweep_designs(parameter, *sources, values)
    try:
        study = simulation.build_study(*pairs[0])
    except simulation.StudyError as error:
        return {
            "started": False,
            "ok": False,
            "value": values[0],
            "errors": error.errors,
        }
    report = simulation._check_built(study, simulation_timestep_s)
    if not report["ok"]:
        return {"started": False, "value": values[0], **report}
    if roi and "region" in roi:
        analysis.match_region(analysis.phantom_regions(study.phantom), roi["region"])
    estimate = (report.get("runtime") or {}).get("estimated_s")
    total = estimate * len(values) if estimate else None
    if total and total > analysis.MAX_SWEEP_ESTIMATE_S:
        return {
            "started": False,
            "ok": False,
            "errors": [
                {
                    "path": "values",
                    "message": f"{len(values)} runs of about {estimate:.0f} s "
                    f"would take {total / 60:.0f} min (limit "
                    f"{analysis.MAX_SWEEP_ESTIMATE_S / 60:.0f} min); use fewer "
                    "values or a smaller phantom",
                }
            ],
        }
    options = {
        "simulation_timestep_s": float(simulation_timestep_s),
        "spoiler_mode": spoiler_mode,
        "snr": snr,
        "noise_seed": int(noise_seed),
    }
    job = analysis.start_sweep(
        pairs,
        parameter,
        list(values),
        path,
        roi=roi,
        slice_index=int(slice_index),
        options=options,
        save_results=bool(save_results),
        first_study=study,
        estimate_s=total,
    )
    extra = {"check_warnings": report["warnings"]}
    if total is not None:
        extra["estimated_s"] = round(total, 1)
    return _job_reply(job, wait_s, extra)


def point_spread_start(
    filename: str,
    sequence=None,
    sequence_path=None,
    position_mm: Optional[List[float]] = None,
    t1_s: float = 1e6,
    t2_s: float = 1e6,
    t2_star_s: Optional[float] = None,
    off_resonance_hz: float = 0.0,
    polarization_enhancement: Optional[float] = None,
    frame: int = 0,
    slice_profile: bool = True,
    simulation_timestep_s: float = 2e-5,
    wait_s: float = 50.0,
    overwrite: bool = False,
) -> Dict[str, Any]:
    """Point-source PSF and slice profile of a sequence as a job."""
    from ..sequence.psf import PointSource
    from . import analysis, simulation

    name = _bare_name(filename, ".psf.json")
    path = output_directory() / name
    if path.exists() and not overwrite:
        raise ValueError(f"{path} exists; pass overwrite=true to replace it")
    if (sequence is None) == (sequence_path is None):
        raise ValueError("give either sequence (a design) or sequence_path")
    source = sequence if sequence is not None else resolve_sequence_path(sequence_path)
    try:
        program = simulation._build_sequence(source)[0]
    except simulation.StudyError as error:
        return {"started": False, "ok": False, "errors": error.errors}
    position = [0.0, 0.0, 0.0] if position_mm is None else list(position_mm)
    if len(position) != 3:
        raise ValueError("position_mm is [x, y, z] in scanner millimetres")
    if not (t1_s > 0 and t2_s > 0 and (t2_star_s is None or t2_star_s > 0)):
        raise ValueError("relaxation times must be positive")
    if t2_star_s is not None and t2_star_s > t2_s:
        raise ValueError("t2_star_s cannot exceed t2_s")
    if polarization_enhancement is not None and not polarization_enhancement >= 1:
        raise ValueError("polarization_enhancement is >= 1 (HP over thermal)")
    if not (simulation_timestep_s > 0 and simulation_timestep_s <= 1e-3):
        raise ValueError("simulation_timestep_s must be in (0, 1 ms]")
    point = PointSource(
        position_m=tuple(float(v) * 1e-3 for v in position),
        t1_s=float(t1_s),
        t2_s=float(t2_s),
        t2_star_s=None if t2_star_s is None else float(t2_star_s),
        off_resonance_hz=float(off_resonance_hz),
        equilibrium_mz=(
            1.0 if polarization_enhancement is None else 1.0 / polarization_enhancement
        ),
    )
    job = analysis.start_point_spread(
        program,
        point,
        path,
        frame=int(frame),
        slice_profile=bool(slice_profile),
        simulation_timestep_s=float(simulation_timestep_s),
        title=name[: -len(".psf.json")],
    )
    return _job_reply(job, wait_s)


def resolve_sequence_path(path: str) -> Path:
    candidate = Path(path).expanduser()
    if not candidate.is_absolute():
        candidate = output_directory() / candidate
    if not candidate.name.lower().endswith((".seq", ".blochproj")):
        raise ValueError("sequence files end in .seq (or .blochproj for a GUI project)")
    if not candidate.is_file():
        raise ValueError(f"{candidate} does not exist")
    return candidate


def render_sequence_file(
    design: Optional[Dict[str, Any]] = None,
    path: Optional[str] = None,
    time_window_ms: Optional[List[float]] = None,
    png_filename: Optional[str] = None,
):
    """PNG bytes and caption of a sequence diagram; png is None on errors."""
    if (design is None) == (path is None):
        raise ValueError("give either design or path")
    if png_filename is not None:
        _bare_name(png_filename, ".png")
    window = None
    if time_window_ms is not None:
        if len(time_window_ms) != 2:
            raise ValueError("time_window_ms must be [start, end]")
        window = (time_window_ms[0] / 1e3, time_window_ms[1] / 1e3)
    info: Dict[str, Any] = {}
    spsp_design = None
    if design is not None:
        report = sequences.validate_sequence_design(design)
        if not report["valid"]:
            return None, {"rendered": False, **report}
        key = str(design["sequence"]).strip().lower()
        nucleus = design.get("nucleus") or sequences.default_nucleus(key)
        title = sequences.SEQUENCES[key].title
        info["warnings"] = report["warnings"]
        if key == "spsp_epi":
            spsp_design = design
    else:
        source = resolve_sequence_path(path)
        loaded = sequences.load_sequence_report(source)
        nucleus = loaded["summary"]["nucleus"]
        title = source.name
        info["path"] = str(source)
        saved = loaded.get("design") or {}
        if str(saved.get("sequence", "")).lower() == "spsp_epi":
            spsp_design = saved
    if spsp_design is not None and window is None:
        # One frame cycle and each pulse's spectral profile; a time window
        # shows the ordinary gradient/RF diagram instead.
        from . import spsp_epi

        png, caption = spsp_epi.render_png(
            spsp_epi.compile_design(spsp_design), nucleus, title
        )
    else:
        if design is not None:
            program = sequences._program_from_sequence(sequences.build_sequence(design))
        else:
            program = sequences.load_program(source)
        png, caption = sequences.render_sequence_png(
            program, nucleus, window_s=window, title=title
        )
    info.update({"rendered": True, **caption})
    if png_filename is not None:
        directory = output_directory()
        directory.mkdir(parents=True, exist_ok=True)
        target = directory / png_filename
        target.write_bytes(png)
        info["png_path"] = str(target)
    return png, info


def render_kspace_file(
    design: Optional[Dict[str, Any]] = None,
    path: Optional[str] = None,
    plane: Optional[str] = None,
    frame: Optional[int] = None,
    readouts: Optional[List[int]] = None,
    imperfections: Optional[Dict[str, Any]] = None,
    psf: Optional[bool] = None,
    png_filename: Optional[str] = None,
):
    """PNG bytes and report of a k-space trajectory; png is None on errors."""
    from . import kspace

    if (design is None) == (path is None):
        raise ValueError("give either design or path")
    if png_filename is not None:
        _bare_name(png_filename, ".png")
    info: Dict[str, Any] = {}
    if design is not None:
        report = sequences.validate_sequence_design(design)
        if not report["valid"]:
            return None, {"rendered": False, **report}
        key = str(design["sequence"]).strip().lower()
        nucleus = design.get("nucleus") or sequences.default_nucleus(key)
        title = sequences.SEQUENCES[key].title
        program = sequences._program_from_sequence(sequences.build_sequence(design))
        if report["warnings"]:
            info["warnings"] = report["warnings"]
    else:
        source = resolve_sequence_path(path)
        nucleus = sequences.load_sequence_report(source)["summary"]["nucleus"]
        title = source.name
        program = sequences.load_program(source)
        info["path"] = str(source)
    trajectory, plot = kspace.kspace_trajectory_report(
        program,
        nucleus,
        plane=plane,
        frame=frame,
        readouts=readouts,
        imperfections=imperfections,
        psf=psf,
    )
    png = kspace.render_kspace_png(trajectory, plot, title)
    info.update({"rendered": True, **trajectory})
    if png_filename is not None:
        directory = output_directory()
        directory.mkdir(parents=True, exist_ok=True)
        target = directory / png_filename
        target.write_bytes(png)
        info["png_path"] = str(target)
    return png, info


def export_simulation_file(
    path: str,
    formats: Optional[List[str]] = None,
    directory: Optional[str] = None,
    base_name: Optional[str] = None,
    paravision_version: Optional[str] = None,
    method_name: Optional[str] = None,
    anonymize: bool = False,
    include_pools: bool = True,
    include_phase: bool = True,
    overwrite: bool = False,
) -> Dict[str, Any]:
    """Export a saved result into a folder of the output directory."""
    from . import exports

    source = resolve_result_path(path)
    stem = source.name[: -len(".nc")]
    folder = directory if directory is not None else f"{stem}_export"
    if Path(folder).name != folder or folder in {"", ".", ".."}:
        raise ValueError("directory must be a bare folder name without '/'")
    target = output_directory() / folder
    name = base_name if base_name is not None else stem
    if Path(name).name != name or name in {"", ".", ".."}:
        raise ValueError("base_name must be a bare name without '/'")
    if target.resolve() == source.parent.resolve() and name == stem:
        raise ValueError(
            "the export would overwrite the result itself; choose another "
            "directory or base_name"
        )
    return {
        "path": str(source),
        **exports.export_result(
            source,
            target,
            base_name=name,
            formats=formats or ["netcdf", "notebook"],
            paravision_version=paravision_version,
            method_name=method_name,
            anonymize=anonymize,
            include_pools=include_pools,
            include_phase=include_phase,
            overwrite=overwrite,
        ),
    }


def resolve_project_path(path: str) -> Path:
    candidate = Path(path).expanduser()
    if not candidate.is_absolute():
        candidate = output_directory() / candidate
    if not candidate.name.lower().endswith(".blochproj"):
        raise ValueError("GUI projects end in .blochproj")
    if not candidate.is_file():
        raise ValueError(f"{candidate} does not exist")
    return candidate


def load_project_file(
    path: str, extract_result: Optional[str] = None, overwrite: bool = False
) -> Dict[str, Any]:
    """What a GUI project holds; optionally its stored result as a .nc."""
    from . import projects

    source = resolve_project_path(path)
    target = None
    if extract_result is not None:
        target = output_directory() / _bare_name(extract_result, ".nc")
        if target.exists() and not overwrite:
            raise ValueError(f"{target} exists; pass overwrite=true to replace it")
    report = projects.project_report(source)
    if target is not None:
        report["extracted"] = projects.extract_result(source, target)
    return report


def _image_class():
    try:  # mcp >= 2
        from mcp.server.mcpserver import Image
    except ImportError:  # mcp 1.x
        from mcp.server.fastmcp import Image
    return Image


def _tool_error_class():
    try:  # mcp >= 2
        from mcp.server.mcpserver.exceptions import ToolError
    except ImportError:  # mcp 1.x
        from mcp.server.fastmcp.exceptions import ToolError
    return ToolError


# Failures a tool raises on purpose for bad input (an existing file, a missing
# path, an unknown name): their text tells the assistant what to change.
ANTICIPATED_ERRORS = (ValueError, LookupError, FileNotFoundError)


def _report_anticipated_errors(function, tool_error):
    """Raise anticipated failures as ``tool_error`` so the client sees the text.

    The MCP SDK (2.x) shows the client only "Error executing tool <name>" for
    any other exception and keeps the message on the server.
    """

    @functools.wraps(function)
    def wrapper(*args, **kwargs):
        try:
            return function(*args, **kwargs)
        except ANTICIPATED_ERRORS as error:
            raise tool_error(str(error) or type(error).__name__) from error

    return wrapper


def build_server():
    MCPServer = _load_server_class()
    server = MCPServer("blochsimulator", instructions=INSTRUCTIONS)
    tool_error = _tool_error_class()

    def tool():
        def register(function):
            return server.tool()(_report_anticipated_errors(function, tool_error))

        return register

    @tool()
    def get_phantom_schema() -> Dict[str, Any]:
        """JSON Schema of a phantom design, with units and limits per field."""
        return phantom_design_schema()

    @tool()
    def list_nuclei(field_strength_t: Optional[float] = None) -> List[Dict[str, Any]]:
        """Supported nuclei: gyromagnetic ratio, spin, default compound, and
        the Larmor frequency when field_strength_t (tesla) is given."""
        return catalog.list_nuclei(field_strength_t)

    @tool()
    def list_compounds(nucleus: Optional[str] = None) -> List[Dict[str, Any]]:
        """Curated compounds (H1, C13, P31) with absolute chemical shift (ppm),
        T1, T2* and literature sources. Omit nucleus to list all."""
        return catalog.list_compounds(nucleus)

    @tool()
    def list_examples() -> List[Dict[str, Any]]:
        """Example phantom designs that the simulator's tests load and simulate."""
        return catalog.list_examples()

    @tool()
    def get_example(name: str) -> Dict[str, Any]:
        """One example: title, description and the full design."""
        return catalog.get_example(name)

    @tool()
    def default_phantom(
        nucleus: str,
        field_strength_t: float,
        spectral_reference_ppm: Optional[float] = None,
    ) -> Dict[str, Any]:
        """The GUI's default sphere for a nucleus as an editable design."""
        return catalog.default_phantom(
            nucleus, field_strength_t, spectral_reference_ppm
        )

    @tool()
    def validate_phantom(design: Dict[str, Any], build: bool = False) -> Dict[str, Any]:
        """Check a phantom design. Returns valid, errors and warnings (each
        with a field path, message and suggestion) and a summary with voxel
        size and every peak's absolute ppm and offset in Hz. build=true also
        rasterizes small designs (up to 300k voxels) as before a simulation."""
        return validate_phantom_design(design, build=build)

    @tool()
    def save_phantom(
        design: Dict[str, Any], filename: str, overwrite: bool = False
    ) -> Dict[str, Any]:
        """Validate, build and save a design as a phantom file (.npz or .h5)
        that the GUI can load. Writes only into the server's output
        directory; filename must be a bare name such as 'tumour.npz'."""
        return save_phantom_file(design, filename, overwrite)

    @tool()
    def load_phantom(path: str) -> Dict[str, Any]:
        """Read a phantom file (.npz, .h5, .hdf5, .nc): a bare name is looked
        up in the output directory, otherwise give an absolute path. Returns
        a summary (matrix, FOV, components with voxel counts and extent in
        mm) and the editable design: kind "shapes" (designer, edit with
        validate_phantom) or kind "mouse" (edit with validate_mouse_phantom)."""
        return load_phantom_report(resolve_phantom_path(path))

    @tool()
    def render_phantom(
        design: Optional[Dict[str, Any]] = None,
        path: Optional[str] = None,
        slice_center: Optional[List[float]] = None,
        png_filename: Optional[str] = None,
    ):
        """Picture of a phantom: axial, coronal and sagittal slices, grey =
        summed density, a coloured outline per component, kPL regions dashed
        magenta. Give either a design or a phantom file path. slice_center
        [x, y, z] in 0..1 of the FOV picks the slices (default: the planes
        with the most signal). png_filename also saves the picture in the
        output directory."""
        png, info = render_phantom_file(design, path, slice_center, png_filename)
        text = json.dumps(info, indent=1)
        if png is None:
            return text
        return [_image_class()(data=png, format="png"), text]

    @tool()
    def get_mouse_schema() -> Dict[str, Any]:
        """Mouse perfusion phantom: every configuration field with unit,
        default and meaning; compounds per nucleus with their pools
        (absolute ppm, offset in Hz, T1, T2*); tissue labels; and what is
        not modelled (e.g. bicarbonate)."""
        return mouse.mouse_phantom_schema()

    @tool()
    def default_mouse_phantom(
        nucleus: str = "C13",
        compound: Optional[str] = None,
        field_strength_t: float = 7.0,
    ) -> Dict[str, Any]:
        """The GUI designer's default mouse as an editable design. nucleus
        C13 (compound pyruvate, lactate, z_ompd, contrast_agent) or H1
        (none = tissue water, contrast_agent = Gd DCE)."""
        return mouse.default_mouse_phantom(nucleus, compound, field_strength_t)

    @tool()
    def validate_mouse_phantom(design: Dict[str, Any]) -> Dict[str, Any]:
        """Check a mouse design (only the fields you change are needed).
        Returns valid, errors and warnings with field paths, and a summary:
        voxel size, dose (µmol, mmol/kg), polarization in %, pools with
        absolute ppm and offset Hz, kPL/kPA per organ, excretion."""
        return mouse.validate_mouse_phantom(design)

    @tool()
    def save_mouse_phantom(
        design: Dict[str, Any], filename: str, overwrite: bool = False
    ) -> Dict[str, Any]:
        """Validate, build and save a mouse design as .npz the GUI loads.
        Writes only into the server's output directory; filename must be a
        bare name such as 'mouse_pyruvate.npz'."""
        return save_mouse_phantom_file(design, filename, overwrite)

    @tool()
    def render_mouse_phantom(
        design: Optional[Dict[str, Any]] = None,
        path: Optional[str] = None,
        slice_center: Optional[List[float]] = None,
        png_filename: Optional[str] = None,
    ):
        """Picture of a mouse phantom: tissue labels in axial/coronal
        (through the kidneys) and sagittal (midline) slices, the injected
        compound per organ over time, and the pools in a kidney cortex
        voxel. The caption lists peak times. Give a design or a file path;
        png_filename also saves the picture in the output directory."""
        png, info = render_mouse_file(design, path, slice_center, png_filename)
        text = json.dumps(info, indent=1)
        if png is None:
            return text
        return [_image_class()(data=png, format="png"), text]

    @tool()
    def list_sequences() -> List[Dict[str, Any]]:
        """Sequences the simulator can build: name, kind (imaging,
        spectroscopy, ...), one-line summary and the GUI source name."""
        return sequences.list_sequences()

    @tool()
    def get_sequence_schema(sequence: str) -> Dict[str, Any]:
        """JSON Schema of a design for one sequence: every parameter with
        type, default and unit, the scanner limits, and the builder's full
        documentation in x-builder-documentation."""
        return sequences.sequence_design_schema(sequence)

    @tool()
    def default_sequence(
        sequence: str, nucleus: Optional[str] = None
    ) -> Dict[str, Any]:
        """A complete design with every parameter at its default; it builds.
        nucleus defaults to H1 (C13 for spsp_epi)."""
        return sequences.default_sequence(sequence, nucleus)

    @tool()
    def list_sequence_examples() -> List[Dict[str, Any]]:
        """Example sequence designs that the simulator's tests build."""
        return sequences.list_sequence_examples()

    @tool()
    def get_sequence_example(name: str) -> Dict[str, Any]:
        """One sequence example: title, description and the full design."""
        return sequences.get_sequence_example(name)

    @tool()
    def validate_sequence(design: Dict[str, Any]) -> Dict[str, Any]:
        """Check a sequence design by building it and running the Pulseq
        timing check. Returns valid, errors and warnings (field path,
        message, suggestion) and a summary: realized TE/TR, FOV, matrix,
        voxel size, duration, RF/ADC counts, dwell, peak gradient (mT/m),
        slew (T/m/s) and B1 (µT). For spsp_epi, summary.spsp adds per pulse
        duration, spectral bandwidth, B1 and leak, the flip angle every
        metabolite gets from every pulse, the frame cycle and the temporal
        resolution per metabolite."""
        return sequences.validate_sequence_design(design)

    @tool()
    def save_sequence(
        design: Dict[str, Any], filename: str, overwrite: bool = False
    ) -> Dict[str, Any]:
        """Validate and save a design as a Pulseq .seq file the GUI loads,
        plus <name>.design.json next to it. Writes only into the server's
        output directory; filename must be a bare name like 'flash.seq'."""
        return save_sequence_file(design, filename, overwrite)

    @tool()
    def load_sequence(path: str) -> Dict[str, Any]:
        """Read a .seq file (bare name: output directory; else absolute
        path): summary of timing, RF, gradients and ADC, plus the editable
        design when it was written by save_sequence."""
        return sequences.load_sequence_report(resolve_sequence_path(path))

    @tool()
    def load_project(
        path: str, extract_result: Optional[str] = None, overwrite: bool = False
    ) -> Dict[str, Any]:
        """Open a GUI project (.blochproj; bare name: output directory, else
        absolute path) and say what it holds: the phantom (summary, and the
        editable design for mouse and designer phantoms), the stored
        sequence (summary of TR/TE/FOV/matrix/flip, the GUI sequence and its
        form settings), B1 maps, the stored result and simulate_options
        (time step, spoiler, noise) that match the project.
        Every tool that takes phantom_path or sequence_path accepts the
        project itself, so check_study / simulate / render_sequence /
        point_spread_function work on its phantom and sequence directly.
        extract_result="name.nc" writes the stored result into the output
        directory for render_simulation, analyze_simulation and
        export_simulation. The GUI form is not a sequence design: to change
        the sequence, rebuild it with default_sequence from gui_settings."""
        return load_project_file(path, extract_result, overwrite)

    @tool()
    def render_sequence(
        design: Optional[Dict[str, Any]] = None,
        path: Optional[str] = None,
        time_window_ms: Optional[List[float]] = None,
        png_filename: Optional[str] = None,
    ):
        """Sequence diagram: RF |B1| and phase, Gx/Gy/Gz in mT/m, ADC shaded.
        Give either a design or a .seq path. Default window: from the start
        to the first RF pulse after the first readout (one TR with
        preparation); time_window_ms [start, end] shows another part.
        For spsp_epi without time_window_ms: one frame cycle (which
        metabolite when) and the spectral profile of every pulse with the
        metabolite lines marked.
        png_filename also saves the picture in the output directory."""
        png, info = render_sequence_file(design, path, time_window_ms, png_filename)
        text = json.dumps(info, indent=1)
        if png is None:
            return text
        return [_image_class()(data=png, format="png"), text]

    @tool()
    def render_kspace(
        design: Optional[Dict[str, Any]] = None,
        path: Optional[str] = None,
        plane: Optional[str] = None,
        frame: Optional[int] = None,
        readouts: Optional[List[int]] = None,
        imperfections: Optional[Dict[str, Any]] = None,
        psf: Optional[bool] = None,
        png_filename: Optional[str] = None,
    ):
        """k-space trajectory of a sequence (design, or a .seq/.blochproj
        path), integrated from every excitation as the GUI's k-Space tab.
        Plots the paths of the shown readouts in a plane ("xy", "xz", "yz";
        default: the two axes with the largest extent) coloured first→last,
        the nominal k_max = matrix/(2 FOV) box, the gradients around the
        first shown readout and, when computed, the sampling PSF (dB).
        Shows frame 0 of the detected image by default; frame=i or
        readouts=[first, last] (1-based) pick others. Returns the detected
        acquisition (kind, frames, FOV, matrix), RF pulse roles, readout
        shape (cartesian_line/radial/spiral/...), samples, dwell, k-centre
        time after excitation, max |k| against nominal (coverage), peak
        gradient and slew, and the sampling PSF peak (non-Cartesian: largest
        gap per FOV, alias-free FOV). psf: null = when <= 40000 samples.
        imperfections {delay_s: [x,y,z], scale: [x,y,z], eddy_amplitudes,
        eddy_time_constants_s} overlays the ideal path dashed and reports
        the largest deviation in k-space cells."""
        png, info = render_kspace_file(
            design, path, plane, frame, readouts, imperfections, psf, png_filename
        )
        text = json.dumps(info, indent=1)
        if png is None:
            return text
        return [_image_class()(data=png, format="png"), text]

    @tool()
    def export_simulation(
        path: str,
        formats: Optional[List[str]] = None,
        directory: Optional[str] = None,
        base_name: Optional[str] = None,
        paravision_version: Optional[str] = None,
        method_name: Optional[str] = None,
        anonymize: bool = False,
        include_pools: bool = True,
        include_phase: bool = True,
        overwrite: bool = False,
    ) -> Dict[str, Any]:
        """Export a simulation result (.nc from simulate or load_project) as
        the GUI's Export dialog: formats from netcdf, notebook (Jupyter
        notebook that loads the NetCDF), hdf5, npz, bruker (ParaVision study
        with method, acqp, fid/rawdata and 2dseq), dicom (one file per
        image), nifti (+ JSON sidecar); default netcdf + notebook. Writes
        into directory (a folder of the output directory, default
        <result>_export) with base_name (default the result name). bruker:
        paravision_version "7.0.0" (default), "6.0.1", "5.1" or "360.3.6";
        method_name overrides the method chosen from the acquisition
        (Bruker:FLASH/EPI/MGE/CSI/SPIRAL/NSPECT). Each bruker export adds a new
        timestamped study folder. dicom/nifti need a
        reconstructable image (Cartesian, spiral, radial or CSI).
        include_pools adds one series per metabolite pool, include_phase
        phase images. Returns the written paths, the Bruker method and
        warnings."""
        return export_simulation_file(
            path,
            formats,
            directory,
            base_name,
            paravision_version,
            method_name,
            anonymize,
            include_pools,
            include_phase,
            overwrite,
        )

    @tool()
    def check_study(
        phantom: Optional[Dict[str, Any]] = None,
        phantom_path: Optional[str] = None,
        sequence: Optional[Dict[str, Any]] = None,
        sequence_path: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Does this sequence suit this phantom? Fast (no simulation).
        Give the phantom as a design (shapes or mouse) or a file, the
        sequence as a design or a .seq. Returns ok, errors (nucleus or field
        mismatch, invalid inputs) and warnings (peaks outside the receiver
        bandwidth, chemical-shift displacement, empty slice, object outside
        or far smaller than the FOV, coarse phantom voxels, HP magnetization
        used up, bolus peak outside the acquisition, missing metabolites),
        plus peaks (absolute ppm, Hz from the receiver), receiver, geometry,
        hyperpolarization_budget, bolus_timing and runtime.estimated_s."""
        return check_study_report(phantom, phantom_path, sequence, sequence_path)

    @tool()
    def simulate(
        filename: str,
        phantom: Optional[Dict[str, Any]] = None,
        phantom_path: Optional[str] = None,
        sequence: Optional[Dict[str, Any]] = None,
        sequence_path: Optional[str] = None,
        snr: Optional[float] = None,
        noise_seed: int = 0,
        spoiler_mode: str = "ideal",
        simulation_timestep_s: float = 2e-5,
        wait_s: float = 50.0,
        overwrite: bool = False,
        spin_sampling: Optional[List[int]] = None,
        motion_timestep_s: Optional[float] = None,
        motion_seed: Optional[int] = None,
        sequence_kernel: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Run the Bloch simulation of a sequence on a phantom, as the GUI
        does, and save the result as filename (bare name ending in .nc) in
        the output directory. Runs check_study first and refuses on errors.
        Waits up to wait_s (max 240); a longer run returns job_id, progress
        and eta_s: call simulation_status. When done, summary describes the
        reconstruction (images per pool, spectral peaks in ppm, time course
        per repetition and metabolite). snr adds receiver noise: the
        single-scan SNR of the whole object's ideal 90 degree FID (GUI
        relative mode), so one image voxel sees far less; spoiler_mode
        "ideal" or "physical". For moving-spin phantoms (diffusion / ASL),
        pass spin_sampling [nx, ny, nz] (e.g. [8, 8, 1] for DWI, [3, 3, 8]
        for 3D ASL), optional motion_timestep_s / motion_seed, and
        sequence_kernel="metal" for Apple Silicon GPU acceleration."""
        return simulate_study(
            filename,
            phantom,
            phantom_path,
            sequence,
            sequence_path,
            snr,
            noise_seed,
            spoiler_mode,
            simulation_timestep_s,
            wait_s,
            overwrite,
            spin_sampling=spin_sampling,
            motion_timestep_s=motion_timestep_s,
            motion_seed=motion_seed,
            sequence_kernel=sequence_kernel,
        )

    @tool()
    def simulation_status(job_id: str, wait_s: float = 30.0) -> Dict[str, Any]:
        """Progress of a simulate, sweep_study or point_spread_function job
        (waits up to wait_s for it to end): status starting/running/done/
        failed/cancelled, progress, eta_s; when done, result_path, png_path
        (sweeps, PSFs) and the summary or table."""
        return simulation_status_report(job_id, wait_s)

    @tool()
    def cancel_simulation(job_id: str) -> Dict[str, Any]:
        """Stop a running simulate, sweep_study or point_spread_function job."""
        return cancel_simulation_job(job_id)

    @tool()
    def render_simulation(
        path: Optional[str] = None,
        job_id: Optional[str] = None,
        repetition: Optional[int] = None,
        png_filename: Optional[str] = None,
    ):
        """Picture of a simulation result (.nc path or finished job_id):
        FID and spectrum in ppm for one voxel (slice FID, PRESS), metabolite
        maps and the summed spectrum for CSI, the image and one per pool for
        imaging, frames with a time course per metabolite for dynamic and
        SPSP series (repetition picks one frame instead), three central
        slices for 3D. png_filename also saves it in the output directory."""
        png, info = render_simulation_file(path, job_id, repetition, png_filename)
        text = json.dumps(info, indent=1)
        if png is None:
            return text
        return [_image_class()(data=png, format="png"), text]

    @tool()
    def analyze_simulation(
        path: Optional[str] = None,
        job_id: Optional[str] = None,
        roi: Optional[Dict[str, Any]] = None,
        slice_index: int = 0,
        phantom_path: Optional[str] = None,
        png_filename: Optional[str] = None,
    ):
        """Numbers from a simulation result (.nc path or finished job_id) in
        a region of interest. roi is one of {"region": "kidney"} (organ or
        tissue of a mouse/head phantom, shape name of a phantom design; all
        matching labels, e.g. "kidney" = both cortices and medullae),
        {"box_mm": {"x": [lo, hi], "y": [...], "z": [...]}} in scanner mm
        (missing axes unbounded), {"voxel": [row, col]}, or omitted for the
        whole image; "min_coverage" (default 0.5) is the share of a voxel
        the region must fill. Returns per metabolite the ROI time course
        (peak, peak_t_s, auc, auc ratio to the first, purity = own share of
        the signal) for dynamic/SPSP series, ROI spectrum peak heights for
        CSI, mean/std/max for single images, SNR when noise was added, and a
        picture of the ROI outline and curves. phantom_path gives the
        phantom of results saved without a design."""
        png, info = analyze_simulation_file(
            path, job_id, roi, slice_index, phantom_path, png_filename
        )
        text = json.dumps(sequences._json_ready(info), indent=1)
        if png is None:
            return text
        return [_image_class()(data=png, format="png"), text]

    @tool()
    def sweep_study(
        filename: str,
        parameter: str,
        values: List[Any],
        phantom: Optional[Dict[str, Any]] = None,
        phantom_path: Optional[str] = None,
        sequence: Optional[Dict[str, Any]] = None,
        sequence_path: Optional[str] = None,
        roi: Optional[Dict[str, Any]] = None,
        slice_index: int = 0,
        save_results: bool = False,
        snr: Optional[float] = None,
        noise_seed: int = 0,
        spoiler_mode: str = "ideal",
        simulation_timestep_s: float = 2e-5,
        wait_s: float = 50.0,
        overwrite: bool = False,
    ) -> Dict[str, Any]:
        """Simulate one study for up to 12 values of one design parameter
        and tabulate analyze_simulation's ROI metrics per value. parameter
        is a dotted path into the design, starting with "sequence." or
        "phantom." (e.g. "sequence.parameters.flip_angle_deg",
        "sequence.parameters.metabolites[1].flip_angle_deg",
        "phantom.left_cortex_kpl_s_inv"); the swept side must be a design, not a
        file. Runs as a job (refused above 1 h total); filename ends in
        .sweep.json and receives the table, a .sweep.png plots the metrics
        against the value. save_results also keeps each run as
        <name>_NN.nc. A value that makes the study invalid gives an error
        row. Poll with simulation_status."""
        return sweep_study_start(
            filename,
            parameter,
            values,
            phantom,
            phantom_path,
            sequence,
            sequence_path,
            roi,
            slice_index,
            save_results,
            snr,
            noise_seed,
            spoiler_mode,
            simulation_timestep_s,
            wait_s,
            overwrite,
        )

    @tool()
    def point_spread_function(
        filename: str,
        sequence: Optional[Dict[str, Any]] = None,
        sequence_path: Optional[str] = None,
        position_mm: Optional[List[float]] = None,
        t1_s: float = 1e6,
        t2_s: float = 1e6,
        t2_star_s: Optional[float] = None,
        off_resonance_hz: float = 0.0,
        polarization_enhancement: Optional[float] = None,
        frame: int = 0,
        slice_profile: bool = True,
        simulation_timestep_s: float = 2e-5,
        wait_s: float = 50.0,
        overwrite: bool = False,
    ) -> Dict[str, Any]:
        """Effective resolution of a sequence: Bloch-simulates a point
        source (position_mm in scanner mm, T1/T2/T2*, off-resonance; HP with
        polarization_enhancement, which uses up the magnetization) and
        reconstructs it. Returns per encoding axis FWHM in mm and voxels,
        broadening against flat k-space weighting, peak shift, peak sidelobe
        ratio; peak efficiency and energy in the source voxel; the spectral
        line for CSI; for 2D sequences the slice profile per frame (FWHM vs
        nominal thickness, centre shift, out-of-slice fraction). Runs as a
        job; filename ends in .psf.json, a .psf.png shows the profiles."""
        return point_spread_start(
            filename,
            sequence,
            sequence_path,
            position_mm,
            t1_s,
            t2_s,
            t2_star_s,
            off_resonance_hz,
            polarization_enhancement,
            frame,
            slice_profile,
            simulation_timestep_s,
            wait_s,
            overwrite,
        )

    @server.resource(
        "blochsim://guide/sequence", name="sequence-guide", mime_type="text/markdown"
    )
    def sequence_guide_resource() -> str:
        return SEQUENCE_GUIDE

    @server.resource(
        "blochsim://schema/phantom-design",
        name="phantom-design-schema",
        mime_type="application/json",
    )
    def schema_resource() -> str:
        return json.dumps(phantom_design_schema(), indent=2)

    @server.resource(
        "blochsim://guide/phantom", name="phantom-guide", mime_type="text/markdown"
    )
    def guide_resource() -> str:
        return PHANTOM_GUIDE

    @server.resource(
        "blochsim://examples/{name}",
        name="phantom-example",
        mime_type="application/json",
    )
    def example_resource(name: str) -> str:
        return json.dumps(catalog.get_example(name), indent=2)

    return server


def main() -> None:
    build_server().run()


if __name__ == "__main__":
    main()
