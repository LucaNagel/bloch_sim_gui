"""MCP server that lets AI assistants build and check phantoms and sequences.

Run it with ``blochsim-mcp`` (stdio).  It needs the optional ``mcp`` package:
``pip install "blochsimulator[mcp]"``.

Files are only written by the ``save_*`` and ``render_*`` tools, and only
into one directory: ``$BLOCHSIM_MCP_OUTPUT_DIR`` or, without it,
``./blochsim_phantoms``.  ``load_phantom`` and ``load_sequence`` read files by
name from that directory or by absolute path.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Dict, List, Optional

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
Bloch Simulator: reference and checks for MRI/MRS phantom and sequence
designs.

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
Simulate a sequence on a phantom in the GUI.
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


def resolve_sequence_path(path: str) -> Path:
    candidate = Path(path).expanduser()
    if not candidate.is_absolute():
        candidate = output_directory() / candidate
    if not candidate.name.lower().endswith(".seq"):
        raise ValueError("sequence files end in .seq")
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


def _image_class():
    try:  # mcp >= 2
        from mcp.server.mcpserver import Image
    except ImportError:  # mcp 1.x
        from mcp.server.fastmcp import Image
    return Image


def build_server():
    MCPServer = _load_server_class()
    server = MCPServer("blochsimulator", instructions=INSTRUCTIONS)

    @server.tool()
    def get_phantom_schema() -> Dict[str, Any]:
        """JSON Schema of a phantom design, with units and limits per field."""
        return phantom_design_schema()

    @server.tool()
    def list_nuclei(field_strength_t: Optional[float] = None) -> List[Dict[str, Any]]:
        """Supported nuclei: gyromagnetic ratio, spin, default compound, and
        the Larmor frequency when field_strength_t (tesla) is given."""
        return catalog.list_nuclei(field_strength_t)

    @server.tool()
    def list_compounds(nucleus: Optional[str] = None) -> List[Dict[str, Any]]:
        """Curated compounds (H1, C13, P31) with absolute chemical shift (ppm),
        T1, T2* and literature sources. Omit nucleus to list all."""
        return catalog.list_compounds(nucleus)

    @server.tool()
    def list_examples() -> List[Dict[str, Any]]:
        """Example phantom designs that the simulator's tests load and simulate."""
        return catalog.list_examples()

    @server.tool()
    def get_example(name: str) -> Dict[str, Any]:
        """One example: title, description and the full design."""
        return catalog.get_example(name)

    @server.tool()
    def default_phantom(
        nucleus: str,
        field_strength_t: float,
        spectral_reference_ppm: Optional[float] = None,
    ) -> Dict[str, Any]:
        """The GUI's default sphere for a nucleus as an editable design."""
        return catalog.default_phantom(
            nucleus, field_strength_t, spectral_reference_ppm
        )

    @server.tool()
    def validate_phantom(design: Dict[str, Any], build: bool = False) -> Dict[str, Any]:
        """Check a phantom design. Returns valid, errors and warnings (each
        with a field path, message and suggestion) and a summary with voxel
        size and every peak's absolute ppm and offset in Hz. build=true also
        rasterizes small designs (up to 300k voxels) as before a simulation."""
        return validate_phantom_design(design, build=build)

    @server.tool()
    def save_phantom(
        design: Dict[str, Any], filename: str, overwrite: bool = False
    ) -> Dict[str, Any]:
        """Validate, build and save a design as a phantom file (.npz or .h5)
        that the GUI can load. Writes only into the server's output
        directory; filename must be a bare name such as 'tumour.npz'."""
        return save_phantom_file(design, filename, overwrite)

    @server.tool()
    def load_phantom(path: str) -> Dict[str, Any]:
        """Read a phantom file (.npz, .h5, .hdf5, .nc): a bare name is looked
        up in the output directory, otherwise give an absolute path. Returns
        a summary (matrix, FOV, components with voxel counts and extent in
        mm) and the editable design: kind "shapes" (designer, edit with
        validate_phantom) or kind "mouse" (edit with validate_mouse_phantom)."""
        return load_phantom_report(resolve_phantom_path(path))

    @server.tool()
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

    @server.tool()
    def get_mouse_schema() -> Dict[str, Any]:
        """Mouse perfusion phantom: every configuration field with unit,
        default and meaning; compounds per nucleus with their pools
        (absolute ppm, offset in Hz, T1, T2*); tissue labels; and what is
        not modelled (e.g. bicarbonate)."""
        return mouse.mouse_phantom_schema()

    @server.tool()
    def default_mouse_phantom(
        nucleus: str = "C13",
        compound: Optional[str] = None,
        field_strength_t: float = 7.0,
    ) -> Dict[str, Any]:
        """The GUI designer's default mouse as an editable design. nucleus
        C13 (compound pyruvate, lactate, z_ompd, contrast_agent) or H1
        (none = tissue water, contrast_agent = Gd DCE)."""
        return mouse.default_mouse_phantom(nucleus, compound, field_strength_t)

    @server.tool()
    def validate_mouse_phantom(design: Dict[str, Any]) -> Dict[str, Any]:
        """Check a mouse design (only the fields you change are needed).
        Returns valid, errors and warnings with field paths, and a summary:
        voxel size, dose (µmol, mmol/kg), polarization in %, pools with
        absolute ppm and offset Hz, kPL/kPA per organ, excretion."""
        return mouse.validate_mouse_phantom(design)

    @server.tool()
    def save_mouse_phantom(
        design: Dict[str, Any], filename: str, overwrite: bool = False
    ) -> Dict[str, Any]:
        """Validate, build and save a mouse design as .npz the GUI loads.
        Writes only into the server's output directory; filename must be a
        bare name such as 'mouse_pyruvate.npz'."""
        return save_mouse_phantom_file(design, filename, overwrite)

    @server.tool()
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

    @server.tool()
    def list_sequences() -> List[Dict[str, Any]]:
        """Sequences the simulator can build: name, kind (imaging,
        spectroscopy, ...), one-line summary and the GUI source name."""
        return sequences.list_sequences()

    @server.tool()
    def get_sequence_schema(sequence: str) -> Dict[str, Any]:
        """JSON Schema of a design for one sequence: every parameter with
        type, default and unit, the scanner limits, and the builder's full
        documentation in x-builder-documentation."""
        return sequences.sequence_design_schema(sequence)

    @server.tool()
    def default_sequence(
        sequence: str, nucleus: Optional[str] = None
    ) -> Dict[str, Any]:
        """A complete design with every parameter at its default; it builds.
        nucleus defaults to H1 (C13 for spsp_epi)."""
        return sequences.default_sequence(sequence, nucleus)

    @server.tool()
    def list_sequence_examples() -> List[Dict[str, Any]]:
        """Example sequence designs that the simulator's tests build."""
        return sequences.list_sequence_examples()

    @server.tool()
    def get_sequence_example(name: str) -> Dict[str, Any]:
        """One sequence example: title, description and the full design."""
        return sequences.get_sequence_example(name)

    @server.tool()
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

    @server.tool()
    def save_sequence(
        design: Dict[str, Any], filename: str, overwrite: bool = False
    ) -> Dict[str, Any]:
        """Validate and save a design as a Pulseq .seq file the GUI loads,
        plus <name>.design.json next to it. Writes only into the server's
        output directory; filename must be a bare name like 'flash.seq'."""
        return save_sequence_file(design, filename, overwrite)

    @server.tool()
    def load_sequence(path: str) -> Dict[str, Any]:
        """Read a .seq file (bare name: output directory; else absolute
        path): summary of timing, RF, gradients and ADC, plus the editable
        design when it was written by save_sequence."""
        return sequences.load_sequence_report(resolve_sequence_path(path))

    @server.tool()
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
