"""MCP server that lets AI assistants look up and check phantom designs.

Run it with ``blochsim-mcp`` (stdio).  It needs the optional ``mcp`` package:
``pip install "blochsimulator[mcp]"``.

Files are only written by ``save_phantom`` and ``render_phantom``, and only
into one directory: ``$BLOCHSIM_MCP_OUTPUT_DIR`` or, without it,
``./blochsim_phantoms``.  ``load_phantom`` reads phantom files by name from
that directory or by absolute path.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Dict, List, Optional

from . import catalog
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
Bloch Simulator: reference and checks for MRI/MRS phantom designs.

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
        mm) and, for files made by the designer, the editable design."""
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
