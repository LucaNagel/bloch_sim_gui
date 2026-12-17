"""Read GUI project files (``.blochproj``) for the agent API.

A project is a zip archive written by the GUI (:mod:`blochsimulator.project_io`)
with the phantom, the generated sequence program, the GUI settings and the
last simulation result.  This module reads its parts one at a time, so a
phantom or a sequence can come from a project without loading the stored
result.
"""

from __future__ import annotations

import io
import json
import tempfile
import zipfile
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import numpy as np

from . import sequences

PROJECT_SUFFIX = ".blochproj"

# GUI sequence source (combo text) → prefix of its controls in the saved state.
SOURCE_PREFIXES = {
    "Internal FID": "fid_",
    "EPI": "epi_",
    "CSI": "csi_",
    "bSSFP (3D)": "bssfp_",
    "SS-bSSFP (3D)": "ss_bssfp_",
    "Radial ME-bSSFP (3D)": "radial_me_",
    "ME-bSSFP (3D, Cartesian)": "me_bssfp_",
    "FLASH (2D)": "flash_",
    "EPSI / MGE (2D)": "epsi_",
    "RF + Slice Selection": "slice_selection_",
    "PRESS (single voxel)": "press_",
    "Inversion Recovery (2D)": "ir_",
    "Slice-selective FID (spectroscopy)": "slice_fid_",
    "RARE / TSE (2D)": "rare_",
}

# Program source written by the GUI builders → the same prefixes, for
# projects whose combo text changed between versions.
PROGRAM_PREFIXES = {
    "internal-fid": "fid_",
    "internal-cartesian-epi": "epi_",
    "internal-spiral": "epi_",
    "internal-csi": "csi_",
    "internal-bssfp-3d": "bssfp_",
    "internal-spectral-selective-bssfp-3d": "ss_bssfp_",
    "internal-radial-me-bssfp-3d": "radial_me_",
    "internal-me-bssfp-3d": "me_bssfp_",
    "internal-flash-2d": "flash_",
    "internal-epsi-mge-2d": "epsi_",
    "internal-rf-slice-selection": "slice_selection_",
    "internal-press": "press_",
    "internal-inversion-recovery-2d": "ir_",
    "internal-slice-fid": "slice_fid_",
    "internal-rare-2d": "rare_",
}

# Controls outside any sequence prefix that still shape the simulation.
GENERAL_CONTROLS = (
    "nucleus",
    "sequence_reference_ppm",
    "simulation_timestep_us",
    "signal_weighting",
)


def is_project_path(path) -> bool:
    return str(path).lower().endswith(PROJECT_SUFFIX)


def _manifest(archive: zipfile.ZipFile) -> Dict[str, Any]:
    from ..project_io import FORMAT, VERSION

    try:
        manifest = json.loads(archive.read("manifest.json"))
    except KeyError as error:
        raise ValueError("this is not a Bloch Simulator project file") from error
    if manifest.get("format") != FORMAT:
        raise ValueError("this is not a Bloch Simulator project file")
    if int(manifest.get("version", 0)) > VERSION:
        raise ValueError("this project was saved by a newer Bloch Simulator")
    return manifest


def _open(path) -> zipfile.ZipFile:
    try:
        return zipfile.ZipFile(path, "r")
    except zipfile.BadZipFile as error:
        raise ValueError(f"{path} is not a Bloch Simulator project file") from error


def _arrays(archive: zipfile.ZipFile):
    """The project's array store; arrays are read only when accessed."""
    return np.load(io.BytesIO(archive.read("arrays.npz")), allow_pickle=False)


def load_project_phantom(path):
    """The phantom stored in a project, named as in the GUI."""
    from .preview import load_phantom_object

    with _open(path) as archive:
        manifest = _manifest(archive)
        entry = manifest.get("phantom_entry")
        if not entry:
            raise ValueError(f"{Path(path).name} holds no phantom")
        with tempfile.TemporaryDirectory() as directory:
            target = Path(directory) / "phantom.npz"
            target.write_bytes(archive.read(entry))
            phantom = load_phantom_object(target)
    name = manifest.get("phantom_name")
    if name is not None:
        phantom.name = str(name)
    return phantom


def load_project_program(path):
    """The generated sequence program stored in a project."""
    from ..project_io import _program_from_data

    with _open(path) as archive:
        manifest = _manifest(archive)
        if not manifest.get("program"):
            raise ValueError(
                f"{Path(path).name} holds no sequence: generate one in the GUI "
                "and save the project again"
            )
        with _arrays(archive) as arrays:
            return _program_from_data(manifest["program"], arrays)


def load_project_result(path, phantom=None):
    """The stored sequence simulation result, or ``None``."""
    from ..project_io import _result_from_data
    from ..sequence.result import SequenceSimulationResult

    with _open(path) as archive:
        manifest = _manifest(archive)
        data = manifest.get("sequence_result")
        if not data or data.get("kind") != "sequence":
            return None
        with _arrays(archive) as arrays:
            result = _result_from_data(data, arrays, phantom)
    return result if isinstance(result, SequenceSimulationResult) else None


def _control_value(entry):
    if not isinstance(entry, dict):
        return entry
    kind = entry.get("type")
    if kind == "combo":
        return entry.get("text")
    if kind == "checked":
        return bool(entry.get("value"))
    return entry.get("value")


def gui_sequence_settings(
    state: Dict[str, Any], program_source: Optional[str]
) -> Tuple[Optional[str], Dict[str, Any], Dict[str, Any]]:
    """GUI sequence name, its own controls (prefix removed), general ones."""
    controls = state.get("sequence_controls") or {}
    name = _control_value(controls.get("sequence_source"))
    prefix = SOURCE_PREFIXES.get(str(name)) or PROGRAM_PREFIXES.get(str(program_source))
    own: Dict[str, Any] = {}
    if prefix:
        for key, entry in controls.items():
            if key.startswith(prefix) and not key.endswith(("_selector", "_slider")):
                own[key[len(prefix) :]] = _control_value(entry)
    general = {
        key: _control_value(controls[key])
        for key in GENERAL_CONTROLS
        if key in controls
    }
    return name, own, general


def simulation_options(state: Dict[str, Any]) -> Dict[str, Any]:
    """simulate() options that reproduce the project's GUI settings."""
    controls = state.get("sequence_controls") or {}
    options: Dict[str, Any] = {}
    timestep = _control_value(controls.get("simulation_timestep_us"))
    if isinstance(timestep, (int, float)) and timestep > 0:
        options["simulation_timestep_s"] = round(float(timestep) * 1e-6, 12)
    spoiler = (state.get("spoiler_configuration") or {}).get("mode")
    if spoiler in {"ideal", "physical"}:
        options["spoiler_mode"] = spoiler
    noise = state.get("receiver_noise") or {}
    mode = str(noise.get("mode", "off"))
    if mode == "relative":
        try:
            options["snr"] = float(noise.get("snr"))
        except (TypeError, ValueError):
            pass
        options["noise_seed"] = int(noise.get("seed") or 0)
    elif mode != "off":
        options["noise_note"] = (
            f"the project adds receiver noise in {mode!r} mode, which the MCP "
            "simulate tool does not offer; only its relative SNR mode"
        )
    return options


def project_nucleus(program, state, phantom_nucleus=None) -> str:
    """Nucleus of a project's sequence: program, GUI setting, then phantom."""
    definitions = dict(program.metadata.get("definitions", {}) or {})
    controls = state.get("sequence_controls") or {}
    return str(
        definitions.get("Nucleus")
        or _control_value(controls.get("nucleus"))
        or (state.get("tissue") or {}).get("nucleus")
        or phantom_nucleus
        or "H1"
    )


def load_project_nucleus(path) -> str:
    """Nucleus of the sequence stored in the project at ``path``."""
    program = load_project_program(path)
    with _open(path) as archive:
        state = _manifest(archive).get("state") or {}
    return project_nucleus(program, state)


def project_report(path: Path) -> Dict[str, Any]:
    """Everything an assistant needs to reuse a project's parts."""
    from ..project_io import read_project_metadata

    metadata = read_project_metadata(path)
    with _open(path) as archive:
        manifest = _manifest(archive)
    state = manifest.get("state") or {}
    report: Dict[str, Any] = {
        "path": str(path),
        "name": metadata.get("name"),
        "saved_at": metadata.get("saved_at"),
        "application_version": metadata.get("application_version"),
        "workspace_mode": metadata.get("workspace_mode"),
    }

    if manifest.get("phantom_entry"):
        from .preview import load_phantom_report

        phantom = load_phantom_report(path)
        phantom.pop("path", None)
        if phantom.get("kind") == "mouse":
            phantom["note"] = (
                "A mouse perfusion phantom: phantom_path=<this project> uses it "
                "as is; to change it, edit design and pass it as phantom."
            )
        report["phantom"] = phantom
    else:
        report["phantom"] = None

    program_data = manifest.get("program")
    if program_data:
        program = load_project_program(path)
        definitions = dict(program.metadata.get("definitions", {}) or {})
        name, own, general = gui_sequence_settings(state, program.source)
        phantom_nucleus = ((report["phantom"] or {}).get("summary") or {}).get(
            "nucleus"
        )
        nucleus = project_nucleus(program, state, phantom_nucleus)
        summary = sequences.summarize_program(program, definitions, nucleus)
        summary.pop("_warnings", None)
        report["sequence"] = {
            "gui_sequence": name,
            "program_source": program.source,
            "summary": sequences._json_ready(summary),
            "gui_settings": sequences._json_ready(own),
            "general_settings": sequences._json_ready(general),
            "note": (
                "sequence_path=<this project> simulates the stored program as "
                "it is. The GUI form is not a sequence design: to change the "
                "sequence, start from default_sequence and set the parameters "
                "from gui_settings and summary."
            ),
        }
    else:
        report["sequence"] = None

    for key, label in (("tx", "transmit"), ("rx", "receive")):
        if (manifest.get("b1") or {}).get(key):
            report.setdefault("b1_maps", []).append(label)
    if "b1_maps" in report:
        report["b1_note"] = (
            "the project has B1 maps; simulations started here use a uniform "
            "B1, so they differ from the GUI's where the maps matter"
        )

    result = manifest.get("sequence_result") or {}
    contents = metadata.get("contents") or {}
    stored = dict(contents.get("sequence_result") or {})
    stored.pop("metadata_keys", None)
    report["stored_result"] = {"present": result.get("kind") == "sequence", **stored}
    if report["stored_result"]["present"]:
        report["stored_result"]["how_to_use"] = (
            "load_project(path, extract_result='name.nc') writes it as a "
            "result the render_simulation, analyze_simulation and "
            "export_simulation tools read"
        )
    if result and result.get("kind") != "sequence":
        report["stored_result"]["note"] = (
            f"the stored result is a {result.get('kind')} result, which only "
            "the GUI shows"
        )
    report["simulate_options"] = simulation_options(state)
    return report


def extract_result(project: Path, target: Path) -> Dict[str, Any]:
    """Write the project's stored result as ``target`` (.nc) with a sidecar."""
    from . import simulation

    phantom = None
    try:
        phantom = load_project_phantom(project)
    except ValueError:
        pass
    result = load_project_result(project, phantom)
    if result is None:
        raise ValueError(f"{project.name} holds no sequence simulation result")
    with _open(project) as archive:
        state = _manifest(archive).get("state") or {}
    target.parent.mkdir(parents=True, exist_ok=True)
    result.save(target)
    summary = simulation.summarize_result(result)
    sidecar = {
        "phantom": {"path": str(project)} if phantom is not None else None,
        "phantom_design": None,
        "sequence": {"path": str(project)},
        "sequence_design": None,
        "options": simulation_options(state),
        "summary": summary,
        "source_project": str(project),
    }
    simulation.study_sidecar_path(target).write_text(
        json.dumps(sequences._json_ready(sidecar), indent=1), encoding="utf-8"
    )
    return {"result_path": str(target), "summary": summary}
