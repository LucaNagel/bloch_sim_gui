"""Export a saved simulation result as the GUI's Export dialog does.

A result ``.nc`` written by the MCP server is read back into a
:class:`SequenceSimulationResult`; its ``.study.json`` sidecar names the
phantom and sequence, which the Bruker export uses for geometry and method
parameters. :func:`perform_sequence_export` then writes NetCDF, a notebook,
HDF5, NumPy, a ParaVision study, DICOM or NIfTI.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Mapping, Optional, Sequence

import numpy as np

from . import analysis, simulation

FORMATS = ("netcdf", "notebook", "hdf5", "npz", "bruker", "dicom", "nifti")
WAVEFORM_VARIABLES = (
    "rf_sample_time_s",
    "rf_sample_duration_s",
    "rf_event_index",
    "rf_nutation_hz",
    "rf_b1_gauss",
    "rf_b1_magnitude_gauss",
    "gradient_sample_time_s",
    "gradient_sample_duration_s",
    "gradient_event_index",
    "gradient_axis_index",
    "gradient_hz_per_m",
    "gradient_t_per_m",
)
FIELD_MAP_VARIABLES = (
    "tx_sensitivity_map",
    "rx_sensitivity_maps",
    "effective_peak_b1_gauss",
)


def _variable(dataset, name: str) -> Optional[np.ndarray]:
    """A variable, joining the ``_real``/``_imag`` pair NetCDF stores."""
    if name in dataset:
        return np.asarray(dataset[name].values)
    if f"{name}_real" in dataset:
        return np.asarray(dataset[f"{name}_real"].values) + 1j * np.asarray(
            dataset[f"{name}_imag"].values
        )
    return None


def result_from_dataset(dataset):
    """The :class:`SequenceSimulationResult` a ``result.save`` NetCDF holds.

    ``dataset`` is the file as written (``xarray.open_dataset``), not the
    reconstruction-ready dataset of :func:`load_result_dataset`.
    """
    from ..sequence.result import SequenceSimulationResult

    if "signal" not in dataset and "signal_real" not in dataset:
        raise ValueError("this NetCDF file is not a sequence simulation result")
    metadata = json.loads(str(dataset.attrs.get("metadata_json") or "{}"))
    pools = (
        tuple(str(value) for value in dataset["pool"].values)
        if "pool" in dataset.coords
        else ()
    )
    waveforms = {}
    for name in WAVEFORM_VARIABLES:
        value = _variable(dataset, name)
        if value is not None:
            waveforms[name] = value
    field_maps = {}
    for name in FIELD_MAP_VARIABLES:
        value = _variable(dataset, name)
        if value is not None:
            field_maps[name] = value
    checkpoints = (
        np.asarray(dataset["checkpoint"].values, dtype=float)
        if "checkpoint" in dataset.coords
        else np.zeros(0)
    )
    return SequenceSimulationResult(
        signal=_variable(dataset, "signal"),
        adc_times_s=np.asarray(dataset["adc_time_s"].values, dtype=float),
        final_magnetization=_variable(dataset, "final_magnetization"),
        checkpoint_magnetization=_variable(dataset, "checkpoint_magnetization"),
        checkpoint_times_s=checkpoints,
        metadata=metadata,
        adc_gradient_moment_cyc_per_m=_variable(
            dataset, "adc_gradient_moment_cyc_per_m"
        ),
        pool_names=pools,
        species_signal=_variable(dataset, "species_signal"),
        final_pool_magnetization=_variable(dataset, "final_pool_magnetization"),
        checkpoint_pool_magnetization=_variable(
            dataset, "checkpoint_pool_magnetization"
        ),
        sequence_waveforms=waveforms,
        physical_field_maps=field_maps,
        signal_noiseless=_variable(dataset, "signal_noiseless"),
    )


def load_result(path: Path):
    """Result and raw dataset of a saved ``.nc``."""
    import xarray as xr

    with xr.open_dataset(path) as stored:
        dataset = stored.load()
    return result_from_dataset(dataset), dataset


def result_program(path: Path):
    """The sequence program recorded in the sidecar, or ``None``."""
    sidecar = simulation.study_sidecar_path(Path(path))
    if not sidecar.is_file():
        return None
    try:
        info = json.loads(sidecar.read_text(encoding="utf-8"))
    except ValueError:
        return None
    design = info.get("sequence_design")
    if isinstance(design, Mapping):
        return simulation._build_sequence(dict(design))[0]
    source = (info.get("sequence") or {}).get("path")
    if source and Path(source).is_file():
        return simulation._build_sequence(Path(source))[0]
    return None


def export_result(
    path: Path,
    directory: Path,
    *,
    base_name: str,
    formats: Sequence[str],
    paravision_version: Optional[str] = None,
    method_name: Optional[str] = None,
    anonymize: bool = False,
    include_pools: bool = True,
    include_phase: bool = True,
    overwrite: bool = False,
) -> Dict[str, Any]:
    """Write the result at ``path`` in ``formats`` into ``directory``."""
    from ..sequence.bruker_export import BrukerExportOptions
    from ..sequence.export_bundle import (
        FORMAT_LABELS,
        SequenceExportRequest,
        perform_sequence_export,
    )
    from ..sequence.paravision import get_paravision_profile

    formats = tuple(dict.fromkeys(str(name).strip().lower() for name in formats))
    unknown = [name for name in formats if name not in FORMAT_LABELS]
    if unknown or not formats:
        raise ValueError(
            f"formats must be some of {', '.join(FORMATS)}"
            + (f" (unknown: {', '.join(unknown)})" if unknown else "")
        )
    bruker_options = {}
    if paravision_version is not None:
        bruker_options["paravision_version"] = get_paravision_profile(
            paravision_version
        ).key
    if method_name is not None:
        bruker_options["method_name"] = str(method_name)
    request = SequenceExportRequest(
        directory=directory,
        base_name=base_name,
        formats=formats,
        bruker=BrukerExportOptions(**bruker_options),
        anonymize=bool(anonymize),
        include_pools=bool(include_pools),
        include_phase=bool(include_phase),
        overwrite=bool(overwrite),
    )
    result, dataset = load_result(path)
    notes = []
    program = phantom = None
    if "bruker" in formats:
        program = result_program(path)
        phantom = analysis.result_phantom(path, dataset)
        if program is None:
            notes.append(
                "the sequence of this result is unknown (no .study.json); the "
                "ParaVision method parameters come from the result alone"
            )
        if phantom is None:
            notes.append("the phantom of this result is unknown")
    try:
        report = perform_sequence_export(
            request, result, program=program, phantom=phantom
        )
    except FileExistsError as error:
        raise ValueError(f"{error}; pass overwrite=true to replace them") from None
    except ImportError as error:
        raise ValueError(f"this format needs a missing package: {error}") from None
    written = {}
    for name, target in report.written:
        written.setdefault(name, []).append(str(target))
    reply: Dict[str, Any] = {
        "exported": True,
        "directory": str(report.directory),
        "written": {
            name: paths[0] if len(paths) == 1 else paths
            for name, paths in written.items()
        },
    }
    if report.bruker is not None:
        bruker = report.bruker
        reply["bruker"] = {
            "method": bruker.method,
            "paravision_version": bruker.paravision_version,
            "study_dir": str(bruker.study_dir),
            "scan_dir": str(bruker.scan_dir),
            "expno": bruker.expno,
        }
    warnings = list(report.warnings) + notes
    if warnings:
        reply["warnings"] = warnings
    return reply
