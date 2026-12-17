"""GUI projects, k-space trajectories and result export via the agent API."""

import json

import pytest

from blochsimulator.agent_api import (
    catalog,
    exports,
    sequences,
    server,
    simulation,
)

PNG_MAGIC = b"\x89PNG\r\n\x1a\n"


def _vials():
    design = catalog.get_example("c13_pyruvate_lactate_vials")["design"]
    design["shape"] = [24, 24, 12]
    return design


def _flash():
    design = sequences.default_sequence("flash", "C13")
    design["parameters"].update({"fov_m": [0.05, 0.05], "matrix": [32, 32]})
    return design


@pytest.fixture
def output_dir(tmp_path, monkeypatch):
    monkeypatch.setenv(server.OUTPUT_DIR_ENV, str(tmp_path))
    return tmp_path


@pytest.fixture
def vials_flash(output_dir):
    result = server.simulate_study(
        "vials.nc", phantom=_vials(), sequence=_flash(), wait_s=120
    )
    assert result["status"] == "done", result
    return output_dir / "vials.nc"


@pytest.fixture
def project(vials_flash):
    """A small GUI project with phantom, FLASH program and stored result."""
    from blochsimulator.project_io import save_project

    phantom = simulation._build_phantom(_vials())[0]
    program = simulation._build_sequence(_flash())[0]
    result, _ = exports.load_result(vials_flash)
    state = {
        "sequence_controls": {
            "sequence_source": {"type": "combo", "text": "FLASH (2D)"},
            "flash_flip_angle": {"type": "value", "value": 10.0},
            "flash_flip_angle_slider": {"type": "value", "value": 10},
            "nucleus": {"type": "combo", "text": "C13"},
            "simulation_timestep_us": {"type": "value", "value": 20.0},
        },
        "receiver_noise": {"mode": "relative", "snr": 30, "seed": 1},
    }
    path = vials_flash.parent / "vials.blochproj"
    save_project(path, state, phantom=phantom, program=program, sequence_result=result)
    return path


# --------------------------------------------------------------------------
# load_project
# --------------------------------------------------------------------------


def test_project_report_lists_phantom_sequence_and_result(project):
    report = server.load_project_file("vials.blochproj")

    phantom = report["phantom"]
    assert phantom["summary"]["nucleus"] == "C13"
    assert phantom["design"]["shapes"][0]["name"] == "Pyruvate vial"

    sequence = report["sequence"]
    assert sequence["gui_sequence"] == "FLASH (2D)"
    assert sequence["gui_settings"] == {"flip_angle": 10.0}
    assert sequence["general_settings"]["nucleus"] == "C13"
    assert sequence["summary"]["nucleus"] == "C13"
    assert sequence["summary"]["matrix"] == [32.0, 32.0]

    assert report["stored_result"]["present"]
    assert report["stored_result"]["adc_samples"] == 1024
    assert report["simulate_options"] == {
        "simulation_timestep_s": 2e-5,
        "snr": 30.0,
        "noise_seed": 1,
    }


def test_project_result_is_extracted_for_the_result_tools(project, output_dir):
    report = server.load_project_file("vials.blochproj", extract_result="stored.nc")
    extracted = output_dir / "stored.nc"
    assert report["extracted"]["result_path"] == str(extracted)
    sidecar = json.loads((output_dir / "stored.study.json").read_text())
    assert sidecar["source_project"] == str(project)

    png, info = server.render_simulation_file("stored.nc")
    assert png.startswith(PNG_MAGIC)
    _, analysis = server.analyze_simulation_file("stored.nc", roi={"region": "lactate"})
    assert analysis["roi"]["matched_regions"] == ["Lactate vial"]

    with pytest.raises(ValueError, match="overwrite"):
        server.load_project_file("vials.blochproj", extract_result="stored.nc")


def test_project_serves_as_phantom_and_sequence(project):
    report = server.check_study_report(
        phantom_path=str(project), sequence_path=str(project)
    )
    assert report["ok"], report
    loaded = sequences.load_sequence_report(project)
    assert loaded["summary"]["nucleus"] == "C13"
    assert not loaded["editable"]


def test_project_path_must_exist_and_be_a_project(output_dir):
    with pytest.raises(ValueError, match=".blochproj"):
        server.load_project_file("vials.nc")
    with pytest.raises(ValueError, match="does not exist"):
        server.load_project_file("missing.blochproj")


# --------------------------------------------------------------------------
# render_kspace
# --------------------------------------------------------------------------


def test_cartesian_kspace_covers_the_nominal_grid(output_dir):
    png, report = server.render_kspace_file(design=_flash(), png_filename="flash_k.png")
    assert png.startswith(PNG_MAGIC)
    assert (output_dir / "flash_k.png").read_bytes() == png
    assert report["nucleus"] == "C13"
    assert report["acquisition"]["kind"] == "cartesian"
    assert report["adc_events"] == 32
    coverage = report["k"]["coverage_of_nominal"]
    assert all(0.9 < value <= 1.05 for value in coverage.values())
    assert report["sampling_psf"]["computed"]


def test_kspace_selection_and_imperfections(output_dir):
    _, ideal = server.render_kspace_file(design=_flash(), readouts=[3, 5])
    assert ideal["shown"]["readouts"] == 3
    assert ideal["first_readout"]["index"] == 3

    _, shifted = server.render_kspace_file(
        design=_flash(), imperfections={"delay_s": 2e-5}
    )
    assert shifted["imperfections"]["max_deviation_cyc_per_m"] > 0
    assert shifted["imperfections"]["max_deviation_k_cells"] > 0.1


def test_spiral_kspace_reports_the_alias_free_fov(output_dir):
    _, report = server.render_kspace_file(
        design=sequences.default_sequence("spiral", "C13")
    )
    assert report["acquisition"]["kind"] == "spiral"
    psf = report["sampling_psf"]
    assert psf["computed"]
    assert psf["largest_gap_per_fov"] > 0
    assert min(psf["alias_free_fov_mm"]) > 0


def test_kspace_rejects_bad_arguments(output_dir):
    with pytest.raises(ValueError, match="plane"):
        server.render_kspace_file(design=_flash(), plane="xx")
    with pytest.raises(ValueError, match="imperfections"):
        server.render_kspace_file(design=_flash(), imperfections={"lag": 1})
    with pytest.raises(ValueError, match="either design or path"):
        server.render_kspace_file()


def test_kspace_of_a_project_sequence(project):
    png, report = server.render_kspace_file(path=str(project))
    assert png.startswith(PNG_MAGIC)
    assert report["nucleus"] == "C13"
    assert report["acquisition"]["kind"] == "cartesian"


# --------------------------------------------------------------------------
# export_simulation
# --------------------------------------------------------------------------


def test_result_round_trips_through_netcdf(vials_flash):
    import numpy as np

    result, _ = exports.load_result(vials_flash)
    again = result.to_xarray()
    import xarray as xr

    with xr.open_dataset(vials_flash) as stored:
        assert np.allclose(again["signal"].values, exports._variable(stored, "signal"))
    assert result.pool_names == ("Pyruvate vial: Pyruvate", "Lactate vial: Lactate")


def test_export_writes_notebook_and_bruker(vials_flash, output_dir):
    reply = server.export_simulation_file("vials.nc", ["notebook", "bruker"])
    folder = output_dir / "vials_export"
    assert reply["directory"] == str(folder)
    assert reply["written"]["netcdf"] == str(folder / "vials.nc")
    assert (folder / "vials.ipynb").is_file()
    bruker = reply["bruker"]
    assert bruker["method"] == "Bruker:FLASH"
    assert bruker["paravision_version"] == "7.0.0"
    assert (folder / bruker["scan_dir"] / "method").is_file()
    assert "warnings" not in reply or all(
        "unknown" not in text for text in reply["warnings"]
    )

    with pytest.raises(ValueError, match="overwrite=true"):
        server.export_simulation_file("vials.nc", ["notebook"])
    again = server.export_simulation_file(
        "vials.nc", ["bruker"], directory="pv360", paravision_version="360"
    )
    assert again["bruker"]["paravision_version"] == "360.3.6"


def test_export_images(vials_flash, output_dir):
    pytest.importorskip("pydicom")
    pytest.importorskip("nibabel")
    reply = server.export_simulation_file(
        "vials.nc", ["dicom", "nifti"], directory="images", base_name="scan"
    )
    folder = output_dir / "images"
    assert reply["written"]["dicom"] == str(folder / "scan_dicom")
    assert any((folder / "scan_dicom").rglob("*.dcm"))
    assert any((folder / "scan_nifti").glob("*.nii*"))


def test_export_rejects_bad_arguments(vials_flash):
    with pytest.raises(ValueError, match="formats must be"):
        server.export_simulation_file("vials.nc", ["png"])
    with pytest.raises(ValueError, match="bare folder"):
        server.export_simulation_file("vials.nc", ["npz"], directory="../out")
    exported = server.export_simulation_file("vials.nc", ["netcdf"])
    with pytest.raises(ValueError, match="overwrite the result itself"):
        server.export_simulation_file(
            exported["written"]["netcdf"],
            ["netcdf"],
            directory="vials_export",
            overwrite=True,
        )


def test_export_of_an_extracted_project_result(project, output_dir):
    server.load_project_file("vials.blochproj", extract_result="stored.nc")
    reply = server.export_simulation_file("stored.nc", ["bruker"])
    assert reply["bruker"]["method"] == "Bruker:FLASH"
