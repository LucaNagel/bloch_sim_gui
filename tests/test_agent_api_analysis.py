"""ROI analysis, parameter sweeps and point-spread functions via the agent API."""

import asyncio
import json

import pytest

from blochsimulator.agent_api import analysis, catalog, mouse, sequences, server

PNG_MAGIC = b"\x89PNG\r\n\x1a\n"


def _vials():
    design = catalog.get_example("c13_pyruvate_lactate_vials")["design"]
    design["shape"] = [24, 24, 12]
    return design


def _flash(**parameters):
    design = sequences.default_sequence("flash", "C13")
    design["parameters"].update({"fov_m": [0.05, 0.05], "matrix": [32, 32]})
    design["parameters"].update(parameters)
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


# --------------------------------------------------------------------------
# analyze_simulation
# --------------------------------------------------------------------------


def test_region_roi_separates_the_vials(vials_flash):
    sidecar = json.loads(vials_flash.with_name("vials.study.json").read_text())
    assert sidecar["phantom_design"]["shapes"][0]["name"] == "Pyruvate vial"

    png, report = server.analyze_simulation_file(
        path="vials.nc", roi={"region": "pyruvate"}, png_filename="roi.png"
    )
    assert png.startswith(PNG_MAGIC)
    assert (vials_flash.parent / "roi.png").read_bytes() == png
    assert report["roi"]["matched_regions"] == ["Pyruvate vial"]
    assert report["roi"]["voxels"] > 10
    pools = {item["name"]: item["mean"] for item in report["pool_contributions"]}
    assert pools["Pyruvate"] > 20 * pools["Lactate"]

    _, lactate = server.analyze_simulation_file(
        path="vials.nc", roi={"region": "Lactate vial"}
    )
    pools = {item["name"]: item["mean"] for item in lactate["pool_contributions"]}
    assert pools["Lactate"] > 20 * pools["Pyruvate"]

    _, whole = server.analyze_simulation_file(path="vials.nc")
    assert whole["roi"] == {
        "image_shape": [32, 32],
        "image_axes": ["row: phase_y", "column: read_x"],
        "kind": "whole image",
        "voxels": 1024,
    }
    assert whole["image"]["mean"] < report["image"]["mean"]


def test_box_and_voxel_rois(vials_flash):
    _, box = server.analyze_simulation_file(
        path="vials.nc", roi={"box_mm": {"x": [-5, 5], "y": [-5, 5]}}
    )
    # 10 mm of a 1.5625 mm grid: about 6 x 6 voxels
    assert 25 <= box["roi"]["voxels"] <= 49
    _, voxel = server.analyze_simulation_file(path="vials.nc", roi={"voxel": [3, 4]})
    assert voxel["roi"]["voxels"] == 1 and voxel["roi"]["voxel"] == [3, 4]


def test_roi_errors_explain_what_to_change(vials_flash):
    with pytest.raises(ValueError, match="regions: Pyruvate vial, Lactate vial"):
        server.analyze_simulation_file(path="vials.nc", roi={"region": "kidney"})
    with pytest.raises(ValueError, match="no image voxel is covered"):
        server.analyze_simulation_file(
            path="vials.nc", roi={"box_mm": {"x": [100, 110]}}
        )
    with pytest.raises(ValueError, match="2 indices"):
        server.analyze_simulation_file(path="vials.nc", roi={"voxel": [99, 0]})
    with pytest.raises(ValueError, match="unknown roi keys"):
        server.analyze_simulation_file(path="vials.nc", roi={"organ": "x"})


def test_noise_gives_an_snr(output_dir):
    result = server.simulate_study(
        "noisy.nc",
        phantom=_vials(),
        sequence=_flash(fov_m=[0.08, 0.08]),
        snr=200,
        wait_s=120,
    )
    assert result["status"] == "done", result
    _, report = server.analyze_simulation_file(
        path="noisy.nc", roi={"region": "pyruvate vial"}
    )
    assert report["snr"]["background_voxels"] >= analysis.MIN_BACKGROUND_VOXELS
    assert report["image"]["snr"] > 1


def test_single_voxel_spectrum(output_dir):
    sequence = sequences.default_sequence("slice_fid", "C13")
    result = server.simulate_study(
        "fid.nc", phantom=_vials(), sequence=sequence, wait_s=120
    )
    assert result["status"] == "done", result
    png, report = server.analyze_simulation_file(path="fid.nc")
    assert png.startswith(PNG_MAGIC)
    peaks = {item["name"]: item for item in report["series"]}
    assert peaks["Pyruvate"]["ppm"] == pytest.approx(171.076, abs=0.5)
    assert peaks["Lactate"]["ppm"] == pytest.approx(183.3, abs=1.0)
    assert 0 < peaks["Lactate"]["peak_ratio_to_Pyruvate"] < 1
    with pytest.raises(ValueError, match="single-voxel"):
        server.analyze_simulation_file(path="fid.nc", roi={"voxel": [0, 0]})


def test_mouse_kidney_time_course_per_metabolite(output_dir):
    phantom = mouse.default_mouse_phantom("C13", "pyruvate")
    phantom["shape"] = [24, 24, 40]
    sequence = sequences.get_sequence_example("c13_spsp_epi_mouse_7t")["design"]
    sequence["parameters"]["cycle"]["frames"] = 3
    result = server.simulate_study(
        "mouse.nc", phantom=phantom, sequence=sequence, wait_s=200
    )
    assert result["status"] == "done", result
    png, report = server.analyze_simulation_file(
        path="mouse.nc", roi={"region": "kidney"}
    )
    assert png.startswith(PNG_MAGIC)
    assert set(report["roi"]["matched_regions"]) == {
        "Left kidney cortex",
        "Left kidney medulla",
        "Right kidney cortex",
        "Right kidney medulla",
    }
    series = {item["name"]: item for item in report["series"]}
    assert list(series) == ["Pyruvate", "Lactate", "Alanine"]
    assert all(item["frames"] == 3 for item in series.values())
    assert series["Pyruvate"]["purity"] > 0.9
    assert 0 < series["Lactate"]["auc_ratio_to_Pyruvate"] < 2
    assert series["Pyruvate"]["peak_t_s"] < series["Lactate"]["peak_t_s"]


# --------------------------------------------------------------------------
# sweep_study
# --------------------------------------------------------------------------


def test_sweep_tabulates_roi_metrics_per_value(output_dir):
    status = server.sweep_study_start(
        "flip.sweep.json",
        "sequence.parameters.flip_angle_deg",
        [10, "x", 45],
        phantom=_vials(),
        sequence=_flash(),
        roi={"region": "pyruvate vial"},
        save_results=True,
        wait_s=200,
    )
    assert status["status"] == "done", status
    assert status["kind"] == "sweep"
    rows = status["summary"]["rows"]
    assert [row["value"] for row in rows] == [10, "x", 45]
    assert "must be a number" in rows[1]["errors"][0]["message"]
    assert rows[2]["metrics"]["image.mean"] > rows[0]["metrics"]["image.mean"]
    assert (output_dir / "flip_02.nc").is_file()
    assert "result_path" not in rows[1]
    table = json.loads((output_dir / "flip.sweep.json").read_text())
    assert table["rows"][0]["metrics"] == rows[0]["metrics"]
    assert (output_dir / "flip.sweep.png").read_bytes().startswith(PNG_MAGIC)
    json.dumps(status)


def test_sweep_checks_its_inputs_before_starting(output_dir):
    with pytest.raises(ValueError, match='starts with "phantom." or "sequence."'):
        server.sweep_study_start(
            "a.sweep.json", "flip_angle_deg", [1], phantom=_vials(), sequence=_flash()
        )
    with pytest.raises(ValueError, match="1 to 12 values"):
        server.sweep_study_start(
            "a.sweep.json",
            "sequence.parameters.flip_angle_deg",
            list(range(13)),
            phantom=_vials(),
            sequence=_flash(),
        )
    with pytest.raises(ValueError, match="no region matches"):
        server.sweep_study_start(
            "a.sweep.json",
            "sequence.parameters.flip_angle_deg",
            [10],
            phantom=_vials(),
            sequence=_flash(),
            roi={"region": "liver"},
        )
    server.save_phantom_file(_vials(), "vials.npz")
    with pytest.raises(ValueError, match="give the phantom as a design"):
        server.sweep_study_start(
            "a.sweep.json",
            "phantom.shapes[0].center",
            [[0.4, 0.5, 0.5]],
            phantom_path="vials.npz",
            sequence=_flash(),
        )
    with pytest.raises(ValueError, match="end in .sweep.json"):
        server.sweep_study_start(
            "a.json",
            "sequence.parameters.flip_angle_deg",
            [10],
            phantom=_vials(),
            sequence=_flash(),
        )


def test_design_paths_with_indices():
    design = {"parameters": {"metabolites": [{"ppm": 1}, {"ppm": 2}]}}
    path = analysis._path_segments("parameters.metabolites[1].flip_angle_deg")
    assert path == ["parameters", "metabolites", 1, "flip_angle_deg"]
    changed = analysis.set_design_value(design, path, 30)
    assert changed["parameters"]["metabolites"][1]["flip_angle_deg"] == 30
    assert "flip_angle_deg" not in design["parameters"]["metabolites"][1]
    with pytest.raises(ValueError, match="index 5"):
        analysis.set_design_value(design, ["parameters", "metabolites", 5, "x"], 1)


# --------------------------------------------------------------------------
# point_spread_function
# --------------------------------------------------------------------------


def test_point_spread_function_and_slice_profile(output_dir):
    status = server.point_spread_start(
        "flash.psf.json", sequence=_flash(), position_mm=[2, 0, 0], wait_s=200
    )
    assert status["status"] == "done", status
    report = status["summary"]
    assert report["roles"] == ["phase", "read"]
    read = report["axes"]["read"]
    # flat k-space weighting: the sinc FWHM of 1.21 voxels, no broadening
    assert read["fwhm_voxels"] == pytest.approx(1.21, abs=0.03)
    assert read["broadening"] == pytest.approx(1.0, abs=0.02)
    profile = report["slice_profile"][0]
    assert profile["nominal_thickness_mm"] == pytest.approx(3.0)
    assert 0.8 < profile["thickness_ratio"] < 1.5
    assert report["source"]["position_mm"] == [2.0, 0.0, 0.0]
    assert (output_dir / "flash.psf.png").read_bytes().startswith(PNG_MAGIC)
    assert json.loads((output_dir / "flash.psf.json").read_text())["axes"]

    blurred = server.point_spread_start(
        "short.psf.json",
        sequence=_flash(),
        t2_s=0.01,
        t2_star_s=0.003,
        slice_profile=False,
        wait_s=200,
    )
    assert blurred["status"] == "done", blurred
    assert blurred["summary"]["slice_profile_note"] == "not requested"
    widest = max(item["broadening"] for item in blurred["summary"]["axes"].values())
    assert widest > 1.02


def test_point_spread_function_checks_inputs(output_dir):
    with pytest.raises(ValueError, match="t2_star_s cannot exceed"):
        server.point_spread_start(
            "a.psf.json", sequence=_flash(), t2_s=0.01, t2_star_s=0.1
        )
    with pytest.raises(ValueError, match=r"\[x, y, z\]"):
        server.point_spread_start("a.psf.json", sequence=_flash(), position_mm=[1])
    refused = server.point_spread_start(
        "a.psf.json", sequence=_flash(matrix="big"), wait_s=0
    )
    assert refused["started"] is False and refused["errors"]


# --------------------------------------------------------------------------
# MCP registration
# --------------------------------------------------------------------------


def test_mcp_server_exposes_analysis_tools(vials_flash):
    pytest.importorskip("mcp")
    built = server.build_server()
    names = {tool.name for tool in asyncio.run(built.list_tools())}
    assert {"analyze_simulation", "sweep_study", "point_spread_function"} <= names
    result = asyncio.run(
        built.call_tool(
            "analyze_simulation",
            {"path": "vials.nc", "roi": {"region": "pyruvate vial"}},
        )
    )
    text = json.dumps(result, default=str)
    assert "Pyruvate vial" in text
