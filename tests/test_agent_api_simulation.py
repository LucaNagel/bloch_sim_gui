"""Checking, simulating and plotting a phantom/sequence pair via the agent API."""

import asyncio
import json

import pytest

from blochsimulator.agent_api import catalog, mouse, sequences, server, simulation

PNG_MAGIC = b"\x89PNG\r\n\x1a\n"


def _vials():
    """The 13C pyruvate/lactate vials, small enough to simulate in < 0.2 s."""
    design = catalog.get_example("c13_pyruvate_lactate_vials")["design"]
    design["shape"] = [24, 24, 12]
    return design


def _hp_vials():
    """The vials hyperpolarized 10 000-fold above thermal equilibrium."""
    design = _vials()
    for shape in design["shapes"]:
        shape["initial_mz"] = 1e4
    return design


def _sequence(name, **parameters):
    design = sequences.default_sequence(name, "C13")
    design["parameters"].update(parameters)
    return design


def _messages(findings):
    return " | ".join(item["message"] for item in findings)


@pytest.fixture
def output_dir(tmp_path, monkeypatch):
    monkeypatch.setenv(server.OUTPUT_DIR_ENV, str(tmp_path))
    return tmp_path


# --------------------------------------------------------------------------
# check_study
# --------------------------------------------------------------------------


def test_check_study_reports_peaks_bandwidth_slice_and_runtime():
    report = simulation.check_study(_vials(), _sequence("slice_fid"))
    assert report["ok"], report["errors"]
    ppm = {peak["name"].split(": ")[-1]: peak["ppm"] for peak in report["peaks"]}
    assert ppm["Pyruvate"] == pytest.approx(171.076, abs=0.01)
    assert ppm["Lactate"] == pytest.approx(183.3, abs=0.1)
    assert report["receiver"]["receiver_bandwidth_hz"] == pytest.approx(4000.0)
    assert report["receiver"]["peaks_inside_bandwidth"] == 2
    assert report["geometry"]["slice"]["active_phantom_voxels_in_slice"] > 0
    runtime = report["runtime"]
    assert runtime["intervals"] > 0 and runtime["active_voxels"] > 0
    assert 0 < runtime["estimated_s"] < 10
    json.dumps(report)


def test_check_study_rejects_a_sequence_for_another_nucleus():
    design = sequences.default_sequence("slice_fid", "H1")
    report = simulation.check_study(_vials(), design)
    assert report["ok"] is False
    assert [item["path"] for item in report["errors"]] == ["sequence.nucleus"]


def test_check_study_warns_about_peaks_folding_back():
    # 12 ppm between the peaks is ~390 Hz at 3 T; ±150 Hz cannot hold both.
    report = simulation.check_study(
        _vials(),
        _sequence("slice_fid", spectral_bandwidth_hz=300.0, spectral_points=128),
    )
    assert report["ok"]
    assert "folds back" in _messages(report["warnings"])
    assert report["receiver"]["peaks_inside_bandwidth"] == 1


def test_check_study_warns_about_an_empty_slice_and_a_small_fov():
    report = simulation.check_study(
        _vials(),
        _sequence(
            "flash",
            slice_offset_m=0.05,
            fov_m=[0.02, 0.02],
            sampling_bandwidth_hz=50000.0,
        ),
    )
    assert report["ok"], report["errors"]
    text = _messages(report["warnings"])
    assert "slice contains no phantom signal" in text
    assert "cut off by the readout filter" in text


def test_check_study_warns_when_the_fov_dwarfs_the_object():
    report = simulation.check_study(_vials(), _sequence("flash"))
    assert "FOV is much larger than the phantom" in _messages(report["warnings"])
    assert report["receiver"]["chemical_shift_displacement"]


def test_hyperpolarization_budget_flags_a_depleting_train():
    report = simulation.check_study(
        _hp_vials(), _sequence("flash", flip_angle_deg=30.0, fov_m=[0.05, 0.05])
    )
    (carrier,) = report["hyperpolarization_budget"]["per_carrier"]
    assert carrier["excitations"] == 64
    assert carrier["mz_at_last_excitation_fraction"] < 1e-3
    assert "hyperpolarized magnetization" in _messages(report["warnings"])


def test_a_single_90_degree_fid_is_not_a_depletion_warning():
    report = simulation.check_study(_hp_vials(), _sequence("slice_fid"))
    assert "hyperpolarized" not in _messages(report["warnings"])
    (carrier,) = report["hyperpolarization_budget"]["per_carrier"]
    assert carrier["mz_at_last_excitation_fraction"] == 1.0


def test_thermal_vials_are_not_hyperpolarized():
    report = simulation.check_study(
        _vials(), _sequence("flash", flip_angle_deg=30.0, fov_m=[0.05, 0.05])
    )
    assert report["phantom"]["hyperpolarized"] is False
    assert "hyperpolarization_budget" not in report
    assert "hyperpolarized" not in _messages(report["warnings"])


def test_check_study_collects_invalid_inputs_of_both_sides():
    phantom = _vials()
    phantom["fov_m"] = [-1, 0.04, 0.04]
    sequence = _sequence("slice_fid", spectral_points=-3)
    report = simulation.check_study(phantom, sequence)
    assert report["ok"] is False
    paths = {item["path"].split(".")[0] for item in report["errors"]}
    assert paths == {"phantom", "sequence"}


# --------------------------------------------------------------------------
# simulate and render
# --------------------------------------------------------------------------


@pytest.mark.parametrize(
    "name, kind", [("slice_fid", "csi"), ("csi", "csi"), ("flash", "cartesian_2d")]
)
def test_simulate_saves_summarizes_and_renders(name, kind, output_dir):
    sequence = _sequence(name)
    if name == "flash":
        sequence["parameters"].update(fov_m=[0.05, 0.05], matrix=[32, 32])
    result = server.simulate_study(
        f"{name}.nc", phantom=_vials(), sequence=sequence, wait_s=120
    )
    assert result["status"] == "done", result
    summary = result["summary"]
    assert summary["reconstruction"] == kind
    assert summary["pools"] == ["Pyruvate", "Lactate"]
    assert (output_dir / f"{name}.nc").is_file()
    sidecar = json.loads((output_dir / f"{name}.study.json").read_text())
    assert sidecar["sequence_design"]["sequence"] == name
    if kind == "csi":
        peaks = {item["pool"]: item["peak_ppm"] for item in summary["spectral_peaks"]}
        assert peaks["Pyruvate"] == pytest.approx(171.076, abs=0.5)
        assert peaks["Lactate"] == pytest.approx(183.3, abs=1.0)
    else:
        assert summary["image"]["object_pixels"] > 0
    json.dumps(result)

    png, caption = server.render_simulation_file(
        path=f"{name}.nc", png_filename=f"{name}.png"
    )
    assert png.startswith(PNG_MAGIC)
    assert caption["reconstruction"] == kind
    assert (output_dir / f"{name}.png").read_bytes() == png


def test_simulation_job_runs_in_the_background(output_dir):
    started = server.simulate_study(
        "bg.nc", phantom=_vials(), sequence=_sequence("csi"), wait_s=0
    )
    assert started["started"] and started["job_id"]
    status = server.simulation_status_report(started["job_id"], wait_s=120)
    assert status["status"] == "done", status
    assert status["result_path"].endswith("bg.nc")
    png, caption = server.render_simulation_file(job_id=started["job_id"])
    assert png.startswith(PNG_MAGIC)


def test_simulate_refuses_mismatches_and_unsafe_names(output_dir):
    refused = server.simulate_study(
        "x.nc",
        phantom=_vials(),
        sequence=sequences.default_sequence("slice_fid", "H1"),
    )
    assert refused["started"] is False and refused["errors"]
    assert not (output_dir / "x.nc").exists()
    with pytest.raises(ValueError, match="bare file name"):
        server.simulate_study(
            "../x.nc", phantom=_vials(), sequence=_sequence("slice_fid")
        )
    with pytest.raises(ValueError, match="end in .nc"):
        server.simulate_study("x.h5", phantom=_vials(), sequence=_sequence("slice_fid"))
    (output_dir / "y.nc").write_bytes(b"")
    with pytest.raises(ValueError, match="overwrite"):
        server.simulate_study("y.nc", phantom=_vials(), sequence=_sequence("slice_fid"))
    with pytest.raises(ValueError, match="no simulation job"):
        server.simulation_status_report("nope")


def test_simulate_from_saved_files(output_dir):
    server.save_phantom_file(_vials(), "vials.npz")
    server.save_sequence_file(_sequence("slice_fid"), "fid.seq")
    report = server.check_study_report(
        phantom_path="vials.npz", sequence_path="fid.seq"
    )
    assert report["ok"], report["errors"]
    result = server.simulate_study(
        "files.nc", phantom_path="vials.npz", sequence_path="fid.seq", wait_s=120
    )
    assert result["status"] == "done", result
    assert result["summary"]["reconstruction"] == "csi"


def test_mouse_spsp_epi_series_has_a_time_course_per_metabolite(output_dir):
    phantom = mouse.default_mouse_phantom("C13", "pyruvate")
    phantom["shape"] = [24, 24, 40]
    sequence = sequences.get_sequence_example("c13_spsp_epi_mouse_7t")["design"]
    sequence["parameters"]["cycle"]["frames"] = 3
    report = simulation.check_study(phantom, sequence)
    assert report["ok"], report["errors"]
    assert report["phantom"]["hyperpolarized"]
    assert "Bicarbonate" in _messages(report["warnings"])
    kidney = report["bolus_timing"]["kidney_pools_signal"]
    assert kidney["Pyruvate"]["peak_time_s"] > 0
    # measured at the last readout (~9 s), not at the preview's end minutes later
    assert "end_fraction_of_peak" not in kidney["Lactate"]
    assert kidney["Lactate"]["fraction_of_peak_at_last_readout"] > 0.1

    result = server.simulate_study(
        "mouse.nc", phantom=phantom, sequence=sequence, wait_s=200
    )
    assert result["status"] == "done", result
    summary = result["summary"]
    assert summary["outer_dimensions"] == {"repetition": 9}
    assert set(summary["per_metabolite"]) == {"Pyruvate", "Lactate", "Alanine"}
    assert summary["per_metabolite"]["Pyruvate"]["frames"] == 3
    assert [item["metabolite"] for item in summary["time_course"][:3]] == [
        "Pyruvate",
        "Lactate",
        "Alanine",
    ]
    png, caption = server.render_simulation_file(path="mouse.nc")
    assert png.startswith(PNG_MAGIC)
    assert caption["rows"] == ["Pyruvate", "Lactate", "Alanine"]
    png, caption = server.render_simulation_file(path="mouse.nc", repetition=1)
    assert caption["panels"][0] == "total"


def test_mcp_server_exposes_simulation_tools(output_dir):
    pytest.importorskip("mcp")

    async def run():
        app = server.build_server()
        names = {tool.name for tool in await app.list_tools()}
        assert {
            "check_study",
            "simulate",
            "simulation_status",
            "cancel_simulation",
            "render_simulation",
        } <= names
        check = await app.call_tool(
            "check_study", {"phantom": _vials(), "sequence": _sequence("slice_fid")}
        )
        run_output = await app.call_tool(
            "simulate",
            {
                "filename": "m.nc",
                "phantom": _vials(),
                "sequence": _sequence("slice_fid"),
                "wait_s": 120,
            },
        )
        picture = await app.call_tool("render_simulation", {"path": "m.nc"})
        return check, run_output, picture

    check, run_output, picture = asyncio.run(run())
    text = json.dumps(check, default=lambda value: getattr(value, "text", str(value)))
    assert '\\"ok\\": true' in text or '"ok": true' in text
    text = json.dumps(
        run_output, default=lambda value: getattr(value, "text", str(value))
    )
    assert "done" in text
    contents = picture[0] if isinstance(picture, tuple) else picture
    contents = getattr(contents, "content", contents)
    assert [getattr(item, "type", None) for item in contents] == ["image", "text"]


def test_mcp_server_reports_why_a_tool_refused(output_dir):
    pytest.importorskip("mcp")
    (output_dir / "taken.nc").write_bytes(b"")

    async def run():
        app = server.build_server()
        return await app.call_tool(
            "simulate",
            {
                "filename": "taken.nc",
                "phantom": _vials(),
                "sequence": _sequence("slice_fid"),
            },
        )

    # The MCP SDK hides the text of unexpected exceptions from the client.
    with pytest.raises(Exception, match="pass overwrite=true"):
        asyncio.run(run())
