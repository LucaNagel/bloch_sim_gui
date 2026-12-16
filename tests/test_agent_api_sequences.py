"""Sequence designs of the agent API: catalogue, schema, checks and files."""

import asyncio
import json

import numpy as np
import pytest

from blochsimulator.agent_api import sequences, server
from blochsimulator.sequence.pulseq import load_pulseq

EXAMPLE_NAMES = [entry["name"] for entry in sequences.list_sequence_examples()]


def _paths(findings):
    return {item["path"] for item in findings}


def test_every_sequence_has_a_schema_with_units_and_defaults():
    names = {entry["name"] for entry in sequences.list_sequences()}
    assert names == set(sequences.SEQUENCES)
    for name in names:
        schema = sequences.sequence_design_schema(name)
        json.dumps(schema)
        parameters = schema["properties"]["parameters"]["properties"]
        assert parameters, name
        assert not set(parameters) & sequences._HIDDEN_PARAMETERS
        for key, spec in parameters.items():
            assert "default" in spec, (name, key)
            if key.endswith("_s"):
                assert spec["unit"] == "seconds", (name, key)
        assert schema["x-builder-documentation"]


def test_inversion_recovery_schema_includes_readout_parameters():
    parameters = sequences.sequence_design_schema("inversion_recovery")["properties"][
        "parameters"
    ]["properties"]
    assert {"inversion_times_s", "readout", "fov_m", "matrix"} <= set(parameters)
    assert parameters["readout"]["enum"] == ["epi", "gre", "turboflash"]


@pytest.mark.parametrize("name", sorted(sequences.SEQUENCES))
def test_default_design_of_every_sequence_builds(name):
    report = sequences.validate_sequence_design(sequences.default_sequence(name, "C13"))
    assert report["valid"], report["errors"]
    assert report["summary"]["duration_s"] > 0


def test_there_are_sequence_examples_for_imaging_and_spectroscopy():
    kinds = {
        sequences.SEQUENCES[entry["sequence"]].kind
        for entry in sequences.list_sequence_examples()
    }
    assert {"imaging", "spectroscopy", "spectroscopic imaging"} <= kinds


@pytest.mark.parametrize("name", EXAMPLE_NAMES)
def test_sequence_example_builds_saves_and_reloads(name, tmp_path, monkeypatch):
    monkeypatch.setenv(server.OUTPUT_DIR_ENV, str(tmp_path))
    example = sequences.get_sequence_example(name)
    assert example["title"] and example["description"]
    design = example["design"]
    report = sequences.validate_sequence_design(design)
    assert report["valid"], report["errors"]
    result = server.save_sequence_file(design, f"{name}.seq")
    assert result["saved"]
    program = load_pulseq(result["path"])
    assert program.adc_events
    assert program.duration_s == pytest.approx(result["summary"]["duration_s"])
    loaded = sequences.load_sequence_report(server.resolve_sequence_path(f"{name}.seq"))
    assert loaded["editable"]
    assert loaded["design"]["parameters"] == design["parameters"]
    assert loaded["summary"]["adc_readouts"] == result["summary"]["adc_readouts"]


def test_summary_reports_geometry_and_hardware_use():
    design = sequences.get_sequence_example("h1_flash_clinical_2d")["design"]
    summary = sequences.validate_sequence_design(design)["summary"]
    assert summary["echo_time_s"] == pytest.approx(0.004)
    assert summary["repetition_time_s"] == pytest.approx(0.010)
    assert summary["voxel_size_m"] == pytest.approx([0.22 / 128, 0.22 / 128])
    assert summary["adc_readouts"] == 128
    assert max(summary["peak_gradient_mtm"].values()) <= 40
    assert max(summary["peak_slew_tms"].values()) <= 150 * 1.01
    assert summary["peak_b1_ut"] > 0


def test_unknown_names_get_suggestions():
    report = sequences.validate_sequence_design({"sequence": "flsh"})
    assert not report["valid"]
    assert "flash" in report["errors"][0]["message"]
    report = sequences.validate_sequence_design(
        {
            "sequence": "flash",
            "sequnce_typo": 1,
            "scanner": {"max_grad": 40},
            "parameters": {"echo_time": 0.005, "nucleus": "C13"},
        }
    )
    by_path = {item["path"]: item for item in report["errors"]}
    assert "echo_time_s" in by_path["parameters.echo_time"]["suggestion"]
    assert "max_grad_mtm" in by_path["scanner.max_grad"]["suggestion"]
    assert "top level" in by_path["parameters.nucleus"]["suggestion"]
    assert "sequnce_typo" in by_path


def test_wrong_types_and_enums_are_errors():
    report = sequences.validate_sequence_design(
        {
            "sequence": "flash",
            "nucleus": "X99",
            "parameters": {
                "rf_pulse_type": "hard",
                "flip_angle_deg": "ten",
                "matrix": [32, "a"],
                "rf_spoiling": 1,
            },
        }
    )
    assert _paths(report["errors"]) == {
        "nucleus",
        "parameters.rf_pulse_type",
        "parameters.flip_angle_deg",
        "parameters.matrix",
        "parameters.rf_spoiling",
    }


def test_builder_errors_point_at_the_parameter():
    report = sequences.validate_sequence_design(
        {"sequence": "flash", "parameters": {"echo_time_s": 0.0005}}
    )
    assert not report["valid"]
    assert report["errors"][0]["path"] == "parameters.echo_time_s"
    assert "minimum" in report["errors"][0]["message"]


def test_clinical_gradient_limit_is_respected():
    design = sequences.get_sequence_example("h1_flash_clinical_2d")["design"]
    tight = json.loads(json.dumps(design))
    tight["scanner"]["max_grad_mtm"] = 2
    report = sequences.validate_sequence_design(tight)
    assert not report["valid"]


def test_plausibility_warnings_catch_unit_mistakes():
    warnings = sequences._plausibility(
        {
            "echo_time_s": 5,
            "fov_m": [220, 220],
            "flip_angle_deg": 270,
            "sampling_bandwidth_hz": 50,
        }
    )
    assert _paths(warnings) == {
        "parameters.echo_time_s",
        "parameters.fov_m",
        "parameters.flip_angle_deg",
        "parameters.sampling_bandwidth_hz",
    }


def test_lengthened_echo_time_is_reported():
    design = sequences.get_sequence_example("h1_rare_t2_mouse")["design"]
    report = sequences.validate_sequence_design(design)
    assert "parameters.effective_echo_time_s" in _paths(report["warnings"])


def test_oversized_protocol_is_refused_before_building():
    report = sequences.validate_sequence_design(
        {
            "sequence": "flash",
            "parameters": {"matrix": [256, 256], "repetitions": 10_000},
        }
    )
    assert not report["valid"]
    assert "exceed" in report["errors"][0]["message"]


def test_save_refuses_paths_and_existing_files(tmp_path, monkeypatch):
    monkeypatch.setenv(server.OUTPUT_DIR_ENV, str(tmp_path))
    design = sequences.default_sequence("slice_fid")
    with pytest.raises(ValueError):
        server.save_sequence_file(design, "../x.seq")
    with pytest.raises(ValueError):
        server.save_sequence_file(design, "x.txt")
    assert server.save_sequence_file(design, "x.seq")["saved"]
    with pytest.raises(ValueError, match="exists"):
        server.save_sequence_file(design, "x.seq")
    assert server.save_sequence_file(design, "x.seq", overwrite=True)["saved"]
    invalid = server.save_sequence_file({"sequence": "nope"}, "y.seq")
    assert not invalid["saved"]
    assert not (tmp_path / "y.seq").exists()


def test_foreign_seq_file_loads_without_design(tmp_path, monkeypatch):
    monkeypatch.setenv(server.OUTPUT_DIR_ENV, str(tmp_path))
    sequence = sequences.build_sequence(sequences.default_sequence("slice_fid"))
    sequence.write(str(tmp_path / "foreign.seq"))
    report = sequences.load_sequence_report(server.resolve_sequence_path("foreign.seq"))
    assert not report["editable"]
    assert report["design"] is None
    assert report["summary"]["adc_readouts"] == 1


def test_render_default_window_shows_one_repetition(tmp_path, monkeypatch):
    monkeypatch.setenv(server.OUTPUT_DIR_ENV, str(tmp_path))
    design = sequences.get_sequence_example("h1_flash_clinical_2d")["design"]
    png, info = server.render_sequence_file(design=design, png_filename="f.png")
    assert png.startswith(b"\x89PNG")
    assert (tmp_path / "f.png").read_bytes() == png
    assert info["window_ms"] == pytest.approx([0, 10], abs=0.2)
    assert info["rf_pulses_shown"] == 1
    assert info["adc_readouts_shown"] == 1
    _, info = server.render_sequence_file(design=design, time_window_ms=[0, 25])
    assert info["rf_pulses_shown"] == 3
    with pytest.raises(ValueError):
        server.render_sequence_file(design=design, time_window_ms=[5, 1])
    png, info = server.render_sequence_file(design={"sequence": "flsh"})
    assert png is None and not info["rendered"]


def test_long_tr_window_stops_after_the_readout():
    program = sequences._program_from_sequence(
        sequences.build_sequence(
            sequences.get_sequence_example("h1_press_brain_te30")["design"]
        )
    )
    start, end = sequences.program_window(program)
    adc = program.adc_events[0]
    assert adc.end_s < end < 0.5 * program.duration_s
    assert np.isclose(start, 0)


def test_mcp_server_exposes_sequence_tools(tmp_path, monkeypatch):
    pytest.importorskip("mcp")
    monkeypatch.setenv(server.OUTPUT_DIR_ENV, str(tmp_path))

    async def run():
        app = server.build_server()
        names = {tool.name for tool in await app.list_tools()}
        assert {
            "list_sequences",
            "get_sequence_schema",
            "default_sequence",
            "list_sequence_examples",
            "get_sequence_example",
            "validate_sequence",
            "save_sequence",
            "load_sequence",
            "render_sequence",
        } <= names
        resources = {str(item.uri) for item in await app.list_resources()}
        assert "blochsim://guide/sequence" in resources
        design = sequences.get_sequence_example("c13_csi_mouse_16x16")["design"]
        output = await app.call_tool("validate_sequence", {"design": design})
        await app.call_tool("save_sequence", {"design": design, "filename": "c.seq"})
        picture = await app.call_tool("render_sequence", {"path": "c.seq"})
        return output, picture

    output, picture = asyncio.run(run())
    text = json.dumps(output, default=lambda value: getattr(value, "text", str(value)))
    assert '\\"valid\\": true' in text or '"valid": true' in text
    assert (tmp_path / "c.seq").is_file()
    assert (tmp_path / "c.design.json").is_file()
    contents = picture[0] if isinstance(picture, tuple) else picture
    contents = getattr(contents, "content", contents)
    assert [getattr(item, "type", None) for item in contents] == ["image", "text"]


# --------------------------------------------------------------------------
# Spectral-spatial EPI (dynamic metabolite imaging)
# --------------------------------------------------------------------------

SPSP_EXAMPLE = "c13_spsp_epi_mouse_7t"


def _spsp_design(**changes):
    design = json.loads(
        json.dumps(sequences.get_sequence_example(SPSP_EXAMPLE)["design"])
    )
    for path, value in changes.items():
        target = design["parameters"]
        keys = path.split("__")
        for key in keys[:-1]:
            target = target[int(key)] if key.isdigit() else target[key]
        last = keys[-1]
        if value is None and last.startswith("drop_"):
            target.pop(last[len("drop_") :])
        elif last.isdigit():
            target[int(last)] = value
        else:
            target[last] = value
    return design


@pytest.fixture(scope="module")
def spsp_report():
    return sequences.validate_sequence_design(_spsp_design())


def test_spsp_example_reports_pulses_flips_and_temporal_resolution(spsp_report):
    report = spsp_report
    assert report["valid"], report["errors"]
    summary = report["summary"]
    assert summary["repetitions"] == 60
    assert summary["repetition_time_s"] == pytest.approx(1.0)
    assert summary["flip_angle_deg"] == {"Pyruvate": 5, "Lactate": 15, "Alanine": 15}
    spsp = summary["spsp"]
    assert spsp["temporal_resolution_s"] == {
        "Pyruvate": 3.0,
        "Lactate": 3.0,
        "Alanine": 3.0,
    }
    assert [pulse["target"] for pulse in spsp["pulses"]] == [
        "Pyruvate",
        "Lactate",
        "Alanine",
    ]
    for pulse in spsp["pulses"]:
        assert 0 < pulse["duration_s"] <= 0.03
        assert pulse["spectral_bandwidth_hz"] > 0
        assert pulse["peak_b1_ut"] > 0
        assert pulse["meets_leak_tolerance"]
    matrix = spsp["flip_angle_matrix_deg"]
    assert matrix["Lactate"]["Lactate"] == pytest.approx(15, abs=0.5)
    assert matrix["Pyruvate"]["Pyruvate"] == pytest.approx(5, abs=0.2)
    assert matrix["Lactate"]["Pyruvate"] < 0.05 * 15 + 0.01
    assert set(matrix["Alanine"]) == {"Pyruvate", "Lactate", "Alanine", "Bicarbonate"}
    steps = spsp["cycle"]["steps"]
    assert [step["target"] for step in steps] == ["Pyruvate", "Lactate", "Alanine"]
    assert steps[1]["rf_and_receiver_hz_from_reference"] == pytest.approx(919.8, abs=1)
    assert [item["name"] for item in spsp["not_modelled_in_mouse_phantom"]] == [
        "Bicarbonate"
    ]
    assert any(
        "Bicarbonate" in warning["message"] and "not modelled" in warning["message"]
        for warning in report["warnings"]
    )


def test_spsp_default_design_is_c13_and_builds():
    design = sequences.default_sequence("spsp_epi")
    assert design["nucleus"] == "C13"
    parameters = sequences.sequence_design_schema("spsp_epi")["properties"][
        "parameters"
    ]["properties"]
    assert {"metabolites", "cycle", "pulse", "fov_m"} <= set(parameters)
    assert not {"flip_angle_deg", "repetitions", "repetition_time_s"} & set(parameters)


@pytest.mark.parametrize(
    "changes, path",
    [
        ({"cycle__order__1": "Lactat"}, "parameters.cycle.order[1]"),
        ({"metabolites__1__drop_flip_angle_deg": None}, "parameters.metabolites[1]"),
        ({"flip_angle_deg": 10}, "parameters.flip_angle_deg"),
        ({"cycle__frame_time_s": 0.03}, "parameters.cycle.frame_time_s"),
        ({"cycle__center_frequency": "middle"}, "parameters.cycle.center_frequency"),
        ({"metabolites__0__ppm": "high"}, "parameters.metabolites[0].ppm"),
    ],
)
def test_spsp_errors_point_at_the_field(changes, path):
    report = sequences.validate_sequence_design(_spsp_design(**changes))
    assert not report["valid"]
    paths = _paths(report["errors"])
    assert any(item.startswith(path) for item in paths), report["errors"]
    for error in report["errors"]:
        assert error["message"]


def test_spsp_short_frame_names_the_minimum():
    report = sequences.validate_sequence_design(_spsp_design(cycle__frame_time_s=0.03))
    error = next(
        e for e in report["errors"] if e["path"] == "parameters.cycle.frame_time_s"
    )
    assert "needs" in error["message"]
    assert "frame_time_s ≥" in error["suggestion"]


def test_spsp_close_peaks_warn_or_fail_as_not_separable():
    design = _spsp_design()
    design["parameters"]["metabolites"].append(
        {"name": "Pyruvate hydrate", "ppm": 171.3, "excite": False}
    )
    report = sequences.validate_sequence_design(design)
    findings = report["errors"] + report["warnings"]
    assert any(
        "separ" in item["message"].lower() and "hydrate" in item["message"]
        for item in findings
    ), findings


def test_spsp_render_shows_frame_cycle_and_profiles(tmp_path, monkeypatch):
    monkeypatch.setenv(server.OUTPUT_DIR_ENV, str(tmp_path))
    design = _spsp_design()
    png, info = server.render_sequence_file(design=design)
    assert png.startswith(b"\x89PNG")
    assert info["frame_cycle"]
    assert {pulse["target"] for pulse in info["pulses"]} == {
        "Pyruvate",
        "Lactate",
        "Alanine",
    }
    server.save_sequence_file(design, "s.seq")
    png, info = server.render_sequence_file(path="s.seq")
    assert png.startswith(b"\x89PNG") and info["frame_cycle"]
    _, info = server.render_sequence_file(design=design, time_window_ms=[0, 40])
    assert "frame_cycle" not in info and info["rf_pulses_shown"] >= 1


def test_mcp_server_plans_an_spsp_epi(tmp_path, monkeypatch):
    pytest.importorskip("mcp")
    monkeypatch.setenv(server.OUTPUT_DIR_ENV, str(tmp_path))
    design = _spsp_design()
    design["parameters"]["metabolites"][1]["flip_angle_deg"] = 15
    design["parameters"]["metabolites"][2] = {
        "name": "Bicarbonate",
        "ppm": 160.9,
        "flip_angle_deg": 90,
    }
    design["parameters"]["metabolites"][3] = {
        "name": "Alanine",
        "ppm": 176.5,
        "excite": False,
    }
    design["parameters"]["cycle"]["order"] = ["Pyruvate", "Lactate", "Bicarbonate"]

    async def run():
        app = server.build_server()
        default = await app.call_tool("default_sequence", {"sequence": "spsp_epi"})
        output = await app.call_tool("validate_sequence", {"design": design})
        picture = await app.call_tool("render_sequence", {"design": design})
        await app.call_tool("save_sequence", {"design": design, "filename": "s.seq"})
        return default, output, picture

    default, output, picture = asyncio.run(run())
    text = lambda value: json.dumps(  # noqa: E731
        value, default=lambda item: getattr(item, "text", str(item))
    )
    assert "C13" in text(default)
    body = text(output)
    assert '\\"valid\\": true' in body or '"valid": true' in body
    assert "flip_angle_matrix_deg" in body and "Bicarbonate" in body
    assert (tmp_path / "s.seq").is_file()
    contents = picture[0] if isinstance(picture, tuple) else picture
    contents = getattr(contents, "content", contents)
    assert [getattr(item, "type", None) for item in contents] == ["image", "text"]
