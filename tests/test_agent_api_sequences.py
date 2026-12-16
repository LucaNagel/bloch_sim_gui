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
