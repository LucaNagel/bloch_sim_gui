"""Mouse perfusion phantom tools of the agent API and MCP server."""

import asyncio
import json
from dataclasses import fields

import pytest

from blochsimulator.agent_api import mouse, server
from blochsimulator.mouse_phantom import (
    MousePerfusionConfig,
    MousePerfusionPhantom,
    injection_compounds,
)
from blochsimulator.units import relative_polarization_to_percent

PNG_MAGIC = b"\x89PNG\r\n\x1a\n"
SMALL = {"shape": [24, 24, 40]}


def test_schema_documents_every_config_field_and_the_pools():
    schema = mouse.mouse_phantom_schema()
    json.dumps(schema)
    names = {field.name for field in fields(MousePerfusionConfig)}
    assert names <= set(schema["fields"])
    assert all(schema["fields"][name]["description"] for name in names)
    pyruvate = schema["compounds_by_nucleus"]["C13"]["pyruvate"]["pools"]
    assert [pool["name"] for pool in pyruvate] == ["Pyruvate", "Lactate", "Alanine"]
    lactate = pyruvate[1]
    assert lactate["ppm"] == pytest.approx(183.35)
    # 13C at 7 T: 74.97 Hz/ppm.
    assert lactate["offset_hz"] == pytest.approx(12.274 * 74.97, abs=1.0)
    assert "bicarbonate" in schema["not_modelled"]
    assert set(schema["compounds_by_nucleus"]["H1"]) == set(injection_compounds("H1"))


@pytest.mark.parametrize(
    "nucleus, compound",
    [
        ("C13", "pyruvate"),
        ("C13", "lactate"),
        ("C13", "z_ompd"),
        ("C13", "contrast_agent"),
        ("H1", "none"),
        ("H1", "contrast_agent"),
    ],
)
def test_defaults_validate_without_findings(nucleus, compound):
    design = mouse.default_mouse_phantom(nucleus, compound)
    json.dumps(design)
    report = mouse.validate_mouse_phantom(design)
    assert report["valid"], report["errors"]
    assert report["warnings"] == []
    assert report["summary"]["pools"]


def test_default_pyruvate_matches_the_gui_designer():
    design = mouse.default_mouse_phantom()
    config = mouse.build_mouse_config(design)
    assert config.injection_compound == "pyruvate"
    percent = relative_polarization_to_percent(
        config.injection_polarization, "C13", 7.0, config.temperature_k
    )
    assert percent == pytest.approx(20.0)
    assert config.renal_excretion_s_inv == pytest.approx(0.0024)
    summary = mouse.validate_mouse_phantom(design)["summary"]
    assert summary["injection"]["dose_umol"] == pytest.approx(20.0)
    assert summary["injection"]["dose_mmol_per_kg"] == pytest.approx(0.8)
    assert "Bicarbonate" in summary["not_modelled"]


def test_excretion_follows_a_changed_compound():
    design = mouse.default_mouse_phantom()
    design["injection_compound"] = "z_ompd"
    assert mouse.build_mouse_config(design).renal_excretion_s_inv == pytest.approx(0.12)


def test_partial_design_keeps_current_defaults():
    config = mouse.build_mouse_config({"injection_compound": "pyruvate"})
    assert config.renal_excretion_s_inv == pytest.approx(0.0024)
    assert config.renal_pelvis_enabled


def test_errors_carry_the_field_and_a_suggestion():
    report = mouse.validate_mouse_phantom(
        {"kpl_cortex": 0.1, "shape": [24, 24], "schema_version": 99}
    )
    assert not report["valid"]
    by_path = {error["path"]: error for error in report["errors"]}
    assert "left_cortex_kpl_s_inv" in by_path["kpl_cortex"]["hint"]
    assert "shape" in by_path
    assert "schema_version" in by_path

    report = mouse.validate_mouse_phantom({"injection_compound": "bicarbonate"})
    assert report["errors"][0]["path"] == "injection_compound"

    report = mouse.validate_mouse_phantom(
        {"nucleus": "H1", "injection_compound": "pyruvate"}
    )
    assert report["errors"][0]["path"] == "injection_compound"

    report = mouse.validate_mouse_phantom(
        {"injection_polarization_percent": 20, "injection_polarization": 1000}
    )
    assert report["errors"][0]["path"] == "injection_polarization_percent"
    report = mouse.validate_mouse_phantom({"injection_polarization_percent": 120})
    assert report["errors"][0]["path"] == "injection_polarization_percent"

    assert not mouse.validate_mouse_phantom([1, 2])["valid"]
    with pytest.raises(ValueError, match="kpl_cortex"):
        mouse.build_mouse_config({"kpl_cortex": 0.1})


def test_plausibility_warnings():
    report = mouse.validate_mouse_phantom(
        {
            "fov_m": [0.02, 0.032, 0.105],
            "renal_excretion_s_inv": 0.12,
            "injection_polarization_percent": 0.001,
        }
    )
    paths = {warning["path"] for warning in report["warnings"]}
    assert {
        "fov_m[0]",
        "renal_excretion_s_inv",
        "injection_polarization_percent",
    } <= paths


def test_render_shows_anatomy_and_peak_times():
    phantom = mouse.build_mouse_config(SMALL).build()
    png, caption = mouse.render_mouse_png(phantom)
    assert png.startswith(PNG_MAGIC)
    json.dumps(caption)
    assert "Left kidney cortex" in caption["tissues_shown"]
    courses = caption["time_courses"]
    assert set(courses["organs_mM"]) >= {"Heart", "Kidneys", "Liver"}
    pools = courses["kidney_pools_signal"]
    assert pools["Lactate"]["peak_time_s"] > pools["Pyruvate"]["peak_time_s"]
    with pytest.raises(ValueError):
        mouse.render_mouse_png(phantom, slice_center=[0.5, 2.0, 0.5])


def test_save_load_and_render_a_mouse_file(tmp_path, monkeypatch):
    monkeypatch.setenv(server.OUTPUT_DIR_ENV, str(tmp_path))
    design = {**mouse.default_mouse_phantom(), **SMALL, "left_cortex_kpl_s_inv": 0.1}
    result = server.save_mouse_phantom_file(design, "mouse.npz")
    assert result["saved"]
    loaded = MousePerfusionPhantom.load(tmp_path / "mouse.npz")
    assert loaded.config.left_cortex_kpl_s_inv == pytest.approx(0.1)
    with pytest.raises(ValueError, match="exists"):
        server.save_mouse_phantom_file(design, "mouse.npz")
    with pytest.raises(ValueError, match="bare file name"):
        server.save_mouse_phantom_file(design, "../mouse.npz")
    assert not server.save_mouse_phantom_file({"kpl": 1}, "bad.npz")["saved"]

    report = server.load_phantom_report(server.resolve_phantom_path("mouse.npz"))
    assert report["kind"] == "mouse"
    again = mouse.validate_mouse_phantom(report["design"])
    assert again["valid"], again["errors"]
    assert mouse.build_mouse_config(report["design"]) == loaded.config

    png, info = server.render_mouse_file(path="mouse.npz", png_filename="m.png")
    assert png.startswith(PNG_MAGIC)
    assert (tmp_path / "m.png").read_bytes() == png
    png, info = server.render_mouse_file(design={"kpl": 1})
    assert png is None and not info["rendered"]


def test_mcp_server_runs_the_mouse_tools():
    pytest.importorskip("mcp")
    app = server.build_server()

    async def run():
        tools = {tool.name for tool in await app.list_tools()}
        assert tools >= {
            "get_mouse_schema",
            "default_mouse_phantom",
            "validate_mouse_phantom",
            "save_mouse_phantom",
            "render_mouse_phantom",
        }
        output = await app.call_tool(
            "validate_mouse_phantom", {"design": {"injection_compound": "lactate"}}
        )
        picture = await app.call_tool("render_mouse_phantom", {"design": SMALL})
        return output, picture

    output, picture = asyncio.run(run())
    text = json.dumps(output, default=lambda value: getattr(value, "text", str(value)))
    assert '\\"valid\\": true' in text or '"valid": true' in text
    contents = picture[0] if isinstance(picture, tuple) else picture
    contents = getattr(contents, "content", contents)
    assert [getattr(item, "type", None) for item in contents] == ["image", "text"]
