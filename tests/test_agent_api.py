"""Tests for the AI reference (schema, validation, examples, MCP server)."""

import asyncio
import dataclasses
import json

import numpy as np
import pytest

from blochsimulator import BlochSimulator
from blochsimulator.agent_api import (
    SCHEMA_VERSION,
    get_example,
    list_compounds,
    list_examples,
    list_nuclei,
    phantom_design_schema,
    validate_phantom_design,
)
from blochsimulator.agent_api import catalog, preview, schema as schema_module, server
from blochsimulator.dynamic_phantom import DynamicSpectralPhantom
from blochsimulator.phantom import Phantom
from blochsimulator.phantom_design import PhantomDesign
from blochsimulator.sequence import SequenceProgram
from blochsimulator.spectral_phantom import SpectralPhantom
from blochsimulator.units import NUCLEUS_GAMMA_HZ_PER_T

EXAMPLE_NAMES = [entry["name"] for entry in list_examples()]


def _paths(findings):
    return {item["path"] for item in findings}


# --------------------------------------------------------------------------
# Schema
# --------------------------------------------------------------------------


def test_schema_covers_every_dataclass_field_with_a_description():
    for cls in schema_module.documented_classes():
        documented = set(schema_module.FIELD_DOCS[cls])
        fields = set(schema_module.field_names(cls))
        assert documented == fields, cls.__name__
        for name in fields:
            assert schema_module.optional_description(cls, name), (cls, name)


def test_schema_is_json_and_lists_design_fields():
    schema = phantom_design_schema()
    json.dumps(schema)
    properties = set(schema["properties"])
    assert properties == set(schema_module.field_names(PhantomDesign)) | {
        "schema_version"
    }
    shape = schema["$defs"]["ShapeDefinition"]["properties"]
    assert shape["kind"]["enum"] == ["ellipsoid", "box", "cylinder"]
    assert shape["center"]["minItems"] == shape["center"]["maxItems"] == 3
    peak = schema["$defs"]["SpectralPeakDefinition"]["properties"]
    assert peak["t2_star_s"]["exclusiveMinimum"] == 0
    assert peak["frequency_hz"]["deprecated"] is True


# --------------------------------------------------------------------------
# Compatibility: designs written by the simulator validate unchanged
# --------------------------------------------------------------------------


@pytest.mark.parametrize("nucleus", ["H1", "C13", "P31", "F19", "Na23"])
def test_default_designs_round_trip_without_findings(nucleus):
    design = catalog.default_phantom(nucleus, 3.0)
    report = validate_phantom_design(json.loads(json.dumps(design)))
    assert report["valid"], report["errors"]
    assert report["warnings"] == []


def test_legacy_design_without_schema_version_still_loads():
    # Shape of a file saved before ppm offsets: Hz frequency, Hz B0, no
    # nucleus metadata, no supersampling fields.
    legacy = {
        "name": "Old design",
        "shape": [8, 8, 8],
        "fov_m": [0.02, 0.02, 0.02],
        "field_strength_t": 3.0,
        "nucleus": "H1",
        "shapes": [
            {
                "name": "Vial",
                "kind": "ellipsoid",
                "b0_hz": 5.0,
                "peaks": [{"name": "Water", "frequency_hz": 10.0, "t2_star_s": 0.05}],
            }
        ],
    }
    report = validate_phantom_design(legacy, build=True)
    assert report["valid"], report["errors"]
    peak = report["summary"]["shapes"][0]["peaks"][0]
    assert peak["offset_hz"] == pytest.approx(10.0, abs=1e-6)


def test_dynamic_b0_curve_of_old_files_is_reported_as_warning():
    design = catalog.default_phantom("H1", 3.0)
    design["dynamic_b0_curve"] = {"times_s": [0.0], "values": [0.0]}
    report = validate_phantom_design(design)
    assert report["valid"]
    assert any("dynamic B0" in item["message"] for item in report["warnings"])


# --------------------------------------------------------------------------
# Findings
# --------------------------------------------------------------------------


def test_every_structural_error_is_reported_with_its_path():
    bad = {
        "nucleus": "C-13",
        "fov_m": [0.02, 0.02, 0.02],
        "shapes": [
            {
                "name": "a",
                "center": [0.9, 0.5],
                "size": 0.5,
                "peaks": [{"name": "Pyr", "t2_star": 0.03, "t2_star_s": -1}],
            },
            {"name": "a", "peaks": []},
        ],
    }
    report = validate_phantom_design(bad)
    assert not report["valid"]
    assert report["summary"] is None
    assert _paths(report["errors"]) == {
        "nucleus",
        "shapes[0].center",
        "shapes[0].size",
        "shapes[0].peaks[0].t2_star_s",
        "shapes[1].peaks",
        "shapes[1].name",
    }
    nucleus = next(item for item in report["errors"] if item["path"] == "nucleus")
    assert nucleus["suggestion"] == "use 'C13'"
    typo = report["warnings"][0]
    assert typo["path"] == "shapes[0].peaks[0].t2_star"
    assert "t2_star_s" in typo["suggestion"]


def test_non_object_and_missing_shapes_are_errors():
    assert not validate_phantom_design([1, 2])["valid"]
    report = validate_phantom_design({"name": "empty"})
    assert "shapes" in _paths(report["errors"])


def test_cross_field_rules_are_errors():
    design = catalog.default_phantom("C13", 3.0)
    design["shapes"][0]["peaks"].append(dict(design["shapes"][0]["peaks"][0]))
    design["simulation_ppm_range"] = [180.0, 170.0]
    design["lactate_peak_name"] = "Pyruvate"
    design["pyruvate_inflow_polarization_curve"] = {
        "times_s": [0.0, 1.0],
        "values": [1.0, 1.0],
    }
    design["kinetic_regions"] = [
        {"name": "R", "size": [0.2, 0.2, 0.2]},
        {"name": "R", "size": [0.2, 0.2, 0.2]},
    ]
    report = validate_phantom_design(design)
    assert {
        "shapes[0].peaks[1].name",
        "simulation_ppm_range",
        "lactate_peak_name",
        "pyruvate_inflow_polarization_curve",
        "kinetic_regions[1].name",
    } <= _paths(report["errors"])


def test_plausibility_warnings_name_the_likely_mistake():
    design = {
        "nucleus": "C13",
        "field_strength_t": 3.0,
        "spectral_reference_ppm": 171.0,
        "spectral_bandwidth_ppm": 30.0,
        "shape": [32, 32, 32],
        "fov_m": [0.04, 0.04, 0.04],
        "shapes": [
            {
                "name": "s",
                "center": [0.9, 0.5, 0.5],
                "size": [0.4, 0.01, 0.4],
                "rotation_deg": [0, 0, 45],
                "peaks": [
                    {
                        "name": "Lactate",
                        "frequency_ppm": 183.3,
                        "t2_star_s": 60,
                        "t1_s": 25,
                    }
                ],
            }
        ],
    }
    report = validate_phantom_design(design)
    assert report["valid"]
    warnings = {item["path"]: item for item in report["warnings"]}
    assert set(warnings) == {
        "shapes[0]",
        "shapes[0].size",
        "shapes[0].peaks[0].t2_star_s",
        "shapes[0].peaks[0].frequency_ppm",
    }
    assert "12.3" in warnings["shapes[0].peaks[0].frequency_ppm"]["suggestion"]


def test_shape_outside_the_fov_and_excluded_peaks_are_errors():
    design = catalog.default_phantom("H1", 3.0)
    design["shapes"][0]["center"] = [2.0, 0.5, 0.5]
    design["simulation_ppm_range"] = [10.0, 12.0]
    report = validate_phantom_design(design)
    assert {"shapes[0]", "simulation_ppm_range"} <= _paths(report["errors"])


def test_dynamic_design_without_kinetic_peak_names_warns():
    design = catalog.default_phantom("C13", 3.0)
    design["dynamic_enabled"] = True
    report = validate_phantom_design(design)
    assert report["valid"]
    assert "lactate_peak_name" in _paths(report["warnings"])


def test_build_check_is_skipped_for_large_designs():
    design = catalog.default_phantom("H1", 3.0)
    design["shape"] = [128, 128, 128]
    report = validate_phantom_design(design, build=True)
    assert report["valid"]
    assert "build" not in report["summary"]
    assert any("build check skipped" in item["message"] for item in report["warnings"])


def test_wrong_schema_version_is_an_error():
    design = catalog.default_phantom("H1", 3.0)
    design["schema_version"] = SCHEMA_VERSION + 1
    assert "schema_version" in _paths(validate_phantom_design(design)["errors"])


# --------------------------------------------------------------------------
# Catalog
# --------------------------------------------------------------------------


def test_catalog_lists_nuclei_and_compounds():
    nuclei = {entry["nucleus"]: entry for entry in list_nuclei(3.0)}
    assert set(nuclei) == set(NUCLEUS_GAMMA_HZ_PER_T)
    assert nuclei["C13"]["larmor_mhz"] == pytest.approx(32.115, rel=1e-4)
    compounds = list_compounds("C13")
    pyruvate = next(item for item in compounds if item["key"] == "pyruvate")
    assert pyruvate["chemical_shift_ppm"] == pytest.approx(171.076)
    assert pyruvate["sources"]
    with pytest.raises(ValueError, match="unknown nucleus"):
        list_compounds("C14")
    with pytest.raises(ValueError, match="unknown example"):
        get_example("missing")


# --------------------------------------------------------------------------
# Examples: load, validate, build and simulate every one
# --------------------------------------------------------------------------


def test_there_are_examples_for_static_and_dynamic_designs():
    assert len(EXAMPLE_NAMES) >= 4
    designs = [get_example(name)["design"] for name in EXAMPLE_NAMES]
    assert any(design.get("dynamic_enabled") for design in designs)
    assert {design["nucleus"] for design in designs} >= {"H1", "C13"}


@pytest.mark.parametrize("name", EXAMPLE_NAMES)
def test_example_validates_without_findings_and_builds(name):
    example = get_example(name)
    assert example["title"] and example["description"]
    report = validate_phantom_design(example["design"], build=True)
    assert report["valid"], report["errors"]
    assert report["warnings"] == []
    assert "build" in report["summary"]


@pytest.mark.parametrize("name", EXAMPLE_NAMES)
def test_example_simulates_with_expected_physics(name):
    data = get_example(name)["design"]
    report = validate_phantom_design(data)
    clean = {key: value for key, value in data.items() if key != "schema_version"}
    phantom = PhantomDesign.from_dict(clean).build()

    if isinstance(phantom, DynamicSpectralPhantom):
        duration_s = 2.0
        result = BlochSimulator(use_parallel=False).simulate_dynamic_sequence(
            SequenceProgram((), duration_s=duration_s),
            phantom,
            simulation_timestep_s=0.5,
        )
        if phantom.contrast_relaxation is not None:
            mz = result.final_pool_magnetization[..., 2]
            assert np.all(np.isfinite(mz))
            assert float(np.max(np.abs(mz))) > 0.0
            return
        names = [pool.name for pool in phantom.pools]
        lactate = result.final_pool_magnetization[names.index("Lactate"), ..., 2]
        kpl = phantom.kpl_map_s_inv
        assert np.all(np.isfinite(lactate))
        fast = lactate[kpl > 0.04].mean()
        slow = lactate[(kpl > 0) & (kpl < 0.02)].mean()
        # Lactate is made from pyruvate at the local kPL.
        assert fast > 3.0 * slow > 0.0
        return

    assert isinstance(phantom, SpectralPhantom)
    fid = phantom.simulate_fid(acquisition_time=1.0, dwell_time=0.25e-3)
    magnitude = np.abs(fid["spectrum"])
    frequency = fid["frequency"]
    assert np.all(np.isfinite(magnitude)) and magnitude.max() > 0
    bin_hz = frequency[1] - frequency[0]
    for shape in report["summary"]["shapes"]:
        for peak in shape["peaks"]:
            # The FID rotates as exp(-i 2π f t), so a peak appears at -f.
            index = int(np.argmin(np.abs(frequency + peak["offset_hz"])))
            # A local maximum sits within 2 Hz of the expected position.
            reach = int(np.ceil(6.0 / bin_hz))
            local = magnitude[index - reach : index + reach + 1]
            assert abs(int(np.argmax(local)) - reach) * bin_hz <= 2.0, (
                shape["name"],
                peak["name"],
            )


# --------------------------------------------------------------------------
# Saving and the MCP server
# --------------------------------------------------------------------------


def test_save_phantom_writes_a_loadable_file_into_the_output_directory(
    tmp_path, monkeypatch
):
    monkeypatch.setenv(server.OUTPUT_DIR_ENV, str(tmp_path))
    design = get_example("c13_pyruvate_lactate_vials")["design"]
    result = server.save_phantom_file(design, "vials.npz")
    assert result["saved"]
    loaded = SpectralPhantom.load(tmp_path / "vials.npz")
    assert {species.name for species in loaded.species} == {
        "Pyruvate vial: Pyruvate",
        "Lactate vial: Lactate",
    }
    with pytest.raises(ValueError, match="exists"):
        server.save_phantom_file(design, "vials.npz")
    assert server.save_phantom_file(design, "vials.npz", overwrite=True)["saved"]


def test_save_phantom_refuses_paths_and_invalid_designs(tmp_path, monkeypatch):
    monkeypatch.setenv(server.OUTPUT_DIR_ENV, str(tmp_path))
    design = catalog.default_phantom("H1", 3.0)
    for name in ("../escape.npz", "sub/dir.npz", "x.txt"):
        with pytest.raises(ValueError):
            server.save_phantom_file(design, name)
    design["shapes"] = []
    result = server.save_phantom_file(design, "bad.npz")
    assert result["saved"] is False and result["errors"]
    assert list(tmp_path.iterdir()) == []


def test_mcp_server_registers_and_runs_tools():
    pytest.importorskip("mcp")
    app = server.build_server()

    async def run():
        tools = {tool.name for tool in await app.list_tools()}
        assert tools >= {
            "load_phantom",
            "render_phantom",
            "get_phantom_schema",
            "list_nuclei",
            "list_compounds",
            "list_examples",
            "get_example",
            "default_phantom",
            "validate_phantom",
            "save_phantom",
        }
        resources = {str(item.uri) for item in await app.list_resources()}
        assert {
            "blochsim://schema/phantom-design",
            "blochsim://guide/phantom",
        } <= resources
        design = get_example("h1_water_b0_gradient")["design"]
        output = await app.call_tool("validate_phantom", {"design": design})
        picture = await app.call_tool("render_phantom", {"design": design})
        return output, picture

    output, picture = asyncio.run(run())
    text = json.dumps(output, default=lambda value: getattr(value, "text", str(value)))
    assert '\\"valid\\": true' in text or '"valid": true' in text
    contents = picture[0] if isinstance(picture, tuple) else picture
    contents = getattr(contents, "content", contents)
    kinds = [getattr(item, "type", None) for item in contents]
    assert kinds == ["image", "text"]
    assert contents[0].mime_type == "image/png"


# --------------------------------------------------------------------------
# Loading and rendering phantom files
# --------------------------------------------------------------------------

PNG_MAGIC = b"\x89PNG\r\n\x1a\n"


@pytest.mark.parametrize(
    "name", ["c13_pyruvate_lactate_vials", "c13_hp_pyruvate_tumour"]
)
def test_load_phantom_returns_the_saved_design(tmp_path, monkeypatch, name):
    monkeypatch.setenv(server.OUTPUT_DIR_ENV, str(tmp_path))
    design = get_example(name)["design"]
    server.save_phantom_file(design, f"{name}.npz")

    report = preview.load_phantom_report(server.resolve_phantom_path(f"{name}.npz"))
    assert report["editable"]
    assert validate_phantom_design(report["design"])["valid"]
    assert report["design"]["name"] == design["name"]
    assert len(report["design"]["shapes"]) == len(design["shapes"])
    summary = report["summary"]
    assert summary["matrix"] == design["shape"]
    assert summary["fov_mm"] == pytest.approx([1e3 * f for f in design["fov_m"]])
    occupied = [item for item in summary["components"] if item["voxels"]]
    assert occupied
    for item in occupied:
        for low, high in item["extent_mm"]:
            assert low < high


def test_vials_summary_and_picture_put_each_vial_on_its_side(tmp_path, monkeypatch):
    monkeypatch.setenv(server.OUTPUT_DIR_ENV, str(tmp_path))
    design = get_example("c13_pyruvate_lactate_vials")["design"]
    server.save_phantom_file(design, "vials.npz")
    report = preview.load_phantom_report(tmp_path / "vials.npz")
    extent = {
        item["name"]: item["extent_mm"] for item in report["summary"]["components"]
    }
    # Vial centres at 0.3 and 0.7 of a 40 mm FOV: x = -8 mm and +8 mm.
    assert (
        extent["Pyruvate vial: Pyruvate"][0][1]
        < 0
        < extent["Lactate vial: Lactate"][0][0]
    )

    png, info = server.render_phantom_file(path="vials.npz", png_filename="vials.png")
    assert png.startswith(PNG_MAGIC)
    assert (tmp_path / "vials.png").read_bytes() == png
    assert info["outlined_components"] == [
        "Pyruvate vial: Pyruvate",
        "Lactate vial: Lactate",
    ]
    # The default sagittal slice goes through a vial, not the gap between.
    assert abs(info["slices_mm"]["sagittal"]["x"]) > 4.0


def test_render_marks_kpl_regions_and_empty_components():
    phantom = PhantomDesign.from_dict(
        {
            k: v
            for k, v in get_example("c13_hp_pyruvate_tumour")["design"].items()
            if k != "schema_version"
        }
    ).build()
    png, info = preview.render_phantom_png(phantom, slice_center=[0.65, 0.5, 0.5])
    assert png.startswith(PNG_MAGIC)
    assert info["kpl_regions_dashed_magenta"]
    assert info["empty_components"] == ["Lactate"]
    assert info["slices_mm"]["sagittal"]["x"] == pytest.approx(5.833, abs=1e-3)
    with pytest.raises(ValueError, match="0..1"):
        preview.render_phantom_png(phantom, slice_center=[1.5, 0.5, 0.5])
    with pytest.raises(ValueError, match="three values"):
        preview.render_phantom_png(phantom, slice_center=[0.5, 0.5])


def test_conventional_2d_phantom_loads_as_read_only_and_renders(tmp_path):
    shape = (8, 6)
    pd = np.zeros(shape)
    pd[2:6, 1:4] = 1.0
    phantom = Phantom(
        shape=shape,
        fov=(0.08, 0.06),
        t1_map=np.full(shape, 1.0),
        t2_map=np.full(shape, 0.1),
        pd_map=pd,
    )
    phantom.save(tmp_path / "plain.npz")
    report = preview.load_phantom_report(tmp_path / "plain.npz")
    assert report["editable"] is False and report["design"] is None
    assert report["summary"]["matrix"] == [8, 6, 1]
    component = report["summary"]["components"][0]
    assert component["voxels"] == 12
    assert component["extent_mm"][0] == pytest.approx([-20.0, 20.0])
    png, _ = preview.render_phantom_png(
        preview.load_phantom_object(tmp_path / "plain.npz")
    )
    assert png.startswith(PNG_MAGIC)


def test_render_and_load_refuse_bad_input(tmp_path, monkeypatch):
    monkeypatch.setenv(server.OUTPUT_DIR_ENV, str(tmp_path))
    design = catalog.default_phantom("H1", 3.0)
    with pytest.raises(ValueError, match="either design or path"):
        server.render_phantom_file()
    with pytest.raises(ValueError, match="either design or path"):
        server.render_phantom_file(design, "x.npz")
    with pytest.raises(ValueError, match="bare name"):
        server.render_phantom_file(design, png_filename="../x.png")
    with pytest.raises(ValueError, match="does not exist"):
        server.resolve_phantom_path("missing.npz")
    with pytest.raises(ValueError, match="end in one of"):
        server.resolve_phantom_path("notes.txt")
    design["shapes"] = []
    png, info = server.render_phantom_file(design)
    assert png is None and info["rendered"] is False and info["errors"]
