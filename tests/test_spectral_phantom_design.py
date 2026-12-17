from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pyqtgraph as pg
import pytest
from PyQt5.QtCore import QPointF, QSettings, Qt
from PyQt5.QtTest import QTest
from PyQt5.QtWidgets import (
    QApplication,
    QFileDialog,
    QGroupBox,
    QHeaderView,
    QLabel,
    QWidget,
)
from unittest.mock import MagicMock, patch

from blochsimulator import BlochSimulator
from blochsimulator.default_phantoms import default_phantom_design
from blochsimulator.kspace_widget import TrajectoryWidget
from blochsimulator.phantom_design import (
    PhantomDesign,
    ShapeDefinition,
    SpectralPeakDefinition,
)
from blochsimulator.sequence import ADCEvent, RFEvent, SequenceProgram
from blochsimulator.spectral_phantom import SpectralPhantom
from blochsimulator.ui.phantom_designer import (
    SpectralPhantomDesignerDialog,
    _shape_xy_projection,
    shape_preview_color,
    load_any_phantom,
    sequence_axis_grids,
)
from blochsimulator.ui.sequence_geometry_viewer import SequenceGeometry
from blochsimulator.ui.default_settings import WorkspaceDefaults
from blochsimulator.ui.sequence_simulation_widget import SequenceSimulationWidget
from blochsimulator.ui.main_window import BlochSimulatorGUI
from blochsimulator.ui.b0_widgets import B0WorkspaceWidget
from blochsimulator.ui.volume_viewer import VolumeViewerWidget
from blochsimulator.mouse_phantom import MousePerfusionConfig
from blochsimulator.b0_field import B0FieldSettings, PhantomB0Field
from blochsimulator.ui.widgets import IMAGE_HISTOGRAM_WIDTH
from blochsimulator.phantom_widget import (
    PhantomCreatorWidget,
    PhantomViewerWidget,
    PhantomWidget,
)
from blochsimulator.units import hz_to_ppm, ppm_to_hz


def test_new_phantom_designer_uses_new_spectral_defaults(tmp_path):
    app = QApplication.instance() or QApplication([])
    settings = QSettings(str(tmp_path / "settings.ini"), QSettings.IniFormat)
    settings.setValue("defaults/phantom_fov_x_mm", 80.0)
    settings.setValue("defaults/phantom_fov_y_mm", 70.0)
    settings.setValue("defaults/phantom_fov_z_mm", 60.0)
    settings.setValue("defaults/phantom_nucleus", "C13")
    settings.setValue("defaults/field_strength_t", 7.0)

    dialog = SpectralPhantomDesignerDialog(settings=settings)

    assert [spin.value() for spin in dialog.matrix_spins] == [64, 64, 64]
    assert [spin.value() for spin in dialog.fov_spins] == pytest.approx(
        [80.0, 70.0, 32.0]
    )
    assert dialog.nucleus.currentData() == "C13"
    assert dialog.field_strength_t.value() == 7.0
    assert dialog.spectral_bandwidth_ppm.value() == pytest.approx(5.0)
    assert dialog.spectral_points.value() == 257
    assert dialog.isotope_enrichment.value() == pytest.approx(100.0)
    assert "Object volume" in dialog.object_amount_info.text()
    assert "observed C13 nuclei" in dialog.object_amount_info.text()
    assert dialog.spectral_window_center_ppm.value() == pytest.approx(0.0)
    assert float(dialog.peak_table.item(0, 5).text()) == pytest.approx(20.0)
    assert dialog.supersampling_enabled.isChecked()
    assert dialog.supersampling_factor.isEnabled()
    assert dialog.design.shapes[0].kind == "cylinder"
    titled_groups = {
        group.title(): group
        for group in dialog.findChildren(QGroupBox)
        if group.title()
    }
    assert set(titled_groups) >= {
        "Phantom geometry",
        "Spectral settings and preview",
    }
    assert titled_groups["Phantom geometry"].fontInfo().bold()
    assert titled_groups["Spectral settings and preview"].fontInfo().bold()
    labels = {label.text(): label for label in dialog.findChildren(QLabel)}
    assert "Sequence reference" in labels
    assert "Spectral reference" not in labels
    assert labels["Matrix"].alignment() & Qt.AlignLeft
    assert labels["FOV"].alignment() & Qt.AlignLeft
    assert dialog.phantom_geometry_grid.alignment() & Qt.AlignLeft
    preview_frequency, preview_spectrum = dialog.spectral_preview_curve.getData()
    assert preview_frequency[[0, -1]] == pytest.approx([-2.5, 2.5])
    assert preview_spectrum.max() > 0.0
    assert dialog.spectral_reference_line.value() == pytest.approx(0.0)

    dialog._add_shape("box")
    assert dialog.design.shapes[-1].peaks[0].t2_star_s == pytest.approx(0.020)
    dialog._add_peak()
    assert dialog.design.shapes[-1].peaks[-1].t2_star_s == pytest.approx(0.020)
    dialog.close()
    app.processEvents()


def test_designer_adds_nucleus_specific_metabolite_preset(tmp_path):
    app = QApplication.instance() or QApplication([])
    settings = QSettings(str(tmp_path / "settings.ini"), QSettings.IniFormat)
    settings.setValue("defaults/phantom_nucleus", "C13")
    dialog = SpectralPhantomDesignerDialog(settings=settings)

    pyruvate_index = next(
        index
        for index in range(dialog.metabolite_preset_combo.count())
        if dialog.metabolite_preset_combo.itemData(index).key == "pyruvate"
    )
    dialog.metabolite_preset_combo.setCurrentIndex(pyruvate_index)
    preset = dialog.metabolite_preset_combo.currentData()
    dialog.spectral_reference_ppm.setValue(183.35)
    dialog._add_metabolite_preset()

    peak = dialog.design.shapes[0].peaks[-1]
    assert peak.name == "Pyruvate"
    assert peak.frequency_ppm + dialog.spectral_reference_ppm.value() == pytest.approx(
        171.076
    )
    assert peak.t1_s == pytest.approx(preset.t1_s)
    assert peak.t2_star_s == pytest.approx(preset.t2_star_s)
    assert dialog.peak_table.currentRow() == 1
    assert float(dialog.peak_table.item(1, 3).text()) == pytest.approx(171.076)

    dialog.nucleus.setCurrentIndex(dialog.nucleus.findData("P31"))
    assert dialog.metabolite_preset_combo.currentData().nucleus == "P31"
    assert "Phosphocreatine" in dialog.metabolite_preset_combo.currentText()

    dialog.nucleus.setCurrentIndex(dialog.nucleus.findData("F19"))
    assert not dialog.add_metabolite_preset_button.isEnabled()
    assert "No curated F19 presets" == dialog.metabolite_preset_combo.currentText()

    dialog.close()
    app.processEvents()


def test_designer_peak_and_reference_follow_sequence_reference():
    """The sequence reference can differ from the design's offset reference."""
    app = QApplication.instance() or QApplication([])
    design = default_phantom_design(
        "C13", field_strength_t=7.0, sequence_reference_ppm=171.0
    )
    dialog = SpectralPhantomDesignerDialog(design=design, sequence_reference_ppm=163.5)
    dialog.spectral_bandwidth_ppm.setValue(18.0)
    dialog.spectral_window_center_ppm.setValue(163.5)
    dialog.peak_table.item(0, 3).setText("163.5")

    def preview_peak_ppm():
        frequency, spectrum = dialog.spectral_preview_curve.getData()
        return frequency[np.argmax(spectrum)]

    assert preview_peak_ppm() == pytest.approx(163.5, abs=0.05)
    assert dialog.spectral_reference_line.value() == pytest.approx(163.5)

    # Even if a table edit was not stored yet, building the preview syncs the
    # table and must redraw the designer spectrum from it.
    dialog.design.shapes[0].peaks[0].frequency_ppm = 0.0
    dialog._update_spectral_preview()
    assert preview_peak_ppm() == pytest.approx(171.0, abs=0.05)
    assert dialog._refresh_inspector_preview()
    assert preview_peak_ppm() == pytest.approx(163.5, abs=0.05)

    assert dialog.phantom.metadata["sequence_reference_ppm"] == pytest.approx(163.5)
    assert "reference 163.5 ppm" in dialog.inspector.spectrum_info.text()

    dialog.close()
    app.processEvents()


def test_auto_metabolite_presets_follow_dynamic_mode(tmp_path):
    app = QApplication.instance() or QApplication([])
    settings = QSettings(str(tmp_path / "settings.ini"), QSettings.IniFormat)
    dialog = SpectralPhantomDesignerDialog(settings=settings)
    dialog.nucleus.setCurrentIndex(dialog.nucleus.findData(None))

    assert dialog.metabolite_preset_combo.currentData().nucleus == "H1"
    dialog.dynamic_enabled.setChecked(True)
    assert dialog.metabolite_preset_combo.currentData().nucleus == "C13"

    dialog.close()
    app.processEvents()


def _spectral_design():
    return PhantomDesign(
        name="Two peak phantom",
        shape=(6, 6, 4),
        fov_m=(0.06, 0.06, 0.004),
        shapes=[
            ShapeDefinition(
                name="Object",
                kind="box",
                center=(0.5, 0.5, 0.5),
                size=(0.6, 0.6, 1.0),
                t1_s=1.2,
                b0_ppm=float(hz_to_ppm(10.0, 3.0)),
                peaks=[
                    SpectralPeakDefinition(
                        "Water", 1.0, float(hz_to_ppm(-100.0, 3.0)), 0.020
                    ),
                    SpectralPeakDefinition(
                        "Metabolite", 0.25, float(hz_to_ppm(80.0, 3.0)), 0.010
                    ),
                ],
            )
        ],
    )


def test_shape_design_builds_lorentzian_components():
    phantom = _spectral_design().build()
    assert phantom.shape == (6, 6, 4)
    assert phantom.n_species == 2
    assert phantom.n_active > 0
    assert np.allclose(phantom.positions.mean(axis=0), 0.0)

    species = phantom.species[0]
    centre = phantom.get_frequency_offset(species.name) + float(
        phantom.get_b0_offset_map_hz()[3, 3, 2]
    )
    half_width = 1.0 / (2 * np.pi * species.t2_star)
    frequency = np.asarray([centre, centre + half_width])
    _, spectrum = phantom.spectrum_at((3, 3, 2), frequency_hz=frequency)
    # The distant second peak contributes slightly at both points.
    assert spectrum[0] == pytest.approx(1.0, rel=2e-3)
    assert spectrum[1] == pytest.approx(0.5, rel=1e-2)


def test_peak_specific_t1_overrides_shape_default_and_round_trips():
    design = _spectral_design()
    design.shapes[0].peaks[0].t1_s = 0.7
    design.shapes[0].peaks[1].t1_s = None

    phantom = design.build()
    restored = PhantomDesign.from_dict(design.to_dict())

    assert [species.t1 for species in phantom.species] == pytest.approx([0.7, 1.2])
    assert restored.shapes[0].peaks[0].t1_s == pytest.approx(0.7)
    assert restored.shapes[0].peaks[1].t1_s is None


def test_peak_spin_density_and_initial_polarization_are_independent():
    design = PhantomDesign(
        shape=(1, 1, 1),
        fov_m=(0.01, 0.01, 0.01),
        shapes=[
            ShapeDefinition(
                name="Pools",
                kind="box",
                size=(1.0, 1.0, 1.0),
                initial_mz=3.0,
                peaks=[
                    SpectralPeakDefinition(
                        "Pyruvate",
                        amplitude=2.0,
                        initial_polarization=4.0,
                    ),
                    SpectralPeakDefinition(
                        "Lactate",
                        amplitude=5.0,
                        initial_polarization=0.0,
                    ),
                ],
            )
        ],
    )

    phantom = design.build()
    pyruvate = "Pools: Pyruvate"
    lactate = "Pools: Lactate"

    assert phantom.concentration_maps[pyruvate][0, 0, 0] == pytest.approx(2.0)
    assert phantom.initial_mz_maps[pyruvate][0, 0, 0] == pytest.approx(4.0)
    assert phantom.concentration_maps[lactate][0, 0, 0] == pytest.approx(5.0)
    assert phantom.initial_mz_maps[lactate][0, 0, 0] == pytest.approx(0.0)

    restored = PhantomDesign.from_dict(design.to_dict())
    assert restored.shapes[0].peaks[0].initial_polarization == pytest.approx(4.0)
    assert restored.shapes[0].peaks[1].initial_polarization == pytest.approx(0.0)


def test_cylinder_can_be_rotated_about_all_three_axes_and_round_trips():
    design = PhantomDesign(
        shape=(31, 31, 31),
        fov_m=(0.031, 0.031, 0.031),
        shapes=[
            ShapeDefinition(
                name="Rotated cylinder",
                kind="cylinder",
                size=(0.3, 0.3, 0.8),
                rotation_deg=(15.0, 90.0, -20.0),
            )
        ],
    )

    mask = design.rasterize_mask(design.shapes[0])
    occupied = np.argwhere(mask)
    extents = np.ptp(occupied, axis=0)
    restored = PhantomDesign.from_dict(design.to_dict())

    assert extents[0] > extents[2]
    assert mask[15, 15, 15]
    assert restored.shapes[0].kind == "cylinder"
    assert restored.shapes[0].rotation_deg == pytest.approx((15.0, 90.0, -20.0))


def test_unrotated_cylinder_uses_xy_diameters_and_z_length():
    design = PhantomDesign(
        shape=(21, 21, 21),
        fov_m=(0.021, 0.021, 0.021),
        shapes=[
            ShapeDefinition(name="Cylinder", kind="cylinder", size=(0.5, 0.5, 0.9))
        ],
    )

    mask = design.rasterize_mask(design.shapes[0])

    assert mask[10, 10, 1]
    assert mask[10, 10, 19]
    assert not mask[5, 5, 10]


@pytest.mark.parametrize("kind", ["ellipsoid", "box", "cylinder"])
def test_supersampling_produces_fractional_edges_for_every_shape(kind):
    design = PhantomDesign(
        shape=(9, 9, 9),
        fov_m=(0.09, 0.09, 0.09),
        supersampling_enabled=True,
        supersampling_factor=4,
        shapes=[
            ShapeDefinition(
                name=kind.title(),
                kind=kind,
                center=(0.47, 0.52, 0.49),
                size=(0.53, 0.47, 0.61),
                rotation_deg=(11.0, 17.0, 23.0),
            )
        ],
    )

    coverage = design.rasterize_mask(design.shapes[0])

    assert coverage.dtype == float
    assert np.all((0.0 <= coverage) & (coverage <= 1.0))
    assert np.any((coverage > 0.0) & (coverage < 1.0))


def test_supersampling_is_enabled_by_default_and_round_trips():
    design = _spectral_design()
    assert design.supersampling_enabled is True
    assert design.rasterize_mask(design.shapes[0]).dtype == float

    design.supersampling_enabled = False
    design.supersampling_factor = 3
    restored = PhantomDesign.from_dict(design.to_dict())

    assert restored.supersampling_enabled is False
    assert restored.supersampling_factor == 3

    legacy_defaults = PhantomDesign.from_dict({"shapes": [{"name": "Default"}]})
    assert legacy_defaults.supersampling_enabled is False
    assert ShapeDefinition(name="Default").kind == "cylinder"


def test_isotope_enrichment_round_trips_and_reaches_phantom_metadata():
    design = _spectral_design()
    assert design.isotope_enrichment == 1.0
    design.isotope_enrichment = 0.011
    restored = PhantomDesign.from_dict(design.to_dict())
    assert restored.isotope_enrichment == pytest.approx(0.011)
    assert restored.build().metadata["isotope_enrichment"] == pytest.approx(0.011)
    assert PhantomDesign.from_dict({"shapes": []}).isotope_enrichment == 1.0
    design.isotope_enrichment = 0.0
    with pytest.raises(ValueError, match="enrichment"):
        design.validate()


def test_designer_enrichment_spin_syncs_and_updates_amount_info(tmp_path):
    app = QApplication.instance() or QApplication([])
    settings = QSettings(str(tmp_path / "settings.ini"), QSettings.IniFormat)
    settings.setValue("defaults/phantom_nucleus", "C13")
    dialog = SpectralPhantomDesignerDialog(settings=settings)
    dialog.isotope_enrichment.setValue(50.0)
    dialog._sync_global()
    assert dialog.design.isotope_enrichment == pytest.approx(0.5)
    assert "(50 % of" in dialog.object_amount_info.text()
    dialog.close()
    app.processEvents()


def test_designer_loads_and_syncs_supersampling_settings():
    app = QApplication.instance() or QApplication([])
    design = _spectral_design()
    design.supersampling_enabled = True
    design.supersampling_factor = 3
    dialog = SpectralPhantomDesignerDialog(design=design)

    assert dialog.supersampling_enabled.isChecked()
    assert dialog.supersampling_factor.isEnabled()
    assert dialog.supersampling_factor.value() == 3

    dialog.supersampling_enabled.setChecked(False)
    dialog.supersampling_factor.setValue(5)
    dialog._sync_global()

    assert design.supersampling_enabled is False
    assert design.supersampling_factor == 5
    dialog.close()
    app.processEvents()


def test_build_uses_fractional_coverage_for_maps():
    design = PhantomDesign(
        shape=(7, 7, 7),
        fov_m=(0.07, 0.07, 0.07),
        supersampling_enabled=True,
        supersampling_factor=4,
        shapes=[
            ShapeDefinition(
                name="Object",
                kind="ellipsoid",
                size=(0.55, 0.55, 0.55),
                initial_mz=5.0,
                b0_ppm=2.0,
            )
        ],
    )

    phantom = design.build()
    concentration = phantom.concentration_maps["Object: Compound"]
    fractional = (concentration > 0.0) & (concentration < 1.0)

    assert np.any(fractional)
    assert np.allclose(
        phantom.initial_mz_maps["Object: Compound"][fractional],
        1.0 + 4.0 * concentration[fractional],
    )
    assert np.allclose(phantom.b0_map_ppm[fractional], 2.0 * concentration[fractional])


def test_design_preserves_field_nucleus_and_b0_conversion():
    design = _spectral_design()
    design.field_strength_t = 7.0
    design.nucleus = "C13"
    design.shapes[0].b0_ppm = 1.25

    phantom = design.build()
    restored = PhantomDesign.from_phantom(phantom)

    assert phantom.field_strength == pytest.approx(7.0)
    assert phantom.nucleus == "C13"
    assert phantom.get_b0_offset_map_hz()[3, 3, 2] == pytest.approx(
        ppm_to_hz(1.25, 7.0, "C13")
    )
    assert restored.field_strength_t == pytest.approx(7.0)
    assert restored.nucleus == "C13"


def test_shape_design_builds_hyperpolarized_initial_mz_maps():
    design = PhantomDesign(
        name="Hyperpolarized voxel",
        shape=(2, 2, 2),
        fov_m=(0.02, 0.02, 0.02),
        shapes=[
            ShapeDefinition(
                name="HP",
                kind="box",
                size=(1.0, 1.0, 1.0),
                initial_mz=50.0,
                peaks=[SpectralPeakDefinition("Pyruvate", 2.0, 0.0, 0.020)],
            )
        ],
    )
    phantom = design.build()
    component_name, component = phantom.to_component_phantoms()[0]
    frequency = np.asarray([phantom.get_frequency_offset(component_name)])
    _, spectrum = phantom.spectrum_at((0, 0, 0), frequency_hz=frequency)

    assert phantom.concentration_maps[component_name][0, 0, 0] == pytest.approx(2.0)
    assert phantom.initial_mz_maps[component_name][0, 0, 0] == pytest.approx(50.0)
    assert component.m0_map[0, 0, 0, 2] == pytest.approx(50.0)
    assert component.pd_map[0, 0, 0] == pytest.approx(2.0)
    assert spectrum[0] == pytest.approx(100.0)


def test_spectral_ppm_offsets_are_converted_at_simulation_field_strength():
    phantom = _spectral_design().build()
    at_3t = phantom.to_component_phantoms(field_strength=3.0)[0][1]
    at_7t = phantom.to_component_phantoms(field_strength=7.0)[0][1]

    expected_ppm = phantom.species[0].chemical_shift_ppm
    assert at_3t.chemical_shift_map[3, 3, 2] == pytest.approx(
        ppm_to_hz(expected_ppm, 3.0)
    )
    assert at_7t.chemical_shift_map[3, 3, 2] == pytest.approx(
        ppm_to_hz(expected_ppm, 7.0)
    )
    assert at_7t.b0_map[3, 3, 2] / at_3t.b0_map[3, 3, 2] == pytest.approx(7.0 / 3.0)


def test_spectral_reference_keeps_simulation_offsets_centered_on_zero_ppm():
    design = PhantomDesign(
        name="C13 absolute ppm example",
        shape=(2, 2, 2),
        fov_m=(0.02, 0.02, 0.02),
        spectral_reference_ppm=175.0,
        spectral_bandwidth_ppm=12.0,
        spectral_points=129,
        shapes=[
            ShapeDefinition(
                name="Voxel",
                kind="box",
                peaks=[
                    SpectralPeakDefinition("Peak170", 1.0, 170.0 - 175.0, 0.02),
                    SpectralPeakDefinition("Peak180", 1.0, 180.0 - 175.0, 0.02),
                ],
            )
        ],
    )
    phantom = design.build()
    component_offsets = [
        component.chemical_shift_map[0, 0, 0]
        for _, component in phantom.to_component_phantoms(
            field_strength=3.0, nucleus="C13"
        )
    ]
    frequency, _ = phantom.spectrum_at((0, 0, 0))

    assert phantom.spectral_reference_ppm == 175.0
    assert component_offsets == pytest.approx(
        [ppm_to_hz(-5.0, 3.0, "C13"), ppm_to_hz(5.0, 3.0, "C13")]
    )
    assert frequency.size == 129
    assert frequency[0] == pytest.approx(ppm_to_hz(-6.0, 3.0))
    assert frequency[-1] == pytest.approx(ppm_to_hz(6.0, 3.0))


def test_sequence_reference_shifts_simulation_without_moving_absolute_peaks():
    design = PhantomDesign(
        name="Independent sequence reference",
        shape=(1, 1, 1),
        fov_m=(0.01, 0.01, 0.01),
        spectral_reference_ppm=175.0,
        shapes=[
            ShapeDefinition(
                name="Voxel",
                kind="box",
                size=(1.0, 1.0, 1.0),
                peaks=[SpectralPeakDefinition("Lactate", 1.0, 8.35, 0.02)],
            )
        ],
    )
    phantom = design.build()

    _, on_resonance = phantom.to_component_phantoms(
        field_strength=7.0,
        nucleus="C13",
        sequence_reference_ppm=183.35,
    )[0]

    assert on_resonance.chemical_shift_map[0, 0, 0] == pytest.approx(0.0, abs=1e-9)
    assert phantom.spectral_reference_ppm + phantom.species[0].chemical_shift_ppm == (
        pytest.approx(183.35)
    )


def test_spectral_preview_uses_absolute_ppm_by_default_and_optional_hz_conversion():
    design = PhantomDesign(
        name="C13 pyruvate lactate preview",
        shape=(2, 2, 2),
        fov_m=(0.02, 0.02, 0.02),
        spectral_reference_ppm=171.0,
        spectral_bandwidth_ppm=30.0,
        spectral_points=1024,
        shapes=[
            ShapeDefinition(
                name="Mixture",
                kind="box",
                peaks=[
                    SpectralPeakDefinition("Pyruvate", 1.0, 171.0 - 171.0, 0.3),
                    SpectralPeakDefinition("Lactate", 1.0, 183.35 - 171.0, 0.3),
                ],
            )
        ],
    )
    phantom = design.build()
    ppm_axis, ppm_spectrum = phantom.spectrum_at_ppm((0, 0, 0))
    hz_axis, hz_spectrum = phantom.spectrum_at(
        (0, 0, 0),
        field_strength=7.0,
        nucleus="C13",
    )

    assert ppm_axis[0] == pytest.approx(156.0)
    assert ppm_axis[-1] == pytest.approx(186.0)
    assert ppm_axis[np.argmax(ppm_spectrum[: ppm_spectrum.size // 2])] == pytest.approx(
        171.0,
        abs=0.02,
    )
    assert ppm_axis[
        ppm_spectrum.size // 2 + np.argmax(ppm_spectrum[ppm_spectrum.size // 2 :])
    ] == pytest.approx(183.35, abs=0.02)
    assert hz_axis[hz_axis.size // 2] == pytest.approx(0.0, abs=2.0)
    assert ppm_to_hz(183.35 - 171.0, 7.0, "C13") == pytest.approx(925.0, rel=5e-3)
    assert hz_spectrum.max() > 0


def test_spectral_window_center_is_independent_of_sequence_reference():
    design = PhantomDesign(
        name="Asymmetric C13 window",
        shape=(1, 1, 1),
        fov_m=(0.01, 0.01, 0.01),
        field_strength_t=7.0,
        nucleus="C13",
        spectral_reference_ppm=175.0,
        spectral_window_center_ppm=177.5,
        spectral_bandwidth_ppm=15.0,
        spectral_points=257,
        shapes=[
            ShapeDefinition(
                name="Voxel",
                kind="box",
                size=(1.0, 1.0, 1.0),
                peaks=[SpectralPeakDefinition("Peak", 1.0, 5.0, 0.02)],
            )
        ],
    )

    phantom = design.build()
    ppm_axis, _ = phantom.spectrum_at_ppm((0, 0, 0))
    relative_ppm_axis, _ = phantom.spectrum_at_ppm((0, 0, 0), absolute=False)
    hz_axis, _ = phantom.spectrum_at((0, 0, 0))

    assert ppm_axis[[0, -1]] == pytest.approx([170.0, 185.0])
    assert relative_ppm_axis[[0, -1]] == pytest.approx([-5.0, 10.0])
    assert hz_axis[[0, -1]] == pytest.approx(
        [ppm_to_hz(-5.0, 7.0, "C13"), ppm_to_hz(10.0, 7.0, "C13")]
    )


@pytest.mark.parametrize(
    "mode,constant_axis",
    [("linear_x", 0), ("linear_y", 1), ("linear_z", 2), ("radial_xy", 2)],
)
def test_designer_builds_spatial_b0_inhomogeneity(mode, constant_axis):
    design = _spectral_design()
    design.b0_inhomogeneity_mode = mode
    design.b0_inhomogeneity_ppm = 2.0
    added = design.rasterize_b0_inhomogeneity()
    phantom = design.build()

    assert added.shape == design.shape
    assert np.ptp(added) > 0
    if mode.startswith("linear"):
        for axis in range(3):
            if axis != constant_axis:
                assert np.allclose(np.diff(added, axis=axis), 0.0)
    assert phantom.b0_map_ppm is not None
    assert PhantomDesign.from_phantom(phantom).b0_inhomogeneity_mode == mode


@pytest.mark.parametrize(
    "mode,edge_index",
    [("radial_xy", (0, 0, 2)), ("radial_xyz", (0, 0, 0))],
)
def test_radial_b0_inhomogeneity_is_centred_on_the_reference(mode, edge_index):
    design = _spectral_design()
    design.shape = (5, 5, 5)
    design.b0_inhomogeneity_mode = mode
    design.b0_inhomogeneity_ppm = 1.0

    added = design.rasterize_b0_inhomogeneity()

    assert added[2, 2, 2] == pytest.approx(-0.5)
    assert added[edge_index] == pytest.approx(0.5)
    assert (float(np.min(added)), float(np.max(added))) == pytest.approx((-0.5, 0.5))


def test_b0_inhomogeneity_centre_translates_the_pattern():
    design = _spectral_design()
    design.shape = (5, 5, 5)
    design.b0_inhomogeneity_ppm = 1.0
    design.b0_inhomogeneity_mode = "linear_x"
    centred = design.rasterize_b0_inhomogeneity()
    design.b0_inhomogeneity_center = (0.7, 0.5, 0.5)
    shifted = design.rasterize_b0_inhomogeneity()

    # Moving the centre by one voxel (20 % of the FOV) moves the zero crossing
    # by one voxel without changing the gradient.
    assert centred[2, 0, 0] == pytest.approx(0.0)
    assert shifted[3, 0, 0] == pytest.approx(0.0)
    assert np.diff(shifted[:, 0, 0]) == pytest.approx(np.diff(centred[:, 0, 0]))

    design.b0_inhomogeneity_mode = "radial_xyz"
    design.b0_inhomogeneity_center = (0.3, 0.7, 0.5)
    radial = design.rasterize_b0_inhomogeneity()
    assert np.unravel_index(np.argmin(radial), radial.shape) == (1, 3, 2)
    assert float(np.min(radial)) == pytest.approx(-0.5)

    restored = PhantomDesign.from_dict(design.to_dict())
    assert restored.b0_inhomogeneity_center == pytest.approx((0.3, 0.7, 0.5))
    assert PhantomDesign.from_dict(
        {
            key: value
            for key, value in design.to_dict().items()
            if key != "b0_inhomogeneity_center"
        }
    ).b0_inhomogeneity_center == (0.5, 0.5, 0.5)


def _b0_offset_row(widget, name):
    for row in range(widget.offset_table.rowCount()):
        if widget.offset_table.item(row, 0).text() == name:
            return row
    raise AssertionError(f"no B0 offset row for {name!r}")


def test_designer_has_no_b0_tab_and_keeps_b0_design_fields():
    app = QApplication.instance() or QApplication([])
    design = _spectral_design()
    design.b0_inhomogeneity_mode = "radial_xy"
    design.b0_inhomogeneity_ppm = 2.0
    design.b0_inhomogeneity_center = (0.25, 0.5, 0.5)
    dialog = SpectralPhantomDesignerDialog(design=design)

    labels = [dialog.tabs.tabText(index) for index in range(dialog.tabs.count())]
    assert "B0" not in labels
    dialog._sync_global()
    assert design.b0_inhomogeneity_mode == "radial_xy"
    assert design.b0_inhomogeneity_center == pytest.approx((0.25, 0.5, 0.5))
    phantom = dialog._build_phantom()
    field = PhantomB0Field(phantom)
    expected = field.generated_map(field.stored_settings())
    assert np.ptp(expected) > 0.5
    assert phantom.b0_map_ppm.reshape(expected.shape) == pytest.approx(expected)
    dialog.close()
    app.processEvents()


def test_b0_workspace_edits_designer_phantom_pattern_and_shape_offsets():
    app = QApplication.instance() or QApplication([])
    design = _spectral_design()
    design.shapes[0].b0_ppm = 0.0
    phantom = design.build()
    widget = B0WorkspaceWidget()
    widget.auto_apply.setChecked(False)
    widget.set_phantom(phantom)

    assert widget.offset_table.rowCount() == 1
    assert widget.offset_table.item(0, 0).text() == "Object"
    widget.mode_combo.setCurrentIndex(widget.mode_combo.findData("radial_xy"))
    # Choosing a pattern starts from 1 ppm instead of a no-op 0 ppm.
    assert widget.strength_spin.value() == pytest.approx(1.0)
    assert "-0.5 ppm at the centre" in widget.pattern_info.text()
    widget.strength_spin.setValue(2.0)
    widget.center_spins[0].setValue(75.0)
    widget.offset_table.item(0, 2).setText("0.75")
    assert widget.apply_field()

    stored = PhantomDesign.from_phantom(phantom)
    assert stored.b0_inhomogeneity_mode == "radial_xy"
    assert stored.b0_inhomogeneity_ppm == pytest.approx(2.0)
    assert stored.b0_inhomogeneity_center == pytest.approx((0.75, 0.5, 0.5))
    assert stored.shapes[0].b0_ppm == pytest.approx(0.75)
    weight = np.asarray(stored.rasterize_mask(stored.shapes[0]), dtype=float)
    expected = stored.rasterize_b0_inhomogeneity().reshape(weight.shape)
    # Edge voxels carry the offset weighted by their shape fraction.
    expected = expected + 0.75 * weight
    assert phantom.b0_map_ppm.reshape(expected.shape) == pytest.approx(expected)

    # Removing the field again restores the phantom's own (zero) map.
    widget.mode_combo.setCurrentIndex(widget.mode_combo.findData("none"))
    widget._reset_offsets()
    assert widget.apply_field()
    assert np.allclose(phantom.b0_map_ppm, 0.0)
    widget.close()
    app.processEvents()


class _FakeDragEvent:
    def __init__(self, scene_pos):
        self._scene_pos = scene_pos
        self.accepted = False

    def button(self):
        return Qt.LeftButton

    def scenePos(self):
        return self._scene_pos

    def accept(self):
        self.accepted = True

    def ignore(self):
        self.accepted = False


def test_b0_workspace_drag_moves_the_pattern_centre_not_the_view():
    app = QApplication.instance() or QApplication([])
    phantom = _spectral_design().build()
    widget = B0WorkspaceWidget()
    widget.auto_apply.setChecked(False)
    widget.resize(1400, 800)
    widget.show()
    widget.set_phantom(phantom)
    app.processEvents()
    box = widget.volume.xy_view.getView()
    target = widget.center_targets["xy"]
    # Without a pattern a drag falls through and no crosshair is shown.
    assert not target.isVisible()
    event = _FakeDragEvent(box.mapViewToScene(QPointF(0.0, 0.0)))
    box.mouseDragEvent(event)
    assert not event.accepted

    widget.mode_combo.setCurrentIndex(widget.mode_combo.findData("radial_xy"))
    widget._update_preview()
    assert all(item.isVisible() for item in widget.center_targets.values())
    view_range = box.viewRange()
    fov_mm = np.asarray(phantom.fov) * 1000.0
    point = QPointF(0.25 * fov_mm[0], -0.1 * fov_mm[1])
    event = _FakeDragEvent(box.mapViewToScene(point))
    box.mouseDragEvent(event)
    assert event.accepted
    assert box.viewRange() == view_range
    assert widget.center_spins[0].value() == pytest.approx(75.0, abs=0.5)
    assert widget.center_spins[1].value() == pytest.approx(40.0, abs=0.5)
    assert widget.center_spins[2].value() == pytest.approx(50.0)
    widget._update_preview()
    assert target.pos().x() == pytest.approx(0.25 * fov_mm[0], abs=0.01 * fov_mm[0])

    # Dragging the crosshair in the coronal slice moves x and z.
    widget.center_targets["xz"].setPos(-0.2 * fov_mm[0], 0.3 * fov_mm[2])
    assert widget.center_spins[0].value() == pytest.approx(30.0)
    assert widget.center_spins[2].value() == pytest.approx(80.0)
    assert widget.apply_field()
    stored = PhantomDesign.from_phantom(phantom)
    assert stored.b0_inhomogeneity_center == pytest.approx((0.3, 0.4, 0.8), abs=0.005)
    widget.close()
    app.processEvents()


def test_b0_workspace_applies_tissue_offsets_to_the_mouse_phantom():
    app = QApplication.instance() or QApplication([])
    phantom = MousePerfusionConfig(shape=(12, 8, 24)).build()
    base = np.array(phantom.b0_map_ppm, dtype=float, copy=True)
    widget = B0WorkspaceWidget()
    widget.auto_apply.setChecked(False)
    widget.set_phantom(phantom)

    names = [
        widget.offset_table.item(row, 0).text()
        for row in range(widget.offset_table.rowCount())
    ]
    assert "Liver" in names and "Background" not in names
    widget.offset_table.item(_b0_offset_row(widget, "Liver"), 2).setText("1.5")
    # The GUI no longer offers a B0 drift.
    assert not hasattr(widget, "drift_enabled")
    assert widget.apply_field()

    liver_label = next(
        label for label, name in phantom.tissue_label_names.items() if name == "Liver"
    )
    liver = np.asarray(phantom.anatomy_labels) == liver_label
    difference = np.asarray(phantom.b0_map_ppm).reshape(liver.shape) - base.reshape(
        liver.shape
    )
    assert difference[liver] == pytest.approx(1.5)
    assert np.allclose(difference[~liver], 0.0)

    # A fresh workspace loads the stored field instead of re-adding it.
    reloaded = B0WorkspaceWidget()
    reloaded.auto_apply.setChecked(False)
    reloaded.set_phantom(phantom)
    row = _b0_offset_row(reloaded, "Liver")
    assert float(reloaded.offset_table.item(row, 2).text()) == pytest.approx(1.5)
    widget.offset_table.item(_b0_offset_row(widget, "Liver"), 2).setText("0")
    assert widget.apply_field()
    assert np.asarray(phantom.b0_map_ppm) == pytest.approx(base)
    widget.close()
    reloaded.close()
    app.processEvents()


def test_saved_b0_drift_is_dropped_on_load():
    drift = {"times_s": [0.0, 5.0], "values": [0.0, 12.0]}
    settings = B0FieldSettings.from_dict(
        {"mode": "none", "region_offsets_ppm": {"Liver": 0.5}, "drift_curve_hz": drift}
    )
    assert settings.region_offsets_ppm == {"Liver": 0.5}
    assert "drift_curve_hz" not in settings.to_dict()

    data = PhantomDesign().to_dict()
    data["dynamic_b0_curve"] = drift
    with pytest.warns(UserWarning, match="dynamic B0 is no longer supported"):
        design = PhantomDesign.from_dict(data)
    assert not hasattr(design, "dynamic_b0_curve")


def test_mouse_phantom_opens_on_anatomy_labels():
    app = QApplication.instance() or QApplication([])
    phantom = MousePerfusionConfig(shape=(12, 8, 24)).build()
    viewer = PhantomViewerWidget()
    viewer.set_phantom(phantom)

    assert viewer.prop_combo.currentText() == "Anatomy labels"
    assert viewer.volume_inspector.map_combo.currentText() == "Anatomy labels"
    assert "Liver" in viewer.prop_info.text()
    viewer.prop_combo.setCurrentText("T1 Map")
    assert "Tissues" not in viewer.prop_info.text()

    viewer.set_phantom(_spectral_design().build())
    assert "Anatomy labels" not in [
        viewer.prop_combo.itemText(index) for index in range(viewer.prop_combo.count())
    ]
    viewer.close()
    app.processEvents()


def test_xy_editor_uses_3d_preview_colours_and_shades_the_selection():
    app = QApplication.instance() or QApplication([])
    design = _spectral_design()
    second = replace(design.shapes[0], name="Second", center=(0.3, 0.3, 0.5))
    design.shapes.append(second)
    dialog = SpectralPhantomDesignerDialog(design=design)
    dialog.shape_preview_3d.set_shapes = MagicMock()
    dialog.shape_list.setCurrentRow(1)
    app.processEvents()

    for index, projection in enumerate(dialog._projection_items):
        expected = shape_preview_color(index, 2)
        color = projection.opts["pen"].color()
        assert color.rgb() == expected.rgb()
        assert dialog._rois[index].pen.color().rgb() == expected.rgb()
    assert dialog._projection_items[0].opts["fillBrush"] is None
    brush = pg.mkBrush(dialog._projection_items[1].opts["fillBrush"])
    assert brush.color().rgb() == shape_preview_color(1, 2).rgb()
    assert 0 < brush.color().alpha() < 128
    assert dialog._projection_items[1].opts["fillLevel"] == "enclosed"
    dialog.close()
    app.processEvents()


def test_spatial_b0_inhomogeneity_changes_the_simulated_adc_signal():
    reference_design = _spectral_design()
    inhomogeneous_design = _spectral_design()
    inhomogeneous_design.b0_inhomogeneity_mode = "linear_x"
    inhomogeneous_design.b0_inhomogeneity_ppm = 2.0
    program = SequenceProgram(
        events=(
            RFEvent(0.0, np.asarray([250.0]), 1e-3),
            ADCEvent(10e-3, 1, 100e-6),
        ),
        duration_s=11e-3,
    )
    simulator = BlochSimulator(use_parallel=False)

    reference = simulator.simulate_spectral_sequence(program, reference_design.build())
    inhomogeneous = simulator.simulate_spectral_sequence(
        program, inhomogeneous_design.build()
    )

    assert not np.allclose(inhomogeneous.signal, reference.signal)


def test_legacy_hz_design_metadata_is_migrated_using_saved_field_strength():
    design = PhantomDesign.from_dict(
        {
            "shape": (2, 2, 2),
            "fov_m": (0.02, 0.02, 0.02),
            "shapes": [
                {
                    "name": "Legacy",
                    "b0_hz": 10.0,
                    "peaks": [
                        {
                            "name": "Peak",
                            "amplitude": 1.0,
                            "frequency_hz": -100.0,
                            "t2_star_s": 0.02,
                        }
                    ],
                }
            ],
        },
        legacy_field_strength_t=3.0,
        legacy_nucleus="H1",
    )
    phantom = design.build()

    assert ppm_to_hz(design.shapes[0].b0_ppm, 3.0) == pytest.approx(10.0)
    assert ppm_to_hz(design.shapes[0].peaks[0].frequency_ppm, 3.0) == pytest.approx(
        -100.0
    )
    assert phantom.b0_map is None
    assert phantom.b0_map_ppm is not None


def test_legacy_dynamic_pool_weights_migrate_to_peak_polarization():
    design = PhantomDesign.from_dict(
        {
            "dynamic_enabled": True,
            "shape": (1, 1, 1),
            "fov_m": (0.01, 0.01, 0.01),
            "shapes": [
                {
                    "name": "Legacy HP",
                    "initial_mz": 10.0,
                    "peaks": [
                        {"name": "Pyruvate", "amplitude": 0.75},
                        {"name": "Lactate", "amplitude": 0.0},
                    ],
                }
            ],
        }
    )

    assert [peak.amplitude for peak in design.shapes[0].peaks] == pytest.approx(
        [1.0, 1.0]
    )
    assert [
        peak.initial_polarization for peak in design.shapes[0].peaks
    ] == pytest.approx([7.5, 0.0])

    phantom = design.build()
    assert phantom.initial_concentration_maps["Pyruvate"][0, 0, 0] == pytest.approx(7.5)
    assert phantom.initial_concentration_maps["Lactate"][0, 0, 0] == pytest.approx(0.0)


@pytest.mark.parametrize("suffix", [".npz", ".h5", ".nc"])
def test_spectral_phantom_round_trip_preserves_design(tmp_path, suffix):
    design = _spectral_design()
    design.spectral_window_center_ppm = 3.5
    design.shapes[0].initial_mz = 25.0
    phantom = design.build()
    path = tmp_path / f"spectral{suffix}"
    phantom.save(path)
    loaded = SpectralPhantom.load(path)

    assert loaded.shape == phantom.shape
    assert loaded.fov == phantom.fov
    assert loaded.spectral_window_center_ppm == pytest.approx(3.5)
    assert [item.name for item in loaded.species] == [
        item.name for item in phantom.species
    ]
    assert PhantomDesign.from_phantom(loaded).to_dict() == design.to_dict()
    for name in phantom.concentration_maps:
        assert np.array_equal(
            loaded.concentration_maps[name], phantom.concentration_maps[name]
        )
        assert np.array_equal(
            loaded.initial_mz_maps[name], phantom.initial_mz_maps[name]
        )
    assert loaded.coordinate_system == "object_xyz"
    assert np.array_equal(loaded.affine_ijk_to_xyz_m, phantom.affine_ijk_to_xyz_m)


def test_loaded_phantom_uses_filename_as_display_name(tmp_path):
    path = tmp_path / "renal_reference.npz"
    _spectral_design().build().save(path)

    loaded = load_any_phantom(path)

    assert loaded.name == "renal_reference"


def test_spectral_phantom_xarray_dataset_labels_species_and_coordinates():
    phantom = _spectral_design().build()
    dataset = phantom.to_xarray()

    assert dataset["concentration"].dims == ("species", "x", "y", "z")
    assert dataset["initial_mz"].dims == ("species", "x", "y", "z")
    assert list(dataset.coords["species"].values) == [
        "Object: Water",
        "Object: Metabolite",
    ]
    assert dataset.attrs["coordinate_system"] == "object_xyz"
    assert dataset.attrs["affine_ijk_to_xyz_m"].shape == (16,)
    assert np.asarray(dataset.coords["x"]) == pytest.approx(
        [-0.025, -0.015, -0.005, 0.005, 0.015, 0.025]
    )


def test_spectral_sequence_signal_is_sum_of_independent_components():
    phantom = _spectral_design().build()
    program = SequenceProgram(
        events=(
            RFEvent(0.0, np.asarray([250.0]), 1e-3),
            ADCEvent(1.05e-3, 5, 100e-6),
        ),
        duration_s=1.5e-3,
    )
    simulator = BlochSimulator(use_parallel=False)
    result = simulator.simulate_spectral_sequence(program, phantom)
    component_results = [
        simulator.simulate_sequence(program, component)
        for _, component in phantom.to_component_phantoms()
    ]

    assert np.allclose(result.signal, sum(item.signal for item in component_results))
    assert result.pool_names == tuple(
        name for name, _ in phantom.to_component_phantoms()
    )
    assert result.species_signal.shape == (2, result.adc_times_s.size)
    assert result.final_pool_magnetization.shape == (2,) + phantom.shape + (3,)
    assert np.allclose(
        result.species_signal,
        np.stack([item.signal for item in component_results], axis=0),
    )
    dataset = result.to_xarray()
    assert dataset["species_signal"].dims == ("pool", "adc")
    assert tuple(str(value) for value in dataset.coords["pool"].values) == (
        result.pool_names
    )
    assert result.final_magnetization.shape == phantom.shape + (3,)
    assert result.metadata["spectral_component_count"] == 2
    assert result.metadata["n_active_voxels"] == phantom.n_active
    assert result.metadata["n_simulated_spins"] == sum(
        item.metadata["n_simulated_spins"] for item in component_results
    )
    assert result.metadata["spectral_component_active_voxels"] == {
        name: component.n_active for name, component in phantom.to_component_phantoms()
    }


def test_designer_and_sequence_workspace_accept_spectral_phantom():
    app = QApplication.instance() or QApplication([])
    design = _spectral_design()
    design.field_strength_t = 7.0
    design.nucleus = "C13"
    dialog = SpectralPhantomDesignerDialog(design=design)
    dialog._preview()
    assert dialog.phantom.n_species == 2
    assert dialog.inspector.volume.data.shape == dialog.phantom.shape
    dialog.inspector.volume._select_plane_coordinates("xy", 15.0, -5.0)
    assert dialog.inspector.volume.indices == (4, 2, 2)
    assert "Voxel (4, 2, 2)" in dialog.inspector.spectrum_info.text()
    marker_x, marker_y = dialog.inspector.volume.slice_markers["xy"].getData()
    assert marker_x[0] == pytest.approx(15.0)
    assert marker_y[0] == pytest.approx(-5.0)

    host = QWidget()
    host.phantom_widget = SimpleNamespace(current_phantom=dialog.phantom)
    widget = SequenceSimulationWidget(host)
    widget._build_phantom()
    assert widget.phantom is dialog.phantom
    assert widget.field_strength_t.value() == pytest.approx(7.0)
    assert widget.nucleus.currentText() == "C13"
    assert "B0 7 T C13" in widget.phantom_summary.text()
    dialog.close()
    host.close()
    app.processEvents()


def test_designer_builds_inspector_automatically_when_tab_is_opened():
    app = QApplication.instance() or QApplication([])
    dialog = SpectralPhantomDesignerDialog(design=_spectral_design())

    assert dialog.phantom is None
    dialog.tabs.setCurrentWidget(dialog.inspector)

    assert dialog.phantom is not None
    assert dialog.inspector.volume.data.shape == dialog.design.shape
    first_phantom = dialog.phantom

    dialog.tabs.setCurrentIndex(0)
    dialog.x_center.setValue(75.0)
    dialog.tabs.setCurrentWidget(dialog.inspector)

    assert dialog.phantom is not first_phantom
    assert dialog.design.shapes[0].center[0] == pytest.approx(0.75)
    dialog.close()
    app.processEvents()


def test_designer_load_preserves_tab_and_reuses_loaded_preview(tmp_path):
    app = QApplication.instance() or QApplication([])
    path = tmp_path / "loaded_design.npz"
    loaded_phantom = _spectral_design().build()
    loaded_phantom.save(path)
    dialog = SpectralPhantomDesignerDialog(design=_spectral_design())
    dialog.tabs.setCurrentIndex(1)

    with (
        patch.object(QFileDialog, "getOpenFileName", return_value=(str(path), "")),
        patch.object(
            PhantomDesign,
            "build",
            side_effect=AssertionError("loaded phantom must not be rasterized again"),
        ),
    ):
        dialog._load()

    assert dialog.tabs.currentIndex() == 1
    assert dialog.phantom.name == "loaded_design"
    assert dialog.inspector.phantom is dialog.phantom
    assert dialog._inspector_preview_dirty is False

    dialog.tabs.setCurrentWidget(dialog.inspector)
    assert dialog.inspector.phantom is dialog.phantom
    dialog.close()
    app.processEvents()


def test_shared_b0_stays_synchronized_between_phantom_and_spin_probe():
    app = QApplication.instance() or QApplication([])
    phantom = _spectral_design().build()
    creator = PhantomCreatorWidget()
    creator.current_phantom = phantom
    host_widget = QWidget()
    host_widget.phantom_widget = SimpleNamespace(
        current_phantom=phantom,
        phantom_creator=creator,
    )
    sequence = SequenceSimulationWidget(host_widget)
    host = SimpleNamespace(
        sequence_simulation_widget=sequence,
        phantom_widget=host_widget.phantom_widget,
    )

    BlochSimulatorGUI._synchronize_workspace_field_strength(host, 7.0)
    sequence.object_source.setCurrentIndex(2)
    sequence.object_source.setCurrentIndex(0)

    assert sequence.field_strength_t.value() == pytest.approx(7.0)
    assert creator.get_field_strength() == pytest.approx(7.0)
    assert phantom.field_strength == pytest.approx(7.0)

    sequence.close()
    creator.close()
    host_widget.close()
    app.processEvents()


def test_shared_b0_and_nucleus_update_all_workspace_controls(tmp_path):
    app = QApplication.instance() or QApplication([])
    window = BlochSimulatorGUI()
    window.app_settings = QSettings(str(tmp_path / "settings.ini"), QSettings.IniFormat)
    window._workspace_field_strength_t = 3.0
    window._workspace_nucleus = "H1"
    window._ensure_phantom_workspace(window.phantom_tab_index)
    window._ensure_sequence_simulation_workspace(window.sequence_simulation_tab_index)

    phantom = _spectral_design().build()
    window.phantom_widget.current_phantom = phantom
    window.phantom_widget.phantom_creator.current_phantom = phantom
    window.phantom_widget.viewer.set_phantom(phantom)
    window._on_shared_phantom_changed(phantom)

    window.phantom_widget.phantom_creator.set_field_strength(9.4)
    app.processEvents()

    assert window._workspace_field_strength_t == pytest.approx(9.4)
    assert window.tissue_widget.get_field_strength() == pytest.approx(9.4)
    assert window.tissue_widget.fontInfo().bold()
    assert window.sequence_simulation_widget.field_strength_t.value() == pytest.approx(
        9.4
    )
    assert phantom.field_strength == pytest.approx(9.4)
    assert PhantomDesign.from_phantom(phantom).field_strength_t == pytest.approx(9.4)
    assert float(
        window.app_settings.value("defaults/field_strength_t")
    ) == pytest.approx(9.4)

    window.phantom_widget.phantom_creator.set_nucleus("C13")
    app.processEvents()
    assert window._workspace_nucleus == "C13"
    assert window.tissue_widget.get_nucleus() == "C13"
    assert window.sequence_simulation_widget.nucleus.currentText() == "C13"
    assert phantom.nucleus == "C13"
    assert PhantomDesign.from_phantom(phantom).nucleus == "C13"
    assert window.app_settings.value("defaults/phantom_nucleus") == "C13"

    window.sequence_simulation_widget.field_strength_t.setValue(7.0)
    app.processEvents()
    assert window.tissue_widget.get_field_strength() == pytest.approx(7.0)
    assert window.phantom_widget.phantom_creator.get_field_strength() == pytest.approx(
        7.0
    )
    assert phantom.field_strength == pytest.approx(7.0)
    assert PhantomDesign.from_phantom(phantom).field_strength_t == pytest.approx(7.0)

    window.sequence_simulation_widget.sequence_reference_ppm.setValue(183.35)
    app.processEvents()
    assert phantom.metadata["sequence_reference_ppm"] == pytest.approx(183.35)
    assert (
        "reference 183.35 ppm"
        in window.phantom_widget.viewer.volume_inspector.spectrum_info.text()
    )
    window.close()
    app.processEvents()


def test_pulseq_defaults_do_not_override_shared_workspace_reference():
    app = QApplication.instance() or QApplication([])
    host = QWidget()
    host._workspace_field_strength_t = 7.0
    host._workspace_nucleus = "C13"
    widget = SequenceSimulationWidget(host)
    widget.field_strength_t.setValue(7.0)
    widget.program = SequenceProgram(
        (),
        duration_s=0.0,
        metadata={"definitions": {"FieldStrengthT": 3.0, "Nucleus": "H1"}},
    )

    widget._apply_pulseq_frequency_reference()

    assert widget.field_strength_t.value() == pytest.approx(7.0)
    assert widget.nucleus.currentText() == "C13"
    widget.close()
    host.close()
    app.processEvents()


def test_designer_supports_exact_numeric_xy_shape_placement():
    app = QApplication.instance() or QApplication([])
    dialog = SpectralPhantomDesignerDialog(design=_spectral_design())
    assert [spin.suffix() for spin in dialog.fov_spins] == [" mm"] * 3
    assert [spin.value() for spin in dialog.fov_spins] == pytest.approx(
        [60.0, 60.0, 4.0]
    )
    dialog.x_center.setValue(25.0)
    dialog.y_center.setValue(75.0)
    dialog.x_size.setValue(40.0)
    dialog.y_size.setValue(20.0)

    shape = dialog.design.shapes[0]
    assert shape.center[:2] == pytest.approx((0.25, 0.75))
    assert shape.size[:2] == pytest.approx((0.4, 0.2))
    assert "centre=(-15, 15) mm" in dialog.xy_info.text()
    dialog.close()
    app.processEvents()


def test_designer_uses_compact_geometry_controls_and_fitted_peak_columns():
    app = QApplication.instance() or QApplication([])
    dialog = SpectralPhantomDesignerDialog(design=_spectral_design())
    shape_panel = dialog.shape_splitter.widget(0)
    shape_button_grid = shape_panel.layout().itemAt(2).layout()

    assert shape_panel.minimumWidth() == 360
    assert shape_panel.maximumWidth() == 440
    assert shape_button_grid.rowCount() == 4
    assert shape_button_grid.columnCount() == 2
    assert {
        shape_button_grid.itemAt(index).widget().text()
        for index in range(shape_button_grid.count())
    } == {"Add ellipsoid", "Add box", "Add cylinder", "Remove"}
    assert (
        dialog.peak_table.horizontalHeader().sectionResizeMode(0) == QHeaderView.Fixed
    )
    assert all(
        dialog.peak_table.horizontalHeader().sectionResizeMode(column)
        == QHeaderView.Stretch
        for column in range(1, 4)
    )
    assert all(
        dialog.peak_table.horizontalHeader().sectionResizeMode(column)
        == QHeaderView.Fixed
        for column in (4, 5)
    )
    assert dialog.peak_table.horizontalScrollBarPolicy() == Qt.ScrollBarAlwaysOff
    geometry_group = shape_panel.layout().itemAt(3).widget()
    assert geometry_group.title() == "Selected shape geometry"
    assert geometry_group.minimumHeight() >= 275
    assert dialog.x_center.minimumWidth() >= 88
    assert "QGroupBox { font-weight: bold; }" in dialog.styleSheet()
    assert dialog.shape_preview_3d.parent() is dialog.shape_splitter.widget(2)
    dialog.close()
    app.processEvents()


def test_designer_selects_shape_by_roi_and_highlights_current_shape():
    app = QApplication.instance() or QApplication([])
    design = _spectral_design()
    design.shapes.append(
        ShapeDefinition(
            name="Second",
            kind="box",
            center=(0.25, 0.25, 0.5),
            size=(0.2, 0.2, 1.0),
            initial_mz=10.0,
        )
    )
    dialog = SpectralPhantomDesignerDialog(design=design)

    dialog._select_roi(dialog._rois[1])

    assert dialog.shape_list.currentRow() == 1
    # The shape-level polarization is shown as each peak's effective value.
    assert float(dialog.peak_table.item(0, 2).text()) == pytest.approx(10.0)
    assert dialog._rois[1].pen.width() > dialog._rois[0].pen.width()
    dialog.close()
    app.processEvents()


def test_designer_creates_shape_from_mouse_drawn_bounds():
    app = QApplication.instance() or QApplication([])
    dialog = SpectralPhantomDesignerDialog(design=_spectral_design())
    dialog.show()
    app.processEvents()
    original_count = len(dialog.design.shapes)

    dialog._start_shape_drawing("box")
    assert dialog.canvas.drawing_kind == "box"
    view_box = dialog.canvas.plotItem.vb
    start = dialog.canvas.mapFromScene(view_box.mapViewToScene(QPointF(0.1, 0.2)))
    end = dialog.canvas.mapFromScene(view_box.mapViewToScene(QPointF(0.4, 0.6)))
    QTest.mousePress(dialog.canvas.viewport(), Qt.LeftButton, pos=start)
    QTest.mouseMove(dialog.canvas.viewport(), end, 20)
    QTest.mouseRelease(dialog.canvas.viewport(), Qt.LeftButton, pos=end)
    app.processEvents()

    shape = dialog.design.shapes[-1]
    assert len(dialog.design.shapes) == original_count + 1
    assert shape.kind == "box"
    assert shape.center == pytest.approx((0.25, 0.4, 0.5), abs=0.01)
    assert shape.size == pytest.approx((0.3, 0.4, 0.5), abs=0.01)
    assert dialog._rois[-1].pos().x() == pytest.approx(0.1, abs=0.01)
    assert dialog._rois[-1].pos().y() == pytest.approx(0.2, abs=0.01)
    dialog.close()
    app.processEvents()


def test_designer_adds_and_rotates_cylinder_in_xyz():
    app = QApplication.instance() or QApplication([])
    dialog = SpectralPhantomDesignerDialog(design=_spectral_design())

    dialog._add_shape("cylinder")
    dialog.rotation_spins[0].setValue(25.0)
    dialog.rotation_spins[1].setValue(-40.0)
    dialog.rotation_spins[2].setValue(70.0)

    shape = dialog.design.shapes[-1]
    assert shape.kind == "cylinder"
    assert shape.rotation_deg == pytest.approx((25.0, -40.0, 70.0))
    assert isinstance(dialog._rois[-1], pg.EllipseROI)
    dialog.close()
    app.processEvents()


@pytest.mark.parametrize("kind", ["box", "cylinder", "ellipsoid"])
@pytest.mark.parametrize("axis", range(3))
def test_designer_xy_projection_displays_each_xyz_rotation(kind, axis):
    item = ShapeDefinition(
        name="Rotated",
        kind=kind,
        size=(0.25, 0.45, 0.75),
    )

    def bounds(rotation):
        item.rotation_deg = rotation
        x, y = _shape_xy_projection(item, (40.0, 40.0, 40.0))
        return np.asarray((x.min(), x.max(), y.min(), y.max()))

    baseline = bounds((0.0, 0.0, 0.0))
    rotation = [0.0, 0.0, 0.0]
    rotation[axis] = 31.0

    assert not np.allclose(bounds(tuple(rotation)), baseline)


@pytest.mark.parametrize("kind", ["cylinder", "ellipsoid"])
def test_designer_ellipse_roi_cannot_rotate_independently_from_xyz(kind):
    app = QApplication.instance() or QApplication([])
    dialog = SpectralPhantomDesignerDialog(design=_spectral_design())

    dialog._add_shape(kind)
    roi = dialog._rois[-1]

    assert roi.rotatable is False
    assert [handle["type"] for handle in roi.handles] == ["s"]
    assert roi.angle() == pytest.approx(0.0)
    assert dialog.design.shapes[-1].rotation_deg == pytest.approx((0.0, 0.0, 0.0))
    dialog.close()
    app.processEvents()


def test_designer_allows_cylinder_length_beyond_the_fov():
    app = QApplication.instance() or QApplication([])
    dialog = SpectralPhantomDesignerDialog(design=_spectral_design())

    dialog._add_shape("cylinder")
    dialog.z_size.setValue(250.0)

    shape = dialog.design.shapes[-1]
    assert dialog.z_size_label.text() == "Cylinder length"
    assert dialog.z_size.maximum() == pytest.approx(1000.0)
    assert shape.size[2] == pytest.approx(2.5)
    assert "length=10 mm" in dialog.xy_info.text()

    dialog.shape_list.setCurrentRow(0)
    assert dialog.z_size_label.text() == "Z size"
    assert dialog.z_size.maximum() == pytest.approx(100.0)
    dialog.close()
    app.processEvents()


def test_designer_displays_absolute_peak_ppm_but_stores_relative_offsets():
    app = QApplication.instance() or QApplication([])
    design = PhantomDesign(
        spectral_reference_ppm=175.0,
        spectral_window_center_ppm=177.5,
        spectral_bandwidth_ppm=15.0,
        spectral_points=257,
        shape=(2, 2, 2),
        fov_m=(0.02, 0.02, 0.02),
        shapes=[
            ShapeDefinition(
                name="C13",
                peaks=[
                    SpectralPeakDefinition("P170", 1.0, -5.0, 0.02),
                    SpectralPeakDefinition("P180", 1.0, 5.0, 0.02),
                ],
            )
        ],
    )
    dialog = SpectralPhantomDesignerDialog(design=design)

    assert float(dialog.peak_table.item(0, 3).text()) == pytest.approx(170.0)
    assert float(dialog.peak_table.item(1, 3).text()) == pytest.approx(180.0)
    assert [peak.frequency_ppm for peak in dialog._read_peak_table()] == pytest.approx(
        [-5.0, 5.0]
    )
    dialog.close()
    app.processEvents()


def test_designer_shows_sequence_reference_without_moving_absolute_peaks():
    app = QApplication.instance() or QApplication([])
    design = PhantomDesign(
        spectral_reference_ppm=175.0,
        spectral_window_center_ppm=177.5,
        spectral_bandwidth_ppm=15.0,
        spectral_points=257,
        shape=(2, 2, 2),
        fov_m=(0.02, 0.02, 0.02),
        shapes=[
            ShapeDefinition(
                name="First",
                peaks=[SpectralPeakDefinition("P170", 1.0, -5.0, 0.02)],
            ),
            ShapeDefinition(
                name="Second",
                peaks=[SpectralPeakDefinition("P180", 1.0, 5.0, 0.02)],
            ),
        ],
    )
    dialog = SpectralPhantomDesignerDialog(design=design, sequence_reference_ppm=183.35)

    assert float(dialog.peak_table.item(0, 3).text()) == pytest.approx(170.0)
    assert design.shapes[0].peaks[0].frequency_ppm == pytest.approx(-5.0)
    assert design.shapes[1].peaks[0].frequency_ppm == pytest.approx(5.0)
    assert dialog.spectral_window_center_ppm.value() == pytest.approx(177.5)
    assert dialog.sequence_reference_display.value() == pytest.approx(183.35)
    assert dialog.sequence_reference_display.isReadOnly()
    preview_frequency, _ = dialog.spectral_preview_curve.getData()
    assert preview_frequency[[0, -1]] == pytest.approx([170.0, 185.0])
    assert dialog.spectral_reference_line.value() == pytest.approx(183.35)
    dialog.shape_list.setCurrentRow(1)
    assert float(dialog.peak_table.item(0, 3).text()) == pytest.approx(180.0)

    dialog._sync_global()
    phantom = design.build()
    assert phantom.spectral_reference_ppm == pytest.approx(175.0)
    assert phantom.spectral_window_center_ppm == pytest.approx(177.5)
    assert [species.chemical_shift_ppm for species in phantom.species] == pytest.approx(
        [-5.0, 5.0]
    )
    dialog.close()
    app.processEvents()


def test_designer_edits_optional_metabolite_t1_and_preserves_default_fallback():
    app = QApplication.instance() or QApplication([])
    design = _spectral_design()
    design.shapes[0].peaks[0].t1_s = 0.7
    design.shapes[0].peaks[1].t1_s = None
    dialog = SpectralPhantomDesignerDialog(design=design)

    fallback_t1_ms = design.shapes[0].t1_s * 1000.0
    assert float(dialog.peak_table.item(0, 4).text()) == pytest.approx(700.0)
    # Inherited values are shown instead of an empty cell...
    assert float(dialog.peak_table.item(1, 4).text()) == pytest.approx(fallback_t1_ms)
    peaks = dialog._read_peak_table()
    assert peaks[0].t1_s == pytest.approx(0.7)
    # ...but stay inherited until the user enters a different value.
    assert peaks[1].t1_s is None
    assert peaks[1].initial_polarization is None
    dialog.peak_table.item(1, 4).setText("900")
    assert dialog._read_peak_table()[1].t1_s == pytest.approx(0.9)
    headers = [
        dialog.peak_table.horizontalHeaderItem(column).text().replace("\n", " ")
        for column in range(dialog.peak_table.columnCount())
    ]
    assert headers[1].lower() == "concentration (mm)"
    assert headers[2].lower() == "initial polarization"
    assert headers[5] == "T2 (ms)"
    delegate = dialog.peak_table.itemDelegateForColumn(2)
    assert delegate.displayText("10000", None) == "10000 × thermal"

    dialog.close()
    app.processEvents()


def test_phantom_creator_retains_spectral_designer_dialog_lifetime():
    app = QApplication.instance() or QApplication([])
    creator = PhantomCreatorWidget()
    phantom = _spectral_design().build()
    dialog = MagicMock()
    dialog.get_phantom.return_value = phantom
    assert creator.type_combo.itemText(0) == "Phantom Designer..."
    assert creator.type_combo.currentText() == "Phantom Designer..."
    assert creator.create_btn.text() == "Create New..."
    assert creator.resolution_spin.isHidden()
    assert creator.fov_spin.isHidden()
    assert creator.field_combo.isHidden()
    assert creator.save_btn.isHidden()

    with patch(
        "blochsimulator.phantom_widget.SpectralPhantomDesignerDialog",
        return_value=dialog,
    ):
        creator.create_phantom()

    assert creator.current_phantom is None
    assert creator._retained_spectral_designer_dialogs == [dialog]
    dialog.open.assert_called_once_with()
    accepted_callback = dialog.accepted.connect.call_args.args[0]
    accepted_callback()

    assert creator.current_phantom is phantom
    assert not creator.edit_btn.isHidden()
    assert not creator.save_btn.isHidden()

    edited_design = _spectral_design()
    edited_design.name = "Edited in memory"
    edited_phantom = edited_design.build()
    edit_dialog = MagicMock()
    edit_dialog.get_phantom.return_value = edited_phantom
    with patch(
        "blochsimulator.phantom_widget.SpectralPhantomDesignerDialog",
        return_value=edit_dialog,
    ) as designer_class:
        creator.edit_current_phantom()

    reopened_design = designer_class.call_args.kwargs["design"]
    assert reopened_design.to_dict() == _spectral_design().to_dict()
    edit_dialog.open.assert_called_once_with()
    edit_dialog.accepted.connect.call_args.args[0]()
    assert creator.current_phantom.name == "Edited in memory"
    creator.close()
    app.processEvents()


def test_phantom_creator_create_new_opens_visible_nonblocking_designer():
    app = QApplication.instance() or QApplication([])
    creator = PhantomCreatorWidget()
    creator.show()

    creator.create_btn.click()
    app.processEvents()

    assert len(creator._retained_spectral_designer_dialogs) == 1
    dialog = creator._retained_spectral_designer_dialogs[0]
    assert dialog.isVisible()
    assert dialog.isModal()
    assert dialog.tabs.isVisible()
    assert dialog.spectral_preview_plot.isVisible()
    assert dialog.layout().count() > 0

    dialog.reject()
    creator.close()
    app.processEvents()


def test_phantom_creator_shows_only_parameters_used_by_selected_mode():
    app = QApplication.instance() or QApplication([])
    creator = PhantomCreatorWidget()

    creator.type_combo.setCurrentText("Load from File...")
    assert creator.create_btn.text() == "Load Phantom..."
    assert creator.resolution_spin.isHidden()
    assert creator.fov_spin.isHidden()
    assert creator.field_combo.isHidden()

    creator.type_combo.setCurrentText("Cylindrical 2D")
    assert creator.create_btn.text() == "Create Phantom"
    assert not creator.resolution_spin.isHidden()
    assert not creator.fov_spin.isHidden()
    assert not creator.field_combo.isHidden()
    assert not creator.tissue_combo.isHidden()
    assert creator.fov_spin.suffix() == " mm"
    creator.set_workspace_defaults(
        WorkspaceDefaults(phantom_fov_mm=(80.0, 70.0, 60.0), field_strength_t=9.4)
    )
    assert creator.fov_spin.value() == 80.0
    assert creator.get_field_strength() == 9.4
    creator.resolution_spin.setValue(8)
    creator.fov_spin.setValue(240.0)
    creator.create_phantom()
    assert creator.current_phantom.fov == pytest.approx((0.24, 0.24))

    creator.close()
    app.processEvents()


def test_legacy_kspace_fov_controls_use_mm_and_convert_to_si():
    app = QApplication.instance() or QApplication([])
    widget = TrajectoryWidget()

    assert widget.fov_x_spin.suffix() == " mm"
    assert widget.fov_y_spin.suffix() == " mm"
    assert widget.get_fov() == pytest.approx((0.24, 0.24))

    phantom = SimpleNamespace(shape=(32, 24), fov=(0.22, 0.18))
    widget.set_from_phantom(phantom)
    assert widget.fov_x_spin.value() == pytest.approx(220.0)
    assert widget.fov_y_spin.value() == pytest.approx(180.0)
    assert widget.get_fov() == pytest.approx((0.22, 0.18))

    widget.close()
    app.processEvents()


def test_phantom_configuration_panel_is_wider():
    app = QApplication.instance() or QApplication([])
    widget = PhantomWidget()
    widget.resize(1600, 900)
    widget.show()
    app.processEvents()

    configuration_width, viewer_width = widget.configuration_splitter.sizes()
    assert configuration_width == widget.CONFIGURATION_PANEL_WIDTH
    assert viewer_width > configuration_width
    assert widget.legacy_simulation_group.isHidden()
    assert widget.legacy_run_group.isHidden()

    widget.phantom_creator.type_combo.setCurrentText("Cylindrical 2D")
    widget.phantom_creator.resolution_spin.setValue(8)
    widget.phantom_creator.create_phantom()
    app.processEvents()

    assert not widget.legacy_simulation_group.isHidden()
    assert not widget.legacy_run_group.isHidden()

    widget._on_phantom_created(_spectral_design().build())
    app.processEvents()

    assert widget.legacy_simulation_group.isHidden()
    assert widget.legacy_run_group.isHidden()

    widget.close()
    widget.deleteLater()
    app.processEvents()


def test_spectral_phantom_property_image_is_finite_and_fills_xy_view():
    app = QApplication.instance() or QApplication([])
    viewer = PhantomViewerWidget()
    phantom = _spectral_design().build()
    viewer.set_phantom(phantom)
    viewer.tabs.setCurrentIndex(0)
    viewer.prop_combo.setCurrentText("T1 Map")

    assert viewer.prop_image.image.shape == phantom.shape[:2]
    assert np.all(np.isfinite(viewer.prop_image.image))
    transform = viewer.prop_image.getImageItem().transform()
    assert transform.m11() == pytest.approx(10.0)
    assert transform.m22() == pytest.approx(10.0)
    assert "Range: 1200.00 - 1200.00 ms" in viewer.prop_info.text()
    assert viewer.prop_image.ui.histogram.width() == IMAGE_HISTOGRAM_WIDTH
    assert set(viewer.property_overview_views) == {
        "T1 Map",
        "T2 Map",
        "Proton Density",
        "Off-resonance (dF)",
        "Mask",
    }
    for image_view in viewer.property_overview_views.values():
        assert image_view.image.shape == phantom.shape[:2]
        assert image_view.ui.histogram.width() == IMAGE_HISTOGRAM_WIDTH
    viewer.close()
    app.processEvents()


def test_volume_viewer_normalizes_2d_mask_and_resets_stale_indices():
    app = QApplication.instance() or QApplication([])
    viewer = VolumeViewerWidget()

    expected_slider_positions = ((1, 2), (1, 1), (1, 0))
    for control, expected_position in zip(
        viewer.slider_controls, expected_slider_positions
    ):
        index = viewer.slices_layout.indexOf(control)
        row, column, _row_span, _column_span = viewer.slices_layout.getItemPosition(
            index
        )
        assert (row, column) == expected_position
    assert all(
        image_view.ui.histogram.width() == IMAGE_HISTOGRAM_WIDTH
        for image_view in (viewer.xy_view, viewer.xz_view, viewer.yz_view)
    )
    assert all(
        not image_view.getView().yInverted()
        for image_view in (viewer.xy_view, viewer.xz_view, viewer.yz_view)
    )

    viewer.set_volume(
        np.ones((64, 8, 4)),
        mask=np.ones((64, 8, 4), dtype=bool),
        fov_m=(0.064, 0.008, 0.004),
    )
    transform = viewer.xy_view.getImageItem().transform()
    assert transform.m11() == pytest.approx(1.0)
    assert transform.m22() == pytest.approx(1.0)
    assert "mm" in viewer.index_labels[0].text()

    class WheelEvent:
        def __init__(self):
            self.accepted = False

        @staticmethod
        def modifiers():
            return Qt.NoModifier

        @staticmethod
        def delta():
            return 120

        def accept(self):
            self.accepted = True

    before = viewer.indices
    wheel_event = WheelEvent()
    viewer.xy_view.getView().wheelEvent(wheel_event)
    assert viewer.indices == (before[0], before[1], before[2] + 1)
    assert wheel_event.accepted
    viewer.sliders[2].setValue(before[2])

    viewer._select_plane_coordinates("xy", -31.5, 2.5)
    assert viewer.indices == (0, 6, 2)
    viewer._select_plane_coordinates("xz", 10.5, -1.5)
    assert viewer.indices == (42, 6, 0)
    viewer._select_plane_coordinates("yz", -3.5, 1.5)
    assert viewer.indices == (42, 0, 3)
    marker_x, marker_z = viewer.slice_markers["xz"].getData()
    assert marker_x[0] == pytest.approx(10.5)
    assert marker_z[0] == pytest.approx(1.5)

    viewer.sliders[0].setValue(48)

    data = np.arange(64.0)[None, :]
    viewer.set_volume(data, mask=np.ones(data.shape, dtype=bool))

    assert viewer.data.shape == (1, 64, 1)
    assert viewer.mask.shape == viewer.data.shape
    assert viewer.indices == (0, 32, 0)
    viewer._indices_updated()
    assert viewer.point_size_slider.minimum() == 1
    assert viewer.point_size_slider.maximum() == 30
    viewer.scatter = MagicMock()
    viewer.point_size_slider.setEnabled(True)
    viewer.point_size_slider.setValue(12)
    viewer.scatter.setData.assert_called_with(size=12.0)
    assert viewer.point_size_label.text() == "12 px"
    viewer.close()
    app.processEvents()


def test_volume_viewer_handles_fully_masked_and_nonfinite_slices():
    app = QApplication.instance() or QApplication([])
    viewer = VolumeViewerWidget()
    data = np.zeros((3, 3, 3), dtype=float)
    data[1, 1, 1] = 5.0
    data[2, 2, 2] = np.inf
    mask = np.zeros(data.shape, dtype=bool)
    mask[1, 1, 1] = True
    mask[2, 2, 2] = True

    viewer.set_volume(data, mask=mask)
    previous = viewer.sliders[0].blockSignals(True)
    viewer.sliders[0].setValue(0)
    viewer.sliders[0].blockSignals(previous)
    viewer._indices_updated()

    assert np.all(np.isfinite(viewer.xy_view.image))
    assert np.all(np.isfinite(viewer.xz_view.image))
    assert np.all(np.isfinite(viewer.yz_view.image))
    assert viewer.yz_view.getLevels() == pytest.approx((4.999995, 5.000005))
    viewer.close()
    app.processEvents()


def test_from_sequence_buttons_copy_fov_and_double_the_matrix():
    app = QApplication.instance() or QApplication([])
    # Read along z, phase along x, slice along y: a 2D sequence whose
    # encoded directions do not follow the scanner axes.
    frame = np.array([[0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [1.0, 0.0, 0.0]])
    geometry = SequenceGeometry(frame=frame, fov_m=(0.040, 0.030), matrix=(32, 24))
    dialog = SpectralPhantomDesignerDialog(
        design=_spectral_design(), sequence_geometry=geometry
    )
    x_button, y_button, z_button = dialog.sequence_grid_buttons

    assert x_button.isEnabled() and z_button.isEnabled()
    assert not y_button.isEnabled()
    assert "slice direction" in y_button.toolTip()
    assert "compromise between simulation speed" in x_button.toolTip()
    assert "(24 → 48)" in x_button.toolTip()

    y_matrix = dialog.matrix_spins[1].value()
    y_fov = dialog.fov_spins[1].value()
    x_button.click()
    z_button.click()
    y_button.click()
    assert [spin.value() for spin in dialog.matrix_spins] == [48, y_matrix, 64]
    assert [spin.value() for spin in dialog.fov_spins] == pytest.approx(
        [30.0, y_fov, 40.0]
    )

    dialog.set_sequence_geometry(None)
    assert not any(button.isEnabled() for button in dialog.sequence_grid_buttons)
    dialog.close()
    app.processEvents()


def test_sequence_axis_grids_reject_oblique_directions():
    angle = np.deg2rad(30.0)
    frame = np.array(
        [
            [np.cos(angle), -np.sin(angle), 0.0],
            [np.sin(angle), np.cos(angle), 0.0],
            [0.0, 0.0, 1.0],
        ]
    )
    geometry = SequenceGeometry(
        frame=frame, fov_m=(0.04, 0.04, 0.02), matrix=(16, 16, 8)
    )

    grids = sequence_axis_grids(geometry)

    assert "oblique" in grids[0] and "oblique" in grids[1]
    assert grids[2] == (pytest.approx(0.02), 8)


def test_phantom_tabs_preview_the_sequence_default_sphere(tmp_path):
    app = QApplication.instance() or QApplication([])
    window = BlochSimulatorGUI()
    window.app_settings = QSettings(str(tmp_path / "settings.ini"), QSettings.IniFormat)
    window._ensure_sequence_simulation_workspace(window.sequence_simulation_tab_index)
    default = window.sequence_simulation_widget._default_sequence_phantom()

    window.tab_widget.setCurrentIndex(window.phantom_tab_index)
    app.processEvents()
    assert window.phantom_widget.current_phantom is None
    assert window.phantom_widget.viewer.phantom is default
    assert "Sequence default" in window.phantom_widget.phantom_creator.info_label.text()

    window.phantom_subtabs.setCurrentIndex(1)
    app.processEvents()
    assert window.b1_combo_widget.parent() is window.phantom_subtabs.widget(1)
    assert window.b1_combo_widget.phantom is default
    # The same view moves into the B1 Fields sub-tab.
    window.tab_widget.setCurrentIndex(window.b1_tab_index)
    window.b1_subtabs.setCurrentIndex(1)
    app.processEvents()
    assert window.b1_combo_widget.parent() is window.b1_subtabs.widget(1)
    window.phantom_subtabs.setCurrentIndex(0)

    # A chosen phantom replaces the preview and is not overwritten later.
    phantom = _spectral_design().build()
    window.phantom_widget._on_phantom_created(phantom)
    window.phantom_widget.phantom_creator.phantom_created.emit(phantom)
    window.tab_widget.setCurrentIndex(window.phantom_tab_index)
    app.processEvents()
    assert window.phantom_widget.viewer.phantom is phantom
    window.tab_widget.setCurrentIndex(window.b1_tab_index)
    app.processEvents()
    assert window.b1_combo_widget.phantom is phantom

    window.close()
    app.processEvents()


def test_simulation_region_crops_the_grid_and_the_peaks():
    design = _spectral_design()
    # 10 × 10 × 1 mm voxels; simulate 2 × 6 × 2 of them around the isocentre
    # with the phantom moved +20 mm along x.
    design.simulation_fov_m = (0.02, 0.06, 0.002)
    design.simulation_offset_m = (0.02, 0.0, 0.0)
    water_ppm = float(hz_to_ppm(-100.0, 3.0))
    design.simulation_ppm_range = (water_ppm - 0.1, water_ppm + 0.1)

    assert design.simulation_shape == (2, 6, 2)
    mask = design.rasterize_mask(design.shapes[0])
    assert mask.shape == (2, 6, 2)
    assert not mask[0].any()
    assert mask[1].any()

    phantom = design.build()
    assert phantom.shape == (2, 6, 2)
    assert np.asarray(phantom.fov) == pytest.approx([0.02, 0.06, 0.002])
    assert [species.name for species in phantom.species] == ["Object: Water"]

    restored = PhantomDesign.from_dict(design.to_dict())
    assert restored.simulation_fov_m == pytest.approx(design.simulation_fov_m)
    assert restored.simulation_offset_m == pytest.approx(design.simulation_offset_m)
    assert restored.simulation_ppm_range == pytest.approx(design.simulation_ppm_range)
    assert PhantomDesign.from_phantom(phantom).simulation_fov_m == pytest.approx(
        design.simulation_fov_m
    )

    design.simulation_ppm_range = (50.0, 60.0)
    with pytest.raises(ValueError, match="no peak"):
        design.build()


def test_dynamic_simulation_region_keeps_kinetic_pools_and_is_not_rebuilt():
    design = PhantomDesign(
        shape=(4, 2, 1),
        fov_m=(0.04, 0.02, 0.01),
        dynamic_enabled=True,
        supersampling_enabled=False,
        shapes=[
            ShapeDefinition(
                "Object",
                kind="box",
                size=(1.0, 1.0, 1.0),
                t1_s=30.0,
                peaks=[
                    SpectralPeakDefinition("Pyruvate", 1.0, 0.0, 1.0),
                    SpectralPeakDefinition("Lactate", 0.0, 12.0, 1.0),
                    SpectralPeakDefinition("Urea", 0.5, -8.0, 1.0),
                ],
            )
        ],
        simulation_ppm_range=(-1.0, 1.0),
    )
    phantom = design.build()

    names = [pool.name for pool in phantom.pools]
    assert "Pyruvate" in names and "Lactate" in names
    assert "Urea" not in names
    assert phantom.restore_missing_designed_pools() is phantom


def test_default_c13_sphere_puts_pyruvate_at_its_chemical_shift():
    design = default_phantom_design(
        "C13", field_strength_t=3.0, sequence_reference_ppm=160.0
    )
    peak = design.shapes[0].peaks[0]
    assert design.spectral_reference_ppm + peak.frequency_ppm == pytest.approx(171.076)
    assert design.effective_spectral_window_center_ppm == pytest.approx(171.076)


def test_designer_region_tab_writes_the_simulated_region(qt_application):
    geometry = SequenceGeometry(
        np.eye(3), (0.04, 0.04), (32, 32), (-0.004, 0.0, 0.004), 0.002
    )
    dialog = SpectralPhantomDesignerDialog(
        design=_spectral_design(), sequence_geometry=geometry
    )
    try:
        assert dialog.tabs.tabText(1) == "Simulated region"
        assert not dialog.simulation_fov_spins[0].isEnabled()
        dialog.tabs.setCurrentWidget(dialog.region_page)
        dialog.simulation_fov_enabled.setChecked(True)
        assert dialog.simulation_fov_spins[0].isEnabled()
        # The 60 × 60 × 4 mm phantom FOV is smaller than the slice package.
        assert not dialog.simulation_fov_warning.isHidden()
        assert "along z" in dialog.simulation_fov_warning.text()

        dialog.fit_simulation_fov_button.click()
        # Slices span ±5 mm, plus half a slice thickness on each side.
        assert [spin.value() for spin in dialog.simulation_fov_spins] == (
            pytest.approx([40.0, 40.0, 12.0])
        )
        assert dialog.simulation_fov_warning.isHidden()

        dialog.simulation_ppm_enabled.setChecked(True)
        water_ppm = float(hz_to_ppm(-100.0, 3.0))
        dialog.simulation_ppm_low.setValue(water_ppm - 0.1)
        dialog.simulation_ppm_high.setValue(water_ppm + 0.1)
        assert "Left out:</b> Metabolite" in dialog.simulation_ppm_info.text()
        assert "Simulated region" in dialog.simulation_region_summary.text()

        dialog._sync_global()
        assert dialog.design.simulation_fov_m == pytest.approx((0.04, 0.04, 0.012))
        # The ppm spin boxes round to 4 decimals.
        assert dialog.design.simulation_ppm_range == pytest.approx(
            (water_ppm - 0.1, water_ppm + 0.1), abs=1e-4
        )

        reopened = SpectralPhantomDesignerDialog(design=dialog.design)
        try:
            assert reopened.simulation_fov_enabled.isChecked()
            assert reopened.simulation_fov_spins[2].value() == pytest.approx(12.0)
            assert reopened.simulation_ppm_enabled.isChecked()
        finally:
            reopened.reject()

        dialog.simulation_fov_enabled.setChecked(False)
        dialog.simulation_ppm_enabled.setChecked(False)
        dialog._sync_global()
        assert dialog.design.simulation_fov_m is None
        assert dialog.design.simulation_ppm_range is None
        assert dialog.simulation_region_summary.text() == ""
    finally:
        dialog.reject()


@pytest.mark.parametrize("kind", ("ellipsoid", "cylinder", "box"))
@pytest.mark.parametrize("rotation_deg", ((0.0, 0.0, 0.0), (17.0, -23.0, 31.0)))
@pytest.mark.parametrize("sim_fov", (None, (0.16, 0.18, 0.14)))
def test_boundary_only_supersampling_matches_brute_force_exactly(
    kind, rotation_deg, sim_fov
):
    item = ShapeDefinition(
        name="Shape",
        kind=kind,
        center=(0.48, 0.53, 0.49),
        size=(0.55, 0.42, 0.61),
        rotation_deg=rotation_deg,
        peaks=[SpectralPeakDefinition(name="Water", amplitude=1.0)],
    )
    design = PhantomDesign(
        shape=(16, 14, 12),
        fov_m=(0.22, 0.20, 0.18),
        supersampling_enabled=True,
        supersampling_factor=4,
        simulation_fov_m=sim_fov,
        simulation_offset_m=(0.01, -0.005, 0.008) if sim_fov else (0.0, 0.0, 0.0),
        shapes=[item],
    )
    fast = design.rasterize_mask(item)

    # Brute-force reference over all factor^3 subvoxel offsets.
    factor = int(design.supersampling_factor)
    centres = (np.arange(factor, dtype=float) + 0.5) / factor
    centre = np.asarray(item.center, dtype=float)
    fov = np.asarray(design.fov_m, dtype=float)
    angles = np.deg2rad(np.asarray(item.rotation_deg, dtype=float))
    cx, cy, cz = np.cos(angles)
    sx, sy, sz = np.sin(angles)
    rx = np.asarray(((1, 0, 0), (0, cx, -sx), (0, sx, cx)))
    ry = np.asarray(((cy, 0, sy), (0, 1, 0), (-sy, 0, cy)))
    rz = np.asarray(((cz, -sz, 0), (sz, cz, 0), (0, 0, 1)))
    rotation = rz @ ry @ rx
    half_size = np.asarray(item.size, dtype=float) * fov / 2.0
    ref = np.zeros(design.simulation_shape, dtype=float)
    for ox in centres:
        for oy in centres:
            for oz in centres:
                axes = [
                    (normalized - centre[axis]) * fov[axis]
                    for axis, normalized in enumerate(
                        design._normalized_axes((ox, oy, oz))
                    )
                ]
                wx = axes[0][:, None, None]
                wy = axes[1][None, :, None]
                wz = axes[2][None, None, :]
                local = [
                    wx * rotation[0, a] + wy * rotation[1, a] + wz * rotation[2, a]
                    for a in range(3)
                ]
                if kind == "box":
                    inside = (
                        (np.abs(local[0]) <= half_size[0])
                        & (np.abs(local[1]) <= half_size[1])
                        & (np.abs(local[2]) <= half_size[2])
                    )
                else:
                    radial = (local[0] / half_size[0]) ** 2 + (
                        local[1] / half_size[1]
                    ) ** 2
                    if kind == "cylinder":
                        inside = (radial <= 1.0) & (np.abs(local[2]) <= half_size[2])
                    else:
                        inside = radial + (local[2] / half_size[2]) ** 2 <= 1.0
                ref += inside
    ref /= float(factor**3)

    np.testing.assert_array_equal(fast, ref)


def test_phantom_lazy_defaults_and_active_properties_avoid_full_allocation():
    from blochsimulator.phantom import Phantom

    mask = np.zeros((16, 16, 4), dtype=bool)
    mask[4:8, 4:8, 1:3] = True
    phantom = Phantom(
        shape=(16, 16, 4),
        fov=(0.16, 0.16, 0.04),
        t1_map=np.broadcast_to(np.float64(1.2), (16, 16, 4)),
        t2_map=np.broadcast_to(np.float64(0.08), (16, 16, 4)),
        mask=mask,
    )
    # Default maps and full-grid coordinates stay unmaterialized until accessed.
    for attr in (
        "pd_map",
        "b0_map",
        "chemical_shift_map",
        "df_map",
        "tx_sensitivity_map",
        "rx_sensitivity_maps",
        "m0_map",
    ):
        assert attr not in phantom.__dict__
    assert phantom._positions is None

    active = phantom.get_active_properties()
    assert active["indices"].size == int(mask.sum())
    assert active["positions"].shape == (int(mask.sum()), 3)
    assert np.all(active["t1"] == 1.2)
    assert np.all(active["t2"] == 0.08)
    assert np.all(active["pd"] == 1.0)
    assert np.all(active["tx_sensitivity"] == 1.0 + 0.0j)
    assert active["rx_sensitivities"].shape == (1, int(mask.sum()))
    assert np.all(active["m0"][:, 2] == 1.0)
    # get_active_properties must not have forced full-grid materialization.
    assert phantom._positions is None
    assert "tx_sensitivity_map" not in phantom.__dict__
    assert "rx_sensitivity_maps" not in phantom.__dict__
    assert "m0_map" not in phantom.__dict__

    # Accessing attributes lazily materializes writable arrays and matches active slices.
    full_positions = phantom.positions
    np.testing.assert_allclose(full_positions[active["indices"]], active["positions"])
    phantom.b0_map[0, 0, 0] = 5.0
    assert phantom.b0_map[0, 0, 0] == 5.0
    assert phantom.df_map[0, 0, 0] == 5.0
