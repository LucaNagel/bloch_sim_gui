"""GUI access to Diffusion SE-EPI, FAIR ASL, built-in phantom motion, and analysis."""

from __future__ import annotations

import numpy as np
import pytest

from blochsimulator.motion import MovingSpinConfig
from blochsimulator.motion_phantoms import (
    make_diffusion_phantom_design,
    make_perfusion_flow_phantom_design,
)
from blochsimulator.sequence.spin_sampling import SpinSampling
from blochsimulator.ui.diffusion_perfusion_analysis import (
    ASL_KIND,
    DWI_KIND,
    analysis_kind,
    analyze_diffusion_perfusion,
)


def _close(widget, qt_application):
    widget.close()
    widget.deleteLater()
    qt_application.processEvents()


def test_analysis_kind_from_definitions():
    assert analysis_kind({"DiffusionBValues": [0, 1000]}) == DWI_KIND
    assert analysis_kind({"ASLImageTypes": "control label m0"}) == ASL_KIND
    assert analysis_kind({"Name": "flash"}) is None
    assert analyze_diffusion_perfusion(None, {}) is None


def test_gui_diffusion_epi_with_designed_phantom_and_analysis(qt_application):
    from blochsimulator.ui.sequence_simulation_widget import SequenceSimulationWidget

    widget = SequenceSimulationWidget()
    try:
        widget.sequence_source.setCurrentIndex(widget.DIFFUSION_EPI_SOURCE)
        widget.dwi_read_matrix.setValue(24)
        widget.dwi_phase_matrix.setValue(24)
        widget.dwi_b_values.setText("0, 1000")
        widget.dwi_directions.setCurrentIndex(widget.dwi_directions.findData("xyz"))
        widget.dwi_repetition_time_ms.setValue(2000.0)
        qt_application.processEvents()
        assert widget.dwi_group.isVisibleTo(widget)
        assert widget._ensure_current_generated_sequence(), widget._generation_error
        definitions = widget.program.metadata["definitions"]
        assert analysis_kind(definitions) == DWI_KIND
        kind, _, filename = widget._pulseq_export_spec()
        assert (kind, filename) == ("diffusion_epi", "diffusion_se_epi_2d.seq")

        # Hardcoded phantom presets were removed from MotionPresetWidget in favor
        # of first-class editable phantoms with built-in phantom.motion.
        controls = widget.motion_controls
        assert controls.preset_combo.findData("dti_phantom") == -1
        assert controls.preset_combo.findData("perfusion_phantom") == -1

        small_design = make_diffusion_phantom_design(shape=(24, 24, 1))
        small_phantom = small_design.build()
        controls.set_phantom_context(small_phantom)
        qt_application.processEvents()
        assert controls.current_preset_key() == "none"
        assert controls.is_motion_active(small_phantom)
        assert controls.effective_spin_counts(small_phantom) == (16, 16, 1)
        assert controls.effective_sequence_kernel(small_phantom) in (None, "metal")
        motion, config, _ = controls.build_motion_and_config(small_phantom)
        assert motion is None  # uses phantom.motion automatically
        assert isinstance(config, MovingSpinConfig)

        result = widget.simulator.simulate_spectral_sequence(
            widget.program,
            small_phantom,
            sequence_kernel="production",
            motion_config=MovingSpinConfig(motion_timestep_s=1e-3, seed=2),
            spin_sampling=SpinSampling(counts_xyz=(4, 4, 1), method="stratified"),
        )
        widget._run_motion_phantom = None
        widget.phantom = small_phantom
        widget._finished(result, record_run=False)
        view = widget.diffusion_perfusion_view
        assert view.analysis is not None and view.analysis.kind == DWI_KIND
        assert view.map_combo.count() == 1  # xyz: ADC only, no tensor
        assert view.table.rowCount() == len(small_design.shapes)
        values = dict(view.analysis.rows)
        assert (
            values["Water bath"]["ADC measured"]
            > values["Vial 1 (0.3e-3)"]["ADC measured"]
        )
        assert values["Water bath"]["ADC measured"] == pytest.approx(2.0, rel=0.25)
        assert values["Vial 1 (0.3e-3)"]["ADC expected"] == pytest.approx(0.3, rel=1e-3)
    finally:
        _close(widget, qt_application)


def test_gui_fair_asl_with_designed_perfusion_phantom(qt_application):
    from blochsimulator.ui.sequence_simulation_widget import SequenceSimulationWidget

    widget = SequenceSimulationWidget()
    try:
        widget.sequence_source.setCurrentIndex(widget.FAIR_ASL_SOURCE)
        widget.asl_read_matrix.setValue(16)
        widget.asl_phase_matrix.setValue(16)
        widget.asl_label_control_pairs.setValue(1)
        qt_application.processEvents()
        assert widget._ensure_current_generated_sequence(), widget._generation_error
        assert analysis_kind(widget.program.metadata["definitions"]) == ASL_KIND
        kind, _, filename = widget._pulseq_export_spec()
        assert (kind, filename) == ("fair_asl", "fair_asl_2d.seq")

        small_design = make_perfusion_flow_phantom_design(
            shape=(16, 16, 20), sector_fluid_fractions=(0.0, 0.04, 0.08, 0.12)
        )
        small_phantom = small_design.build()
        controls = widget.motion_controls
        controls.set_phantom_context(small_phantom)
        qt_application.processEvents()
        assert controls.is_motion_active(small_phantom)
        assert controls.effective_spin_counts(small_phantom) == (3, 3, 8)

        result = widget.simulator.simulate_spectral_sequence(
            widget.program,
            small_phantom,
            sequence_kernel="production",
            motion_config=MovingSpinConfig(motion_timestep_s=1e-3, seed=5),
            spin_sampling=SpinSampling(counts_xyz=(1, 1, 4), method="stratified"),
        )
        widget._run_motion_phantom = None
        widget.phantom = small_phantom
        widget._finished(result, record_run=False)
        view = widget.diffusion_perfusion_view
        assert view.analysis is not None and view.analysis.kind == ASL_KIND
        assert (
            view.asl_params_bar.isVisibleTo(view) or not view.asl_params_bar.isHidden()
        )
        names = [view.map_combo.itemText(i) for i in range(view.map_combo.count())]
        assert names[0].startswith("ΔM/M0") and names[1].startswith("Perfusion")
        values = dict(view.analysis.rows)
        measured = [
            values[f"Sector {i} ({pct}% fluid)"]["ΔM/M0 measured"]
            for i, pct in enumerate((0, 4, 8, 12), start=1)
        ]
        assert abs(measured[0]) < 1.0
        assert measured[1] < measured[2] < measured[3]
        expected = values["Sector 4 (12% fluid)"]["ΔM/M0 expected"]
        assert measured[3] == pytest.approx(expected, rel=0.35)
        assert np.isfinite(values["Sector 4 (12% fluid)"]["Perfusion"])

        # Updating blood T1 immediately recomputes FAIR perfusion.
        old_perf = values["Sector 4 (12% fluid)"]["Perfusion"]
        view.asl_blood_t1_ms.setValue(1200.0)
        qt_application.processEvents()
        new_perf = dict(view.analysis.rows)["Sector 4 (12% fluid)"]["Perfusion"]
        assert new_perf != pytest.approx(old_perf, rel=1e-3)

        # A run without diffusion or ASL definitions clears the tab.
        widget.sequence_source.setCurrentIndex(widget.RARE_SOURCE)
        qt_application.processEvents()
        assert widget._ensure_current_generated_sequence(), widget._generation_error
        widget._show_diffusion_perfusion_analysis(result)
        assert view.analysis is None
    finally:
        _close(widget, qt_application)
