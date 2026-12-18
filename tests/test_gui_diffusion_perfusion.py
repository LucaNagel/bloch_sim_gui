"""GUI access to the diffusion SE-EPI and FAIR ASL sequences and their analysis."""

from __future__ import annotations

import numpy as np
import pytest

from blochsimulator.motion import DiffusionMotion, MovingSpinConfig, VelocityFieldMotion
from blochsimulator.motion_phantoms import (
    make_diffusion_phantom,
    make_perfusion_flow_phantom,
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


def test_gui_diffusion_epi_preset_runs_and_shows_adc(qt_application):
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

        controls = widget.motion_controls
        controls.set_preset_key("dti_phantom")
        qt_application.processEvents()
        assert controls.is_phantom_preset()
        widget._build_phantom()
        preset = widget._run_motion_phantom
        assert preset is not None and widget.phantom is preset.phantom
        assert {r.name for r in preset.regions} >= {"water", "vial_1", "anisotropic"}
        sampling = widget._run_spin_sampling()
        assert tuple(sampling.counts_xyz) == (16, 16, 1)
        motion, config, _ = controls.build_motion_and_config(widget.phantom)
        assert isinstance(motion, DiffusionMotion)
        assert not config.return_particle_snapshots
        assert controls.preset_sequence_kernel() in (None, "metal")

        # Simulate a small version of the phantom so the test stays fast.
        small = make_diffusion_phantom(shape=(24, 24))
        result = widget.simulator.simulate_sequence(
            widget.program,
            small.phantom,
            sequence_kernel="production",
            motion=small.motion,
            motion_config=MovingSpinConfig(motion_timestep_s=1e-3, seed=2),
            spin_sampling=SpinSampling(counts_xyz=(4, 4, 1), method="stratified"),
        )
        widget._run_motion_phantom = small
        widget.phantom = small.phantom
        widget._finished(result, record_run=False)
        view = widget.diffusion_perfusion_view
        assert view.analysis is not None and view.analysis.kind == DWI_KIND
        assert view.map_combo.count() == 1  # xyz: ADC only, no tensor
        assert view.table.rowCount() == len(small.regions)
        values = dict(view.analysis.rows)
        assert values["water"]["ADC measured"] > values["vial_1"]["ADC measured"]
        assert values["water"]["ADC measured"] == pytest.approx(2.0, rel=0.25)

        controls.set_preset_key("none")
        qt_application.processEvents()
        assert controls.preset_motion_phantom() is None
    finally:
        _close(widget, qt_application)


def test_gui_fair_asl_shows_perfusion_regions(qt_application):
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

        controls = widget.motion_controls
        controls.set_preset_key("perfusion_phantom")
        qt_application.processEvents()
        motion, _, _ = controls.build_motion_and_config(widget.phantom)
        assert isinstance(motion, VelocityFieldMotion)
        assert tuple(widget._run_spin_sampling().counts_xyz) == (3, 3, 8)

        small = make_perfusion_flow_phantom(
            shape=(16, 16, 20), sector_fluid_fractions=(0.0, 0.04, 0.08, 0.12)
        )
        result = widget.simulator.simulate_sequence(
            widget.program,
            small.phantom,
            sequence_kernel="production",
            motion=small.motion,
            motion_config=MovingSpinConfig(motion_timestep_s=1e-3, seed=5),
            spin_sampling=SpinSampling(counts_xyz=(1, 1, 4), method="stratified"),
        )
        widget._run_motion_phantom = small
        widget.phantom = small.phantom
        widget._finished(result, record_run=False)
        view = widget.diffusion_perfusion_view
        assert view.analysis is not None and view.analysis.kind == ASL_KIND
        names = [view.map_combo.itemText(i) for i in range(view.map_combo.count())]
        assert names[0].startswith("ΔM/M0") and names[1].startswith("Perfusion")
        values = dict(view.analysis.rows)
        measured = [values[f"sector_{i}"]["ΔM/M0 measured"] for i in range(1, 5)]
        assert abs(measured[0]) < 1.0
        assert measured[1] < measured[2] < measured[3]
        expected = values["sector_4"]["ΔM/M0 expected"]
        assert measured[3] == pytest.approx(expected, rel=0.3)
        assert np.isfinite(values["sector_4"]["Perfusion"])

        # A run without diffusion or ASL definitions clears the tab.
        widget.sequence_source.setCurrentIndex(widget.RARE_SOURCE)
        qt_application.processEvents()
        assert widget._ensure_current_generated_sequence(), widget._generation_error
        widget._show_diffusion_perfusion_analysis(result)
        assert view.analysis is None
    finally:
        _close(widget, qt_application)
