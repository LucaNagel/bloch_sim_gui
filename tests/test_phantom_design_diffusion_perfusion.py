"""Tests for PhantomDesign diffusion/perfusion/DCE, GUI designer tabs, and Agent API."""

from __future__ import annotations

import numpy as np
import pytest

from blochsimulator.agent_api import analysis as agent_analysis
from blochsimulator.agent_api import catalog as agent_catalog
from blochsimulator.agent_api import sequences as agent_sequences
from blochsimulator.agent_api import simulation as agent_simulation
from blochsimulator.agent_api.validation import validate_phantom_design
from blochsimulator.dynamic_phantom import DynamicSpectralPhantom
from blochsimulator.motion import MovingSpinConfig
from blochsimulator.motion_phantoms import (
    PHANTOM_DESIGN_TEMPLATES,
    make_dce_perfusion_phantom_design,
    make_diffusion_phantom_design,
    make_ivim_barrier_phantom_design,
    make_perfusion_flow_phantom_design,
    make_phantom_design_template,
)
from blochsimulator.phantom_design import (
    PhantomDesign,
    ShapeDceDefinition,
    ShapeDefinition,
    ShapeDiffusionDefinition,
    ShapeFlowDefinition,
    SpectralPeakDefinition,
)
from blochsimulator.sequence import (
    load_pulseq,
    make_pulseq_diffusion_epi,
    make_pulseq_fair_asl,
    make_pulseq_flash,
)
from blochsimulator.sequence.spin_sampling import SpinSampling
from blochsimulator.simulator import BlochSimulator
from blochsimulator.spectral_phantom import SpectralPhantom
from blochsimulator.ui.diffusion_perfusion_analysis import (
    DWI_KIND,
    analyze_diffusion_perfusion,
    fit_ivim,
)


def test_all_motion_templates_roundtrip_and_save_load(tmp_path):
    for key, _label, _desc, _fn in PHANTOM_DESIGN_TEMPLATES:
        design = make_phantom_design_template(key)
        design.validate()
        restored = PhantomDesign.from_dict(design.to_dict())
        restored.validate()
        phantom = restored.build()
        path = tmp_path / f"{key}.npz"
        phantom.save(path)
        if isinstance(phantom, DynamicSpectralPhantom):
            loaded = DynamicSpectralPhantom.load(path)
        else:
            loaded = SpectralPhantom.load(path)
        assert (getattr(loaded, "motion", None) is not None) == design.has_motion
        assert (
            getattr(loaded, "contrast_relaxation", None) is not None
        ) == design.has_dce


def test_replace_underlying_and_sector_angles():
    design = PhantomDesign(
        name="Sector & Carve Test",
        shape=(24, 24, 4),
        fov_m=(0.10, 0.10, 0.04),
        nucleus="H1",
        supersampling_enabled=False,
        shapes=[
            ShapeDefinition(
                name="Outer",
                kind="cylinder",
                center=(0.5, 0.5, 0.5),
                size=(0.8, 0.8, 1.0),
                peaks=[
                    SpectralPeakDefinition(name="Water", amplitude=1.0, t2_star_s=0.2)
                ],
                diffusion=ShapeDiffusionDefinition(mode="isotropic", adc_mm2_s=2.0e-3),
            ),
            ShapeDefinition(
                name="Inner",
                kind="cylinder",
                center=(0.5, 0.5, 0.5),
                size=(0.3, 0.3, 1.0),
                replace_underlying=True,
                peaks=[
                    SpectralPeakDefinition(name="Water", amplitude=1.0, t2_star_s=0.1)
                ],
                diffusion=ShapeDiffusionDefinition(mode="isotropic", adc_mm2_s=0.5e-3),
            ),
            ShapeDefinition(
                name="Wedge",
                kind="cylinder",
                center=(0.5, 0.5, 0.5),
                size=(0.8, 0.8, 1.0),
                sector_angle_deg=(0.0, 90.0),
                replace_underlying=True,
                peaks=[
                    SpectralPeakDefinition(name="Water", amplitude=1.0, t2_star_s=0.15)
                ],
                flow=ShapeFlowDefinition(
                    mode="poiseuille_local_axis",
                    axial_speed_m_s=0.02,
                    fluid_fraction=0.5,
                ),
            ),
        ],
    )
    phantom = design.build()
    assert isinstance(phantom, SpectralPhantom)
    # Single merged species with voxelwise T1/T2 maps & no double-counted density (> 1).
    assert len(phantom.species) == 1
    conc = next(iter(phantom.concentration_maps.values()))
    assert float(np.max(conc)) <= 1.0 + 1e-12
    assert phantom.motion is not None
    assert phantom.motion.diffusion is not None
    assert phantom.motion.velocity is not None
    assert phantom.motion.velocity.hybrid_blood is not None


def _to_program(seq, tmp_path, name="seq.seq"):
    path = tmp_path / name
    seq.write(str(path))
    return load_pulseq(str(path))


def test_anisotropic_dti_rotation_and_dec_fa(tmp_path):
    design = make_diffusion_phantom_design(
        shape=(16, 16, 1),
        vial_adc_mm2_s=(0.4e-3, 1.4e-3),
        anisotropic_eigenvalues_mm2_s=(1.8e-3, 0.2e-3, 0.2e-3),
        anisotropic_direction=(1.0, 0.0, 0.0),
    )
    # Rotate the anisotropic vial 90° around Z -> principal axis rotates to Y!
    aniso = design.shapes[-1]
    aniso.rotation_deg = (0.0, 0.0, 90.0)
    e1 = aniso.diffusion.effective_principal_axis(aniso.rotation_deg)
    assert np.allclose(np.abs(e1), [0.0, 1.0, 0.0], atol=1e-6)

    phantom = design.build()
    seq = make_pulseq_diffusion_epi(
        fov_m=(0.15, 0.15),
        matrix=(16, 16),
        b_values_s_per_mm2=(0.0, 1000.0),
        diffusion_directions="6dir",
        repetition_time_s=2.0,
        dummy_scans=0,
    )
    prog = _to_program(seq, tmp_path)
    sim = BlochSimulator()
    res = sim.simulate_spectral_sequence(
        prog,
        phantom,
        sequence_kernel="production",
        motion_config=MovingSpinConfig(motion_timestep_s=1e-3, seed=7),
        spin_sampling=SpinSampling(counts_xyz=(4, 4, 1), method="stratified"),
    )
    analysis = analyze_diffusion_perfusion(
        res, prog.metadata["definitions"], phantom=phantom
    )
    assert analysis is not None and analysis.kind == DWI_KIND
    map_names = [m.name for m in analysis.maps]
    assert "ADC" in map_names
    assert "Fractional anisotropy" in map_names
    assert any(m.is_rgb for m in analysis.maps)
    rows = dict(analysis.rows)
    assert rows["Anisotropic fibre vial"]["FA measured"] > 0.55
    assert rows["Anisotropic fibre vial"]["FA expected"] == pytest.approx(
        0.84, abs=0.05
    )


def test_fit_ivim_synthetic_recovery():
    b_vals = np.array([0.0, 20.0, 50.0, 100.0, 200.0, 400.0, 800.0, 1200.0])
    d_true = 0.8e-3
    f_true = 0.22
    dstar_true = 18.0e-3
    sig = (1.0 - f_true) * np.exp(-b_vals * d_true) + f_true * np.exp(
        -b_vals * dstar_true
    )
    images = np.broadcast_to(sig[:, None, None], (b_vals.size, 8, 8)).copy()
    d_est, f_est, dstar_est = fit_ivim(images, b_vals)
    assert np.nanmean(d_est) == pytest.approx(d_true, rel=0.08)
    assert np.nanmean(f_est) == pytest.approx(f_true, rel=0.10)
    assert np.nanmean(dstar_est) == pytest.approx(dstar_true, rel=0.25)


def test_non_mouse_1h_dce_phantom_enhancement(tmp_path):
    design = make_dce_perfusion_phantom_design(
        shape=(12, 12, 2),
        bolus_arrival_s=0.1,
        bolus_duration_s=2.0,
        peak_conc_mm=5.0,
        duration_s=10.0,
    )
    phantom_dce = design.build()
    assert isinstance(phantom_dce, DynamicSpectralPhantom)
    assert phantom_dce.contrast_relaxation is not None

    design_ctrl = PhantomDesign.from_dict(design.to_dict())
    design_ctrl.dce_peak_conc_mm = 0.0
    phantom_ctrl = design_ctrl.build()

    seq = make_pulseq_flash(
        fov_m=(0.12, 0.12),
        matrix=(8, 8),
        echo_time_s=3e-3,
        repetition_time_s=15e-3,
        flip_angle_deg=35.0,
        repetitions=2,
        acquisition_interval_s=0.8,
        slice_thickness_m=0.02,
    )
    prog = _to_program(seq, tmp_path)
    sim = BlochSimulator()
    res_dce = sim.simulate_dynamic_sequence(prog, phantom_dce)
    res_ctrl = sim.simulate_dynamic_sequence(prog, phantom_ctrl)
    img_dce = np.abs(res_dce.cartesian_acquisition_frames.reconstruct(res_dce, 1))
    img_ctrl = np.abs(res_ctrl.cartesian_acquisition_frames.reconstruct(res_ctrl, 1))
    # Contrast-shortened T1 yields stronger steady-state SPGR signal than zero-dose control.
    assert float(np.mean(img_dce)) > float(np.mean(img_ctrl))


def test_phantom_designer_diffusion_and_perfusion_tabs(qt_application):
    from blochsimulator.phantom_widget import PhantomCreatorWidget, PhantomViewerWidget
    from blochsimulator.ui.phantom_designer import SpectralPhantomDesignerDialog

    dialog = SpectralPhantomDesignerDialog()
    try:
        # Load DTI template via the new template selector
        idx = dialog.template_combo.findData("diffusion_dti_vials")
        assert idx >= 0
        dialog.template_combo.setCurrentIndex(idx)
        dialog._load_selected_template()
        qt_application.processEvents()
        assert dialog.design.has_diffusion
        assert dialog.diffusion_tab.shape_combo.count() == len(dialog.design.shapes)

        # Switch to Diffusion tab & edit ADC on first shape
        dialog.tabs.setCurrentWidget(dialog.diffusion_tab)
        qt_application.processEvents()
        dialog.diffusion_tab.adc_spin.setValue(2.5)
        qt_application.processEvents()
        assert dialog.design.shapes[0].diffusion.adc_mm2_s == pytest.approx(2.5e-3)

        # Load DCE template & switch to Perfusion & Flow tab
        idx_dce = dialog.template_combo.findData("perfusion_dce_tofts")
        dialog.template_combo.setCurrentIndex(idx_dce)
        dialog._load_selected_template()
        dialog.tabs.setCurrentWidget(dialog.perfusion_tab)
        qt_application.processEvents()
        assert dialog.design.has_dce
        assert dialog.perfusion_tab.dce_enabled_cb.isChecked()

        built = dialog._build_phantom()
        assert isinstance(built, DynamicSpectralPhantom)
        assert built.contrast_relaxation is not None
    finally:
        dialog.close()
        dialog.deleteLater()
        qt_application.processEvents()

    # Check PhantomCreatorWidget new entries and PhantomViewerWidget motion maps
    creator = PhantomCreatorWidget()
    viewer = PhantomViewerWidget()
    try:
        items = [
            creator.type_combo.itemText(i) for i in range(creator.type_combo.count())
        ]
        assert creator.DIFFUSION_PHANTOM_TYPE in items
        assert creator.PERFUSION_PHANTOM_TYPE in items
        ph = make_diffusion_phantom_design(shape=(16, 16, 1)).build()
        viewer.set_phantom(ph)
        qt_application.processEvents()
        prop_items = [
            viewer.prop_combo.itemText(i) for i in range(viewer.prop_combo.count())
        ]
        assert "ADC / MD" in prop_items
        assert "Fractional anisotropy (FA)" in prop_items
    finally:
        creator.close()
        viewer.close()
        creator.deleteLater()
        viewer.deleteLater()
        qt_application.processEvents()


def test_agent_api_diffusion_and_asl_end_to_end(tmp_path):
    # 1. All new phantom examples validate cleanly against the updated schema
    for ex_name in (
        "h1_diffusion_dti_vials",
        "h1_perfusion_asl_chamber",
        "h1_dce_tofts_phantom",
    ):
        ex = agent_catalog.get_example(ex_name)
        report = validate_phantom_design(ex["design"], build=True)
        assert report["valid"], f"{ex_name} errors: {report['errors']}"

    # 2. Both new sequence types are registered and their examples validate
    seq_keys = {entry["name"] for entry in agent_sequences.list_sequences()}
    assert "diffusion_epi" in seq_keys
    assert "fair_asl" in seq_keys
    for seq_ex_name in ("h1_diffusion_epi", "h1_fair_asl"):
        seq_ex = agent_sequences.get_sequence_example(seq_ex_name)
        v = agent_sequences.validate_sequence_design(seq_ex["design"])
        assert v["valid"], f"{seq_ex_name} errors: {v['errors']}"

    # 3. check_study warns when DWI runs on a static phantom (no DiffusionMotion)
    static_ph = agent_catalog.default_phantom(nucleus="H1", field_strength_t=3.0)
    dwi_seq = agent_sequences.get_sequence_example("h1_diffusion_epi")["design"]
    chk = agent_simulation.check_study(static_ph, dwi_seq)
    assert any("DiffusionMotion" in w["message"] for w in chk["warnings"])

    # 4. Small end-to-end simulate + analyze_dataset + render_analysis_png for DWI
    small_ph = make_diffusion_phantom_design(
        shape=(16, 16, 1), vial_adc_mm2_s=(0.4e-3,)
    ).to_dict()
    small_ph["schema_version"] = 1
    small_seq = {
        "schema_version": 1,
        "sequence": "diffusion_epi",
        "nucleus": "H1",
        "scanner": {"max_grad_mtm": 40, "max_slew_tms": 150},
        "parameters": {
            "fov_m": [0.15, 0.15],
            "matrix": [16, 16],
            "sampling_bandwidth_hz": 50000,
            "b_values_s_per_mm2": [0.0, 1000.0],
            "diffusion_directions": "xyz",
            "repetition_time_s": 2.0,
            "dummy_scans": 0,
        },
    }
    study = agent_simulation.build_study(small_ph, small_seq)
    result, _notes = agent_simulation.simulate_built(
        study,
        {
            "simulation_timestep_s": 2e-5,
            "spoiler_mode": "ideal",
            "spin_sampling": [4, 4, 1],
            "motion_timestep_s": 1e-3,
            "motion_seed": 3,
            "sequence_kernel": "production",
        },
    )
    out_nc = tmp_path / "dwi_test.nc"
    summary = agent_simulation.summarize_result(result, study)
    agent_simulation.save_result(result, study, out_nc, {}, summary)
    with agent_simulation.load_result_dataset(out_nc) as ds:
        ana, plot = agent_analysis.analyze_dataset(ds, phantom=study.phantom)
        assert "diffusion" in ana
        assert ana["diffusion"]["roi_adc_e3_mm2_s"] is not None
        assert ana["diffusion"]["roi_adc_e3_mm2_s"] > 0.5
        png = agent_analysis.render_analysis_png(ana, plot, title="DWI Agent Test")
        assert png[:8] == b"\x89PNG\r\n\x1a\n"
