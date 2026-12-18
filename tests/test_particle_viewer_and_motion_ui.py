"""Unit and Qt-offscreen UI tests for ParticleSnapshot viewer and Motion presets."""

from __future__ import annotations

import numpy as np
import pytest

from blochsimulator import (
    ADCEvent,
    MousePerfusionConfig,
    RFEvent,
    SequenceProgram,
)
from blochsimulator.phantom import PhantomFactory
from blochsimulator.motion import (
    CompositeMotion,
    MovingSpinConfig,
    PARTICLE_CAPILLARY,
    PARTICLE_EXITED,
    PARTICLE_TISSUE,
    PARTICLE_UNBORN,
    PARTICLE_VESSEL,
    ParticleSnapshot,
)
from blochsimulator.sequence.result import SequenceSimulationResult
from blochsimulator.ui.motion_controls import MotionPresetWidget
from blochsimulator.ui.particle_viewer import (
    ParticleSnapshotViewerWidget,
    compute_compartment_summary,
    compute_particle_colors,
    select_display_particles,
)
from blochsimulator.ui.sequence_presets import (
    apply_sequence_preset,
    capture_sequence_preset,
)
from blochsimulator.ui.sequence_simulation_widget import (
    SequenceSimulationThread,
    SequenceSimulationWidget,
)
from blochsimulator.ui.volume_viewer import SequenceResultVolumeViewer


def _synthetic_snapshot(n_particles: int = 120) -> ParticleSnapshot:
    times_s = np.array([0.2, 0.6, 1.2], dtype=np.float64)
    rng = np.random.default_rng(7)
    positions_m = rng.uniform(-0.015, 0.015, size=(3, n_particles, 3))
    magnetization = np.zeros((3, 2, n_particles, 3), dtype=np.float64)
    magnetization[:, 0, :, 2] = np.linspace(0.2, 1.0, n_particles)
    magnetization[:, 1, :, 0] = 0.3
    concentration = np.zeros((3, 2, n_particles), dtype=np.float64)
    concentration[:, 0, :] = 0.8
    concentration[:, 1, :] = np.linspace(0.0, 1.2, n_particles)
    compartment = np.full((3, n_particles), PARTICLE_VESSEL, dtype=np.int32)
    compartment[0, :40] = PARTICLE_UNBORN
    compartment[1, 40:80] = PARTICLE_CAPILLARY
    compartment[2, 40:80] = PARTICLE_TISSUE
    compartment[2, 80:100] = PARTICLE_EXITED
    weights = np.full(n_particles, 1.0, dtype=np.float64)
    return ParticleSnapshot(
        times_s=times_s,
        positions_m=positions_m,
        magnetization=magnetization,
        concentration=concentration,
        compartment=compartment,
        weights=weights,
    )


def test_particle_viewer_math_helpers():
    snap = _synthetic_snapshot(120)
    summary = compute_compartment_summary(snap, voxel_volume_m3=1e-9)
    assert summary["counts"][PARTICLE_UNBORN][0] == 40
    assert summary["counts"][PARTICLE_VESSEL][0] == 80
    assert summary["counts"][PARTICLE_CAPILLARY][1] == 40
    assert summary["counts"][PARTICLE_TISSUE][2] == 40
    assert summary["counts"][PARTICLE_EXITED][2] == 20
    assert np.all(summary["total_dose_umol"] > 0.0)

    # Filter only Vessel + Tissue on frame 2 (60 Vessel + 40 Tissue = 100)
    idx = select_display_particles(
        snap, 2, (PARTICLE_VESSEL, PARTICLE_TISSUE), max_points=1_000
    )
    assert idx.size == 100
    # Subsampling cap works deterministically
    idx_sub = select_display_particles(
        snap, 2, (PARTICLE_VESSEL, PARTICLE_TISSUE), max_points=15
    )
    assert 0 < idx_sub.size <= 15

    # All 5 colour modes produce valid uint8 RGBA arrays
    for mode in ("Compartment", "Mz", "|Mxy|", "Concentration", "Dominant pool"):
        rgba = compute_particle_colors(snap, 2, idx, color_mode=mode, pool_index=-1)
        assert rgba.shape == (idx.size, 4)
        assert rgba.dtype == np.uint8


def test_particle_snapshot_viewer_widget_qt(qt_application):
    snap = _synthetic_snapshot(200)
    phantom = PhantomFactory.uniform(
        shape=(4, 4, 4), fov=(0.04, 0.04, 0.04), t1=1.0, t2=0.1
    )
    viewer = ParticleSnapshotViewerWidget(show_3d=False)
    viewer.set_snapshot(snap, phantom=phantom, pool_names=("Pyruvate", "Lactate"))

    assert not viewer.content.isHidden()
    assert viewer.time_slider.maximum() == 2
    assert viewer.color_mode_combo.findText("Concentration") >= 0
    assert viewer.color_mode_combo.findText("Dominant pool") >= 0

    # Switch colour modes and toggle compartment checkboxes
    for mode in ("Compartment", "Mz", "|Mxy|", "Concentration", "Dominant pool"):
        viewer.color_mode_combo.setCurrentText(mode)
    viewer.compartment_checks[PARTICLE_TISSUE].setChecked(False)
    assert PARTICLE_TISSUE not in viewer.visible_compartments()
    viewer.set_frame_index(0)
    assert viewer.time_slider.value() == 0

    viewer.clear()
    assert viewer.content.isHidden()


def test_sequence_result_volume_viewer_concentration_and_particles(qt_application):
    snap = _synthetic_snapshot(90)
    phantom = PhantomFactory.uniform(
        shape=(4, 4, 4), fov=(0.04, 0.04, 0.04), t1=1.0, t2=0.1
    )
    final_mag = np.ones((4, 4, 4, 3), dtype=np.float64)
    ckpt_mag = np.ones((2, 4, 4, 4, 3), dtype=np.float64)
    final_conc = np.ones((2, 4, 4, 4), dtype=np.float64) * 3.5
    ckpt_conc = np.ones((2, 2, 4, 4, 4), dtype=np.float64) * 1.5

    result = SequenceSimulationResult(
        signal=np.zeros(4, dtype=np.complex128),
        adc_times_s=np.linspace(0.1, 1.2, 4),
        final_magnetization=final_mag,
        checkpoint_magnetization=ckpt_mag,
        checkpoint_times_s=np.array([0.2, 0.6]),
        pool_names=("Pyruvate", "Lactate"),
        final_pool_magnetization=np.ones((2, 4, 4, 4, 3)),
        checkpoint_pool_magnetization=np.ones((2, 2, 4, 4, 4, 3)),
        metadata={
            "duration_s": 1.2,
            "final_pool_concentration": final_conc,
            "checkpoint_pool_concentration": ckpt_conc,
            "particle_snapshot": snap,
        },
    )

    viewer = SequenceResultVolumeViewer()
    viewer.set_result(result, phantom)
    assert viewer.map_combo.findText("Concentration") >= 0
    assert "90" in viewer.volume.tabs.tabText(viewer.particle_tab_index)
    assert viewer.particle_viewer.snapshot is snap

    # Selecting Concentration renders mM values
    viewer.map_combo.setCurrentText("Concentration")
    np.testing.assert_allclose(viewer.volume.data, 7.0)

    # Selecting checkpoint 0 syncs ParticleSnapshot frame index to 0
    viewer.state_combo.setCurrentIndex(1)
    assert viewer.particle_viewer.time_slider.value() == 0

    # Switching to a result without ParticleSnapshot clears particle viewer cleanly
    static_result = SequenceSimulationResult(
        signal=np.zeros(4, dtype=np.complex128),
        adc_times_s=np.linspace(0.1, 1.2, 4),
        final_magnetization=final_mag,
        checkpoint_magnetization=None,
        checkpoint_times_s=np.zeros(0),
        metadata={"duration_s": 1.2},
    )
    viewer.set_result(static_result, phantom)
    assert viewer.map_combo.findText("Concentration") < 0
    assert viewer.particle_viewer.snapshot is None


def test_motion_preset_widget_builds_all_presets_and_roundtrips(qt_application):
    phantom = PhantomFactory.uniform(
        shape=(4, 4, 4), fov=(0.04, 0.04, 0.04), t1=1.0, t2=0.1
    )
    mouse_phantom = MousePerfusionConfig(
        shape=(10, 10, 14),
        transport_mode="lagrangian",
        lagrangian_num_particles=2_000,
    ).build()

    widget = MotionPresetWidget()
    widget.set_phantom_context(phantom)
    assert not widget.is_motion_active(phantom)
    m, cfg, ckpts = widget.build_motion_and_config(phantom, duration_s=1.0)
    assert m is None and cfg is None and ckpts == ()

    # Mouse phantom auto-detected when preset is 'none':
    # no extra controls shown (only green banner), and 0 snapshot frames by default.
    widget.set_phantom_context(mouse_phantom)
    assert widget.is_motion_active(mouse_phantom)
    assert widget.execution_widget.isHidden()
    assert not widget.context_banner.isHidden()
    assert widget.mouse_override_profile.toolTip()
    # 37 C mouse phantom syncs initial water diffusivity to 3.0 x10^-3 mm^2/s
    assert np.isclose(widget.diffusivity_e3_mm2_s.value(), 3.0)
    m, cfg, ckpts = widget.build_motion_and_config(mouse_phantom, duration_s=1.0)
    assert m is None
    assert isinstance(cfg, MovingSpinConfig)
    assert cfg.return_particle_snapshots is False
    assert ckpts == ()

    # Plug flow
    widget.set_preset_key("plug_flow")
    widget.plug_vz.setValue(12.5)
    m, cfg, ckpts = widget.build_motion_and_config(phantom, duration_s=0.1)
    assert isinstance(m, CompositeMotion)
    assert m.velocity is not None
    assert np.isclose(m.velocity.constant_velocity_m_s[2], 0.125)

    # Poiseuille flow
    widget.set_preset_key("poiseuille_flow")
    m, cfg, _ = widget.build_motion_and_config(phantom, duration_s=0.1)
    assert m.velocity is not None and m.velocity.poiseuille_axis is not None

    # Breathing
    widget.set_preset_key("breathing")
    m, cfg, _ = widget.build_motion_and_config(phantom, duration_s=1.0)
    assert m.breathing is not None and m.breathing.amplitude_m[2] != 0.0

    # Diffusion
    widget.set_preset_key("diffusion")
    m, cfg, _ = widget.build_motion_and_config(phantom, duration_s=0.1)
    assert m.diffusion is not None and m.diffusion.scalar_diffusivity > 0.0

    # Flow + Diffusion
    widget.set_preset_key("flow_and_diffusion")
    m, cfg, _ = widget.build_motion_and_config(phantom, duration_s=0.1)
    assert m.velocity is not None and m.diffusion is not None

    # Mouse override (Lagrangian & Eulerian)
    widget.set_preset_key("mouse_perfusion_override")
    widget.mouse_override_particles.setValue(3_500)
    m, cfg, _ = widget.build_motion_and_config(mouse_phantom, duration_s=1.0)
    assert m.vascular is not None and m.vascular.num_particles == 3_500
    assert cfg.num_particles == 3_500
    widget.mouse_override_mode.setCurrentIndex(1)  # delayed_source
    m_eul, cfg_eul, _ = widget.build_motion_and_config(mouse_phantom, duration_s=1.0)
    assert isinstance(m_eul, CompositeMotion) and not m_eul.is_active
    assert cfg_eul is None

    # State roundtrip
    widget.set_preset_key("flow_and_diffusion")
    widget.plug_vx.setValue(3.5)
    widget.diffusivity_e3_mm2_s.setValue(1.4)
    widget.auto_snapshot_frames.setValue(5)
    saved = widget.get_state()

    restored = MotionPresetWidget()
    restored.restore_state(saved)
    assert restored.current_preset_key() == "flow_and_diffusion"
    assert np.isclose(restored.plug_vx.value(), 3.5)
    assert np.isclose(restored.diffusivity_e3_mm2_s.value(), 1.4)
    assert restored.auto_snapshot_frames.value() == 5


def test_sequence_preset_roundtrips_motion_configuration(qt_application):
    widget = SequenceSimulationWidget()
    widget.motion_controls.set_preset_key("breathing")
    widget.motion_controls.breath_rate_hz.setValue(2.5)
    widget.motion_controls.breath_az_mm.setValue(3.0)

    preset = capture_sequence_preset(widget)
    assert preset["motion_configuration"]["preset"] == "breathing"

    other = SequenceSimulationWidget()
    apply_sequence_preset(other, preset)
    assert other.motion_controls.current_preset_key() == "breathing"
    assert np.isclose(other.motion_controls.breath_rate_hz.value(), 2.5)
    assert np.isclose(other.motion_controls.breath_az_mm.value(), 3.0)


def test_sequence_simulation_thread_runs_motion_preset_and_populates_viewer(
    qt_application,
):
    widget = SequenceSimulationWidget()
    phantom = PhantomFactory.uniform(
        shape=(4, 4, 4), fov=(0.04, 0.04, 0.04), t1=1.0, t2=0.1
    )
    rf_dur = 1e-4
    amp_hz = (30.0 / 360.0) / rf_dur
    prog = SequenceProgram(
        events=[
            RFEvent(
                start_s=0.0,
                samples_hz=np.array([amp_hz], dtype=np.complex128),
                raster_s=rf_dur,
            ),
            ADCEvent(start_s=2e-3, num_samples=4, dwell_s=5e-5),
        ],
        duration_s=5e-3,
    )
    widget.motion_controls.set_preset_key("plug_flow")
    widget.motion_controls.auto_snapshot_frames.setValue(3)
    motion, motion_config, extra_ckpts = widget.motion_controls.build_motion_and_config(
        phantom, prog.duration_s
    )
    assert len(extra_ckpts) == 3

    received = []
    thread = SequenceSimulationThread(
        widget.simulator,
        prog,
        phantom,
        extra_ckpts,
        motion=motion,
        motion_config=motion_config,
    )
    thread.result_ready.connect(received.append)
    thread.run()

    assert len(received) == 1
    payload = received[0]
    result = getattr(payload, "result", payload)
    assert result.metadata.get("motion_active") is True
    assert isinstance(result.metadata.get("particle_snapshot"), ParticleSnapshot)

    widget.result_volume_viewer.set_result(result, phantom)
    assert (
        widget.result_volume_viewer.particle_viewer.snapshot
        is result.metadata["particle_snapshot"]
    )
    assert widget.result_volume_viewer.particle_viewer.time_slider.maximum() == 3
