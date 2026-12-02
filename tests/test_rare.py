import numpy as np
import pytest

from blochsimulator.sequence import load_pulseq
from blochsimulator.sequence.acquisition import (
    infer_cartesian_acquisition,
    infer_cartesian_acquisition_frames,
)
from blochsimulator.sequence.rare import (
    default_rare_effective_echo,
    make_pulseq_rare,
    rare_echo_segments,
)

pytest.importorskip("pypulseq")


def _rare(**overrides):
    parameters = dict(
        fov_m=(0.04, 0.04),
        matrix=(16, 16),
        sampling_bandwidth_hz=50_000.0,
        echo_train_length=4,
        echo_spacing_s=10e-3,
        repetition_time_s=0.5,
        slice_thickness_m=3e-3,
    )
    parameters.update(overrides)
    return make_pulseq_rare(**parameters)


def _program(sequence, tmp_path, name="rare.seq"):
    path = tmp_path / name
    sequence.write(path)
    return load_pulseq(path)


def test_rare_echo_segments_linear_and_centric():
    # 16 lines, ETL 4 → 4 segments of 4 lines; ky = 0 (line 8) is segment 2.
    assert default_rare_effective_echo(4, 16, "linear") == 3
    assert rare_echo_segments(4, 16, "linear", 3) == (0, 1, 2, 3)
    assert rare_echo_segments(4, 16, "linear", 1) == (2, 3, 0, 1)
    assert rare_echo_segments(4, 16, "centric", 1) == (2, 1, 3, 0)
    assert default_rare_effective_echo(4, 16, "centric") == 1
    with pytest.raises(ValueError, match="effective_echo must be 1"):
        rare_echo_segments(4, 16, "centric", 2)
    with pytest.raises(ValueError, match="multiple of the echo train"):
        rare_echo_segments(3, 16, "linear", 1)
    with pytest.raises(ValueError, match="between 1 and 4"):
        rare_echo_segments(4, 16, "linear", 5)


def test_rare_timing_plan_and_echo_times():
    plan = _rare(timing_only=True, echo_spacing_s=None)
    assert plan.shots == 4
    assert plan.echo_spacing_s == pytest.approx(plan.minimum_echo_spacing_s)
    assert plan.minimum_repetition_time_s >= plan.train_duration_s

    sequence = _rare(effective_echo=2)
    assert sequence.check_timing()[0]
    definitions = sequence.definitions
    echo_spacing = float(definitions["EchoSpacing"])
    assert echo_spacing == pytest.approx(10e-3)
    echo_times = np.asarray(definitions["EchoTimes"], dtype=float)
    assert echo_times == pytest.approx(echo_spacing * np.arange(1, 5), abs=1e-6)
    assert float(definitions["TE"]) == pytest.approx(2 * echo_spacing, abs=1e-6)
    assert float(definitions["TR"]) == pytest.approx(0.5)
    assert float(definitions["RefocusingPhaseDeg"]) == 90.0

    with pytest.raises(ValueError, match="echo_spacing_s is too short"):
        _rare(echo_spacing_s=0.5 * plan.minimum_echo_spacing_s)
    with pytest.raises(ValueError, match="repetition_time_s is too short"):
        _rare(repetition_time_s=0.5 * plan.train_duration_s)
    with pytest.raises(ValueError, match="multiple of the echo train"):
        _rare(echo_train_length=5)
    with pytest.raises(ValueError, match="spectral-spatial"):
        _rare(rf_spectral_spatial_pulse=object())


def test_rare_single_slice_is_one_cartesian_frame(tmp_path):
    sequence = _rare(phase_encoding_order="centric")
    program = _program(sequence, tmp_path)
    acquisition = infer_cartesian_acquisition(program)
    assert (acquisition.read_matrix, acquisition.phase_matrix) == (16, 16)
    assert acquisition.fov_m == pytest.approx((0.04, 0.04))
    # Every line is acquired exactly once, in segment order.
    assert sorted(acquisition.phase_indices) == list(range(16))


def test_rare_multi_slice_repetitions_give_frames(tmp_path):
    sequence = _rare(n_slices=2, slice_gap_m=1e-3, repetitions=2, dummy_shots=1)
    program = _program(sequence, tmp_path)
    frames = infer_cartesian_acquisition_frames(program)
    assert len(frames.acquisitions) == 4
    for acquisition in frames.acquisitions:
        assert (acquisition.read_matrix, acquisition.phase_matrix) == (16, 16)


def test_rare_cpmg_echoes_stay_flat_with_spins_through_the_slice(tmp_path):
    from blochsimulator.phantom import Phantom
    from blochsimulator.sequence.spin_sampling import SpinSampling
    from blochsimulator.simulator import BlochSimulator

    sequence = _rare(
        matrix=(8, 8),
        echo_train_length=8,
        refocusing_flip_angle_deg=150.0,
        phase_encoding_order="centric",
    )
    program = _program(sequence, tmp_path)
    shape = (1, 1, 1)
    phantom = Phantom(
        shape,
        (0.04, 0.04, 0.009),
        np.full(shape, 100.0),
        np.full(shape, 100.0),
        pd_map=np.ones(shape),
    )
    result = BlochSimulator(use_parallel=False).simulate_sequence(
        program,
        phantom,
        simulation_timestep_s=1e-5,
        spoiler_mode="gradient",
        spin_sampling=SpinSampling((1, 1, 192), method="midpoint"),
    )
    signal = np.asarray(result.signal).reshape(8, 8)
    # The read centre of every echo: with CPMG and 150° refocusing the echo
    # amplitudes settle without alternation after the first echoes. Coarser
    # spin sampling through the slice leaves crusher aliasing wiggles.
    centre = np.abs(signal[:, 4])
    assert centre[0] < centre[1]
    later = centre[2:]
    assert later.max() / later.min() < 1.05


def test_gui_rare_form_builds_exports_and_reconstructs(qt_application, tmp_path):
    import nbformat

    from blochsimulator.notebook_exporter import export_pulseq_generation_notebook
    from blochsimulator.phantom import Phantom
    from blochsimulator.ui.sequence_simulation_widget import SequenceSimulationWidget

    widget = SequenceSimulationWidget()
    try:
        widget.sequence_live_preview.setChecked(True)
        widget.sequence_source.setCurrentIndex(widget.RARE_SOURCE)
        widget.rare_read_matrix.setValue(16)
        widget.rare_phase_matrix.setValue(16)
        widget.rare_read_fov_mm.setValue(40.0)
        widget.rare_phase_fov_mm.setValue(40.0)
        widget.rare_echo_train_length.setValue(4)
        widget.rare_repetition_time_ms.setValue(300.0)
        qt_application.processEvents()

        assert widget.rare_group.isVisibleTo(widget)
        assert widget._ensure_current_generated_sequence(), widget._generation_error
        definitions = widget.program.metadata["definitions"]
        assert definitions["SequenceFamily"] == "rare"
        assert int(definitions["EchoTrainLength"]) == 4
        assert int(definitions["DummyShots"]) == 1
        minimums = widget._timing_minimums_ms()
        assert 0.0 < minimums[widget.rare_echo_spacing_ms] <= 10.0
        assert widget.rare_repetition_time_ms in minimums

        # A block refocusing pulse has no time-bandwidth product.
        widget.rare_refocusing_pulse_type.setCurrentIndex(
            widget.rare_refocusing_pulse_type.findData("block")
        )
        qt_application.processEvents()
        assert not widget.rare_refocusing_tbw.isEnabled()
        widget.rare_refocusing_pulse_type.setCurrentIndex(
            widget.rare_refocusing_pulse_type.findData("sinc")
        )
        # Centric ordering acquires the k-space centre with the first echo.
        widget.rare_phase_encoding_order.setCurrentIndex(
            widget.rare_phase_encoding_order.findData("centric")
        )
        qt_application.processEvents()
        assert widget.rare_effective_echo.value() == 1
        assert not widget.rare_effective_echo.isEnabled()
        assert widget._ensure_current_generated_sequence(), widget._generation_error
        assert widget.program.metadata["definitions"]["PhaseEncodingOrder"] == (
            "centric"
        )

        # One spin per voxel cannot show the crushers; the button switches to
        # gradient spoiling with spins along the slice normal.
        widget.set_spoiler_configuration("ideal", (1, 1, 1))
        assert widget.rare_crusher_notice.isVisibleTo(widget)
        widget.rare_use_gradient_crushers.click()
        qt_application.processEvents()
        assert widget.spoiler_mode == "gradient"
        assert tuple(widget.subvoxel_spin_counts) == (1, 1, 16)
        assert not widget.rare_crusher_notice.isVisibleTo(widget)
        assert not widget.ideal_crusher_banner.isVisibleTo(widget)
        widget.set_spoiler_configuration("ideal", (1, 1, 1))

        kind, parameters, filename = widget._pulseq_export_spec()
        assert (kind, filename) == ("rare", "rare_2d.seq")
        assert widget._write_pulseq_path(tmp_path / "rare").name == "rare.seq"
        notebook = export_pulseq_generation_notebook(
            tmp_path / "rare.ipynb", kind, parameters, seq_filename=filename
        )
        code = "\n".join(
            cell.source for cell in nbformat.read(notebook, as_version=4).cells
        )
        assert "make_pulseq_rare" in code

        shape = (16, 16, 5)
        pd = np.zeros(shape)
        pd[4:12, 4:12, :] = 1.0
        phantom = Phantom(
            shape,
            (0.04, 0.04, 0.015),
            np.full(shape, 1.0),
            np.full(shape, 0.08),
            pd_map=pd,
        )
        result = widget.simulator.simulate_sequence(
            widget.program, phantom, simulation_timestep_s=20e-6
        )
        widget.phantom = phantom
        widget._finished(result, record_run=False)
        assert "2D |IFFT2|" in widget.reconstruction_info.text()
        image = np.abs(widget.acquisition.reconstruct(np.asarray(result.signal)))
        assert image.shape == (16, 16)
        # The 20 mm square is bright, the background (ghosts) stays low.
        inside = image[6:10, 6:10].mean()
        outside = np.concatenate([image[:2].ravel(), image[-2:].ravel()]).mean()
        assert outside < 0.25 * inside
    finally:
        widget.close()
        widget.deleteLater()
        qt_application.processEvents()
