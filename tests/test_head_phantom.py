from unittest.mock import MagicMock, patch

import numpy as np
import pytest
from PyQt5.QtWidgets import QApplication

from blochsimulator import BlochSimulator
from blochsimulator.head_phantom import (
    AIR,
    BRAIN_LABELS,
    CSF,
    GREY_MATTER,
    HEAD_TISSUE_COLORS,
    HEAD_TISSUE_LABELS,
    SUBCUTANEOUS_FAT,
    WHITE_MATTER,
    HeadPhantomConfig,
    HumanHeadPhantom,
    head_tissue_table,
    interpolate_field,
    is_head_phantom,
)
from blochsimulator.phantom_widget import PhantomCreatorWidget
from blochsimulator.sequence import ADCEvent, RFEvent, SequenceProgram
from blochsimulator.spectral_phantom import SpectralPhantom
from blochsimulator.ui.head_phantom_designer import HeadPhantomDesignerDialog
from blochsimulator.ui.phantom_designer import load_any_phantom

SMALL = dict(shape=(40, 40, 40), fov_m=(0.24, 0.24, 0.24))


@pytest.fixture(scope="module")
def head():
    return HeadPhantomConfig(**SMALL).build()


def test_field_interpolation_hits_table_and_follows_power_law():
    values = (1000.0, 1400.0, 2000.0)
    assert interpolate_field(values, 1.5) == pytest.approx(1000.0)
    assert interpolate_field(values, 3.0) == pytest.approx(1400.0)
    assert interpolate_field(values, 7.0) == pytest.approx(2000.0)
    assert 1000.0 < interpolate_field(values, 2.0) < 1400.0
    # Below 1.5 T the exponent is capped at 0.4.
    assert interpolate_field(values, 0.75) == pytest.approx(1000.0 * 0.5**0.4)
    assert interpolate_field((1000.0, 1200.0, 1300.0), 0.75) == pytest.approx(
        1000.0 * 0.5 ** np.log2(1.2)
    )


def test_tissue_table_orders_relaxation_and_keeps_t2_star_below_t2():
    for field in (0.5, 1.5, 3.0, 7.0, 9.4):
        table = head_tissue_table(field)
        for entry in table.values():
            assert 0 < entry["t2_star_s"] <= entry["t2_s"] <= entry["t1_s"]
        assert (
            table[CSF]["t1_s"]
            > table[GREY_MATTER]["t1_s"]
            > table[WHITE_MATTER]["t1_s"]
        )
    assert (
        head_tissue_table(7.0)[GREY_MATTER]["t1_s"]
        > head_tissue_table(1.5)[GREY_MATTER]["t1_s"]
    )


def test_anatomy_contains_the_main_head_tissues(head):
    labels = head.anatomy_labels
    assert labels.shape == head.shape and labels.dtype == np.uint8
    present = set(np.unique(labels).tolist())
    for label in (1, 2, 3, 4, 5, CSF, GREY_MATTER, WHITE_MATTER, AIR):
        assert label in present, HEAD_TISSUE_LABELS[label]
    assert len(HEAD_TISSUE_COLORS) == len(HEAD_TISSUE_LABELS)
    voxel_ml = np.prod(HeadPhantomConfig(**SMALL).voxel_size_mm) / 1e3
    brain_ml = np.isin(labels, BRAIN_LABELS).sum() * voxel_ml
    assert 900.0 < brain_ml < 1800.0
    # Nearly symmetric about the mid-sagittal plane (gyri are not mirrored).
    assert np.mean(labels == labels[::-1]) > 0.95


def test_species_and_relaxation_maps_follow_labels(head):
    names = [species.name for species in head.species]
    assert names[0] == "Water" and len(names) == 6
    labels = head.anatomy_labels
    table = head_tissue_table(3.0)
    t1_water, t2_water = head.species_relaxation_maps("Water")
    wm = labels == WHITE_MATTER
    assert np.allclose(t1_water[wm], table[WHITE_MATTER]["t1_s"])
    assert np.allclose(t2_water[wm], table[WHITE_MATTER]["t2_star_s"])
    assert np.allclose(head.concentration_maps["Water"][wm], 0.69)
    fat = sum(head.concentration_maps[name] for name in names if name.startswith("Fat"))
    assert np.allclose(fat[labels == SUBCUTANEOUS_FAT], 0.85)
    assert np.all(fat[wm] == 0)
    # Brain field after second-order shim: sub-ppm spread.
    brain = np.isin(labels, BRAIN_LABELS)
    assert np.std(head.b0_map_ppm[brain]) < 0.5
    assert np.all(head.b0_map_ppm[labels == 0] == 0)
    components = dict(head.to_component_phantoms())
    assert np.allclose(components["Water"].t1_map[wm], table[WHITE_MATTER]["t1_s"])


def test_t2_mode_metabolites_and_water_suppression():
    phantom = HeadPhantomConfig(
        **SMALL,
        transverse_decay="t2",
        include_water=False,
        include_metabolites=True,
        fat_model="single",
        susceptibility_b0=False,
        field_strength_t=7.0,
    ).build()
    names = [species.name for species in phantom.species]
    assert "Water" not in names and "NAA" in names and "Fat" not in names[:1]
    naa = phantom.get_species("NAA")
    assert naa.chemical_shift_ppm == pytest.approx(2.008 - 4.7)
    assert naa.t2_star == pytest.approx(naa.t2)
    labels = phantom.anatomy_labels
    gm = phantom.concentration_maps["NAA"][labels == GREY_MATTER]
    assert np.allclose(gm, 8.0 * 3 / 111_000.0)
    assert np.all(phantom.concentration_maps["NAA"][labels == CSF] == 0)
    assert phantom.b0_map_ppm is None


def test_config_validation():
    with pytest.raises(ValueError):
        HeadPhantomConfig(nucleus="C13")
    with pytest.raises(ValueError):
        HeadPhantomConfig(shape=(2, 64, 64))
    with pytest.raises(ValueError):
        HeadPhantomConfig(include_water=False, fat_model="none")
    config = HeadPhantomConfig(field_strength_t=1.5, shape=(32, 48, 64))
    assert HeadPhantomConfig.from_dict(config.to_dict()) == config


@pytest.mark.parametrize("suffix", [".npz", ".h5", ".nc"])
def test_head_phantom_round_trips_through_files(tmp_path, head, suffix):
    path = tmp_path / f"head{suffix}"
    head.save(path)
    loaded = load_any_phantom(path)
    assert isinstance(loaded, HumanHeadPhantom) and is_head_phantom(loaded)
    assert loaded.head_config == HeadPhantomConfig(**SMALL)
    for name in ("Water",):
        for a, b in zip(
            loaded.species_relaxation_maps(name), head.species_relaxation_maps(name)
        ):
            assert np.allclose(a, b)
    assert np.array_equal(loaded.anatomy_labels, head.anatomy_labels)
    assert np.allclose(loaded.b0_map_ppm, head.b0_map_ppm)
    plain = SpectralPhantom.load(path)
    assert HumanHeadPhantom.from_spectral_phantom(plain).anatomy_labels is not None


def test_fid_of_small_head_matches_component_sum():
    phantom = HeadPhantomConfig(
        shape=(12, 12, 12), fov_m=(0.24, 0.24, 0.24), susceptibility_b0=False
    ).build()
    program = SequenceProgram(
        events=(
            RFEvent(0.0, np.asarray([250.0]), 1e-3),
            ADCEvent(1.5e-3, 16, 200e-6),
        ),
        duration_s=5e-3,
    )
    simulator = BlochSimulator(use_parallel=False)
    result = simulator.simulate_spectral_sequence(program, phantom)
    components = [
        simulator.simulate_sequence(program, component)
        for _, component in phantom.to_component_phantoms()
    ]
    expected = sum(item.signal for item in components)
    assert np.all(np.isfinite(result.signal))
    assert np.max(np.abs(result.signal)) > 0
    assert np.allclose(result.signal, expected, rtol=1e-6, atol=1e-9)


def test_head_type_opens_nonblocking_editor_and_installs_result(head):
    app = QApplication.instance() or QApplication([])
    creator = PhantomCreatorWidget()
    creator.type_combo.setCurrentText(creator.HEAD_PHANTOM_TYPE)
    dialog = MagicMock()
    dialog.get_phantom.return_value = head
    with patch(
        "blochsimulator.phantom_widget.HeadPhantomDesignerDialog",
        return_value=dialog,
    ):
        creator.create_phantom()
    assert creator.current_phantom is None
    dialog.open.assert_called_once_with()
    dialog.accepted.connect.call_args.args[0]()
    assert creator.current_phantom is head
    assert creator.type_combo.currentText() == creator.HEAD_PHANTOM_TYPE
    assert not creator.edit_btn.isHidden()
    creator.close()
    app.processEvents()


def test_head_dialog_round_trips_config_and_previews():
    app = QApplication.instance() or QApplication([])
    config = HeadPhantomConfig(
        shape=(24, 24, 24), field_strength_t=7.0, fat_model="single", shim_order=1
    )
    dialog = HeadPhantomDesignerDialog(config=config)
    assert dialog.config() == config
    assert dialog.table.rowCount() > 20
    dialog.update_preview()
    assert isinstance(dialog.get_phantom(), HumanHeadPhantom)
    assert dialog.inspector.map_combo.currentText() == "Anatomy labels"
    dialog._accept()
    assert dialog.result() == dialog.Accepted
    dialog.close()
    app.processEvents()


def test_head_dialog_builds_preview_when_shown():
    app = QApplication.instance() or QApplication([])
    dialog = HeadPhantomDesignerDialog(config=HeadPhantomConfig(shape=(24, 24, 24)))
    assert dialog.get_phantom() is None
    dialog.show()
    app.processEvents()
    assert isinstance(dialog.get_phantom(), HumanHeadPhantom)
    assert dialog.inspector.map_combo.currentText() == "Anatomy labels"
    dialog.close()
    app.processEvents()
