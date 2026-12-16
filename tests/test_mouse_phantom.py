import numpy as np
import pytest
from PyQt5.QtCore import QPointF
from PyQt5.QtTest import QTest
from PyQt5.QtWidgets import QApplication, QGridLayout
from unittest.mock import MagicMock, patch

from blochsimulator import BlochSimulator
from blochsimulator.dynamic_phantom import DynamicSpectralPhantom
from blochsimulator.dynamic_phantom import PyruvateInflow, TimeCurve, VoxelWashout
from blochsimulator.mouse_phantom import (
    BLADDER_LABEL,
    PELVIS_LABELS,
    TISSUE_WATER_BY_LABEL,
    TISSUE_WATER_POOLS,
    URINARY_LUMEN_LABELS,
    Z_OMPD_C1_POOL,
    Z_OMPD_C5_POOL,
    MousePerfusionConfig,
    MousePerfusionPhantom,
    default_renal_excretion_s_inv,
    reference_mouse_vascular_graph,
)
from blochsimulator.phantom_polarization import rebase_phantom_polarization
from blochsimulator.phantom_widget import PhantomCreatorWidget
from blochsimulator.sequence import RFEvent, SequenceProgram
from blochsimulator.spectral_phantom import ChemicalSpecies
from blochsimulator.ui.phantom_designer import load_any_phantom
from blochsimulator.ui.mouse_phantom_designer import (
    MousePhantomDesignerDialog,
    MouseSlicePreviewWidget,
)


def test_reference_mouse_builds_anatomy_vessels_kidney_maps_and_conserves_dose():
    config = MousePerfusionConfig()
    phantom = config.build()

    assert isinstance(phantom, DynamicSpectralPhantom)
    assert phantom.shape == config.shape
    assert tuple(pool.name for pool in phantom.pools) == (
        "Pyruvate",
        "Lactate",
        "Alanine",
    )
    assert {2, 3, 4, 5, 6, 9, 10, 11} <= set(np.unique(phantom.anatomy_labels))
    assert np.allclose(
        phantom.kpl_map_s_inv[phantom.anatomy_labels == 2],
        config.left_cortex_kpl_s_inv,
    )
    assert np.allclose(
        phantom.kpl_map_s_inv[phantom.anatomy_labels == 5],
        config.right_medulla_kpl_s_inv,
    )
    assert np.allclose(
        phantom.ph_map[phantom.anatomy_labels == 3], config.left_medulla_ph
    )

    curve = phantom.pyruvate_inflow.rate_curve_s_inv
    delivered_mol = curve.integral(curve.times_s[0], curve.times_s[-1]) * (
        np.sum(phantom.pyruvate_inflow.delivery_map) * phantom.voxel_volume_m3
    )
    assert delivered_mol == pytest.approx(config.injection_amount_umol * 1e-6)
    assert phantom.metadata["transport_solver"] == "voxelwise_arrival_delay"
    assert phantom.metadata["ph_model"] == "ground_truth_map_only"
    assert np.allclose(
        phantom.kpa_map_s_inv[phantom.anatomy_labels == 6],
        config.liver_kpa_s_inv,
    )


def test_mouse_physical_size_is_independent_from_fov_and_old_configs_migrate():
    baseline = MousePerfusionConfig(
        shape=(48, 32, 96),
        fov_m=(0.045, 0.032, 0.105),
        mouse_size_m=(0.045, 0.032, 0.105),
    ).build()
    cropped = MousePerfusionConfig(
        shape=(48, 32, 96),
        fov_m=(0.045, 0.032, 0.080),
        mouse_size_m=(0.045, 0.032, 0.105),
    ).build()
    smaller_mouse = MousePerfusionConfig(
        shape=(48, 32, 96),
        fov_m=(0.045, 0.032, 0.105),
        mouse_size_m=(0.036, 0.026, 0.084),
    ).build()

    assert not np.array_equal(cropped.anatomy_labels, baseline.anatomy_labels)
    assert np.count_nonzero(cropped.anatomy_labels) > np.count_nonzero(
        baseline.anatomy_labels
    )
    assert np.count_nonzero(smaller_mouse.anatomy_labels) < np.count_nonzero(
        baseline.anatomy_labels
    )

    legacy_values = MousePerfusionConfig().to_dict()
    legacy_values.pop("mouse_size_m")
    legacy_values["fov_m"] = (0.050, 0.030, 0.090)
    restored = MousePerfusionConfig.from_dict(legacy_values)
    assert restored.mouse_size_m == pytest.approx((0.031, 0.0156, 0.10125))


def test_mouse_size_describes_visible_body_bounds():
    phantom = MousePerfusionConfig(
        shape=(48, 40, 96),
        fov_m=(0.032, 0.025, 0.075),
        mouse_size_m=(0.032, 0.025, 0.075),
    ).build()

    for axis in range(3):
        assert np.any(np.take(phantom.anatomy_labels, 0, axis=axis))
        assert np.any(np.take(phantom.anatomy_labels, -1, axis=axis))


def test_mouse_position_translates_anatomy_in_physical_coordinates():
    common = dict(
        shape=(64, 48, 96),
        fov_m=(0.080, 0.060, 0.140),
        mouse_size_m=(0.032, 0.025, 0.075),
    )
    centered = MousePerfusionConfig(**common).build()
    offset_m = np.asarray((0.010, -0.006, 0.018))
    shifted = MousePerfusionConfig(**common, mouse_offset_m=tuple(offset_m)).build()

    def physical_center(phantom):
        coordinates = tuple(
            (np.arange(count) + 0.5) / count * extent - 0.5 * extent
            for count, extent in zip(phantom.shape, phantom.fov)
        )
        mesh = np.meshgrid(*coordinates, indexing="ij")
        body = phantom.anatomy_labels > 0
        return np.asarray([np.mean(axis[body]) for axis in mesh])

    measured_translation = physical_center(shifted) - physical_center(centered)
    voxel_size = np.asarray(common["fov_m"]) / np.asarray(common["shape"])
    assert measured_translation == pytest.approx(offset_m, abs=max(voxel_size))


def test_spatial_bolus_preview_uses_arrival_map_and_breathing_is_periodic():
    config = MousePerfusionConfig(
        breathing_enabled=True,
        breathing_rate_hz=2.0,
        breathing_amplitude_mm=1.5,
    )
    phantom = config.build()

    source = phantom.bolus_rate_map(
        config.injection_start_s
        + config.circulation_delay_s
        + 0.45 * config.injection_duration_s
    )
    active = source > 0
    assert np.any(active)
    normalized_source = source[active] / phantom.pyruvate_inflow.delivery_map[active]
    assert np.ptp(normalized_source) > 0

    assert np.allclose(phantom.displacement_map_m(0.0), 0.0)
    quarter_period = 0.25 / config.breathing_rate_hz
    displacement = phantom.displacement_map_m(quarter_period)
    assert np.max(displacement[..., 2]) == pytest.approx(
        config.breathing_amplitude_mm * 1e-3,
        rel=2e-3,
    )
    assert np.allclose(displacement[..., :2], 0.0)
    assert np.allclose(
        phantom.displacement_map_m(1.0 / config.breathing_rate_hz),
        phantom.displacement_map_m(0.0),
        atol=1e-15,
    )


def _mouse_axial_position(config, z_index):
    """Return a voxel centre's z in units of the mouse half-length."""
    fov_z = config.fov_m[2]
    z_m = (z_index + 0.5) / config.shape[2] * fov_z - 0.5 * fov_z
    return (z_m - config.mouse_offset_m[2]) / (0.5 * config.mouse_size_m[2])


def test_bolus_enters_at_tail_vein_before_cardiopulmonary_circulation():
    config = MousePerfusionConfig(shape=(24, 16, 48))
    phantom = config.build()
    earliest = np.unravel_index(
        np.nanargmin(phantom.perfusion_arrival_time_s), phantom.shape
    )
    earliest_z = _mouse_axial_position(config, earliest[2])

    # The default mouse no longer fills the FOV, so measure along the body.
    assert earliest_z < -0.75
    assert phantom.anatomy_labels[earliest] == 10
    assert phantom.perfusion_arrival_time_s[earliest] == pytest.approx(
        config.injection_start_s
    )

    early_frame = phantom.injected_concentration_map(
        config.injection_start_s + 0.1 * config.injection_duration_s
    )
    maximum = np.unravel_index(np.argmax(early_frame), phantom.shape)
    assert _mouse_axial_position(config, maximum[2]) < -0.75


def test_mouse_phantom_round_trip_restores_editable_configuration(tmp_path):
    config = MousePerfusionConfig(
        name="Renal mouse",
        left_cortex_kpl_s_inv=0.123,
        right_medulla_ph=6.75,
        breathing_enabled=True,
        mouse_offset_m=(0.003, -0.002, 0.004),
    )
    phantom = config.build()
    path = tmp_path / "renal_mouse.npz"
    phantom.save(path)

    loaded = load_any_phantom(path)

    assert isinstance(loaded, MousePerfusionPhantom)
    assert loaded.config.left_cortex_kpl_s_inv == pytest.approx(0.123)
    assert loaded.config.right_medulla_ph == pytest.approx(6.75)
    assert loaded.config.breathing_enabled
    assert loaded.config.mouse_offset_m == pytest.approx((0.003, -0.002, 0.004))
    assert np.array_equal(loaded.anatomy_labels, phantom.anatomy_labels)
    assert np.array_equal(loaded.kpl_map_s_inv, phantom.kpl_map_s_inv)
    assert np.array_equal(loaded.kpa_map_s_inv, phantom.kpa_map_s_inv)
    assert np.allclose(
        loaded.pyruvate_inflow.arrival_delay_map_s,
        phantom.pyruvate_inflow.arrival_delay_map_s,
        equal_nan=True,
    )
    assert loaded.name == path.stem


@pytest.mark.parametrize("kernel", ["reference", "optimized"])
def test_dynamic_solver_applies_voxelwise_inflow_arrival_delays(kernel):
    shape = (2, 1, 1)
    zeros = np.zeros(shape)
    phantom = DynamicSpectralPhantom(
        shape=shape,
        fov=(0.02, 0.01, 0.01),
        pools=(
            ChemicalSpecies("Pyruvate", 0.0, 1e15, 1e15),
            ChemicalSpecies("Lactate", 12.0, 1e15, 1e15),
        ),
        initial_concentration_maps={"Pyruvate": zeros.copy(), "Lactate": zeros.copy()},
        initial_spin_density_maps={"Pyruvate": zeros.copy(), "Lactate": zeros.copy()},
        kpl_map_s_inv=zeros.copy(),
        pyruvate_inflow=PyruvateInflow(
            rate_curve_s_inv=TimeCurve(
                (0.0, 0.5), (1.0, 1.0), interpolation="step", outside="zero"
            ),
            delivery_map=np.ones(shape),
            polarization_curve=TimeCurve(
                (0.0, 0.5), (1.0, 1.0), interpolation="step", outside="hold"
            ),
            arrival_delay_map_s=np.asarray([0.0, 0.5]).reshape(shape),
            max_step_s=0.05,
        ),
        nucleus="C13",
    )

    result = BlochSimulator(
        use_parallel=False, dynamic_sequence_kernel=kernel
    ).simulate_dynamic_sequence(
        SequenceProgram((), duration_s=1.2),
        phantom,
        checkpoints_s=(0.25, 0.75, 1.2),
    )
    pyruvate = result.checkpoint_pool_magnetization[:, 0, :, 0, 0, 2]

    assert pyruvate[0, 0] == pytest.approx(0.25, abs=1e-12)
    assert pyruvate[0, 1] == pytest.approx(0.0, abs=1e-12)
    assert pyruvate[1, 0] == pytest.approx(0.5, abs=1e-12)
    assert pyruvate[1, 1] == pytest.approx(0.25, abs=1e-12)
    assert pyruvate[2] == pytest.approx((0.5, 0.5), abs=1e-12)
    assert result.metadata["spatial_inflow_arrival_delays"]


def test_reference_vascular_graph_is_directed_and_reaches_both_kidneys():
    graph = reference_mouse_vascular_graph()
    graph.validate()
    destinations = {edge.destination for edge in graph.edges}

    assert {"left_kidney", "right_kidney", "brain", "liver"} <= destinations
    assert any(edge.kind == "arterial" for edge in graph.edges)
    assert any(edge.kind == "venous" for edge in graph.edges)


@pytest.mark.parametrize(
    "compound, expected_first_pool",
    [
        ("pyruvate", "Pyruvate"),
        ("lactate", "Lactate"),
        ("z_ompd", "Z-OMPD C5"),
        ("contrast_agent", "Contrast agent"),
    ],
)
def test_injection_compound_presets_build_transportable_dynamic_pools(
    compound, expected_first_pool
):
    phantom = MousePerfusionConfig(
        shape=(24, 16, 48), injection_compound=compound
    ).build()

    assert phantom.pools[0].name == expected_first_pool
    assert phantom.metadata["injection_compound"] == compound
    assert np.any(phantom.pyruvate_inflow.delivery_map > 0)
    if compound != "pyruvate":
        assert not np.any(phantom.kpl_map_s_inv)


def test_injected_concentration_and_organ_curves_follow_delayed_bolus():
    config = MousePerfusionConfig(shape=(24, 16, 48))
    phantom = config.build()
    start, end = phantom.preview_time_bounds_s()
    times = np.linspace(start, end, 21)

    frames = [phantom.injected_concentration_map(time) for time in times]
    assert np.max(frames[0]) == pytest.approx(0.0)
    assert max(float(np.max(frame)) for frame in frames[1:]) > 0.0
    curves = phantom.organ_bolus_curves(times)
    assert set(curves) == {"Brain", "Heart", "Liver", "Kidneys", "Bladder"}
    assert all(values.shape == times.shape for values in curves.values())
    assert all(np.max(values) > 0 for values in curves.values())


def test_renal_excretion_moves_injected_dose_from_kidneys_to_bladder():
    # A filtration marker's excretion rate; pyruvate's default is far lower.
    config = MousePerfusionConfig(shape=(24, 16, 48), renal_excretion_s_inv=0.12)
    phantom = config.build()
    labels = phantom.anatomy_labels
    bladder = labels == 12
    ureters = np.isin(labels, (13, 14))
    pelvis = np.isin(labels, (15, 16))
    kidneys = np.isin(labels, (2, 3, 4, 5))
    assert np.any(bladder) and np.any(ureters) and np.any(pelvis)
    assert not np.any(phantom.pyruvate_inflow.delivery_map[bladder | ureters | pelvis])

    volume = phantom.voxel_volume_m3
    _, end = phantom.preview_time_bounds_s()
    early = phantom.injected_concentration_map(config.injection_start_s + 5.0)
    late = phantom.injected_concentration_map(end)
    assert np.sum(early[bladder]) == pytest.approx(0.0)
    assert np.sum(late[bladder]) * volume > 0.03 * config.injection_amount_umol * 1e-6
    assert np.sum(late[kidneys]) < 0.01 * np.sum(late[bladder])

    # Once the vascular bolus has passed, excreted tracer is conserved.
    totals = [
        np.sum(phantom.injected_concentration_map(time)) * volume
        for time in (end - 40.0, end - 20.0, end)
    ]
    renal_and_urinary = bladder | ureters | pelvis | kidneys
    excreted = [
        np.sum(phantom.injected_concentration_map(time)[renal_and_urinary])
        for time in (end - 20.0, end)
    ]
    assert excreted[1] * volume == pytest.approx(totals[2], rel=0.05)
    assert totals[1] == pytest.approx(totals[2], rel=0.02)

    bladder_voxel = tuple(np.argwhere(bladder)[0])
    pools = phantom.preview_pool_curves_at(bladder_voxel, np.array([end]))
    assert pools["Pyruvate"][-1] + pools["Lactate"][-1] == pytest.approx(
        late[bladder_voxel], rel=0.02
    )


def test_renal_excretion_can_be_disabled_and_legacy_configs_keep_it_off():
    config = MousePerfusionConfig(shape=(24, 16, 48), renal_excretion_s_inv=0.0)
    phantom = config.build()
    _, end = phantom.preview_time_bounds_s()
    frame = phantom.injected_concentration_map(end)
    assert not np.any(frame[np.isin(phantom.anatomy_labels, URINARY_LUMEN_LABELS)])

    legacy = MousePerfusionConfig().to_dict()
    del legacy["renal_excretion_s_inv"]
    assert MousePerfusionConfig.from_dict(legacy).renal_excretion_s_inv == 0.0
    with pytest.raises(ValueError, match="renal excretion"):
        MousePerfusionConfig(ureter_transit_s=-1.0).validate()


def test_renal_excretion_default_follows_the_injected_compound():
    # Pyruvate and lactate are reabsorbed in the proximal tubule, so only a
    # few percent of the filtered load reaches the urine; filtration markers
    # such as Z-OMPD are excreted completely.
    filtration = default_renal_excretion_s_inv("z_ompd")
    assert filtration == pytest.approx(0.12)
    for compound in ("pyruvate", "lactate"):
        rate = default_renal_excretion_s_inv(compound)
        assert rate == pytest.approx(0.02 * filtration)
        assert MousePerfusionConfig(
            injection_compound=compound
        ).renal_excretion_s_inv == pytest.approx(rate)
    assert MousePerfusionConfig(
        injection_compound="z_ompd"
    ).renal_excretion_s_inv == pytest.approx(filtration)
    # An explicit rate stays untouched, and a cleared one falls back to the
    # compound default.
    assert (
        MousePerfusionConfig(
            injection_compound="pyruvate", renal_excretion_s_inv=0.3
        ).renal_excretion_s_inv
        == 0.3
    )
    config = MousePerfusionConfig(injection_compound="z_ompd")
    config.renal_excretion_s_inv = None
    config.validate()
    assert config.renal_excretion_s_inv == pytest.approx(filtration)


def test_hyperpolarized_pyruvate_urine_stays_below_the_kidney_signal():
    """Reabsorbed pyruvate must not refill the urine late in a dynamic scan."""

    def pelvis_and_kidney_peaks(**overrides):
        phantom = MousePerfusionConfig(shape=(24, 16, 48), **overrides).build()
        times = np.linspace(0.0, 60.0, 61)
        kidney = tuple(np.argwhere(np.isin(phantom.anatomy_labels, (2, 3)))[0])
        pelvis = tuple(np.argwhere(phantom.anatomy_labels == 15)[0])
        return (
            max(phantom.preview_pool_curves_at(pelvis, times)["Pyruvate"]),
            max(phantom.preview_pool_curves_at(kidney, times)["Pyruvate"]),
        )

    urine, kidney_peak = pelvis_and_kidney_peaks()
    filtered, _ = pelvis_and_kidney_peaks(renal_excretion_s_inv=0.12)
    assert urine < 0.1 * kidney_peak
    assert urine < 0.05 * filtered


def test_renal_pelvis_sits_in_the_kidney_and_legacy_configs_omit_it():
    phantom = MousePerfusionConfig(shape=(24, 16, 48)).build()
    labels = phantom.anatomy_labels
    for side, (cortex, medulla) in (("left", (2, 3)), ("right", (4, 5))):
        pelvis = np.argwhere(labels == PELVIS_LABELS[side])
        assert pelvis.size
        kidney = np.argwhere(np.isin(labels, (cortex, medulla, PELVIS_LABELS[side])))
        # The pelvis lies on the medial (hilum) side of its kidney.
        assert abs(pelvis[:, 0].mean() - labels.shape[0] / 2) < abs(
            kidney[:, 0].mean() - labels.shape[0] / 2
        )
    assert np.all(phantom.ph_map[np.isin(labels, (15, 16))] == phantom.config.urine_ph)

    without = MousePerfusionConfig(
        shape=(24, 16, 48), renal_pelvis_enabled=False
    ).build()
    assert not np.any(np.isin(without.anatomy_labels, (15, 16)))
    assert "left_pelvis" not in without.voxel_washout.compartment_names or not np.any(
        without.voxel_washout.compartment_map
        == without.voxel_washout.compartment_names.index("left_pelvis")
    )
    legacy = MousePerfusionConfig().to_dict()
    del legacy["renal_pelvis_enabled"]
    assert MousePerfusionConfig.from_dict(legacy).renal_pelvis_enabled is False
    with pytest.raises(ValueError, match="renal excretion"):
        MousePerfusionConfig(renal_pelvis_transit_s=-1.0).validate()


def test_urinary_transport_through_pelvis_conserves_the_excreted_amount():
    from blochsimulator.mouse_phantom import _urinary_transport, _well_mixed_stage

    times = np.linspace(0.0, 200.0, 4001)
    excreted = np.exp(-0.5 * ((times - 10.0) / 3.0) ** 2)
    transport = _urinary_transport(times, excreted, 8.0, 5.0, pelvis_transit_s=4.0)
    total = sum(transport[name] for name in ("tubular", "pelvis", "ureter", "bladder"))
    cumulative = np.concatenate(
        ([0.0], np.cumsum(0.5 * (excreted[1:] + excreted[:-1]) * np.diff(times)))
    )
    np.testing.assert_allclose(total, cumulative, atol=1e-12)
    assert np.all(transport["pelvis"] >= -1e-12) and transport["pelvis"].max() > 0
    # The pelvis delays urine on its way into the ureter.
    assert np.argmax(transport["ureter_inflow"]) > np.argmax(transport["pelvis_inflow"])
    assert transport["bladder"][-1] == pytest.approx(cumulative[-1], rel=1e-3)

    # Uniform grids use a recursive filter; it matches the stepwise update of
    # the same piecewise-linear inflow on an uneven grid.
    uneven = np.sort(np.concatenate((times, [3.31, 7.12, 150.23])))
    inflow = np.interp(uneven, times, excreted)
    amount, outflow = _well_mixed_stage(uneven, inflow, 4.0, 0.05)
    fast, _ = _well_mixed_stage(times, excreted, 4.0, 0.05)
    np.testing.assert_allclose(amount[np.isin(uneven, times)], fast, atol=1e-12)
    np.testing.assert_allclose(outflow, amount / 4.0)
    passed, through = _well_mixed_stage(times, excreted, 0.0)
    assert not np.any(passed) and np.array_equal(through, excreted)


def test_zero_transit_urinary_stage_holds_no_solver_source():
    phantom = _fast_renal_config(renal_pelvis_transit_s=0.0).build()
    washout = phantom.voxel_washout
    labels = phantom.anatomy_labels
    index = washout.compartment_names.index("left_pelvis")
    assert np.all(washout.concentration_rates[index] == 0.0)
    assert np.all(washout.magnetization_rates[index] == 0.0)
    assert np.all(washout.loss_map_s_inv[labels == 15] == 0.0)
    assert np.any(
        washout.concentration_rates[washout.compartment_names.index("bladder")]
    )


def _fast_renal_config(**overrides):
    values = dict(
        shape=(24, 16, 48),
        renal_tubular_transit_s=4.0,
        ureter_transit_s=3.0,
        renal_pelvis_transit_s=2.0,
        renal_excretion_s_inv=0.3,
    )
    values.update(overrides)
    return MousePerfusionConfig(**values)


def _urinary_masks(phantom):
    labels = phantom.anatomy_labels
    return {
        "left_pelvis": labels == 15,
        "left_ureter": labels == 13,
        "right_pelvis": labels == 16,
        "right_ureter": labels == 14,
        "bladder": labels == 12,
    }


def test_mouse_phantom_builds_solver_washout_with_urinary_sources():
    phantom = _fast_renal_config().build()
    washout = phantom.voxel_washout
    labels = phantom.anatomy_labels

    assert washout is not None and washout.has_sources
    assert washout.compartment_names == tuple(_urinary_masks(phantom))
    assert np.all(washout.loss_map_s_inv[labels == 0] == 0.0)
    assert np.allclose(
        washout.loss_map_s_inv[np.isin(labels, (2, 3, 4, 5))],
        phantom._renal_loss_s_inv,
    )
    assert np.allclose(washout.loss_map_s_inv[np.isin(labels, (13, 14))], 1 / 3.0)
    assert np.allclose(washout.loss_map_s_inv[np.isin(labels, (15, 16))], 1 / 2.0)
    assert np.all(washout.loss_map_s_inv[labels == 12] == 0.0)
    for index, mask in enumerate(_urinary_masks(phantom).values()):
        assert np.all(washout.compartment_map[mask] == index)
    assert np.all(phantom.mask[labels == 12])
    assert (
        phantom.metadata["renal_excretion_model"]
        == "solver_first_order_washout_with_urinary_compartment_sources"
    )

    disabled = _fast_renal_config(renal_excretion_s_inv=0.0).build()
    assert not disabled.voxel_washout.has_sources
    assert np.allclose(
        disabled.voxel_washout.loss_map_s_inv[labels == 2],
        disabled.config.tissue_clearance_s_inv,
    )


@pytest.mark.parametrize("kernel", ["reference", "optimized"])
def test_mouse_solver_excretion_matches_preview_urinary_amounts(kernel):
    # With unit injection polarization Mz equals the concentration, so the
    # solver's urinary magnetization integrates to the preview's amounts.
    phantom = _fast_renal_config(injection_polarization=1.0).build()
    checkpoints = (10.0, 20.0)
    result = BlochSimulator(
        use_parallel=False, dynamic_sequence_kernel=kernel
    ).simulate_dynamic_sequence(
        SequenceProgram((), duration_s=20.0),
        phantom,
        checkpoints_s=checkpoints,
    )
    mz = result.checkpoint_pool_magnetization[..., 2]
    lookup = phantom._urinary_pool_lookup()
    volume = phantom.voxel_volume_m3

    for index, time_s in enumerate(checkpoints):
        for name, mask in _urinary_masks(phantom).items():
            for pool_index, pool in enumerate(phantom.pools):
                expected = np.interp(time_s, lookup["times_s"], lookup[name][pool.name])
                solved = np.sum(mz[index, pool_index][mask]) * volume
                assert solved == pytest.approx(expected, rel=2e-3, abs=1e-14)
    assert np.sum(mz[-1, 0][phantom.anatomy_labels == 12]) > 0
    assert (
        result.metadata["voxel_washout_model"]
        == "strang_split_first_order_loss_with_compartment_sources"
    )


def test_urinary_hyperpolarization_relaxes_with_t1_during_transit():
    config = MousePerfusionConfig(shape=(24, 16, 48), injection_compound="lactate")
    phantom = config.build()
    lookup = phantom._urinary_pool_lookup()
    times = lookup["times_s"]
    pool = phantom.pools[0]
    rates = lookup["rates"]["bladder"]
    concentration = rates["concentration"][pool.name]
    excess = rates["magnetization"][pool.name] - concentration

    ratio = np.trapezoid(excess, times) / (
        (config.injection_polarization - 1.0) * np.trapezoid(concentration, times)
    )
    r1 = 1.0 / pool.t1
    loss = phantom._renal_loss_s_inv
    tubular = config.renal_tubular_transit_s
    # Kidney residence, uniform tubular transit in [0.5, 1.5] x mean, and the
    # well-mixed renal pelvis and ureter each attenuate the excess
    # magnetization.
    expected = (
        loss
        / (loss + r1)
        * (np.exp(-0.5 * r1 * tubular) - np.exp(-1.5 * r1 * tubular))
        / (r1 * tubular)
        / (1.0 + r1 * config.renal_pelvis_transit_s)
        / (1.0 + r1 * config.ureter_transit_s)
    )
    assert ratio == pytest.approx(expected, rel=1e-3)
    assert ratio < np.exp(-r1 * tubular) < 1.0


def test_mouse_solver_bladder_signal_is_t1_attenuated_and_kernels_agree():
    config = _fast_renal_config()
    phantom = config.build()
    raster = 20e-6
    events = tuple(
        RFEvent(time_s, np.full(10, 20.0 + 0.0j), raster)
        for time_s in np.arange(1.0, 12.0, 2.0)
    )
    program = SequenceProgram(events, duration_s=12.0)
    runs = {
        "reference": ("reference", {}),
        "optimized": ("optimized", {}),
        "native_serial": ("native_serial", {}),
        "native_parallel": ("native_parallel", {}),
    }
    results = {
        name: BlochSimulator(
            use_parallel=kernel == "native_parallel", num_threads=2
        ).simulate_dynamic_sequence(
            program,
            phantom,
            sequence_kernel=kernel,
            checkpoints_s=(6.0, 11.01, 12.0),
            **options,
        )
        for name, (kernel, options) in runs.items()
    }
    reference = results["reference"].checkpoint_pool_magnetization
    for name in tuple(runs)[1:]:
        assert np.allclose(
            results[name].checkpoint_pool_magnetization,
            reference,
            rtol=1e-9,
            atol=1e-12 * np.max(np.abs(reference)),
        )
    # The native kernels apply the washout themselves instead of falling back.
    for name in ("native_serial", "native_parallel"):
        native = results[name].metadata
        assert native["dynamic_kernel_path"] == runs[name][0]
        assert native["sequence_kernel"] == "production"
        assert native["native_fallback_reason"] is None
        assert native["native_spin_major_enabled"] is True
        assert native["native_spin_major_fallback_reason"] is None

    # No RF reaches the lumen in this check: compare the bladder against the
    # source convolution with T1 relaxation toward the thermal level.
    free = BlochSimulator(
        use_parallel=False, dynamic_sequence_kernel="optimized"
    ).simulate_dynamic_sequence(
        SequenceProgram((), duration_s=12.0), phantom, checkpoints_s=(12.0,)
    )
    bladder = phantom.anatomy_labels == 12
    volume = phantom.voxel_volume_m3
    lookup = phantom._urinary_pool_lookup()
    times = lookup["times_s"]
    window = times <= 12.0
    pool = phantom.pools[0]
    rates = lookup["rates"]["bladder"]
    concentration = rates["concentration"][pool.name][window]
    excess = rates["magnetization"][pool.name][window] - concentration
    decay = np.exp(-(12.0 - times[window]) / pool.t1)
    amount = np.trapezoid(concentration, times[window])
    expected = amount + np.trapezoid(excess * decay, times[window])
    solved = np.sum(free.checkpoint_pool_magnetization[0, 0, ..., 2][bladder]) * volume
    assert solved == pytest.approx(expected, rel=5e-3)
    hyperpolarized = config.injection_polarization * amount
    assert solved < 0.8 * hyperpolarized


@pytest.mark.parametrize("kernel", ["optimized", "native_serial"])
def test_urinary_sources_are_exact_without_interval_boundaries_at_knots(
    kernel, monkeypatch
):
    # Source knots do not split the sequence intervals; the compartment gains
    # integrate across them, including the ureter outflow of entering spins.
    phantom = _fast_renal_config().build()
    events = tuple(
        RFEvent(time_s, np.full(10, 20.0 + 0.0j), 20e-6)
        for time_s in np.arange(1.0, 12.0, 3.0)
    )
    program = SequenceProgram(events, duration_s=12.0)

    def simulate():
        return BlochSimulator(
            use_parallel=False, dynamic_sequence_kernel=kernel
        ).simulate_dynamic_sequence(program, phantom, checkpoints_s=(12.0,))

    coarse = simulate()
    breakpoints = DynamicSpectralPhantom.dynamic_breakpoints_s
    monkeypatch.setattr(
        DynamicSpectralPhantom,
        "dynamic_breakpoints_s",
        lambda self, duration: tuple(
            sorted(set(breakpoints(self, duration)) | set(np.arange(0.0, 12.0, 0.01)))
        ),
    )
    fine = simulate()

    # Only the injection curve, which ends before 3 s, sets phantom knots.
    assert max(breakpoints(phantom, 12.0)) < 3.0
    urinary = phantom.voxel_washout.source_mask
    expected = fine.checkpoint_pool_magnetization[0, ..., 2][:, urinary]
    solved = coarse.checkpoint_pool_magnetization[0, ..., 2][:, urinary]
    assert np.max(np.abs(expected)) > 0
    assert np.allclose(solved, expected, rtol=1e-10, atol=1e-12 * np.max(expected))


@pytest.mark.parametrize("suffix", [".npz", ".h5", ".nc"])
def test_mouse_voxel_washout_round_trips_through_saved_phantoms(tmp_path, suffix):
    phantom = _fast_renal_config().build()
    path = tmp_path / f"washout{suffix}"
    phantom.save(path)
    loaded = (
        load_any_phantom(path)
        if suffix == ".npz"
        else DynamicSpectralPhantom.load(path)
    )

    original = phantom.voxel_washout
    restored = loaded.voxel_washout
    assert restored is not None
    assert restored.compartment_names == original.compartment_names
    for name in (
        "loss_map_s_inv",
        "compartment_map",
        "times_s",
        "concentration_rates",
        "magnetization_rates",
    ):
        assert np.array_equal(getattr(restored, name), getattr(original, name))


def test_voxel_washout_validation_rejects_inconsistent_sources():
    shape = (2, 1, 1)
    loss = np.zeros(shape)
    compartments = np.asarray([-1, 0], dtype=np.int32).reshape(shape)
    rates = np.zeros((1, 1, 2))
    valid = dict(
        loss_map_s_inv=loss,
        compartment_map=compartments,
        times_s=np.asarray([0.0, 1.0]),
        concentration_rates=rates,
        magnetization_rates=rates,
        compartment_names=("lumen",),
    )
    VoxelWashout(**valid).validate(shape, 1)
    for update in (
        {"loss_map_s_inv": np.full(shape, -1.0)},
        {"times_s": np.asarray([1.0, 0.0])},
        {"compartment_map": np.full(shape, 1, dtype=np.int32)},
        {"magnetization_rates": np.full((1, 1, 2), np.nan)},
        {"compartment_names": ("a", "b")},
    ):
        with pytest.raises(ValueError):
            VoxelWashout(**{**valid, **update}).validate(shape, 1)


def test_voxel_preview_curves_include_configured_conversion_products():
    phantom = MousePerfusionConfig(shape=(24, 16, 48)).build()
    start, end = phantom.preview_time_bounds_s()
    times = np.linspace(start, end, 400)
    renal_voxel = tuple(np.argwhere(phantom.anatomy_labels == 2)[0])
    liver_voxel = tuple(np.argwhere(phantom.anatomy_labels == 6)[0])

    renal = phantom.preview_pool_curves_at(renal_voxel, times)
    liver = phantom.preview_pool_curves_at(liver_voxel, times)

    assert np.max(renal["Pyruvate"]) > 0
    assert np.max(renal["Lactate"]) > 0
    assert np.max(renal["Alanine"]) == pytest.approx(0.0)
    assert np.max(liver["Alanine"]) > 0


def test_heart_and_brain_have_literature_kinetics_and_legacy_configs_keep_them_off():
    config = MousePerfusionConfig(shape=(24, 16, 48))
    phantom = config.build()
    labels = phantom.anatomy_labels
    heart = labels == 8
    brain = labels == 11
    np.testing.assert_allclose(phantom.kpl_map_s_inv[heart], config.heart_kpl_s_inv)
    np.testing.assert_allclose(phantom.kpa_map_s_inv[heart], config.heart_kpa_s_inv)
    np.testing.assert_allclose(phantom.kpl_map_s_inv[brain], config.brain_kpl_s_inv)
    delivery = phantom.pyruvate_inflow.delivery_map
    background = labels == 1
    assert np.mean(delivery[heart]) > np.mean(delivery[brain])
    assert np.mean(delivery[heart]) > np.mean(delivery[background])

    start, end = phantom.preview_time_bounds_s()
    times = np.linspace(start, end, 300)
    heart_curves = phantom.preview_pool_curves_at(tuple(np.argwhere(heart)[0]), times)
    assert np.max(heart_curves["Lactate"]) > 0
    assert np.max(heart_curves["Alanine"]) > 0

    legacy = config.to_dict()
    for key in (
        "heart_perfusion_weight",
        "heart_kpl_s_inv",
        "heart_kpa_s_inv",
        "brain_kpl_s_inv",
        "brain_kpa_s_inv",
    ):
        del legacy[key]
    restored = MousePerfusionConfig.from_dict(legacy)
    assert restored.heart_perfusion_weight == restored.background_perfusion_weight
    assert restored.heart_kpl_s_inv == restored.brain_kpl_s_inv == 0.0
    with pytest.raises(ValueError, match="kPL and kPA"):
        MousePerfusionConfig(brain_kpl_s_inv=-0.1).validate()


@pytest.mark.parametrize("kernel", ["reference", "optimized"])
def test_mouse_sequence_solver_converts_pyruvate_to_alanine_in_liver(kernel):
    phantom = MousePerfusionConfig(shape=(24, 16, 48)).build()
    result = BlochSimulator(
        use_parallel=False, dynamic_sequence_kernel=kernel
    ).simulate_dynamic_sequence(
        SequenceProgram((), duration_s=3.0),
        phantom,
        checkpoints_s=(3.0,),
    )

    alanine = result.checkpoint_pool_magnetization[0, 2, ..., 2]
    liver = phantom.anatomy_labels == 6
    converting = phantom.kpa_map_s_inv > 0
    assert np.max(alanine[liver]) > 0
    assert np.allclose(alanine[~converting], 0.0, atol=1e-12)
    assert result.metadata["additional_product_conversion"]


def test_mouse_type_opens_nonblocking_editor_and_installs_result():
    app = QApplication.instance() or QApplication([])
    creator = PhantomCreatorWidget()
    creator.type_combo.setCurrentText(creator.MOUSE_PERFUSION_TYPE)
    phantom = MousePerfusionConfig(shape=(24, 16, 48)).build()
    dialog = MagicMock()
    dialog.get_phantom.return_value = phantom
    dialog.field_strength = MagicMock()

    with patch(
        "blochsimulator.phantom_widget.MousePhantomDesignerDialog",
        return_value=dialog,
    ):
        creator.create_phantom()

    assert creator.current_phantom is None
    assert creator._retained_mouse_designer_dialogs == [dialog]
    dialog.open.assert_called_once_with()
    dialog.accepted.connect.call_args.args[0]()
    assert creator.current_phantom is phantom
    assert creator.type_combo.currentText() == creator.MOUSE_PERFUSION_TYPE
    assert not creator.edit_btn.isHidden()
    creator.close()
    app.processEvents()


def test_mouse_designer_excretion_follows_the_compound_unless_edited():
    app = QApplication.instance() or QApplication([])
    dialog = MousePhantomDesignerDialog(config=MousePerfusionConfig(shape=(24, 16, 48)))

    assert dialog.renal_excretion.value() == pytest.approx(
        default_renal_excretion_s_inv("pyruvate")
    )
    dialog.injection_compound.setCurrentIndex(
        dialog.injection_compound.findData("z_ompd")
    )
    assert dialog.renal_excretion.value() == pytest.approx(
        default_renal_excretion_s_inv("z_ompd")
    )
    # A rate the user typed survives the next compound change.
    dialog.renal_excretion.setValue(0.05)
    dialog.injection_compound.setCurrentIndex(
        dialog.injection_compound.findData("lactate")
    )
    assert dialog.renal_excretion.value() == pytest.approx(0.05)

    dialog.close()
    app.processEvents()


def test_mouse_designer_exposes_animation_curves_and_hd_anatomy_controls():
    app = QApplication.instance() or QApplication([])
    dialog = MousePhantomDesignerDialog(config=MousePerfusionConfig(shape=(24, 16, 48)))

    tabs = [dialog.tabs.tabText(index) for index in range(dialog.tabs.count())]
    assert "Anatomy" in tabs
    assert "Injected perfusion" in tabs
    assert "Anatomy + perfusion" in tabs
    assert dialog.anatomy_resolution.findData("hd") >= 0
    assert dialog.anatomy_resolution.currentData() == "hd"
    assert dialog.combined_anatomy_resolution.currentData() == "hd"
    assert dialog.animation_speed.value() == pytest.approx(0.5)
    assert dialog.perfusion_animation_speed.value() == pytest.approx(0.5)
    assert "alpha" in dialog.bolus_alpha.toolTip()
    assert "beta" in dialog.bolus_beta.toolTip()
    assert [spin.value() for spin in dialog.mouse_size_spins] == pytest.approx(
        [28.0, 28.0, 90.0]
    )
    assert [spin.value() for spin in dialog.mouse_offset_spins] == pytest.approx(
        [0.0, 0.0, 0.0]
    )
    for spins in (
        dialog.matrix_spins,
        dialog.fov_spins,
        dialog.mouse_size_spins,
        dialog.mouse_offset_spins,
    ):
        layout = spins[0].parentWidget().layout()
        assert isinstance(layout, QGridLayout)
        for axis, spin in enumerate(spins):
            assert layout.getItemPosition(layout.indexOf(spin)) == (
                0,
                2 * axis + 1,
                1,
                1,
            )
    assert dialog.animation_time.value() < dialog.config.injection_start_s
    dialog.anatomy_resolution.setCurrentIndex(dialog.anatomy_resolution.findData("hd"))
    assert dialog.anatomy_preview.items[0][0].image.shape == (16 * 8, 24 * 8)
    axial_item = dialog.anatomy_preview.items[0][0]
    assert axial_item.transform().m11() * axial_item.image.shape[0] == pytest.approx(
        dialog.config.fov_m[1]
    )
    assert axial_item.transform().m22() * axial_item.image.shape[1] == pytest.approx(
        dialog.config.fov_m[0]
    )
    dialog.perfusion_animation_slider.setValue(400)
    assert dialog.animation_slider.value() == 400
    dialog._animation_slider_changed(500)
    assert dialog.perfusion_preview.perfusion.max() > 0
    assert dialog.organ_curve_plot.listDataItems()
    assert dialog._selected_voxel is not None
    assert "Voxel" in dialog.voxel_spectrum_label.text()

    axial_image = dialog.combined_preview.items[0][0]
    axial_image.clicked.emit(
        float(axial_image.image.shape[0] / 2),
        float(axial_image.image.shape[1] / 2),
    )
    assert "Voxel" in dialog.voxel_spectrum_label.text()

    dialog.animation_time.setValue(3.0)
    combined_anatomy = dialog.combined_preview.items[0][0].image
    combined_perfusion = dialog.combined_preview.items[0][1].image
    assert combined_perfusion.shape == combined_anatomy.shape
    assert np.max(combined_perfusion) > 0

    renal_voxel = tuple(np.argwhere(dialog.phantom.anatomy_labels == 2)[0])
    dialog._voxel_selected(renal_voxel)
    spectrum_times, spectrum_curves = dialog._voxel_pool_curves
    peak_index = int(np.argmax(spectrum_curves["Lactate"]))
    dialog.animation_time.setValue(float(spectrum_times[peak_index]))
    assert "Lactate" in dialog.voxel_spectrum_label.text()
    assert len(dialog.voxel_spectrum_plot.listDataItems()) >= 2

    dialog.injection_concentration.setValue(10.0)
    dialog.injection_volume.setValue(50.0)
    assert dialog._live_preview_timer.isActive()
    assert "0.5 µmol" in dialog.injection_dose_label.text()
    QTest.qWait(400)
    assert dialog.phantom.config.injection_amount_umol == pytest.approx(0.5)

    dialog.relaxation_spins["injected"][2].setValue(15.0)
    dialog.transverse_decay.setCurrentIndex(dialog.transverse_decay.findData("t2"))
    QTest.qWait(400)
    config = dialog.phantom.config
    assert config.injected_t2_star_s == pytest.approx(0.015)
    assert config.transverse_decay == "t2"
    assert dialog.relaxation_spins["metabolite"][0].isEnabled()

    dialog.close()
    app.processEvents()


def test_mouse_slice_preview_preserves_voxel_marker_when_perfusion_is_rendered():
    preview = MouseSlicePreviewWidget(show_anatomy=False)
    shape = (24, 16, 48)
    preview.set_anatomy(np.ones(shape, dtype=np.uint8))
    preview.set_selected_voxel((12, 8, 24))

    preview.set_perfusion(np.ones(shape, dtype=float))

    for marker in preview.selection_items:
        assert marker.data["x"].shape == (1,)
        assert marker.data["y"].shape == (1,)

    preview.close()


def test_mouse_slice_preview_scrolls_slices_and_follows_clicked_voxel():
    app = QApplication.instance() or QApplication([])
    preview = MouseSlicePreviewWidget(show_anatomy=True)
    shape = (6, 5, 8)
    labels = np.zeros(shape, dtype=np.uint8)
    labels[:] = (np.arange(shape[2]) % 12 + 1)[None, None, :]
    preview.set_anatomy(labels)
    assert preview.slice_indices == [4, 2, 3]
    assert [slider.maximum() for slider in preview.slice_sliders] == [7, 4, 5]

    preview.set_slice_index(0, 6)
    assert np.all(preview.items[0][0].image == labels[:, :, 6].T)
    assert preview._voxel_for_image_position(0, 1.5, 2.5) == (2, 1, 6)
    preview._image_clicked(0, 1.5, 2.5)
    assert preview.slice_indices == [6, 1, 2]
    assert np.all(preview.items[2][0].image == labels[2, :, :].T)

    # A full-mouse display extent larger than the FOV scrolls past the
    # simulated slices; those slices map to no voxel.
    preview.set_display_geometry((6e-3, 5e-3, 8e-3), (6e-3, 5e-3, 12e-3))
    assert preview.slice_sliders[0].minimum() == -2
    assert preview.slice_sliders[0].maximum() == 9
    preview.set_slice_index(0, -1)
    assert "outside FOV" in preview.slice_labels[0].text()
    assert preview.slice_position_m(0) == pytest.approx(-4.5e-3)
    assert preview._voxel_for_image_position(0, 1.5, 2.5) is None
    assert not np.any(preview.items[0][1].image)

    preview.set_slice_index(0, 3)
    preview.resize(900, 360)
    preview.show()
    app.processEvents()
    axial = preview.items[0][0]
    scene = axial.mapToScene(QPointF(1.5, 2.5))
    assert preview.hover_target(scene) == (4, (2, 1, 3))
    preview._mouse_moved(scene)
    assert preview._hover_timer.isActive()
    preview._show_hover()
    assert preview.hover_popup.isVisible()
    assert "Right kidney cortex" in preview.hover_popup.label.text()
    preview.hide()
    assert not preview.hover_popup.isVisible()
    preview.close()


def test_mouse_designer_hover_shows_tissue_properties_and_nephron_controls():
    app = QApplication.instance() or QApplication([])
    dialog = MousePhantomDesignerDialog(
        config=MousePerfusionConfig(
            shape=(24, 16, 48), injection_compound="z_ompd", renal_ph_model="nephron"
        )
    )
    assert dialog.renal_ph_model.currentData() == "nephron"
    assert not dialog.ph_spins["left_medulla"].isEnabled()
    assert dialog.nephron_ph_spins["distal_tubule"].isEnabled()
    dialog.nephron_ph_spins["distal_tubule"].setValue(6.1)
    config = dialog._read_config()
    assert config.renal_ph_model == "nephron"
    assert config.distal_tubule_ph == pytest.approx(6.1)

    phantom = dialog.phantom
    medulla = tuple(int(v) for v in np.argwhere(phantom.anatomy_labels == 3)[0])
    info = dialog._anatomy_hover_info(3, medulla)
    assert "Left kidney medulla" in info["text"]
    assert f"pH {phantom.ph_map[medulla]:.2f}" in info["text"]
    assert "Nephron region" in info["text"]
    assert "distal tubule and urine" in info["text"]
    assert "Renal excretion" in info["text"]
    names = {name for name, *_ in info["curves"]}
    assert "Z-OMPD C5 distal tubule and urine" in names
    assert info["unit"] == "mM"
    assert "Outside the simulated FOV" in dialog._anatomy_hover_info(1, None)["text"]
    ureter = tuple(int(v) for v in np.argwhere(phantom.anatomy_labels == 13)[0])
    ureter_text = dialog._anatomy_hover_info(13, ureter)["text"]
    assert "Ureter transit" in ureter_text
    assert "Perfusion weight" not in ureter_text

    # The HD anatomy slice follows the slider of the Anatomy tab.
    preview = dialog.anatomy_preview
    preview.set_slice_index(1, 2)
    assert preview.items[1][0].image.shape == (48, 24)
    preview._refine_slices()
    assert preview.items[1][0].image.shape == (48 * 8, 24 * 8)

    # Voxel spectra centre each pool on its pH-dependent shift.
    from blochsimulator.mouse_phantom import z_ompd_shift_ppm

    distal = dialog._absolute_shift_ppm("Z-OMPD C5 distal tubule and urine", medulla)
    assert distal == pytest.approx(
        z_ompd_shift_ppm("C5", phantom.config.distal_tubule_ph)
    )
    dialog.close()
    app.processEvents()


def _small_z_ompd_config(**overrides):
    values = dict(injection_compound="z_ompd", shape=(16, 12, 32))
    values.update(overrides)
    return MousePerfusionConfig(**values)


def test_z_ompd_shifts_follow_grashei_titration_per_voxel():
    from blochsimulator.mouse_phantom import z_ompd_shift_ppm

    config = _small_z_ompd_config()
    phantom = config.build()
    c5, c1 = phantom.pools
    reference = config.spectral_reference_ppm

    # Grashei et al.: C5 and C1 at pH 7.4 relative to 163.5 ppm urea.
    assert c5.chemical_shift_ppm + reference == pytest.approx(178.874, abs=1e-3)
    assert c1.chemical_shift_ppm + reference == pytest.approx(171.584, abs=1e-3)
    assert z_ompd_shift_ppm("C5", 6.545) == pytest.approx(163.5 + 12.4801 + 1.64875)
    assert phantom.pyruvate_inflow.colabelled_pools == (c1.name,)
    assert phantom.metadata["ph_model"] == "z_ompd_grashei_titration_shift_maps"

    labels = phantom.anatomy_labels
    for label, ph in (
        (2, config.left_cortex_ph),
        (3, config.left_medulla_ph),
        (12, config.urine_ph),
    ):
        mask = labels == label
        assert np.allclose(phantom.ph_map[mask], ph)
        absolute_c5 = (
            c5.chemical_shift_ppm
            + reference
            + phantom.chemical_shift_maps_ppm[c5.name][mask]
        )
        absolute_c1 = (
            c1.chemical_shift_ppm
            + reference
            + phantom.chemical_shift_maps_ppm[c1.name][mask]
        )
        assert np.allclose(absolute_c5, z_ompd_shift_ppm("C5", ph))
        assert np.allclose(absolute_c1, z_ompd_shift_ppm("C1", ph))
    assert np.allclose(phantom.ph_map[phantom.arterial_mask], config.blood_ph)
    cortex = phantom.chemical_shift_maps_ppm[c5.name][labels == 2].mean()
    medulla = phantom.chemical_shift_maps_ppm[c5.name][labels == 3].mean()
    assert cortex - medulla == pytest.approx(0.566, abs=0.01)


def test_z_ompd_c1_receives_the_same_inflow_as_c5():
    phantom = _small_z_ompd_config(shape=(8, 8, 16)).build()
    result = BlochSimulator(use_parallel=False).simulate_dynamic_sequence(
        SequenceProgram((), duration_s=6.0),
        phantom,
        checkpoints_s=(3.0, 6.0),
    )
    c5 = result.checkpoint_pool_magnetization[:, 0, ..., 2]
    c1 = result.checkpoint_pool_magnetization[:, 1, ..., 2]
    assert np.max(c5) > 0
    np.testing.assert_allclose(c1, c5, rtol=1e-10, atol=1e-15)


def test_z_ompd_c1_follows_c5_through_renal_excretion():
    phantom = _small_z_ompd_config(
        renal_tubular_transit_s=2.0,
        ureter_transit_s=2.0,
        renal_excretion_s_inv=0.5,
    ).build()
    lookup = phantom._urinary_pool_lookup()
    for compartment in ("bladder", "left_ureter", "right_ureter"):
        np.testing.assert_allclose(
            lookup[compartment][Z_OMPD_C1_POOL], lookup[compartment][Z_OMPD_C5_POOL]
        )
    assert lookup["bladder"][Z_OMPD_C1_POOL][-1] > 0
    result = BlochSimulator(use_parallel=False).simulate_dynamic_sequence(
        SequenceProgram((), duration_s=20.0),
        phantom,
        checkpoints_s=(20.0,),
    )
    c5 = result.checkpoint_pool_magnetization[:, 0, ..., 2]
    c1 = result.checkpoint_pool_magnetization[:, 1, ..., 2]
    bladder = phantom.anatomy_labels == BLADDER_LABEL
    assert np.max(c5[:, bladder]) > 0
    np.testing.assert_allclose(c1, c5, rtol=1e-10, atol=1e-15)


def test_legacy_z_ompd_phantom_gains_titration_model_on_reload():
    config = _small_z_ompd_config()
    legacy = config.build()
    legacy.pools = (
        ChemicalSpecies("Z-OMPD C5", 3.0, 25.0, 0.3, t2_star=0.3),
        ChemicalSpecies("Z-OMPD C1 reference", 0.4, 25.0, 0.3, t2_star=0.3),
    )
    legacy.chemical_shift_maps_ppm = None
    legacy.pyruvate_inflow.colabelled_pools = ()
    legacy.metadata["ph_model"] = "z_ompd_ground_truth_context"
    old_config = config.to_dict()
    del old_config["blood_ph"], old_config["urine_ph"]
    legacy.metadata["mouse_perfusion_config"] = old_config

    restored = MousePerfusionPhantom.from_dynamic_phantom(legacy)

    assert restored.config.blood_ph == pytest.approx(config.background_ph)
    assert restored.config.urine_ph == pytest.approx(config.background_ph)
    assert restored.pools[0].chemical_shift_ppm == pytest.approx(
        178.874 - config.spectral_reference_ppm, abs=1e-3
    )
    assert restored.pyruvate_inflow.colabelled_pools == ("Z-OMPD C1 reference",)
    assert set(restored.chemical_shift_maps_ppm) == {
        "Z-OMPD C5",
        "Z-OMPD C1 reference",
    }


def test_nephron_ph_model_adds_tubular_pools_with_their_own_ph():
    from blochsimulator.mouse_phantom import (
        RENAL_LABELS,
        URINARY_LUMEN_LABELS,
        Z_OMPD_TUBULAR_POOLS,
        z_ompd_shift_ppm,
    )

    config = _small_z_ompd_config(shape=(24, 16, 48), renal_ph_model="nephron")
    phantom = config.build()
    names = [pool.name for pool in phantom.pools]
    assert names[:2] == [Z_OMPD_C5_POOL, Z_OMPD_C1_POOL]
    assert len(names) == 6
    assert phantom.metadata["ph_model"] == "z_ompd_nephron_segment_pools"
    reference = config.spectral_reference_ppm
    labels = phantom.anatomy_labels
    lumen = np.isin(labels, URINARY_LUMEN_LABELS)
    for group, ph in (
        ("proximal", config.proximal_tubule_ph),
        ("distal", config.distal_tubule_ph),
    ):
        for carbon, name in Z_OMPD_TUBULAR_POOLS[group].items():
            pool = phantom.pools[names.index(name)]
            absolute = (
                pool.chemical_shift_ppm
                + reference
                + phantom.chemical_shift_maps_ppm[name]
            )
            expected = np.where(lumen & (group == "distal"), config.urine_ph, ph)
            np.testing.assert_allclose(absolute, z_ompd_shift_ppm(carbon, expected))

    # The extracellular medulla pH falls from the cortex value towards the
    # papillary interstitium instead of jumping to one medulla pH.
    for side, (cortex, medulla) in RENAL_LABELS.items():
        cortex_ph = getattr(config, f"{side}_cortex_ph")
        assert np.allclose(phantom.ph_map[labels == cortex], cortex_ph)
        values = phantom.ph_map[labels == medulla]
        assert values.min() >= config.papilla_interstitial_ph - 1e-12
        assert values.max() <= cortex_ph + 1e-12
        assert values.max() - values.min() > 0.03
        regions = phantom.nephron_regions()[side]
        assert all(np.any(mask) for mask in regions.values())
        assert np.array_equal(
            regions["outer_medulla"] | regions["inner_medulla"], labels == medulla
        )

    # The regional model and other compounds keep their pools.
    assert len(_small_z_ompd_config().build().pools) == 2
    lactate = MousePerfusionConfig(
        shape=(16, 12, 32), injection_compound="lactate", renal_ph_model="nephron"
    )
    assert not lactate.nephron_ph_active and len(lactate.build().pools) == 2
    with pytest.raises(ValueError, match="renal pH model"):
        _small_z_ompd_config(renal_ph_model="bogus").validate()


def test_nephron_segments_split_the_tubular_amount():
    from blochsimulator.mouse_phantom import (
        NEPHRON_SEGMENTS,
        _decaying_amount,
        _nephron_region_weights,
        _nephron_segment_amounts,
        _urinary_transport,
    )

    times = np.linspace(0.0, 60.0, 1201)
    excreted = np.exp(-0.5 * ((times - 8.0) / 2.5) ** 2)
    for relaxation in (0.0, 0.05):
        segments = _nephron_segment_amounts(times, excreted, 6.0, relaxation)
        transport = _urinary_transport(times, excreted, 6.0, 3.0, relaxation)
        assert segments.shape == (len(NEPHRON_SEGMENTS), times.size)
        assert np.all(segments >= -1e-12)
        # The nephron holds what was excreted and has not yet reached the
        # pelvis, decayed during its transit.
        balance = _decaying_amount(
            times, excreted - transport["pelvis_inflow"], relaxation
        )
        np.testing.assert_allclose(segments.sum(axis=0), balance, atol=2e-5)
        if relaxation == 0.0:
            np.testing.assert_allclose(
                segments.sum(axis=0), transport["tubular"], atol=2e-5
            )
    # Fluid reaches the collecting ducts only after passing the proximal tubule.
    assert np.argmax(segments[-1]) > np.argmax(segments[0])

    def segment_totals(weights):
        return sum(weights.values())

    full = _nephron_region_weights(
        {"cortex": 10, "outer_medulla": 4, "inner_medulla": 2}
    )
    np.testing.assert_allclose(segment_totals(full), 1.0)
    assert ("inner_medulla", "distal") in full
    # Coarse grids without inner medulla show its tubular fluid in the outer
    # medulla, and kidneys without medulla show everything in the cortex.
    coarse = _nephron_region_weights({"cortex": 10, "outer_medulla": 4})
    np.testing.assert_allclose(segment_totals(coarse), 1.0)
    assert {region for region, _ in coarse} == {"cortex", "outer_medulla"}
    cortex_only = _nephron_region_weights({"cortex": 10})
    np.testing.assert_allclose(segment_totals(cortex_only), 1.0)
    assert {region for region, _ in cortex_only} == {"cortex"}
    assert _nephron_region_weights({}) == {}


def test_nephron_solver_tubular_pools_match_preview_amounts():
    phantom = _small_z_ompd_config(
        renal_ph_model="nephron",
        renal_tubular_transit_s=4.0,
        ureter_transit_s=3.0,
        renal_pelvis_transit_s=2.0,
        renal_excretion_s_inv=0.3,
        injection_polarization=1.0,
    ).build()
    washout = phantom.voxel_washout
    washout.validate(phantom.shape, len(phantom.pools))
    assert washout.compartment_names[:3] == (
        "left_cortex",
        "left_outer_medulla",
        "left_inner_medulla",
    )
    regions = phantom.nephron_regions()
    checkpoints = (6.0, 12.0)
    result = BlochSimulator(use_parallel=False).simulate_dynamic_sequence(
        SequenceProgram((), duration_s=12.0),
        phantom,
        checkpoints_s=checkpoints,
    )
    mz = result.checkpoint_pool_magnetization[..., 2]
    lookup = phantom._urinary_pool_lookup()
    names = [pool.name for pool in phantom.pools]
    labels = phantom.anatomy_labels
    compartments = {f"left_{region}": mask for region, mask in regions["left"].items()}
    compartments.update(left_pelvis=labels == 15, left_ureter=labels == 13)
    compartments["bladder"] = labels == BLADDER_LABEL
    for index, time_s in enumerate(checkpoints):
        for name, mask in compartments.items():
            for pool_index, pool in enumerate(names[2:], start=2):
                expected = np.interp(time_s, lookup["times_s"], lookup[name][pool])
                solved = np.sum(mz[index, pool_index][mask]) * phantom.voxel_volume_m3
                assert solved == pytest.approx(expected, rel=3e-3, abs=1e-14)
    # Urine leaves the kidney in the distal pools only.
    lumen = np.isin(labels, (12, 13, 15))
    assert np.all(mz[:, :4][:, :, lumen] == 0.0)
    assert np.max(mz[-1, 4][labels == BLADDER_LABEL]) > 0
    np.testing.assert_allclose(mz[:, 3], mz[:, 2], rtol=1e-10, atol=1e-15)
    np.testing.assert_allclose(mz[:, 5], mz[:, 4], rtol=1e-10, atol=1e-15)

    voxel = tuple(np.argwhere(regions["left"]["cortex"])[0])
    curves = phantom.preview_pool_curves_at(voxel, np.linspace(0.0, 12.0, 7))
    assert np.max(curves[names[2]]) > 0 and np.max(curves[names[4]]) > 0


def test_mouse_config_dose_and_transverse_decay():
    config = MousePerfusionConfig(
        injection_concentration_mm=80.0, injection_volume_ul=250.0
    )
    assert config.injection_amount_umol == pytest.approx(20.0)
    assert config.solver_t2_s(0.3, 0.02) == pytest.approx(0.02)
    assert MousePerfusionConfig(transverse_decay="t2").solver_t2_s(
        0.3, 0.02
    ) == pytest.approx(0.3)
    with pytest.raises(ValueError):
        MousePerfusionConfig(injected_t2_s=0.01, injected_t2_star_s=0.02).validate()
    with pytest.raises(ValueError):
        MousePerfusionConfig(transverse_decay="bogus").validate()


def test_mouse_config_migrates_legacy_amount_and_relaxation():
    legacy = MousePerfusionConfig().to_dict()
    for key in (
        "injection_concentration_mm",
        "injection_volume_ul",
        "injected_t1_s",
        "injected_t2_s",
        "injected_t2_star_s",
        "metabolite_t1_s",
        "metabolite_t2_s",
        "metabolite_t2_star_s",
        "transverse_decay",
    ):
        legacy.pop(key)
    legacy.update(
        injection_amount_umol=0.25,
        pyruvate_t1_s=30.0,
        pyruvate_t2_s=0.4,
        lactate_t1_s=20.0,
        lactate_t2_s=0.2,
    )
    config = MousePerfusionConfig.from_dict(legacy)
    assert config.injection_amount_umol == pytest.approx(0.25)
    assert config.injected_t1_s == pytest.approx(30.0)
    assert config.metabolite_t1_s == pytest.approx(20.0)
    # Legacy phantoms decayed with T2; keep that behaviour on load.
    assert config.solver_t2_s(config.injected_t2_s, config.injected_t2_star_s) == (
        pytest.approx(0.4)
    )


def test_mouse_phantom_pools_use_t2_star_by_default():
    phantom = MousePerfusionPhantom.from_config(MousePerfusionConfig(shape=(8, 8, 12)))
    for pool in phantom.pools:
        assert pool.t2 == pytest.approx(pool.t2_star)


def test_h1_mouse_images_tissue_water_with_per_tissue_relaxation():
    phantom = MousePerfusionConfig(shape=(24, 16, 48), nucleus="H1").build()

    assert tuple(pool.name for pool in phantom.pools) == tuple(TISSUE_WATER_POOLS)
    assert phantom.pyruvate_inflow is None
    assert phantom.voxel_washout is None
    assert phantom.spectral_reference_ppm == pytest.approx(4.7)
    assert not np.any(phantom.kpl_map_s_inv) and not np.any(phantom.kpa_map_s_inv)
    labels = phantom.anatomy_labels
    assert np.all(phantom.pd_map[labels == 0] == 0.0)
    vessels = phantom.arterial_mask | phantom.venous_mask
    for label, (pool_name, density) in TISSUE_WATER_BY_LABEL.items():
        tissue = (labels == label) & ~vessels
        if not np.any(tissue):
            continue
        t1, t2, t2_star = TISSUE_WATER_POOLS[pool_name]
        assert np.allclose(phantom.pd_map[tissue], density)
        assert np.allclose(phantom.t1_map[tissue], t1)
        # The default decay mode hands T2* to the solver.
        assert np.allclose(phantom.t2_map[tissue], t2_star)
    # Thermal water starts at equilibrium and does not change in the preview.
    assert np.allclose(sum(phantom.initial_concentration_maps.values()), phantom.pd_map)
    index = tuple(int(value) for value in np.argwhere(labels == 6)[0])
    curves = phantom.preview_pool_curves_at(index, np.linspace(0.0, 30.0, 5))
    assert np.allclose(curves["Liver water"], TISSUE_WATER_BY_LABEL[6][1])
    # The 13C injection stays available as an authoring preview.
    assert np.max(phantom.injected_concentration_map(5.0)) > 0.0


def test_h1_mouse_bssfp_mode_uses_tissue_t2():
    phantom = MousePerfusionConfig(
        shape=(24, 16, 48), nucleus="H1", transverse_decay="t2"
    ).build()
    kidney = phantom.anatomy_labels == 3
    assert np.allclose(
        phantom.t2_map[kidney & (phantom.pd_map > 0)],
        TISSUE_WATER_POOLS["Kidney medulla water"][1],
    )


def test_h1_mouse_water_stays_at_thermal_equilibrium_without_rf():
    phantom = MousePerfusionConfig(shape=(16, 12, 32), nucleus="H1").build()
    program = SequenceProgram((), duration_s=2.0)
    result = BlochSimulator().simulate_dynamic_sequence(
        program, phantom, checkpoints_s=(2.0,)
    )
    mz = np.asarray(result.checkpoint_pool_magnetization)[..., 2]
    initial = np.stack(
        [phantom.initial_concentration_maps[pool.name] for pool in phantom.pools]
    )
    assert np.allclose(mz.reshape(initial.shape), initial)


def test_workspace_nucleus_change_swaps_mouse_compound_and_water_pools(tmp_path):
    phantom = MousePerfusionConfig(shape=(24, 16, 48)).build()

    rebase_phantom_polarization(phantom, field_strength_t=7.0, nucleus="H1")
    assert isinstance(phantom, MousePerfusionPhantom)
    assert tuple(pool.name for pool in phantom.pools) == tuple(TISSUE_WATER_POOLS)
    assert phantom.nucleus == "H1"
    # Pyruvate is invisible to 1H; the rebase must not switch DCE on.
    assert phantom.metadata["injection_compound"] == "none"
    assert phantom.contrast_relaxation is None
    pd_map = phantom.pd_map.copy()

    # A field change must not rescale thermal water magnetization.
    rebase_phantom_polarization(phantom, field_strength_t=9.4, nucleus="H1")
    assert phantom.field_strength == pytest.approx(9.4)
    assert np.allclose(phantom.pd_map, pd_map)
    assert np.allclose(sum(phantom.initial_concentration_maps.values()), pd_map)

    path = tmp_path / "h1_mouse.npz"
    phantom.save(path)
    loaded = load_any_phantom(path)
    assert isinstance(loaded, MousePerfusionPhantom)
    assert loaded.pyruvate_inflow is None
    assert np.allclose(loaded.pd_map, pd_map)

    rebase_phantom_polarization(phantom, field_strength_t=9.4, nucleus="C13")
    assert tuple(pool.name for pool in phantom.pools) == (
        "Pyruvate",
        "Lactate",
        "Alanine",
    )
    assert phantom.pyruvate_inflow is not None
    assert np.all(phantom.pd_map == 0.0)
