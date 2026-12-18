"""Physics & CPU<->Metal parity tests for Milestone 3.4b hybrid stationary +
flowing populations (1H Time-of-Flight angiography & Arterial Spin Labeling).

Validates:
- Single-pool mask-based hybrid (VelocityFieldMotion.stationary_mask):
  short-TR FLASH saturates stationary background tissue to Ernst steady state
  while inflowing blood exhibits strong TOF enhancement with zero velocity bleed
- Single-pool partial-volume hybrid (HybridTissueBloodSpec):
  upstream ASL 180-deg labeling + PLD produces exact stationary-tissue
  cancellation in Control - Label and isolates flowing blood signal
- Multi-pool 1H MousePerfusionPhantom (7 tissue water pools > old 6-pool limit!)
  with VascularPerfusionMotion(include_stationary_tissue=True, prefill_vessels=True):
  simultaneous stationary organ water + circulating blood particles on CPU & Metal
  with 1H TOF inflow contrast and 1H ASL Control - Label difference
"""

from __future__ import annotations

import numpy as np
import pytest

from blochsimulator import (
    ADCEvent,
    BlochSimulator,
    CompositeMotion,
    GradientEvent,
    HybridTissueBloodSpec,
    MousePerfusionConfig,
    MovingSpinConfig,
    RFEvent,
    SequenceProgram,
    VelocityFieldMotion,
)
from blochsimulator.dynamic_phantom import simulate_dynamic_sequence
from blochsimulator.motion import (
    PARTICLE_FLOW,
    PARTICLE_STATIC,
    PARTICLE_VESSEL,
)
from blochsimulator.phantom import Phantom

try:
    from blochsimulator.moving_metal_cy import is_metal_available

    HAS_METAL = bool(is_metal_available())
except Exception:
    HAS_METAL = False

BACKENDS = ["production", "metal"] if HAS_METAL else ["production"]


def _sinc_slab_rf(
    start_s: float,
    flip_deg: float,
    slab_center_m: float,
    slab_thickness_m: float,
    duration_s: float = 1.0e-3,
    tbw: float = 4.0,
    n_samples: int = 64,
) -> tuple[RFEvent, GradientEvent]:
    """Create a windowed-sinc slice-selective RF pulse and its z-gradient."""
    dt = duration_s / n_samples
    bw_hz = tbw / duration_s
    g_z = bw_hz / slab_thickness_m  # Hz/m
    f_off = g_z * slab_center_m

    t = (np.arange(n_samples, dtype=np.float64) + 0.5) * dt - 0.5 * duration_s
    env = np.sinc(bw_hz * t) * np.hamming(n_samples)
    # Normalize integral(env * dt) = flip_deg / 360 cycles
    env *= (flip_deg / 360.0) / float(np.sum(env) * dt)
    rf_complex = env * np.exp(1j * 2.0 * np.pi * f_off * t)

    rf_ev = RFEvent(
        start_s=start_s,
        samples_hz=rf_complex.astype(np.complex128),
        raster_s=dt,
        phase_offset_rad=0.0,
    )
    g_ev = GradientEvent(
        axis="z",
        start_s=start_s,
        samples_hz_per_m=np.full(n_samples, g_z, dtype=np.float64),
        raster_s=dt,
    )
    return rf_ev, g_ev


# ---------------------------------------------------------------------------
# 1. Single-pool mask-based hybrid 1H TOF (stationary tissue + flowing vessel)
# ---------------------------------------------------------------------------
def test_single_pool_hybrid_tof_inflow_and_zero_velocity_bleed():
    """Stationary background saturates under short-TR FLASH while flowing vessel
    lumen refreshes via periodic inflow with zero velocity bleed into tissue.
    """
    sim = BlochSimulator()
    # 5x1x10 grid: x=2 is blood vessel, x!=2 is stationary brain tissue
    shape = (5, 1, 10)
    fov = (0.010, 0.002, 0.020)  # 2 mm voxels along x and z
    vessel_mask = np.zeros(shape, dtype=bool)
    vessel_mask[2, 0, :] = True
    stationary_mask = ~vessel_mask

    t1 = np.where(vessel_mask, 1.65, 1.0)
    phantom_short_t2 = Phantom(
        shape=shape,
        fov=fov,
        pd_map=np.ones(shape, dtype=np.float64),
        t1_map=t1,
        t2_map=np.full(
            shape, 1e-3, dtype=np.float64
        ),  # completely dephased within TR=15ms
        b0_map=np.zeros(shape, dtype=np.float64),
    )

    # Voxelized velocity map (would suffer trilinear bleed into x=1,3 without stationary_mask!)
    vmap = np.zeros((*shape, 3), dtype=np.float64)
    vmap[vessel_mask, 2] = 0.20  # 20 cm/s along +z
    motion = VelocityFieldMotion(
        velocity_map_m_s=vmap,
        boundary_mode="periodic",
        stationary_mask=stationary_mask,
    )

    # 20-TR spoiled FLASH (TR = 15 ms, FA = 35 deg)
    tr = 15e-3
    fa_deg = 35.0
    rf_dur = 1e-4
    events = []
    for k in range(20):
        t0 = k * tr
        events.append(
            RFEvent(
                start_s=t0,
                samples_hz=np.array([(fa_deg / 360.0) / rf_dur], dtype=np.complex128),
                raster_s=rf_dur,
                phase_offset_rad=0.0,
            )
        )
        if k == 19:
            events.append(ADCEvent(start_s=t0 + 2e-4, num_samples=1, dwell_s=1e-5))
    prog = SequenceProgram(events=events, duration_s=20 * tr)

    # Analytic Ernst steady-state Mz for stationary tissue (T1 = 1.0 s, TR = 15 ms, FA = 35 deg)
    e1_t = np.exp(-tr / 1.0)
    ca = np.cos(np.deg2rad(fa_deg))
    mz_ernst_tissue = (1.0 - e1_t) / (1.0 - e1_t * ca)

    cfg = MovingSpinConfig(
        motion_timestep_s=1e-3, seed=7, return_particle_snapshots=True
    )

    mz_by_bk = {}
    for bk in BACKENDS:
        res = sim.simulate_sequence(
            prog,
            phantom_short_t2,
            sequence_kernel=bk,
            motion=motion,
            motion_config=cfg,
        )
        snap = res.metadata["particle_snapshot"]
        comps = snap.compartment[-1]
        assert int(np.sum(comps == PARTICLE_STATIC)) == int(np.sum(stationary_mask))
        assert int(np.sum(comps == PARTICLE_FLOW)) == int(np.sum(vessel_mask))

        # Verify ZERO displacement of stationary spins (especially adjacent x=1, 3!)
        init_pos = phantom_short_t2.positions
        stat_mask_flat = stationary_mask.ravel()
        np.testing.assert_allclose(
            snap.positions_m[-1, stat_mask_flat], init_pos[stat_mask_flat], atol=1e-7
        )

        mz_grid = res.final_magnetization[:, 0, :, 2]  # (5, 10)
        mz_by_bk[bk] = mz_grid
        # Stationary tissue must match Ernst steady state closely
        mz_tissue_mean = float(np.mean(mz_grid[stationary_mask[:, 0, :]]))
        assert abs(mz_tissue_mean - mz_ernst_tissue) < 0.03
        # Vessel inflow entry (z=0..2) must be MUCH brighter than saturated stationary tissue!
        mz_vessel_entry = float(np.mean(mz_grid[2, :3]))
        assert mz_vessel_entry > 3.5 * mz_tissue_mean
        # And vessel Mz decreases along flow direction (+z) as blood experiences more RF pulses
        assert mz_grid[2, 0] > mz_grid[2, -1] + 0.15

    if HAS_METAL:
        np.testing.assert_allclose(mz_by_bk["metal"], mz_by_bk["production"], atol=2e-3)


# ---------------------------------------------------------------------------
# 2. Single-pool partial-volume hybrid ASL (Control - Label)
# ---------------------------------------------------------------------------
def test_single_pool_partial_volume_hybrid_asl_control_minus_label():
    """Partial-volume HybridTissueBloodSpec (90% stationary tissue + 10% flowing blood)
    cancels stationary background in Control - Label and isolates ASL blood delivery.
    """
    sim = BlochSimulator()
    # 1D column along z: [-30 mm, +30 mm], 30 voxels of 2 mm
    nz = 30
    fov_z = 0.060
    phantom = Phantom(
        shape=(1, 1, nz),
        fov=(0.01, 0.01, fov_z),
        pd_map=np.ones((1, 1, nz), dtype=np.float64),
        t1_map=np.full((1, 1, nz), 1.1, dtype=np.float64),
        t2_map=np.full((1, 1, nz), 0.08, dtype=np.float64),
        b0_map=np.zeros((1, 1, nz), dtype=np.float64),
    )

    f_blood = 0.10
    t1_blood = 1.65
    v_z = 0.10  # 10 cm/s -> travels 20 mm during PLD = 200 ms!
    pld_s = 0.200
    motion = VelocityFieldMotion(
        constant_velocity_m_s=(0.0, 0.0, v_z),
        boundary_mode="open",
        hybrid_blood=HybridTissueBloodSpec(
            blood_volume_fraction=f_blood,
            blood_t1_s=t1_blood,
            blood_t2_s=0.15,
        ),
    )

    # Labeling slab centered at z = -15 mm (thickness 12 mm); imaging slice at z = +5 mm (thickness 6 mm)
    # After PLD = 0.20 s at v_z = 0.10 m/s, blood from z = -15 mm arrives right at z = +5 mm!
    rf_lab, g_lab = _sinc_slab_rf(
        start_s=0.0,
        flip_deg=180.0,
        slab_center_m=-0.015,
        slab_thickness_m=0.012,
        duration_s=1.0e-3,
    )
    t_exc = 1.0e-3 + pld_s
    rf_img, g_img = _sinc_slab_rf(
        start_s=t_exc,
        flip_deg=90.0,
        slab_center_m=+0.005,
        slab_thickness_m=0.006,
        duration_s=1.0e-3,
    )
    # Refocus slice-select gradient phase before ADC
    g_refocus = GradientEvent(
        axis="z",
        start_s=t_exc + 1.0e-3,
        samples_hz_per_m=np.array([-0.5 * float(g_img.samples_hz_per_m[0])]),
        raster_s=1.0e-3,
    )
    adc_ev = ADCEvent(start_s=t_exc + 2.0e-3, num_samples=1, dwell_s=1e-5)

    prog_label = SequenceProgram(
        events=[rf_lab, g_lab, rf_img, g_img, g_refocus, adc_ev],
        duration_s=t_exc + 2.2e-3,
    )
    prog_control = SequenceProgram(
        events=[rf_img, g_img, g_refocus, adc_ev],
        duration_s=t_exc + 2.2e-3,
    )

    cfg = MovingSpinConfig(motion_timestep_s=2e-3, seed=11)
    # Analytic ASL fractional difference:
    # Control has Mz = 1 for both tissue & blood; Label has blood Mz = 1 - 2*exp(-PLD/T1b)
    # -> (Control - Label) / Control ~= f_blood * 2 * exp(-PLD / T1b)
    expected_rel_diff = f_blood * 2.0 * np.exp(-pld_s / t1_blood)

    rel_diffs = {}
    for bk in BACKENDS:
        res_ctrl = sim.simulate_sequence(
            prog_control, phantom, sequence_kernel=bk, motion=motion, motion_config=cfg
        )
        res_lbl = sim.simulate_sequence(
            prog_label, phantom, sequence_kernel=bk, motion=motion, motion_config=cfg
        )
        s_ctrl = float(np.abs(res_ctrl.signal[0]))
        s_lbl = float(np.abs(res_lbl.signal[0]))
        # Labeled blood reduces net magnetization inside imaging slice!
        assert s_ctrl > s_lbl
        rel_diff = (s_ctrl - s_lbl) / s_ctrl
        rel_diffs[bk] = rel_diff
        assert (
            abs(rel_diff - expected_rel_diff) < 0.03
        ), f"backend={bk}: ASL rel diff {rel_diff:.4f}, expected ~{expected_rel_diff:.4f}"

    if HAS_METAL:
        assert abs(rel_diffs["metal"] - rel_diffs["production"]) < 2e-3


# ---------------------------------------------------------------------------
# 3. Multi-pool 1H MousePerfusionPhantom (7 pools, stationary + prefilled blood)
# ---------------------------------------------------------------------------
def test_1h_mouse_phantom_8_pool_hybrid_tof_and_asl_metal_parity():
    """1H MousePerfusionPhantom runs all 8 pools (7 tissue water + reference) with
    stationary organ water + prefilled circulating vascular blood on CPU and Metal GPU.
    """
    cfg_1h = MousePerfusionConfig(
        nucleus="H1",
        injection_compound="none",
        shape=(12, 12, 20),
        fov_m=(0.032, 0.032, 0.105),
        mouse_size_m=(0.028, 0.028, 0.090),
        circulation_delay_s=0.6,
        transport_mode="lagrangian",
        lagrangian_num_particles=4000,
        lagrangian_motion_timestep_s=2e-3,
        lagrangian_idle_motion_timestep_s=10e-3,
        lagrangian_seed=42,
    )
    phantom = cfg_1h.build()
    assert len(phantom.pools) == 8

    motion = phantom.build_vascular_motion()
    assert motion.vascular is not None
    assert motion.vascular.include_stationary_tissue is True
    assert motion.vascular.prefill_vessels is True
    assert motion.vascular.blood_pool_name == "Blood water"

    # A. Short-TR slab-selective 1H TOF FLASH in the abdominal/thoracic slab (z in [-5, +5] mm)
    tr = 12e-3
    events_tof = []
    for k in range(12):
        t0 = k * tr
        rf_ev, g_ev = _sinc_slab_rf(
            start_s=t0,
            flip_deg=45.0,
            slab_center_m=0.0,
            slab_thickness_m=0.012,
            duration_s=0.8e-3,
            n_samples=32,
        )
        events_tof.extend([rf_ev, g_ev])
        if k == 11:
            events_tof.append(
                ADCEvent(start_s=t0 + 1.2e-3, num_samples=1, dwell_s=1e-5)
            )
    prog_tof = SequenceProgram(events=events_tof, duration_s=12 * tr)

    mcfg = MovingSpinConfig(
        motion_timestep_s=2e-3,
        idle_motion_timestep_s=10e-3,
        seed=42,
        return_particle_snapshots=True,
        num_particles=4000,
    )

    tof_sigs = {}
    for bk in BACKENDS:
        res = simulate_dynamic_sequence(
            prog_tof,
            phantom,
            sequence_kernel=bk,
            motion=motion,
            motion_config=mcfg,
        )
        assert res.metadata["n_stationary_particles"] > 0
        assert res.metadata["n_vascular_particles"] == 4000
        assert res.metadata["blood_pool_index"] == list(res.pool_names).index(
            "Blood water"
        )

        snap = res.metadata["particle_snapshot"]
        comps = snap.compartment[-1]
        assert (
            int(np.sum(comps == PARTICLE_STATIC))
            == res.metadata["n_stationary_particles"]
        )
        assert int(np.sum(comps == PARTICLE_VESSEL)) > 0

        # Inside the imaging slab (|z| < 4 mm), verify stationary tissue is saturated
        # compared to equilibrium while blood water has higher relative Mz/C (TOF inflow!)
        blood_idx = res.metadata["blood_pool_index"]
        muscle_idx = list(res.pool_names).index("Muscle water")
        fin_pos = snap.positions_m[-1]
        in_slab = np.abs(fin_pos[:, 2]) < 0.004
        stat_in_slab = in_slab & (comps == PARTICLE_STATIC)
        ves_in_slab = in_slab & (comps == PARTICLE_VESSEL)
        assert np.any(stat_in_slab) and np.any(ves_in_slab)

        m_conc = snap.concentration[-1, muscle_idx, stat_in_slab]
        m_mz = snap.magnetization[-1, muscle_idx, stat_in_slab, 2]
        mus_sel = m_conc > 0.0
        mean_norm_mz_muscle = float(np.mean(m_mz[mus_sel] / m_conc[mus_sel]))

        b_conc = snap.concentration[-1, blood_idx, ves_in_slab]
        b_mz = snap.magnetization[-1, blood_idx, ves_in_slab, 2]
        mean_norm_mz_blood = float(np.mean(b_mz / b_conc))

        # Stationary muscle inside the slab saturates strongly, whereas circulating
        # blood refreshes from outside the slab -> higher normalized Mz!
        assert res.metadata["disjoint_single_pool_fast_path"] is True
        assert mean_norm_mz_muscle < 0.55
        assert mean_norm_mz_blood > 3.0 * mean_norm_mz_muscle
        assert mean_norm_mz_blood > mean_norm_mz_muscle + 0.10
        tof_sigs[bk] = res.species_signal

    if HAS_METAL:
        np.testing.assert_allclose(
            tof_sigs["metal"], tof_sigs["production"], rtol=2e-2, atol=1e-5
        )

    # B. 1H Mouse ASL: upstream thoracic labeling slab (z in [+10, +24] mm, heart/aortic arch)
    # -> PLD = 0.25 s -> abdominal renal imaging slab (z in [-12, 0] mm).
    # Stationary abdominal tissue cancels in Control - Label, isolating delivered blood water!
    rf_lab, g_lab = _sinc_slab_rf(
        start_s=0.0,
        flip_deg=180.0,
        slab_center_m=+0.017,
        slab_thickness_m=0.014,
        duration_s=1.0e-3,
        n_samples=32,
    )
    pld_s = 0.25
    t_img = 1.0e-3 + pld_s
    rf_img, g_img = _sinc_slab_rf(
        start_s=t_img,
        flip_deg=90.0,
        slab_center_m=-0.006,
        slab_thickness_m=0.012,
        duration_s=1.0e-3,
        n_samples=32,
    )
    g_ref = GradientEvent(
        axis="z",
        start_s=t_img + 1.0e-3,
        samples_hz_per_m=np.array([-0.5 * float(g_img.samples_hz_per_m[0])]),
        raster_s=1.0e-3,
    )
    adc_asl = ADCEvent(start_s=t_img + 2.0e-3, num_samples=1, dwell_s=1e-5)

    prog_asl_lbl = SequenceProgram(
        events=[rf_lab, g_lab, rf_img, g_img, g_ref, adc_asl],
        duration_s=t_img + 2.2e-3,
    )
    prog_asl_ctrl = SequenceProgram(
        events=[rf_img, g_img, g_ref, adc_asl],
        duration_s=t_img + 2.2e-3,
    )

    asl_diff_by_bk = {}
    for bk in BACKENDS:
        r_ctrl = simulate_dynamic_sequence(
            prog_asl_ctrl,
            phantom,
            sequence_kernel=bk,
            motion=motion,
            motion_config=mcfg,
        )
        r_lbl = simulate_dynamic_sequence(
            prog_asl_lbl, phantom, sequence_kernel=bk, motion=motion, motion_config=mcfg
        )
        blood_idx = r_ctrl.metadata["blood_pool_index"]
        # Stationary organ pools inside the abdominal slice cancel closely
        for p_idx, pname in enumerate(r_ctrl.pool_names):
            if pname in ("Muscle water", "Kidney cortex water", "Kidney medulla water"):
                s_c = abs(r_ctrl.species_signal[p_idx, 0])
                s_l = abs(r_lbl.species_signal[p_idx, 0])
                if s_c > 1e-9:
                    assert abs(s_c - s_l) / s_c < 0.03
        # Blood water pool shows clear Control > Label ASL perfusion difference!
        sb_c = abs(r_ctrl.species_signal[blood_idx, 0])
        sb_l = abs(r_lbl.species_signal[blood_idx, 0])
        assert sb_c > sb_l + 0.05 * sb_c
        asl_diff_by_bk[bk] = (sb_c - sb_l) / sb_c

    if HAS_METAL:
        assert abs(asl_diff_by_bk["metal"] - asl_diff_by_bk["production"]) < 2e-2
