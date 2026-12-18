# Shared Cython declarations and packing helpers for moving_cpu_cy & moving_metal_cy

import numpy as np
cimport numpy as cnp
from libc.stdint cimport int32_t, int64_t, uint32_t, uint64_t
from libc.string cimport memset

cnp.import_array()

cdef extern from "bloch_bytecode.h":
    ctypedef struct bloch_op_t:
        int32_t kind
        int32_t count
        int32_t arg0
        int32_t arg1
        double dt
        double gx
        double gy
        double gz
        double p0
        double p1

    ctypedef struct bloch_rf_step_t:
        double dt
        double rf_re
        double rf_im
        double gx
        double gy
        double gz

cdef extern from "bloch_moving.h":
    enum:
        BLOCH_MOV_MAX_POOLS = 8

    ctypedef struct bloch_vessel_seg_t:
        float p0[3]
        float seg_len_m
        float dir[3]
        float cum_s_m

    ctypedef struct bloch_vessel_edge_t:
        int32_t seg_offset
        int32_t seg_count
        int32_t dst_node
        int32_t kind
        float total_len_m
        float radius_m
        float mean_vel_m_s
        float profile_exp

    ctypedef struct bloch_vessel_node_t:
        int32_t out_edge_offset
        int32_t out_edge_count
        int32_t organ_id
        int32_t is_return_sink
        float pos_m[3]
        float capillary_mtt_s
        float extrav_rate_s_inv
        float washout_rate_s_inv
        float pad0
        float pad1

    ctypedef struct bloch_moving_grid_t:
        int32_t nx
        int32_t ny
        int32_t nz
        int32_t ncoils
        double inv_affine[12]
        double voxel_size_m[3]
        const double *b0_hz
        const double *pool_chem_hz
        const double *tx_re
        const double *tx_im
        const double *rx_re
        const double *rx_im
        const double *vel_x
        const double *vel_y
        const double *vel_z
        const double *diffusivity
        const double *diff_chol
        const double *pseudo_diffusivity
        const double *r1_map
        const double *r2_map
        const double *conv_maps
        const int32_t *restricted_mask
        const int32_t *contrast_compartment_map

    ctypedef struct bloch_moving_motion_t:
        uint32_t motion_flags
        uint32_t seed
        uint32_t particle_id_offset
        int32_t boundary_mode
        double max_motion_dt_s
        double idle_max_motion_dt_s
        double const_vel[3]
        int32_t poiseuille_axis
        double poiseuille_center[2]
        double poiseuille_radius_m
        double poiseuille_vmax_m_s
        double bounds_min[3]
        double bounds_max[3]
        int32_t pulse_n_knots
        int32_t pulse_step
        int32_t pulse_hold
        const double *pulse_times_s
        const double *pulse_values
        double scalar_diffusivity_m2_s
        int32_t diff_is_anisotropic
        double scalar_diff_chol[6]
        double barrier_transmission_prob
        double barrier_permeability_m_s
        double scalar_pseudo_diffusivity_m2_s
        int32_t blood_pool_idx
        double breath_rate_hz
        double breath_amp[3]
        double breath_phase_rad
        int32_t breath_env_axis
        double breath_env_center_m
        double breath_env_sigma_m
        int32_t n_segs
        int32_t n_edges
        int32_t n_nodes
        int32_t n_out_edges
        int32_t n_organs
        int32_t n_organ_voxels
        int32_t recirculation
        int32_t injection_edge_idx
        const bloch_vessel_seg_t *segs
        const bloch_vessel_edge_t *edges
        const bloch_vessel_node_t *nodes
        const int32_t *out_edges
        const double *out_cdf
        const int32_t *organ_voxel_offset
        const int32_t *organ_voxel_count
        const double *organ_voxel_pos_m
        const double *organ_voxel_cdf

    ctypedef struct bloch_moving_run_t:
        int64_t nparticles
        int32_t npools
        int32_t track_conc
        int32_t ncoils
        int32_t use_grid_fields
        double conversion_start_s
        double pool_r1[8]
        double pool_r2[8]
        double pool_offset_hz[8]
        double equilibrium
        double *px
        double *py
        double *pz
        const double *r1
        const double *r2
        const double *df
        const double *weight
        const double *eq_mz
        const double *tx_re
        const double *tx_im
        const double *rx_re
        const double *rx_im
        const double *birth_time_s
        const double *init_pol
        int32_t *edge_id
        double *edge_s_m
        const double *radial_norm
        const double *azimuth
        int32_t *compartment
        double *mx
        double *my
        double *mz
        double *mc
        const bloch_op_t *ops
        const double *op_t_start_s
        int32_t nops
        const bloch_rf_step_t *rf_steps
        int32_t nrf_steps
        const double *adc_demod_re
        const double *adc_demod_im
        double *sig_re
        double *sig_im
        int32_t nadc
        double *ckpt_mx
        double *ckpt_my
        double *ckpt_mz
        double *ckpt_mc
        double *ckpt_px
        double *ckpt_py
        double *ckpt_pz
        int32_t *ckpt_comp
        int32_t ncheckpoints
        double *final_phys_px
        double *final_phys_py
        double *final_phys_pz
        const bloch_moving_grid_t *grid
        const bloch_moving_motion_t *motion
        int32_t contrast_n_epochs
        int32_t contrast_n_compartments
        int32_t contrast_epoch0
        int32_t contrast_arterial_comp
        int32_t contrast_venous_comp
        double contrast_t_offset_s
        double contrast_step_s
        const double *contrast_table
        int32_t num_threads
        double *gpu_seconds_out

    int bloch_moving_run_cpu(const bloch_moving_run_t *run) nogil
    int bloch_moving_metal_is_available() nogil
    int bloch_moving_metal_device_info(
        char *name_buf, int name_buf_size,
        uint64_t *recommended_working_set_bytes,
        int *has_unified_memory
    ) nogil
    int bloch_moving_run_metal(
        const bloch_moving_run_t *run, char *err_buf, size_t err_buf_size
    ) nogil


VESSEL_SEG_DTYPE = np.dtype(
    [
        ("p0", np.float32, (3,)),
        ("seg_len_m", np.float32),
        ("dir", np.float32, (3,)),
        ("cum_s_m", np.float32),
    ],
    align=True,
)

VESSEL_EDGE_DTYPE = np.dtype(
    [
        ("seg_offset", np.int32),
        ("seg_count", np.int32),
        ("dst_node", np.int32),
        ("kind", np.int32),
        ("total_len_m", np.float32),
        ("radius_m", np.float32),
        ("mean_vel_m_s", np.float32),
        ("profile_exp", np.float32),
    ],
    align=True,
)

VESSEL_NODE_DTYPE = np.dtype(
    [
        ("out_edge_offset", np.int32),
        ("out_edge_count", np.int32),
        ("organ_id", np.int32),
        ("is_return_sink", np.int32),
        ("pos_m", np.float32, (3,)),
        ("capillary_mtt_s", np.float32),
        ("extrav_rate_s_inv", np.float32),
        ("washout_rate_s_inv", np.float32),
        ("pad0", np.float32),
        ("pad1", np.float32),
    ],
    align=True,
)


cdef const double *_opt_f64(dict refs, str key, object obj) except? NULL:
    if obj is None:
        return NULL
    cdef cnp.ndarray arr = np.ascontiguousarray(obj, dtype=np.float64)
    refs[key] = arr
    if arr.size == 0:
        return NULL
    return <const double *>arr.data


cdef double *_opt_f64_rw(dict refs, str key, object obj) except? NULL:
    if obj is None:
        return NULL
    cdef cnp.ndarray arr = obj
    if arr.dtype != np.float64 or not arr.flags.c_contiguous:
        raise ValueError(f"{key} must be a C-contiguous float64 array")
    refs[key] = arr
    if arr.size == 0:
        return NULL
    return <double *>arr.data


cdef const int32_t *_opt_i32(dict refs, str key, object obj) except? NULL:
    if obj is None:
        return NULL
    cdef cnp.ndarray arr = np.ascontiguousarray(obj, dtype=np.int32)
    refs[key] = arr
    if arr.size == 0:
        return NULL
    return <const int32_t *>arr.data


cdef int32_t *_opt_i32_rw(dict refs, str key, object obj) except? NULL:
    if obj is None:
        return NULL
    cdef cnp.ndarray arr = obj
    if arr.dtype != np.int32 or not arr.flags.c_contiguous:
        raise ValueError(f"{key} must be a C-contiguous int32 array")
    refs[key] = arr
    if arr.size == 0:
        return NULL
    return <int32_t *>arr.data


cdef void _populate_moving_run(
    dict payload,
    dict refs,
    bloch_moving_run_t *run,
    bloch_moving_grid_t *grid,
    bloch_moving_motion_t *motion,
) except *:
    cdef int i
    memset(run, 0, sizeof(bloch_moving_run_t))
    memset(grid, 0, sizeof(bloch_moving_grid_t))
    memset(motion, 0, sizeof(bloch_moving_motion_t))

    cdef cnp.ndarray px = payload["px"]
    cdef cnp.ndarray py = payload["py"]
    cdef cnp.ndarray pz = payload["pz"]
    cdef cnp.ndarray mx = payload["mx"]
    cdef cnp.ndarray my = payload["my"]
    cdef cnp.ndarray mz = payload["mz"]
    cdef cnp.ndarray ops = np.ascontiguousarray(payload["ops"])
    cdef cnp.ndarray rf_steps = np.ascontiguousarray(payload["rf_steps"])
    refs["ops"] = ops
    refs["rf_steps"] = rf_steps

    run.nparticles = <int64_t>px.shape[0]
    run.npools = <int32_t>payload["npools"]
    run.track_conc = 1 if payload.get("track_conc", False) else 0
    run.ncoils = <int32_t>payload["ncoils"]
    run.use_grid_fields = 1 if payload.get("use_grid_fields", False) else 0
    run.conversion_start_s = <double>payload.get("conversion_start_s", 0.0)
    run.equilibrium = <double>payload.get("equilibrium", 1.0)
    run.num_threads = <int32_t>payload.get("num_threads", 1)

    pool_r1 = payload.get("pool_r1", (0.0,) * 8)
    pool_r2 = payload.get("pool_r2", (0.0,) * 8)
    pool_off = payload.get("pool_offset_hz", (0.0,) * 8)
    for i in range(min(8, len(pool_r1))):
        run.pool_r1[i] = <double>pool_r1[i]
    for i in range(min(8, len(pool_r2))):
        run.pool_r2[i] = <double>pool_r2[i]
    for i in range(min(8, len(pool_off))):
        run.pool_offset_hz[i] = <double>pool_off[i]

    run.px = _opt_f64_rw(refs, "px", px)
    run.py = _opt_f64_rw(refs, "py", py)
    run.pz = _opt_f64_rw(refs, "pz", pz)
    run.r1 = _opt_f64(refs, "r1", payload.get("r1"))
    run.r2 = _opt_f64(refs, "r2", payload.get("r2"))
    run.df = _opt_f64(refs, "df", payload.get("df"))
    run.weight = _opt_f64(refs, "weight", payload.get("weight"))
    run.eq_mz = _opt_f64(refs, "eq_mz", payload.get("eq_mz"))
    run.tx_re = _opt_f64(refs, "tx_re", payload.get("tx_re"))
    run.tx_im = _opt_f64(refs, "tx_im", payload.get("tx_im"))
    run.rx_re = _opt_f64(refs, "rx_re", payload.get("rx_re"))
    run.rx_im = _opt_f64(refs, "rx_im", payload.get("rx_im"))

    run.birth_time_s = _opt_f64(refs, "birth_time_s", payload.get("birth_time_s"))
    run.init_pol = _opt_f64(refs, "init_pol", payload.get("init_pol"))
    run.edge_id = _opt_i32_rw(refs, "edge_id", payload.get("edge_id"))
    run.edge_s_m = _opt_f64_rw(refs, "edge_s_m", payload.get("edge_s_m"))
    run.radial_norm = _opt_f64(refs, "radial_norm", payload.get("radial_norm"))
    run.azimuth = _opt_f64(refs, "azimuth", payload.get("azimuth"))
    run.compartment = _opt_i32_rw(refs, "compartment", payload.get("compartment"))

    run.mx = _opt_f64_rw(refs, "mx", mx)
    run.my = _opt_f64_rw(refs, "my", my)
    run.mz = _opt_f64_rw(refs, "mz", mz)
    run.mc = _opt_f64_rw(refs, "mc", payload.get("mc"))

    run.nops = <int32_t>ops.shape[0]
    run.ops = <const bloch_op_t *>ops.data if run.nops > 0 else NULL
    run.op_t_start_s = _opt_f64(refs, "op_t_start_s", payload.get("op_t_start_s"))
    run.nrf_steps = <int32_t>rf_steps.shape[0]
    run.rf_steps = <const bloch_rf_step_t *>rf_steps.data if run.nrf_steps > 0 else NULL

    run.nadc = <int32_t>payload.get("nadc", 0)
    run.adc_demod_re = _opt_f64(refs, "adc_demod_re", payload.get("adc_demod_re"))
    run.adc_demod_im = _opt_f64(refs, "adc_demod_im", payload.get("adc_demod_im"))
    run.sig_re = _opt_f64_rw(refs, "sig_re", payload.get("sig_re"))
    run.sig_im = _opt_f64_rw(refs, "sig_im", payload.get("sig_im"))

    run.ncheckpoints = <int32_t>payload.get("ncheckpoints", 0)
    run.ckpt_mx = _opt_f64_rw(refs, "ckpt_mx", payload.get("ckpt_mx"))
    run.ckpt_my = _opt_f64_rw(refs, "ckpt_my", payload.get("ckpt_my"))
    run.ckpt_mz = _opt_f64_rw(refs, "ckpt_mz", payload.get("ckpt_mz"))
    run.ckpt_mc = _opt_f64_rw(refs, "ckpt_mc", payload.get("ckpt_mc"))
    run.ckpt_px = _opt_f64_rw(refs, "ckpt_px", payload.get("ckpt_px"))
    run.ckpt_py = _opt_f64_rw(refs, "ckpt_py", payload.get("ckpt_py"))
    run.ckpt_pz = _opt_f64_rw(refs, "ckpt_pz", payload.get("ckpt_pz"))
    run.ckpt_comp = _opt_i32_rw(refs, "ckpt_comp", payload.get("ckpt_comp"))

    run.final_phys_px = _opt_f64_rw(refs, "final_phys_px", payload.get("final_phys_px"))
    run.final_phys_py = _opt_f64_rw(refs, "final_phys_py", payload.get("final_phys_py"))
    run.final_phys_pz = _opt_f64_rw(refs, "final_phys_pz", payload.get("final_phys_pz"))

    run.contrast_n_epochs = <int32_t>payload.get("contrast_n_epochs", 0)
    run.contrast_n_compartments = <int32_t>payload.get("contrast_n_compartments", 0)
    run.contrast_epoch0 = <int32_t>payload.get("contrast_epoch0", 0)
    run.contrast_arterial_comp = <int32_t>payload.get("contrast_arterial_comp", -1)
    run.contrast_venous_comp = <int32_t>payload.get("contrast_venous_comp", -1)
    run.contrast_t_offset_s = <double>payload.get("contrast_t_offset_s", 0.0)
    run.contrast_step_s = <double>payload.get("contrast_step_s", 0.0)
    run.contrast_table = _opt_f64(refs, "contrast_table", payload.get("contrast_table"))

    # Grid descriptor
    gdict = payload.get("grid")
    if gdict is not None:
        grid.nx = <int32_t>gdict["nx"]
        grid.ny = <int32_t>gdict["ny"]
        grid.nz = <int32_t>gdict["nz"]
        grid.ncoils = run.ncoils
        inv_aff = gdict["inv_affine"]
        for i in range(12):
            grid.inv_affine[i] = <double>inv_aff[i]
        vsz = gdict.get("voxel_size_m", (0.0, 0.0, 0.0))
        for i in range(3):
            grid.voxel_size_m[i] = <double>vsz[i]
        grid.b0_hz = _opt_f64(refs, "g_b0_hz", gdict.get("b0_hz"))
        grid.pool_chem_hz = _opt_f64(refs, "g_pool_chem_hz", gdict.get("pool_chem_hz"))
        grid.tx_re = _opt_f64(refs, "g_tx_re", gdict.get("tx_re"))
        grid.tx_im = _opt_f64(refs, "g_tx_im", gdict.get("tx_im"))
        grid.rx_re = _opt_f64(refs, "g_rx_re", gdict.get("rx_re"))
        grid.rx_im = _opt_f64(refs, "g_rx_im", gdict.get("rx_im"))
        grid.vel_x = _opt_f64(refs, "g_vel_x", gdict.get("vel_x"))
        grid.vel_y = _opt_f64(refs, "g_vel_y", gdict.get("vel_y"))
        grid.vel_z = _opt_f64(refs, "g_vel_z", gdict.get("vel_z"))
        grid.diffusivity = _opt_f64(refs, "g_diffusivity", gdict.get("diffusivity"))
        grid.diff_chol = _opt_f64(refs, "g_diff_chol", gdict.get("diff_chol"))
        grid.pseudo_diffusivity = _opt_f64(refs, "g_pseudo_diff", gdict.get("pseudo_diffusivity"))
        grid.r1_map = _opt_f64(refs, "g_r1_map", gdict.get("r1_map"))
        grid.r2_map = _opt_f64(refs, "g_r2_map", gdict.get("r2_map"))
        grid.conv_maps = _opt_f64(refs, "g_conv_maps", gdict.get("conv_maps"))
        grid.restricted_mask = _opt_i32(refs, "g_restricted_mask", gdict.get("restricted_mask"))
        grid.contrast_compartment_map = _opt_i32(
            refs, "g_contrast_compartment_map", gdict.get("contrast_compartment_map")
        )
        run.grid = grid
    else:
        run.grid = NULL

    # Motion descriptor
    mdict = payload["motion"]
    motion.motion_flags = <uint32_t>mdict.get("motion_flags", 0)
    motion.seed = <uint32_t>mdict.get("seed", 42)
    motion.particle_id_offset = <uint32_t>mdict.get("particle_id_offset", 0)
    motion.boundary_mode = <int32_t>mdict.get("boundary_mode", 0)
    motion.max_motion_dt_s = <double>mdict.get("max_motion_dt_s", 1e-3)
    motion.idle_max_motion_dt_s = <double>mdict.get("idle_max_motion_dt_s", 0.0)

    cvel = mdict.get("const_vel", (0.0, 0.0, 0.0))
    bmin = mdict.get("bounds_min", (0.0, 0.0, 0.0))
    bmax = mdict.get("bounds_max", (0.0, 0.0, 0.0))
    bamp = mdict.get("breath_amp", (0.0, 0.0, 0.0))
    for i in range(3):
        motion.const_vel[i] = <double>cvel[i]
        motion.bounds_min[i] = <double>bmin[i]
        motion.bounds_max[i] = <double>bmax[i]
        motion.breath_amp[i] = <double>bamp[i]

    motion.poiseuille_axis = <int32_t>mdict.get("poiseuille_axis", -1)
    pc = mdict.get("poiseuille_center", (0.0, 0.0))
    motion.poiseuille_center[0] = <double>pc[0]
    motion.poiseuille_center[1] = <double>pc[1]
    motion.poiseuille_radius_m = <double>mdict.get("poiseuille_radius_m", 0.0)
    motion.poiseuille_vmax_m_s = <double>mdict.get("poiseuille_vmax_m_s", 0.0)

    motion.pulse_n_knots = <int32_t>mdict.get("pulse_n_knots", 0)
    motion.pulse_step = <int32_t>mdict.get("pulse_step", 0)
    motion.pulse_hold = <int32_t>mdict.get("pulse_hold", 0)
    motion.pulse_times_s = _opt_f64(refs, "m_pulse_times", mdict.get("pulse_times_s"))
    motion.pulse_values = _opt_f64(refs, "m_pulse_values", mdict.get("pulse_values"))

    motion.scalar_diffusivity_m2_s = <double>mdict.get("scalar_diffusivity_m2_s", 0.0)
    motion.diff_is_anisotropic = 1 if mdict.get("diff_is_anisotropic", False) else 0
    schol = mdict.get("scalar_diff_chol", (0.0, 0.0, 0.0, 0.0, 0.0, 0.0))
    for i in range(6):
        motion.scalar_diff_chol[i] = <double>schol[i]
    motion.barrier_transmission_prob = <double>mdict.get("barrier_transmission_prob", 0.0)
    motion.barrier_permeability_m_s = <double>mdict.get("barrier_permeability_m_s", 0.0)
    motion.scalar_pseudo_diffusivity_m2_s = <double>mdict.get("scalar_pseudo_diffusivity_m2_s", 0.0)
    motion.blood_pool_idx = <int32_t>mdict.get("blood_pool_idx", 0)
    motion.breath_rate_hz = <double>mdict.get("breath_rate_hz", 0.0)
    motion.breath_phase_rad = <double>mdict.get("breath_phase_rad", 0.0)
    motion.breath_env_axis = <int32_t>mdict.get("breath_env_axis", 2)
    motion.breath_env_center_m = <double>mdict.get("breath_env_center_m", 0.0)
    motion.breath_env_sigma_m = <double>mdict.get("breath_env_sigma_m", 0.0)

    # Vascular arrays
    cdef cnp.ndarray segs_arr
    cdef cnp.ndarray edges_arr
    cdef cnp.ndarray nodes_arr
    if mdict.get("segs") is not None:
        segs_arr = np.ascontiguousarray(mdict["segs"], dtype=VESSEL_SEG_DTYPE)
        refs["m_segs"] = segs_arr
        motion.n_segs = <int32_t>segs_arr.shape[0]
        motion.segs = <const bloch_vessel_seg_t *>segs_arr.data if motion.n_segs > 0 else NULL
    if mdict.get("edges") is not None:
        edges_arr = np.ascontiguousarray(mdict["edges"], dtype=VESSEL_EDGE_DTYPE)
        refs["m_edges"] = edges_arr
        motion.n_edges = <int32_t>edges_arr.shape[0]
        motion.edges = <const bloch_vessel_edge_t *>edges_arr.data if motion.n_edges > 0 else NULL
    if mdict.get("nodes") is not None:
        nodes_arr = np.ascontiguousarray(mdict["nodes"], dtype=VESSEL_NODE_DTYPE)
        refs["m_nodes"] = nodes_arr
        motion.n_nodes = <int32_t>nodes_arr.shape[0]
        motion.nodes = <const bloch_vessel_node_t *>nodes_arr.data if motion.n_nodes > 0 else NULL

    motion.out_edges = _opt_i32(refs, "m_out_edges", mdict.get("out_edges"))
    motion.out_cdf = _opt_f64(refs, "m_out_cdf", mdict.get("out_cdf"))
    motion.n_out_edges = <int32_t>(refs["m_out_edges"].size if "m_out_edges" in refs else 0)
    motion.organ_voxel_offset = _opt_i32(refs, "m_org_off", mdict.get("organ_voxel_offset"))
    motion.organ_voxel_count = _opt_i32(refs, "m_org_cnt", mdict.get("organ_voxel_count"))
    motion.n_organs = <int32_t>(refs["m_org_off"].size if "m_org_off" in refs else 0)
    motion.organ_voxel_pos_m = _opt_f64(refs, "m_org_pos", mdict.get("organ_voxel_pos_m"))
    motion.organ_voxel_cdf = _opt_f64(refs, "m_org_cdf", mdict.get("organ_voxel_cdf"))
    motion.n_organ_voxels = <int32_t>(refs["m_org_cdf"].size if "m_org_cdf" in refs else 0)
    motion.recirculation = 1 if mdict.get("recirculation", True) else 0
    motion.injection_edge_idx = <int32_t>mdict.get("injection_edge_idx", 0)

    run.motion = motion
