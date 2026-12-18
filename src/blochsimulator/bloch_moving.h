/* bloch_moving.h - Shared ABI for Lagrangian moving-spin CPU and Metal GPU backends.
 *
 * Supports both single-pool Sequence Mode (flow, phase-contrast, TOF, breathing,
 * Brownian diffusion) and multi-pool dynamic perfusion after injection (up to 6
 * pools, vascular-graph centerline advection, capillary extravasation, tissue
 * metabolism kPL/kPA, venous return & recirculation).
 */
#ifndef BLOCHSIMULATOR_BLOCH_MOVING_H
#define BLOCHSIMULATOR_BLOCH_MOVING_H

#include <stddef.h>
#include <stdint.h>
#include "bloch_bytecode.h"

#ifdef __cplusplus
extern "C" {
#endif

#define BLOCH_MOV_MAX_POOLS 8

/* Motion capability flags (must match blochsimulator.motion) */
#define BLOCH_MOT_VELOCITY  (1u << 0)
#define BLOCH_MOT_DIFFUSION (1u << 1)
#define BLOCH_MOT_BREATHING (1u << 2)
#define BLOCH_MOT_VASCULAR  (1u << 3)

/* Boundary conditions (must match blochsimulator.motion) */
#define BLOCH_BC_OPEN     0
#define BLOCH_BC_PERIODIC 1
#define BLOCH_BC_ABSORB   2
#define BLOCH_BC_REFLECT  3

/* Particle compartments (must match blochsimulator.motion) */
#define BLOCH_COMP_UNBORN      0
#define BLOCH_COMP_VESSEL      1
#define BLOCH_COMP_CAPILLARY   2
#define BLOCH_COMP_TISSUE      3
#define BLOCH_COMP_EXITED      4
#define BLOCH_COMP_STATIC      5
#define BLOCH_COMP_FLOW        6
#define BLOCH_COMP_IVIM_PSEUDO 7

/* Polyline segment for vascular graph (32 bytes, C/MSL identical) */
typedef struct {
    float p0[3];
    float seg_len_m;
    float dir[3];
    float cum_s_m;
} bloch_vessel_seg_t;

/* Directed vascular edge (32 bytes, C/MSL identical) */
typedef struct {
    int32_t seg_offset;
    int32_t seg_count;
    int32_t dst_node;
    int32_t kind;             /* 0=arterial, 1=venous */
    float total_len_m;
    float radius_m;
    float mean_vel_m_s;
    float profile_exp;        /* 0=plug, 2=Poiseuille */
} bloch_vessel_edge_t;

/* Vascular graph node (48 bytes, C/MSL identical) */
typedef struct {
    int32_t out_edge_offset;
    int32_t out_edge_count;
    int32_t organ_id;         /* -1 for junction/injection, >= 0 for organ bed */
    int32_t is_return_sink;   /* 1 if venous return exits here when recirculation=0 */
    float pos_m[3];
    float capillary_mtt_s;
    float extrav_rate_s_inv;
    float washout_rate_s_inv;
    float pad0;
    float pad1;
} bloch_vessel_node_t;

/* 3D field grid descriptor passed to CPU / Metal backends */
typedef struct {
    int32_t nx;
    int32_t ny;
    int32_t nz;
    int32_t ncoils;
    double inv_affine[12];    /* 3x4 row-major matrix mapping xyz_m -> (fi, fj, fk) */
    double voxel_size_m[3];   /* physical voxel spacing for sub-voxel organ jitter */

    /* Optional 3D scalar/vector field pointers of size nx*ny*nz (row-major i,j,k), or NULL */
    const double *b0_hz;           /* static B0 off-resonance in Hz */
    const double *pool_chem_hz;    /* (npools, nx*ny*nz) chemical shift maps in Hz, or NULL */
    const double *tx_re;           /* spatial Tx B1+ real */
    const double *tx_im;           /* spatial Tx B1+ imag */
    const double *rx_re;           /* (ncoils, nx*ny*nz) spatial Rx real, or NULL (unity) */
    const double *rx_im;           /* (ncoils, nx*ny*nz) spatial Rx imag, or NULL */
    const double *vel_x;           /* 3D velocity x (m/s) */
    const double *vel_y;           /* 3D velocity y (m/s) */
    const double *vel_z;           /* 3D velocity z (m/s) */
    const double *diffusivity;     /* 3D diffusivity map (m^2/s) */
    const double *diff_chol;       /* (6, nx*ny*nz) SoA lower Cholesky [L00,L10,L11,L20,L21,L22] */
    const double *pseudo_diffusivity; /* 3D IVIM pseudodiffusivity D* map (m^2/s) */
    const double *r1_map;          /* 3D R1 map (1/s) for single-pool spatial sampling */
    const double *r2_map;          /* 3D R2 map (1/s) for single-pool spatial sampling */
    const double *conv_maps;       /* (npools-1, nx*ny*nz) precursor->product rates (1/s) */
    const int32_t *restricted_mask;/* 3D compartment mask for restricted diffusion, or NULL */
    const int32_t *contrast_compartment_map; /* 3D contrast compartment (-1 or 0..C-1), or NULL */
} bloch_moving_grid_t;

/* Motion model parameters */
typedef struct {
    uint32_t motion_flags;
    uint32_t seed;
    uint32_t particle_id_offset; /* global spin index offset across chunks */
    int32_t boundary_mode;       /* BLOCH_BC_* */
    double max_motion_dt_s;
    double idle_max_motion_dt_s; /* <= 0 disables coarser idle substepping */

    /* Constant / analytic velocity */
    double const_vel[3];
    int32_t poiseuille_axis;     /* -1 if disabled, else 0/1/2 */
    double poiseuille_center[2];
    double poiseuille_radius_m;
    double poiseuille_vmax_m_s;
    double bounds_min[3];
    double bounds_max[3];

    /* Optional pulsatility time curve (piecewise linear/step, held or zero outside) */
    int32_t pulse_n_knots;
    int32_t pulse_step;
    int32_t pulse_hold;
    const double *pulse_times_s;
    const double *pulse_values;

    /* Scalar isotropic / anisotropic DTI / barrier / IVIM diffusion */
    double scalar_diffusivity_m2_s;
    int32_t diff_is_anisotropic;
    double scalar_diff_chol[6];       /* [L00, L10, L11, L20, L21, L22] */
    double barrier_transmission_prob; /* [0, 1] direct transmission probability */
    double barrier_permeability_m_s;  /* physical permeability kappa (m/s), >0 overrides prob */
    double scalar_pseudo_diffusivity_m2_s; /* scalar IVIM D* (m^2/s) */
    int32_t blood_pool_idx;           /* target pool index for vascular birth/blood */

    /* Breathing deformation */
    double breath_rate_hz;
    double breath_amp[3];
    double breath_phase_rad;
    int32_t breath_env_axis;
    double breath_env_center_m;
    double breath_env_sigma_m;   /* <= 0 disables Gaussian envelope */

    /* Vascular graph & organ capillary tables (used when BLOCH_MOT_VASCULAR set) */
    int32_t n_segs;
    int32_t n_edges;
    int32_t n_nodes;
    int32_t n_out_edges;
    int32_t n_organs;
    int32_t n_organ_voxels;
    int32_t recirculation;
    int32_t injection_edge_idx;
    const bloch_vessel_seg_t *segs;
    const bloch_vessel_edge_t *edges;
    const bloch_vessel_node_t *nodes;
    const int32_t *out_edges;
    const double *out_cdf;
    const int32_t *organ_voxel_offset;
    const int32_t *organ_voxel_count;
    const double *organ_voxel_pos_m; /* (n_organ_voxels, 3) */
    const double *organ_voxel_cdf;   /* (n_organ_voxels,) */
} bloch_moving_motion_t;

/* Complete execution bundle for one chunk of moving particles */
typedef struct {
    int64_t nparticles;
    int32_t npools;
    int32_t track_conc;
    int32_t ncoils;
    int32_t use_grid_fields;     /* 1 = sample B0/Tx/Rx/R1/R2 from grid at r(t) */
    double conversion_start_s;

    /* Pool constants (used for multi-pool, or fallback when per-spin/grid absent) */
    double pool_r1[BLOCH_MOV_MAX_POOLS];
    double pool_r2[BLOCH_MOV_MAX_POOLS];
    double pool_offset_hz[BLOCH_MOV_MAX_POOLS];
    double equilibrium;

    /* Per-particle baseline parameters (SoA, length nparticles) */
    double *px;                  /* in/out base position x (m) */
    double *py;                  /* in/out base position y (m) */
    double *pz;                  /* in/out base position z (m) */
    const double *r1;            /* per-particle R1 (single-pool fallback), or NULL */
    const double *r2;            /* per-particle R2 (single-pool fallback), or NULL */
    const double *df;            /* per-particle extra off-resonance (Hz), or NULL */
    const double *weight;        /* per-particle signal / concentration weight */
    const double *eq_mz;         /* per-particle eq_mz (single-pool), or NULL */
    const double *tx_re;         /* per-particle fallback Tx real, or NULL */
    const double *tx_im;         /* per-particle fallback Tx imag, or NULL */
    const double *rx_re;         /* (ncoils, nparticles) fallback Rx real, or NULL */
    const double *rx_im;         /* (ncoils, nparticles) fallback Rx imag, or NULL */

    /* Bolus / vascular per-particle state (in/out, NULL if non-vascular) */
    const double *birth_time_s;
    const double *init_pol;
    int32_t *edge_id;
    double *edge_s_m;
    const double *radial_norm;
    const double *azimuth;
    int32_t *compartment;

    /* Magnetization & concentration state (in/out):
     * mx, my, mz: (npools, nparticles)
     * mc:         (npools, nparticles) or NULL if track_conc == 0
     */
    double *mx;
    double *my;
    double *mz;
    double *mc;

    /* Sequence bytecode */
    const bloch_op_t *ops;
    const double *op_t_start_s;
    int32_t nops;
    const bloch_rf_step_t *rf_steps;
    int32_t nrf_steps;

    /* ADC outputs (accumulated in place, demodulated on host in FP64) */
    const double *adc_demod_re;
    const double *adc_demod_im;
    double *sig_re;              /* (npools, ncoils, nadc) */
    double *sig_im;              /* (npools, ncoils, nadc) */
    int32_t nadc;

    /* Optional checkpoint outputs (length ncheckpoints * ...):
     * ckpt_mx/my/mz: (ncheckpoints, npools, nparticles)
     * ckpt_mc:       (ncheckpoints, npools, nparticles) or NULL
     * ckpt_px/py/pz: (ncheckpoints, nparticles) physical positions (m)
     * ckpt_comp:     (ncheckpoints, nparticles) int32 compartment
     */
    double *ckpt_mx;
    double *ckpt_my;
    double *ckpt_mz;
    double *ckpt_mc;
    double *ckpt_px;
    double *ckpt_py;
    double *ckpt_pz;
    int32_t *ckpt_comp;
    int32_t ncheckpoints;

    /* Final physical positions output (optional, includes breathing at end time) */
    double *final_phys_px;
    double *final_phys_py;
    double *final_phys_pz;

    /* Grid and motion descriptors */
    const bloch_moving_grid_t *grid;
    const bloch_moving_motion_t *motion;

    /* Optional time-dependent DCE contrast relaxation (dR1, dR2 in 1/s) */
    int32_t contrast_n_epochs;
    int32_t contrast_n_compartments;
    int32_t contrast_epoch0;
    int32_t contrast_arterial_comp;  /* >=0 maps arterial VESSEL & CAPILLARY directly */
    int32_t contrast_venous_comp;    /* >=0 maps venous VESSEL directly */
    double contrast_t_offset_s;      /* kinetics_time_offset_s: t_kin = t_seq + offset */
    double contrast_step_s;          /* epoch duration (s) */
    const double *contrast_table;    /* (n_epochs, n_compartments, 2) [dR1, dR2], or NULL */

    int32_t num_threads;
    double *gpu_seconds_out;
} bloch_moving_run_t;

/* Strict Float64 CPU reference executor (OpenMP parallel). Returns 0 on success. */
int bloch_moving_run_cpu(const bloch_moving_run_t *run);

/* Apple Metal GPU executor (returns 0 on success, negative on error). */
int bloch_moving_metal_is_available(void);
int bloch_moving_metal_device_info(
    char *name_buf, int name_buf_size,
    uint64_t *recommended_working_set_bytes,
    int *has_unified_memory
);
int bloch_moving_run_metal(const bloch_moving_run_t *run, char *err_buf, size_t err_buf_size);

#ifdef __cplusplus
}
#endif

#endif /* BLOCHSIMULATOR_BLOCH_MOVING_H */
