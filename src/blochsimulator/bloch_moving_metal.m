/* bloch_moving_metal.m - Native Apple Silicon Metal GPU executor for Lagrangian
 * moving-spin Bloch simulations (flow, perfusion, breathing, Brownian diffusion).
 *
 * Architecture:
 *   - Zero third-party dependencies (Metal.framework + Foundation.framework only).
 *   - Preprocessor-specialized pipelines per (FC_NPOOLS, FC_TRACK_CONC) compiled
 *     with MTLMathModeSafe (IEEE-safe, no fast-math reassociation).
 *   - Double-Single (float2, ~48-bit mantissa) for particle positions (px, py, pz),
 *     gradient/B0 precession phase (sincos_ds), longitudinal magnetization mz[p],
 *     and concentration mc[p].
 *   - Exact bit-compatible Philox-4x32-10 counter-based PRNG matching bloch_moving_cpu.c.
 *   - RK2 midpoint velocity advection + exact correlated Wiener-integral Brownian
 *     diffusion + vascular-graph centerline advection & capillary extravasation.
 *   - Zero-atomic deterministic bucket ADC reduction (<= 64 buckets, simd_sum +
 *     FP64 host final summation & demodulation).
 */

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include "bloch_moving.h"

#include <math.h>
#include <mach/mach_time.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define MOV_ABSENT 0xFFFFFFFFu
#define MOV_TG_SIZE 128u
#define MOV_MAX_BUCKETS 64u

typedef struct {
    float x;
    float y;
} mov_f2_t;

static inline mov_f2_t split_ds(double v) {
    mov_f2_t r;
    if (!isfinite(v)) {
        r.x = (float)v;
        r.y = 0.0f;
        return r;
    }
    float hi = (float)v;
    float lo = (float)(v - (double)hi);
    r.x = hi;
    r.y = lo;
    return r;
}

typedef struct {
    int32_t kind;
    int32_t count;
    int32_t arg0;
    int32_t arg1;
    mov_f2_t t_start;
    mov_f2_t dt;
    mov_f2_t gx;
    mov_f2_t gy;
    mov_f2_t gz;
    float pad0, pad1;
} MovingMetalOp;

typedef struct {
    mov_f2_t dt;
    float rf_re, rf_im;
    mov_f2_t gx;
    mov_f2_t gy;
    mov_f2_t gz;
    float pad0, pad1;
} MovingMetalRfStep;

typedef struct {
    uint32_t nparticles;
    uint32_t nops;
    uint32_t nadc;
    uint32_t ncoils;
    uint32_t ncheckpoints;
    uint32_t n_buckets;
    uint32_t motion_flags;
    uint32_t seed;
    uint32_t particle_id_offset;
    uint32_t use_grid_fields;
    int32_t boundary_mode;
    int32_t poiseuille_axis;

    uint32_t nx, ny, nz;
    uint32_t nvox;

    float max_motion_dt;
    float scalar_diffusivity;
    float equilibrium;
    float conversion_start_s;
    float t_end_seq;
    float idle_max_motion_dt;

    float inv_affine[12];
    float voxel_size[3];
    float pad_f1;

    float const_vel[3];
    float poiseuille_radius;
    float poiseuille_center[2];
    float poiseuille_vmax;
    float pad_f2;
    float bounds_min[3];
    float pad_f3;
    float bounds_max[3];
    float pad_f4;

    int32_t pulse_n_knots;
    int32_t pulse_step;
    int32_t pulse_hold;
    int32_t breath_env_axis;

    float breath_rate_hz;
    float breath_phase_rad;
    float breath_env_center;
    float breath_env_sigma;
    float breath_amp[3];
    float pad_f5;

    float pool_r1[BLOCH_MOV_MAX_POOLS];
    float pool_r2[BLOCH_MOV_MAX_POOLS];
    float pool_offset_hz[BLOCH_MOV_MAX_POOLS];

    /* Vascular & extended diffusion metadata */
    int32_t n_organs;
    int32_t n_edges;
    int32_t recirculation;
    int32_t injection_edge_idx;
    int32_t diff_is_anisotropic;
    int32_t blood_pool_idx;
    float barrier_transmission_prob;
    float barrier_permeability_m_s;
    float scalar_pseudo_diffusivity;
    float scalar_diff_chol[6];
    float pad_diff0;

    /* DCE contrast relaxation metadata */
    int32_t contrast_n_epochs;
    int32_t contrast_n_compartments;
    int32_t contrast_epoch0;
    int32_t contrast_arterial_comp;
    int32_t contrast_venous_comp;
    float contrast_t_offset_s;
    float contrast_step_s;
    float pad_contrast0;

    /* Offsets into part_scalars slab (in floats, MOV_ABSENT if unused) */
    uint32_t off_p_r1;
    uint32_t off_p_r2;
    uint32_t off_p_df;
    uint32_t off_p_weight;
    uint32_t off_p_eq;
    uint32_t off_p_birth;
    uint32_t off_p_init_pol;
    uint32_t off_p_rnorm;
    uint32_t off_p_azim;
    uint32_t off_p_tx_re;
    uint32_t off_p_tx_im;
    uint32_t off_p_rx_re;
    uint32_t off_p_rx_im;

    /* Offsets into grid_f32 slab (in floats, MOV_ABSENT if unused) */
    uint32_t off_g_b0;
    uint32_t off_g_chem;
    uint32_t off_g_tx_re;
    uint32_t off_g_tx_im;
    uint32_t off_g_rx_re;
    uint32_t off_g_rx_im;
    uint32_t off_g_vx;
    uint32_t off_g_vy;
    uint32_t off_g_vz;
    uint32_t off_g_diff;
    uint32_t off_g_diff_chol;
    uint32_t off_g_pseudo_diff;
    uint32_t off_g_r1;
    uint32_t off_g_r2;
    uint32_t off_g_conv;
    uint32_t off_g_contrast_table;

    /* Offsets into grid_i32 slab (in int32s, MOV_ABSENT if unused) */
    uint32_t off_gi_restricted;
    uint32_t off_gi_contrast_comp;

    /* Checkpoint / final output flags & command-buffer op-slice window */
    uint32_t has_ckpt_mc;
    uint32_t has_ckpt_pos;
    uint32_t has_ckpt_comp;
    uint32_t has_final_phys;
    uint32_t op_begin;
    uint32_t op_end;
    uint32_t sub_begin;
    uint32_t sub_end;
} MovingMetalParams;

static NSString *const kMovingMetalSource = @R"MSL(
#include <metal_stdlib>
using namespace metal;

#ifndef FC_NPOOLS
#define FC_NPOOLS 1u
#endif
#ifndef FC_TRACK_CONC
#define FC_TRACK_CONC 0
#endif

constant uint MOV_ABSENT = 0xFFFFFFFFu;
constant float TWO_PI_HI = 6.283185482025146484375f;
constant float TWO_PI_LO = -1.7484555314695172e-07f;
constant float TWO_PI    = 6.283185307179586476925f;
constant float PI_F      = 3.14159265358979323846f;

constant uint MOT_VELOCITY  = 1u << 0;
constant uint MOT_DIFFUSION = 1u << 1;
constant uint MOT_BREATHING = 1u << 2;
constant uint MOT_VASCULAR  = 1u << 3;

constant int BC_OPEN     = 0;
constant int BC_PERIODIC = 1;
constant int BC_ABSORB   = 2;
constant int BC_REFLECT  = 3;

constant int COMP_UNBORN      = 0;
constant int COMP_VESSEL      = 1;
constant int COMP_CAPILLARY   = 2;
constant int COMP_TISSUE      = 3;
constant int COMP_EXITED      = 4;
constant int COMP_STATIC      = 5;
constant int COMP_FLOW        = 6;
constant int COMP_IVIM_PSEUDO = 7;

struct VesselSeg {
    float p0[3];
    float seg_len_m;
    float dir[3];
    float cum_s_m;
};

struct VesselEdge {
    int seg_offset;
    int seg_count;
    int dst_node;
    int kind;
    float total_len_m;
    float radius_m;
    float mean_vel_m_s;
    float profile_exp;
};

struct VesselNode {
    int out_edge_offset;
    int out_edge_count;
    int organ_id;
    int is_return_sink;
    float pos_m[3];
    float capillary_mtt_s;
    float extrav_rate_s_inv;
    float washout_rate_s_inv;
    float pad0;
    float pad1;
};

struct MovingMetalOp {
    int kind;
    int count;
    int arg0;
    int arg1;
    float2 t_start;
    float2 dt;
    float2 gx;
    float2 gy;
    float2 gz;
    float pad0, pad1;
};

struct MovingMetalRfStep {
    float2 dt;
    float rf_re, rf_im;
    float2 gx;
    float2 gy;
    float2 gz;
    float pad0, pad1;
};

struct MovingMetalParams {
    uint nparticles;
    uint nops;
    uint nadc;
    uint ncoils;
    uint ncheckpoints;
    uint n_buckets;
    uint motion_flags;
    uint seed;
    uint particle_id_offset;
    uint use_grid_fields;
    int boundary_mode;
    int poiseuille_axis;

    uint nx, ny, nz;
    uint nvox;

    float max_motion_dt;
    float scalar_diffusivity;
    float equilibrium;
    float conversion_start_s;
    float t_end_seq;
    float idle_max_motion_dt;

    float inv_affine[12];
    float voxel_size[3];
    float pad_f1;

    float const_vel[3];
    float poiseuille_radius;
    float poiseuille_center[2];
    float poiseuille_vmax;
    float pad_f2;
    float bounds_min[3];
    float pad_f3;
    float bounds_max[3];
    float pad_f4;

    int pulse_n_knots;
    int pulse_step;
    int pulse_hold;
    int breath_env_axis;

    float breath_rate_hz;
    float breath_phase_rad;
    float breath_env_center;
    float breath_env_sigma;
    float breath_amp[3];
    float pad_f5;

    float pool_r1[8];
    float pool_r2[8];
    float pool_offset_hz[8];

    int n_organs;
    int n_edges;
    int recirculation;
    int injection_edge_idx;
    int diff_is_anisotropic;
    int blood_pool_idx;
    float barrier_transmission_prob;
    float barrier_permeability_m_s;
    float scalar_pseudo_diffusivity;
    float scalar_diff_chol[6];
    float pad_diff0;

    int contrast_n_epochs;
    int contrast_n_compartments;
    int contrast_epoch0;
    int contrast_arterial_comp;
    int contrast_venous_comp;
    float contrast_t_offset_s;
    float contrast_step_s;
    float pad_contrast0;

    uint off_p_r1;
    uint off_p_r2;
    uint off_p_df;
    uint off_p_weight;
    uint off_p_eq;
    uint off_p_birth;
    uint off_p_init_pol;
    uint off_p_rnorm;
    uint off_p_azim;
    uint off_p_tx_re;
    uint off_p_tx_im;
    uint off_p_rx_re;
    uint off_p_rx_im;

    uint off_g_b0;
    uint off_g_chem;
    uint off_g_tx_re;
    uint off_g_tx_im;
    uint off_g_rx_re;
    uint off_g_rx_im;
    uint off_g_vx;
    uint off_g_vy;
    uint off_g_vz;
    uint off_g_diff;
    uint off_g_diff_chol;
    uint off_g_pseudo_diff;
    uint off_g_r1;
    uint off_g_r2;
    uint off_g_conv;
    uint off_g_contrast_table;

    uint off_gi_restricted;
    uint off_gi_contrast_comp;

    uint has_ckpt_mc;
    uint has_ckpt_pos;
    uint has_ckpt_comp;
    uint has_final_phys;
    uint op_begin;
    uint op_end;
    uint sub_begin;
    uint sub_end;
};

/* =========================================================================
 * Double-Single (float2) arithmetic
 * ========================================================================= */
inline float2 two_sum(float a, float b) {
    float s = a + b;
    float bb = s - a;
    float e = (a - (s - bb)) + (b - bb);
    return float2(s, e);
}

inline float2 two_prod(float a, float b) {
    float p = a * b;
    float e = fma(a, b, -p);
    return float2(p, e);
}

inline float2 ds_add(float2 a, float2 b) {
    float2 s = two_sum(a.x, b.x);
    float2 t = two_sum(a.y, b.y);
    s.y += t.x;
    float2 v = two_sum(s.x, s.y);
    v.y += t.y;
    return two_sum(v.x, v.y);
}

inline float2 ds_add_f(float2 a, float b) {
    float2 s = two_sum(a.x, b);
    s.y += a.y;
    return two_sum(s.x, s.y);
}

inline float2 ds_sub(float2 a, float2 b) {
    return ds_add(a, float2(-b.x, -b.y));
}

inline float2 ds_mul(float2 a, float2 b) {
    float2 p = two_prod(a.x, b.x);
    p.y = fma(a.x, b.y, fma(a.y, b.x, p.y));
    return two_sum(p.x, p.y);
}

inline float2 ds_mul_f(float2 a, float b) {
    float2 p = two_prod(a.x, b);
    p.y = fma(a.y, b, p.y);
    return two_sum(p.x, p.y);
}

inline void sincos_ds_freq(float2 freq, float2 dt, thread float &s, thread float &c) {
    float2 turns = ds_mul(float2(-freq.x, -freq.y), dt);
    float k = rint(turns.x);
    float2 frac = ds_add(turns, float2(-k, 0.0f));
    float2 ang = ds_mul(frac, float2(TWO_PI_HI, TWO_PI_LO));
    float sa = sin(ang.x);
    float ca = cos(ang.x);
    s = fma(ca, ang.y, sa);
    c = fma(-sa, ang.y, ca);
}

/* =========================================================================
 * Philox-4x32-10 PRNG (bit-identical to bloch_moving_cpu.c)
 * ========================================================================= */
inline uint4 philox4x32_10(uint c0, uint c1, uint c2, uint c3, uint k0, uint k1) {
    const uint M0 = 0xD2511F53u;
    const uint M1 = 0xCD9E8D57u;
    const uint W0 = 0x9E3779B9u;
    const uint W1 = 0xBB67AE85u;
    for (int r = 0; r < 10; r++) {
        uint hi0 = mulhi(M0, c0);
        uint lo0 = M0 * c0;
        uint hi1 = mulhi(M1, c2);
        uint lo1 = M1 * c2;
        c0 = hi1 ^ c1 ^ k0;
        c1 = lo1;
        c2 = hi0 ^ c3 ^ k1;
        c3 = lo0;
        k0 += W0;
        k1 += W1;
    }
    return uint4(c0, c1, c2, c3);
}

inline float u32_to_uniform(uint u) {
    return (float(u) + 0.5f) * 2.3283064365386963e-10f;
}

inline void box_muller(uint u0, uint u1, thread float &z0, thread float &z1) {
    float a = max(u32_to_uniform(u0), 1e-37f);
    float b = u32_to_uniform(u1);
    float r = sqrt(-2.0f * log(a));
    float ang = TWO_PI * b;
    z0 = r * cos(ang);
    z1 = r * sin(ang);
}

/* =========================================================================
 * Cancellation-free relaxation & kinetic helpers
 * ========================================================================= */
inline float one_minus_exp_neg(float x) {
    if (fabs(x) < 1e-2f) {
        return x * fma(x, fma(x, fma(x, -(1.0f / 24.0f), (1.0f / 6.0f)), -0.5f), 1.0f);
    }
    return 1.0f - exp(-x);
}

inline float phi1_pos(float x) {
    if (fabs(x) < 5e-2f) {
        return fma(x, fma(x, fma(x, fma(x, (1.0f / 120.0f), -(1.0f / 24.0f)), (1.0f / 6.0f)), -0.5f), 1.0f);
    }
    return (1.0f - exp(-x)) / x;
}

inline float2 apply_decay_ds(float2 z, float rate_dt) {
    if (rate_dt <= 0.0f) return z;
    if (rate_dt < 0.5f) {
        float om = one_minus_exp_neg(rate_dt);
        return ds_add(z, ds_mul_f(z, -om));
    }
    return ds_mul_f(z, exp(-rate_dt));
}

/* =========================================================================
 * 3D Field Grid Sampling (trilinear & nearest)
 * ========================================================================= */
inline void world_to_ijk(
    constant MovingMetalParams &P,
    float x, float y, float z,
    thread float &fi, thread float &fj, thread float &fk
) {
    fi = fma(P.inv_affine[0], x, fma(P.inv_affine[1], y, fma(P.inv_affine[2], z, P.inv_affine[3])));
    fj = fma(P.inv_affine[4], x, fma(P.inv_affine[5], y, fma(P.inv_affine[6], z, P.inv_affine[7])));
    fk = fma(P.inv_affine[8], x, fma(P.inv_affine[9], y, fma(P.inv_affine[10], z, P.inv_affine[11])));
}

inline uint grid_nearest_idx(
    constant MovingMetalParams &P,
    float x, float y, float z,
    thread bool &inside
) {
    float fi, fj, fk;
    world_to_ijk(P, x, y, z, fi, fj, fk);
    inside = (fi >= -0.5f && fi < float(P.nx) - 0.5f &&
              fj >= -0.5f && fj < float(P.ny) - 0.5f &&
              fk >= -0.5f && fk < float(P.nz) - 0.5f);
    int ii = clamp(int(floor(fi + 0.5f)), 0, int(P.nx) - 1);
    int jj = clamp(int(floor(fj + 0.5f)), 0, int(P.ny) - 1);
    int kk = clamp(int(floor(fk + 0.5f)), 0, int(P.nz) - 1);
    return (uint(ii) * P.ny + uint(jj)) * P.nz + uint(kk);
}

inline float sample_grid_trilinear(
    constant MovingMetalParams &P,
    device const float *grid,
    uint base_off,
    float x, float y, float z
) {
    float fi, fj, fk;
    world_to_ijk(P, x, y, z, fi, fj, fk);
    float cx = clamp(fi, 0.0f, float(P.nx - 1u));
    float cy = clamp(fj, 0.0f, float(P.ny - 1u));
    float cz = clamp(fk, 0.0f, float(P.nz - 1u));

    uint i0 = uint(floor(cx));
    uint j0 = uint(floor(cy));
    uint k0 = uint(floor(cz));
    uint i1 = min(i0 + 1u, P.nx - 1u);
    uint j1 = min(j0 + 1u, P.ny - 1u);
    uint k1 = min(k0 + 1u, P.nz - 1u);

    float wx = cx - float(i0);
    float wy = cy - float(j0);
    float wz = cz - float(k0);

    uint sy = P.nz;
    uint sx = P.ny * sy;
    device const float *arr = grid + base_off;

    float c000 = arr[i0 * sx + j0 * sy + k0];
    float c001 = arr[i0 * sx + j0 * sy + k1];
    float c010 = arr[i0 * sx + j1 * sy + k0];
    float c011 = arr[i0 * sx + j1 * sy + k1];
    float c100 = arr[i1 * sx + j0 * sy + k0];
    float c101 = arr[i1 * sx + j0 * sy + k1];
    float c110 = arr[i1 * sx + j1 * sy + k0];
    float c111 = arr[i1 * sx + j1 * sy + k1];

    float c00 = fma(c001 - c000, wz, c000);
    float c01 = fma(c011 - c010, wz, c010);
    float c10 = fma(c101 - c100, wz, c100);
    float c11 = fma(c111 - c110, wz, c110);
    float c0 = fma(c01 - c00, wy, c00);
    float c1 = fma(c11 - c10, wy, c10);
    return fma(c1 - c0, wx, c0);
}

/* =========================================================================
 * Motion helpers
 * ========================================================================= */
inline float eval_pulsatility(
    constant MovingMetalParams &P,
    device const float *pulse_knots,
    float t
) {
    if (P.pulse_n_knots <= 0) return 1.0f;
    int n = P.pulse_n_knots;
    device const float *times = pulse_knots;
    device const float *vals = pulse_knots + n;
    if (t < times[0]) return (P.pulse_hold != 0) ? vals[0] : 0.0f;
    if (t > times[n - 1]) return (P.pulse_hold != 0) ? vals[n - 1] : 0.0f;
    if (n == 1) return vals[0];
    int lo = 0, hi = n - 1;
    while (hi - lo > 1) {
        int mid = lo + (hi - lo) / 2;
        if (times[mid] <= t) lo = mid;
        else hi = mid;
    }
    if (P.pulse_step != 0) return vals[lo];
    float t0 = times[lo], t1 = times[lo + 1];
    float alpha = (t1 > t0) ? ((t - t0) / (t1 - t0)) : 0.0f;
    return fma(vals[lo + 1] - vals[lo], alpha, vals[lo]);
}

inline void eval_velocity(
    constant MovingMetalParams &P,
    device const float *grid_f32,
    device const float *pulse_knots,
    float x, float y, float z, float t,
    thread float &vx, thread float &vy, thread float &vz
) {
    float ux = P.const_vel[0];
    float uy = P.const_vel[1];
    float uz = P.const_vel[2];

    if (P.poiseuille_axis >= 0 && P.poiseuille_radius > 0.0f) {
        float d0, d1;
        if (P.poiseuille_axis == 0) {
            d0 = y - P.poiseuille_center[0];
            d1 = z - P.poiseuille_center[1];
        } else if (P.poiseuille_axis == 1) {
            d0 = x - P.poiseuille_center[0];
            d1 = z - P.poiseuille_center[1];
        } else {
            d0 = x - P.poiseuille_center[0];
            d1 = y - P.poiseuille_center[1];
        }
        float inv_r = 1.0f / P.poiseuille_radius;
        float r2 = (d0 * d0 + d1 * d1) * (inv_r * inv_r);
        if (r2 < 1.0f) {
            float vp = P.poiseuille_vmax * (1.0f - r2);
            if (P.poiseuille_axis == 0) ux += vp;
            else if (P.poiseuille_axis == 1) uy += vp;
            else uz += vp;
        }
    }

    if (P.off_g_vx != MOV_ABSENT) {
        ux += sample_grid_trilinear(P, grid_f32, P.off_g_vx, x, y, z);
        uy += sample_grid_trilinear(P, grid_f32, P.off_g_vy, x, y, z);
        uz += sample_grid_trilinear(P, grid_f32, P.off_g_vz, x, y, z);
    }

    float scale = eval_pulsatility(P, pulse_knots, t);
    vx = ux * scale;
    vy = uy * scale;
    vz = uz * scale;
}

inline void eval_breathing_disp(
    constant MovingMetalParams &P,
    float bx, float by, float bz, float t,
    thread float &dx, thread float &dy, thread float &dz
) {
    if ((P.motion_flags & MOT_BREATHING) == 0u) {
        dx = 0.0f; dy = 0.0f; dz = 0.0f;
        return;
    }
    float s = sin(fma(TWO_PI * P.breath_rate_hz, t, P.breath_phase_rad));
    float env = 1.0f;
    if (P.breath_env_sigma > 0.0f) {
        float coord = (P.breath_env_axis == 0) ? bx : ((P.breath_env_axis == 1) ? by : bz);
        float u = (coord - P.breath_env_center) / P.breath_env_sigma;
        env = exp(-u * u);
    }
    float f = s * env;
    dx = P.breath_amp[0] * f;
    dy = P.breath_amp[1] * f;
    dz = P.breath_amp[2] * f;
}

inline void apply_boundary_axis_ds(
    thread float2 &coord, float lo, float hi, int mode, thread bool &exited, thread bool &wrapped
) {
    float span = hi - lo;
    if (span <= 0.0f || mode == BC_OPEN) return;
    float c = coord.x;
    if (c >= lo && c <= hi) return;
    if (mode == BC_PERIODIC) {
        float rel = fmod(c - lo, span);
        if (rel < 0.0f) rel += span;
        coord = float2(lo + rel, 0.0f);
        wrapped = true;
    } else if (mode == BC_ABSORB) {
        exited = true;
    } else if (mode == BC_REFLECT) {
        float two_span = 2.0f * span;
        float rel = fmod(c - lo, two_span);
        if (rel < 0.0f) rel += two_span;
        if (rel > span) rel = two_span - rel;
        coord = float2(lo + rel, 0.0f);
    }
}

inline void vascular_edge_pos(
    device const VesselSeg *v_segs,
    device const VesselEdge *v_edges,
    int edge_id, float s_m, float r_norm, float azim,
    thread float2 &px, thread float2 &py, thread float2 &pz
) {
    VesselEdge e = v_edges[edge_id];
    int seg_idx = e.seg_offset;
    int seg_end = e.seg_offset + e.seg_count;
    for (int k = e.seg_offset; k < seg_end; k++) {
        seg_idx = k;
        if (s_m <= v_segs[k].cum_s_m + v_segs[k].seg_len_m) break;
    }
    VesselSeg seg = v_segs[seg_idx];
    float local_s = clamp(s_m - seg.cum_s_m, 0.0f, seg.seg_len_m);
    float dx = seg.dir[0], dy = seg.dir[1], dz = seg.dir[2];

    float rx = (fabs(dx) < 0.9f) ? 1.0f : 0.0f;
    float ry = (fabs(dx) < 0.9f) ? 0.0f : 1.0f;
    float ux = -dz * ry;
    float uy = dz * rx;
    float uz = dx * ry - dy * rx;
    float un = sqrt(ux * ux + uy * uy + uz * uz);
    if (un > 1e-12f) {
        float inv = 1.0f / un;
        ux *= inv; uy *= inv; uz *= inv;
    } else {
        ux = 0.0f; uy = 1.0f; uz = 0.0f;
    }
    float vx = dy * uz - dz * uy;
    float vy = dz * ux - dx * uz;
    float vz = dx * uy - dy * ux;

    float rad = r_norm * e.radius_m;
    float ca = cos(azim);
    float sa = sin(azim);
    px = ds_add_f(ds_add_f(float2(seg.p0[0], 0.0f), local_s * dx), rad * (ca * ux + sa * vx));
    py = ds_add_f(ds_add_f(float2(seg.p0[1], 0.0f), local_s * dy), rad * (ca * uy + sa * vy));
    pz = ds_add_f(ds_add_f(float2(seg.p0[2], 0.0f), local_s * dz), rad * (ca * uz + sa * vz));
}

inline int pick_outgoing_edge(
    device const VesselNode *v_nodes,
    device const int *v_out_edges,
    device const float *v_out_cdf,
    int node_id, float u
) {
    VesselNode nd = v_nodes[node_id];
    if (nd.out_edge_count <= 0) return -1;
    int off = nd.out_edge_offset;
    int cnt = nd.out_edge_count;
    for (int k = 0; k < cnt - 1; k++) {
        if (u <= v_out_cdf[off + k]) return v_out_edges[off + k];
    }
    return v_out_edges[off + cnt - 1];
}

inline void sample_organ_position(
    constant MovingMetalParams &P,
    device const int *org_meta,
    device const float *org_pos,
    device const float *org_cdf,
    int organ_id, uint4 rnd,
    thread float2 &px, thread float2 &py, thread float2 &pz
) {
    int off = org_meta[organ_id];
    int cnt = org_meta[P.n_organs + organ_id];
    if (cnt <= 0) return;
    float u = u32_to_uniform(rnd.x);
    int lo = 0, hi = cnt - 1;
    while (lo < hi) {
        int mid = lo + (hi - lo) / 2;
        if (u <= org_cdf[off + mid]) hi = mid;
        else lo = mid + 1;
    }
    int idx = off + lo;
    float jx = (u32_to_uniform(rnd.y) - 0.5f) * P.voxel_size[0];
    float jy = (u32_to_uniform(rnd.z) - 0.5f) * P.voxel_size[1];
    float jz = (u32_to_uniform(rnd.w) - 0.5f) * P.voxel_size[2];
    px = ds_add_f(float2(org_pos[3 * idx + 0], 0.0f), jx);
    py = ds_add_f(float2(org_pos[3 * idx + 1], 0.0f), jy);
    pz = ds_add_f(float2(org_pos[3 * idx + 2], 0.0f), jz);
}

inline void step_vascular(
    constant MovingMetalParams &P,
    device const VesselSeg *v_segs,
    device const VesselEdge *v_edges,
    device const VesselNode *v_nodes,
    device const int *v_out_edges,
    device const float *v_out_cdf,
    device const int *org_meta,
    device const float *org_pos,
    device const float *org_cdf,
    float dt, uint gspin, uint op_idx, uint sub_idx,
    float r_norm, float azim,
    thread int &comp, thread int &edge_id, thread float &edge_s,
    thread float2 &px, thread float2 &py, thread float2 &pz
) {
    float rem_dt = dt;
    int hops = 0;
    while (rem_dt > 0.0f && hops < 16) {
        hops++;
        if (comp == COMP_VESSEL) {
            VesselEdge e = v_edges[edge_id];
            float v = e.mean_vel_m_s;
            if (e.profile_exp > 0.5f) {
                float factor = max(2.0f * (1.0f - r_norm * r_norm), 0.05f);
                v *= factor;
            }
            float dist_left = e.total_len_m - edge_s;
            float travel = v * rem_dt;
            if (travel < dist_left) {
                edge_s += travel;
                rem_dt = 0.0f;
                vascular_edge_pos(v_segs, v_edges, edge_id, edge_s, r_norm, azim, px, py, pz);
            } else {
                float t_used = (v > 0.0f) ? (dist_left / v) : rem_dt;
                rem_dt = max(rem_dt - t_used, 0.0f);
                int dst = e.dst_node;
                VesselNode nd = v_nodes[dst];
                if (P.recirculation == 0 && nd.is_return_sink != 0 && edge_id != P.injection_edge_idx) {
                    comp = COMP_EXITED;
                    return;
                }
                uint4 rnd = philox4x32_10(gspin, op_idx, sub_idx, 100u + uint(hops), P.seed, 0x56415343u);
                if (nd.organ_id >= 0) {
                    comp = COMP_CAPILLARY;
                    edge_id = dst;
                    edge_s = 0.0f;
                    px = float2(nd.pos_m[0], 0.0f);
                    py = float2(nd.pos_m[1], 0.0f);
                    pz = float2(nd.pos_m[2], 0.0f);
                    sample_organ_position(P, org_meta, org_pos, org_cdf, nd.organ_id, rnd, px, py, pz);
                } else {
                    int next_e = pick_outgoing_edge(v_nodes, v_out_edges, v_out_cdf, dst, u32_to_uniform(rnd.x));
                    if (next_e < 0) {
                        comp = COMP_EXITED;
                        return;
                    }
                    edge_id = next_e;
                    edge_s = 0.0f;
                    vascular_edge_pos(v_segs, v_edges, edge_id, 0.0f, r_norm, azim, px, py, pz);
                }
            }
        } else if (comp == COMP_CAPILLARY) {
            VesselNode nd = v_nodes[edge_id];
            float k_ex = (nd.extrav_rate_s_inv > 0.0f) ? nd.extrav_rate_s_inv : 0.0f;
            float k_exit = (nd.capillary_mtt_s > 0.0f) ? (1.0f / nd.capillary_mtt_s) : 0.0f;
            float k_tot = k_ex + k_exit;
            if (k_tot <= 0.0f) {
                rem_dt = 0.0f;
                break;
            }
            uint4 rnd = philox4x32_10(gspin, op_idx, sub_idx, 200u + uint(hops), P.seed, 0x43415049u);
            float u0 = u32_to_uniform(rnd.x);
            float p_event = one_minus_exp_neg(k_tot * rem_dt);
            if (u0 < p_event) {
                float t_hold = -log(max(1.0f - u0, 1e-30f)) / k_tot;
                rem_dt = max(rem_dt - t_hold, 0.0f);
                if (u32_to_uniform(rnd.y) < (k_ex / k_tot)) {
                    comp = COMP_TISSUE;
                } else {
                    int next_e = pick_outgoing_edge(v_nodes, v_out_edges, v_out_cdf, edge_id, u32_to_uniform(rnd.z));
                    if (next_e < 0) {
                        comp = COMP_EXITED;
                        return;
                    }
                    comp = COMP_VESSEL;
                    edge_id = next_e;
                    edge_s = 0.0f;
                    vascular_edge_pos(v_segs, v_edges, edge_id, 0.0f, r_norm, azim, px, py, pz);
                }
            } else {
                rem_dt = 0.0f;
            }
        } else if (comp == COMP_TISSUE) {
            VesselNode nd = v_nodes[edge_id];
            float k_wash = (nd.washout_rate_s_inv > 0.0f) ? nd.washout_rate_s_inv : 0.0f;
            if (k_wash <= 0.0f) {
                rem_dt = 0.0f;
                break;
            }
            uint4 rnd = philox4x32_10(gspin, op_idx, sub_idx, 300u + uint(hops), P.seed, 0x54495353u);
            float u0 = u32_to_uniform(rnd.x);
            float p_wash = one_minus_exp_neg(k_wash * rem_dt);
            if (u0 < p_wash) {
                float t_hold = -log(max(1.0f - u0, 1e-30f)) / k_wash;
                rem_dt = max(rem_dt - t_hold, 0.0f);
                int next_e = pick_outgoing_edge(v_nodes, v_out_edges, v_out_cdf, edge_id, u32_to_uniform(rnd.y));
                if (next_e < 0) {
                    comp = COMP_EXITED;
                    return;
                }
                comp = COMP_VESSEL;
                edge_id = next_e;
                edge_s = 0.0f;
                vascular_edge_pos(v_segs, v_edges, edge_id, 0.0f, r_norm, azim, px, py, pz);
            } else {
                rem_dt = 0.0f;
            }
        } else {
            break;
        }
    }
}

/* =========================================================================
 * RF rotation & Free Bloch step (DS precision)
 * ========================================================================= */
inline void apply_rf_rotation(
    float rf_re, float rf_im, float dt,
    float tx_r, float tx_i,
    thread float mx[FC_NPOOLS], thread float my[FC_NPOOLS], thread float2 mz[FC_NPOOLS]
) {
    float er = rf_re * tx_r - rf_im * tx_i;
    float ei = rf_re * tx_i + rf_im * tx_r;
    float nx = -TWO_PI_HI * er * dt;
    float ny = +TWO_PI_HI * ei * dt;
    float amax = max(fabs(nx), fabs(ny));
    if (amax < 1e-12f) return;
    float ux = nx / amax;
    float uy = ny / amax;
    float norm = sqrt(ux * ux + uy * uy);
    float phi = amax * norm;
    float ax = ux / norm;
    float ay = uy / norm;
    float c = cos(phi);
    float s = sin(phi);
    float hs = sin(0.5f * phi);
    float omc = 2.0f * hs * hs;
    for (uint p = 0; p < FC_NPOOLS; p++) {
        float mz_hi = mz[p].x;
        float par = mx[p] * ax + my[p] * ay;
        float perp = -mx[p] * ay + my[p] * ax;
        float rot = perp * c - mz_hi * s;
        mx[p] = par * ax - rot * ay;
        my[p] = par * ay + rot * ax;
        float2 nz = ds_add(mz[p], ds_mul_f(mz[p], -omc));
        mz[p] = ds_add_f(nz, perp * s);
    }
}

inline void eval_contrast_delta_r(
    constant MovingMetalParams &P,
    device const float *grid_f32,
    device const int *grid_i32,
    int comp,
    int vessel_kind,
    uint vox,
    bool inside,
    float t_mid,
    thread float &dr1_out,
    thread float &dr2_out
) {
    dr1_out = 0.0f;
    dr2_out = 0.0f;
    if (P.off_g_contrast_table == MOV_ABSENT || P.contrast_n_epochs <= 0 ||
        P.contrast_n_compartments <= 0 || P.contrast_step_s <= 0.0f) {
        return;
    }

    int cid = -1;
    if (comp == COMP_VESSEL && vessel_kind >= 0) {
        if (vessel_kind == 0 && P.contrast_arterial_comp >= 0) {
            cid = P.contrast_arterial_comp;
        } else if (vessel_kind == 1 && P.contrast_venous_comp >= 0) {
            cid = P.contrast_venous_comp;
        }
    } else if (comp == COMP_CAPILLARY && P.contrast_arterial_comp >= 0) {
        cid = P.contrast_arterial_comp;
    }
    if (cid < 0 && P.off_gi_contrast_comp != MOV_ABSENT && inside) {
        cid = grid_i32[P.off_gi_contrast_comp + vox];
    }
    if (cid < 0 || cid >= P.contrast_n_compartments) {
        return;
    }

    int ep = int(floor((t_mid + P.contrast_t_offset_s) / P.contrast_step_s)) - P.contrast_epoch0;
    ep = clamp(ep, 0, P.contrast_n_epochs - 1);
    uint idx = P.off_g_contrast_table + (uint(ep) * uint(P.contrast_n_compartments) + uint(cid)) * 2u;
    dr1_out = grid_f32[idx + 0u];
    dr2_out = grid_f32[idx + 1u];
}

inline void apply_free_bloch_step(
    constant MovingMetalParams &P,
    device const float *grid_f32,
    device const int *grid_i32,
    int comp, int vessel_kind,
    float2 dt_ds, float t_mid,
    float2 gx, float2 gy, float2 gz,
    float2 r_eff_x, float2 r_eff_y, float2 r_eff_z,
    float b_x, float b_y, float b_z,
    float spin_r1, float spin_r2, float spin_df, float spin_eq,
    thread float mx[FC_NPOOLS], thread float my[FC_NPOOLS],
    thread float2 mz[FC_NPOOLS], thread float2 mc[FC_NPOOLS]
) {
    float dt = dt_ds.x;
    float b0 = 0.0f;
    uint vox = 0u;
    bool inside = true;
    if (P.use_grid_fields != 0u) {
        if (P.off_g_b0 != MOV_ABSENT) {
            b0 = sample_grid_trilinear(P, grid_f32, P.off_g_b0, r_eff_x.x, r_eff_y.x, r_eff_z.x);
        }
        vox = grid_nearest_idx(P, b_x, b_y, b_z, inside);
    }

    float dr1 = 0.0f, dr2 = 0.0f;
    eval_contrast_delta_r(P, grid_f32, grid_i32, comp, vessel_kind, vox, inside, t_mid, dr1, dr2);

    float2 gfreq = ds_mul(gx, r_eff_x);
    gfreq = ds_add(gfreq, ds_mul(gy, r_eff_y));
    gfreq = ds_add(gfreq, ds_mul(gz, r_eff_z));
    gfreq = ds_add_f(gfreq, b0 + spin_df);

#if (FC_NPOOLS == 1u) && (FC_TRACK_CONC == 0)
    float r1 = ((P.use_grid_fields != 0u && P.off_g_r1 != MOV_ABSENT && inside)
        ? grid_f32[P.off_g_r1 + vox] : spin_r1) + dr1;
    float r2 = ((P.use_grid_fields != 0u && P.off_g_r2 != MOV_ABSENT && inside)
        ? grid_f32[P.off_g_r2 + vox] : spin_r2) + dr2;
    float chem = (P.use_grid_fields != 0u && P.off_g_chem != MOV_ABSENT && inside)
        ? grid_f32[P.off_g_chem + vox] : 0.0f;
    float2 freq = ds_add_f(gfreq, P.pool_offset_hz[0] + chem);
    float s, c;
    sincos_ds_freq(freq, dt_ds, s, c);
    float e2 = exp(-r2 * dt);
    float cr = e2 * c, ci = e2 * s;
    float nx = mx[0] * cr - my[0] * ci;
    float ny = mx[0] * ci + my[0] * cr;
    mx[0] = nx; my[0] = ny;
    float om_e1 = one_minus_exp_neg(r1 * dt);
    float2 z_dec = ds_add(mz[0], ds_mul_f(mz[0], -om_e1));
    mz[0] = ds_add_f(z_dec, spin_eq * om_e1);
#else
    for (uint p = 0; p < FC_NPOOLS; p++) {
        float chem = (P.use_grid_fields != 0u && P.off_g_chem != MOV_ABSENT && inside)
            ? grid_f32[P.off_g_chem + p * P.nvox + vox] : 0.0f;
        float2 freq = ds_add_f(gfreq, P.pool_offset_hz[p] + chem);
        float s, c;
        sincos_ds_freq(freq, dt_ds, s, c);
        float e2 = exp(-(P.pool_r2[p] + dr2) * dt);
        float cr = e2 * c, ci = e2 * s;
        float nx = mx[p] * cr - my[p] * ci;
        float ny = mx[p] * ci + my[p] * cr;
        mx[p] = nx; my[p] = ny;
    }

    bool conv_allowed = (t_mid >= P.conversion_start_s) &&
                        (comp == COMP_TISSUE || comp == COMP_STATIC ||
                         comp == COMP_FLOW || comp == COMP_IVIM_PSEUDO);
    float keff[FC_NPOOLS];
    float ksum = 0.0f;
    for (uint j = 0; j + 1u < FC_NPOOLS; j++) {
        float kv = (conv_allowed && P.off_g_conv != MOV_ABSENT && inside)
            ? grid_f32[P.off_g_conv + j * P.nvox + vox] : 0.0f;
        keff[j] = kv;
        ksum += kv;
    }

    float eq = P.equilibrium;
    bool couple = (FC_TRACK_CONC != 0) && (eq != 0.0f);
    if (couple) {
        for (uint p = 0; p < FC_NPOOLS; p++) {
            mz[p] = ds_sub(mz[p], ds_mul_f(mc[p], eq));
        }
    }

    float a = P.pool_r1[0] + dr1 + ksum;
    float ea = exp(-a * dt);
    float2 prec = mz[0];
    mz[0] = apply_decay_ds(prec, a * dt);
    for (uint j = 0; j + 1u < FC_NPOOLS; j++) {
        float r1b = P.pool_r1[j + 1u] + dr1;
        float eb = exp(-r1b * dt);
        float u = (a - r1b) * dt;
        float ratio = (u >= 0.0f) ? (dt * eb * phi1_pos(u)) : (dt * ea * phi1_pos(-u));
        float2 dec = apply_decay_ds(mz[j + 1u], r1b * dt);
        mz[j + 1u] = ds_add(dec, ds_mul_f(prec, keff[j] * ratio));
    }

#if FC_TRACK_CONC
    float2 cprec = mc[0];
    mc[0] = apply_decay_ds(cprec, ksum * dt);
    float ratio_c = dt * phi1_pos(ksum * dt);
    for (uint j = 0; j + 1u < FC_NPOOLS; j++) {
        mc[j + 1u] = ds_add(mc[j + 1u], ds_mul_f(cprec, keff[j] * ratio_c));
    }
    if (couple) {
        for (uint p = 0; p < FC_NPOOLS; p++) {
            mz[p] = ds_add(mz[p], ds_mul_f(mc[p], eq));
        }
    }
#endif
#endif
}

inline void advance_motion_and_free(
    constant MovingMetalParams &P,
    device const float *grid_f32,
    device const int *grid_i32,
    device const float *pulse_knots,
    device const VesselSeg *v_segs,
    device const VesselEdge *v_edges,
    device const VesselNode *v_nodes,
    device const int *v_out_edges,
    device const float *v_out_cdf,
    device const int *org_meta,
    device const float *org_pos,
    device const float *org_cdf,
    uint gspin, uint op_idx, uint sub_idx,
    float2 t0_ds, float2 dt_ds,
    float2 gx, float2 gy, float2 gz,
    float spin_r1, float spin_r2, float spin_df, float spin_eq,
    float weight, float init_pol, float birth_t,
    float r_norm, float azim,
    thread int &comp, thread int &edge_id, thread float &edge_s,
    thread float2 &px, thread float2 &py, thread float2 &pz,
    thread float mx[FC_NPOOLS], thread float my[FC_NPOOLS],
    thread float2 mz[FC_NPOOLS], thread float2 mc[FC_NPOOLS]
) {
    float dt = dt_ds.x;
    if (dt <= 0.0f) return;

    if (comp == COMP_UNBORN) {
        float t1 = t0_ds.x + dt;
        if (t1 <= birth_t) return;
        float active_dt = min(t1 - birth_t, dt);
        float active_t0 = t1 - active_dt;
        comp = COMP_VESSEL;
        for (uint p = 0; p < FC_NPOOLS; p++) {
            mx[p] = 0.0f; my[p] = 0.0f; mz[p] = float2(0.0f);
            mc[p] = float2(0.0f);
        }
        uint bp = (P.blood_pool_idx >= 0 && uint(P.blood_pool_idx) < FC_NPOOLS)
            ? uint(P.blood_pool_idx) : 0u;
#if FC_TRACK_CONC
        mc[bp] = float2(weight, 0.0f);
        mz[bp] = two_prod(weight, init_pol);
#else
        mz[bp] = float2(init_pol, 0.0f);
#endif
        vascular_edge_pos(v_segs, v_edges, edge_id, edge_s, r_norm, azim, px, py, pz);
        t0_ds = float2(active_t0, 0.0f);
        dt_ds = float2(active_dt, 0.0f);
        dt = active_dt;
    }

    if (comp == COMP_EXITED) return;

    float2 x0 = px, y0 = py, z0 = pz;
    float2 x1 = x0, y1 = y0, z1 = z0;
    float w_ex = 0.0f, w_ey = 0.0f, w_ez = 0.0f;
    float t_mid = t0_ds.x + 0.5f * dt;

    if ((P.motion_flags & MOT_VASCULAR) != 0u &&
        (comp == COMP_VESSEL || comp == COMP_CAPILLARY || comp == COMP_TISSUE)) {
        step_vascular(
            P, v_segs, v_edges, v_nodes, v_out_edges, v_out_cdf,
            org_meta, org_pos, org_cdf,
            dt, gspin, op_idx, sub_idx, r_norm, azim,
            comp, edge_id, edge_s, x1, y1, z1
        );
        if (comp == COMP_EXITED) {
            for (uint p = 0; p < FC_NPOOLS; p++) {
                mx[p] = 0.0f; my[p] = 0.0f; mz[p] = float2(0.0f); mc[p] = float2(0.0f);
            }
            return;
        }
    }

    if ((P.motion_flags & MOT_VELOCITY) != 0u && comp == COMP_FLOW) {
        float vx0, vy0, vz0;
        eval_velocity(P, grid_f32, pulse_knots, x1.x, y1.x, z1.x, t0_ds.x, vx0, vy0, vz0);
        float xm = fma(0.5f * dt, vx0, x1.x);
        float ym = fma(0.5f * dt, vy0, y1.x);
        float zm = fma(0.5f * dt, vz0, z1.x);
        float vxm, vym, vzm;
        eval_velocity(P, grid_f32, pulse_knots, xm, ym, zm, t_mid, vxm, vym, vzm);
        x1 = ds_add_f(x1, vxm * dt);
        y1 = ds_add_f(y1, vym * dt);
        z1 = ds_add_f(z1, vzm * dt);
    }

    if ((P.motion_flags & MOT_DIFFUSION) != 0u && comp != COMP_VESSEL) {
        bool is_ivim = (comp == COMP_IVIM_PSEUDO);
        bool use_tensor = (!is_ivim && P.diff_is_anisotropic != 0);
        bool inside_d = true;
        uint vox0 = 0u;
        if (P.off_g_diff != MOV_ABSENT || P.off_g_diff_chol != MOV_ABSENT ||
            P.off_g_pseudo_diff != MOV_ABSENT || P.off_gi_restricted != MOV_ABSENT) {
            vox0 = grid_nearest_idx(P, x1.x, y1.x, z1.x, inside_d);
        }

        float D_eff = 0.0f;
        float L00 = 0.0f, L10 = 0.0f, L11 = 0.0f, L20 = 0.0f, L21 = 0.0f, L22 = 0.0f;
        bool has_diff = false;
        if (is_ivim) {
            D_eff = P.scalar_pseudo_diffusivity;
            if (P.off_g_pseudo_diff != MOV_ABSENT) {
                D_eff = inside_d ? grid_f32[P.off_g_pseudo_diff + vox0] : 0.0f;
            }
            has_diff = (D_eff > 0.0f);
        } else if (use_tensor) {
            if (P.off_g_diff_chol != MOV_ABSENT) {
                if (inside_d) {
                    uint nv = P.nvox;
                    uint base_c = P.off_g_diff_chol;
                    L00 = grid_f32[base_c + 0u * nv + vox0];
                    L10 = grid_f32[base_c + 1u * nv + vox0];
                    L11 = grid_f32[base_c + 2u * nv + vox0];
                    L20 = grid_f32[base_c + 3u * nv + vox0];
                    L21 = grid_f32[base_c + 4u * nv + vox0];
                    L22 = grid_f32[base_c + 5u * nv + vox0];
                }
            } else {
                L00 = P.scalar_diff_chol[0];
                L10 = P.scalar_diff_chol[1];
                L11 = P.scalar_diff_chol[2];
                L20 = P.scalar_diff_chol[3];
                L21 = P.scalar_diff_chol[4];
                L22 = P.scalar_diff_chol[5];
            }
            D_eff = (L00 * L00 + L10 * L10 + L11 * L11 +
                     L20 * L20 + L21 * L21 + L22 * L22) * (1.0f / 3.0f);
            has_diff = (D_eff > 0.0f);
        } else {
            D_eff = P.scalar_diffusivity;
            if (P.off_g_diff != MOV_ABSENT) {
                D_eff = inside_d ? grid_f32[P.off_g_diff + vox0] : 0.0f;
            }
            has_diff = (D_eff > 0.0f);
        }

        if (has_diff) {
            uint4 r0 = philox4x32_10(gspin, op_idx, sub_idx, 0u, P.seed, 0x44494646u);
            uint4 r1 = philox4x32_10(gspin, op_idx, sub_idx, 1u, P.seed, 0x44494646u);
            float xi1x, xi1y, xi1z, xi2x, xi2y, xi2z;
            box_muller(r0.x, r0.y, xi1x, xi1y);
            box_muller(r0.z, r0.w, xi1z, xi2x);
            box_muller(r1.x, r1.y, xi2y, xi2z);

            float ddx, ddy, ddz, wex, wey, wez;
            if (use_tensor) {
                float s_pos = sqrt(2.0f * dt);
                float s_int = sqrt(dt * (1.0f / 6.0f));
                ddx = s_pos * (L00 * xi1x);
                ddy = s_pos * fma(L10, xi1x, L11 * xi1y);
                ddz = s_pos * fma(L20, xi1x, fma(L21, xi1y, L22 * xi1z));
                wex = s_int * (L00 * xi2x);
                wey = s_int * fma(L10, xi2x, L11 * xi2y);
                wez = s_int * fma(L20, xi2x, fma(L21, xi2y, L22 * xi2z));
            } else {
                float sig_pos = sqrt(2.0f * D_eff * dt);
                float sig_int = sqrt(D_eff * dt * (1.0f / 6.0f));
                ddx = sig_pos * xi1x;
                ddy = sig_pos * xi1y;
                ddz = sig_pos * xi1z;
                wex = sig_int * xi2x;
                wey = sig_int * xi2y;
                wez = sig_int * xi2z;
            }

            float2 cx = ds_add_f(x1, ddx);
            float2 cy = ds_add_f(y1, ddy);
            float2 cz = ds_add_f(z1, ddz);

            bool accept = true;
            if (!is_ivim && P.off_gi_restricted != MOV_ABSENT && inside_d) {
                bool inside_c = true;
                uint vox_c = grid_nearest_idx(P, cx.x, cy.x, cz.x, inside_c);
                if (!inside_c) {
                    accept = false;
                } else if (grid_i32[P.off_gi_restricted + vox_c] != grid_i32[P.off_gi_restricted + vox0]) {
                    float p_trans = P.barrier_transmission_prob;
                    if (P.barrier_permeability_m_s > 0.0f && D_eff > 0.0f) {
                        float alpha = P.barrier_permeability_m_s * sqrt(PI_F * dt / D_eff);
                        p_trans = min(alpha, 1.0f);
                    }
                    if (p_trans <= 0.0f) {
                        accept = false;
                    } else if (p_trans < 1.0f) {
                        accept = (u32_to_uniform(r1.z) < p_trans);
                    }
                }
            }
            if (accept) {
                x1 = cx; y1 = cy; z1 = cz;
                w_ex = wex;
                w_ey = wey;
                w_ez = wez;
            }
        }
    }

    float2 b_mid_x = ds_mul_f(ds_add(x0, x1), 0.5f);
    float2 b_mid_y = ds_mul_f(ds_add(y0, y1), 0.5f);
    float2 b_mid_z = ds_mul_f(ds_add(z0, z1), 0.5f);

    float br_x, br_y, br_z;
    eval_breathing_disp(P, b_mid_x.x, b_mid_y.x, b_mid_z.x, t_mid, br_x, br_y, br_z);
    float2 r_eff_x = ds_add_f(b_mid_x, w_ex + br_x);
    float2 r_eff_y = ds_add_f(b_mid_y, w_ey + br_y);
    float2 r_eff_z = ds_add_f(b_mid_z, w_ez + br_z);

    int vessel_kind = -1;
    if (comp == COMP_VESSEL && edge_id >= 0 && edge_id < P.n_edges) {
        vessel_kind = v_edges[edge_id].kind;
    }

    apply_free_bloch_step(
        P, grid_f32, grid_i32, comp, vessel_kind, dt_ds, t_mid, gx, gy, gz,
        r_eff_x, r_eff_y, r_eff_z,
        b_mid_x.x, b_mid_y.x, b_mid_z.x,
        spin_r1, spin_r2, spin_df, spin_eq,
        mx, my, mz, mc
    );

    if ((P.motion_flags & MOT_VASCULAR) == 0u && comp == COMP_FLOW && P.boundary_mode != BC_OPEN) {
        bool exited = false;
        bool wrapped = false;
        apply_boundary_axis_ds(x1, P.bounds_min[0], P.bounds_max[0], P.boundary_mode, exited, wrapped);
        apply_boundary_axis_ds(y1, P.bounds_min[1], P.bounds_max[1], P.boundary_mode, exited, wrapped);
        apply_boundary_axis_ds(z1, P.bounds_min[2], P.bounds_max[2], P.boundary_mode, exited, wrapped);
        if (exited) {
            comp = COMP_EXITED;
            for (uint p = 0; p < FC_NPOOLS; p++) {
                mx[p] = 0.0f; my[p] = 0.0f; mz[p] = float2(0.0f); mc[p] = float2(0.0f);
            }
            return;
        }
        if (wrapped) {
            for (uint p = 0; p < FC_NPOOLS; p++) {
                mx[p] = 0.0f;
                my[p] = 0.0f;
#if (FC_NPOOLS == 1u) && (FC_TRACK_CONC == 0)
                mz[p] = float2(spin_eq, 0.0f);
#elif FC_TRACK_CONC
                mz[p] = ds_mul_f(mc[p], P.equilibrium);
#else
                mz[p] = float2(P.equilibrium, 0.0f);
#endif
            }
        }
    }

    px = x1; py = y1; pz = z1;
}

/* =========================================================================
 * Main Metal Kernel
 * ========================================================================= */
kernel void bloch_moving_metal_kernel(
    constant MovingMetalParams &P        [[buffer(0)]],
    device float2 *px_arr                [[buffer(1)]],
    device float2 *py_arr                [[buffer(2)]],
    device float2 *pz_arr                [[buffer(3)]],
    device float *mx_arr                 [[buffer(4)]],
    device float *my_arr                 [[buffer(5)]],
    device float2 *mz_arr                [[buffer(6)]],
    device float2 *mc_arr                [[buffer(7)]],
    device int *comp_arr                 [[buffer(8)]],
    device int *edge_id_arr              [[buffer(9)]],
    device float *edge_s_arr             [[buffer(10)]],
    device const float *part_scalars     [[buffer(11)]],
    device const float *grid_f32         [[buffer(12)]],
    device const int *grid_i32           [[buffer(13)]],
    device const MovingMetalOp *ops      [[buffer(14)]],
    device const MovingMetalRfStep *rfs  [[buffer(15)]],
    device const float *pulse_knots      [[buffer(16)]],
    device const VesselSeg *v_segs       [[buffer(17)]],
    device const VesselEdge *v_edges     [[buffer(18)]],
    device const VesselNode *v_nodes     [[buffer(19)]],
    device const int *v_out_edges        [[buffer(20)]],
    device const float *v_out_cdf        [[buffer(21)]],
    device const int *org_meta           [[buffer(22)]],
    device const float *org_pos          [[buffer(23)]],
    device const float *org_cdf          [[buffer(24)]],
    device float *adc_buckets_r          [[buffer(25)]],
    device float *adc_buckets_i          [[buffer(26)]],
    device float *ckpt_m                 [[buffer(27)]],
    device float *ckpt_pos               [[buffer(28)]],
    device int *ckpt_comp                [[buffer(29)]],
    uint tg_id     [[threadgroup_position_in_grid]],
    uint lid       [[thread_position_in_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id   [[simdgroup_index_in_threadgroup]]
) {
    /* 4 SIMD groups (128 threads/TG) */
    threadgroup float tg_r[4];
    threadgroup float tg_i[4];

    const uint N = P.nparticles;
    const uint nadc = P.nadc;
    const uint ncoils = P.ncoils;
    const size_t bucket_stride = (size_t)FC_NPOOLS * (size_t)ncoils * (size_t)nadc;

    device float *out_r = adc_buckets_r + (size_t)tg_id * bucket_stride;
    device float *out_i = adc_buckets_i + (size_t)tg_id * bucket_stride;
    if (P.op_begin == 0u && P.sub_begin == 0u) {
        for (size_t idx = lid; idx < bucket_stride; idx += 128u) {
            out_r[idx] = 0.0f;
            out_i[idx] = 0.0f;
        }
        threadgroup_barrier(mem_flags::mem_device);
    }

    uint n_blocks = (N + 127u) / 128u;
    uint blocks_per_tg = (n_blocks + P.n_buckets - 1u) / P.n_buckets;
    uint blk_start = tg_id * blocks_per_tg;
    uint blk_end = min(n_blocks, blk_start + blocks_per_tg);

    for (uint blk = blk_start; blk < blk_end; blk++) {
        uint sid = blk * 128u + lid;
        bool active = (sid < N);
        uint gspin = P.particle_id_offset + sid;

        float2 px = active ? px_arr[sid] : float2(0.0f);
        float2 py = active ? py_arr[sid] : float2(0.0f);
        float2 pz = active ? pz_arr[sid] : float2(0.0f);

        float spin_r1 = (active && P.off_p_r1 != MOV_ABSENT) ? part_scalars[P.off_p_r1 + sid] : P.pool_r1[0];
        float spin_r2 = (active && P.off_p_r2 != MOV_ABSENT) ? part_scalars[P.off_p_r2 + sid] : P.pool_r2[0];
        float spin_df = (active && P.off_p_df != MOV_ABSENT) ? part_scalars[P.off_p_df + sid] : 0.0f;
        float weight  = (active && P.off_p_weight != MOV_ABSENT) ? part_scalars[P.off_p_weight + sid] : 1.0f;
        float spin_eq = (active && P.off_p_eq != MOV_ABSENT) ? part_scalars[P.off_p_eq + sid] : P.equilibrium;
        float birth_t = (active && P.off_p_birth != MOV_ABSENT) ? part_scalars[P.off_p_birth + sid] : -1e30f;
        float init_pol = (active && P.off_p_init_pol != MOV_ABSENT) ? part_scalars[P.off_p_init_pol + sid] : 1.0f;
        float r_norm  = (active && P.off_p_rnorm != MOV_ABSENT) ? part_scalars[P.off_p_rnorm + sid] : 0.0f;
        float azim    = (active && P.off_p_azim != MOV_ABSENT) ? part_scalars[P.off_p_azim + sid] : 0.0f;

        int comp = active ? comp_arr[sid] : COMP_EXITED;
        int edge_id = active ? edge_id_arr[sid] : 0;
        float edge_s = active ? edge_s_arr[sid] : 0.0f;

        float mx[FC_NPOOLS];
        float my[FC_NPOOLS];
        float2 mz[FC_NPOOLS];
        float2 mc[FC_NPOOLS];
        for (uint p = 0; p < FC_NPOOLS; p++) {
            mx[p] = active ? mx_arr[p * N + sid] : 0.0f;
            my[p] = active ? my_arr[p * N + sid] : 0.0f;
            mz[p] = active ? mz_arr[p * N + sid] : float2(0.0f);
            mc[p] = (active && FC_TRACK_CONC != 0) ? mc_arr[p * N + sid] : float2(0.0f);
        }

        for (uint k = P.op_begin; k < P.op_end; k++) {
            MovingMetalOp op = ops[k];
            if (op.kind == 0) { // OP_FREE
                if (active && op.dt.x > 0.0f) {
                    float step_cap = (op.gx.x == 0.0f && op.gx.y == 0.0f &&
                                      op.gy.x == 0.0f && op.gy.y == 0.0f &&
                                      op.gz.x == 0.0f && op.gz.y == 0.0f)
                        ? P.idle_max_motion_dt : P.max_motion_dt;
                    uint n_sub = 1u;
                    if (P.motion_flags != 0u && op.dt.x > step_cap * (1.0f + 1e-5f)) {
                        n_sub = max(1u, uint(ceil(op.dt.x / step_cap - 1e-5f)));
                    }
                    uint s0 = (k == P.op_begin) ? min(n_sub, P.sub_begin) : 0u;
                    uint s1 = (k + 1u == P.op_end) ? min(n_sub, P.sub_end) : n_sub;
                    if (n_sub == 1u) {
                        if (s0 == 0u && s1 > 0u) {
                            advance_motion_and_free(
                                P, grid_f32, grid_i32, pulse_knots,
                                v_segs, v_edges, v_nodes, v_out_edges, v_out_cdf,
                                org_meta, org_pos, org_cdf,
                                gspin, k, 0u, op.t_start, op.dt,
                                op.gx, op.gy, op.gz,
                                spin_r1, spin_r2, spin_df, spin_eq,
                                weight, init_pol, birth_t, r_norm, azim,
                                comp, edge_id, edge_s, px, py, pz,
                                mx, my, mz, mc
                            );
                        }
                    } else if (s1 > s0) {
                        float inv_n = 1.0f / float(n_sub);
                        float2 h_ds = ds_mul_f(op.dt, inv_n);
                        for (uint sub = s0; sub < s1; sub++) {
                            float2 t_sub = ds_add(op.t_start, ds_mul_f(h_ds, float(sub)));
                            advance_motion_and_free(
                                P, grid_f32, grid_i32, pulse_knots,
                                v_segs, v_edges, v_nodes, v_out_edges, v_out_cdf,
                                org_meta, org_pos, org_cdf,
                                gspin, k, sub, t_sub, h_ds,
                                op.gx, op.gy, op.gz,
                                spin_r1, spin_r2, spin_df, spin_eq,
                                weight, init_pol, birth_t, r_norm, azim,
                                comp, edge_id, edge_s, px, py, pz,
                                mx, my, mz, mc
                            );
                        }
                    }
                }
            } else if (op.kind == 2) { // OP_RF_BLOCK
                if (active && op.count > 0) {
                    uint count_u = uint(op.count);
                    uint j0 = (k == P.op_begin) ? min(count_u, P.sub_begin) : 0u;
                    uint j1 = (k + 1u == P.op_end) ? min(count_u, P.sub_end) : count_u;
                    int base = op.arg0;
                    float2 t_cur = op.t_start;
                    for (uint j = 0u; j < j0; j++) {
                        t_cur = ds_add(t_cur, rfs[base + int(j)].dt);
                    }
                    for (uint j = j0; j < j1; j++) {
                        MovingMetalRfStep st = rfs[base + int(j)];
                        float2 h_ds = ds_mul_f(st.dt, 0.5f);
                        advance_motion_and_free(
                            P, grid_f32, grid_i32, pulse_knots,
                            v_segs, v_edges, v_nodes, v_out_edges, v_out_cdf,
                            org_meta, org_pos, org_cdf,
                            gspin, k, 2u * j, t_cur, h_ds,
                            st.gx, st.gy, st.gz,
                            spin_r1, spin_r2, spin_df, spin_eq,
                            weight, init_pol, birth_t, r_norm, azim,
                            comp, edge_id, edge_s, px, py, pz,
                            mx, my, mz, mc
                        );
                        if (comp != COMP_UNBORN && comp != COMP_EXITED) {
                            float br_x, br_y, br_z;
                            eval_breathing_disp(P, px.x, py.x, pz.x, t_cur.x + h_ds.x, br_x, br_y, br_z);
                            float tx_r = 1.0f, tx_i = 0.0f;
                            if (P.use_grid_fields != 0u && P.off_g_tx_re != MOV_ABSENT) {
                                tx_r = sample_grid_trilinear(P, grid_f32, P.off_g_tx_re, px.x + br_x, py.x + br_y, pz.x + br_z);
                                tx_i = sample_grid_trilinear(P, grid_f32, P.off_g_tx_im, px.x + br_x, py.x + br_y, pz.x + br_z);
                            } else if (P.off_p_tx_re != MOV_ABSENT) {
                                tx_r = part_scalars[P.off_p_tx_re + sid];
                                tx_i = part_scalars[P.off_p_tx_im + sid];
                            }
                            apply_rf_rotation(st.rf_re, st.rf_im, st.dt.x, tx_r, tx_i, mx, my, mz);
                        }
                        advance_motion_and_free(
                            P, grid_f32, grid_i32, pulse_knots,
                            v_segs, v_edges, v_nodes, v_out_edges, v_out_cdf,
                            org_meta, org_pos, org_cdf,
                            gspin, k, 2u * j + 1u, ds_add(t_cur, h_ds), h_ds,
                            st.gx, st.gy, st.gz,
                            spin_r1, spin_r2, spin_df, spin_eq,
                            weight, init_pol, birth_t, r_norm, azim,
                            comp, edge_id, edge_s, px, py, pz,
                            mx, my, mz, mc
                        );
                        t_cur = ds_add(t_cur, st.dt);
                    }
                }
            } else if (op.kind == 3) { // OP_CRUSH
                if (active) {
                    for (uint p = 0; p < FC_NPOOLS; p++) {
                        mx[p] = 0.0f;
                        my[p] = 0.0f;
                    }
                }
            } else if (op.kind == 6) { // OP_ADC
                uint adc_idx = uint(op.arg0);
                bool emit = active && (comp != COMP_UNBORN) && (comp != COMP_EXITED);
                float phys_x = 0.0f, phys_y = 0.0f, phys_z = 0.0f;
                if (emit) {
                    float br_x, br_y, br_z;
                    eval_breathing_disp(P, px.x, py.x, pz.x, op.t_start.x, br_x, br_y, br_z);
                    phys_x = px.x + br_x;
                    phys_y = py.x + br_y;
                    phys_z = pz.x + br_z;
                }
                float sig_w = (FC_TRACK_CONC != 0) ? 1.0f : weight;
                for (uint coil = 0; coil < ncoils; coil++) {
                    float wr = 0.0f, wi = 0.0f;
                    if (emit) {
                        float rx_r = 1.0f, rx_i = 0.0f;
                        if (P.use_grid_fields != 0u && P.off_g_rx_re != MOV_ABSENT) {
                            rx_r = sample_grid_trilinear(P, grid_f32, P.off_g_rx_re + coil * P.nvox, phys_x, phys_y, phys_z);
                            rx_i = sample_grid_trilinear(P, grid_f32, P.off_g_rx_im + coil * P.nvox, phys_x, phys_y, phys_z);
                        } else if (P.off_p_rx_re != MOV_ABSENT) {
                            rx_r = part_scalars[P.off_p_rx_re + coil * N + sid];
                            rx_i = part_scalars[P.off_p_rx_im + coil * N + sid];
                        }
                        wr = rx_r * sig_w;
                        wi = rx_i * sig_w;
                    }
                    for (uint p = 0; p < FC_NPOOLS; p++) {
                        float vr = emit ? (mx[p] * wr - my[p] * wi) : 0.0f;
                        float vi = emit ? (mx[p] * wi + my[p] * wr) : 0.0f;
                        float sr = simd_sum(vr);
                        float si = simd_sum(vi);
                        if (simd_lane == 0u) {
                            tg_r[simd_id] = sr;
                            tg_i[simd_id] = si;
                        }
                        threadgroup_barrier(mem_flags::mem_threadgroup);
                        if (lid == 0u) {
                            float tr = tg_r[0] + tg_r[1] + tg_r[2] + tg_r[3];
                            float ti = tg_i[0] + tg_i[1] + tg_i[2] + tg_i[3];
                            size_t off = ((size_t)p * (size_t)ncoils + (size_t)coil) * (size_t)nadc + (size_t)adc_idx;
                            out_r[off] += tr;
                            out_i[off] += ti;
                        }
                        threadgroup_barrier(mem_flags::mem_threadgroup);
                    }
                }
            } else if (op.kind == 7) { // OP_CHECKPOINT
                if (active && P.ncheckpoints > 0u) {
                    uint cidx = uint(op.arg0);
                    size_t stride_m = (size_t)P.ncheckpoints * (size_t)FC_NPOOLS * (size_t)N;
                    for (uint p = 0; p < FC_NPOOLS; p++) {
                        size_t off = ((size_t)cidx * (size_t)FC_NPOOLS + (size_t)p) * (size_t)N + (size_t)sid;
                        ckpt_m[0u * stride_m + off] = mx[p];
                        ckpt_m[1u * stride_m + off] = my[p];
                        ckpt_m[2u * stride_m + off] = mz[p].x;
                        if (P.has_ckpt_mc != 0u && FC_TRACK_CONC != 0) {
                            ckpt_m[3u * stride_m + off] = mc[p].x;
                        }
                    }
                    size_t poff = (size_t)cidx * (size_t)N + (size_t)sid;
                    if (P.has_ckpt_pos != 0u) {
                        float br_x, br_y, br_z;
                        eval_breathing_disp(P, px.x, py.x, pz.x, op.t_start.x, br_x, br_y, br_z);
                        size_t pstride = (size_t)P.ncheckpoints * (size_t)N;
                        ckpt_pos[0u * pstride + poff] = px.x + br_x;
                        ckpt_pos[1u * pstride + poff] = py.x + br_y;
                        ckpt_pos[2u * pstride + poff] = pz.x + br_z;
                    }
                    if (P.has_ckpt_comp != 0u) {
                        ckpt_comp[poff] = comp;
                    }
                }
            }
        }

        if (active) {
            px_arr[sid] = px;
            py_arr[sid] = py;
            pz_arr[sid] = pz;
            comp_arr[sid] = comp;
            edge_id_arr[sid] = edge_id;
            edge_s_arr[sid] = edge_s;
            for (uint p = 0; p < FC_NPOOLS; p++) {
                mx_arr[p * N + sid] = mx[p];
                my_arr[p * N + sid] = my[p];
                mz_arr[p * N + sid] = mz[p];
                if (FC_TRACK_CONC != 0) mc_arr[p * N + sid] = mc[p];
            }
            if (P.has_final_phys != 0u) {
                float br_x, br_y, br_z;
                eval_breathing_disp(P, px.x, py.x, pz.x, P.t_end_seq, br_x, br_y, br_z);
                size_t base_fin = (size_t)(P.has_ckpt_pos != 0u ? (3u * P.ncheckpoints) : 0u) * (size_t)N;
                ckpt_pos[base_fin + 0u * (size_t)N + sid] = px.x + br_x;
                ckpt_pos[base_fin + 1u * (size_t)N + sid] = py.x + br_y;
                ckpt_pos[base_fin + 2u * (size_t)N + sid] = pz.x + br_z;
            }
        }
    }
}
)MSL";

/* Process-wide Metal runtime state */
static id<MTLDevice> g_mov_device = nil;
static id<MTLCommandQueue> g_mov_queue = nil;
static id<MTLComputePipelineState> g_mov_pso[BLOCH_MOV_MAX_POOLS][2];
static int g_mov_init_done = 0;
static char g_mov_init_err[256] = {0};

static double mov_monotonic_seconds(void) {
    static mach_timebase_info_data_t tb = {0, 0};
    if (tb.denom == 0) mach_timebase_info(&tb);
    return (double)mach_absolute_time() * (double)tb.numer / (double)tb.denom * 1e-9;
}

static void mov_set_err(char *buf, size_t size, const char *msg) {
    if (buf != NULL && size > 0) {
        snprintf(buf, size, "%s", msg ? msg : "unknown error");
    }
}

static int ensure_mov_device(char *err_buf, size_t err_buf_size) {
    if (g_mov_init_done) {
        if (g_mov_device == nil || g_mov_queue == nil) {
            mov_set_err(err_buf, err_buf_size, g_mov_init_err[0] ? g_mov_init_err : "Metal unavailable");
            return -2;
        }
        return 0;
    }
    g_mov_init_done = 1;
    @autoreleasepool {
        g_mov_device = MTLCreateSystemDefaultDevice();
        if (g_mov_device == nil) {
            snprintf(g_mov_init_err, sizeof(g_mov_init_err), "no Apple Metal GPU device found");
            mov_set_err(err_buf, err_buf_size, g_mov_init_err);
            return -2;
        }
        g_mov_queue = [g_mov_device newCommandQueue];
        if (g_mov_queue == nil) {
            snprintf(g_mov_init_err, sizeof(g_mov_init_err), "failed to create Metal command queue");
            mov_set_err(err_buf, err_buf_size, g_mov_init_err);
            return -2;
        }
    }
    return 0;
}

static int get_mov_pipeline(
    int npools, int track_conc,
    id<MTLComputePipelineState> __strong *out_pso,
    char *err_buf, size_t err_buf_size
) {
    if (ensure_mov_device(err_buf, err_buf_size) != 0) return -2;
    int pi = npools - 1;
    int ci = track_conc ? 1 : 0;
    if (g_mov_pso[pi][ci] == nil) {
        @autoreleasepool {
            MTLCompileOptions *opts = [[MTLCompileOptions alloc] init];
            if (@available(macOS 13.0, *)) {
                opts.languageVersion = MTLLanguageVersion3_0;
            }
            if (@available(macOS 15.0, *)) {
                opts.mathMode = MTLMathModeSafe;
            } else {
                #pragma clang diagnostic push
                #pragma clang diagnostic ignored "-Wdeprecated-declarations"
                opts.fastMathEnabled = NO;
                #pragma clang diagnostic pop
            }
            opts.preprocessorMacros = @{
                @"FC_NPOOLS": [NSString stringWithFormat:@"%du", npools],
                @"FC_TRACK_CONC": [NSString stringWithFormat:@"%d", ci],
            };
            NSError *err = nil;
            id<MTLLibrary> lib = [g_mov_device newLibraryWithSource:kMovingMetalSource
                                                            options:opts
                                                              error:&err];
            if (lib == nil) {
                const char *desc = err ? err.localizedDescription.UTF8String : "MSL compile failed";
                char msg[512];
                snprintf(msg, sizeof(msg), "Moving Metal MSL compile error: %.460s", desc);
                mov_set_err(err_buf, err_buf_size, msg);
                return -2;
            }
            id<MTLFunction> fn = [lib newFunctionWithName:@"bloch_moving_metal_kernel"];
            if (fn == nil) {
                mov_set_err(err_buf, err_buf_size, "missing bloch_moving_metal_kernel function");
                return -2;
            }
            id<MTLComputePipelineState> pso = [g_mov_device newComputePipelineStateWithFunction:fn error:&err];
            if (pso == nil) {
                mov_set_err(err_buf, err_buf_size, err ? err.localizedDescription.UTF8String : "PSO error");
                return -2;
            }
            g_mov_pso[pi][ci] = pso;
        }
    }
    *out_pso = g_mov_pso[pi][ci];
    return 0;
}

int bloch_moving_metal_is_available(void) {
    @autoreleasepool {
        id<MTLDevice> dev = g_mov_device != nil ? g_mov_device : MTLCreateSystemDefaultDevice();
        return dev != nil ? 1 : 0;
    }
}

int bloch_moving_metal_device_info(
    char *name_buf, int name_buf_size,
    uint64_t *recommended_working_set_bytes,
    int *has_unified_memory
) {
    @autoreleasepool {
        id<MTLDevice> dev = g_mov_device != nil ? g_mov_device : MTLCreateSystemDefaultDevice();
        if (dev == nil) return -2;
        if (name_buf != NULL && name_buf_size > 0) {
            const char *utf8 = dev.name.UTF8String;
            snprintf(name_buf, (size_t)name_buf_size, "%s", utf8 ? utf8 : "");
        }
        if (recommended_working_set_bytes != NULL) {
            *recommended_working_set_bytes = (uint64_t)dev.recommendedMaxWorkingSetSize;
        }
        if (has_unified_memory != NULL) {
            *has_unified_memory = dev.hasUnifiedMemory ? 1 : 0;
        }
    }
    return 0;
}

int bloch_moving_run_metal(const bloch_moving_run_t *run, char *err_buf, size_t err_buf_size) {
    if (run == NULL || run->nparticles < 0 || run->nops < 0 ||
        run->npools < 1 || run->npools > BLOCH_MOV_MAX_POOLS ||
        run->ncoils < 1 || run->nadc < 0 || run->motion == NULL) {
        mov_set_err(err_buf, err_buf_size, "invalid arguments to bloch_moving_run_metal");
        return -1;
    }
    if (run->gpu_seconds_out != NULL) *run->gpu_seconds_out = 0.0;

    const int64_t N = run->nparticles;
    const int32_t npools = run->npools;
    const int32_t track_conc = run->track_conc ? 1 : 0;
    const int32_t ncoils = run->ncoils;
    const int32_t nadc = run->nadc;
    const size_t total_sig = (size_t)npools * (size_t)ncoils * (size_t)nadc;

    if (nadc > 0) {
        memset(run->sig_re, 0, total_sig * sizeof(double));
        memset(run->sig_im, 0, total_sig * sizeof(double));
    }
    if (N == 0 || run->nops == 0) return 0;

    id<MTLComputePipelineState> pso = nil;
    if (get_mov_pipeline(npools, track_conc, &pso, err_buf, err_buf_size) != 0) {
        return -2;
    }

    @autoreleasepool {
        const bloch_moving_grid_t *g = run->grid;
        const bloch_moving_motion_t *m = run->motion;

        MovingMetalParams P;
        memset(&P, 0, sizeof(P));
        P.nparticles = (uint32_t)N;
        P.nops = (uint32_t)run->nops;
        P.nadc = (uint32_t)nadc;
        P.ncoils = (uint32_t)ncoils;
        P.ncheckpoints = (uint32_t)(run->ncheckpoints > 0 && run->ckpt_mx != NULL ? run->ncheckpoints : 0);
        P.motion_flags = m->motion_flags;
        P.seed = m->seed;
        P.particle_id_offset = m->particle_id_offset;
        P.use_grid_fields = run->use_grid_fields ? 1u : 0u;
        P.boundary_mode = m->boundary_mode;
        P.poiseuille_axis = m->poiseuille_axis;

        uint32_t n_blocks = (uint32_t)((N + (int64_t)MOV_TG_SIZE - 1) / (int64_t)MOV_TG_SIZE);
        uint32_t n_buckets = n_blocks < MOV_MAX_BUCKETS ? n_blocks : MOV_MAX_BUCKETS;
        if (nadc > 0) {
            size_t per_b = total_sig * 2u * sizeof(float);
            size_t max_b = (64u * 1024u * 1024u) / (per_b > 0 ? per_b : 1u);
            if (max_b < 1u) max_b = 1u;
            if (n_buckets > max_b) n_buckets = (uint32_t)max_b;
        }
        if (n_buckets < 1u) n_buckets = 1u;
        P.n_buckets = n_buckets;

        P.nx = g != NULL ? (uint32_t)g->nx : 1u;
        P.ny = g != NULL ? (uint32_t)g->ny : 1u;
        P.nz = g != NULL ? (uint32_t)g->nz : 1u;
        P.nvox = P.nx * P.ny * P.nz;

        double max_dt_d = (m->max_motion_dt_s > 0.0) ? m->max_motion_dt_s : 1e-3;
        double idle_dt_d = (m->idle_max_motion_dt_s > max_dt_d) ? m->idle_max_motion_dt_s : max_dt_d;
        P.max_motion_dt = (float)max_dt_d;
        P.idle_max_motion_dt = (float)idle_dt_d;
        P.scalar_diffusivity = (float)m->scalar_diffusivity_m2_s;
        P.equilibrium = (float)run->equilibrium;
        P.conversion_start_s = (float)run->conversion_start_s;
        double t_end_seq = (run->nops > 0 && run->op_t_start_s != NULL)
            ? (run->op_t_start_s[run->nops - 1] +
               ((run->ops[run->nops - 1].kind == BLOCH_OP_FREE) ? run->ops[run->nops - 1].dt : 0.0))
            : 0.0;
        P.t_end_seq = (float)t_end_seq;

        if (g != NULL) {
            for (int i = 0; i < 12; i++) P.inv_affine[i] = (float)g->inv_affine[i];
            for (int i = 0; i < 3; i++) P.voxel_size[i] = (float)g->voxel_size_m[i];
        }
        for (int i = 0; i < 3; i++) {
            P.const_vel[i] = (float)m->const_vel[i];
            P.bounds_min[i] = (float)m->bounds_min[i];
            P.bounds_max[i] = (float)m->bounds_max[i];
            P.breath_amp[i] = (float)m->breath_amp[i];
        }
        P.poiseuille_center[0] = (float)m->poiseuille_center[0];
        P.poiseuille_center[1] = (float)m->poiseuille_center[1];
        P.poiseuille_radius = (float)m->poiseuille_radius_m;
        P.poiseuille_vmax = (float)m->poiseuille_vmax_m_s;

        P.pulse_n_knots = m->pulse_n_knots;
        P.pulse_step = m->pulse_step;
        P.pulse_hold = m->pulse_hold;
        P.breath_env_axis = m->breath_env_axis;
        P.breath_rate_hz = (float)m->breath_rate_hz;
        P.breath_phase_rad = (float)m->breath_phase_rad;
        P.breath_env_center = (float)m->breath_env_center_m;
        P.breath_env_sigma = (float)m->breath_env_sigma_m;

        for (int p = 0; p < BLOCH_MOV_MAX_POOLS; p++) {
            P.pool_r1[p] = (float)run->pool_r1[p];
            P.pool_r2[p] = (float)run->pool_r2[p];
            P.pool_offset_hz[p] = (float)run->pool_offset_hz[p];
        }

        P.n_organs = m->n_organs;
        P.n_edges = m->n_edges;
        P.recirculation = m->recirculation;
        P.injection_edge_idx = m->injection_edge_idx;
        P.diff_is_anisotropic = m->diff_is_anisotropic ? 1 : 0;
        P.blood_pool_idx = m->blood_pool_idx;
        P.barrier_transmission_prob = (float)m->barrier_transmission_prob;
        P.barrier_permeability_m_s = (float)m->barrier_permeability_m_s;
        P.scalar_pseudo_diffusivity = (float)m->scalar_pseudo_diffusivity_m2_s;
        for (int i = 0; i < 6; i++) {
            P.scalar_diff_chol[i] = (float)m->scalar_diff_chol[i];
        }
        P.pad_diff0 = 0.0f;

        int has_contrast = (run->contrast_table != NULL && run->contrast_n_epochs > 0 &&
                            run->contrast_n_compartments > 0 && run->contrast_step_s > 0.0) ? 1 : 0;
        P.contrast_n_epochs = has_contrast ? run->contrast_n_epochs : 0;
        P.contrast_n_compartments = has_contrast ? run->contrast_n_compartments : 0;
        P.contrast_epoch0 = has_contrast ? run->contrast_epoch0 : 0;
        P.contrast_arterial_comp = has_contrast ? run->contrast_arterial_comp : -1;
        P.contrast_venous_comp = has_contrast ? run->contrast_venous_comp : -1;
        P.contrast_t_offset_s = has_contrast ? (float)run->contrast_t_offset_s : 0.0f;
        P.contrast_step_s = has_contrast ? (float)run->contrast_step_s : 0.0f;
        P.pad_contrast0 = 0.0f;

        /* Compute offsets & pack per-particle scalars slab */
        uint32_t p_off = 0u;
        #define ALLOC_PSCALAR(cond, field, count) \
            if (cond) { P.field = p_off; p_off += (uint32_t)(count); } else { P.field = MOV_ABSENT; }
        ALLOC_PSCALAR(run->r1 != NULL, off_p_r1, N);
        ALLOC_PSCALAR(run->r2 != NULL, off_p_r2, N);
        ALLOC_PSCALAR(run->df != NULL, off_p_df, N);
        ALLOC_PSCALAR(run->weight != NULL, off_p_weight, N);
        ALLOC_PSCALAR(run->eq_mz != NULL, off_p_eq, N);
        ALLOC_PSCALAR(run->birth_time_s != NULL, off_p_birth, N);
        ALLOC_PSCALAR(run->init_pol != NULL, off_p_init_pol, N);
        ALLOC_PSCALAR(run->radial_norm != NULL, off_p_rnorm, N);
        ALLOC_PSCALAR(run->azimuth != NULL, off_p_azim, N);
        ALLOC_PSCALAR(run->tx_re != NULL && run->tx_im != NULL, off_p_tx_re, N);
        ALLOC_PSCALAR(run->tx_re != NULL && run->tx_im != NULL, off_p_tx_im, N);
        ALLOC_PSCALAR(run->rx_re != NULL && run->rx_im != NULL, off_p_rx_re, (size_t)ncoils * (size_t)N);
        ALLOC_PSCALAR(run->rx_re != NULL && run->rx_im != NULL, off_p_rx_im, (size_t)ncoils * (size_t)N);
        #undef ALLOC_PSCALAR

        /* Compute offsets & pack 3D field grid slab */
        uint32_t g_off = 0u;
        size_t nvox = (size_t)P.nvox;
        #define ALLOC_GRID(cond, field, count) \
            if (cond) { P.field = g_off; g_off += (uint32_t)(count); } else { P.field = MOV_ABSENT; }
        ALLOC_GRID(g != NULL && g->b0_hz != NULL, off_g_b0, nvox);
        ALLOC_GRID(g != NULL && g->pool_chem_hz != NULL, off_g_chem, (size_t)npools * nvox);
        ALLOC_GRID(g != NULL && g->tx_re != NULL && g->tx_im != NULL, off_g_tx_re, nvox);
        ALLOC_GRID(g != NULL && g->tx_re != NULL && g->tx_im != NULL, off_g_tx_im, nvox);
        ALLOC_GRID(g != NULL && g->rx_re != NULL && g->rx_im != NULL, off_g_rx_re, (size_t)ncoils * nvox);
        ALLOC_GRID(g != NULL && g->rx_re != NULL && g->rx_im != NULL, off_g_rx_im, (size_t)ncoils * nvox);
        ALLOC_GRID(g != NULL && g->vel_x != NULL && g->vel_y != NULL && g->vel_z != NULL, off_g_vx, nvox);
        ALLOC_GRID(g != NULL && g->vel_x != NULL && g->vel_y != NULL && g->vel_z != NULL, off_g_vy, nvox);
        ALLOC_GRID(g != NULL && g->vel_x != NULL && g->vel_y != NULL && g->vel_z != NULL, off_g_vz, nvox);
        ALLOC_GRID(g != NULL && g->diffusivity != NULL, off_g_diff, nvox);
        ALLOC_GRID(g != NULL && g->diff_chol != NULL, off_g_diff_chol, 6u * nvox);
        ALLOC_GRID(g != NULL && g->pseudo_diffusivity != NULL, off_g_pseudo_diff, nvox);
        ALLOC_GRID(g != NULL && g->r1_map != NULL, off_g_r1, nvox);
        ALLOC_GRID(g != NULL && g->r2_map != NULL, off_g_r2, nvox);
        ALLOC_GRID(g != NULL && g->conv_maps != NULL && npools > 1, off_g_conv, (size_t)(npools - 1) * nvox);
        size_t contrast_table_elems = has_contrast
            ? (size_t)run->contrast_n_epochs * (size_t)run->contrast_n_compartments * 2u : 0u;
        ALLOC_GRID(has_contrast != 0, off_g_contrast_table, contrast_table_elems);
        #undef ALLOC_GRID

        /* Compute offsets & pack 3D int32 grid slab (buffer(13)) */
        uint32_t gi_off = 0u;
        #define ALLOC_GRID_I32(cond, field, count) \
            if (cond) { P.field = gi_off; gi_off += (uint32_t)(count); } else { P.field = MOV_ABSENT; }
        ALLOC_GRID_I32(g != NULL && g->restricted_mask != NULL, off_gi_restricted, nvox);
        ALLOC_GRID_I32(has_contrast != 0 && g != NULL && g->contrast_compartment_map != NULL, off_gi_contrast_comp, nvox);
        #undef ALLOC_GRID_I32

        P.has_ckpt_mc = (P.ncheckpoints > 0 && track_conc && run->ckpt_mc != NULL) ? 1u : 0u;
        P.has_ckpt_pos = (P.ncheckpoints > 0 && run->ckpt_px != NULL) ? 1u : 0u;
        P.has_ckpt_comp = (P.ncheckpoints > 0 && run->ckpt_comp != NULL) ? 1u : 0u;
        P.has_final_phys = (run->final_phys_px != NULL) ? 1u : 0u;

        /* Allocate Metal buffers in Unified Memory */
        size_t f2_N = (size_t)N * sizeof(mov_f2_t);
        size_t f1_pN = (size_t)npools * (size_t)N * sizeof(float);
        size_t f2_pN = (size_t)npools * (size_t)N * sizeof(mov_f2_t);
        size_t i1_N = (size_t)N * sizeof(int32_t);
        size_t f1_N = (size_t)N * sizeof(float);

        id<MTLBuffer> b_px = [g_mov_device newBufferWithLength:f2_N options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_py = [g_mov_device newBufferWithLength:f2_N options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_pz = [g_mov_device newBufferWithLength:f2_N options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_mx = [g_mov_device newBufferWithLength:f1_pN options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_my = [g_mov_device newBufferWithLength:f1_pN options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_mz = [g_mov_device newBufferWithLength:f2_pN options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_mc = [g_mov_device newBufferWithLength:(track_conc ? f2_pN : 64u) options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_comp = [g_mov_device newBufferWithLength:i1_N options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_eid = [g_mov_device newBufferWithLength:i1_N options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_es = [g_mov_device newBufferWithLength:f1_N options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_pscal = [g_mov_device newBufferWithLength:(p_off > 0 ? (size_t)p_off * sizeof(float) : 64u) options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_grid = [g_mov_device newBufferWithLength:(g_off > 0 ? (size_t)g_off * sizeof(float) : 64u) options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_grid_i32 = [g_mov_device newBufferWithLength:(gi_off > 0 ? (size_t)gi_off * sizeof(int32_t) : 64u) options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_ops = [g_mov_device newBufferWithLength:(size_t)run->nops * sizeof(MovingMetalOp) options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_rfs = [g_mov_device newBufferWithLength:(size_t)(run->nrf_steps > 0 ? run->nrf_steps : 1) * sizeof(MovingMetalRfStep) options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_pulse = [g_mov_device newBufferWithLength:(m->pulse_n_knots > 0 ? (size_t)m->pulse_n_knots * 2u * sizeof(float) : 64u) options:MTLResourceStorageModeShared];

        id<MTLBuffer> b_vsegs = [g_mov_device newBufferWithLength:(m->n_segs > 0 ? (size_t)m->n_segs * sizeof(bloch_vessel_seg_t) : 64u) options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_vedges = [g_mov_device newBufferWithLength:(m->n_edges > 0 ? (size_t)m->n_edges * sizeof(bloch_vessel_edge_t) : 64u) options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_vnodes = [g_mov_device newBufferWithLength:(m->n_nodes > 0 ? (size_t)m->n_nodes * sizeof(bloch_vessel_node_t) : 64u) options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_vout_e = [g_mov_device newBufferWithLength:(m->n_out_edges > 0 ? (size_t)m->n_out_edges * sizeof(int32_t) : 64u) options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_vout_c = [g_mov_device newBufferWithLength:(m->n_out_edges > 0 ? (size_t)m->n_out_edges * sizeof(float) : 64u) options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_org_m = [g_mov_device newBufferWithLength:(m->n_organs > 0 ? (size_t)m->n_organs * 2u * sizeof(int32_t) : 64u) options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_org_p = [g_mov_device newBufferWithLength:(m->n_organ_voxels > 0 ? (size_t)m->n_organ_voxels * 3u * sizeof(float) : 64u) options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_org_c = [g_mov_device newBufferWithLength:(m->n_organ_voxels > 0 ? (size_t)m->n_organ_voxels * sizeof(float) : 64u) options:MTLResourceStorageModeShared];

        size_t part_sig_sz = (nadc > 0) ? (size_t)n_buckets * total_sig * sizeof(float) : 64u;
        id<MTLBuffer> b_adcr = [g_mov_device newBufferWithLength:part_sig_sz options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_adci = [g_mov_device newBufferWithLength:part_sig_sz options:MTLResourceStorageModeShared];

        size_t ckpt_m_planes = P.has_ckpt_mc ? 4u : 3u;
        size_t ckpt_m_sz = (P.ncheckpoints > 0)
            ? ckpt_m_planes * (size_t)P.ncheckpoints * (size_t)npools * (size_t)N * sizeof(float) : 64u;
        size_t ckpt_pos_planes = (P.has_ckpt_pos ? 3u * (size_t)P.ncheckpoints : 0u) + (P.has_final_phys ? 3u : 0u);
        size_t ckpt_pos_sz = (ckpt_pos_planes > 0) ? ckpt_pos_planes * (size_t)N * sizeof(float) : 64u;
        size_t ckpt_comp_sz = P.has_ckpt_comp ? (size_t)P.ncheckpoints * (size_t)N * sizeof(int32_t) : 64u;

        id<MTLBuffer> b_ckpt_m = [g_mov_device newBufferWithLength:ckpt_m_sz options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_ckpt_pos = [g_mov_device newBufferWithLength:ckpt_pos_sz options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_ckpt_comp = [g_mov_device newBufferWithLength:ckpt_comp_sz options:MTLResourceStorageModeShared];

        if (!b_px || !b_py || !b_pz || !b_mx || !b_my || !b_mz || !b_mc ||
            !b_comp || !b_eid || !b_es || !b_pscal || !b_grid || !b_grid_i32 ||
            !b_ops || !b_rfs || !b_pulse || !b_vsegs || !b_vedges || !b_vnodes ||
            !b_vout_e || !b_vout_c || !b_org_m || !b_org_p || !b_org_c ||
            !b_adcr || !b_adci || !b_ckpt_m || !b_ckpt_pos || !b_ckpt_comp) {
            mov_set_err(err_buf, err_buf_size, "Metal buffer allocation failed");
            return -3;
        }

        /* Pack particle state */
        mov_f2_t *d_px = (mov_f2_t *)b_px.contents;
        mov_f2_t *d_py = (mov_f2_t *)b_py.contents;
        mov_f2_t *d_pz = (mov_f2_t *)b_pz.contents;
        int32_t *d_comp = (int32_t *)b_comp.contents;
        int32_t *d_eid = (int32_t *)b_eid.contents;
        float *d_es = (float *)b_es.contents;
        for (int64_t s = 0; s < N; s++) {
            d_px[s] = split_ds(run->px[s]);
            d_py[s] = split_ds(run->py[s]);
            d_pz[s] = split_ds(run->pz[s]);
            d_comp[s] = run->compartment != NULL ? run->compartment[s] : BLOCH_COMP_STATIC;
            d_eid[s] = run->edge_id != NULL ? run->edge_id[s] : 0;
            d_es[s] = run->edge_s_m != NULL ? (float)run->edge_s_m[s] : 0.0f;
        }

        float *d_mx = (float *)b_mx.contents;
        float *d_my = (float *)b_my.contents;
        mov_f2_t *d_mz = (mov_f2_t *)b_mz.contents;
        mov_f2_t *d_mc = (mov_f2_t *)b_mc.contents;
        for (int32_t p = 0; p < npools; p++) {
            size_t base = (size_t)p * (size_t)N;
            for (int64_t s = 0; s < N; s++) {
                d_mx[base + (size_t)s] = (float)run->mx[base + (size_t)s];
                d_my[base + (size_t)s] = (float)run->my[base + (size_t)s];
                d_mz[base + (size_t)s] = split_ds(run->mz[base + (size_t)s]);
                if (track_conc) {
                    d_mc[base + (size_t)s] = run->mc != NULL ? split_ds(run->mc[base + (size_t)s]) : split_ds(0.0);
                }
            }
        }

        /* Pack per-particle scalars */
        float *d_ps = (float *)b_pscal.contents;
        #define PACK_F64(off_field, src, count) \
            if (P.off_field != MOV_ABSENT) { \
                float *dst = d_ps + P.off_field; \
                for (size_t i = 0; i < (size_t)(count); i++) dst[i] = (float)(src)[i]; \
            }
        PACK_F64(off_p_r1, run->r1, N);
        PACK_F64(off_p_r2, run->r2, N);
        PACK_F64(off_p_df, run->df, N);
        PACK_F64(off_p_weight, run->weight, N);
        PACK_F64(off_p_eq, run->eq_mz, N);
        PACK_F64(off_p_birth, run->birth_time_s, N);
        PACK_F64(off_p_init_pol, run->init_pol, N);
        PACK_F64(off_p_rnorm, run->radial_norm, N);
        PACK_F64(off_p_azim, run->azimuth, N);
        PACK_F64(off_p_tx_re, run->tx_re, N);
        PACK_F64(off_p_tx_im, run->tx_im, N);
        PACK_F64(off_p_rx_re, run->rx_re, (size_t)ncoils * (size_t)N);
        PACK_F64(off_p_rx_im, run->rx_im, (size_t)ncoils * (size_t)N);
        #undef PACK_F64

        /* Pack 3D field grid slab */
        float *d_gf = (float *)b_grid.contents;
        #define PACK_GF(off_field, src, count) \
            if (P.off_field != MOV_ABSENT) { \
                float *dst = d_gf + P.off_field; \
                for (size_t i = 0; i < (size_t)(count); i++) dst[i] = (float)(src)[i]; \
            }
        if (g != NULL) {
            PACK_GF(off_g_b0, g->b0_hz, nvox);
            PACK_GF(off_g_chem, g->pool_chem_hz, (size_t)npools * nvox);
            PACK_GF(off_g_tx_re, g->tx_re, nvox);
            PACK_GF(off_g_tx_im, g->tx_im, nvox);
            PACK_GF(off_g_rx_re, g->rx_re, (size_t)ncoils * nvox);
            PACK_GF(off_g_rx_im, g->rx_im, (size_t)ncoils * nvox);
            PACK_GF(off_g_vx, g->vel_x, nvox);
            PACK_GF(off_g_vy, g->vel_y, nvox);
            PACK_GF(off_g_vz, g->vel_z, nvox);
            PACK_GF(off_g_diff, g->diffusivity, nvox);
            PACK_GF(off_g_diff_chol, g->diff_chol, 6u * nvox);
            PACK_GF(off_g_pseudo_diff, g->pseudo_diffusivity, nvox);
            PACK_GF(off_g_r1, g->r1_map, nvox);
            PACK_GF(off_g_r2, g->r2_map, nvox);
            PACK_GF(off_g_conv, g->conv_maps, (size_t)(npools - 1) * nvox);
        }
        PACK_GF(off_g_contrast_table, run->contrast_table, contrast_table_elems);
        #undef PACK_GF

        if (g != NULL && gi_off > 0u) {
            int32_t *d_gi = (int32_t *)b_grid_i32.contents;
            if (P.off_gi_restricted != MOV_ABSENT) {
                memcpy(d_gi + P.off_gi_restricted, g->restricted_mask, nvox * sizeof(int32_t));
            }
            if (P.off_gi_contrast_comp != MOV_ABSENT) {
                memcpy(d_gi + P.off_gi_contrast_comp, g->contrast_compartment_map, nvox * sizeof(int32_t));
            }
        }

        /* Pack ops & RF steps */
        MovingMetalOp *d_ops = (MovingMetalOp *)b_ops.contents;
        for (int32_t k = 0; k < run->nops; k++) {
            bloch_op_t o = run->ops[k];
            d_ops[k].kind = o.kind;
            d_ops[k].count = o.count;
            d_ops[k].arg0 = o.arg0;
            d_ops[k].arg1 = o.arg1;
            d_ops[k].t_start = split_ds(run->op_t_start_s != NULL ? run->op_t_start_s[k] : 0.0);
            d_ops[k].dt = split_ds(o.dt);
            d_ops[k].gx = split_ds(o.gx);
            d_ops[k].gy = split_ds(o.gy);
            d_ops[k].gz = split_ds(o.gz);
            d_ops[k].pad0 = 0.0f;
            d_ops[k].pad1 = 0.0f;
        }
        MovingMetalRfStep *d_rfs = (MovingMetalRfStep *)b_rfs.contents;
        for (int32_t j = 0; j < run->nrf_steps; j++) {
            bloch_rf_step_t s = run->rf_steps[j];
            d_rfs[j].dt = split_ds(s.dt);
            d_rfs[j].rf_re = (float)s.rf_re;
            d_rfs[j].rf_im = (float)s.rf_im;
            d_rfs[j].gx = split_ds(s.gx);
            d_rfs[j].gy = split_ds(s.gy);
            d_rfs[j].gz = split_ds(s.gz);
            d_rfs[j].pad0 = 0.0f;
            d_rfs[j].pad1 = 0.0f;
        }

        if (m->pulse_n_knots > 0 && m->pulse_times_s != NULL) {
            float *dp = (float *)b_pulse.contents;
            for (int32_t i = 0; i < m->pulse_n_knots; i++) {
                dp[i] = (float)m->pulse_times_s[i];
                dp[m->pulse_n_knots + i] = (float)m->pulse_values[i];
            }
        }

        /* Pack vascular tables */
        if (m->n_segs > 0 && m->segs != NULL) {
            memcpy(b_vsegs.contents, m->segs, (size_t)m->n_segs * sizeof(bloch_vessel_seg_t));
        }
        if (m->n_edges > 0 && m->edges != NULL) {
            memcpy(b_vedges.contents, m->edges, (size_t)m->n_edges * sizeof(bloch_vessel_edge_t));
        }
        if (m->n_nodes > 0 && m->nodes != NULL) {
            memcpy(b_vnodes.contents, m->nodes, (size_t)m->n_nodes * sizeof(bloch_vessel_node_t));
        }
        if (m->n_out_edges > 0 && m->out_edges != NULL) {
            memcpy(b_vout_e.contents, m->out_edges, (size_t)m->n_out_edges * sizeof(int32_t));
            float *dc = (float *)b_vout_c.contents;
            for (int32_t i = 0; i < m->n_out_edges; i++) dc[i] = (float)m->out_cdf[i];
        }
        if (m->n_organs > 0 && m->organ_voxel_offset != NULL) {
            int32_t *dm = (int32_t *)b_org_m.contents;
            memcpy(dm, m->organ_voxel_offset, (size_t)m->n_organs * sizeof(int32_t));
            memcpy(dm + m->n_organs, m->organ_voxel_count, (size_t)m->n_organs * sizeof(int32_t));
        }
        if (m->n_organ_voxels > 0 && m->organ_voxel_pos_m != NULL) {
            float *dp = (float *)b_org_p.contents;
            float *dc = (float *)b_org_c.contents;
            for (int32_t i = 0; i < m->n_organ_voxels * 3; i++) dp[i] = (float)m->organ_voxel_pos_m[i];
            for (int32_t i = 0; i < m->n_organ_voxels; i++) dc[i] = (float)m->organ_voxel_cdf[i];
        }

        /* Zero ADC accumulation buckets once across all command-buffer slices */
        memset(b_adcr.contents, 0, part_sig_sz);
        memset(b_adci.contents, 0, part_sig_sz);

        /* Slice [0, nops) (and oversized single OP_FREE / OP_RF_BLOCK ops) into
         * short ~50 ms Metal command buffers so macOS WindowServer and
         * IOKitWaitQuiet always preempt cleanly on unified Apple Silicon GPUs.
         */
        uint64_t n_eff = (uint64_t)((N + (int64_t)MOV_TG_SIZE - 1) / (int64_t)MOV_TG_SIZE) * (uint64_t)MOV_TG_SIZE;
        uint64_t substep_unit = 2ull + 3ull * (uint64_t)npools + (track_conc ? 2ull * (uint64_t)npools : 0ull);
        if (P.use_grid_fields != 0u) {
            if (P.off_g_b0 != MOV_ABSENT) substep_unit += 8ull;
            if (P.off_g_chem != MOV_ABSENT) substep_unit += (uint64_t)npools;
            if (P.off_g_conv != MOV_ABSENT) substep_unit += (uint64_t)npools;
            if (P.off_g_contrast_table != MOV_ABSENT) substep_unit += 4ull;
        }
        if (P.motion_flags & BLOCH_MOT_VASCULAR) substep_unit += 6ull;
        if (P.motion_flags & BLOCH_MOT_VELOCITY) substep_unit += 16ull;
        if (P.motion_flags & BLOCH_MOT_DIFFUSION) substep_unit += 12ull;
        if (P.motion_flags & BLOCH_MOT_BREATHING) substep_unit += 4ull;

        const double target_slice_s = 0.050;
        double work_budget = 1.5e8;
        double gpu_s = 0.0;
        uint32_t want_final_phys = P.has_final_phys;
        uint32_t nops_u = (uint32_t)run->nops;
        uint32_t cur_op = 0u;
        uint32_t cur_sub = 0u;
        MTLSize tg = MTLSizeMake(MOV_TG_SIZE, 1, 1);
        MTLSize grid_tgs = MTLSizeMake(n_buckets, 1, 1);

        while (cur_op < nops_u) {
            uint32_t slice_op0 = cur_op;
            uint32_t slice_op1 = cur_op;
            uint32_t slice_sub0 = 0u;
            uint32_t slice_sub1 = MOV_ABSENT;
            double slice_work = 0.0;

            MovingMetalOp op0 = d_ops[cur_op];
            uint32_t op0_subs = 0u;
            uint64_t op0_per_sub_work = 0ull;
            if (op0.kind == 0 && op0.dt.x > 0.0f) {
                float step_cap = (op0.gx.x == 0.0f && op0.gx.y == 0.0f &&
                                  op0.gy.x == 0.0f && op0.gy.y == 0.0f &&
                                  op0.gz.x == 0.0f && op0.gz.y == 0.0f)
                    ? P.idle_max_motion_dt : P.max_motion_dt;
                op0_subs = 1u;
                if (P.motion_flags != 0u && op0.dt.x > step_cap * (1.0f + 1e-5f)) {
                    float c = ceilf(op0.dt.x / step_cap - 1e-5f);
                    op0_subs = (c > 1.0f) ? (uint32_t)c : 1u;
                }
                op0_per_sub_work = n_eff * substep_unit;
            } else if (op0.kind == 2 && op0.count > 0) {
                op0_subs = (uint32_t)op0.count;
                op0_per_sub_work = n_eff * (2ull * substep_unit + (uint64_t)npools);
            }

            if (cur_sub > 0u ||
                (op0_subs > 1u && (double)op0_subs * (double)op0_per_sub_work > work_budget)) {
                uint32_t rem = (op0_subs > cur_sub) ? (op0_subs - cur_sub) : 0u;
                uint32_t take = (op0_per_sub_work > 0ull)
                    ? (uint32_t)(work_budget / (double)op0_per_sub_work)
                    : rem;
                if (take < 1u) take = 1u;
                if (take >= rem) {
                    slice_op1 = cur_op + 1u;
                    slice_sub0 = cur_sub;
                    slice_sub1 = op0_subs;
                    slice_work = (double)rem * (double)op0_per_sub_work;
                    cur_op++;
                    cur_sub = 0u;
                } else {
                    slice_op1 = cur_op + 1u;
                    slice_sub0 = cur_sub;
                    slice_sub1 = cur_sub + take;
                    slice_work = (double)take * (double)op0_per_sub_work;
                    cur_sub += take;
                }
            } else {
                while (cur_op < nops_u) {
                    MovingMetalOp ok = d_ops[cur_op];
                    double w_op = 0.0;
                    if (ok.kind == 0) {
                        if (ok.dt.x > 0.0f) {
                            float step_cap = (ok.gx.x == 0.0f && ok.gx.y == 0.0f &&
                                              ok.gy.x == 0.0f && ok.gy.y == 0.0f &&
                                              ok.gz.x == 0.0f && ok.gz.y == 0.0f)
                                ? P.idle_max_motion_dt : P.max_motion_dt;
                            uint32_t ns = 1u;
                            if (P.motion_flags != 0u && ok.dt.x > step_cap * (1.0f + 1e-5f)) {
                                float c = ceilf(ok.dt.x / step_cap - 1e-5f);
                                ns = (c > 1.0f) ? (uint32_t)c : 1u;
                            }
                            w_op = (double)ns * (double)(n_eff * substep_unit);
                        }
                    } else if (ok.kind == 2) {
                        uint32_t cnt = (ok.count > 0) ? (uint32_t)ok.count : 0u;
                        w_op = (double)cnt * (double)(n_eff * (2ull * substep_unit + (uint64_t)npools));
                    } else if (ok.kind == 6) {
                        w_op = (double)(n_eff * 2ull * (uint64_t)ncoils * (uint64_t)npools);
                    } else {
                        w_op = (double)(n_eff * (uint64_t)npools);
                    }

                    if (cur_op > slice_op0 && (slice_work + w_op) > work_budget) {
                        break;
                    }
                    slice_work += w_op;
                    cur_op++;
                }
                slice_op1 = cur_op;
            }

            MovingMetalParams Ps = P;
            Ps.op_begin = slice_op0;
            Ps.op_end = slice_op1;
            Ps.sub_begin = slice_sub0;
            Ps.sub_end = slice_sub1;
            Ps.has_final_phys = (cur_op >= nops_u && cur_sub == 0u) ? want_final_phys : 0u;

            @autoreleasepool {
                double ts0 = mov_monotonic_seconds();
                id<MTLCommandBuffer> cmd = [g_mov_queue commandBuffer];
                id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
                [enc setComputePipelineState:pso];
                [enc setBytes:&Ps length:sizeof(Ps) atIndex:0];
                [enc setBuffer:b_px offset:0 atIndex:1];
                [enc setBuffer:b_py offset:0 atIndex:2];
                [enc setBuffer:b_pz offset:0 atIndex:3];
                [enc setBuffer:b_mx offset:0 atIndex:4];
                [enc setBuffer:b_my offset:0 atIndex:5];
                [enc setBuffer:b_mz offset:0 atIndex:6];
                [enc setBuffer:b_mc offset:0 atIndex:7];
                [enc setBuffer:b_comp offset:0 atIndex:8];
                [enc setBuffer:b_eid offset:0 atIndex:9];
                [enc setBuffer:b_es offset:0 atIndex:10];
                [enc setBuffer:b_pscal offset:0 atIndex:11];
                [enc setBuffer:b_grid offset:0 atIndex:12];
                [enc setBuffer:b_grid_i32 offset:0 atIndex:13];
                [enc setBuffer:b_ops offset:0 atIndex:14];
                [enc setBuffer:b_rfs offset:0 atIndex:15];
                [enc setBuffer:b_pulse offset:0 atIndex:16];
                [enc setBuffer:b_vsegs offset:0 atIndex:17];
                [enc setBuffer:b_vedges offset:0 atIndex:18];
                [enc setBuffer:b_vnodes offset:0 atIndex:19];
                [enc setBuffer:b_vout_e offset:0 atIndex:20];
                [enc setBuffer:b_vout_c offset:0 atIndex:21];
                [enc setBuffer:b_org_m offset:0 atIndex:22];
                [enc setBuffer:b_org_p offset:0 atIndex:23];
                [enc setBuffer:b_org_c offset:0 atIndex:24];
                [enc setBuffer:b_adcr offset:0 atIndex:25];
                [enc setBuffer:b_adci offset:0 atIndex:26];
                [enc setBuffer:b_ckpt_m offset:0 atIndex:27];
                [enc setBuffer:b_ckpt_pos offset:0 atIndex:28];
                [enc setBuffer:b_ckpt_comp offset:0 atIndex:29];

                [enc dispatchThreadgroups:grid_tgs threadsPerThreadgroup:tg];
                [enc endEncoding];
                [cmd commit];
                [cmd waitUntilCompleted];
                double slice_dt = mov_monotonic_seconds() - ts0;
                gpu_s += slice_dt;

                if (cmd.status != MTLCommandBufferStatusCompleted) {
                    const char *desc = cmd.error ? cmd.error.localizedDescription.UTF8String : "GPU command buffer failed";
                    mov_set_err(err_buf, err_buf_size, desc);
                    return -4;
                }

                if (slice_dt > 1e-4 && slice_work > 0.0) {
                    double measured = (slice_work / slice_dt) * target_slice_s;
                    if (measured < 0.25 * work_budget) measured = 0.25 * work_budget;
                    if (measured > 2.0 * work_budget) measured = 2.0 * work_budget;
                    work_budget = 0.5 * work_budget + 0.5 * measured;
                    if (work_budget < 1.0e7) work_budget = 1.0e7;
                    if (work_budget > 2.5e9) work_budget = 2.5e9;
                }
            }
        }
        if (run->gpu_seconds_out != NULL) *run->gpu_seconds_out = gpu_s;

        /* Unpack final particle state back to host FP64 */
        for (int64_t s = 0; s < N; s++) {
            run->px[s] = (double)d_px[s].x + (double)d_px[s].y;
            run->py[s] = (double)d_py[s].x + (double)d_py[s].y;
            run->pz[s] = (double)d_pz[s].x + (double)d_pz[s].y;
            if (run->compartment != NULL) run->compartment[s] = d_comp[s];
            if (run->edge_id != NULL) run->edge_id[s] = d_eid[s];
            if (run->edge_s_m != NULL) run->edge_s_m[s] = (double)d_es[s];
        }
        for (int32_t p = 0; p < npools; p++) {
            size_t base = (size_t)p * (size_t)N;
            for (int64_t s = 0; s < N; s++) {
                run->mx[base + (size_t)s] = (double)d_mx[base + (size_t)s];
                run->my[base + (size_t)s] = (double)d_my[base + (size_t)s];
                run->mz[base + (size_t)s] = (double)d_mz[base + (size_t)s].x + (double)d_mz[base + (size_t)s].y;
                if (track_conc && run->mc != NULL) {
                    run->mc[base + (size_t)s] = (double)d_mc[base + (size_t)s].x + (double)d_mc[base + (size_t)s].y;
                }
            }
        }

        /* Unpack checkpoints & final physical positions */
        if (P.ncheckpoints > 0) {
            float *cm = (float *)b_ckpt_m.contents;
            size_t stride_m = (size_t)P.ncheckpoints * (size_t)npools * (size_t)N;
            for (size_t i = 0; i < stride_m; i++) {
                run->ckpt_mx[i] = (double)cm[0u * stride_m + i];
                run->ckpt_my[i] = (double)cm[1u * stride_m + i];
                run->ckpt_mz[i] = (double)cm[2u * stride_m + i];
                if (P.has_ckpt_mc) run->ckpt_mc[i] = (double)cm[3u * stride_m + i];
            }
            if (P.has_ckpt_pos) {
                float *cp = (float *)b_ckpt_pos.contents;
                size_t pstride = (size_t)P.ncheckpoints * (size_t)N;
                for (size_t i = 0; i < pstride; i++) {
                    run->ckpt_px[i] = (double)cp[0u * pstride + i];
                    run->ckpt_py[i] = (double)cp[1u * pstride + i];
                    run->ckpt_pz[i] = (double)cp[2u * pstride + i];
                }
            }
            if (P.has_ckpt_comp) {
                memcpy(run->ckpt_comp, b_ckpt_comp.contents, (size_t)P.ncheckpoints * (size_t)N * sizeof(int32_t));
            }
        }
        if (P.has_final_phys) {
            float *cp = (float *)b_ckpt_pos.contents;
            size_t base_fin = (P.has_ckpt_pos ? 3u * (size_t)P.ncheckpoints : 0u) * (size_t)N;
            for (int64_t s = 0; s < N; s++) {
                run->final_phys_px[s] = (double)cp[base_fin + 0u * (size_t)N + (size_t)s];
                run->final_phys_py[s] = (double)cp[base_fin + 1u * (size_t)N + (size_t)s];
                run->final_phys_pz[s] = (double)cp[base_fin + 2u * (size_t)N + (size_t)s];
            }
        }

        /* FP64 bucket summation & ADC demodulation */
        if (nadc > 0) {
            const float *pr = (const float *)b_adcr.contents;
            const float *pi = (const float *)b_adci.contents;
            for (int32_t p = 0; p < npools; p++) {
                for (int32_t coil = 0; coil < ncoils; coil++) {
                    for (int32_t a = 0; a < nadc; a++) {
                        size_t off = ((size_t)p * (size_t)ncoils + (size_t)coil) * (size_t)nadc + (size_t)a;
                        double sr = 0.0, si = 0.0;
                        for (uint32_t b = 0; b < n_buckets; b++) {
                            sr += (double)pr[(size_t)b * total_sig + off];
                            si += (double)pi[(size_t)b * total_sig + off];
                        }
                        double dr = (run->adc_demod_re != NULL) ? run->adc_demod_re[a] : 1.0;
                        double di = (run->adc_demod_im != NULL) ? run->adc_demod_im[a] : 0.0;
                        run->sig_re[off] = sr * dr - si * di;
                        run->sig_im[off] = sr * di + si * dr;
                    }
                }
            }
        }
    }

    return 0;
}
