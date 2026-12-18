/* bloch_dynamic_metal.m - Native Apple Metal GPU executor for multi-pool
 * dynamic Bloch simulations (dsm_chunk ABI).
 *
 * Architecture:
 *   - Persistent GPU session across plan slices (spin arrays, live state, and
 *     GPU-private cached RF propagators stay resident on the Apple Silicon GPU).
 *   - Preprocessor-specialized pipelines per (npools, track_conc) compiled with
 *     MTLMathModeSafe (no fast-math reassociation).
 *   - Dedicated `dynamic_fill_groups` kernel precomputes per-(group, spin)
 *     coefficients once per slice into a coalesced GPU-private table, completely
 *     eliminating cache thrashing and transcendental/convolution register
 *     pressure inside the hot `dynamic_run_slice` loop.
 *   - Double-Single (float2, ~48-bit mantissa) for:
 *       * all transverse precession phases (sincos_ds with turns reduction)
 *       * longitudinal magnetization z[pool] and concentration c[pool]
 *       * delayed inflow curve times & arrival delays
 *   - Signed decay encoding (`-one_minus_exp_neg(x)` for x < 0.5, `+exp(-x)`
 *     for x >= 0.5) removes all exp() calls from the hot loop while maintaining
 *     cancellation-free precision for hyperpolarized 13C (T1 = 30-60s).
 *   - In-place reverse-pool propagator application eliminates temporary state
 *     arrays and keeps thread occupancy high.
 *   - Zero-atomic deterministic bucket reduction (<= 64 buckets, simd_sum +
 *     FP64 host final summation).
 */

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include "bloch_dynamic_metal.h"

#include <math.h>
#include <mach/mach_time.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define DYN_MAX_POOLS DSM_MAX_POOLS
#define DYN_MAX_PRODUCTS (DSM_MAX_POOLS - 1)
#define DYN_MAX_BLOCK 4
#define DYN_SOURCE_NODES 3
#define DYN_WEIGHTS 6
#define DYN_MAX_COLUMNS 14
#define DYN_TG_SIZE 128
#define DYN_MAX_BUCKETS 128
#define DYN_GROUP_CACHE_BUDGET_BYTES (192ULL * 1024ULL * 1024ULL)

typedef struct {
    float x;
    float y;
} f2_t;

static inline f2_t split_ds(double v) {
    f2_t r;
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

/* Host/GPU shared structures (explicitly padded for identical C / MSL layout) */
typedef struct {
    uint32_t nspins;
    uint32_t ncoils;
    uint32_t npools;
    uint32_t track_conc;
    uint32_t has_sources;
    uint32_t conc_sources;
    uint32_t ideal_crush;
    uint32_t spatial_sources;
    uint32_t spatial_mode;
    uint32_t has_spatial_tx;
    uint32_t has_washout_loss;
    uint32_t has_washout_gains;
    uint32_t washout_compartments;
    uint32_t has_contrast;
    uint32_t relax_compartments;
    uint32_t has_relax_groups;
    uint32_t n_relax_groups;
    uint32_t has_spin_eq;
    uint32_t rate_n_regions;
    uint32_t rate_step;
    uint32_t rate_nonzero;
    uint32_t pol_n_regions;
    uint32_t pol_step;
    uint32_t polarized;

    float equilibrium;
    float pad_f0;
    f2_t support_lo;
    f2_t support_hi;

    /* Offsets into spin_scalars (in floats) and spin_ints (in ints) */
    uint32_t off_delivery;
    uint32_t off_washout_loss;
    uint32_t off_spin_eq;
    uint32_t off_washout_comp;
    uint32_t off_relax_comp;
    uint32_t off_relax_group;

    /* Slice / sub-range execution parameters */
    uint32_t i_begin;
    uint32_t i_end;
    uint32_t seg_begin;
    uint32_t seg_end;
    uint32_t adc_first_payload;
    uint32_t adc_payload_count;
    uint32_t n_buckets;
    uint32_t prop_values;
    uint32_t prop_prod_base;
    uint32_t prop_prod_stride;
    uint32_t has_checkpoints;
    uint32_t n_groups_pass;
    uint32_t group_coeff_stride;
    uint32_t pad_u0;
} DynMetalParams;

typedef struct {
    f2_t bound_lo;
    f2_t bound_hi;
    f2_t slope;
    f2_t x0;
    f2_t y0;
} MetalCurveRegion;

typedef struct {
    f2_t half_dt;
    int32_t conversion;
    int32_t relax_row;
    float f0bc;
    float f1bc;
} MetalGroupHeader;

typedef struct {
    float r1[6];
    float eb[5];
    float om_eb[5];
    float f0b[5];
    float f1b[5];
    float e2[6];
} MetalRelaxRow;

typedef struct {
    int32_t group;
    int32_t rf;
    int32_t grad;
    int32_t src;
    int32_t washout;
    uint32_t act_begin;
    uint32_t act_end;
    uint32_t pad0;
    f2_t pd1;
    f2_t pd2;
} MetalInterval;

typedef struct {
    float ax, ay, c, s, omc;
    float in_re, in_im, in_dt;
} MetalRfEntry;

typedef struct {
    f2_t gx;
    f2_t gy;
    f2_t gz;
    f2_t pad;
} MetalGradEntry;

typedef struct {
    f2_t t0;
    f2_t t1;
    f2_t t2;
} MetalIntervalTime;

typedef struct {
    int32_t kind;
    int32_t payload;
} MetalAction;

typedef struct {
    int32_t first;
    int32_t end;
    int32_t entry;
    int32_t basis;
    int32_t has_washout;
    int32_t pad0;
    float phase_c;
    float phase_s;
    float src[6];
    float pad1, pad2;
} MetalSegment;

typedef struct {
    uint32_t first;
    uint32_t end;
    uint32_t entry;
    uint32_t basis;
    uint32_t block;
    uint32_t excess;
    uint32_t n_cols;
    uint32_t prop_values;
    uint32_t prod_block_stride;
    uint32_t pad0;
    int32_t pool0_col_off[DYN_MAX_COLUMNS];
    int32_t prod_col_off[DYN_MAX_COLUMNS];
    int32_t col_rows[DYN_MAX_COLUMNS];
} BuildPropParams;

/* Layout of precomputed per-(group, spin) coefficient table (SoA per field):
 *   [0 .. 2*np - 1]:                fac_r[p], fac_i[p]  (2*np)
 *   [2*np .. 3*np - 1]:             e2_eff[p]           (np)
 *   [3*np]:                         d_ea                (1)
 *   [3*np + 1 .. 4*np - 1]:         d_eb[j]             (np - 1)
 *   [4*np .. 5*np - 2]:             kt[j]               (np - 1)
 *   [5*np - 1]:                     qg                  (1)
 *   if has_sources:
 *     [5*np]:                       f0a                 (1)
 *     [5*np + 1]:                   f1a                 (1)
 *     [5*np + 2 .. 6*np]:           kj0[j]              (np - 1)
 *     [6*np + 1 .. 7*np - 1]:       kj1[j]              (np - 1)
 *   if track_conc (base_c = has_sources ? 7*np : 5*np):
 *     [base_c]:                     d_eac               (1)
 *     [base_c + 1]:                 d_qh                (1)
 *     [base_c + 2 .. base_c + np]:  ktc[j]              (np - 1)
 *     if conc_sources && has_sources:
 *       [base_c + np + 1]:          f0ac                (1)
 *       [base_c + np + 2]:          f1ac                (1)
 *       [base_c + np + 3 .. +2*np]: kj0c[j]             (np - 1)
 *       [base_c + 2*np + 2 .. +3*np - 1]: kj1c[j]       (np - 1)
 */
static inline uint32_t host_group_coeff_stride(
    int np, int has_sources, int track_conc, int conc_sources
) {
    uint32_t s = (uint32_t)(5 * np);
    if (has_sources) s += (uint32_t)(2 * np);
    if (track_conc) {
        s += (uint32_t)(np + 1);
        if (has_sources && conc_sources) s += (uint32_t)(2 * np);
    }
    return s;
}

static NSString *const kDynamicMetalSource = @R"MSL(
#include <metal_stdlib>
using namespace metal;

#ifndef FC_NPOOLS
#define FC_NPOOLS 2u
#endif
#ifndef FC_TRACK_CONC
#define FC_TRACK_CONC 1
#endif

constant float TWO_PI_HI = 6.283185482025146484375f;
constant float TWO_PI_LO = -1.7484555314695172e-07f;

struct DynMetalParams {
    uint nspins;
    uint ncoils;
    uint npools;
    uint track_conc;
    uint has_sources;
    uint conc_sources;
    uint ideal_crush;
    uint spatial_sources;
    uint spatial_mode;
    uint has_spatial_tx;
    uint has_washout_loss;
    uint has_washout_gains;
    uint washout_compartments;
    uint has_contrast;
    uint relax_compartments;
    uint has_relax_groups;
    uint n_relax_groups;
    uint has_spin_eq;
    uint rate_n_regions;
    uint rate_step;
    uint rate_nonzero;
    uint pol_n_regions;
    uint pol_step;
    uint polarized;

    float equilibrium;
    float pad_f0;
    float2 support_lo;
    float2 support_hi;

    uint off_delivery;
    uint off_washout_loss;
    uint off_spin_eq;
    uint off_washout_comp;
    uint off_relax_comp;
    uint off_relax_group;

    uint i_begin;
    uint i_end;
    uint seg_begin;
    uint seg_end;
    uint adc_first_payload;
    uint adc_payload_count;
    uint n_buckets;
    uint prop_values;
    uint prop_prod_base;
    uint prop_prod_stride;
    uint has_checkpoints;
    uint n_groups_pass;
    uint group_coeff_stride;
    uint pad_u0;
};

struct MetalCurveRegion {
    float2 bound_lo;
    float2 bound_hi;
    float2 slope;
    float2 x0;
    float2 y0;
};

struct MetalGroupHeader {
    float2 half_dt;
    int conversion;
    int relax_row;
    float f0bc;
    float f1bc;
};

struct MetalRelaxRow {
    float r1[6];
    float eb[5];
    float om_eb[5];
    float f0b[5];
    float f1b[5];
    float e2[6];
};

struct MetalInterval {
    int group;
    int rf;
    int grad;
    int src;
    int washout;
    uint act_begin;
    uint act_end;
    uint pad0;
    float2 pd1;
    float2 pd2;
};

struct MetalRfEntry {
    float ax, ay, c, s, omc;
    float in_re, in_im, in_dt;
};

struct MetalGradEntry {
    float2 gx;
    float2 gy;
    float2 gz;
    float2 pad;
};

struct MetalIntervalTime {
    float2 t0;
    float2 t1;
    float2 t2;
};

struct MetalAction {
    int kind;
    int payload;
};

struct MetalSegment {
    int first;
    int end;
    int entry;
    int basis;
    int has_washout;
    int pad0;
    float phase_c;
    float phase_s;
    float src[6];
    float pad1, pad2;
};

struct BuildPropParams {
    uint first;
    uint end;
    uint entry;
    uint basis;
    uint block;
    uint excess;
    uint n_cols;
    uint prop_values;
    uint prod_block_stride;
    uint pad0;
    int pool0_col_off[14];
    int prod_col_off[14];
    int col_rows[14];
};

/* =========================================================================
 * Double-Single (float2 = hi + lo, ~48-bit mantissa) arithmetic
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

inline bool ds_lt(float2 a, float2 b) {
    return (a.x < b.x) || (a.x == b.x && a.y < b.y);
}

inline bool ds_ge(float2 a, float2 b) {
    return (a.x > b.x) || (a.x == b.x && a.y >= b.y);
}

/* Turns-reduced sin/cos using full double-single frequency * dt */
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

inline float2 grad_freq_ds(MetalGradEntry g, float2 px, float2 py, float2 pz) {
    float2 f = ds_mul(g.gx, px);
    f = ds_add(f, ds_mul(g.gy, py));
    f = ds_add(f, ds_mul(g.gz, pz));
    return f;
}

/* =========================================================================
 * Cancellation-free exponential & kinetic convolution helpers (fill_groups only)
 * ========================================================================= */
inline float one_minus_exp_neg(float x) {
    if (fabs(x) < 1e-2f) {
        return x * fma(x, fma(x, fma(x, -(1.0f / 24.0f), (1.0f / 6.0f)), -0.5f), 1.0f);
    }
    return 1.0f - exp(-x);
}

/* Encode exp(-x) for x >= 0 without cancellation:
 *   x == 0   -> 0.0f
 *   x < 0.5  -> -one_minus_exp_neg(x)  (< 0)
 *   x >= 0.5 -> +exp(-x)               (> 0)
 */
inline float encode_decay(float x) {
    if (x <= 0.0f) return 0.0f;
    if (x < 0.5f) return -one_minus_exp_neg(x);
    return exp(-x);
}

inline float2 ds_add_fast(float2 a, float2 b) {
    float2 s = two_sum(a.x, b.x);
    s.y += a.y + b.y;
    float t = s.x + s.y;
    return float2(t, s.y - (t - s.x));
}

inline float2 ds_add_f_fast(float2 a, float b) {
    float2 s = two_sum(a.x, b);
    s.y += a.y;
    float t = s.x + s.y;
    return float2(t, s.y - (t - s.x));
}

inline float2 ds_sub_fast(float2 a, float2 b) {
    return ds_add_fast(a, float2(-b.x, -b.y));
}

/* Apply encoded decay to DS scalar z without any exp() call! */
inline float2 apply_encoded_decay(float2 z, float code) {
    if (code == 0.0f) return z;
    if (code < 0.0f) return ds_add_fast(z, ds_mul_f(z, code));
    return ds_mul_f(z, code);
}

inline float phi1_pos(float x) {
    if (x < 5e-2f) {
        return fma(x, fma(x, fma(x, fma(x, (1.0f / 120.0f), -(1.0f / 24.0f)), (1.0f / 6.0f)), -0.5f), 1.0f);
    }
    return (1.0f - exp(-x)) / x;
}

inline float phi2_pos(float x) {
    if (x < 1e-1f) {
        return fma(x, fma(x, fma(x, fma(x, (1.0f / 720.0f), -(1.0f / 120.0f)), (1.0f / 24.0f)), -(1.0f / 6.0f)), 0.5f);
    }
    return (x - (1.0f - exp(-x))) / (x * x);
}

inline void decay_conv_f(float rate, float h, thread float &f0, thread float &f1) {
    float x = rate * h;
    f0 = h * phi1_pos(x);
    f1 = (h * h) * phi2_pos(x);
}

inline void equal_rate_conv_f(float rate, float h, thread float &j0, thread float &j1) {
    float x = rate * h;
    float h2 = h * h;
    float h3 = h2 * h;
    if (fabs(x) < 1e-1f) {
        float x2 = x * x;
        float x3 = x2 * x;
        float x4 = x2 * x2;
        j0 = h2 * (0.5f - x * (1.0f / 3.0f) + x2 * (1.0f / 8.0f) - x3 * (1.0f / 30.0f) + x4 * (1.0f / 144.0f));
        j1 = h3 * ((1.0f / 6.0f) - x * (1.0f / 12.0f) + x2 * (1.0f / 40.0f) - x3 * (1.0f / 180.0f) + x4 * (1.0f / 1008.0f));
    } else {
        float ex = exp(-x);
        float invx = 1.0f / x;
        float invx2 = invx * invx;
        j0 = h2 * (1.0f - ex * (1.0f + x)) * invx2;
        j1 = h3 * (x * (1.0f + ex) - 2.0f * (1.0f - ex)) * (invx2 * invx);
    }
}

inline void diff_rate_conv_f(
    float a, float b, float h,
    float f0a, float f1a, float f0b, float f1b,
    thread float &j0, thread float &j1
) {
    float xa = a * h;
    float xb = b * h;
    if (max(fabs(xa), fabs(xb)) < 0.25f) {
        float s1 = xa + xb;
        float s2 = fma(xa, xa, fma(xa, xb, xb * xb));
        float s3 = s1 * (xa * xa + xb * xb);
        float xa2 = xa * xa;
        float xb2 = xb * xb;
        float s4 = xa2 * xa2 + xa2 * xa * xb + xa2 * xb2 + xa * xb2 * xb + xb2 * xb2;
        float h2 = h * h;
        float h3 = h2 * h;
        j0 = h2 * (0.5f - s1 * (1.0f / 6.0f) + s2 * (1.0f / 24.0f) - s3 * (1.0f / 120.0f) + s4 * (1.0f / 720.0f));
        j1 = h3 * ((1.0f / 6.0f) - s1 * (1.0f / 24.0f) + s2 * (1.0f / 120.0f) - s3 * (1.0f / 720.0f) + s4 * (1.0f / 5040.0f));
    } else {
        float diff = a - b;
        if (fabs(diff * h) > 5e-3f) {
            j0 = (f0b - f0a) / diff;
            j1 = (f1b - f1a) / diff;
        } else {
            equal_rate_conv_f(0.5f * (a + b), h, j0, j1);
        }
    }
}

/* =========================================================================
 * KERNEL 0: Precompute per-(group, spin) coefficients once per slice/sub-pass
 * ========================================================================= */
kernel void dynamic_fill_groups(
    constant DynMetalParams &P              [[buffer(0)]],
    device const float2 *fs_all             [[buffer(2)]],
    device const float *conversion          [[buffer(3)]],
    device const float *spin_scalars        [[buffer(4)]],
    device const int *spin_ints             [[buffer(5)]],
    device const MetalGroupHeader *groups   [[buffer(14)]],
    device const MetalRelaxRow *group_relax [[buffer(15)]],
    device const float2 *relaxation_table   [[buffer(22)]],
    device float *group_coeffs              [[buffer(24)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint spin = gid.x;
    uint g = gid.y;
    if (spin >= P.nspins || g >= P.n_groups_pass) return;

    uint N = P.nspins;
    MetalGroupHeader gh = groups[g];
    float h = gh.half_dt.x;

    float w_loss = (P.has_washout_loss != 0) ? spin_scalars[P.off_washout_loss + spin] : 0.0f;
    int spin_r_comp = (P.has_contrast != 0) ? spin_ints[P.off_relax_comp + spin] : -1;
    int spin_r_group = (P.has_relax_groups != 0) ? spin_ints[P.off_relax_group + spin] : -1;

    float qh = (P.has_washout_loss != 0 && w_loss > 0.0f) ? exp(-w_loss * h) : 1.0f;
    float qg = (P.has_washout_loss != 0 && w_loss > 0.0f) ? exp(-w_loss * (0.5f * h)) : 1.0f;

    uint stride_r = 1u + P.n_relax_groups;
    uint r_slot = (P.has_relax_groups != 0 && spin_r_group >= 0)
        ? (1u + (uint)spin_r_group) : 0u;
    MetalRelaxRow r = group_relax[g * stride_r + r_slot];

    float dr1 = 0.0f;
    float e2_contrast = 1.0f;
    if (P.has_contrast != 0 && gh.relax_row >= 0 && spin_r_comp >= 0) {
        float2 cr = relaxation_table[(uint)gh.relax_row * P.relax_compartments + (uint)spin_r_comp];
        dr1 = cr.x;
        e2_contrast = exp(-cr.y * h);
    }

    uint base = g * P.group_coeff_stride;
    for (uint p = 0; p < FC_NPOOLS; p++) {
        float2 fs = fs_all[p * N + spin];
        float s, c;
        sincos_ds_freq(fs, gh.half_dt, s, c);
        float e2 = r.e2[p] * qh;
        if (p == 0u) e2 *= e2_contrast;
        group_coeffs[(base + 2u * p + 0u) * N + spin] = e2 * c;
        group_coeffs[(base + 2u * p + 1u) * N + spin] = e2 * s;
        group_coeffs[(base + 2u * FC_NPOOLS + p) * N + spin] = e2;
    }

    float ksum = 0.0f;
    float keff[FC_NPOOLS];
    for (uint j = 0; j + 1 < FC_NPOOLS; j++) {
        float kv = (gh.conversion != 0) ? conversion[j * N + spin] : 0.0f;
        keff[j] = kv;
        ksum += kv;
    }

    float a = r.r1[0] + ksum + dr1;
    float a_tot = a + (P.has_washout_loss != 0 ? w_loss : 0.0f);
    float ea = exp(-a * h);
    group_coeffs[(base + 3u * FC_NPOOLS) * N + spin] = encode_decay(a_tot * h);

    for (uint j = 0; j + 1 < FC_NPOOLS; j++) {
        float r1b = r.r1[j + 1];
        float r1b_tot = r1b + (P.has_washout_loss != 0 ? w_loss : 0.0f);
        group_coeffs[(base + 3u * FC_NPOOLS + 1u + j) * N + spin] = encode_decay(r1b_tot * h);
        float u = (a - r1b) * h;
        float ratio = (u >= 0.0f) ? (h * r.eb[j] * phi1_pos(u)) : (h * ea * phi1_pos(-u));
        group_coeffs[(base + 4u * FC_NPOOLS + j) * N + spin] = keff[j] * ratio * qh;
    }
    group_coeffs[(base + 5u * FC_NPOOLS - 1u) * N + spin] = qg;

    uint off = 5u * FC_NPOOLS;
    if (P.has_sources != 0) {
        float f0a, f1a;
        decay_conv_f(a, h, f0a, f1a);
        group_coeffs[(base + off + 0u) * N + spin] = f0a * qg;
        group_coeffs[(base + off + 1u) * N + spin] = f1a * qg;
        for (uint j = 0; j + 1 < FC_NPOOLS; j++) {
            float j0, j1;
            diff_rate_conv_f(a, r.r1[j + 1], h, f0a, f1a, r.f0b[j], r.f1b[j], j0, j1);
            group_coeffs[(base + off + 2u + j) * N + spin] = keff[j] * j0 * qg;
            group_coeffs[(base + off + 1u + FC_NPOOLS + j) * N + spin] = keff[j] * j1 * qg;
        }
        off += 2u * FC_NPOOLS;
    }

    if (FC_TRACK_CONC) {
        float ksum_tot = ksum + (P.has_washout_loss != 0 ? w_loss : 0.0f);
        group_coeffs[(base + off + 0u) * N + spin] = encode_decay(ksum_tot * h);
        group_coeffs[(base + off + 1u) * N + spin] = encode_decay((P.has_washout_loss != 0 ? w_loss : 0.0f) * h);
        float ratio_c = h * phi1_pos(ksum * h);
        for (uint j = 0; j + 1 < FC_NPOOLS; j++) {
            group_coeffs[(base + off + 2u + j) * N + spin] = keff[j] * ratio_c * qh;
        }
        off += FC_NPOOLS + 1u;
        if (P.has_sources != 0 && P.conc_sources != 0) {
            float f0ac, f1ac, j0c, j1c;
            decay_conv_f(ksum, h, f0ac, f1ac);
            diff_rate_conv_f(ksum, 0.0f, h, f0ac, f1ac, gh.f0bc, gh.f1bc, j0c, j1c);
            group_coeffs[(base + off + 0u) * N + spin] = f0ac * qg;
            group_coeffs[(base + off + 1u) * N + spin] = f1ac * qg;
            for (uint j = 0; j + 1 < FC_NPOOLS; j++) {
                group_coeffs[(base + off + 2u + j) * N + spin] = keff[j] * j0c * qg;
                group_coeffs[(base + off + 1u + FC_NPOOLS + j) * N + spin] = keff[j] * j1c * qg;
            }
        }
    }
}

/* =========================================================================
 * RF rotation (constant & spatial, underflow-safe)
 * ========================================================================= */
inline void rotate_rf_const(
    MetalRfEntry rf,
    thread float &mx, thread float &my, thread float2 &mz_ds
) {
    float mz = mz_ds.x;
    float cross_x = rf.ay * mz;
    float cross_y = -rf.ax * mz;
    float cross_z = rf.ax * my - rf.ay * mx;
    float proj = mx * rf.ax + my * rf.ay;
    float nx = mx * rf.c + cross_x * rf.s + (proj * rf.ax) * rf.omc;
    float ny = my * rf.c + cross_y * rf.s + (proj * rf.ay) * rf.omc;
    float2 nz = ds_add(mz_ds, ds_mul_f(mz_ds, -rf.omc));
    nz = ds_add_f(nz, cross_z * rf.s);
    mx = nx;
    my = ny;
    mz_ds = nz;
}

inline void prepare_spatial_rf(
    MetalRfEntry rf, float2 tx,
    thread float &ax, thread float &ay,
    thread float &c, thread float &s, thread float &omc
) {
    float er = rf.in_re * tx.x - rf.in_im * tx.y;
    float ei = rf.in_re * tx.y + rf.in_im * tx.x;
    float nx = -TWO_PI_HI * er * rf.in_dt;
    float ny =  TWO_PI_HI * ei * rf.in_dt;
    float amax = max(fabs(nx), fabs(ny));
    if (amax < 1e-12f) {
        ax = 1.0f; ay = 0.0f; c = 1.0f; s = 0.0f; omc = 0.0f;
        return;
    }
    float sx = nx / amax;
    float sy = ny / amax;
    float snorm = sqrt(sx * sx + sy * sy);
    float angle = amax * snorm;
    ax = sx / snorm;
    ay = sy / snorm;
    c = cos(angle);
    s = sin(angle);
    float half_s = sin(0.5f * angle);
    omc = 2.0f * half_s * half_s;
}

inline void rotate_rf_spatial(
    float ax, float ay, float c, float s, float omc,
    thread float &mx, thread float &my, thread float2 &mz_ds
) {
    float mz = mz_ds.x;
    float par = mx * ax + my * ay;
    float perp = -mx * ay + my * ax;
    float rot = perp * c - mz * s;
    mx = par * ax - rot * ay;
    my = par * ay + rot * ax;
    float2 nz = ds_add(mz_ds, ds_mul_f(mz_ds, -omc));
    nz = ds_add_f(nz, perp * s);
    mz_ds = nz;
}

/* =========================================================================
 * Delayed time curve lookup (DS precision, fast single-region interval path)
 * ========================================================================= */
inline int locate_curve_region(
    device const MetalCurveRegion *regions, uint offset, uint n_regions, float2 q
) {
    int lo = 0;
    int hi = (int)n_regions;
    while (hi - lo > 1) {
        int mid = lo + (hi - lo) / 2;
        if (ds_ge(q, regions[offset + (uint)mid].bound_lo)) {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    return lo;
}

inline float eval_curve_region(MetalCurveRegion reg, float2 q) {
    float2 dq = ds_sub(q, reg.x0);
    return ds_add(ds_mul(reg.slope, dq), reg.y0).x;
}

inline float eval_curve_cached(
    device const MetalCurveRegion *regions, uint offset, uint n_regions,
    thread int &cached_idx, float2 q
) {
    MetalCurveRegion reg;
    if (cached_idx >= 0) {
        reg = regions[offset + (uint)cached_idx];
        if (!ds_lt(q, reg.bound_lo) && ds_lt(q, reg.bound_hi)) {
            return eval_curve_region(reg, q);
        }
    }
    cached_idx = locate_curve_region(regions, offset, n_regions, q);
    reg = regions[offset + (uint)cached_idx];
    return eval_curve_region(reg, q);
}

inline void eval_spatial_interval_sources(
    constant DynMetalParams &P,
    device const MetalCurveRegion *curves,
    MetalIntervalTime itime,
    float2 delay,
    float delivery,
    float spin_eq,
    float h,
    thread int &rate_reg,
    thread int &pol_reg,
    thread bool &active_out,
    thread float s_start[2], thread float s_slope[2],
    thread float c_start[2], thread float c_slope[2]
) {
    active_out = false;
    if (P.rate_nonzero == 0 || delivery == 0.0f) return;
    float2 q_end = ds_sub(itime.t2, delay);
    float2 q_start = ds_sub(itime.t0, delay);
    if (ds_lt(q_end, P.support_lo) || ds_ge(q_start, P.support_hi)) return;

    float2 q_mid = ds_sub(itime.t1, delay);
    float r[3];
    if (P.rate_step != 0) {
        float2 m0 = ds_mul_f(ds_add(q_start, q_mid), 0.5f);
        float2 m1 = ds_mul_f(ds_add(q_mid, q_end), 0.5f);
        r[0] = eval_curve_cached(curves, 0u, P.rate_n_regions, rate_reg, m0);
        r[1] = eval_curve_cached(curves, 0u, P.rate_n_regions, rate_reg, m1);
        r[2] = r[1];
    } else {
        if (rate_reg < 0 ||
            ds_lt(q_start, curves[rate_reg].bound_lo) ||
            ds_ge(q_start, curves[rate_reg].bound_hi)) {
            rate_reg = locate_curve_region(curves, 0u, P.rate_n_regions, q_start);
        }
        MetalCurveRegion reg = curves[rate_reg];
        if (ds_lt(q_end, reg.bound_hi)) {
            /* Fast single-region linear path (99.9% of intervals) */
            r[0] = eval_curve_region(reg, q_start);
            r[1] = eval_curve_region(reg, q_mid);
            r[2] = eval_curve_region(reg, q_end);
        } else {
            r[0] = eval_curve_region(reg, q_start);
            r[1] = eval_curve_cached(curves, 0u, P.rate_n_regions, rate_reg, q_mid);
            r[2] = eval_curve_cached(curves, 0u, P.rate_n_regions, rate_reg, q_end);
        }
    }

    float pv[3] = {1.0f, 1.0f, 1.0f};
    if (P.polarized != 0) {
        uint po = P.rate_n_regions;
        if (P.pol_step != 0) {
            float2 m0 = ds_mul_f(ds_add(q_start, q_mid), 0.5f);
            float2 m1 = ds_mul_f(ds_add(q_mid, q_end), 0.5f);
            pv[0] = eval_curve_cached(curves, po, P.pol_n_regions, pol_reg, m0);
            pv[1] = eval_curve_cached(curves, po, P.pol_n_regions, pol_reg, m1);
            pv[2] = pv[1];
        } else {
            if (pol_reg < 0 ||
                ds_lt(q_start, curves[po + (uint)pol_reg].bound_lo) ||
                ds_ge(q_start, curves[po + (uint)pol_reg].bound_hi)) {
                pol_reg = locate_curve_region(curves, po, P.pol_n_regions, q_start);
            }
            MetalCurveRegion preg = curves[po + (uint)pol_reg];
            if (ds_lt(q_end, preg.bound_hi)) {
                pv[0] = eval_curve_region(preg, q_start);
                pv[1] = eval_curve_region(preg, q_mid);
                pv[2] = eval_curve_region(preg, q_end);
            } else {
                pv[0] = eval_curve_region(preg, q_start);
                pv[1] = eval_curve_cached(curves, po, P.pol_n_regions, pol_reg, q_mid);
                pv[2] = eval_curve_cached(curves, po, P.pol_n_regions, pol_reg, q_end);
            }
        }
    }

    float inv_h = 1.0f / h;
    for (int h_idx = 0; h_idx < 2; h_idx++) {
        float ra = r[h_idx];
        float rb = (P.rate_step != 0) ? r[h_idx] : r[h_idx + 1];
        float pa = pv[h_idx];
        float pb = (P.pol_step != 0) ? pv[h_idx] : pv[h_idx + 1];
        float src_s, src_e, cs, ce;
        if (P.spatial_mode == 1u) {
            src_s = delivery * ra;
            src_e = delivery * rb;
            cs = 0.0f; ce = 0.0f;
        } else {
            cs = delivery * ra;
            ce = delivery * rb;
            src_s = (P.polarized != 0) ? cs * pa : cs;
            src_e = (P.polarized != 0) ? ce * pb : ce;
            if (P.spatial_mode == 3u) {
                cs = 0.0f; ce = 0.0f;
            }
        }
        float ps = src_s - spin_eq * cs;
        float pe = src_e - spin_eq * ce;
        s_start[h_idx] = ps;
        s_slope[h_idx] = (pe - ps) * inv_h;
        c_start[h_idx] = cs;
        c_slope[h_idx] = (ce - cs) * inv_h;
    }
    active_out = true;
}

/* =========================================================================
 * Register-cached current group coefficients (reloaded only when group changes)
 * ========================================================================= */
struct LoadedGroup {
    int group;
    int grad;
    float2 grad_pd;
    float2 h_ds;
    float fac_r[FC_NPOOLS];
    float fac_i[FC_NPOOLS];
    float fr2[FC_NPOOLS];
    float fi2[FC_NPOOLS];
    float d_ea;
    float d_eb[FC_NPOOLS];
    float kt[FC_NPOOLS];
    float qg;
    float f0a;
    float f1a;
    float kj0[FC_NPOOLS];
    float kj1[FC_NPOOLS];
#if FC_TRACK_CONC
    float d_eac;
    float d_qh;
    float ktc[FC_NPOOLS];
    float f0ac;
    float f1ac;
    float kj0c[FC_NPOOLS];
    float kj1c[FC_NPOOLS];
#endif
};

inline void load_group_coeffs_into_regs(
    constant DynMetalParams &P,
    uint N, uint spin, int g_idx,
    device const MetalGroupHeader *groups,
    device const float *group_coeffs,
    thread LoadedGroup &LG
) {
    LG.group = g_idx;
    LG.grad = -2; /* force fr2/fi2 refresh */
    LG.h_ds = groups[g_idx].half_dt;
    uint gbase = (uint)g_idx * P.group_coeff_stride;
    for (uint p = 0; p < FC_NPOOLS; p++) {
        LG.fac_r[p] = group_coeffs[(gbase + 2u * p + 0u) * N + spin];
        LG.fac_i[p] = group_coeffs[(gbase + 2u * p + 1u) * N + spin];
    }
    LG.d_ea = group_coeffs[(gbase + 3u * FC_NPOOLS) * N + spin];
    for (uint j = 0; j + 1 < FC_NPOOLS; j++) {
        LG.d_eb[j] = group_coeffs[(gbase + 3u * FC_NPOOLS + 1u + j) * N + spin];
        LG.kt[j]   = group_coeffs[(gbase + 4u * FC_NPOOLS + j) * N + spin];
    }
    LG.qg = group_coeffs[(gbase + 5u * FC_NPOOLS - 1u) * N + spin];
    uint off = 5u * FC_NPOOLS;
    if (P.has_sources != 0) {
        LG.f0a = group_coeffs[(gbase + off + 0u) * N + spin];
        LG.f1a = group_coeffs[(gbase + off + 1u) * N + spin];
        for (uint j = 0; j + 1 < FC_NPOOLS; j++) {
            LG.kj0[j] = group_coeffs[(gbase + off + 2u + j) * N + spin];
            LG.kj1[j] = group_coeffs[(gbase + off + 1u + FC_NPOOLS + j) * N + spin];
        }
        off += 2u * FC_NPOOLS;
    }
#if FC_TRACK_CONC
    LG.d_eac = group_coeffs[(gbase + off + 0u) * N + spin];
    LG.d_qh  = group_coeffs[(gbase + off + 1u) * N + spin];
    for (uint j = 0; j + 1 < FC_NPOOLS; j++) {
        LG.ktc[j] = group_coeffs[(gbase + off + 2u + j) * N + spin];
    }
    off += FC_NPOOLS + 1u;
    if (P.has_sources != 0 && P.conc_sources != 0) {
        LG.f0ac = group_coeffs[(gbase + off + 0u) * N + spin];
        LG.f1ac = group_coeffs[(gbase + off + 1u) * N + spin];
        for (uint j = 0; j + 1 < FC_NPOOLS; j++) {
            LG.kj0c[j] = group_coeffs[(gbase + off + 2u + j) * N + spin];
            LG.kj1c[j] = group_coeffs[(gbase + off + 1u + FC_NPOOLS + j) * N + spin];
        }
    }
#endif
}

/* =========================================================================
 * Lean hot-loop interval stepper reading from register-cached LoadedGroup
 * ========================================================================= */
inline void apply_transverse_half_lg(
    uint N, uint spin, uint gbase,
    thread LoadedGroup &LG,
    device const float *group_coeffs,
    thread float mx[FC_NPOOLS], thread float my[FC_NPOOLS],
    bool has_grad, float gc, float gs,
    MetalGradEntry g_entry,
    float2 px, float2 py, float2 pz,
    device const float2 *fs_all,
    float2 pd, bool pd_eq_h, bool reuse_grad
) {
    if (pd_eq_h && (!has_grad || reuse_grad)) {
        for (uint p = 0; p < FC_NPOOLS; p++) {
            float fr = LG.fac_r[p];
            float fi = LG.fac_i[p];
            if (has_grad) {
                float nr = fr * gc - fi * gs;
                float ni = fr * gs + fi * gc;
                fr = nr; fi = ni;
            }
            float x = mx[p], y = my[p];
            mx[p] = x * fr - y * fi;
            my[p] = x * fi + y * fr;
        }
    } else {
        float2 fg = has_grad ? grad_freq_ds(g_entry, px, py, pz) : float2(0.0f, 0.0f);
        for (uint p = 0; p < FC_NPOOLS; p++) {
            float s, c;
            sincos_ds_freq(ds_add(fs_all[p * N + spin], fg), pd, s, c);
            float e2 = group_coeffs[(gbase + 2u * FC_NPOOLS + p) * N + spin];
            float fr = e2 * c;
            float fi = e2 * s;
            float x = mx[p], y = my[p];
            mx[p] = x * fr - y * fi;
            my[p] = x * fi + y * fr;
        }
    }
}

inline void apply_longitudinal_half_lg(
    constant DynMetalParams &P,
    thread LoadedGroup &LG,
    thread float2 mz[FC_NPOOLS],
    thread float2 mc[FC_NPOOLS],
    float spin_eq,
    bool in_excess_form,
    bool has_src,
    float s_start, float s_slope,
    float c_start, float c_slope
) {
    bool do_couple = (!in_excess_form) && FC_TRACK_CONC && (P.equilibrium != 0.0f || P.has_spin_eq != 0);
    if (do_couple) {
        for (uint p = 0; p < FC_NPOOLS; p++) {
            mz[p] = ds_sub_fast(mz[p], ds_mul_f(mc[p], spin_eq));
        }
    }

    float2 prec = mz[0];
    mz[0] = apply_encoded_decay(prec, LG.d_ea);
    for (uint j = 0; j + 1 < FC_NPOOLS; j++) {
        float2 dec = apply_encoded_decay(mz[j + 1], LG.d_eb[j]);
        mz[j + 1] = ds_add_fast(dec, ds_mul_f(prec, LG.kt[j]));
    }

    if (has_src && P.has_sources != 0) {
        mz[0] = ds_add_f_fast(mz[0], fma(s_start, LG.f0a, s_slope * LG.f1a));
        for (uint j = 0; j + 1 < FC_NPOOLS; j++) {
            mz[j + 1] = ds_add_f_fast(mz[j + 1], fma(s_start, LG.kj0[j], s_slope * LG.kj1[j]));
        }
    }

#if FC_TRACK_CONC
    float2 cprec = mc[0];
    mc[0] = apply_encoded_decay(cprec, LG.d_eac);
    for (uint j = 0; j + 1 < FC_NPOOLS; j++) {
        float2 cdec = (P.has_washout_loss != 0) ? apply_encoded_decay(mc[j + 1], LG.d_qh) : mc[j + 1];
        mc[j + 1] = ds_add_fast(cdec, ds_mul_f(cprec, LG.ktc[j]));
    }
    if (has_src && P.has_sources != 0 && P.conc_sources != 0) {
        mc[0] = ds_add_f_fast(mc[0], fma(c_start, LG.f0ac, c_slope * LG.f1ac));
        for (uint j = 0; j + 1 < FC_NPOOLS; j++) {
            mc[j + 1] = ds_add_f_fast(mc[j + 1], fma(c_start, LG.kj0c[j], c_slope * LG.kj1c[j]));
        }
    }
    if (do_couple) {
        for (uint p = 0; p < FC_NPOOLS; p++) {
            mz[p] = ds_add_fast(mz[p], ds_mul_f(mc[p], spin_eq));
        }
    }
#endif
}

inline void apply_washout_gains(
    constant DynMetalParams &P,
    device const float *washout_table,
    int washout_row, int half_idx, int comp, float qg,
    bool in_excess_form, float spin_eq,
    thread float2 mz[FC_NPOOLS],
    thread float2 mc[FC_NPOOLS]
) {
    uint base = ((((uint)washout_row * 2u + (uint)half_idx) * P.washout_compartments + (uint)comp) * FC_NPOOLS) * 2u;
    bool coupled = in_excess_form && FC_TRACK_CONC && (P.equilibrium != 0.0f || P.has_spin_eq != 0);
    for (uint p = 0; p < FC_NPOOLS; p++) {
        float gm = washout_table[base + 2u * p];
#if FC_TRACK_CONC
        float gc = washout_table[base + 2u * p + 1u];
        float eff_gm = coupled ? (gm - spin_eq * gc) : gm;
        mz[p] = ds_add_f_fast(mz[p], eff_gm * qg);
        mc[p] = ds_add_f_fast(mc[p], gc * qg);
#else
        mz[p] = ds_add_f_fast(mz[p], gm * qg);
#endif
    }
}

inline void step_one_interval_gc(
    constant DynMetalParams &P,
    uint N, uint spin,
    MetalInterval iv,
    device const MetalGroupHeader *groups,
    device const float *group_coeffs,
    device const float2 *fs_all,
    device const MetalRfEntry *rf_table,
    device const MetalGradEntry *grad_table,
    device const float *source_table,
    device const MetalIntervalTime *interval_times,
    device const float *washout_table,
    device const MetalCurveRegion *curves,
    uint interval_idx,
    float2 px, float2 py, float2 pz,
    float delivery,
    float2 tx,
    float2 delay,
    int spin_w_comp,
    float spin_eq,
    bool in_excess_form,
    int build_src_mode,
    float b_e0_0, float b_de_0, float b_c0_0, float b_dc_0,
    float b_e0_1, float b_de_1, float b_c0_1, float b_dc_1,
    bool allow_washout_gains,
    thread LoadedGroup &LG,
    thread int &prev_grad,
    thread float2 &prev_grad_pd,
    thread float &gc, thread float &gs,
    thread int &rate_reg, thread int &pol_reg,
    thread float mx[FC_NPOOLS], thread float my[FC_NPOOLS],
    thread float2 mz[FC_NPOOLS], thread float2 mc[FC_NPOOLS]
) {
    if (LG.group != iv.group) {
        load_group_coeffs_into_regs(P, N, spin, iv.group, groups, group_coeffs, LG);
    }
    uint gbase = (uint)iv.group * P.group_coeff_stride;
    float2 h_ds = LG.h_ds;

    bool has_grad = (iv.grad >= 0);
    MetalGradEntry g_entry;
    if (has_grad) {
        if (iv.grad != prev_grad || iv.pd1.x != prev_grad_pd.x || iv.pd1.y != prev_grad_pd.y) {
            g_entry = grad_table[iv.grad];
            float2 fg = grad_freq_ds(g_entry, px, py, pz);
            sincos_ds_freq(fg, iv.pd1, gs, gc);
            prev_grad = iv.grad;
            prev_grad_pd = iv.pd1;
        }
    }

    bool has_src = false;
    float s_start[2] = {0.0f, 0.0f};
    float s_slope[2] = {0.0f, 0.0f};
    float c_start[2] = {0.0f, 0.0f};
    float c_slope[2] = {0.0f, 0.0f};
    if (build_src_mode == 2) {
        has_src = true;
        float shift = (P.has_spin_eq != 0) ? (P.equilibrium - spin_eq) : 0.0f;
        s_start[0] = delivery * (b_e0_0 + shift * b_c0_0);
        s_slope[0] = delivery * (b_de_0 + shift * b_dc_0);
        c_start[0] = delivery * b_c0_0;
        c_slope[0] = delivery * b_dc_0;
        s_start[1] = delivery * (b_e0_1 + shift * b_c0_1);
        s_slope[1] = delivery * (b_de_1 + shift * b_dc_1);
        c_start[1] = delivery * b_c0_1;
        c_slope[1] = delivery * b_dc_1;
    } else if (build_src_mode == 0) {
        if (P.spatial_sources != 0) {
            eval_spatial_interval_sources(
                P, curves, interval_times[interval_idx], delay, delivery, spin_eq, h_ds.x,
                rate_reg, pol_reg, has_src, s_start, s_slope, c_start, c_slope
            );
        } else if (iv.src >= 0) {
            has_src = true;
            uint sb = (uint)iv.src * 8u;
            float shift = (P.has_spin_eq != 0) ? (P.equilibrium - spin_eq) : 0.0f;
            float e0 = source_table[sb + 0u], de = source_table[sb + 1u];
            float c0 = source_table[sb + 2u], dc = source_table[sb + 3u];
            s_start[0] = delivery * (e0 + shift * c0);
            s_slope[0] = delivery * (de + shift * dc);
            c_start[0] = delivery * c0;
            c_slope[0] = delivery * dc;
            float e1 = source_table[sb + 4u], de1 = source_table[sb + 5u];
            float c1 = source_table[sb + 6u], dc1 = source_table[sb + 7u];
            s_start[1] = delivery * (e1 + shift * c1);
            s_slope[1] = delivery * (de1 + shift * dc1);
            c_start[1] = delivery * c1;
            c_slope[1] = delivery * dc1;
        }
    }

    bool do_washout = allow_washout_gains && P.has_washout_gains != 0 &&
                      iv.washout >= 0 && spin_w_comp >= 0;

    bool pd1_eq_h = (iv.pd1.x == h_ds.x && iv.pd1.y == h_ds.y);
    bool pd2_eq_h = (iv.pd2.x == h_ds.x && iv.pd2.y == h_ds.y);
    bool pd2_eq_pd1 = (iv.pd2.x == iv.pd1.x && iv.pd2.y == iv.pd1.y);

    if (iv.rf < 0 && pd1_eq_h && pd2_eq_h && (!has_grad || pd2_eq_pd1)) {
        if (LG.grad != iv.grad || (has_grad && (LG.grad_pd.x != iv.pd1.x || LG.grad_pd.y != iv.pd1.y))) {
            LG.grad = iv.grad;
            LG.grad_pd = iv.pd1;
            for (uint p = 0; p < FC_NPOOLS; p++) {
                float fr = LG.fac_r[p];
                float fi = LG.fac_i[p];
                if (has_grad) {
                    float nr = fr * gc - fi * gs;
                    float ni = fr * gs + fi * gc;
                    fr = nr; fi = ni;
                }
                LG.fr2[p] = fr * fr - fi * fi;
                LG.fi2[p] = 2.0f * fr * fi;
            }
        }
        for (uint p = 0; p < FC_NPOOLS; p++) {
            float x = mx[p], y = my[p];
            mx[p] = x * LG.fr2[p] - y * LG.fi2[p];
            my[p] = x * LG.fi2[p] + y * LG.fr2[p];
        }
        apply_longitudinal_half_lg(P, LG, mz, mc, spin_eq, in_excess_form, has_src, s_start[0], s_slope[0], c_start[0], c_slope[0]);
        if (do_washout) apply_washout_gains(P, washout_table, iv.washout, 0, spin_w_comp, LG.qg, in_excess_form, spin_eq, mz, mc);
        apply_longitudinal_half_lg(P, LG, mz, mc, spin_eq, in_excess_form, has_src, s_start[1], s_slope[1], c_start[1], c_slope[1]);
        if (do_washout) apply_washout_gains(P, washout_table, iv.washout, 1, spin_w_comp, LG.qg, in_excess_form, spin_eq, mz, mc);
        return;
    }

    if (has_grad && !(pd1_eq_h && pd2_eq_h && pd2_eq_pd1)) {
        g_entry = grad_table[iv.grad];
    }

    apply_transverse_half_lg(N, spin, gbase, LG, group_coeffs, mx, my, has_grad, gc, gs, g_entry, px, py, pz, fs_all, iv.pd1, pd1_eq_h, true);
    apply_longitudinal_half_lg(P, LG, mz, mc, spin_eq, in_excess_form, has_src, s_start[0], s_slope[0], c_start[0], c_slope[0]);
    if (do_washout) apply_washout_gains(P, washout_table, iv.washout, 0, spin_w_comp, LG.qg, in_excess_form, spin_eq, mz, mc);

    if (iv.rf >= 0) {
        bool rf_coupled = in_excess_form && FC_TRACK_CONC && (P.equilibrium != 0.0f || P.has_spin_eq != 0);
        if (rf_coupled) {
            for (uint p = 0; p < FC_NPOOLS; p++) mz[p] = ds_add_fast(mz[p], ds_mul_f(mc[p], spin_eq));
        }
        MetalRfEntry rf = rf_table[iv.rf];
        if (P.has_spatial_tx != 0) {
            float ax, ay, c, s, omc;
            prepare_spatial_rf(rf, tx, ax, ay, c, s, omc);
            for (uint p = 0; p < FC_NPOOLS; p++) {
                rotate_rf_spatial(ax, ay, c, s, omc, mx[p], my[p], mz[p]);
            }
        } else {
            for (uint p = 0; p < FC_NPOOLS; p++) {
                rotate_rf_const(rf, mx[p], my[p], mz[p]);
            }
        }
        if (rf_coupled) {
            for (uint p = 0; p < FC_NPOOLS; p++) mz[p] = ds_sub_fast(mz[p], ds_mul_f(mc[p], spin_eq));
        }
    }

    apply_transverse_half_lg(N, spin, gbase, LG, group_coeffs, mx, my, has_grad, gc, gs, g_entry, px, py, pz, fs_all, iv.pd2, pd2_eq_h, pd2_eq_pd1);
    apply_longitudinal_half_lg(P, LG, mz, mc, spin_eq, in_excess_form, has_src, s_start[1], s_slope[1], c_start[1], c_slope[1]);
    if (do_washout) apply_washout_gains(P, washout_table, iv.washout, 1, spin_w_comp, LG.qg, in_excess_form, spin_eq, mz, mc);
}

/* =========================================================================
 * KERNEL 1: Build cached RF propagator (2D grid: x=spin, y=column)
 * ========================================================================= */
kernel void dynamic_build_propagator(
    constant DynMetalParams &P          [[buffer(0)]],
    device const float2 *pos_xyz        [[buffer(1)]],
    device const float2 *fs_all         [[buffer(2)]],
    device const float *spin_scalars    [[buffer(4)]],
    device const float2 *tx_buf         [[buffer(7)]],
    device const MetalCurveRegion *curves [[buffer(9)]],
    device const MetalGroupHeader *groups [[buffer(14)]],
    device const float *group_coeffs    [[buffer(15)]],
    device const MetalInterval *intervals [[buffer(16)]],
    device const MetalRfEntry *rf_table [[buffer(17)]],
    device const MetalGradEntry *grad_table [[buffer(18)]],
    device const float *source_table    [[buffer(19)]],
    device const MetalIntervalTime *interval_times [[buffer(20)]],
    device const float *washout_table   [[buffer(21)]],
    constant BuildPropParams &BP        [[buffer(24)]],
    device float *propagators           [[buffer(26)]],
    device const float *basis_rows      [[buffer(28)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint spin = gid.x;
    uint col = gid.y;
    if (spin >= P.nspins || col >= BP.n_cols) return;
    if (FC_NPOOLS == 1u && col >= BP.block && col < 2u * BP.block) return;

    uint N = P.nspins;
    float2 px = pos_xyz[spin];
    float2 py = pos_xyz[N + spin];
    float2 pz = pos_xyz[2u * N + spin];
    float delivery = (P.has_sources != 0) ? spin_scalars[P.off_delivery + spin] : 0.0f;
    float spin_eq = (P.has_spin_eq != 0) ? spin_scalars[P.off_spin_eq + spin] : P.equilibrium;
    float2 tx = (P.has_spatial_tx != 0) ? tx_buf[spin] : float2(1.0f, 0.0f);

    float mx[FC_NPOOLS];
    float my[FC_NPOOLS];
    float2 mz[FC_NPOOLS];
    float2 mc[FC_NPOOLS];
    for (uint p = 0; p < FC_NPOOLS; p++) {
        mx[p] = 0.0f; my[p] = 0.0f;
        mz[p] = float2(0.0f, 0.0f); mc[p] = float2(0.0f, 0.0f);
    }

    if (col < 2u * BP.block) {
        uint comp = col % BP.block;
        uint p_start = (col < BP.block) ? 0u : 1u;
        uint p_end = (col < BP.block) ? 1u : FC_NPOOLS;
        for (uint p = p_start; p < p_end; p++) {
            if (comp == 0u) mx[p] = 1.0f;
            else if (comp == 1u) my[p] = 1.0f;
            else if (comp == 2u) mz[p] = float2(1.0f, 0.0f);
            else if (FC_TRACK_CONC) mc[p] = float2(1.0f, 0.0f);
        }
    }

    LoadedGroup LG;
    LG.group = -1;
    LG.grad = -2;
    int prev_grad = -1;
    float2 prev_grad_pd = float2(0.0f, 0.0f);
    float gc = 1.0f, gs = 0.0f;
    int rate_reg = -1, pol_reg = -1;

    bool is_source_col = (col >= 2u * BP.block);
    uint shape = is_source_col ? (col - 2u * BP.block) : 0u;
    uint node_idx = shape % 3u;
    bool is_conc_shape = is_source_col && (shape >= BP.excess);

    for (uint i = BP.first; i < BP.end; i++) {
        float e0_0 = 0.0f, de_0 = 0.0f, c0_0 = 0.0f, dc_0 = 0.0f;
        float e0_1 = 0.0f, de_1 = 0.0f, c0_1 = 0.0f, dc_1 = 0.0f;
        if (is_source_col) {
            uint bo = ((BP.basis + (i - BP.first)) * 3u + node_idx) * 4u;
            if (is_conc_shape) {
                c0_0 = basis_rows[bo + 0u]; dc_0 = basis_rows[bo + 1u];
                c0_1 = basis_rows[bo + 2u]; dc_1 = basis_rows[bo + 3u];
            } else {
                e0_0 = basis_rows[bo + 0u]; de_0 = basis_rows[bo + 1u];
                e0_1 = basis_rows[bo + 2u]; de_1 = basis_rows[bo + 3u];
            }
        }
        step_one_interval_gc(
            P, N, spin, intervals[i], groups, group_coeffs, fs_all,
            rf_table, grad_table, source_table, interval_times, washout_table, curves,
            i, px, py, pz, delivery, tx, float2(0.0f, 0.0f), -1, spin_eq, false,
            is_source_col ? 2 : 1, e0_0, de_0, c0_0, dc_0, e0_1, de_1, c0_1, dc_1,
            false, LG, prev_grad, prev_grad_pd, gc, gs, rate_reg, pol_reg,
            mx, my, mz, mc
        );
    }

    int rows = BP.col_rows[col];
    uint entry_base = BP.entry * BP.prop_values;
    int off0 = BP.pool0_col_off[col];
    if (off0 >= 0) {
        uint v = entry_base + (uint)off0;
        propagators[(v + 0u) * N + spin] = mx[0];
        propagators[(v + 1u) * N + spin] = my[0];
        propagators[(v + 2u) * N + spin] = mz[0].x;
        if (rows == 4 && FC_TRACK_CONC) {
            propagators[(v + 3u) * N + spin] = mc[0].x;
        }
    }
    int offp = BP.prod_col_off[col];
    if (offp >= 0 && FC_NPOOLS > 1u) {
        for (uint p = 1u; p < FC_NPOOLS; p++) {
            uint v = entry_base + (uint)offp + (p - 1u) * BP.prod_block_stride;
            propagators[(v + 0u) * N + spin] = mx[p];
            propagators[(v + 1u) * N + spin] = my[p];
            propagators[(v + 2u) * N + spin] = mz[p].x;
            if (rows == 4 && FC_TRACK_CONC) {
                propagators[(v + 3u) * N + spin] = mc[p].x;
            }
        }
    }
}

/* =========================================================================
 * Helper: evaluate spatial segment weights & in-place reverse-pool apply
 * ========================================================================= */
inline bool eval_segment_spatial_weights(
    constant DynMetalParams &P,
    device const MetalCurveRegion *curves,
    device const MetalIntervalTime *interval_times,
    uint first, uint end,
    float2 delay, float delivery,
    thread int &rate_reg, thread int &pol_reg,
    thread float weights[6]
) {
    for (int k = 0; k < 6; k++) weights[k] = 0.0f;
    if (P.rate_nonzero == 0 || delivery == 0.0f) return false;

    MetalIntervalTime tf = interval_times[first];
    MetalIntervalTime tl = interval_times[end - 1u];
    MetalIntervalTime tm = interval_times[first + (end - first) / 2u];

    float2 rate_first = (P.rate_step != 0) ? ds_mul_f(ds_add(tf.t0, tf.t1), 0.5f) : tf.t0;
    float2 rate_last  = (P.rate_step != 0) ? ds_mul_f(ds_add(tl.t1, tl.t2), 0.5f) : tl.t2;
    float2 q_first = ds_sub(rate_first, delay);
    float2 q_last  = ds_sub(rate_last, delay);
    if (ds_lt(q_last, P.support_lo) || ds_ge(q_first, P.support_hi)) return false;

    if (rate_reg < 0 ||
        ds_lt(q_first, curves[rate_reg].bound_lo) ||
        ds_ge(q_first, curves[rate_reg].bound_hi)) {
        rate_reg = locate_curve_region(curves, 0u, P.rate_n_regions, q_first);
    }
    MetalCurveRegion r0 = curves[rate_reg];
    if (ds_lt(q_last, r0.bound_lo) || ds_ge(q_last, r0.bound_hi)) return true;

    MetalCurveRegion r1;
    if (P.polarized != 0) {
        uint po = P.rate_n_regions;
        float2 pol_first = (P.pol_step != 0) ? ds_mul_f(ds_add(tf.t0, tf.t1), 0.5f) : tf.t0;
        float2 pol_last  = (P.pol_step != 0) ? ds_mul_f(ds_add(tl.t1, tl.t2), 0.5f) : tl.t2;
        float2 pq_first = ds_sub(pol_first, delay);
        float2 pq_last  = ds_sub(pol_last, delay);
        if (pol_reg < 0 ||
            ds_lt(pq_first, curves[po + (uint)pol_reg].bound_lo) ||
            ds_ge(pq_first, curves[po + (uint)pol_reg].bound_hi)) {
            pol_reg = locate_curve_region(curves, po, P.pol_n_regions, pq_first);
        }
        r1 = curves[po + (uint)pol_reg];
        if (ds_lt(pq_last, r1.bound_lo) || ds_ge(pq_last, r1.bound_hi)) return true;
    }

    float2 nodes[3] = { tf.t0, tm.t1, tl.t2 };
    for (int j = 0; j < 3; j++) {
        float2 q = ds_sub(nodes[j], delay);
        float rate = eval_curve_region(r0, q);
        float mag, conc;
        if (P.spatial_mode == 1u) {
            mag = rate; conc = 0.0f;
        } else {
            mag = (P.polarized != 0) ? (rate * eval_curve_region(r1, q)) : rate;
            conc = (P.spatial_mode == 3u) ? 0.0f : rate;
        }
        weights[j] = mag - P.equilibrium * conc;
        weights[3 + j] = conc;
    }
    return false;
}

/* Reverse-pool in-place apply: updates products (np-1..1) first, then pool 0.
 * Zero extra pool state arrays -> cuts 18-36 registers!
 */
inline void apply_cached_propagator_inplace(
    constant DynMetalParams &P,
    device const float *propagators,
    uint entry, uint spin,
    float weights[6],
    float phase_c, float phase_s,
    thread float mx[FC_NPOOLS], thread float my[FC_NPOOLS],
    thread float2 mz[FC_NPOOLS], thread float2 mc[FC_NPOOLS]
) {
    bool rotate = !(phase_c == 1.0f && phase_s == 0.0f);
    if (rotate) {
        for (uint p = 0; p < FC_NPOOLS; p++) {
            float x = mx[p], y = my[p];
            mx[p] = x * phase_c + y * phase_s;
            my[p] = -x * phase_s + y * phase_c;
        }
    }

    uint block = FC_TRACK_CONC ? 4u : 3u;
    uint excess = (P.has_sources != 0) ? 3u : 0u;
    uint n_cols = 2u * block + excess + ((P.has_sources != 0 && FC_TRACK_CONC && P.conc_sources != 0) ? 3u : 0u);
    uint N = P.nspins;
    uint entry_base = entry * P.prop_values;

    for (int pi = (int)FC_NPOOLS - 1; pi >= 0; pi--) {
        uint pool = (uint)pi;
        uint a_idx = entry_base + (pool == 0u ? 0u : (P.prop_prod_base + (pool - 1u) * P.prop_prod_stride));

        float acc_x = 0.0f;
        float acc_y = 0.0f;
        float2 acc_z = float2(0.0f, 0.0f);
        float2 acc_c = float2(0.0f, 0.0f);

        uint n_list = (pool > 0u) ? n_cols : (n_cols - block);
        for (uint k = 0; k < n_list; k++) {
            uint col;
            if (pool > 0u) {
                if (k < block) col = block + k;
                else if (k < 2u * block) col = k - block;
                else col = k;
            } else {
                col = (k < block) ? k : (k + block);
            }

            uint rows = 3u;
            if (FC_TRACK_CONC) {
                if (col == 3u || col == 7u || col >= 2u * block + excess) rows = 4u;
            }

            float2 inp_ds = float2(0.0f, 0.0f);
            bool active = true;
            if (col < block) {
                if (col == 0u) inp_ds = float2(mx[0], 0.0f);
                else if (col == 1u) inp_ds = float2(my[0], 0.0f);
                else if (col == 2u) inp_ds = mz[0];
                else inp_ds = mc[0];
            } else if (col < 2u * block) {
                uint c0 = col - block;
                if (c0 == 0u) inp_ds = float2(mx[pool], 0.0f);
                else if (c0 == 1u) inp_ds = float2(my[pool], 0.0f);
                else if (c0 == 2u) inp_ds = mz[pool];
                else inp_ds = mc[pool];
            } else {
                uint shape = col - 2u * block;
                uint w_idx = (shape < excess) ? shape : (3u + shape - excess);
                float w = weights[w_idx];
                active = (w != 0.0f);
                inp_ds = float2(w, 0.0f);
            }

            if (active) {
                float a0 = propagators[(a_idx + 0u) * N + spin];
                float a1 = propagators[(a_idx + 1u) * N + spin];
                float a2 = propagators[(a_idx + 2u) * N + spin];
                acc_x = fma(a0, inp_ds.x, acc_x);
                acc_y = fma(a1, inp_ds.x, acc_y);
                acc_z = ds_add(acc_z, ds_mul_f(inp_ds, a2));
                if (rows == 4u && FC_TRACK_CONC) {
                    float a3 = propagators[(a_idx + 3u) * N + spin];
                    acc_c = ds_add(acc_c, ds_mul_f(inp_ds, a3));
                }
            }
            a_idx += rows;
        }

        if (rotate) {
            mx[pool] = acc_x * phase_c - acc_y * phase_s;
            my[pool] = acc_x * phase_s + acc_y * phase_c;
        } else {
            mx[pool] = acc_x;
            my[pool] = acc_y;
        }
        mz[pool] = acc_z;
        if (FC_TRACK_CONC) mc[pool] = acc_c;
    }
}

/* =========================================================================
 * KERNEL 2: Main dynamic slice execution (lean registers, zero atomics for ADC)
 * ========================================================================= */
kernel void dynamic_run_slice(
    constant DynMetalParams &P          [[buffer(0)]],
    device const float2 *pos_xyz        [[buffer(1)]],
    device const float2 *fs_all         [[buffer(2)]],
    device const float *spin_scalars    [[buffer(4)]],
    device const int *spin_ints         [[buffer(5)]],
    device const float2 *rw_buf         [[buffer(6)]],
    device const float2 *tx_buf         [[buffer(7)]],
    device const float2 *arrival_delay  [[buffer(8)]],
    device const MetalCurveRegion *curves [[buffer(9)]],
    device float *mx_state              [[buffer(10)]],
    device float *my_state              [[buffer(11)]],
    device float2 *mz_state             [[buffer(12)]],
    device float2 *mc_state             [[buffer(13)]],
    device const MetalGroupHeader *groups [[buffer(14)]],
    device const float *group_coeffs    [[buffer(15)]],
    device const MetalInterval *intervals [[buffer(16)]],
    device const MetalRfEntry *rf_table [[buffer(17)]],
    device const MetalGradEntry *grad_table [[buffer(18)]],
    device const float *source_table    [[buffer(19)]],
    device const MetalIntervalTime *interval_times [[buffer(20)]],
    device const float *washout_table   [[buffer(21)]],
    device const MetalAction *actions   [[buffer(23)]],
    device float *adc_buckets           [[buffer(24)]],
    device float *ckpt_out              [[buffer(25)]],
    device const float *propagators     [[buffer(26)]],
    device const MetalSegment *segments [[buffer(27)]],
    device atomic_uint *stepwise_counter [[buffer(29)]],
    uint tg_id      [[threadgroup_position_in_grid]],
    uint lid        [[thread_position_in_threadgroup]],
    uint simd_lane  [[thread_index_in_simdgroup]],
    uint simd_id    [[simdgroup_index_in_threadgroup]]
) {
    /* 4 SIMD groups (128 threads/TG) x 4 batched ADC samples x FC_NPOOLS */
    threadgroup float tg_re[4 * 4 * FC_NPOOLS];
    threadgroup float tg_im[4 * 4 * FC_NPOOLS];

    uint N = P.nspins;
    uint stride = P.n_buckets * 128u;
    uint n_waves = (N + stride - 1u) / stride;
    uint adc_stride_bucket = FC_NPOOLS * P.ncoils * P.adc_payload_count * 2u;
    bool coupled_run = FC_TRACK_CONC && (P.equilibrium != 0.0f || P.has_spin_eq != 0);

    for (uint wave = 0; wave < n_waves; wave++) {
        uint spin = (wave * P.n_buckets + tg_id) * 128u + lid;
        bool active = (spin < N);

        float2 px = float2(0.0f), py = float2(0.0f), pz = float2(0.0f);
        float mx[FC_NPOOLS];
        float my[FC_NPOOLS];
        float2 mz[FC_NPOOLS];
        float2 mc[FC_NPOOLS];
        float delivery = 0.0f;
        float spin_eq = P.equilibrium;
        int spin_w_comp = -1;
        float2 tx = float2(1.0f, 0.0f);
        float2 delay = float2(0.0f, 0.0f);
        float2 rw0 = float2(0.0f, 0.0f);

        if (active) {
            px = pos_xyz[spin];
            py = pos_xyz[N + spin];
            pz = pos_xyz[2u * N + spin];
            if (P.has_sources != 0) delivery = spin_scalars[P.off_delivery + spin];
            if (P.has_spin_eq != 0) spin_eq = spin_scalars[P.off_spin_eq + spin];
            if (P.has_washout_gains != 0) spin_w_comp = spin_ints[P.off_washout_comp + spin];
            if (P.has_spatial_tx != 0) tx = tx_buf[spin];
            if (P.spatial_sources != 0) delay = arrival_delay[spin];
            if (P.ncoils == 1u) rw0 = rw_buf[spin];
            for (uint p = 0; p < FC_NPOOLS; p++) {
                mx[p] = mx_state[p * N + spin];
                my[p] = my_state[p * N + spin];
                mz[p] = mz_state[p * N + spin];
                if (FC_TRACK_CONC) {
                    mc[p] = mc_state[p * N + spin];
                    if (coupled_run) mz[p] = ds_sub_fast(mz[p], ds_mul_f(mc[p], spin_eq));
                } else {
                    mc[p] = float2(0.0f, 0.0f);
                }
            }
        } else {
            for (uint p = 0; p < FC_NPOOLS; p++) {
                mx[p] = 0.0f; my[p] = 0.0f;
                mz[p] = float2(0.0f); mc[p] = float2(0.0f);
            }
        }

        LoadedGroup LG;
        LG.group = -1;
        LG.grad = -2;
        int prev_grad = -1;
        float2 prev_grad_pd = float2(0.0f, 0.0f);
        float gc = 1.0f, gs = 0.0f;
        int rate_reg = -1, pol_reg = -1;
        uint local_stepwise = 0u;

        uint seg = P.seg_begin;
        for (uint i = P.i_begin; i < P.i_end; i++) {
            uint action_i = i;
            if (seg < P.seg_end && (uint)segments[seg].first == i) {
                MetalSegment sinfo = segments[seg];
                uint seg_end_i = (uint)sinfo.end;
                if (active) {
                    bool stepwise = (P.has_washout_gains != 0 && spin_w_comp >= 0 && sinfo.has_washout != 0);
                    float weights[6];
                    if (P.spatial_sources != 0) {
                        if (!stepwise) {
                            stepwise = eval_segment_spatial_weights(
                                P, curves, interval_times, (uint)sinfo.first, seg_end_i,
                                delay, delivery, rate_reg, pol_reg, weights
                            );
                        }
                    } else {
                        for (int k = 0; k < 6; k++) weights[k] = sinfo.src[k];
                    }

                    if (stepwise) {
                        local_stepwise++;
                        for (uint k = (uint)sinfo.first; k < seg_end_i; k++) {
                            step_one_interval_gc(
                                P, N, spin, intervals[k], groups, group_coeffs, fs_all,
                                rf_table, grad_table, source_table, interval_times, washout_table, curves,
                                k, px, py, pz, delivery, tx, delay, spin_w_comp, spin_eq, true,
                                0, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f,
                                true, LG, prev_grad, prev_grad_pd, gc, gs, rate_reg, pol_reg,
                                mx, my, mz, mc
                            );
                        }
                    } else {
                        if (coupled_run) {
                            for (uint p = 0; p < FC_NPOOLS; p++) mz[p] = ds_add_fast(mz[p], ds_mul_f(mc[p], spin_eq));
                        }
                        apply_cached_propagator_inplace(
                            P, propagators, (uint)sinfo.entry, spin,
                            weights, sinfo.phase_c, sinfo.phase_s,
                            mx, my, mz, mc
                        );
                        if (coupled_run) {
                            for (uint p = 0; p < FC_NPOOLS; p++) mz[p] = ds_sub_fast(mz[p], ds_mul_f(mc[p], spin_eq));
                        }
                    }
                }
                action_i = seg_end_i - 1u;
                i = action_i;
                seg++;
            } else {
                MetalInterval iv0 = intervals[i];
                uint rlen = iv0.pad0;
                if (rlen > 1u && i + rlen <= P.i_end && P.ncoils == 1u) {
                    /* Fast 4x-batched ADC readout loop (1 barrier per 4 samples across all pools!) */
                    if (active) {
                        if (LG.group != iv0.group) {
                            load_group_coeffs_into_regs(P, N, spin, iv0.group, groups, group_coeffs, LG);
                        }
                        bool has_grad = (iv0.grad >= 0);
                        if (has_grad && (iv0.grad != prev_grad || iv0.pd1.x != prev_grad_pd.x || iv0.pd1.y != prev_grad_pd.y)) {
                            MetalGradEntry ge = grad_table[iv0.grad];
                            float2 fg = grad_freq_ds(ge, px, py, pz);
                            sincos_ds_freq(fg, iv0.pd1, gs, gc);
                            prev_grad = iv0.grad;
                            prev_grad_pd = iv0.pd1;
                        }
                        if (LG.grad != iv0.grad || (has_grad && (LG.grad_pd.x != iv0.pd1.x || LG.grad_pd.y != iv0.pd1.y))) {
                            LG.grad = iv0.grad;
                            LG.grad_pd = iv0.pd1;
                            for (uint p = 0; p < FC_NPOOLS; p++) {
                                float fr = LG.fac_r[p];
                                float fi = LG.fac_i[p];
                                if (has_grad) {
                                    float nr = fr * gc - fi * gs;
                                    float ni = fr * gs + fi * gc;
                                    fr = nr; fi = ni;
                                }
                                LG.fr2[p] = fr * fr - fi * fi;
                                LG.fi2[p] = 2.0f * fr * fi;
                            }
                        }
                    }

                    uint rem = rlen;
                    uint cur_i = i;
                    while (rem > 0u) {
                        uint batch = (rem < 4u) ? rem : 4u;
                        for (uint b = 0u; b < batch; b++) {
                            uint ci = cur_i + b;
                            if (active) {
                                for (uint p = 0; p < FC_NPOOLS; p++) {
                                    float x = mx[p], y = my[p];
                                    mx[p] = x * LG.fr2[p] - y * LG.fi2[p];
                                    my[p] = x * LG.fi2[p] + y * LG.fr2[p];
                                }
                                bool has_src = false;
                                float s_start[2] = {0.0f, 0.0f};
                                float s_slope[2] = {0.0f, 0.0f};
                                float c_start[2] = {0.0f, 0.0f};
                                float c_slope[2] = {0.0f, 0.0f};
                                if (P.spatial_sources != 0) {
                                    eval_spatial_interval_sources(
                                        P, curves, interval_times[ci], delay, delivery, spin_eq, LG.h_ds.x,
                                        rate_reg, pol_reg, has_src, s_start, s_slope, c_start, c_slope
                                    );
                                } else {
                                    int sidx = intervals[ci].src;
                                    if (sidx >= 0) {
                                        has_src = true;
                                        uint sb = (uint)sidx * 8u;
                                        float shift = (P.has_spin_eq != 0) ? (P.equilibrium - spin_eq) : 0.0f;
                                        float e0 = source_table[sb + 0u], de = source_table[sb + 1u];
                                        float c0 = source_table[sb + 2u], dc = source_table[sb + 3u];
                                        s_start[0] = delivery * (e0 + shift * c0);
                                        s_slope[0] = delivery * (de + shift * dc);
                                        c_start[0] = delivery * c0;
                                        c_slope[0] = delivery * dc;
                                        float e1 = source_table[sb + 4u], de1 = source_table[sb + 5u];
                                        float c1 = source_table[sb + 6u], dc1 = source_table[sb + 7u];
                                        s_start[1] = delivery * (e1 + shift * c1);
                                        s_slope[1] = delivery * (de1 + shift * dc1);
                                        c_start[1] = delivery * c1;
                                        c_slope[1] = delivery * dc1;
                                    }
                                }
                                bool do_w = (P.has_washout_gains != 0 && spin_w_comp >= 0 && intervals[ci].washout >= 0);
                                apply_longitudinal_half_lg(P, LG, mz, mc, spin_eq, true, has_src, s_start[0], s_slope[0], c_start[0], c_slope[0]);
                                if (do_w) apply_washout_gains(P, washout_table, intervals[ci].washout, 0, spin_w_comp, LG.qg, true, spin_eq, mz, mc);
                                apply_longitudinal_half_lg(P, LG, mz, mc, spin_eq, true, has_src, s_start[1], s_slope[1], c_start[1], c_slope[1]);
                                if (do_w) apply_washout_gains(P, washout_table, intervals[ci].washout, 1, spin_w_comp, LG.qg, true, spin_eq, mz, mc);
                            }
                            for (uint p = 0; p < FC_NPOOLS; p++) {
                                float sr = active ? (mx[p] * rw0.x - my[p] * rw0.y) : 0.0f;
                                float si = active ? (mx[p] * rw0.y + my[p] * rw0.x) : 0.0f;
                                float w_re = simd_sum(sr);
                                float w_im = simd_sum(si);
                                if (simd_lane == 0u) {
                                    uint slot = (b * FC_NPOOLS + p) * 4u + simd_id;
                                    tg_re[slot] = w_re;
                                    tg_im[slot] = w_im;
                                }
                            }
                        }
                        threadgroup_barrier(mem_flags::mem_threadgroup);
                        uint n_out = batch * FC_NPOOLS;
                        if (lid < n_out) {
                            uint b = lid / FC_NPOOLS;
                            uint p = lid % FC_NPOOLS;
                            uint slot = lid * 4u;
                            float tr = tg_re[slot + 0u] + tg_re[slot + 1u] + tg_re[slot + 2u] + tg_re[slot + 3u];
                            float ti = tg_im[slot + 0u] + tg_im[slot + 1u] + tg_im[slot + 2u] + tg_im[slot + 3u];
                            uint adc_idx = (uint)actions[intervals[cur_i + b].act_begin].payload;
                            uint out_idx = tg_id * adc_stride_bucket + (p * P.adc_payload_count + adc_idx) * 2u;
                            adc_buckets[out_idx + 0u] += tr;
                            adc_buckets[out_idx + 1u] += ti;
                        }
                        threadgroup_barrier(mem_flags::mem_threadgroup);
                        cur_i += batch;
                        rem -= batch;
                    }
                    i += rlen - 1u;
                    continue;
                }

                if (active) {
                    step_one_interval_gc(
                        P, N, spin, iv0, groups, group_coeffs, fs_all,
                        rf_table, grad_table, source_table, interval_times, washout_table, curves,
                        i, px, py, pz, delivery, tx, delay, spin_w_comp, spin_eq, true,
                        0, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f,
                        true, LG, prev_grad, prev_grad_pd, gc, gs, rate_reg, pol_reg,
                        mx, my, mz, mc
                    );
                }
            }

            /* Boundary actions at state index action_i + 1 (warp-uniform!) */
            MetalInterval aiv = intervals[action_i];
            for (uint a = aiv.act_begin; a < aiv.act_end; a++) {
                MetalAction act = actions[a];
                if (act.kind == 1) {
                    if (P.ideal_crush != 0 && active) {
                        for (uint p = 0; p < FC_NPOOLS; p++) {
                            mx[p] = 0.0f;
                            my[p] = 0.0f;
                        }
                    }
                } else if (act.kind == 2) {
                    uint adc_idx = (uint)act.payload;
                    for (uint p = 0; p < FC_NPOOLS; p++) {
                        float x = active ? mx[p] : 0.0f;
                        float y = active ? my[p] : 0.0f;
                        for (uint coil = 0; coil < P.ncoils; coil++) {
                            float2 rw = (P.ncoils == 1u) ? rw0 : (active ? rw_buf[coil * N + spin] : float2(0.0f, 0.0f));
                            float sr = x * rw.x - y * rw.y;
                            float si = x * rw.y + y * rw.x;
                            float w_re = simd_sum(sr);
                            float w_im = simd_sum(si);
                            if (simd_lane == 0u) {
                                tg_re[simd_id] = w_re;
                                tg_im[simd_id] = w_im;
                            }
                            threadgroup_barrier(mem_flags::mem_threadgroup);
                            if (lid == 0u) {
                                float tr = tg_re[0] + tg_re[1] + tg_re[2] + tg_re[3];
                                float ti = tg_im[0] + tg_im[1] + tg_im[2] + tg_im[3];
                                uint out_idx = tg_id * adc_stride_bucket
                                             + ((p * P.ncoils + coil) * P.adc_payload_count + adc_idx) * 2u;
                                adc_buckets[out_idx + 0u] += tr;
                                adc_buckets[out_idx + 1u] += ti;
                            }
                            threadgroup_barrier(mem_flags::mem_threadgroup);
                        }
                    }
                } else if (act.kind == 3) {
                    if (active && P.has_checkpoints != 0) {
                        uint cidx = (uint)act.payload;
                        for (uint p = 0; p < FC_NPOOLS; p++) {
                            float2 z_tot = coupled_run ? ds_add_fast(mz[p], ds_mul_f(mc[p], spin_eq)) : mz[p];
                            uint base = ((cidx * FC_NPOOLS + p) * N + spin) * 3u;
                            ckpt_out[base + 0u] = mx[p];
                            ckpt_out[base + 1u] = my[p];
                            ckpt_out[base + 2u] = z_tot.x;
                        }
                    }
                }
            }
        }

        if (active) {
            if (local_stepwise > 0u) {
                atomic_fetch_add_explicit(stepwise_counter, local_stepwise, memory_order_relaxed);
            }
            for (uint p = 0; p < FC_NPOOLS; p++) {
                float2 z_tot = coupled_run ? ds_add_fast(mz[p], ds_mul_f(mc[p], spin_eq)) : mz[p];
                mx_state[p * N + spin] = mx[p];
                my_state[p * N + spin] = my[p];
                mz_state[p * N + spin] = z_tot;
                if (FC_TRACK_CONC) mc_state[p * N + spin] = mc[p];
            }
        }
    }
}
)MSL";

/* =========================================================================
 * Cached process-wide Metal device, queue, and specialized pipelines
 * ========================================================================= */
static id<MTLDevice> g_dyn_device = nil;
static id<MTLCommandQueue> g_dyn_queue = nil;
static id<MTLComputePipelineState> g_fill_pso[DYN_MAX_POOLS][2];
static id<MTLComputePipelineState> g_run_pso[DYN_MAX_POOLS][2];
static id<MTLComputePipelineState> g_build_pso[DYN_MAX_POOLS][2];
static int g_dyn_init_done = 0;
static char g_dyn_init_err[256] = {0};

static double mach_seconds(uint64_t ticks) {
    static mach_timebase_info_data_t tb = {0, 0};
    if (tb.denom == 0) {
        mach_timebase_info(&tb);
    }
    return (double)ticks * (double)tb.numer / (double)tb.denom * 1e-9;
}

static void set_err(char *buf, size_t size, const char *msg) {
    if (buf != NULL && size > 0) {
        snprintf(buf, size, "%s", msg ? msg : "unknown error");
    }
}

static int ensure_dyn_metal_device(char *err_buf, size_t err_buf_size) {
    if (g_dyn_init_done) {
        if (g_dyn_device == nil || g_dyn_queue == nil) {
            set_err(err_buf, err_buf_size, g_dyn_init_err[0] ? g_dyn_init_err : "Metal unavailable");
            return -1;
        }
        return 0;
    }
    g_dyn_init_done = 1;
    @autoreleasepool {
        g_dyn_device = MTLCreateSystemDefaultDevice();
        if (g_dyn_device == nil) {
            snprintf(g_dyn_init_err, sizeof(g_dyn_init_err), "no Apple Metal GPU device found");
            set_err(err_buf, err_buf_size, g_dyn_init_err);
            return -1;
        }
        g_dyn_queue = [g_dyn_device newCommandQueue];
        if (g_dyn_queue == nil) {
            snprintf(g_dyn_init_err, sizeof(g_dyn_init_err), "failed to create Metal command queue");
            set_err(err_buf, err_buf_size, g_dyn_init_err);
            return -1;
        }
    }
    return 0;
}

static int get_dyn_pipelines(
    int npools, int track_conc,
    id<MTLComputePipelineState> __strong *out_fill,
    id<MTLComputePipelineState> __strong *out_run,
    id<MTLComputePipelineState> __strong *out_build,
    char *err_buf, size_t err_buf_size
) {
    if (ensure_dyn_metal_device(err_buf, err_buf_size) != 0) {
        return -1;
    }
    int pi = npools - 1;
    int ci = track_conc ? 1 : 0;
    if (g_fill_pso[pi][ci] == nil || g_run_pso[pi][ci] == nil || g_build_pso[pi][ci] == nil) {
        @autoreleasepool {
            MTLCompileOptions *opts = [[MTLCompileOptions alloc] init];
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
            id<MTLLibrary> lib = [g_dyn_device newLibraryWithSource:kDynamicMetalSource
                                                            options:opts
                                                              error:&err];
            if (lib == nil) {
                const char *desc = err ? [[err localizedDescription] UTF8String] : "MSL compile failed";
                char msg[300];
                snprintf(msg, sizeof(msg), "Dynamic Metal MSL compile error: %.240s", desc);
                set_err(err_buf, err_buf_size, msg);
                return -1;
            }

            id<MTLFunction> fn_fill = [lib newFunctionWithName:@"dynamic_fill_groups"];
            id<MTLFunction> fn_run = [lib newFunctionWithName:@"dynamic_run_slice"];
            id<MTLFunction> fn_build = [lib newFunctionWithName:@"dynamic_build_propagator"];
            if (!fn_fill || !fn_run || !fn_build) {
                set_err(err_buf, err_buf_size, "missing kernel function in dynamic Metal library");
                return -1;
            }
            id<MTLComputePipelineState> pso_fill =
                [g_dyn_device newComputePipelineStateWithFunction:fn_fill error:&err];
            if (!pso_fill) {
                set_err(err_buf, err_buf_size, err ? [[err localizedDescription] UTF8String] : "pso_fill error");
                return -1;
            }
            id<MTLComputePipelineState> pso_run =
                [g_dyn_device newComputePipelineStateWithFunction:fn_run error:&err];
            if (!pso_run) {
                set_err(err_buf, err_buf_size, err ? [[err localizedDescription] UTF8String] : "pso_run error");
                return -1;
            }
            id<MTLComputePipelineState> pso_build =
                [g_dyn_device newComputePipelineStateWithFunction:fn_build error:&err];
            if (!pso_build) {
                set_err(err_buf, err_buf_size, err ? [[err localizedDescription] UTF8String] : "pso_build error");
                return -1;
            }

            g_fill_pso[pi][ci] = pso_fill;
            g_run_pso[pi][ci] = pso_run;
            g_build_pso[pi][ci] = pso_build;
        }
    }
    *out_fill = g_fill_pso[pi][ci];
    *out_run = g_run_pso[pi][ci];
    *out_build = g_build_pso[pi][ci];
    return 0;
}

int dsm_metal_query_device(dsm_metal_device_info_t *info) {
    if (info == NULL) return -1;
    memset(info, 0, sizeof(*info));
    @autoreleasepool {
        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        if (dev == nil) {
            return 0;
        }
        info->available = 1;
        const char *name = [[dev name] UTF8String];
        if (name) {
            snprintf(info->device_name, sizeof(info->device_name), "%s", name);
        }
        info->recommended_max_working_set_bytes = [dev recommendedMaxWorkingSetSize];
        info->has_unified_memory = [dev hasUnifiedMemory] ? 1 : 0;
        info->max_threads_per_threadgroup = (int)[dev maxThreadsPerThreadgroup].width;
    }
    return 0;
}

/* =========================================================================
 * Host helpers matching dynamic_spin_major.c FP64 formulas
 * ========================================================================= */
static void host_decay_conv(double rate, double h, double *f0, double *f1) {
    double x = rate * h;
    if (fabs(x) < 1e-5) {
        double x2 = x * x;
        double x3 = x2 * x;
        *f0 = h * (1.0 - x / 2.0 + x2 / 6.0 - x3 / 24.0);
        *f1 = (h * h) * (0.5 - x / 6.0 + x2 / 24.0 - x3 / 120.0);
    } else {
        double em = expm1(-x);
        *f0 = h * (-em) / x;
        *f1 = (h * h) * (x + em) / (x * x);
    }
}

static void host_fill_relax_row(int np, double h, const double *r1, const double *t2,
                                int stride, MetalRelaxRow *out) {
    memset(out, 0, sizeof(*out));
    for (int p = 0; p < np; p++) {
        out->r1[p] = (float)r1[stride * p];
        out->e2[p] = (float)exp(-h / t2[stride * p]);
    }
    for (int j = 0; j < np - 1; j++) {
        double r1b = r1[stride * (j + 1)];
        double eb = exp(-r1b * h);
        double om_eb = -expm1(-r1b * h);
        double f0b, f1b;
        host_decay_conv(r1b, h, &f0b, &f1b);
        out->eb[j] = (float)eb;
        out->om_eb[j] = (float)om_eb;
        out->f0b[j] = (float)f0b;
        out->f1b[j] = (float)f1b;
    }
}

static int host_build_curve_regions(const dsm_curve *curve, MetalCurveRegion **out_regs,
                                    uint32_t *out_n, int *out_nonzero,
                                    double *out_sup_lo, double *out_sup_hi) {
    int32_t n = curve->n;
    if (n < 1 || curve->times_s == NULL || curve->values == NULL) return -1;
    const double *t = curve->times_s;
    const double *v = curve->values;
    for (int32_t k = 0; k < n; k++) {
        if (!isfinite(t[k]) || !isfinite(v[k]) || (k > 0 && !(t[k] > t[k - 1]))) {
            return -1;
        }
    }
    int32_t n_reg = n + 2;
    double *bound = (double *)malloc(sizeof(double) * (size_t)(n + 3));
    double *slope = (double *)malloc(sizeof(double) * (size_t)n_reg);
    double *x0 = (double *)malloc(sizeof(double) * (size_t)n_reg);
    double *y0 = (double *)malloc(sizeof(double) * (size_t)n_reg);
    MetalCurveRegion *regs = (MetalCurveRegion *)malloc(sizeof(MetalCurveRegion) * (size_t)n_reg);
    if (!bound || !slope || !x0 || !y0 || !regs) {
        free(bound); free(slope); free(x0); free(y0); free(regs);
        return -2;
    }
    bound[0] = -INFINITY;
    for (int32_t k = 0; k < n; k++) bound[k + 1] = t[k];
    bound[n + 1] = nextafter(t[n - 1], INFINITY);
    bound[n + 2] = INFINITY;

    slope[0] = 0.0; x0[0] = 0.0; y0[0] = curve->hold ? v[0] : 0.0;
    for (int32_t j = 0; j + 1 < n; j++) {
        slope[j + 1] = curve->step ? 0.0 : (v[j + 1] - v[j]) / (t[j + 1] - t[j]);
        x0[j + 1] = t[j];
        y0[j + 1] = v[j];
    }
    slope[n] = 0.0; x0[n] = t[n - 1]; y0[n] = v[n - 1];
    slope[n + 1] = 0.0; x0[n + 1] = 0.0; y0[n + 1] = curve->hold ? v[n - 1] : 0.0;

    int32_t first_nz = -1, last_nz = -1;
    for (int32_t r = 0; r < n_reg; r++) {
        regs[r].bound_lo = split_ds(bound[r]);
        regs[r].bound_hi = split_ds(bound[r + 1]);
        regs[r].slope = split_ds(slope[r]);
        regs[r].x0 = split_ds(x0[r]);
        regs[r].y0 = split_ds(y0[r]);
        if (slope[r] != 0.0 || y0[r] != 0.0) {
            if (first_nz < 0) first_nz = r;
            last_nz = r;
        }
    }
    if (out_nonzero) *out_nonzero = (first_nz >= 0) ? 1 : 0;
    if (out_sup_lo) *out_sup_lo = (first_nz >= 0) ? bound[first_nz] : 0.0;
    if (out_sup_hi) *out_sup_hi = (first_nz >= 0) ? bound[last_nz + 1] : 0.0;

    free(bound); free(slope); free(x0); free(y0);
    *out_regs = regs;
    *out_n = (uint32_t)n_reg;
    return 0;
}

static int32_t metal_propagator_values(int32_t npools, int32_t track_conc,
                                       int32_t has_sources, int32_t conc_sources) {
    if (npools < 1 || npools > DYN_MAX_POOLS) return 0;
    int32_t block = track_conc ? 4 : 3;
    int32_t excess = has_sources ? 3 : 0;
    int32_t n_cols = 2 * block + excess + ((has_sources && track_conc && conc_sources) ? 3 : 0);
    int32_t v0 = 0;
    for (int32_t c = 0; c < block; c++) {
        v0 += (track_conc && c == 3) ? 4 : 3;
    }
    for (int32_t c = 2 * block; c < n_cols; c++) {
        v0 += (track_conc && c >= 2 * block + excess) ? 4 : 3;
    }
    int32_t vp = 0;
    for (int32_t c = block; c < 2 * block; c++) {
        vp += (track_conc && c == 7) ? 4 : 3;
    }
    vp += v0;
    return v0 + (npools - 1) * vp;
}

static void fill_build_prop_layout(
    int npools, int track_conc, int has_sources, int conc_sources,
    BuildPropParams *bp, uint32_t *out_prod_base
) {
    uint32_t block = track_conc ? 4u : 3u;
    uint32_t excess = has_sources ? 3u : 0u;
    uint32_t n_cols = 2u * block + excess + ((has_sources && track_conc && conc_sources) ? 3u : 0u);
    bp->block = block;
    bp->excess = excess;
    bp->n_cols = n_cols;
    bp->prop_values = (uint32_t)metal_propagator_values(npools, track_conc, has_sources, conc_sources);

    for (int col = 0; col < DYN_MAX_COLUMNS; col++) {
        bp->pool0_col_off[col] = -1;
        bp->prod_col_off[col] = -1;
        int rows = 3;
        if (track_conc) {
            if (col == 3 || col == 7 || (uint32_t)col >= 2u * block + excess) rows = 4;
        }
        bp->col_rows[col] = rows;
    }

    int off = 0;
    for (uint32_t c = 0; c < block; c++) {
        bp->pool0_col_off[c] = off;
        off += bp->col_rows[c];
    }
    for (uint32_t c = 2u * block; c < n_cols; c++) {
        bp->pool0_col_off[c] = off;
        off += bp->col_rows[c];
    }
    int prod_base = off;
    if (out_prod_base) *out_prod_base = (uint32_t)prod_base;

    int poff = 0;
    for (uint32_t c = block; c < 2u * block; c++) {
        bp->prod_col_off[c] = prod_base + poff;
        poff += bp->col_rows[c];
    }
    for (uint32_t c = 0; c < block; c++) {
        bp->prod_col_off[c] = prod_base + poff;
        poff += bp->col_rows[c];
    }
    for (uint32_t c = 2u * block; c < n_cols; c++) {
        bp->prod_col_off[c] = prod_base + poff;
        poff += bp->col_rows[c];
    }
    bp->prod_block_stride = (uint32_t)poff;
}

/* =========================================================================
 * Persistent GPU Session struct
 * ========================================================================= */
struct dsm_metal_session {
    int64_t nspins;
    int32_t ncoils;
    int32_t npools;
    int32_t track_conc;
    int32_t has_sources;
    int32_t conc_sources;
    int32_t ideal_crush;
    int32_t spatial_sources;
    int32_t spatial_mode;
    int32_t has_spatial_tx;
    int32_t has_washout_loss;
    int32_t has_washout_gains;
    int32_t washout_compartments;
    int32_t has_contrast;
    int32_t relax_compartments;
    int32_t has_relax_groups;
    int32_t n_relax_groups;
    int32_t has_spin_eq;
    int32_t n_propagators;
    int32_t prop_values;
    uint32_t group_coeff_stride;

    double r1[DYN_MAX_POOLS];
    double t2_s[DYN_MAX_POOLS];
    double equilibrium;
    double *relaxation_groups_host;

    DynMetalParams base_params;

    void *buf_pos_xyz;
    void *buf_fs_all;
    void *buf_conversion;
    void *buf_spin_scalars;
    void *buf_spin_ints;
    void *buf_rw;
    void *buf_tx;
    void *buf_delay;
    void *buf_curves;
    void *buf_mx;
    void *buf_my;
    void *buf_mz;
    void *buf_mc;
    void *buf_propagators;
    void *buf_dummy;
    void *buf_stepwise;

    /* Reusable scratch buffers grown on demand across slices */
    void *buf_group_coeffs;
    size_t cap_group_coeffs;
    void *buf_adc_buckets;
    size_t cap_adc_buckets;
    void *buf_ckpt;
    size_t cap_ckpt;
};

static void *retain_buf(id<MTLBuffer> b) {
    return b ? (void *)CFBridgingRetain(b) : NULL;
}

static void release_buf(void **ptr) {
    if (ptr && *ptr) {
        CFRelease(*ptr);
        *ptr = NULL;
    }
}

static id<MTLBuffer> borrow_buf(void *ptr) {
    return (__bridge id<MTLBuffer>)ptr;
}

static id<MTLBuffer> make_shared_buf(size_t bytes) {
    if (bytes < 16) bytes = 16;
    return [g_dyn_device newBufferWithLength:bytes options:MTLResourceStorageModeShared];
}

static id<MTLBuffer> make_private_buf(size_t bytes) {
    if (bytes < 16) bytes = 16;
    return [g_dyn_device newBufferWithLength:bytes options:MTLResourceStorageModePrivate];
}

dsm_metal_session *dsm_metal_session_create(
    const dsm_chunk *c,
    int32_t n_propagators,
    char *err_buf,
    size_t err_buf_size
) {
    if (c == NULL || c->nspins < 0 || c->ncoils < 1 ||
        c->npools < 1 || c->npools > DYN_MAX_POOLS) {
        set_err(err_buf, err_buf_size, "invalid chunk parameters for dynamic Metal session");
        return NULL;
    }
    if (c->nspins > (int64_t)UINT32_MAX) {
        set_err(err_buf, err_buf_size, "spin count exceeds 32-bit GPU index limit");
        return NULL;
    }
    id<MTLComputePipelineState> pso_fill = nil;
    id<MTLComputePipelineState> pso_run = nil;
    id<MTLComputePipelineState> pso_build = nil;
    if (get_dyn_pipelines(c->npools, c->track_concentration,
                          &pso_fill, &pso_run, &pso_build,
                          err_buf, err_buf_size) != 0) {
        return NULL;
    }

    dsm_metal_session *s = (dsm_metal_session *)calloc(1, sizeof(dsm_metal_session));
    if (!s) {
        set_err(err_buf, err_buf_size, "failed to allocate dynamic Metal session");
        return NULL;
    }

    int64_t N = c->nspins;
    int np = c->npools;
    int ncoils = c->ncoils;
    s->nspins = N;
    s->ncoils = ncoils;
    s->npools = np;
    s->track_conc = c->track_concentration ? 1 : 0;
    s->has_sources = c->has_sources ? 1 : 0;
    s->conc_sources = c->concentration_sources ? 1 : 0;
    s->ideal_crush = c->ideal_crush ? 1 : 0;
    s->spatial_sources = c->spatial_sources ? 1 : 0;
    s->spatial_mode = c->spatial_mode;
    s->has_spatial_tx = (c->tx != NULL) ? 1 : 0;
    s->has_washout_loss = (c->washout_loss != NULL) ? 1 : 0;
    s->has_washout_gains = (c->washout_compartment != NULL) ? 1 : 0;
    s->washout_compartments = c->washout_compartments;
    s->has_contrast = (c->relaxation_compartment != NULL) ? 1 : 0;
    s->relax_compartments = c->relaxation_compartments;
    s->has_relax_groups = (c->relaxation_group != NULL) ? 1 : 0;
    s->n_relax_groups = c->n_relaxation_groups;
    s->has_spin_eq = (c->spin_equilibrium != NULL) ? 1 : 0;
    s->equilibrium = c->equilibrium;
    for (int p = 0; p < DYN_MAX_POOLS; p++) {
        s->r1[p] = c->r1[p];
        s->t2_s[p] = c->t2_s[p];
    }

    if (s->has_relax_groups && c->n_relaxation_groups > 0 && c->relaxation_groups != NULL) {
        size_t cnt = (size_t)c->n_relaxation_groups * (size_t)np * 2;
        s->relaxation_groups_host = (double *)malloc(sizeof(double) * cnt);
        if (!s->relaxation_groups_host) {
            dsm_metal_session_destroy(s);
            set_err(err_buf, err_buf_size, "OOM copying relaxation groups");
            return NULL;
        }
        memcpy(s->relaxation_groups_host, c->relaxation_groups, sizeof(double) * cnt);
    }

    s->n_propagators = n_propagators > 0 ? n_propagators : 0;
    s->prop_values = metal_propagator_values(np, s->track_conc, s->has_sources, s->conc_sources);
    s->group_coeff_stride = host_group_coeff_stride(np, s->has_sources, s->track_conc, s->conc_sources);

    BuildPropParams bp_tmp;
    uint32_t prod_base = 0;
    memset(&bp_tmp, 0, sizeof(bp_tmp));
    fill_build_prop_layout(np, s->track_conc, s->has_sources, s->conc_sources, &bp_tmp, &prod_base);

    @autoreleasepool {
        id<MTLBuffer> dummy = make_shared_buf(64);
        if (!dummy) {
            dsm_metal_session_destroy(s);
            set_err(err_buf, err_buf_size, "failed to allocate dummy Metal buffer");
            return NULL;
        }
        memset([dummy contents], 0, 64);
        s->buf_dummy = retain_buf(dummy);

        id<MTLBuffer> b_step = make_shared_buf(16);
        s->buf_stepwise = retain_buf(b_step);

        size_t N_u = (size_t)(N > 0 ? N : 1);

        id<MTLBuffer> b_pos = make_shared_buf(sizeof(f2_t) * 3 * N_u);
        f2_t *pos_ptr = (f2_t *)[b_pos contents];
        for (int64_t i = 0; i < N; i++) {
            pos_ptr[i] = split_ds(c->positions_m[3 * i + 0]);
            pos_ptr[N + i] = split_ds(c->positions_m[3 * i + 1]);
            pos_ptr[2 * N + i] = split_ds(c->positions_m[3 * i + 2]);
        }
        s->buf_pos_xyz = retain_buf(b_pos);

        id<MTLBuffer> b_fs = make_shared_buf(sizeof(f2_t) * (size_t)np * N_u);
        f2_t *fs_ptr = (f2_t *)[b_fs contents];
        for (int p = 0; p < np; p++) {
            double off = c->pool_offset_hz[p];
            const double *pb0 = c->pool_b0_hz ? (c->pool_b0_hz + (int64_t)p * N) : NULL;
            for (int64_t i = 0; i < N; i++) {
                double f = c->b0_hz[i] + off + (pb0 ? pb0[i] : 0.0);
                fs_ptr[(size_t)p * (size_t)N + (size_t)i] = split_ds(f);
            }
        }
        s->buf_fs_all = retain_buf(b_fs);

        if (np > 1 && N > 0) {
            id<MTLBuffer> b_conv = make_shared_buf(sizeof(float) * (size_t)(np - 1) * N_u);
            float *cp = (float *)[b_conv contents];
            for (int64_t k = 0; k < (int64_t)(np - 1) * N; k++) {
                cp[k] = (float)c->conversion[k];
            }
            s->buf_conversion = retain_buf(b_conv);
        }

        uint32_t off_del = 0, off_wl = 0, off_seq = 0;
        size_t total_sc = 0;
        if (s->has_sources) { off_del = (uint32_t)total_sc; total_sc += N_u; }
        if (s->has_washout_loss) { off_wl = (uint32_t)total_sc; total_sc += N_u; }
        if (s->has_spin_eq) { off_seq = (uint32_t)total_sc; total_sc += N_u; }
        if (total_sc > 0) {
            id<MTLBuffer> b_sc = make_shared_buf(sizeof(float) * total_sc);
            float *sp = (float *)[b_sc contents];
            if (s->has_sources && c->delivery != NULL) {
                for (int64_t i = 0; i < N; i++) sp[off_del + i] = (float)c->delivery[i];
            }
            if (s->has_washout_loss) {
                for (int64_t i = 0; i < N; i++) sp[off_wl + i] = (float)c->washout_loss[i];
            }
            if (s->has_spin_eq) {
                for (int64_t i = 0; i < N; i++) sp[off_seq + i] = (float)c->spin_equilibrium[i];
            }
            s->buf_spin_scalars = retain_buf(b_sc);
        }

        uint32_t off_wc = 0, off_rc = 0, off_rg = 0;
        size_t total_si = 0;
        if (s->has_washout_gains) { off_wc = (uint32_t)total_si; total_si += N_u; }
        if (s->has_contrast) { off_rc = (uint32_t)total_si; total_si += N_u; }
        if (s->has_relax_groups) { off_rg = (uint32_t)total_si; total_si += N_u; }
        if (total_si > 0) {
            id<MTLBuffer> b_si = make_shared_buf(sizeof(int32_t) * total_si);
            int32_t *ip = (int32_t *)[b_si contents];
            if (s->has_washout_gains) {
                memcpy(ip + off_wc, c->washout_compartment, sizeof(int32_t) * (size_t)N);
            }
            if (s->has_contrast) {
                memcpy(ip + off_rc, c->relaxation_compartment, sizeof(int32_t) * (size_t)N);
            }
            if (s->has_relax_groups) {
                memcpy(ip + off_rg, c->relaxation_group, sizeof(int32_t) * (size_t)N);
            }
            s->buf_spin_ints = retain_buf(b_si);
        }

        id<MTLBuffer> b_rw = make_shared_buf(sizeof(f2_t) * (size_t)ncoils * N_u);
        f2_t *rwp = (f2_t *)[b_rw contents];
        for (int coil = 0; coil < ncoils; coil++) {
            for (int64_t i = 0; i < N; i++) {
                const double *rx = c->rx + 2 * ((int64_t)coil * N + i);
                double w = c->weights[i];
                rwp[(size_t)coil * (size_t)N + (size_t)i].x = (float)(rx[0] * w);
                rwp[(size_t)coil * (size_t)N + (size_t)i].y = (float)(rx[1] * w);
            }
        }
        s->buf_rw = retain_buf(b_rw);

        if (s->has_spatial_tx) {
            id<MTLBuffer> b_tx = make_shared_buf(sizeof(f2_t) * N_u);
            f2_t *tp = (f2_t *)[b_tx contents];
            for (int64_t i = 0; i < N; i++) {
                tp[i].x = (float)c->tx[2 * i];
                tp[i].y = (float)c->tx[2 * i + 1];
            }
            s->buf_tx = retain_buf(b_tx);
        }

        uint32_t rate_n_reg = 0, pol_n_reg = 0;
        int rate_nz = 0;
        double sup_lo = 0.0, sup_hi = 0.0;
        int polarized = 0;
        if (s->spatial_sources) {
            id<MTLBuffer> b_del = make_shared_buf(sizeof(f2_t) * N_u);
            f2_t *dp = (f2_t *)[b_del contents];
            for (int64_t i = 0; i < N; i++) {
                dp[i] = split_ds(c->arrival_delay_s[i]);
            }
            s->buf_delay = retain_buf(b_del);

            MetalCurveRegion *r_regs = NULL, *p_regs = NULL;
            if (host_build_curve_regions(&c->rate_curve, &r_regs, &rate_n_reg,
                                         &rate_nz, &sup_lo, &sup_hi) != 0) {
                dsm_metal_session_destroy(s);
                set_err(err_buf, err_buf_size, "invalid rate curve for spatial inflow");
                return NULL;
            }
            polarized = (c->spatial_mode != DSM_SOURCE_DIRECT && c->polarization_curve.n > 0) ? 1 : 0;
            if (polarized) {
                if (host_build_curve_regions(&c->polarization_curve, &p_regs, &pol_n_reg,
                                             NULL, NULL, NULL) != 0) {
                    free(r_regs);
                    dsm_metal_session_destroy(s);
                    set_err(err_buf, err_buf_size, "invalid polarization curve for spatial inflow");
                    return NULL;
                }
            }
            size_t total_regs = (size_t)rate_n_reg + (size_t)pol_n_reg;
            id<MTLBuffer> b_curv = make_shared_buf(sizeof(MetalCurveRegion) * total_regs);
            MetalCurveRegion *cp = (MetalCurveRegion *)[b_curv contents];
            memcpy(cp, r_regs, sizeof(MetalCurveRegion) * rate_n_reg);
            if (polarized) {
                memcpy(cp + rate_n_reg, p_regs, sizeof(MetalCurveRegion) * pol_n_reg);
            }
            free(r_regs);
            free(p_regs);
            s->buf_curves = retain_buf(b_curv);
        }

        size_t state_cnt = (size_t)np * N_u;
        id<MTLBuffer> b_mx = make_shared_buf(sizeof(float) * state_cnt);
        id<MTLBuffer> b_my = make_shared_buf(sizeof(float) * state_cnt);
        id<MTLBuffer> b_mz = make_shared_buf(sizeof(f2_t) * state_cnt);
        float *mxp = (float *)[b_mx contents];
        float *myp = (float *)[b_my contents];
        f2_t *mzp = (f2_t *)[b_mz contents];
        for (int p = 0; p < np; p++) {
            for (int64_t i = 0; i < N; i++) {
                size_t idx = (size_t)p * (size_t)N + (size_t)i;
                mxp[idx] = (float)c->transverse[2 * idx];
                myp[idx] = (float)c->transverse[2 * idx + 1];
                mzp[idx] = split_ds(c->state[3 * idx + 2]);
            }
        }
        s->buf_mx = retain_buf(b_mx);
        s->buf_my = retain_buf(b_my);
        s->buf_mz = retain_buf(b_mz);

        if (s->track_conc) {
            id<MTLBuffer> b_mc = make_shared_buf(sizeof(f2_t) * state_cnt);
            f2_t *mcp = (f2_t *)[b_mc contents];
            for (int p = 0; p < np; p++) {
                for (int64_t i = 0; i < N; i++) {
                    size_t idx = (size_t)p * (size_t)N + (size_t)i;
                    mcp[idx] = split_ds(c->concentration[3 * idx + 2]);
                }
            }
            s->buf_mc = retain_buf(b_mc);
        }

        if (s->n_propagators > 0 && s->prop_values > 0 && N > 0) {
            size_t prop_bytes = (size_t)s->n_propagators * (size_t)s->prop_values * (size_t)N * sizeof(float);
            id<MTLBuffer> b_prop = make_private_buf(prop_bytes);
            if (!b_prop) {
                dsm_metal_session_destroy(s);
                set_err(err_buf, err_buf_size, "failed to allocate GPU propagator buffer");
                return NULL;
            }
            s->buf_propagators = retain_buf(b_prop);
        }

        memset(&s->base_params, 0, sizeof(s->base_params));
        s->base_params.nspins = (uint32_t)N;
        s->base_params.ncoils = (uint32_t)ncoils;
        s->base_params.npools = (uint32_t)np;
        s->base_params.track_conc = (uint32_t)s->track_conc;
        s->base_params.has_sources = (uint32_t)s->has_sources;
        s->base_params.conc_sources = (uint32_t)s->conc_sources;
        s->base_params.ideal_crush = (uint32_t)s->ideal_crush;
        s->base_params.spatial_sources = (uint32_t)s->spatial_sources;
        s->base_params.spatial_mode = (uint32_t)s->spatial_mode;
        s->base_params.has_spatial_tx = (uint32_t)s->has_spatial_tx;
        s->base_params.has_washout_loss = (uint32_t)s->has_washout_loss;
        s->base_params.has_washout_gains = (uint32_t)s->has_washout_gains;
        s->base_params.washout_compartments = (uint32_t)s->washout_compartments;
        s->base_params.has_contrast = (uint32_t)s->has_contrast;
        s->base_params.relax_compartments = (uint32_t)s->relax_compartments;
        s->base_params.has_relax_groups = (uint32_t)s->has_relax_groups;
        s->base_params.n_relax_groups = (uint32_t)s->n_relax_groups;
        s->base_params.has_spin_eq = (uint32_t)s->has_spin_eq;
        s->base_params.rate_n_regions = rate_n_reg;
        s->base_params.rate_step = (uint32_t)(s->spatial_sources ? (c->rate_curve.step != 0) : 0);
        s->base_params.rate_nonzero = (uint32_t)rate_nz;
        s->base_params.pol_n_regions = pol_n_reg;
        s->base_params.pol_step = (uint32_t)(polarized ? (c->polarization_curve.step != 0) : 0);
        s->base_params.polarized = (uint32_t)polarized;
        s->base_params.equilibrium = (float)c->equilibrium;
        s->base_params.support_lo = split_ds(sup_lo);
        s->base_params.support_hi = split_ds(sup_hi);
        s->base_params.off_delivery = off_del;
        s->base_params.off_washout_loss = off_wl;
        s->base_params.off_spin_eq = off_seq;
        s->base_params.off_washout_comp = off_wc;
        s->base_params.off_relax_comp = off_rc;
        s->base_params.off_relax_group = off_rg;
        s->base_params.prop_values = (uint32_t)s->prop_values;
        s->base_params.prop_prod_base = prod_base;
        s->base_params.prop_prod_stride = bp_tmp.prod_block_stride;
        s->base_params.group_coeff_stride = s->group_coeff_stride;
    }

    return s;
}

int dsm_metal_session_run_chunk(
    dsm_metal_session *s,
    const dsm_chunk *c,
    double *gpu_seconds,
    double *build_seconds,
    int64_t *stepwise_spins,
    char *err_buf,
    size_t err_buf_size
) {
    if (!s || !c) {
        set_err(err_buf, err_buf_size, "null session or chunk");
        return -1;
    }
    if (c->nspins != s->nspins || c->npools != s->npools || c->ncoils != s->ncoils) {
        set_err(err_buf, err_buf_size, "chunk shape mismatch with dynamic Metal session");
        return -1;
    }
    if (c->nspins == 0 || c->n_intervals == 0) {
        return 0;
    }

    id<MTLComputePipelineState> pso_fill = nil;
    id<MTLComputePipelineState> pso_run = nil;
    id<MTLComputePipelineState> pso_build = nil;
    if (get_dyn_pipelines(s->npools, s->track_conc, &pso_fill, &pso_run, &pso_build,
                          err_buf, err_buf_size) != 0) {
        return -1;
    }

    @autoreleasepool {
        int32_t n_groups = c->n_groups;
        int32_t n_intervals = c->n_intervals;
        int32_t n_rf = c->n_rf;
        int32_t n_grad = c->n_gradient;
        int32_t n_src = c->n_source;
        int32_t n_seg = c->n_segments;
        int64_t N = s->nspins;
        int np = s->npools;
        int ncoils = s->ncoils;

        /* 1. Prepare host group tables (FP64) */
        size_t stride_r = 1u + (size_t)s->n_relax_groups;
        MetalGroupHeader *all_gh = (MetalGroupHeader *)malloc(sizeof(MetalGroupHeader) * (size_t)n_groups);
        MetalRelaxRow *all_gr = (MetalRelaxRow *)malloc(sizeof(MetalRelaxRow) * (size_t)n_groups * stride_r);
        if (!all_gh || !all_gr) {
            free(all_gh); free(all_gr);
            set_err(err_buf, err_buf_size, "OOM preparing host group tables");
            return -2;
        }
        for (int32_t g = 0; g < n_groups; g++) {
            double h = c->group_half_s[g];
            all_gh[g].half_dt = split_ds(h);
            all_gh[g].conversion = c->group_conversion[g] ? 1 : 0;
            all_gh[g].relax_row = (s->has_contrast && c->group_relaxation) ? c->group_relaxation[g] : -1;
            double f0bc, f1bc;
            host_decay_conv(0.0, h, &f0bc, &f1bc);
            all_gh[g].f0bc = (float)f0bc;
            all_gh[g].f1bc = (float)f1bc;
            host_fill_relax_row(np, h, s->r1, s->t2_s, 1, &all_gr[(size_t)g * stride_r]);
            if (s->has_relax_groups && s->relaxation_groups_host) {
                for (int32_t r = 0; r < s->n_relax_groups; r++) {
                    const double *row = s->relaxation_groups_host + 2 * (size_t)r * (size_t)np;
                    host_fill_relax_row(np, h, row, row + 1, 2,
                                        &all_gr[(size_t)g * stride_r + 1u + (size_t)r]);
                }
            }
        }

        /* 2. Prepare slice actions & remap checkpoints + ADC indices */
        int64_t off0 = c->action_offsets[0];
        int64_t off1 = c->action_offsets[n_intervals];
        int64_t n_slice_actions = off1 - off0;
        id<MTLBuffer> b_actions = make_shared_buf(sizeof(MetalAction) * (size_t)(n_slice_actions > 0 ? n_slice_actions : 1));
        MetalAction *ap = (MetalAction *)[b_actions contents];

        int64_t *ckpt_payload_map = NULL;
        int32_t n_slice_ckpts = 0;
        if (n_slice_actions > 0) {
            for (int64_t a = 0; a < n_slice_actions; a++) {
                int8_t kind = c->action_kinds[off0 + a];
                int64_t pl = c->action_payloads[off0 + a];
                ap[a].kind = (int32_t)kind;
                if (kind == DSM_ACTION_ADC) {
                    ap[a].payload = (int32_t)(pl - c->adc_first_payload);
                } else if (kind == DSM_ACTION_CHECKPOINT) {
                    int32_t found = -1;
                    for (int32_t k = 0; k < n_slice_ckpts; k++) {
                        if (ckpt_payload_map[k] == pl) { found = k; break; }
                    }
                    if (found < 0) {
                        int64_t *grown = (int64_t *)realloc(ckpt_payload_map, sizeof(int64_t) * (size_t)(n_slice_ckpts + 1));
                        if (!grown) {
                            free(all_gh); free(all_gr); free(ckpt_payload_map);
                            set_err(err_buf, err_buf_size, "OOM mapping slice checkpoints");
                            return -2;
                        }
                        ckpt_payload_map = grown;
                        found = n_slice_ckpts++;
                        ckpt_payload_map[found] = pl;
                    }
                    ap[a].payload = found;
                } else {
                    ap[a].payload = (int32_t)pl;
                }
            }
        }

        /* 3. Intervals (initially original group indices; remapped if group budget splits) */
        id<MTLBuffer> b_ivs = make_shared_buf(sizeof(MetalInterval) * (size_t)n_intervals);
        MetalInterval *ip = (MetalInterval *)[b_ivs contents];
        for (int32_t i = 0; i < n_intervals; i++) {
            ip[i].group = c->interval_group[i];
            ip[i].rf = c->interval_rf[i];
            ip[i].grad = c->interval_gradient[i];
            ip[i].src = c->interval_source[i];
            ip[i].washout = (s->has_washout_gains && c->interval_washout) ? c->interval_washout[i] : -1;
            ip[i].act_begin = (uint32_t)(c->action_offsets[i] - off0);
            ip[i].act_end = (uint32_t)(c->action_offsets[i + 1] - off0);
            ip[i].pad0 = 0;
            ip[i].pd1 = split_ds(c->interval_phase_s[2 * (int64_t)i]);
            ip[i].pd2 = split_ds(c->interval_phase_s[2 * (int64_t)i + 1]);
        }

        /* Tag uniform single-coil ADC readout runs in ip[i].pad0 (4x-batched fast path) */
        if (ncoils == 1) {
            int32_t seg_idx = 0;
            int32_t i = 0;
            while (i < n_intervals) {
                if (seg_idx < n_seg && c->segment_first[seg_idx] == i) {
                    i = c->segment_end[seg_idx];
                    seg_idx++;
                    continue;
                }
                int32_t limit = (seg_idx < n_seg) ? c->segment_first[seg_idx] : n_intervals;
                int32_t g0 = ip[i].group;
                f2_t h0 = all_gh[g0].half_dt;
                if (ip[i].rf < 0 &&
                    ip[i].pd1.x == h0.x && ip[i].pd1.y == h0.y &&
                    ip[i].pd2.x == h0.x && ip[i].pd2.y == h0.y &&
                    ip[i].act_end == ip[i].act_begin + 1u &&
                    ap[ip[i].act_begin].kind == DSM_ACTION_ADC) {
                    int32_t j = i + 1;
                    while (j < limit &&
                           ip[j].group == g0 &&
                           ip[j].grad == ip[i].grad &&
                           ip[j].rf < 0 &&
                           ip[j].pd1.x == h0.x && ip[j].pd1.y == h0.y &&
                           ip[j].pd2.x == h0.x && ip[j].pd2.y == h0.y &&
                           ip[j].act_end == ip[j].act_begin + 1u &&
                           ap[ip[j].act_begin].kind == DSM_ACTION_ADC) {
                        j++;
                    }
                    if (j - i > 1) {
                        ip[i].pad0 = (uint32_t)(j - i);
                    }
                    i = j;
                } else {
                    i++;
                }
            }
        }

        /* 4. RF, Grad, Source, Times, Washout, Contrast, Segments, Basis */
        id<MTLBuffer> b_rf = make_shared_buf(sizeof(MetalRfEntry) * (size_t)(n_rf > 0 ? n_rf : 1));
        MetalRfEntry *rfp = (MetalRfEntry *)[b_rf contents];
        for (int32_t r = 0; r < n_rf; r++) {
            const double *row = c->rf_table + 5 * (int64_t)r;
            rfp[r].ax = (float)row[0];
            rfp[r].ay = (float)row[1];
            rfp[r].c = (float)row[2];
            rfp[r].s = (float)row[3];
            rfp[r].omc = (float)row[4];
            if (s->has_spatial_tx && c->rf_inputs != NULL) {
                const double *in = c->rf_inputs + 3 * (int64_t)r;
                rfp[r].in_re = (float)in[0];
                rfp[r].in_im = (float)in[1];
                rfp[r].in_dt = (float)in[2];
            } else {
                rfp[r].in_re = 0.0f; rfp[r].in_im = 0.0f; rfp[r].in_dt = 0.0f;
            }
        }

        id<MTLBuffer> b_grad = make_shared_buf(sizeof(MetalGradEntry) * (size_t)(n_grad > 0 ? n_grad : 1));
        MetalGradEntry *gradp = (MetalGradEntry *)[b_grad contents];
        for (int32_t g = 0; g < n_grad; g++) {
            const double *row = c->gradient_table + 3 * (int64_t)g;
            gradp[g].gx = split_ds(row[0]);
            gradp[g].gy = split_ds(row[1]);
            gradp[g].gz = split_ds(row[2]);
            gradp[g].pad = (f2_t){0.0f, 0.0f};
        }

        id<MTLBuffer> b_src = borrow_buf(s->buf_dummy);
        if (n_src > 0 && c->source_table != NULL) {
            b_src = make_shared_buf(sizeof(float) * 8 * (size_t)n_src);
            float *srcp = (float *)[b_src contents];
            for (int64_t k = 0; k < 8 * (int64_t)n_src; k++) srcp[k] = (float)c->source_table[k];
        }

        id<MTLBuffer> b_times = borrow_buf(s->buf_dummy);
        if (s->spatial_sources && c->interval_time_s != NULL) {
            b_times = make_shared_buf(sizeof(MetalIntervalTime) * (size_t)n_intervals);
            MetalIntervalTime *tp = (MetalIntervalTime *)[b_times contents];
            for (int32_t i = 0; i < n_intervals; i++) {
                const double *row = c->interval_time_s + 3 * (int64_t)i;
                tp[i].t0 = split_ds(row[0]);
                tp[i].t1 = split_ds(row[1]);
                tp[i].t2 = split_ds(row[2]);
            }
        }

        if (s->has_washout_gains && c->washout_compartments > 0) {
            s->washout_compartments = c->washout_compartments;
            s->base_params.washout_compartments = (uint32_t)c->washout_compartments;
        }
        id<MTLBuffer> b_washout = borrow_buf(s->buf_dummy);
        if (s->has_washout_gains && c->n_washout > 0 && c->washout_table != NULL) {
            size_t wcnt = (size_t)c->n_washout * 2u * (size_t)s->washout_compartments * (size_t)np * 2u;
            b_washout = make_shared_buf(sizeof(float) * wcnt);
            float *wp = (float *)[b_washout contents];
            for (size_t k = 0; k < wcnt; k++) wp[k] = (float)c->washout_table[k];
        }

        if (s->has_contrast && c->relaxation_compartments > 0) {
            s->relax_compartments = c->relaxation_compartments;
            s->base_params.relax_compartments = (uint32_t)c->relaxation_compartments;
        }
        id<MTLBuffer> b_relax_tbl = borrow_buf(s->buf_dummy);
        if (s->has_contrast && c->n_relaxation > 0 && c->relaxation_table != NULL) {
            size_t rcnt = (size_t)c->n_relaxation * (size_t)s->relax_compartments;
            b_relax_tbl = make_shared_buf(sizeof(f2_t) * rcnt);
            f2_t *rp = (f2_t *)[b_relax_tbl contents];
            for (size_t k = 0; k < rcnt; k++) {
                rp[k].x = (float)c->relaxation_table[2 * k];
                rp[k].y = (float)c->relaxation_table[2 * k + 1];
            }
        }

        id<MTLBuffer> b_segs = borrow_buf(s->buf_dummy);
        id<MTLBuffer> b_basis = borrow_buf(s->buf_dummy);
        if (n_seg > 0 && s->n_propagators > 0) {
            b_segs = make_shared_buf(sizeof(MetalSegment) * (size_t)n_seg);
            MetalSegment *sp = (MetalSegment *)[b_segs contents];
            for (int32_t k = 0; k < n_seg; k++) {
                sp[k].first = c->segment_first[k];
                sp[k].end = c->segment_end[k];
                sp[k].entry = c->segment_entry[k];
                sp[k].basis = (int32_t)c->segment_basis[k];
                int has_w = 0;
                if (s->has_washout_gains && c->interval_washout != NULL) {
                    for (int32_t ii = sp[k].first; ii < sp[k].end; ii++) {
                        if (c->interval_washout[ii] >= 0) { has_w = 1; break; }
                    }
                }
                sp[k].has_washout = has_w;
                sp[k].pad0 = 0;
                if (c->segment_phase != NULL) {
                    sp[k].phase_c = (float)c->segment_phase[2 * (int64_t)k];
                    sp[k].phase_s = (float)c->segment_phase[2 * (int64_t)k + 1];
                } else {
                    sp[k].phase_c = 1.0f;
                    sp[k].phase_s = 0.0f;
                }
                const double *ssrc = c->segment_sources + 6 * (int64_t)k;
                for (int m = 0; m < 6; m++) sp[k].src[m] = (float)ssrc[m];
                sp[k].pad1 = 0.0f; sp[k].pad2 = 0.0f;
            }
            if (c->n_basis_rows > 0 && c->basis_rows != NULL) {
                size_t bcnt = (size_t)c->n_basis_rows * 12u;
                b_basis = make_shared_buf(sizeof(float) * bcnt);
                float *bp = (float *)[b_basis contents];
                for (size_t m = 0; m < bcnt; m++) bp[m] = (float)c->basis_rows[m];
            }
        } else {
            n_seg = 0;
        }

        /* 5. Group coefficient table capacity (bounded <= 192 MiB) */
        size_t bytes_per_group = (size_t)s->group_coeff_stride * (size_t)N * sizeof(float);
        int32_t max_groups_pass = (bytes_per_group > 0)
            ? (int32_t)(DYN_GROUP_CACHE_BUDGET_BYTES / bytes_per_group)
            : n_groups;
        if (max_groups_pass < 1) max_groups_pass = 1;
        int32_t alloc_groups = n_groups < max_groups_pass ? n_groups : max_groups_pass;
        size_t gcoeff_bytes = (size_t)alloc_groups * bytes_per_group;
        if (gcoeff_bytes > s->cap_group_coeffs) {
            release_buf(&s->buf_group_coeffs);
            id<MTLBuffer> bgc = make_private_buf(gcoeff_bytes);
            if (!bgc) {
                free(all_gh); free(all_gr); free(ckpt_payload_map);
                set_err(err_buf, err_buf_size, "OOM allocating GPU group coefficient table");
                return -2;
            }
            s->buf_group_coeffs = retain_buf(bgc);
            s->cap_group_coeffs = gcoeff_bytes;
        }
        id<MTLBuffer> b_gcoeffs = borrow_buf(s->buf_group_coeffs);

        /* 6. ADC bucket buffer */
        uint32_t n_tg_needed = (uint32_t)((N + DYN_TG_SIZE - 1) / DYN_TG_SIZE);
        uint32_t n_buckets = n_tg_needed < DYN_MAX_BUCKETS ? n_tg_needed : DYN_MAX_BUCKETS;
        if (n_buckets < 1u) n_buckets = 1u;
        size_t adc_per_bucket = (size_t)np * (size_t)ncoils * (size_t)c->adc_payload_count * 2u;
        if (adc_per_bucket > 0) {
            size_t max_b = (64u * 1024u * 1024u) / (adc_per_bucket * sizeof(float));
            if (max_b < 1u) max_b = 1u;
            if (n_buckets > max_b) n_buckets = (uint32_t)max_b;
        }
        size_t adc_bytes = n_buckets * adc_per_bucket * sizeof(float);
        if (adc_bytes > s->cap_adc_buckets) {
            release_buf(&s->buf_adc_buckets);
            id<MTLBuffer> b_adc = make_shared_buf(adc_bytes);
            if (!b_adc) {
                free(all_gh); free(all_gr); free(ckpt_payload_map);
                set_err(err_buf, err_buf_size, "OOM allocating GPU ADC bucket buffer");
                return -2;
            }
            s->buf_adc_buckets = retain_buf(b_adc);
            s->cap_adc_buckets = adc_bytes;
        }
        id<MTLBuffer> b_adc = (adc_bytes > 0) ? borrow_buf(s->buf_adc_buckets) : borrow_buf(s->buf_dummy);

        /* 7. Checkpoint buffer */
        id<MTLBuffer> b_ckpt = borrow_buf(s->buf_dummy);
        if (n_slice_ckpts > 0) {
            size_t ckpt_bytes = (size_t)n_slice_ckpts * (size_t)np * (size_t)N * 3u * sizeof(float);
            if (ckpt_bytes > s->cap_ckpt) {
                release_buf(&s->buf_ckpt);
                id<MTLBuffer> bc = make_shared_buf(ckpt_bytes);
                if (!bc) {
                    free(all_gh); free(all_gr); free(ckpt_payload_map);
                    set_err(err_buf, err_buf_size, "OOM allocating GPU checkpoint buffer");
                    return -2;
                }
                s->buf_ckpt = retain_buf(bc);
                s->cap_ckpt = ckpt_bytes;
            }
            b_ckpt = borrow_buf(s->buf_ckpt);
        }

        uint32_t *sw_ptr = (uint32_t *)[borrow_buf(s->buf_stepwise) contents];
        *sw_ptr = 0;

        /* 8. Encode & submit bounded command buffers (~50 ms target per CB so
         * macOS WindowServer / IOKitWaitQuiet always preempt cleanly). */
        if (adc_bytes > 0) {
            memset([b_adc contents], 0, adc_bytes);
        }

        BuildPropParams bp_base;
        memset(&bp_base, 0, sizeof(bp_base));
        fill_build_prop_layout(np, s->track_conc, s->has_sources, s->conc_sources, &bp_base, NULL);

        int32_t *group_remap = (int32_t *)malloc(sizeof(int32_t) * (size_t)n_groups);
        if (!group_remap) {
            free(all_gh); free(all_gr); free(ckpt_payload_map);
            set_err(err_buf, err_buf_size, "OOM allocating group remap");
            return -2;
        }

        int full_groups_fit = (n_groups <= max_groups_pass);
        id<MTLBuffer> b_groups_full = nil;
        id<MTLBuffer> b_grelax_full = nil;
        if (full_groups_fit) {
            b_groups_full = make_shared_buf(sizeof(MetalGroupHeader) * (size_t)n_groups);
            memcpy([b_groups_full contents], all_gh, sizeof(MetalGroupHeader) * (size_t)n_groups);
            b_grelax_full = make_shared_buf(sizeof(MetalRelaxRow) * (size_t)n_groups * stride_r);
            memcpy([b_grelax_full contents], all_gr, sizeof(MetalRelaxRow) * (size_t)n_groups * stride_r);
        }

        int64_t spin_pool = (N > 0 ? N : 1) * (int64_t)(np > 0 ? np : 1);
        int32_t max_cb_intervals = (int32_t)(200000000LL / spin_pool);
        if (max_cb_intervals < 64) max_cb_intervals = 64;

        uint8_t used_entry[64];
        int32_t sub_i0 = 0;
        int32_t sub_seg0 = 0;
        int filled_full_groups = 0;
        double dt_s = 0.0;

        while (sub_i0 < n_intervals) {
            memset(used_entry, 0, sizeof(used_entry));
            int32_t sub_seg1 = sub_seg0;
            int32_t sub_i1 = n_intervals;

            /* Split on overwriting LRU propagator builds */
            while (sub_seg1 < n_seg) {
                int32_t ent = c->segment_entry[sub_seg1];
                int64_t bas = c->segment_basis[sub_seg1];
                if (bas >= 0 && ent >= 0 && ent < 64 && used_entry[ent]) {
                    sub_i1 = c->segment_first[sub_seg1];
                    break;
                }
                if (ent >= 0 && ent < 64) used_entry[ent] = 1;
                sub_seg1++;
            }

            /* Bound intervals per MTLCommandBuffer without cutting RF segments
             * or 4x-batched ADC readout runs (ip[i].pad0). */
            {
                int32_t i_walk = sub_i0;
                int32_t seg_walk = sub_seg0;
                int32_t work_ivs = 0;
                while (i_walk < sub_i1) {
                    int32_t next_i = i_walk + 1;
                    int32_t next_seg = seg_walk;
                    int32_t step_cost = 1;
                    if (seg_walk < sub_seg1 && c->segment_first[seg_walk] == i_walk) {
                        next_i = c->segment_end[seg_walk];
                        int32_t seg_len = next_i - i_walk;
                        /* Cached propagator build costs ~6 cols * seg_len; apply costs ~4,
                         * unless spatial sources/washout fall back to stepwise. */
                        if (c->segment_basis[seg_walk] >= 0) {
                            step_cost = seg_len * 4;
                        } else if (s->spatial_sources || s->has_washout_gains) {
                            step_cost = seg_len;
                        } else {
                            step_cost = 8;
                        }
                        next_seg++;
                    } else if (ip[i_walk].pad0 > 1u && i_walk + (int32_t)ip[i_walk].pad0 <= sub_i1) {
                        next_i = i_walk + (int32_t)ip[i_walk].pad0;
                        step_cost = (int32_t)ip[i_walk].pad0;
                    }
                    if (i_walk > sub_i0 && work_ivs + step_cost > max_cb_intervals) {
                        break;
                    }
                    work_ivs += step_cost;
                    i_walk = next_i;
                    seg_walk = next_seg;
                }
                sub_i1 = i_walk;
                sub_seg1 = seg_walk;
            }

            uint64_t t_cb0 = mach_absolute_time();
            id<MTLCommandBuffer> cmd = [g_dyn_queue commandBuffer];

            if (full_groups_fit && !filled_full_groups) {
                DynMetalParams p_fill = s->base_params;
                p_fill.n_groups_pass = (uint32_t)n_groups;
                id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
                [enc setComputePipelineState:pso_fill];
                [enc setBytes:&p_fill length:sizeof(p_fill) atIndex:0];
                [enc setBuffer:borrow_buf(s->buf_fs_all) offset:0 atIndex:2];
                [enc setBuffer:s->buf_conversion ? borrow_buf(s->buf_conversion) : borrow_buf(s->buf_dummy) offset:0 atIndex:3];
                [enc setBuffer:s->buf_spin_scalars ? borrow_buf(s->buf_spin_scalars) : borrow_buf(s->buf_dummy) offset:0 atIndex:4];
                [enc setBuffer:s->buf_spin_ints ? borrow_buf(s->buf_spin_ints) : borrow_buf(s->buf_dummy) offset:0 atIndex:5];
                [enc setBuffer:b_groups_full offset:0 atIndex:14];
                [enc setBuffer:b_grelax_full offset:0 atIndex:15];
                [enc setBuffer:b_relax_tbl offset:0 atIndex:22];
                [enc setBuffer:b_gcoeffs offset:0 atIndex:24];
                [enc dispatchThreads:MTLSizeMake((NSUInteger)N, (NSUInteger)n_groups, 1)
               threadsPerThreadgroup:MTLSizeMake(64, 4, 1)];
                [enc endEncoding];
                filled_full_groups = 1;
            }

            id<MTLBuffer> b_groups_pass = b_groups_full;
            if (!full_groups_fit) {
                /* Collect <= max_groups_pass unique groups without cutting a segment */
                for (int32_t g = 0; g < n_groups; g++) group_remap[g] = -1;
                int32_t local_ng = 0;
                int32_t i_cur = sub_i0;
                int32_t seg_cur = sub_seg0;
                while (i_cur < sub_i1) {
                    int32_t next_i = i_cur + 1;
                    int32_t next_seg = seg_cur;
                    if (seg_cur < sub_seg1 && c->segment_first[seg_cur] == i_cur) {
                        next_i = c->segment_end[seg_cur];
                        next_seg++;
                    } else if (ip[i_cur].pad0 > 1u && i_cur + (int32_t)ip[i_cur].pad0 <= sub_i1) {
                        next_i = i_cur + (int32_t)ip[i_cur].pad0;
                    }
                    int32_t extra = 0;
                    for (int32_t k = i_cur; k < next_i; k++) {
                        int32_t g = c->interval_group[k];
                        if (group_remap[g] < 0) {
                            /* mark temporarily with -2 */
                            group_remap[g] = -2;
                            extra++;
                        }
                    }
                    if (local_ng + extra > max_groups_pass && i_cur > sub_i0) {
                        /* revert temporary marks and stop before this item */
                        for (int32_t k = i_cur; k < next_i; k++) {
                            if (group_remap[c->interval_group[k]] == -2) group_remap[c->interval_group[k]] = -1;
                        }
                        break;
                    }
                    for (int32_t k = i_cur; k < next_i; k++) {
                        int32_t g = c->interval_group[k];
                        if (group_remap[g] == -2) group_remap[g] = local_ng++;
                        ip[k].group = group_remap[g];
                    }
                    i_cur = next_i;
                    seg_cur = next_seg;
                }
                sub_i1 = i_cur;
                sub_seg1 = seg_cur;

                b_groups_pass = make_shared_buf(sizeof(MetalGroupHeader) * (size_t)local_ng);
                id<MTLBuffer> b_grelax_pass = make_shared_buf(sizeof(MetalRelaxRow) * (size_t)local_ng * stride_r);
                MetalGroupHeader *ghp = (MetalGroupHeader *)[b_groups_pass contents];
                MetalRelaxRow *grp = (MetalRelaxRow *)[b_grelax_pass contents];
                for (int32_t g = 0; g < n_groups; g++) {
                    int32_t lg = group_remap[g];
                    if (lg >= 0) {
                        ghp[lg] = all_gh[g];
                        memcpy(grp + (size_t)lg * stride_r, all_gr + (size_t)g * stride_r,
                               sizeof(MetalRelaxRow) * stride_r);
                    }
                }
                DynMetalParams p_fill = s->base_params;
                p_fill.n_groups_pass = (uint32_t)local_ng;
                id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
                [enc setComputePipelineState:pso_fill];
                [enc setBytes:&p_fill length:sizeof(p_fill) atIndex:0];
                [enc setBuffer:borrow_buf(s->buf_fs_all) offset:0 atIndex:2];
                [enc setBuffer:s->buf_conversion ? borrow_buf(s->buf_conversion) : borrow_buf(s->buf_dummy) offset:0 atIndex:3];
                [enc setBuffer:s->buf_spin_scalars ? borrow_buf(s->buf_spin_scalars) : borrow_buf(s->buf_dummy) offset:0 atIndex:4];
                [enc setBuffer:s->buf_spin_ints ? borrow_buf(s->buf_spin_ints) : borrow_buf(s->buf_dummy) offset:0 atIndex:5];
                [enc setBuffer:b_groups_pass offset:0 atIndex:14];
                [enc setBuffer:b_grelax_pass offset:0 atIndex:15];
                [enc setBuffer:b_relax_tbl offset:0 atIndex:22];
                [enc setBuffer:b_gcoeffs offset:0 atIndex:24];
                [enc dispatchThreads:MTLSizeMake((NSUInteger)N, (NSUInteger)local_ng, 1)
               threadsPerThreadgroup:MTLSizeMake(64, 4, 1)];
                [enc endEncoding];
            }

            /* Encode any propagator builds in [sub_seg0, sub_seg1) */
            for (int32_t k = sub_seg0; k < sub_seg1; k++) {
                if (c->segment_basis[k] >= 0) {
                    BuildPropParams bp = bp_base;
                    bp.first = (uint32_t)c->segment_first[k];
                    bp.end = (uint32_t)c->segment_end[k];
                    bp.entry = (uint32_t)c->segment_entry[k];
                    bp.basis = (uint32_t)c->segment_basis[k];

                    DynMetalParams p_b = s->base_params;
                    id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
                    [enc setComputePipelineState:pso_build];
                    [enc setBytes:&p_b length:sizeof(p_b) atIndex:0];
                    [enc setBuffer:borrow_buf(s->buf_pos_xyz) offset:0 atIndex:1];
                    [enc setBuffer:borrow_buf(s->buf_fs_all) offset:0 atIndex:2];
                    [enc setBuffer:s->buf_spin_scalars ? borrow_buf(s->buf_spin_scalars) : borrow_buf(s->buf_dummy) offset:0 atIndex:4];
                    [enc setBuffer:s->buf_tx ? borrow_buf(s->buf_tx) : borrow_buf(s->buf_dummy) offset:0 atIndex:7];
                    [enc setBuffer:s->buf_curves ? borrow_buf(s->buf_curves) : borrow_buf(s->buf_dummy) offset:0 atIndex:9];
                    [enc setBuffer:b_groups_pass offset:0 atIndex:14];
                    [enc setBuffer:b_gcoeffs offset:0 atIndex:15];
                    [enc setBuffer:b_ivs offset:0 atIndex:16];
                    [enc setBuffer:b_rf offset:0 atIndex:17];
                    [enc setBuffer:b_grad offset:0 atIndex:18];
                    [enc setBuffer:b_src offset:0 atIndex:19];
                    [enc setBuffer:b_times offset:0 atIndex:20];
                    [enc setBuffer:b_washout offset:0 atIndex:21];
                    [enc setBytes:&bp length:sizeof(bp) atIndex:24];
                    [enc setBuffer:borrow_buf(s->buf_propagators) offset:0 atIndex:26];
                    [enc setBuffer:b_basis offset:0 atIndex:28];

                    [enc dispatchThreads:MTLSizeMake((NSUInteger)N, (NSUInteger)bp.n_cols, 1)
                   threadsPerThreadgroup:MTLSizeMake(64, 4, 1)];
                    [enc endEncoding];
                }
            }

            /* Encode main slice run for [sub_i0, sub_i1) */
            if (sub_i1 > sub_i0) {
                DynMetalParams params = s->base_params;
                params.i_begin = (uint32_t)sub_i0;
                params.i_end = (uint32_t)sub_i1;
                params.seg_begin = (uint32_t)sub_seg0;
                params.seg_end = (uint32_t)sub_seg1;
                params.adc_first_payload = (uint32_t)c->adc_first_payload;
                params.adc_payload_count = (uint32_t)c->adc_payload_count;
                params.n_buckets = n_buckets;
                params.has_checkpoints = (n_slice_ckpts > 0) ? 1u : 0u;

                id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
                [enc setComputePipelineState:pso_run];
                [enc setBytes:&params length:sizeof(params) atIndex:0];
                [enc setBuffer:borrow_buf(s->buf_pos_xyz) offset:0 atIndex:1];
                [enc setBuffer:borrow_buf(s->buf_fs_all) offset:0 atIndex:2];
                [enc setBuffer:s->buf_spin_scalars ? borrow_buf(s->buf_spin_scalars) : borrow_buf(s->buf_dummy) offset:0 atIndex:4];
                [enc setBuffer:s->buf_spin_ints ? borrow_buf(s->buf_spin_ints) : borrow_buf(s->buf_dummy) offset:0 atIndex:5];
                [enc setBuffer:borrow_buf(s->buf_rw) offset:0 atIndex:6];
                [enc setBuffer:s->buf_tx ? borrow_buf(s->buf_tx) : borrow_buf(s->buf_dummy) offset:0 atIndex:7];
                [enc setBuffer:s->buf_delay ? borrow_buf(s->buf_delay) : borrow_buf(s->buf_dummy) offset:0 atIndex:8];
                [enc setBuffer:s->buf_curves ? borrow_buf(s->buf_curves) : borrow_buf(s->buf_dummy) offset:0 atIndex:9];
                [enc setBuffer:borrow_buf(s->buf_mx) offset:0 atIndex:10];
                [enc setBuffer:borrow_buf(s->buf_my) offset:0 atIndex:11];
                [enc setBuffer:borrow_buf(s->buf_mz) offset:0 atIndex:12];
                [enc setBuffer:s->buf_mc ? borrow_buf(s->buf_mc) : borrow_buf(s->buf_dummy) offset:0 atIndex:13];
                [enc setBuffer:b_groups_pass offset:0 atIndex:14];
                [enc setBuffer:b_gcoeffs offset:0 atIndex:15];
                [enc setBuffer:b_ivs offset:0 atIndex:16];
                [enc setBuffer:b_rf offset:0 atIndex:17];
                [enc setBuffer:b_grad offset:0 atIndex:18];
                [enc setBuffer:b_src offset:0 atIndex:19];
                [enc setBuffer:b_times offset:0 atIndex:20];
                [enc setBuffer:b_washout offset:0 atIndex:21];
                [enc setBuffer:b_actions offset:0 atIndex:23];
                [enc setBuffer:b_adc offset:0 atIndex:24];
                [enc setBuffer:b_ckpt offset:0 atIndex:25];
                [enc setBuffer:s->buf_propagators ? borrow_buf(s->buf_propagators) : borrow_buf(s->buf_dummy) offset:0 atIndex:26];
                [enc setBuffer:b_segs offset:0 atIndex:27];
                [enc setBuffer:borrow_buf(s->buf_stepwise) offset:0 atIndex:29];

                [enc dispatchThreadgroups:MTLSizeMake(n_buckets, 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(DYN_TG_SIZE, 1, 1)];
                [enc endEncoding];
            }

            [cmd commit];
            [cmd waitUntilCompleted];
            dt_s += mach_seconds(mach_absolute_time() - t_cb0);

            if ([cmd status] == MTLCommandBufferStatusError) {
                NSError *cerr = [cmd error];
                const char *desc = cerr ? [[cerr localizedDescription] UTF8String] : "GPU execution error";
                free(group_remap);
                free(all_gh);
                free(all_gr);
                free(ckpt_payload_map);
                set_err(err_buf, err_buf_size, desc);
                return -1;
            }

            sub_i0 = sub_i1;
            sub_seg0 = sub_seg1;
        }

        if (gpu_seconds) *gpu_seconds += dt_s;
        if (build_seconds) *build_seconds += 0.0;

        free(group_remap);
        free(all_gh);
        free(all_gr);

        if (stepwise_spins) {
            *stepwise_spins += (int64_t)(*sw_ptr);
        }

        /* 9. FP64 deterministic reduction of ADC buckets into c->adc_signal */
        if (adc_per_bucket > 0 && c->adc_signal != NULL) {
            const float *buckets = (const float *)[b_adc contents];
            for (uint32_t b = 0; b < n_buckets; b++) {
                const float *src = buckets + (size_t)b * adc_per_bucket;
                for (size_t idx = 0; idx < adc_per_bucket; idx++) {
                    c->adc_signal[idx] += (double)src[idx];
                }
            }
        }

        /* 10. Copy slice checkpoints back to c->checkpoints */
        if (n_slice_ckpts > 0 && c->checkpoints != NULL) {
            const float *ck = (const float *)[b_ckpt contents];
            size_t plane = (size_t)np * (size_t)N * 3u;
            for (int32_t k = 0; k < n_slice_ckpts; k++) {
                int64_t dst_pl = ckpt_payload_map[k];
                double *dst = c->checkpoints + (size_t)dst_pl * plane;
                const float *src = ck + (size_t)k * plane;
                for (size_t idx = 0; idx < plane; idx++) {
                    dst[idx] = (double)src[idx];
                }
            }
        }
        free(ckpt_payload_map);
    }
    return 0;
}

int dsm_metal_session_sync_state(
    dsm_metal_session *s,
    double *transverse,
    double *state,
    double *concentration
) {
    if (!s) return -1;
    int64_t N = s->nspins;
    int np = s->npools;
    if (N == 0) return 0;

    @autoreleasepool {
        const float *mxp = (const float *)[borrow_buf(s->buf_mx) contents];
        const float *myp = (const float *)[borrow_buf(s->buf_my) contents];
        const f2_t *mzp = (const f2_t *)[borrow_buf(s->buf_mz) contents];
        const f2_t *mcp = s->buf_mc ? (const f2_t *)[borrow_buf(s->buf_mc) contents] : NULL;

        for (int p = 0; p < np; p++) {
            for (int64_t i = 0; i < N; i++) {
                size_t idx = (size_t)p * (size_t)N + (size_t)i;
                if (transverse) {
                    transverse[2 * idx] = (double)mxp[idx];
                    transverse[2 * idx + 1] = (double)myp[idx];
                }
                if (state) {
                    state[3 * idx + 2] = (double)mzp[idx].x + (double)mzp[idx].y;
                }
                if (concentration && mcp) {
                    concentration[3 * idx + 2] = (double)mcp[idx].x + (double)mcp[idx].y;
                }
            }
        }
    }
    return 0;
}

void dsm_metal_session_destroy(dsm_metal_session *s) {
    if (!s) return;
    free(s->relaxation_groups_host);
    release_buf(&s->buf_pos_xyz);
    release_buf(&s->buf_fs_all);
    release_buf(&s->buf_conversion);
    release_buf(&s->buf_spin_scalars);
    release_buf(&s->buf_spin_ints);
    release_buf(&s->buf_rw);
    release_buf(&s->buf_tx);
    release_buf(&s->buf_delay);
    release_buf(&s->buf_curves);
    release_buf(&s->buf_mx);
    release_buf(&s->buf_my);
    release_buf(&s->buf_mz);
    release_buf(&s->buf_mc);
    release_buf(&s->buf_propagators);
    release_buf(&s->buf_dummy);
    release_buf(&s->buf_stepwise);
    release_buf(&s->buf_group_coeffs);
    release_buf(&s->buf_adc_buckets);
    release_buf(&s->buf_ckpt);
    free(s);
}
