/* bloch_metal.m - Native Apple Metal GPU executor for SequenceBytecode.
 *
 * Features:
 *   - Zero third-party dependencies (links only Metal.framework & Foundation.framework).
 *   - Runtime MSL 3.0 compilation cached once per process (fast + IEEE-safe pipelines).
 *   - Zero-atomic deterministic bucket reduction with FP64 final summation + demodulation.
 *   - 8x batched simd_sum readout reduction (1 barrier per 8 ADC samples).
 *   - Register-resident RF propagator slot 0 (plus device-private overflow slots).
 *   - Full support for arbitrary per-spin R1/R2, spatial Tx (B1+), multi-coil Rx,
 *     custom per-spin equilibrium_mz, ideal crushers, and checkpoints.
 *   - Two precision modes:
 *       BLOCH_PREC_FAST_FP32 (0): fast-math FP32 + turns-reduced phase + one_minus_exp_neg.
 *       BLOCH_PREC_MIXED_DS  (1): IEEE-safe double-single (float2) phase + accurate
 *                                 small-x relaxation + periodic readout re-anchoring.
 */

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include "bloch_metal.h"

#include <math.h>
#include <mach/mach_time.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* Compact GPU-side op struct (64 bytes, includes float2 hi+lo for DS phase!) */
typedef struct {
    int32_t kind;
    int32_t count;
    int32_t arg0;
    int32_t arg1;
    float dt_hi, dt_lo;
    float gx_hi, gx_lo;
    float gy_hi, gy_lo;
    float gz_hi, gz_lo;
    float p0, p1;
    float pad0, pad1;
} MetalOp;

/* Compact GPU-side RF step struct (48 bytes, includes hi+lo for dt & grad!) */
typedef struct {
    float dt_hi, dt_lo;
    float rf_re, rf_im;
    float gx_hi, gx_lo;
    float gy_hi, gy_lo;
    float gz_hi, gz_lo;
    float pad0, pad1;
} MetalRfStep;

typedef struct {
    uint32_t nspins;
    uint32_t nops;
    uint32_t nadc;
    uint32_t ncoils;
    uint32_t nprops;
    uint32_t n_buckets;
    uint32_t has_spatial_tx;
    uint32_t has_checkpoints;
    uint32_t use_ds;
    uint32_t pad0;
} MetalSimParams;

static inline void split_double_to_ds(double v, float *hi, float *lo) {
    float h = (float)v;
    float l = (float)(v - (double)h);
    *hi = h;
    *lo = l;
}

static NSString *const kBlochMetalSource = @R"MSL(
#include <metal_stdlib>
using namespace metal;

constant float TWO_PI_HI = 6.283185482025146484375f;
constant float TWO_PI_LO = -1.7484555314695172e-07f;
constant float TWO_PI    = 6.283185307179586476925f;

struct MetalOp {
    int kind;
    int count;
    int arg0;
    int arg1;
    float dt_hi, dt_lo;
    float gx_hi, gx_lo;
    float gy_hi, gy_lo;
    float gz_hi, gz_lo;
    float p0, p1;
    float pad0, pad1;
};

struct MetalRfStep {
    float dt_hi, dt_lo;
    float rf_re, rf_im;
    float gx_hi, gx_lo;
    float gy_hi, gy_lo;
    float gz_hi, gz_lo;
    float pad0, pad1;
};

struct MetalSimParams {
    uint nspins;
    uint nops;
    uint nadc;
    uint ncoils;
    uint nprops;
    uint n_buckets;
    uint has_spatial_tx;
    uint has_checkpoints;
    uint use_ds;
    uint pad0;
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

inline float2 ds_mul(float2 a, float2 b) {
    float2 p = two_prod(a.x, b.x);
    p.y = fma(a.x, b.y, fma(a.y, b.x, p.y));
    return two_sum(p.x, p.y);
}

/* Exact turns-reduced sin/cos using full double-single frequency * dt! */
inline void sincos_ds(
    float2 gx, float2 gy, float2 gz,
    float2 x, float2 y, float2 z, float2 df,
    float2 dt,
    thread float &s, thread float &c
) {
    float2 freq = ds_mul(gx, x);
    freq = ds_add(freq, ds_mul(gy, y));
    freq = ds_add(freq, ds_mul(gz, z));
    freq = ds_add(freq, df);
    float2 turns = ds_mul(float2(-freq.x, -freq.y), dt);
    float k = rint(turns.x);
    float2 frac = ds_add(turns, float2(-k, 0.0f));
    float2 ang = ds_mul(frac, float2(TWO_PI_HI, TWO_PI_LO));
    float sa = sin(ang.x);
    float ca = cos(ang.x);
    s = fma(ca, ang.y, sa);
    c = fma(-sa, ang.y, ca);
}

inline void sincos_fast(float turns, thread float &s, thread float &c) {
    float frac = turns - rint(turns);
    float angle = TWO_PI * frac;
    s = sin(angle);
    c = cos(angle);
}

/* Accurate 1 - exp(-x) avoiding FP32 cancellation when x = dt/T1 << 1 (e.g. 13C T1=30s). */
inline float one_minus_exp_neg(float x) {
    if (x < 1e-3f) {
        return x * fma(-0.5f * x, fma(-x, (1.0f / 3.0f), 1.0f), 1.0f);
    }
    return 1.0f - exp(-x);
}

/* Exact Rodrigues / plane-basis RF rotation matching dynamic_spin_major.c */
inline void rotate_rf_plane(
    float ax, float ay, float c, float s,
    thread float &mx, thread float &my, thread float &mz
) {
    float par = mx * ax + my * ay;
    float perp = -mx * ay + my * ax;
    float rot = perp * c - mz * s;
    mx = par * ax - rot * ay;
    my = par * ay + rot * ax;
    mz = perp * s + mz * c;
}

inline void prepare_rf_rotation(
    float rf_re, float rf_im, float dt,
    float tx_r, float tx_i, bool has_spatial_tx,
    thread float &ax, thread float &ay, thread float &c, thread float &s
) {
    float er = has_spatial_tx ? (rf_re * tx_r - rf_im * tx_i) : rf_re;
    float ei = has_spatial_tx ? (rf_re * tx_i + rf_im * tx_r) : rf_im;
    float nx = -TWO_PI * er * dt;
    float ny = +TWO_PI * ei * dt;
    float amax = max(fabs(nx), fabs(ny));
    if (amax < 1e-12f) {
        ax = 1.0f; ay = 0.0f; c = 1.0f; s = 0.0f;
    } else {
        float ux = nx / amax;
        float uy = ny / amax;
        float norm = sqrt(ux * ux + uy * uy);
        float phi = amax * norm;
        ax = ux / norm;
        ay = uy / norm;
        c = cos(phi);
        s = sin(phi);
    }
}

kernel void bloch_bytecode_metal_kernel(
    device const float2 *px_ds [[buffer(0)]],
    device const float2 *py_ds [[buffer(1)]],
    device const float2 *pz_ds [[buffer(2)]],
    device const float *r1_arr [[buffer(3)]],
    device const float *r2_arr [[buffer(4)]],
    device const float2 *df_ds [[buffer(5)]],
    device const float *eq_arr [[buffer(6)]],
    device const float2 *tx_arr [[buffer(7)]],       // (tx_re, tx_im)
    device const float2 *rw_arr [[buffer(8)]],       // [ncoils * nspins] (rx_re*pd, rx_im*pd)
    device float *mx_arr [[buffer(9)]],
    device float *my_arr [[buffer(10)]],
    device float *mz_arr [[buffer(11)]],
    device const MetalOp *ops [[buffer(12)]],
    device const MetalRfStep *rf_steps [[buffer(13)]],
    device float *prop_buf [[buffer(14)]],           // [(nprops-1) * 12 * nspins]
    device float *partial_r [[buffer(15)]],          // [n_buckets * ncoils * nadc]
    device float *partial_i [[buffer(16)]],          // [n_buckets * ncoils * nadc]
    device float *ckpt_mx [[buffer(17)]],
    device float *ckpt_my [[buffer(18)]],
    device float *ckpt_mz [[buffer(19)]],
    constant MetalSimParams &params [[buffer(20)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_group [[simdgroup_index_in_threadgroup]]
) {
    threadgroup float tg_r[8][8];
    threadgroup float tg_i[8][8];

    const uint nspins = params.nspins;
    const uint nadc = params.nadc;
    const uint ncoils = params.ncoils;
    const bool spatial_tx = params.has_spatial_tx != 0;
    const bool use_ds = params.use_ds != 0;

    size_t bucket_sig_stride = (size_t)ncoils * (size_t)nadc;
    device float *out_r = partial_r + (size_t)tg_id * bucket_sig_stride;
    device float *out_i = partial_i + (size_t)tg_id * bucket_sig_stride;

    // Zero our private bucket slice cooperatively
    for (size_t idx = tid; idx < bucket_sig_stride; idx += 256u) {
        out_r[idx] = 0.0f;
        out_i[idx] = 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_device);

    uint n_blocks = (nspins + 255u) / 256u;
    uint blocks_per_tg = (n_blocks + params.n_buckets - 1u) / params.n_buckets;
    uint blk_start = tg_id * blocks_per_tg;
    uint blk_end = min(n_blocks, blk_start + blocks_per_tg);

    for (uint blk = blk_start; blk < blk_end; blk++) {
        uint gid = blk * 256u + tid;
        bool active = gid < nspins;

        float2 x = active ? px_ds[gid] : float2(0.0f);
        float2 y = active ? py_ds[gid] : float2(0.0f);
        float2 z = active ? pz_ds[gid] : float2(0.0f);
        float2 df = active ? df_ds[gid] : float2(0.0f);
        float r1 = active ? r1_arr[gid] : 0.0f;
        float r2 = active ? r2_arr[gid] : 0.0f;
        float eq = active ? eq_arr[gid] : 0.0f;
        float2 tx = (active && spatial_tx) ? tx_arr[gid] : float2(1.0f, 0.0f);
        // Cache coil 0 weight in registers for the fast single-coil path
        float2 rw0 = (active && ncoils == 1u) ? rw_arr[gid] : float2(0.0f);

        float mx = active ? mx_arr[gid] : 0.0f;
        float my = active ? my_arr[gid] : 0.0f;
        float mz = active ? mz_arr[gid] : 0.0f;

        // Propagator slot 0 lives directly in registers!
        float p_ax0 = 1, p_ax1 = 0, p_ax2 = 0;
        float p_ay0 = 0, p_ay1 = 1, p_ay2 = 0;
        float p_az0 = 0, p_az1 = 0, p_az2 = 1;
        float p_b0  = 0, p_b1  = 0, p_b2  = 0;

        for (uint k = 0; k < params.nops; k++) {
            MetalOp op = ops[k];
            if (op.kind == 0) { // OP_FREE
                if (active) {
                    float dt = op.dt_hi;
                    float s, c;
                    if (use_ds) {
                        sincos_ds(float2(op.gx_hi, op.gx_lo),
                                  float2(op.gy_hi, op.gy_lo),
                                  float2(op.gz_hi, op.gz_lo),
                                  x, y, z, df,
                                  float2(op.dt_hi, op.dt_lo), s, c);
                    } else {
                        float freq = fma(op.gx_hi, x.x, fma(op.gy_hi, y.x, fma(op.gz_hi, z.x, df.x)));
                        sincos_fast(-freq * dt, s, c);
                    }
                    float e2 = exp(-r2 * dt);
                    float cr = e2 * c, ci = e2 * s;
                    float nx = mx * cr - my * ci;
                    float ny = mx * ci + my * cr;
                    mx = nx; my = ny;
                    float om_e1 = one_minus_exp_neg(r1 * dt);
                    mz = fma(mz, 1.0f - om_e1, eq * om_e1);
                }
            } else if (op.kind == 1) { // OP_READOUT_TRAIN (8x batched barrier reduction!)
                float fr = 1.0f, fi = 0.0f;
                float dt = op.dt_hi;
                if (active) {
                    float s, c;
                    if (use_ds) {
                        sincos_ds(float2(op.gx_hi, op.gx_lo),
                                  float2(op.gy_hi, op.gy_lo),
                                  float2(op.gz_hi, op.gz_lo),
                                  x, y, z, df,
                                  float2(op.dt_hi, op.dt_lo), s, c);
                    } else {
                        float freq = fma(op.gx_hi, x.x, fma(op.gy_hi, y.x, fma(op.gz_hi, z.x, df.x)));
                        sincos_fast(-freq * dt, s, c);
                    }
                    float e2 = exp(-r2 * dt);
                    fr = e2 * c;
                    fi = e2 * s;
                }
                // For DS mode & long trains, save start transverse state to re-anchor every 64 steps!
                float mx0 = mx, my0 = my;
                int adc_base = op.arg0;
                int j = 0;
                while (j < op.count) {
                    int batch = min(8, op.count - j);
                    if (ncoils == 1u) {
                        for (int b = 0; b < batch; b++) {
                            if (active) {
                                int step_idx = j + b + 1;
                                if (use_ds && (step_idx & 63) == 0) {
                                    // Exact re-anchor from mx0, my0 at step_idx * dt!
                                    float2 n_ds = float2(float(step_idx), 0.0f);
                                    float2 dt_acc = ds_mul(float2(op.dt_hi, op.dt_lo), n_ds);
                                    float s_a, c_a;
                                    sincos_ds(float2(op.gx_hi, op.gx_lo),
                                              float2(op.gy_hi, op.gy_lo),
                                              float2(op.gz_hi, op.gz_lo),
                                              x, y, z, df, dt_acc, s_a, c_a);
                                    float e2_a = exp(-r2 * (dt * float(step_idx)));
                                    mx = (mx0 * c_a - my0 * s_a) * e2_a;
                                    my = (mx0 * s_a + my0 * c_a) * e2_a;
                                } else {
                                    float nx = mx * fr - my * fi;
                                    float ny = mx * fi + my * fr;
                                    mx = nx; my = ny;
                                }
                            }
                            float vr = active ? (mx * rw0.x - my * rw0.y) : 0.0f;
                            float vi = active ? (mx * rw0.y + my * rw0.x) : 0.0f;
                            float sr = simd_sum(vr);
                            float si = simd_sum(vi);
                            if (simd_lane == 0) {
                                tg_r[b][simd_group] = sr;
                                tg_i[b][simd_group] = si;
                            }
                        }
                        threadgroup_barrier(mem_flags::mem_threadgroup);
                        if (int(simd_group) < batch) {
                            float r = (simd_lane < 8) ? tg_r[simd_group][simd_lane] : 0.0f;
                            float i = (simd_lane < 8) ? tg_i[simd_group][simd_lane] : 0.0f;
                            float tr = simd_sum(r);
                            float ti = simd_sum(i);
                            if (simd_lane == 0) {
                                out_r[adc_base + j + int(simd_group)] += tr;
                                out_i[adc_base + j + int(simd_group)] += ti;
                            }
                        }
                        threadgroup_barrier(mem_flags::mem_threadgroup);
                    } else {
                        // Multi-coil readout train: advance 1 step, reduce across all coils
                        for (int b = 0; b < batch; b++) {
                            if (active) {
                                float nx = mx * fr - my * fi;
                                float ny = mx * fi + my * fr;
                                mx = nx; my = ny;
                            }
                            for (uint coil = 0; coil < ncoils; coil++) {
                                float2 rwc = active ? rw_arr[(size_t)coil * nspins + gid] : float2(0.0f);
                                float vr = active ? (mx * rwc.x - my * rwc.y) : 0.0f;
                                float vi = active ? (mx * rwc.y + my * rwc.x) : 0.0f;
                                float sr = simd_sum(vr);
                                float si = simd_sum(vi);
                                if (simd_lane == 0) {
                                    tg_r[0][simd_group] = sr;
                                    tg_i[0][simd_group] = si;
                                }
                                threadgroup_barrier(mem_flags::mem_threadgroup);
                                if (simd_group == 0) {
                                    float r = (simd_lane < 8) ? tg_r[0][simd_lane] : 0.0f;
                                    float i = (simd_lane < 8) ? tg_i[0][simd_lane] : 0.0f;
                                    float tr = simd_sum(r);
                                    float ti = simd_sum(i);
                                    if (simd_lane == 0) {
                                        size_t off = (size_t)coil * nadc + (size_t)(adc_base + j + b);
                                        out_r[off] += tr;
                                        out_i[off] += ti;
                                    }
                                }
                                threadgroup_barrier(mem_flags::mem_threadgroup);
                            }
                        }
                    }
                    j += batch;
                }
                if (active) {
                    float om_e1 = one_minus_exp_neg(r1 * (dt * float(op.count)));
                    mz = fma(mz, 1.0f - om_e1, eq * om_e1);
                }
            } else if (op.kind == 2) { // OP_RF_BLOCK
                if (active) {
                    int base = op.arg0;
                    for (int j = 0; j < op.count; j++) {
                        MetalRfStep st = rf_steps[base + j];
                        float dt = st.dt_hi;
                        float h = 0.5f * dt;
                        float s, c;
                        if (use_ds) {
                            sincos_ds(float2(st.gx_hi, st.gx_lo),
                                      float2(st.gy_hi, st.gy_lo),
                                      float2(st.gz_hi, st.gz_lo),
                                      x, y, z, df,
                                      float2(0.5f * st.dt_hi, 0.5f * st.dt_lo), s, c);
                        } else {
                            float freq = fma(st.gx_hi, x.x, fma(st.gy_hi, y.x, fma(st.gz_hi, z.x, df.x)));
                            sincos_fast(-freq * h, s, c);
                        }
                        float e2 = exp(-r2 * h);
                        float om_e1 = one_minus_exp_neg(r1 * h);
                        float e1 = 1.0f - om_e1;
                        float fr = e2 * c, fi = e2 * s;
                        float tx_m = mx * fr - my * fi, ty_m = mx * fi + my * fr;
                        mx = tx_m; my = ty_m; mz = fma(mz, e1, eq * om_e1);

                        float ax, ay, rc, rs;
                        prepare_rf_rotation(st.rf_re, st.rf_im, dt, tx.x, tx.y, spatial_tx, ax, ay, rc, rs);
                        rotate_rf_plane(ax, ay, rc, rs, mx, my, mz);

                        tx_m = mx * fr - my * fi; ty_m = mx * fi + my * fr;
                        mx = tx_m; my = ty_m; mz = fma(mz, e1, eq * om_e1);
                    }
                }
            } else if (op.kind == 3) { // OP_CRUSH
                if (active) { mx = 0.0f; my = 0.0f; }
            } else if (op.kind == 4) { // OP_RF_PROP_BUILD
                if (active) {
                    int base = op.arg0;
                    int slot = op.arg1;
                    float ax0 = 1, ax1 = 0, ax2 = 0;
                    float ay0 = 0, ay1 = 1, ay2 = 0;
                    float az0 = 0, az1 = 0, az2 = 1;
                    float b0  = 0, b1  = 0, b2  = 0;
                    for (int j = 0; j < op.count; j++) {
                        MetalRfStep st = rf_steps[base + j];
                        float dt = st.dt_hi;
                        float h = 0.5f * dt;
                        float s, c;
                        if (use_ds) {
                            sincos_ds(float2(st.gx_hi, st.gx_lo),
                                      float2(st.gy_hi, st.gy_lo),
                                      float2(st.gz_hi, st.gz_lo),
                                      x, y, z, df,
                                      float2(0.5f * st.dt_hi, 0.5f * st.dt_lo), s, c);
                        } else {
                            float freq = fma(st.gx_hi, x.x, fma(st.gy_hi, y.x, fma(st.gz_hi, z.x, df.x)));
                            sincos_fast(-freq * h, s, c);
                        }
                        float e2 = exp(-r2 * h);
                        float om_e1 = one_minus_exp_neg(r1 * h);
                        float e1 = 1.0f - om_e1;
                        float rec = eq * om_e1;
                        float fr = e2 * c, fi = e2 * s;
                        float rax, ray, rc, rs;
                        prepare_rf_rotation(st.rf_re, st.rf_im, dt, tx.x, tx.y, spatial_tx, rax, ray, rc, rs);

                        #define STEP_COL(cx, cy, cz, add_rec) { \
                            float tx_ = cx * fr - cy * fi; \
                            float ty_ = cx * fi + cy * fr; \
                            cx = tx_; cy = ty_; \
                            cz = add_rec ? fma(cz, e1, rec) : (cz * e1); \
                            rotate_rf_plane(rax, ray, rc, rs, cx, cy, cz); \
                            tx_ = cx * fr - cy * fi; \
                            ty_ = cx * fi + cy * fr; \
                            cx = tx_; cy = ty_; \
                            cz = add_rec ? fma(cz, e1, rec) : (cz * e1); \
                        }
                        STEP_COL(ax0, ax1, ax2, false)
                        STEP_COL(ay0, ay1, ay2, false)
                        STEP_COL(az0, az1, az2, false)
                        STEP_COL(b0,  b1,  b2,  true)
                        #undef STEP_COL
                    }
                    if (slot == 0) {
                        p_ax0 = ax0; p_ax1 = ax1; p_ax2 = ax2;
                        p_ay0 = ay0; p_ay1 = ay1; p_ay2 = ay2;
                        p_az0 = az0; p_az1 = az1; p_az2 = az2;
                        p_b0  = b0;  p_b1  = b1;  p_b2  = b2;
                    } else {
                        size_t stride = nspins;
                        size_t bidx = (size_t)(slot - 1) * 12u * stride + gid;
                        prop_buf[bidx + 0u*stride] = ax0; prop_buf[bidx + 1u*stride] = ax1; prop_buf[bidx + 2u*stride] = ax2;
                        prop_buf[bidx + 3u*stride] = ay0; prop_buf[bidx + 4u*stride] = ay1; prop_buf[bidx + 5u*stride] = ay2;
                        prop_buf[bidx + 6u*stride] = az0; prop_buf[bidx + 7u*stride] = az1; prop_buf[bidx + 8u*stride] = az2;
                        prop_buf[bidx + 9u*stride] = b0;  prop_buf[bidx + 10u*stride] = b1; prop_buf[bidx + 11u*stride] = b2;
                    }
                }
            } else if (op.kind == 5) { // OP_RF_PROP_APPLY
                if (active) {
                    int slot = op.arg1;
                    float cp = op.p0, sp = op.p1;
                    float ix = mx * cp + my * sp;
                    float iy = -mx * sp + my * cp;
                    float iz = mz;
                    float ox, oy, oz;
                    if (slot == 0) {
                        ox = p_ax0 * ix + p_ay0 * iy + p_az0 * iz + p_b0;
                        oy = p_ax1 * ix + p_ay1 * iy + p_az1 * iz + p_b1;
                        oz = p_ax2 * ix + p_ay2 * iy + p_az2 * iz + p_b2;
                    } else {
                        size_t stride = nspins;
                        size_t bidx = (size_t)(slot - 1) * 12u * stride + gid;
                        ox = prop_buf[bidx+0u*stride]*ix + prop_buf[bidx+3u*stride]*iy + prop_buf[bidx+6u*stride]*iz + prop_buf[bidx+9u*stride];
                        oy = prop_buf[bidx+1u*stride]*ix + prop_buf[bidx+4u*stride]*iy + prop_buf[bidx+7u*stride]*iz + prop_buf[bidx+10u*stride];
                        oz = prop_buf[bidx+2u*stride]*ix + prop_buf[bidx+5u*stride]*iy + prop_buf[bidx+8u*stride]*iz + prop_buf[bidx+11u*stride];
                    }
                    mx = ox * cp - oy * sp;
                    my = ox * sp + oy * cp;
                    mz = oz;
                }
            } else if (op.kind == 6) { // OP_ADC
                int adc_idx = op.arg0;
                for (uint coil = 0; coil < ncoils; coil++) {
                    float2 rwc = active
                        ? ((ncoils == 1u) ? rw0 : rw_arr[(size_t)coil * nspins + gid])
                        : float2(0.0f);
                    float vr = active ? (mx * rwc.x - my * rwc.y) : 0.0f;
                    float vi = active ? (mx * rwc.y + my * rwc.x) : 0.0f;
                    float sr = simd_sum(vr);
                    float si = simd_sum(vi);
                    if (simd_lane == 0) {
                        tg_r[0][simd_group] = sr;
                        tg_i[0][simd_group] = si;
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    if (simd_group == 0) {
                        float r = (simd_lane < 8) ? tg_r[0][simd_lane] : 0.0f;
                        float i = (simd_lane < 8) ? tg_i[0][simd_lane] : 0.0f;
                        float tr = simd_sum(r);
                        float ti = simd_sum(i);
                        if (simd_lane == 0) {
                            size_t off = (size_t)coil * nadc + (size_t)adc_idx;
                            out_r[off] += tr;
                            out_i[off] += ti;
                        }
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                }
            } else if (op.kind == 7) { // OP_CHECKPOINT
                if (active && params.has_checkpoints != 0) {
                    size_t off = (size_t)op.arg0 * (size_t)nspins + (size_t)gid;
                    ckpt_mx[off] = mx;
                    ckpt_my[off] = my;
                    ckpt_mz[off] = mz;
                }
            }
        }

        if (active) {
            mx_arr[gid] = mx;
            my_arr[gid] = my;
            mz_arr[gid] = mz;
        }
    }
}
)MSL";

/* Process-wide Metal runtime state */
static id<MTLDevice> g_device = nil;
static id<MTLCommandQueue> g_queue = nil;
static id<MTLComputePipelineState> g_pso_fast = nil;
static id<MTLComputePipelineState> g_pso_safe = nil;
static int g_init_attempted = 0;

static double monotonic_seconds(void) {
    static mach_timebase_info_data_t tb = {0, 0};
    if (tb.denom == 0) mach_timebase_info(&tb);
    return (double)mach_absolute_time() * (double)tb.numer / (double)tb.denom * 1e-9;
}

static int ensure_metal_initialized(void) {
    if (g_pso_fast != nil && g_pso_safe != nil) return 0;
    if (g_init_attempted && g_device == nil) return -2;
    @autoreleasepool {
        g_init_attempted = 1;
        g_device = MTLCreateSystemDefaultDevice();
        if (g_device == nil) return -2;
        g_queue = [g_device newCommandQueue];
        if (g_queue == nil) return -2;

        NSError *err = nil;
        MTLCompileOptions *opts_fast = [[MTLCompileOptions alloc] init];
        if (@available(macOS 13.0, *)) {
            opts_fast.languageVersion = MTLLanguageVersion3_0;
        }
        if (@available(macOS 15.0, *)) {
            opts_fast.mathMode = MTLMathModeFast;
        } else {
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
            opts_fast.fastMathEnabled = YES;
#pragma clang diagnostic pop
        }
        id<MTLLibrary> lib_fast = [g_device newLibraryWithSource:kBlochMetalSource options:opts_fast error:&err];
        if (lib_fast == nil) {
            fprintf(stderr, "blochsimulator Metal fast compile error: %s\n", err.localizedDescription.UTF8String);
            return -2;
        }
        g_pso_fast = [g_device newComputePipelineStateWithFunction:[lib_fast newFunctionWithName:@"bloch_bytecode_metal_kernel"] error:&err];
        if (g_pso_fast == nil) return -2;

        MTLCompileOptions *opts_safe = [[MTLCompileOptions alloc] init];
        if (@available(macOS 13.0, *)) {
            opts_safe.languageVersion = MTLLanguageVersion3_0;
        }
        if (@available(macOS 15.0, *)) {
            opts_safe.mathMode = MTLMathModeSafe;
        } else {
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
            opts_safe.fastMathEnabled = NO;
#pragma clang diagnostic pop
        }
        id<MTLLibrary> lib_safe = [g_device newLibraryWithSource:kBlochMetalSource options:opts_safe error:&err];
        if (lib_safe == nil) {
            fprintf(stderr, "blochsimulator Metal safe compile error: %s\n", err.localizedDescription.UTF8String);
            return -2;
        }
        g_pso_safe = [g_device newComputePipelineStateWithFunction:[lib_safe newFunctionWithName:@"bloch_bytecode_metal_kernel"] error:&err];
        if (g_pso_safe == nil) return -2;
    }
    return 0;
}

int bloch_metal_is_available(void) {
    @autoreleasepool {
        id<MTLDevice> dev = g_device != nil ? g_device : MTLCreateSystemDefaultDevice();
        return dev != nil ? 1 : 0;
    }
}

int bloch_metal_device_info(
    char *name_buf, int name_buf_size,
    uint64_t *recommended_working_set_bytes,
    int *has_unified_memory
) {
    @autoreleasepool {
        id<MTLDevice> dev = g_device != nil ? g_device : MTLCreateSystemDefaultDevice();
        if (dev == nil) return -2;
        if (name_buf != NULL && name_buf_size > 0) {
            const char *utf8 = dev.name.UTF8String;
            if (utf8 != NULL) {
                strncpy(name_buf, utf8, (size_t)(name_buf_size - 1));
                name_buf[name_buf_size - 1] = '\0';
            } else {
                name_buf[0] = '\0';
            }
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

int bloch_metal_run(
    const double *px, const double *py, const double *pz,
    const double *r1, const double *r2, const double *df,
    const double *pd, const double *eq_mz,
    const double *tx_re, const double *tx_im, int has_spatial_tx,
    const double *rx_re, const double *rx_im, int ncoils,
    double *mx, double *my, double *mz,
    int64_t nspins,
    const bloch_op_t *ops, int32_t nops,
    const bloch_rf_step_t *rf_steps, int32_t nrf_steps,
    int32_t n_prop_slots,
    const double *adc_demod_re, const double *adc_demod_im,
    double *sig_re, double *sig_im, int32_t nadc,
    double *ckpt_mx, double *ckpt_my, double *ckpt_mz, int32_t ncheckpoints,
    int32_t precision_mode,
    double *gpu_seconds_out
) {
    if (nspins < 0 || nops < 0 || nadc < 0 || ncoils < 1 || n_prop_slots < 0 || ncheckpoints < 0) {
        return -1;
    }
    if (gpu_seconds_out != NULL) *gpu_seconds_out = 0.0;
    if (nadc > 0) {
        size_t total_sig = (size_t)ncoils * (size_t)nadc;
        memset(sig_re, 0, total_sig * sizeof(double));
        memset(sig_im, 0, total_sig * sizeof(double));
    }
    if (nspins == 0 || nops == 0) {
        return 0;
    }
    if (ensure_metal_initialized() != 0) {
        return -2;
    }

    @autoreleasepool {
        int n_blocks = (int)((nspins + 255) / 256);
        int n_buckets = n_blocks < 64 ? n_blocks : 64;
        /* Keep bucket partial signal buffers within 64 MB */
        if (nadc > 0) {
            size_t per_bucket_bytes = (size_t)ncoils * (size_t)nadc * 2u * sizeof(float);
            size_t max_buckets = (64u * 1024u * 1024u) / (per_bucket_bytes > 0 ? per_bucket_bytes : 1u);
            if (max_buckets < 1u) max_buckets = 1u;
            if ((size_t)n_buckets > max_buckets) n_buckets = (int)max_buckets;
        }

        size_t f1_sz = (size_t)nspins * sizeof(float);
        size_t f2_sz = (size_t)nspins * 2u * sizeof(float);
        size_t rw_sz = (size_t)ncoils * (size_t)nspins * 2u * sizeof(float);
        size_t op_sz = (size_t)(nops > 0 ? nops : 1) * sizeof(MetalOp);
        size_t rf_sz = (size_t)(nrf_steps > 0 ? nrf_steps : 1) * sizeof(MetalRfStep);
        size_t extra_props = n_prop_slots > 1 ? (size_t)(n_prop_slots - 1) : 0u;
        size_t prop_sz = extra_props > 0 ? extra_props * 12u * (size_t)nspins * sizeof(float) : 64u;
        size_t part_sz = (size_t)n_buckets * (size_t)ncoils * (size_t)(nadc > 0 ? nadc : 1) * sizeof(float);
        size_t ckpt_sz = (ncheckpoints > 0 && ckpt_mx != NULL)
            ? (size_t)ncheckpoints * (size_t)nspins * sizeof(float)
            : 64u;

        id<MTLBuffer> b_px = [g_device newBufferWithLength:f2_sz options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_py = [g_device newBufferWithLength:f2_sz options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_pz = [g_device newBufferWithLength:f2_sz options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_df = [g_device newBufferWithLength:f2_sz options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_r1 = [g_device newBufferWithLength:f1_sz options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_r2 = [g_device newBufferWithLength:f1_sz options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_eq = [g_device newBufferWithLength:f1_sz options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_tx = [g_device newBufferWithLength:(has_spatial_tx ? f2_sz : 64u) options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_rw = [g_device newBufferWithLength:rw_sz options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_mx = [g_device newBufferWithLength:f1_sz options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_my = [g_device newBufferWithLength:f1_sz options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_mz = [g_device newBufferWithLength:f1_sz options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_ops = [g_device newBufferWithLength:op_sz options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_rfs = [g_device newBufferWithLength:rf_sz options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_prop = [g_device newBufferWithLength:prop_sz options:MTLResourceStorageModePrivate];
        id<MTLBuffer> b_pr = [g_device newBufferWithLength:part_sz options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_pi = [g_device newBufferWithLength:part_sz options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_cmx = [g_device newBufferWithLength:ckpt_sz options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_cmy = [g_device newBufferWithLength:ckpt_sz options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_cmz = [g_device newBufferWithLength:ckpt_sz options:MTLResourceStorageModeShared];

        if (!b_px || !b_py || !b_pz || !b_df || !b_r1 || !b_r2 || !b_eq || !b_tx ||
            !b_rw || !b_mx || !b_my || !b_mz || !b_ops || !b_rfs || !b_prop ||
            !b_pr || !b_pi || !b_cmx || !b_cmy || !b_cmz) {
            return -3;
        }

        /* Pack spin inputs directly into Unified Memory shared buffers */
        float *p_px = (float *)b_px.contents;
        float *p_py = (float *)b_py.contents;
        float *p_pz = (float *)b_pz.contents;
        float *p_df = (float *)b_df.contents;
        float *p_r1 = (float *)b_r1.contents;
        float *p_r2 = (float *)b_r2.contents;
        float *p_eq = (float *)b_eq.contents;
        float *p_tx = (float *)b_tx.contents;
        float *p_rw = (float *)b_rw.contents;
        float *p_mx = (float *)b_mx.contents;
        float *p_my = (float *)b_my.contents;
        float *p_mz = (float *)b_mz.contents;

        for (int64_t s = 0; s < nspins; s++) {
            split_double_to_ds(px[s], &p_px[2*s], &p_px[2*s + 1]);
            split_double_to_ds(py[s], &p_py[2*s], &p_py[2*s + 1]);
            split_double_to_ds(pz[s], &p_pz[2*s], &p_pz[2*s + 1]);
            split_double_to_ds(df[s], &p_df[2*s], &p_df[2*s + 1]);
            p_r1[s] = (float)r1[s];
            p_r2[s] = (float)r2[s];
            p_eq[s] = eq_mz != NULL ? (float)eq_mz[s] : 1.0f;
            if (has_spatial_tx) {
                p_tx[2*s] = (float)tx_re[s];
                p_tx[2*s + 1] = (float)tx_im[s];
            }
            p_mx[s] = (float)mx[s];
            p_my[s] = (float)my[s];
            p_mz[s] = (float)mz[s];
        }
        for (int coil = 0; coil < ncoils; coil++) {
            size_t base = (size_t)coil * (size_t)nspins;
            for (int64_t s = 0; s < nspins; s++) {
                double pd_v = pd[s];
                size_t idx = base + (size_t)s;
                p_rw[2 * idx] = (float)(rx_re[idx] * pd_v);
                p_rw[2 * idx + 1] = (float)(rx_im[idx] * pd_v);
            }
        }

        /* Pack bytecode ops & RF steps with hi+lo double-single splits */
        MetalOp *m_ops = (MetalOp *)b_ops.contents;
        for (int32_t k = 0; k < nops; k++) {
            m_ops[k].kind = ops[k].kind;
            m_ops[k].count = ops[k].count;
            m_ops[k].arg0 = ops[k].arg0;
            m_ops[k].arg1 = ops[k].arg1;
            split_double_to_ds(ops[k].dt, &m_ops[k].dt_hi, &m_ops[k].dt_lo);
            split_double_to_ds(ops[k].gx, &m_ops[k].gx_hi, &m_ops[k].gx_lo);
            split_double_to_ds(ops[k].gy, &m_ops[k].gy_hi, &m_ops[k].gy_lo);
            split_double_to_ds(ops[k].gz, &m_ops[k].gz_hi, &m_ops[k].gz_lo);
            m_ops[k].p0 = (float)ops[k].p0;
            m_ops[k].p1 = (float)ops[k].p1;
            m_ops[k].pad0 = 0.0f;
            m_ops[k].pad1 = 0.0f;
        }
        MetalRfStep *m_rfs = (MetalRfStep *)b_rfs.contents;
        for (int32_t k = 0; k < nrf_steps; k++) {
            split_double_to_ds(rf_steps[k].dt, &m_rfs[k].dt_hi, &m_rfs[k].dt_lo);
            m_rfs[k].rf_re = (float)rf_steps[k].rf_re;
            m_rfs[k].rf_im = (float)rf_steps[k].rf_im;
            split_double_to_ds(rf_steps[k].gx, &m_rfs[k].gx_hi, &m_rfs[k].gx_lo);
            split_double_to_ds(rf_steps[k].gy, &m_rfs[k].gy_hi, &m_rfs[k].gy_lo);
            split_double_to_ds(rf_steps[k].gz, &m_rfs[k].gz_hi, &m_rfs[k].gz_lo);
            m_rfs[k].pad0 = 0.0f;
            m_rfs[k].pad1 = 0.0f;
        }

        int use_ds = (precision_mode == BLOCH_PREC_MIXED_DS) ? 1 : 0;
        MetalSimParams params = {
            (uint32_t)nspins,
            (uint32_t)nops,
            (uint32_t)nadc,
            (uint32_t)ncoils,
            (uint32_t)n_prop_slots,
            (uint32_t)n_buckets,
            (uint32_t)(has_spatial_tx ? 1 : 0),
            (uint32_t)((ncheckpoints > 0 && ckpt_mx != NULL) ? 1 : 0),
            (uint32_t)use_ds,
            0u
        };

        double t0 = monotonic_seconds();
        id<MTLCommandBuffer> cb = [g_queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:(use_ds ? g_pso_safe : g_pso_fast)];
        [enc setBuffer:b_px offset:0 atIndex:0];
        [enc setBuffer:b_py offset:0 atIndex:1];
        [enc setBuffer:b_pz offset:0 atIndex:2];
        [enc setBuffer:b_r1 offset:0 atIndex:3];
        [enc setBuffer:b_r2 offset:0 atIndex:4];
        [enc setBuffer:b_df offset:0 atIndex:5];
        [enc setBuffer:b_eq offset:0 atIndex:6];
        [enc setBuffer:b_tx offset:0 atIndex:7];
        [enc setBuffer:b_rw offset:0 atIndex:8];
        [enc setBuffer:b_mx offset:0 atIndex:9];
        [enc setBuffer:b_my offset:0 atIndex:10];
        [enc setBuffer:b_mz offset:0 atIndex:11];
        [enc setBuffer:b_ops offset:0 atIndex:12];
        [enc setBuffer:b_rfs offset:0 atIndex:13];
        [enc setBuffer:b_prop offset:0 atIndex:14];
        [enc setBuffer:b_pr offset:0 atIndex:15];
        [enc setBuffer:b_pi offset:0 atIndex:16];
        [enc setBuffer:b_cmx offset:0 atIndex:17];
        [enc setBuffer:b_cmy offset:0 atIndex:18];
        [enc setBuffer:b_cmz offset:0 atIndex:19];
        [enc setBytes:&params length:sizeof(params) atIndex:20];

        [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)n_buckets, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        double gpu_elapsed = monotonic_seconds() - t0;
        if (gpu_seconds_out != NULL) *gpu_seconds_out = gpu_elapsed;

        if (cb.status != MTLCommandBufferStatusCompleted) {
            return -4;
        }

        /* Deterministic FP64 reduction across buckets + receiver demodulation */
        if (nadc > 0) {
            const float *pr = (const float *)b_pr.contents;
            const float *pi = (const float *)b_pi.contents;
            size_t bucket_stride = (size_t)ncoils * (size_t)nadc;
            for (int coil = 0; coil < ncoils; coil++) {
                size_t coil_off = (size_t)coil * (size_t)nadc;
                for (int32_t a = 0; a < nadc; a++) {
                    double sr = 0.0, si = 0.0;
                    for (int b = 0; b < n_buckets; b++) {
                        size_t idx = (size_t)b * bucket_stride + coil_off + (size_t)a;
                        sr += (double)pr[idx];
                        si += (double)pi[idx];
                    }
                    double dr = adc_demod_re[a];
                    double di = adc_demod_im[a];
                    sig_re[coil_off + (size_t)a] = sr * dr - si * di;
                    sig_im[coil_off + (size_t)a] = sr * di + si * dr;
                }
            }
        }

        /* Copy final magnetization back */
        for (int64_t s = 0; s < nspins; s++) {
            mx[s] = (double)p_mx[s];
            my[s] = (double)p_my[s];
            mz[s] = (double)p_mz[s];
        }

        /* Copy checkpoints back if requested */
        if (ncheckpoints > 0 && ckpt_mx != NULL) {
            const float *p_cmx = (const float *)b_cmx.contents;
            const float *p_cmy = (const float *)b_cmy.contents;
            const float *p_cmz = (const float *)b_cmz.contents;
            size_t total_ckpt = (size_t)ncheckpoints * (size_t)nspins;
            for (size_t i = 0; i < total_ckpt; i++) {
                ckpt_mx[i] = (double)p_cmx[i];
                ckpt_my[i] = (double)p_cmy[i];
                ckpt_mz[i] = (double)p_cmz[i];
            }
        }
    }
    return 0;
}
