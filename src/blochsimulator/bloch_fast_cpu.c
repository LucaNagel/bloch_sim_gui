/* bloch_fast_cpu.c - Fast tiled SIMD + OpenMP + Accelerate bytecode Bloch executor.
 *
 * Executes SequenceBytecode (bloch_op_t[]) in spin-major tiles of 64 spins:
 *   - Supports arbitrary per-spin R1/R2 (no 256-group limit, full OpenMP scaling
 *     even on continuous T1/T2 maps).
 *   - Single full step for RF-free intervals; symmetric Strang splitting for RF.
 *   - Fused constant-gradient readout trains (phasor recurrence + collapsed T1).
 *   - Per-tile cached affine RF propagators in L1/L2 cache (zero global prop buffer).
 *   - Deterministic fixed-block FP64 ADC reduction independent of thread count.
 *   - Two precision modes:
 *       BLOCH_PREC_FAST_FP32 (0): float32 state + turns-reduced phase + vForce FP32.
 *       BLOCH_PREC_MIXED_DS  (1): float64 state + turns-reduced phase + vForce FP64.
 */

#include "bloch_bytecode.h"

#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#ifdef _OPENMP
#include <omp.h>
#endif

#if defined(__APPLE__) && defined(BLOCH_USE_ACCELERATE)
#include <Accelerate/Accelerate.h>
#define HAVE_VFORCE 1
#else
#define HAVE_VFORCE 0
#endif

#if defined(_MSC_VER)
#define FAST_RESTRICT __restrict
#else
#define FAST_RESTRICT restrict
#endif

#define FAST_TILE 64
#define FAST_WORK_BLOCKS 64
#define TWO_PI_D 6.283185307179586476925286766559
#define TWO_PI_F 6.283185307179586476925f

/* =========================================================================
 * Vectorized math helpers (Apple Accelerate vForce on macOS, scalar fallback)
 * ========================================================================= */
static inline void vec_sincosf(float *FAST_RESTRICT s, float *FAST_RESTRICT c,
                               const float *FAST_RESTRICT a, int n) {
#if HAVE_VFORCE
    vvsincosf(s, c, a, &n);
#else
    for (int i = 0; i < n; i++) {
        s[i] = sinf(a[i]);
        c[i] = cosf(a[i]);
    }
#endif
}

static inline void vec_expf(float *FAST_RESTRICT y,
                            const float *FAST_RESTRICT x, int n) {
#if HAVE_VFORCE
    vvexpf(y, x, &n);
#else
    for (int i = 0; i < n; i++) {
        y[i] = expf(x[i]);
    }
#endif
}

static inline void vec_sincosd(double *FAST_RESTRICT s, double *FAST_RESTRICT c,
                               const double *FAST_RESTRICT a, int n) {
#if HAVE_VFORCE
    vvsincos(s, c, a, &n);
#else
    for (int i = 0; i < n; i++) {
        s[i] = sin(a[i]);
        c[i] = cos(a[i]);
    }
#endif
}

static inline void vec_expd(double *FAST_RESTRICT y,
                            const double *FAST_RESTRICT x, int n) {
#if HAVE_VFORCE
    vvexp(y, x, &n);
#else
    for (int i = 0; i < n; i++) {
        y[i] = exp(x[i]);
    }
#endif
}

/* Accurate 1 - exp(-x) for x >= 0 avoiding catastrophic cancellation when x << 1. */
static inline float one_minus_exp_negf(float x) {
    if (x < 1e-3f) {
        return x * (1.0f - 0.5f * x * (1.0f - x * (1.0f / 3.0f)));
    }
    return 1.0f - expf(-x);
}

static inline double one_minus_exp_negd(double x) {
    if (x < 1e-5) {
        return x * (1.0 - 0.5 * x * (1.0 - x * (1.0 / 3.0 - x * (1.0 / 12.0))));
    }
    return -expm1(-x);
}

/* =========================================================================
 * FP32 tile helpers
 * ========================================================================= */
static inline void rotate_rf_const_f(
    float rotx, float roty,
    float *FAST_RESTRICT mx, float *FAST_RESTRICT my, float *FAST_RESTRICT mz
) {
    float phi = hypotf(rotx, roty);
    if (phi == 0.0f) return;
    float ax = rotx / phi;
    float ay = roty / phi;
    float c = cosf(phi);
    float s = sinf(phi);
    float omc = 1.0f - c;
    for (int i = 0; i < FAST_TILE; i++) {
        float vx = mx[i], vy = my[i], vz = mz[i];
        float proj = vx * ax + vy * ay;
        float cx = ay * vz;
        float cy = -ax * vz;
        float cz = ax * vy - ay * vx;
        mx[i] = vx * c + cx * s + (proj * ax) * omc;
        my[i] = vy * c + cy * s + (proj * ay) * omc;
        mz[i] = vz * c + cz * s;
    }
}

static inline void prepare_spatial_rf_f(
    float rf_re, float rf_im, float dt,
    const float *FAST_RESTRICT tx_r, const float *FAST_RESTRICT tx_i,
    float *FAST_RESTRICT ax, float *FAST_RESTRICT ay,
    float *FAST_RESTRICT c_out, float *FAST_RESTRICT s_out
) {
    float phi_arr[FAST_TILE];
    for (int i = 0; i < FAST_TILE; i++) {
        float er = rf_re * tx_r[i] - rf_im * tx_i[i];
        float ei = rf_re * tx_i[i] + rf_im * tx_r[i];
        float nx = -TWO_PI_F * er * dt;
        float ny = +TWO_PI_F * ei * dt;
        float phi = hypotf(nx, ny);
        phi_arr[i] = phi;
        if (phi == 0.0f) {
            ax[i] = 1.0f;
            ay[i] = 0.0f;
        } else {
            ax[i] = nx / phi;
            ay[i] = ny / phi;
        }
    }
    vec_sincosf(s_out, c_out, phi_arr, FAST_TILE);
}

static inline void rotate_rf_spatial_f(
    const float *FAST_RESTRICT ax, const float *FAST_RESTRICT ay,
    const float *FAST_RESTRICT c_arr, const float *FAST_RESTRICT s_arr,
    float *FAST_RESTRICT mx, float *FAST_RESTRICT my, float *FAST_RESTRICT mz
) {
    for (int i = 0; i < FAST_TILE; i++) {
        float a = ax[i], b = ay[i], c = c_arr[i], s = s_arr[i];
        float vx = mx[i], vy = my[i], vz = mz[i];
        float par = vx * a + vy * b;
        float perp = -vx * b + vy * a;
        float rot = perp * c - vz * s;
        mx[i] = par * a - rot * b;
        my[i] = par * b + rot * a;
        mz[i] = perp * s + vz * c;
    }
}

static inline void emit_adc_tile_f(
    const float *FAST_RESTRICT mx, const float *FAST_RESTRICT my,
    const float *FAST_RESTRICT rw_r, const float *FAST_RESTRICT rw_i,
    int ncoils, int nadc, int adc_idx,
    double *FAST_RESTRICT blk_sr, double *FAST_RESTRICT blk_si
) {
    for (int coil = 0; coil < ncoils; coil++) {
        const float *FAST_RESTRICT wr = rw_r + (size_t)coil * FAST_TILE;
        const float *FAST_RESTRICT wi = rw_i + (size_t)coil * FAST_TILE;
        double sr = 0.0, si = 0.0;
        for (int i = 0; i < FAST_TILE; i++) {
            sr += (double)(mx[i] * wr[i] - my[i] * wi[i]);
            si += (double)(mx[i] * wi[i] + my[i] * wr[i]);
        }
        size_t off = (size_t)coil * (size_t)nadc + (size_t)adc_idx;
        blk_sr[off] += sr;
        blk_si[off] += si;
    }
}

static void run_tile_fp32(
    int64_t first, int valid, int64_t nspins,
    const double *px_in, const double *py_in, const double *pz_in,
    const double *r1_in, const double *r2_in, const double *df_in,
    const double *pd_in, const double *eq_in,
    const double *tx_re_in, const double *tx_im_in, int has_spatial_tx,
    const double *rx_re_in, const double *rx_im_in, int ncoils,
    double *mx_io, double *my_io, double *mz_io,
    const bloch_op_t *ops, int32_t nops,
    const bloch_rf_step_t *rf_steps,
    float *props, float *rw_r, float *rw_i,
    double *blk_sr, double *blk_si, int32_t nadc,
    double *ckpt_mx, double *ckpt_my, double *ckpt_mz
) {
    float x[FAST_TILE], y[FAST_TILE], z[FAST_TILE];
    float r1[FAST_TILE], r2[FAST_TILE], df[FAST_TILE], eq[FAST_TILE];
    float tx_r[FAST_TILE], tx_i[FAST_TILE];
    float mx[FAST_TILE], my[FAST_TILE], mz[FAST_TILE];
    float ang[FAST_TILE], s_arr[FAST_TILE], c_arr[FAST_TILE];
    float arg2[FAST_TILE], e2_arr[FAST_TILE];
    float fr[FAST_TILE], fi[FAST_TILE];
    float rf_ax[FAST_TILE], rf_ay[FAST_TILE], rf_c[FAST_TILE], rf_s[FAST_TILE];

    memset(rw_r, 0, (size_t)ncoils * FAST_TILE * sizeof(float));
    memset(rw_i, 0, (size_t)ncoils * FAST_TILE * sizeof(float));

    for (int i = 0; i < valid; i++) {
        int64_t spin = first + i;
        x[i] = (float)px_in[spin];
        y[i] = (float)py_in[spin];
        z[i] = (float)pz_in[spin];
        r1[i] = (float)r1_in[spin];
        r2[i] = (float)r2_in[spin];
        df[i] = (float)df_in[spin];
        eq[i] = eq_in != NULL ? (float)eq_in[spin] : 1.0f;
        if (has_spatial_tx) {
            tx_r[i] = (float)tx_re_in[spin];
            tx_i[i] = (float)tx_im_in[spin];
        } else {
            tx_r[i] = 1.0f;
            tx_i[i] = 0.0f;
        }
        mx[i] = (float)mx_io[spin];
        my[i] = (float)my_io[spin];
        mz[i] = (float)mz_io[spin];
        double pd_v = pd_in[spin];
        for (int coil = 0; coil < ncoils; coil++) {
            size_t rx_off = (size_t)coil * (size_t)nspins + (size_t)spin;
            rw_r[(size_t)coil * FAST_TILE + i] = (float)(rx_re_in[rx_off] * pd_v);
            rw_i[(size_t)coil * FAST_TILE + i] = (float)(rx_im_in[rx_off] * pd_v);
        }
    }
    for (int i = valid; i < FAST_TILE; i++) {
        x[i] = y[i] = z[i] = r1[i] = r2[i] = df[i] = 0.0f;
        eq[i] = 0.0f;
        tx_r[i] = 1.0f;
        tx_i[i] = 0.0f;
        mx[i] = my[i] = mz[i] = 0.0f;
    }

    for (int32_t k = 0; k < nops; k++) {
        const bloch_op_t *op = &ops[k];
        switch (op->kind) {
        case BLOCH_OP_FREE: {
            float dt = (float)op->dt;
            float gx = (float)op->gx, gy = (float)op->gy, gz = (float)op->gz;
            for (int i = 0; i < FAST_TILE; i++) {
                float freq = gx * x[i] + gy * y[i] + gz * z[i] + df[i];
                float turns = -freq * dt;
                ang[i] = TWO_PI_F * (turns - rintf(turns));
                arg2[i] = -r2[i] * dt;
            }
            vec_sincosf(s_arr, c_arr, ang, FAST_TILE);
            vec_expf(e2_arr, arg2, FAST_TILE);
            for (int i = 0; i < FAST_TILE; i++) {
                float cr = e2_arr[i] * c_arr[i];
                float ci = e2_arr[i] * s_arr[i];
                float nx = mx[i] * cr - my[i] * ci;
                float ny = mx[i] * ci + my[i] * cr;
                mx[i] = nx;
                my[i] = ny;
                float om_e1 = one_minus_exp_negf(r1[i] * dt);
                mz[i] = mz[i] * (1.0f - om_e1) + eq[i] * om_e1;
            }
            break;
        }
        case BLOCH_OP_READOUT_TRAIN: {
            float dt = (float)op->dt;
            float gx = (float)op->gx, gy = (float)op->gy, gz = (float)op->gz;
            int count = op->count;
            int adc_base = op->arg0;
            for (int i = 0; i < FAST_TILE; i++) {
                float freq = gx * x[i] + gy * y[i] + gz * z[i] + df[i];
                float turns = -freq * dt;
                ang[i] = TWO_PI_F * (turns - rintf(turns));
                arg2[i] = -r2[i] * dt;
            }
            vec_sincosf(s_arr, c_arr, ang, FAST_TILE);
            vec_expf(e2_arr, arg2, FAST_TILE);
            for (int i = 0; i < FAST_TILE; i++) {
                fr[i] = e2_arr[i] * c_arr[i];
                fi[i] = e2_arr[i] * s_arr[i];
            }
            for (int j = 0; j < count; j++) {
                for (int i = 0; i < FAST_TILE; i++) {
                    float nx = mx[i] * fr[i] - my[i] * fi[i];
                    float ny = mx[i] * fi[i] + my[i] * fr[i];
                    mx[i] = nx;
                    my[i] = ny;
                }
                emit_adc_tile_f(mx, my, rw_r, rw_i, ncoils, nadc, adc_base + j, blk_sr, blk_si);
            }
            float tot_dt = dt * (float)count;
            for (int i = 0; i < FAST_TILE; i++) {
                float om_e1 = one_minus_exp_negf(r1[i] * tot_dt);
                mz[i] = mz[i] * (1.0f - om_e1) + eq[i] * om_e1;
            }
            break;
        }
        case BLOCH_OP_RF_BLOCK: {
            int base = op->arg0;
            int count = op->count;
            for (int j = 0; j < count; j++) {
                const bloch_rf_step_t *st = &rf_steps[base + j];
                float dt = (float)st->dt;
                float h = 0.5f * dt;
                float gx = (float)st->gx, gy = (float)st->gy, gz = (float)st->gz;
                for (int i = 0; i < FAST_TILE; i++) {
                    float freq = gx * x[i] + gy * y[i] + gz * z[i] + df[i];
                    float turns = -freq * h;
                    ang[i] = TWO_PI_F * (turns - rintf(turns));
                    arg2[i] = -r2[i] * h;
                }
                vec_sincosf(s_arr, c_arr, ang, FAST_TILE);
                vec_expf(e2_arr, arg2, FAST_TILE);
                for (int i = 0; i < FAST_TILE; i++) {
                    fr[i] = e2_arr[i] * c_arr[i];
                    fi[i] = e2_arr[i] * s_arr[i];
                    float om_e1 = one_minus_exp_negf(r1[i] * h);
                    float nx = mx[i] * fr[i] - my[i] * fi[i];
                    float ny = mx[i] * fi[i] + my[i] * fr[i];
                    mx[i] = nx;
                    my[i] = ny;
                    mz[i] = mz[i] * (1.0f - om_e1) + eq[i] * om_e1;
                }
                if (has_spatial_tx) {
                    prepare_spatial_rf_f((float)st->rf_re, (float)st->rf_im, dt,
                                         tx_r, tx_i, rf_ax, rf_ay, rf_c, rf_s);
                    rotate_rf_spatial_f(rf_ax, rf_ay, rf_c, rf_s, mx, my, mz);
                } else {
                    rotate_rf_const_f(-TWO_PI_F * (float)st->rf_re * dt,
                                      +TWO_PI_F * (float)st->rf_im * dt,
                                      mx, my, mz);
                }
                for (int i = 0; i < FAST_TILE; i++) {
                    float om_e1 = one_minus_exp_negf(r1[i] * h);
                    float nx = mx[i] * fr[i] - my[i] * fi[i];
                    float ny = mx[i] * fi[i] + my[i] * fr[i];
                    mx[i] = nx;
                    my[i] = ny;
                    mz[i] = mz[i] * (1.0f - om_e1) + eq[i] * om_e1;
                }
            }
            break;
        }
        case BLOCH_OP_CRUSH: {
            memset(mx, 0, sizeof(mx));
            memset(my, 0, sizeof(my));
            break;
        }
        case BLOCH_OP_RF_PROP_BUILD: {
            int base = op->arg0;
            int count = op->count;
            int slot = op->arg1;
            float *P = props + (size_t)slot * 12u * FAST_TILE;
            float *cols[4][3] = {
                {P + 0*FAST_TILE, P + 1*FAST_TILE, P + 2*FAST_TILE},
                {P + 3*FAST_TILE, P + 4*FAST_TILE, P + 5*FAST_TILE},
                {P + 6*FAST_TILE, P + 7*FAST_TILE, P + 8*FAST_TILE},
                {P + 9*FAST_TILE, P + 10*FAST_TILE, P + 11*FAST_TILE}
            };
            memset(P, 0, 12u * FAST_TILE * sizeof(float));
            for (int i = 0; i < FAST_TILE; i++) {
                cols[0][0][i] = 1.0f;
                cols[1][1][i] = 1.0f;
                cols[2][2][i] = 1.0f;
            }
            for (int j = 0; j < count; j++) {
                const bloch_rf_step_t *st = &rf_steps[base + j];
                float dt = (float)st->dt;
                float h = 0.5f * dt;
                float gx = (float)st->gx, gy = (float)st->gy, gz = (float)st->gz;
                float om_e1_arr[FAST_TILE];
                for (int i = 0; i < FAST_TILE; i++) {
                    float freq = gx * x[i] + gy * y[i] + gz * z[i] + df[i];
                    float turns = -freq * h;
                    ang[i] = TWO_PI_F * (turns - rintf(turns));
                    arg2[i] = -r2[i] * h;
                    om_e1_arr[i] = one_minus_exp_negf(r1[i] * h);
                }
                vec_sincosf(s_arr, c_arr, ang, FAST_TILE);
                vec_expf(e2_arr, arg2, FAST_TILE);
                for (int i = 0; i < FAST_TILE; i++) {
                    fr[i] = e2_arr[i] * c_arr[i];
                    fi[i] = e2_arr[i] * s_arr[i];
                }
                if (has_spatial_tx) {
                    prepare_spatial_rf_f((float)st->rf_re, (float)st->rf_im, dt,
                                         tx_r, tx_i, rf_ax, rf_ay, rf_c, rf_s);
                }
                float rotx = -TWO_PI_F * (float)st->rf_re * dt;
                float roty = +TWO_PI_F * (float)st->rf_im * dt;
                for (int col = 0; col < 4; col++) {
                    float *cx = cols[col][0], *cy = cols[col][1], *cz = cols[col][2];
                    int add_rec = (col == 3);
                    for (int i = 0; i < FAST_TILE; i++) {
                        float nx = cx[i] * fr[i] - cy[i] * fi[i];
                        float ny = cx[i] * fi[i] + cy[i] * fr[i];
                        cx[i] = nx;
                        cy[i] = ny;
                        float e1 = 1.0f - om_e1_arr[i];
                        cz[i] = add_rec ? (cz[i] * e1 + eq[i] * om_e1_arr[i]) : (cz[i] * e1);
                    }
                    if (has_spatial_tx) {
                        rotate_rf_spatial_f(rf_ax, rf_ay, rf_c, rf_s, cx, cy, cz);
                    } else {
                        rotate_rf_const_f(rotx, roty, cx, cy, cz);
                    }
                    for (int i = 0; i < FAST_TILE; i++) {
                        float nx = cx[i] * fr[i] - cy[i] * fi[i];
                        float ny = cx[i] * fi[i] + cy[i] * fr[i];
                        cx[i] = nx;
                        cy[i] = ny;
                        float e1 = 1.0f - om_e1_arr[i];
                        cz[i] = add_rec ? (cz[i] * e1 + eq[i] * om_e1_arr[i]) : (cz[i] * e1);
                    }
                }
            }
            break;
        }
        case BLOCH_OP_RF_PROP_APPLY: {
            int slot = op->arg1;
            float cp = (float)op->p0, sp = (float)op->p1;
            const float *P = props + (size_t)slot * 12u * FAST_TILE;
            for (int i = 0; i < FAST_TILE; i++) {
                float ix = mx[i] * cp + my[i] * sp;
                float iy = -mx[i] * sp + my[i] * cp;
                float iz = mz[i];
                float ox = P[0*FAST_TILE+i]*ix + P[3*FAST_TILE+i]*iy + P[6*FAST_TILE+i]*iz + P[9*FAST_TILE+i];
                float oy = P[1*FAST_TILE+i]*ix + P[4*FAST_TILE+i]*iy + P[7*FAST_TILE+i]*iz + P[10*FAST_TILE+i];
                float oz = P[2*FAST_TILE+i]*ix + P[5*FAST_TILE+i]*iy + P[8*FAST_TILE+i]*iz + P[11*FAST_TILE+i];
                mx[i] = ox * cp - oy * sp;
                my[i] = ox * sp + oy * cp;
                mz[i] = oz;
            }
            break;
        }
        case BLOCH_OP_ADC: {
            emit_adc_tile_f(mx, my, rw_r, rw_i, ncoils, nadc, op->arg0, blk_sr, blk_si);
            break;
        }
        case BLOCH_OP_CHECKPOINT: {
            size_t base = (size_t)op->arg0 * (size_t)nspins + (size_t)first;
            for (int i = 0; i < valid; i++) {
                ckpt_mx[base + i] = (double)mx[i];
                ckpt_my[base + i] = (double)my[i];
                ckpt_mz[base + i] = (double)mz[i];
            }
            break;
        }
        default:
            break;
        }
    }

    for (int i = 0; i < valid; i++) {
        int64_t spin = first + i;
        mx_io[spin] = (double)mx[i];
        my_io[spin] = (double)my[i];
        mz_io[spin] = (double)mz[i];
    }
}

/* =========================================================================
 * FP64 tile helpers (used for BLOCH_PREC_MIXED_DS on CPU -> ~1e-13 accuracy!)
 * ========================================================================= */
static inline void rotate_rf_const_d(
    double rotx, double roty,
    double *FAST_RESTRICT mx, double *FAST_RESTRICT my, double *FAST_RESTRICT mz
) {
    double phi = hypot(rotx, roty);
    if (phi == 0.0) return;
    double ax = rotx / phi;
    double ay = roty / phi;
    double c = cos(phi);
    double s = sin(phi);
    double omc = 1.0 - c;
    for (int i = 0; i < FAST_TILE; i++) {
        double vx = mx[i], vy = my[i], vz = mz[i];
        double proj = vx * ax + vy * ay;
        double cx = ay * vz;
        double cy = -ax * vz;
        double cz = ax * vy - ay * vx;
        mx[i] = vx * c + cx * s + (proj * ax) * omc;
        my[i] = vy * c + cy * s + (proj * ay) * omc;
        mz[i] = vz * c + cz * s;
    }
}

static inline void prepare_spatial_rf_d(
    double rf_re, double rf_im, double dt,
    const double *FAST_RESTRICT tx_r, const double *FAST_RESTRICT tx_i,
    double *FAST_RESTRICT ax, double *FAST_RESTRICT ay,
    double *FAST_RESTRICT c_out, double *FAST_RESTRICT s_out
) {
    double phi_arr[FAST_TILE];
    for (int i = 0; i < FAST_TILE; i++) {
        double er = rf_re * tx_r[i] - rf_im * tx_i[i];
        double ei = rf_re * tx_i[i] + rf_im * tx_r[i];
        double nx = -TWO_PI_D * er * dt;
        double ny = +TWO_PI_D * ei * dt;
        double phi = hypot(nx, ny);
        phi_arr[i] = phi;
        if (phi == 0.0) {
            ax[i] = 1.0;
            ay[i] = 0.0;
        } else {
            ax[i] = nx / phi;
            ay[i] = ny / phi;
        }
    }
    vec_sincosd(s_out, c_out, phi_arr, FAST_TILE);
}

static inline void rotate_rf_spatial_d(
    const double *FAST_RESTRICT ax, const double *FAST_RESTRICT ay,
    const double *FAST_RESTRICT c_arr, const double *FAST_RESTRICT s_arr,
    double *FAST_RESTRICT mx, double *FAST_RESTRICT my, double *FAST_RESTRICT mz
) {
    for (int i = 0; i < FAST_TILE; i++) {
        double a = ax[i], b = ay[i], c = c_arr[i], s = s_arr[i];
        double vx = mx[i], vy = my[i], vz = mz[i];
        double par = vx * a + vy * b;
        double perp = -vx * b + vy * a;
        double rot = perp * c - vz * s;
        mx[i] = par * a - rot * b;
        my[i] = par * b + rot * a;
        mz[i] = perp * s + vz * c;
    }
}

static inline void emit_adc_tile_d(
    const double *FAST_RESTRICT mx, const double *FAST_RESTRICT my,
    const double *FAST_RESTRICT rw_r, const double *FAST_RESTRICT rw_i,
    int ncoils, int nadc, int adc_idx,
    double *FAST_RESTRICT blk_sr, double *FAST_RESTRICT blk_si
) {
    for (int coil = 0; coil < ncoils; coil++) {
        const double *FAST_RESTRICT wr = rw_r + (size_t)coil * FAST_TILE;
        const double *FAST_RESTRICT wi = rw_i + (size_t)coil * FAST_TILE;
        double sr = 0.0, si = 0.0;
        for (int i = 0; i < FAST_TILE; i++) {
            sr += mx[i] * wr[i] - my[i] * wi[i];
            si += mx[i] * wi[i] + my[i] * wr[i];
        }
        size_t off = (size_t)coil * (size_t)nadc + (size_t)adc_idx;
        blk_sr[off] += sr;
        blk_si[off] += si;
    }
}

static void run_tile_fp64(
    int64_t first, int valid, int64_t nspins,
    const double *px_in, const double *py_in, const double *pz_in,
    const double *r1_in, const double *r2_in, const double *df_in,
    const double *pd_in, const double *eq_in,
    const double *tx_re_in, const double *tx_im_in, int has_spatial_tx,
    const double *rx_re_in, const double *rx_im_in, int ncoils,
    double *mx_io, double *my_io, double *mz_io,
    const bloch_op_t *ops, int32_t nops,
    const bloch_rf_step_t *rf_steps,
    double *props, double *rw_r, double *rw_i,
    double *blk_sr, double *blk_si, int32_t nadc,
    double *ckpt_mx, double *ckpt_my, double *ckpt_mz
) {
    double x[FAST_TILE], y[FAST_TILE], z[FAST_TILE];
    double r1[FAST_TILE], r2[FAST_TILE], df[FAST_TILE], eq[FAST_TILE];
    double tx_r[FAST_TILE], tx_i[FAST_TILE];
    double mx[FAST_TILE], my[FAST_TILE], mz[FAST_TILE];
    double ang[FAST_TILE], s_arr[FAST_TILE], c_arr[FAST_TILE];
    double arg2[FAST_TILE], e2_arr[FAST_TILE];
    double fr[FAST_TILE], fi[FAST_TILE];
    double rf_ax[FAST_TILE], rf_ay[FAST_TILE], rf_c[FAST_TILE], rf_s[FAST_TILE];

    memset(rw_r, 0, (size_t)ncoils * FAST_TILE * sizeof(double));
    memset(rw_i, 0, (size_t)ncoils * FAST_TILE * sizeof(double));

    for (int i = 0; i < valid; i++) {
        int64_t spin = first + i;
        x[i] = px_in[spin];
        y[i] = py_in[spin];
        z[i] = pz_in[spin];
        r1[i] = r1_in[spin];
        r2[i] = r2_in[spin];
        df[i] = df_in[spin];
        eq[i] = eq_in != NULL ? eq_in[spin] : 1.0;
        if (has_spatial_tx) {
            tx_r[i] = tx_re_in[spin];
            tx_i[i] = tx_im_in[spin];
        } else {
            tx_r[i] = 1.0;
            tx_i[i] = 0.0;
        }
        mx[i] = mx_io[spin];
        my[i] = my_io[spin];
        mz[i] = mz_io[spin];
        double pd_v = pd_in[spin];
        for (int coil = 0; coil < ncoils; coil++) {
            size_t rx_off = (size_t)coil * (size_t)nspins + (size_t)spin;
            rw_r[(size_t)coil * FAST_TILE + i] = rx_re_in[rx_off] * pd_v;
            rw_i[(size_t)coil * FAST_TILE + i] = rx_im_in[rx_off] * pd_v;
        }
    }
    for (int i = valid; i < FAST_TILE; i++) {
        x[i] = y[i] = z[i] = r1[i] = r2[i] = df[i] = 0.0;
        eq[i] = 0.0;
        tx_r[i] = 1.0;
        tx_i[i] = 0.0;
        mx[i] = my[i] = mz[i] = 0.0;
    }

    for (int32_t k = 0; k < nops; k++) {
        const bloch_op_t *op = &ops[k];
        switch (op->kind) {
        case BLOCH_OP_FREE: {
            double dt = op->dt;
            double gx = op->gx, gy = op->gy, gz = op->gz;
            for (int i = 0; i < FAST_TILE; i++) {
                double freq = gx * x[i] + gy * y[i] + gz * z[i] + df[i];
                double turns = -freq * dt;
                ang[i] = TWO_PI_D * (turns - rint(turns));
                arg2[i] = -r2[i] * dt;
            }
            vec_sincosd(s_arr, c_arr, ang, FAST_TILE);
            vec_expd(e2_arr, arg2, FAST_TILE);
            for (int i = 0; i < FAST_TILE; i++) {
                double cr = e2_arr[i] * c_arr[i];
                double ci = e2_arr[i] * s_arr[i];
                double nx = mx[i] * cr - my[i] * ci;
                double ny = mx[i] * ci + my[i] * cr;
                mx[i] = nx;
                my[i] = ny;
                double om_e1 = one_minus_exp_negd(r1[i] * dt);
                mz[i] = mz[i] * (1.0 - om_e1) + eq[i] * om_e1;
            }
            break;
        }
        case BLOCH_OP_READOUT_TRAIN: {
            double dt = op->dt;
            double gx = op->gx, gy = op->gy, gz = op->gz;
            int count = op->count;
            int adc_base = op->arg0;
            for (int i = 0; i < FAST_TILE; i++) {
                double freq = gx * x[i] + gy * y[i] + gz * z[i] + df[i];
                double turns = -freq * dt;
                ang[i] = TWO_PI_D * (turns - rint(turns));
                arg2[i] = -r2[i] * dt;
            }
            vec_sincosd(s_arr, c_arr, ang, FAST_TILE);
            vec_expd(e2_arr, arg2, FAST_TILE);
            for (int i = 0; i < FAST_TILE; i++) {
                fr[i] = e2_arr[i] * c_arr[i];
                fi[i] = e2_arr[i] * s_arr[i];
            }
            for (int j = 0; j < count; j++) {
                for (int i = 0; i < FAST_TILE; i++) {
                    double nx = mx[i] * fr[i] - my[i] * fi[i];
                    double ny = mx[i] * fi[i] + my[i] * fr[i];
                    mx[i] = nx;
                    my[i] = ny;
                }
                emit_adc_tile_d(mx, my, rw_r, rw_i, ncoils, nadc, adc_base + j, blk_sr, blk_si);
            }
            double tot_dt = dt * (double)count;
            for (int i = 0; i < FAST_TILE; i++) {
                double om_e1 = one_minus_exp_negd(r1[i] * tot_dt);
                mz[i] = mz[i] * (1.0 - om_e1) + eq[i] * om_e1;
            }
            break;
        }
        case BLOCH_OP_RF_BLOCK: {
            int base = op->arg0;
            int count = op->count;
            for (int j = 0; j < count; j++) {
                const bloch_rf_step_t *st = &rf_steps[base + j];
                double dt = st->dt;
                double h = 0.5 * dt;
                double gx = st->gx, gy = st->gy, gz = st->gz;
                for (int i = 0; i < FAST_TILE; i++) {
                    double freq = gx * x[i] + gy * y[i] + gz * z[i] + df[i];
                    double turns = -freq * h;
                    ang[i] = TWO_PI_D * (turns - rint(turns));
                    arg2[i] = -r2[i] * h;
                }
                vec_sincosd(s_arr, c_arr, ang, FAST_TILE);
                vec_expd(e2_arr, arg2, FAST_TILE);
                for (int i = 0; i < FAST_TILE; i++) {
                    fr[i] = e2_arr[i] * c_arr[i];
                    fi[i] = e2_arr[i] * s_arr[i];
                    double om_e1 = one_minus_exp_negd(r1[i] * h);
                    double nx = mx[i] * fr[i] - my[i] * fi[i];
                    double ny = mx[i] * fi[i] + my[i] * fr[i];
                    mx[i] = nx;
                    my[i] = ny;
                    mz[i] = mz[i] * (1.0 - om_e1) + eq[i] * om_e1;
                }
                if (has_spatial_tx) {
                    prepare_spatial_rf_d(st->rf_re, st->rf_im, dt,
                                         tx_r, tx_i, rf_ax, rf_ay, rf_c, rf_s);
                    rotate_rf_spatial_d(rf_ax, rf_ay, rf_c, rf_s, mx, my, mz);
                } else {
                    rotate_rf_const_d(-TWO_PI_D * st->rf_re * dt,
                                      +TWO_PI_D * st->rf_im * dt,
                                      mx, my, mz);
                }
                for (int i = 0; i < FAST_TILE; i++) {
                    double om_e1 = one_minus_exp_negd(r1[i] * h);
                    double nx = mx[i] * fr[i] - my[i] * fi[i];
                    double ny = mx[i] * fi[i] + my[i] * fr[i];
                    mx[i] = nx;
                    my[i] = ny;
                    mz[i] = mz[i] * (1.0 - om_e1) + eq[i] * om_e1;
                }
            }
            break;
        }
        case BLOCH_OP_CRUSH: {
            memset(mx, 0, sizeof(mx));
            memset(my, 0, sizeof(my));
            break;
        }
        case BLOCH_OP_RF_PROP_BUILD: {
            int base = op->arg0;
            int count = op->count;
            int slot = op->arg1;
            double *P = props + (size_t)slot * 12u * FAST_TILE;
            double *cols[4][3] = {
                {P + 0*FAST_TILE, P + 1*FAST_TILE, P + 2*FAST_TILE},
                {P + 3*FAST_TILE, P + 4*FAST_TILE, P + 5*FAST_TILE},
                {P + 6*FAST_TILE, P + 7*FAST_TILE, P + 8*FAST_TILE},
                {P + 9*FAST_TILE, P + 10*FAST_TILE, P + 11*FAST_TILE}
            };
            memset(P, 0, 12u * FAST_TILE * sizeof(double));
            for (int i = 0; i < FAST_TILE; i++) {
                cols[0][0][i] = 1.0;
                cols[1][1][i] = 1.0;
                cols[2][2][i] = 1.0;
            }
            for (int j = 0; j < count; j++) {
                const bloch_rf_step_t *st = &rf_steps[base + j];
                double dt = st->dt;
                double h = 0.5 * dt;
                double gx = st->gx, gy = st->gy, gz = st->gz;
                double om_e1_arr[FAST_TILE];
                for (int i = 0; i < FAST_TILE; i++) {
                    double freq = gx * x[i] + gy * y[i] + gz * z[i] + df[i];
                    double turns = -freq * h;
                    ang[i] = TWO_PI_D * (turns - rint(turns));
                    arg2[i] = -r2[i] * h;
                    om_e1_arr[i] = one_minus_exp_negd(r1[i] * h);
                }
                vec_sincosd(s_arr, c_arr, ang, FAST_TILE);
                vec_expd(e2_arr, arg2, FAST_TILE);
                for (int i = 0; i < FAST_TILE; i++) {
                    fr[i] = e2_arr[i] * c_arr[i];
                    fi[i] = e2_arr[i] * s_arr[i];
                }
                if (has_spatial_tx) {
                    prepare_spatial_rf_d(st->rf_re, st->rf_im, dt,
                                         tx_r, tx_i, rf_ax, rf_ay, rf_c, rf_s);
                }
                double rotx = -TWO_PI_D * st->rf_re * dt;
                double roty = +TWO_PI_D * st->rf_im * dt;
                for (int col = 0; col < 4; col++) {
                    double *cx = cols[col][0], *cy = cols[col][1], *cz = cols[col][2];
                    int add_rec = (col == 3);
                    for (int i = 0; i < FAST_TILE; i++) {
                        double nx = cx[i] * fr[i] - cy[i] * fi[i];
                        double ny = cx[i] * fi[i] + cy[i] * fr[i];
                        cx[i] = nx;
                        cy[i] = ny;
                        double e1 = 1.0 - om_e1_arr[i];
                        cz[i] = add_rec ? (cz[i] * e1 + eq[i] * om_e1_arr[i]) : (cz[i] * e1);
                    }
                    if (has_spatial_tx) {
                        rotate_rf_spatial_d(rf_ax, rf_ay, rf_c, rf_s, cx, cy, cz);
                    } else {
                        rotate_rf_const_d(rotx, roty, cx, cy, cz);
                    }
                    for (int i = 0; i < FAST_TILE; i++) {
                        double nx = cx[i] * fr[i] - cy[i] * fi[i];
                        double ny = cx[i] * fi[i] + cy[i] * fr[i];
                        cx[i] = nx;
                        cy[i] = ny;
                        double e1 = 1.0 - om_e1_arr[i];
                        cz[i] = add_rec ? (cz[i] * e1 + eq[i] * om_e1_arr[i]) : (cz[i] * e1);
                    }
                }
            }
            break;
        }
        case BLOCH_OP_RF_PROP_APPLY: {
            int slot = op->arg1;
            double cp = op->p0, sp = op->p1;
            const double *P = props + (size_t)slot * 12u * FAST_TILE;
            for (int i = 0; i < FAST_TILE; i++) {
                double ix = mx[i] * cp + my[i] * sp;
                double iy = -mx[i] * sp + my[i] * cp;
                double iz = mz[i];
                double ox = P[0*FAST_TILE+i]*ix + P[3*FAST_TILE+i]*iy + P[6*FAST_TILE+i]*iz + P[9*FAST_TILE+i];
                double oy = P[1*FAST_TILE+i]*ix + P[4*FAST_TILE+i]*iy + P[7*FAST_TILE+i]*iz + P[10*FAST_TILE+i];
                double oz = P[2*FAST_TILE+i]*ix + P[5*FAST_TILE+i]*iy + P[8*FAST_TILE+i]*iz + P[11*FAST_TILE+i];
                mx[i] = ox * cp - oy * sp;
                my[i] = ox * sp + oy * cp;
                mz[i] = oz;
            }
            break;
        }
        case BLOCH_OP_ADC: {
            emit_adc_tile_d(mx, my, rw_r, rw_i, ncoils, nadc, op->arg0, blk_sr, blk_si);
            break;
        }
        case BLOCH_OP_CHECKPOINT: {
            size_t base = (size_t)op->arg0 * (size_t)nspins + (size_t)first;
            for (int i = 0; i < valid; i++) {
                ckpt_mx[base + i] = mx[i];
                ckpt_my[base + i] = my[i];
                ckpt_mz[base + i] = mz[i];
            }
            break;
        }
        default:
            break;
        }
    }

    for (int i = 0; i < valid; i++) {
        int64_t spin = first + i;
        mx_io[spin] = mx[i];
        my_io[spin] = my[i];
        mz_io[spin] = mz[i];
    }
}

/* =========================================================================
 * Public C Entry Point
 * ========================================================================= */
int bloch_fast_cpu_run(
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
    int32_t num_threads
) {
    (void)nrf_steps;
    (void)ncheckpoints;
    if (nspins < 0 || nops < 0 || nadc < 0 || ncoils < 1 || n_prop_slots < 0) {
        return -1;
    }
    if (nadc > 0) {
        size_t total_sig = (size_t)ncoils * (size_t)nadc;
        memset(sig_re, 0, total_sig * sizeof(double));
        memset(sig_im, 0, total_sig * sizeof(double));
    }
    if (nspins == 0 || nops == 0) {
        return 0;
    }

    int64_t ntiles = (nspins + FAST_TILE - 1) / FAST_TILE;
    int n_blocks = (int)(ntiles < FAST_WORK_BLOCKS ? ntiles : FAST_WORK_BLOCKS);
    int n_threads = num_threads > 0 ? num_threads : 1;
#ifndef _OPENMP
    n_threads = 1;
#endif
    if (n_threads > n_blocks) {
        n_threads = n_blocks;
    }

    size_t sig_per_block = (size_t)ncoils * (size_t)(nadc > 0 ? nadc : 1);
    double *blk_sr = NULL;
    double *blk_si = NULL;
    if (nadc > 0) {
        blk_sr = (double *)calloc((size_t)n_blocks * sig_per_block, sizeof(double));
        blk_si = (double *)calloc((size_t)n_blocks * sig_per_block, sizeof(double));
        if (blk_sr == NULL || blk_si == NULL) {
            free(blk_sr);
            free(blk_si);
            return -2;
        }
    }

    size_t prop_elems = (size_t)(n_prop_slots > 0 ? n_prop_slots : 1) * 12u * FAST_TILE;
    size_t rw_elems = (size_t)ncoils * FAST_TILE;
    int alloc_error = 0;

#ifdef _OPENMP
#pragma omp parallel num_threads(n_threads)
#endif
    {
        void *props_buf = NULL;
        void *rw_r_buf = NULL;
        void *rw_i_buf = NULL;
        if (precision_mode == BLOCH_PREC_MIXED_DS) {
            props_buf = malloc(prop_elems * sizeof(double));
            rw_r_buf = malloc(rw_elems * sizeof(double));
            rw_i_buf = malloc(rw_elems * sizeof(double));
        } else {
            props_buf = malloc(prop_elems * sizeof(float));
            rw_r_buf = malloc(rw_elems * sizeof(float));
            rw_i_buf = malloc(rw_elems * sizeof(float));
        }

        if (props_buf == NULL || rw_r_buf == NULL || rw_i_buf == NULL) {
#ifdef _OPENMP
#pragma omp atomic
#endif
            alloc_error += 1;
        } else {
            int blk;
#ifdef _OPENMP
#pragma omp for schedule(dynamic, 1)
#endif
            for (blk = 0; blk < n_blocks; blk++) {
                int64_t t_start = (int64_t)blk * ntiles / n_blocks;
                int64_t t_end = (int64_t)(blk + 1) * ntiles / n_blocks;
                double *sr = nadc > 0 ? blk_sr + (size_t)blk * sig_per_block : NULL;
                double *si = nadc > 0 ? blk_si + (size_t)blk * sig_per_block : NULL;
                for (int64_t tile = t_start; tile < t_end; tile++) {
                    int64_t first = tile * FAST_TILE;
                    int64_t rem = nspins - first;
                    int valid = (int)(rem < FAST_TILE ? rem : FAST_TILE);
                    if (precision_mode == BLOCH_PREC_MIXED_DS) {
                        run_tile_fp64(
                            first, valid, nspins,
                            px, py, pz, r1, r2, df, pd, eq_mz,
                            tx_re, tx_im, has_spatial_tx,
                            rx_re, rx_im, ncoils,
                            mx, my, mz,
                            ops, nops, rf_steps,
                            (double *)props_buf, (double *)rw_r_buf, (double *)rw_i_buf,
                            sr, si, nadc, ckpt_mx, ckpt_my, ckpt_mz
                        );
                    } else {
                        run_tile_fp32(
                            first, valid, nspins,
                            px, py, pz, r1, r2, df, pd, eq_mz,
                            tx_re, tx_im, has_spatial_tx,
                            rx_re, rx_im, ncoils,
                            mx, my, mz,
                            ops, nops, rf_steps,
                            (float *)props_buf, (float *)rw_r_buf, (float *)rw_i_buf,
                            sr, si, nadc, ckpt_mx, ckpt_my, ckpt_mz
                        );
                    }
                }
            }
        }
        free(props_buf);
        free(rw_r_buf);
        free(rw_i_buf);
    }

    if (alloc_error > 0) {
        free(blk_sr);
        free(blk_si);
        return -2;
    }

    if (nadc > 0) {
        /* Deterministic fixed-order reduction + receiver demodulation */
        for (int coil = 0; coil < ncoils; coil++) {
            size_t coil_off = (size_t)coil * (size_t)nadc;
            for (int32_t a = 0; a < nadc; a++) {
                double sr = 0.0, si = 0.0;
                for (int blk = 0; blk < n_blocks; blk++) {
                    size_t idx = (size_t)blk * sig_per_block + coil_off + (size_t)a;
                    sr += blk_sr[idx];
                    si += blk_si[idx];
                }
                double dr = adc_demod_re[a];
                double di = adc_demod_im[a];
                sig_re[coil_off + (size_t)a] = sr * dr - si * di;
                sig_im[coil_off + (size_t)a] = sr * di + si * dr;
            }
        }
    }

    free(blk_sr);
    free(blk_si);
    return 0;
}
