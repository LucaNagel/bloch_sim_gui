/* bloch_moving_cpu.c - Strict Float64 OpenMP reference executor for Lagrangian
 * moving-spin Bloch simulations (flow, perfusion, breathing, Brownian diffusion).
 *
 * Uses exact bit-compatible Philox-4x32-10 PRNG matching bloch_moving_metal.m,
 * RK2 midpoint advection, exact correlated Wiener-integral gradient phase for
 * Brownian diffusion, vascular-graph centerline advection with capillary
 * extravasation and multi-pool kinetic conversion, and deterministic thread-
 * block ADC reduction.
 */
#include "bloch_moving.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

#ifdef _OPENMP
#include <omp.h>
#endif

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

#define TWO_PI (2.0 * M_PI)

/* =========================================================================
 * Philox-4x32-10 counter-based stateless PRNG (bit-identical to MSL kernel)
 * ========================================================================= */
typedef struct {
    uint32_t v[4];
} u4_t;

static inline u4_t philox4x32_10(
    uint32_t c0, uint32_t c1, uint32_t c2, uint32_t c3,
    uint32_t k0, uint32_t k1
) {
    const uint32_t M0 = 0xD2511F53u;
    const uint32_t M1 = 0xCD9E8D57u;
    const uint32_t W0 = 0x9E3779B9u;
    const uint32_t W1 = 0xBB67AE85u;

    for (int r = 0; r < 10; r++) {
        uint64_t p0 = (uint64_t)M0 * (uint64_t)c0;
        uint64_t p1 = (uint64_t)M1 * (uint64_t)c2;
        uint32_t lo0 = (uint32_t)p0;
        uint32_t hi0 = (uint32_t)(p0 >> 32);
        uint32_t lo1 = (uint32_t)p1;
        uint32_t hi1 = (uint32_t)(p1 >> 32);
        c0 = hi1 ^ c1 ^ k0;
        c1 = lo1;
        c2 = hi0 ^ c3 ^ k1;
        c3 = lo0;
        k0 += W0;
        k1 += W1;
    }
    u4_t out;
    out.v[0] = c0;
    out.v[1] = c1;
    out.v[2] = c2;
    out.v[3] = c3;
    return out;
}

static inline double u32_to_uniform(uint32_t u) {
    /* Maps to (0, 1), never 0 so log(u) is always finite. */
    return ((double)u + 0.5) * 2.3283064365386962890625e-10;
}

static inline void box_muller(uint32_t u0, uint32_t u1, double *z0, double *z1) {
    double a = u32_to_uniform(u0);
    double b = u32_to_uniform(u1);
    double r = sqrt(-2.0 * log(a));
    double ang = TWO_PI * b;
    *z0 = r * cos(ang);
    *z1 = r * sin(ang);
}

/* =========================================================================
 * Cancellation-free relaxation & conversion helpers
 * ========================================================================= */
static inline double one_minus_exp_neg(double x) {
    if (fabs(x) < 1e-4) {
        return x * (1.0 - x * (0.5 - x * ((1.0 / 6.0) - x * (1.0 / 24.0))));
    }
    return -expm1(-x);
}

static inline double phi1_pos(double x) {
    if (fabs(x) < 1e-4) {
        return 1.0 - x * (0.5 - x * ((1.0 / 6.0) - x * ((1.0 / 24.0) - x * (1.0 / 120.0))));
    }
    return -expm1(-x) / x;
}

static inline void sincos_turns(double turns, double *s, double *c) {
    double frac = turns - nearbyint(turns);
    double ang = TWO_PI * frac;
    *s = sin(ang);
    *c = cos(ang);
}

/* =========================================================================
 * 3D Field Grid Sampling (trilinear for smooth fields, nearest for discrete)
 * ========================================================================= */
static inline void world_to_ijk(
    const bloch_moving_grid_t *g,
    double x, double y, double z,
    double *fi, double *fj, double *fk
) {
    const double *A = g->inv_affine;
    *fi = A[0] * x + A[1] * y + A[2] * z + A[3];
    *fj = A[4] * x + A[5] * y + A[6] * z + A[7];
    *fk = A[8] * x + A[9] * y + A[10] * z + A[11];
}

static inline int32_t clamp_i32(int32_t v, int32_t lo, int32_t hi) {
    return v < lo ? lo : (v > hi ? hi : v);
}

static inline size_t grid_nearest_idx(
    const bloch_moving_grid_t *g,
    double x, double y, double z,
    int *inside_out
) {
    double fi, fj, fk;
    world_to_ijk(g, x, y, z, &fi, &fj, &fk);
    if (inside_out != NULL) {
        *inside_out = (fi >= -0.5 && fi < (double)g->nx - 0.5 &&
                       fj >= -0.5 && fj < (double)g->ny - 0.5 &&
                       fk >= -0.5 && fk < (double)g->nz - 0.5) ? 1 : 0;
    }
    int32_t ii = clamp_i32((int32_t)floor(fi + 0.5), 0, g->nx - 1);
    int32_t jj = clamp_i32((int32_t)floor(fj + 0.5), 0, g->ny - 1);
    int32_t kk = clamp_i32((int32_t)floor(fk + 0.5), 0, g->nz - 1);
    return ((size_t)ii * (size_t)g->ny + (size_t)jj) * (size_t)g->nz + (size_t)kk;
}

static inline double sample_grid_trilinear(
    const bloch_moving_grid_t *g,
    const double *arr,
    double x, double y, double z
) {
    double fi, fj, fk;
    world_to_ijk(g, x, y, z, &fi, &fj, &fk);
    double cx = fi < 0.0 ? 0.0 : (fi > (double)(g->nx - 1) ? (double)(g->nx - 1) : fi);
    double cy = fj < 0.0 ? 0.0 : (fj > (double)(g->ny - 1) ? (double)(g->ny - 1) : fj);
    double cz = fk < 0.0 ? 0.0 : (fk > (double)(g->nz - 1) ? (double)(g->nz - 1) : fk);

    int32_t i0 = (int32_t)floor(cx);
    int32_t j0 = (int32_t)floor(cy);
    int32_t k0 = (int32_t)floor(cz);
    int32_t i1 = i0 + 1 < g->nx ? i0 + 1 : i0;
    int32_t j1 = j0 + 1 < g->ny ? j0 + 1 : j0;
    int32_t k1 = k0 + 1 < g->nz ? k0 + 1 : k0;

    double wx = cx - (double)i0;
    double wy = cy - (double)j0;
    double wz = cz - (double)k0;

    size_t sy = (size_t)g->nz;
    size_t sx = (size_t)g->ny * sy;

    double c000 = arr[(size_t)i0 * sx + (size_t)j0 * sy + (size_t)k0];
    double c001 = arr[(size_t)i0 * sx + (size_t)j0 * sy + (size_t)k1];
    double c010 = arr[(size_t)i0 * sx + (size_t)j1 * sy + (size_t)k0];
    double c011 = arr[(size_t)i0 * sx + (size_t)j1 * sy + (size_t)k1];
    double c100 = arr[(size_t)i1 * sx + (size_t)j0 * sy + (size_t)k0];
    double c101 = arr[(size_t)i1 * sx + (size_t)j0 * sy + (size_t)k1];
    double c110 = arr[(size_t)i1 * sx + (size_t)j1 * sy + (size_t)k0];
    double c111 = arr[(size_t)i1 * sx + (size_t)j1 * sy + (size_t)k1];

    double c00 = c000 + (c001 - c000) * wz;
    double c01 = c010 + (c011 - c010) * wz;
    double c10 = c100 + (c101 - c100) * wz;
    double c11 = c110 + (c111 - c110) * wz;
    double c0 = c00 + (c01 - c00) * wy;
    double c1 = c10 + (c11 - c10) * wy;
    return c0 + (c1 - c0) * wx;
}

/* =========================================================================
 * Motion helpers: Pulsatility, Velocity, Breathing, Boundaries, Vascular
 * ========================================================================= */
static inline double eval_pulsatility(const bloch_moving_motion_t *m, double t) {
    if (m->pulse_n_knots <= 0 || m->pulse_times_s == NULL) return 1.0;
    int32_t n = m->pulse_n_knots;
    if (t < m->pulse_times_s[0]) {
        return m->pulse_hold ? m->pulse_values[0] : 0.0;
    }
    if (t > m->pulse_times_s[n - 1]) {
        return m->pulse_hold ? m->pulse_values[n - 1] : 0.0;
    }
    if (n == 1) return m->pulse_values[0];
    int32_t lo = 0, hi = n - 1;
    while (hi - lo > 1) {
        int32_t mid = lo + (hi - lo) / 2;
        if (m->pulse_times_s[mid] <= t) lo = mid;
        else hi = mid;
    }
    if (m->pulse_step) return m->pulse_values[lo];
    double t0 = m->pulse_times_s[lo];
    double t1 = m->pulse_times_s[lo + 1];
    double alpha = (t1 > t0) ? ((t - t0) / (t1 - t0)) : 0.0;
    return m->pulse_values[lo] + alpha * (m->pulse_values[lo + 1] - m->pulse_values[lo]);
}

static inline void eval_velocity(
    const bloch_moving_motion_t *m,
    const bloch_moving_grid_t *g,
    double x, double y, double z, double t,
    double *vx, double *vy, double *vz
) {
    double ux = m->const_vel[0];
    double uy = m->const_vel[1];
    double uz = m->const_vel[2];

    if (m->poiseuille_axis >= 0 && m->poiseuille_radius_m > 0.0) {
        double c0 = m->poiseuille_center[0];
        double c1 = m->poiseuille_center[1];
        double d0, d1;
        if (m->poiseuille_axis == 0) {
            d0 = y - c0; d1 = z - c1;
        } else if (m->poiseuille_axis == 1) {
            d0 = x - c0; d1 = z - c1;
        } else {
            d0 = x - c0; d1 = y - c1;
        }
        double r2 = (d0 * d0 + d1 * d1) / (m->poiseuille_radius_m * m->poiseuille_radius_m);
        if (r2 < 1.0) {
            double vp = m->poiseuille_vmax_m_s * (1.0 - r2);
            if (m->poiseuille_axis == 0) ux += vp;
            else if (m->poiseuille_axis == 1) uy += vp;
            else uz += vp;
        }
    }

    if (g != NULL && g->vel_x != NULL && g->vel_y != NULL && g->vel_z != NULL) {
        ux += sample_grid_trilinear(g, g->vel_x, x, y, z);
        uy += sample_grid_trilinear(g, g->vel_y, x, y, z);
        uz += sample_grid_trilinear(g, g->vel_z, x, y, z);
    }

    double scale = eval_pulsatility(m, t);
    *vx = ux * scale;
    *vy = uy * scale;
    *vz = uz * scale;
}

static inline void eval_breathing_disp(
    const bloch_moving_motion_t *m,
    double bx, double by, double bz, double t,
    double *dx, double *dy, double *dz
) {
    if ((m->motion_flags & BLOCH_MOT_BREATHING) == 0u) {
        *dx = 0.0; *dy = 0.0; *dz = 0.0;
        return;
    }
    double s = sin(TWO_PI * m->breath_rate_hz * t + m->breath_phase_rad);
    double env = 1.0;
    if (m->breath_env_sigma_m > 0.0) {
        double coord = (m->breath_env_axis == 0) ? bx : ((m->breath_env_axis == 1) ? by : bz);
        double u = (coord - m->breath_env_center_m) / m->breath_env_sigma_m;
        env = exp(-u * u);
    }
    double f = s * env;
    *dx = m->breath_amp[0] * f;
    *dy = m->breath_amp[1] * f;
    *dz = m->breath_amp[2] * f;
}

static inline void apply_boundary_axis(
    double *coord, double lo, double hi, int32_t mode, int *exited
) {
    double span = hi - lo;
    if (span <= 0.0 || mode == BLOCH_BC_OPEN) return;
    if (*coord >= lo && *coord <= hi) return;
    if (mode == BLOCH_BC_PERIODIC) {
        double rel = fmod(*coord - lo, span);
        if (rel < 0.0) rel += span;
        *coord = lo + rel;
    } else if (mode == BLOCH_BC_ABSORB) {
        *exited = 1;
    } else if (mode == BLOCH_BC_REFLECT) {
        double rel = *coord - lo;
        double two_span = 2.0 * span;
        rel = fmod(rel, two_span);
        if (rel < 0.0) rel += two_span;
        if (rel > span) rel = two_span - rel;
        *coord = lo + rel;
    }
}

/* Reconstruct 3D physical position on a vascular edge given arc-length s */
static inline void vascular_edge_pos(
    const bloch_moving_motion_t *m,
    int32_t edge_id, double s_m, double r_norm, double azim,
    double *px, double *py, double *pz
) {
    bloch_vessel_edge_t e = m->edges[edge_id];
    int32_t seg_idx = e.seg_offset;
    int32_t seg_end = e.seg_offset + e.seg_count;
    for (int32_t k = e.seg_offset; k < seg_end; k++) {
        seg_idx = k;
        if (s_m <= (double)m->segs[k].cum_s_m + (double)m->segs[k].seg_len_m) {
            break;
        }
    }
    bloch_vessel_seg_t seg = m->segs[seg_idx];
    double local_s = s_m - (double)seg.cum_s_m;
    if (local_s < 0.0) local_s = 0.0;
    if (local_s > (double)seg.seg_len_m) local_s = (double)seg.seg_len_m;

    double dx = (double)seg.dir[0];
    double dy = (double)seg.dir[1];
    double dz = (double)seg.dir[2];

    /* Deterministic orthonormal basis (u, v) perpendicular to tangent dir */
    double rx = (fabs(dx) < 0.9) ? 1.0 : 0.0;
    double ry = (fabs(dx) < 0.9) ? 0.0 : 1.0;
    double rz = 0.0;
    double ux = dy * rz - dz * ry;
    double uy = dz * rx - dx * rz;
    double uz = dx * ry - dy * rx;
    double un = sqrt(ux * ux + uy * uy + uz * uz);
    if (un > 1e-12) {
        ux /= un; uy /= un; uz /= un;
    } else {
        ux = 0.0; uy = 1.0; uz = 0.0;
    }
    double vx = dy * uz - dz * uy;
    double vy = dz * ux - dx * uz;
    double vz = dx * uy - dy * ux;

    double rad = r_norm * (double)e.radius_m;
    double ca = cos(azim);
    double sa = sin(azim);
    *px = (double)seg.p0[0] + local_s * dx + rad * (ca * ux + sa * vx);
    *py = (double)seg.p0[1] + local_s * dy + rad * (ca * uy + sa * vy);
    *pz = (double)seg.p0[2] + local_s * dz + rad * (ca * uz + sa * vz);
}

static inline int32_t pick_outgoing_edge(
    const bloch_moving_motion_t *m, int32_t node_id, double u
) {
    bloch_vessel_node_t nd = m->nodes[node_id];
    if (nd.out_edge_count <= 0) return -1;
    int32_t off = nd.out_edge_offset;
    int32_t cnt = nd.out_edge_count;
    for (int32_t k = 0; k < cnt - 1; k++) {
        if (u <= m->out_cdf[off + k]) {
            return m->out_edges[off + k];
        }
    }
    return m->out_edges[off + cnt - 1];
}

static inline void sample_organ_position(
    const bloch_moving_motion_t *m,
    const bloch_moving_grid_t *g,
    int32_t organ_id,
    u4_t rnd,
    double *px, double *py, double *pz
) {
    int32_t off = m->organ_voxel_offset[organ_id];
    int32_t cnt = m->organ_voxel_count[organ_id];
    if (cnt <= 0) return;
    double u = u32_to_uniform(rnd.v[0]);
    int32_t lo = 0, hi = cnt - 1;
    while (lo < hi) {
        int32_t mid = lo + (hi - lo) / 2;
        if (u <= m->organ_voxel_cdf[off + mid]) hi = mid;
        else lo = mid + 1;
    }
    int32_t idx = off + lo;
    double jx = (u32_to_uniform(rnd.v[1]) - 0.5) * (g != NULL ? g->voxel_size_m[0] : 0.0);
    double jy = (u32_to_uniform(rnd.v[2]) - 0.5) * (g != NULL ? g->voxel_size_m[1] : 0.0);
    double jz = (u32_to_uniform(rnd.v[3]) - 0.5) * (g != NULL ? g->voxel_size_m[2] : 0.0);
    *px = m->organ_voxel_pos_m[3 * idx + 0] + jx;
    *py = m->organ_voxel_pos_m[3 * idx + 1] + jy;
    *pz = m->organ_voxel_pos_m[3 * idx + 2] + jz;
}

/* Advance vascular/capillary/tissue state by dt using exact CTMC residual time;
 * returns updated (px, py, pz) with zero transition-delay bias on coarse idle steps. */
static inline void step_vascular(
    const bloch_moving_motion_t *m,
    const bloch_moving_grid_t *g,
    double dt,
    uint32_t seed, uint32_t gspin, uint32_t op_idx, uint32_t sub_idx,
    double r_norm, double azim,
    int32_t *comp, int32_t *edge_id, double *edge_s,
    double *px, double *py, double *pz
) {
    double rem_dt = dt;
    int hops = 0;
    while (rem_dt > 0.0 && hops < 16) {
        hops++;
        if (*comp == BLOCH_COMP_VESSEL) {
            bloch_vessel_edge_t e = m->edges[*edge_id];
            double v = (double)e.mean_vel_m_s;
            if (e.profile_exp > 0.5) {
                /* Poiseuille parabolic profile: v(r) = 2 * v_mean * (1 - r^2) */
                double factor = 2.0 * (1.0 - r_norm * r_norm);
                /* Clamp tiny near-wall velocity so particles don't freeze indefinitely */
                if (factor < 0.05) factor = 0.05;
                v *= factor;
            }
            double dist_left = (double)e.total_len_m - *edge_s;
            double travel = v * rem_dt;
            if (travel < dist_left) {
                *edge_s += travel;
                rem_dt = 0.0;
                vascular_edge_pos(m, *edge_id, *edge_s, r_norm, azim, px, py, pz);
            } else {
                double t_used = (v > 0.0) ? (dist_left / v) : rem_dt;
                rem_dt -= t_used;
                if (rem_dt < 0.0) rem_dt = 0.0;
                int32_t dst = e.dst_node;
                bloch_vessel_node_t nd = m->nodes[dst];
                /* If recirculation disabled and venous return hits sink (not injection edge) */
                if (!m->recirculation && nd.is_return_sink && *edge_id != m->injection_edge_idx) {
                    *comp = BLOCH_COMP_EXITED;
                    return;
                }
                u4_t rnd = philox4x32_10(gspin, op_idx, sub_idx, 100u + (uint32_t)hops, seed, 0x56415343u);
                if (nd.organ_id >= 0) {
                    /* Enter organ capillary bed and carry remaining rem_dt forward */
                    *comp = BLOCH_COMP_CAPILLARY;
                    *edge_id = dst; /* remember organ node for venous exit */
                    *edge_s = 0.0;
                    *px = (double)nd.pos_m[0];
                    *py = (double)nd.pos_m[1];
                    *pz = (double)nd.pos_m[2];
                    sample_organ_position(m, g, nd.organ_id, rnd, px, py, pz);
                } else {
                    int32_t next_e = pick_outgoing_edge(m, dst, u32_to_uniform(rnd.v[0]));
                    if (next_e < 0) {
                        *comp = BLOCH_COMP_EXITED;
                        return;
                    }
                    *edge_id = next_e;
                    *edge_s = 0.0;
                    vascular_edge_pos(m, *edge_id, 0.0, r_norm, azim, px, py, pz);
                }
            }
        } else if (*comp == BLOCH_COMP_CAPILLARY) {
            bloch_vessel_node_t nd = m->nodes[*edge_id];
            double k_ex = (nd.extrav_rate_s_inv > 0.0f) ? (double)nd.extrav_rate_s_inv : 0.0;
            double k_exit = (nd.capillary_mtt_s > 0.0f) ? (1.0 / (double)nd.capillary_mtt_s) : 0.0;
            double k_tot = k_ex + k_exit;
            if (k_tot <= 0.0) {
                rem_dt = 0.0;
                break;
            }
            u4_t rnd = philox4x32_10(gspin, op_idx, sub_idx, 200u + (uint32_t)hops, seed, 0x43415049u);
            double u0 = u32_to_uniform(rnd.v[0]);
            double p_event = one_minus_exp_neg(k_tot * rem_dt);
            if (u0 < p_event) {
                /* Exact conditional exponential holding time inside [0, rem_dt] */
                double t_hold = -log1p(-u0) / k_tot;
                rem_dt -= t_hold;
                if (rem_dt < 0.0) rem_dt = 0.0;
                if (u32_to_uniform(rnd.v[1]) < (k_ex / k_tot)) {
                    *comp = BLOCH_COMP_TISSUE;
                } else {
                    int32_t next_e = pick_outgoing_edge(m, *edge_id, u32_to_uniform(rnd.v[2]));
                    if (next_e < 0) {
                        *comp = BLOCH_COMP_EXITED;
                        return;
                    }
                    *comp = BLOCH_COMP_VESSEL;
                    *edge_id = next_e;
                    *edge_s = 0.0;
                    vascular_edge_pos(m, *edge_id, 0.0, r_norm, azim, px, py, pz);
                }
            } else {
                rem_dt = 0.0;
            }
        } else if (*comp == BLOCH_COMP_TISSUE) {
            bloch_vessel_node_t nd = m->nodes[*edge_id];
            double k_wash = (nd.washout_rate_s_inv > 0.0f) ? (double)nd.washout_rate_s_inv : 0.0;
            if (k_wash <= 0.0) {
                rem_dt = 0.0;
                break;
            }
            u4_t rnd = philox4x32_10(gspin, op_idx, sub_idx, 300u + (uint32_t)hops, seed, 0x54495353u);
            double u0 = u32_to_uniform(rnd.v[0]);
            double p_wash = one_minus_exp_neg(k_wash * rem_dt);
            if (u0 < p_wash) {
                double t_hold = -log1p(-u0) / k_wash;
                rem_dt -= t_hold;
                if (rem_dt < 0.0) rem_dt = 0.0;
                int32_t next_e = pick_outgoing_edge(m, *edge_id, u32_to_uniform(rnd.v[1]));
                if (next_e < 0) {
                    *comp = BLOCH_COMP_EXITED;
                    return;
                }
                *comp = BLOCH_COMP_VESSEL;
                *edge_id = next_e;
                *edge_s = 0.0;
                vascular_edge_pos(m, *edge_id, 0.0, r_norm, azim, px, py, pz);
            } else {
                rem_dt = 0.0;
            }
        } else {
            break;
        }
    }
}

/* =========================================================================
 * RF rotation helper (exact Rodrigues plane basis matching bloch_metal.m)
 * ========================================================================= */
static inline void apply_rf_rotation(
    double rf_re, double rf_im, double dt,
    double tx_r, double tx_i,
    int32_t npools,
    double *mx, double *my, double *mz
) {
    double er = rf_re * tx_r - rf_im * tx_i;
    double ei = rf_re * tx_i + rf_im * tx_r;
    double nx = -TWO_PI * er * dt;
    double ny = +TWO_PI * ei * dt;
    double amax = fmax(fabs(nx), fabs(ny));
    if (amax < 1e-15) return;
    double ux = nx / amax;
    double uy = ny / amax;
    double norm = sqrt(ux * ux + uy * uy);
    double phi = amax * norm;
    double ax = ux / norm;
    double ay = uy / norm;
    double c = cos(phi);
    double s = sin(phi);
    for (int32_t p = 0; p < npools; p++) {
        double par = mx[p] * ax + my[p] * ay;
        double perp = -mx[p] * ay + my[p] * ax;
        double rot = perp * c - mz[p] * s;
        mx[p] = par * ax - rot * ay;
        my[p] = par * ay + rot * ax;
        mz[p] = perp * s + mz[p] * c;
    }
}

/* =========================================================================
 * Time- & compartment-dependent DCE contrast relaxation lookup (dR1, dR2)
 * ========================================================================= */
static inline void eval_contrast_delta_r(
    const bloch_moving_run_t *run,
    const bloch_moving_grid_t *g,
    int32_t comp,
    int32_t vessel_kind,
    size_t vox,
    int inside,
    double t_mid,
    double *dr1_out,
    double *dr2_out
) {
    *dr1_out = 0.0;
    *dr2_out = 0.0;
    if (run->contrast_table == NULL || run->contrast_n_epochs <= 0 ||
        run->contrast_n_compartments <= 0 || run->contrast_step_s <= 0.0) {
        return;
    }

    int32_t cid = -1;
    if (comp == BLOCH_COMP_VESSEL && vessel_kind >= 0) {
        if (vessel_kind == 0 && run->contrast_arterial_comp >= 0) {
            cid = run->contrast_arterial_comp;
        } else if (vessel_kind == 1 && run->contrast_venous_comp >= 0) {
            cid = run->contrast_venous_comp;
        }
    } else if (comp == BLOCH_COMP_CAPILLARY && run->contrast_arterial_comp >= 0) {
        cid = run->contrast_arterial_comp;
    }
    if (cid < 0 && g != NULL && g->contrast_compartment_map != NULL && inside) {
        cid = g->contrast_compartment_map[vox];
    }
    if (cid < 0 || cid >= run->contrast_n_compartments) {
        return;
    }

    int32_t ep = (int32_t)floor((t_mid + run->contrast_t_offset_s) / run->contrast_step_s) - run->contrast_epoch0;
    if (ep < 0) ep = 0;
    if (ep >= run->contrast_n_epochs) ep = run->contrast_n_epochs - 1;
    size_t idx = ((size_t)ep * (size_t)run->contrast_n_compartments + (size_t)cid) * 2u;
    *dr1_out = run->contrast_table[idx + 0u];
    *dr2_out = run->contrast_table[idx + 1u];
}

/* =========================================================================
 * Free evolution + Relaxation + Multi-pool kinetic step over duration dt
 * ========================================================================= */
static inline void apply_free_bloch_step(
    const bloch_moving_run_t *run,
    const bloch_moving_grid_t *g,
    int32_t npools, int32_t track_conc,
    int32_t comp, int32_t vessel_kind,
    double dt, double t_mid,
    double gx, double gy, double gz,
    double r_eff_x, double r_eff_y, double r_eff_z, /* physical effective pos */
    double b_x, double b_y, double b_z,             /* base material pos */
    double spin_r1, double spin_r2, double spin_df, double spin_eq,
    double *mx, double *my, double *mz, double *mc
) {
    double b0 = 0.0;
    size_t vox = 0;
    int inside = 1;
    if (run->use_grid_fields && g != NULL) {
        if (g->b0_hz != NULL) {
            b0 = sample_grid_trilinear(g, g->b0_hz, r_eff_x, r_eff_y, r_eff_z);
        }
        vox = grid_nearest_idx(g, b_x, b_y, b_z, &inside);
    }

    double dr1 = 0.0, dr2 = 0.0;
    eval_contrast_delta_r(run, g, comp, vessel_kind, vox, inside, t_mid, &dr1, &dr2);

    double gfreq = gx * r_eff_x + gy * r_eff_y + gz * r_eff_z + b0 + spin_df;

    if (npools == 1 && !track_conc) {
        double r1 = ((run->use_grid_fields && g != NULL && g->r1_map != NULL && inside)
            ? g->r1_map[vox] : spin_r1) + dr1;
        double r2 = ((run->use_grid_fields && g != NULL && g->r2_map != NULL && inside)
            ? g->r2_map[vox] : spin_r2) + dr2;
        double freq = gfreq + run->pool_offset_hz[0];
        if (run->use_grid_fields && g != NULL && g->pool_chem_hz != NULL && inside) {
            freq += g->pool_chem_hz[vox];
        }
        double s, c;
        sincos_turns(-freq * dt, &s, &c);
        double e2 = exp(-r2 * dt);
        double cr = e2 * c, ci = e2 * s;
        double nx = mx[0] * cr - my[0] * ci;
        double ny = mx[0] * ci + my[0] * cr;
        mx[0] = nx;
        my[0] = ny;
        double om_e1 = one_minus_exp_neg(r1 * dt);
        mz[0] = mz[0] * (1.0 - om_e1) + spin_eq * om_e1;
        return;
    }

    /* Multi-pool transverse precession + T2 decay */
    size_t nvox = (g != NULL) ? ((size_t)g->nx * (size_t)g->ny * (size_t)g->nz) : 1u;
    for (int32_t p = 0; p < npools; p++) {
        double freq = gfreq + run->pool_offset_hz[p];
        if (run->use_grid_fields && g != NULL && g->pool_chem_hz != NULL && inside) {
            freq += g->pool_chem_hz[(size_t)p * nvox + vox];
        }
        double s, c;
        sincos_turns(-freq * dt, &s, &c);
        double e2 = exp(-(run->pool_r2[p] + dr2) * dt);
        double cr = e2 * c, ci = e2 * s;
        double nx = mx[p] * cr - my[p] * ci;
        double ny = mx[p] * ci + my[p] * cr;
        mx[p] = nx;
        my[p] = ny;
    }

    /* Longitudinal relaxation + precursor->product conversion (only in tissue / static / non-vascular) */
    int conv_allowed = (t_mid >= run->conversion_start_s) &&
        (comp == BLOCH_COMP_TISSUE || comp == BLOCH_COMP_STATIC ||
         comp == BLOCH_COMP_FLOW || comp == BLOCH_COMP_IVIM_PSEUDO);
    double keff[BLOCH_MOV_MAX_POOLS];
    double ksum = 0.0;
    for (int32_t j = 0; j + 1 < npools; j++) {
        double kv = 0.0;
        if (conv_allowed && g != NULL && g->conv_maps != NULL && inside) {
            kv = g->conv_maps[(size_t)j * nvox + vox];
        }
        keff[j] = kv;
        ksum += kv;
    }

    double eq = run->equilibrium;
    if (track_conc && eq != 0.0) {
        for (int32_t p = 0; p < npools; p++) {
            mz[p] -= eq * mc[p];
        }
    }

    double a = run->pool_r1[0] + dr1 + ksum;
    double om_ea = one_minus_exp_neg(a * dt);
    double ea = 1.0 - om_ea;
    double prec = mz[0];
    mz[0] = prec * ea;
    for (int32_t j = 0; j + 1 < npools; j++) {
        double r1b = run->pool_r1[j + 1] + dr1;
        double om_eb = one_minus_exp_neg(r1b * dt);
        double eb = 1.0 - om_eb;
        double u = (a - r1b) * dt;
        double ratio = (u >= 0.0) ? (dt * eb * phi1_pos(u)) : (dt * ea * phi1_pos(-u));
        mz[j + 1] = mz[j + 1] * eb + (keff[j] * ratio) * prec;
    }

    if (track_conc) {
        double cprec = mc[0];
        double om_ec = one_minus_exp_neg(ksum * dt);
        mc[0] = cprec * (1.0 - om_ec);
        double ratio_c = dt * phi1_pos(ksum * dt);
        for (int32_t j = 0; j + 1 < npools; j++) {
            mc[j + 1] += (keff[j] * ratio_c) * cprec;
        }
        if (eq != 0.0) {
            for (int32_t p = 0; p < npools; p++) {
                mz[p] += eq * mc[p];
            }
        }
    }
}

/* =========================================================================
 * Combined motion + free Bloch substep over [t0, t0 + dt]
 * ========================================================================= */
static inline void advance_motion_and_free(
    const bloch_moving_run_t *run,
    const bloch_moving_grid_t *g,
    const bloch_moving_motion_t *m,
    int32_t npools, int32_t track_conc,
    uint32_t gspin, uint32_t op_idx, uint32_t sub_idx,
    double t0, double dt,
    double gx, double gy, double gz,
    double spin_r1, double spin_r2, double spin_df, double spin_eq,
    double weight, double init_pol, double birth_t,
    double r_norm, double azim,
    int32_t *comp, int32_t *edge_id, double *edge_s,
    double *px, double *py, double *pz,
    double *mx, double *my, double *mz, double *mc
) {
    if (dt <= 0.0) return;

    /* Handle delayed particle birth for vascular bolus */
    if (*comp == BLOCH_COMP_UNBORN) {
        double t1 = t0 + dt;
        if (t1 <= birth_t) return;
        /* Activate at exact birth time and evolve remaining fraction */
        double active_dt = t1 - birth_t;
        if (active_dt > dt) active_dt = dt;
        double active_t0 = t1 - active_dt;
        *comp = BLOCH_COMP_VESSEL;
        for (int32_t p = 0; p < npools; p++) {
            mx[p] = 0.0; my[p] = 0.0; mz[p] = 0.0;
            if (track_conc) mc[p] = 0.0;
        }
        int32_t bp = m->blood_pool_idx;
        if (bp < 0 || bp >= npools) bp = 0;
        if (track_conc) {
            mc[bp] = weight;
            mz[bp] = weight * init_pol;
        } else {
            mz[bp] = init_pol;
        }
        vascular_edge_pos(m, *edge_id, *edge_s, r_norm, azim, px, py, pz);
        t0 = active_t0;
        dt = active_dt;
    }

    if (*comp == BLOCH_COMP_EXITED) return;

    double x0 = *px, y0 = *py, z0 = *pz;
    double x1 = x0, y1 = y0, z1 = z0;
    double wiener_extra_x = 0.0, wiener_extra_y = 0.0, wiener_extra_z = 0.0;
    double t_mid = t0 + 0.5 * dt;

    /* 1. Vascular advection (if enabled and particle is in vascular system) */
    if ((m->motion_flags & BLOCH_MOT_VASCULAR) != 0u &&
        (*comp == BLOCH_COMP_VESSEL || *comp == BLOCH_COMP_CAPILLARY || *comp == BLOCH_COMP_TISSUE)) {
        step_vascular(m, g, dt, m->seed, gspin, op_idx, sub_idx, r_norm, azim,
                      comp, edge_id, edge_s, &x1, &y1, &z1);
        if (*comp == BLOCH_COMP_EXITED) {
            for (int32_t p = 0; p < npools; p++) {
                mx[p] = 0.0; my[p] = 0.0; mz[p] = 0.0;
                if (track_conc) mc[p] = 0.0;
            }
            return;
        }
    }

    /* 2. Deterministic velocity field (RK2 midpoint; only FLOW particles advect) */
    if ((m->motion_flags & BLOCH_MOT_VELOCITY) != 0u && *comp == BLOCH_COMP_FLOW) {
        double vx0, vy0, vz0;
        eval_velocity(m, g, x1, y1, z1, t0, &vx0, &vy0, &vz0);
        double xm = x1 + 0.5 * vx0 * dt;
        double ym = y1 + 0.5 * vy0 * dt;
        double zm = z1 + 0.5 * vz0 * dt;
        double vxm, vym, vzm;
        eval_velocity(m, g, xm, ym, zm, t_mid, &vxm, &vym, &vzm);
        x1 += vxm * dt;
        y1 += vym * dt;
        z1 += vzm * dt;
    }

    /* 3. Brownian diffusion: isotropic, anisotropic 3x3 DTI Cholesky,
     *    semi-permeable compartment barriers, and bi-exponential IVIM D*. */
    if ((m->motion_flags & BLOCH_MOT_DIFFUSION) != 0u && *comp != BLOCH_COMP_VESSEL) {
        int is_ivim = (*comp == BLOCH_COMP_IVIM_PSEUDO);
        int use_tensor = (!is_ivim && m->diff_is_anisotropic != 0);
        int inside_d = 1;
        size_t vox0 = 0;
        if (g != NULL && (g->diffusivity != NULL || g->diff_chol != NULL ||
                          g->pseudo_diffusivity != NULL || g->restricted_mask != NULL)) {
            vox0 = grid_nearest_idx(g, x1, y1, z1, &inside_d);
        }

        double D_eff = 0.0;
        double L00 = 0.0, L10 = 0.0, L11 = 0.0, L20 = 0.0, L21 = 0.0, L22 = 0.0;
        int has_diff = 0;
        if (is_ivim) {
            D_eff = m->scalar_pseudo_diffusivity_m2_s;
            if (g != NULL && g->pseudo_diffusivity != NULL) {
                D_eff = inside_d ? g->pseudo_diffusivity[vox0] : 0.0;
            }
            has_diff = (D_eff > 0.0);
        } else if (use_tensor) {
            if (g != NULL && g->diff_chol != NULL) {
                if (inside_d) {
                    size_t nvox = (size_t)g->nx * (size_t)g->ny * (size_t)g->nz;
                    L00 = g->diff_chol[0u * nvox + vox0];
                    L10 = g->diff_chol[1u * nvox + vox0];
                    L11 = g->diff_chol[2u * nvox + vox0];
                    L20 = g->diff_chol[3u * nvox + vox0];
                    L21 = g->diff_chol[4u * nvox + vox0];
                    L22 = g->diff_chol[5u * nvox + vox0];
                }
            } else {
                L00 = m->scalar_diff_chol[0];
                L10 = m->scalar_diff_chol[1];
                L11 = m->scalar_diff_chol[2];
                L20 = m->scalar_diff_chol[3];
                L21 = m->scalar_diff_chol[4];
                L22 = m->scalar_diff_chol[5];
            }
            D_eff = (L00 * L00 + L10 * L10 + L11 * L11 +
                     L20 * L20 + L21 * L21 + L22 * L22) / 3.0;
            has_diff = (D_eff > 0.0);
        } else {
            D_eff = m->scalar_diffusivity_m2_s;
            if (g != NULL && g->diffusivity != NULL) {
                D_eff = inside_d ? g->diffusivity[vox0] : 0.0;
            }
            has_diff = (D_eff > 0.0);
        }

        if (has_diff) {
            u4_t r0 = philox4x32_10(gspin, op_idx, sub_idx, 0u, m->seed, 0x44494646u);
            u4_t r1 = philox4x32_10(gspin, op_idx, sub_idx, 1u, m->seed, 0x44494646u);
            double xi1x, xi1y, xi1z, xi2x, xi2y, xi2z;
            box_muller(r0.v[0], r0.v[1], &xi1x, &xi1y);
            box_muller(r0.v[2], r0.v[3], &xi1z, &xi2x);
            box_muller(r1.v[0], r1.v[1], &xi2y, &xi2z);

            double ddx, ddy, ddz, wex, wey, wez;
            if (use_tensor) {
                double s_pos = sqrt(2.0 * dt);
                double s_int = sqrt(dt / 6.0);
                ddx = s_pos * (L00 * xi1x);
                ddy = s_pos * (L10 * xi1x + L11 * xi1y);
                ddz = s_pos * (L20 * xi1x + L21 * xi1y + L22 * xi1z);
                wex = s_int * (L00 * xi2x);
                wey = s_int * (L10 * xi2x + L11 * xi2y);
                wez = s_int * (L20 * xi2x + L21 * xi2y + L22 * xi2z);
            } else {
                double sig_pos = sqrt(2.0 * D_eff * dt);
                double sig_int = sqrt(D_eff * dt / 6.0);
                ddx = sig_pos * xi1x;
                ddy = sig_pos * xi1y;
                ddz = sig_pos * xi1z;
                wex = sig_int * xi2x;
                wey = sig_int * xi2y;
                wez = sig_int * xi2z;
            }

            double cand_x = x1 + ddx;
            double cand_y = y1 + ddy;
            double cand_z = z1 + ddz;

            int accept = 1;
            if (!is_ivim && g != NULL && g->restricted_mask != NULL && inside_d) {
                int inside_c = 1;
                size_t vox_c = grid_nearest_idx(g, cand_x, cand_y, cand_z, &inside_c);
                if (!inside_c) {
                    accept = 0; /* Elastic reflection at outer domain wall */
                } else if (g->restricted_mask[vox_c] != g->restricted_mask[vox0]) {
                    double p_trans = m->barrier_transmission_prob;
                    if (m->barrier_permeability_m_s > 0.0 && D_eff > 0.0) {
                        double alpha = m->barrier_permeability_m_s * sqrt(M_PI * dt / D_eff);
                        p_trans = (alpha < 1.0) ? alpha : 1.0;
                    }
                    if (p_trans <= 0.0) {
                        accept = 0;
                    } else if (p_trans < 1.0) {
                        double u_bar = u32_to_uniform(r1.v[2]);
                        accept = (u_bar < p_trans) ? 1 : 0;
                    }
                }
            }
            if (accept) {
                x1 = cand_x;
                y1 = cand_y;
                z1 = cand_z;
                wiener_extra_x = wex;
                wiener_extra_y = wey;
                wiener_extra_z = wez;
            }
        }
    }

    /* Effective midpoint position BEFORE periodic wrap so gradient phase matches
     * actual displacement over this step! */
    double b_mid_x = 0.5 * (x0 + x1);
    double b_mid_y = 0.5 * (y0 + y1);
    double b_mid_z = 0.5 * (z0 + z1);

    /* Add respiratory displacement at t_mid */
    double br_x, br_y, br_z;
    eval_breathing_disp(m, b_mid_x, b_mid_y, b_mid_z, t_mid, &br_x, &br_y, &br_z);
    double r_eff_x = b_mid_x + wiener_extra_x + br_x;
    double r_eff_y = b_mid_y + wiener_extra_y + br_y;
    double r_eff_z = b_mid_z + wiener_extra_z + br_z;

    int32_t vessel_kind = -1;
    if (*comp == BLOCH_COMP_VESSEL && m->edges != NULL &&
        *edge_id >= 0 && *edge_id < m->n_edges) {
        vessel_kind = m->edges[*edge_id].kind;
    }

    apply_free_bloch_step(
        run, g, npools, track_conc, *comp, vessel_kind,
        dt, t_mid, gx, gy, gz,
        r_eff_x, r_eff_y, r_eff_z,
        b_mid_x, b_mid_y, b_mid_z,
        spin_r1, spin_r2, spin_df, spin_eq,
        mx, my, mz, mc
    );

    /* Apply boundary conditions to updated base position (flowing non-vascular only) */
    if ((m->motion_flags & BLOCH_MOT_VASCULAR) == 0u &&
        *comp == BLOCH_COMP_FLOW && m->boundary_mode != BLOCH_BC_OPEN) {
        int exited = 0;
        double old_x = x1, old_y = y1, old_z = z1;
        apply_boundary_axis(&x1, m->bounds_min[0], m->bounds_max[0], m->boundary_mode, &exited);
        apply_boundary_axis(&y1, m->bounds_min[1], m->bounds_max[1], m->boundary_mode, &exited);
        apply_boundary_axis(&z1, m->bounds_min[2], m->bounds_max[2], m->boundary_mode, &exited);
        if (exited) {
            *comp = BLOCH_COMP_EXITED;
            for (int32_t p = 0; p < npools; p++) {
                mx[p] = 0.0; my[p] = 0.0; mz[p] = 0.0;
                if (track_conc) mc[p] = 0.0;
            }
            return;
        }
        /* For periodic inflow replenishment (TOF): spins wrapping around re-enter
         * at thermal equilibrium fresh magnetization! */
        if (m->boundary_mode == BLOCH_BC_PERIODIC &&
            (x1 != old_x || y1 != old_y || z1 != old_z)) {
            for (int32_t p = 0; p < npools; p++) {
                mx[p] = 0.0;
                my[p] = 0.0;
                mz[p] = (npools == 1 && !track_conc) ? spin_eq : (run->equilibrium * (track_conc ? mc[p] : 1.0));
            }
        }
    }

    *px = x1;
    *py = y1;
    *pz = z1;
}

/* =========================================================================
 * Main CPU Executor
 * ========================================================================= */
int bloch_moving_run_cpu(const bloch_moving_run_t *run) {
    if (run == NULL || run->nparticles < 0 || run->nops < 0 ||
        run->npools < 1 || run->npools > BLOCH_MOV_MAX_POOLS ||
        run->ncoils < 1 || run->nadc < 0 || run->motion == NULL) {
        return -1;
    }

    const int64_t N = run->nparticles;
    const int32_t npools = run->npools;
    const int32_t track_conc = run->track_conc ? 1 : 0;
    const int32_t ncoils = run->ncoils;
    const int32_t nadc = run->nadc;
    const bloch_moving_grid_t *g = run->grid;
    const bloch_moving_motion_t *m = run->motion;
    const size_t total_sig = (size_t)npools * (size_t)ncoils * (size_t)nadc;

    if (nadc > 0) {
        memset(run->sig_re, 0, total_sig * sizeof(double));
        memset(run->sig_im, 0, total_sig * sizeof(double));
    }
    if (N == 0 || run->nops == 0) return 0;

    int32_t nthreads = run->num_threads > 0 ? run->num_threads : 1;
#ifdef _OPENMP
    int max_t = omp_get_max_threads();
    if (nthreads > max_t) nthreads = max_t;
#else
    nthreads = 1;
#endif

    /* Deterministic per-block ADC accumulation (fixed 64-particle blocks) */
    const int64_t block_size = 256;
    const int64_t nblocks = (N + block_size - 1) / block_size;
    int32_t n_buckets = (int32_t)(nblocks < 64 ? nblocks : 64);
    if (n_buckets < 1) n_buckets = 1;

    double *bucket_re = NULL;
    double *bucket_im = NULL;
    if (nadc > 0) {
        size_t b_elems = (size_t)n_buckets * total_sig;
        bucket_re = (double *)calloc(b_elems, sizeof(double));
        bucket_im = (double *)calloc(b_elems, sizeof(double));
        if (!bucket_re || !bucket_im) {
            free(bucket_re);
            free(bucket_im);
            return -2;
        }
    }

    const double max_dt = (m->max_motion_dt_s > 0.0) ? m->max_motion_dt_s : 1e-3;
    const double idle_dt = (m->idle_max_motion_dt_s > max_dt) ? m->idle_max_motion_dt_s : max_dt;
    const double t_end_seq = (run->nops > 0 && run->op_t_start_s != NULL)
        ? (run->op_t_start_s[run->nops - 1] +
           ((run->ops[run->nops - 1].kind == BLOCH_OP_FREE) ? run->ops[run->nops - 1].dt : 0.0))
        : 0.0;

    #pragma omp parallel for schedule(static) num_threads(nthreads) if(nthreads > 1 && n_buckets > 1)
    for (int32_t bucket = 0; bucket < n_buckets; bucket++) {
        int64_t blk_per_b = (nblocks + n_buckets - 1) / n_buckets;
        int64_t b_start = (int64_t)bucket * blk_per_b;
        int64_t b_end = b_start + blk_per_b;
        if (b_end > nblocks) b_end = nblocks;

        double *out_r = (nadc > 0) ? (bucket_re + (size_t)bucket * total_sig) : NULL;
        double *out_i = (nadc > 0) ? (bucket_im + (size_t)bucket * total_sig) : NULL;

        for (int64_t blk = b_start; blk < b_end; blk++) {
            int64_t s_begin = blk * block_size;
            int64_t s_end = s_begin + block_size;
            if (s_end > N) s_end = N;

            for (int64_t s = s_begin; s < s_end; s++) {
                uint32_t gspin = m->particle_id_offset + (uint32_t)s;
                double px = run->px[s];
                double py = run->py[s];
                double pz = run->pz[s];
                double spin_r1 = (run->r1 != NULL) ? run->r1[s] : run->pool_r1[0];
                double spin_r2 = (run->r2 != NULL) ? run->r2[s] : run->pool_r2[0];
                double spin_df = (run->df != NULL) ? run->df[s] : 0.0;
                double spin_eq = (run->eq_mz != NULL) ? run->eq_mz[s] : run->equilibrium;
                double weight = (run->weight != NULL) ? run->weight[s] : 1.0;
                double birth_t = (run->birth_time_s != NULL) ? run->birth_time_s[s] : -1e30;
                double init_pol = (run->init_pol != NULL) ? run->init_pol[s] : 1.0;
                int32_t edge_id = (run->edge_id != NULL) ? run->edge_id[s] : 0;
                double edge_s = (run->edge_s_m != NULL) ? run->edge_s_m[s] : 0.0;
                double r_norm = (run->radial_norm != NULL) ? run->radial_norm[s] : 0.0;
                double azim = (run->azimuth != NULL) ? run->azimuth[s] : 0.0;
                int32_t comp = (run->compartment != NULL) ? run->compartment[s] : BLOCH_COMP_STATIC;

                double mx[BLOCH_MOV_MAX_POOLS];
                double my[BLOCH_MOV_MAX_POOLS];
                double mz[BLOCH_MOV_MAX_POOLS];
                double mc[BLOCH_MOV_MAX_POOLS];
                for (int32_t p = 0; p < npools; p++) {
                    mx[p] = run->mx[(size_t)p * (size_t)N + (size_t)s];
                    my[p] = run->my[(size_t)p * (size_t)N + (size_t)s];
                    mz[p] = run->mz[(size_t)p * (size_t)N + (size_t)s];
                    mc[p] = (track_conc && run->mc != NULL) ? run->mc[(size_t)p * (size_t)N + (size_t)s] : 0.0;
                }

                for (int32_t k = 0; k < run->nops; k++) {
                    bloch_op_t op = run->ops[k];
                    double t_op = (run->op_t_start_s != NULL) ? run->op_t_start_s[k] : 0.0;

                    if (op.kind == BLOCH_OP_FREE) {
                        double dt_total = op.dt;
                        if (dt_total <= 0.0) continue;
                        double step_cap = (op.gx == 0.0 && op.gy == 0.0 && op.gz == 0.0)
                            ? idle_dt : max_dt;
                        int32_t n_sub = 1;
                        if (m->motion_flags != 0u && dt_total > step_cap * (1.0 + 1e-5)) {
                            n_sub = (int32_t)ceil(dt_total / step_cap - 1e-5);
                            if (n_sub < 1) n_sub = 1;
                        }
                        double h = dt_total / (double)n_sub;
                        for (int32_t sub = 0; sub < n_sub; sub++) {
                            advance_motion_and_free(
                                run, g, m, npools, track_conc,
                                gspin, (uint32_t)k, (uint32_t)sub,
                                t_op + (double)sub * h, h,
                                op.gx, op.gy, op.gz,
                                spin_r1, spin_r2, spin_df, spin_eq,
                                weight, init_pol, birth_t,
                                r_norm, azim,
                                &comp, &edge_id, &edge_s,
                                &px, &py, &pz,
                                mx, my, mz, mc
                            );
                        }
                    } else if (op.kind == BLOCH_OP_RF_BLOCK) {
                        int32_t base = op.arg0;
                        double t_cur = t_op;
                        for (int32_t j = 0; j < op.count; j++) {
                            bloch_rf_step_t st = run->rf_steps[base + j];
                            double h = 0.5 * st.dt;
                            advance_motion_and_free(
                                run, g, m, npools, track_conc,
                                gspin, (uint32_t)k, (uint32_t)(2 * j),
                                t_cur, h,
                                st.gx, st.gy, st.gz,
                                spin_r1, spin_r2, spin_df, spin_eq,
                                weight, init_pol, birth_t,
                                r_norm, azim,
                                &comp, &edge_id, &edge_s,
                                &px, &py, &pz,
                                mx, my, mz, mc
                            );
                            if (comp != BLOCH_COMP_UNBORN && comp != BLOCH_COMP_EXITED) {
                                double br_x, br_y, br_z;
                                eval_breathing_disp(m, px, py, pz, t_cur + h, &br_x, &br_y, &br_z);
                                double tx_r = 1.0, tx_i = 0.0;
                                if (run->use_grid_fields && g != NULL && g->tx_re != NULL && g->tx_im != NULL) {
                                    tx_r = sample_grid_trilinear(g, g->tx_re, px + br_x, py + br_y, pz + br_z);
                                    tx_i = sample_grid_trilinear(g, g->tx_im, px + br_x, py + br_y, pz + br_z);
                                } else if (run->tx_re != NULL && run->tx_im != NULL) {
                                    tx_r = run->tx_re[s];
                                    tx_i = run->tx_im[s];
                                }
                                apply_rf_rotation(st.rf_re, st.rf_im, st.dt, tx_r, tx_i, npools, mx, my, mz);
                            }
                            advance_motion_and_free(
                                run, g, m, npools, track_conc,
                                gspin, (uint32_t)k, (uint32_t)(2 * j + 1),
                                t_cur + h, h,
                                st.gx, st.gy, st.gz,
                                spin_r1, spin_r2, spin_df, spin_eq,
                                weight, init_pol, birth_t,
                                r_norm, azim,
                                &comp, &edge_id, &edge_s,
                                &px, &py, &pz,
                                mx, my, mz, mc
                            );
                            t_cur += st.dt;
                        }
                    } else if (op.kind == BLOCH_OP_CRUSH) {
                        for (int32_t p = 0; p < npools; p++) {
                            mx[p] = 0.0;
                            my[p] = 0.0;
                        }
                    } else if (op.kind == BLOCH_OP_ADC) {
                        if (comp != BLOCH_COMP_UNBORN && comp != BLOCH_COMP_EXITED && nadc > 0) {
                            int32_t adc_idx = op.arg0;
                            double br_x, br_y, br_z;
                            eval_breathing_disp(m, px, py, pz, t_op, &br_x, &br_y, &br_z);
                            double phys_x = px + br_x;
                            double phys_y = py + br_y;
                            double phys_z = pz + br_z;
                            double sig_w = track_conc ? 1.0 : weight;
                            size_t nvox = (g != NULL) ? ((size_t)g->nx * (size_t)g->ny * (size_t)g->nz) : 1u;
                            for (int32_t coil = 0; coil < ncoils; coil++) {
                                double rx_r = 1.0, rx_i = 0.0;
                                if (run->use_grid_fields && g != NULL && g->rx_re != NULL && g->rx_im != NULL) {
                                    rx_r = sample_grid_trilinear(g, g->rx_re + (size_t)coil * nvox, phys_x, phys_y, phys_z);
                                    rx_i = sample_grid_trilinear(g, g->rx_im + (size_t)coil * nvox, phys_x, phys_y, phys_z);
                                } else if (run->rx_re != NULL && run->rx_im != NULL) {
                                    rx_r = run->rx_re[(size_t)coil * (size_t)N + (size_t)s];
                                    rx_i = run->rx_im[(size_t)coil * (size_t)N + (size_t)s];
                                }
                                double wr = rx_r * sig_w;
                                double wi = rx_i * sig_w;
                                for (int32_t p = 0; p < npools; p++) {
                                    size_t off = ((size_t)p * (size_t)ncoils + (size_t)coil) * (size_t)nadc + (size_t)adc_idx;
                                    out_r[off] += mx[p] * wr - my[p] * wi;
                                    out_i[off] += mx[p] * wi + my[p] * wr;
                                }
                            }
                        }
                    } else if (op.kind == BLOCH_OP_CHECKPOINT) {
                        if (run->ncheckpoints > 0 && run->ckpt_mx != NULL) {
                            int32_t cidx = op.arg0;
                            double br_x, br_y, br_z;
                            eval_breathing_disp(m, px, py, pz, t_op, &br_x, &br_y, &br_z);
                            for (int32_t p = 0; p < npools; p++) {
                                size_t off = ((size_t)cidx * (size_t)npools + (size_t)p) * (size_t)N + (size_t)s;
                                run->ckpt_mx[off] = mx[p];
                                run->ckpt_my[off] = my[p];
                                run->ckpt_mz[off] = mz[p];
                                if (track_conc && run->ckpt_mc != NULL) {
                                    run->ckpt_mc[off] = mc[p];
                                }
                            }
                            size_t poff = (size_t)cidx * (size_t)N + (size_t)s;
                            if (run->ckpt_px != NULL) {
                                run->ckpt_px[poff] = px + br_x;
                                run->ckpt_py[poff] = py + br_y;
                                run->ckpt_pz[poff] = pz + br_z;
                            }
                            if (run->ckpt_comp != NULL) {
                                run->ckpt_comp[poff] = comp;
                            }
                        }
                    }
                }

                /* Store final particle states */
                run->px[s] = px;
                run->py[s] = py;
                run->pz[s] = pz;
                if (run->final_phys_px != NULL) {
                    double br_x, br_y, br_z;
                    eval_breathing_disp(m, px, py, pz, t_end_seq, &br_x, &br_y, &br_z);
                    run->final_phys_px[s] = px + br_x;
                    run->final_phys_py[s] = py + br_y;
                    run->final_phys_pz[s] = pz + br_z;
                }
                if (run->edge_id != NULL) run->edge_id[s] = edge_id;
                if (run->edge_s_m != NULL) run->edge_s_m[s] = edge_s;
                if (run->compartment != NULL) run->compartment[s] = comp;
                for (int32_t p = 0; p < npools; p++) {
                    run->mx[(size_t)p * (size_t)N + (size_t)s] = mx[p];
                    run->my[(size_t)p * (size_t)N + (size_t)s] = my[p];
                    run->mz[(size_t)p * (size_t)N + (size_t)s] = mz[p];
                    if (track_conc && run->mc != NULL) {
                        run->mc[(size_t)p * (size_t)N + (size_t)s] = mc[p];
                    }
                }
            }
        }
    }

    /* Deterministic FP64 bucket summation + ADC demodulation */
    if (nadc > 0) {
        for (int32_t p = 0; p < npools; p++) {
            for (int32_t coil = 0; coil < ncoils; coil++) {
                for (int32_t a = 0; a < nadc; a++) {
                    size_t off = ((size_t)p * (size_t)ncoils + (size_t)coil) * (size_t)nadc + (size_t)a;
                    double sr = 0.0, si = 0.0;
                    for (int32_t b = 0; b < n_buckets; b++) {
                        sr += bucket_re[(size_t)b * total_sig + off];
                        si += bucket_im[(size_t)b * total_sig + off];
                    }
                    double dr = (run->adc_demod_re != NULL) ? run->adc_demod_re[a] : 1.0;
                    double di = (run->adc_demod_im != NULL) ? run->adc_demod_im[a] : 0.0;
                    run->sig_re[off] = sr * dr - si * di;
                    run->sig_im[off] = sr * di + si * dr;
                }
            }
        }
        free(bucket_re);
        free(bucket_im);
    }

    return 0;
}
