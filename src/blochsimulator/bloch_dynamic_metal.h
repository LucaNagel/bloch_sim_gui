/* bloch_dynamic_metal.h - Native Apple Metal GPU executor for multi-pool
 * dynamic Bloch simulations (dsm_chunk ABI).
 *
 * Keeps spin-constant inputs, live spin magnetization/concentration state,
 * and cached RF propagators resident on the Apple Silicon unified-memory GPU
 * across plan slices of a block.
 */
#ifndef BLOCHSIMULATOR_BLOCH_DYNAMIC_METAL_H
#define BLOCHSIMULATOR_BLOCH_DYNAMIC_METAL_H

#include <stdint.h>
#include "dynamic_spin_major.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct dsm_metal_session dsm_metal_session;

typedef struct {
    int available;
    char device_name[128];
    uint64_t recommended_max_working_set_bytes;
    int has_unified_memory;
    int max_threads_per_threadgroup;
} dsm_metal_device_info_t;

/* Query Metal GPU availability and device properties. */
int dsm_metal_query_device(dsm_metal_device_info_t *info);

/* Create a persistent GPU session for one block of spins.
 * Uploads all spin-constant inputs and initial state (transverse, state,
 * concentration) once. Pass n_propagators > 0 to allocate GPU-private storage
 * for cached RF propagators across slices.
 * Returns NULL on error (and optionally writes a short message into err_buf).
 */
dsm_metal_session *dsm_metal_session_create(
    const dsm_chunk *init_chunk,
    int32_t n_propagators,
    char *err_buf,
    size_t err_buf_size
);

/* Execute one plan slice on the GPU session.
 * Updates GPU-resident spin state in place, adds unscaled ADC sums into
 * chunk->adc_signal (in float64), writes any slice checkpoints into
 * chunk->checkpoints, and accumulates GPU wall-clock seconds into *gpu_seconds.
 * Returns 0 on success, negative on error.
 */
int dsm_metal_session_run_chunk(
    dsm_metal_session *session,
    const dsm_chunk *chunk,
    double *gpu_seconds,
    double *build_seconds,
    int64_t *stepwise_spins,
    char *err_buf,
    size_t err_buf_size
);

/* Copy GPU-resident spin state back to host arrays (transverse, state,
 * concentration) at the end of the block.
 */
int dsm_metal_session_sync_state(
    dsm_metal_session *session,
    double *transverse,
    double *state,
    double *concentration
);

/* Release all GPU buffers and host resources owned by the session. */
void dsm_metal_session_destroy(dsm_metal_session *session);

#ifdef __cplusplus
}
#endif

#endif /* BLOCHSIMULATOR_BLOCH_DYNAMIC_METAL_H */
