/* bloch_metal.h - Native Apple Metal GPU backend ABI for SequenceBytecode. */
#ifndef BLOCHSIMULATOR_BLOCH_METAL_H
#define BLOCHSIMULATOR_BLOCH_METAL_H

#include "bloch_bytecode.h"
#include <stdint.h>

/* Returns 1 if a usable Apple Metal GPU device is present, 0 otherwise. */
int bloch_metal_is_available(void);

/* Writes device name (NUL-terminated) and memory info. Returns 0 on success. */
int bloch_metal_device_info(
    char *name_buf, int name_buf_size,
    uint64_t *recommended_working_set_bytes,
    int *has_unified_memory
);

/* Execute SequenceBytecode on Apple Metal GPU.
 * Returns 0 on success, negative error code on failure:
 *   -1: invalid arguments
 *   -2: Metal device / pipeline unavailable
 *   -3: buffer allocation failure
 *   -4: GPU command buffer execution failed
 */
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
);

#endif /* BLOCHSIMULATOR_BLOCH_METAL_H */
