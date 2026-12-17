/* bloch_bytecode.h - Shared ABI for SequenceBytecode CPU and Metal/GPU backends.
 *
 * All fast backends (CPU SIMD/Accelerate, Apple Metal, future CUDA/moving-spin
 * engines) consume the exact same flat op-stream produced by
 * blochsimulator.sequence.bytecode.compile_bytecode().
 */
#ifndef BLOCHSIMULATOR_BLOCH_BYTECODE_H
#define BLOCHSIMULATOR_BLOCH_BYTECODE_H

#include <stdint.h>

/* Opcodes (matches blochsimulator.sequence.bytecode) */
#define BLOCH_OP_FREE           0
#define BLOCH_OP_READOUT_TRAIN  1
#define BLOCH_OP_RF_BLOCK       2
#define BLOCH_OP_CRUSH          3
#define BLOCH_OP_RF_PROP_BUILD  4
#define BLOCH_OP_RF_PROP_APPLY  5
#define BLOCH_OP_ADC            6
#define BLOCH_OP_CHECKPOINT     7

/* Precision contracts */
#define BLOCH_PREC_FAST_FP32    0
#define BLOCH_PREC_MIXED_DS     1

/* C-aligned 80-byte bytecode instruction (lossless float64 parameters). */
typedef struct {
    int32_t kind;
    int32_t count;      /* step count for READOUT_TRAIN / RF_BLOCK / RF_PROP_BUILD */
    int32_t arg0;       /* adc_idx/start, rf_step_offset, or checkpoint_idx */
    int32_t arg1;       /* prop_slot (for RF_PROP_BUILD / RF_PROP_APPLY) or flags */
    double  dt;         /* interval duration in seconds */
    double  gx;         /* Hz/m */
    double  gy;         /* Hz/m */
    double  gz;         /* Hz/m */
    double  p0;         /* cos(phi) for RF_PROP_APPLY */
    double  p1;         /* sin(phi) for RF_PROP_APPLY */
} bloch_op_t;

/* C-aligned 48-byte RF sub-interval step. */
typedef struct {
    double dt;
    double rf_re;
    double rf_im;
    double gx;
    double gy;
    double gz;
} bloch_rf_step_t;

/* Fast CPU SIMD + OpenMP + Accelerate/portable executor. */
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
);

#endif /* BLOCHSIMULATOR_BLOCH_BYTECODE_H */
