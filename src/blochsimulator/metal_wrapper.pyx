# cython: language_level=3, boundscheck=False, wraparound=False, cdivision=True
"""Cython wrapper for the native Apple Metal GPU bytecode backend."""

import numpy as np
cimport numpy as cnp
from libc.stdint cimport int32_t, int64_t, uint64_t

cnp.import_array()

API_VERSION = 1

cdef extern from "bloch_metal.h":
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

    int bloch_metal_is_available() nogil
    int bloch_metal_device_info(
        char *name_buf, int name_buf_size,
        uint64_t *recommended_working_set_bytes,
        int *has_unified_memory
    ) nogil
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
    ) nogil


def is_metal_available() -> bool:
    return bool(bloch_metal_is_available())


def metal_device_info() -> dict | None:
    cdef char name_buf[256]
    cdef uint64_t working_set = 0
    cdef int unified = 0
    cdef int rc = bloch_metal_device_info(name_buf, 256, &working_set, &unified)
    if rc != 0:
        return None
    return {
        "device_name": name_buf.decode("utf-8", errors="replace"),
        "recommended_working_set_bytes": int(working_set),
        "has_unified_memory": bool(unified),
    }


def run_metal_bytecode(
    cnp.ndarray[cnp.float64_t, ndim=1] px,
    cnp.ndarray[cnp.float64_t, ndim=1] py,
    cnp.ndarray[cnp.float64_t, ndim=1] pz,
    cnp.ndarray[cnp.float64_t, ndim=1] r1,
    cnp.ndarray[cnp.float64_t, ndim=1] r2,
    cnp.ndarray[cnp.float64_t, ndim=1] df,
    cnp.ndarray[cnp.float64_t, ndim=1] pd,
    eq_mz,
    tx_re,
    tx_im,
    cnp.ndarray[cnp.float64_t, ndim=2] rx_re,
    cnp.ndarray[cnp.float64_t, ndim=2] rx_im,
    cnp.ndarray[cnp.float64_t, ndim=1] mx,
    cnp.ndarray[cnp.float64_t, ndim=1] my,
    cnp.ndarray[cnp.float64_t, ndim=1] mz,
    cnp.ndarray ops,
    cnp.ndarray rf_steps,
    int n_prop_slots,
    cnp.ndarray[cnp.float64_t, ndim=1] adc_demod_re,
    cnp.ndarray[cnp.float64_t, ndim=1] adc_demod_im,
    cnp.ndarray[cnp.float64_t, ndim=2] sig_re,
    cnp.ndarray[cnp.float64_t, ndim=2] sig_im,
    ckpt_mx,
    ckpt_my,
    ckpt_mz,
    int precision_mode=0,
):
    cdef int64_t nspins = px.shape[0]
    cdef int ncoils = rx_re.shape[0]
    cdef int32_t nops = ops.shape[0]
    cdef int32_t nrf_steps = rf_steps.shape[0]
    cdef int32_t nadc = adc_demod_re.shape[0]

    cdef const double *eq_ptr = NULL
    cdef cnp.ndarray[cnp.float64_t, ndim=1] eq_arr
    if eq_mz is not None:
        eq_arr = np.ascontiguousarray(eq_mz, dtype=np.float64)
        eq_ptr = <const double *>eq_arr.data

    cdef int has_spatial_tx = 0
    cdef const double *tx_re_ptr = NULL
    cdef const double *tx_im_ptr = NULL
    cdef cnp.ndarray[cnp.float64_t, ndim=1] tx_r_arr
    cdef cnp.ndarray[cnp.float64_t, ndim=1] tx_i_arr
    if tx_re is not None and tx_im is not None:
        tx_r_arr = np.ascontiguousarray(tx_re, dtype=np.float64)
        tx_i_arr = np.ascontiguousarray(tx_im, dtype=np.float64)
        tx_re_ptr = <const double *>tx_r_arr.data
        tx_im_ptr = <const double *>tx_i_arr.data
        has_spatial_tx = 1

    cdef int32_t ncheckpoints = 0
    cdef double *cmx_ptr = NULL
    cdef double *cmy_ptr = NULL
    cdef double *cmz_ptr = NULL
    cdef cnp.ndarray[cnp.float64_t, ndim=2] cmx_arr
    cdef cnp.ndarray[cnp.float64_t, ndim=2] cmy_arr
    cdef cnp.ndarray[cnp.float64_t, ndim=2] cmz_arr
    if ckpt_mx is not None:
        cmx_arr = np.ascontiguousarray(ckpt_mx, dtype=np.float64)
        cmy_arr = np.ascontiguousarray(ckpt_my, dtype=np.float64)
        cmz_arr = np.ascontiguousarray(ckpt_mz, dtype=np.float64)
        ncheckpoints = cmx_arr.shape[0]
        if ncheckpoints > 0 and nspins > 0:
            cmx_ptr = <double *>cmx_arr.data
            cmy_ptr = <double *>cmy_arr.data
            cmz_ptr = <double *>cmz_arr.data

    cdef const bloch_op_t *ops_ptr = <const bloch_op_t *>ops.data if nops > 0 else NULL
    cdef const bloch_rf_step_t *rf_ptr = (
        <const bloch_rf_step_t *>rf_steps.data if nrf_steps > 0 else NULL
    )
    cdef const double *demod_re_ptr = <const double *>adc_demod_re.data if nadc > 0 else NULL
    cdef const double *demod_im_ptr = <const double *>adc_demod_im.data if nadc > 0 else NULL
    cdef double *sig_re_ptr = <double *>sig_re.data if nadc > 0 else NULL
    cdef double *sig_im_ptr = <double *>sig_im.data if nadc > 0 else NULL
    cdef double gpu_seconds = 0.0

    cdef int status
    with nogil:
        status = bloch_metal_run(
            <const double *>px.data if nspins > 0 else NULL,
            <const double *>py.data if nspins > 0 else NULL,
            <const double *>pz.data if nspins > 0 else NULL,
            <const double *>r1.data if nspins > 0 else NULL,
            <const double *>r2.data if nspins > 0 else NULL,
            <const double *>df.data if nspins > 0 else NULL,
            <const double *>pd.data if nspins > 0 else NULL,
            eq_ptr,
            tx_re_ptr, tx_im_ptr, has_spatial_tx,
            <const double *>rx_re.data if nspins > 0 else NULL,
            <const double *>rx_im.data if nspins > 0 else NULL,
            ncoils,
            <double *>mx.data if nspins > 0 else NULL,
            <double *>my.data if nspins > 0 else NULL,
            <double *>mz.data if nspins > 0 else NULL,
            nspins,
            ops_ptr, nops,
            rf_ptr, nrf_steps,
            n_prop_slots,
            demod_re_ptr, demod_im_ptr,
            sig_re_ptr, sig_im_ptr, nadc,
            cmx_ptr, cmy_ptr, cmz_ptr, ncheckpoints,
            precision_mode,
            &gpu_seconds,
        )
    if status == -2:
        raise RuntimeError("Apple Metal GPU device or shader pipeline is unavailable")
    if status == -3:
        raise MemoryError("Apple Metal backend failed to allocate GPU buffers")
    if status == -4:
        raise RuntimeError("Apple Metal GPU command buffer execution failed")
    if status != 0:
        raise RuntimeError(f"Apple Metal backend returned error status {status}")
    return float(gpu_seconds)
