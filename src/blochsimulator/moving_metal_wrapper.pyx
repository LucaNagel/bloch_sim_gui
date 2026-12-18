# cython: language_level=3, boundscheck=False, wraparound=False, cdivision=True
"""Cython wrapper for Apple Silicon Metal GPU moving-spin executor."""

include "_moving_common.pxi"

API_VERSION = 1
MAX_POOLS = BLOCH_MOV_MAX_POOLS


def is_metal_available() -> bool:
    return bool(bloch_moving_metal_is_available())


def metal_device_info() -> dict | None:
    cdef char name_buf[256]
    cdef uint64_t working_set = 0
    cdef int unified = 0
    cdef int rc = bloch_moving_metal_device_info(name_buf, 256, &working_set, &unified)
    if rc != 0:
        return None
    return {
        "device_name": name_buf.decode("utf-8", errors="replace"),
        "recommended_working_set_bytes": int(working_set),
        "has_unified_memory": bool(unified),
    }


def run_moving_metal(dict payload) -> float:
    cdef dict refs = {}
    cdef bloch_moving_run_t run
    cdef bloch_moving_grid_t grid
    cdef bloch_moving_motion_t motion
    cdef double gpu_s = 0.0
    cdef char err_buf[512]
    err_buf[0] = 0

    _populate_moving_run(payload, refs, &run, &grid, &motion)
    run.gpu_seconds_out = &gpu_s

    cdef int rc
    with nogil:
        rc = bloch_moving_run_metal(&run, err_buf, 512)
    if rc != 0:
        msg = err_buf.decode("utf-8", errors="replace") if err_buf[0] != 0 else f"code {rc}"
        raise RuntimeError(f"bloch_moving_run_metal failed ({rc}): {msg}")
    return float(gpu_s)
