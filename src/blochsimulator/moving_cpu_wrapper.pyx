# cython: language_level=3, boundscheck=False, wraparound=False, cdivision=True
"""Cython wrapper for strict Float64 CPU moving-spin executor."""

include "_moving_common.pxi"

API_VERSION = 1
MAX_POOLS = BLOCH_MOV_MAX_POOLS


def run_moving_cpu(dict payload) -> int:
    cdef dict refs = {}
    cdef bloch_moving_run_t run
    cdef bloch_moving_grid_t grid
    cdef bloch_moving_motion_t motion
    _populate_moving_run(payload, refs, &run, &grid, &motion)

    cdef int rc
    with nogil:
        rc = bloch_moving_run_cpu(&run)
    if rc != 0:
        raise RuntimeError(f"bloch_moving_run_cpu failed with code {rc}")
    return rc
