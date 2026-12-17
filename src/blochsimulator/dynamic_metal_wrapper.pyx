"""Cython wrapper for the Apple Metal GPU multi-pool dynamic Bloch backend."""

import numpy as np
cimport numpy as cnp
from libc.stdint cimport int8_t, int32_t, int64_t, uint64_t
from libc.string cimport memset

cnp.import_array()


cdef extern from "dynamic_spin_major.h":
    int DSM_MAX_POOLS

    ctypedef struct dsm_curve:
        int32_t n
        int32_t step
        int32_t hold
        const double *times_s
        const double *values

    ctypedef struct dsm_chunk:
        int64_t nspins
        int32_t ncoils
        int32_t n_threads
        int32_t n_blocks
        int32_t npools
        int32_t track_concentration
        int32_t has_sources
        int32_t concentration_sources
        int32_t ideal_crush
        double r1[6]
        double t2_s[6]
        double pool_offset_hz[6]
        double equilibrium
        const double *positions_m
        const double *b0_hz
        const double *pool_b0_hz
        const double *conversion
        const double *delivery
        const double *rx
        const double *weights
        const double *tx
        double *transverse
        double *state
        double *concentration
        double *checkpoints
        int64_t n_checkpoints
        int32_t n_groups
        const double *group_half_s
        const int8_t *group_conversion
        int32_t n_intervals
        const int32_t *interval_group
        const int32_t *interval_rf
        const int32_t *interval_gradient
        const int32_t *interval_source
        const double *interval_phase_s
        int32_t n_rf
        int32_t n_gradient
        int32_t n_source
        const double *rf_table
        const double *rf_inputs
        const double *gradient_table
        const double *source_table
        int32_t spatial_sources
        int32_t spatial_mode
        const double *interval_time_s
        const double *arrival_delay_s
        dsm_curve rate_curve
        dsm_curve polarization_curve
        const double *washout_loss
        const int32_t *washout_compartment
        int32_t washout_compartments
        const int32_t *interval_washout
        int32_t n_washout
        const double *washout_table
        const int32_t *relaxation_compartment
        int32_t relaxation_compartments
        const int32_t *group_relaxation
        int32_t n_relaxation
        const double *relaxation_table
        const int32_t *relaxation_group
        int32_t n_relaxation_groups
        const double *relaxation_groups
        const double *spin_equilibrium
        int64_t n_actions
        const int64_t *action_offsets
        const int8_t *action_kinds
        const int64_t *action_payloads
        int64_t adc_first_payload
        int64_t adc_payload_count
        double *adc_signal
        int32_t n_segments
        const int32_t *segment_first
        const int32_t *segment_end
        const int32_t *segment_entry
        const int64_t *segment_basis
        const double *segment_sources
        const double *segment_phase
        int64_t n_basis_rows
        const double *basis_rows
        int32_t n_propagators
        double *propagators
        double *build_seconds
        int64_t *stepwise_tiles


cdef extern from "bloch_dynamic_metal.h":
    ctypedef struct dsm_metal_session:
        pass

    ctypedef struct dsm_metal_device_info_t:
        int available
        char device_name[128]
        uint64_t recommended_max_working_set_bytes
        int has_unified_memory
        int max_threads_per_threadgroup

    int dsm_metal_query_device(dsm_metal_device_info_t *info) nogil

    dsm_metal_session *dsm_metal_session_create(
        const dsm_chunk *init_chunk,
        int32_t n_propagators,
        char *err_buf,
        size_t err_buf_size
    ) nogil

    int dsm_metal_session_run_chunk(
        dsm_metal_session *session,
        const dsm_chunk *chunk,
        double *gpu_seconds,
        double *build_seconds,
        int64_t *stepwise_spins,
        char *err_buf,
        size_t err_buf_size
    ) nogil

    int dsm_metal_session_sync_state(
        dsm_metal_session *session,
        double *transverse,
        double *state,
        double *concentration
    ) nogil

    void dsm_metal_session_destroy(dsm_metal_session *session) nogil


API_VERSION = 1
MAX_POOLS = DSM_MAX_POOLS
SPATIAL_TX_SUPPORTED = True
MULTI_POOL_SUPPORTED = True
SPATIAL_INFLOW_SUPPORTED = True
RF_CACHE_MULTI_POOL_SUPPORTED = True
RF_CACHE_PHASE_SUPPORTED = True
WASHOUT_SUPPORTED = True
CONTRAST_RELAXATION_SUPPORTED = True
SINGLE_POOL_SUPPORTED = True
SPIN_RELAXATION_SUPPORTED = True

cdef double _empty_storage[8]


cdef void *_data(object array, object dtype, tuple shape, str name) except NULL:
    if not isinstance(array, np.ndarray):
        raise TypeError(f"{name} must be a NumPy array")
    if array.dtype != dtype:
        raise TypeError(f"{name} must have dtype {np.dtype(dtype)}")
    if not array.flags.c_contiguous:
        raise ValueError(f"{name} must be C-contiguous")
    if len(shape) != array.ndim:
        raise ValueError(f"{name} must have {len(shape)} dimensions")
    for axis, expected in enumerate(shape):
        if expected is not None and array.shape[axis] != expected:
            raise ValueError(
                f"{name} has shape {array.shape}, expected {shape}")
    if array.size == 0:
        return <void *>_empty_storage
    return cnp.PyArray_DATA(<cnp.ndarray>array)


cdef void *_writable(object array, object dtype, tuple shape, str name) except NULL:
    cdef void *pointer = _data(array, dtype, shape, name)
    if not array.flags.writeable:
        raise ValueError(f"{name} must be writable")
    return pointer


cdef object _curve(dsm_curve *target, object curve, str name):
    if curve is None:
        target.n = 0
        target.step = 0
        target.hold = 0
        target.times_s = NULL
        target.values = NULL
        return None
    times, values, step, hold = curve
    times = np.ascontiguousarray(times, dtype=np.float64)
    values = np.ascontiguousarray(values, dtype=np.float64)
    if times.ndim != 1 or times.shape[0] < 1 or values.shape != times.shape:
        raise ValueError(f"{name} needs matching one-dimensional knots")
    if times.shape[0] >= 2**31:
        raise ValueError(f"{name} has too many knots")
    target.n = <int32_t>times.shape[0]
    target.step = bool(step)
    target.hold = bool(hold)
    target.times_s = <const double *>_data(times, np.float64, (None,), name)
    target.values = <const double *>_data(values, np.float64, (None,), name)
    return (times, values)


def is_metal_available():
    """Return True if an Apple Metal GPU device is available."""
    cdef dsm_metal_device_info_t info
    dsm_metal_query_device(&info)
    return bool(info.available)


def metal_device_info():
    """Return dictionary describing the active Apple Metal GPU device."""
    cdef dsm_metal_device_info_t info
    dsm_metal_query_device(&info)
    return {
        "available": bool(info.available),
        "device_name": info.device_name.decode("utf-8", errors="replace"),
        "recommended_max_working_set_bytes": int(info.recommended_max_working_set_bytes),
        "has_unified_memory": bool(info.has_unified_memory),
        "max_threads_per_threadgroup": int(info.max_threads_per_threadgroup),
    }


cdef class MetalDynamicSession:
    """Persistent GPU session keeping spin inputs, state, and RF propagators resident."""

    cdef dsm_metal_session *_session
    cdef Py_ssize_t _nspins
    cdef Py_ssize_t _npools
    cdef Py_ssize_t _ncoils
    cdef bint _track_conc
    cdef bint _has_spatial_tx
    cdef bint _spatial_sources
    cdef bint _has_washout_gains
    cdef bint _has_contrast
    cdef int32_t _n_propagators
    cdef double _gpu_seconds
    cdef double _build_seconds
    cdef int64_t _stepwise_spins

    def __cinit__(
        self,
        *,
        positions_m,
        b0_hz,
        conversion,
        delivery,
        rx_sensitivities,
        signal_weights,
        transverse_state,
        state,
        concentration_state,
        r1,
        t2_s,
        pool_offset_hz,
        double equilibrium,
        bint ideal_crush,
        bint concentration_sources,
        int n_propagators=0,
        tx_sensitivity=None,
        arrival_delay_s=None,
        int spatial_mode=0,
        rate_curve=None,
        polarization_curve=None,
        pool_b0_hz=None,
        washout_loss=None,
        washout_compartment=None,
        relaxation_compartment=None,
        relaxation_table=None,
        relaxation_group=None,
        relaxation_groups=None,
        spin_equilibrium=None,
    ):
        cdef dsm_chunk chunk
        cdef char err_buf[512]
        cdef Py_ssize_t nspins = conversion.shape[1]
        cdef Py_ssize_t npools = conversion.shape[0] + 1
        cdef Py_ssize_t ncoils = rx_sensitivities.shape[0]

        self._session = NULL
        self._nspins = nspins
        self._npools = npools
        self._ncoils = ncoils
        self._track_conc = concentration_state is not None
        self._has_spatial_tx = tx_sensitivity is not None
        self._spatial_sources = arrival_delay_s is not None
        self._has_washout_gains = washout_compartment is not None
        self._has_contrast = relaxation_compartment is not None
        self._n_propagators = n_propagators
        self._gpu_seconds = 0.0
        self._build_seconds = 0.0
        self._stepwise_spins = 0

        if npools < 1 or npools > DSM_MAX_POOLS:
            raise ValueError(f"dynamic Metal backend supports 1 to {DSM_MAX_POOLS} pools")

        r1 = np.asarray(r1, dtype=np.float64)
        t2_s = np.asarray(t2_s, dtype=np.float64)
        pool_offset_hz = np.asarray(pool_offset_hz, dtype=np.float64)
        if (r1.shape != (npools,) or t2_s.shape != (npools,) or
                pool_offset_hz.shape != (npools,)):
            raise ValueError("r1, t2_s and pool_offset_hz need one entry per pool")

        memset(&chunk, 0, sizeof(chunk))
        chunk.nspins = nspins
        chunk.ncoils = <int32_t>ncoils
        chunk.npools = <int32_t>npools
        chunk.track_concentration = self._track_conc
        chunk.has_sources = delivery is not None
        chunk.concentration_sources = concentration_sources
        chunk.ideal_crush = ideal_crush
        for pool in range(DSM_MAX_POOLS):
            chunk.r1[pool] = float(r1[pool]) if pool < npools else 0.0
            chunk.t2_s[pool] = float(t2_s[pool]) if pool < npools else 1.0
            chunk.pool_offset_hz[pool] = (
                float(pool_offset_hz[pool]) if pool < npools else 0.0
            )
        chunk.equilibrium = equilibrium

        chunk.positions_m = <const double *>_data(
            positions_m, np.float64, (nspins, 3), "positions_m")
        chunk.b0_hz = <const double *>_data(b0_hz, np.float64, (nspins,), "b0_hz")
        chunk.pool_b0_hz = (
            NULL if pool_b0_hz is None else
            <const double *>_data(pool_b0_hz, np.float64, (npools, nspins), "pool_b0_hz"))
        chunk.conversion = <const double *>_data(
            conversion, np.float64, (npools - 1, nspins), "conversion")
        chunk.delivery = (
            NULL if delivery is None else
            <const double *>_data(delivery, np.float64, (nspins,), "delivery"))
        chunk.rx = <const double *>_data(
            rx_sensitivities, np.complex128, (ncoils, nspins), "rx_sensitivities")
        chunk.weights = <const double *>_data(
            signal_weights, np.float64, (nspins,), "signal_weights")
        chunk.tx = (
            NULL if tx_sensitivity is None else
            <const double *>_data(tx_sensitivity, np.complex128, (nspins,), "tx_sensitivity"))
        chunk.transverse = <double *>_writable(
            transverse_state, np.complex128, (npools, nspins), "transverse_state")
        chunk.state = <double *>_writable(
            state, np.float64, (npools, nspins, 3), "state")
        chunk.concentration = (
            NULL if concentration_state is None else
            <double *>_writable(
                concentration_state, np.float64, (npools, nspins, 3),
                "concentration_state"))

        chunk.spatial_sources = self._spatial_sources
        chunk.spatial_mode = spatial_mode
        rate_arrays = _curve(&chunk.rate_curve, None, "rate_curve")
        pol_arrays = _curve(&chunk.polarization_curve, None, "polarization_curve")
        if chunk.spatial_sources:
            if rate_curve is None:
                raise ValueError("delayed inflow needs a rate curve")
            chunk.arrival_delay_s = <const double *>_data(
                arrival_delay_s, np.float64, (nspins,), "arrival_delay_s")
            rate_arrays = _curve(&chunk.rate_curve, rate_curve, "rate_curve")
            pol_arrays = _curve(
                &chunk.polarization_curve, polarization_curve, "polarization_curve")

        chunk.washout_loss = (
            NULL if washout_loss is None else
            <const double *>_data(washout_loss, np.float64, (nspins,), "washout_loss"))
        if washout_compartment is not None:
            chunk.washout_compartment = <const int32_t *>_data(
                washout_compartment, np.int32, (nspins,), "washout_compartment")

        if relaxation_compartment is not None:
            chunk.relaxation_compartment = <const int32_t *>_data(
                relaxation_compartment, np.int32, (nspins,), "relaxation_compartment")
            if relaxation_table is not None:
                chunk.relaxation_compartments = <int32_t>relaxation_table.shape[1]
                chunk.n_relaxation = <int32_t>relaxation_table.shape[0]
                chunk.relaxation_table = <const double *>_data(
                    relaxation_table, np.float64, (None, None, 2), "relaxation_table")

        if relaxation_group is not None:
            if relaxation_groups is None:
                raise ValueError("relaxation groups need a group table")
            chunk.relaxation_group = <const int32_t *>_data(
                relaxation_group, np.int32, (nspins,), "relaxation_group")
            chunk.n_relaxation_groups = <int32_t>relaxation_groups.shape[0]
            chunk.relaxation_groups = <const double *>_data(
                relaxation_groups, np.float64, (None, npools, 2), "relaxation_groups")

        chunk.spin_equilibrium = (
            NULL if spin_equilibrium is None else
            <const double *>_data(
                spin_equilibrium, np.float64, (nspins,), "spin_equilibrium"))

        err_buf[0] = 0
        with nogil:
            self._session = dsm_metal_session_create(
                &chunk, n_propagators, err_buf, sizeof(err_buf))
        if self._session == NULL:
            msg = err_buf.decode("utf-8", errors="replace") or "failed to create Metal session"
            raise RuntimeError(msg)

    def __dealloc__(self):
        if self._session != NULL:
            dsm_metal_session_destroy(self._session)
            self._session = NULL

    def close(self):
        if self._session != NULL:
            dsm_metal_session_destroy(self._session)
            self._session = NULL

    @property
    def gpu_seconds(self):
        return float(self._gpu_seconds)

    @property
    def build_seconds(self):
        return float(self._build_seconds)

    @property
    def stepwise_spins(self):
        return int(self._stepwise_spins)

    def run_chunk(
        self,
        *,
        group_half_s,
        group_conversion,
        interval_group,
        interval_rf,
        interval_gradient,
        interval_source,
        interval_phase_s,
        rf_table,
        gradient_table,
        source_table,
        action_offsets,
        action_kinds,
        action_payloads,
        long long adc_first_payload,
        adc_signal,
        checkpoint_states=None,
        rf_inputs=None,
        interval_time_s=None,
        interval_washout=None,
        washout_table=None,
        group_relaxation=None,
        relaxation_table=None,
        segment_first=None,
        segment_end=None,
        segment_entry=None,
        segment_basis=None,
        segment_sources=None,
        segment_phase=None,
        basis_rows=None,
    ):
        cdef dsm_chunk chunk
        cdef char err_buf[512]
        cdef int status
        cdef double slice_gpu_s = 0.0
        cdef double slice_build_s = 0.0
        cdef int64_t slice_stepwise = 0
        cdef Py_ssize_t n_intervals = interval_group.shape[0]
        cdef Py_ssize_t n_groups = group_half_s.shape[0]
        cdef Py_ssize_t n_checkpoints = 0 if checkpoint_states is None else checkpoint_states.shape[0]
        cdef Py_ssize_t n_segments = 0

        if self._session == NULL:
            raise RuntimeError("MetalDynamicSession is closed")

        memset(&chunk, 0, sizeof(chunk))
        chunk.nspins = self._nspins
        chunk.ncoils = <int32_t>self._ncoils
        chunk.npools = <int32_t>self._npools
        chunk.n_groups = <int32_t>n_groups
        chunk.group_half_s = <const double *>_data(
            group_half_s, np.float64, (n_groups,), "group_half_s")
        chunk.group_conversion = <const int8_t *>_data(
            group_conversion, np.int8, (n_groups,), "group_conversion")
        chunk.n_intervals = <int32_t>n_intervals
        chunk.interval_group = <const int32_t *>_data(
            interval_group, np.int32, (n_intervals,), "interval_group")
        chunk.interval_rf = <const int32_t *>_data(
            interval_rf, np.int32, (n_intervals,), "interval_rf")
        chunk.interval_gradient = <const int32_t *>_data(
            interval_gradient, np.int32, (n_intervals,), "interval_gradient")
        chunk.interval_source = <const int32_t *>_data(
            interval_source, np.int32, (n_intervals,), "interval_source")
        chunk.interval_phase_s = <const double *>_data(
            interval_phase_s, np.float64, (n_intervals, 2), "interval_phase_s")
        chunk.n_rf = <int32_t>rf_table.shape[0]
        chunk.n_gradient = <int32_t>gradient_table.shape[0]
        chunk.n_source = <int32_t>source_table.shape[0]
        chunk.rf_table = <const double *>_data(rf_table, np.float64, (None, 5), "rf_table")
        if self._has_spatial_tx:
            chunk.rf_inputs = <const double *>_data(
                rf_inputs, np.float64, (rf_table.shape[0], 3), "rf_inputs")
        chunk.gradient_table = <const double *>_data(
            gradient_table, np.float64, (None, 3), "gradient_table")
        chunk.source_table = <const double *>_data(
            source_table, np.float64, (None, 8), "source_table")

        if self._spatial_sources:
            chunk.interval_time_s = <const double *>_data(
                interval_time_s, np.float64, (n_intervals, 3), "interval_time_s")

        if self._has_washout_gains and washout_table is not None and interval_washout is not None:
            chunk.washout_compartments = <int32_t>washout_table.shape[2]
            chunk.n_washout = <int32_t>washout_table.shape[0]
            chunk.washout_table = <const double *>_data(
                washout_table, np.float64, (None, 2, None, self._npools, 2), "washout_table")
            chunk.interval_washout = <const int32_t *>_data(
                interval_washout, np.int32, (n_intervals,), "interval_washout")

        if self._has_contrast and relaxation_table is not None and group_relaxation is not None:
            chunk.relaxation_compartments = <int32_t>relaxation_table.shape[1]
            chunk.n_relaxation = <int32_t>relaxation_table.shape[0]
            chunk.relaxation_table = <const double *>_data(
                relaxation_table, np.float64, (None, None, 2), "relaxation_table")
            chunk.group_relaxation = <const int32_t *>_data(
                group_relaxation, np.int32, (n_groups,), "group_relaxation")

        chunk.n_actions = action_kinds.shape[0]
        chunk.action_offsets = <const int64_t *>_data(
            action_offsets, np.int64, (n_intervals + 1,), "action_offsets")
        chunk.action_kinds = <const int8_t *>_data(
            action_kinds, np.int8, (None,), "action_kinds")
        chunk.action_payloads = <const int64_t *>_data(
            action_payloads, np.int64, (chunk.n_actions,), "action_payloads")

        chunk.adc_first_payload = adc_first_payload
        chunk.adc_payload_count = adc_signal.shape[2]
        chunk.adc_signal = <double *>_writable(
            adc_signal, np.complex128, (self._npools, self._ncoils, None), "adc_signal")

        if n_checkpoints > 0:
            chunk.checkpoints = <double *>_writable(
                checkpoint_states, np.float64,
                (n_checkpoints, self._npools, self._nspins, 3), "checkpoint_states")
            chunk.n_checkpoints = n_checkpoints

        if segment_first is not None and segment_first.shape[0] > 0 and self._n_propagators > 0:
            n_segments = segment_first.shape[0]
            chunk.n_segments = <int32_t>n_segments
            chunk.segment_first = <const int32_t *>_data(
                segment_first, np.int32, (n_segments,), "segment_first")
            chunk.segment_end = <const int32_t *>_data(
                segment_end, np.int32, (n_segments,), "segment_end")
            chunk.segment_entry = <const int32_t *>_data(
                segment_entry, np.int32, (n_segments,), "segment_entry")
            chunk.segment_basis = <const int64_t *>_data(
                segment_basis, np.int64, (n_segments,), "segment_basis")
            chunk.segment_sources = <const double *>_data(
                segment_sources, np.float64, (n_segments, 6), "segment_sources")
            if segment_phase is not None:
                chunk.segment_phase = <const double *>_data(
                    segment_phase, np.float64, (n_segments, 2), "segment_phase")
            if basis_rows is not None:
                chunk.n_basis_rows = basis_rows.shape[0]
                chunk.basis_rows = <const double *>_data(
                    basis_rows, np.float64, (None, 3, 4), "basis_rows")
            chunk.n_propagators = self._n_propagators

        err_buf[0] = 0
        with nogil:
            status = dsm_metal_session_run_chunk(
                self._session,
                &chunk,
                &slice_gpu_s,
                &slice_build_s,
                &slice_stepwise,
                err_buf,
                sizeof(err_buf),
            )
        if status != 0:
            msg = err_buf.decode("utf-8", errors="replace") or f"Metal chunk failed ({status})"
            if status == -2:
                raise MemoryError(msg)
            raise RuntimeError(msg)

        self._gpu_seconds += slice_gpu_s
        self._build_seconds += slice_build_s
        self._stepwise_spins += slice_stepwise
        return slice_build_s, int(slice_stepwise)

    def sync_state(self, transverse_state, state, concentration_state=None):
        """Copy GPU-resident spin state back into host NumPy arrays."""
        cdef double *tr_ptr
        cdef double *st_ptr
        cdef double *co_ptr = NULL
        cdef int status

        if self._session == NULL:
            raise RuntimeError("MetalDynamicSession is closed")
        tr_ptr = <double *>_writable(
            transverse_state, np.complex128, (self._npools, self._nspins), "transverse_state")
        st_ptr = <double *>_writable(
            state, np.float64, (self._npools, self._nspins, 3), "state")
        if concentration_state is not None:
            co_ptr = <double *>_writable(
                concentration_state, np.float64, (self._npools, self._nspins, 3),
                "concentration_state")
        with nogil:
            status = dsm_metal_session_sync_state(self._session, tr_ptr, st_ptr, co_ptr)
        if status != 0:
            raise RuntimeError("failed to sync dynamic Metal state back to host")
