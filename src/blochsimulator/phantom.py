"""
phantom.py - MRI Phantom classes for heterogeneous tissue simulation

This module provides data structures for representing 2D/3D imaging phantoms
with spatially-varying tissue properties (T1, T2, proton density, frequency offset).

Author: Luca Nagel
Date: 2024/2025
"""

import numpy as np
import warnings
import json
from dataclasses import dataclass, field
from typing import Optional, Tuple, Dict, Union
from pathlib import Path


def _is_broadcast_constant(arr: Optional[np.ndarray]) -> bool:
    """Return True when ``arr`` is a zero-stride broadcast of a single value."""
    return (
        isinstance(arr, np.ndarray)
        and arr.size > 0
        and all(stride == 0 for stride in arr.strides)
    )


def _extract_active_scalar_map(
    arr: Optional[np.ndarray],
    active_indices: np.ndarray,
    n_active: int,
    all_active: bool,
    *,
    default_value,
    dtype,
) -> np.ndarray:
    """Extract 1D active-voxel values from a dense, broadcast, or omitted map."""
    if arr is None:
        return np.full(n_active, default_value, dtype=dtype)
    if _is_broadcast_constant(arr):
        return np.full(n_active, arr.flat[0], dtype=dtype)
    if all_active:
        return np.array(arr.ravel(), dtype=dtype, copy=True)
    return np.asarray(arr.reshape(-1)[active_indices], dtype=dtype)


class _LazyDefaultMap:
    """Data descriptor that lazily materializes default optional Phantom maps."""

    def __init__(self, name: str, factory):
        self.name = name
        self.factory = factory

    def __get__(self, obj, objtype=None):
        if obj is None:
            return None
        value = obj.__dict__.get(self.name)
        if value is None:
            value = self.factory(obj)
            obj.__dict__[self.name] = value
        return value

    def __set__(self, obj, value):
        if value is None or value is self:
            obj.__dict__.pop(self.name, None)
        else:
            obj.__dict__[self.name] = value


def _default_m0_map(phantom: "Phantom") -> np.ndarray:
    arr = np.zeros((*phantom.shape, 3), dtype=np.float64)
    arr[..., 2] = 1.0
    return arr


@dataclass
class Phantom:
    """
    MRI phantom with spatially-varying tissue properties.

    A Phantom represents a 1D, 2D, or 3D imaging object where each voxel
    can have different T1, T2, proton density, and frequency offset values.
    This enables realistic simulation of heterogeneous tissue.

    Attributes
    ----------
    shape : tuple
        Spatial dimensions: (nx,) for 1D, (nx, ny) for 2D, or (nx, ny, nz) for 3D
    fov : tuple
        Field of view in meters for each dimension
    t1_map : ndarray
        T1 relaxation times in seconds, shape matches `shape`
    t2_map : ndarray
        T2 relaxation times in seconds, shape matches `shape`
    pd_map : ndarray, optional
        Proton density (relative), range [0, 1]. Default: all ones
    df_map : ndarray, optional
        Off-resonance frequency in Hz (for B0 inhomogeneity). Default: all zeros
    tx_sensitivity_map : ndarray, optional
        Dimensionless complex single-transmit B1+ scaling, shape matches `shape`.
    rx_sensitivity_maps : ndarray, optional
        Dimensionless complex receive profiles, shape `(n_coils, *shape)`.
    m0_map : ndarray, optional
        Initial magnetization, shape (*shape, 3) for [Mx, My, Mz]. Default: [0, 0, 1]
    mask : ndarray, optional
        Boolean mask indicating tissue vs. background. Default: all True
    name : str, optional
        Descriptive name for the phantom
    metadata : dict, optional
        Additional metadata (field strength, creation info, etc.)
    positions_m : ndarray, optional
        Explicit spin positions in metres, shape ``(n, 3)``, for a 1D phantom
        of shape ``(n,)``. Use :meth:`from_positions`. Such a phantom is a set
        of free spins (probes, point sources), not a voxel grid: ``fov`` is
        a placeholder, it has no voxel cell or volume, and it cannot be
        saved.

    Examples
    --------
    >>> # Create a simple 2D phantom
    >>> t1 = np.ones((64, 64)) * 1.0  # 1 second T1
    >>> t2 = np.ones((64, 64)) * 0.1  # 100 ms T2
    >>> phantom = Phantom(
    ...     shape=(64, 64),
    ...     fov=(0.24, 0.24),  # 240 mm FOV
    ...     t1_map=t1,
    ...     t2_map=t2
    ... )
    >>> print(f"Phantom has {phantom.nvoxels} voxels")
    Phantom has 4096 voxels
    """

    shape: Tuple[int, ...]
    fov: Tuple[float, ...]
    t1_map: np.ndarray
    t2_map: np.ndarray
    pd_map: Optional[np.ndarray] = _LazyDefaultMap(
        "pd_map", lambda p: np.ones(p.shape, dtype=np.float64)
    )
    df_map: Optional[np.ndarray] = _LazyDefaultMap(
        "df_map", lambda p: np.array(p.effective_df_map, dtype=np.float64, copy=True)
    )
    b0_map: Optional[np.ndarray] = _LazyDefaultMap(
        "b0_map", lambda p: np.zeros(p.shape, dtype=np.float64)
    )
    chemical_shift_map: Optional[np.ndarray] = _LazyDefaultMap(
        "chemical_shift_map", lambda p: np.zeros(p.shape, dtype=np.float64)
    )
    m0_map: Optional[np.ndarray] = _LazyDefaultMap("m0_map", _default_m0_map)
    mask: Optional[np.ndarray] = _LazyDefaultMap(
        "mask", lambda p: np.ones(p.shape, dtype=bool)
    )
    name: str = "Phantom"
    metadata: Dict = field(default_factory=dict)
    tx_sensitivity_map: Optional[np.ndarray] = _LazyDefaultMap(
        "tx_sensitivity_map", lambda p: np.ones(p.shape, dtype=np.complex128)
    )
    rx_sensitivity_maps: Optional[np.ndarray] = _LazyDefaultMap(
        "rx_sensitivity_maps", lambda p: np.ones((1, *p.shape), dtype=np.complex128)
    )
    coordinate_system: str = "object_xyz"
    affine_ijk_to_xyz_m: Optional[np.ndarray] = None
    positions_m: Optional[np.ndarray] = field(default=None, repr=False)

    # Lazily materialized coordinate caches (populated on first access)
    _positions: Optional[np.ndarray] = field(default=None, init=False, repr=False)
    _x: Optional[np.ndarray] = field(default=None, init=False, repr=False)
    _y: Optional[np.ndarray] = field(default=None, init=False, repr=False)
    _z: Optional[np.ndarray] = field(default=None, init=False, repr=False)

    def __post_init__(self):
        """Validate inputs and compute derived quantities."""
        self._validate()
        self._set_defaults()
        self._compute_coordinates()

    def _validate(self):
        """Validate phantom configuration."""
        # Check dimensions
        ndim = len(self.shape)
        if ndim not in (1, 2, 3):
            raise ValueError(
                f"Phantom must be 1D, 2D, or 3D. Got {ndim}D shape: {self.shape}"
            )

        if len(self.fov) != ndim:
            raise ValueError(
                f"FOV dimensions ({len(self.fov)}) must match shape dimensions ({ndim})"
            )
        if not str(self.coordinate_system).strip():
            raise ValueError("coordinate_system must not be empty")
        if self.affine_ijk_to_xyz_m is not None:
            affine = np.asarray(self.affine_ijk_to_xyz_m, dtype=np.float64)
            if affine.shape != (4, 4) or not np.all(np.isfinite(affine)):
                raise ValueError("affine_ijk_to_xyz_m must be a finite 4x4 matrix")

        # Check T1/T2 maps
        if self.t1_map.shape != self.shape:
            raise ValueError(
                f"T1 map shape {self.t1_map.shape} doesn't match phantom shape {self.shape}"
            )

        if self.t2_map.shape != self.shape:
            raise ValueError(
                f"T2 map shape {self.t2_map.shape} doesn't match phantom shape {self.shape}"
            )

        # Check optional maps (inspect __dict__ to avoid materializing lazy defaults)
        pd_map = self.__dict__.get("pd_map")
        df_map = self.__dict__.get("df_map")
        b0_map = self.__dict__.get("b0_map")
        chemical_shift_map = self.__dict__.get("chemical_shift_map")
        tx_sensitivity_map = self.__dict__.get("tx_sensitivity_map")
        rx_sensitivity_maps = self.__dict__.get("rx_sensitivity_maps")
        mask = self.__dict__.get("mask")
        m0_map = self.__dict__.get("m0_map")

        if pd_map is not None and pd_map.shape != self.shape:
            raise ValueError(
                f"PD map shape {pd_map.shape} doesn't match phantom shape {self.shape}"
            )

        if df_map is not None and df_map.shape != self.shape:
            raise ValueError(
                f"DF map shape {df_map.shape} doesn't match phantom shape {self.shape}"
            )

        if b0_map is not None and b0_map.shape != self.shape:
            raise ValueError(
                f"B0 map shape {b0_map.shape} doesn't match phantom shape {self.shape}"
            )

        if chemical_shift_map is not None and chemical_shift_map.shape != self.shape:
            raise ValueError(
                "Chemical-shift map shape "
                f"{chemical_shift_map.shape} doesn't match phantom shape {self.shape}"
            )

        if tx_sensitivity_map is not None and tx_sensitivity_map.shape != self.shape:
            raise ValueError(
                "Tx sensitivity map shape "
                f"{tx_sensitivity_map.shape} doesn't match phantom shape {self.shape}"
            )

        if rx_sensitivity_maps is not None:
            expected_rx_shape = (rx_sensitivity_maps.shape[0], *self.shape)
            if (
                rx_sensitivity_maps.ndim != len(self.shape) + 1
                or rx_sensitivity_maps.shape[0] < 1
                or rx_sensitivity_maps.shape != expected_rx_shape
            ):
                raise ValueError(
                    "Rx sensitivity maps must have shape "
                    f"(n_coils, {', '.join(map(str, self.shape))})"
                )

        if df_map is not None and (
            b0_map is not None or chemical_shift_map is not None
        ):
            raise ValueError(
                "df_map is the legacy total off-resonance input and cannot be "
                "combined with b0_map or chemical_shift_map"
            )

        if mask is not None and mask.shape != self.shape:
            raise ValueError(
                f"Mask shape {mask.shape} doesn't match phantom shape {self.shape}"
            )

        if m0_map is not None:
            expected_m0_shape = (*self.shape, 3)
            if m0_map.shape != expected_m0_shape:
                raise ValueError(
                    f"M0 map shape {m0_map.shape} should be {expected_m0_shape}"
                )

        if self.positions_m is not None:
            if ndim != 1:
                raise ValueError("positions_m requires a 1D phantom shape (n,)")
            positions = np.array(self.positions_m, dtype=np.float64, copy=True)
            if positions.shape != (self.shape[0], 3):
                raise ValueError(
                    f"positions_m shape {positions.shape} should be "
                    f"{(self.shape[0], 3)}"
                )
            if not np.all(np.isfinite(positions)):
                raise ValueError("positions_m must be finite")
            positions.setflags(write=False)
            self.positions_m = positions

    def _set_defaults(self):
        """Normalize explicit inputs and defer allocation of default maps."""
        pd_map = self.__dict__.get("pd_map")
        if pd_map is not None:
            self.__dict__["pd_map"] = np.asarray(pd_map, dtype=np.float64)

        # Split off-resonance into physically distinct maps.  Keep df_map as a
        # lazily constructed compatibility view for older callers.
        df_map = self.__dict__.pop("df_map", None)
        if df_map is not None:
            warnings.warn(
                "df_map is deprecated; use b0_map and chemical_shift_map",
                DeprecationWarning,
                stacklevel=2,
            )
            self.__dict__["b0_map"] = np.asarray(df_map, dtype=np.float64).copy()
            self.__dict__.pop("chemical_shift_map", None)
        else:
            b0_map = self.__dict__.get("b0_map")
            if b0_map is not None:
                self.__dict__["b0_map"] = np.asarray(b0_map, dtype=np.float64)
            cs_map = self.__dict__.get("chemical_shift_map")
            if cs_map is not None:
                self.__dict__["chemical_shift_map"] = np.asarray(
                    cs_map, dtype=np.float64
                )

        # Dimensionless complex B1+ scaling and receive profiles.  Default unity
        # maps are materialized lazily if accessed directly.
        tx_map = self.__dict__.get("tx_sensitivity_map")
        if tx_map is not None:
            self.__dict__["tx_sensitivity_map"] = np.asarray(
                tx_map, dtype=np.complex128
            )
        rx_maps = self.__dict__.get("rx_sensitivity_maps")
        if rx_maps is not None:
            self.__dict__["rx_sensitivity_maps"] = np.asarray(
                rx_maps, dtype=np.complex128
            )

        m0_map = self.__dict__.get("m0_map")
        if m0_map is not None:
            self.__dict__["m0_map"] = np.asarray(m0_map, dtype=np.float64)

        mask = self.__dict__.get("mask")
        if mask is not None:
            self.__dict__["mask"] = np.asarray(mask, dtype=bool)

        if self.affine_ijk_to_xyz_m is None:
            self.affine_ijk_to_xyz_m = self.default_affine(
                self.shape,
                self.fov,
            )
        else:
            self.affine_ijk_to_xyz_m = np.asarray(
                self.affine_ijk_to_xyz_m, dtype=np.float64
            )

    def _compute_coordinates(self):
        """Initialize coordinate state (deferring grid meshgrid until needed)."""
        if self.positions_m is not None:
            self._positions = np.array(self.positions_m, copy=True)
            self._x = self._positions[:, 0].copy()
            self._y = self._positions[:, 1].copy()
            self._z = self._positions[:, 2].copy()
        else:
            self._positions = None
            self._x = None
            self._y = None
            self._z = None

    def _ensure_coordinates(self):
        """Materialize full-grid ``positions``, ``x``, ``y``, ``z`` arrays."""
        if self._positions is not None:
            return
        coords = self.coordinate_vectors(self.shape, self.affine_ijk_to_xyz_m)
        ndim = self.ndim
        if ndim == 1:
            self._x = coords[0]
            self._y = np.zeros(1)
            self._z = np.zeros(1)
            self._positions = np.column_stack(
                [self._x, np.zeros_like(self._x), np.zeros_like(self._x)]
            )
        elif ndim == 2:
            X, Y = np.meshgrid(coords[0], coords[1], indexing="ij")
            self._x = X.ravel()
            self._y = Y.ravel()
            self._z = np.zeros_like(self._x)
            self._positions = np.column_stack([self._x, self._y, self._z])
        else:  # 3D
            X, Y, Z = np.meshgrid(coords[0], coords[1], coords[2], indexing="ij")
            self._x = X.ravel()
            self._y = Y.ravel()
            self._z = Z.ravel()
            self._positions = np.column_stack([self._x, self._y, self._z])

    def _active_positions(self, active_indices: np.ndarray) -> np.ndarray:
        """Compute (n_active, 3) physical positions without building full grids."""
        if self._positions is not None:
            return np.asarray(self._positions[active_indices], dtype=np.float64).copy()
        coords = self.coordinate_vectors(self.shape, self.affine_ijk_to_xyz_m)
        n_active = int(active_indices.size)
        positions = np.zeros((n_active, 3), dtype=np.float64)
        if n_active == 0:
            return positions
        if self.ndim == 1:
            positions[:, 0] = coords[0][active_indices]
        elif self.ndim == 2:
            ix, iy = np.unravel_index(active_indices, self.shape)
            positions[:, 0] = coords[0][ix]
            positions[:, 1] = coords[1][iy]
        else:
            ix, iy, iz = np.unravel_index(active_indices, self.shape)
            positions[:, 0] = coords[0][ix]
            positions[:, 1] = coords[1][iy]
            positions[:, 2] = coords[2][iz]
        return positions

    @property
    def positions(self) -> np.ndarray:
        self._ensure_coordinates()
        return self._positions

    @positions.setter
    def positions(self, value: np.ndarray) -> None:
        self._positions = value

    @property
    def x(self) -> np.ndarray:
        self._ensure_coordinates()
        return self._x

    @x.setter
    def x(self, value: np.ndarray) -> None:
        self._x = value

    @property
    def y(self) -> np.ndarray:
        self._ensure_coordinates()
        return self._y

    @y.setter
    def y(self, value: np.ndarray) -> None:
        self._y = value

    @property
    def z(self) -> np.ndarray:
        self._ensure_coordinates()
        return self._z

    @z.setter
    def z(self, value: np.ndarray) -> None:
        self._z = value

    @classmethod
    def from_positions(
        cls, positions_m: np.ndarray, t1_map: np.ndarray, t2_map: np.ndarray, **kwargs
    ) -> "Phantom":
        """Build a phantom of free spins at explicit positions.

        ``positions_m`` has shape ``(n, 3)`` in metres; every map has shape
        ``(n,)`` (``m0_map`` ``(n, 3)``, ``rx_sensitivity_maps``
        ``(n_coils, n)``). The positions are kept exactly; nothing derives
        them from ``shape`` or ``fov``. ``shape`` and ``fov`` are set here.
        """
        positions = np.asarray(positions_m, dtype=np.float64)
        if positions.ndim != 2 or positions.shape[1] != 3 or positions.shape[0] < 1:
            raise ValueError("positions_m must have shape (n, 3) with n >= 1")
        for key in ("shape", "fov", "affine_ijk_to_xyz_m"):
            if key in kwargs:
                raise TypeError(f"from_positions() sets {key} itself")
        return cls(
            shape=(positions.shape[0],),
            fov=(1.0,),
            t1_map=t1_map,
            t2_map=t2_map,
            positions_m=positions,
            **kwargs,
        )

    @property
    def has_explicit_positions(self) -> bool:
        """True for free-spin phantoms built with explicit ``positions_m``."""
        return self.positions_m is not None

    @staticmethod
    def default_affine(shape: Tuple[int, ...], fov: Tuple[float, ...]) -> np.ndarray:
        """Return the current object-space voxel-center affine in metres."""
        affine = np.eye(4, dtype=np.float64)
        for axis, (count, extent) in enumerate(zip(shape, fov)):
            voxel_size = float(extent) / int(count)
            affine[axis, axis] = voxel_size
            affine[axis, 3] = -float(extent) / 2.0 + voxel_size / 2.0
        return affine

    @staticmethod
    def coordinate_vectors(
        shape: Tuple[int, ...],
        affine_ijk_to_xyz_m: np.ndarray,
    ) -> Tuple[np.ndarray, ...]:
        """Return 1D physical coordinate vectors for axis-aligned grids."""
        affine = np.asarray(affine_ijk_to_xyz_m, dtype=np.float64)
        coords = []
        for axis, count in enumerate(shape):
            indices = np.arange(int(count), dtype=np.float64)
            coords.append(affine[axis, axis] * indices + affine[axis, 3])
        return tuple(coords)

    @property
    def effective_df_map(self) -> np.ndarray:
        """Total off-resonance in Hz: static B0 plus chemical shift."""
        b0 = self.__dict__.get("b0_map")
        chemical = self.__dict__.get("chemical_shift_map")
        b0_zero = b0 is None or (
            _is_broadcast_constant(b0) and float(b0.flat[0]) == 0.0
        )
        cs_zero = chemical is None or (
            _is_broadcast_constant(chemical) and float(chemical.flat[0]) == 0.0
        )
        if b0_zero and cs_zero:
            return np.zeros(self.shape, dtype=np.float64)
        if b0_zero:
            return np.array(chemical, dtype=np.float64, copy=True)
        if cs_zero:
            return np.array(b0, dtype=np.float64, copy=True)
        if _is_broadcast_constant(b0) and _is_broadcast_constant(chemical):
            return np.full(
                self.shape,
                float(b0.flat[0]) + float(chemical.flat[0]),
                dtype=np.float64,
            )
        return np.asarray(b0, dtype=np.float64) + np.asarray(chemical, dtype=np.float64)

    @property
    def ndim(self) -> int:
        """Number of spatial dimensions."""
        return len(self.shape)

    @property
    def nvoxels(self) -> int:
        """Total number of voxels."""
        return int(np.prod(self.shape))

    @property
    def n_active(self) -> int:
        """Number of active (non-masked) voxels."""
        mask = self.__dict__.get("mask")
        if mask is None:
            return self.nvoxels
        return int(np.count_nonzero(mask))

    @property
    def n_rx_coils(self) -> int:
        """Number of receive sensitivity maps."""
        rx = self.__dict__.get("rx_sensitivity_maps")
        if rx is None:
            return 1
        return int(rx.shape[0])

    @property
    def resolution(self) -> Tuple[float, ...]:
        """Voxel size in meters for each dimension."""
        return tuple(f / n for f, n in zip(self.fov, self.shape))

    @property
    def voxel_volume_m3(self) -> float:
        """Physical voxel volume in m³ for a 3D phantom."""
        if self.has_explicit_positions:
            raise ValueError("a phantom with explicit positions has no voxel volume")
        if self.ndim != 3:
            raise ValueError(
                "voxel volume requires a 3D phantom with explicit slice thickness"
            )
        return float(np.prod(self.resolution))

    def get_flat_properties(self) -> Dict[str, np.ndarray]:
        """
        Return flattened arrays for simulation.

        All property maps are flattened to 1D arrays suitable for
        passing to the simulation core.

        Returns
        -------
        dict
            Dictionary with keys:
            - 'positions': (nvoxels, 3) array of [x, y, z] coordinates in meters
            - 't1': (nvoxels,) array of T1 values in seconds
            - 't2': (nvoxels,) array of T2 values in seconds
            - 'pd': (nvoxels,) array of proton density values
            - 'df': (nvoxels,) array of frequency offsets in Hz
            - 'tx_sensitivity': (nvoxels,) complex B1+ scaling
            - 'rx_sensitivities': (n_coils, nvoxels) complex receive profiles
            - 'm0': (nvoxels, 3) array of initial magnetization [Mx, My, Mz]
            - 'mask': (nvoxels,) boolean array
        """
        return {
            "positions": self.positions.copy(),
            "t1": self.t1_map.ravel().copy(),
            "t2": self.t2_map.ravel().copy(),
            "pd": self.pd_map.ravel().copy(),
            "df": self.effective_df_map.ravel().copy(),
            "b0": self.b0_map.ravel().copy(),
            "chemical_shift": self.chemical_shift_map.ravel().copy(),
            "tx_sensitivity": self.tx_sensitivity_map.ravel().copy(),
            "rx_sensitivities": self.rx_sensitivity_maps.reshape(
                self.n_rx_coils, -1
            ).copy(),
            "m0": self.m0_map.reshape(-1, 3).copy(),
            "mask": self.mask.ravel().copy(),
        }

    def get_active_properties(self) -> Dict[str, np.ndarray]:
        """
        Return flattened arrays for active (non-masked) voxels only.

        Returns
        -------
        dict
            Same structure as get_flat_properties(), but only including
            voxels where mask is True.
        """
        mask = self.__dict__.get("mask")
        if mask is None:
            n_active = self.nvoxels
            active_indices = np.arange(n_active, dtype=np.int64)
            all_active = True
        else:
            active_indices = np.flatnonzero(mask.reshape(-1))
            n_active = int(active_indices.size)
            all_active = n_active == self.nvoxels

        b0 = _extract_active_scalar_map(
            self.__dict__.get("b0_map"),
            active_indices,
            n_active,
            all_active,
            default_value=0.0,
            dtype=np.float64,
        )
        chemical_shift = _extract_active_scalar_map(
            self.__dict__.get("chemical_shift_map"),
            active_indices,
            n_active,
            all_active,
            default_value=0.0,
            dtype=np.float64,
        )
        rx_arr = self.__dict__.get("rx_sensitivity_maps")
        if rx_arr is None:
            rx_active = np.ones((1, n_active), dtype=np.complex128)
        elif all_active:
            rx_active = np.array(
                rx_arr.reshape(rx_arr.shape[0], -1), dtype=np.complex128, copy=True
            )
        else:
            rx_active = np.asarray(
                rx_arr.reshape(rx_arr.shape[0], -1)[:, active_indices],
                dtype=np.complex128,
            )

        m0_arr = self.__dict__.get("m0_map")
        if m0_arr is None:
            m0_active = np.zeros((n_active, 3), dtype=np.float64)
            m0_active[:, 2] = 1.0
        elif all_active:
            m0_active = np.array(m0_arr.reshape(-1, 3), dtype=np.float64, copy=True)
        else:
            m0_active = np.asarray(
                m0_arr.reshape(-1, 3)[active_indices], dtype=np.float64
            )

        return {
            "positions": self._active_positions(active_indices),
            "t1": _extract_active_scalar_map(
                self.t1_map,
                active_indices,
                n_active,
                all_active,
                default_value=1.0,
                dtype=np.float64,
            ),
            "t2": _extract_active_scalar_map(
                self.t2_map,
                active_indices,
                n_active,
                all_active,
                default_value=0.1,
                dtype=np.float64,
            ),
            "pd": _extract_active_scalar_map(
                self.__dict__.get("pd_map"),
                active_indices,
                n_active,
                all_active,
                default_value=1.0,
                dtype=np.float64,
            ),
            "df": b0 + chemical_shift,
            "b0": b0,
            "chemical_shift": chemical_shift,
            "tx_sensitivity": _extract_active_scalar_map(
                self.__dict__.get("tx_sensitivity_map"),
                active_indices,
                n_active,
                all_active,
                default_value=1.0 + 0.0j,
                dtype=np.complex128,
            ),
            "rx_sensitivities": rx_active,
            "m0": m0_active,
            "mask": np.ones(n_active, dtype=bool),
            "indices": active_indices,
        }

    def reshape_result(
        self, flat_array: np.ndarray, has_time: bool = True
    ) -> np.ndarray:
        """
        Reshape flat simulation result back to phantom shape.

        Parameters
        ----------
        flat_array : ndarray
            Flattened result from simulation.
            Shape: (ntime, nvoxels) if has_time=True, else (nvoxels,)
        has_time : bool
            Whether the first dimension is time.

        Returns
        -------
        ndarray
            Reshaped array with shape (*self.shape,) or (ntime, *self.shape)
        """
        if has_time:
            ntime = flat_array.shape[0]
            return flat_array.reshape((ntime,) + self.shape)
        else:
            return flat_array.reshape(self.shape)

    def reconstruct_from_active(
        self,
        active_array: np.ndarray,
        indices: np.ndarray,
        has_time: bool = True,
        fill_value: float = 0.0,
    ) -> np.ndarray:
        """
        Reconstruct full phantom-shaped array from active-only simulation result.

        Parameters
        ----------
        active_array : ndarray
            Result for active voxels only.
            Shape: (ntime, n_active) if has_time=True, else (n_active,)
        indices : ndarray
            Original indices of active voxels (from get_active_properties)
        has_time : bool
            Whether the first dimension is time
        fill_value : float
            Value to use for masked voxels

        Returns
        -------
        ndarray
            Full array with shape (ntime, *self.shape) or (*self.shape,)
        """
        if has_time:
            ntime = active_array.shape[0]
            full = np.full((ntime, self.nvoxels), fill_value, dtype=active_array.dtype)
            full[:, indices] = active_array
            return full.reshape((ntime,) + self.shape)
        else:
            full = np.full(self.nvoxels, fill_value, dtype=active_array.dtype)
            full[indices] = active_array
            return full.reshape(self.shape)

    def copy(self) -> "Phantom":
        """Create a deep copy of the phantom."""

        def _copy_opt(name: str):
            arr = self.__dict__.get(name)
            if arr is None:
                return None
            if _is_broadcast_constant(arr):
                return np.broadcast_to(
                    np.asarray(arr.flat[0], dtype=arr.dtype), arr.shape
                )
            return arr.copy()

        return Phantom(
            shape=self.shape,
            fov=self.fov,
            t1_map=(
                np.broadcast_to(
                    np.asarray(self.t1_map.flat[0], dtype=self.t1_map.dtype),
                    self.t1_map.shape,
                )
                if _is_broadcast_constant(self.t1_map)
                else self.t1_map.copy()
            ),
            t2_map=(
                np.broadcast_to(
                    np.asarray(self.t2_map.flat[0], dtype=self.t2_map.dtype),
                    self.t2_map.shape,
                )
                if _is_broadcast_constant(self.t2_map)
                else self.t2_map.copy()
            ),
            pd_map=_copy_opt("pd_map"),
            b0_map=_copy_opt("b0_map"),
            chemical_shift_map=_copy_opt("chemical_shift_map"),
            tx_sensitivity_map=_copy_opt("tx_sensitivity_map"),
            rx_sensitivity_maps=_copy_opt("rx_sensitivity_maps"),
            m0_map=_copy_opt("m0_map"),
            mask=_copy_opt("mask"),
            name=self.name,
            metadata=self.metadata.copy(),
            coordinate_system=self.coordinate_system,
            affine_ijk_to_xyz_m=self.affine_ijk_to_xyz_m.copy(),
            positions_m=self.positions_m,
        )

    def _require_grid(self, action: str) -> None:
        if self.has_explicit_positions:
            raise ValueError(
                f"cannot {action} a phantom with explicit positions; only voxel "
                "grid phantoms are supported"
            )

    def to_xarray(self):
        """Return this phantom as a coordinate-aware ``xarray.Dataset``."""
        import xarray as xr

        self._require_grid("convert")

        spatial_dims = tuple("xyz"[: self.ndim])
        coords = {
            dim: (
                dim,
                values,
                {
                    "units": "m",
                    "long_name": f"{dim} coordinate in {self.coordinate_system}",
                },
            )
            for dim, values in zip(
                spatial_dims,
                self.coordinate_vectors(self.shape, self.affine_ijk_to_xyz_m),
            )
        }
        coords["component"] = ("component", ["mx", "my", "mz"])
        coords["coil"] = ("coil", np.arange(self.n_rx_coils, dtype=np.int64))
        data_vars = {
            "t1": (spatial_dims, self.t1_map, {"units": "s"}),
            "t2": (spatial_dims, self.t2_map, {"units": "s"}),
            "pd": (spatial_dims, self.pd_map, {"units": "relative"}),
            "b0": (spatial_dims, self.b0_map, {"units": "Hz"}),
            "chemical_shift": (
                spatial_dims,
                self.chemical_shift_map,
                {"units": "Hz"},
            ),
            "df": (spatial_dims, self.effective_df_map, {"units": "Hz"}),
            "m0": (
                spatial_dims + ("component",),
                self.m0_map,
                {"units": "relative"},
            ),
            "mask": (spatial_dims, self.mask),
            "tx_sensitivity_real": (spatial_dims, self.tx_sensitivity_map.real),
            "tx_sensitivity_imag": (spatial_dims, self.tx_sensitivity_map.imag),
            "rx_sensitivity_real": (
                ("coil",) + spatial_dims,
                self.rx_sensitivity_maps.real,
            ),
            "rx_sensitivity_imag": (
                ("coil",) + spatial_dims,
                self.rx_sensitivity_maps.imag,
            ),
        }
        return xr.Dataset(
            data_vars=data_vars,
            coords=coords,
            attrs={
                "format": "blochsimulator-phantom-xarray",
                "version": 1,
                "name": self.name,
                "fov_m": np.asarray(self.fov, dtype=np.float64),
                "coordinate_system": self.coordinate_system,
                "affine_ijk_to_xyz_m": self.affine_ijk_to_xyz_m.reshape(-1),
                "metadata_json": json.dumps(self.metadata, default=str),
            },
        )

    @classmethod
    def from_xarray(cls, dataset) -> "Phantom":
        """Create a :class:`Phantom` from a coordinate-aware xarray Dataset."""
        ds = dataset.load()
        spatial_dims = tuple(dim for dim in ("x", "y", "z") if dim in ds.sizes)
        if not spatial_dims:
            raise ValueError("phantom xarray dataset requires at least an x dimension")
        shape = tuple(int(ds.sizes[dim]) for dim in spatial_dims)
        affine_attr = ds.attrs.get("affine_ijk_to_xyz_m")
        if affine_attr is None:
            fov_attr = ds.attrs.get("fov_m")
            if fov_attr is None:
                fov = tuple(
                    float(abs(ds.coords[dim][-1] - ds.coords[dim][0]))
                    * int(ds.sizes[dim])
                    / max(int(ds.sizes[dim]) - 1, 1)
                    for dim in spatial_dims
                )
            else:
                fov = tuple(float(value) for value in np.asarray(fov_attr).ravel())
            affine = cls.default_affine(shape, fov)
        else:
            affine = np.asarray(affine_attr, dtype=np.float64).reshape(4, 4)
            fov_attr = ds.attrs.get("fov_m")
            if fov_attr is None:
                fov = tuple(
                    abs(float(affine[index, index])) * count
                    for index, count in enumerate(shape)
                )
            else:
                fov = tuple(float(value) for value in np.asarray(fov_attr).ravel())
        metadata_json = ds.attrs.get("metadata_json", "{}")
        try:
            metadata = json.loads(metadata_json)
        except TypeError:
            metadata = {}
        tx = np.asarray(ds["tx_sensitivity_real"]) + 1j * np.asarray(
            ds["tx_sensitivity_imag"]
        )
        rx = np.asarray(ds["rx_sensitivity_real"]) + 1j * np.asarray(
            ds["rx_sensitivity_imag"]
        )
        return cls(
            shape=shape,
            fov=fov,
            t1_map=np.asarray(ds["t1"]),
            t2_map=np.asarray(ds["t2"]),
            pd_map=np.asarray(ds["pd"]),
            b0_map=np.asarray(ds["b0"]),
            chemical_shift_map=np.asarray(ds["chemical_shift"]),
            tx_sensitivity_map=tx,
            rx_sensitivity_maps=rx,
            m0_map=np.asarray(ds["m0"]),
            mask=np.asarray(ds["mask"], dtype=bool),
            name=str(ds.attrs.get("name", "Phantom")),
            metadata=metadata,
            coordinate_system=str(ds.attrs.get("coordinate_system", "object_xyz")),
            affine_ijk_to_xyz_m=affine,
        )

    def save(self, filename: Union[str, Path]):
        """
        Save phantom to file.

        Supports .npz (NumPy) and .h5 (HDF5) formats.

        Parameters
        ----------
        filename : str or Path
            Output filename. Extension determines format.
        """
        self._require_grid("save")
        filename = Path(filename)

        data = {
            "shape": np.array(self.shape),
            "fov": np.array(self.fov),
            "t1_map": self.t1_map,
            "t2_map": self.t2_map,
            "pd_map": self.pd_map,
            "df_map": self.effective_df_map,
            "b0_map": self.b0_map,
            "chemical_shift_map": self.chemical_shift_map,
            "tx_sensitivity_map": self.tx_sensitivity_map,
            "rx_sensitivity_maps": self.rx_sensitivity_maps,
            "m0_map": self.m0_map,
            "mask": self.mask,
            "name": np.array(self.name),
            "coordinate_system": np.array(self.coordinate_system),
            "affine_ijk_to_xyz_m": self.affine_ijk_to_xyz_m,
            "metadata_json": np.array(json.dumps(self.metadata, default=str)),
        }

        if filename.suffix == ".npz":
            np.savez_compressed(filename, **data)
        elif filename.suffix == ".nc":
            self.to_xarray().to_netcdf(filename)
        elif filename.suffix in (".h5", ".hdf5"):
            import h5py

            with h5py.File(filename, "w") as f:
                for key, value in data.items():
                    if key in {"name", "coordinate_system", "metadata_json"}:
                        f.attrs[key] = str(value)
                    else:
                        f.create_dataset(key, data=value)
        else:
            raise ValueError(f"Unsupported file format: {filename.suffix}")

    @classmethod
    def load(cls, filename: Union[str, Path]) -> "Phantom":
        """
        Load phantom from file.

        Parameters
        ----------
        filename : str or Path
            Input filename (.npz or .h5/.hdf5)

        Returns
        -------
        Phantom
            Loaded phantom object
        """
        filename = Path(filename)

        if filename.suffix == ".npz":
            data = np.load(filename, allow_pickle=True)
            has_split_maps = "b0_map" in data.files
            coordinate_system = (
                str(data["coordinate_system"])
                if "coordinate_system" in data.files
                else "object_xyz"
            )
            metadata = (
                json.loads(str(data["metadata_json"]))
                if "metadata_json" in data.files
                else {}
            )
            return cls(
                shape=tuple(data["shape"]),
                fov=tuple(data["fov"]),
                t1_map=data["t1_map"],
                t2_map=data["t2_map"],
                pd_map=data["pd_map"],
                df_map=None if has_split_maps else data["df_map"],
                b0_map=data["b0_map"] if has_split_maps else None,
                chemical_shift_map=(
                    data["chemical_shift_map"] if has_split_maps else None
                ),
                tx_sensitivity_map=(
                    data["tx_sensitivity_map"]
                    if "tx_sensitivity_map" in data.files
                    else None
                ),
                rx_sensitivity_maps=(
                    data["rx_sensitivity_maps"]
                    if "rx_sensitivity_maps" in data.files
                    else None
                ),
                m0_map=data["m0_map"],
                mask=data["mask"],
                name=str(data["name"]),
                metadata=metadata,
                coordinate_system=coordinate_system,
                affine_ijk_to_xyz_m=(
                    data["affine_ijk_to_xyz_m"]
                    if "affine_ijk_to_xyz_m" in data.files
                    else None
                ),
            )
        elif filename.suffix == ".nc":
            import xarray as xr

            with xr.open_dataset(filename) as dataset:
                return cls.from_xarray(dataset)
        elif filename.suffix in (".h5", ".hdf5"):
            import h5py

            with h5py.File(filename, "r") as f:
                has_split_maps = "b0_map" in f
                stored_name = (
                    f["name"][()].decode()
                    if "name" in f and isinstance(f["name"][()], bytes)
                    else (
                        str(f["name"][()])
                        if "name" in f
                        else f.attrs.get("name", "Phantom")
                    )
                )
                metadata_json = f.attrs.get("metadata_json", "{}")
                metadata = json.loads(metadata_json)
                return cls(
                    shape=tuple(f["shape"][...]),
                    fov=tuple(f["fov"][...]),
                    t1_map=f["t1_map"][...],
                    t2_map=f["t2_map"][...],
                    pd_map=f["pd_map"][...],
                    df_map=None if has_split_maps else f["df_map"][...],
                    b0_map=f["b0_map"][...] if has_split_maps else None,
                    chemical_shift_map=(
                        f["chemical_shift_map"][...] if has_split_maps else None
                    ),
                    tx_sensitivity_map=(
                        f["tx_sensitivity_map"][...]
                        if "tx_sensitivity_map" in f
                        else None
                    ),
                    rx_sensitivity_maps=(
                        f["rx_sensitivity_maps"][...]
                        if "rx_sensitivity_maps" in f
                        else None
                    ),
                    m0_map=f["m0_map"][...],
                    mask=f["mask"][...],
                    name=stored_name,
                    metadata=metadata,
                    coordinate_system=f.attrs.get("coordinate_system", "object_xyz"),
                    affine_ijk_to_xyz_m=(
                        f["affine_ijk_to_xyz_m"][...]
                        if "affine_ijk_to_xyz_m" in f
                        else None
                    ),
                )
        else:
            raise ValueError(f"Unsupported file format: {filename.suffix}")

    def __repr__(self):
        return (
            f"Phantom(name='{self.name}', shape={self.shape}, "
            f"fov={self.fov}, active={self.n_active}/{self.nvoxels})"
        )


class PhantomFactory:
    """
    Factory methods for creating common phantom types.

    This class provides static methods to create standard phantoms
    like Shepp-Logan, spherical phantoms, and phantoms from segmentations.
    """

    # Tissue parameters at different field strengths (T1, T2 in seconds)
    TISSUE_PARAMS = {
        "gray_matter": {
            1.5: (0.95, 0.100, 0.95),  # (T1, T2, PD)
            3.0: (1.33, 0.083, 0.95),
            7.0: (1.92, 0.047, 0.95),
        },
        "white_matter": {
            1.5: (0.65, 0.070, 0.77),
            3.0: (0.83, 0.070, 0.77),
            7.0: (1.22, 0.046, 0.77),
        },
        "csf": {
            1.5: (2.5, 2.0, 1.0),
            3.0: (3.8, 2.0, 1.0),
            7.0: (4.4, 1.5, 1.0),
        },
        "fat": {
            1.5: (0.27, 0.085, 1.0),
            3.0: (0.37, 0.133, 1.0),
            7.0: (0.52, 0.046, 1.0),
        },
        "muscle": {
            1.5: (0.87, 0.047, 1.0),
            3.0: (1.42, 0.032, 1.0),
            7.0: (1.90, 0.022, 1.0),
        },
        "blood": {
            1.5: (1.44, 0.29, 1.0),
            3.0: (1.93, 0.275, 1.0),
            7.0: (2.59, 0.11, 1.0),
        },
    }

    @classmethod
    def get_tissue_params(cls, tissue_name: str, field_strength: float = 3.0):
        """
        Get T1, T2, PD for a tissue type at a given field strength.

        Parameters
        ----------
        tissue_name : str
            Tissue name (e.g., 'gray_matter', 'white_matter')
        field_strength : float
            B0 field strength in Tesla

        Returns
        -------
        tuple
            (T1, T2, PD) - T1 and T2 in seconds, PD relative (0-1)
        """
        if tissue_name not in cls.TISSUE_PARAMS:
            raise ValueError(
                f"Unknown tissue: {tissue_name}. "
                f"Available: {list(cls.TISSUE_PARAMS.keys())}"
            )

        params = cls.TISSUE_PARAMS[tissue_name]

        if field_strength in params:
            return params[field_strength]
        else:
            # Interpolate between known field strengths
            fields = sorted(params.keys())
            if field_strength < fields[0]:
                return params[fields[0]]
            elif field_strength > fields[-1]:
                return params[fields[-1]]
            else:
                # Linear interpolation
                for i in range(len(fields) - 1):
                    if fields[i] <= field_strength <= fields[i + 1]:
                        f1, f2 = fields[i], fields[i + 1]
                        t = (field_strength - f1) / (f2 - f1)
                        p1, p2 = params[f1], params[f2]
                        return tuple(p1[j] + t * (p2[j] - p1[j]) for j in range(3))

    @staticmethod
    def uniform(
        shape: Tuple[int, ...],
        fov: Tuple[float, ...],
        t1: float,
        t2: float,
        pd: float = 1.0,
        name: str = "Uniform",
    ) -> Phantom:
        """
        Create a uniform phantom with constant tissue properties.

        Parameters
        ----------
        shape : tuple
            Spatial dimensions
        fov : tuple
            Field of view in meters
        t1 : float
            T1 relaxation time in seconds
        t2 : float
            T2 relaxation time in seconds
        pd : float
            Proton density (0-1)
        name : str
            Phantom name

        Returns
        -------
        Phantom
        """
        return Phantom(
            shape=shape,
            fov=fov,
            t1_map=np.full(shape, t1, dtype=np.float64),
            t2_map=np.full(shape, t2, dtype=np.float64),
            pd_map=np.full(shape, pd, dtype=np.float64),
            name=name,
        )

    @staticmethod
    def shepp_logan_2d(
        n: int = 256, fov: float = 0.24, field_strength: float = 3.0
    ) -> Phantom:
        """
        Create 2D Shepp-Logan phantom with realistic T1/T2 values.

        The Shepp-Logan phantom is a standard test phantom used in
        medical imaging. This version assigns realistic brain tissue
        properties based on the phantom regions.

        Parameters
        ----------
        n : int
            Matrix size (n x n)
        fov : float
            Field of view in meters
        field_strength : float
            B0 field strength in Tesla (affects T1/T2 values)

        Returns
        -------
        Phantom
            Shepp-Logan phantom with tissue-specific T1/T2
        """
        # Generate Shepp-Logan intensity phantom
        intensity = PhantomFactory._shepp_logan_intensities(n)

        # Get tissue parameters
        gm = PhantomFactory.get_tissue_params("gray_matter", field_strength)
        wm = PhantomFactory.get_tissue_params("white_matter", field_strength)
        csf = PhantomFactory.get_tissue_params("csf", field_strength)

        # Initialize maps
        t1_map = np.zeros((n, n), dtype=np.float64)
        t2_map = np.zeros((n, n), dtype=np.float64)
        pd_map = np.zeros((n, n), dtype=np.float64)

        # Map intensities to tissue types
        # Background (air)
        mask = intensity > 0.01

        # CSF (highest intensity regions - ventricles)
        csf_mask = intensity > 0.9
        t1_map[csf_mask] = csf[0]
        t2_map[csf_mask] = csf[1]
        pd_map[csf_mask] = csf[2]

        # Gray matter (medium-high intensity - cortex)
        gm_mask = (intensity > 0.2) & (intensity <= 0.9)
        t1_map[gm_mask] = gm[0]
        t2_map[gm_mask] = gm[1]
        pd_map[gm_mask] = gm[2]

        # White matter (lower intensity - inner brain)
        wm_mask = (intensity > 0.01) & (intensity <= 0.2)
        t1_map[wm_mask] = wm[0]
        t2_map[wm_mask] = wm[1]
        pd_map[wm_mask] = wm[2]

        return Phantom(
            shape=(n, n),
            fov=(fov, fov),
            t1_map=t1_map,
            t2_map=t2_map,
            pd_map=pd_map,
            mask=mask,
            name=f"Shepp-Logan {n}x{n} @ {field_strength}T",
            metadata={"field_strength": field_strength, "type": "shepp_logan"},
        )

    @staticmethod
    def _shepp_logan_intensities(n: int) -> np.ndarray:
        """
        Generate Shepp-Logan phantom intensity image.

        Uses the modified Shepp-Logan parameters for better contrast.
        """
        # Ellipse parameters: (intensity, a, b, x0, y0, phi)
        # a, b are semi-axes, (x0, y0) is center, phi is rotation angle
        ellipses = [
            (1.0, 0.69, 0.92, 0, 0, 0),  # Outer skull
            (-0.80, 0.6624, 0.8740, 0, -0.0184, 0),  # Brain
            (-0.20, 0.1100, 0.3100, 0.22, 0, -18),  # Right ventricle
            (-0.20, 0.1600, 0.4100, -0.22, 0, 18),  # Left ventricle
            (0.10, 0.2100, 0.2500, 0, 0.35, 0),  # Top blob
            (0.10, 0.0460, 0.0460, 0, 0.1, 0),  # Small blob 1
            (0.10, 0.0460, 0.0460, 0, -0.1, 0),  # Small blob 2
            (0.10, 0.0460, 0.0230, -0.08, -0.605, 0),  # Small blob 3
            (0.10, 0.0230, 0.0230, 0, -0.606, 0),  # Small blob 4
            (0.10, 0.0230, 0.0460, 0.06, -0.605, 0),  # Small blob 5
        ]

        # Create coordinate grid
        x = np.linspace(-1, 1, n)
        y = np.linspace(-1, 1, n)
        X, Y = np.meshgrid(x, y, indexing="ij")

        image = np.zeros((n, n), dtype=np.float64)

        for intensity, a, b, x0, y0, phi in ellipses:
            phi_rad = np.deg2rad(phi)

            # Rotate coordinates
            cos_phi = np.cos(phi_rad)
            sin_phi = np.sin(phi_rad)

            X_rot = (X - x0) * cos_phi + (Y - y0) * sin_phi
            Y_rot = -(X - x0) * sin_phi + (Y - y0) * cos_phi

            # Check if inside ellipse
            inside = (X_rot / a) ** 2 + (Y_rot / b) ** 2 <= 1

            image[inside] += intensity

        # Normalize to [0, 1]
        image = np.clip(image, 0, None)
        if image.max() > 0:
            image = image / image.max()

        return image

    @staticmethod
    def spherical_3d(
        n: int = 64,
        fov: float = 0.24,
        tissue: str = "gray_matter",
        field_strength: float = 3.0,
        radius_fraction: float = 0.4,
    ) -> Phantom:
        """
        Create 3D spherical phantom.

        Parameters
        ----------
        n : int
            Matrix size (n x n x n)
        fov : float
            Field of view in meters
        tissue : str
            Tissue type name
        field_strength : float
            B0 field strength in Tesla
        radius_fraction : float
            Sphere radius as fraction of FOV (0-0.5)

        Returns
        -------
        Phantom
        """
        # Create coordinate grid
        x = np.linspace(-fov / 2, fov / 2, n)
        X, Y, Z = np.meshgrid(x, x, x, indexing="ij")
        R = np.sqrt(X**2 + Y**2 + Z**2)

        # Sphere mask
        radius = fov * radius_fraction
        mask = R < radius

        # Get tissue parameters
        t1, t2, pd = PhantomFactory.get_tissue_params(tissue, field_strength)

        t1_map = np.where(mask, t1, 0.0)
        t2_map = np.where(mask, t2, 0.0)
        pd_map = np.where(mask, pd, 0.0)

        return Phantom(
            shape=(n, n, n),
            fov=(fov, fov, fov),
            t1_map=t1_map,
            t2_map=t2_map,
            pd_map=pd_map,
            mask=mask,
            name=f"Spherical {n}^3 {tissue} @ {field_strength}T",
            metadata={"field_strength": field_strength, "tissue": tissue},
        )

    @staticmethod
    def cylindrical_2d(
        n: int = 64,
        fov: float = 0.24,
        tissue: str = "gray_matter",
        field_strength: float = 3.0,
        radius_fraction: float = 0.4,
    ) -> Phantom:
        """
        Create 2D circular (cylindrical cross-section) phantom.

        Parameters
        ----------
        n : int
            Matrix size (n x n)
        fov : float
            Field of view in meters
        tissue : str
            Tissue type name
        field_strength : float
            B0 field strength in Tesla
        radius_fraction : float
            Circle radius as fraction of FOV

        Returns
        -------
        Phantom
        """
        # Create coordinate grid
        x = np.linspace(-fov / 2, fov / 2, n)
        X, Y = np.meshgrid(x, x, indexing="ij")
        R = np.sqrt(X**2 + Y**2)

        # Circle mask
        radius = fov * radius_fraction
        mask = R < radius

        # Get tissue parameters
        t1, t2, pd = PhantomFactory.get_tissue_params(tissue, field_strength)

        t1_map = np.where(mask, t1, 0.0)
        t2_map = np.where(mask, t2, 0.0)
        pd_map = np.where(mask, pd, 0.0)

        return Phantom(
            shape=(n, n),
            fov=(fov, fov),
            t1_map=t1_map,
            t2_map=t2_map,
            pd_map=pd_map,
            mask=mask,
            name=f"Cylindrical {n}x{n} {tissue} @ {field_strength}T",
            metadata={"field_strength": field_strength, "tissue": tissue},
        )

    @staticmethod
    def multi_tissue_2d(
        n: int = 64, fov: float = 0.24, field_strength: float = 3.0
    ) -> Phantom:
        """
        Create 2D phantom with multiple tissue types arranged in quadrants.

        Useful for testing tissue contrast.

        Returns
        -------
        Phantom
            Phantom with gray matter, white matter, CSF, and fat in quadrants
        """
        # Create coordinate grid
        x = np.linspace(-fov / 2, fov / 2, n)
        X, Y = np.meshgrid(x, x, indexing="ij")

        # Initialize maps
        t1_map = np.zeros((n, n), dtype=np.float64)
        t2_map = np.zeros((n, n), dtype=np.float64)
        pd_map = np.zeros((n, n), dtype=np.float64)
        mask = np.zeros((n, n), dtype=bool)

        # Circle in each quadrant
        radius = fov / 6
        quadrants = [
            ("gray_matter", -fov / 4, fov / 4),
            ("white_matter", fov / 4, fov / 4),
            ("csf", -fov / 4, -fov / 4),
            ("fat", fov / 4, -fov / 4),
        ]

        for tissue, cx, cy in quadrants:
            R = np.sqrt((X - cx) ** 2 + (Y - cy) ** 2)
            circle_mask = R < radius

            t1, t2, pd = PhantomFactory.get_tissue_params(tissue, field_strength)

            t1_map[circle_mask] = t1
            t2_map[circle_mask] = t2
            pd_map[circle_mask] = pd
            mask |= circle_mask

        return Phantom(
            shape=(n, n),
            fov=(fov, fov),
            t1_map=t1_map,
            t2_map=t2_map,
            pd_map=pd_map,
            mask=mask,
            name=f"Multi-tissue {n}x{n} @ {field_strength}T",
            metadata={"field_strength": field_strength},
        )

    @staticmethod
    def from_segmentation(
        seg_labels: np.ndarray,
        label_to_tissue: Dict[int, str],
        fov: Tuple[float, ...],
        field_strength: float = 3.0,
        name: str = "Segmented",
    ) -> Phantom:
        """
        Create phantom from segmentation labels.

        Parameters
        ----------
        seg_labels : ndarray
            Integer array with tissue labels (0 = background)
        label_to_tissue : dict
            Mapping from label to tissue name
            e.g., {1: 'gray_matter', 2: 'white_matter', 3: 'csf'}
        fov : tuple
            Field of view in meters for each dimension
        field_strength : float
            B0 field strength in Tesla
        name : str
            Phantom name

        Returns
        -------
        Phantom
        """
        shape = seg_labels.shape

        t1_map = np.zeros(shape, dtype=np.float64)
        t2_map = np.zeros(shape, dtype=np.float64)
        pd_map = np.zeros(shape, dtype=np.float64)
        mask = np.zeros(shape, dtype=bool)

        for label, tissue_name in label_to_tissue.items():
            label_mask = seg_labels == label
            if not label_mask.any():
                continue

            t1, t2, pd = PhantomFactory.get_tissue_params(tissue_name, field_strength)

            t1_map[label_mask] = t1
            t2_map[label_mask] = t2
            pd_map[label_mask] = pd
            mask |= label_mask

        return Phantom(
            shape=shape,
            fov=fov,
            t1_map=t1_map,
            t2_map=t2_map,
            pd_map=pd_map,
            mask=mask,
            name=name,
            metadata={"field_strength": field_strength, "labels": label_to_tissue},
        )

    @staticmethod
    def chemical_shift_phantom(
        n: int = 64, fov: float = 0.10, field_strength: float = 3.0
    ) -> Phantom:
        """
        Create phantom with water and fat regions for chemical shift imaging.

        Parameters
        ----------
        n : int
            Matrix size
        fov : float
            Field of view in meters
        field_strength : float
            B0 field strength in Tesla (affects chemical shift in Hz)

        Returns
        -------
        Phantom
            Phantom with separate water and fat regions, including
            frequency offset for fat chemical shift
        """
        # Create coordinate grid
        x = np.linspace(-fov / 2, fov / 2, n)
        X, Y = np.meshgrid(x, x, indexing="ij")
        R = np.sqrt(X**2 + Y**2)

        # Water region (center circle)
        water_radius = fov / 4
        water_mask = R < water_radius

        # Fat region (ring around center)
        fat_inner = fov / 4
        fat_outer = fov / 3
        fat_mask = (R >= fat_inner) & (R < fat_outer)

        # Combined mask
        mask = water_mask | fat_mask

        # Get tissue parameters
        water_t1, water_t2, water_pd = 3.8, 2.0, 1.0  # CSF-like for water
        fat_t1, fat_t2, fat_pd = PhantomFactory.get_tissue_params("fat", field_strength)

        t1_map = np.zeros((n, n), dtype=np.float64)
        t2_map = np.zeros((n, n), dtype=np.float64)
        pd_map = np.zeros((n, n), dtype=np.float64)
        chemical_shift_map = np.zeros((n, n), dtype=np.float64)

        # Water
        t1_map[water_mask] = water_t1
        t2_map[water_mask] = water_t2
        pd_map[water_mask] = water_pd

        # Fat
        t1_map[fat_mask] = fat_t1
        t2_map[fat_mask] = fat_t2
        pd_map[fat_mask] = fat_pd

        # Chemical shift: fat is ~3.5 ppm from water
        # Proton frequency at different fields:
        # 1.5T: 63.87 MHz, 3.0T: 127.74 MHz, 7.0T: 298.06 MHz
        proton_freq = {1.5: 63.87e6, 3.0: 127.74e6, 7.0: 298.06e6}
        freq_hz = proton_freq.get(field_strength, 42.576e6 * field_strength)
        fat_shift_ppm = -3.5
        fat_shift_hz = fat_shift_ppm * 1e-6 * freq_hz

        chemical_shift_map[fat_mask] = fat_shift_hz

        return Phantom(
            shape=(n, n),
            fov=(fov, fov),
            t1_map=t1_map,
            t2_map=t2_map,
            pd_map=pd_map,
            chemical_shift_map=chemical_shift_map,
            mask=mask,
            name=f"Water-Fat {n}x{n} @ {field_strength}T",
            metadata={
                "field_strength": field_strength,
                "fat_shift_hz": fat_shift_hz,
                "water_mask": water_mask,
                "fat_mask": fat_mask,
            },
        )


# Utility functions


def display_phantom(
    phantom: Phantom, slice_idx: Optional[int] = None, show_all_maps: bool = True
):
    """
    Display phantom maps using matplotlib.

    Parameters
    ----------
    phantom : Phantom
        Phantom to display
    slice_idx : int, optional
        For 3D phantoms, which slice to show. Default: middle slice
    show_all_maps : bool
        If True, show T1, T2, PD, and mask. If False, only T1.
    """
    import matplotlib.pyplot as plt

    # Extract slice if 3D
    if phantom.ndim == 3:
        if slice_idx is None:
            slice_idx = phantom.shape[2] // 2
        t1 = phantom.t1_map[:, :, slice_idx]
        t2 = phantom.t2_map[:, :, slice_idx]
        pd = phantom.pd_map[:, :, slice_idx]
        mask = phantom.mask[:, :, slice_idx]
    elif phantom.ndim == 2:
        t1 = phantom.t1_map
        t2 = phantom.t2_map
        pd = phantom.pd_map
        mask = phantom.mask
    else:
        raise ValueError("display_phantom only supports 2D and 3D phantoms")

    if show_all_maps:
        fig, axes = plt.subplots(2, 2, figsize=(10, 10))

        im0 = axes[0, 0].imshow(t1.T, origin="lower", cmap="viridis")
        axes[0, 0].set_title("T1 (s)")
        plt.colorbar(im0, ax=axes[0, 0])

        im1 = axes[0, 1].imshow(t2.T, origin="lower", cmap="plasma")
        axes[0, 1].set_title("T2 (s)")
        plt.colorbar(im1, ax=axes[0, 1])

        im2 = axes[1, 0].imshow(pd.T, origin="lower", cmap="gray")
        axes[1, 0].set_title("Proton Density")
        plt.colorbar(im2, ax=axes[1, 0])

        im3 = axes[1, 1].imshow(mask.T, origin="lower", cmap="gray")
        axes[1, 1].set_title("Mask")
        plt.colorbar(im3, ax=axes[1, 1])

        fig.suptitle(phantom.name)
    else:
        fig, ax = plt.subplots(figsize=(6, 6))
        im = ax.imshow(t1.T, origin="lower", cmap="viridis")
        ax.set_title(f"{phantom.name} - T1 (s)")
        plt.colorbar(im, ax=ax)

    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    # Example usage
    print("Phantom Module Examples")
    print("=" * 50)

    # Create Shepp-Logan phantom
    shepp = PhantomFactory.shepp_logan_2d(64, 0.24, 3.0)
    print(f"\nCreated: {shepp}")
    print(f"Resolution: {shepp.resolution}")

    # Create multi-tissue phantom
    multi = PhantomFactory.multi_tissue_2d(64, 0.24, 3.0)
    print(f"\nCreated: {multi}")

    # Create 3D sphere
    sphere = PhantomFactory.spherical_3d(32, 0.24, "gray_matter", 3.0)
    print(f"\nCreated: {sphere}")

    # Test flat properties
    props = shepp.get_flat_properties()
    print(f"\nFlat properties shapes:")
    for key, arr in props.items():
        print(f"  {key}: {arr.shape}")

    # Test active properties (masked)
    active = shepp.get_active_properties()
    print(f"\nActive voxels: {len(active['t1'])} / {shepp.nvoxels}")
