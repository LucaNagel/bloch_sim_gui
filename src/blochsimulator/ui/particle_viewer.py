"""Interactive 2D/3D viewer for Lagrangian moving-spin particle snapshots.

Visualizes :class:`~blochsimulator.motion.ParticleSnapshot` outputs produced by
``run_moving_sequence_backend`` and ``run_moving_dynamic_backend``:

* Orthogonal 2D projections (XY, XZ, YZ) in physical millimetres with phantom
  FOV bounds and optional vascular-graph centerline overlays.
* 3D OpenGL particle cloud (when PyQtGraph OpenGL is available and not running
  offscreen).
* Compartment filtering and time-course summary across ``Vessel``,
  ``Capillary``, ``Tissue``, ``Static``, ``Exited``, and ``Unborn`` states.
* Colouring by compartment, ``Mz``, ``|Mxy|``, concentration, or dominant
  metabolic pool.
"""

from __future__ import annotations

import os
import time
from typing import Dict, Iterable, Optional, Sequence, Tuple

import numpy as np
import pyqtgraph as pg
from PyQt5.QtCore import Qt, QTimer, pyqtSignal
from PyQt5.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QSlider,
    QSpinBox,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from ..motion import (
    PARTICLE_CAPILLARY,
    PARTICLE_EXITED,
    PARTICLE_FLOW,
    PARTICLE_IVIM_PSEUDO,
    PARTICLE_STATIC,
    PARTICLE_TISSUE,
    PARTICLE_UNBORN,
    PARTICLE_VESSEL,
    ParticleSnapshot,
)

try:
    import pyqtgraph.opengl as gl

    HAS_OPENGL = True
except Exception:
    gl = None
    HAS_OPENGL = False


# (code, display_name, rgba_u8, default_visible)
COMPARTMENT_SPECS: Tuple[Tuple[int, str, Tuple[int, int, int, int], bool], ...] = (
    (PARTICLE_VESSEL, "Vessel", (240, 55, 55, 220), True),
    (PARTICLE_CAPILLARY, "Capillary", (242, 142, 43, 220), True),
    (PARTICLE_TISSUE, "Tissue", (89, 161, 79, 220), True),
    (PARTICLE_FLOW, "Flow", (38, 198, 218, 220), True),
    (PARTICLE_IVIM_PSEUDO, "IVIM", (171, 71, 188, 220), True),
    (PARTICLE_STATIC, "Static", (158, 158, 158, 190), True),
    (PARTICLE_EXITED, "Exited", (78, 121, 167, 175), True),
    (PARTICLE_UNBORN, "Unborn", (130, 130, 150, 90), False),
)

COMPARTMENT_SPEC_BY_CODE = {
    code: spec for spec in COMPARTMENT_SPECS for code in (spec[0],)
}

# Distinct palette for dominant metabolic pool colouring (up to 8 pools).
POOL_COLORS_U8: Tuple[Tuple[int, int, int, int], ...] = (
    (66, 165, 245, 220),
    (239, 83, 80, 220),
    (102, 187, 106, 220),
    (255, 167, 38, 220),
    (171, 71, 188, 220),
    (38, 198, 218, 220),
    (255, 213, 79, 220),
    (141, 110, 99, 220),
)


def compute_compartment_summary(
    snapshot: ParticleSnapshot,
    *,
    voxel_volume_m3: Optional[float] = None,
) -> Dict[str, np.ndarray]:
    """Compute per-frame particle counts, fractions, and optional molar doses.

    Returns a dictionary containing:
    * ``times_s``: ``(n_snaps,)`` float64
    * ``counts``: dict mapping compartment code -> ``(n_snaps,)`` int64
    * ``fractions``: dict mapping compartment code -> ``(n_snaps,)`` float64 in [0, 1]
    * ``dose_umol``: dict mapping compartment code -> ``(n_snaps,)`` float64
      (all zeros when ``snapshot.concentration`` is ``None``)
    * ``total_dose_umol``: ``(n_snaps,)`` float64
    """
    times = np.asarray(snapshot.times_s, dtype=np.float64)
    comp = np.asarray(snapshot.compartment, dtype=np.int32)
    n_snaps = int(comp.shape[0]) if comp.ndim == 2 else 0
    n_particles = int(comp.shape[1]) if comp.ndim == 2 else 0

    conc_total = None
    if snapshot.concentration is not None:
        conc_arr = np.asarray(snapshot.concentration, dtype=np.float64)
        # (n_snaps, n_pools, n_particles) -> sum across pools -> (n_snaps, n_particles)
        conc_total = np.sum(conc_arr, axis=1)
        scale_umol = (
            float(voxel_volume_m3) * 1e6
            if (voxel_volume_m3 is not None and voxel_volume_m3 > 0.0)
            else 1.0
        )
        particle_dose_umol = conc_total * scale_umol
    else:
        particle_dose_umol = None

    counts: Dict[int, np.ndarray] = {}
    fractions: Dict[int, np.ndarray] = {}
    dose_umol: Dict[int, np.ndarray] = {}
    denom = float(max(n_particles, 1))

    for code, _, _, _ in COMPARTMENT_SPECS:
        mask = comp == code
        cnt = (
            np.sum(mask, axis=1, dtype=np.int64)
            if n_snaps
            else np.zeros(0, dtype=np.int64)
        )
        counts[code] = cnt
        fractions[code] = cnt.astype(np.float64) / denom
        if particle_dose_umol is not None and n_snaps:
            dose_umol[code] = np.sum(
                np.where(mask, particle_dose_umol, 0.0), axis=1, dtype=np.float64
            )
        else:
            dose_umol[code] = np.zeros(n_snaps, dtype=np.float64)

    total_dose_umol = (
        np.sum(particle_dose_umol, axis=1, dtype=np.float64)
        if (particle_dose_umol is not None and n_snaps)
        else np.zeros(n_snaps, dtype=np.float64)
    )
    return {
        "times_s": times,
        "counts": counts,
        "fractions": fractions,
        "dose_umol": dose_umol,
        "total_dose_umol": total_dose_umol,
    }


def select_display_particles(
    snapshot: ParticleSnapshot,
    frame_index: int,
    visible_compartments: Iterable[int],
    *,
    max_points: int = 25_000,
) -> np.ndarray:
    """Return deterministically subsampled particle indices for one frame."""
    comp = np.asarray(snapshot.compartment[int(frame_index)], dtype=np.int32)
    visible = tuple(int(c) for c in visible_compartments)
    if not visible or comp.size == 0:
        return np.zeros(0, dtype=np.intp)
    mask = np.isin(comp, visible)
    pos = np.asarray(snapshot.positions_m[int(frame_index)], dtype=np.float64)
    mask &= np.all(np.isfinite(pos), axis=-1)
    indices = np.flatnonzero(mask)
    cap = max(1, int(max_points))
    if indices.size > cap:
        stride = int(np.ceil(indices.size / float(cap)))
        indices = indices[::stride]
    return indices


def _map_scalar_to_rgba_u8(
    values: np.ndarray,
    *,
    colormap_name: str = "viridis",
    symmetric: bool = False,
) -> np.ndarray:
    n = int(values.size)
    if n == 0:
        return np.zeros((0, 4), dtype=np.ubyte)
    vals = np.asarray(values, dtype=np.float64)
    finite = np.isfinite(vals)
    if not np.any(finite):
        out = np.full((n, 4), 180, dtype=np.ubyte)
        out[:, 3] = 160
        return out
    if symmetric:
        vmax = float(np.max(np.abs(vals[finite])))
        vmin = -vmax
    else:
        vmin = float(np.min(vals[finite]))
        vmax = float(np.max(vals[finite]))
    span = vmax - vmin
    if not np.isfinite(span) or span <= 1e-15:
        norm = np.full(n, 0.5, dtype=np.float64)
    else:
        norm = np.clip((vals - vmin) / span, 0.0, 1.0)
    try:
        cmap = pg.colormap.get(colormap_name)
        rgba = np.asarray(cmap.map(norm, mode="byte"), dtype=np.ubyte)
    except Exception:
        # Fallback blue->yellow ramp if named colormap is unavailable.
        rgba = np.zeros((n, 4), dtype=np.ubyte)
        rgba[:, 0] = np.clip(norm * 255.0, 0, 255).astype(np.ubyte)
        rgba[:, 1] = np.clip(np.sin(norm * np.pi) * 220.0, 0, 255).astype(np.ubyte)
        rgba[:, 2] = np.clip((1.0 - norm) * 255.0, 0, 255).astype(np.ubyte)
        rgba[:, 3] = 220
    if rgba.shape[-1] == 3:
        alpha = np.full((n, 1), 220, dtype=np.ubyte)
        rgba = np.concatenate((rgba, alpha), axis=-1)
    else:
        rgba = rgba.copy()
        rgba[:, 3] = 220
    rgba[~finite, 3] = 0
    return rgba


def compute_particle_colors(
    snapshot: ParticleSnapshot,
    frame_index: int,
    indices: np.ndarray,
    *,
    color_mode: str = "Compartment",
    pool_index: int = -1,
) -> np.ndarray:
    """Compute ``(len(indices), 4)`` uint8 RGBA colours for selected particles."""
    idx = np.asarray(indices, dtype=np.intp)
    n = int(idx.size)
    if n == 0:
        return np.zeros((0, 4), dtype=np.ubyte)

    f = int(frame_index)
    mode = str(color_mode)
    if mode == "Compartment":
        comp = np.asarray(snapshot.compartment[f, idx], dtype=np.int32)
        rgba = np.full((n, 4), (200, 200, 200, 200), dtype=np.ubyte)
        for code, _, color, _ in COMPARTMENT_SPECS:
            rgba[comp == code] = color
        return rgba

    if mode == "Dominant pool" and snapshot.concentration is not None:
        conc_frame = np.asarray(snapshot.concentration[f], dtype=np.float64)
        conc = conc_frame[:, idx]  # (n_pools, n)
        dom = np.argmax(conc, axis=0)
        rgba = np.zeros((n, 4), dtype=np.ubyte)
        for p in range(conc.shape[0]):
            rgba[dom == p] = POOL_COLORS_U8[p % len(POOL_COLORS_U8)]
        zero_mask = np.sum(conc, axis=0) <= 0.0
        rgba[zero_mask] = (140, 140, 150, 90)
        return rgba

    if mode == "Concentration" and snapshot.concentration is not None:
        conc_frame = np.asarray(snapshot.concentration[f], dtype=np.float64)
        if pool_index >= 0 and pool_index < conc_frame.shape[0]:
            vals = conc_frame[pool_index, idx]
        else:
            vals = np.sum(conc_frame[:, idx], axis=0)
        return _map_scalar_to_rgba_u8(vals, colormap_name="plasma", symmetric=False)

    # Magnetization-based colouring ("Mz" or "|Mxy|")
    mag_frame = np.asarray(snapshot.magnetization[f], dtype=np.float64)
    # mag_frame has shape (n_pools, n_particles, 3)
    if pool_index >= 0 and pool_index < mag_frame.shape[0]:
        mag_sel = mag_frame[pool_index, idx, :]
    else:
        mag_sel = np.sum(mag_frame[:, idx, :], axis=0)

    if mode == "|Mxy|":
        vals = np.hypot(mag_sel[:, 0], mag_sel[:, 1])
        return _map_scalar_to_rgba_u8(vals, colormap_name="viridis", symmetric=False)
    # Default: Mz
    vals = mag_sel[:, 2]
    return _map_scalar_to_rgba_u8(vals, colormap_name="viridis", symmetric=False)


def vascular_centerlines_mm(phantom) -> Tuple[Tuple[str, np.ndarray], ...]:
    """Return ``((kind, polyline_mm), ...)`` for a mouse phantom's vascular graph."""
    graph = getattr(phantom, "vascular_graph", None)
    config = getattr(phantom, "config", None)
    if graph is None or config is None:
        return ()
    try:
        from ..mouse_phantom import MOUSE_ATLAS_BOUNDS
    except Exception:
        return ()
    atlas_centers = np.mean(MOUSE_ATLAS_BOUNDS, axis=1)
    atlas_spans = np.ptp(MOUSE_ATLAS_BOUNDS, axis=1)
    mouse_size = np.asarray(config.mouse_size_m, dtype=np.float64)
    mouse_offset = np.asarray(config.mouse_offset_m, dtype=np.float64)
    lines = []
    for edge in getattr(graph, "edges", ()):
        pts = np.asarray(edge.centerline, dtype=np.float64)
        if pts.ndim != 2 or pts.shape[1] != 3 or pts.shape[0] < 2:
            continue
        phys_mm = (
            (pts - atlas_centers) / atlas_spans * mouse_size + mouse_offset
        ) * 1000.0
        lines.append((str(getattr(edge, "kind", "arterial")), phys_mm))
    return tuple(lines)


def _format_time_label(time_s: float) -> str:
    if abs(time_s) >= 0.1:
        return f"{time_s:.3f} s"
    return f"{time_s * 1000.0:.3f} ms"


class ParticleSnapshotViewerWidget(QWidget):
    """Interactive 2D/3D particle & compartment viewer for moving-spin results."""

    frame_changed = pyqtSignal(int)

    def __init__(self, parent=None, *, show_3d: bool = True):
        super().__init__(parent)
        self.snapshot: Optional[ParticleSnapshot] = None
        self.phantom = None
        self.pool_names: Tuple[str, ...] = ()
        self.voxel_volume_m3: Optional[float] = None
        self._summary: Optional[Dict[str, np.ndarray]] = None
        self._vessel_lines_mm: Tuple[Tuple[str, np.ndarray], ...] = ()
        self._fov_mm: Tuple[float, float, float] = (32.0, 32.0, 105.0)
        self._playback_anchor_wall: Optional[float] = None
        self._playback_anchor_frame: float = 0.0
        self._build_ui(show_3d=show_3d)
        self.clear()

    def _build_ui(self, *, show_3d: bool = True) -> None:
        layout = QVBoxLayout(self)
        layout.setContentsMargins(4, 4, 4, 4)

        self.status_label = QLabel()
        self.status_label.setWordWrap(True)
        layout.addWidget(self.status_label)

        self.content = QWidget()
        content_layout = QVBoxLayout(self.content)
        content_layout.setContentsMargins(0, 0, 0, 0)

        # Row 1: colour mode, pool, subsampling cap, point size
        options_row = QHBoxLayout()
        options_row.addWidget(QLabel("Color by"))
        self.color_mode_combo = QComboBox()
        self.color_mode_combo.addItems(["Compartment", "Mz", "|Mxy|"])
        self.color_mode_combo.currentIndexChanged.connect(self._render_current_frame)
        options_row.addWidget(self.color_mode_combo)

        options_row.addWidget(QLabel("Pool"))
        self.pool_combo = QComboBox()
        self.pool_combo.addItem("Sum")
        self.pool_combo.currentIndexChanged.connect(self._render_current_frame)
        options_row.addWidget(self.pool_combo)

        options_row.addWidget(QLabel("Max points"))
        self.max_points_spin = QSpinBox()
        self.max_points_spin.setRange(500, 200_000)
        self.max_points_spin.setSingleStep(5_000)
        self.max_points_spin.setValue(25_000)
        self.max_points_spin.setToolTip(
            "Maximum rendered particles per frame (deterministic stride subsampling)"
        )
        self.max_points_spin.valueChanged.connect(self._render_current_frame)
        options_row.addWidget(self.max_points_spin)

        options_row.addWidget(QLabel("Size"))
        self.point_size_slider = QSlider(Qt.Horizontal)
        self.point_size_slider.setRange(1, 14)
        self.point_size_slider.setValue(4)
        self.point_size_slider.setMaximumWidth(110)
        self.point_size_slider.valueChanged.connect(self._render_current_frame)
        options_row.addWidget(self.point_size_slider)

        self.show_vessels_checkbox = QCheckBox("Vessels")
        self.show_vessels_checkbox.setChecked(True)
        self.show_vessels_checkbox.setToolTip(
            "Overlay phantom vascular-graph centerlines (arterial red, venous blue)"
        )
        self.show_vessels_checkbox.toggled.connect(self._update_vessel_overlays)
        options_row.addWidget(self.show_vessels_checkbox)
        options_row.addStretch()
        content_layout.addLayout(options_row)

        # Row 2: compartment filter checkboxes with coloured swatches
        comp_row = QHBoxLayout()
        comp_row.addWidget(QLabel("Compartments"))
        self.compartment_checks: Dict[int, QCheckBox] = {}
        for code, name, rgba, default_on in COMPARTMENT_SPECS:
            cb = QCheckBox(name)
            cb.setChecked(default_on)
            cb.setStyleSheet(
                f"QCheckBox {{ color: rgb({rgba[0]}, {rgba[1]}, {rgba[2]}); font-weight: 600; }}"
            )
            cb.toggled.connect(self._render_current_frame)
            comp_row.addWidget(cb)
            self.compartment_checks[code] = cb
        comp_row.addStretch()
        content_layout.addLayout(comp_row)

        # Row 3: snapshot playback controls
        playback_row = QHBoxLayout()
        self.play_button = QPushButton("Play")
        self.play_button.setCheckable(True)
        self.play_button.toggled.connect(self._play_toggled)
        playback_row.addWidget(self.play_button)

        self.time_slider = QSlider(Qt.Horizontal)
        self.time_slider.setRange(0, 0)
        self.time_slider.valueChanged.connect(self._slider_changed)
        playback_row.addWidget(self.time_slider, 1)

        self.time_label = QLabel("0.000 s (1/1)")
        self.time_label.setMinimumWidth(140)
        playback_row.addWidget(self.time_label)

        playback_row.addWidget(QLabel("Speed"))
        self.speed_spin = QDoubleSpinBox()
        self.speed_spin.setRange(0.25, 30.0)
        self.speed_spin.setDecimals(2)
        self.speed_spin.setValue(2.0)
        self.speed_spin.setSuffix(" fps")
        self.speed_spin.valueChanged.connect(self._speed_changed)
        playback_row.addWidget(self.speed_spin)

        self.loop_checkbox = QCheckBox("Loop")
        self.loop_checkbox.setChecked(True)
        playback_row.addWidget(self.loop_checkbox)
        content_layout.addLayout(playback_row)

        # Sub-tabs: 2D Orthogonal Projections + 3D OpenGL Cloud
        self.view_tabs = QTabWidget()
        proj_page = QWidget()
        proj_grid = QGridLayout(proj_page)
        proj_grid.setContentsMargins(2, 2, 2, 2)
        self.proj_plots: Dict[str, pg.PlotWidget] = {}
        self.proj_scatters: Dict[str, pg.ScatterPlotItem] = {}
        self.proj_vessel_items: Dict[str, list] = {}
        self.proj_fov_items: Dict[str, pg.PlotDataItem] = {}

        plane_specs = (
            ("xy", "Axial (XY)", "x [mm]", "y [mm]", 0),
            ("xz", "Coronal (XZ)", "x [mm]", "z [mm]", 1),
            ("yz", "Sagittal (YZ)", "y [mm]", "z [mm]", 2),
        )
        for key, title, xlabel, ylabel, col in plane_specs:
            plot = pg.PlotWidget(title=title)
            plot.setLabel("bottom", xlabel)
            plot.setLabel("left", ylabel)
            plot.setAspectLocked(True)
            plot.showGrid(x=True, y=True, alpha=0.2)
            fov_item = pg.PlotDataItem(
                pen=pg.mkPen((140, 140, 140, 140), width=1, style=Qt.DashLine)
            )
            plot.addItem(fov_item)
            scatter = pg.ScatterPlotItem(pxMode=True, pen=None)
            scatter.setZValue(20)
            plot.addItem(scatter)
            proj_grid.addWidget(plot, 0, col)
            proj_grid.setColumnStretch(col, 1)
            self.proj_plots[key] = plot
            self.proj_scatters[key] = scatter
            self.proj_vessel_items[key] = []
            self.proj_fov_items[key] = fov_item
        self.view_tabs.addTab(proj_page, "Orthogonal projections")

        self.gl_view = None
        self.gl_scatter = None
        self.gl_bounds = None
        self.gl_grid = None
        self.gl_vessel_items: list = []
        if show_3d:
            three_d_page = QWidget()
            three_d_layout = QVBoxLayout(three_d_page)
            three_d_layout.setContentsMargins(0, 0, 0, 0)
            if (
                HAS_OPENGL
                and os.environ.get("QT_QPA_PLATFORM", "").lower() != "offscreen"
            ):
                self.gl_view = gl.GLViewWidget()
                self.gl_view.setCameraPosition(distance=200, elevation=22, azimuth=35)
                self.gl_grid = gl.GLGridItem()
                self.gl_view.addItem(self.gl_grid)
                self.gl_bounds = gl.GLLinePlotItem(
                    pos=np.zeros((0, 3), dtype=np.float32),
                    color=(0.75, 0.75, 0.75, 0.65),
                    width=1.2,
                    mode="lines",
                    antialias=True,
                )
                self.gl_view.addItem(self.gl_bounds)
                self.gl_scatter = gl.GLScatterPlotItem(
                    pos=np.zeros((0, 3), dtype=np.float32),
                    color=(1.0, 1.0, 1.0, 1.0),
                    size=4.0,
                )
                self.gl_view.addItem(self.gl_scatter)
                three_d_layout.addWidget(self.gl_view, 1)
            else:
                unavailable = QLabel("3D OpenGL particle view unavailable")
                unavailable.setAlignment(Qt.AlignCenter)
                three_d_layout.addWidget(unavailable, 1)
            self.view_tabs.addTab(three_d_page, "3D Particles")
        content_layout.addWidget(self.view_tabs, 3)

        # Bottom compartment time-course chart + numeric summary
        self.compartment_plot = pg.PlotWidget(title="Compartment time course")
        self.compartment_plot.setMinimumHeight(130)
        self.compartment_plot.setMaximumHeight(190)
        self.compartment_plot.setLabel("bottom", "Time", "s")
        self.compartment_plot.setLabel("left", "Share", "%")
        self.compartment_plot.showGrid(x=True, y=True, alpha=0.25)
        self.compartment_plot.addLegend(offset=(10, 8))
        self.time_cursor = pg.InfiniteLine(
            pos=0.0,
            angle=90,
            pen=pg.mkPen((255, 220, 80), width=1.8, style=Qt.DashLine),
        )
        self.time_cursor.setZValue(50)
        self.compartment_plot.addItem(self.time_cursor)
        content_layout.addWidget(self.compartment_plot, 1)

        self.summary_label = QLabel()
        self.summary_label.setWordWrap(True)
        content_layout.addWidget(self.summary_label)

        layout.addWidget(self.content, 1)

        self.playback_timer = QTimer(self)
        self.playback_timer.setInterval(20)
        self.playback_timer.timeout.connect(self._advance_playback)

    def clear(
        self,
        message: str = (
            "No Lagrangian particle snapshot in this result. Enable 'Capture particle "
            "snapshots' in Spin motion settings and run a moving-spin or Lagrangian "
            "mouse-phantom simulation."
        ),
    ) -> None:
        self._stop_playback()
        self.snapshot = None
        self.phantom = None
        self.pool_names = ()
        self.voxel_volume_m3 = None
        self._summary = None
        self._vessel_lines_mm = ()
        self.compartment_plot.clear()
        self.compartment_plot.addItem(self.time_cursor)
        for scatter in self.proj_scatters.values():
            scatter.setData([], [])
        if self.gl_scatter is not None:
            self.gl_scatter.setData(pos=np.zeros((0, 3), dtype=np.float32))
        self.summary_label.setText("")
        self.content.hide()
        self.status_label.setText(str(message))
        self.status_label.show()

    def set_snapshot(
        self,
        snapshot: Optional[ParticleSnapshot],
        *,
        phantom=None,
        pool_names: Sequence[str] = (),
        voxel_volume_m3: Optional[float] = None,
    ) -> None:
        if snapshot is None or np.asarray(snapshot.times_s).size == 0:
            self.clear()
            return
        self._stop_playback()
        self.snapshot = snapshot
        self.phantom = phantom
        self.pool_names = tuple(str(name) for name in pool_names)
        if voxel_volume_m3 is None and phantom is not None:
            voxel_volume_m3 = getattr(phantom, "voxel_volume_m3", None)
        self.voxel_volume_m3 = (
            None if voxel_volume_m3 is None else float(voxel_volume_m3)
        )
        self._summary = compute_compartment_summary(
            snapshot, voxel_volume_m3=self.voxel_volume_m3
        )
        self._fov_mm = self._resolve_fov_mm(snapshot, phantom)
        self._vessel_lines_mm = vascular_centerlines_mm(phantom)
        self.show_vessels_checkbox.setVisible(bool(self._vessel_lines_mm))

        # Populate color modes based on snapshot capabilities
        prev_mode = self.color_mode_combo.currentText()
        self.color_mode_combo.blockSignals(True)
        self.color_mode_combo.clear()
        modes = ["Compartment", "Mz", "|Mxy|"]
        if snapshot.concentration is not None:
            modes.append("Concentration")
            if snapshot.concentration.shape[1] > 1:
                modes.append("Dominant pool")
        self.color_mode_combo.addItems(modes)
        idx = self.color_mode_combo.findText(prev_mode)
        self.color_mode_combo.setCurrentIndex(max(0, idx))
        self.color_mode_combo.blockSignals(False)

        # Populate pools
        self.pool_combo.blockSignals(True)
        self.pool_combo.clear()
        self.pool_combo.addItem("Sum")
        for pname in self.pool_names:
            self.pool_combo.addItem(pname)
        self.pool_combo.setEnabled(len(self.pool_names) > 1)
        self.pool_combo.blockSignals(False)

        n_frames = int(np.asarray(snapshot.times_s).size)
        self.time_slider.blockSignals(True)
        self.time_slider.setRange(0, max(0, n_frames - 1))
        # Open on the final snapshot (most informative for single-checkpoint runs)
        self.time_slider.setValue(max(0, n_frames - 1))
        self.time_slider.blockSignals(False)
        self.play_button.setEnabled(n_frames >= 2)
        self.time_slider.setEnabled(n_frames >= 2)

        self._update_fov_overlays()
        self._update_vessel_overlays()
        self._plot_compartment_curves()
        self.status_label.hide()
        self.content.show()
        self._render_current_frame(reset_camera=True)

    @staticmethod
    def _resolve_fov_mm(
        snapshot: ParticleSnapshot, phantom
    ) -> Tuple[float, float, float]:
        if phantom is not None and hasattr(phantom, "fov"):
            fov = tuple(float(v) * 1000.0 for v in phantom.fov)
            if len(fov) == 3:
                return fov
            if len(fov) == 2:
                return (fov[0], fov[1], max(fov[0], fov[1]) * 0.2)
            if len(fov) == 1:
                return (fov[0], fov[0], fov[0])
        pos = np.asarray(snapshot.positions_m, dtype=np.float64)
        finite = pos[np.all(np.isfinite(pos), axis=-1)]
        if finite.size == 0:
            return (50.0, 50.0, 50.0)
        span = np.ptp(finite, axis=0) * 1000.0
        return tuple(float(max(v, 5.0)) for v in span)

    def set_frame_index(self, index: int) -> None:
        if self.snapshot is None:
            return
        n_frames = int(np.asarray(self.snapshot.times_s).size)
        clamped = int(np.clip(int(index), 0, max(0, n_frames - 1)))
        if self.time_slider.value() != clamped:
            self.time_slider.setValue(clamped)
        else:
            self._render_current_frame()

    def visible_compartments(self) -> Tuple[int, ...]:
        return tuple(
            code
            for code, checkbox in self.compartment_checks.items()
            if checkbox.isChecked()
        )

    def _update_fov_overlays(self) -> None:
        hx, hy, hz = (0.5 * v for v in self._fov_mm)
        boxes = {
            "xy": ([-hx, hx, hx, -hx, -hx], [-hy, -hy, hy, hy, -hy]),
            "xz": ([-hx, hx, hx, -hx, -hx], [-hz, -hz, hz, hz, -hz]),
            "yz": ([-hy, hy, hy, -hy, -hy], [-hz, -hz, hz, hz, -hz]),
        }
        for key, (xs, ys) in boxes.items():
            self.proj_fov_items[key].setData(xs, ys)

        if self.gl_bounds is not None and self.gl_grid is not None:
            corners = np.asarray(
                [(x, y, z) for z in (-hz, hz) for y in (-hy, hy) for x in (-hx, hx)],
                dtype=np.float32,
            )
            edges = (
                (0, 1),
                (2, 3),
                (4, 5),
                (6, 7),
                (0, 2),
                (1, 3),
                (4, 6),
                (5, 7),
                (0, 4),
                (1, 5),
                (2, 6),
                (3, 7),
            )
            self.gl_bounds.setData(pos=np.vstack([corners[list(e)] for e in edges]))
            self.gl_grid.setSize(x=self._fov_mm[0], y=self._fov_mm[1], z=0)
            self.gl_grid.setSpacing(
                x=max(self._fov_mm[0] / 10.0, 1e-3),
                y=max(self._fov_mm[1] / 10.0, 1e-3),
                z=1.0,
            )
            self.gl_grid.resetTransform()
            self.gl_grid.translate(0, 0, -hz)

    def _update_vessel_overlays(self, *_args) -> None:
        # Remove old overlay items
        for key, items in self.proj_vessel_items.items():
            plot = self.proj_plots[key]
            for item in items:
                plot.removeItem(item)
            items.clear()
        if self.gl_view is not None:
            for item in self.gl_vessel_items:
                self.gl_view.removeItem(item)
            self.gl_vessel_items.clear()

        if not self._vessel_lines_mm or not self.show_vessels_checkbox.isChecked():
            return

        plane_axes = {"xy": (0, 1), "xz": (0, 2), "yz": (1, 2)}
        for kind, pts_mm in self._vessel_lines_mm:
            is_venous = kind == "venous"
            pen_color = (90, 130, 235, 110) if is_venous else (235, 90, 90, 110)
            gl_color = (
                (0.35, 0.51, 0.92, 0.45) if is_venous else (0.92, 0.35, 0.35, 0.45)
            )
            for key, (a, b) in plane_axes.items():
                line = pg.PlotDataItem(
                    pts_mm[:, a],
                    pts_mm[:, b],
                    pen=pg.mkPen(pen_color, width=1.4),
                )
                line.setZValue(5)
                self.proj_plots[key].addItem(line)
                self.proj_vessel_items[key].append(line)
            if self.gl_view is not None and gl is not None:
                gl_line = gl.GLLinePlotItem(
                    pos=pts_mm.astype(np.float32),
                    color=gl_color,
                    width=1.6,
                    mode="line_strip",
                    antialias=True,
                )
                self.gl_view.addItem(gl_line)
                self.gl_vessel_items.append(gl_line)

    def _plot_compartment_curves(self) -> None:
        self.compartment_plot.clear()
        self.compartment_plot.addItem(self.time_cursor)
        if self._summary is None or self.snapshot is None:
            return
        times = self._summary["times_s"]
        if times.size == 0:
            return
        use_dose = self.snapshot.concentration is not None and np.any(
            self._summary["total_dose_umol"] > 0.0
        )
        if use_dose:
            self.compartment_plot.setLabel("left", "Dose", "µmol")
        else:
            self.compartment_plot.setLabel("left", "Share", "%")

        for code, name, rgba, _ in COMPARTMENT_SPECS:
            series = (
                self._summary["dose_umol"][code]
                if use_dose
                else self._summary["fractions"][code] * 100.0
            )
            if not np.any(series > 0.0):
                continue
            pen = pg.mkPen((rgba[0], rgba[1], rgba[2], 235), width=2.0)
            symbol = "o" if times.size <= 24 else None
            self.compartment_plot.plot(
                times,
                series,
                name=name,
                pen=pen,
                symbol=symbol,
                symbolSize=5,
                symbolBrush=(rgba[0], rgba[1], rgba[2], 235),
            )

    def _slider_changed(self, value: int) -> None:
        self._render_current_frame(reset_camera=False)
        self.frame_changed.emit(int(value))

    def _render_current_frame(self, *_args, reset_camera: bool = False) -> None:
        if self.snapshot is None or self._summary is None:
            return
        times = self._summary["times_s"]
        n_frames = int(times.size)
        if n_frames == 0:
            return
        frame_idx = int(np.clip(self.time_slider.value(), 0, n_frames - 1))
        t_cur = float(times[frame_idx])
        self.time_label.setText(
            f"{_format_time_label(t_cur)} ({frame_idx + 1}/{n_frames})"
        )
        self.time_cursor.setPos(t_cur)

        # Update checkbox counts for current frame
        for code, name, _, _ in COMPARTMENT_SPECS:
            cnt = int(self._summary["counts"][code][frame_idx])
            self.compartment_checks[code].setText(f"{name} ({cnt:,})")

        indices = select_display_particles(
            self.snapshot,
            frame_idx,
            self.visible_compartments(),
            max_points=self.max_points_spin.value(),
        )
        pos_mm = (
            np.asarray(self.snapshot.positions_m[frame_idx, indices], dtype=np.float64)
            * 1000.0
        )
        pool_index = self.pool_combo.currentIndex() - 1
        colors_u8 = compute_particle_colors(
            self.snapshot,
            frame_idx,
            indices,
            color_mode=self.color_mode_combo.currentText(),
            pool_index=pool_index,
        )
        size = float(self.point_size_slider.value())
        # Cache QBrush instances by RGBA tuple for fast rendering of large clouds.
        brush_cache = {}
        fast_brushes = []
        for row in colors_u8:
            key = (int(row[0]), int(row[1]), int(row[2]), int(row[3]))
            br = brush_cache.get(key)
            if br is None:
                br = pg.mkBrush(*key)
                brush_cache[key] = br
            fast_brushes.append(br)

        if pos_mm.shape[0] > 0:
            self.proj_scatters["xy"].setData(
                x=pos_mm[:, 0], y=pos_mm[:, 1], size=size, brush=fast_brushes, pen=None
            )
            self.proj_scatters["xz"].setData(
                x=pos_mm[:, 0], y=pos_mm[:, 2], size=size, brush=fast_brushes, pen=None
            )
            self.proj_scatters["yz"].setData(
                x=pos_mm[:, 1], y=pos_mm[:, 2], size=size, brush=fast_brushes, pen=None
            )
        else:
            for scatter in self.proj_scatters.values():
                scatter.setData([], [])

        if self.gl_scatter is not None:
            if pos_mm.shape[0] > 0:
                colors_f32 = colors_u8.astype(np.float32) / 255.0
                self.gl_scatter.setData(
                    pos=pos_mm.astype(np.float32),
                    color=colors_f32,
                    size=max(2.0, size),
                )
            else:
                self.gl_scatter.setData(pos=np.zeros((0, 3), dtype=np.float32))
            if reset_camera and self.gl_view is not None:
                self.gl_view.setCameraPosition(distance=float(max(self._fov_mm) * 1.85))

        # Summary text
        total_particles = int(self.snapshot.compartment.shape[1])
        parts = [f"Rendered {indices.size:,}/{total_particles:,} particles"]
        use_dose = self.snapshot.concentration is not None and np.any(
            self._summary["total_dose_umol"] > 0.0
        )
        if use_dose:
            parts.append(
                f"Active dose: {self._summary['total_dose_umol'][frame_idx]:.4g} µmol"
            )
        for code, name, _, _ in COMPARTMENT_SPECS:
            cnt = int(self._summary["counts"][code][frame_idx])
            if cnt > 0:
                pct = self._summary["fractions"][code][frame_idx] * 100.0
                if use_dose:
                    dose = self._summary["dose_umol"][code][frame_idx]
                    parts.append(f"{name}: {pct:.1f}% ({dose:.3g} µmol)")
                else:
                    parts.append(f"{name}: {pct:.1f}%")
        self.summary_label.setText(" · ".join(parts))

    def _play_toggled(self, playing: bool) -> None:
        if (
            not playing
            or self.snapshot is None
            or np.asarray(self.snapshot.times_s).size < 2
        ):
            self._stop_playback()
            return
        if self.time_slider.value() >= self.time_slider.maximum():
            self.time_slider.setValue(0)
        self.play_button.setText("Pause")
        self._playback_anchor_wall = time.monotonic()
        self._playback_anchor_frame = float(self.time_slider.value())
        self.playback_timer.start()

    def _speed_changed(self, *_args) -> None:
        if self.playback_timer.isActive():
            self._playback_anchor_wall = time.monotonic()
            self._playback_anchor_frame = float(self.time_slider.value())

    def _advance_playback(self) -> None:
        if self._playback_anchor_wall is None or self.snapshot is None:
            return
        n_frames = int(np.asarray(self.snapshot.times_s).size)
        if n_frames < 2:
            self._stop_playback()
            return
        elapsed = max(0.0, time.monotonic() - self._playback_anchor_wall)
        target = int(
            np.floor(self._playback_anchor_frame + elapsed * self.speed_spin.value())
        )
        maximum = self.time_slider.maximum()
        if target <= maximum:
            self.time_slider.setValue(target)
            return
        if self.loop_checkbox.isChecked():
            target %= maximum + 1
            self.time_slider.setValue(target)
            self._playback_anchor_wall = time.monotonic()
            self._playback_anchor_frame = float(target)
        else:
            self.time_slider.setValue(maximum)
            self._stop_playback()

    def _stop_playback(self) -> None:
        self.playback_timer.stop()
        self._playback_anchor_wall = None
        prev = self.play_button.blockSignals(True)
        self.play_button.setChecked(False)
        self.play_button.setText("Play")
        self.play_button.blockSignals(prev)
