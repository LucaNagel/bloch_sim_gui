"""Interactive orthogonal-slice and 3D viewers for phantom volumes."""

from __future__ import annotations

import os
import time
import weakref
from typing import Tuple

import numpy as np
import pyqtgraph as pg
from scipy.ndimage import zoom
from PyQt5.QtCore import Qt, QTimer, pyqtSignal
from PyQt5.QtWidgets import (
    QApplication,
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QSlider,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from ..motion import ParticleSnapshot, coerce_motion
from ..units import NUCLEUS_GAMMA_HZ_PER_T, hz_to_ppm, ppm_to_hz
from .particle_viewer import ParticleSnapshotViewerWidget
from .widgets import compact_image_histogram

try:
    import pyqtgraph.opengl as gl

    HAS_OPENGL = True
except Exception:
    gl = None
    HAS_OPENGL = False


class _SliceScrollViewBox(pg.ViewBox):
    """Use an unmodified wheel/trackpad gesture to step through slices."""

    # One mouse-wheel notch is 120 units and steps one slice. Trackpads send
    # many small deltas per swipe, so they must travel further per slice.
    WHEEL_NOTCH = 120.0
    TRACKPAD_STEP = 360.0

    def __init__(self, scroll_callback, *, enable_menu=False):
        super().__init__(enableMenu=enable_menu)
        self._scroll_callback = scroll_callback
        self._scroll_accumulated = 0.0

    def wheelEvent(self, event, axis=None):
        modifier_getter = getattr(event, "modifiers", None)
        modifiers = (
            modifier_getter()
            if callable(modifier_getter)
            else QApplication.keyboardModifiers()
        )
        if modifiers == Qt.NoModifier:
            delta_getter = getattr(event, "delta", None)
            if callable(delta_getter):
                delta = float(delta_getter())
            else:
                angle_delta = getattr(event, "angleDelta", lambda: None)()
                delta = 0.0 if angle_delta is None else float(angle_delta.y())
            if delta:
                if delta * self._scroll_accumulated < 0:
                    self._scroll_accumulated = 0.0
                self._scroll_accumulated += delta
                threshold = (
                    self.WHEEL_NOTCH
                    if abs(delta) >= self.WHEEL_NOTCH
                    else self.TRACKPAD_STEP
                )
                while abs(self._scroll_accumulated) >= threshold:
                    step = 1 if self._scroll_accumulated > 0 else -1
                    self._scroll_accumulated -= step * threshold
                    self._scroll_callback(step)
                event.accept()
                return
        super().wheelEvent(event, axis=axis)


def phantom_motion_property_maps(phantom):
    """Return ordered list of ``(label, array, unit)`` for motion/DCE maps."""
    if phantom is None:
        return []
    shape = tuple(int(v) for v in phantom.shape)
    maps = []
    comp = coerce_motion(getattr(phantom, "motion", None))
    if comp is not None and comp.diffusion is not None:
        diff = comp.diffusion
        if diff.is_spatial_tensor:
            voigt = np.asarray(diff.diffusion_tensor_m2_s, dtype=float)
            md = (voigt[..., 0] + voigt[..., 1] + voigt[..., 2]) / 3.0 * 1e9
            maps.append(("ADC / MD", md.reshape(shape), "×10⁻³ mm²/s"))
            mat = np.zeros((*voigt.shape[:-1], 3, 3), dtype=float)
            mat[..., 0, 0] = voigt[..., 0]
            mat[..., 1, 1] = voigt[..., 1]
            mat[..., 2, 2] = voigt[..., 2]
            mat[..., 0, 1] = mat[..., 1, 0] = voigt[..., 3]
            mat[..., 0, 2] = mat[..., 2, 0] = voigt[..., 4]
            mat[..., 1, 2] = mat[..., 2, 1] = voigt[..., 5]
            eig = np.linalg.eigvalsh(mat)
            mean_e = np.mean(eig, axis=-1, keepdims=True)
            norm = np.linalg.norm(eig, axis=-1)
            fa = np.where(
                norm > 1e-18,
                np.sqrt(1.5)
                * np.linalg.norm(eig - mean_e, axis=-1)
                / np.maximum(norm, 1e-18),
                0.0,
            )
            maps.append(("Fractional anisotropy (FA)", fa.reshape(shape), ""))
        elif diff.is_spatial:
            adc = np.asarray(diff.diffusivity_m2_s, dtype=float).reshape(shape) * 1e9
            maps.append(("ADC / MD", adc, "×10⁻³ mm²/s"))
        elif diff.scalar_diffusivity > 0.0:
            adc = np.full(shape, diff.scalar_diffusivity * 1e9, dtype=float)
            maps.append(("ADC / MD", adc, "×10⁻³ mm²/s"))
        if diff.has_ivim:
            if isinstance(diff.perfusion_fraction, np.ndarray):
                ivim = (
                    np.asarray(diff.perfusion_fraction, dtype=float).reshape(shape)
                    * 100.0
                )
            else:
                ivim = np.full(
                    shape, float(diff.perfusion_fraction) * 100.0, dtype=float
                )
            maps.append(("IVIM fraction f", ivim, "%"))
        if diff.restricted_mask is not None:
            bar = np.asarray(diff.restricted_mask, dtype=float).reshape(shape)
            maps.append(("Compartment barriers", bar, "id"))
    if (
        comp is not None
        and comp.velocity is not None
        and comp.velocity.has_nonzero_motion
    ):
        vel = comp.velocity
        if vel.velocity_map_m_s is not None:
            vmap = (
                np.asarray(vel.velocity_map_m_s, dtype=float).reshape((*shape, 3))
                * 1000.0
            )
            vmag = np.linalg.norm(vmap, axis=-1)
            maps.append(("Velocity |v|", vmag, "mm/s"))
            maps.append(("Velocity vz", vmap[..., 2], "mm/s"))
        elif vel.constant_velocity_m_s is not None:
            speed = float(np.linalg.norm(vel.constant_velocity_m_s)) * 1000.0
            maps.append(("Velocity |v|", np.full(shape, speed, dtype=float), "mm/s"))
        if vel.hybrid_blood is not None:
            hb = vel.hybrid_blood
            if isinstance(hb.blood_volume_fraction, np.ndarray):
                frac = (
                    np.asarray(hb.blood_volume_fraction, dtype=float).reshape(shape)
                    * 100.0
                )
            else:
                frac = np.full(
                    shape, float(hb.blood_volume_fraction) * 100.0, dtype=float
                )
            maps.append(("Fluid fraction φ", frac, "%"))
    cr = getattr(phantom, "contrast_relaxation", None)
    if cr is not None:
        peak_dr1 = np.max(np.asarray(cr.delta_r1_s_inv, dtype=float), axis=0)
        cmap = np.asarray(cr.compartment_map, dtype=np.int32).reshape(shape)
        out = np.zeros(shape, dtype=float)
        inside = cmap >= 0
        out[inside] = peak_dr1[cmap[inside]]
        maps.append(("DCE peak ΔR1", out, "s⁻¹"))
    return maps


def anatomy_label_lookup_table(phantom):
    """RGBA lookup table of the phantom's tissue labels, None if unknown."""
    if not hasattr(phantom, "tissue_label_names"):
        return None
    colors = getattr(phantom, "tissue_label_colors", None)
    if colors is None:
        from ..mouse_phantom import MOUSE_TISSUE_COLORS

        colors = MOUSE_TISSUE_COLORS
    return np.array([(*color, 255) for color in colors], dtype=np.ubyte)


class VolumeViewerWidget(QWidget):
    """Show a scalar 3D volume as linked orthogonal planes and a point cloud."""

    indices_changed = pyqtSignal(tuple)

    def __init__(self, parent=None, *, show_3d: bool = True):
        super().__init__(parent)
        self.data = np.zeros((1, 1, 1), dtype=float)
        self.mask = np.ones((1, 1, 1), dtype=bool)
        self.fov_m = (1.0, 1.0, 1.0)
        self.display_levels = None
        self.color_map = None
        self.lookup_table = None
        # Slice value shown outside the mask; None uses the lower display level.
        self.outside_value = None
        self.interpolation = "nearest"
        self._gl_sample_indices = None
        self._gl_sample_positions = None
        self._build_ui(show_3d=show_3d)

    def _build_ui(self, *, show_3d=True):
        layout = QVBoxLayout(self)
        self.tabs = QTabWidget()
        layout.addWidget(self.tabs)

        slices = QWidget()
        slices_layout = QGridLayout(slices)
        self.slices_layout = slices_layout
        slices_layout.setColumnStretch(0, 1)
        slices_layout.setColumnStretch(1, 1)
        slices_layout.setColumnStretch(2, 1)
        self.xy_view = self._image_view("xy", "Axial (XY)", "x", "y")
        self.xz_view = self._image_view("xz", "Coronal (XZ)", "x", "z")
        self.yz_view = self._image_view("yz", "Sagittal (YZ)", "y", "z")
        self.slice_markers = {}
        viewer_ref = weakref.ref(self)
        for plane, view in (
            ("xy", self.xy_view),
            ("xz", self.xz_view),
            ("yz", self.yz_view),
        ):
            marker = pg.ScatterPlotItem(
                size=16,
                symbol="+",
                pen=pg.mkPen("y", width=2),
                brush=None,
            )
            marker.setZValue(100)
            view.getView().addItem(marker, ignoreBounds=True)
            self.slice_markers[plane] = marker

            def select_from_click(event, selected_plane=plane, ref=viewer_ref):
                viewer = ref()
                if viewer is not None:
                    viewer._slice_clicked(selected_plane, event)

            view.getView().scene().sigMouseClicked.connect(select_from_click)
        slices_layout.addWidget(self.xy_view, 0, 0)
        slices_layout.addWidget(self.xz_view, 0, 1)
        slices_layout.addWidget(self.yz_view, 0, 2)
        self.index_labels = []
        self.sliders = []
        self.slider_controls = []
        for axis in "XYZ":
            controls = QWidget()
            controls_layout = QHBoxLayout(controls)
            controls_layout.setContentsMargins(4, 0, 4, 0)
            controls_layout.setSpacing(6)
            controls_layout.addWidget(QLabel(f"{axis} index"))
            slider = QSlider(Qt.Horizontal)
            slider.setMinimumWidth(80)
            slider.setToolTip(
                f"Select the {axis} slice. You can also scroll on the matching image."
            )
            slider.valueChanged.connect(self._indices_updated)
            label = QLabel("0")
            label.setMinimumWidth(82)
            controls_layout.addWidget(slider, 1)
            controls_layout.addWidget(label)
            self.sliders.append(slider)
            self.index_labels.append(label)
            self.slider_controls.append(controls)
        # Each plane is moved along its orthogonal axis.
        slices_layout.addWidget(self.slider_controls[2], 1, 0)
        slices_layout.addWidget(self.slider_controls[1], 1, 1)
        slices_layout.addWidget(self.slider_controls[0], 1, 2)
        self.tabs.addTab(slices, "Orthogonal slices")

        self.gl_view = None
        self.scatter = None
        self.bounds = None
        self.gl_grid = None
        self.info = QLabel("No volume")
        self.info.setWordWrap(True)
        if not show_3d:
            self.tabs.tabBar().hide()
            layout.addWidget(self.info)
            return
        three_d_page = QWidget()
        three_d_layout = QVBoxLayout(three_d_page)
        three_d_layout.setContentsMargins(0, 0, 0, 0)
        if HAS_OPENGL and os.environ.get("QT_QPA_PLATFORM", "").lower() != "offscreen":
            self.gl_view = gl.GLViewWidget()
            self.gl_view.setCameraPosition(distance=300, elevation=25, azimuth=35)
            self.gl_grid = gl.GLGridItem()
            self.gl_view.addItem(self.gl_grid)
            self.bounds = gl.GLLinePlotItem(
                pos=np.zeros((0, 3)),
                color=(0.85, 0.85, 0.85, 0.8),
                width=1.5,
                mode="lines",
                antialias=True,
            )
            self.gl_view.addItem(self.bounds)
            self.scatter = gl.GLScatterPlotItem(
                pos=np.zeros((0, 3)), color=(1, 1, 1, 1), size=5
            )
            self.gl_view.addItem(self.scatter)
            three_d_layout.addWidget(self.gl_view, 1)
        else:
            unavailable = QLabel("OpenGL volume view unavailable")
            unavailable.setAlignment(Qt.AlignCenter)
            three_d_layout.addWidget(unavailable, 1)

        point_size_row = QHBoxLayout()
        point_size_row.setContentsMargins(8, 2, 8, 4)
        point_size_row.addWidget(QLabel("Point size"))
        self.point_size_slider = QSlider(Qt.Horizontal)
        self.point_size_slider.setRange(1, 30)
        self.point_size_slider.setValue(5)
        self.point_size_slider.setSingleStep(1)
        self.point_size_slider.setPageStep(5)
        self.point_size_slider.setMinimumWidth(140)
        self.point_size_slider.setToolTip(
            "Change the rendered point diameter in the 3D point cloud"
        )
        self.point_size_slider.setEnabled(self.scatter is not None)
        self.point_size_slider.valueChanged.connect(self._point_size_changed)
        point_size_row.addWidget(self.point_size_slider, 1)
        self.point_size_label = QLabel("5 px")
        self.point_size_label.setMinimumWidth(42)
        point_size_row.addWidget(self.point_size_label)
        three_d_layout.addLayout(point_size_row)
        self.tabs.addTab(three_d_page, "3D")
        layout.addWidget(self.info)

    def _image_view(
        self,
        plane: str,
        title: str,
        horizontal_axis: str,
        vertical_axis: str,
    ) -> pg.ImageView:
        viewer_ref = weakref.ref(self)

        def scroll_slice(step, selected_plane=plane, ref=viewer_ref):
            viewer = ref()
            if viewer is not None:
                viewer._slice_scrolled(selected_plane, step)

        view = pg.ImageView(view=_SliceScrollViewBox(scroll_slice))
        # ImageView defaults to image-style coordinates with Y increasing
        # downwards. Phantom geometry and the designer canvas use Cartesian
        # coordinates, so keep +X right and +Y/+Z up in every slice view.
        view.getView().invertY(False)
        view.ui.roiBtn.hide()
        view.ui.menuBtn.hide()
        compact_image_histogram(view)
        view.ui.histogram.axis.tickStrings = lambda values, scale, spacing: [
            f"{value * scale:.2f}" for value in values
        ]
        view.setObjectName(title)
        view.setToolTip(
            f"{title}; horizontal {horizontal_axis} [mm], "
            f"vertical {vertical_axis} [mm]. Click to select a voxel; scroll or "
            "swipe vertically to change the slice."
        )
        return view

    @property
    def indices(self) -> Tuple[int, int, int]:
        return tuple(slider.value() for slider in self.sliders)

    def set_indices(self, indices) -> None:
        """Move all three slice sliders at once and redraw a single time."""
        previous = [slider.blockSignals(True) for slider in self.sliders]
        try:
            for slider, value in zip(self.sliders, indices):
                slider.setValue(int(value))
        finally:
            for slider, was_blocked in zip(self.sliders, previous):
                slider.blockSignals(was_blocked)
        self._indices_updated()

    def set_volume(
        self,
        data,
        *,
        mask=None,
        fov_m=None,
        name: str = "Volume",
        unit: str = "",
        levels=None,
        color_map=None,
        lookup_table=None,
        interpolation: str = "nearest",
    ) -> None:
        native_values = np.asarray(data, dtype=float)
        values = self._promote_to_volume(native_values)
        if values is None:
            raise ValueError("volume data must be 1D, 2D, or 3D")

        if mask is None:
            volume_mask = np.ones(values.shape, dtype=bool)
        else:
            native_mask = np.asarray(mask, dtype=bool)
            if native_mask.shape == native_values.shape:
                # Apply exactly the same singleton axes as for the data.  A
                # plain (X, Y) mask cannot be broadcast directly to (X, Y, 1).
                mask_candidate = self._promote_to_volume(native_mask)
            else:
                mask_candidate = native_mask
            try:
                volume_mask = np.broadcast_to(mask_candidate, values.shape).copy()
            except ValueError:
                promoted_mask = self._promote_to_volume(native_mask)
                if promoted_mask is None:
                    raise ValueError(
                        f"mask shape {native_mask.shape} is incompatible with "
                        f"volume shape {native_values.shape}"
                    ) from None
                try:
                    volume_mask = np.broadcast_to(promoted_mask, values.shape).copy()
                except ValueError:
                    raise ValueError(
                        f"mask shape {native_mask.shape} is incompatible with "
                        f"volume shape {native_values.shape}"
                    ) from None

        self.data = values
        self.mask = volume_mask
        self.color_map = color_map
        self.lookup_table = lookup_table
        self.interpolation = str(interpolation)
        if levels is None:
            self.display_levels = None
        else:
            low, high = (float(value) for value in levels)
            if not np.isfinite(low) or not np.isfinite(high) or high <= low:
                raise ValueError(
                    "display levels must be finite and strictly increasing"
                )
            self.display_levels = (low, high)
        if fov_m is not None:
            fov = tuple(float(value) for value in fov_m)
            if len(fov) < 3:
                in_plane_voxel = min(
                    fov[index] / values.shape[index] for index in range(len(fov))
                )
                fov = fov + (in_plane_voxel,) * (3 - len(fov))
            self.fov_m = fov[:3]
        previous_signal_states = [slider.blockSignals(True) for slider in self.sliders]
        try:
            for slider, count in zip(self.sliders, values.shape):
                slider.setRange(0, count - 1)
                slider.setValue(count // 2)
        finally:
            for slider, was_blocked in zip(self.sliders, previous_signal_states):
                slider.blockSignals(was_blocked)
        self._indices_updated()
        self._update_3d(reset_camera=True)
        self._update_info(name, unit)

    def update_volume_data(
        self,
        data,
        *,
        name: str = "Volume",
        unit: str = "",
        levels=None,
        color_map=None,
        lookup_table=None,
    ) -> None:
        """Replace scalar values while preserving slices and the 3D camera."""
        native_values = np.asarray(data, dtype=float)
        values = self._promote_to_volume(native_values)
        if values is None or values.shape != self.data.shape:
            raise ValueError(
                f"updated volume shape must remain {self.data.shape}, got "
                f"{None if values is None else values.shape}"
            )
        self.data = values
        self.color_map = color_map
        self.lookup_table = lookup_table
        if levels is None:
            self.display_levels = None
        else:
            low, high = (float(value) for value in levels)
            if not np.isfinite(low) or not np.isfinite(high) or high <= low:
                raise ValueError(
                    "display levels must be finite and strictly increasing"
                )
            self.display_levels = (low, high)
        self._indices_updated()
        self._update_3d(reset_camera=False)
        self._update_info(name, unit)

    def _update_info(self, name: str, unit: str) -> None:
        active = self.data[self.mask & np.isfinite(self.data)]
        if active.size:
            self.info.setText(
                f"{name}: shape={self.data.shape}; range={active.min():.5g}…"
                f"{active.max():.5g} {unit}"
            )
        else:
            self.info.setText(f"{name}: no active voxels")

    @staticmethod
    def _promote_to_volume(values):
        """Return a canonical ``(X, Y, Z)`` view without reordering axes."""
        if values.ndim == 1:
            return values[:, None, None]
        if values.ndim == 2:
            return values[:, :, None]
        if values.ndim == 3:
            return values
        return None

    def _indices_updated(self):
        # Clamp defensively as Qt may still deliver a queued valueChanged event
        # after a volume with different dimensions has been installed.
        indices = tuple(
            min(max(value, 0), count - 1)
            for value, count in zip(self.indices, self.data.shape)
        )
        if indices != self.indices:
            for slider, value in zip(self.sliders, indices):
                previous = slider.blockSignals(True)
                slider.setValue(value)
                slider.blockSignals(previous)
        ix, iy, iz = indices
        for axis, (label, value, count, fov) in enumerate(
            zip(self.index_labels, indices, self.data.shape, self.fov_m)
        ):
            position_mm = ((value + 0.5) / count - 0.5) * fov * 1000.0
            label.setText(f"{value} ({position_mm:.4g} mm)")
        levels = self._levels()
        xy = np.where(self.mask[:, :, iz], self.data[:, :, iz], np.nan)
        xz = np.where(self.mask[:, iy, :], self.data[:, iy, :], np.nan)
        yz = np.where(self.mask[ix, :, :], self.data[ix, :, :], np.nan)
        self._set_slice_image(self.xy_view, xy, levels, (self.fov_m[0], self.fov_m[1]))
        self._set_slice_image(self.xz_view, xz, levels, (self.fov_m[0], self.fov_m[2]))
        self._set_slice_image(self.yz_view, yz, levels, (self.fov_m[1], self.fov_m[2]))
        positions_mm = tuple(
            ((value + 0.5) / count - 0.5) * fov * 1000.0
            for value, count, fov in zip(indices, self.data.shape, self.fov_m)
        )
        self.slice_markers["xy"].setData([positions_mm[0]], [positions_mm[1]])
        self.slice_markers["xz"].setData([positions_mm[0]], [positions_mm[2]])
        self.slice_markers["yz"].setData([positions_mm[1]], [positions_mm[2]])
        self.indices_changed.emit(indices)

    def _slice_clicked(self, plane: str, event) -> None:
        if event.button() != Qt.LeftButton:
            return
        view = {"xy": self.xy_view, "xz": self.xz_view, "yz": self.yz_view}[plane]
        view_box = view.getView()
        if not view_box.sceneBoundingRect().contains(event.scenePos()):
            return
        point = view_box.mapSceneToView(event.scenePos())
        self._select_plane_coordinates(plane, point.x(), point.y())

    def _slice_scrolled(self, plane: str, step: int) -> None:
        axis = {"xy": 2, "xz": 1, "yz": 0}.get(plane)
        if axis is None:
            raise ValueError("plane must be 'xy', 'xz', or 'yz'")
        slider = self.sliders[axis]
        slider.setValue(
            int(np.clip(slider.value() + int(np.sign(step)), 0, slider.maximum()))
        )

    def _select_plane_coordinates(
        self, plane: str, horizontal_mm: float, vertical_mm: float
    ) -> None:
        """Select a voxel from physical coordinates in an orthogonal plane."""
        axes = {"xy": (0, 1), "xz": (0, 2), "yz": (1, 2)}
        if plane not in axes:
            raise ValueError("plane must be 'xy', 'xz', or 'yz'")
        selected = list(self.indices)
        for axis, coordinate_mm in zip(
            axes[plane], (float(horizontal_mm), float(vertical_mm))
        ):
            count = self.data.shape[axis]
            extent_mm = self.fov_m[axis] * 1000.0
            index = int(np.floor((coordinate_mm / extent_mm + 0.5) * count))
            selected[axis] = int(np.clip(index, 0, count - 1))
        previous_states = [slider.blockSignals(True) for slider in self.sliders]
        try:
            for slider, value in zip(self.sliders, selected):
                slider.setValue(value)
        finally:
            for slider, was_blocked in zip(self.sliders, previous_states):
                slider.blockSignals(was_blocked)
        self._indices_updated()

    def _set_slice_image(self, view: pg.ImageView, values, levels, fov_m) -> None:
        """Display a slice without passing NaN/Inf histogram ranges to Qt."""
        low, high = levels
        display = np.nan_to_num(
            np.asarray(values, dtype=float),
            copy=True,
            nan=low if self.outside_value is None else self.outside_value,
            posinf=high,
            neginf=low,
        )
        order = {"nearest": 0, "linear": 1, "cubic": 3}.get(self.interpolation, 0)
        if order and min(display.shape) > 0:
            display = zoom(
                display,
                8,
                order=order,
                mode="nearest",
                prefilter=order > 1,
            )
        if self.color_map is not None:
            view.setColorMap(self.color_map)
        view.setImage(
            display,
            autoLevels=False,
            levels=levels,
            autoHistogramRange=False,
            pos=(-fov_m[0] * 500.0, -fov_m[1] * 500.0),
            scale=(
                fov_m[0] * 1000.0 / display.shape[0],
                fov_m[1] * 1000.0 / display.shape[1],
            ),
        )
        if self.lookup_table is not None:
            view.getImageItem().setLookupTable(self.lookup_table)
        view.ui.histogram.setHistogramRange(low, high)

    def _levels(self):
        if self.display_levels is not None:
            return self.display_levels
        valid = self.data[self.mask & np.isfinite(self.data)]
        if valid.size == 0:
            return (0.0, 1.0)
        low, high = float(valid.min()), float(valid.max())
        if np.isclose(low, high):
            delta = max(1e-6, abs(low) * 1e-6)
            return low - delta, high + delta
        return low, high

    def _update_3d(self, *, reset_camera=True):
        if self.scatter is None:
            return
        fov_mm = np.asarray(self.fov_m, dtype=float) * 1000.0
        if (
            reset_camera
            or self._gl_sample_indices is None
            or self._gl_sample_positions is None
        ):
            indices = np.argwhere(self.mask)
            if indices.size == 0:
                self._gl_sample_indices = None
                self._gl_sample_positions = None
                self.scatter.setData(pos=np.zeros((0, 3)))
                return
            maximum_points = 20000
            stride = max(1, int(np.ceil(len(indices) / maximum_points)))
            indices = indices[::stride]
            shape = np.asarray(self.data.shape, dtype=float)
            positions = ((indices + 0.5) / shape - 0.5) * fov_mm
            self._gl_sample_indices = indices
            self._gl_sample_positions = np.asarray(positions, dtype=np.float32)
        else:
            indices = self._gl_sample_indices
            positions = self._gl_sample_positions
        values = self.data[tuple(indices.T)]
        finite = np.isfinite(values)
        low, high = self._levels()
        normalized = np.zeros(values.shape, dtype=float)
        normalized[finite] = np.clip(
            (values[finite] - low) / max(high - low, 1e-15), 0, 1
        )
        if self.lookup_table is not None:
            indices_lut = np.clip(
                np.rint(normalized * (len(self.lookup_table) - 1)),
                0,
                len(self.lookup_table) - 1,
            ).astype(np.intp)
            colors = np.asarray(self.lookup_table[indices_lut], dtype=float) / 255.0
        elif self.color_map is not None:
            colors = self.color_map.map(normalized, mode="float")
        else:
            colors = pg.colormap.get("viridis").map(normalized, mode="float")
        colors = np.asarray(colors, dtype=np.float32)
        if colors.shape[-1] == 3:
            colors = np.concatenate(
                (colors, np.ones(colors.shape[:-1] + (1,), dtype=np.float32)), axis=-1
            )
        colors[~finite, 3] = 0.0
        self.scatter.setData(
            pos=positions,
            color=colors,
            size=float(self.point_size_slider.value()),
        )
        half = fov_mm / 2.0
        corners = np.asarray(
            [
                (x, y, z)
                for z in (-half[2], half[2])
                for y in (-half[1], half[1])
                for x in (-half[0], half[0])
            ],
            dtype=np.float32,
        )
        edge_indices = (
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
        self.bounds.setData(
            pos=np.vstack([corners[list(edge)] for edge in edge_indices])
        )
        self.gl_grid.setSize(x=fov_mm[0], y=fov_mm[1], z=0)
        self.gl_grid.setSpacing(
            x=max(fov_mm[0] / 10.0, 1e-6),
            y=max(fov_mm[1] / 10.0, 1e-6),
            z=1.0,
        )
        self.gl_grid.resetTransform()
        self.gl_grid.translate(0, 0, -half[2])
        if reset_camera:
            self.gl_view.setCameraPosition(distance=float(max(fov_mm) * 1.8))

    def _point_size_changed(self, value):
        size = int(value)
        self.point_size_label.setText(f"{size} px")
        if self.scatter is not None:
            self.scatter.setData(size=float(size))


class PhantomInspectorWidget(QWidget):
    """Interactive spatial maps plus per-voxel frequency distribution."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.phantom = None
        layout = QVBoxLayout(self)
        row = QHBoxLayout()
        row.addWidget(QLabel("Map"))
        self.map_combo = QComboBox()
        self.map_combo.currentTextChanged.connect(self._map_changed)
        row.addWidget(self.map_combo)
        row.addWidget(QLabel("Frequency display"))
        self.frequency_unit_combo = QComboBox()
        self.frequency_unit_combo.addItems(["ppm", "Hz", "kHz"])
        self.frequency_unit_combo.currentTextChanged.connect(
            self._frequency_display_changed
        )
        row.addWidget(self.frequency_unit_combo)
        self.preview_field_strength = QDoubleSpinBox()
        self.preview_field_strength.setRange(0.001, 1000.0)
        self.preview_field_strength.setDecimals(4)
        self.preview_field_strength.setValue(7.0)
        self.preview_field_strength.setSuffix(" T")
        self.preview_field_strength.valueChanged.connect(
            self._frequency_display_changed
        )
        row.addWidget(self.preview_field_strength)
        self.preview_nucleus = QComboBox()
        self.preview_nucleus.addItems(sorted(NUCLEUS_GAMMA_HZ_PER_T))
        self.preview_nucleus.currentTextChanged.connect(self._frequency_display_changed)
        row.addWidget(self.preview_nucleus)
        row.addStretch()
        layout.addLayout(row)
        self.volume = VolumeViewerWidget()
        self.volume.indices_changed.connect(self._update_spectrum)
        layout.addWidget(self.volume, 3)
        self.spectrum_plot = pg.PlotWidget(title="Frequency distribution at voxel")
        self.spectrum_plot.setLabel("bottom", "Frequency", "ppm")
        self.spectrum_plot.setLabel("left", "Amplitude", "a.u.")
        layout.addWidget(self.spectrum_plot, 1)
        self.spectrum_info = QLabel("No spectral distribution")
        layout.addWidget(self.spectrum_info)

    def set_phantom(self, phantom) -> None:
        self.phantom = phantom
        self.preview_field_strength.blockSignals(True)
        self.preview_nucleus.blockSignals(True)
        self.frequency_unit_combo.blockSignals(True)
        self.preview_field_strength.setValue(
            float(getattr(phantom, "field_strength", 7.0))
        )
        nucleus = str(getattr(phantom, "nucleus", "C13"))
        nucleus_index = self.preview_nucleus.findText(nucleus)
        self.preview_nucleus.setCurrentIndex(max(0, nucleus_index))
        self.frequency_unit_combo.setCurrentText("ppm")
        self.frequency_unit_combo.blockSignals(False)
        self.preview_nucleus.blockSignals(False)
        self.preview_field_strength.blockSignals(False)
        self.map_combo.blockSignals(True)
        self.map_combo.clear()
        self.map_combo.addItems(
            ["Proton density", "T1", "T2/T2*", "B0", "Mean frequency", "Mask"]
        )
        if hasattr(phantom, "species"):
            self.map_combo.addItems(
                [f"Peak: {species.name}" for species in phantom.species]
            )
        if hasattr(phantom, "kpl_map_s_inv"):
            self.map_combo.addItem("kPL")
        if hasattr(phantom, "kpa_map_s_inv"):
            self.map_combo.addItem("kPA")
        if hasattr(phantom, "anatomy_labels"):
            self.map_combo.addItem("Anatomy labels")
        if hasattr(phantom, "ph_map"):
            self.map_combo.addItem("pH")
        if hasattr(phantom, "perfusion_arrival_time_s"):
            self.map_combo.addItem("Perfusion arrival")
        if hasattr(phantom, "bolus_rate_map"):
            self.map_combo.addItem("Bolus source")
        if hasattr(phantom, "injected_concentration_map"):
            self.map_combo.addItem("Injected concentration")
        if hasattr(phantom, "displacement_map_m") and getattr(
            getattr(phantom, "config", None), "breathing_enabled", False
        ):
            self.map_combo.addItem("Breathing amplitude")
        self._motion_maps = {
            label: (arr, unit)
            for label, arr, unit in phantom_motion_property_maps(phantom)
        }
        for label in self._motion_maps:
            self.map_combo.addItem(label)
        anatomy_index = self.map_combo.findText("Anatomy labels")
        if anatomy_index >= 0:
            # Anatomical phantoms open on their tissue labels, the contrast
            # that identifies the organs.
            self.map_combo.setCurrentIndex(anatomy_index)
        elif "ADC / MD" in self._motion_maps:
            self.map_combo.setCurrentText("ADC / MD")
        elif "Fluid fraction φ" in self._motion_maps:
            self.map_combo.setCurrentText("Fluid fraction φ")
        elif "Velocity |v|" in self._motion_maps:
            self.map_combo.setCurrentText("Velocity |v|")
        elif "DCE peak ΔR1" in self._motion_maps:
            self.map_combo.setCurrentText("DCE peak ΔR1")
        self.map_combo.blockSignals(False)
        self._map_changed()
        # Updating the volume normally emits an index change, but an already
        # selected centre voxel may not emit one on every Qt backend. Refresh
        # explicitly so a just-loaded phantom always displays its spectrum.
        self._update_spectrum()

    def refresh(self) -> None:
        """Redraw the selected map after the phantom changed in place."""
        self._map_changed()
        self._update_spectrum()

    def _frequency_display_changed(self, *_):
        if self.map_combo.currentText() in {"B0", "Mean frequency"}:
            self._map_changed()
        else:
            self._update_spectrum()

    def _frequency_display(self):
        unit = self.frequency_unit_combo.currentText()
        field_strength = self.preview_field_strength.value()
        nucleus = self.preview_nucleus.currentText()
        scale = 1.0
        if unit == "kHz":
            scale = 1e-3
        return unit, field_strength, nucleus, scale

    def _b0_map_for_display(self):
        unit, field_strength, nucleus, scale = self._frequency_display()
        if unit == "ppm":
            if hasattr(self.phantom, "get_b0_offset_map_ppm"):
                return (
                    self.phantom.get_b0_offset_map_ppm(field_strength, nucleus),
                    "ppm",
                )
            b0 = (
                np.zeros(self.phantom.shape)
                if self.phantom.b0_map is None
                else self.phantom.b0_map
            )
            return hz_to_ppm(b0, field_strength, nucleus), "ppm"
        if hasattr(self.phantom, "get_b0_offset_map_hz"):
            data = self.phantom.get_b0_offset_map_hz(field_strength, nucleus)
        elif hasattr(self.phantom, "b0_offset_hz"):
            data = self.phantom.b0_offset_hz(field_strength, nucleus)
        else:
            data = (
                np.zeros(self.phantom.shape)
                if self.phantom.b0_map is None
                else self.phantom.b0_map
            )
        return data * scale, unit

    def _mean_frequency_for_display(self):
        unit, field_strength, nucleus, scale = self._frequency_display()
        if unit == "ppm":
            if hasattr(self.phantom, "df_map_ppm"):
                return self.phantom.df_map_ppm, "ppm"
            return (
                hz_to_ppm(self.phantom.effective_df_map, field_strength, nucleus),
                "ppm",
            )
        if hasattr(self.phantom, "df_map_ppm"):
            return (
                ppm_to_hz(self.phantom.df_map_ppm, field_strength, nucleus) * scale,
                unit,
            )
        return self.phantom.effective_df_map * scale, unit

    def _map_changed(self):
        if self.phantom is None:
            return
        choice = self.map_combo.currentText()
        unit = ""
        levels = None
        lookup_table = None
        if choice == "Proton density":
            data = self.phantom.pd_map
        elif choice == "T1":
            data = self.phantom.t1_map * 1000
            unit = "ms"
        elif choice == "T2/T2*":
            data = self.phantom.t2_map * 1000
            unit = "ms"
        elif choice == "B0":
            data, unit = self._b0_map_for_display()
        elif choice == "Mean frequency":
            data, unit = self._mean_frequency_for_display()
        elif choice == "Mask":
            data = self.phantom.mask.astype(float)
        elif choice == "kPL":
            data = self.phantom.kpl_map_s_inv
            unit = "s⁻¹"
        elif choice == "kPA":
            data = self.phantom.kpa_map_s_inv
            unit = "s⁻¹"
        elif choice == "Anatomy labels":
            data = self.phantom.anatomy_labels
            unit = "label"
            lookup_table = anatomy_label_lookup_table(self.phantom)
            if lookup_table is not None:
                levels = (0.0, float(len(lookup_table) - 1))
        elif choice == "pH":
            data = self.phantom.ph_map
            unit = "pH"
        elif choice == "Perfusion arrival":
            data = np.nan_to_num(
                self.phantom.perfusion_arrival_time_s,
                nan=0.0,
            )
            unit = "s"
        elif choice == "Bolus source":
            data = self.phantom.bolus_rate_map(self.phantom.preview_bolus_time_s)
            unit = "mol/m³/s"
        elif choice == "Injected concentration":
            data = self.phantom.injected_concentration_map(
                self.phantom.preview_bolus_time_s
            )
        elif choice in getattr(self, "_motion_maps", {}):
            data, unit = self._motion_maps[choice]
            unit = "mM"
        elif choice == "Breathing amplitude":
            quarter_period = 0.25 / self.phantom.config.breathing_rate_hz
            data = (
                np.linalg.norm(self.phantom.displacement_map_m(quarter_period), axis=-1)
                * 1000.0
            )
            unit = "mm"
        elif choice.startswith("Peak: "):
            name = choice[len("Peak: ") :]
            data = self.phantom.concentration_maps[name]
        else:
            return
        self.volume.set_volume(
            data,
            mask=self.phantom.mask,
            fov_m=self.phantom.fov,
            name=choice,
            unit=unit,
            levels=levels,
            lookup_table=lookup_table,
        )

    def _update_spectrum(self, index=None):
        self.spectrum_plot.clear()
        if self.phantom is None or not hasattr(self.phantom, "spectrum_at"):
            self.spectrum_info.setText("Phantom has one frequency per voxel")
            return
        index = self.volume.indices if index is None else tuple(index)
        native_index = index[: len(self.phantom.shape)]
        unit, field_strength, nucleus, scale = self._frequency_display()
        if unit == "ppm" and hasattr(self.phantom, "spectrum_at_ppm"):
            frequency, spectrum = self.phantom.spectrum_at_ppm(
                native_index,
                absolute=True,
                linewidth_field_strength=field_strength,
                nucleus=nucleus,
            )
            axis_label = "Frequency"
            axis_unit = "ppm"
            reference = getattr(self.phantom, "metadata", {}).get(
                "sequence_reference_ppm",
                getattr(self.phantom, "spectral_reference_ppm", None),
            )
            reference_suffix = (
                f"; reference {reference:g} ppm" if reference is not None else ""
            )
            if reference is not None:
                reference_line = pg.InfiniteLine(
                    pos=float(reference),
                    angle=90,
                    pen=pg.mkPen((255, 150, 60), width=2, style=Qt.DashLine),
                )
                reference_line.setZValue(100)
                self.spectrum_plot.addItem(reference_line)
        else:
            frequency, spectrum = self.phantom.spectrum_at(
                native_index,
                field_strength=field_strength,
                nucleus=nucleus,
            )
            frequency = frequency * scale
            axis_label = "Frequency offset"
            axis_unit = unit
            reference_suffix = f"; {field_strength:g} T {nucleus}"
        self.spectrum_plot.setLabel("bottom", axis_label, axis_unit)
        self.spectrum_plot.plot(frequency, spectrum, pen=pg.mkPen("c", width=2))
        bandwidth = getattr(self.phantom, "spectral_bandwidth_ppm", None)
        window_center = getattr(self.phantom, "spectral_window_center_ppm", None)
        points = getattr(self.phantom, "spectral_points", None)
        spectral_suffix = (
            f"; window center {window_center:g} ppm, BW {bandwidth:g} ppm, "
            f"{points} points"
            if window_center is not None
            and bandwidth is not None
            and points is not None
            else (
                f"; BW {bandwidth:g} ppm, {points} points"
                if bandwidth is not None and points is not None
                else ""
            )
        )
        self.spectrum_info.setText(
            f"Voxel {native_index}; {self.phantom.n_species} Lorentzian components"
            f"{spectral_suffix}{reference_suffix}"
        )


class SequenceResultVolumeViewer(QWidget):
    """Spatial magnetization viewer with explicit acquisition semantics."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.result = None
        self.phantom = None
        self._session_runs = {}
        layout = QVBoxLayout(self)
        simulation_row = QHBoxLayout()
        simulation_row.addWidget(QLabel("Simulation"))
        self.simulation_combo = QComboBox()
        self.simulation_combo.setObjectName("spatial_magnetization_simulation_selector")
        self.simulation_combo.setSizeAdjustPolicy(
            QComboBox.AdjustToMinimumContentsLengthWithIcon
        )
        self.simulation_combo.setMinimumContentsLength(30)
        self.simulation_combo.setPlaceholderText("Run a sequence simulation first")
        self.simulation_combo.setEnabled(False)
        self.simulation_combo.setToolTip(
            "Choose a completed simulation, including individual parameter-loop runs. "
            "This changes the magnetization view without changing the sequence setup."
        )
        self.simulation_combo.currentIndexChanged.connect(self._simulation_changed)
        simulation_row.addWidget(self.simulation_combo, 1)
        layout.addLayout(simulation_row)
        semantics = QLabel(
            "This view shows magnetization in object coordinates, not a 3D image "
            "reconstruction. No z-FFT is applied. A z-IFFT is only valid for a "
            "measured Cartesian kz acquisition."
        )
        semantics.setWordWrap(True)
        layout.addWidget(semantics)
        row = QHBoxLayout()
        self.map_combo = QComboBox()
        self.map_combo.addItems(["Mz", "|Mxy|", "Mx", "My", "Mxy phase"])
        self.map_combo.currentTextChanged.connect(self._update)
        row.addWidget(QLabel("Map"))
        row.addWidget(self.map_combo)
        self.state_combo = QComboBox()
        self.state_combo.currentIndexChanged.connect(self._update)
        row.addWidget(QLabel("State"))
        row.addWidget(self.state_combo)
        self.pool_combo = QComboBox()
        self.pool_combo.addItem("Sum")
        self.pool_combo.currentIndexChanged.connect(self._update)
        row.addWidget(QLabel("Pool"))
        row.addWidget(self.pool_combo)
        row.addStretch()
        layout.addLayout(row)
        self.status = QLabel()
        self.status.setWordWrap(True)
        layout.addWidget(self.status)
        self.volume = VolumeViewerWidget()
        self.particle_viewer = ParticleSnapshotViewerWidget()
        self.particle_tab_index = self.volume.tabs.addTab(
            self.particle_viewer, "Particles & Compartments"
        )
        layout.addWidget(self.volume)
        self.clear()

    def clear(self, message="Run a sequence simulation to inspect magnetization."):
        self.result = None
        self.phantom = None
        self._select_session_run(None)
        for control in (self.map_combo, self.state_combo, self.pool_combo):
            control.setEnabled(False)
        self.volume.set_volume(np.zeros((1, 1, 1)), fov_m=(1.0, 1.0, 1.0))
        self.particle_viewer.clear()
        self.volume.tabs.setTabText(self.particle_tab_index, "Particles & Compartments")
        self.volume.hide()
        self.status.setText(message)
        self.status.show()

    def _session_run_label(self, run):
        number = list(self._session_runs).index(run.run_id) + 1
        return run.display_name or f"Simulation {number} · {run.sequence_name}"

    def _select_session_run(self, run_id):
        previous = self.simulation_combo.blockSignals(True)
        self.simulation_combo.setCurrentIndex(
            -1 if run_id is None else self.simulation_combo.findData(run_id)
        )
        self.simulation_combo.blockSignals(previous)

    def add_session_run(self, run, *, current=False):
        """Expose a retained result without copying its magnetization arrays."""
        self._session_runs[run.run_id] = run
        index = self.simulation_combo.findData(run.run_id)
        previous = self.simulation_combo.blockSignals(True)
        if index < 0:
            index = self.simulation_combo.count()
            self.simulation_combo.addItem(self._session_run_label(run), run.run_id)
        else:
            self.simulation_combo.setItemText(index, self._session_run_label(run))
        self.simulation_combo.setItemData(
            index, f"{run.sequence_name} · {run.phantom_name}", Qt.ToolTipRole
        )
        if current or self.result is run.result:
            self.simulation_combo.setCurrentIndex(index)
        elif self.result is None and self.simulation_combo.count() == 1:
            self.simulation_combo.setCurrentIndex(-1)
        self.simulation_combo.blockSignals(previous)
        self.simulation_combo.setEnabled(True)
        self.simulation_combo.setPlaceholderText("Select a completed simulation")

    def remove_session_run(self, run):
        selected = self.simulation_combo.currentData() == run.run_id
        self._session_runs.pop(run.run_id, None)
        index = self.simulation_combo.findData(run.run_id)
        previous = self.simulation_combo.blockSignals(True)
        if index >= 0:
            self.simulation_combo.removeItem(index)
        self.simulation_combo.blockSignals(previous)
        if selected:
            self.clear("The displayed session simulation was deleted")
        self.simulation_combo.setEnabled(bool(self._session_runs))

    def _simulation_changed(self, *_):
        run = self._session_runs.get(self.simulation_combo.currentData())
        if run is not None:
            self.set_result(run.result, run.state["phantom"], preserve_view=True)

    def set_result(self, result, phantom, *, preserve_view=False) -> None:
        state_key = self.state_combo.currentData() if preserve_view else None
        pool_name = self.pool_combo.currentText() if preserve_view else "Sum"
        map_choice = self.map_combo.currentText() if preserve_view else "Mz"
        self.result = result
        self.phantom = phantom
        run = next(
            (run for run in self._session_runs.values() if run.result is result), None
        )
        self._select_session_run(None if run is None else run.run_id)
        has_concentration = (
            result.metadata.get("final_pool_concentration") is not None
            or result.metadata.get("checkpoint_pool_concentration") is not None
        )
        self.map_combo.blockSignals(True)
        self.map_combo.clear()
        map_items = ["Mz", "|Mxy|", "Mx", "My", "Mxy phase"]
        if has_concentration:
            map_items.append("Concentration")
        self.map_combo.addItems(map_items)
        self.map_combo.setCurrentIndex(max(0, self.map_combo.findText(map_choice)))
        self.map_combo.blockSignals(False)
        self.state_combo.blockSignals(True)
        self.state_combo.clear()
        definitions = result.metadata.get("sequence_definitions", {})

        def state_item(time_s, fallback, fallback_key):
            for key, label in (
                ("RephasingEndTime", "After slice rephasing"),
                ("SliceSelectionEndTime", "After slice selection"),
                ("RFExcitationEndTime", "After RF excitation"),
            ):
                if key in definitions and np.isclose(
                    float(time_s), float(definitions[key]), rtol=0.0, atol=1e-9
                ):
                    return f"{label} ({time_s * 1000:.3f} ms)", key
            return fallback, fallback_key

        final_time = float(result.metadata.get("duration_s", 0.0))
        self.state_combo.addItem(*state_item(final_time, "Final", "final"))
        for value in np.asarray(result.checkpoint_times_s):
            self.state_combo.addItem(
                *state_item(
                    value,
                    f"Checkpoint {value * 1000:.3f} ms",
                    f"checkpoint:{value:.12g}",
                )
            )
        self.state_combo.setCurrentIndex(max(0, self.state_combo.findData(state_key)))
        self.state_combo.blockSignals(False)
        self.pool_combo.blockSignals(True)
        self.pool_combo.clear()
        self.pool_combo.addItem("Sum")
        for name in getattr(result, "pool_names", ()):
            self.pool_combo.addItem(str(name))
        self.pool_combo.setCurrentIndex(max(0, self.pool_combo.findText(pool_name)))
        self.pool_combo.setEnabled(bool(getattr(result, "pool_names", ())))
        self.pool_combo.blockSignals(False)
        self.map_combo.setEnabled(True)
        self.state_combo.setEnabled(True)
        if definitions.get("MagnetizationOnly") and not preserve_view:
            self.map_combo.setCurrentText("|Mxy|")
        snapshot = result.metadata.get("particle_snapshot")
        if isinstance(snapshot, ParticleSnapshot):
            self.particle_viewer.set_snapshot(
                snapshot,
                phantom=phantom,
                pool_names=getattr(result, "pool_names", ()),
            )
            self.volume.tabs.setTabText(
                self.particle_tab_index,
                f"Particles & Compartments ({snapshot.compartment.shape[1]:,})",
            )
        else:
            self.particle_viewer.clear()
            self.volume.tabs.setTabText(
                self.particle_tab_index, "Particles & Compartments"
            )
        self.status.hide()
        self.volume.show()
        self._update()

    def _concentration_map(self):
        pool_index = self.pool_combo.currentIndex() - 1
        if self.state_combo.currentIndex() == 0:
            arr = self.result.metadata.get("final_pool_concentration")
            if arr is None:
                return None
            conc = np.asarray(arr, dtype=float)
            if pool_index >= 0 and pool_index < conc.shape[0]:
                return conc[pool_index]
            return np.sum(conc, axis=0)
        checkpoint = self.state_combo.currentIndex() - 1
        arr = self.result.metadata.get("checkpoint_pool_concentration")
        if arr is None:
            return None
        conc = np.asarray(arr, dtype=float)
        if checkpoint < 0 or checkpoint >= conc.shape[0]:
            return None
        if pool_index >= 0 and pool_index < conc.shape[1]:
            return conc[checkpoint, pool_index]
        return np.sum(conc[checkpoint], axis=0)

    def _magnetization(self):
        pool_index = self.pool_combo.currentIndex() - 1
        if self.state_combo.currentIndex() == 0:
            if pool_index >= 0 and self.result.final_pool_magnetization is not None:
                return self.result.final_pool_magnetization[pool_index]
            return self.result.final_magnetization
        checkpoint = self.state_combo.currentIndex() - 1
        if pool_index >= 0 and self.result.checkpoint_pool_magnetization is not None:
            return self.result.checkpoint_pool_magnetization[checkpoint, pool_index]
        return self.result.checkpoint_magnetization[checkpoint]

    def _update(self):
        if self.result is None:
            return
        choice = self.map_combo.currentText()
        if choice == "Concentration":
            conc_data = self._concentration_map()
            if conc_data is not None:
                data, unit = conc_data, "mM"
            else:
                data, unit = np.zeros(self.phantom.shape, dtype=float), "mM"
        else:
            magnetization = self._magnetization()
            mx, my, mz = (magnetization[..., index] for index in range(3))
            if choice == "Mz":
                data, unit = mz, ""
            elif choice == "|Mxy|":
                data, unit = np.hypot(mx, my), ""
            elif choice == "Mx":
                data, unit = mx, ""
            elif choice == "My":
                data, unit = my, ""
            else:
                data, unit = np.arctan2(my, mx), "rad"
        self.volume.set_volume(
            data,
            mask=self.phantom.mask,
            fov_m=self.phantom.fov,
            name=choice,
            unit=unit,
        )
        snapshot = self.result.metadata.get("particle_snapshot")
        if isinstance(snapshot, ParticleSnapshot):
            n_snaps = int(np.asarray(snapshot.times_s).size)
            if n_snaps > 0:
                if self.state_combo.currentIndex() == 0:
                    target_frame = n_snaps - 1
                else:
                    target_frame = min(
                        max(0, self.state_combo.currentIndex() - 1), n_snaps - 1
                    )
                self.particle_viewer.set_frame_index(target_frame)


class SequenceMagnetizationAnimationViewer(QWidget):
    """Play sparse post-run magnetization states on the phantom volume."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.time_s = np.zeros(0, dtype=np.float64)
        self.magnetization = None
        self.pool_magnetization = None
        self.phantom = None
        self._levels_cache = {}
        self._playback_anchor_wall = None
        self._playback_anchor_frame = 0.0

        layout = QVBoxLayout(self)
        description = QLabel(
            "Post-run playback of sparse magnetization states in object "
            "coordinates. Frames are stored at reduced precision and do not "
            "change the Bloch evolution."
        )
        description.setWordWrap(True)
        layout.addWidget(description)

        capture_row = QHBoxLayout()
        next_run_label = QLabel("Next run")
        next_run_font = next_run_label.font()
        next_run_font.setBold(True)
        next_run_label.setFont(next_run_font)
        capture_row.addWidget(next_run_label)
        self.capture_enabled = QCheckBox("Create post-run animation")
        self.capture_enabled.setChecked(False)
        self.capture_enabled.setToolTip(
            "Store sparse magnetization states for playback after the next "
            "simulation. Scientific result exports remain unchanged."
        )
        capture_row.addWidget(self.capture_enabled)
        capture_row.addWidget(QLabel("Time resolution"))
        self.time_resolution_ms = QDoubleSpinBox()
        self.time_resolution_ms.setDecimals(3)
        self.time_resolution_ms.setRange(0.001, 1_000_000.0)
        self.time_resolution_ms.setValue(1.0)
        self.time_resolution_ms.setSingleStep(0.01)
        self.time_resolution_ms.setSuffix(" ms")
        self.time_resolution_ms.setKeyboardTracking(False)
        self.time_resolution_ms.setToolTip(
            "Target time between stored animation frames. RF-free intervals "
            "are sampled at this spacing; points during RF pulses use the "
            "nearest existing integration boundary. Large objects are "
            "automatically limited to keep temporary memory bounded."
        )
        capture_row.addWidget(self.time_resolution_ms)
        capture_row.addWidget(QLabel("Storage"))
        self.storage_dtype_combo = QComboBox()
        self.storage_dtype_combo.addItems(["float32", "float16"])
        self.storage_dtype_combo.setToolTip(
            "Reduced precision used only for post-run animation frames."
        )
        capture_row.addWidget(self.storage_dtype_combo)
        capture_row.addStretch()
        layout.addLayout(capture_row)
        self.capture_enabled.toggled.connect(self.time_resolution_ms.setEnabled)
        self.capture_enabled.toggled.connect(self.storage_dtype_combo.setEnabled)

        map_row = QHBoxLayout()
        map_row.addWidget(QLabel("Map"))
        self.map_combo = QComboBox()
        self.map_combo.addItems(
            ["Mz", "|Mxy|", "Mx / real(Mxy)", "My / imag(Mxy)", "Mxy phase"]
        )
        self.map_combo.currentIndexChanged.connect(self._selection_changed)
        map_row.addWidget(self.map_combo)
        map_row.addWidget(QLabel("Pool"))
        self.pool_combo = QComboBox()
        self.pool_combo.addItem("Combined")
        self.pool_combo.currentIndexChanged.connect(self._selection_changed)
        map_row.addWidget(self.pool_combo)
        self.storage_info = QLabel("No animation data")
        self.storage_info.setWordWrap(True)
        map_row.addWidget(self.storage_info)
        map_row.addStretch()
        layout.addLayout(map_row)

        playback_row = QHBoxLayout()
        self.play_button = QPushButton("Play")
        self.play_button.setCheckable(True)
        self.play_button.toggled.connect(self._play_toggled)
        playback_row.addWidget(self.play_button)
        self.time_slider = QSlider(Qt.Horizontal)
        self.time_slider.setRange(0, 0)
        self.time_slider.valueChanged.connect(self._frame_changed)
        playback_row.addWidget(self.time_slider, 1)
        self.time_label = QLabel("0.000 ms")
        self.time_label.setMinimumWidth(120)
        playback_row.addWidget(self.time_label)
        playback_row.addWidget(QLabel("Speed"))
        self.speed_spin = QDoubleSpinBox()
        self.speed_spin.setRange(0.01, 30.0)
        self.speed_spin.setDecimals(2)
        self.speed_spin.setValue(1.0)
        self.speed_spin.setSuffix(" frames/s")
        self.speed_spin.valueChanged.connect(self._speed_changed)
        playback_row.addWidget(self.speed_spin)
        self.loop_checkbox = QCheckBox("Loop")
        self.loop_checkbox.setChecked(True)
        playback_row.addWidget(self.loop_checkbox)
        layout.addLayout(playback_row)

        self.volume = VolumeViewerWidget()
        layout.addWidget(self.volume)
        self.playback_timer = QTimer(self)
        self.playback_timer.setInterval(16)
        self.playback_timer.timeout.connect(self._advance_playback)
        self._set_controls_enabled(False)

    def clear(self, message="No animation data") -> None:
        self._stop_playback()
        self.time_s = np.zeros(0, dtype=np.float64)
        self.magnetization = None
        self.pool_magnetization = None
        self.phantom = None
        self._levels_cache.clear()
        self.time_slider.setRange(0, 0)
        self.time_label.setText("0.000 ms")
        self.storage_info.setText(str(message))
        self._set_controls_enabled(False)

    def set_animation(
        self,
        time_s,
        magnetization,
        *,
        phantom,
        pool_magnetization=None,
        pool_names=(),
        storage_dtype="float32",
        capture_note="",
    ) -> None:
        times = np.asarray(time_s, dtype=np.float64)
        states = np.asarray(magnetization)
        expected = (times.size,) + tuple(phantom.shape) + (3,)
        if times.ndim != 1 or times.size < 2 or states.shape != expected:
            raise ValueError(
                "animation magnetization must have shape "
                f"(time, *phantom.shape, 3); expected {expected}, got {states.shape}"
            )
        pools = None if pool_magnetization is None else np.asarray(pool_magnetization)
        if pools is not None:
            expected_pool = (
                (times.size, len(tuple(pool_names))) + tuple(phantom.shape) + (3,)
            )
            if pools.shape != expected_pool:
                raise ValueError(
                    f"animation pool magnetization must have shape {expected_pool}, "
                    f"got {pools.shape}"
                )
        self._stop_playback()
        self.time_s = times
        self.magnetization = states
        self.pool_magnetization = pools
        self.phantom = phantom
        self._levels_cache.clear()
        self.pool_combo.blockSignals(True)
        self.pool_combo.clear()
        self.pool_combo.addItem("Combined")
        for name in pool_names:
            self.pool_combo.addItem(str(name))
        self.pool_combo.setCurrentIndex(0)
        self.pool_combo.blockSignals(False)
        self.time_slider.blockSignals(True)
        self.time_slider.setRange(0, times.size - 1)
        self.time_slider.setValue(0)
        self.time_slider.blockSignals(False)
        mebibytes = (states.nbytes + (0 if pools is None else pools.nbytes)) / 1024**2
        storage_text = f"{times.size} frames · {storage_dtype} · {mebibytes:.1f} MiB"
        if capture_note:
            storage_text += f" · {capture_note}"
        self.storage_info.setText(storage_text)
        self._set_controls_enabled(True)
        self.pool_combo.setEnabled(pools is not None and len(tuple(pool_names)) > 0)
        data, unit, levels, color_map = self._display_data(0)
        self.volume.set_volume(
            data,
            mask=phantom.mask,
            fov_m=phantom.fov,
            name=self.map_combo.currentText(),
            unit=unit,
            levels=levels,
            color_map=color_map,
        )
        self._update_time_label(0)

    def _set_controls_enabled(self, enabled):
        for control in (
            self.map_combo,
            self.pool_combo,
            self.play_button,
            self.time_slider,
            self.speed_spin,
            self.loop_checkbox,
        ):
            control.setEnabled(bool(enabled))

    def _selected_states(self):
        pool_index = self.pool_combo.currentIndex() - 1
        if pool_index >= 0 and self.pool_magnetization is not None:
            return self.pool_magnetization[:, pool_index]
        return self.magnetization

    def _map_key(self):
        return self.pool_combo.currentIndex(), self.map_combo.currentIndex()

    def _display_levels(self, states):
        key = self._map_key()
        cached = self._levels_cache.get(key)
        if cached is not None:
            return cached
        component = self.map_combo.currentIndex()
        if component == 0:
            low = float(np.nanmin(states[..., 2]))
            high = float(np.nanmax(states[..., 2]))
        elif component in (2, 3):
            axis = 0 if component == 2 else 1
            limit = float(np.nanmax(np.abs(states[..., axis])))
            low, high = -limit, limit
        elif component == 1:
            high = 0.0
            for frame in states:
                high = max(
                    high,
                    float(np.nanmax(np.hypot(frame[..., 0], frame[..., 1]))),
                )
            low = 0.0
        else:
            low, high = -np.pi, np.pi
        if not np.isfinite(low) or not np.isfinite(high) or np.isclose(low, high):
            centre = 0.0 if not np.isfinite(low + high) else 0.5 * (low + high)
            delta = max(1e-6, abs(centre) * 1e-6)
            low, high = centre - delta, centre + delta
        levels = (low, high)
        self._levels_cache[key] = levels
        return levels

    def _phase_colormap(self):
        for name in ("CET-C7", "CET-C6", "hsv"):
            try:
                return pg.colormap.get(name)
            except Exception:
                continue
        return None

    def _display_data(self, frame_index):
        states = self._selected_states()
        frame = np.asarray(states[int(frame_index)], dtype=np.float32)
        mx, my, mz = (frame[..., axis] for axis in range(3))
        choice = self.map_combo.currentIndex()
        unit = ""
        try:
            color_map = pg.colormap.get("viridis")
        except Exception:
            color_map = None
        if choice == 0:
            data = mz
        elif choice == 1:
            data = np.hypot(mx, my)
        elif choice == 2:
            data = mx
        elif choice == 3:
            data = my
        else:
            magnitude = np.hypot(mx, my)
            threshold = max(float(np.nanmax(magnitude)) * 1e-6, 1e-12)
            data = np.where(magnitude > threshold, np.arctan2(my, mx), np.nan)
            unit = "rad"
            color_map = self._phase_colormap()
        return data, unit, self._display_levels(states), color_map

    def _selection_changed(self, *_):
        if self.magnetization is None:
            return
        self._show_frame(self.time_slider.value())

    def _frame_changed(self, frame_index):
        if self.magnetization is None:
            return
        self._show_frame(frame_index)

    def _show_frame(self, frame_index):
        frame_index = int(np.clip(frame_index, 0, self.time_s.size - 1))
        data, unit, levels, color_map = self._display_data(frame_index)
        self.volume.update_volume_data(
            data,
            name=self.map_combo.currentText(),
            unit=unit,
            levels=levels,
            color_map=color_map,
        )
        self._update_time_label(frame_index)

    def _update_time_label(self, frame_index):
        if self.time_s.size == 0:
            self.time_label.setText("0.000 ms")
            return
        frame_index = int(np.clip(frame_index, 0, self.time_s.size - 1))
        self.time_label.setText(
            f"{self.time_s[frame_index] * 1000.0:.3f} ms "
            f"({frame_index + 1}/{self.time_s.size})"
        )

    def _play_toggled(self, playing):
        if not playing or self.time_s.size < 2:
            self._stop_playback()
            return
        if self.time_slider.value() >= self.time_slider.maximum():
            self.time_slider.setValue(0)
        self.play_button.setText("Pause")
        self._playback_anchor_wall = time.monotonic()
        self._playback_anchor_frame = float(self.time_slider.value())
        self.playback_timer.start()

    def _speed_changed(self, *_):
        if self.playback_timer.isActive():
            self._playback_anchor_wall = time.monotonic()
            self._playback_anchor_frame = float(self.time_slider.value())

    def _advance_playback(self):
        if self._playback_anchor_wall is None or self.time_s.size < 2:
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

    def _stop_playback(self):
        self.playback_timer.stop()
        self._playback_anchor_wall = None
        previous = self.play_button.blockSignals(True)
        self.play_button.setChecked(False)
        self.play_button.setText("Play")
        self.play_button.blockSignals(previous)
