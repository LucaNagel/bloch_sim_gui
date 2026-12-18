"""Editor for the atlas-based mouse perfusion phantom."""

from __future__ import annotations

import html
from typing import Optional

import numpy as np
import pyqtgraph as pg
from PyQt5.QtCore import QEvent, QPoint, QRectF, Qt, QTimer, pyqtSignal
from PyQt5.QtGui import QCursor, QGuiApplication
from PyQt5.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialogButtonBox,
    QDoubleSpinBox,
    QFormLayout,
    QFrame,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPushButton,
    QScrollArea,
    QSlider,
    QSpinBox,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from ..mouse_dce import CONTRAST_AGENTS, TOFTS_TISSUE_NAMES
from ..mouse_phantom import (
    MOUSE_TISSUE_COLORS,
    MOUSE_TISSUE_LABELS,
    RENAL_PH_MODELS,
    TRANSVERSE_DECAY_MODES,
    URINARY_LUMEN_LABELS,
    MousePerfusionConfig,
    MousePerfusionPhantom,
    build_reference_mouse_anatomy,
    default_renal_excretion_s_inv,
    injection_compounds,
    uses_tissue_water,
)
from ..units import (
    NUCLEUS_GAMMA_HZ_PER_T,
    thermal_polarization,
    polarization_percent_to_relative,
    relative_polarization_to_percent,
)
from .default_settings import WorkspaceDefaults
from .fundamental_inputs import (
    B0_REASON,
    NUCLEUS_REASON,
    ConfirmedComboBox,
    ConfirmedDoubleSpinBox,
)
from .volume_viewer import PhantomInspectorWidget
from .widgets import ExplicitAcceptDialog, PolarizationPercentSpinBox
from .theme import set_tone

MOUSE_NUCLEI = {
    "C13": "13C (hyperpolarized injection)",
    "H1": "1H (tissue water, contrast-agent DCE)",
}
POOL_COLORS = (
    "#f4a261",
    "#2a9d8f",
    "#e76f51",
    "#8ecae6",
    "#e9c46a",
    "#d62828",
    "#b5838d",
    "#90be6d",
)


class ClickableImageItem(pg.ImageItem):
    """Image item that reports reliable item-local click coordinates."""

    clicked = pyqtSignal(float, float)

    def mouseClickEvent(self, event):
        if event.button() == Qt.LeftButton:
            position = event.pos()
            self.clicked.emit(float(position.x()), float(position.y()))
            event.accept()
            return
        super().mouseClickEvent(event)


class AnatomyHoverPopup(QFrame):
    """Floating tooltip with anatomy properties and a small time course."""

    def __init__(self, parent=None):
        super().__init__(parent, Qt.ToolTip | Qt.FramelessWindowHint)
        self.setAttribute(Qt.WA_ShowWithoutActivating)
        self.setFrameShape(QFrame.StyledPanel)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(8, 6, 8, 6)
        layout.setSpacing(4)
        self.label = QLabel()
        self.label.setTextFormat(Qt.RichText)
        layout.addWidget(self.label)
        self.plot = pg.PlotWidget()
        self.plot.setFixedSize(300, 140)
        self.plot.setMouseEnabled(False, False)
        self.plot.hideButtons()
        self.plot.setLabel("bottom", "Time", "s")
        self.plot.addLegend(offset=(-4, 4), labelTextSize="7pt")
        layout.addWidget(self.plot)

    def show_info(self, global_position, info):
        self.label.setText(info.get("text", ""))
        self.plot.clear()
        curves = info.get("curves") or ()
        self.plot.setVisible(bool(curves))
        for name, times, values, color in curves:
            self.plot.plot(times, values, pen=pg.mkPen(color, width=2), name=name)
        if curves:
            self.plot.setLabel("left", info.get("unit", ""))
            time_s = info.get("time_s")
            if time_s is not None:
                self.plot.addItem(
                    pg.InfiniteLine(
                        float(time_s), angle=90, movable=False, pen=pg.mkPen("w")
                    )
                )
        self.adjustSize()
        position = global_position + QPoint(18, 18)
        screen = QGuiApplication.screenAt(global_position)
        if screen is not None:
            bounds = screen.availableGeometry()
            if position.x() + self.width() > bounds.right():
                position.setX(global_position.x() - self.width() - 18)
            if position.y() + self.height() > bounds.bottom():
                position.setY(global_position.y() - self.height() - 18)
        self.move(position)
        self.show()
        self.raise_()


class MouseSlicePreviewWidget(QWidget):
    """Three scrollable orthogonal anatomy slices with a perfusion overlay.

    ``anatomy_slice_provider(orientation, position_m, fast)`` may return the
    displayed label slice at a physical slice position (high-resolution
    outlines); otherwise the label volume is sliced. ``hover_info_provider
    (label, voxel)`` may return ``{"text", "curves", "time_s", "unit"}`` for
    the hover pop-up.
    """

    voxel_clicked = pyqtSignal(tuple)

    _ANATOMY_COLORS = np.asarray(
        [(*color, 255) for color in MOUSE_TISSUE_COLORS], dtype=np.ubyte
    )
    # Normal axis of the axial, coronal and sagittal slices, and the volume
    # axes along their horizontal and vertical display axes.
    _NORMAL_AXES = (2, 1, 0)
    _DISPLAY_AXES = ((1, 0), (2, 0), (2, 1))
    _AXIS_NAMES = "xyz"

    def __init__(self, *, show_anatomy=True, parent=None):
        super().__init__(parent)
        self.show_anatomy = bool(show_anatomy)
        self.labels = np.zeros((1, 1, 1), dtype=np.uint8)
        self.perfusion = np.zeros((1, 1, 1), dtype=float)
        self.precomputed_anatomy_slices = None
        self.anatomy_slice_provider = None
        self.hover_info_provider = None
        self.selected_voxel = None
        self.fov_m = None
        self.display_extent_m = None
        self.display_center_m = None
        self.slice_indices = [0, 0, 0]
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        self.canvas = pg.GraphicsLayoutWidget()
        layout.addWidget(self.canvas, 1)
        self.items = []
        self.plots = []
        self.selection_items = []
        self.slice_lines = []
        titles = ("Axial", "Coronal", "Sagittal")
        for column, title in enumerate(titles):
            plot = self.canvas.addPlot(row=0, col=column, title=title)
            plot.setAspectLocked(True)
            plot.hideAxis("left")
            plot.hideAxis("bottom")
            anatomy_item = ClickableImageItem()
            anatomy_item.setLookupTable(self._ANATOMY_COLORS)
            perfusion_item = pg.ImageItem()
            overlay_lut = pg.colormap.get("plasma").getLookupTable(0.0, 1.0, 256)
            overlay_lut = np.asarray(overlay_lut, dtype=np.ubyte)
            alpha = np.concatenate(
                (
                    np.zeros(1, dtype=np.ubyte),
                    np.linspace(70, 235, overlay_lut.shape[0] - 1, dtype=np.ubyte),
                )
            )
            if overlay_lut.shape[1] == 3:
                overlay_lut = np.column_stack((overlay_lut, alpha))
            else:
                overlay_lut[:, 3] = alpha
            perfusion_item.setLookupTable(overlay_lut)
            plot.addItem(anatomy_item)
            plot.addItem(perfusion_item)
            selection_item = pg.ScatterPlotItem(
                size=12,
                pen=pg.mkPen("#ffffff", width=2),
                brush=pg.mkBrush(0, 0, 0, 0),
                symbol="o",
            )
            selection_item.setZValue(30)
            plot.addItem(selection_item)
            # Dashed lines mark where the other two slices cut this one.
            lines = {}
            for other in range(3):
                normal = self._NORMAL_AXES[other]
                if normal not in self._DISPLAY_AXES[column]:
                    continue
                angle = 90 if normal == self._DISPLAY_AXES[column][0] else 0
                line = pg.InfiniteLine(
                    angle=angle,
                    movable=False,
                    pen=pg.mkPen(255, 255, 255, 110, width=1, style=Qt.DashLine),
                )
                line.setZValue(15)
                plot.addItem(line)
                lines[other] = line
            self.slice_lines.append(lines)
            self.plots.append(plot)
            self.items.append((anatomy_item, perfusion_item))
            self.selection_items.append(selection_item)
            anatomy_item.clicked.connect(
                lambda image_x, image_y, orientation=column: self._image_clicked(
                    orientation, image_x, image_y
                )
            )
        self.fov_items = []
        for plot in self.plots:
            item = pg.PlotCurveItem(pen=pg.mkPen("#f7f7f7", width=2))
            item.setZValue(20)
            plot.addItem(item)
            self.fov_items.append(item)

        slider_row = QHBoxLayout()
        slider_row.setContentsMargins(4, 0, 4, 0)
        self.slice_sliders = []
        self.slice_labels = []
        for column, title in enumerate(titles):
            label = QLabel()
            label.setMinimumWidth(118)
            slider = QSlider(Qt.Horizontal)
            slider.setToolTip(f"Scroll through the {title.lower()} slices")
            slider.valueChanged.connect(
                lambda value, orientation=column: self._slice_slider_changed(
                    orientation, value
                )
            )
            slider_row.addWidget(label)
            slider_row.addWidget(slider, 1)
            self.slice_sliders.append(slider)
            self.slice_labels.append(label)
        layout.addLayout(slider_row)
        self._slice_refine_timer = QTimer(self)
        self._slice_refine_timer.setSingleShot(True)
        self._slice_refine_timer.setInterval(250)
        self._slice_refine_timer.timeout.connect(self._refine_slices)
        self._unrefined_slices = set()

        self.hover_popup = AnatomyHoverPopup(self)
        self.hover_popup.hide()
        self._hover_timer = QTimer(self)
        self._hover_timer.setSingleShot(True)
        self._hover_timer.setInterval(120)
        self._hover_timer.timeout.connect(self._show_hover)
        self._pending_hover = None
        self._shown_hover = None
        self.canvas.scene().sigMouseMoved.connect(self._mouse_moved)
        self.canvas.viewport().installEventFilter(self)
        self._update_slice_ranges(reset=True)

    def _slices(self, volume):
        """Return the current axial, coronal and sagittal slices of a volume."""

        result = []
        for orientation, normal in enumerate(self._NORMAL_AXES):
            index = self.slice_indices[orientation]
            if 0 <= index < volume.shape[normal]:
                plane = np.take(volume, index, axis=normal)
            else:
                shape = [n for axis, n in enumerate(volume.shape) if axis != normal]
                plane = np.zeros(shape, dtype=volume.dtype)
            result.append(np.asarray(plane).T)
        return tuple(result)

    def _anatomy_slices(self):
        if self.precomputed_anatomy_slices is None:
            return self._slices(self.labels)
        return self.precomputed_anatomy_slices

    def _voxel_size(self, axis):
        if self.fov_m is None:
            return 1.0
        return float(self.fov_m[axis]) / self.labels.shape[axis]

    def slice_position_m(self, orientation):
        """Return the physical position of one slice (voxel units without FOV)."""

        normal = self._NORMAL_AXES[orientation]
        index = self.slice_indices[orientation]
        if self.fov_m is None:
            return index + 0.5
        return (index + 0.5) * self._voxel_size(normal) - 0.5 * self.fov_m[normal]

    def _slice_index_range(self, orientation):
        normal = self._NORMAL_AXES[orientation]
        count = self.labels.shape[normal]
        if self.fov_m is None or self.display_extent_m is None:
            return 0, count - 1
        step = self._voxel_size(normal)
        center = 0.0 if self.display_center_m is None else self.display_center_m[normal]
        half = 0.5 * self.display_extent_m[normal]
        offset = 0.5 * self.fov_m[normal]
        lower = int(np.ceil((center - half + offset) / step - 0.5 - 1e-9))
        upper = int(np.floor((center + half + offset) / step - 0.5 + 1e-9))
        return min(lower, 0), max(upper, count - 1)

    def _update_slice_ranges(self, reset=False):
        for orientation, slider in enumerate(self.slice_sliders):
            lower, upper = self._slice_index_range(orientation)
            if reset:
                index = self.labels.shape[self._NORMAL_AXES[orientation]] // 2
            else:
                index = self.slice_indices[orientation]
            self.slice_indices[orientation] = int(np.clip(index, lower, upper))
            slider.blockSignals(True)
            slider.setRange(lower, upper)
            slider.setValue(self.slice_indices[orientation])
            slider.blockSignals(False)
            self._update_slice_label(orientation)

    def _update_slice_label(self, orientation):
        normal = self._NORMAL_AXES[orientation]
        position = self.slice_position_m(orientation)
        text = f"{self._AXIS_NAMES[normal]} = "
        if self.fov_m is None:
            text += f"{self.slice_indices[orientation]}"
        else:
            text += f"{1e3 * position:+.1f} mm"
        if not 0 <= self.slice_indices[orientation] < self.labels.shape[normal]:
            text += " (outside FOV)"
        self.slice_labels[orientation].setText(text)

    def set_slice_index(self, orientation, index):
        """Move one slice to a voxel index along its normal axis."""

        self.slice_sliders[orientation].setValue(int(index))

    def _slice_slider_changed(self, orientation, value):
        if value == self.slice_indices[orientation]:
            return
        self.slice_indices[orientation] = int(value)
        self._update_slice_label(orientation)
        if (
            self.anatomy_slice_provider is not None
            and self.precomputed_anatomy_slices is not None
        ):
            # A coarse slice follows the slider at once; the high-resolution
            # outline replaces it once scrolling pauses.
            self._replace_anatomy_slice(orientation, fast=True)
            self._unrefined_slices.add(orientation)
            self._slice_refine_timer.start()
        self._render()

    def _replace_anatomy_slice(self, orientation, fast):
        values = self.anatomy_slice_provider(
            orientation, self.slice_position_m(orientation), fast
        )
        slices = list(self.precomputed_anatomy_slices)
        slices[orientation] = np.asarray(values, dtype=np.uint8)
        self.precomputed_anatomy_slices = tuple(slices)

    def _refine_slices(self):
        if (
            self.anatomy_slice_provider is None
            or self.precomputed_anatomy_slices is None
        ):
            self._unrefined_slices.clear()
            return
        for orientation in sorted(self._unrefined_slices):
            self._replace_anatomy_slice(orientation, fast=False)
        self._unrefined_slices.clear()
        self._render()

    def refresh_anatomy_slices(self):
        """Fetch all three displayed slices from ``anatomy_slice_provider``."""

        if self.anatomy_slice_provider is None:
            return
        self._slice_refine_timer.stop()
        self._unrefined_slices.clear()
        self.set_anatomy_slices(
            *(
                self.anatomy_slice_provider(
                    orientation, self.slice_position_m(orientation), False
                )
                for orientation in range(3)
            )
        )

    def set_anatomy(self, labels):
        values = np.asarray(labels, dtype=np.uint8)
        if values.ndim != 3:
            raise ValueError("mouse anatomy preview requires a 3D label volume")
        reset = values.shape != self.labels.shape
        self.labels = values
        self.precomputed_anatomy_slices = None
        if self.perfusion.shape != values.shape:
            self.perfusion = np.zeros(values.shape, dtype=float)
        self._update_slice_ranges(reset=reset)
        self._render()

    def set_anatomy_slices(self, axial, coronal, sagittal):
        """Display already-rendered high-resolution orthogonal label slices."""

        slices = tuple(
            np.asarray(value, dtype=np.uint8)
            for value in (
                axial,
                coronal,
                sagittal,
            )
        )
        if any(value.ndim != 2 for value in slices):
            raise ValueError("anatomy preview slices must be two-dimensional")
        self.precomputed_anatomy_slices = slices
        self._render()

    def set_perfusion(self, values):
        data = np.asarray(values, dtype=float)
        if data.shape != self.labels.shape:
            raise ValueError("perfusion preview must match anatomy shape")
        self.perfusion = data
        self._render()

    def set_display_geometry(self, fov_m, display_extent_m, display_center_m=None):
        """Set physical FOV and full-mouse preview extents."""

        self.fov_m = np.asarray(fov_m, dtype=float)
        self.display_extent_m = np.asarray(display_extent_m, dtype=float)
        self.display_center_m = np.asarray(
            (0.0, 0.0, 0.0) if display_center_m is None else display_center_m,
            dtype=float,
        )
        self._update_slice_ranges()
        self._render()

    @staticmethod
    def _resize_nearest(values, target_shape):
        """Resize a 2D preview with nearest-neighbour sampling."""

        values = np.asarray(values)
        if values.shape == tuple(target_shape):
            return values
        indices = tuple(
            np.minimum(
                (np.arange(target, dtype=float) * source / target).astype(int),
                source - 1,
            )
            for source, target in zip(values.shape, target_shape)
        )
        return values[np.ix_(*indices)]

    def _image_clicked(self, orientation, image_x, image_y):
        voxel = self._voxel_for_image_position(orientation, image_x, image_y)
        if voxel is not None:
            # Like an orthogonal viewer, the other two slices follow the
            # clicked voxel.
            for other, normal in enumerate(self._NORMAL_AXES):
                if other != orientation:
                    self.set_slice_index(other, voxel[normal])
            self.set_selected_voxel(voxel)
            self.voxel_clicked.emit(voxel)

    @staticmethod
    def _oriented_extents(extents):
        x, y, z = np.asarray(extents, dtype=float)
        return ((y, x), (z, x), (z, y))

    @staticmethod
    def _oriented_centers(centers):
        x, y, z = np.asarray(centers, dtype=float)
        return ((y, x), (z, x), (z, y))

    def _perfusion_on_display_grid(self, values, orientation, target_shape):
        """Place a simulated-FOV slice into the full-mouse preview grid."""

        if (
            self.fov_m is None
            or self.display_extent_m is None
            or self.display_center_m is None
        ):
            return self._resize_nearest(values, target_shape)
        source_extents = self._oriented_extents(self.fov_m)[orientation]
        target_extents = self._oriented_extents(self.display_extent_m)[orientation]
        target_centers = self._oriented_centers(self.display_center_m)[orientation]
        source = np.asarray(values)
        result = np.zeros(target_shape, dtype=source.dtype)
        target_axes = tuple(
            center
            + (np.arange(count, dtype=float) + 0.5) / count * extent
            - 0.5 * extent
            for count, extent, center in zip(
                target_shape, target_extents, target_centers
            )
        )
        source_indices = []
        valid_axes = []
        for coordinates, source_count, source_extent in zip(
            target_axes, source.shape, source_extents
        ):
            valid = np.abs(coordinates) <= 0.5 * source_extent
            index = np.floor((coordinates / source_extent + 0.5) * source_count).astype(
                int
            )
            source_indices.append(np.clip(index, 0, source_count - 1))
            valid_axes.append(valid)
        sampled = source[np.ix_(*source_indices)]
        valid = np.logical_and.outer(*valid_axes)
        result[valid] = sampled[valid]
        return result

    def _update_fov_boxes(self, anatomy_slices):
        if self.fov_m is None or self.display_extent_m is None:
            for item in self.fov_items:
                item.setData([], [])
            return
        for item, fov_extent in zip(
            self.fov_items,
            self._oriented_extents(self.fov_m),
        ):
            left, right = -0.5 * fov_extent[0], 0.5 * fov_extent[0]
            bottom, top = -0.5 * fov_extent[1], 0.5 * fov_extent[1]
            item.setData(
                [left, right, right, left, left],
                [bottom, bottom, top, top, bottom],
            )

    def _update_slice_lines(self, anatomy_slices):
        for orientation, lines in enumerate(self.slice_lines):
            displayed = anatomy_slices[orientation].shape
            for other, line in lines.items():
                normal = self._NORMAL_AXES[other]
                if self.fov_m is not None:
                    line.setValue(self.slice_position_m(other))
                    continue
                display_axis = self._DISPLAY_AXES[orientation].index(normal)
                scale = displayed[display_axis] / self.labels.shape[normal]
                line.setValue((self.slice_indices[other] + 0.5) * scale)

    def _voxel_for_image_position(self, orientation, image_x, image_y):
        """Map an orthogonal preview position to a simulation voxel."""

        normal = self._NORMAL_AXES[orientation]
        index = self.slice_indices[orientation]
        if not 0 <= index < self.labels.shape[normal]:
            return None
        anatomy_slices = self._anatomy_slices()
        height, width = anatomy_slices[orientation].shape
        first = int(np.floor(image_x * height / max(height, 1)))
        second = int(np.floor(image_y * width / max(width, 1)))
        if not (0 <= first < height and 0 <= second < width):
            return None
        horizontal_axis, vertical_axis = self._DISPLAY_AXES[orientation]
        source_height = self.labels.shape[horizontal_axis]
        source_width = self.labels.shape[vertical_axis]
        if (
            self.fov_m is not None
            and self.display_extent_m is not None
            and self.display_center_m is not None
        ):
            fov_extent = self._oriented_extents(self.fov_m)[orientation]
            display_extent = self._oriented_extents(self.display_extent_m)[orientation]
            display_center = self._oriented_centers(self.display_center_m)[orientation]
            physical_first = (
                display_center[0]
                + (first + 0.5) / height * display_extent[0]
                - 0.5 * display_extent[0]
            )
            physical_second = (
                display_center[1]
                + (second + 0.5) / width * display_extent[1]
                - 0.5 * display_extent[1]
            )
            if (
                abs(physical_first) > 0.5 * fov_extent[0]
                or abs(physical_second) > 0.5 * fov_extent[1]
            ):
                return None
            first = min(
                int((physical_first / fov_extent[0] + 0.5) * source_height),
                source_height - 1,
            )
            second = min(
                int((physical_second / fov_extent[1] + 0.5) * source_width),
                source_width - 1,
            )
        elif self.precomputed_anatomy_slices is not None:
            first = min(int(first * source_height / height), source_height - 1)
            second = min(int(second * source_width / width), source_width - 1)
        voxel = [0, 0, 0]
        voxel[normal] = index
        voxel[horizontal_axis] = first
        voxel[vertical_axis] = second
        return tuple(voxel)

    def set_selected_voxel(self, voxel):
        self.selected_voxel = None if voxel is None else tuple(int(v) for v in voxel)
        if self.selected_voxel is None:
            for marker in self.selection_items:
                marker.setData([], [])
            return
        x, y, z = self.selected_voxel
        points = ((y, x), (z, x), (z, y))
        source_shapes = [
            tuple(self.labels.shape[axis] for axis in axes)
            for axes in self._DISPLAY_AXES
        ]
        anatomy_slices = self._anatomy_slices()
        for orientation, (marker, point, source, displayed) in enumerate(
            zip(self.selection_items, points, source_shapes, anatomy_slices)
        ):
            if self.fov_m is not None:
                fov_extent = self._oriented_extents(self.fov_m)[orientation]
                display_first = ((point[0] + 0.5) / source[0] - 0.5) * fov_extent[0]
                display_second = ((point[1] + 0.5) / source[1] - 0.5) * fov_extent[1]
            else:
                display_first = (point[0] + 0.5) * (displayed.shape[0] / source[0])
                display_second = (point[1] + 0.5) * (displayed.shape[1] / source[1])
            marker.setData(
                pos=np.asarray(
                    [[float(display_first), float(display_second)]], dtype=float
                )
            )

    def _render(self):
        anatomy_slices = self._anatomy_slices()
        perfusion_slices = self._slices(self.perfusion)
        high = float(np.nanmax(self.perfusion)) if self.perfusion.size else 0.0
        high = max(high, np.finfo(float).eps)
        for orientation, (
            (anatomy_item, perfusion_item),
            anatomy,
            perfusion,
        ) in enumerate(zip(self.items, anatomy_slices, perfusion_slices)):
            perfusion = self._perfusion_on_display_grid(
                perfusion, orientation, anatomy.shape
            )
            base = anatomy if self.show_anatomy else np.zeros_like(anatomy)
            anatomy_item.setImage(
                base, autoLevels=False, levels=(0, len(MOUSE_TISSUE_COLORS) - 1)
            )
            perfusion_item.setImage(
                np.nan_to_num(perfusion), autoLevels=False, levels=(0.0, high)
            )
            if self.display_extent_m is not None and self.display_center_m is not None:
                extent = self._oriented_extents(self.display_extent_m)[orientation]
                center = self._oriented_centers(self.display_center_m)[orientation]
                rect = QRectF(
                    center[0] - 0.5 * extent[0],
                    center[1] - 0.5 * extent[1],
                    extent[0],
                    extent[1],
                )
                anatomy_item.setRect(rect)
                perfusion_item.setRect(rect)
        self._update_fov_boxes(anatomy_slices)
        self._update_slice_lines(anatomy_slices)
        if self.selected_voxel is not None:
            self.set_selected_voxel(self.selected_voxel)

    def hover_target(self, scene_position):
        """Return ``(label, voxel)`` under a scene position, or ``None``."""

        anatomy_slices = self._anatomy_slices()
        for orientation, (plot, (anatomy_item, _)) in enumerate(
            zip(self.plots, self.items)
        ):
            if not plot.vb.sceneBoundingRect().contains(scene_position):
                continue
            local = anatomy_item.mapFromScene(scene_position)
            displayed = anatomy_slices[orientation]
            first, second = int(np.floor(local.x())), int(np.floor(local.y()))
            if not (
                0 <= first < displayed.shape[0] and 0 <= second < displayed.shape[1]
            ):
                return None
            voxel = self._voxel_for_image_position(orientation, local.x(), local.y())
            return int(displayed[first, second]), voxel
        return None

    def _mouse_moved(self, scene_position):
        target = self.hover_target(scene_position)
        if target is None or (target[0] == 0 and target[1] is None):
            self.hide_hover()
            return
        if target == self._shown_hover and self.hover_popup.isVisible():
            return
        self._pending_hover = target
        self._hover_timer.start()

    def _show_hover(self):
        if self._pending_hover is None:
            return
        label, voxel = self._pending_hover
        info = None
        if self.hover_info_provider is not None:
            info = self.hover_info_provider(label, voxel)
        if info is None:
            info = {"text": f"<b>{MOUSE_TISSUE_LABELS.get(label, label)}</b>"}
        self._shown_hover = self._pending_hover
        self.hover_popup.show_info(QCursor.pos(), info)

    def hide_hover(self):
        self._hover_timer.stop()
        self._pending_hover = None
        self._shown_hover = None
        self.hover_popup.hide()

    def eventFilter(self, watched, event):
        if event.type() == QEvent.Leave:
            self.hide_hover()
        return super().eventFilter(watched, event)

    def hideEvent(self, event):
        self.hide_hover()
        super().hideEvent(event)


class MousePhantomDesignerDialog(ExplicitAcceptDialog):
    """Configure anatomy, injection, renal kinetics, pH, and breathing."""

    def __init__(
        self,
        parent=None,
        config: Optional[MousePerfusionConfig] = None,
        settings=None,
    ):
        super().__init__(parent)
        self.setWindowTitle(
            "Edit Mouse Perfusion Phantom"
            if config is not None
            else "New Mouse Perfusion Phantom"
        )
        self.resize(1250, 850)
        if config is None:
            defaults = WorkspaceDefaults.from_settings(settings)
            config = MousePerfusionConfig(field_strength_t=defaults.field_strength_t)
            config.injection_polarization = polarization_percent_to_relative(
                20.0, config.nucleus, config.field_strength_t, config.temperature_k
            )
        self.config = MousePerfusionConfig.from_dict(config.to_dict())
        self.phantom = None
        self._selected_voxel = None
        self._anatomy_slice_cache = {}
        self._hover_curve_cache = {}
        self._display_extent_m = None
        self._display_center_m = None
        self._animation_bounds_s = (0.0, 1.0)
        self._animation_timer = QTimer(self)
        self._animation_timer.setInterval(50)
        self._animation_timer.timeout.connect(self._advance_animation)
        self._live_preview_timer = QTimer(self)
        self._live_preview_timer.setSingleShot(True)
        self._live_preview_timer.setInterval(150)
        self._live_preview_timer.timeout.connect(self._preview)
        self._build_ui()
        self._load_config()
        self._connect_live_preview_controls()
        self._preview()

    @staticmethod
    def _float_spin(
        minimum,
        maximum,
        *,
        decimals=4,
        suffix="",
        step=None,
        confirm=None,
    ):
        spin = QDoubleSpinBox() if confirm is None else ConfirmedDoubleSpinBox(*confirm)
        spin.setRange(float(minimum), float(maximum))
        spin.setDecimals(int(decimals))
        spin.setSuffix(suffix)
        if step is not None:
            spin.setSingleStep(float(step))
        return spin

    @staticmethod
    def _group_form(group: QGroupBox) -> QFormLayout:
        form = QFormLayout(group)
        form.setFieldGrowthPolicy(QFormLayout.AllNonFixedFieldsGrow)
        form.setLabelAlignment(Qt.AlignLeft | Qt.AlignVCenter)
        return form

    @staticmethod
    def _scrollable_form(widget: QWidget) -> QScrollArea:
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QScrollArea.NoFrame)
        scroll.setWidget(widget)
        return scroll

    @staticmethod
    def _anatomy_resolution_combo() -> QComboBox:
        combo = QComboBox()
        combo.addItem("HD anatomy preview (8× slices)", "hd")
        combo.addItem("Simulated resolution", "simulated")
        return combo

    @classmethod
    def _animation_speed_spin(cls) -> QDoubleSpinBox:
        spin = cls._float_spin(0.01, 20.0, decimals=2, suffix=" s/s", step=0.1)
        spin.setValue(0.5)
        spin.setToolTip("Simulated seconds advanced per real second")
        return spin

    def _build_ui(self):
        root = QVBoxLayout(self)
        intro = QLabel(
            "Atlas-based 3D mouse with brain, liver, bilateral renal cortex/"
            "medulla, a directed major-vessel scaffold and dose-normalized "
            "voxelwise bolus arrival. The animation shows the selected compound "
            "accumulating and clearing inside the anatomy."
        )
        intro.setWordWrap(True)
        root.addWidget(intro)
        self.tabs = QTabWidget()
        root.addWidget(self.tabs, 1)

        anatomy_page = QWidget()
        anatomy_layout = QVBoxLayout(anatomy_page)
        anatomy_form = QFormLayout()
        self.name_edit = QLineEdit()
        anatomy_form.addRow("Name", self.name_edit)
        matrix_widget = QWidget()
        matrix_layout = QGridLayout(matrix_widget)
        matrix_layout.setContentsMargins(0, 0, 0, 0)
        self.matrix_spins = []
        for axis, label in enumerate("XYZ"):
            matrix_layout.addWidget(QLabel(label), 0, 2 * axis)
            spin = QSpinBox()
            spin.setRange(8, 256)
            spin.setSingleStep(4)
            self.matrix_spins.append(spin)
            matrix_layout.addWidget(spin, 0, 2 * axis + 1)
            matrix_layout.setColumnStretch(2 * axis + 1, 1)
        anatomy_form.addRow("Matrix", matrix_widget)
        fov_widget = QWidget()
        fov_layout = QGridLayout(fov_widget)
        fov_layout.setContentsMargins(0, 0, 0, 0)
        self.fov_spins = []
        for axis, label in enumerate("XYZ"):
            fov_layout.addWidget(QLabel(label), 0, 2 * axis)
            spin = self._float_spin(5.0, 500.0, decimals=2, suffix=" mm", step=1.0)
            self.fov_spins.append(spin)
            fov_layout.addWidget(spin, 0, 2 * axis + 1)
            fov_layout.setColumnStretch(2 * axis + 1, 1)
        anatomy_form.addRow("FOV", fov_widget)
        mouse_size_widget = QWidget()
        mouse_size_layout = QGridLayout(mouse_size_widget)
        mouse_size_layout.setContentsMargins(0, 0, 0, 0)
        self.mouse_size_spins = []
        for axis, label in enumerate("XYZ"):
            mouse_size_layout.addWidget(QLabel(label), 0, 2 * axis)
            spin = self._float_spin(5.0, 500.0, decimals=2, suffix=" mm", step=1.0)
            self.mouse_size_spins.append(spin)
            mouse_size_layout.addWidget(spin, 0, 2 * axis + 1)
            mouse_size_layout.setColumnStretch(2 * axis + 1, 1)
        anatomy_form.addRow("Mouse size", mouse_size_widget)
        mouse_position_widget = QWidget()
        mouse_position_layout = QGridLayout(mouse_position_widget)
        mouse_position_layout.setContentsMargins(0, 0, 0, 0)
        self.mouse_offset_spins = []
        for axis, label in enumerate("XYZ"):
            mouse_position_layout.addWidget(QLabel(label), 0, 2 * axis)
            spin = self._float_spin(-500.0, 500.0, decimals=2, suffix=" mm", step=0.5)
            spin.setToolTip(f"Move the mouse along {label} relative to the FOV center.")
            self.mouse_offset_spins.append(spin)
            mouse_position_layout.addWidget(spin, 0, 2 * axis + 1)
            mouse_position_layout.setColumnStretch(2 * axis + 1, 1)
        anatomy_form.addRow("Mouse position", mouse_position_widget)
        self.field_strength = self._float_spin(
            0.001,
            1000.0,
            decimals=3,
            suffix=" T",
            step=0.1,
            confirm=("B0", B0_REASON),
        )
        anatomy_form.addRow("B0", self.field_strength)
        self.temperature_c = self._float_spin(
            -273.0, 1000.0, decimals=2, suffix=" °C", step=1.0
        )
        self.temperature_c.setObjectName("mouse_temperature_c")
        anatomy_form.addRow("Temperature", self.temperature_c)
        self.anatomy_resolution = self._anatomy_resolution_combo()
        self.anatomy_resolution.currentIndexChanged.connect(
            self._anatomy_resolution_changed
        )
        anatomy_form.addRow("Anatomy view", self.anatomy_resolution)
        anatomy_layout.addLayout(anatomy_form)
        anatomy_help = QLabel(
            "The current built-in atlas is procedural and deterministic. It "
            "contains soft tissue, brain, liver, lungs, heart, bilateral renal "
            "cortex/medulla and explicitly voxelized arterial/venous paths. HD "
            "changes only this view; simulation uses the matrix above. The complete "
            "mouse remains visible, while the white outline marks the simulated "
            "FOV. Mouse size and position are physical millimeter values and do "
            "not depend on the simulation matrix."
        )
        anatomy_help.setWordWrap(True)
        anatomy_layout.addWidget(anatomy_help)
        self.anatomy_preview = MouseSlicePreviewWidget(show_anatomy=True)
        anatomy_layout.addWidget(self.anatomy_preview, 1)
        self.tabs.addTab(anatomy_page, "Anatomy")

        injection_page = QWidget()
        injection_layout = QHBoxLayout(injection_page)
        injection_controls = QWidget()
        injection_controls_layout = QVBoxLayout(injection_controls)
        injection_controls_layout.setContentsMargins(0, 0, 6, 0)
        injection_figures = QWidget()
        injection_figures_layout = QVBoxLayout(injection_figures)
        injection_figures_layout.setContentsMargins(0, 0, 0, 0)
        injection_scroll = self._scrollable_form(injection_controls)
        injection_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        injection_scroll.setMinimumWidth(440)
        injection_scroll.setMaximumWidth(560)
        injection_layout.addWidget(injection_scroll, 0)
        injection_layout.addWidget(injection_figures, 1)

        compound_group = QGroupBox("Injected compound")
        compound_form = self._group_form(compound_group)
        self.compound_form = compound_form
        self.nucleus = ConfirmedComboBox("the nucleus", NUCLEUS_REASON)
        self.nucleus.setObjectName("mouse_nucleus")
        for key, label in MOUSE_NUCLEI.items():
            self.nucleus.addItem(label, key)
        self.nucleus.setToolTip(
            "13C images the hyperpolarized injection and its metabolites. 1H "
            "images thermal tissue water; with the contrast agent this is a "
            "gadolinium DCE experiment."
        )
        self.nucleus.currentIndexChanged.connect(self._nucleus_changed)
        self.injection_compound = QComboBox()
        self._populate_compounds(self._selected_nucleus(), None)
        self.injection_compound.currentIndexChanged.connect(
            self._compound_selection_changed
        )
        self.injection_concentration = self._float_spin(
            0.0, 10000.0, decimals=2, suffix=" mM", step=5.0
        )
        self.injection_volume = self._float_spin(
            0.0, 100000.0, decimals=1, suffix=" µl", step=10.0
        )
        self.injection_volume.setToolTip(
            "Injected volume. Mice typically receive about 10 µl per gram of "
            "body weight."
        )
        self.injection_dose_label = QLabel()
        set_tone(self.injection_dose_label, "muted")
        self.injection_polarization = PolarizationPercentSpinBox()
        self.injection_polarization.setObjectName("injection_polarization_percent")
        self.injection_polarization.setToolTip(
            "Absolute polarization at injection, independent of concentration."
        )
        self.injection_polarization_thermal = QLabel()
        self.injection_polarization_thermal.setWordWrap(True)
        set_tone(self.injection_polarization_thermal, "muted")
        compound_form.addRow("Nucleus", self.nucleus)
        compound_form.addRow("Compound", self.injection_compound)
        compound_form.addRow("Concentration", self.injection_concentration)
        compound_form.addRow("Volume", self.injection_volume)
        compound_form.addRow("Dose", self.injection_dose_label)
        compound_form.addRow("Polarization", self.injection_polarization)
        compound_form.addRow("", self.injection_polarization_thermal)
        injection_controls_layout.addWidget(compound_group)
        self._build_contrast_group(injection_controls_layout)

        relaxation_group = QGroupBox("Hyperpolarized relaxation")
        self.relaxation_group = relaxation_group
        relaxation_grid = QGridLayout(relaxation_group)
        self.relaxation_headers = []
        for column, header in enumerate(("T1", "T2", "T2*"), start=1):
            label = QLabel(header)
            self.relaxation_headers.append(label)
            label.setAlignment(Qt.AlignCenter)
            relaxation_grid.addWidget(label, 0, column)
            relaxation_grid.setColumnStretch(column, 1)
        self.relaxation_spins = {}
        self.relaxation_row_labels = {}
        for row, (key, label) in enumerate(
            (("injected", "Injected"), ("metabolite", "Metabolites")), start=1
        ):
            row_label = QLabel(label)
            self.relaxation_row_labels[key] = row_label
            relaxation_grid.addWidget(row_label, row, 0)
            spins = (
                self._float_spin(0.1, 1000.0, decimals=1, suffix=" s", step=1.0),
                self._float_spin(0.1, 100000.0, decimals=1, suffix=" ms", step=10.0),
                self._float_spin(0.1, 100000.0, decimals=1, suffix=" ms", step=1.0),
            )
            for column, spin in enumerate(spins, start=1):
                relaxation_grid.addWidget(spin, row, column)
            self.relaxation_spins[key] = spins
        self.relaxation_row_labels["metabolite"].setToolTip(
            "Lactate and alanine produced from injected pyruvate."
        )
        self.transverse_decay = QComboBox()
        for key, label in TRANSVERSE_DECAY_MODES.items():
            self.transverse_decay.addItem(label, key)
        self.transverse_decay.setToolTip(
            "The Bloch solver has no intravoxel frequency spread, so one "
            "constant sets the transverse decay. Use T2* for FID, CSI and EPSI "
            "readouts; use T2 for refocused sequences such as bSSFP. T2* always "
            "sets the preview linewidth."
        )
        relaxation_grid.addWidget(QLabel("Solver decay"), 3, 0)
        relaxation_grid.addWidget(self.transverse_decay, 3, 1, 1, 3)
        injection_controls_layout.addWidget(relaxation_group)

        bolus_group = QGroupBox("Bolus timing and shape")
        self.bolus_group = bolus_group
        bolus_form = self._group_form(bolus_group)
        self.bolus_form = bolus_form
        self.injection_start = self._float_spin(
            -10000.0, 10000.0, decimals=4, suffix=" s", step=0.1
        )
        self.injection_duration = self._float_spin(
            0.001, 10000.0, decimals=4, suffix=" s", step=0.1
        )
        self.circulation_delay = self._float_spin(
            0.0, 10000.0, decimals=4, suffix=" s", step=0.05
        )
        self.circulation_delay.setToolTip(
            "Representative delay from the injection site to the organs."
        )
        self.bolus_alpha = self._float_spin(0.05, 100.0, decimals=3, step=0.1)
        self.bolus_beta = self._float_spin(0.05, 100.0, decimals=3, step=0.1)
        self.bolus_alpha.setToolTip(
            "Controls the rising side of the normalized bolus profile "
            "u^alpha (1-u)^beta. Larger alpha shifts the peak later."
        )
        self.bolus_beta.setToolTip(
            "Controls the falling side of the normalized bolus profile "
            "u^alpha (1-u)^beta. Larger beta shifts the peak earlier and "
            "shortens the tail."
        )
        self.perfusion_timestep = self._float_spin(
            0.0001, 100.0, decimals=4, suffix=" s", step=0.005
        )
        self.perfusion_timestep.setToolTip(
            "Maximum step used by the sequence solver to integrate the inflow."
        )
        bolus_shape = QWidget()
        bolus_shape_layout = QHBoxLayout(bolus_shape)
        bolus_shape_layout.setContentsMargins(0, 0, 0, 0)
        bolus_shape_layout.addWidget(QLabel("α"))
        bolus_shape_layout.addWidget(self.bolus_alpha, 1)
        bolus_shape_layout.addWidget(QLabel("β"))
        bolus_shape_layout.addWidget(self.bolus_beta, 1)
        bolus_form.addRow("Injection starts", self.injection_start)
        bolus_form.addRow("Duration", self.injection_duration)
        bolus_form.addRow("Shape", bolus_shape)
        bolus_form.addRow("Circulation delay", self.circulation_delay)
        bolus_form.addRow("Inflow time step", self.perfusion_timestep)
        injection_controls_layout.addWidget(bolus_group)

        transport_group = QGroupBox("Spin transport physics")
        self.transport_group = transport_group
        transport_form = self._group_form(transport_group)
        self.transport_mode = QComboBox()
        self.transport_mode.addItem("Delayed local source (Eulerian)", "delayed_source")
        self.transport_mode.addItem(
            "Moving spins along vessels (Lagrangian GPU/CPU)", "lagrangian"
        )
        self.transport_mode.setToolTip(
            "Delayed local source creates magnetization locally in each voxel. "
            "Moving spins advects Lagrangian spin packets along the vascular graph, "
            "preserving RF saturation history, gradient flow phase, extravasation, "
            "and optional recirculation."
        )
        self.lagrangian_particles = QSpinBox()
        self.lagrangian_particles.setRange(1_000, 5_000_000)
        self.lagrangian_particles.setSingleStep(50_000)
        self.lagrangian_particles.setToolTip(
            "Number of Lagrangian bolus spin packets simulated across the injection."
        )
        self.lagrangian_profile = QComboBox()
        self.lagrangian_profile.addItem("Poiseuille (laminar parabolic)", "poiseuille")
        self.lagrangian_profile.addItem("Plug (uniform velocity)", "plug")
        self.lagrangian_profile.setToolTip(
            "Velocity distribution across the circular vessel cross-section.\n"
            "• Poiseuille (laminar parabolic): center velocity is 2× mean velocity "
            "and slows near the vessel wall (realistic flow dephasing and bolus dispersion).\n"
            "• Plug (uniform velocity): all spins across the lumen move at the same speed."
        )
        self.lagrangian_recirculation = QCheckBox("Venous return & recirculation")
        self.lagrangian_recirculation.setToolTip(
            "When enabled, venous return passes back through the right heart and "
            "lungs into systemic circulation."
        )
        self.lagrangian_timestep = self._float_spin(
            0.00005, 0.1, decimals=5, suffix=" s", step=0.0005
        )
        self.lagrangian_timestep.setToolTip(
            "Maximum motion sub-step during long RF-free intervals."
        )
        self.transport_mode.currentIndexChanged.connect(self._transport_mode_changed)
        transport_form.addRow("Transport model", self.transport_mode)
        transport_form.addRow("Bolus particles", self.lagrangian_particles)
        transport_form.addRow("Flow profile", self.lagrangian_profile)
        transport_form.addRow("Motion sub-step", self.lagrangian_timestep)
        transport_form.addRow(self.lagrangian_recirculation)
        injection_controls_layout.addWidget(transport_group)

        clearance_group = QGroupBox("Clearance and renal excretion")
        self.clearance_group = clearance_group
        clearance_form = self._group_form(clearance_group)
        self.clearance_form = clearance_form
        self.tissue_clearance = self._float_spin(
            0.0001, 100.0, decimals=4, suffix=" s⁻¹", step=0.01
        )
        self.tissue_clearance.setToolTip(
            "Wash-out rate of the injected compound from perfused tissue, "
            "applied in the preview and the Bloch solver."
        )
        self.renal_excretion = self._float_spin(
            0.0, 100.0, decimals=4, suffix=" s⁻¹", step=0.01
        )
        self.renal_excretion.setToolTip(
            "Rate at which kidney tissue passes injected compound into the "
            "urine, in addition to tissue clearance. 0 disables excretion. "
            "The Bloch solver removes the excreted compound from the kidneys "
            "and feeds it, T1-relaxed, into the ureters and bladder. The "
            "default follows the compound: glomerular filtration of 0.12 s⁻¹ "
            "for filtration markers, 2 % of that for pyruvate and lactate, "
            "which the proximal tubule reabsorbs."
        )
        self.renal_tubular_transit = self._float_spin(
            0.0, 10000.0, decimals=2, suffix=" s", step=5.0
        )
        self.renal_tubular_transit.setToolTip(
            "Mean nephron/pelvis transit; individual transit times are spread "
            "uniformly over 0.5–1.5× this value. Rodent tubular fluid reaches "
            "the end of the proximal tubule after ~10–15 s and the urine after "
            "roughly 1–2 min. Hyperpolarization relaxes with T1 during "
            "transit; tubular content is shown in the preview only."
        )
        self.ureter_transit = self._float_spin(
            0.0, 10000.0, decimals=2, suffix=" s", step=1.0
        )
        self.ureter_transit.setToolTip(
            "Mean residence of urine in each well-mixed ureter before it "
            "drains into the bladder. 0 passes urine straight to the bladder."
        )
        self.renal_pelvis_enabled = QCheckBox("Renal pelvis compartment")
        self.renal_pelvis_enabled.setToolTip(
            "Collect urine in a well-mixed renal pelvis inside each kidney "
            "(at the hilum) before it enters the ureter. The pelvis carries the "
            "urine pH and lies in the same slices as the kidneys."
        )
        self.renal_pelvis_transit = self._float_spin(
            0.0, 10000.0, decimals=2, suffix=" s", step=1.0
        )
        self.renal_pelvis_transit.setToolTip(
            "Mean residence of urine in each well-mixed renal pelvis. "
            "0 passes urine straight on to the ureter."
        )
        self.renal_pelvis_enabled.toggled.connect(self.renal_pelvis_transit.setEnabled)
        clearance_form.addRow("Tissue clearance", self.tissue_clearance)
        clearance_form.addRow("Renal excretion", self.renal_excretion)
        clearance_form.addRow("Tubular transit", self.renal_tubular_transit)
        clearance_form.addRow(self.renal_pelvis_enabled)
        clearance_form.addRow("Pelvis transit", self.renal_pelvis_transit)
        clearance_form.addRow("Ureter transit", self.ureter_transit)
        injection_controls_layout.addWidget(clearance_group)

        perfusion_group = QGroupBox("Relative delivery weights")
        self.perfusion_group = perfusion_group
        perfusion_group.setToolTip(
            "Relative blood flow per tissue, roughly in ml/g/min. The weights "
            "only distribute the injected dose; their absolute scale cancels."
        )
        perfusion_grid = QGridLayout(perfusion_group)
        self.background_perfusion = self._float_spin(0.0, 1e6, decimals=4, step=0.1)
        self.cortex_perfusion = self._float_spin(0.0, 1e6, decimals=4, step=0.1)
        self.medulla_perfusion = self._float_spin(0.0, 1e6, decimals=4, step=0.1)
        self.liver_perfusion = self._float_spin(0.0, 1e6, decimals=4, step=0.1)
        self.heart_perfusion = self._float_spin(0.0, 1e6, decimals=4, step=0.1)
        self.brain_perfusion = self._float_spin(0.0, 1e6, decimals=4, step=0.1)
        self.vessel_perfusion = self._float_spin(0.0, 1e6, decimals=4, step=0.1)
        for index, (label, spin) in enumerate(
            (
                ("Renal cortex", self.cortex_perfusion),
                ("Renal medulla", self.medulla_perfusion),
                ("Liver", self.liver_perfusion),
                ("Heart", self.heart_perfusion),
                ("Brain", self.brain_perfusion),
                ("Vessels", self.vessel_perfusion),
                ("Other tissue", self.background_perfusion),
            )
        ):
            row, column = divmod(index, 2)
            perfusion_grid.addWidget(QLabel(label), row, 2 * column)
            perfusion_grid.addWidget(spin, row, 2 * column + 1)
            perfusion_grid.setColumnStretch(2 * column + 1, 1)
        injection_controls_layout.addWidget(perfusion_group)

        injection_help = QLabel(
            "The delivery map is normalized by physical voxel volume, so the "
            "space-time integral of the source equals the injected dose. "
            "Absolute receive signal still requires scanner/coil calibration."
        )
        injection_help.setWordWrap(True)
        set_tone(injection_help, "muted")
        injection_controls_layout.addWidget(injection_help)
        self.injection_help = injection_help
        self.compound_help = QLabel()
        self.compound_help.setWordWrap(True)
        set_tone(self.compound_help, "muted")
        injection_controls_layout.addWidget(self.compound_help)
        injection_controls_layout.addStretch(1)
        perfusion_animation_row = QHBoxLayout()
        self.perfusion_play_button = QPushButton("Play")
        self.perfusion_play_button.setCheckable(True)
        self.perfusion_play_button.toggled.connect(
            lambda checked: self.play_button.setChecked(checked)
        )
        perfusion_animation_row.addWidget(self.perfusion_play_button)
        perfusion_animation_row.addWidget(QLabel("Perfusion animation time"))
        self.perfusion_animation_time = self._float_spin(
            -10000.0, 10000.0, decimals=3, suffix=" s", step=0.05
        )
        self.perfusion_animation_time.valueChanged.connect(
            lambda value: self.animation_time.setValue(value)
        )
        perfusion_animation_row.addWidget(self.perfusion_animation_time)
        perfusion_animation_row.addWidget(QLabel("Speed"))
        self.perfusion_animation_speed = self._animation_speed_spin()
        perfusion_animation_row.addWidget(self.perfusion_animation_speed)
        self.perfusion_animation_slider = QSlider(Qt.Horizontal)
        self.perfusion_animation_slider.setRange(0, 1000)
        self.perfusion_animation_slider.valueChanged.connect(
            lambda value: self.animation_slider.setValue(value)
        )
        perfusion_animation_row.addWidget(self.perfusion_animation_slider, 1)
        curve_row = QHBoxLayout()
        self.source_curve_plot = pg.PlotWidget(title="Injected bolus")
        self.source_curve_plot.setLabel("bottom", "Time", "s")
        self.source_curve_plot.setLabel("left", "Rate", "mol/s")
        self.organ_curve_plot = pg.PlotWidget(title="Organ concentration")
        self.organ_curve_plot.setLabel("bottom", "Time", "s")
        # Base units so pyqtgraph's SI prefix does not produce "mmM".
        self.organ_curve_plot.setLabel("left", "Mean concentration", "M")
        self.organ_curve_plot.addLegend()
        self.source_curve_plot.setMinimumHeight(150)
        self.organ_curve_plot.setMinimumHeight(150)
        curve_row.addWidget(self.source_curve_plot, 1)
        curve_row.addWidget(self.organ_curve_plot, 1)
        injection_figures_layout.addLayout(curve_row)
        self.perfusion_preview = MouseSlicePreviewWidget(show_anatomy=False)
        injection_figures_layout.addWidget(self.perfusion_preview, 1)
        injection_figures_layout.addLayout(perfusion_animation_row)
        self.tabs.addTab(injection_page, "Injected perfusion")

        kidney_page = QWidget()
        kidney_layout = QVBoxLayout(kidney_page)
        kinetic_group = QGroupBox("Pyruvate → lactate conversion")
        kinetic_grid = QGridLayout(kinetic_group)
        kinetic_grid.setColumnStretch(2, 1)
        kinetic_grid.addWidget(QLabel("Region"), 0, 0)
        kinetic_grid.addWidget(QLabel("kPL"), 0, 1)
        self.kpl_spins = {}
        regions = (
            ("left_cortex", "Left cortex"),
            ("left_medulla", "Left medulla"),
            ("right_cortex", "Right cortex"),
            ("right_medulla", "Right medulla"),
        )
        for row, (key, label) in enumerate(regions, start=1):
            kinetic_grid.addWidget(QLabel(label), row, 0)
            spin = self._float_spin(0.0, 100.0, decimals=5, suffix=" s⁻¹")
            spin.setMaximumWidth(300)
            self.kpl_spins[key] = spin
            kinetic_grid.addWidget(spin, row, 1)
        kidney_layout.addWidget(kinetic_group)

        liver_group = QGroupBox("Liver conversion")
        liver_form = QFormLayout(liver_group)
        self.liver_kpa = self._float_spin(0.0, 100.0, decimals=5, suffix=" s⁻¹")
        self.liver_kpa.setMaximumWidth(300)
        liver_form.addRow("Pyruvate → alanine kPA", self.liver_kpa)
        liver_note = QLabel(
            "The Alanine pool is coupled to Pyruvate through this liver-specific "
            "kPA map. Precursor loss includes both kPL and kPA during sequence "
            "simulation."
        )
        liver_note.setWordWrap(True)
        liver_form.addRow(liver_note)
        kidney_layout.addWidget(liver_group)

        organ_group = QGroupBox("Heart and brain conversion")
        organ_form = QFormLayout(organ_group)
        self.heart_kpl = self._float_spin(0.0, 100.0, decimals=5, suffix=" s⁻¹")
        self.heart_kpa = self._float_spin(0.0, 100.0, decimals=5, suffix=" s⁻¹")
        self.brain_kpl = self._float_spin(0.0, 100.0, decimals=5, suffix=" s⁻¹")
        self.brain_kpa = self._float_spin(0.0, 100.0, decimals=5, suffix=" s⁻¹")
        for spin in (self.heart_kpl, self.heart_kpa, self.brain_kpl, self.brain_kpa):
            spin.setMaximumWidth(300)
        organ_form.addRow("Heart kPL", self.heart_kpl)
        organ_form.addRow("Heart kPA", self.heart_kpa)
        organ_form.addRow("Brain kPL", self.brain_kpl)
        organ_form.addRow("Brain kPA", self.brain_kpa)
        organ_note = QLabel(
            "Defaults: fed mouse heart (Dodd 2013) and human brain (Grist 2019). "
            "Brain kPL lumps blood-brain-barrier transport and LDH exchange. "
            "Pyruvate → bicarbonate (PDH) is not modelled."
        )
        organ_note.setWordWrap(True)
        organ_form.addRow(organ_note)
        kidney_layout.addWidget(organ_group)

        ph_group = QGroupBox("Ground-truth pH regions")
        ph_grid = QGridLayout(ph_group)
        ph_grid.setColumnStretch(2, 1)
        self.ph_spins = {}
        ph_regions = (
            (("background", "Other tissue"),)
            + regions
            + (("blood", "Blood (vessels)"), ("urine", "Urine (ureters/bladder)"))
        )
        for row, (key, label) in enumerate(ph_regions):
            ph_grid.addWidget(QLabel(label), row, 0)
            spin = self._float_spin(0.0, 14.0, decimals=3, step=0.05)
            spin.setMaximumWidth(300)
            self.ph_spins[key] = spin
            ph_grid.addWidget(spin, row, 1)
        kidney_layout.addWidget(ph_group)

        nephron_group = QGroupBox("Renal pH model")
        nephron_form = QFormLayout(nephron_group)
        self.renal_ph_model = QComboBox()
        for key, label in RENAL_PH_MODELS.items():
            self.renal_ph_model.addItem(label, key)
        self.renal_ph_model.setToolTip(
            "Regional: one pH per cortex, medulla and urine region.\n"
            "Nephron segments (Z-OMPD only): excreted Z-OMPD fills proximal "
            "and distal tubular fluid pools with their own pH and shift, "
            "placed in cortex, outer and inner medulla by the time it spends "
            "in each nephron segment."
        )
        self.renal_ph_model.setMaximumWidth(300)
        nephron_form.addRow("Model", self.renal_ph_model)
        self.nephron_ph_spins = {}
        for key, label, tooltip in (
            (
                "proximal_tubule",
                "Proximal tubule fluid",
                "Proximal tubule and descending limb fluid; stays close to "
                "plasma pH (Layton & Layton 2019: 7.4 → ~7.0).",
            ),
            (
                "distal_tubule",
                "Distal tubule + collecting duct",
                "Thick ascending limb, distal tubule and collecting duct "
                "fluid, acidified towards urine. Renal pelvis, ureters and "
                "bladder keep the urine pH.",
            ),
            (
                "papilla_interstitial",
                "Papillary interstitium",
                "Extracellular pH at the papilla tip; the medulla's "
                "extracellular pH falls to it from the cortex value.",
            ),
        ):
            spin = self._float_spin(0.0, 14.0, decimals=3, step=0.05)
            spin.setMaximumWidth(300)
            spin.setToolTip(tooltip)
            self.nephron_ph_spins[key] = spin
            nephron_form.addRow(label, spin)
        nephron_note = QLabel(
            "Nephron segments follow Layton & Layton (2019, Fig. 3F) and "
            "Bokacheva (2009): the kidney holds plasma-pH extracellular "
            "fluid next to acidifying tubular fluid, so medulla voxels show "
            "a near-plasma and an acidic Z-OMPD peak instead of one medulla "
            "pH. It adds four Z-OMPD pools; the medulla pH rows are unused."
        )
        nephron_note.setWordWrap(True)
        nephron_form.addRow(nephron_note)
        self.renal_ph_model.currentIndexChanged.connect(
            self._update_renal_ph_model_controls
        )
        kidney_layout.addWidget(nephron_group)
        ph_help = QLabel(
            "pH is stored as ground truth and shown in the preview. For Z-OMPD "
            "it sets the voxelwise C5 and C1 shifts via the Grashei titration "
            "(pKa 6.545; C5 +3.30 ppm, C1 -0.46 ppm from acid to base). "
            "Pyruvate and lactate are not shifted. Defaults are the in-vivo "
            "values of Grashei et al.: blood 7.39, cortex 7.43, medulla 6.94, "
            "renal pelvis 6.42."
        )
        ph_help.setWordWrap(True)
        kidney_layout.addWidget(ph_help)
        kidney_layout.addStretch(1)
        self.metabolism_tab = self.tabs.addTab(
            self._scrollable_form(kidney_page), "Metabolism & pH"
        )

        motion_page = QWidget()
        motion_layout = QVBoxLayout(motion_page)
        motion_form = QFormLayout()
        self.breathing_enabled = QCheckBox("Enable breathing preview")
        self.breathing_rate = self._float_spin(
            0.01, 100.0, decimals=4, suffix=" Hz", step=0.1
        )
        self.breathing_amplitude = self._float_spin(
            0.0, 100.0, decimals=4, suffix=" mm", step=0.1
        )
        self.breathing_phase = self._float_spin(
            -1e6, 1e6, decimals=4, suffix=" rad", step=0.1
        )
        motion_form.addRow(self.breathing_enabled)
        motion_form.addRow("Rate", self.breathing_rate)
        motion_form.addRow("Peak displacement", self.breathing_amplitude)
        motion_form.addRow("Phase at t=0", self.breathing_phase)
        motion_layout.addLayout(motion_form)
        motion_help = QLabel(
            "In delayed local source mode, breathing is preview-only. "
            "When 'Moving spins along vessels (Lagrangian GPU/CPU)' is selected "
            "in Injected perfusion, this displacement field actively modulates "
            "spin positions and gradient phase in the Bloch solver."
        )
        motion_help.setWordWrap(True)
        motion_layout.addWidget(motion_help)
        motion_layout.addStretch(1)
        self.tabs.addTab(motion_page, "Breathing")

        combined_page = QWidget()
        combined_layout = QVBoxLayout(combined_page)
        animation_row = QHBoxLayout()
        self.play_button = QPushButton("Play")
        self.play_button.setCheckable(True)
        self.play_button.toggled.connect(self._play_toggled)
        animation_row.addWidget(self.play_button)
        animation_row.addWidget(QLabel("Animation time (local bolus concentration)"))
        self.animation_time = self._float_spin(
            -10000.0, 10000.0, decimals=3, suffix=" s", step=0.05
        )
        self.animation_time.valueChanged.connect(self._animation_time_changed)
        animation_row.addWidget(self.animation_time)
        animation_row.addWidget(QLabel("Speed"))
        self.animation_speed = self._animation_speed_spin()
        animation_row.addWidget(self.animation_speed)
        animation_row.addWidget(QLabel("Anatomy view"))
        self.combined_anatomy_resolution = self._anatomy_resolution_combo()
        self.combined_anatomy_resolution.currentIndexChanged.connect(
            self._anatomy_resolution_changed
        )
        animation_row.addWidget(self.combined_anatomy_resolution)
        self.animation_slider = QSlider(Qt.Horizontal)
        self.animation_slider.setRange(0, 1000)
        self.animation_slider.valueChanged.connect(self._animation_slider_changed)
        animation_row.addWidget(self.animation_slider, 1)
        combined_layout.addLayout(animation_row)
        time_help = QLabel(
            "This time selects the locally present injected compound after "
            "voxelwise arrival and tissue clearance—not merely the source peak."
        )
        time_help.setWordWrap(True)
        combined_layout.addWidget(time_help)
        self.combined_preview = MouseSlicePreviewWidget(show_anatomy=True)
        self.combined_preview.voxel_clicked.connect(self._voxel_selected)
        self.anatomy_preview.anatomy_slice_provider = (
            lambda orientation, position, fast: self._anatomy_slice(
                self.anatomy_resolution, orientation, position, fast
            )
        )
        self.combined_preview.anatomy_slice_provider = (
            lambda orientation, position, fast: self._anatomy_slice(
                self.combined_anatomy_resolution, orientation, position, fast
            )
        )
        for preview in (
            self.anatomy_preview,
            self.perfusion_preview,
            self.combined_preview,
        ):
            preview.hover_info_provider = self._anatomy_hover_info
        combined_layout.addWidget(self.combined_preview, 1)
        self.voxel_spectrum_label = QLabel(
            "Click an anatomy slice to inspect the local dynamic spectrum."
        )
        combined_layout.addWidget(self.voxel_spectrum_label)
        self.voxel_spectrum_plot = pg.PlotWidget(title="Selected voxel spectrum")
        self.voxel_spectrum_plot.setLabel("bottom", "Chemical shift", "ppm")
        self.voxel_spectrum_plot.setLabel("left", "Relative signal")
        self.voxel_spectrum_plot.setMinimumHeight(170)
        self.voxel_spectrum_plot.addLegend()
        self.voxel_spectrum_plot.getPlotItem().invertX(True)
        combined_layout.addWidget(self.voxel_spectrum_plot)
        self.perfusion_animation_speed.valueChanged.connect(
            self.animation_speed.setValue
        )
        self.animation_speed.valueChanged.connect(
            self.perfusion_animation_speed.setValue
        )
        self.tabs.addTab(combined_page, "Anatomy + perfusion")

        preview_page = QWidget()
        preview_layout = QVBoxLayout(preview_page)
        self.preview_summary = QLabel()
        self.preview_summary.setWordWrap(True)
        preview_layout.addWidget(self.preview_summary)
        self.inspector = PhantomInspectorWidget()
        preview_layout.addWidget(self.inspector, 1)
        self.tabs.addTab(preview_page, "Maps & spectrum")

        action_row = QHBoxLayout()
        preview_button = QPushButton("Update preview")
        preview_button.clicked.connect(self._preview)
        action_row.addWidget(preview_button)
        action_row.addStretch(1)
        self.buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        self.buttons.accepted.connect(self._accept)
        self.buttons.rejected.connect(self.reject)
        action_row.addWidget(self.buttons)
        root.addLayout(action_row)

    def _build_contrast_group(self, layout):
        """Add the gadolinium DCE controls of the 1H contrast-agent mouse."""

        self.contrast_group = QGroupBox("Contrast agent kinetics (1H DCE)")
        self.contrast_group.setToolTip(
            "A three-compartment plasma model (central and systemic plasma, "
            "interstitial fluid, glomerular filtration) gives the arterial "
            "input; every tissue follows the extended Tofts model and the "
            "kidneys fill the ureters and bladder. Fast water exchange sets "
            "R1 + r1·C and R2 + r2·C of each tissue water pool."
        )
        form = self._group_form(self.contrast_group)
        self.contrast_agent = QComboBox()
        for key, (label, _, _) in CONTRAST_AGENTS.items():
            self.contrast_agent.addItem(label, key)
        self.contrast_agent.currentIndexChanged.connect(self._contrast_agent_changed)
        self.contrast_r1 = self._float_spin(
            0.0, 1000.0, decimals=3, suffix=" mM⁻¹s⁻¹", step=0.1
        )
        self.contrast_r2 = self._float_spin(
            0.0, 1000.0, decimals=3, suffix=" mM⁻¹s⁻¹", step=0.1
        )
        self.contrast_r1.setToolTip("Longitudinal relaxivity in plasma at 7 T.")
        self.contrast_r2.setToolTip("Transverse relaxivity in plasma at 7 T.")
        self.body_mass = self._float_spin(
            1.0, 1000.0, decimals=1, suffix=" g", step=1.0
        )
        self.body_mass.setToolTip(
            "Scales plasma (72 µl/g blood) and interstitial (200 µl/g) volumes "
            "and the dose per body weight."
        )
        self.hematocrit = self._float_spin(0.0, 0.95, decimals=3, step=0.01)
        self.cardiac_output = self._float_spin(
            0.01, 10000.0, decimals=2, suffix=" ml/min", step=1.0
        )
        self.gfr = self._float_spin(
            0.0, 1000.0, decimals=3, suffix=" ml/min", step=0.05
        )
        self.gfr.setToolTip(
            "Glomerular filtration rate of both kidneys; a mouse filters "
            "roughly 0.2–0.3 ml/min."
        )
        self.capillary_ps = self._float_spin(
            0.0, 1000.0, decimals=3, suffix=" ml/min", step=0.1
        )
        self.capillary_ps.setToolTip(
            "Whole-body permeability-surface product between plasma and "
            "interstitial fluid; sets how fast the plasma curve equilibrates."
        )
        self.contrast_horizon = self._float_spin(
            1.0, 100000.0, decimals=1, suffix=" s", step=60.0
        )
        self.contrast_horizon.setToolTip(
            "Kinetics are computed up to this time after the injection start "
            "and held constant afterwards."
        )
        self.contrast_step = self._float_spin(
            0.001, 100.0, decimals=3, suffix=" s", step=0.1
        )
        self.contrast_step.setToolTip(
            "The Bloch solver holds the relaxation rates constant over epochs "
            "of this length, so RF propagators are reused within an epoch."
        )
        relaxivity = QWidget()
        relaxivity_layout = QHBoxLayout(relaxivity)
        relaxivity_layout.setContentsMargins(0, 0, 0, 0)
        relaxivity_layout.addWidget(QLabel("r1"))
        relaxivity_layout.addWidget(self.contrast_r1, 1)
        relaxivity_layout.addWidget(QLabel("r2"))
        relaxivity_layout.addWidget(self.contrast_r2, 1)
        form.addRow("Agent", self.contrast_agent)
        form.addRow("Relaxivity", relaxivity)
        form.addRow("Body mass", self.body_mass)
        form.addRow("Hematocrit", self.hematocrit)
        form.addRow("Cardiac output", self.cardiac_output)
        form.addRow("GFR", self.gfr)
        form.addRow("Capillary PS", self.capillary_ps)
        form.addRow("Kinetics horizon", self.contrast_horizon)
        form.addRow("Solver epoch", self.contrast_step)
        tofts = QWidget()
        tofts_grid = QGridLayout(tofts)
        tofts_grid.setContentsMargins(0, 0, 0, 0)
        for column, header in enumerate(("Ktrans (min⁻¹)", "ve", "vp"), start=1):
            label = QLabel(header)
            label.setAlignment(Qt.AlignCenter)
            tofts_grid.addWidget(label, 0, column)
            tofts_grid.setColumnStretch(column, 1)
        self.tofts_spins = {}
        for row, (key, name) in enumerate(TOFTS_TISSUE_NAMES.items(), start=1):
            tofts_grid.addWidget(QLabel(name), row, 0)
            spins = (
                self._float_spin(0.0, 100.0, decimals=3, step=0.05),
                self._float_spin(0.0, 1.0, decimals=3, step=0.01),
                self._float_spin(0.0, 1.0, decimals=3, step=0.01),
            )
            for column, spin in enumerate(spins, start=1):
                tofts_grid.addWidget(spin, row, column)
            self.tofts_spins[key] = spins
        form.addRow(tofts)
        layout.addWidget(self.contrast_group)

    def _contrast_agent_changed(self, *_):
        _, r1, r2 = CONTRAST_AGENTS[str(self.contrast_agent.currentData())]
        preset = r1 is not None
        if preset:
            self.contrast_r1.setValue(r1)
            self.contrast_r2.setValue(r2)
        self.contrast_r1.setEnabled(not preset)
        self.contrast_r2.setEnabled(not preset)

    def _contrast_controls(self):
        return [
            self.contrast_r1,
            self.contrast_r2,
            self.body_mass,
            self.hematocrit,
            self.cardiac_output,
            self.gfr,
            self.capillary_ps,
            self.contrast_horizon,
            self.contrast_step,
            *(spin for spins in self.tofts_spins.values() for spin in spins),
        ]

    def _connect_live_preview_controls(self):
        """Debounce expensive phantom rebuilds while configuration is edited."""

        self.name_edit.textChanged.connect(self._schedule_live_preview)
        self.injection_compound.currentIndexChanged.connect(self._schedule_live_preview)
        self.nucleus.currentIndexChanged.connect(self._schedule_live_preview)
        self.contrast_agent.currentIndexChanged.connect(self._schedule_live_preview)
        self.body_mass.valueChanged.connect(self._update_dose_label)
        self.transverse_decay.currentIndexChanged.connect(self._schedule_live_preview)
        self.renal_ph_model.currentIndexChanged.connect(self._schedule_live_preview)
        self.injection_concentration.valueChanged.connect(self._update_dose_label)
        self.injection_volume.valueChanged.connect(self._update_dose_label)
        self.injection_polarization.valueChanged.connect(self._update_dose_label)
        controls = [
            *self.matrix_spins,
            *self.fov_spins,
            *self.mouse_size_spins,
            *self.mouse_offset_spins,
            self.field_strength,
            self.injection_concentration,
            self.injection_volume,
            *self.relaxation_spins["injected"],
            *self.relaxation_spins["metabolite"],
            self.temperature_c,
            self.injection_start,
            self.injection_duration,
            self.circulation_delay,
            self.perfusion_timestep,
            self.injection_polarization,
            self.bolus_alpha,
            self.bolus_beta,
            self.tissue_clearance,
            self.renal_excretion,
            self.renal_tubular_transit,
            self.renal_pelvis_transit,
            self.ureter_transit,
            self.background_perfusion,
            self.cortex_perfusion,
            self.medulla_perfusion,
            self.liver_perfusion,
            self.heart_perfusion,
            self.brain_perfusion,
            self.vessel_perfusion,
            *self.kpl_spins.values(),
            self.liver_kpa,
            self.heart_kpl,
            self.heart_kpa,
            self.brain_kpl,
            self.brain_kpa,
            *self.ph_spins.values(),
            *self.nephron_ph_spins.values(),
            self.breathing_rate,
            self.breathing_amplitude,
            self.breathing_phase,
            *self._contrast_controls(),
        ]
        for control in controls:
            control.valueChanged.connect(self._schedule_live_preview)
        self.breathing_enabled.toggled.connect(self._schedule_live_preview)
        self.renal_pelvis_enabled.toggled.connect(self._schedule_live_preview)

    def _update_renal_ph_model_controls(self, *_):
        nephron = self.renal_ph_model.currentData() == "nephron"
        for spin in self.nephron_ph_spins.values():
            spin.setEnabled(nephron)
        for key in ("left_medulla", "right_medulla"):
            self.ph_spins[key].setEnabled(not nephron)

    def _schedule_live_preview(self, *_):
        self._update_injection_summary()
        self._live_preview_timer.start()

    def _update_injection_summary(self):
        # Display only: legacy values above 100 % must not raise here.
        pth = thermal_polarization(
            self._selected_nucleus(),
            self.field_strength.value(),
            self.temperature_c.value() + 273.15,
        )
        relative = self.injection_polarization.value() / (100 * pth)
        self.injection_polarization_thermal.setText(
            f"{relative:.6g} × thermal (thermal P = {100 * pth:.6g} %)"
        )

    def _load_config(self):
        config = self.config
        self.name_edit.setText(config.name)
        for spin, value in zip(self.matrix_spins, config.shape):
            spin.setValue(value)
        for spin, value in zip(self.fov_spins, config.fov_m):
            spin.setValue(value * 1000.0)
        for spin, value in zip(self.mouse_size_spins, config.mouse_size_m):
            spin.setValue(value * 1000.0)
        for spin, value in zip(self.mouse_offset_spins, config.mouse_offset_m):
            spin.setValue(value * 1000.0)
        self.anatomy_resolution.setCurrentIndex(self.anatomy_resolution.findData("hd"))
        self.combined_anatomy_resolution.setCurrentIndex(
            self.combined_anatomy_resolution.findData("hd")
        )
        self.field_strength.setValue(config.field_strength_t)
        self.temperature_c.setValue(config.temperature_k - 273.15)
        if self.nucleus.findData(config.nucleus) < 0:
            self.nucleus.addItem(config.nucleus, config.nucleus)
        self.nucleus.setCurrentIndex(self.nucleus.findData(config.nucleus))
        # A 13C compound saved with 1H is invisible there: tissue water only.
        self._populate_compounds(
            config.nucleus,
            config.injection_compound,
            fallback="none" if uses_tissue_water(config.nucleus) else None,
        )
        self.injection_concentration.setValue(config.injection_concentration_mm)
        self.injection_volume.setValue(config.injection_volume_ul)
        for key in ("injected", "metabolite"):
            t1, t2, t2_star = self.relaxation_spins[key]
            t1.setValue(getattr(config, f"{key}_t1_s"))
            t2.setValue(getattr(config, f"{key}_t2_s") * 1000.0)
            t2_star.setValue(getattr(config, f"{key}_t2_star_s") * 1000.0)
        self.transverse_decay.setCurrentIndex(
            max(0, self.transverse_decay.findData(config.transverse_decay))
        )
        self.injection_start.setValue(config.injection_start_s)
        self.injection_duration.setValue(config.injection_duration_s)
        self.circulation_delay.setValue(config.circulation_delay_s)
        self.perfusion_timestep.setValue(config.perfusion_timestep_s)
        percent = relative_polarization_to_percent(
            config.injection_polarization,
            config.nucleus,
            config.field_strength_t,
            config.temperature_k,
        )
        self.injection_polarization.setMaximum(max(100.0, percent))
        self.injection_polarization.setValue(percent)
        self.bolus_alpha.setValue(config.bolus_alpha)
        self.bolus_beta.setValue(config.bolus_beta)
        self.tissue_clearance.setValue(config.tissue_clearance_s_inv)
        self._excretion_compound = config.injection_compound
        self.renal_excretion.setValue(config.renal_excretion_s_inv)
        self.renal_tubular_transit.setValue(config.renal_tubular_transit_s)
        self.renal_pelvis_enabled.setChecked(config.renal_pelvis_enabled)
        self.renal_pelvis_transit.setValue(config.renal_pelvis_transit_s)
        self.renal_pelvis_transit.setEnabled(config.renal_pelvis_enabled)
        self.ureter_transit.setValue(config.ureter_transit_s)
        self.background_perfusion.setValue(config.background_perfusion_weight)
        self.cortex_perfusion.setValue(config.renal_cortex_perfusion_weight)
        self.medulla_perfusion.setValue(config.renal_medulla_perfusion_weight)
        self.liver_perfusion.setValue(config.liver_perfusion_weight)
        self.heart_perfusion.setValue(config.heart_perfusion_weight)
        self.brain_perfusion.setValue(config.brain_perfusion_weight)
        self.vessel_perfusion.setValue(config.vessel_perfusion_weight)
        self.kpl_spins["left_cortex"].setValue(config.left_cortex_kpl_s_inv)
        self.kpl_spins["left_medulla"].setValue(config.left_medulla_kpl_s_inv)
        self.kpl_spins["right_cortex"].setValue(config.right_cortex_kpl_s_inv)
        self.kpl_spins["right_medulla"].setValue(config.right_medulla_kpl_s_inv)
        self.liver_kpa.setValue(config.liver_kpa_s_inv)
        self.heart_kpl.setValue(config.heart_kpl_s_inv)
        self.heart_kpa.setValue(config.heart_kpa_s_inv)
        self.brain_kpl.setValue(config.brain_kpl_s_inv)
        self.brain_kpa.setValue(config.brain_kpa_s_inv)
        self.ph_spins["background"].setValue(config.background_ph)
        self.ph_spins["left_cortex"].setValue(config.left_cortex_ph)
        self.ph_spins["left_medulla"].setValue(config.left_medulla_ph)
        self.ph_spins["right_cortex"].setValue(config.right_cortex_ph)
        self.ph_spins["right_medulla"].setValue(config.right_medulla_ph)
        self.ph_spins["blood"].setValue(config.blood_ph)
        self.ph_spins["urine"].setValue(config.urine_ph)
        self.renal_ph_model.setCurrentIndex(
            max(0, self.renal_ph_model.findData(config.renal_ph_model))
        )
        for key, spin in self.nephron_ph_spins.items():
            spin.setValue(getattr(config, f"{key}_ph"))
        self._update_renal_ph_model_controls()
        self.breathing_enabled.setChecked(config.breathing_enabled)
        self.breathing_rate.setValue(config.breathing_rate_hz)
        self.breathing_amplitude.setValue(config.breathing_amplitude_mm)
        self.breathing_phase.setValue(config.breathing_phase_rad)
        self.contrast_agent.blockSignals(True)
        self.contrast_agent.setCurrentIndex(
            max(0, self.contrast_agent.findData(config.contrast_agent))
        )
        self.contrast_agent.blockSignals(False)
        self.contrast_r1.setValue(config.contrast_r1_mm_s_inv)
        self.contrast_r2.setValue(config.contrast_r2_mm_s_inv)
        self._contrast_agent_changed()
        self.body_mass.setValue(config.body_mass_g)
        self.hematocrit.setValue(config.hematocrit)
        self.cardiac_output.setValue(config.cardiac_output_ml_min)
        self.gfr.setValue(config.gfr_ml_min)
        self.capillary_ps.setValue(config.capillary_ps_ml_min)
        self.contrast_horizon.setValue(config.contrast_horizon_s)
        self.contrast_step.setValue(config.contrast_step_s)
        for key, spins in self.tofts_spins.items():
            for spin, value in zip(spins, config.dce_tofts_parameters[key]):
                spin.setValue(value)
        self.transport_mode.blockSignals(True)
        self.transport_mode.setCurrentIndex(
            max(0, self.transport_mode.findData(config.transport_mode))
        )
        self.transport_mode.blockSignals(False)
        self.lagrangian_particles.setValue(int(config.lagrangian_num_particles))
        self.lagrangian_profile.setCurrentIndex(
            max(0, self.lagrangian_profile.findData(config.lagrangian_velocity_profile))
        )
        self.lagrangian_recirculation.setChecked(bool(config.lagrangian_recirculation))
        self.lagrangian_timestep.setValue(float(config.lagrangian_motion_timestep_s))
        self._transport_mode_changed()
        self.animation_time.setValue(
            config.injection_start_s - 0.1 * config.injection_duration_s
        )
        self._compound_selection_changed()
        self._update_dose_label()
        self._update_injection_summary()

    def _transport_mode_changed(self, *_):
        is_lag = str(self.transport_mode.currentData()) == "lagrangian"
        self.lagrangian_particles.setEnabled(is_lag)
        self.lagrangian_profile.setEnabled(is_lag)
        self.lagrangian_recirculation.setEnabled(is_lag)
        self.lagrangian_timestep.setEnabled(is_lag)

    def _update_dose_label(self, *_):
        dose_umol = (
            self.injection_concentration.value() * self.injection_volume.value() * 1e-3
        )
        polarized_umol = dose_umol * self.injection_polarization.value() / 100.0
        if self._dce_selected():
            self.injection_dose_label.setText(
                f"{dose_umol:.4g} µmol ({dose_umol / self.body_mass.value():.4g} "
                "mmol/kg)"
            )
            return
        self.injection_dose_label.setText(
            f"{dose_umol:.4g} µmol ({polarized_umol:.4g} µmol fully polarized "
            "equivalent)"
        )

    def _read_config(self) -> MousePerfusionConfig:
        values = self.config.to_dict()
        values.update(
            name=self.name_edit.text().strip(),
            shape=tuple(spin.value() for spin in self.matrix_spins),
            fov_m=tuple(spin.value() / 1000.0 for spin in self.fov_spins),
            mouse_size_m=tuple(spin.value() / 1000.0 for spin in self.mouse_size_spins),
            mouse_offset_m=tuple(
                spin.value() / 1000.0 for spin in self.mouse_offset_spins
            ),
            field_strength_t=self.field_strength.value(),
            nucleus=self._selected_nucleus(),
            injection_compound=str(self.injection_compound.currentData()),
            injection_concentration_mm=self.injection_concentration.value(),
            injection_volume_ul=self.injection_volume.value(),
            temperature_k=self.temperature_c.value() + 273.15,
            injected_t1_s=self.relaxation_spins["injected"][0].value(),
            injected_t2_s=self.relaxation_spins["injected"][1].value() / 1000.0,
            injected_t2_star_s=self.relaxation_spins["injected"][2].value() / 1000.0,
            metabolite_t1_s=self.relaxation_spins["metabolite"][0].value(),
            metabolite_t2_s=self.relaxation_spins["metabolite"][1].value() / 1000.0,
            metabolite_t2_star_s=(
                self.relaxation_spins["metabolite"][2].value() / 1000.0
            ),
            transverse_decay=str(self.transverse_decay.currentData()),
            injection_start_s=self.injection_start.value(),
            injection_duration_s=self.injection_duration.value(),
            circulation_delay_s=self.circulation_delay.value(),
            perfusion_timestep_s=self.perfusion_timestep.value(),
            injection_polarization=self._read_injection_polarization(),
            bolus_alpha=self.bolus_alpha.value(),
            bolus_beta=self.bolus_beta.value(),
            tissue_clearance_s_inv=self.tissue_clearance.value(),
            renal_excretion_s_inv=self.renal_excretion.value(),
            renal_tubular_transit_s=self.renal_tubular_transit.value(),
            renal_pelvis_enabled=self.renal_pelvis_enabled.isChecked(),
            renal_pelvis_transit_s=self.renal_pelvis_transit.value(),
            ureter_transit_s=self.ureter_transit.value(),
            background_perfusion_weight=self.background_perfusion.value(),
            renal_cortex_perfusion_weight=self.cortex_perfusion.value(),
            renal_medulla_perfusion_weight=self.medulla_perfusion.value(),
            liver_perfusion_weight=self.liver_perfusion.value(),
            heart_perfusion_weight=self.heart_perfusion.value(),
            brain_perfusion_weight=self.brain_perfusion.value(),
            vessel_perfusion_weight=self.vessel_perfusion.value(),
            left_cortex_kpl_s_inv=self.kpl_spins["left_cortex"].value(),
            left_medulla_kpl_s_inv=self.kpl_spins["left_medulla"].value(),
            right_cortex_kpl_s_inv=self.kpl_spins["right_cortex"].value(),
            right_medulla_kpl_s_inv=self.kpl_spins["right_medulla"].value(),
            liver_kpa_s_inv=self.liver_kpa.value(),
            heart_kpl_s_inv=self.heart_kpl.value(),
            heart_kpa_s_inv=self.heart_kpa.value(),
            brain_kpl_s_inv=self.brain_kpl.value(),
            brain_kpa_s_inv=self.brain_kpa.value(),
            background_ph=self.ph_spins["background"].value(),
            left_cortex_ph=self.ph_spins["left_cortex"].value(),
            left_medulla_ph=self.ph_spins["left_medulla"].value(),
            right_cortex_ph=self.ph_spins["right_cortex"].value(),
            right_medulla_ph=self.ph_spins["right_medulla"].value(),
            blood_ph=self.ph_spins["blood"].value(),
            urine_ph=self.ph_spins["urine"].value(),
            renal_ph_model=str(self.renal_ph_model.currentData()),
            proximal_tubule_ph=self.nephron_ph_spins["proximal_tubule"].value(),
            distal_tubule_ph=self.nephron_ph_spins["distal_tubule"].value(),
            papilla_interstitial_ph=self.nephron_ph_spins[
                "papilla_interstitial"
            ].value(),
            breathing_enabled=self.breathing_enabled.isChecked(),
            breathing_rate_hz=self.breathing_rate.value(),
            breathing_amplitude_mm=self.breathing_amplitude.value(),
            breathing_phase_rad=self.breathing_phase.value(),
            contrast_agent=str(self.contrast_agent.currentData()),
            contrast_r1_mm_s_inv=self.contrast_r1.value(),
            contrast_r2_mm_s_inv=self.contrast_r2.value(),
            body_mass_g=self.body_mass.value(),
            hematocrit=self.hematocrit.value(),
            cardiac_output_ml_min=self.cardiac_output.value(),
            gfr_ml_min=self.gfr.value(),
            capillary_ps_ml_min=self.capillary_ps.value(),
            contrast_horizon_s=self.contrast_horizon.value(),
            contrast_step_s=self.contrast_step.value(),
            dce_tofts_parameters={
                key: tuple(spin.value() for spin in spins)
                for key, spins in self.tofts_spins.items()
            },
            transport_mode=str(self.transport_mode.currentData()),
            lagrangian_num_particles=int(self.lagrangian_particles.value()),
            lagrangian_velocity_profile=str(self.lagrangian_profile.currentData()),
            lagrangian_recirculation=self.lagrangian_recirculation.isChecked(),
            lagrangian_motion_timestep_s=self.lagrangian_timestep.value(),
        )
        result = MousePerfusionConfig.from_dict(values)
        result.validate()
        return result

    def _read_injection_polarization(self) -> float:
        """Return the form's injection polarization in multiples of thermal.

        An untouched form keeps the stored value exactly, so legacy values
        above 100 % still open and rebuild; editing them raises instead.
        """
        config = self.config
        nucleus = self._selected_nucleus()
        percent = self.injection_polarization.value()
        field_strength = self.field_strength.value()
        temperature_k = self.temperature_c.value() + 273.15
        stored_percent = relative_polarization_to_percent(
            config.injection_polarization,
            config.nucleus,
            config.field_strength_t,
            config.temperature_k,
        )
        if (
            nucleus == config.nucleus
            and field_strength == config.field_strength_t
            and temperature_k == config.temperature_k
            and percent == round(stored_percent, self.injection_polarization.decimals())
        ):
            return config.injection_polarization
        return polarization_percent_to_relative(
            percent, nucleus, field_strength, temperature_k
        )

    def _build_phantom(self) -> MousePerfusionPhantom:
        config = self._read_config()
        phantom = config.build()
        self.config = config
        return phantom

    def _preview(self):
        try:
            phantom = self._build_phantom()
        except Exception as exc:
            QMessageBox.critical(self, "Invalid mouse phantom", str(exc))
            return
        self.phantom = phantom
        self._voxel_pool_curves = None
        self._hover_curve_cache = {}
        self.voxel_spectrum_plot.setXRange(
            phantom.spectral_window_center_ppm - 0.5 * phantom.spectral_bandwidth_ppm,
            phantom.spectral_window_center_ppm + 0.5 * phantom.spectral_bandwidth_ppm,
            padding=0.0,
        )
        self._animation_bounds_s = phantom.preview_time_bounds_s()
        current_time = float(
            np.clip(
                self.animation_time.value(),
                self._animation_bounds_s[0],
                self._animation_bounds_s[1],
            )
        )
        self.animation_time.blockSignals(True)
        self.animation_time.setValue(current_time)
        self.animation_time.blockSignals(False)
        phantom.preview_bolus_time_s = current_time
        self.anatomy_preview.set_anatomy(phantom.anatomy_labels)
        self.perfusion_preview.set_anatomy(phantom.anatomy_labels)
        self.perfusion_preview.set_display_geometry(phantom.fov, phantom.fov)
        self.combined_preview.set_anatomy(phantom.anatomy_labels)
        self._anatomy_resolution_changed()
        self._update_curve_plots()
        self._animation_time_changed(current_time)
        selection_is_valid = (
            self._selected_voxel is not None
            and all(
                0 <= value < extent
                for value, extent in zip(self._selected_voxel, phantom.shape)
            )
            and phantom.anatomy_labels[self._selected_voxel] > 0
        )
        if not selection_is_valid:
            candidates = np.argwhere(phantom.anatomy_labels == 2)
            if candidates.size == 0:
                candidates = np.argwhere(phantom.anatomy_labels > 0)
            self._selected_voxel = (
                None
                if candidates.size == 0
                else tuple(int(value) for value in candidates[len(candidates) // 2])
            )
        self.combined_preview.set_selected_voxel(self._selected_voxel)
        self._prepare_voxel_spectrum()
        self._update_voxel_spectrum(current_time)
        previous_map = self.inspector.map_combo.currentText()
        self.inspector.set_phantom(phantom)
        target_map = (
            previous_map
            if self.inspector.map_combo.findText(previous_map) >= 0
            else "Anatomy labels"
        )
        if not target_map:
            target_map = "Anatomy labels"
        self.inspector.map_combo.setCurrentText(target_map)
        curve = phantom.bolus_inflow.rate_curve_s_inv
        delivered_mol = curve.integral(curve.times_s[0], curve.times_s[-1]) * (
            np.sum(phantom.bolus_inflow.delivery_map) * phantom.voxel_volume_m3
        )
        kidney_voxels = int(
            np.count_nonzero(np.isin(phantom.anatomy_labels, (2, 3, 4, 5)))
        )
        self.preview_summary.setText(
            f"{phantom.name} · matrix {phantom.shape} · "
            f"{phantom.injection_compound_label} · "
            f"{phantom.n_active:,} active voxels · {kidney_voxels:,} renal voxels · "
            f"{len(phantom.vascular_graph.edges)} major-vessel segments · "
            f"integrated source {delivered_mol * 1e6:.6g} µmol"
            + (
                " · 1H tissue water with gadolinium DCE relaxation"
                if phantom.contrast_relaxation is not None
                else (
                    " · 1H tissue water (7 T relaxation) without injection"
                    if phantom.config.injection_compound == "none"
                    else (
                        " · 1H images tissue water (7 T relaxation); the "
                        "injection is a preview only"
                        if phantom.pyruvate_inflow is None
                        else ""
                    )
                )
            )
        )

    def _follow_compound_excretion(self, compound):
        """Move the excretion rate to a compound's default, if untouched.

        Pyruvate and lactate are reabsorbed in the proximal tubule, filtration
        markers are not, so the default differs per compound. A rate the user
        typed stays as it is.
        """
        previous = getattr(self, "_excretion_compound", None)
        self._excretion_compound = compound
        if previous is None or previous == compound:
            return
        if abs(
            self.renal_excretion.value() - default_renal_excretion_s_inv(previous)
        ) < 0.5 * 10.0 ** (-self.renal_excretion.decimals()):
            self.renal_excretion.setValue(default_renal_excretion_s_inv(compound))

    def _compound_selection_changed(self, *_):
        key = str(self.injection_compound.currentData())
        self._follow_compound_excretion(key)
        messages = {
            "pyruvate": (
                "Pyruvate is delivered to the first dynamic pool. Renal kPL is "
                "active in the sequence solver, together with the liver-specific "
                "Alanine pool and kPA conversion."
            ),
            "lactate": (
                "Lactate is transported as the injected pool without forced "
                "pyruvate conversion."
            ),
            "z_ompd": (
                "Z-OMPD is transported as a pH/perfusion tracer. Both labelled "
                "carbons (C5 and C1) receive the injected bolus; their shifts "
                "follow the voxelwise pH map, so C5 splits into one peak per "
                "pH compartment while C1 stays nearly fixed."
            ),
            "contrast_agent": (
                "The gadolinium bolus follows a plasma model with glomerular "
                "filtration; extended Tofts tissue curves and the urinary "
                "concentrations shorten T1 and T2 of the tissue water in the "
                "Bloch solver."
                if uses_tissue_water(self._selected_nucleus())
                else "The generic contrast agent is a hyperpolarized tracer "
                "without conversion; it shows delivery and clearance only. "
                "Choose nucleus 1H for gadolinium DCE."
            ),
            "none": (
                "No injection: 1H images the thermal tissue water with its "
                "per-tissue proton density, T1 and T2."
            ),
        }
        self.compound_help.setText(messages.get(key, ""))
        self._update_nucleus_controls()
        self._update_dose_label()
        enabled = key == "pyruvate"
        self.relaxation_row_labels["metabolite"].setEnabled(enabled)
        for spin in self.relaxation_spins["metabolite"]:
            spin.setEnabled(enabled)
        for spin in self.kpl_spins.values():
            spin.setEnabled(enabled)
        for spin in (
            self.liver_kpa,
            self.heart_kpl,
            self.heart_kpa,
            self.brain_kpl,
            self.brain_kpa,
        ):
            spin.setEnabled(enabled)

    def _selected_nucleus(self) -> str:
        return str(self.nucleus.currentData())

    def _populate_compounds(self, nucleus, selected, *, fallback=None):
        """Offer the compounds of this nucleus, keeping ``selected`` if offered."""
        compounds = injection_compounds(nucleus)
        if selected not in compounds:
            selected = fallback if fallback in compounds else next(iter(compounds))
        self.injection_compound.blockSignals(True)
        self.injection_compound.clear()
        for key, label in compounds.items():
            self.injection_compound.addItem(label, key)
        self.injection_compound.setCurrentIndex(
            self.injection_compound.findData(selected)
        )
        self.injection_compound.blockSignals(False)

    def _nucleus_changed(self, *_):
        self._populate_compounds(
            self._selected_nucleus(), self.injection_compound.currentData()
        )
        self._compound_selection_changed()

    @staticmethod
    def _set_row_visible(form, field, visible):
        label = form.labelForField(field)
        if label is not None:
            label.setVisible(visible)
        field.setVisible(visible)

    def _update_nucleus_controls(self):
        """Show only the controls the selected nucleus and compound use."""
        water = uses_tissue_water(self._selected_nucleus())
        injected = self.injection_compound.currentData() != "none"
        for field in (
            self.injection_concentration,
            self.injection_volume,
            self.injection_dose_label,
        ):
            self._set_row_visible(self.compound_form, field, injected)
        # Thermal water carries no injected polarization, its per-tissue
        # relaxation is fixed, and the DCE model has its own delivery.
        for field in (self.injection_polarization, self.injection_polarization_thermal):
            self._set_row_visible(self.compound_form, field, not water)
        self.relaxation_group.setTitle(
            "Transverse decay" if water else "Hyperpolarized relaxation"
        )
        for widget in (
            *self.relaxation_headers,
            *self.relaxation_row_labels.values(),
            *(spin for spins in self.relaxation_spins.values() for spin in spins),
        ):
            widget.setVisible(not water)
        self.bolus_group.setVisible(injected)
        self._set_row_visible(self.bolus_form, self.perfusion_timestep, not water)
        self.clearance_group.setVisible(injected)
        self.clearance_group.setTitle(
            "Urinary transit" if water else "Clearance and renal excretion"
        )
        for field in (self.tissue_clearance, self.renal_excretion):
            self._set_row_visible(self.clearance_form, field, not water)
        self.perfusion_group.setVisible(not water)
        self.injection_help.setVisible(not water)
        self.contrast_group.setVisible(self._dce_selected())
        self.tabs.setTabVisible(self.metabolism_tab, not water)

    def _dce_selected(self) -> bool:
        return (
            uses_tissue_water(self._selected_nucleus())
            and self.injection_compound.currentData() == "contrast_agent"
        )

    def _anatomy_resolution_changed(self, *_):
        if self.phantom is None:
            return
        fov = np.asarray(self.phantom.fov, dtype=float)
        mouse_size = np.asarray(self.phantom.config.mouse_size_m, dtype=float)
        mouse_offset = np.asarray(self.phantom.config.mouse_offset_m, dtype=float)
        display_lower = np.minimum(-0.5 * fov, mouse_offset - 0.5 * mouse_size)
        display_upper = np.maximum(0.5 * fov, mouse_offset + 0.5 * mouse_size)
        self._display_extent_m = tuple(display_upper - display_lower)
        self._display_center_m = tuple(0.5 * (display_lower + display_upper))
        for widget in (self.anatomy_preview, self.combined_preview):
            widget.set_display_geometry(
                self.phantom.fov, self._display_extent_m, self._display_center_m
            )
            widget.refresh_anatomy_slices()

    def _anatomy_slice(self, resolution_combo, orientation, position_m, fast=False):
        """Return one displayed label slice at a physical slice position."""

        if self.phantom is None or self._display_extent_m is None:
            raise RuntimeError("anatomy slices need a previewed phantom")
        scale = 8 if resolution_combo.currentData() == "hd" and not fast else 1
        # Rasterising the HD outline slices dominates the live preview, but
        # they only depend on the geometry, not on the injection parameters.
        key = (
            int(orientation),
            int(scale),
            round(float(position_m), 9),
            tuple(int(n) for n in self.phantom.shape),
            tuple(float(v) for v in self._display_extent_m),
            tuple(float(v) for v in self._display_center_m),
            tuple(float(v) for v in self.phantom.config.mouse_size_m),
            tuple(float(v) for v in self.phantom.config.mouse_offset_m),
            bool(self.phantom.config.renal_pelvis_enabled),
        )
        cache = self._anatomy_slice_cache
        if key not in cache:
            if len(cache) >= 48:
                cache.pop(next(iter(cache)))
            cache[key] = self._rasterise_anatomy_slice(orientation, scale, position_m)
        return cache[key]

    def _rasterise_anatomy_slice(self, orientation, scale, position_m):
        normal = MouseSlicePreviewWidget._NORMAL_AXES[orientation]
        shape = [int(n) * int(scale) for n in self.phantom.shape]
        shape[normal] = 1
        center = list(self._display_center_m)
        center[normal] = float(position_m)
        labels, _, _ = build_reference_mouse_anatomy(
            tuple(shape),
            self._display_extent_m,
            grid_center_m=tuple(center),
            graph=self.phantom.vascular_graph,
            mouse_size_m=self.phantom.config.mouse_size_m,
            mouse_offset_m=self.phantom.config.mouse_offset_m,
            renal_pelvis=self.phantom.config.renal_pelvis_enabled,
        )
        return np.take(labels, 0, axis=normal).T

    def _absolute_shift_ppm(self, pool_name, voxel):
        """Return a pool's absolute chemical shift in one voxel."""

        phantom = self.phantom
        shift = phantom.spectral_reference_ppm + phantom.get_frequency_offset_ppm(
            pool_name
        )
        shift_map = (phantom.chemical_shift_maps_ppm or {}).get(pool_name)
        if shift_map is not None and voxel is not None:
            shift += float(shift_map[voxel])
        return shift

    def _perfusion_weight_at(self, voxel):
        """Return the configured perfusion weight of one voxel."""

        phantom = self.phantom
        config = phantom.config
        label = int(phantom.anatomy_labels[voxel])
        if label == 0 or label in URINARY_LUMEN_LABELS:
            return 0.0
        if phantom.arterial_mask[voxel] or phantom.venous_mask[voxel]:
            return config.vessel_perfusion_weight
        return {
            2: config.renal_cortex_perfusion_weight,
            3: config.renal_medulla_perfusion_weight,
            4: config.renal_cortex_perfusion_weight,
            5: config.renal_medulla_perfusion_weight,
            6: config.liver_perfusion_weight,
            8: config.heart_perfusion_weight,
            11: config.brain_perfusion_weight,
        }.get(label, config.background_perfusion_weight)

    def _hover_curves(self, voxel):
        phantom = self.phantom
        if voxel is None or phantom.pyruvate_inflow is None:
            return ()
        curves = self._hover_curve_cache.get(voxel)
        if curves is None:
            start, end = self._animation_bounds_s
            times = np.linspace(start, end, 240)
            values = phantom.preview_pool_curves_at(voxel, times)
            curves = tuple(
                (pool.name, times, np.asarray(values[pool.name], dtype=float), color)
                for pool, color in zip(phantom.pools, POOL_COLORS)
                if np.any(np.asarray(values[pool.name]) > 0)
            )
            if len(self._hover_curve_cache) >= 64:
                self._hover_curve_cache.pop(next(iter(self._hover_curve_cache)))
            self._hover_curve_cache[voxel] = curves
        return curves

    def _anatomy_hover_info(self, label, voxel):
        """Describe the tissue under the cursor for the anatomy hover pop-up."""

        phantom = self.phantom
        if phantom is None:
            return None
        names = phantom.tissue_label_names
        config = phantom.config
        lines = [f"<b>{html.escape(names.get(label, str(label)))}</b>"]
        if voxel is None:
            lines.append("<i>Outside the simulated FOV</i>")
            return {"text": "<br>".join(lines)}
        voxel_label = int(phantom.anatomy_labels[voxel])
        lines.append(
            f"Voxel {voxel}"
            + (
                f" · simulated as {html.escape(names.get(voxel_label, '?'))}"
                if voxel_label != label
                else ""
            )
        )
        if voxel_label == 0:
            return {"text": "<br>".join(lines)}
        details = []
        tissue_water = phantom.pyruvate_inflow is None
        if not tissue_water:
            details.append(f"pH {float(phantom.ph_map[voxel]):.2f}")
            if config.nephron_ph_active and voxel_label in (2, 3, 4, 5):
                for side, regions in phantom.nephron_regions().items():
                    for region, mask in regions.items():
                        if mask[voxel]:
                            details.append(
                                f"Nephron region: {region.replace('_', ' ')}"
                            )
                details.append(
                    f"Tubular fluid pH: proximal {config.proximal_tubule_ph:.2f}, "
                    f"distal/collecting {config.distal_tubule_ph:.2f}"
                )
            if phantom.chemical_shift_maps_ppm:
                shifts = ", ".join(
                    f"{pool.name.replace('Z-OMPD ', '')} "
                    f"{self._absolute_shift_ppm(pool.name, voxel):.2f}"
                    for pool in phantom.pools
                    if pool.name in phantom.chemical_shift_maps_ppm
                    and "C5" in pool.name
                )
                if shifts:
                    details.append(f"Shift (ppm): {shifts}")
        lumen = voxel_label in URINARY_LUMEN_LABELS
        if not lumen:
            details.append(f"Perfusion weight {self._perfusion_weight_at(voxel):.2f}")
            arrival = float(phantom.perfusion_arrival_time_s[voxel])
            if np.isfinite(arrival):
                details.append(f"Bolus arrival {arrival:.2f} s")
        if not tissue_water and phantom.kpl_map_s_inv is not None:
            kpl = float(np.asarray(phantom.kpl_map_s_inv)[voxel])
            kpa = float(np.asarray(phantom.kpa_map_s_inv)[voxel])
            if kpl > 0 or kpa > 0:
                details.append(f"kPL {kpl:.3g} s⁻¹ · kPA {kpa:.3g} s⁻¹")
        if voxel_label in (2, 3, 4, 5):
            details.append(
                f"Renal excretion (filtration) {config.renal_excretion_s_inv:.3g} s⁻¹"
                f" · tubular transit {config.renal_tubular_transit_s:.3g} s"
            )
        if voxel_label in (15, 16):
            details.append(f"Pelvis transit {config.renal_pelvis_transit_s:.3g} s")
        if voxel_label in (13, 14):
            details.append(f"Ureter transit {config.ureter_transit_s:.3g} s")
        if not lumen and not tissue_water:
            details.append(f"Tissue clearance {config.tissue_clearance_s_inv:.3g} s⁻¹")
        washout = getattr(phantom, "voxel_washout", None)
        if washout is not None:
            loss = float(np.asarray(washout.loss_map_s_inv)[voxel])
            if loss > 0:
                details.append(f"Local washout {loss:.3g} s⁻¹")
        curves = self._hover_curves(voxel)
        time_s = float(self.animation_time.value())
        unit = "PD" if tissue_water else "mM"
        if curves:
            now = sum(
                float(np.interp(time_s, times, values, left=0.0, right=0.0))
                for _, times, values, _ in curves
            )
            details.append(f"Total at {time_s:.1f} s: {now:.3g} {unit}")
        lines.extend(html.escape(line) for line in details)
        return {
            "text": "<br>".join(lines),
            "curves": curves,
            "time_s": time_s,
            "unit": unit,
        }

    def _update_curve_plots(self):
        if self.phantom is None:
            return
        self.source_curve_plot.clear()
        self.organ_curve_plot.clear()
        curve = self.phantom.bolus_inflow.rate_curve_s_inv
        source_times = np.asarray(curve.times_s, dtype=float)
        source_rate = np.asarray(curve.values, dtype=float)
        self.source_curve_plot.plot(
            source_times,
            source_rate,
            pen=pg.mkPen("#f4a261", width=2),
            fillLevel=0.0,
            brush=pg.mkBrush(244, 162, 97, 60),
        )
        time_start, time_end = self._animation_bounds_s
        times = np.linspace(time_start, time_end, 120)
        colors = {
            "Brain": "#e9c46a",
            "Heart": "#d62828",
            "Liver": "#2a9d8f",
            "Kidneys": "#e76f51",
            "Bladder": "#8ecae6",
        }
        for name, values in self.phantom.organ_bolus_curves(times).items():
            self.organ_curve_plot.plot(
                times,
                np.asarray(values, dtype=float) * 1e-3,
                pen=pg.mkPen(colors.get(name, "#cccccc"), width=2),
                name=name,
            )
        self.source_time_marker = pg.InfiniteLine(
            angle=90, movable=False, pen=pg.mkPen("w", width=1)
        )
        self.organ_time_marker = pg.InfiniteLine(
            angle=90, movable=False, pen=pg.mkPen("w", width=1)
        )
        self.source_curve_plot.addItem(self.source_time_marker)
        self.organ_curve_plot.addItem(self.organ_time_marker)

    def _animation_time_changed(self, value):
        if self.phantom is None:
            return
        self.phantom.preview_bolus_time_s = float(value)
        frame = self.phantom.injected_concentration_map(float(value))
        self.perfusion_preview.set_perfusion(frame)
        self.combined_preview.set_perfusion(frame)
        start, end = self._animation_bounds_s
        fraction = 0.0 if end <= start else (float(value) - start) / (end - start)
        slider_value = int(np.clip(round(1000.0 * fraction), 0, 1000))
        self.animation_slider.blockSignals(True)
        self.animation_slider.setValue(slider_value)
        self.animation_slider.blockSignals(False)
        self.perfusion_animation_time.blockSignals(True)
        self.perfusion_animation_time.setValue(float(value))
        self.perfusion_animation_time.blockSignals(False)
        self.perfusion_animation_slider.blockSignals(True)
        self.perfusion_animation_slider.setValue(slider_value)
        self.perfusion_animation_slider.blockSignals(False)
        if hasattr(self, "source_time_marker"):
            self.source_time_marker.setValue(float(value))
            self.organ_time_marker.setValue(float(value))
        if self.inspector.map_combo.currentText() in {
            "Bolus source",
            "Injected concentration",
        }:
            self.inspector._map_changed()
        self._update_voxel_spectrum(float(value))

    def _voxel_selected(self, voxel):
        if self.phantom is None:
            return
        self._selected_voxel = tuple(int(value) for value in voxel)
        self._prepare_voxel_spectrum()
        self._update_voxel_spectrum(self.animation_time.value())

    def _prepare_voxel_spectrum(self):
        if self.phantom is None or self._selected_voxel is None:
            self._voxel_pool_curves = None
            return
        start, end = self._animation_bounds_s
        step = min(
            self.phantom.config.perfusion_timestep_s,
            self.phantom.config.injection_duration_s / 128.0,
        )
        count = max(2, int(np.ceil((end - start) / step)) + 1)
        times = np.linspace(start, end, count)
        curves = self.phantom.preview_pool_curves_at(self._selected_voxel, times)
        self._voxel_pool_curves = (times, curves)

    def _update_voxel_spectrum(self, time_s):
        if (
            self.phantom is None
            or self._selected_voxel is None
            or getattr(self, "_voxel_pool_curves", None) is None
        ):
            return
        times, curves = self._voxel_pool_curves
        axis = np.linspace(
            self.phantom.spectral_window_center_ppm
            - 0.5 * self.phantom.spectral_bandwidth_ppm,
            self.phantom.spectral_window_center_ppm
            + 0.5 * self.phantom.spectral_bandwidth_ppm,
            max(1025, self.phantom.spectral_points),
        )
        total = np.zeros(axis.shape, dtype=float)
        components = []
        for pool, color in zip(self.phantom.pools, POOL_COLORS):
            amplitude = float(
                np.interp(float(time_s), times, curves[pool.name], left=0.0, right=0.0)
            )
            center = self._absolute_shift_ppm(pool.name, self._selected_voxel)
            larmor_hz = max(
                self.phantom.field_strength
                * abs(NUCLEUS_GAMMA_HZ_PER_T[self.phantom.nucleus]),
                np.finfo(float).eps,
            )
            half_width = max(
                0.5 * (1.0 / (np.pi * pool.t2_star)) / larmor_hz * 1e6,
                np.finfo(float).eps,
            )
            component = amplitude / (1.0 + ((axis - center) / half_width) ** 2)
            total += component
            components.append((pool.name, component, color, amplitude))
        self.voxel_spectrum_plot.clear()
        for name, component, color, amplitude in components:
            if amplitude > 0.0:
                self.voxel_spectrum_plot.plot(
                    axis,
                    component,
                    pen=pg.mkPen(color, width=1),
                    name=name,
                )
        self.voxel_spectrum_plot.plot(axis, total, pen=pg.mkPen("w", width=2))
        label_value = int(self.phantom.anatomy_labels[self._selected_voxel])
        tissue = self.phantom.tissue_label_names.get(label_value, "Unknown")
        unit = "PD" if self.phantom.pyruvate_inflow is None else "mM"
        concentrations = ", ".join(
            f"{name} {amplitude:.3g} {unit}"
            for name, _, _, amplitude in components
            if amplitude > 0.0 or unit == "mM"
        )
        self.voxel_spectrum_label.setText(
            f"Voxel {self._selected_voxel} · {tissue} · {concentrations}"
        )

    def _animation_slider_changed(self, value):
        start, end = self._animation_bounds_s
        self.animation_time.setValue(start + (end - start) * float(value) / 1000.0)

    def _play_toggled(self, playing):
        self.play_button.setText("Pause" if playing else "Play")
        self.perfusion_play_button.blockSignals(True)
        self.perfusion_play_button.setChecked(bool(playing))
        self.perfusion_play_button.setText("Pause" if playing else "Play")
        self.perfusion_play_button.blockSignals(False)
        if playing:
            self._animation_timer.start()
        else:
            self._animation_timer.stop()

    def _advance_animation(self):
        start, end = self._animation_bounds_s
        step = self.animation_speed.value() * self._animation_timer.interval() / 1000.0
        value = self.animation_time.value() + step
        if value > end:
            value = start
        self.animation_time.setValue(value)

    def closeEvent(self, event):
        self._animation_timer.stop()
        self._live_preview_timer.stop()
        super().closeEvent(event)

    def _accept(self):
        try:
            self.phantom = self._build_phantom()
        except Exception as exc:
            QMessageBox.critical(self, "Invalid mouse phantom", str(exc))
            return
        self.accept()

    def get_phantom(self) -> Optional[MousePerfusionPhantom]:
        return self.phantom
