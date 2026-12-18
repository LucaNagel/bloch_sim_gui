"""Diffusion (ADC/DTI) and FAIR ASL analysis of a finished sequence run.

The computation lives in :func:`analyze_diffusion_perfusion` so tests can
check it without a GUI; :class:`DiffusionPerfusionAnalysisView` shows the
maps and a region table next to the values the motion phantom was built with.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Mapping, Optional

import numpy as np
import pyqtgraph as pg
from PyQt5.QtCore import Qt
from PyQt5.QtWidgets import (
    QComboBox,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QSplitter,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)
from scipy.ndimage import binary_erosion

from ..sequence.asl import (
    asl_difference,
    asl_image_types_from_definitions,
    fair_perfusion_ml_100g_min,
)
from ..sequence.diffusion_epi import (
    diffusion_schedule_from_definitions,
    fit_adc,
    fit_dti,
)
from .widgets import IMAGE_CANVAS_BACKGROUND, style_image_item

DWI_KIND = "diffusion"
ASL_KIND = "asl"
# Below this TR, residual magnetization from the previous image biases the ADC.
SHORT_DWI_TR_S = 1.0


@dataclass(frozen=True)
class AnalysisMap:
    """One parameter map on the image grid ``[y, x]`` in display units."""

    name: str
    values: np.ndarray
    unit: str
    levels: Optional[tuple] = None


@dataclass
class DiffusionPerfusionAnalysis:
    kind: str
    maps: list
    columns: tuple
    rows: list = field(default_factory=list)  # (region, {column: value})
    note: str = ""


def _lowered(definitions: Mapping) -> dict:
    return {str(k).lower(): v for k, v in dict(definitions or {}).items()}


def analysis_kind(definitions: Mapping) -> Optional[str]:
    """Return which analysis a sequence supports, from its definitions."""
    lowered = _lowered(definitions)
    if "diffusionbvalues" in lowered:
        return DWI_KIND
    if "aslimagetypes" in lowered:
        return ASL_KIND
    return None


def _reconstructed_images(result) -> np.ndarray:
    frames = getattr(result, "cartesian_acquisition_frames", None)
    if frames is None:
        raise ValueError("the result has no 2D Cartesian frames to reconstruct")
    return np.array([frames.reconstruct(result, k) for k in range(frames.num_frames)])


def _region_masks_on_image(result, motion_phantom, definitions, image_shape):
    """Resample each region mask (nearest voxel) onto the image grid ``[y, x]``.

    Masks are eroded by one image pixel where that leaves pixels, so the
    region means avoid partial-volume edges.
    """
    if motion_phantom is None:
        return []
    phantom = motion_phantom.phantom
    shape = tuple(int(n) for n in phantom.shape)
    fov = tuple(float(f) for f in phantom.fov)
    frames = result.cartesian_acquisition_frames
    acquisition = frames.acquisitions[0]
    read_fov, phase_fov = (float(v) for v in acquisition.fov_m)
    centre_x, centre_y = (float(v) for v in acquisition.center_m)
    n_y, n_x = image_shape
    image_x = centre_x + (np.arange(n_x) - (n_x - 1) / 2.0) * read_fov / n_x
    image_y = centre_y + (np.arange(n_y) - (n_y - 1) / 2.0) * phase_fov / n_y

    def voxel_index(positions, n, extent):
        index = np.floor(positions / extent * n + n / 2.0).astype(int)
        return index, (index >= 0) & (index < n)

    ix, valid_x = voxel_index(image_x, shape[0], fov[0])
    iy, valid_y = voxel_index(image_y, shape[1], fov[1])
    z_index = None
    if len(shape) == 3 and shape[2] > 1:
        lowered = _lowered(definitions)
        positions = np.atleast_1d(lowered.get("slicepositions", [0.0]))
        slice_z = float(positions[0]) if positions.size else 0.0
        z_axis = (np.arange(shape[2]) - (shape[2] - 1) / 2.0) * fov[2] / shape[2]
        z_index = int(np.argmin(np.abs(z_axis - slice_z)))
    inside = valid_y[:, None] & valid_x[None, :]
    rows, cols = np.meshgrid(
        np.clip(iy, 0, shape[1] - 1), np.clip(ix, 0, shape[0] - 1), indexing="ij"
    )
    masks = []
    for region in motion_phantom.regions:
        mask = np.asarray(region.mask, dtype=bool)
        if mask.ndim == 3:
            mask = mask[..., z_index if z_index is not None else 0]
        on_image = mask[cols, rows] & inside
        eroded = binary_erosion(on_image)
        masks.append((region, eroded if eroded.any() else on_image))
    return masks


def _region_mean(values, mask):
    selected = np.asarray(values)[mask]
    selected = selected[np.isfinite(selected)]
    return float(np.mean(selected)) if selected.size else float("nan")


def _signal_mask(reference, fraction=0.1):
    magnitude = np.abs(reference)
    peak = float(np.max(magnitude)) if magnitude.size else 0.0
    return magnitude > fraction * peak


def _analyze_diffusion(result, definitions, motion_phantom):
    b_values, directions = diffusion_schedule_from_definitions(definitions)
    images = _reconstructed_images(result)
    if images.shape[0] != b_values.size:
        raise ValueError(
            f"{images.shape[0]} images for {b_values.size} b-values in the sequence"
        )
    if np.unique(b_values).size < 2:
        raise ValueError("an ADC fit needs at least two different b-values")
    zero_b = np.isclose(b_values, b_values.min())
    mask = _signal_mask(np.abs(images[zero_b]).mean(axis=0))
    adc, _ = fit_adc(images, b_values, mask=mask)
    maps = [AnalysisMap("ADC", adc * 1e3, "10⁻³ mm²/s", (0.0, 3.0))]
    columns = ["ADC measured", "ADC expected"]
    dti = None
    diffusion_weighted = b_values > b_values.min()
    unique_dirs = np.unique(np.round(directions[diffusion_weighted], 6), axis=0)
    note = "Trace ADC from a log-linear fit over all b-values."
    if unique_dirs.shape[0] >= 6:
        dti = fit_dti(images, b_values, directions, mask=mask)
        maps.append(
            AnalysisMap(
                "Mean diffusivity",
                dti.mean_diffusivity_mm2_s * 1e3,
                "10⁻³ mm²/s",
                (0.0, 3.0),
            )
        )
        maps.append(
            AnalysisMap("Fractional anisotropy", dti.fractional_anisotropy, "", (0, 1))
        )
        columns += ["MD measured", "FA measured", "FA expected"]
        note = "Trace ADC and diffusion tensor fit (b = 0 plus ≥ 6 directions)."
    rows = []
    for region, region_mask in _region_masks_on_image(
        result, motion_phantom, definitions, adc.shape
    ):
        properties = region.properties
        values = {
            "ADC measured": _region_mean(adc, region_mask) * 1e3,
            "ADC expected": float(properties.get("adc_mm2_s", np.nan)) * 1e3,
        }
        if dti is not None:
            values["MD measured"] = (
                _region_mean(dti.mean_diffusivity_mm2_s, region_mask) * 1e3
            )
            values["FA measured"] = _region_mean(dti.fractional_anisotropy, region_mask)
            values["FA expected"] = float(properties.get("fractional_anisotropy", 0.0))
        rows.append((region.name, values))
    if rows:
        note += " Diffusivities in 10⁻³ mm²/s."
    repetition_time_s = float(_lowered(definitions).get("repetitiontime", np.inf))
    if repetition_time_s < SHORT_DWI_TR_S:
        note += (
            f" TR {repetition_time_s * 1e3:.0f} ms is short: magnetization left "
            "over from the previous image differs between b-values and biases "
            "the ADC (low-ADC regions read too low). Use TR ≳ 2 s."
        )
    return DiffusionPerfusionAnalysis(DWI_KIND, maps, tuple(columns), rows, note)


def _analyze_asl(result, definitions, motion_phantom):
    from ..motion_phantoms import expected_fair_delta_m

    types = asl_image_types_from_definitions(definitions)
    images = _reconstructed_images(result)
    difference = asl_difference(images, types)
    lowered = _lowered(definitions)
    inversion_time_s = float(lowered.get("inversiontime", np.nan))
    maps = [AnalysisMap("ΔM", difference.delta_m, "a.u.")]
    columns = ["ΔM/M0 measured"]
    perfusion = None
    if difference.relative is not None:
        reference = difference.m0
        mask = _signal_mask(reference)
        relative = np.where(mask, difference.relative, np.nan)
        maps.insert(0, AnalysisMap("ΔM/M0", relative * 100.0, "%"))
        if np.isfinite(inversion_time_s):
            perfusion = np.where(
                mask,
                fair_perfusion_ml_100g_min(relative, inversion_time_s=inversion_time_s),
                np.nan,
            )
            maps.insert(1, AnalysisMap("Perfusion (FAIR)", perfusion, "ml/100 g/min"))
        columns = ["ΔM/M0 measured", "ΔM/M0 expected", "Perfusion"]
        note = (
            "ΔM = mean(control) − mean(label); ΔM/M0 in %. Perfusion from the "
            "single-TI FAIR model (blood T1 1.65 s, λ 0.9 ml/g, α 0.95); the "
            "expected ΔM/M0 is the plug-flow value of the phantom."
        )
    else:
        relative = None
        note = "No M0 image in the sequence: ΔM only, no quantification."
    slice_thickness = float(lowered.get("slicethickness", np.nan))
    slab_factor = float(lowered.get("inversionslabfactor", np.nan))
    rows = []
    for region, region_mask in _region_masks_on_image(
        result, motion_phantom, definitions, difference.delta_m.shape
    ):
        properties = region.properties
        values = {}
        if relative is not None:
            values["ΔM/M0 measured"] = _region_mean(relative, region_mask) * 100.0
            velocity = properties.get("pore_velocity_m_s")
            fraction = properties.get("fluid_fraction")
            if (
                velocity is not None
                and fraction is not None
                and np.isfinite([inversion_time_s, slice_thickness, slab_factor]).all()
            ):
                values["ΔM/M0 expected"] = 100.0 * float(
                    expected_fair_delta_m(
                        fraction,
                        pore_velocity_m_s=velocity,
                        inversion_time_s=inversion_time_s,
                        slice_thickness_m=slice_thickness,
                        slab_thickness_m=slab_factor * slice_thickness,
                    )
                )
            if perfusion is not None:
                values["Perfusion"] = _region_mean(perfusion, region_mask)
        else:
            values["ΔM/M0 measured"] = float("nan")
        rows.append((region.name, values))
    return DiffusionPerfusionAnalysis(ASL_KIND, maps, tuple(columns), rows, note)


def analyze_diffusion_perfusion(result, definitions, motion_phantom=None):
    """Return the ADC/DTI or FAIR analysis of ``result``, or ``None``."""
    kind = analysis_kind(definitions)
    if kind == DWI_KIND:
        return _analyze_diffusion(result, definitions, motion_phantom)
    if kind == ASL_KIND:
        return _analyze_asl(result, definitions, motion_phantom)
    return None


class DiffusionPerfusionAnalysisView(QWidget):
    """Parameter maps and region table of a diffusion or ASL run."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.analysis: Optional[DiffusionPerfusionAnalysis] = None
        layout = QVBoxLayout(self)
        row = QHBoxLayout()
        row.addWidget(QLabel("Map"))
        self.map_combo = QComboBox()
        self.map_combo.setObjectName("diffusion_perfusion_map_selector")
        self.map_combo.currentIndexChanged.connect(self._show_selected_map)
        row.addWidget(self.map_combo, 1)
        layout.addLayout(row)

        splitter = QSplitter(Qt.Horizontal)
        image_panel = QWidget()
        image_layout = QVBoxLayout(image_panel)
        image_layout.setContentsMargins(0, 0, 0, 0)
        self.plot = pg.PlotWidget()
        self.plot.setBackground(IMAGE_CANVAS_BACKGROUND)
        self.plot.setAspectLocked(True)
        self.plot.setLabel("bottom", "x index")
        self.plot.setLabel("left", "y index")
        self.image_item = pg.ImageItem()
        style_image_item(self.image_item)
        self.plot.addItem(self.image_item)
        self.colorbar = pg.ColorBarItem(
            values=(0.0, 1.0), colorMap=pg.colormap.get("viridis"), interactive=False
        )
        self.colorbar.setImageItem(self.image_item, insert_in=self.plot.getPlotItem())
        image_layout.addWidget(self.plot, 1)
        splitter.addWidget(image_panel)

        self.table = QTableWidget(0, 0)
        self.table.setObjectName("diffusion_perfusion_region_table")
        self.table.setEditTriggers(QTableWidget.NoEditTriggers)
        self.table.verticalHeader().setVisible(False)
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeToContents)
        splitter.addWidget(self.table)
        splitter.setSizes([3, 2])
        layout.addWidget(splitter, 1)

        self.info = QLabel()
        self.info.setWordWrap(True)
        layout.addWidget(self.info)
        self.clear(
            "Run a Diffusion SE-EPI or FAIR ASL sequence to see ADC/FA or "
            "ΔM/M0 and perfusion maps here."
        )

    def clear(self, message: str = "") -> None:
        self.analysis = None
        self.map_combo.blockSignals(True)
        self.map_combo.clear()
        self.map_combo.blockSignals(False)
        self.map_combo.setEnabled(False)
        self.image_item.clear()
        self.table.clear()
        self.table.setRowCount(0)
        self.table.setColumnCount(0)
        self.info.setText(message)

    def set_analysis(self, analysis: DiffusionPerfusionAnalysis) -> None:
        self.analysis = analysis
        self.map_combo.blockSignals(True)
        self.map_combo.clear()
        for item in analysis.maps:
            label = f"{item.name} ({item.unit})" if item.unit else item.name
            self.map_combo.addItem(label)
        self.map_combo.blockSignals(False)
        self.map_combo.setEnabled(bool(analysis.maps))
        self._fill_table(analysis)
        self.info.setText(analysis.note)
        self._show_selected_map()

    def _fill_table(self, analysis):
        columns = ("Region",) + tuple(analysis.columns)
        self.table.clear()
        self.table.setColumnCount(len(columns))
        self.table.setHorizontalHeaderLabels(columns)
        self.table.setRowCount(len(analysis.rows))
        for row, (name, values) in enumerate(analysis.rows):
            self.table.setItem(row, 0, QTableWidgetItem(name))
            for column, key in enumerate(analysis.columns, start=1):
                value = values.get(key)
                text = (
                    "—" if value is None or not np.isfinite(value) else f"{value:.3g}"
                )
                item = QTableWidgetItem(text)
                item.setTextAlignment(Qt.AlignRight | Qt.AlignVCenter)
                self.table.setItem(row, column, item)

    def _show_selected_map(self):
        if self.analysis is None or not self.analysis.maps:
            return
        index = max(0, self.map_combo.currentIndex())
        item = self.analysis.maps[index]
        values = np.asarray(item.values, dtype=float)
        finite = values[np.isfinite(values)]
        if item.levels is not None:
            levels = item.levels
        elif finite.size:
            low, high = np.percentile(finite, (1.0, 99.0))
            levels = (float(low), float(high) if high > low else float(low) + 1.0)
        else:
            levels = (0.0, 1.0)
        # ImageItem draws [x, y]; maps are [y, x].
        self.image_item.setImage(
            np.nan_to_num(values, nan=levels[0]).T, autoLevels=False
        )
        self.colorbar.setLevels(levels)
        self.plot.setTitle(self.map_combo.currentText())
