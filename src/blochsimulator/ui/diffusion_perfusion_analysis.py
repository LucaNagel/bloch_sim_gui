"""Diffusion (ADC/DTI/IVIM) and FAIR ASL analysis of a finished sequence run.

The computation lives in :func:`analyze_diffusion_perfusion` so tests and the
agent API can call it without a GUI; :class:`DiffusionPerfusionAnalysisView`
shows scalar/RGB parameter maps, configurable ASL quantification constants, and
a region table comparing measured values against ground-truth phantom regions
(from either :class:`~blochsimulator.motion_phantoms.MotionPhantom` or any
:class:`~blochsimulator.phantom_design.PhantomDesign`).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Mapping, Optional, Tuple

import numpy as np
import pyqtgraph as pg
from PyQt5.QtCore import Qt
from PyQt5.QtWidgets import (
    QComboBox,
    QDoubleSpinBox,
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
    """One parameter map on the image grid ``[y, x]`` (or ``[y, x, 3]`` for RGB)."""

    name: str
    values: np.ndarray
    unit: str
    levels: Optional[tuple] = None
    is_rgb: bool = False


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


def fit_ivim(
    images: np.ndarray,
    b_values_s_per_mm2: np.ndarray,
    *,
    mask: Optional[np.ndarray] = None,
    high_b_threshold: float = 200.0,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Segmented bi-exponential IVIM fit returning ``(D_mm2_s, f, Dstar_mm2_s)``.

    Stage 1 fits ``ln(S) = ln(S_int) - b * D`` on ``b >= high_b_threshold`` to
    obtain true tissue diffusivity ``D`` and ``f = clip(1 - S_int / S0, 0, 1)``.
    Stage 2 fits the low-b vascular residual ``(S/S0 - (1-f) exp(-bD)) / f``
    for the pseudo-diffusivity ``D*``.
    """
    mag = np.abs(np.asarray(images, dtype=float))
    b = np.asarray(b_values_s_per_mm2, dtype=float).ravel()
    if mag.shape[0] != b.size:
        raise ValueError("images and b_values must have equal first dimension")
    img_shape = mag.shape[1:]
    if mask is None:
        mask = np.ones(img_shape, dtype=bool)
    else:
        mask = np.asarray(mask, dtype=bool)

    zero_sel = np.isclose(b, float(np.min(b)))
    s0 = np.mean(mag[zero_sel], axis=0)
    high_sel = b >= float(high_b_threshold)
    low_sel = (b > float(np.min(b))) & (b < float(high_b_threshold))

    d_map = np.full(img_shape, np.nan, dtype=float)
    f_map = np.full(img_shape, np.nan, dtype=float)
    dstar_map = np.full(img_shape, np.nan, dtype=float)

    if np.unique(b[high_sel]).size < 2 or not np.any(low_sel):
        return d_map, f_map, dstar_map

    b_high = b[high_sel]
    x_high = np.column_stack((np.ones_like(b_high), -b_high))
    pinv_high = np.linalg.pinv(x_high)

    valid = mask & (s0 > 0.0)
    ys, xs = np.nonzero(valid)
    if ys.size == 0:
        return d_map, f_map, dstar_map

    s_high = mag[high_sel][:, ys, xs]
    ok_high = np.all(s_high > 0.0, axis=0)
    if not np.any(ok_high):
        return d_map, f_map, dstar_map

    ys = ys[ok_high]
    xs = xs[ok_high]
    s_high = s_high[:, ok_high]
    s0_v = s0[ys, xs]

    coeffs = pinv_high @ np.log(s_high)
    s_int = np.exp(coeffs[0])
    d_est = np.clip(coeffs[1], 0.0, 20e-3)
    f_est = np.clip(1.0 - s_int / np.maximum(s0_v, 1e-30), 0.0, 0.99)

    d_map[ys, xs] = d_est
    f_map[ys, xs] = f_est

    # Stage 2: estimate D* from low-b residuals where f > 1%.
    b_low = b[low_sel]
    s_low = mag[low_sel][:, ys, xs] / np.maximum(s0_v[None, :], 1e-30)
    tissue_pred = (1.0 - f_est[None, :]) * np.exp(-b_low[:, None] * d_est[None, :])
    perf_resid = (s_low - tissue_pred) / np.maximum(f_est[None, :], 1e-6)
    with np.errstate(divide="ignore", invalid="ignore"):
        log_resid = np.where(
            perf_resid > 1e-3,
            -np.log(np.clip(perf_resid, 1e-3, 1.0)) / b_low[:, None],
            np.nan,
        )
    dstar_est = np.nanmedian(log_resid, axis=0)
    dstar_est = np.where(
        (f_est > 0.01) & np.isfinite(dstar_est),
        np.clip(dstar_est, d_est, 200e-3),
        np.nan,
    )
    dstar_map[ys, xs] = dstar_est
    return d_map, f_map, dstar_map


def _resolve_region_source(motion_phantom=None, phantom=None):
    """Return ``(base_phantom, list_of_(name, mask, properties))``."""
    if motion_phantom is not None:
        return (
            motion_phantom.phantom,
            [
                (r.name, np.asarray(r.mask, dtype=bool), dict(r.properties))
                for r in motion_phantom.regions
            ],
        )
    if phantom is None:
        return None, []
    meta = getattr(phantom, "metadata", None)
    if isinstance(meta, dict) and isinstance(meta.get("phantom_design"), dict):
        try:
            from ..phantom_design import PhantomDesign

            design = PhantomDesign.from_dict(
                meta["phantom_design"],
                legacy_field_strength_t=float(getattr(phantom, "field_strength", 3.0)),
                legacy_nucleus=str(getattr(phantom, "nucleus", "H1")),
            )
            regions = [
                (r["name"], np.asarray(r["mask"], dtype=bool), dict(r["properties"]))
                for r in design.shape_regions()
            ]
            return phantom, regions
        except Exception:
            pass
    return phantom, []


def _region_masks_on_image(
    result, motion_phantom, definitions, image_shape, phantom=None
):
    """Resample each region mask (nearest voxel) onto the image grid ``[y, x]``.

    Masks are eroded by one image pixel where that leaves pixels, so the
    region means avoid partial-volume edges.
    """
    base_phantom, raw_regions = _resolve_region_source(motion_phantom, phantom)
    if base_phantom is None or not raw_regions:
        return []
    shape = tuple(int(n) for n in base_phantom.shape)
    fov = tuple(float(f) for f in base_phantom.fov)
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
    for name, mask_arr, props in raw_regions:
        mask = np.asarray(mask_arr, dtype=bool)
        if mask.ndim == 3:
            mask = mask[..., z_index if z_index is not None else 0]
        on_image = mask[cols, rows] & inside
        if not np.any(on_image):
            continue
        eroded = binary_erosion(on_image)
        masks.append((name, props, eroded if eroded.any() else on_image))
    return masks


def _region_mean(values, mask):
    selected = np.asarray(values)[mask]
    selected = selected[np.isfinite(selected)]
    return float(np.mean(selected)) if selected.size else float("nan")


def _signal_mask(reference, fraction=0.1):
    magnitude = np.abs(reference)
    peak = float(np.max(magnitude)) if magnitude.size else 0.0
    return magnitude > fraction * peak


def _analyze_diffusion(result, definitions, motion_phantom, phantom=None):
    b_values, directions = diffusion_schedule_from_definitions(definitions)
    images = _reconstructed_images(result)
    if images.shape[0] != b_values.size:
        raise ValueError(
            f"{images.shape[0]} images for {b_values.size} b-values in the sequence"
        )
    unique_b = np.unique(np.round(b_values, 3))
    if unique_b.size < 2:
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
        fa = dti.fractional_anisotropy
        pdir = np.abs(dti.principal_direction)
        dec_rgb = np.clip(np.nan_to_num(pdir * fa[..., None], nan=0.0), 0.0, 1.0)
        maps.append(
            AnalysisMap(
                "Mean diffusivity",
                dti.mean_diffusivity_mm2_s * 1e3,
                "10⁻³ mm²/s",
                (0.0, 3.0),
            )
        )
        maps.append(AnalysisMap("Fractional anisotropy", fa, "", (0.0, 1.0)))
        maps.append(
            AnalysisMap("DEC-FA (R=x G=y B=z)", dec_rgb, "", (0.0, 1.0), is_rgb=True)
        )
        columns += ["MD measured", "FA measured", "FA expected", "λ₁", "λ₂", "λ₃"]
        note = "Trace ADC and diffusion tensor fit (b = 0 plus ≥ 6 directions)."

    # Check if b-value schedule supports segmented IVIM fit (>=4 unique b with low & high b).
    ivim_result = None
    low_b = unique_b[(unique_b > unique_b.min()) & (unique_b < 200.0)]
    high_b = unique_b[unique_b >= 200.0]
    if unique_b.size >= 4 and low_b.size >= 1 and high_b.size >= 2:
        d_ivim, f_ivim, dstar_ivim = fit_ivim(images, b_values, mask=mask)
        ivim_result = (d_ivim, f_ivim, dstar_ivim)
        maps.append(AnalysisMap("IVIM D", d_ivim * 1e3, "10⁻³ mm²/s", (0.0, 3.0)))
        maps.append(AnalysisMap("IVIM f", f_ivim * 100.0, "%", (0.0, 50.0)))
        maps.append(AnalysisMap("IVIM D*", dstar_ivim * 1e3, "10⁻³ mm²/s", (0.0, 40.0)))
        columns += ["IVIM f (%)", "IVIM f expected (%)", "IVIM D*"]
        note += " Segmented bi-exponential IVIM fit included."

    rows = []
    for name, properties, region_mask in _region_masks_on_image(
        result, motion_phantom, definitions, adc.shape, phantom=phantom
    ):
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
            values["λ₁"] = (
                _region_mean(dti.eigenvalues_mm2_s[..., 0], region_mask) * 1e3
            )
            values["λ₂"] = (
                _region_mean(dti.eigenvalues_mm2_s[..., 1], region_mask) * 1e3
            )
            values["λ₃"] = (
                _region_mean(dti.eigenvalues_mm2_s[..., 2], region_mask) * 1e3
            )
        if ivim_result is not None:
            _, f_ivim, dstar_ivim = ivim_result
            values["IVIM f (%)"] = _region_mean(f_ivim, region_mask) * 100.0
            values["IVIM f expected (%)"] = (
                float(properties.get("ivim_fraction", np.nan)) * 100.0
            )
            values["IVIM D*"] = _region_mean(dstar_ivim, region_mask) * 1e3
        rows.append((name, values))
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


def _analyze_asl(
    result,
    definitions,
    motion_phantom,
    phantom=None,
    *,
    blood_t1_s: float = 1.65,
    partition_coefficient: float = 0.9,
    inversion_efficiency: float = 0.95,
):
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
                fair_perfusion_ml_100g_min(
                    relative,
                    inversion_time_s=inversion_time_s,
                    blood_t1_s=float(blood_t1_s),
                    partition_coefficient_ml_g=float(partition_coefficient),
                    inversion_efficiency=float(inversion_efficiency),
                ),
                np.nan,
            )
            maps.insert(1, AnalysisMap("Perfusion (FAIR)", perfusion, "ml/100 g/min"))
        columns = ["ΔM/M0 measured", "ΔM/M0 expected", "Perfusion"]
        note = (
            f"ΔM = mean(control) − mean(label); ΔM/M0 in %. Perfusion from the "
            f"single-TI FAIR model (blood T1 {blood_t1_s:.2f} s, "
            f"λ {partition_coefficient:.2f} ml/g, α {inversion_efficiency:.2f}); "
            "expected ΔM/M0 is the plug-flow value of the phantom."
        )
    else:
        relative = None
        note = "No M0 image in the sequence: ΔM only, no quantification."
    slice_thickness = float(lowered.get("slicethickness", np.nan))
    slab_factor = float(lowered.get("inversionslabfactor", np.nan))
    rows = []
    for name, properties, region_mask in _region_masks_on_image(
        result, motion_phantom, definitions, difference.delta_m.shape, phantom=phantom
    ):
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
                        fluid_t1_s=float(blood_t1_s),
                    )
                )
            if perfusion is not None:
                values["Perfusion"] = _region_mean(perfusion, region_mask)
        else:
            values["ΔM/M0 measured"] = float("nan")
        rows.append((name, values))
    return DiffusionPerfusionAnalysis(ASL_KIND, maps, tuple(columns), rows, note)


def analyze_diffusion_perfusion(
    result,
    definitions,
    motion_phantom=None,
    *,
    phantom=None,
    blood_t1_s: float = 1.65,
    partition_coefficient: float = 0.9,
    inversion_efficiency: float = 0.95,
):
    """Return the ADC/DTI/IVIM or FAIR ASL analysis of ``result``, or ``None``."""
    kind = analysis_kind(definitions)
    if kind == DWI_KIND:
        return _analyze_diffusion(result, definitions, motion_phantom, phantom=phantom)
    if kind == ASL_KIND:
        return _analyze_asl(
            result,
            definitions,
            motion_phantom,
            phantom=phantom,
            blood_t1_s=blood_t1_s,
            partition_coefficient=partition_coefficient,
            inversion_efficiency=inversion_efficiency,
        )
    return None


class DiffusionPerfusionAnalysisView(QWidget):
    """Parameter maps, FAIR parameter bar and region table of a DWI or ASL run."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.analysis: Optional[DiffusionPerfusionAnalysis] = None
        self._last_run_context = None  # (result, definitions, motion_phantom, phantom)
        layout = QVBoxLayout(self)

        row = QHBoxLayout()
        row.addWidget(QLabel("Map"))
        self.map_combo = QComboBox()
        self.map_combo.setObjectName("diffusion_perfusion_map_selector")
        self.map_combo.currentIndexChanged.connect(self._show_selected_map)
        row.addWidget(self.map_combo, 1)
        layout.addLayout(row)

        # Inline FAIR quantification parameter bar (visible for ASL runs).
        self.asl_params_bar = QWidget()
        asl_row = QHBoxLayout(self.asl_params_bar)
        asl_row.setContentsMargins(0, 0, 0, 0)
        self.asl_blood_t1_ms = QDoubleSpinBox()
        self.asl_blood_t1_ms.setRange(100.0, 10000.0)
        self.asl_blood_t1_ms.setDecimals(0)
        self.asl_blood_t1_ms.setSingleStep(50.0)
        self.asl_blood_t1_ms.setValue(1650.0)
        self.asl_blood_t1_ms.setSuffix(" ms")
        self.asl_blood_t1_ms.setKeyboardTracking(False)
        self.asl_lambda_spin = QDoubleSpinBox()
        self.asl_lambda_spin.setRange(0.1, 2.0)
        self.asl_lambda_spin.setDecimals(2)
        self.asl_lambda_spin.setSingleStep(0.05)
        self.asl_lambda_spin.setValue(0.90)
        self.asl_lambda_spin.setSuffix(" ml/g")
        self.asl_lambda_spin.setKeyboardTracking(False)
        self.asl_alpha_spin = QDoubleSpinBox()
        self.asl_alpha_spin.setRange(0.1, 1.0)
        self.asl_alpha_spin.setDecimals(2)
        self.asl_alpha_spin.setSingleStep(0.05)
        self.asl_alpha_spin.setValue(0.95)
        self.asl_alpha_spin.setKeyboardTracking(False)
        for lbl, w in (
            ("Blood T1", self.asl_blood_t1_ms),
            ("λ", self.asl_lambda_spin),
            ("α", self.asl_alpha_spin),
        ):
            asl_row.addWidget(QLabel(lbl))
            asl_row.addWidget(w)
            w.valueChanged.connect(self._recompute_asl_quantification)
        asl_row.addStretch(1)
        self.asl_params_bar.hide()
        layout.addWidget(self.asl_params_bar)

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
            "Run a Diffusion SE-EPI or FAIR ASL sequence to see ADC/FA/DEC-FA/IVIM "
            "or ΔM/M0 and perfusion maps here."
        )

    def clear(self, message: str = "") -> None:
        self.analysis = None
        self._last_run_context = None
        self.asl_params_bar.hide()
        self.map_combo.blockSignals(True)
        self.map_combo.clear()
        self.map_combo.blockSignals(False)
        self.map_combo.setEnabled(False)
        self.image_item.clear()
        self.table.clear()
        self.table.setRowCount(0)
        self.table.setColumnCount(0)
        self.info.setText(message)

    def set_run_context(
        self, result, definitions, motion_phantom=None, phantom=None
    ) -> None:
        self._last_run_context = (result, definitions, motion_phantom, phantom)

    def set_analysis(self, analysis: DiffusionPerfusionAnalysis) -> None:
        self.analysis = analysis
        self.asl_params_bar.setVisible(analysis.kind == ASL_KIND)
        current_name = self.map_combo.currentText()
        self.map_combo.blockSignals(True)
        self.map_combo.clear()
        for item in analysis.maps:
            label = f"{item.name} ({item.unit})" if item.unit else item.name
            self.map_combo.addItem(label)
        idx = self.map_combo.findText(current_name)
        if idx >= 0:
            self.map_combo.setCurrentIndex(idx)
        self.map_combo.blockSignals(False)
        self.map_combo.setEnabled(bool(analysis.maps))
        self._fill_table(analysis)
        self.info.setText(analysis.note)
        self._show_selected_map()

    def _recompute_asl_quantification(self, *_args) -> None:
        if self._last_run_context is None:
            return
        result, definitions, motion_phantom, phantom = self._last_run_context
        if analysis_kind(definitions) != ASL_KIND:
            return
        try:
            updated = analyze_diffusion_perfusion(
                result,
                definitions,
                motion_phantom,
                phantom=phantom,
                blood_t1_s=self.asl_blood_t1_ms.value() * 1e-3,
                partition_coefficient=self.asl_lambda_spin.value(),
                inversion_efficiency=self.asl_alpha_spin.value(),
            )
        except Exception:
            return
        if updated is not None:
            self.set_analysis(updated)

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
        if item.is_rgb and values.ndim == 3 and values.shape[-1] == 3:
            rgb = np.clip(np.nan_to_num(values, nan=0.0), 0.0, 1.0)
            # Transpose spatial axes [y, x, 3] -> [x, y, 3] for ImageItem.
            self.image_item.setImage(
                np.transpose(rgb, (1, 0, 2)), autoLevels=False, levels=(0.0, 1.0)
            )
            self.colorbar.hide()
            self.plot.setTitle(self.map_combo.currentText())
            return
        self.colorbar.show()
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
