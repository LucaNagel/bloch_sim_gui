"""Diffusion and Perfusion/Flow/DCE editor tabs for SpectralPhantomDesignerDialog."""

from __future__ import annotations

from typing import Optional

import numpy as np
import pyqtgraph as pg
from PyQt5.QtCore import Qt, pyqtSignal
from PyQt5.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QScrollArea,
    QSplitter,
    QVBoxLayout,
    QWidget,
)

from ..motion import BOUNDARY_MODE_TO_CODE
from ..phantom_design import (
    DCE_CONTRAST_AGENTS,
    PhantomDesign,
    ShapeDceDefinition,
    ShapeDefinition,
    ShapeDiffusionDefinition,
    ShapeFlowDefinition,
)
from .widgets import IMAGE_CANVAS_BACKGROUND, style_image_item

DIFFUSION_ADC_PRESETS = (
    ("Custom", None),
    ("Free water (20 °C) — 2.0", 2.0),
    ("Free water (37 °C) — 3.0", 3.0),
    ("Brain parenchyma — 0.8", 0.8),
    ("Kidney / liver — 1.4", 1.4),
    ("Tumor (restricted) — 1.1", 1.1),
    ("PVP 10% vial — 1.5", 1.5),
    ("PVP 40% vial — 0.6", 0.6),
    ("PVP 60% vial — 0.3", 0.3),
)


def _spin(
    minimum: float,
    maximum: float,
    value: float,
    *,
    decimals: int = 3,
    step: float = 0.1,
    suffix: str = "",
) -> QDoubleSpinBox:
    box = QDoubleSpinBox()
    box.setRange(minimum, maximum)
    box.setDecimals(decimals)
    box.setSingleStep(step)
    box.setValue(value)
    if suffix:
        box.setSuffix(suffix)
    box.setKeyboardTracking(False)
    return box


def _wrap_scroll(widget: QWidget) -> QScrollArea:
    area = QScrollArea()
    area.setWidgetResizable(True)
    area.setFrameShape(QScrollArea.NoFrame)
    area.setWidget(widget)
    return area


def _preview_design(design: PhantomDesign, max_xy: int = 64) -> PhantomDesign:
    """Return a light copy capped in matrix size for snappy 2D slice previews."""
    nx, ny, nz = (int(v) for v in design.simulation_shape)
    if max(nx, ny) <= max_xy and nz <= 32:
        return design
    scale = min(1.0, float(max_xy) / float(max(nx, ny, 1)))
    p_nx = max(8, int(round(nx * scale)))
    p_ny = max(8, int(round(ny * scale)))
    p_nz = max(1, min(nz, 16))
    data = design.to_dict()
    data["shape"] = (p_nx, p_ny, p_nz)
    data["simulation_fov_m"] = None
    data["supersampling_enabled"] = False
    return PhantomDesign.from_dict(data)


class PhantomDiffusionTab(QWidget):
    """Per-shape ADC, anisotropic DTI tensor, IVIM and barrier editor."""

    design_changed = pyqtSignal()
    shape_selected = pyqtSignal(int)

    def __init__(self, parent=None):
        super().__init__(parent)
        self._design: Optional[PhantomDesign] = None
        self._updating = False
        self._build_ui()

    def _build_ui(self) -> None:
        root = QHBoxLayout(self)
        splitter = QSplitter(Qt.Horizontal)
        splitter.setChildrenCollapsible(False)
        root.addWidget(splitter)

        controls_inner = QWidget()
        controls_layout = QVBoxLayout(controls_inner)

        intro = QLabel(
            "Configure Brownian diffusion per shape (isotropic ADC, 3×3 DTI "
            "tensor, bi-exponential IVIM perfusion, and semi-permeable "
            "compartment barriers). Tip: enable 'Displace underlying shapes' on "
            "inserts/vials so they carve out the surrounding medium."
        )
        intro.setWordWrap(True)
        controls_layout.addWidget(intro)

        shape_row = QFormLayout()
        self.shape_combo = QComboBox()
        self.shape_combo.setObjectName("diffusion_shape_selector")
        self.shape_combo.currentIndexChanged.connect(self._on_shape_combo_changed)
        shape_row.addRow("Shape", self.shape_combo)
        controls_layout.addLayout(shape_row)

        # --- Per-shape diffusion properties ---
        self.shape_group = QGroupBox("Selected shape diffusion")
        shape_form = QFormLayout(self.shape_group)
        self.mode_combo = QComboBox()
        self.mode_combo.setObjectName("diffusion_mode_combo")
        self.mode_combo.addItem("None (static)", "none")
        self.mode_combo.addItem("Isotropic ADC (D)", "isotropic")
        self.mode_combo.addItem("Anisotropic DTI tensor (λ₁, λ₂, λ₃)", "anisotropic")
        self.mode_combo.currentIndexChanged.connect(self._on_shape_edited)
        shape_form.addRow("Model", self.mode_combo)

        self.adc_preset_combo = QComboBox()
        for label, val in DIFFUSION_ADC_PRESETS:
            self.adc_preset_combo.addItem(label, val)
        self.adc_preset_combo.currentIndexChanged.connect(self._on_adc_preset_changed)
        self.adc_preset_label = QLabel("ADC preset")
        shape_form.addRow(self.adc_preset_label, self.adc_preset_combo)

        self.adc_spin = _spin(
            0.0, 50.0, 2.0, decimals=3, step=0.1, suffix=" ×10⁻³ mm²/s"
        )
        self.adc_spin.setObjectName("diffusion_adc_spin")
        self.adc_spin.valueChanged.connect(self._on_shape_edited)
        self.adc_label = QLabel("ADC (D)")
        shape_form.addRow(self.adc_label, self.adc_spin)

        # Anisotropic DTI controls
        self.aniso_widget = QWidget()
        aniso_form = QFormLayout(self.aniso_widget)
        aniso_form.setContentsMargins(0, 0, 0, 0)
        self.lam1_spin = _spin(0.0, 50.0, 1.7, decimals=3, step=0.1, suffix=" ×10⁻³")
        self.lam2_spin = _spin(0.0, 50.0, 0.3, decimals=3, step=0.1, suffix=" ×10⁻³")
        self.lam3_spin = _spin(0.0, 50.0, 0.3, decimals=3, step=0.1, suffix=" ×10⁻³")
        eig_row = QHBoxLayout()
        eig_row.setContentsMargins(0, 0, 0, 0)
        for lbl, sp in (
            ("λ₁", self.lam1_spin),
            ("λ₂", self.lam2_spin),
            ("λ₃", self.lam3_spin),
        ):
            eig_row.addWidget(QLabel(lbl))
            eig_row.addWidget(sp)
            sp.valueChanged.connect(self._on_shape_edited)
        eig_holder = QWidget()
        eig_holder.setLayout(eig_row)
        aniso_form.addRow("Eigenvalues (mm²/s)", eig_holder)

        self.axis_x = _spin(-10.0, 10.0, 1.0, decimals=3, step=0.1)
        self.axis_y = _spin(-10.0, 10.0, 0.0, decimals=3, step=0.1)
        self.axis_z = _spin(-10.0, 10.0, 0.0, decimals=3, step=0.1)
        axis_row = QHBoxLayout()
        axis_row.setContentsMargins(0, 0, 0, 0)
        for lbl, sp in (("x", self.axis_x), ("y", self.axis_y), ("z", self.axis_z)):
            axis_row.addWidget(QLabel(lbl))
            axis_row.addWidget(sp)
            sp.valueChanged.connect(self._on_shape_edited)
        axis_holder = QWidget()
        axis_holder.setLayout(axis_row)
        aniso_form.addRow("Principal axis", axis_holder)

        self.follow_rotation_cb = QCheckBox(
            "Rotate fibre axis together with shape rotation"
        )
        self.follow_rotation_cb.setChecked(True)
        self.follow_rotation_cb.toggled.connect(self._on_shape_edited)
        aniso_form.addRow(self.follow_rotation_cb)

        self.dti_summary_label = QLabel()
        self.dti_summary_label.setWordWrap(True)
        aniso_form.addRow("Derived", self.dti_summary_label)
        shape_form.addRow(self.aniso_widget)

        # IVIM
        self.ivim_fraction_spin = _spin(
            0.0, 100.0, 0.0, decimals=1, step=1.0, suffix=" %"
        )
        self.ivim_fraction_spin.setObjectName("diffusion_ivim_fraction_spin")
        self.ivim_fraction_spin.setToolTip(
            "IVIM microvascular perfusion fraction f (0 % = mono-exponential diffusion)."
        )
        self.ivim_fraction_spin.valueChanged.connect(self._on_shape_edited)
        self.ivim_dstar_spin = _spin(
            0.0, 200.0, 15.0, decimals=2, step=1.0, suffix=" ×10⁻³ mm²/s"
        )
        self.ivim_dstar_spin.setObjectName("diffusion_ivim_dstar_spin")
        self.ivim_dstar_spin.setToolTip("IVIM pseudo-diffusion coefficient D*.")
        self.ivim_dstar_spin.valueChanged.connect(self._on_shape_edited)
        shape_form.addRow("IVIM fraction f", self.ivim_fraction_spin)
        shape_form.addRow("IVIM D*", self.ivim_dstar_spin)

        # Restricted compartment barrier
        self.restricted_cb = QCheckBox(
            "Restrict diffusion at this shape's boundary (compartment barrier)"
        )
        self.restricted_cb.setObjectName("diffusion_restricted_cb")
        self.restricted_cb.toggled.connect(self._on_shape_edited)
        shape_form.addRow(self.restricted_cb)
        controls_layout.addWidget(self.shape_group)

        # --- Global barrier permeability ---
        barrier_group = QGroupBox("Compartment barrier permeability (global)")
        barrier_form = QFormLayout(barrier_group)
        self.barrier_mode_combo = QComboBox()
        self.barrier_mode_combo.addItem("Impermeable (reflective walls)", "impermeable")
        self.barrier_mode_combo.addItem("Transmission probability P", "prob")
        self.barrier_mode_combo.addItem("Membrane permeability κ (µm/s)", "perm")
        self.barrier_mode_combo.currentIndexChanged.connect(self._on_global_edited)
        self.barrier_prob_spin = _spin(0.0, 1.0, 0.0, decimals=4, step=0.01)
        self.barrier_prob_spin.valueChanged.connect(self._on_global_edited)
        self.barrier_perm_spin = _spin(
            0.0, 10_000.0, 10.0, decimals=2, step=1.0, suffix=" µm/s"
        )
        self.barrier_perm_spin.valueChanged.connect(self._on_global_edited)
        self.barrier_prob_label = QLabel("Transmission P")
        self.barrier_perm_label = QLabel("Permeability κ")
        barrier_form.addRow("Barrier model", self.barrier_mode_combo)
        barrier_form.addRow(self.barrier_prob_label, self.barrier_prob_spin)
        barrier_form.addRow(self.barrier_perm_label, self.barrier_perm_spin)
        controls_layout.addWidget(barrier_group)
        controls_layout.addStretch(1)

        scroll = _wrap_scroll(controls_inner)
        scroll.setMinimumWidth(460)
        splitter.addWidget(scroll)

        # --- Right preview panel ---
        preview_panel = QWidget()
        preview_layout = QVBoxLayout(preview_panel)
        map_row = QHBoxLayout()
        map_row.addWidget(QLabel("Central XY slice preview"))
        self.preview_map_combo = QComboBox()
        self.preview_map_combo.addItem("ADC / Mean diffusivity (×10⁻³ mm²/s)", "adc")
        self.preview_map_combo.addItem("Fractional anisotropy (FA)", "fa")
        self.preview_map_combo.addItem("IVIM perfusion fraction f (%)", "ivim_f")
        self.preview_map_combo.addItem("Compartment barrier IDs", "barrier")
        self.preview_map_combo.currentIndexChanged.connect(self.refresh_preview)
        map_row.addWidget(self.preview_map_combo, 1)
        preview_layout.addLayout(map_row)

        self.plot = pg.PlotWidget()
        self.plot.setBackground(IMAGE_CANVAS_BACKGROUND)
        self.plot.setAspectLocked(True)
        self.plot.setLabel("bottom", "x", units="mm")
        self.plot.setLabel("left", "y", units="mm")
        self.image_item = pg.ImageItem()
        style_image_item(self.image_item)
        self.plot.addItem(self.image_item)
        self.colorbar = pg.ColorBarItem(
            values=(0.0, 3.0), colorMap=pg.colormap.get("viridis"), interactive=False
        )
        self.colorbar.setImageItem(self.image_item, insert_in=self.plot.getPlotItem())
        preview_layout.addWidget(self.plot, 1)

        self.preview_info = QLabel()
        self.preview_info.setWordWrap(True)
        preview_layout.addWidget(self.preview_info)
        splitter.addWidget(preview_panel)
        splitter.setSizes([500, 480])

        self._update_control_visibility()

    def set_design(self, design: PhantomDesign, selected_row: int = 0) -> None:
        self._design = design
        self._updating = True
        try:
            self.shape_combo.clear()
            for item in design.shapes:
                self.shape_combo.addItem(item.name)
            if (
                design.barrier_permeability_m_s is not None
                and design.barrier_permeability_m_s > 0.0
            ):
                self.barrier_mode_combo.setCurrentIndex(
                    self.barrier_mode_combo.findData("perm")
                )
                self.barrier_perm_spin.setValue(design.barrier_permeability_m_s * 1e6)
                self.barrier_prob_spin.setValue(0.0)
            elif design.barrier_transmission_prob > 0.0:
                self.barrier_mode_combo.setCurrentIndex(
                    self.barrier_mode_combo.findData("prob")
                )
                self.barrier_prob_spin.setValue(design.barrier_transmission_prob)
            else:
                self.barrier_mode_combo.setCurrentIndex(
                    self.barrier_mode_combo.findData("impermeable")
                )
                self.barrier_prob_spin.setValue(0.0)
            if design.shapes:
                idx = max(0, min(selected_row, len(design.shapes) - 1))
                self.shape_combo.setCurrentIndex(idx)
                self._load_shape_into_ui(design.shapes[idx])
        finally:
            self._updating = False
        self._update_control_visibility()

    def sync_shape_list(self, selected_row: Optional[int] = None) -> None:
        if self._design is None:
            return
        self._updating = True
        try:
            current = (
                self.shape_combo.currentIndex()
                if selected_row is None
                else selected_row
            )
            self.shape_combo.clear()
            for item in self._design.shapes:
                self.shape_combo.addItem(item.name)
            if self._design.shapes:
                idx = max(0, min(int(current), len(self._design.shapes) - 1))
                self.shape_combo.setCurrentIndex(idx)
                self._load_shape_into_ui(self._design.shapes[idx])
        finally:
            self._updating = False
        self._update_control_visibility()

    def select_shape(self, row: int) -> None:
        if self._design is None or not (0 <= row < len(self._design.shapes)):
            return
        if self.shape_combo.currentIndex() == row:
            self._updating = True
            try:
                self._load_shape_into_ui(self._design.shapes[row])
            finally:
                self._updating = False
            self._update_control_visibility()
            return
        self._updating = True
        try:
            self.shape_combo.setCurrentIndex(row)
            self._load_shape_into_ui(self._design.shapes[row])
        finally:
            self._updating = False
        self._update_control_visibility()

    def _load_shape_into_ui(self, item: ShapeDefinition) -> None:
        diff = item.diffusion or ShapeDiffusionDefinition()
        self.mode_combo.setCurrentIndex(max(0, self.mode_combo.findData(diff.mode)))
        self.adc_spin.setValue(diff.adc_mm2_s * 1e3)
        self.adc_preset_combo.setCurrentIndex(0)
        for idx in range(1, self.adc_preset_combo.count()):
            preset_val = self.adc_preset_combo.itemData(idx)
            if preset_val is not None and np.isclose(
                preset_val, diff.adc_mm2_s * 1e3, atol=1e-3
            ):
                self.adc_preset_combo.setCurrentIndex(idx)
                break
        self.lam1_spin.setValue(diff.eigenvalues_mm2_s[0] * 1e3)
        self.lam2_spin.setValue(diff.eigenvalues_mm2_s[1] * 1e3)
        self.lam3_spin.setValue(diff.eigenvalues_mm2_s[2] * 1e3)
        self.axis_x.setValue(diff.principal_axis[0])
        self.axis_y.setValue(diff.principal_axis[1])
        self.axis_z.setValue(diff.principal_axis[2])
        self.follow_rotation_cb.setChecked(diff.axis_follows_shape_rotation)
        self.ivim_fraction_spin.setValue(diff.ivim_fraction * 100.0)
        self.ivim_dstar_spin.setValue(diff.ivim_pseudo_adc_mm2_s * 1e3)
        self.restricted_cb.setChecked(diff.restricted_compartment)
        self._update_dti_summary(item, diff)

    def _update_dti_summary(
        self, item: ShapeDefinition, diff: ShapeDiffusionDefinition
    ) -> None:
        md = diff.mean_diffusivity_mm2_s() * 1e3
        fa = diff.fractional_anisotropy()
        e1 = diff.effective_principal_axis(item.rotation_deg)
        self.dti_summary_label.setText(
            f"MD = {md:.3f} ×10⁻³ mm²/s · FA = {fa:.3f} · "
            f"effective axis = ({e1[0]:+.2f}, {e1[1]:+.2f}, {e1[2]:+.2f})"
        )

    def _update_control_visibility(self) -> None:
        mode = str(self.mode_combo.currentData() or "none")
        is_iso = mode == "isotropic"
        is_aniso = mode == "anisotropic"
        self.adc_preset_label.setVisible(is_iso)
        self.adc_preset_combo.setVisible(is_iso)
        self.adc_label.setVisible(is_iso)
        self.adc_spin.setVisible(is_iso)
        self.aniso_widget.setVisible(is_aniso)
        self.ivim_dstar_spin.setEnabled(self.ivim_fraction_spin.value() > 0.0)

        bmode = str(self.barrier_mode_combo.currentData() or "impermeable")
        self.barrier_prob_label.setVisible(bmode == "prob")
        self.barrier_prob_spin.setVisible(bmode == "prob")
        self.barrier_perm_label.setVisible(bmode == "perm")
        self.barrier_perm_spin.setVisible(bmode == "perm")

    def _on_shape_combo_changed(self, row: int) -> None:
        if (
            self._updating
            or self._design is None
            or not (0 <= row < len(self._design.shapes))
        ):
            return
        self._updating = True
        try:
            self._load_shape_into_ui(self._design.shapes[row])
        finally:
            self._updating = False
        self._update_control_visibility()
        self.shape_selected.emit(row)

    def _on_adc_preset_changed(self, _idx: int) -> None:
        if self._updating:
            return
        val = self.adc_preset_combo.currentData()
        if val is not None:
            self._updating = True
            self.adc_spin.setValue(float(val))
            self._updating = False
            self._on_shape_edited()

    def _on_shape_edited(self, *_args) -> None:
        if self._updating or self._design is None:
            return
        row = self.shape_combo.currentIndex()
        if not (0 <= row < len(self._design.shapes)):
            return
        item = self._design.shapes[row]
        mode = str(self.mode_combo.currentData() or "none")
        ax = (self.axis_x.value(), self.axis_y.value(), self.axis_z.value())
        if float(np.linalg.norm(ax)) <= 1e-12:
            ax = (0.0, 0.0, 1.0)
        diff = ShapeDiffusionDefinition(
            mode=mode,
            adc_mm2_s=self.adc_spin.value() * 1e-3,
            eigenvalues_mm2_s=(
                self.lam1_spin.value() * 1e-3,
                self.lam2_spin.value() * 1e-3,
                self.lam3_spin.value() * 1e-3,
            ),
            principal_axis=ax,
            axis_follows_shape_rotation=self.follow_rotation_cb.isChecked(),
            ivim_fraction=self.ivim_fraction_spin.value() / 100.0,
            ivim_pseudo_adc_mm2_s=self.ivim_dstar_spin.value() * 1e-3,
            restricted_compartment=self.restricted_cb.isChecked(),
        )
        item.diffusion = diff if diff.is_active else None
        self._update_dti_summary(item, diff)
        self._update_control_visibility()
        self.design_changed.emit()
        if self.isVisible():
            self.refresh_preview()

    def _on_global_edited(self, *_args) -> None:
        if self._updating or self._design is None:
            return
        self.sync_to_design(self._design)
        self._update_control_visibility()
        self.design_changed.emit()
        if self.isVisible():
            self.refresh_preview()

    def sync_to_design(self, design: PhantomDesign) -> None:
        bmode = str(self.barrier_mode_combo.currentData() or "impermeable")
        if bmode == "prob":
            design.barrier_transmission_prob = float(self.barrier_prob_spin.value())
            design.barrier_permeability_m_s = None
        elif bmode == "perm":
            design.barrier_transmission_prob = 0.0
            design.barrier_permeability_m_s = (
                float(self.barrier_perm_spin.value()) * 1e-6
            )
        else:
            design.barrier_transmission_prob = 0.0
            design.barrier_permeability_m_s = None

    def refresh_preview(self) -> None:
        if self._design is None:
            return
        small = _preview_design(self._design)
        diff_motion = small.rasterize_diffusion_motion()
        nx, ny, nz = small.simulation_shape
        mid_z = nz // 2
        fov_x_mm = small.simulated_fov_m[0] * 1000.0
        fov_y_mm = small.simulated_fov_m[1] * 1000.0
        kind = str(self.preview_map_combo.currentData() or "adc")

        if diff_motion is None:
            data = np.zeros((nx, ny), dtype=float)
            levels = (0.0, 3.0)
            summary = "No active diffusion configured on any shape."
        elif kind == "adc":
            if diff_motion.is_spatial_tensor:
                voigt = diff_motion.diffusion_tensor_m2_s[:, :, mid_z, :]
                data = (voigt[..., 0] + voigt[..., 1] + voigt[..., 2]) / 3.0 * 1e9
            elif diff_motion.is_spatial:
                data = diff_motion.diffusivity_m2_s[:, :, mid_z] * 1e9
            else:
                data = np.full((nx, ny), diff_motion.scalar_diffusivity * 1e9)
            vmax = max(float(np.max(data)), 0.1)
            levels = (0.0, vmax)
            summary = f"ADC / MD range: 0 – {vmax:.2f} ×10⁻³ mm²/s."
        elif kind == "fa":
            data = np.zeros((nx, ny), dtype=float)
            if diff_motion.is_spatial_tensor:
                voigt = diff_motion.diffusion_tensor_m2_s[:, :, mid_z, :]
                mat = np.zeros((nx, ny, 3, 3), dtype=float)
                mat[..., 0, 0] = voigt[..., 0]
                mat[..., 1, 1] = voigt[..., 1]
                mat[..., 2, 2] = voigt[..., 2]
                mat[..., 0, 1] = mat[..., 1, 0] = voigt[..., 3]
                mat[..., 0, 2] = mat[..., 2, 0] = voigt[..., 4]
                mat[..., 1, 2] = mat[..., 2, 1] = voigt[..., 5]
                eig = np.linalg.eigvalsh(mat)
                md = np.mean(eig, axis=-1, keepdims=True)
                norm = np.linalg.norm(eig, axis=-1)
                data = np.where(
                    norm > 1e-18,
                    np.sqrt(1.5)
                    * np.linalg.norm(eig - md, axis=-1)
                    / np.maximum(norm, 1e-18),
                    0.0,
                )
            levels = (0.0, 1.0)
            summary = f"Fractional anisotropy max: {float(np.max(data)):.3f}."
        elif kind == "ivim_f":
            if isinstance(diff_motion.perfusion_fraction, np.ndarray):
                data = diff_motion.perfusion_fraction[:, :, mid_z] * 100.0
            else:
                data = np.full((nx, ny), float(diff_motion.perfusion_fraction) * 100.0)
            levels = (0.0, max(float(np.max(data)), 1.0))
            summary = f"IVIM perfusion fraction max: {float(np.max(data)):.1f} %."
        else:
            if diff_motion.restricted_mask is not None:
                data = diff_motion.restricted_mask[:, :, mid_z].astype(float)
            else:
                data = np.zeros((nx, ny), dtype=float)
            levels = (0.0, max(float(np.max(data)), 1.0))
            summary = f"Restricted compartment IDs: 0 – {int(np.max(data))}."

        self.image_item.setImage(data, autoLevels=False)
        self.image_item.setRect(-0.5 * fov_x_mm, -0.5 * fov_y_mm, fov_x_mm, fov_y_mm)
        self.colorbar.setLevels(levels)
        self.preview_info.setText(summary)


class PhantomPerfusionTab(QWidget):
    """Non-mouse dynamic perfusion editor: ASL/Flow + 1H-DCE Extended Tofts."""

    design_changed = pyqtSignal()
    shape_selected = pyqtSignal(int)

    def __init__(self, parent=None):
        super().__init__(parent)
        self._design: Optional[PhantomDesign] = None
        self._updating = False
        self._build_ui()

    def _build_ui(self) -> None:
        root = QHBoxLayout(self)
        splitter = QSplitter(Qt.Horizontal)
        splitter.setChildrenCollapsible(False)
        root.addWidget(splitter)

        controls_inner = QWidget()
        controls_layout = QVBoxLayout(controls_inner)

        intro = QLabel(
            "Design arbitrary dynamic perfusion phantoms (independent of mouse "
            "anatomy): combine Lagrangian flow / hybrid tissue-fluid perfusion "
            "(for ASL, TOF, PC-MRI) or 1H-DCE contrast-agent kinetics (AIF + "
            "Extended Tofts) on any 3D shapes."
        )
        intro.setWordWrap(True)
        controls_layout.addWidget(intro)

        shape_row = QFormLayout()
        self.shape_combo = QComboBox()
        self.shape_combo.setObjectName("perfusion_shape_selector")
        self.shape_combo.currentIndexChanged.connect(self._on_shape_combo_changed)
        shape_row.addRow("Shape", self.shape_combo)
        controls_layout.addLayout(shape_row)

        # --- Section 1: Flow / ASL Perfusion ---
        flow_group = QGroupBox("Flow & ASL perfusion (selected shape)")
        flow_form = QFormLayout(flow_group)
        self.flow_mode_combo = QComboBox()
        self.flow_mode_combo.setObjectName("perfusion_flow_mode_combo")
        self.flow_mode_combo.addItem("None (static)", "none")
        self.flow_mode_combo.addItem("Plug flow along shape Z axis", "plug_local_axis")
        self.flow_mode_combo.addItem(
            "Poiseuille laminar tube (shape Z axis)", "poiseuille_local_axis"
        )
        self.flow_mode_combo.addItem("Uniform plug velocity (x, y, z)", "plug_global")
        self.flow_mode_combo.currentIndexChanged.connect(self._on_shape_edited)
        flow_form.addRow("Flow profile", self.flow_mode_combo)

        self.axial_speed_spin = _spin(
            -2000.0, 2000.0, 6.0, decimals=2, step=1.0, suffix=" mm/s"
        )
        self.axial_speed_spin.setObjectName("perfusion_axial_speed_spin")
        self.axial_speed_spin.setToolTip(
            "Signed speed along the shape's local Z axis (or peak centerline "
            "velocity for Poiseuille laminar flow)."
        )
        self.axial_speed_spin.valueChanged.connect(self._on_shape_edited)
        self.axial_speed_label = QLabel("Axial speed")
        flow_form.addRow(self.axial_speed_label, self.axial_speed_spin)

        self.vel_widget = QWidget()
        vel_row = QHBoxLayout(self.vel_widget)
        vel_row.setContentsMargins(0, 0, 0, 0)
        self.vx_spin = _spin(-2000.0, 2000.0, 0.0, decimals=2, step=1.0, suffix=" mm/s")
        self.vy_spin = _spin(-2000.0, 2000.0, 0.0, decimals=2, step=1.0, suffix=" mm/s")
        self.vz_spin = _spin(-2000.0, 2000.0, 6.0, decimals=2, step=1.0, suffix=" mm/s")
        for lbl, sp in (("x", self.vx_spin), ("y", self.vy_spin), ("z", self.vz_spin)):
            vel_row.addWidget(QLabel(lbl))
            vel_row.addWidget(sp)
            sp.valueChanged.connect(self._on_shape_edited)
        self.vel_label = QLabel("Velocity")
        flow_form.addRow(self.vel_label, self.vel_widget)

        self.fluid_fraction_spin = _spin(
            0.0, 100.0, 100.0, decimals=1, step=1.0, suffix=" %"
        )
        self.fluid_fraction_spin.setObjectName("perfusion_fluid_fraction_spin")
        self.fluid_fraction_spin.setToolTip(
            "Flowing fluid/blood volume fraction φ. Values < 100 % create a "
            "hybrid tissue+fluid voxel (stationary gel/tissue + flowing fluid) "
            "for quantitative ASL/TOF perfusion."
        )
        self.fluid_fraction_spin.valueChanged.connect(self._on_shape_edited)
        self.fluid_fraction_label = QLabel("Fluid fraction φ")
        flow_form.addRow(self.fluid_fraction_label, self.fluid_fraction_spin)
        controls_layout.addWidget(flow_group)

        # Global flow & breathing settings
        flow_global_group = QGroupBox("Global flow & respiratory settings")
        fg_form = QFormLayout(flow_global_group)
        self.boundary_combo = QComboBox()
        for code in BOUNDARY_MODE_TO_CODE:
            self.boundary_combo.addItem(code.capitalize(), code)
        self.boundary_combo.currentIndexChanged.connect(self._on_global_edited)
        self.fluid_t1_spin = _spin(
            1.0, 20_000.0, 1650.0, decimals=1, step=50.0, suffix=" ms"
        )
        self.fluid_t1_spin.valueChanged.connect(self._on_global_edited)
        self.fluid_t2_spin = _spin(
            1.0, 5_000.0, 150.0, decimals=1, step=10.0, suffix=" ms"
        )
        self.fluid_t2_spin.valueChanged.connect(self._on_global_edited)
        self.breathing_cb = QCheckBox("Enable periodic respiratory motion")
        self.breathing_cb.toggled.connect(self._on_global_edited)
        self.breathing_rate_spin = _spin(
            0.0, 10.0, 0.25, decimals=2, step=0.05, suffix=" Hz"
        )
        self.breathing_rate_spin.valueChanged.connect(self._on_global_edited)
        self.breathing_amp_z_spin = _spin(
            -50.0, 50.0, 2.0, decimals=2, step=0.5, suffix=" mm"
        )
        self.breathing_amp_z_spin.valueChanged.connect(self._on_global_edited)
        fg_form.addRow("Boundary mode", self.boundary_combo)
        fg_form.addRow("Flowing fluid T1", self.fluid_t1_spin)
        fg_form.addRow("Flowing fluid T2", self.fluid_t2_spin)
        fg_form.addRow(self.breathing_cb)
        self.breath_rate_label = QLabel("Breathing rate")
        self.breath_amp_label = QLabel("Breathing Z amp.")
        fg_form.addRow(self.breath_rate_label, self.breathing_rate_spin)
        fg_form.addRow(self.breath_amp_label, self.breathing_amp_z_spin)
        controls_layout.addWidget(flow_global_group)

        # --- Section 2: 1H DCE Contrast Perfusion (non-mouse) ---
        dce_group = QGroupBox("1H DCE contrast perfusion (AIF / Extended Tofts)")
        dce_layout = QVBoxLayout(dce_group)
        self.dce_enabled_cb = QCheckBox(
            "Enable 1H DCE contrast-agent perfusion (time-varying T1/T2)"
        )
        self.dce_enabled_cb.setObjectName("perfusion_dce_enabled_cb")
        self.dce_enabled_cb.toggled.connect(self._on_dce_enabled_toggled)
        dce_layout.addWidget(self.dce_enabled_cb)

        self.dce_controls = QWidget()
        dce_form = QFormLayout(self.dce_controls)
        dce_form.setContentsMargins(0, 0, 0, 0)
        self.dce_agent_combo = QComboBox()
        for key, (label, _, _) in DCE_CONTRAST_AGENTS.items():
            self.dce_agent_combo.addItem(label, key)
        self.dce_agent_combo.currentIndexChanged.connect(self._on_global_edited)
        self.dce_r1_spin = _spin(
            0.0, 100.0, 3.0, decimals=2, step=0.5, suffix=" mM⁻¹s⁻¹"
        )
        self.dce_r2_spin = _spin(
            0.0, 100.0, 4.0, decimals=2, step=0.5, suffix=" mM⁻¹s⁻¹"
        )
        self.dce_r1_spin.valueChanged.connect(self._on_global_edited)
        self.dce_r2_spin.valueChanged.connect(self._on_global_edited)
        self.dce_arrival_spin = _spin(
            0.0, 600.0, 10.0, decimals=1, step=1.0, suffix=" s"
        )
        self.dce_duration_bolus_spin = _spin(
            0.5, 300.0, 15.0, decimals=1, step=1.0, suffix=" s"
        )
        self.dce_peak_spin = _spin(0.0, 50.0, 4.0, decimals=2, step=0.5, suffix=" mM")
        self.dce_horizon_spin = _spin(
            5.0, 1800.0, 120.0, decimals=1, step=10.0, suffix=" s"
        )
        self.dce_step_spin = _spin(0.05, 10.0, 0.5, decimals=2, step=0.1, suffix=" s")
        for sp in (
            self.dce_arrival_spin,
            self.dce_duration_bolus_spin,
            self.dce_peak_spin,
            self.dce_horizon_spin,
            self.dce_step_spin,
        ):
            sp.valueChanged.connect(self._on_global_edited)

        dce_form.addRow("Contrast agent", self.dce_agent_combo)
        self.dce_r1_label = QLabel("Relaxivity r1")
        self.dce_r2_label = QLabel("Relaxivity r2")
        dce_form.addRow(self.dce_r1_label, self.dce_r1_spin)
        dce_form.addRow(self.dce_r2_label, self.dce_r2_spin)
        dce_form.addRow("Bolus arrival", self.dce_arrival_spin)
        dce_form.addRow("Bolus width", self.dce_duration_bolus_spin)
        dce_form.addRow("AIF peak conc.", self.dce_peak_spin)
        dce_form.addRow("Kinetics horizon", self.dce_horizon_spin)
        dce_form.addRow("Contrast step", self.dce_step_spin)

        # Per-shape DCE compartment
        self.dce_mode_combo = QComboBox()
        self.dce_mode_combo.setObjectName("perfusion_dce_mode_combo")
        self.dce_mode_combo.addItem("None (static relaxation)", "none")
        self.dce_mode_combo.addItem("Arterial input (AIF)", "aif")
        self.dce_mode_combo.addItem("Extended Tofts tissue", "tofts")
        self.dce_mode_combo.currentIndexChanged.connect(self._on_shape_edited)
        dce_form.addRow("Shape DCE role", self.dce_mode_combo)

        self.ktrans_spin = _spin(
            0.0, 10.0, 0.25, decimals=3, step=0.05, suffix=" min⁻¹"
        )
        self.ktrans_spin.setObjectName("perfusion_ktrans_spin")
        self.ve_spin = _spin(0.0, 1.0, 0.20, decimals=3, step=0.05)
        self.vp_spin = _spin(0.0, 1.0, 0.02, decimals=3, step=0.01)
        self.delay_spin = _spin(0.0, 120.0, 0.0, decimals=1, step=0.5, suffix=" s")
        for sp in (self.ktrans_spin, self.ve_spin, self.vp_spin, self.delay_spin):
            sp.valueChanged.connect(self._on_shape_edited)
        self.ktrans_label = QLabel("Ktrans")
        self.ve_label = QLabel("ve (EES fraction)")
        self.vp_label = QLabel("vp (plasma fraction)")
        self.delay_label = QLabel("Arrival delay")
        dce_form.addRow(self.ktrans_label, self.ktrans_spin)
        dce_form.addRow(self.ve_label, self.ve_spin)
        dce_form.addRow(self.vp_label, self.vp_spin)
        dce_form.addRow(self.delay_label, self.delay_spin)
        dce_layout.addWidget(self.dce_controls)
        controls_layout.addWidget(dce_group)
        controls_layout.addStretch(1)

        scroll = _wrap_scroll(controls_inner)
        scroll.setMinimumWidth(460)
        splitter.addWidget(scroll)

        # --- Right preview panel ---
        preview_panel = QWidget()
        preview_layout = QVBoxLayout(preview_panel)
        mode_row = QHBoxLayout()
        mode_row.addWidget(QLabel("Preview"))
        self.preview_mode_combo = QComboBox()
        self.preview_mode_combo.addItem("Velocity magnitude |v| (mm/s)", "vel_mag")
        self.preview_mode_combo.addItem("Axial velocity vz (mm/s)", "vel_z")
        self.preview_mode_combo.addItem("Fluid fraction φ (%)", "fluid_frac")
        self.preview_mode_combo.addItem("DCE curves: C(t) & T1(t)", "dce_curves")
        self.preview_mode_combo.currentIndexChanged.connect(self.refresh_preview)
        mode_row.addWidget(self.preview_mode_combo, 1)
        preview_layout.addLayout(mode_row)

        self.map_plot = pg.PlotWidget()
        self.map_plot.setBackground(IMAGE_CANVAS_BACKGROUND)
        self.map_plot.setAspectLocked(True)
        self.map_plot.setLabel("bottom", "x", units="mm")
        self.map_plot.setLabel("left", "y", units="mm")
        self.image_item = pg.ImageItem()
        style_image_item(self.image_item)
        self.map_plot.addItem(self.image_item)
        self.colorbar = pg.ColorBarItem(
            values=(0.0, 10.0), colorMap=pg.colormap.get("viridis"), interactive=False
        )
        self.colorbar.setImageItem(
            self.image_item, insert_in=self.map_plot.getPlotItem()
        )
        preview_layout.addWidget(self.map_plot, 1)

        self.dce_graphics = pg.GraphicsLayoutWidget()
        self.conc_plot = self.dce_graphics.addPlot(
            row=0, col=0, title="Concentration C(t)"
        )
        self.conc_plot.setLabel("left", "C", units="mM")
        self.conc_plot.showGrid(x=True, y=True, alpha=0.25)
        self.conc_plot.addLegend(offset=(-8, 4))
        self.aif_curve = self.conc_plot.plot(
            pen=pg.mkPen((255, 180, 50), width=2, style=Qt.DashLine), name="AIF"
        )
        self.shape_conc_curve = self.conc_plot.plot(
            pen=pg.mkPen((0, 210, 210), width=2.5), name="Selected shape"
        )
        self.t1_plot = self.dce_graphics.addPlot(row=1, col=0, title="Effective T1(t)")
        self.t1_plot.setLabel("bottom", "Time", units="s")
        self.t1_plot.setLabel("left", "T1", units="ms")
        self.t1_plot.showGrid(x=True, y=True, alpha=0.25)
        self.t1_curve = self.t1_plot.plot(pen=pg.mkPen((220, 100, 220), width=2.5))
        self.dce_graphics.hide()
        preview_layout.addWidget(self.dce_graphics, 1)

        self.preview_info = QLabel()
        self.preview_info.setWordWrap(True)
        preview_layout.addWidget(self.preview_info)
        splitter.addWidget(preview_panel)
        splitter.setSizes([500, 480])

        self._update_control_visibility()

    def set_design(self, design: PhantomDesign, selected_row: int = 0) -> None:
        self._design = design
        self._updating = True
        try:
            self.shape_combo.clear()
            for item in design.shapes:
                self.shape_combo.addItem(item.name)
            self.boundary_combo.setCurrentIndex(
                max(0, self.boundary_combo.findData(design.flow_boundary_mode))
            )
            self.fluid_t1_spin.setValue(design.flow_fluid_t1_s * 1000.0)
            self.fluid_t2_spin.setValue(design.flow_fluid_t2_s * 1000.0)
            self.breathing_cb.setChecked(design.breathing_enabled)
            self.breathing_rate_spin.setValue(design.breathing_rate_hz)
            self.breathing_amp_z_spin.setValue(design.breathing_amplitude_m[2] * 1000.0)
            self.dce_enabled_cb.setChecked(design.dce_enabled)
            self.dce_agent_combo.setCurrentIndex(
                max(0, self.dce_agent_combo.findData(design.dce_agent))
            )
            r1, r2 = design.effective_dce_relaxivities()
            self.dce_r1_spin.setValue(r1)
            self.dce_r2_spin.setValue(r2)
            self.dce_arrival_spin.setValue(design.dce_bolus_arrival_s)
            self.dce_duration_bolus_spin.setValue(design.dce_bolus_duration_s)
            self.dce_peak_spin.setValue(design.dce_peak_conc_mm)
            self.dce_horizon_spin.setValue(design.dce_duration_s)
            self.dce_step_spin.setValue(design.dce_step_s)
            if design.has_dce and not design.has_flow:
                self.preview_mode_combo.setCurrentIndex(
                    self.preview_mode_combo.findData("dce_curves")
                )
            elif design.has_flow:
                self.preview_mode_combo.setCurrentIndex(
                    self.preview_mode_combo.findData("vel_z")
                )
            if design.shapes:
                idx = max(0, min(selected_row, len(design.shapes) - 1))
                self.shape_combo.setCurrentIndex(idx)
                self._load_shape_into_ui(design.shapes[idx])
        finally:
            self._updating = False
        self._update_control_visibility()

    def sync_shape_list(self, selected_row: Optional[int] = None) -> None:
        if self._design is None:
            return
        self._updating = True
        try:
            current = (
                self.shape_combo.currentIndex()
                if selected_row is None
                else selected_row
            )
            self.shape_combo.clear()
            for item in self._design.shapes:
                self.shape_combo.addItem(item.name)
            if self._design.shapes:
                idx = max(0, min(int(current), len(self._design.shapes) - 1))
                self.shape_combo.setCurrentIndex(idx)
                self._load_shape_into_ui(self._design.shapes[idx])
        finally:
            self._updating = False
        self._update_control_visibility()

    def select_shape(self, row: int) -> None:
        if self._design is None or not (0 <= row < len(self._design.shapes)):
            return
        self._updating = True
        try:
            if self.shape_combo.currentIndex() != row:
                self.shape_combo.setCurrentIndex(row)
            self._load_shape_into_ui(self._design.shapes[row])
        finally:
            self._updating = False
        self._update_control_visibility()
        if self.isVisible():
            self.refresh_preview()

    def _load_shape_into_ui(self, item: ShapeDefinition) -> None:
        flow = item.flow or ShapeFlowDefinition()
        self.flow_mode_combo.setCurrentIndex(
            max(0, self.flow_mode_combo.findData(flow.mode))
        )
        self.axial_speed_spin.setValue(flow.axial_speed_m_s * 1000.0)
        self.vx_spin.setValue(flow.velocity_m_s[0] * 1000.0)
        self.vy_spin.setValue(flow.velocity_m_s[1] * 1000.0)
        self.vz_spin.setValue(flow.velocity_m_s[2] * 1000.0)
        self.fluid_fraction_spin.setValue(flow.fluid_fraction * 100.0)

        dce = item.dce or ShapeDceDefinition()
        mode_idx = self.dce_mode_combo.findData(dce.mode)
        self.dce_mode_combo.setCurrentIndex(max(0, mode_idx))
        self.ktrans_spin.setValue(dce.ktrans_min_inv)
        self.ve_spin.setValue(dce.ve)
        self.vp_spin.setValue(dce.vp)
        self.delay_spin.setValue(dce.arrival_delay_s)

    def _update_control_visibility(self) -> None:
        fmode = str(self.flow_mode_combo.currentData() or "none")
        is_axial = fmode in ("plug_local_axis", "poiseuille_local_axis")
        is_global = fmode == "plug_global"
        self.axial_speed_label.setVisible(is_axial)
        self.axial_speed_spin.setVisible(is_axial)
        self.axial_speed_label.setText(
            "Peak centerline v" if fmode == "poiseuille_local_axis" else "Axial speed"
        )
        self.vel_label.setVisible(is_global)
        self.vel_widget.setVisible(is_global)
        self.fluid_fraction_label.setVisible(fmode != "none")
        self.fluid_fraction_spin.setVisible(fmode != "none")

        br = self.breathing_cb.isChecked()
        self.breath_rate_label.setVisible(br)
        self.breathing_rate_spin.setVisible(br)
        self.breath_amp_label.setVisible(br)
        self.breathing_amp_z_spin.setVisible(br)

        dce_on = self.dce_enabled_cb.isChecked()
        self.dce_controls.setEnabled(dce_on)
        agent = str(self.dce_agent_combo.currentData() or "gd_dota")
        is_custom = agent == "custom"
        self.dce_r1_spin.setEnabled(dce_on and is_custom)
        self.dce_r2_spin.setEnabled(dce_on and is_custom)

        dmode = str(self.dce_mode_combo.currentData() or "none")
        is_tofts = dmode == "tofts"
        self.ktrans_label.setVisible(is_tofts)
        self.ktrans_spin.setVisible(is_tofts)
        self.ve_label.setVisible(is_tofts)
        self.ve_spin.setVisible(is_tofts)
        self.vp_label.setVisible(is_tofts)
        self.vp_spin.setVisible(is_tofts)
        self.delay_label.setVisible(dmode != "none")
        self.delay_spin.setVisible(dmode != "none")

    def _on_shape_combo_changed(self, row: int) -> None:
        if (
            self._updating
            or self._design is None
            or not (0 <= row < len(self._design.shapes))
        ):
            return
        self._updating = True
        try:
            self._load_shape_into_ui(self._design.shapes[row])
        finally:
            self._updating = False
        self._update_control_visibility()
        self.shape_selected.emit(row)
        if self.isVisible():
            self.refresh_preview()

    def _on_dce_enabled_toggled(self, checked: bool) -> None:
        if self._updating or self._design is None:
            return
        self._design.dce_enabled = bool(checked)
        if checked:
            self.preview_mode_combo.setCurrentIndex(
                self.preview_mode_combo.findData("dce_curves")
            )
        self._update_control_visibility()
        self.design_changed.emit()
        if self.isVisible():
            self.refresh_preview()

    def _on_shape_edited(self, *_args) -> None:
        if self._updating or self._design is None:
            return
        row = self.shape_combo.currentIndex()
        if not (0 <= row < len(self._design.shapes)):
            return
        item = self._design.shapes[row]
        fmode = str(self.flow_mode_combo.currentData() or "none")
        flow = ShapeFlowDefinition(
            mode=fmode,
            velocity_m_s=(
                self.vx_spin.value() * 1e-3,
                self.vy_spin.value() * 1e-3,
                self.vz_spin.value() * 1e-3,
            ),
            axial_speed_m_s=self.axial_speed_spin.value() * 1e-3,
            fluid_fraction=self.fluid_fraction_spin.value() / 100.0,
        )
        item.flow = flow if flow.is_active else None

        dmode = str(self.dce_mode_combo.currentData() or "none")
        ve = self.ve_spin.value()
        vp = min(self.vp_spin.value(), max(0.0, 1.0 - ve))
        dce = ShapeDceDefinition(
            mode=dmode,
            ktrans_min_inv=self.ktrans_spin.value(),
            ve=ve,
            vp=vp,
            arrival_delay_s=self.delay_spin.value(),
        )
        item.dce = dce if dce.is_active else None
        self._update_control_visibility()
        self.design_changed.emit()
        if self.isVisible():
            self.refresh_preview()

    def _on_global_edited(self, *_args) -> None:
        if self._updating or self._design is None:
            return
        agent = str(self.dce_agent_combo.currentData() or "gd_dota")
        _, r1, r2 = DCE_CONTRAST_AGENTS.get(agent, ("Custom", None, None))
        if r1 is not None and r2 is not None:
            self._updating = True
            self.dce_r1_spin.setValue(r1)
            self.dce_r2_spin.setValue(r2)
            self._updating = False
        self.sync_to_design(self._design)
        self._update_control_visibility()
        self.design_changed.emit()
        if self.isVisible():
            self.refresh_preview()

    def sync_to_design(self, design: PhantomDesign) -> None:
        design.flow_boundary_mode = str(self.boundary_combo.currentData() or "periodic")
        design.flow_fluid_t1_s = float(self.fluid_t1_spin.value()) * 1e-3
        design.flow_fluid_t2_s = float(self.fluid_t2_spin.value()) * 1e-3
        design.breathing_enabled = bool(self.breathing_cb.isChecked())
        design.breathing_rate_hz = float(self.breathing_rate_spin.value())
        design.breathing_amplitude_m = (
            0.0,
            0.0,
            float(self.breathing_amp_z_spin.value()) * 1e-3,
        )
        design.dce_enabled = bool(self.dce_enabled_cb.isChecked())
        design.dce_agent = str(self.dce_agent_combo.currentData() or "gd_dota")
        design.dce_r1_mm_s_inv = float(self.dce_r1_spin.value())
        design.dce_r2_mm_s_inv = float(self.dce_r2_spin.value())
        design.dce_bolus_arrival_s = float(self.dce_arrival_spin.value())
        design.dce_bolus_duration_s = float(self.dce_duration_bolus_spin.value())
        design.dce_peak_conc_mm = float(self.dce_peak_spin.value())
        design.dce_duration_s = float(self.dce_horizon_spin.value())
        design.dce_step_s = float(self.dce_step_spin.value())

    def refresh_preview(self) -> None:
        if self._design is None:
            return
        mode = str(self.preview_mode_combo.currentData() or "vel_mag")
        if mode == "dce_curves":
            self.map_plot.hide()
            self.dce_graphics.show()
            self._refresh_dce_curves()
            return
        self.dce_graphics.hide()
        self.map_plot.show()

        small = _preview_design(self._design)
        vel_motion = small.rasterize_velocity_motion()
        nx, ny, nz = small.simulation_shape
        mid_z = nz // 2
        fov_x_mm = small.simulated_fov_m[0] * 1000.0
        fov_y_mm = small.simulated_fov_m[1] * 1000.0

        if vel_motion is None:
            data = np.zeros((nx, ny), dtype=float)
            levels = (0.0, 10.0)
            summary = "No active flow configured on any shape."
        elif mode == "vel_mag":
            v = vel_motion.velocity_map_m_s[:, :, mid_z, :] * 1000.0
            data = np.linalg.norm(v, axis=-1)
            vmax = max(float(np.max(data)), 0.1)
            levels = (0.0, vmax)
            summary = f"Speed |v| range: 0 – {vmax:.2f} mm/s (boundary: {vel_motion.boundary_mode})."
        elif mode == "vel_z":
            data = vel_motion.velocity_map_m_s[:, :, mid_z, 2] * 1000.0
            lim = max(float(np.max(np.abs(data))), 0.1)
            levels = (-lim, lim)
            summary = (
                f"Axial vz range: {float(np.min(data)):+.2f} to "
                f"{float(np.max(data)):+.2f} mm/s."
            )
        else:
            if vel_motion.hybrid_blood is not None and isinstance(
                vel_motion.hybrid_blood.blood_volume_fraction, np.ndarray
            ):
                data = (
                    vel_motion.hybrid_blood.blood_volume_fraction[:, :, mid_z] * 100.0
                )
            else:
                v = vel_motion.velocity_map_m_s[:, :, mid_z, :]
                data = np.where(np.linalg.norm(v, axis=-1) > 0.0, 100.0, 0.0)
            levels = (0.0, max(float(np.max(data)), 1.0))
            summary = f"Fluid volume fraction φ range: 0 – {float(np.max(data)):.1f} %."

        self.image_item.setImage(data, autoLevels=False)
        self.image_item.setRect(-0.5 * fov_x_mm, -0.5 * fov_y_mm, fov_x_mm, fov_y_mm)
        self.colorbar.setLevels(levels)
        self.preview_info.setText(summary)

    def _refresh_dce_curves(self) -> None:
        if self._design is None:
            return
        self.sync_to_design(self._design)
        times = np.linspace(0.0, float(self._design.dce_duration_s), 241)
        aif = self._design.dce_aif_samples(times)
        self.aif_curve.setData(times, aif)
        row = self.shape_combo.currentIndex()
        if not (0 <= row < len(self._design.shapes)):
            self.shape_conc_curve.setData([], [])
            self.t1_curve.setData([], [])
            self.preview_info.setText("No shape selected.")
            return
        item = self._design.shapes[row]
        conc, dr1, _dr2 = self._design.dce_shape_kinetics(item, times)
        base_t1 = (
            item.peaks[0].effective_t1_s(item.t1_s) if item.peaks else float(item.t1_s)
        )
        eff_t1_ms = 1000.0 / (1.0 / max(base_t1, 1e-6) + dr1)
        self.shape_conc_curve.setData(times, conc)
        self.t1_curve.setData(times, eff_t1_ms)
        if not self._design.dce_enabled:
            self.preview_info.setText(
                "1H DCE contrast perfusion is disabled. Enable the checkbox to "
                "simulate time-varying contrast relaxation."
            )
        else:
            r1, r2 = self._design.effective_dce_relaxivities()
            self.preview_info.setText(
                f"{item.name}: peak C = {float(np.max(conc)):.2f} mM, "
                f"T1 drops from {base_t1 * 1000.0:.0f} ms to "
                f"{float(np.min(eff_t1_ms)):.0f} ms "
                f"(r1 = {r1:g}, r2 = {r2:g} mM⁻¹s⁻¹)."
            )
