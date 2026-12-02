"""Dialog for the procedural human head phantom."""

from __future__ import annotations

from typing import Optional

from PyQt5.QtCore import Qt, QTimer
from PyQt5.QtGui import QColor
from PyQt5.QtWidgets import (
    QApplication,
    QCheckBox,
    QComboBox,
    QDialogButtonBox,
    QDoubleSpinBox,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPushButton,
    QSpinBox,
    QSplitter,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from ..head_phantom import (
    FAT_MODELS,
    HEAD_METABOLITES,
    HEAD_TISSUES,
    TRANSVERSE_DECAY_MODES,
    HeadPhantomConfig,
    HumanHeadPhantom,
    head_tissue_table,
)
from .volume_viewer import PhantomInspectorWidget
from .widgets import ExplicitAcceptDialog

SHIM_ORDERS = (
    (-1, "No shim"),
    (0, "Frequency only (0th order)"),
    (1, "Linear (1st order)"),
    (2, "Second order"),
)


class HeadPhantomDesignerDialog(ExplicitAcceptDialog):
    """Configure, preview and create a ``HumanHeadPhantom``."""

    def __init__(self, parent=None, config: Optional[HeadPhantomConfig] = None):
        super().__init__(parent)
        self.setWindowTitle("Human Head Phantom")
        self.phantom: Optional[HumanHeadPhantom] = None
        self._preview_config = None
        self._auto_preview_scheduled = False
        self._build_ui()
        self.set_config(config or HeadPhantomConfig())
        self.resize(1250, 820)

    def showEvent(self, event):
        super().showEvent(event)
        if self.phantom is None and not self._auto_preview_scheduled:
            # Build the first preview once the window is on screen, so the
            # inspector is never empty when the dialog opens.
            self._auto_preview_scheduled = True
            QTimer.singleShot(0, self.update_preview)

    # -- UI --------------------------------------------------------------
    def _build_ui(self):
        layout = QVBoxLayout(self)
        splitter = QSplitter(Qt.Horizontal)
        layout.addWidget(splitter, 1)

        controls = QWidget()
        controls_layout = QVBoxLayout(controls)
        controls_layout.setContentsMargins(0, 0, 0, 0)

        geometry = QGroupBox("Geometry")
        form = QFormLayout(geometry)
        self.name_edit = QLineEdit()
        form.addRow("Name", self.name_edit)
        self.matrix_spin = QSpinBox()
        self.matrix_spin.setRange(16, 384)
        self.matrix_spin.setSingleStep(16)
        self.matrix_spin.setToolTip(
            "Isotropic matrix (N×N×N). 128 → 1.9 mm, 256 → 0.94 mm at 24 cm FOV."
        )
        form.addRow("Matrix", self.matrix_spin)
        self.fov_spin = QDoubleSpinBox()
        self.fov_spin.setRange(20.0, 600.0)
        self.fov_spin.setDecimals(1)
        self.fov_spin.setSuffix(" mm")
        form.addRow("FOV", self.fov_spin)
        offset_row = QHBoxLayout()
        self.offset_spins = []
        for axis in "xyz":
            spin = QDoubleSpinBox()
            spin.setRange(-200.0, 200.0)
            spin.setDecimals(1)
            spin.setSuffix(" mm")
            spin.setToolTip(f"Head position along {axis} (z = head–foot = B0)")
            offset_row.addWidget(spin)
            self.offset_spins.append(spin)
        form.addRow("Head offset x/y/z", offset_row)
        self.voxel_label = QLabel()
        form.addRow("Voxel / memory", self.voxel_label)
        controls_layout.addWidget(geometry)

        physics = QGroupBox("Physics")
        form = QFormLayout(physics)
        self.field_spin = QDoubleSpinBox()
        self.field_spin.setRange(0.2, 14.1)
        self.field_spin.setDecimals(2)
        self.field_spin.setSingleStep(0.5)
        self.field_spin.setSuffix(" T")
        self.field_spin.setToolTip(
            "Relaxation times are tabulated at 1.5, 3 and 7 T and interpolated "
            "as a power law in B0."
        )
        form.addRow("Field strength", self.field_spin)
        self.decay_combo = QComboBox()
        for key, label in TRANSVERSE_DECAY_MODES.items():
            self.decay_combo.addItem(label, key)
        form.addRow("Transverse decay", self.decay_combo)
        self.fat_combo = QComboBox()
        for key, label in FAT_MODELS.items():
            self.fat_combo.addItem(label, key)
        form.addRow("Fat", self.fat_combo)
        self.water_check = QCheckBox("Tissue water")
        self.water_check.setToolTip("Off = ideal water suppression (for MRS / MRSI)")
        form.addRow(self.water_check)
        self.metabolite_check = QCheckBox(
            "Brain metabolites (" + ", ".join(m.name for m in HEAD_METABOLITES) + ")"
        )
        self.metabolite_check.setToolTip(
            "Grey/white matter concentrations (Pouwels & Frahm 1998). Each "
            "metabolite is a separate pool, which slows the simulation."
        )
        form.addRow(self.metabolite_check)
        self.susceptibility_check = QCheckBox("Susceptibility B0 map (air/bone/fat)")
        form.addRow(self.susceptibility_check)
        self.shim_combo = QComboBox()
        for order, label in SHIM_ORDERS:
            self.shim_combo.addItem(label, order)
        form.addRow("Shim over brain", self.shim_combo)
        controls_layout.addWidget(physics)

        self.table = QTableWidget(0, 7)
        self.table.setHorizontalHeaderLabels(
            [
                "Tissue",
                "PD water",
                "PD fat",
                "T1 (ms)",
                "T2 (ms)",
                "T2* (ms)",
                "Δχ (ppm)",
            ]
        )
        self.table.verticalHeader().setVisible(False)
        self.table.setEditTriggers(QTableWidget.NoEditTriggers)
        self.table.horizontalHeader().setSectionResizeMode(0, QHeaderView.Stretch)
        table_box = QGroupBox("Tissue parameters at the chosen field")
        QVBoxLayout(table_box).addWidget(self.table)
        controls_layout.addWidget(table_box, 1)

        self.preview_btn = QPushButton("Update preview")
        self.preview_btn.clicked.connect(self.update_preview)
        controls_layout.addWidget(self.preview_btn)
        splitter.addWidget(controls)

        self.inspector = PhantomInspectorWidget()
        splitter.addWidget(self.inspector)
        splitter.setSizes([480, 770])

        buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        buttons.button(QDialogButtonBox.Ok).setText("Create phantom")
        buttons.accepted.connect(self._accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)

        self.matrix_spin.valueChanged.connect(self._update_summary)
        self.fov_spin.valueChanged.connect(self._update_summary)
        self.metabolite_check.toggled.connect(self._update_summary)
        self.fat_combo.currentIndexChanged.connect(self._update_summary)
        self.water_check.toggled.connect(self._update_summary)
        self.field_spin.valueChanged.connect(self._update_table)
        self.susceptibility_check.toggled.connect(self.shim_combo.setEnabled)

    # -- config ------------------------------------------------------------
    def set_config(self, config: HeadPhantomConfig) -> None:
        self.name_edit.setText(config.name)
        self.matrix_spin.setValue(int(max(config.shape)))
        self.fov_spin.setValue(float(max(config.fov_m)) * 1e3)
        for spin, value in zip(self.offset_spins, config.head_offset_m):
            spin.setValue(value * 1e3)
        self.field_spin.setValue(config.field_strength_t)
        self.decay_combo.setCurrentIndex(
            max(0, self.decay_combo.findData(config.transverse_decay))
        )
        self.fat_combo.setCurrentIndex(
            max(0, self.fat_combo.findData(config.fat_model))
        )
        self.water_check.setChecked(config.include_water)
        self.metabolite_check.setChecked(config.include_metabolites)
        self.susceptibility_check.setChecked(config.susceptibility_b0)
        self.shim_combo.setEnabled(config.susceptibility_b0)
        self.shim_combo.setCurrentIndex(
            max(0, self.shim_combo.findData(int(config.shim_order)))
        )
        self._extra = dict(config.extra)
        self._spectral = (config.spectral_bandwidth_ppm, config.spectral_points)
        self._update_summary()
        self._update_table()

    def config(self) -> HeadPhantomConfig:
        n = int(self.matrix_spin.value())
        fov = self.fov_spin.value() / 1e3
        return HeadPhantomConfig(
            name=self.name_edit.text().strip() or "Human head",
            shape=(n, n, n),
            fov_m=(fov, fov, fov),
            field_strength_t=self.field_spin.value(),
            transverse_decay=self.decay_combo.currentData(),
            fat_model=self.fat_combo.currentData(),
            include_water=self.water_check.isChecked(),
            include_metabolites=self.metabolite_check.isChecked(),
            susceptibility_b0=self.susceptibility_check.isChecked(),
            shim_order=int(self.shim_combo.currentData()),
            head_offset_m=tuple(spin.value() / 1e3 for spin in self.offset_spins),
            spectral_bandwidth_ppm=self._spectral[0],
            spectral_points=self._spectral[1],
            extra=dict(self._extra),
        )

    def _pool_count(self) -> int:
        pools = int(self.water_check.isChecked())
        fat = self.fat_combo.currentData()
        pools += {"multipeak": 5, "single": 1}.get(fat, 0)
        if self.metabolite_check.isChecked():
            pools += len(HEAD_METABOLITES)
        return pools

    def _update_summary(self, *_):
        n = self.matrix_spin.value()
        voxel = self.fov_spin.value() / n
        # Concentration maps + water T1/T2* maps + B0 + labels, float64.
        maps = self._pool_count() + 3
        gigabytes = n**3 * maps * 8 / 1e9
        text = (
            f"{voxel:.2f} mm isotropic, {n**3 / 1e6:.1f} M voxels, ≈{gigabytes:.1f} GB"
        )
        if gigabytes > 4.0:
            text += " — large"
        self.voxel_label.setText(text)

    def _update_table(self, *_):
        table = head_tissue_table(self.field_spin.value())
        labels = [
            label
            for label in sorted(table)
            if HEAD_TISSUES[label].pd_water or HEAD_TISSUES[label].pd_fat
        ]
        self.table.setRowCount(len(labels))
        for row, label in enumerate(labels):
            entry = table[label]
            name = QTableWidgetItem(entry["name"])
            name.setData(Qt.DecorationRole, QColor(*HEAD_TISSUES[label].color))
            values = [
                f"{entry['pd_water']:.2f}",
                f"{entry['pd_fat']:.2f}" if entry["pd_fat"] else "",
                f"{entry['t1_s'] * 1e3:.0f}",
                f"{entry['t2_s'] * 1e3:.3g}",
                f"{entry['t2_star_s'] * 1e3:.3g}",
                f"{entry['chi_ppm']:+.2f}" if entry["chi_ppm"] else "",
            ]
            self.table.setItem(row, 0, name)
            for column, value in enumerate(values, start=1):
                item = QTableWidgetItem(value)
                item.setTextAlignment(Qt.AlignRight | Qt.AlignVCenter)
                self.table.setItem(row, column, item)
        self.table.resizeColumnsToContents()

    # -- build -------------------------------------------------------------
    def _build(self) -> HumanHeadPhantom:
        config = self.config()
        QApplication.setOverrideCursor(Qt.WaitCursor)
        try:
            return HumanHeadPhantom.from_config(config)
        finally:
            QApplication.restoreOverrideCursor()

    def update_preview(self) -> None:
        try:
            phantom = self._build()
        except Exception as exc:
            QMessageBox.critical(self, "Invalid head phantom", str(exc))
            return
        self.phantom = phantom
        self._preview_config = self.config().to_dict()
        self.inspector.set_phantom(phantom)

    def _accept(self):
        try:
            current = self.config().to_dict()
            if self.phantom is None or current != self._preview_config:
                self.phantom = self._build()
        except Exception as exc:
            QMessageBox.critical(self, "Invalid head phantom", str(exc))
            return
        self.accept()

    def get_phantom(self) -> Optional[HumanHeadPhantom]:
        return self.phantom
