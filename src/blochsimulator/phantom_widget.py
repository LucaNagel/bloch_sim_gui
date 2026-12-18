"""
phantom_widget.py - GUI Widget for phantom-based MRI simulation

This module provides a PyQt5 widget for creating, visualizing, and simulating
MRI phantoms using the EXISTING pulse sequences from the main GUI.

The widget integrates with BlochSimulatorGUI by:
1. Using the same sequence designer (RF pulses, gradients, timing)
2. Applying sequences to 2D/3D phantoms with spatially-varying T1/T2
3. Displaying results as images

Author: Luca Nagel
Date: 2024/2025
"""

import numpy as np
from typing import Optional, Dict, Any, Callable
from pathlib import Path

from PyQt5.QtWidgets import (
    QWidget,
    QVBoxLayout,
    QHBoxLayout,
    QGroupBox,
    QPushButton,
    QLabel,
    QComboBox,
    QSpinBox,
    QDoubleSpinBox,
    QTabWidget,
    QSplitter,
    QProgressBar,
    QCheckBox,
    QSlider,
    QFileDialog,
    QMessageBox,
    QGridLayout,
    QFrame,
    QScrollArea,
    QSizePolicy,
    QProgressDialog,
    QApplication,
    QRadioButton,
    QButtonGroup,
)
from PyQt5.QtCore import Qt, QThread, pyqtSignal, QTimer, QSignalBlocker

import pyqtgraph as pg

# Import phantom module
from .phantom import Phantom, PhantomFactory
from .phantom_design import PhantomDesign
from .paths import workspace_directory
from .spectral_phantom import SpectralPhantom
from .dynamic_phantom import DynamicSpectralPhantom
from .mouse_phantom import MousePerfusionConfig, MousePerfusionPhantom
from .ui.phantom_designer import (
    SpectralPhantomDesignerDialog,
    load_any_phantom,
)
from .ui.mouse_phantom_designer import MousePhantomDesignerDialog
from .head_phantom import HeadPhantomConfig, HumanHeadPhantom
from .motion_phantoms import (
    make_diffusion_phantom_design,
    make_perfusion_flow_phantom_design,
)
from .ui.head_phantom_designer import HeadPhantomDesignerDialog
from .ui.volume_viewer import (
    PhantomInspectorWidget,
    anatomy_label_lookup_table,
    phantom_motion_property_maps,
)
from .ui.widgets import compact_image_histogram
from .ui.default_settings import WorkspaceDefaults
from .units import NUCLEUS_GAMMA_HZ_PER_T

# Import simulator
from .simulator import BlochSimulator
from .ui.theme import set_tone


class PhantomSimulationThread(QThread):
    """Thread for running phantom simulations without blocking the GUI."""

    progress = pyqtSignal(int, str)  # progress percentage, status message
    finished = pyqtSignal(dict)
    error = pyqtSignal(str)

    def __init__(self, simulator, phantom, sequence, dt, mode=0):
        super().__init__()
        self.simulator = simulator
        self.phantom = phantom
        self.sequence = sequence
        self.dt = dt
        self.mode = mode
        self._cancel_requested = False

    def request_cancel(self):
        self._cancel_requested = True

    def run(self):
        try:
            if self._cancel_requested:
                return

            self.progress.emit(5, "Preparing phantom...")

            # Run simulation using the simulator's simulate_phantom method
            result = self.simulator.simulate_phantom(
                self.phantom, self.sequence, dt=self.dt, mode=self.mode
            )

            if self._cancel_requested:
                return

            self.progress.emit(100, "Complete")
            self.finished.emit(result)

        except Exception as e:
            import traceback

            self.error.emit(f"{str(e)}\n\n{traceback.format_exc()}")


class PhantomCreatorWidget(QGroupBox):
    """Widget for creating and configuring phantoms."""

    phantom_created = pyqtSignal(object)  # Emits Phantom object
    field_strength_changed = pyqtSignal(float)
    nucleus_changed = pyqtSignal(str)
    PHANTOM_DESIGNER_TYPE = "Phantom Designer..."
    DIFFUSION_PHANTOM_TYPE = "Diffusion Phantom (ADC / DTI)..."
    PERFUSION_PHANTOM_TYPE = "Perfusion Phantom (ASL / DCE)..."
    MOUSE_PERFUSION_TYPE = "Mouse Perfusion Phantom..."
    HEAD_PHANTOM_TYPE = "Human Head Phantom..."
    LOAD_FROM_FILE_TYPE = "Load from File..."

    def __init__(self, parent=None, settings=None):
        super().__init__("Phantom Configuration", parent)
        self.settings = settings
        self.workspace_defaults = WorkspaceDefaults.from_settings(settings)
        self.current_phantom = None
        # Name of the automatic default sphere shown while nothing is chosen.
        self.default_preview_name = None
        self.default_preview_phantom = None
        # Spectral designer dialogs contain nested PyQtGraph scenes and signal
        # cycles. Letting the last Python reference disappear after exec_() can
        # defer their destruction until an unrelated GC pass, which is unsafe
        # while another Qt worker is active on macOS. Retain them for the
        # lifetime of their parent and let Qt tear down the full tree in order.
        self._retained_spectral_designer_dialogs = []
        self._retained_mouse_designer_dialogs = []
        self._retained_head_designer_dialogs = []
        self.init_ui()

    def init_ui(self):
        layout = QVBoxLayout()

        # Phantom type selector
        type_layout = QHBoxLayout()
        type_layout.addWidget(QLabel("Type:"))
        self.type_combo = QComboBox()
        self.type_combo.addItems(
            [
                self.PHANTOM_DESIGNER_TYPE,
                self.DIFFUSION_PHANTOM_TYPE,
                self.PERFUSION_PHANTOM_TYPE,
                self.MOUSE_PERFUSION_TYPE,
                self.HEAD_PHANTOM_TYPE,
                "Shepp-Logan 2D",
                "Cylindrical 2D",
                "Multi-Tissue 2D",
                "Chemical Shift (Water/Fat)",
                "Spherical 3D",
                self.LOAD_FROM_FILE_TYPE,
            ]
        )
        self.type_combo.currentTextChanged.connect(self._on_type_changed)
        type_layout.addWidget(self.type_combo)
        layout.addLayout(type_layout)

        # Resolution
        res_layout = QHBoxLayout()
        self.resolution_label = QLabel("Matrix Size:")
        res_layout.addWidget(self.resolution_label)
        self.resolution_spin = QSpinBox()
        self.resolution_spin.setRange(8, 256)
        self.resolution_spin.setValue(32)
        self.resolution_spin.setSingleStep(8)
        self.resolution_spin.setToolTip(
            "Image matrix size (NxN). Larger = slower but more detailed."
        )
        res_layout.addWidget(self.resolution_spin)
        layout.addLayout(res_layout)

        # FOV
        fov_layout = QHBoxLayout()
        self.fov_label = QLabel("FOV:")
        fov_layout.addWidget(self.fov_label)
        self.fov_spin = QDoubleSpinBox()
        self.fov_spin.setRange(10, 1000)
        self.fov_spin.setValue(self.workspace_defaults.phantom_fov_mm[0])
        self.fov_spin.setSingleStep(10)
        self.fov_spin.setSuffix(" mm")
        self.fov_spin.setDecimals(1)
        self.fov_spin.setToolTip("Field of view in millimeters")
        fov_layout.addWidget(self.fov_spin)
        layout.addLayout(fov_layout)

        # Field strength
        field_layout = QHBoxLayout()
        self.field_label = QLabel("B0:")
        field_layout.addWidget(self.field_label)
        self.field_combo = QComboBox()
        self.field_combo.addItems(["1.5T", "3.0T", "7.0T"])
        self._set_field_strength(self.workspace_defaults.field_strength_t)
        self.field_combo.setToolTip(
            "Main magnetic field strength (affects T1/T2 values)"
        )
        self.field_combo.currentTextChanged.connect(
            lambda *_: self.field_strength_changed.emit(self.get_field_strength())
        )
        field_layout.addWidget(self.field_combo)
        layout.addLayout(field_layout)

        nucleus_layout = QHBoxLayout()
        self.nucleus_label = QLabel("Nucleus:")
        nucleus_layout.addWidget(self.nucleus_label)
        self.nucleus_combo = QComboBox()
        self.nucleus_combo.addItems(sorted(NUCLEUS_GAMMA_HZ_PER_T))
        self.set_nucleus(self.workspace_defaults.phantom_nucleus)
        self.nucleus_combo.setToolTip(
            "Shared reference nucleus used by Free Mode, Phantom and Sequence Mode"
        )
        self.nucleus_combo.currentTextChanged.connect(self.nucleus_changed)
        nucleus_layout.addWidget(self.nucleus_combo)
        layout.addLayout(nucleus_layout)

        # Tissue type (for single-tissue phantoms)
        self.tissue_layout = QHBoxLayout()
        self.tissue_label = QLabel("Tissue:")
        self.tissue_layout.addWidget(self.tissue_label)
        self.tissue_combo = QComboBox()
        self.tissue_combo.addItems(
            ["gray_matter", "white_matter", "csf", "fat", "muscle", "blood"]
        )
        self.tissue_combo.setCurrentText("gray_matter")
        self.tissue_layout.addWidget(self.tissue_combo)
        layout.addLayout(self.tissue_layout)

        # Create button
        btn_layout = QHBoxLayout()
        self.create_btn = QPushButton("Create Phantom")
        self.create_btn.clicked.connect(self.create_phantom)
        self.create_btn.setStyleSheet("font-weight: bold;")
        btn_layout.addWidget(self.create_btn)

        self.edit_btn = QPushButton("Edit Current...")
        self.edit_btn.clicked.connect(self.edit_current_phantom)
        self.edit_btn.setToolTip(
            "Reopen the current spectral phantom with its unsaved shape design"
        )
        self.edit_btn.setVisible(False)
        btn_layout.addWidget(self.edit_btn)

        self.save_btn = QPushButton("Save...")
        self.save_btn.clicked.connect(self.save_phantom)
        self.save_btn.setEnabled(False)
        self.save_btn.setVisible(False)
        btn_layout.addWidget(self.save_btn)
        layout.addLayout(btn_layout)

        # Info display
        self.info_label = QLabel("Click 'Create Phantom' to begin")
        self.info_label.setWordWrap(True)
        set_tone(self.info_label, "muted", "font-style: italic; padding: 5px;")
        layout.addWidget(self.info_label)

        self.setLayout(layout)
        self._on_type_changed(self.type_combo.currentText())

    def _on_type_changed(self, type_name: str):
        """Update UI based on selected phantom type."""
        external_editor = type_name in {
            self.PHANTOM_DESIGNER_TYPE,
            self.DIFFUSION_PHANTOM_TYPE,
            self.PERFUSION_PHANTOM_TYPE,
            self.MOUSE_PERFUSION_TYPE,
            self.HEAD_PHANTOM_TYPE,
            self.LOAD_FROM_FILE_TYPE,
        }
        for widget in (
            self.resolution_label,
            self.resolution_spin,
            self.fov_label,
            self.fov_spin,
            self.field_label,
            self.field_combo,
            self.nucleus_label,
            self.nucleus_combo,
        ):
            widget.setVisible(not external_editor)
        # Show/hide tissue selector
        single_tissue_types = ["Cylindrical 2D", "Spherical 3D"]
        show_tissue = type_name in single_tissue_types
        self.tissue_label.setVisible(show_tissue)
        self.tissue_combo.setVisible(show_tissue)

        # Limit resolution for 3D
        if "3D" in type_name:
            self.resolution_spin.setMaximum(64)
            if self.resolution_spin.value() > 64:
                self.resolution_spin.setValue(32)
        else:
            self.resolution_spin.setMaximum(256)
        if type_name in {
            self.PHANTOM_DESIGNER_TYPE,
            self.DIFFUSION_PHANTOM_TYPE,
            self.PERFUSION_PHANTOM_TYPE,
            self.MOUSE_PERFUSION_TYPE,
            self.HEAD_PHANTOM_TYPE,
        }:
            action_text = "Create New..."
        elif type_name == self.LOAD_FROM_FILE_TYPE:
            action_text = "Load Phantom..."
        else:
            action_text = "Create Phantom"
        self.create_btn.setText(action_text)
        if self.current_phantom is None:
            self.info_label.setText(self._empty_hint())
        self._update_edit_button()

    def get_field_strength(self) -> float:
        text = self.field_combo.currentText().replace("T", "").strip()
        try:
            value = float(text)
        except ValueError:
            # QComboBox can briefly have no current item while project state
            # is being restored. Keep shared-workspace synchronization safe.
            value = float(self.workspace_defaults.field_strength_t)
        return value

    def _set_field_strength(self, value_t: float) -> None:
        text = f"{float(value_t):g}T"
        index = self.field_combo.findText(text)
        if index < 0:
            self.field_combo.addItem(text)
            index = self.field_combo.count() - 1
        self.field_combo.setCurrentIndex(index)

    def set_field_strength(self, value_t: float) -> None:
        """Apply the shared B0 value used across the focused workspaces."""
        self._set_field_strength(value_t)

    def get_nucleus(self) -> str:
        """Return the shared reference nucleus."""
        nucleus = self.nucleus_combo.currentText().strip()
        return nucleus if nucleus in NUCLEUS_GAMMA_HZ_PER_T else "H1"

    def set_nucleus(self, nucleus: str) -> None:
        """Apply the shared reference nucleus."""
        index = self.nucleus_combo.findText(str(nucleus).strip())
        if index >= 0:
            self.nucleus_combo.setCurrentIndex(index)

    def create_phantom(self):
        """Create phantom based on current settings."""
        phantom_type = self.type_combo.currentText()

        if phantom_type == self.LOAD_FROM_FILE_TYPE:
            self.load_phantom()
            return
        if phantom_type == self.PHANTOM_DESIGNER_TYPE:
            self._open_spectral_designer()
            return
        if phantom_type == self.DIFFUSION_PHANTOM_TYPE:
            self._open_spectral_designer(
                design=make_diffusion_phantom_design(
                    field_strength_t=self.get_field_strength()
                ),
                initial_tab="diffusion",
            )
            return
        if phantom_type == self.PERFUSION_PHANTOM_TYPE:
            self._open_spectral_designer(
                design=make_perfusion_flow_phantom_design(
                    field_strength_t=self.get_field_strength()
                ),
                initial_tab="perfusion",
            )
            return
        if phantom_type == self.MOUSE_PERFUSION_TYPE:
            self._open_mouse_designer()
            return
        if phantom_type == self.HEAD_PHANTOM_TYPE:
            self._open_head_designer()
            return

        try:
            n = self.resolution_spin.value()
            fov_mm = self.fov_spin.value()
            fov_m = fov_mm / 1000.0
            field = self.get_field_strength()
            tissue = self.tissue_combo.currentText()

            if phantom_type == "Shepp-Logan 2D":
                phantom = PhantomFactory.shepp_logan_2d(n, fov_m, field)
            elif phantom_type == "Cylindrical 2D":
                phantom = PhantomFactory.cylindrical_2d(n, fov_m, tissue, field)
            elif phantom_type == "Multi-Tissue 2D":
                phantom = PhantomFactory.multi_tissue_2d(n, fov_m, field)
            elif phantom_type == "Chemical Shift (Water/Fat)":
                phantom = PhantomFactory.chemical_shift_phantom(n, fov_m, field)
            elif phantom_type == "Spherical 3D":
                phantom = PhantomFactory.spherical_3d(n, fov_m, tissue, field)
            else:
                return

            phantom.metadata["nucleus"] = self.get_nucleus()

            self.current_phantom = phantom
            self._update_info()
            self.save_btn.setEnabled(True)
            self.save_btn.setVisible(True)
            self._update_edit_button()
            self.phantom_created.emit(phantom)

        except Exception as e:
            QMessageBox.critical(self, "Error", f"Failed to create phantom:\n{e}")

    def load_phantom(self):
        """Load phantom from file."""
        filename, _ = QFileDialog.getOpenFileName(
            self,
            "Load Phantom",
            str(workspace_directory("phantoms")),
            "Phantom Files (*.npz *.h5 *.hdf5 *.nc);;All Files (*)",
        )
        if filename:
            try:
                phantom = load_any_phantom(filename)
                self.current_phantom = phantom
                if isinstance(phantom, MousePerfusionPhantom):
                    self._set_field_strength(phantom.field_strength)
                    self.set_nucleus(phantom.nucleus)
                    self.type_combo.setCurrentText(self.MOUSE_PERFUSION_TYPE)
                elif isinstance(phantom, HumanHeadPhantom):
                    self._set_field_strength(phantom.field_strength)
                    self.set_nucleus(phantom.nucleus)
                    self.type_combo.setCurrentText(self.HEAD_PHANTOM_TYPE)
                elif isinstance(phantom, (SpectralPhantom, DynamicSpectralPhantom)):
                    self._set_field_strength(phantom.field_strength)
                    self.set_nucleus(phantom.nucleus)
                    self.type_combo.setCurrentText(self.PHANTOM_DESIGNER_TYPE)
                else:
                    field_strength = phantom.metadata.get(
                        "field_strength_t", phantom.metadata.get("field_strength")
                    )
                    if field_strength is not None:
                        self._set_field_strength(field_strength)
                    self.set_nucleus(
                        phantom.metadata.get("nucleus", self.get_nucleus())
                    )
                self._update_info()
                self.save_btn.setEnabled(True)
                self.save_btn.setVisible(True)
                self._update_edit_button()
                self.phantom_created.emit(phantom)
            except Exception as e:
                QMessageBox.critical(self, "Error", f"Failed to load phantom:\n{e}")

    def save_phantom(self):
        """Save current phantom to file."""
        if self.current_phantom is None:
            return

        filename, _ = QFileDialog.getSaveFileName(
            self,
            "Save Phantom",
            str(workspace_directory("phantoms") / f"{self.current_phantom.name}.npz"),
            "NumPy Archive (*.npz);;HDF5 File (*.h5);;xarray NetCDF (*.nc)",
        )
        if filename:
            try:
                self.current_phantom.save(filename)
                QMessageBox.information(self, "Saved", f"Phantom saved to:\n{filename}")
            except Exception as e:
                QMessageBox.critical(self, "Error", f"Failed to save phantom:\n{e}")

    def _open_spectral_designer(self, design=None, *, initial_tab=None):
        sequence_widget = getattr(self.window(), "sequence_simulation_widget", None)
        sequence_reference_ppm = (
            None
            if sequence_widget is None
            else sequence_widget.sequence_reference_ppm.value()
        )
        dialog = SpectralPhantomDesignerDialog(
            self,
            design=design,
            settings=self.settings,
            sequence_reference_ppm=sequence_reference_ppm,
            sequence_geometry=(
                None
                if sequence_widget is None
                else sequence_widget.current_sequence_geometry()
            ),
        )
        if initial_tab == "diffusion":
            dialog.tabs.setCurrentWidget(dialog.diffusion_tab)
        elif initial_tab == "perfusion":
            dialog.tabs.setCurrentWidget(dialog.perfusion_tab)
        if design is None:
            dialog.design.field_strength_t = self.get_field_strength()
            dialog.field_strength_t.setValue(self.get_field_strength())
            dialog.design.nucleus = self.get_nucleus()
            dialog.nucleus.setCurrentText(self.get_nucleus())
        self._retained_spectral_designer_dialogs.append(dialog)

        # Do not use QDialog.exec_() here. The nested modal event loop can leave
        # this OpenGL-heavy dialog as an unpainted native window on macOS when
        # the application shares OpenGL contexts. QDialog.open() keeps normal
        # application event processing active while remaining window-modal.
        dialog.accepted.connect(
            lambda selected_dialog=dialog: self._spectral_designer_accepted(
                selected_dialog
            )
        )
        dialog.open()

    @staticmethod
    def _default_sequence_design(sequence_widget):
        """Return the design of the automatic default sphere, if one is in use."""
        if sequence_widget is None:
            return None
        phantom = sequence_widget._default_sequence_phantom()
        if phantom is None:
            return None
        try:
            return PhantomDesign.from_phantom(phantom)
        except ValueError:
            return None

    def _spectral_designer_accepted(self, dialog):
        """Install the phantom produced by an asynchronously opened designer."""
        phantom = dialog.get_phantom()
        if phantom is None:
            return
        phantom.metadata["sequence_reference_ppm"] = dialog.sequence_reference_ppm
        self.current_phantom = phantom
        self._set_field_strength(phantom.field_strength)
        self.set_nucleus(phantom.nucleus)
        self._update_info()
        self.save_btn.setEnabled(True)
        self.save_btn.setVisible(True)
        self._update_edit_button()
        self.phantom_created.emit(phantom)

    def _open_mouse_designer(self, config=None):
        dialog = MousePhantomDesignerDialog(
            self,
            config=config,
            settings=self.settings,
        )
        if config is None:
            dialog.field_strength.setValue(self.get_field_strength())
        self._retained_mouse_designer_dialogs.append(dialog)
        dialog.accepted.connect(
            lambda selected_dialog=dialog: self._mouse_designer_accepted(
                selected_dialog
            )
        )
        dialog.open()

    def _mouse_designer_accepted(self, dialog):
        """Install a mouse phantom produced by the non-blocking editor."""
        phantom = dialog.get_phantom()
        if phantom is None:
            return
        self.current_phantom = phantom
        self._set_field_strength(phantom.field_strength)
        self.set_nucleus(phantom.nucleus)
        self.type_combo.setCurrentText(self.MOUSE_PERFUSION_TYPE)
        self._update_info()
        self.save_btn.setEnabled(True)
        self.save_btn.setVisible(True)
        self._update_edit_button()
        self.phantom_created.emit(phantom)

    def _open_head_designer(self, config=None):
        if config is None:
            config = HeadPhantomConfig(field_strength_t=self.get_field_strength())
        dialog = HeadPhantomDesignerDialog(self, config=config)
        self._retained_head_designer_dialogs.append(dialog)
        dialog.accepted.connect(
            lambda selected_dialog=dialog: self._head_designer_accepted(selected_dialog)
        )
        dialog.open()

    def _head_designer_accepted(self, dialog):
        """Install a head phantom produced by the non-blocking editor."""
        phantom = dialog.get_phantom()
        if phantom is None:
            return
        self.current_phantom = phantom
        self._set_field_strength(phantom.field_strength)
        self.set_nucleus(phantom.nucleus)
        self.type_combo.setCurrentText(self.HEAD_PHANTOM_TYPE)
        self._update_info()
        self.save_btn.setEnabled(True)
        self.save_btn.setVisible(True)
        self._update_edit_button()
        self.phantom_created.emit(phantom)

    def set_workspace_defaults(self, defaults: WorkspaceDefaults) -> None:
        """Use newly saved defaults for subsequent phantom creation."""
        self.workspace_defaults = defaults
        self.fov_spin.setValue(defaults.phantom_fov_mm[0])
        self._set_field_strength(defaults.field_strength_t)
        self.set_nucleus(defaults.phantom_nucleus)

    def _default_preview_design(self):
        """Design of the sequence's default sphere while no phantom is chosen."""
        if self.current_phantom is not None:
            return None
        sequence_widget = getattr(self.window(), "sequence_simulation_widget", None)
        design = self._default_sequence_design(sequence_widget)
        if design is None and self.default_preview_phantom is not None:
            try:
                design = PhantomDesign.from_phantom(self.default_preview_phantom)
            except ValueError:
                design = None
        return design

    def edit_current_phantom(self):
        """Reopen editable in-memory shape metadata without requiring a save."""
        if self.current_phantom is None:
            # The default sphere the sequence simulates counts as loaded.
            design = self._default_preview_design()
            if design is not None:
                self._open_spectral_designer(design=design)
            return
        if isinstance(self.current_phantom, MousePerfusionPhantom):
            self._open_mouse_designer(
                config=MousePerfusionConfig.from_dict(
                    self.current_phantom.config.to_dict()
                )
            )
            return
        if isinstance(self.current_phantom, HumanHeadPhantom):
            self._open_head_designer(config=self.current_phantom.head_config)
            return
        if not isinstance(
            self.current_phantom, (SpectralPhantom, DynamicSpectralPhantom)
        ):
            QMessageBox.information(
                self,
                "Phantom is not editable",
                "Only phantoms created with Phantom Designer can be reopened here.",
            )
            return
        try:
            design = PhantomDesign.from_phantom(self.current_phantom)
        except ValueError as exc:
            QMessageBox.information(self, "Phantom is not editable", str(exc))
            return
        self._open_spectral_designer(design=design)

    def _update_edit_button(self):
        editable = False
        expected_type = self.PHANTOM_DESIGNER_TYPE
        if isinstance(self.current_phantom, MousePerfusionPhantom):
            editable = True
            expected_type = self.MOUSE_PERFUSION_TYPE
        elif isinstance(self.current_phantom, HumanHeadPhantom):
            editable = True
            expected_type = self.HEAD_PHANTOM_TYPE
        elif isinstance(
            self.current_phantom, (SpectralPhantom, DynamicSpectralPhantom)
        ):
            try:
                PhantomDesign.from_phantom(self.current_phantom)
                editable = True
            except ValueError:
                pass
        elif self.default_preview_phantom is not None:
            try:
                PhantomDesign.from_phantom(self.default_preview_phantom)
                editable = True
            except ValueError:
                pass
        editable_types = {expected_type}
        if expected_type == self.PHANTOM_DESIGNER_TYPE:
            editable_types |= {
                self.DIFFUSION_PHANTOM_TYPE,
                self.PERFUSION_PHANTOM_TYPE,
            }
        self.edit_btn.setVisible(
            editable and self.type_combo.currentText() in editable_types
        )
        self.edit_btn.setEnabled(editable)

    def _empty_hint(self) -> str:
        action_text = self.create_btn.text()
        return f"Click '{action_text}' to begin"

    def show_default_preview(
        self, name: Optional[str], phantom: Optional[Phantom] = None
    ) -> None:
        """Treat the sequence's automatic default as the loaded phantom."""
        self.default_preview_name = name
        self.default_preview_phantom = phantom
        if self.current_phantom is None:
            self._update_info()
            self._update_edit_button()

    def _update_info(self):
        """Update info label with phantom details."""
        p = self.current_phantom
        if p is None and self.default_preview_phantom is not None:
            p = self.default_preview_phantom
        if p is not None:
            t1_active = p.t1_map[p.mask]
            t2_active = p.t2_map[p.mask]
            default_note = ""
            if self.current_phantom is None:
                default_note = (
                    "<br><i>Sequence default. 'Edit Current...' changes it, "
                    "'Create New...' starts a new phantom.</i>"
                )
            self.info_label.setText(
                f"<b>{p.name}</b><br>"
                f"Shape: {p.shape}<br>"
                f"Active voxels: {p.n_active} / {p.nvoxels}<br>"
                f"T1: {t1_active.min()*1000:.0f} - {t1_active.max()*1000:.0f} ms<br>"
                f"T2: {t2_active.min()*1000:.0f} - {t2_active.max()*1000:.0f} ms"
                f"{default_note}"
            )
            self.info_label.setStyleSheet(
                "color: #006400; padding: 5px; background: #f0fff0; border-radius: 3px;"
            )
        else:
            self.info_label.setText(self._empty_hint())
            set_tone(self.info_label, "muted", "font-style: italic; padding: 5px;")


class PhantomViewerWidget(QWidget):
    """Widget for visualizing phantom property maps and simulation results."""

    def __init__(self):
        super().__init__()
        self.phantom = None
        self.result = None
        self.init_ui()

    def init_ui(self):
        layout = QVBoxLayout()

        # Tab widget for different views
        self.tabs = QTabWidget()
        tabs_font = self.tabs.tabBar().font()
        tabs_font.setBold(True)
        self.tabs.tabBar().setFont(tabs_font)

        # === PHANTOM PROPERTIES TAB ===
        prop_widget = QWidget()
        prop_layout = QVBoxLayout()

        overview_layout = QHBoxLayout()
        self.property_overview_views = {}
        for title in (
            "T1 Map",
            "T2 Map",
            "Proton Density",
            "Off-resonance (dF)",
            "Mask",
        ):
            panel = QWidget()
            panel_layout = QVBoxLayout(panel)
            panel_layout.setContentsMargins(0, 0, 0, 0)
            label = QLabel(title)
            label.setAlignment(Qt.AlignCenter)
            panel_layout.addWidget(label)
            view = pg.ImageView()
            self._configure_property_image_view(view, compact=True)
            # Diverging seismic colormap for off-resonance
            if title == "Off-resonance (dF)":
                view.setColorMap(pg.colormap.get("seismic", source="matplotlib"))
            view.setMinimumWidth(130)
            panel_layout.addWidget(view)
            self.property_overview_views[title] = view
            overview_layout.addWidget(panel)
        prop_layout.addLayout(overview_layout)

        # Property selector
        prop_select_layout = QHBoxLayout()
        prop_select_layout.addWidget(QLabel("Display:"))
        self.prop_combo = QComboBox()
        self.prop_combo.addItems(self.PROPERTY_VIEWS)
        self.prop_combo.currentTextChanged.connect(self._update_property_view)
        prop_select_layout.addWidget(self.prop_combo)
        prop_select_layout.addStretch()
        prop_layout.addLayout(prop_select_layout)

        # Property image view
        self.prop_image = pg.ImageView()
        self._configure_property_image_view(self.prop_image, compact=False)
        prop_layout.addWidget(self.prop_image)

        self.prop_info = QLabel("")
        self.prop_info.setAlignment(Qt.AlignCenter)
        prop_layout.addWidget(self.prop_info)

        prop_widget.setLayout(prop_layout)
        self.tabs.addTab(prop_widget, "Phantom Properties")

        self.volume_inspector = PhantomInspectorWidget()
        self.tabs.addTab(self.volume_inspector, "3D / Frequency")

        # === SIMULATION RESULTS TAB ===
        result_widget = QWidget()
        result_layout = QVBoxLayout()

        # Result selector
        result_select_layout = QHBoxLayout()
        result_select_layout.addWidget(QLabel("Display:"))
        self.result_combo = QComboBox()
        self.result_combo.addItems(
            [
                "|Mxy| (Transverse)",
                "Mx",
                "My",
                "Mz (Longitudinal)",
                "|Signal|",
                "Phase (rad)",
            ]
        )
        self.result_combo.currentTextChanged.connect(self._update_result_view)
        result_select_layout.addWidget(self.result_combo)
        result_select_layout.addStretch()
        result_layout.addLayout(result_select_layout)

        # Time slider (for time-resolved)
        time_layout = QHBoxLayout()
        time_layout.addWidget(QLabel("Time:"))
        self.time_slider = QSlider(Qt.Horizontal)
        self.time_slider.setRange(0, 0)
        self.time_slider.setValue(0)
        self.time_slider.valueChanged.connect(self._update_result_view)
        self.time_slider.setEnabled(False)
        time_layout.addWidget(self.time_slider)
        self.time_label = QLabel("Endpoint")
        time_layout.addWidget(self.time_label)
        result_layout.addLayout(time_layout)

        # Result image view
        self.result_image = pg.ImageView()
        self.result_image.ui.roiBtn.hide()
        self.result_image.ui.menuBtn.hide()
        compact_image_histogram(self.result_image)
        result_layout.addWidget(self.result_image)

        self.result_info = QLabel("")
        self.result_info.setAlignment(Qt.AlignCenter)
        result_layout.addWidget(self.result_info)

        result_widget.setLayout(result_layout)
        self.tabs.addTab(result_widget, "Spatial Maps")

        # === RECEIVED SIGNAL TAB ===
        signal_widget = QWidget()
        signal_layout = QVBoxLayout()

        # Info label
        signal_info_layout = QHBoxLayout()
        signal_info_layout.addWidget(
            QLabel(
                "<b>Received Signal</b> - Sum of all voxel signals (what an RF coil would measure)"
            )
        )
        signal_info_layout.addStretch()
        signal_layout.addLayout(signal_info_layout)

        # Signal magnitude plot
        self.signal_mag_plot = pg.PlotWidget(title="Signal Magnitude |S(t)|")
        self.signal_mag_plot.setLabel("left", "|Signal|", units="a.u.")
        self.signal_mag_plot.setLabel("bottom", "Time", units="ms")
        self.signal_mag_plot.showGrid(x=True, y=True, alpha=0.3)
        self.signal_mag_plot.addLegend()
        signal_layout.addWidget(self.signal_mag_plot)

        # Signal components plot (real/imag)
        self.signal_components_plot = pg.PlotWidget(title="Signal Components")
        self.signal_components_plot.setLabel("left", "Signal", units="a.u.")
        self.signal_components_plot.setLabel("bottom", "Time", units="ms")
        self.signal_components_plot.showGrid(x=True, y=True, alpha=0.3)
        self.signal_components_plot.addLegend()
        signal_layout.addWidget(self.signal_components_plot)

        # Signal statistics
        self.signal_stats_label = QLabel("")
        self.signal_stats_label.setAlignment(Qt.AlignCenter)
        self.signal_stats_label.setStyleSheet(
            "padding: 5px; background: palette(alternate-base); border-radius: 3px;"
        )
        signal_layout.addWidget(self.signal_stats_label)

        signal_widget.setLayout(signal_layout)
        self.tabs.addTab(signal_widget, "Received Signal")

        layout.addWidget(self.tabs)
        self.setLayout(layout)

    def refresh_spectrum(self):
        """Refresh the selected-voxel spectrum and its sequence-reference line."""
        self.volume_inspector._update_spectrum()

    @staticmethod
    def _configure_property_image_view(view, *, compact: bool):
        view.ui.roiBtn.hide()
        view.ui.menuBtn.hide()
        view.getView().setAspectLocked(True)
        compact_image_histogram(view)

    PROPERTY_VIEWS = (
        "T1 Map",
        "T2 Map",
        "Proton Density",
        "Off-resonance (dF)",
        "Mask",
    )

    def _update_property_choices(self, phantom) -> None:
        """Offer the anatomy labels and motion/DCE maps of the phantom."""
        has_labels = getattr(phantom, "anatomy_labels", None) is not None
        views = list(self.PROPERTY_VIEWS)
        if has_labels:
            views.insert(0, "Anatomy labels")
        self._motion_property_maps = {
            label: (arr, unit)
            for label, arr, unit in phantom_motion_property_maps(phantom)
        }
        for label in self._motion_property_maps:
            views.append(label)
        current = self.prop_combo.currentText()
        with QSignalBlocker(self.prop_combo):
            self.prop_combo.clear()
            self.prop_combo.addItems(views)
            if has_labels:
                self.prop_combo.setCurrentIndex(0)
            elif current in views:
                self.prop_combo.setCurrentText(current)

    def set_phantom(self, phantom: Optional[Phantom]):
        """Set phantom to display."""
        self.phantom = phantom
        self._update_property_choices(phantom)
        self._update_property_overview()
        self._update_property_view()
        if phantom is not None:
            self.volume_inspector.set_phantom(phantom)

        # Switch to properties tab
        self.tabs.setCurrentIndex(1 if hasattr(phantom, "species") else 0)

    def set_result(self, result: Optional[Dict], phantom: Optional[Phantom] = None):
        """Set simulation result to display."""
        self.result = result
        if phantom is not None:
            self.phantom = phantom

        if result is None:
            self.result_image.clear()
            self.time_slider.setEnabled(False)
            self.result_info.setText("")
            return

        # Check if time-resolved
        mx = result.get("mx")
        if mx is not None and self.phantom is not None:
            if mx.ndim > len(self.phantom.shape):
                # Time-resolved
                ntime = mx.shape[0]
                self.time_slider.setEnabled(True)
                self.time_slider.setRange(0, ntime - 1)
                self.time_slider.setValue(ntime - 1)
            else:
                self.time_slider.setEnabled(False)
                self.time_slider.setRange(0, 0)

        self._update_result_view()
        self._update_signal_plot()

        # Switch to signal tab for time-resolved, results tab for endpoint
        if self.time_slider.isEnabled():
            self.tabs.setCurrentIndex(3)  # Signal tab
        else:
            self.tabs.setCurrentIndex(2)  # Spatial maps tab

    def _update_property_view(self):
        """Update property map display."""
        if self.phantom is None:
            self.prop_image.clear()
            self.prop_info.setText("No phantom loaded")
            return

        view = self.prop_combo.currentText()
        if view == "Anatomy labels":
            self.prop_info.setText(self._display_anatomy_labels(self.prop_image))
            return
        # Restore the default grey scale after the tissue colour table.
        self.prop_image.ui.histogram.gradient.loadPreset("grey")
        try:
            data, unit = self._property_map_data(view)
        except AttributeError:
            self.prop_image.clear()
            self.prop_info.setText("No data")
            return

        text = self._display_property_map(self.prop_image, data, unit)
        self.prop_info.setText(text)

    def _display_anatomy_labels(self, image_view) -> str:
        """Show the central axial slice of the tissue labels in their colours."""
        labels = np.asarray(self.phantom.anatomy_labels)
        mask = np.asarray(self.phantom.mask, dtype=bool)
        if labels.ndim == 3:
            slice_idx = labels.shape[2] // 2
            labels = labels[:, :, slice_idx]
            mask = mask[:, :, slice_idx]
        lookup = anatomy_label_lookup_table(self.phantom)
        if lookup is None:
            image_view.ui.histogram.gradient.loadPreset("grey")
            maximum = float(max(1, np.max(labels)))
        else:
            maximum = float(len(lookup) - 1)
            image_view.setColorMap(
                pg.ColorMap(np.linspace(0.0, 1.0, len(lookup)), lookup)
            )
        display = np.where(mask, labels, 0).astype(float)
        fov_x, fov_y = (float(value) for value in self.phantom.fov[:2])
        image_view.setImage(
            display,
            autoLevels=False,
            levels=(0.0, maximum),
            autoHistogramRange=False,
            pos=(-fov_x * 500.0, -fov_y * 500.0),
            scale=(
                fov_x * 1000.0 / display.shape[0],
                fov_y * 1000.0 / display.shape[1],
            ),
        )
        image_view.ui.histogram.setHistogramRange(0.0, maximum)
        image_view.getView().autoRange()
        names = getattr(self.phantom, "tissue_label_names", {})
        present = [
            names.get(int(label), str(int(label)))
            for label in np.unique(display)
            if int(label) != 0
        ]
        return "Tissues in the central slice: " + (", ".join(present) or "none")

    def _update_property_overview(self):
        if not hasattr(self, "property_overview_views"):
            return
        if self.phantom is None:
            for view in self.property_overview_views.values():
                view.clear()
            return
        for title, image_view in self.property_overview_views.items():
            try:
                data, unit = self._property_map_data(title)
            except AttributeError:
                image_view.clear()
                continue
            self._display_property_map(image_view, data, unit)

    def _property_map_data(self, view):
        if "T1" in view:
            return self.phantom.t1_map * 1000, "ms"
        if "T2" in view:
            return self.phantom.t2_map * 1000, "ms"
        if "Proton" in view:
            return self.phantom.pd_map, ""
        if "dF" in view or "Off" in view:
            if hasattr(self.phantom, "df_map"):
                return self.phantom.df_map, "Hz"
            return self.phantom.effective_df_map, "Hz"
        if "Mask" in view:
            return self.phantom.mask.astype(float), ""
        if view in getattr(self, "_motion_property_maps", {}):
            return self._motion_property_maps[view]
        raise AttributeError(view)

    def _display_property_map(self, image_view, data, unit):
        # Handle 3D (show middle slice)
        values = np.asarray(data)
        display_data = values.copy()
        mask_2d = self.phantom.mask

        if values.ndim == 3:
            slice_idx = values.shape[2] // 2
            display_data = values[:, :, slice_idx]
            mask_2d = self.phantom.mask[:, :, slice_idx]

        valid = values[self.phantom.mask & np.isfinite(values)]
        if valid.size > 0:
            low = float(valid.min())
            high = float(valid.max())
            span = high - low
            padding = (
                max(1e-6, abs(low) * 1e-3)
                if np.isclose(low, high)
                else max(1e-12, 0.05 * span)
            )
            background = low - padding
            levels = (background, high if high > background else low + padding)
            display = np.where(mask_2d, display_data, background)
            display = np.nan_to_num(
                display,
                copy=True,
                nan=background,
                posinf=levels[1],
                neginf=background,
            )
            fov_x, fov_y = (float(value) for value in self.phantom.fov[:2])
            image_view.setImage(
                display,
                autoLevels=False,
                levels=levels,
                autoHistogramRange=False,
                pos=(-fov_x * 500.0, -fov_y * 500.0),
                scale=(
                    fov_x * 1000.0 / display.shape[0],
                    fov_y * 1000.0 / display.shape[1],
                ),
            )
            image_view.ui.histogram.setHistogramRange(*levels)
            image_view.getView().autoRange()
            return f"Range: {valid.min():.2f} - {valid.max():.2f} {unit}"
        image_view.clear()
        return "No data"

    def _update_result_view(self):
        """Update simulation result display."""
        if self.result is None or self.phantom is None:
            self.result_image.clear()
            self.result_info.setText("No simulation results")
            return

        mx = self.result.get("mx")
        my = self.result.get("my")
        mz = self.result.get("mz")
        signal = self.result.get("signal")
        time_arr = self.result.get("time")

        if mx is None:
            return

        # Get time index
        time_idx = self.time_slider.value() if self.time_slider.isEnabled() else -1

        # Extract data at time point
        if mx.ndim > len(self.phantom.shape) and time_idx >= 0:
            mx_t = mx[time_idx]
            my_t = my[time_idx]
            mz_t = mz[time_idx]
            sig_t = (
                signal[time_idx]
                if signal is not None and signal.ndim > len(self.phantom.shape)
                else signal
            )

            # Update time label
            if time_arr is not None and time_idx < len(time_arr):
                self.time_label.setText(f"{time_arr[time_idx]*1000:.2f} ms")
        else:
            mx_t, my_t, mz_t = mx, my, mz
            sig_t = signal
            self.time_label.setText("Endpoint")

        # Calculate display data
        view = self.result_combo.currentText()

        if "|Mxy|" in view or "Transverse" in view:
            data = np.sqrt(mx_t**2 + my_t**2)
            label = "|Mxy|"
        elif view == "Mx":
            data = mx_t
            label = "Mx"
        elif view == "My":
            data = my_t
            label = "My"
        elif "Mz" in view:
            data = mz_t
            label = "Mz"
        elif "|Signal|" in view:
            if sig_t is not None:
                data = np.abs(sig_t)
            else:
                data = np.sqrt(mx_t**2 + my_t**2) * self.phantom.pd_map
            label = "|Signal|"
        elif "Phase" in view:
            data = np.arctan2(my_t, mx_t)
            label = "Phase"
        else:
            return

        # Handle 3D
        mask_2d = self.phantom.mask
        if data.ndim == 3:
            slice_idx = data.shape[2] // 2
            data = data[:, :, slice_idx]
            mask_2d = self.phantom.mask[:, :, slice_idx]

        # Mask background
        display_data = np.where(mask_2d, data, np.nan)

        self.result_image.setImage(display_data.T, autoLevels=True)

        # Update info
        valid = data[mask_2d]
        if len(valid) > 0:
            self.result_info.setText(
                f"{label}: min={valid.min():.4f}, max={valid.max():.4f}, mean={valid.mean():.4f}"
            )
        else:
            self.result_info.setText("No data")

    def _update_signal_plot(self):
        """Update the received signal plots."""
        if self.result is None:
            self.signal_mag_plot.clear()
            self.signal_components_plot.clear()
            self.signal_stats_label.setText("No simulation results")
            return

        # Get received signal (summed over all voxels)
        received_signal = self.result.get("received_signal")
        time_arr = self.result.get("time")

        if received_signal is None or time_arr is None:
            self.signal_stats_label.setText(
                "No received signal data (use time-resolved mode)"
            )
            return

        # Check if it's a scalar (endpoint mode)
        if np.isscalar(received_signal) or received_signal.ndim == 0:
            self.signal_mag_plot.clear()
            self.signal_components_plot.clear()
            self.signal_stats_label.setText(
                f"Endpoint signal: |S| = {np.abs(received_signal):.4f}, "
                f"Phase = {np.angle(received_signal)*180/np.pi:.1f}°"
            )
            return

        # Time in ms
        time_ms = np.asarray(time_arr) * 1000

        # Ensure arrays match
        npts = min(len(time_ms), len(received_signal))
        time_ms = time_ms[:npts]
        received_signal = received_signal[:npts]

        # Clear plots
        self.signal_mag_plot.clear()
        self.signal_components_plot.clear()

        # Plot magnitude
        magnitude = np.abs(received_signal)
        self.signal_mag_plot.plot(
            time_ms, magnitude, pen=pg.mkPen("c", width=2), name="|S(t)|"
        )

        # Plot real and imaginary components
        self.signal_components_plot.plot(
            time_ms, np.real(received_signal), pen=pg.mkPen("g", width=2), name="Real"
        )
        self.signal_components_plot.plot(
            time_ms, np.imag(received_signal), pen=pg.mkPen("r", width=2), name="Imag"
        )

        # Statistics
        max_mag = np.max(magnitude)
        max_idx = np.argmax(magnitude)
        max_time = time_ms[max_idx] if max_idx < len(time_ms) else 0
        final_mag = magnitude[-1] if len(magnitude) > 0 else 0

        self.signal_stats_label.setText(
            f"Peak: |S|={max_mag:.4f} at t={max_time:.2f} ms | "
            f"Final: |S|={final_mag:.4f} | "
            f"Total points: {npts}"
        )


class PhantomWidget(QWidget):
    """
    Main widget for phantom-based MRI simulation.

    This widget integrates with the main BlochSimulatorGUI to use the existing
    pulse sequence configuration while applying it to 2D/3D phantoms.

    Parameters
    ----------
    parent : QWidget, optional
        Parent widget (typically BlochSimulatorGUI)
    get_sequence_callback : callable, optional
        Function that returns (b1, gradients, time) tuple from main GUI
    get_dt_callback : callable, optional
        Function that returns time step dt from main GUI
    log_callback : callable, optional
        Function to log messages to main GUI console
    """

    CONFIGURATION_PANEL_WIDTH = 420

    def __init__(
        self,
        parent=None,
        get_sequence_callback=None,
        get_dt_callback=None,
        log_callback=None,
    ):
        super().__init__(parent)
        self.parent_gui = parent
        self.get_sequence = get_sequence_callback
        self.get_dt = get_dt_callback
        self.log = log_callback or print

        self.simulator = BlochSimulator(use_parallel=True)
        self.current_phantom = None
        self.last_result = None
        self.sim_thread = None

        self.init_ui()

    def init_ui(self):
        main_layout = QHBoxLayout()

        # === LEFT PANEL - Configuration ===
        left_panel = QWidget()
        left_layout = QVBoxLayout()
        left_panel.setLayout(left_layout)

        # Phantom creator
        settings = getattr(self.parent_gui, "app_settings", None)
        self.phantom_creator = PhantomCreatorWidget(self, settings=settings)
        self.phantom_creator.phantom_created.connect(self._on_phantom_created)
        left_layout.addWidget(self.phantom_creator)

        # Simulation settings
        sim_group = QGroupBox("Legacy Phantom Simulation")
        sim_layout = QVBoxLayout()

        # Mode selection
        mode_layout = QHBoxLayout()
        mode_layout.addWidget(QLabel("Output:"))
        self.mode_combo = QComboBox()
        self.mode_combo.addItems(["Endpoint only (fast)", "Time-resolved (slow)"])
        self.mode_combo.setToolTip(
            "Endpoint: final magnetization only. Time-resolved: full evolution."
        )
        mode_layout.addWidget(self.mode_combo)
        sim_layout.addLayout(mode_layout)

        # Info about sequence source
        self.seq_info = QLabel(
            "<i>Legacy array-based path using the main GUI sequence. "
            "Use Sequence Simulation for event-based and spectral phantoms.</i>"
        )
        self.seq_info.setWordWrap(True)
        set_tone(self.seq_info, "muted", "font-size: 10px; padding: 5px;")
        sim_layout.addWidget(self.seq_info)

        sim_group.setLayout(sim_layout)
        sim_group.setVisible(False)
        self.legacy_simulation_group = sim_group
        left_layout.addWidget(sim_group)

        # Run controls
        run_group = QGroupBox("Run")
        run_layout = QVBoxLayout()

        self.run_btn = QPushButton("Run Legacy Phantom Simulation")
        self.run_btn.clicked.connect(self.run_simulation)
        self.run_btn.setEnabled(False)
        self.run_btn.setStyleSheet("font-weight: bold; padding: 8px;")
        self.run_btn.setToolTip("Run the current sequence on the phantom")
        run_layout.addWidget(self.run_btn)

        self.cancel_btn = QPushButton("Cancel")
        self.cancel_btn.clicked.connect(self.cancel_simulation)
        self.cancel_btn.setEnabled(False)
        run_layout.addWidget(self.cancel_btn)

        self.progress_bar = QProgressBar()
        run_layout.addWidget(self.progress_bar)

        self.status_label = QLabel("Create a phantom to begin")
        self.status_label.setWordWrap(True)
        set_tone(self.status_label, "muted", "padding: 3px;")
        run_layout.addWidget(self.status_label)

        run_group.setLayout(run_layout)
        run_group.setVisible(False)
        self.legacy_run_group = run_group
        left_layout.addWidget(run_group)

        left_layout.addStretch()

        # Make left panel scrollable
        left_scroll = QScrollArea()
        left_scroll.setWidgetResizable(True)
        left_scroll.setWidget(left_panel)
        left_scroll.setMaximumWidth(480)
        left_scroll.setMinimumWidth(360)
        self.configuration_scroll = left_scroll

        # === RIGHT PANEL - Visualization ===
        self.viewer = PhantomViewerWidget()

        # Splitter
        splitter = QSplitter(Qt.Horizontal)
        splitter.addWidget(left_scroll)
        splitter.addWidget(self.viewer)
        splitter.setStretchFactor(0, 0)
        splitter.setStretchFactor(1, 1)
        splitter.setSizes([self.CONFIGURATION_PANEL_WIDTH, 1000])
        self.configuration_splitter = splitter

        main_layout.addWidget(splitter)
        self.setLayout(main_layout)

    def show_default_phantom(self, phantom: Phantom):
        """Preview the sequence's automatic default while nothing is chosen."""
        if self.current_phantom is not None:
            return
        if self.viewer.phantom is not phantom:
            self.viewer.set_phantom(phantom)
        self.phantom_creator.show_default_preview(phantom.name, phantom)

    def refresh_current_phantom_view(self) -> None:
        """Redraw the viewer after the current phantom changed in place."""
        viewer = self.viewer
        if viewer.phantom is None or viewer.phantom is not self.current_phantom:
            return
        viewer._update_property_overview()
        viewer._update_property_view()
        viewer.volume_inspector.refresh()

    def _on_phantom_created(self, phantom: Phantom):
        """Handle new phantom creation."""
        self.current_phantom = phantom
        self.viewer.set_phantom(phantom)
        is_spectral = isinstance(phantom, (SpectralPhantom, DynamicSpectralPhantom))
        self.legacy_simulation_group.setVisible(not is_spectral)
        self.legacy_run_group.setVisible(not is_spectral)
        self.run_btn.setEnabled(not is_spectral)
        self.status_label.setText(
            f"Phantom ready: {phantom.n_active} voxels"
            + (
                "; run it from Sequence Simulation to preserve all peaks"
                if is_spectral
                else ""
            )
        )
        set_tone(self.status_label, "ok", "padding: 3px;")
        self.log(
            f"Phantom created: {phantom.name}, {phantom.shape}, {phantom.n_active} active voxels"
        )

    def _get_sequence_from_parent(self):
        """Get the current sequence from the parent GUI."""
        if self.get_sequence is not None:
            return self.get_sequence()

        # Try to access parent GUI directly
        if self.parent_gui is not None:
            try:
                # Get pulse from RF designer
                pulse = self.parent_gui.rf_designer.get_pulse()
                dt_s = max(self.parent_gui.time_step_spin.value(), 0.1) * 1e-6

                # Compile sequence
                sequence = self.parent_gui.sequence_designer.compile_sequence(
                    custom_pulse=pulse, dt=dt_s
                )

                return sequence, dt_s
            except Exception as e:
                self.log(f"Error getting sequence from GUI: {e}")
                return None, None

        return None, None

    def run_simulation(self):
        """Run phantom simulation using the current sequence from the main GUI."""
        if self.current_phantom is None:
            QMessageBox.warning(self, "No Phantom", "Please create a phantom first.")
            return

        # Get sequence from parent GUI
        result = self._get_sequence_from_parent()
        if result[0] is None:
            QMessageBox.warning(
                self,
                "No Sequence",
                "Could not get pulse sequence from main GUI.\n"
                "Please configure a sequence in the main panel first.",
            )
            return

        sequence, dt = result

        # Update sequence info
        b1, grads, time = sequence
        dur_ms = (time[-1] - time[0]) * 1000 if len(time) > 1 else 0
        self.seq_info.setText(
            f"Sequence: {len(b1)} points, {dur_ms:.2f} ms, dt={dt*1e6:.1f} us"
        )

        # Check memory for time-resolved
        mode = 0 if "Endpoint" in self.mode_combo.currentText() else 2
        nvoxels = self.current_phantom.n_active
        ntime = len(b1)

        if mode == 2:
            total_elements = nvoxels * ntime * 3
            if total_elements > 5e7:  # 50M elements warning
                reply = QMessageBox.question(
                    self,
                    "Large Simulation",
                    f"Time-resolved simulation will generate {total_elements/1e6:.1f}M data points\n"
                    f"({nvoxels} voxels x {ntime} time points x 3 components).\n\n"
                    "This may be slow. Continue?",
                    QMessageBox.Yes | QMessageBox.No,
                )
                if reply != QMessageBox.Yes:
                    return

        try:
            # Disable controls
            self.run_btn.setEnabled(False)
            self.cancel_btn.setEnabled(True)
            self.progress_bar.setValue(0)
            self.status_label.setText("Starting simulation...")
            set_tone(self.status_label, "info", "padding: 3px;")

            self.log(f"Starting phantom simulation: {nvoxels} voxels, mode={mode}")

            # Start simulation thread
            self.sim_thread = PhantomSimulationThread(
                self.simulator, self.current_phantom, sequence, dt, mode
            )
            self.sim_thread.progress.connect(self._on_progress)
            self.sim_thread.finished.connect(self._on_simulation_finished)
            self.sim_thread.error.connect(self._on_simulation_error)
            self.sim_thread.start()

        except Exception as e:
            QMessageBox.critical(self, "Error", f"Failed to start simulation:\n{e}")
            self._reset_controls()

    def cancel_simulation(self):
        """Cancel running simulation."""
        if self.sim_thread and self.sim_thread.isRunning():
            self.sim_thread.request_cancel()
            self.sim_thread.wait(2000)
            self._reset_controls()
            self.status_label.setText("Simulation cancelled")
            set_tone(self.status_label, "warning", "padding: 3px;")
            self.log("Phantom simulation cancelled by user")

    def _on_progress(self, value: int, message: str):
        """Handle progress updates."""
        self.progress_bar.setValue(value)
        self.status_label.setText(message)

    def _on_simulation_finished(self, result: Dict):
        """Handle simulation completion."""
        self.last_result = result
        self.viewer.set_result(result, self.current_phantom)
        self._reset_controls()

        # Calculate summary statistics
        mx = result.get("mx")
        my = result.get("my")
        mz = result.get("mz")

        if mx is not None:
            # Get endpoint values
            if mx.ndim > len(self.current_phantom.shape):
                mx_end = mx[-1]
                my_end = my[-1]
                mz_end = mz[-1]
            else:
                mx_end = mx
                my_end = my
                mz_end = mz

            mxy = np.sqrt(mx_end**2 + my_end**2)
            mask = self.current_phantom.mask

            # Handle dimension mismatch for 3D
            if mask.ndim != mxy.ndim:
                if mxy.ndim == 2 and mask.ndim == 3:
                    mask = mask[:, :, mask.shape[2] // 2]

            # Ensure shapes match
            min_shape = tuple(min(s1, s2) for s1, s2 in zip(mxy.shape, mask.shape))
            mxy_crop = mxy[: min_shape[0], : min_shape[1]] if mxy.ndim >= 2 else mxy
            mz_crop = (
                mz_end[: min_shape[0], : min_shape[1]] if mz_end.ndim >= 2 else mz_end
            )
            mask_crop = mask[: min_shape[0], : min_shape[1]]

            mxy_active = mxy_crop[mask_crop]
            mz_active = mz_crop[mask_crop]

            self.status_label.setText(
                f"Complete | |Mxy|: {mxy_active.mean():.3f}, Mz: {mz_active.mean():.3f}"
            )
            set_tone(self.status_label, "ok", "padding: 3px;")

            self.log(
                f"Phantom simulation complete: |Mxy| mean={mxy_active.mean():.4f}, Mz mean={mz_active.mean():.4f}"
            )

    def _on_simulation_error(self, error_msg: str):
        """Handle simulation error."""
        QMessageBox.critical(
            self, "Simulation Error", f"Simulation failed:\n{error_msg}"
        )
        self._reset_controls()
        self.status_label.setText(f"Error: {error_msg[:80]}...")
        set_tone(self.status_label, "error", "padding: 3px;")
        self.log(f"Phantom simulation error: {error_msg}")

    def _reset_controls(self):
        """Reset control states after simulation."""
        self.run_btn.setEnabled(self.current_phantom is not None)
        self.cancel_btn.setEnabled(False)
        self.progress_bar.setValue(0)


# ============================================================================
# STANDALONE TEST
# ============================================================================

if __name__ == "__main__":
    import sys

    app = QApplication(sys.argv)
    app.setStyle("Fusion")

    # Create a simple test sequence callback
    def test_sequence_callback():
        """Generate a simple 90 degree pulse for testing."""
        from blochsimulator import design_rf_pulse

        duration = 1e-3  # 1 ms
        flip_angle = 90
        dt = 10e-6  # 10 us
        npoints = int(duration / dt)

        b1, time = design_rf_pulse("rect", duration, flip_angle, npoints)
        gradients = np.zeros((len(b1), 3))

        return (b1, gradients, time), dt

    window = QWidget()
    window.setWindowTitle("Phantom Simulation - Standalone Test")
    window.resize(1200, 800)

    layout = QVBoxLayout()

    # Create widget with test callback
    phantom_widget = PhantomWidget(
        get_sequence_callback=lambda: test_sequence_callback()[0],
        get_dt_callback=lambda: test_sequence_callback()[1],
        log_callback=print,
    )
    layout.addWidget(phantom_widget)

    window.setLayout(layout)
    window.show()

    sys.exit(app.exec_())
