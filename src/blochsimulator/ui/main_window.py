import sys
import os
import time
import copy
import re
import numpy as np
from pathlib import Path
from typing import Optional, Dict, Tuple

from PyQt5.QtWidgets import (
    QApplication,
    QMainWindow,
    QWidget,
    QVBoxLayout,
    QHBoxLayout,
    QGridLayout,
    QGroupBox,
    QPushButton,
    QLabel,
    QComboBox,
    QSlider,
    QSpinBox,
    QDoubleSpinBox,
    QMessageBox,
    QTabWidget,
    QTextEdit,
    QSplitter,
    QProgressBar,
    QCheckBox,
    QScrollArea,
    QSizePolicy,
    QMenu,
    QDialog,
    QProgressDialog,
    QListWidget,
    QFrame,
    QFileDialog,
    QLineEdit,
    QActionGroup,
)
from PyQt5.QtCore import Qt, QRectF, QSettings, QTimer
from PyQt5.QtGui import QFont, QIcon, QImage, QKeySequence, QPalette, QColor

import pyqtgraph as pg
import pyqtgraph.opengl as gl

from .. import __version__
from ..memory import (
    MEMORY_ERROR_PREFIX,
    MemoryPolicy,
    SimulationMemoryError,
    enforce_sequence_memory,
    set_default_memory_policy,
)
from ..simulator import BlochSimulator, TissueParameters, resolve_num_threads
from ..spectral_phantom import SpectralPhantom
from ..dynamic_phantom import DynamicSpectralPhantom
from ..sequence import (
    SequenceProbeResult,
    load_scanner_parameters,
    load_scanner_profiles,
    save_scanner_parameters,
    save_scanner_profiles,
)
from ..visualization import (
    ImageExporter,
    ExportImageDialog,
    AnimationExporter,
    ExportAnimationDialog,
    ExportDataDialog,
    DatasetExporter,
    imageio as vz_imageio,
)
from ..slice_explorer import SliceSelectionExplorer
from ..paths import get_app_data_dir
from ..project_io import load_project, save_project
from ..project_naming import ProjectExportNamer, project_timestamp
from ..project_notebook import write_project_loader_notebook
from ..units import NUCLEUS_GAMMA_HZ_PER_T, gradient_t_per_m_to_g_per_cm
from ..sequence.signal_units import normalize_signal_unit
from ..phantom_polarization import rebase_phantom_polarization

# Import phantom/kspace if available
try:
    from ..phantom import Phantom, PhantomFactory
    from ..phantom_widget import PhantomWidget

    PHANTOM_AVAILABLE = True
except ImportError:
    PHANTOM_AVAILABLE = False

try:
    from ..kspace_widget import KSpaceWidget
    from ..kspace import KSpaceSimulator

    KSPACE_AVAILABLE = False  # Disabled per user request
except ImportError:
    KSPACE_AVAILABLE = False

from .colormaps import COLORMAP_NAMES, colormap
from .widgets import (
    CheckableComboBox,
    CollapsibleSection,
    SegmentedButtons,
    install_decimal_point_locale,
    install_input_feedback,
    install_spin_box_wheel_guard,
)
from .widget_state import capture_widget_state as _capture_widget_state
from .widget_state import restore_widget_state as _restore_widget_state
from .threads import SimulationThread
from .tissue_parameters import TissueParameterWidget
from .rf_pulse_designer import RFPulseDesigner
from .sequence_designer import SequenceDesigner
from .controls import UniversalTimeControl
from .magnetization_viewer import MagnetizationViewer, centered_stride_indices
from .live_mode import LIVE_TRACE_WINDOW_S, LiveContext, LiveModePanel
from ..position_sampling import (
    AXIS_NAMES,
    PLANES,
    VOLUME_AXES,
    axis_index,
    build_positions,
    infer_layout,
    plane_axes,
)
from .parameter_sweep import ParameterSweepWidget
from .tutorial_manager import TutorialManager
from .tutorial_overlay import TutorialOverlay
from .dialogs import SettingsDialog
from .default_settings import (
    DEFAULT_SEQUENCE_TIMESTEP_PRESET,
    DEFAULT_SEQUENCE_TIMESTEP_US,
    SEQUENCE_TIMESTEP_PRESETS,
    WorkspaceDefaults,
    load_kernel_settings,
    save_kernel_settings,
)
from .sequence_simulation_widget import SequenceSimulationWidget
from .receiver_noise_preview import ReceiverNoiseWorkspace
from .b0_widgets import B0WorkspaceWidget
from .b1_widgets import B1PhantomCombinationWidget, B1WorkspaceWidget
from .project_explorer import ProjectExplorerDialog
from .project_export_dialog import SimulationProjectExportDialog
from .simulation_explorer import SessionSimulationExplorer


def _display_time_indices(count, limit=20000):
    """Bound plot data independently of saved or integrated sample counts."""
    return np.unique(np.linspace(0, count - 1, min(count, limit)).astype(int))


def _cyclic_colormap():
    """Colormap whose ends meet, for phase maps (-180° and 180° look alike)."""
    for name in ("CET-C7", "CET-C6", "hsv"):
        try:
            return pg.colormap.get(name)
        except Exception:
            continue
    return None


from .styles import (
    BOLD_GROUP_TITLES_STYLE,
    INTERFACE_STYLE_DEFAULT,
    INTERFACE_STYLE_MATCH_SYSTEM,
    RUN_BUTTON_ACCENT_STYLE,
    ProgressAccent,
    normalize_interface_style,
)
from .theme import apply_appearance, normalize_accent


_SYSTEM_STYLE_PROPERTY = "blochSimulatorSystemStyle"


def _view_title(text: str) -> QLabel:
    """Return a hidden legacy title; the tab label is the single page title."""
    label = QLabel(text)
    font = label.font()
    font.setBold(False)
    font.setPointSize(max(font.pointSize() + 2, 12))
    label.setFont(font)
    label.setVisible(False)
    return label


class BlochSimulatorGUI(QMainWindow):
    """Main GUI window for the Bloch simulator."""

    WORKSPACE_SWITCH_DELAY_MS = 25 if sys.platform == "darwin" else 0
    FREE_MODE_COMPONENT_WIDTH = 220
    # Title bar height reserved when the first window fills a short screen.
    WINDOW_FRAME_ALLOWANCE = 40
    # Isochromats drawn per position when the 3D view arranges spins along
    # their positions; the position means still use every frequency.
    SPATIAL_VECTOR_MAX_FREQUENCIES = 32
    LIVE_MAX_ISOCHROMATS = 100_000
    POSITION_GEOMETRY_LINE = "1D line"
    POSITION_GEOMETRY_PLANE = "2D plane"
    POSITION_GEOMETRY_VOLUME = "3D volume"
    # Starting grid when switching to a plane; one frequency keeps a
    # time-resolved 2D run small and isolates the gradient dephasing.
    PLANE_DEFAULT_POSITIONS = 12
    VOLUME_DEFAULT_POSITIONS = 8
    # Extent per axis: lines and planes start at 20 mm, a volume at 10 mm.
    POSITION_DEFAULT_RANGE_MM = 20.0
    VOLUME_DEFAULT_RANGE_MM = 10.0
    # Largest preview sample count: positions of a line, or per plane axis.
    PREVIEW_MAX_LINE_POSITIONS = 64
    PREVIEW_MAX_PLANE_POSITIONS = 8
    PREVIEW_MAX_VOLUME_POSITIONS = 4

    def __init__(self):
        super().__init__()
        self.setStyleSheet(BOLD_GROUP_TITLES_STYLE)
        self.app_settings = QSettings("BlochSimulator", "BlochSimulator")
        app = QApplication.instance()
        self._system_style_name = _remember_system_style(app) if app is not None else ""
        workspace_defaults = WorkspaceDefaults.from_settings(self.app_settings)
        self._workspace_field_strength_t = workspace_defaults.field_strength_t
        self._workspace_nucleus = workspace_defaults.phantom_nucleus
        set_default_memory_policy(self._load_memory_policy())
        self.simulator = BlochSimulator(
            use_parallel=True,
            num_threads=self._load_configured_num_threads(),
            sequence_kernel=self._load_sequence_kernel(),
            dynamic_sequence_kernel=self._load_dynamic_sequence_kernel(),
        )
        self.simulation_thread = None
        self.project_explorer_dialog = None
        self.init_ui()

    def init_ui(self):
        """Initialize the user interface."""
        self.setWindowTitle("Bloch Equation Simulator")
        screen = QApplication.primaryScreen()
        if screen is None:
            self.setGeometry(100, 100, 1400, 900)
        else:
            available = screen.availableGeometry()
            # Large screens get a larger first window. setGeometry sizes the
            # client area, so leave room for the title bar on small screens.
            window_width = min(
                max(1400, round(0.8 * available.width())), available.width()
            )
            window_height = min(
                max(900, round(0.85 * available.height())),
                available.height() - self.WINDOW_FRAME_ALLOWANCE,
            )
            window_x = available.x() + max(0, (available.width() - window_width) // 2)
            window_y = available.y() + max(
                self.WINDOW_FRAME_ALLOWANCE, (available.height() - window_height) // 2
            )
            self.setGeometry(
                window_x, window_y, max(1, window_width), max(1, window_height)
            )
        self.last_pulse_range = None
        self.mxy_region = None
        self.mz_region = None
        self.signal_region = None
        self.spatial_plot = None
        self.last_result = None
        self.last_positions = None
        self.last_frequencies = None
        self.last_effective_frequencies = None
        self._pending_export_parameters = None
        self._last_export_parameters = None
        self.anim_timer = QTimer()
        self.anim_timer.timeout.connect(self._animate_vector)
        self.anim_interval_ms = 30
        self.anim_data = None
        self.anim_position_means = None
        self.anim_net = None
        self.anim_time = None
        self.playback_indices = (
            None  # Mapping from playback frame to full-resolution time index
        )
        self.playback_time = None  # Time array aligned to playback indices (seconds)
        self.playback_time_ms = (
            None  # Same as playback_time but in ms for plot previews
        )
        self.anim_index = 0
        self._playback_anchor_wall = None  # monotonic timestamp for playback pacing
        self._playback_anchor_time_ms = None  # simulation time (ms) at anchor
        self._frame_step = 1
        self._min_anim_interval_ms = (
            1000.0 / 120.0
        )  # cap display rate to avoid event loop overload
        self._target_render_fps = 60.0
        self._min_render_interval_ms = 1000.0 / self._target_render_fps
        self._last_render_wall = None
        self._suppress_heavy_updates = False
        self._heavy_update_every = (
            3  # update heavy plots every N frames during playback
        )
        self._playback_frame_counter = 0
        self.anim_b1 = None
        self.anim_b1_scale = 1.0
        self.anim_gradients = None
        self.anim_vectors_full = None  # (ntime, npos, nfreq, 3) before flattening
        self.mxy_legend = None
        self.mz_legend = None
        self.signal_legend = None
        self.initial_mz = 1.0  # Track initial Mz to scale plot limits
        self._last_spatial_export = None
        self._last_spectrum_export = None
        self._spectrum_final_range = None
        self.dataset_exporter = DatasetExporter()
        self._plotting_in_progress = False
        self.tutorial_manager = TutorialManager(self)
        self.tutorial_overlay = None
        self.tutorial_manager.step_reached.connect(self._on_tutorial_step)
        self.tutorial_manager.playback_finished.connect(self._on_tutorial_finished)
        self._sweep_mode = False
        self.spectrum_y_max = 1.1  # Constant maximum for spectrum Y-axis

        # Pre-calculated plot ranges for stability during animation
        self.spatial_mxy_yrange = None
        self.spatial_mz_yrange = None
        self.spectrum_yrange = None
        # Dirty flags for expensive computations during animation
        self._spectrum_needs_update = False
        self._spatial_needs_update = False

        # Cache for persistent plot items (avoids clear+replot cycle)
        self._mxy_plot_items = {}  # key: (pi, fi, component) -> PlotDataItem
        self._mz_plot_items = {}  # key: (pi, fi) -> PlotDataItem
        self._signal_plot_items = {}  # key: (pi, fi, component) -> PlotDataItem
        self._plot_items_initialized = False

        # Create central widget
        central_widget = QWidget()
        self.setCentralWidget(central_widget)

        # Main layout
        main_layout = QVBoxLayout()
        main_layout.setContentsMargins(6, 6, 6, 6)
        main_layout.setSpacing(6)
        central_widget.setLayout(main_layout)

        # Stable application-level header. The workspace selector is added in
        # create_menu() once the tab widget exists, but its position no longer
        # depends on the number or height of visible tabs.
        self.workspace_header = QWidget()
        self.workspace_header_layout = QHBoxLayout(self.workspace_header)
        self.workspace_header_layout.setContentsMargins(0, 0, 0, 0)
        self.workspace_header_layout.setSpacing(6)
        self.workspace_header_layout.addStretch()
        main_layout.addWidget(self.workspace_header)

        # Left panel - Parameters; each section folds away from its title.
        self.free_mode_sections = {}
        left_panel = QWidget()
        left_layout = QVBoxLayout()
        left_layout.setContentsMargins(6, 6, 6, 18)
        left_layout.setSpacing(8)
        left_panel.setLayout(left_layout)
        left_panel.setMaximumWidth(480)
        left_panel.setMinimumWidth(340)
        left_panel.setSizePolicy(QSizePolicy.Preferred, QSizePolicy.Minimum)

        # Tissue parameters
        self.tissue_widget = TissueParameterWidget()
        self.tissue_widget.set_field_strength(self._workspace_field_strength_t)
        self.tissue_widget.set_nucleus(self._workspace_nucleus)
        self.tissue_widget.field_strength_changed.connect(
            self._synchronize_workspace_field_strength
        )
        self.tissue_widget.nucleus_changed.connect(self._synchronize_workspace_nucleus)
        left_layout.addWidget(self._free_mode_section(self.tissue_widget, "tissue"))

        # RF Pulse designers
        # 1. Compact panel view
        self.rf_designer_panel = RFPulseDesigner(compact=True)
        left_layout.addWidget(
            self._free_mode_section(self.rf_designer_panel, "rf_pulse")
        )

        # 2. Full view for main tab (created here, added to tab widget later)
        self.rf_designer_tab = RFPulseDesigner(compact=False)
        self.rf_designer = self.rf_designer_tab  # Alias for compatibility

        # Connect Panel and Tab designers for synchronization
        self.rf_designer_panel.parameters_changed.connect(
            self.rf_designer_tab.set_state
        )
        self.rf_designer_tab.parameters_changed.connect(
            self.rf_designer_panel.set_state
        )

        # Sync initial state
        self.rf_designer_panel.set_state(self.rf_designer_tab.get_state())

        # Sequence designer
        self.sequence_designer = SequenceDesigner()
        left_layout.addWidget(
            self._free_mode_section(self.sequence_designer, "sequence")
        )
        self.sequence_designer.parent_gui = self
        self.rf_designer.pulse_changed.connect(self.sequence_designer.set_custom_pulse)
        self.rf_designer.pulse_changed.connect(
            lambda _: self._auto_update_ssfp_amplitude()
        )
        self.sequence_designer.set_custom_pulse(self.rf_designer.get_pulse())
        # Connect sequence type changes to preset loader
        self.sequence_designer.sequence_type.currentTextChanged.connect(
            self._load_sequence_presets
        )
        self.sequence_designer.sequence_type.currentTextChanged.connect(
            self._update_tab_highlights
        )
        self.sequence_designer.sequence_type.currentTextChanged.connect(
            lambda _: self._auto_update_ssfp_amplitude()
        )
        # self.sequence_designer.ssfp_dur.valueChanged.connect(...) # Removed
        self.rf_designer.flip_angle.valueChanged.connect(
            lambda _: self._auto_update_ssfp_amplitude()
        )
        # Link 3D viewer playhead to sequence diagram
        self.sequence_designer.update_diagram()

        # Simulation controls
        control_group = QGroupBox("Simulation Controls")
        control_layout = QGridLayout()
        control_layout.setHorizontalSpacing(12)
        control_layout.setVerticalSpacing(8)
        control_layout.setColumnStretch(1, 1)
        self.simulation_controls_layout = control_layout

        # Mode selection
        control_layout.addWidget(QLabel("Mode:"), 0, 0)
        self.mode_combo = QComboBox()
        self.mode_combo.setObjectName("mode_combo")
        self.mode_combo.addItems(["Endpoint", "Time-resolved"])
        self.mode_combo.setToolTip(
            "Endpoint stores only the final magnetization state. "
            "Time-resolved stores every time point for plots and animation and "
            "therefore uses substantially more RAM."
        )
        # Default to time-resolved so users see waveforms/animation without changing anything
        self.mode_combo.setCurrentText("Time-resolved")
        control_layout.addWidget(self.mode_combo, 0, 1)

        # Spatial sampling: a line along one axis or a row-major grid in a
        # plane or volume. Spins at different positions see different fields
        # G·r.
        control_layout.addWidget(QLabel("Geometry:"), 1, 0)
        self.pos_geometry_combo = QComboBox()
        self.pos_geometry_combo.setObjectName("pos_geometry_combo")
        self.pos_geometry_combo.addItems(
            [
                self.POSITION_GEOMETRY_LINE,
                self.POSITION_GEOMETRY_PLANE,
                self.POSITION_GEOMETRY_VOLUME,
            ]
        )
        self.pos_geometry_combo.setToolTip(
            "Arrange the simulated positions on a 1D line along one axis, on "
            "a 2D grid in a plane or on a 3D grid in x, y and z. Positions "
            "differ only through the gradient field G·r, so x or y positions "
            "need x or y gradients."
        )
        control_layout.addWidget(self.pos_geometry_combo, 1, 1)

        self.pos_axis_label = QLabel("Axis:")
        control_layout.addWidget(self.pos_axis_label, 2, 0)
        self.pos_axis_combo = QComboBox()
        self.pos_axis_combo.setObjectName("pos_axis_combo")
        self.pos_axis_combo.addItems(list(AXIS_NAMES))
        self.pos_axis_combo.setCurrentText("z")
        self.pos_axis_combo.setToolTip("Physical axis of the 1D line of positions.")
        control_layout.addWidget(self.pos_axis_combo, 2, 1)
        self.pos_plane_combo = QComboBox()
        self.pos_plane_combo.setObjectName("pos_plane_combo")
        self.pos_plane_combo.addItems(list(PLANES))
        self.pos_plane_combo.setToolTip(
            "Physical plane of the 2D grid. The first named axis runs along "
            "the grid rows, the second across them."
        )
        control_layout.addWidget(self.pos_plane_combo, 2, 1)

        self.pos_count_label = QLabel("Positions along z:")
        control_layout.addWidget(self.pos_count_label, 3, 0)
        self.pos_spin = QSpinBox()
        self.pos_spin.setObjectName("pos_spin")
        self.pos_spin.setRange(1, 1100)
        self.pos_spin.setValue(1)
        self.pos_spin.setToolTip(
            "Number of positions along the (first) axis. More positions "
            "increase runtime and result memory proportionally."
        )
        control_layout.addWidget(self.pos_spin, 3, 1)
        self.pos_range_label = QLabel("Range along z:")
        control_layout.addWidget(self.pos_range_label, 4, 0)
        self.pos_range = QDoubleSpinBox()
        self.pos_range.setObjectName("pos_range")
        self.pos_range.setRange(0.1, 99990.0)
        self.pos_range.setValue(self.POSITION_DEFAULT_RANGE_MM)
        self.pos_range.setSingleStep(10.0)
        self.pos_range.setSuffix(" mm")
        self.pos_range.setToolTip(
            "Total extent along the (first) axis in millimeters. Positions are "
            "distributed evenly across this range, centered on the center below."
        )
        control_layout.addWidget(self.pos_range, 4, 1)

        self.pos2_count_label = QLabel("Positions along y:")
        control_layout.addWidget(self.pos2_count_label, 5, 0)
        self.pos2_spin = QSpinBox()
        self.pos2_spin.setObjectName("pos2_spin")
        self.pos2_spin.setRange(1, 1100)
        self.pos2_spin.setValue(self.PLANE_DEFAULT_POSITIONS)
        self.pos2_spin.setToolTip(
            "Number of grid positions along the second axis of the plane. "
            "The total number of positions is the product of both counts."
        )
        control_layout.addWidget(self.pos2_spin, 5, 1)
        self.pos2_range_label = QLabel("Range along y:")
        control_layout.addWidget(self.pos2_range_label, 6, 0)
        self.pos2_range = QDoubleSpinBox()
        self.pos2_range.setObjectName("pos2_range")
        self.pos2_range.setRange(0.1, 99990.0)
        self.pos2_range.setValue(self.POSITION_DEFAULT_RANGE_MM)
        self.pos2_range.setSingleStep(10.0)
        self.pos2_range.setSuffix(" mm")
        self.pos2_range.setToolTip(
            "Total extent of the grid along the second axis of the plane in "
            "millimeters."
        )
        control_layout.addWidget(self.pos2_range, 6, 1)

        self.pos3_count_label = QLabel("Positions along z:")
        control_layout.addWidget(self.pos3_count_label, 7, 0)
        self.pos3_spin = QSpinBox()
        self.pos3_spin.setObjectName("pos3_spin")
        self.pos3_spin.setRange(1, 1100)
        self.pos3_spin.setValue(self.VOLUME_DEFAULT_POSITIONS)
        self.pos3_spin.setToolTip(
            "Number of grid positions along z of the volume. The total number "
            "of positions is the product of all three counts."
        )
        control_layout.addWidget(self.pos3_spin, 7, 1)
        self.pos3_range_label = QLabel("Range along z:")
        control_layout.addWidget(self.pos3_range_label, 8, 0)
        self.pos3_range = QDoubleSpinBox()
        self.pos3_range.setObjectName("pos3_range")
        self.pos3_range.setRange(0.1, 99990.0)
        self.pos3_range.setValue(self.VOLUME_DEFAULT_RANGE_MM)
        self.pos3_range.setSingleStep(10.0)
        self.pos3_range.setSuffix(" mm")
        self.pos3_range.setToolTip(
            "Total extent along z of the volume in millimeters, centered on "
            "the center below."
        )
        control_layout.addWidget(self.pos3_range, 8, 1)

        control_layout.addWidget(QLabel("Center (mm):"), 9, 0)
        self.pos_center_widget = QWidget()
        center_row = QHBoxLayout(self.pos_center_widget)
        center_row.setContentsMargins(0, 0, 0, 0)
        center_row.setSpacing(4)
        for axis_name in AXIS_NAMES:
            spin = QDoubleSpinBox()
            spin.setObjectName(f"pos_center_{axis_name}")
            spin.setRange(-50000.0, 50000.0)
            spin.setDecimals(2)
            spin.setSingleStep(1.0)
            spin.setValue(0.0)
            spin.setPrefix(f"{axis_name} ")
            spin.setToolTip(
                f"{axis_name} coordinate of the center of the line, plane or "
                "volume in "
                "millimeters, e.g. to place an xy plane outside the excited "
                "slice."
            )
            spin.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
            setattr(self, f"pos_center_{axis_name}", spin)
            center_row.addWidget(spin)
        control_layout.addWidget(self.pos_center_widget, 9, 1)

        self.position_summary_label = QLabel()
        self.position_summary_label.setWordWrap(True)
        self.position_summary_label.setObjectName("position_summary")
        control_layout.addWidget(self.position_summary_label, 10, 0, 1, 2)

        self.pos_geometry_combo.currentIndexChanged.connect(
            self._update_position_geometry_controls
        )
        # Only a user's switch to a plane applies the 2D starting grid, not
        # restoring a project.
        self.pos_geometry_combo.activated.connect(self._on_position_geometry_activated)
        for combo in (self.pos_axis_combo, self.pos_plane_combo):
            combo.currentIndexChanged.connect(self._update_position_geometry_controls)
        for spin in (
            self.pos_spin,
            self.pos_range,
            self.pos2_spin,
            self.pos2_range,
            self.pos3_spin,
            self.pos3_range,
            self.pos_center_x,
            self.pos_center_y,
            self.pos_center_z,
        ):
            spin.valueChanged.connect(self._update_position_summary)

        # Frequency sampling. Keep count on its own row so the labels do not
        # collapse when the left panel is narrow.
        control_layout.addWidget(QLabel("Frequencies:"), 11, 0)
        self.freq_spin = QSpinBox()
        self.freq_spin.setObjectName("freq_spin")
        self.freq_spin.setRange(1, 10000)
        self.freq_spin.setValue(31)
        self.freq_spin.setToolTip(
            "Number of off-resonance frequencies to simulate. More samples give "
            "a denser spectrum but increase runtime and RAM usage proportionally."
        )
        control_layout.addWidget(self.freq_spin, 11, 1)

        control_layout.addWidget(QLabel("Center (Hz):"), 12, 0)
        self.freq_center = QDoubleSpinBox()
        self.freq_center.setObjectName("freq_center")
        self.freq_center.setRange(-1e6, 1e6)
        self.freq_center.setDecimals(2)
        self.freq_center.setValue(0.0)
        self.freq_center.setToolTip(
            "Center frequency of the simulated spin-offset interval in hertz."
        )
        control_layout.addWidget(self.freq_center, 12, 1)
        control_layout.addWidget(QLabel("Range (Hz):"), 13, 0)
        self.freq_range = QDoubleSpinBox()
        self.freq_range.setObjectName("freq_range")
        self.freq_range.setRange(0.0, 1e4)
        self.freq_range.setValue(100.0)
        self.freq_range.setToolTip(
            "Full width of the simulated frequency interval in hertz. For "
            "example, 100 Hz around 0 Hz covers −50 to +50 Hz."
        )
        control_layout.addWidget(self.freq_range, 13, 1)

        # Frequency-axis convention and helper text
        control_layout.addWidget(QLabel("Display axis:"), 14, 0)
        self.freq_axis_mode = QComboBox()
        self.freq_axis_mode.setObjectName("freq_axis_mode")
        self.freq_axis_mode.addItems(
            ["Spin offset (lab)", "Effective detuning (spin − RF)"]
        )
        self.freq_axis_mode.setToolTip(
            "Choose whether plots show laboratory-frame spin offsets or "
            "detuning relative to the RF carrier frequency."
        )
        control_layout.addWidget(self.freq_axis_mode, 14, 1)
        self.freq_label = QLabel()
        self.freq_label.setWordWrap(True)
        self.freq_label.setObjectName("frequency_summary")
        control_layout.addWidget(self.freq_label, 15, 0, 1, 2)
        self.freq_spin.valueChanged.connect(self._update_frequency_summary)
        self.freq_spin.valueChanged.connect(self._update_position_summary)
        self.freq_center.valueChanged.connect(self._update_frequency_summary)
        self.freq_range.valueChanged.connect(self._update_frequency_summary)
        self.freq_axis_mode.currentTextChanged.connect(
            self._on_frequency_axis_mode_changed
        )
        self._update_frequency_summary()
        self._update_position_geometry_controls()

        # Time resolution control
        control_layout.addWidget(QLabel("Time step (us):"), 16, 0)
        self.time_step_spin = QDoubleSpinBox()
        self.time_step_spin.setObjectName("time_step_spin")
        self.time_step_spin.setRange(0.01, 5000)
        self.time_step_spin.setValue(10.0)
        self.time_step_spin.setDecimals(2)
        self.time_step_spin.setSingleStep(0.01)
        self.time_step_spin.setToolTip(
            "Fixed integration and RF waveform time step in microseconds. "
            "With adaptive AHP/AFP integration, this controls only waveform sampling "
            "(at most 0.1 us); internal solver steps follow the error tolerance. "
            "The saved time step controls result size separately."
        )
        self.time_step_spin.valueChanged.connect(self._update_time_step)
        control_layout.addWidget(self.time_step_spin, 16, 1)

        # Max traces control for performance
        control_layout.addWidget(QLabel("Max plot traces:"), 18, 0)
        self.max_traces_spin = QSpinBox()
        self.max_traces_spin.setObjectName("max_traces_spin")
        self.max_traces_spin.setRange(1, 500)
        self.max_traces_spin.setValue(50)
        self.max_traces_spin.setSingleStep(5)
        self.max_traces_spin.setToolTip(
            "Maximum number of individual curves drawn in line plots. This only "
            "limits visualization complexity; it does not reduce simulated data."
        )
        control_layout.addWidget(self.max_traces_spin, 18, 1)

        control_layout.addWidget(QLabel("Saved time step (us):"), 19, 0)
        self.output_step_spin = QDoubleSpinBox()
        self.output_step_spin.setObjectName("output_step_spin")
        self.output_step_spin.setRange(0.0, 5000.0)
        self.output_step_spin.setDecimals(2)
        self.output_step_spin.setValue(1.0)
        self.output_step_spin.setSpecialValueText("All integration points")
        self.output_step_spin.setToolTip(
            "Spacing of saved magnetization samples, independent of internal integration. "
            "Larger values reduce RAM and export size. Set 0 to save every fixed-raster point. "
            "Choose a spacing fine enough to resolve the fastest magnetization oscillations."
        )
        control_layout.addWidget(self.output_step_spin, 19, 1)
        self.adaptive_rf_checkbox = QCheckBox("Adaptive AHP/AFP integration (FID)")
        self.adaptive_rf_checkbox.setObjectName("adaptive_rf_checkbox")
        self.adaptive_rf_checkbox.setChecked(True)
        self.adaptive_rf_checkbox.setToolTip(
            "For an AHP/AFP in Free Induction Decay, adjust internal steps to control "
            "magnetization error (relative tolerance 1e-8). Amplitude, phase, off-resonance "
            "and relaxation all enter the error estimate. RF-free decay is propagated exactly. "
            "Other sequences use the fixed time step."
        )
        control_layout.addWidget(self.adaptive_rf_checkbox, 20, 0, 1, 2)

        for field in (
            self.mode_combo,
            self.pos_geometry_combo,
            self.pos_axis_combo,
            self.pos_plane_combo,
            self.pos_spin,
            self.pos_range,
            self.pos2_spin,
            self.pos2_range,
            self.pos3_spin,
            self.pos3_range,
            self.freq_spin,
            self.freq_center,
            self.freq_range,
            self.freq_axis_mode,
            self.time_step_spin,
            self.max_traces_spin,
            self.output_step_spin,
        ):
            field.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)

        control_group.setLayout(control_layout)
        control_group.setSizePolicy(QSizePolicy.Preferred, QSizePolicy.Maximum)
        left_layout.addWidget(self._free_mode_section(control_group, "simulation"))

        left_layout.addStretch()

        # Make the left panel scrollable so controls remain reachable on smaller screens
        left_scroll = QScrollArea()
        left_scroll.setWidgetResizable(True)
        left_scroll.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        left_scroll.setMinimumHeight(0)
        left_scroll.setWidget(left_panel)
        # Ensure the scroll area knows the full height so bottom controls are reachable
        self.free_mode_left_panel = left_panel
        self._fit_free_mode_left_panel()
        for section in self.free_mode_sections.values():
            section.toggled.connect(lambda _expanded: self._fit_free_mode_left_panel())

        left_container = QWidget()
        left_container_layout = QVBoxLayout()
        left_container_layout.setContentsMargins(0, 0, 0, 0)
        left_container_layout.setSpacing(6)
        left_container_layout.addWidget(left_scroll)
        left_container_layout.setStretch(0, 1)
        left_container.setLayout(left_container_layout)
        left_container.setMinimumWidth(left_panel.minimumWidth())
        left_container.setSizePolicy(QSizePolicy.Preferred, QSizePolicy.Expanding)
        self.free_mode_left_container = left_container

        # Build run bars early so references are available if needed
        self._build_status_run_bar()

        # Alias the primary controls to the status bar versions for compatibility
        self.simulate_button = self.status_run_button
        self.progress_bar = self.status_progress
        self.cancel_button = self.status_cancel_button
        self.preview_checkbox = self.status_preview_checkbox

        # Right panel - Visualization + log
        right_panel = QWidget()
        right_layout = QVBoxLayout()
        right_layout.setContentsMargins(0, 0, 0, 0)
        right_layout.setSpacing(6)
        right_panel.setLayout(right_layout)

        # Shared heatmap colormap, chosen in View > Heatmap Colormap.
        self.heatmap_colormap_name = str(
            self.app_settings.value("view/heatmap_colormap", "viridis")
        )
        if self.heatmap_colormap_name not in COLORMAP_NAMES:
            self.heatmap_colormap_name = "viridis"

        # Universal time control - controls all time-resolved views. It
        # appears with the first time-resolved Free Mode result.
        self.free_mode_playback_header = QWidget()
        playback_header_layout = QVBoxLayout(self.free_mode_playback_header)
        playback_header_layout.setContentsMargins(0, 0, 0, 0)
        playback_header_layout.setSpacing(4)
        self.time_control = UniversalTimeControl(compact=False)
        self.time_control.setEnabled(False)
        playback_header_layout.addWidget(self.time_control)
        self._free_mode_playback_shown = False
        self.free_mode_playback_header.setVisible(False)
        right_layout.addWidget(self.free_mode_playback_header)

        # Tab widget for different views
        self.tab_widget = QTabWidget()
        self.tab_widget.setObjectName("main_tabs")
        self.tab_widget.tabBar().setUsesScrollButtons(True)
        self.tab_widget.tabBar().setExpanding(False)
        # On narrow windows the tabs scroll; elided names like "Ma…" say nothing.
        self.tab_widget.tabBar().setElideMode(Qt.ElideNone)
        tab_font = self.tab_widget.tabBar().font()
        tab_font.setBold(True)
        self.tab_widget.tabBar().setFont(tab_font)
        # Two tab levels: a group bar (Setup / Results / Analysis) shows one
        # group's tabs at a time. Workspaces still decide which tabs exist.
        self._main_tab_available = {}
        self._main_tab_group_of = {}
        self._main_tab_group = None
        self._main_tab_group_memory = {}

        # Magnetization plots
        mag_widget = QWidget()
        mag_layout = QVBoxLayout()
        mag_layout.setContentsMargins(6, 6, 6, 6)
        mag_widget.setLayout(mag_layout)

        # View header
        mag_header = QHBoxLayout()
        mag_header.addWidget(_view_title("Magnetization Evolution"))
        mag_header.addStretch()
        mag_layout.addLayout(mag_header)

        # Magnetization view filter controls (align with 3D view options)
        mag_view_layout = QHBoxLayout()

        # Add plot type selector (Line vs Heatmap) - default to Heatmap
        mag_view_layout.addWidget(QLabel("Plot type:"))
        self.mag_plot_type = QComboBox()
        self.mag_plot_type.setObjectName("mag_plot_type")
        self.mag_plot_type.addItems(["Heatmap", "Line"])
        self.mag_plot_type.currentTextChanged.connect(
            lambda _: self._refresh_mag_plots()
        )
        mag_view_layout.addWidget(self.mag_plot_type)

        # Add component selector for heatmap
        mag_view_layout.addWidget(QLabel("Component:"))
        self.mag_component = QComboBox()
        self.mag_component.setObjectName("mag_component")
        self.mag_component.addItems(
            ["Magnitude", "Real (Mx/Re)", "Imaginary (My/Im)", "Phase", "Mz"]
        )
        self.mag_component.setFixedWidth(self.FREE_MODE_COMPONENT_WIDTH)
        self.mag_component.currentTextChanged.connect(
            lambda _: self._refresh_mag_plots()
        )
        mag_view_layout.addWidget(self.mag_component)

        mag_view_layout.addWidget(QLabel("View mode:"))
        self.mag_view_mode = QComboBox()
        self.mag_view_mode.setObjectName("mag_view_mode")
        self.mag_view_mode.addItems(
            ["All positions x freqs", "Positions @ freq", "Freqs @ position"]
        )
        self.mag_view_mode.currentTextChanged.connect(
            lambda _: self._refresh_mag_plots()
        )
        mag_view_layout.addWidget(self.mag_view_mode)
        self.mag_view_selector_label = QLabel("All spins")
        mag_view_layout.addWidget(self.mag_view_selector_label)
        self.mag_view_selector = QSlider(Qt.Horizontal)
        self.mag_view_selector.setRange(0, 0)
        self.mag_view_selector.setValue(0)
        self.mag_view_selector.valueChanged.connect(lambda _: self._refresh_mag_plots())
        mag_view_layout.addWidget(self.mag_view_selector)
        mag_layout.addLayout(mag_view_layout)

        # Create both line plot and heatmap widgets, but only show one at a time
        self.mxy_plot = pg.PlotWidget()
        self.mxy_plot.setLabel("left", "Mx / My")
        self.mxy_plot.setLabel("bottom", "Time", "ms")
        self.mxy_plot.setDownsampling(mode="peak")
        self.mxy_plot.setClipToView(True)
        self.mxy_plot.hide()  # Hide by default (heatmap is default)

        self.mz_plot = pg.PlotWidget()
        self.mz_plot.setLabel("left", "Mz")
        self.mz_plot.setLabel("bottom", "Time", "ms")
        self.mz_plot.setDownsampling(mode="peak")
        self.mz_plot.setClipToView(True)
        self.mz_plot.hide()  # Hide by default (heatmap is default)

        # Create heatmap widgets using GraphicsLayoutWidget for proper colorbar alignment
        self.mxy_heatmap_layout = pg.GraphicsLayoutWidget()
        self.mxy_heatmap = self.mxy_heatmap_layout.addPlot(row=0, col=0)
        self.mxy_heatmap.setLabel("left", "Spin Index")
        self.mxy_heatmap.setLabel("bottom", "Time", "ms")
        self.mxy_heatmap_item = pg.ImageItem()
        self.mxy_heatmap.addItem(self.mxy_heatmap_item)
        self.mxy_heatmap_colorbar = pg.ColorBarItem(values=(0, 1), interactive=False)
        self.mxy_heatmap_layout.addItem(self.mxy_heatmap_colorbar, row=0, col=1)
        self.mxy_heatmap_colorbar.setImageItem(self.mxy_heatmap_item)
        # Show by default (heatmap is default view)

        self.mz_heatmap_layout = pg.GraphicsLayoutWidget()
        self.mz_heatmap = self.mz_heatmap_layout.addPlot(row=0, col=0)
        self.mz_heatmap.setLabel("left", "Spin Index")
        self.mz_heatmap.setLabel("bottom", "Time", "ms")
        self.mz_heatmap_item = pg.ImageItem()
        self.mz_heatmap.addItem(self.mz_heatmap_item)
        self.mz_heatmap_colorbar = pg.ColorBarItem(values=(0, 1), interactive=False)
        self.mz_heatmap_layout.addItem(self.mz_heatmap_colorbar, row=0, col=1)
        self.mz_heatmap_colorbar.setImageItem(self.mz_heatmap_item)
        # Show by default (heatmap is default view)

        # Allow resizing between stacked plots so lower plots stay visible
        mag_splitter = QSplitter(Qt.Vertical)
        mag_splitter.addWidget(self.mxy_plot)
        mag_splitter.addWidget(self.mz_plot)
        mag_splitter.addWidget(self.mxy_heatmap_layout)
        mag_splitter.addWidget(self.mz_heatmap_layout)
        mag_splitter.setStretchFactor(0, 1)
        mag_splitter.setStretchFactor(1, 1)
        mag_splitter.setStretchFactor(2, 1)
        mag_splitter.setStretchFactor(3, 1)
        mag_layout.addWidget(mag_splitter)

        # Disable autorange so manual ranges stick
        for plt in (self.mxy_plot, self.mz_plot, self.mxy_heatmap, self.mz_heatmap):
            plt.getViewBox().disableAutoRange()

        self.magnetization_tab_index = self.tab_widget.addTab(
            self._wrap_in_scroll_area(mag_widget), "Magnetization"
        )

        # 3D visualization
        self.mag_3d = MagnetizationViewer()
        self.mag_3d.spin_display_combo.setCurrentText("Show all spins + mean")
        self.mag_3d.playhead_line = self.sequence_designer.playhead_line
        self.mag_3d.set_export_directory_provider(self._get_export_directory)
        self.mag_3d.position_changed.connect(
            lambda idx: self._set_animation_index_from_slider(idx, reset_anchor=True)
        )
        self.mag_3d.view_filter_changed.connect(lambda: self._refresh_vector_view())
        # Disable selector until data is available
        self.mag_3d.set_selector_limits(1, 1, disable=True)
        self.mag_3d.set_spatial_layout_available(True)
        # Show controls so track/mean toggles are available
        if hasattr(self.mag_3d, "control_container"):
            self.mag_3d.control_container.setVisible(True)
        self.mag_3d.export_3d_btn.setVisible(False)
        self.mag_3d.header_container.setVisible(False)
        # Live mode: play pulses and gradients by hand in this view.
        self.live_mode = LiveModePanel(self._live_context, self._render_live_frame)
        self.live_mode.active_changed.connect(self._on_live_mode_changed)
        self.mag_3d.control_container.layout().insertWidget(0, self.live_mode)
        # QOpenGLWidget does not need scrolling here. In particular, nesting it
        # in QAbstractScrollArea can leave the native macOS surface at the old
        # viewport size after a workspace switch, producing stale perspective,
        # scroll bars, and a blocked repaint until the application is activated.
        self.mag_3d_tab_index = self.tab_widget.addTab(self.mag_3d, "3D Vector")

        # Signal plot
        signal_widget = QWidget()
        signal_layout = QVBoxLayout()
        signal_layout.setContentsMargins(6, 6, 6, 6)
        signal_widget.setLayout(signal_layout)

        # View header
        signal_header = QHBoxLayout()
        signal_header.addWidget(_view_title("Signal Evolution"))
        signal_header.addStretch()
        signal_layout.addLayout(signal_header)

        # Add signal view controls - default to Heatmap
        signal_view_layout = QHBoxLayout()
        signal_view_layout.addWidget(QLabel("Plot type:"))
        self.signal_plot_type = QComboBox()
        self.signal_plot_type.setObjectName("signal_plot_type")
        self.signal_plot_type.addItems(["Heatmap", "Line"])
        self.signal_plot_type.currentTextChanged.connect(
            lambda _: self._refresh_signal_plots()
        )
        signal_view_layout.addWidget(self.signal_plot_type)

        # Add component selector for signal heatmap
        signal_view_layout.addWidget(QLabel("Component:"))
        self.signal_component = QComboBox()
        self.signal_component.setObjectName("signal_component")
        self.signal_component.addItems(["Magnitude", "Real", "Imaginary", "Phase"])
        self.signal_component.setFixedWidth(self.FREE_MODE_COMPONENT_WIDTH)
        self.signal_component.currentTextChanged.connect(
            lambda _: self._refresh_signal_plots()
        )
        signal_view_layout.addWidget(self.signal_component)

        signal_view_layout.addWidget(QLabel("View mode:"))
        self.signal_view_mode = QComboBox()
        self.signal_view_mode.setObjectName("signal_view_mode")
        self.signal_view_mode.addItems(
            ["All positions x freqs", "Positions @ freq", "Freqs @ position"]
        )
        self.signal_view_mode.currentTextChanged.connect(
            lambda _: self._refresh_signal_plots()
        )
        signal_view_layout.addWidget(self.signal_view_mode)
        self.signal_view_selector_label = QLabel("All spins")
        signal_view_layout.addWidget(self.signal_view_selector_label)
        self.signal_view_selector = QSlider(Qt.Horizontal)
        self.signal_view_selector.setRange(0, 0)
        self.signal_view_selector.setValue(0)
        self.signal_view_selector.valueChanged.connect(
            lambda _: self._refresh_signal_plots()
        )
        signal_view_layout.addWidget(self.signal_view_selector)
        signal_layout.addLayout(signal_view_layout)

        # Create line plot
        self.signal_plot = pg.PlotWidget()
        self.signal_plot.setLabel("left", "Signal")
        self.signal_plot.setLabel("bottom", "Time", "ms")
        self.signal_plot.setDownsampling(mode="peak")
        self.signal_plot.setClipToView(True)
        self.signal_plot.enableAutoRange(x=False, y=False)
        self.signal_plot.hide()  # Hide by default (heatmap is default)

        # Create heatmap using GraphicsLayoutWidget for proper colorbar alignment
        self.signal_heatmap_layout = pg.GraphicsLayoutWidget()
        self.signal_heatmap = self.signal_heatmap_layout.addPlot(row=0, col=0)
        self.signal_heatmap.setLabel("left", "Spin Index")
        self.signal_heatmap.setLabel("bottom", "Time", "ms")
        self.signal_heatmap_item = pg.ImageItem()
        self.signal_heatmap.addItem(self.signal_heatmap_item)
        self.signal_heatmap_colorbar = pg.ColorBarItem(values=(0, 1), interactive=False)
        self.signal_heatmap_layout.addItem(self.signal_heatmap_colorbar, row=0, col=1)
        self.signal_heatmap_colorbar.setImageItem(self.signal_heatmap_item)
        # Show by default (heatmap is default view)
        self.signal_heatmap.getViewBox().disableAutoRange()

        signal_splitter = QSplitter(Qt.Vertical)
        signal_splitter.addWidget(self.signal_plot)
        signal_splitter.addWidget(self.signal_heatmap_layout)
        signal_layout.addWidget(signal_splitter)

        self.signal_tab_index = self.tab_widget.addTab(
            self._wrap_in_scroll_area(signal_widget), "Signal"
        )

        # Time cursor lines removed for performance

        # Frequency spectrum
        self.spectrum_plot = pg.PlotWidget()
        self.spectrum_plot.setLabel("left", "Magnitude")
        self.spectrum_plot.setLabel("bottom", "Frequency", "Hz")
        self.spectrum_plot.setDownsampling(mode="peak")
        self.spectrum_plot.setClipToView(True)

        # 3D Spectrum Plot (Hidden by default)
        self.spectrum_plot_3d = gl.GLViewWidget()
        self.spectrum_plot_3d.opts["distance"] = 40
        self.spectrum_plot_3d.hide()

        spectrum_container = QWidget()
        spectrum_layout = QVBoxLayout()
        spectrum_layout.setContentsMargins(6, 6, 6, 6)

        # View header
        spectrum_header = QHBoxLayout()
        spectrum_header.addWidget(_view_title("Frequency Spectrum"))
        spectrum_header.addStretch()
        spectrum_layout.addLayout(spectrum_header)

        spectrum_controls = QHBoxLayout()
        self.spectrum_controls_layout = spectrum_controls

        # 3D View Toggle
        self.spectrum_3d_toggle = QCheckBox("3D View")
        self.spectrum_3d_toggle.toggled.connect(self._toggle_spectrum_3d_mode)
        spectrum_controls.addWidget(self.spectrum_3d_toggle)

        spectrum_controls.addWidget(QLabel("Plot type:"))
        self.spectrum_plot_type = QComboBox()
        self.spectrum_plot_type.setObjectName("spectrum_plot_type")
        self.spectrum_plot_type.addItems(["Line", "Heatmap"])
        self.spectrum_plot_type.setCurrentText("Line")
        self.spectrum_plot_type.currentTextChanged.connect(
            lambda _: self._refresh_spectrum(
                time_idx=(
                    self._current_playback_index()
                    if hasattr(self, "_current_playback_index")
                    else None
                )
            )
        )
        spectrum_controls.addWidget(self.spectrum_plot_type)

        spectrum_controls.addWidget(QLabel("Spectrum view:"))
        self.spectrum_view_mode = QComboBox()
        self.spectrum_view_mode.setObjectName("spectrum_view_mode")
        self.spectrum_view_mode.addItems(["Individual position", "Mean over positions"])
        self.spectrum_view_mode.currentIndexChanged.connect(
            lambda _: (
                self._refresh_spectrum(time_idx=self._current_playback_index())
                if hasattr(self, "_current_playback_index")
                else None
            )
        )
        spectrum_controls.addWidget(self.spectrum_view_mode)
        self.spectrum_pos_slider = QSlider(Qt.Horizontal)
        self.spectrum_pos_slider.setObjectName("spectrum_pos_slider")
        self.spectrum_pos_slider.setRange(0, 0)
        self.spectrum_pos_slider.valueChanged.connect(
            lambda _: (
                self._refresh_spectrum(time_idx=self._current_playback_index())
                if hasattr(self, "_current_playback_index")
                else None
            )
        )
        self.spectrum_pos_label = QLabel("Pos: 0.00 mm")
        spectrum_controls.addWidget(self.spectrum_pos_label)
        spectrum_controls.addWidget(self.spectrum_pos_slider)

        # Component selector shares the primary control row.
        self.spectrum_component_label = QLabel("Component:")
        spectrum_controls.addWidget(self.spectrum_component_label)
        self.spectrum_component_combo = CheckableComboBox()
        self.spectrum_component_combo.add_items(
            ["Magnitude", "Phase", "Phase (unwrapped)", "Real", "Imaginary", "Mz"]
        )
        self.spectrum_component_combo.set_selected_items(["Magnitude"])
        self.spectrum_component_combo.selection_changed.connect(
            lambda: (
                self._refresh_spectrum(time_idx=self._current_playback_index())
                if hasattr(self, "_current_playback_index")
                else None
            )
        )
        spectrum_controls.addWidget(self.spectrum_component_combo)

        # Heatmap specific mode selector
        self.spectrum_heatmap_mode_label = QLabel("Heatmap mode:")
        self.spectrum_heatmap_mode = QComboBox()
        self.spectrum_heatmap_mode.setObjectName("spectrum_heatmap_mode")
        self.spectrum_heatmap_mode.addItems(
            ["Spin vs Time (Evolution)", "Spin vs Frequency (FFT)"]
        )
        self.spectrum_heatmap_mode.currentTextChanged.connect(
            lambda _: (
                self._refresh_spectrum(time_idx=self._current_playback_index())
                if hasattr(self, "_current_playback_index")
                else None
            )
        )
        self.spectrum_heatmap_mode_label.setVisible(False)
        self.spectrum_heatmap_mode.setVisible(False)
        spectrum_controls.addWidget(self.spectrum_heatmap_mode_label)
        spectrum_controls.addWidget(self.spectrum_heatmap_mode)
        spectrum_layout.addLayout(spectrum_controls)

        spectrum_layout.addWidget(self.spectrum_plot)
        spectrum_layout.addWidget(self.spectrum_plot_3d)
        # Spectrum heatmap using GraphicsLayoutWidget
        self.spectrum_heatmap_layout = pg.GraphicsLayoutWidget()
        self.spectrum_heatmap = self.spectrum_heatmap_layout.addPlot(row=0, col=0)
        self.spectrum_heatmap.setLabel("left", "Spin Index")
        self.spectrum_heatmap.setLabel("bottom", "Frequency", "Hz")
        self.spectrum_heatmap_item = pg.ImageItem()
        self.spectrum_heatmap.addItem(self.spectrum_heatmap_item)
        self.spectrum_heatmap_colorbar = pg.ColorBarItem(
            values=(0, 1), interactive=False
        )
        self.spectrum_heatmap_layout.addItem(
            self.spectrum_heatmap_colorbar, row=0, col=1
        )
        self.spectrum_heatmap_colorbar.setImageItem(self.spectrum_heatmap_item)
        spectrum_layout.addWidget(self.spectrum_heatmap_layout)
        spectrum_container.setLayout(spectrum_layout)
        self.spectrum_tab_index = self.tab_widget.addTab(
            self._wrap_in_scroll_area(spectrum_container), "Spectrum"
        )

        # Spatial profile plot (Mxy and Mz vs position at selected time)
        # Note: Time control is now unified in the universal control below the tabs
        spatial_container = QWidget()
        spatial_layout = QVBoxLayout()
        spatial_layout.setContentsMargins(6, 6, 6, 6)

        # View header
        spatial_header = QHBoxLayout()
        spatial_header.addWidget(_view_title("Spatial Profile"))
        spatial_header.addStretch()
        spatial_layout.addLayout(spatial_header)

        # Display controls
        self.mean_only_checkbox = QCheckBox("Mean only (Mag/Signal/3D)")
        self.mean_only_checkbox.setObjectName("mean_only_checkbox")
        self.mean_only_checkbox.stateChanged.connect(
            lambda _: self.update_plots(self.last_result) if self.last_result else None
        )
        spatial_options = QHBoxLayout()
        self.spatial_options_layout = spatial_options
        spatial_options.addWidget(self.mean_only_checkbox)

        # Toggle for colored position/frequency markers
        self.spatial_markers_checkbox = QCheckBox(
            "Show colored position/frequency markers"
        )
        self.spatial_markers_checkbox.setObjectName("spatial_markers_checkbox")
        self.spatial_markers_checkbox.setChecked(False)
        self.spatial_markers_checkbox.setToolTip(
            "Display vertical lines at each position/frequency with 3D-view colors"
        )
        self.spatial_markers_checkbox.toggled.connect(self._refresh_spatial_view)
        spatial_options.addWidget(self.spatial_markers_checkbox)

        # Component selector for spatial plot
        self.spatial_component_label = QLabel("Component:")
        spatial_options.addWidget(self.spatial_component_label)
        self.spatial_component_combo = CheckableComboBox()
        self.spatial_component_combo.add_items(
            ["Magnitude", "Phase", "Phase (unwrapped)", "Real", "Imaginary"]
        )
        self.spatial_component_combo.set_selected_items(
            ["Magnitude", "Real", "Imaginary"]
        )
        self.spatial_component_combo.selection_changed.connect(
            self._refresh_spatial_view
        )
        spatial_options.addWidget(self.spatial_component_combo, 1)
        spatial_layout.addLayout(spatial_options)

        spatial_controls = QHBoxLayout()
        spatial_controls.addWidget(QLabel("Plot type:"))
        self.spatial_plot_type = QComboBox()
        self.spatial_plot_type.setObjectName("spatial_plot_type")
        self.spatial_plot_type.addItems(["Line", "Heatmap", "Map"])
        # "Map" needs a 2D or 3D position grid; enabled once one was simulated.
        self.spatial_plot_type.model().item(2).setEnabled(False)

        spatial_controls.addWidget(self.spatial_plot_type)
        spatial_controls.addWidget(QLabel("Heatmap mode:"))
        self.spatial_heatmap_mode = QComboBox()
        self.spatial_heatmap_mode.setObjectName("spatial_heatmap_mode")
        self.spatial_heatmap_mode.addItems(
            ["Position vs Frequency", "Position vs Time"]
        )
        self.spatial_heatmap_mode.currentTextChanged.connect(self._refresh_spatial_view)
        spatial_controls.addWidget(self.spatial_heatmap_mode)

        self.spatial_plot_type.currentTextChanged.connect(
            lambda text: self._update_spatial_controls_visibility(text)
        )
        self.spatial_plot_type.currentTextChanged.connect(self._refresh_spatial_view)

        spatial_controls.addWidget(QLabel("View:"))
        self.spatial_mode = QComboBox()  # Renamed from spatial_mode to avoid confusion
        self.spatial_mode.setObjectName("spatial_mode")
        self.spatial_mode.addItems(["Individual freq", "Mean over freqs"])
        self.spatial_mode.currentIndexChanged.connect(self._refresh_spatial_view)
        spatial_controls.addWidget(self.spatial_mode)
        self.spatial_freq_slider = QSlider(Qt.Horizontal)
        self.spatial_freq_slider.setObjectName("spatial_freq_slider")
        self.spatial_freq_slider.setRange(0, 0)
        self.spatial_freq_slider.valueChanged.connect(self._refresh_spatial_view)
        self.spatial_freq_label = QLabel("Freq: 0.0 Hz")
        spatial_controls.addWidget(self.spatial_freq_label)
        spatial_controls.addWidget(self.spatial_freq_slider)
        spatial_layout.addLayout(spatial_controls)

        # Slice through a 3D position grid; the maps, profiles and heatmaps
        # below then show that plane (hidden for lines and planes)
        self.spatial_slice_controls = QWidget()
        spatial_slice_layout = QHBoxLayout(self.spatial_slice_controls)
        spatial_slice_layout.setContentsMargins(0, 0, 0, 0)
        spatial_slice_layout.addWidget(QLabel("Volume slice across:"))
        self.spatial_slice_axis = QComboBox()
        self.spatial_slice_axis.setObjectName("spatial_slice_axis")
        self.spatial_slice_axis.addItems(["x", "y", "z"])
        self.spatial_slice_axis.setCurrentIndex(2)
        self.spatial_slice_axis.currentIndexChanged.connect(self._refresh_spatial_view)
        spatial_slice_layout.addWidget(self.spatial_slice_axis)
        self.spatial_slice_label = QLabel("")
        spatial_slice_layout.addWidget(self.spatial_slice_label)
        self.spatial_slice_slider = QSlider(Qt.Horizontal)
        self.spatial_slice_slider.setObjectName("spatial_slice_slider")
        self.spatial_slice_slider.setRange(0, 0)
        self.spatial_slice_slider.valueChanged.connect(self._refresh_spatial_view)
        spatial_slice_layout.addWidget(self.spatial_slice_slider, 1)
        self.spatial_slice_controls.hide()
        spatial_layout.addWidget(self.spatial_slice_controls)
        self._spatial_slice_state = None

        # Row or column of a 2D position grid shown by the line plots and
        # heatmaps (hidden for lines and single points)
        self.spatial_profile_controls = QWidget()
        spatial_profile_layout = QHBoxLayout(self.spatial_profile_controls)
        spatial_profile_layout.setContentsMargins(0, 0, 0, 0)
        spatial_profile_layout.addWidget(QLabel("Profile along:"))
        self.spatial_profile_axis = QComboBox()
        self.spatial_profile_axis.setObjectName("spatial_profile_axis")
        self.spatial_profile_axis.addItems(["x", "y"])
        self.spatial_profile_axis.currentIndexChanged.connect(
            self._refresh_spatial_view
        )
        spatial_profile_layout.addWidget(self.spatial_profile_axis)
        self.spatial_profile_label = QLabel("")
        spatial_profile_layout.addWidget(self.spatial_profile_label)
        self.spatial_profile_slider = QSlider(Qt.Horizontal)
        self.spatial_profile_slider.setObjectName("spatial_profile_slider")
        self.spatial_profile_slider.setRange(0, 0)
        self.spatial_profile_slider.valueChanged.connect(self._refresh_spatial_view)
        spatial_profile_layout.addWidget(self.spatial_profile_slider, 1)
        self.spatial_profile_controls.hide()
        spatial_layout.addWidget(self.spatial_profile_controls)
        self._spatial_profile_state = None

        # |Mxy|, phase and Mz over a 2D position grid (plot type "Map")
        self.spatial_map_widget = pg.GraphicsLayoutWidget()
        self.spatial_map_widget.setObjectName("spatial_map_widget")
        self.spatial_map_widget.setMinimumHeight(300)
        self.spatial_map_plots = {}
        self.spatial_map_items = {}
        self.spatial_map_colorbars = {}
        self.spatial_map_profile_lines = {}
        map_specs = (
            ("mxy", "|Mxy|", None),
            ("phase", "Phase (°)", _cyclic_colormap()),
            ("mz", "Mz", pg.colormap.get("CET-D1")),
        )
        for column, (key, title, cmap) in enumerate(map_specs):
            plot = self.spatial_map_widget.addPlot(row=0, col=2 * column)
            plot.setTitle(title)
            plot.setAspectLocked(True)
            item = pg.ImageItem(axisOrder="row-major")
            plot.addItem(item)
            colorbar = pg.ColorBarItem(
                values=(-180.0, 180.0) if key == "phase" else (0.0, 1.0),
                colorMap=cmap,
                interactive=False,
            )
            colorbar.setImageItem(item)
            self.spatial_map_widget.addItem(colorbar, row=0, col=2 * column + 1)
            # A dark line under a light dashed one stays visible on any colour
            lines = (
                pg.InfiniteLine(angle=0, pen=pg.mkPen((0, 0, 0, 170), width=3)),
                pg.InfiniteLine(
                    angle=0, pen=pg.mkPen((255, 255, 255), width=1.5, style=Qt.DashLine)
                ),
            )
            for line in lines:
                plot.addItem(line)
            self.spatial_map_plots[key] = plot
            self.spatial_map_items[key] = item
            self.spatial_map_colorbars[key] = colorbar
            self.spatial_map_profile_lines[key] = lines
        self.spatial_map_widget.hide()
        spatial_layout.addWidget(self.spatial_map_widget)

        # Mxy and Mz plots side by side
        spatial_plots_layout = QHBoxLayout()

        # Mxy vs position plot
        self.spatial_mxy_plot = pg.PlotWidget()
        self.spatial_mxy_plot.setLabel("left", "Mxy (transverse)")
        self.spatial_mxy_plot.setLabel("bottom", "Position", "mm")
        self.spatial_mxy_plot.enableAutoRange(x=False, y=False)
        self.spatial_mxy_plot.setDownsampling(mode="peak")
        self.spatial_mxy_plot.setClipToView(True)
        # Slice thickness guides (added once and reused)
        slice_pen = pg.mkPen((180, 180, 180), style=Qt.DashLine)
        self.spatial_slice_lines = {
            "mxy": [
                pg.InfiniteLine(angle=90, pen=slice_pen),
                pg.InfiniteLine(angle=90, pen=slice_pen),
            ],
            "mz": [
                pg.InfiniteLine(angle=90, pen=slice_pen),
                pg.InfiniteLine(angle=90, pen=slice_pen),
            ],
        }
        for ln in self.spatial_slice_lines["mxy"]:
            self.spatial_mxy_plot.addItem(ln)
        spatial_plots_layout.addWidget(self.spatial_mxy_plot)

        # Mz vs position plot
        self.spatial_mz_plot = pg.PlotWidget()
        self.spatial_mz_plot.setLabel("left", "Mz (longitudinal)")
        self.spatial_mz_plot.setLabel("bottom", "Position", "mm")
        self.spatial_mz_plot.enableAutoRange(x=False, y=False)
        self.spatial_mz_plot.setDownsampling(mode="peak")
        self.spatial_mz_plot.setClipToView(True)
        for ln in self.spatial_slice_lines["mz"]:
            self.spatial_mz_plot.addItem(ln)
        spatial_plots_layout.addWidget(self.spatial_mz_plot)

        spatial_layout.addLayout(spatial_plots_layout)

        # Heatmap container (hidden by default)
        self.spatial_heatmap_container = QWidget()
        spatial_heatmap_splitter = QSplitter(Qt.Vertical)
        spatial_heatmap_splitter.setContentsMargins(0, 0, 0, 0)

        self.spatial_heatmap_mxy_layout = pg.GraphicsLayoutWidget()
        self.spatial_heatmap_mxy = self.spatial_heatmap_mxy_layout.addPlot(row=0, col=0)
        self.spatial_heatmap_mxy.setLabel("bottom", "Position", "mm")
        self.spatial_heatmap_mxy.setLabel("left", "Frequency", "Hz")
        self.spatial_heatmap_mxy.setTitle("Mxy magnitude (|Mxy|)")
        self.spatial_heatmap_mxy_item = pg.ImageItem()
        self.spatial_heatmap_mxy.addItem(self.spatial_heatmap_mxy_item)
        self.spatial_heatmap_mxy_colorbar = pg.ColorBarItem(
            values=(0, 1), interactive=False
        )
        self.spatial_heatmap_mxy_layout.addItem(
            self.spatial_heatmap_mxy_colorbar, row=0, col=1
        )
        self.spatial_heatmap_mxy_colorbar.setImageItem(self.spatial_heatmap_mxy_item)
        spatial_heatmap_splitter.addWidget(self.spatial_heatmap_mxy_layout)

        self.spatial_heatmap_mz_layout = pg.GraphicsLayoutWidget()
        self.spatial_heatmap_mz = self.spatial_heatmap_mz_layout.addPlot(row=0, col=0)
        self.spatial_heatmap_mz.setLabel("bottom", "Position", "mm")
        self.spatial_heatmap_mz.setLabel("left", "Frequency", "Hz")
        self.spatial_heatmap_mz.setTitle("Mz")
        self.spatial_heatmap_mz_item = pg.ImageItem()
        self.spatial_heatmap_mz.addItem(self.spatial_heatmap_mz_item)
        self.spatial_heatmap_mz_colorbar = pg.ColorBarItem(
            values=(0, 1), interactive=False
        )
        self.spatial_heatmap_mz_layout.addItem(
            self.spatial_heatmap_mz_colorbar, row=0, col=1
        )
        self.spatial_heatmap_mz_colorbar.setImageItem(self.spatial_heatmap_mz_item)
        spatial_heatmap_splitter.addWidget(self.spatial_heatmap_mz_layout)

        self.spatial_heatmap_container.setLayout(QVBoxLayout())
        self.spatial_heatmap_container.layout().addWidget(spatial_heatmap_splitter)
        self.spatial_heatmap_container.hide()
        spatial_layout.addWidget(self.spatial_heatmap_container)

        spatial_container.setLayout(spatial_layout)
        self.spatial_tab_index = self.tab_widget.addTab(
            self._wrap_in_scroll_area(spatial_container), "Spatial"
        )

        # === EVENT-BASED 3D SEQUENCE SIMULATION ===
        self.sequence_simulation_widget = None
        self.sequence_simulation_placeholder = QWidget()
        # QTabWidget's internal stacked layout includes the minimum size of
        # every page, even when its tab is hidden.  Once the large Sequence
        # workspace has been initialized, that would otherwise enlarge the
        # Free Mode window beyond the available screen on the next switch.
        # The page still expands normally while active; it simply does not
        # impose its content's minimum size on the other workspace.
        self.sequence_simulation_placeholder.setSizePolicy(
            QSizePolicy.Ignored, QSizePolicy.Ignored
        )
        placeholder_layout = QVBoxLayout(self.sequence_simulation_placeholder)
        placeholder_layout.setContentsMargins(0, 0, 0, 0)
        placeholder_layout.addWidget(
            QLabel("Open this tab to initialize the 3D sequence simulation workspace.")
        )
        placeholder_layout.addStretch()
        self.sequence_simulation_tab_index = self.tab_widget.addTab(
            self.sequence_simulation_placeholder, "Sequence Simulation"
        )
        self.tab_widget.currentChanged.connect(
            self._ensure_sequence_simulation_workspace
        )

        # === PHANTOM TAB (2D/3D Imaging) ===
        if PHANTOM_AVAILABLE:
            self.phantom_widget = None
            self.phantom_placeholder = QWidget()
            self.phantom_placeholder.setSizePolicy(
                QSizePolicy.Ignored, QSizePolicy.Ignored
            )
            phantom_layout = QVBoxLayout(self.phantom_placeholder)
            phantom_layout.setContentsMargins(0, 0, 0, 0)
            phantom_layout.addWidget(
                QLabel("Open this tab to initialize the Phantom workspace.")
            )
            phantom_layout.addStretch()
            self.phantom_subtabs = QTabWidget()
            self.phantom_subtabs.addTab(self.phantom_placeholder, "Phantom")
            self.phantom_tab_index = self.tab_widget.addTab(
                self.phantom_subtabs, "Phantom"
            )
            self.tab_widget.currentChanged.connect(self._ensure_phantom_workspace)
        else:
            self.phantom_widget = None
            self.phantom_tab_index = -1

        # === SPATIAL B1 FIELD TAB ===
        self.b1_widget = None
        self.b1_placeholder = QWidget()
        self.b1_placeholder.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Ignored)
        b1_layout = QVBoxLayout(self.b1_placeholder)
        b1_layout.setContentsMargins(0, 0, 0, 0)
        b1_layout.addWidget(
            QLabel("Open this tab to initialize the transmit/receive B1 workspace.")
        )
        b1_layout.addStretch()
        self.b1_subtabs = QTabWidget()
        self.b1_subtabs.addTab(self.b1_placeholder, "Coils")
        self.b1_tab_index = self.tab_widget.addTab(self.b1_subtabs, "B1 Fields")
        self.tab_widget.currentChanged.connect(self._ensure_b1_workspace)

        # === PHANTOM + B1 COMBINATION ===
        # A sub-tab of both Phantom and B1 Fields. There is one combination
        # view; it moves into whichever of the two sub-tabs is shown.
        self.b1_combo_widget = None
        self._b1_combo_hosts = {}
        for subtabs in self._b1_combo_subtab_widgets():
            host = QWidget()
            host_layout = QVBoxLayout(host)
            host_layout.setContentsMargins(0, 0, 0, 0)
            subtabs.addTab(host, "Phantom + B1")
            subtabs.setTabToolTip(
                1,
                "Step through axial, coronal, and sagittal B1 maps with the "
                "phantom outline overlaid.",
            )
            self._b1_combo_hosts[subtabs] = host
            subtabs.currentChanged.connect(self._b1_subtab_changed)
        self._b1_subtab_index = 0
        # Connected after the lazy builders so the opened workspace exists.
        self.tab_widget.currentChanged.connect(self._place_b1_combo_workspace)
        self.tab_widget.currentChanged.connect(self._show_default_phantom_preview)

        # === STATIC B0 FIELD TAB ===
        self.b0_widget = None
        self.b0_page = QWidget()
        self.b0_page.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Ignored)
        b0_layout = QVBoxLayout(self.b0_page)
        b0_layout.setContentsMargins(0, 0, 0, 0)
        b0_layout.addWidget(QLabel("Open this tab to initialize the B0 workspace."))
        b0_layout.addStretch()
        self.b0_tab_index = self.tab_widget.addTab(self.b0_page, "B0 Field")
        self.tab_widget.currentChanged.connect(self._ensure_b0_workspace)

        self.receiver_noise_workspace = None
        self.receiver_noise_page = QWidget()
        self.receiver_noise_page.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Ignored)
        receiver_layout = QVBoxLayout(self.receiver_noise_page)
        receiver_layout.setContentsMargins(0, 0, 0, 0)
        receiver_layout.addWidget(
            QLabel("Open this tab to configure and preview receiver noise.")
        )
        receiver_layout.addStretch()
        self.receiver_noise_tab_index = self.tab_widget.addTab(
            self.receiver_noise_page, "Receiver / Noise"
        )
        self.tab_widget.currentChanged.connect(self._ensure_receiver_noise_workspace)

        # Shown only in Sequence Mode with gradient-waveform spoiling; the
        # ideal crusher needs no subvoxel grid, so there is nothing to explain.
        self.spoiling_analysis_page = QWidget()
        self.spoiling_analysis_page.setSizePolicy(
            QSizePolicy.Ignored, QSizePolicy.Ignored
        )
        spoiling_layout = QVBoxLayout(self.spoiling_analysis_page)
        spoiling_layout.setContentsMargins(0, 0, 0, 0)
        spoiling_layout.addWidget(
            QLabel("Open this tab to inspect the gradient spoiling analysis.")
        )
        spoiling_layout.addStretch()
        self.spoiling_analysis_tab_index = self.tab_widget.addTab(
            self.spoiling_analysis_page, "Spoiling Analysis"
        )
        self._spoiling_analysis_placed = False
        self.tab_widget.currentChanged.connect(self._ensure_spoiling_analysis_workspace)

        # Sequence Mode only; the view lives in the sequence widget and moves
        # here when the tab is first opened.
        self.psf_analysis_page = QWidget()
        self.psf_analysis_page.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Ignored)
        psf_layout = QVBoxLayout(self.psf_analysis_page)
        psf_layout.setContentsMargins(0, 0, 0, 0)
        psf_layout.addWidget(
            QLabel("Open this tab to compute the point-spread function.")
        )
        psf_layout.addStretch()
        self.psf_analysis_tab_index = self.tab_widget.addTab(
            self.psf_analysis_page, "PSF Analysis"
        )
        self._psf_analysis_placed = False
        self.tab_widget.currentChanged.connect(self._ensure_psf_analysis_workspace)

        # Sequence Mode only, placed like PSF Analysis.
        self.kspace_page = QWidget()
        self.kspace_page.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Ignored)
        kspace_layout = QVBoxLayout(self.kspace_page)
        kspace_layout.setContentsMargins(0, 0, 0, 0)
        kspace_layout.addWidget(QLabel("Open this tab to see the k-space trajectory."))
        kspace_layout.addStretch()
        self.kspace_tab_index = self.tab_widget.addTab(
            self.kspace_page, "k-Space Trajectory"
        )
        self._kspace_placed = False
        self.tab_widget.currentChanged.connect(self._ensure_kspace_workspace)

        # === TEMPORARY SESSION SIMULATIONS ===
        # This intentionally lives next to Phantom + B1 and is separate from
        # the persistent, file-based Project Explorer in the File menu.
        self.simulation_explorer = SessionSimulationExplorer(self)
        self.simulation_explorer.run_open_requested.connect(
            self._open_session_simulation_run
        )
        self.simulation_explorer.run_deleted.connect(
            self._delete_session_simulation_run
        )
        self.simulation_explorer.runs_export_requested.connect(
            self._export_session_simulation_runs
        )
        self.simulation_explorer.run_renamed.connect(
            self._rename_session_simulation_run
        )
        self.simulation_explorer_tab_index = self.tab_widget.addTab(
            self.simulation_explorer, "Simulations"
        )

        # === SEQUENCE PARAMETER LOOP ===
        # Kept out of the compact Run panel because it is an occasional
        # workflow. The tab is revealed only after the corresponding button in
        # Sequence Simulation has been clicked.
        self.sequence_parameter_loop_tab_opened = False
        self.sequence_parameter_loop_page = QWidget()
        self.sequence_parameter_loop_page.setSizePolicy(
            QSizePolicy.Ignored, QSizePolicy.Ignored
        )
        parameter_loop_page_layout = QVBoxLayout(self.sequence_parameter_loop_page)
        parameter_loop_page_layout.setContentsMargins(24, 20, 24, 20)
        parameter_loop_title = QLabel("Sequence Parameter Loop")
        parameter_loop_title_font = parameter_loop_title.font()
        parameter_loop_title_font.setBold(True)
        parameter_loop_title_font.setPointSize(
            max(parameter_loop_title_font.pointSize() + 2, 12)
        )
        parameter_loop_title.setFont(parameter_loop_title_font)
        parameter_loop_page_layout.addWidget(parameter_loop_title)
        parameter_loop_description = QLabel(
            "Select a numerical parameter and enter comma-separated values or "
            "a formula with an x range and number of points. Explore each completed "
            "run in Reconstruction Explorer."
        )
        parameter_loop_description.setWordWrap(True)
        parameter_loop_page_layout.addWidget(parameter_loop_description)
        self.sequence_parameter_loop_panel_host = QWidget()
        self.sequence_parameter_loop_panel_host.setMaximumWidth(680)
        self.sequence_parameter_loop_panel_layout = QVBoxLayout(
            self.sequence_parameter_loop_panel_host
        )
        self.sequence_parameter_loop_panel_layout.setContentsMargins(0, 8, 0, 0)
        parameter_loop_body = QWidget()
        parameter_loop_body_layout = QHBoxLayout(parameter_loop_body)
        parameter_loop_body_layout.setContentsMargins(0, 0, 0, 0)
        parameter_loop_body_layout.setSpacing(24)
        parameter_loop_body_layout.addWidget(
            self.sequence_parameter_loop_panel_host, 1, Qt.AlignTop
        )
        self.sequence_parameter_loop_plot_host = QWidget()
        self.sequence_parameter_loop_plot_host.setMinimumWidth(240)
        self.sequence_parameter_loop_plot_host.setMaximumWidth(440)
        self.sequence_parameter_loop_plot_layout = QVBoxLayout(
            self.sequence_parameter_loop_plot_host
        )
        self.sequence_parameter_loop_plot_layout.setContentsMargins(0, 8, 0, 0)
        parameter_loop_body_layout.addWidget(
            self.sequence_parameter_loop_plot_host, 1, Qt.AlignTop
        )
        parameter_loop_page_layout.addWidget(parameter_loop_body, 0, Qt.AlignTop)
        parameter_loop_page_layout.addStretch(1)
        self.sequence_parameter_loop_tab_index = self.tab_widget.addTab(
            self.sequence_parameter_loop_page, "Parameter Loop"
        )
        self._set_main_tab_visible(self.sequence_parameter_loop_tab_index, False)

        # === K-SPACE TAB (Signal-based simulation) ===
        if KSPACE_AVAILABLE:

            def get_phantom_for_kspace():
                """Get current phantom from PhantomWidget."""
                if self.phantom_widget is not None:
                    return self.phantom_widget.current_phantom
                return None

            def get_magnetization_for_kspace():
                """Get magnetization from last Bloch simulation."""
                if self.last_result is not None:
                    return {
                        "mx": self.last_result.get("mx"),
                        "my": self.last_result.get("my"),
                        "mz": self.last_result.get("mz"),
                    }
                return None

            self.kspace_widget = KSpaceWidget(
                self,
                get_phantom_callback=get_phantom_for_kspace,
                get_magnetization_callback=get_magnetization_for_kspace,
            )
            self.imaging_simulation_tab_index = self.tab_widget.addTab(
                self._wrap_in_scroll_area(self.kspace_widget), "Imaging Simulation"
            )
        else:
            self.kspace_widget = None
            self.imaging_simulation_tab_index = -1

        # === PARAMETER SWEEP TAB ===
        self.param_sweep_widget = ParameterSweepWidget(self)
        self.parameter_sweep_tab_index = self.tab_widget.addTab(
            self._wrap_in_scroll_area(self.param_sweep_widget), "Parameter Sweep"
        )

        # === RF PULSE DESIGN TAB ===
        self.rf_design_tab_index = self.tab_widget.addTab(
            self._wrap_in_scroll_area(self.rf_designer_tab), "RF Design"
        )

        # === SLICE EXPLORER TAB ===
        self.slice_explorer = SliceSelectionExplorer(self, rf_designer=self.rf_designer)
        self.slice_explorer_tab_index = self.tab_widget.addTab(
            self._wrap_in_scroll_area(self.slice_explorer), "Slice Explorer"
        )

        # Wire up signals for the panel instance (tab instance is wired via self.rf_designer alias earlier)
        self.rf_designer_panel.pulse_changed.connect(
            self.sequence_designer.set_custom_pulse
        )
        self.rf_designer_panel.pulse_changed.connect(
            lambda _: self._auto_update_ssfp_amplitude()
        )

        # Log console lives in its own tab to save vertical space
        log_tab = QWidget()
        log_layout = QVBoxLayout()
        log_layout.setContentsMargins(6, 6, 6, 6)
        self.log_widget = QTextEdit()
        self.log_widget.setReadOnly(True)
        log_layout.addWidget(self.log_widget)
        log_tab.setLayout(log_layout)
        self.log_tab_index = self.tab_widget.addTab(
            self._wrap_in_scroll_area(log_tab), "Log"
        )

        # Add time cursor lines to spatial plots for synchronization
        self.spatial_mxy_time_line = pg.InfiniteLine(
            angle=90, pen=pg.mkPen("y", width=2)
        )
        self.spatial_mxy_time_line.hide()
        self.spatial_mxy_plot.addItem(self.spatial_mxy_time_line)

        self.spatial_mz_time_line = pg.InfiniteLine(
            angle=90, pen=pg.mkPen("y", width=2)
        )
        self.spatial_mz_time_line.hide()
        self.spatial_mz_plot.addItem(self.spatial_mz_time_line)

        # Share spatial time lines with the 3D viewer for synchronized scrubbing
        self.mag_3d.spatial_mxy_time_line = self.spatial_mxy_time_line
        self.mag_3d.spatial_mz_time_line = self.spatial_mz_time_line

        right_layout.addWidget(self.tab_widget, 1)

        # Apply initial colormap selection now that heatmaps are constructed
        self._apply_heatmap_colormap(self.heatmap_colormap_name)

        # Default to the 3D Vector tab so users immediately see the vector view
        if hasattr(self, "mag_3d"):
            # Find the tab that contains the 3D viewer (or its scroll wrapper)
            for i in range(self.tab_widget.count()):
                if self.tab_widget.tabText(i) == "3D Vector":
                    self.tab_widget.setCurrentIndex(i)
                    break

        self._install_main_tab_groups()

        # Connect tab change to optimize rendering
        self._last_main_tab_index = self.tab_widget.currentIndex()
        self.tab_widget.currentChanged.connect(self._on_tab_changed)

        # Add panels to main layout
        self.main_splitter = QSplitter(Qt.Horizontal)
        self.main_splitter.addWidget(left_container)
        self.main_splitter.addWidget(right_panel)
        # Window resizes go to the plots; the parameter panel keeps its width.
        self.main_splitter.setStretchFactor(0, 0)
        self.main_splitter.setStretchFactor(1, 1)
        self.main_splitter.setSizes([420, 1000])
        main_layout.addWidget(self.main_splitter, 1)

        # Push initial time-step into designers
        self._update_time_step(self.time_step_spin.value())

        # Menu bar
        self.create_menu()
        self.set_workspace_mode("free")

        # Status bar
        self.statusBar().showMessage("Ready")

        # Connect universal time control to all views
        self._setup_time_synchronization()

        # Connect view mode controls for synchronization
        self.mag_3d.view_mode_combo.currentTextChanged.connect(self._sync_view_modes)
        self.mag_view_mode.currentTextChanged.connect(self._sync_view_modes)
        self.mag_3d.selector_slider.valueChanged.connect(self._sync_selectors)
        self.mag_view_selector.valueChanged.connect(self._sync_selectors)

        # Initialize spatial controls visibility
        self._update_spatial_controls_visibility(self.spatial_plot_type.currentText())

        # Initialize tab highlights
        self._update_tab_highlights()

        # Ensure every interactive field in the main GUI explains its purpose.
        self._configure_control_tooltips()

    def _ensure_sequence_simulation_workspace(self, index: int):
        """Create heavy sequence plots only when their tab is opened."""
        if (
            index != getattr(self, "sequence_simulation_tab_index", -1)
            or self.sequence_simulation_widget is not None
        ):
            return
        layout = self.sequence_simulation_placeholder.layout()
        while layout.count():
            item = layout.takeAt(0)
            widget = item.widget()
            if widget is not None:
                widget.hide()
                widget.deleteLater()
        # The settings object can be replaced by tests or project hosts before
        # this lazy workspace is created. Re-read the persisted shared B0 so a
        # newly constructed sequence page cannot reintroduce its 3 T fallback.
        workspace_defaults = WorkspaceDefaults.from_settings(self.app_settings)
        self._workspace_field_strength_t = workspace_defaults.field_strength_t
        self._workspace_nucleus = workspace_defaults.phantom_nucleus
        self.sequence_simulation_widget = SequenceSimulationWidget(self)
        self.sequence_simulation_widget.receiver_noise.coil_fields = (
            self._b1_workspace_fields
        )
        self.sequence_simulation_widget.parameter_loop_requested.connect(
            self._show_sequence_parameter_loop
        )
        self.sequence_simulation_widget.spoiler_mode_changed.connect(
            self._update_spoiling_analysis_tab_visibility
        )
        self.sequence_simulation_widget.spoiling_analysis_requested.connect(
            self._open_spoiling_analysis_tab
        )
        self.sequence_simulation_widget.psf_analysis_requested.connect(
            self._open_psf_analysis_tab
        )
        self.sequence_simulation_widget.kspace_requested.connect(self._open_kspace_tab)
        self.sequence_simulation_widget.receiver_noise_requested.connect(
            self._open_receiver_noise_tab
        )
        self._update_spoiling_analysis_tab_visibility()
        self.sequence_parameter_loop_panel_layout.addWidget(
            self.sequence_simulation_widget.parameter_loop_group
        )
        self.sequence_simulation_widget.parameter_loop_group.show()
        self.sequence_parameter_loop_plot_layout.addWidget(
            self.sequence_simulation_widget.parameter_loop_plot
        )
        self.sequence_simulation_widget.parameter_loop_plot.show()
        layout.addWidget(self.sequence_simulation_widget)
        self._connect_phantom_sequence_workspaces()

    def _show_sequence_parameter_loop(self):
        """Reveal and open the on-demand sequence parameter-loop workspace."""
        sequence_widget = self.sequence_simulation_widget
        if sequence_widget is not None:
            sequence_widget.prepare_parameter_loop_workspace()
        self.sequence_parameter_loop_tab_opened = True
        self._set_main_tab_visible(self.sequence_parameter_loop_tab_index, True)
        self.tab_widget.setCurrentIndex(self.sequence_parameter_loop_tab_index)

    def _open_receiver_noise_tab(self):
        self._set_main_tab_visible(self.receiver_noise_tab_index, True)
        self.tab_widget.setCurrentIndex(self.receiver_noise_tab_index)

    def _ensure_receiver_noise_workspace(self, index):
        if (
            index != self.receiver_noise_tab_index
            or self.receiver_noise_workspace is not None
        ):
            return
        self._ensure_sequence_simulation_workspace(self.sequence_simulation_tab_index)
        layout = self.receiver_noise_page.layout()
        while layout.count():
            item = layout.takeAt(0)
            widget = item.widget()
            if widget is not None:
                widget.hide()
                widget.deleteLater()
        self.receiver_noise_workspace = ReceiverNoiseWorkspace(
            self.sequence_simulation_widget.receiver_noise,
            self,
            context=self.sequence_simulation_widget.receiver_budget_context,
        )
        layout.addWidget(self.receiver_noise_workspace)

    def _ensure_spoiling_analysis_workspace(self, index):
        if index != self.spoiling_analysis_tab_index or self._spoiling_analysis_placed:
            return
        self._ensure_sequence_simulation_workspace(self.sequence_simulation_tab_index)
        layout = self.spoiling_analysis_page.layout()
        while layout.count():
            item = layout.takeAt(0)
            widget = item.widget()
            if widget is not None:
                widget.hide()
                widget.deleteLater()
        layout.addWidget(self.sequence_simulation_widget.spoiling_analysis_view)
        self._spoiling_analysis_placed = True

    def _ensure_psf_analysis_workspace(self, index):
        if index != self.psf_analysis_tab_index or self._psf_analysis_placed:
            return
        self._ensure_sequence_simulation_workspace(self.sequence_simulation_tab_index)
        layout = self.psf_analysis_page.layout()
        while layout.count():
            item = layout.takeAt(0)
            widget = item.widget()
            if widget is not None:
                widget.hide()
                widget.deleteLater()
        layout.addWidget(self.sequence_simulation_widget.psf_analysis_view)
        self._psf_analysis_placed = True

    def _ensure_kspace_workspace(self, index):
        if index != self.kspace_tab_index or self._kspace_placed:
            return
        self._ensure_sequence_simulation_workspace(self.sequence_simulation_tab_index)
        layout = self.kspace_page.layout()
        while layout.count():
            item = layout.takeAt(0)
            widget = item.widget()
            if widget is not None:
                widget.hide()
                widget.deleteLater()
        layout.addWidget(self.sequence_simulation_widget.kspace_trajectory_view)
        self._kspace_placed = True

    def _open_kspace_tab(self):
        if getattr(self, "workspace_mode", None) == "sequence":
            self.tab_widget.setCurrentIndex(self.kspace_tab_index)

    def _open_psf_analysis_tab(self):
        if getattr(self, "workspace_mode", None) == "sequence":
            self.tab_widget.setCurrentIndex(self.psf_analysis_tab_index)

    def _open_spoiling_analysis_tab(self):
        if self._spoiling_analysis_tab_wanted():
            self.tab_widget.setCurrentIndex(self.spoiling_analysis_tab_index)

    def _spoiling_analysis_tab_wanted(self) -> bool:
        """Whether the Spoiling Analysis tab belongs to the current workspace."""
        if getattr(self, "workspace_mode", None) != "sequence":
            return False
        sequence_widget = getattr(self, "sequence_simulation_widget", None)
        if sequence_widget is not None:
            return sequence_widget.spoiler_mode == "gradient"
        return self._load_sequence_spoiler_mode() == "gradient"

    def _update_spoiling_analysis_tab_visibility(self, *_):
        if not hasattr(self, "spoiling_analysis_tab_index"):
            return
        visible = self._spoiling_analysis_tab_wanted()
        if (
            not visible
            and self.tab_widget.currentIndex() == self.spoiling_analysis_tab_index
        ):
            # Leave the tab before hiding it so Qt does not walk through the
            # neighbouring tabs and initialize them.
            self.tab_widget.setCurrentIndex(self.sequence_simulation_tab_index)
        self._set_main_tab_visible(self.spoiling_analysis_tab_index, visible)

    def _ensure_phantom_workspace(self, index: int):
        """Create phantom designer/viewers only when their tab is opened."""
        if (
            index != getattr(self, "phantom_tab_index", -1)
            or self.phantom_widget is not None
        ):
            return
        layout = self.phantom_placeholder.layout()
        while layout.count():
            item = layout.takeAt(0)
            widget = item.widget()
            if widget is not None:
                widget.hide()
                widget.deleteLater()
        workspace_defaults = WorkspaceDefaults.from_settings(self.app_settings)
        self._workspace_field_strength_t = workspace_defaults.field_strength_t
        self._workspace_nucleus = workspace_defaults.phantom_nucleus
        self.phantom_widget = PhantomWidget(self)
        layout.addWidget(self.phantom_widget)
        self._connect_phantom_sequence_workspaces()

    def _ensure_b1_workspace(self, index: int):
        """Create the B1 editors only when their focused tab is opened."""
        if index != getattr(self, "b1_tab_index", -1) or self.b1_widget is not None:
            return
        layout = self.b1_placeholder.layout()
        while layout.count():
            item = layout.takeAt(0)
            widget = item.widget()
            if widget is not None:
                widget.hide()
                widget.deleteLater()
        self.b1_widget = B1WorkspaceWidget(self)
        layout.addWidget(self.b1_widget)
        self.b1_widget.fields_changed.connect(self._on_b1_fields_changed)
        self.b1_widget.phantom_updated.connect(self._on_b1_phantom_updated)
        phantom_widget = getattr(self, "phantom_widget", None)
        self.b1_widget.set_phantom(
            None if phantom_widget is None else phantom_widget.current_phantom
        )
        self._on_b1_fields_changed(
            self.b1_widget.tx_field,
            self.b1_widget.rx_field,
        )
        self._connect_sequence_b1_display()

    def _ensure_b0_workspace(self, index: int):
        """Create the B0 editor only when its tab is opened."""
        if index != getattr(self, "b0_tab_index", -1) or self.b0_widget is not None:
            return
        layout = self.b0_page.layout()
        while layout.count():
            item = layout.takeAt(0)
            widget = item.widget()
            if widget is not None:
                widget.hide()
                widget.deleteLater()
        self.b0_widget = B0WorkspaceWidget(self)
        layout.addWidget(self.b0_widget)
        self.b0_widget.phantom_updated.connect(self._on_b0_phantom_updated)
        phantom_widget = getattr(self, "phantom_widget", None)
        self.b0_widget.set_phantom(
            None if phantom_widget is None else phantom_widget.current_phantom
        )

    def _b1_combo_subtab_widgets(self):
        """The Phantom and B1 Fields sub-tab bars that hold Phantom + B1."""
        subtabs = [getattr(self, "phantom_subtabs", None), self.b1_subtabs]
        return [widget for widget in subtabs if widget is not None]

    def _shown_b1_combo_host(self):
        """The Phantom + B1 sub-tab page on screen, or None."""
        current = self.tab_widget.currentWidget()
        host = self._b1_combo_hosts.get(current)
        if host is None or current.currentWidget() is not host:
            return None
        return host

    def _b1_subtab_changed(self, index: int):
        subtabs = self.sender()
        if (
            subtabs is self.b1_subtabs
            and self._b1_subtab_index == 0
            and index != 0
            and self.b1_widget is not None
            and not self.b1_widget.confirm_pending_changes()
        ):
            blocked = subtabs.blockSignals(True)
            subtabs.setCurrentIndex(0)
            subtabs.blockSignals(blocked)
            return
        if subtabs is self.b1_subtabs:
            self._b1_subtab_index = index
        self._place_b1_combo_workspace()
        self._show_default_phantom_preview(self.tab_widget.currentIndex())

    def _place_b1_combo_workspace(self, *_):
        """Create the combined B1/phantom view when shown and move it there."""
        host = self._shown_b1_combo_host()
        if host is None:
            return
        if self.b1_combo_widget is None:
            self.b1_combo_widget = B1PhantomCombinationWidget(self)
            phantom_widget = getattr(self, "phantom_widget", None)
            self.b1_combo_widget.set_phantom(
                None if phantom_widget is None else phantom_widget.current_phantom
            )
            b1_widget = getattr(self, "b1_widget", None)
            self.b1_combo_widget.set_fields(
                None if b1_widget is None else b1_widget.tx_field,
                None if b1_widget is None else b1_widget.rx_field,
            )
            self._connect_sequence_b1_display()
        if self.b1_combo_widget.parent() is not host:
            host.layout().addWidget(self.b1_combo_widget)
            self.b1_combo_widget.show()

    def _show_default_phantom_preview(self, index: int):
        """Show the default sphere the sequence simulates while none is chosen."""
        combo_shown = self._shown_b1_combo_host() is not None
        designer_shown = (
            index == getattr(self, "phantom_tab_index", -1) and not combo_shown
        )
        if not (designer_shown or combo_shown):
            return
        phantom_widget = getattr(self, "phantom_widget", None)
        if phantom_widget is not None and phantom_widget.current_phantom is not None:
            return
        sequence_widget = getattr(self, "sequence_simulation_widget", None)
        if sequence_widget is None:
            return
        # Cached by the sequence widget and rebuilt only when nucleus,
        # reference or the encoded grid change.
        phantom = sequence_widget._default_sequence_phantom()
        if phantom is None:
            return
        if designer_shown and phantom_widget is not None:
            phantom_widget.show_default_phantom(phantom)
        combo_widget = getattr(self, "b1_combo_widget", None)
        if combo_shown and combo_widget is not None:
            if combo_widget.phantom is not phantom:
                combo_widget.set_phantom(phantom)

    def _connect_phantom_sequence_workspaces(self):
        """Keep all focused workspaces synchronized to the shared phantom."""
        phantom_widget = getattr(self, "phantom_widget", None)
        sequence_widget = getattr(self, "sequence_simulation_widget", None)
        if phantom_widget is not None:
            try:
                phantom_widget.phantom_creator.phantom_created.connect(
                    self._on_shared_phantom_changed,
                    type=Qt.UniqueConnection,
                )
            except TypeError:
                pass
            try:
                phantom_widget.phantom_creator.field_strength_changed.connect(
                    self._synchronize_workspace_field_strength,
                    type=Qt.UniqueConnection,
                )
            except TypeError:
                pass
            try:
                phantom_widget.phantom_creator.nucleus_changed.connect(
                    self._synchronize_workspace_nucleus,
                    type=Qt.UniqueConnection,
                )
            except TypeError:
                pass
        if sequence_widget is not None:
            try:
                sequence_widget.field_strength_t.valueChanged.connect(
                    self._synchronize_workspace_field_strength,
                    type=Qt.UniqueConnection,
                )
            except TypeError:
                pass
            try:
                sequence_widget.nucleus.currentTextChanged.connect(
                    self._synchronize_workspace_nucleus,
                    type=Qt.UniqueConnection,
                )
            except TypeError:
                pass
        self._connect_sequence_b1_display()
        phantom = None if phantom_widget is None else phantom_widget.current_phantom
        if phantom is not None:
            self._on_shared_phantom_changed(phantom)
        else:
            self._synchronize_workspace_field_strength(self._workspace_field_strength_t)
            self._synchronize_workspace_nucleus(self._workspace_nucleus)

    def _synchronize_workspace_field_strength(self, value_t):
        """Use one B0 value for sequence, probe, and phantom design controls."""
        if getattr(self, "_synchronizing_workspace_field_strength", False):
            return
        value_t = float(value_t)
        if not np.isfinite(value_t) or value_t <= 0.0:
            return
        self._synchronizing_workspace_field_strength = True
        try:
            self._workspace_field_strength_t = value_t
            settings = getattr(self, "app_settings", None)
            if settings is not None:
                settings.setValue("defaults/field_strength_t", value_t)
            tissue_widget = getattr(self, "tissue_widget", None)
            if tissue_widget is not None and not np.isclose(
                tissue_widget.get_field_strength(), value_t
            ):
                tissue_widget.set_field_strength(value_t)
            sequence_widget = getattr(self, "sequence_simulation_widget", None)
            sequence_field_control = (
                None
                if sequence_widget is None
                else getattr(sequence_widget, "field_strength_t", None)
            )
            try:
                sequence_value = float(sequence_field_control.value())
            except (AttributeError, TypeError, ValueError):
                sequence_value = None
            if sequence_value is not None and not np.isclose(sequence_value, value_t):
                sequence_field_control.setValue(value_t)
            phantom_widget = getattr(self, "phantom_widget", None)
            if phantom_widget is not None:
                creator = phantom_widget.phantom_creator
                if not np.isclose(creator.get_field_strength(), value_t):
                    creator.set_field_strength(value_t)
                phantom = phantom_widget.current_phantom
                if isinstance(phantom, (SpectralPhantom, DynamicSpectralPhantom)):
                    rebase_phantom_polarization(
                        phantom,
                        field_strength_t=value_t,
                        nucleus=phantom.nucleus,
                    )
                    phantom.field_strength = value_t
                    design_metadata = phantom.metadata.get("phantom_design")
                    if isinstance(design_metadata, dict):
                        design_metadata["field_strength_t"] = value_t
                    creator.current_phantom = phantom
                elif phantom is not None:
                    phantom.metadata["field_strength_t"] = value_t
                    phantom.metadata["field_strength"] = value_t
            if sequence_widget is not None:
                sequence_widget.refresh_object_summary()
        finally:
            self._synchronizing_workspace_field_strength = False

    def _synchronize_workspace_nucleus(self, nucleus):
        """Use one concrete reference nucleus in every simulation workspace."""
        if getattr(self, "_synchronizing_workspace_nucleus", False):
            return
        nucleus = str(nucleus).strip()
        if nucleus not in NUCLEUS_GAMMA_HZ_PER_T:
            return
        self._synchronizing_workspace_nucleus = True
        try:
            self._workspace_nucleus = nucleus
            settings = getattr(self, "app_settings", None)
            if settings is not None:
                settings.setValue("defaults/phantom_nucleus", nucleus)

            tissue_widget = getattr(self, "tissue_widget", None)
            if tissue_widget is not None and tissue_widget.get_nucleus() != nucleus:
                tissue_widget.set_nucleus(nucleus)

            sequence_widget = getattr(self, "sequence_simulation_widget", None)
            sequence_nucleus = (
                None
                if sequence_widget is None
                else getattr(sequence_widget, "nucleus", None)
            )
            if (
                sequence_nucleus is not None
                and sequence_nucleus.currentText() != nucleus
            ):
                sequence_nucleus.setCurrentText(nucleus)

            phantom_widget = getattr(self, "phantom_widget", None)
            if phantom_widget is not None:
                creator = phantom_widget.phantom_creator
                if creator.get_nucleus() != nucleus:
                    creator.set_nucleus(nucleus)
                phantom = phantom_widget.current_phantom
                if isinstance(phantom, (SpectralPhantom, DynamicSpectralPhantom)):
                    rebase_phantom_polarization(
                        phantom,
                        field_strength_t=phantom.field_strength,
                        nucleus=nucleus,
                    )
                    phantom.nucleus = nucleus
                    design_metadata = phantom.metadata.get("phantom_design")
                    if isinstance(design_metadata, dict):
                        design_metadata["nucleus"] = nucleus
                    creator.current_phantom = phantom
                elif phantom is not None:
                    phantom.metadata["nucleus"] = nucleus
            if sequence_widget is not None:
                sequence_widget.refresh_object_summary()
        finally:
            self._synchronizing_workspace_nucleus = False

    def _on_shared_phantom_changed(self, phantom):
        if isinstance(phantom, (SpectralPhantom, DynamicSpectralPhantom)):
            self._synchronize_workspace_field_strength(phantom.field_strength)
            self._synchronize_workspace_nucleus(phantom.nucleus)
        elif phantom is not None:
            field_strength = phantom.metadata.get(
                "field_strength_t", phantom.metadata.get("field_strength")
            )
            if field_strength is not None:
                self._synchronize_workspace_field_strength(field_strength)
            self._synchronize_workspace_nucleus(
                phantom.metadata.get("nucleus", self._workspace_nucleus)
            )
        sequence_widget = getattr(self, "sequence_simulation_widget", None)
        if sequence_widget is not None:
            sequence_widget.refresh_object_summary()
        b1_widget = getattr(self, "b1_widget", None)
        if b1_widget is not None:
            b1_widget.set_phantom(phantom)
        b0_widget = getattr(self, "b0_widget", None)
        if b0_widget is not None:
            b0_widget.set_phantom(phantom)
        combo_widget = getattr(self, "b1_combo_widget", None)
        if combo_widget is not None:
            combo_widget.set_phantom(phantom)

    def _b1_workspace_fields(self):
        """Transmit and receive fields of the B1 workspace, None where unset."""
        b1_widget = getattr(self, "b1_widget", None)
        if b1_widget is None:
            return None, None
        return b1_widget.tx_field, b1_widget.rx_field

    def _on_b1_fields_changed(self, tx_field, rx_field):
        combo_widget = getattr(self, "b1_combo_widget", None)
        if combo_widget is not None:
            combo_widget.set_fields(tx_field, rx_field)
        sequence_widget = getattr(self, "sequence_simulation_widget", None)
        if sequence_widget is not None:
            sequence_widget.receiver_noise.coil_fields_changed()

    def _on_b1_phantom_updated(self, phantom):
        sequence_widget = getattr(self, "sequence_simulation_widget", None)
        if sequence_widget is not None:
            sequence_widget.refresh_object_summary()
        combo_widget = getattr(self, "b1_combo_widget", None)
        if combo_widget is not None:
            combo_widget.set_phantom(phantom)

    def _on_b0_phantom_updated(self, phantom):
        sequence_widget = getattr(self, "sequence_simulation_widget", None)
        if sequence_widget is not None:
            sequence_widget.refresh_object_summary()
        phantom_widget = getattr(self, "phantom_widget", None)
        if phantom_widget is not None:
            # The phantom viewer shows frequency maps that include B0.
            phantom_widget.refresh_current_phantom_view()

    def _connect_sequence_b1_display(self):
        sequence_widget = getattr(self, "sequence_simulation_widget", None)
        if sequence_widget is None:
            return
        try:
            sequence_widget.physical_b1_changed.connect(
                self._on_sequence_physical_b1_changed,
                type=Qt.UniqueConnection,
            )
        except TypeError:
            pass
        self._on_sequence_physical_b1_changed(
            sequence_widget.physical_b1_display_context()
        )

    def _on_sequence_physical_b1_changed(self, context):
        b1_widget = getattr(self, "b1_widget", None)
        if b1_widget is not None:
            b1_widget.set_sequence_context(context)
        combo_widget = getattr(self, "b1_combo_widget", None)
        if combo_widget is not None:
            combo_widget.set_sequence_context(context)

    def _configure_main_tab_tooltips(self):
        """Describe every main workspace tab, including focused-mode tabs."""
        descriptions = {
            "Magnetization": (
                "View transverse and longitudinal magnetization over time as "
                "curves or heatmaps."
            ),
            "3D Vector": (
                "Inspect magnetization vectors, their mean, and tip trajectories "
                "in three dimensions."
            ),
            "Signal": (
                "View the simulated complex MR signal over time for the selected "
                "spins."
            ),
            "Spectrum": (
                "Inspect the frequency-domain spectrum and spectral evolution of "
                "the simulated signal."
            ),
            "Spatial": (
                "Inspect spatial magnetization profiles and position-dependent "
                "heatmaps."
            ),
            "Sequence Simulation": (
                "Build and run event-based MRI sequence simulations in the "
                "focused Sequence Mode workspace."
            ),
            "Phantom": (
                "Create, load, edit, and inspect spatial or spectroscopic phantoms."
            ),
            "B1 Fields": (
                "Define, load, stretch, rotate, preview, and apply transmit B1+ "
                "and receive B1− fields."
            ),
            "B0 Field": (
                "Add a spatial B0 inhomogeneity and per-region B0 offsets to the "
                "current phantom (designer or mouse)."
            ),
            "Simulations": (
                "Switch between completed sequence simulations retained for this "
                "application session, inspect their metadata, or delete runs."
            ),
            "Parameter Loop": (
                "Configure and run a generic parameter loop for the active sequence."
            ),
            "Imaging Simulation": (
                "Sample k-space of the phantom along Cartesian, EPI, or CSI "
                "trajectories, with eddy currents and B0 effects, and "
                "reconstruct the image."
            ),
            "k-Space Trajectory": (
                "Inspect the k-space trajectory of the current sequence with "
                "gradient timing, imperfections, animation, and sampling PSF."
            ),
            "Parameter Sweep": (
                "Run the simulator across a parameter range and compare the results."
            ),
            "RF Design": "Design and inspect custom RF pulse waveforms.",
            "Slice Explorer": (
                "Explore RF slice profiles and slice-selection gradient settings."
            ),
            "Log": "Review simulator status messages, warnings, and export activity.",
        }
        self._tab_tooltip_registry = []
        for index in range(self.tab_widget.count()):
            text = self.tab_widget.tabText(index)
            tooltip = descriptions.get(text, f"Open the {text} workspace.")
            self.tab_widget.setTabToolTip(index, tooltip)
            self._tab_tooltip_registry.append((index, tooltip))

    def _configure_control_tooltips(self):
        """Add domain-specific tooltips to controls that do not define their own."""
        self._configure_main_tab_tooltips()
        entries = [
            (
                self.slice_explorer.pulse_source,
                "Use the current RF Design waveform or generate a selected pulse "
                "shape from the Slice Explorer controls.",
            ),
            (
                self.mag_3d.vector_palette_combo,
                "Color palette used for the magnetization vectors and matching spatial markers.",
            ),
            (
                self.time_control.time_slider,
                "Select the time point shown across synchronized plots and the 3D magnetization view.",
            ),
            (
                self.time_control.speed_spin,
                "Playback speed multiplier for time-resolved animation.",
            ),
            (
                self.slice_explorer.flip_angle,
                "RF excitation flip angle used by the slice-profile explorer, in degrees.",
            ),
            (
                self.slice_explorer.duration,
                "RF pulse duration used for the slice-profile calculation, in milliseconds.",
            ),
            (
                self.slice_explorer.tbw,
                "Time-bandwidth product calculated automatically from the RF pulse shape.",
            ),
            (
                self.slice_explorer.apodization,
                "Window applied to the slice-explorer RF pulse to control sidelobes.",
            ),
            (
                self.slice_explorer.thickness,
                "Target slice thickness used to derive the slice-selection gradient.",
            ),
            (
                self.slice_explorer.use_rephase,
                "Select whether and how strongly the slice-selection gradient is rephased.",
            ),
            (
                self.slice_explorer.pos_range,
                "Spatial range over which the slice profile is evaluated.",
            ),
            (
                self.slice_explorer.num_points,
                "Number of spatial samples in the slice profile. More points improve sampling but take longer.",
            ),
            (
                self.param_sweep_widget.param_combo,
                "Parameter varied across all simulations in the sweep.",
            ),
            (
                self.param_sweep_widget.start_spin,
                "First parameter value in the sweep.",
            ),
            (
                self.param_sweep_widget.end_spin,
                "Last parameter value in the sweep.",
            ),
            (
                self.param_sweep_widget.steps_spin,
                "Number of evenly spaced simulations in the sweep. More steps increase total runtime and stored data.",
            ),
            (
                self.mean_only_checkbox,
                "Show only the mean signal across the selected positions and frequencies.",
            ),
            (
                self.spatial_plot_type,
                "Choose between spatial curves, a two-dimensional heatmap and, for a "
                "2D or 3D position grid, maps of |Mxy|, phase and Mz over the plane "
                "or the selected volume slice.",
            ),
            (
                self.spatial_slice_axis,
                "Volume axis the slice is taken across; the maps show the plane of "
                "the other two axes.",
            ),
            (
                self.spatial_slice_slider,
                "Position of the volume slice along the chosen axis.",
            ),
            (
                self.spatial_profile_axis,
                "Plane axis along which the line plots and heatmaps follow the "
                "position grid.",
            ),
            (
                self.spatial_profile_slider,
                "Row or column of the position grid shown as a profile; the maps "
                "mark it with a dashed line.",
            ),
            (
                self.spatial_heatmap_mode,
                "Select the two dimensions represented by the spatial heatmap axes.",
            ),
            (
                self.spatial_mode,
                "Choose whether spatial curves are grouped by frequency or position.",
            ),
            (
                self.spatial_freq_slider,
                "Select the frequency displayed in the spatial line plot.",
            ),
            (
                self.spatial_component_combo,
                "Select one or more signal components displayed in the spatial plot.",
            ),
            (
                self.spectrum_3d_toggle,
                "Enable a three-dimensional spectrum visualization when supported by the selected plot mode.",
            ),
            (
                self.spectrum_plot_type,
                "Choose between spectrum curves and a heatmap representation.",
            ),
            (
                self.spectrum_view_mode,
                "Choose how positions are selected or combined in the spectrum view.",
            ),
            (
                self.spectrum_pos_slider,
                "Select the spatial position displayed in the spectrum line plot.",
            ),
            (
                self.spectrum_component_combo,
                "Select one or more complex-signal components displayed in the spectrum.",
            ),
            (
                self.spectrum_heatmap_mode,
                "Select the quantities represented on the spectrum heatmap axes.",
            ),
            (
                self.signal_plot_type,
                "Choose between signal curves and a heatmap representation.",
            ),
            (
                self.signal_component,
                "Signal component displayed in the current plot.",
            ),
            (
                self.signal_view_mode,
                "Choose which positions and frequencies are combined in the signal view.",
            ),
            (
                self.signal_view_selector,
                "Select the position or frequency used by the current signal view mode.",
            ),
            (
                self.mag_plot_type,
                "Choose between magnetization curves and a heatmap representation.",
            ),
            (
                self.mag_component,
                "Magnetization component displayed in the current plot.",
            ),
            (
                self.mag_view_mode,
                "Choose which positions and frequencies are combined in the magnetization view.",
            ),
            (
                self.mag_view_selector,
                "Select the position or frequency used by the current magnetization view mode.",
            ),
            (
                self.mag_3d.time_slider,
                "Select the time point displayed by the 3D magnetization vectors.",
            ),
            (
                self.mag_3d.view_mode_combo,
                "Choose which position/frequency subset is displayed as 3D vectors.",
            ),
            (
                self.mag_3d.selector_slider,
                "Select the position or frequency used by the current 3D view mode.",
            ),
            (
                self.mag_3d.track_checkbox,
                "Keep previous vector positions visible to show the magnetization trajectory.",
            ),
            (
                self.mag_3d.spin_display_combo,
                "Choose whether the 3D view shows individual spins, their mean, or both.",
            ),
            (
                self.mag_3d.arrangement_combo,
                "Draw all vectors from one origin, or give each position its own "
                "origin along its axis or in its plane.",
            ),
            (
                self.mag_3d.max_positions_spin,
                "Largest number of positions drawn along the position axis, or "
                "per axis for a plane; more positions are evenly subsampled.",
            ),
            (
                self.mag_3d.vector_length_spin,
                "Length of a fully relaxed vector relative to the spacing between "
                "positions; below 1 neighboring vectors along z do not overlap.",
            ),
            (
                self.mag_3d.color_by_combo,
                "Color vectors by position (palette, along the first axis of a "
                "plane) or by transverse phase; with phase, longitudinal vectors "
                "fade to white.",
            ),
            (
                self.mag_3d.tip_markers_checkbox,
                "Mark the tip of each position vector.",
            ),
            (
                self.mag_3d.tip_curve_checkbox,
                "Connect the tips of neighboring positions (along both axes of a "
                "plane), e.g. to show the phase helix after a gradient.",
            ),
            (
                self.mag_3d.net_vector_checkbox,
                "Draw the mean over all positions and frequencies beside the "
                "positions.",
            ),
            (
                self.mag_3d.b1_field_checkbox,
                "Draw the RF field (rotating frame) once beside the positions, "
                "scaled to the largest B1 of the sequence (ring = maximum).",
            ),
            (
                self.mag_3d.gradient_field_checkbox,
                "Draw the gradient vector (Gx, Gy, Gz) once beside the positions, "
                "scaled to the largest gradient of the sequence.",
            ),
            (
                self.mag_3d.labels_checkbox,
                "Show the position, axis and net labels and the B1/gradient readout.",
            ),
            (
                self.tissue_widget.preset_combo,
                "Load predefined relaxation parameters for a tissue type.",
            ),
            (
                self.tissue_widget.field_combo,
                "Main magnetic-field strength used when selecting tissue relaxation presets.",
            ),
            (
                self.tissue_widget.t1_spin,
                "Longitudinal relaxation time T1 in milliseconds.",
            ),
            (
                self.tissue_widget.t1_slider,
                "Adjust the longitudinal relaxation time T1.",
            ),
            (
                self.tissue_widget.t2_spin,
                "Transverse relaxation time T2 in milliseconds.",
            ),
            (
                self.tissue_widget.t2_slider,
                "Adjust the transverse relaxation time T2.",
            ),
            (
                self.tissue_widget.m0_spin,
                "Initial longitudinal magnetization M0 relative to equilibrium.",
            ),
            (
                self.sequence_designer.sequence_type,
                "MRI pulse-sequence family used to build the simulation timeline.",
            ),
            (
                self.sequence_designer.spin_echo_echoes,
                "Number of echoes generated by the spin-echo train.",
            ),
            (
                self.sequence_designer.ssfp_repeats,
                "Number of SSFP repetitions. More repetitions lengthen the sequence and increase runtime.",
            ),
            (
                self.sequence_designer.ssfp_use_ratios,
                "Express the SSFP startup flip angle and startup spacing relative to the main flip angle and TR.",
            ),
            (
                self.sequence_designer.ssfp_start_tr,
                "Center-to-center spacing from the SSFP startup pulse to the first regular pulse, in milliseconds. TR/2 gives the alpha/2 - TR/2 preparation.",
            ),
            (
                self.sequence_designer.ssfp_start_flip,
                "Absolute flip angle of the SSFP startup pulse, in degrees.",
            ),
            (
                self.sequence_designer.ssfp_tr_ratio,
                "Startup-to-first-pulse center spacing as a multiple of TR. 0.5 gives the alpha/2 - TR/2 preparation.",
            ),
            (
                self.sequence_designer.ssfp_flip_ratio,
                "Startup flip angle as a fraction of the main flip angle.",
            ),
            (
                self.sequence_designer.ssfp_start_phase,
                "Phase of only the SSFP startup pulse, in degrees. Regular pulses run 180/0/180 degrees, so 0 degrees makes the startup pulse the preceding cycle member.",
            ),
            (
                self.sequence_designer.ssfp_alternate_phase,
                "Alternate RF phase by 180 degrees between SSFP repetitions.",
            ),
            (
                self.sequence_designer.te_spin,
                "Echo time TE in milliseconds, measured from excitation to the echo center.",
            ),
            (
                self.sequence_designer.slice_thickness_spin,
                "Target slice thickness used by slice-selective gradients.",
            ),
            (
                self.sequence_designer.slice_gradient_spin,
                "Manual slice-selection gradient amplitude. Use zero for automatic calculation.",
            ),
            (
                self.sequence_designer.tr_spin,
                "Repetition time TR in milliseconds. Longer TR values create more simulation time points.",
            ),
            (
                self.sequence_designer.repetitions_spin,
                "Number of times the sequence is played, one repetition every TR.",
            ),
            (
                self.sequence_designer.ti_spin,
                "Inversion time TI in milliseconds between inversion and excitation.",
            ),
            (
                self.status_preview_checkbox,
                "Run a reduced endpoint preview using fewer positions and frequencies for a fast estimate.",
            ),
        ]

        rf_tooltips = (
            ("pulse_type", "RF pulse envelope or adiabatic pulse family."),
            ("flip_angle", "Nominal RF flip angle in degrees."),
            ("duration", "RF pulse duration in milliseconds."),
            (
                "tbw",
                "Time-bandwidth product calculated automatically from the RF pulse shape.",
            ),
            (
                "sinc_lobes",
                "Number of sinc sidelobes included on each side of the central lobe.",
            ),
            (
                "apodization_combo",
                "Window applied to the RF envelope to reduce sidelobes.",
            ),
            ("phase", "Constant RF phase in degrees."),
            (
                "freq_offset",
                "RF carrier-frequency offset from the laboratory reference, in hertz.",
            ),
        )
        for designer in (self.rf_designer_panel, self.rf_designer_tab):
            entries.extend(
                (getattr(designer, attribute), tooltip)
                for attribute, tooltip in rf_tooltips
            )

        for control, tooltip in entries:
            if control is not None and not control.toolTip().strip():
                control.setToolTip(tooltip)

        self._tooltip_registry = [
            (widget, widget.toolTip())
            for widget in self.findChildren(QWidget)
            if widget.toolTip().strip()
        ]
        self._set_tooltips_enabled(self._load_tooltips_enabled())

    def _update_tab_highlights(self):
        """Update tab colors based on current sequence selection."""
        if not hasattr(self, "tab_widget"):
            return

        seq_type = self.sequence_designer.sequence_type.currentText()
        bar = self.tab_widget.tabBar()

        # Reset all tabs to default first
        for i in range(self.tab_widget.count()):
            bar.setTabTextColor(i, self.palette().color(QPalette.WindowText))

        # Highlight specific tabs based on sequence
        highlight_color = QColor("#0078D7")  # Professional blue

        for i in range(self.tab_widget.count()):
            text = self.tab_widget.tabText(i)
            if seq_type == "Slice Select + Rephase" and "Spatial" in text:
                bar.setTabTextColor(i, highlight_color)
            elif seq_type == "SSFP (Loop)" and "Signal" in text:
                bar.setTabTextColor(i, highlight_color)

    def _wrap_in_scroll_area(self, widget):
        """Wrap a widget in a QScrollArea with no frame."""
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.NoFrame)
        scroll.setWidget(widget)
        return scroll

    def _update_spatial_controls_visibility(self, plot_type: str):
        """Enable/disable spatial controls based on plot type."""
        is_heatmap = plot_type == "Heatmap"
        # Hide/Disable heatmap mode selector if not in heatmap mode
        if hasattr(self, "spatial_heatmap_mode"):
            self.spatial_heatmap_mode.setEnabled(is_heatmap)

        # Hide markers checkbox in heatmap mode (as it applies to line plots)
        if hasattr(self, "spatial_markers_checkbox"):
            self.spatial_markers_checkbox.setVisible(not is_heatmap)

        # Show/hide component selector (only for line plots)
        if hasattr(self, "spatial_component_combo"):
            self.spatial_component_combo.setVisible(not is_heatmap)
            if hasattr(self, "spatial_component_label"):
                self.spatial_component_label.setVisible(not is_heatmap)

    def _build_frequency_axis(self) -> np.ndarray:
        """Build the laboratory-frame spin-offset sampling axis."""
        count = int(self.freq_spin.value())
        center = float(self.freq_center.value())
        span = float(self.freq_range.value())
        if count <= 1:
            return np.array([center], dtype=float)
        if span <= 0.0:
            span = max(1.0, float(count - 1))
        return np.linspace(center - span / 2.0, center + span / 2.0, count)

    def _display_frequency_axis(self) -> Optional[np.ndarray]:
        """Return frequencies in the currently selected display frame."""
        if self.last_frequencies is None:
            return None
        if hasattr(
            self, "freq_axis_mode"
        ) and self.freq_axis_mode.currentText().startswith("Effective"):
            if self.last_effective_frequencies is not None:
                return np.asarray(self.last_effective_frequencies)
            rf_offset = float(self.rf_designer.freq_offset.value())
            return np.asarray(self.last_frequencies) - rf_offset
        return np.asarray(self.last_frequencies)

    def _frequency_axis_label(self) -> str:
        if hasattr(
            self, "freq_axis_mode"
        ) and self.freq_axis_mode.currentText().startswith("Effective"):
            return "Effective detuning Δfspin − fRF (Hz)"
        return "Spin offset Δfspin (Hz)"

    def _position_ndim(self) -> int:
        """Number of sampled axes: 1 (line), 2 (plane) or 3 (volume)."""
        if not hasattr(self, "pos_geometry_combo"):
            return 1
        return {
            self.POSITION_GEOMETRY_PLANE: 2,
            self.POSITION_GEOMETRY_VOLUME: 3,
        }.get(self.pos_geometry_combo.currentText(), 1)

    def _is_plane_geometry(self) -> bool:
        return self._position_ndim() == 2

    def _position_geometry_name(self) -> str:
        """Geometry name stored in metadata: "line", "plane" or "volume"."""
        return ("line", "plane", "volume")[self._position_ndim() - 1]

    def _position_axes(self) -> Tuple[int, ...]:
        """Physical axes sampled by the position controls, first axis first."""
        ndim = self._position_ndim()
        if ndim == 3:
            return VOLUME_AXES
        if ndim == 2:
            return plane_axes(self.pos_plane_combo.currentText())
        return (axis_index(self.pos_axis_combo.currentText()),)

    def _position_counts_and_spans_mm(self):
        rows = (
            (self.pos_spin, self.pos_range),
            (self.pos2_spin, self.pos2_range),
            (self.pos3_spin, self.pos3_range),
        )[: self._position_ndim()]
        counts = [count.value() for count, _ in rows]
        spans = [span.value() for _, span in rows]
        return counts, spans

    def _position_center_mm(self) -> np.ndarray:
        return np.array(
            [
                self.pos_center_x.value(),
                self.pos_center_y.value(),
                self.pos_center_z.value(),
            ]
        )

    def _build_position_grid(self) -> np.ndarray:
        """Positions (N, 3) in metres from the geometry controls."""
        counts, spans_mm = self._position_counts_and_spans_mm()
        return build_positions(
            self._position_axes(),
            counts,
            [span / 1000.0 for span in spans_mm],
            self._position_center_mm() / 1000.0,
        )

    def _preview_strides(self, counts):
        """Position stride per axis of the fast preview run."""
        limit = (
            self.PREVIEW_MAX_LINE_POSITIONS,
            self.PREVIEW_MAX_PLANE_POSITIONS,
            self.PREVIEW_MAX_VOLUME_POSITIONS,
        )[len(counts) - 1]
        return [max(1, int(np.ceil(n / limit))) for n in counts]

    def _preview_positions(self, positions: np.ndarray, counts) -> np.ndarray:
        """Stride a line, or each axis of a plane or volume, for the preview."""
        strides = self._preview_strides(counts)
        grid = positions.reshape(tuple(reversed(counts)) + (3,))
        picks = tuple(slice(None, None, stride) for stride in reversed(strides))
        return grid[picks].reshape(-1, 3)

    def _reset_position_geometry(self):
        """Return to a line along z through the origin."""
        self.pos_geometry_combo.setCurrentText(self.POSITION_GEOMETRY_LINE)
        self.pos_axis_combo.setCurrentText("z")
        for spin in (self.pos_center_x, self.pos_center_y, self.pos_center_z):
            spin.setValue(0.0)

    def _update_position_geometry_controls(self, *_):
        if not hasattr(self, "pos3_range"):
            return
        ndim = self._position_ndim()
        self.pos_axis_label.setText("Plane:" if ndim == 2 else "Axis:")
        # A volume samples all three axes, so it needs no axis choice.
        self.pos_axis_label.setVisible(ndim < 3)
        self.pos_axis_combo.setVisible(ndim == 1)
        self.pos_plane_combo.setVisible(ndim == 2)
        names = [AXIS_NAMES[axis] for axis in self._position_axes()]
        rows = (
            (self.pos_count_label, self.pos_spin, self.pos_range_label, self.pos_range),
            (
                self.pos2_count_label,
                self.pos2_spin,
                self.pos2_range_label,
                self.pos2_range,
            ),
            (
                self.pos3_count_label,
                self.pos3_spin,
                self.pos3_range_label,
                self.pos3_range,
            ),
        )
        for row, widgets in enumerate(rows):
            for widget in widgets:
                widget.setVisible(row < ndim)
            if row < ndim:
                widgets[0].setText(f"Positions along {names[row]}:")
                widgets[2].setText(f"Range along {names[row]}:")
        self._update_position_summary()

    def _on_position_geometry_activated(self, *_):
        """Start a plane from a 12 × 12 and a volume from an 8³ grid.

        A volume also starts at 10 mm per axis; both use one frequency.
        """
        ndim = self._position_ndim()
        if ndim == 1:
            return
        default = (
            self.PLANE_DEFAULT_POSITIONS if ndim == 2 else self.VOLUME_DEFAULT_POSITIONS
        )
        # Counts left at 1 or at the plane's starting grid take the default.
        starting = {1} if ndim == 2 else {1, self.PLANE_DEFAULT_POSITIONS}
        changes = []
        for spin in (self.pos_spin, self.pos2_spin, self.pos3_spin)[:ndim]:
            if spin.value() in starting:
                spin.setValue(default)
        if ndim == 3:
            # Ranges left at the line/plane default take the volume default.
            for box in (self.pos_range, self.pos2_range, self.pos3_range):
                if box.value() == self.POSITION_DEFAULT_RANGE_MM:
                    box.setValue(self.VOLUME_DEFAULT_RANGE_MM)
        counts, spans_mm = self._position_counts_and_spans_mm()
        changes.append(" × ".join(str(n) for n in counts) + " positions")
        if ndim == 3:
            changes.append(" × ".join(f"{s:g}" for s in spans_mm) + " mm")
        if self.freq_spin.value() > 1:
            self.freq_spin.setValue(1)
            changes.append("1 frequency")
        # Show the grid in the 3D view, without tip clutter.
        self.mag_3d.arrangement_combo.setCurrentText(
            self.mag_3d.ARRANGEMENT_ALONG_POSITION
        )
        self.mag_3d.tip_markers_checkbox.setChecked(False)
        self.mag_3d.track_checkbox.setChecked(False)
        if ndim == 3:
            self.mag_3d.color_by_combo.setCurrentText("Phase")
            # The cube of the per-axis limit is drawn, so keep it small.
            spin = self.mag_3d.max_positions_spin
            spin.setValue(min(spin.value(), self.VOLUME_DEFAULT_POSITIONS))
        name = "2D plane" if ndim == 2 else "3D volume"
        self.statusBar().showMessage(
            f"{name}: " + ", ".join(changes) + " (adjust freely).", 6000
        )

    def _update_position_summary(self, *_):
        if not hasattr(self, "position_summary_label"):
            return
        counts, spans_mm = self._position_counts_and_spans_mm()
        names = [AXIS_NAMES[axis] for axis in self._position_axes()]
        npos = int(np.prod(counts))
        nfreq = self.freq_spin.value()
        grid = " × ".join(str(n) for n in counts)
        if len(counts) > 1:
            grid += f" in {''.join(names)}"
        else:
            grid += f" along {names[0]}"
        spacings = [
            f"Δ{name} = {span / (n - 1):.3g} mm"
            for name, n, span in zip(names, counts, spans_mm)
            if n > 1
        ]
        text = (
            f"{npos} position{'s' if npos != 1 else ''} ({grid}) × {nfreq} "
            f"frequenc{'ies' if nfreq != 1 else 'y'} = {npos * nfreq} spins"
        )
        if spacings:
            text += "; " + ", ".join(spacings)
        self.position_summary_label.setText(text)

    def _position_layout(self):
        """Line or plane structure of the last simulated positions."""
        positions = getattr(self, "last_positions", None)
        if positions is None or len(positions) == 0:
            return None
        return infer_layout(positions)

    def _position_label(self, idx: int) -> str:
        """Coordinates of one simulated position, e.g. "x = 1.00 mm"."""
        layout = self._position_layout()
        if layout is None or idx >= len(self.last_positions):
            return f"idx {idx}"
        return layout.label(self.last_positions[idx])

    def _center_position_index(self) -> int:
        """Index of the simulated position closest to the origin."""
        positions = getattr(self, "last_positions", None)
        if positions is None or len(positions) == 0:
            return 0
        return int(np.argmin(np.linalg.norm(np.asarray(positions), axis=1)))

    def _position_plot_axis(self):
        """Axis label and mm coordinates of the positions for 1D plots.

        A plane or volume has no single coordinate axis; it returns an index
        label and ``None`` so callers plot against the row-major position
        index.
        """
        layout = self._position_layout()
        if layout is None:
            return "Position index", None
        if layout.ndim >= 2:
            return f"Position index ({layout.axis_names[0]} fastest)", None
        axis = layout.primary_axis
        return (
            f"Position {AXIS_NAMES[axis]} (mm)",
            np.asarray(self.last_positions)[:, axis] * 1000.0,
        )

    def _update_frequency_summary(self, *_):
        if not hasattr(self, "freq_label"):
            return
        axis = self._build_frequency_axis()
        if axis.size == 1:
            text = f"Spin offsets: [{axis[0]:.2f}] Hz"
        else:
            text = (
                f"Spin offsets: {axis[0]:.2f} … {axis[-1]:.2f} Hz "
                f"({axis.size} samples)"
            )
        self.freq_label.setText(text)

    def _on_frequency_axis_mode_changed(self, *_):
        if self.last_result is None:
            return
        display_axis = self._display_frequency_axis()
        self.mag_3d.last_frequencies = display_axis
        self._invalidate_plot_caches()
        self._refresh_mag_plots()
        self._refresh_signal_plots()
        self.update_spatial_plot_from_last_result()
        self._refresh_spectrum()

    def _color_for_index(self, idx: int, total: int):
        """Consistent color cycling for multiple frequencies."""
        return pg.intColor(idx, hues=max(total, 1), values=1.0, maxValue=255)

    def _vector_color_for_index(self, idx: int, total: int):
        """Use the palette selected on the 3D Vector page."""
        if hasattr(self, "mag_3d") and hasattr(self.mag_3d, "color_for_index"):
            return self.mag_3d.color_for_index(idx, total)
        return self._color_for_index(idx, total)

    def _get_trace_indices_to_plot(self, total_traces: int) -> list:
        """
        Get indices of traces to plot, respecting max_traces limit.

        Returns evenly-spaced subset if total exceeds limit, otherwise all indices.
        Always includes first and last trace for boundary visualization.

        Parameters
        ----------
        total_traces : int
            Total number of available traces

        Returns
        -------
        list of int
            Indices to plot
        """
        max_traces = self.max_traces_spin.value()

        if total_traces <= max_traces:
            return list(range(total_traces))

        # Evenly space the indices
        indices = np.linspace(0, total_traces - 1, max_traces, dtype=int)
        return sorted(list(set(indices)))  # Remove duplicates and sort

    def _sync_view_modes(self, text: str):
        """Synchronize the view mode across all relevant tabs."""
        # Prevent recursive signals
        if getattr(self, "_syncing_views", False):
            return
        self._syncing_views = True

        try:
            # Update 3D Viewer
            if self.mag_3d.view_mode_combo.currentText() != text:
                self.mag_3d.view_mode_combo.setCurrentText(text)

            # Update Magnetization Plot
            if self.mag_view_mode.currentText() != text:
                self.mag_view_mode.setCurrentText(text)

            # Update Signal Plot
            if self.signal_view_mode.currentText() != text:
                self.signal_view_mode.setCurrentText(text)

            # Trigger a refresh of the plots with the new mode
            if self.last_result:
                self.update_plots(self.last_result)
                self._refresh_vector_view()

        finally:
            self._syncing_views = False

    def _sync_selectors(self, value: int):
        """Synchronize the view selector sliders across all relevant tabs."""
        if getattr(self, "_syncing_views", False):
            return
        self._syncing_views = True

        try:
            # Update 3D Viewer
            if self.mag_3d.selector_slider.value() != value:
                self.mag_3d.selector_slider.setValue(value)

            # Update Magnetization Plot
            if self.mag_view_selector.value() != value:
                self.mag_view_selector.setValue(value)

            # Update Signal Plot
            if self.signal_view_selector.value() != value:
                self.signal_view_selector.setValue(value)

        finally:
            self._syncing_views = False

    def _safe_clear_plot(self, plot_widget, persistent_items=None):
        """
        Safely clear a plot widget and re-add persistent items.

        This prevents Qt warnings about items being removed from the wrong scene.

        Parameters
        ----------
        plot_widget : pg.PlotWidget
            The plot widget to clear
        persistent_items : list, optional
            List of items to re-add after clearing (e.g., cursor lines, guide lines)
        """
        plot_widget.clear()
        if persistent_items:
            for item in persistent_items:
                if item is not None:
                    # Check if item is actually in the scene before adding
                    # After clear(), items should not be in the plot
                    try:
                        if item.scene() is None:
                            plot_widget.addItem(item)
                    except (AttributeError, RuntimeError):
                        # Item doesn't have scene() method or was deleted, skip it
                        pass

    def _update_or_create_plot_item(
        self, plot_widget, cache_dict, key, x_data, y_data, pen, name=None
    ):
        """Update existing plot item or create new one if needed."""
        if key in cache_dict and cache_dict[key] is not None:
            # Update existing item
            try:
                cache_dict[key].setData(x_data, y_data)
                cache_dict[key].setPen(pen)
                return cache_dict[key]
            except (AttributeError, RuntimeError):
                # Item was deleted or invalid, recreate
                pass

        # Create new item
        item = plot_widget.plot(x_data, y_data, pen=pen, name=name)
        cache_dict[key] = item
        return item

    def _invalidate_plot_caches(self):
        """Clear all cached plot items (e.g., when loading new simulation)."""
        # Remove items from plots
        for cache, plot in [
            (self._mxy_plot_items, self.mxy_plot),
            (self._mz_plot_items, self.mz_plot),
            (self._signal_plot_items, self.signal_plot),
        ]:
            for item in cache.values():
                if item is not None:
                    try:
                        plot.removeItem(item)
                    except (AttributeError, RuntimeError):
                        pass
            cache.clear()
        self._plot_items_initialized = False
        self._spatial_map_level_cache = None

    def _reshape_to_tpf(self, arr: np.ndarray, pos_len: int, freq_len: int):
        """
        Ensure array shape is (ntime, npos, nfreq).
        Tries to infer axis order using known pos/freq lengths.
        """
        if arr is None:
            return arr
        if arr.ndim == 2:
            # Heuristics for 2D: assume either (time, freq) or (time, pos)
            if arr.shape[1] == freq_len and pos_len == 1:
                return arr[:, None, :]
            if arr.shape[1] == pos_len and freq_len == 1:
                return arr[:, :, None]
            if arr.shape[0] == freq_len and pos_len == 1:
                return arr.T[:, None, :]
            if arr.shape[0] == pos_len and freq_len == 1:
                return arr[:, :, None]
            return arr
        if arr.ndim != 3:
            return arr
        shape = arr.shape
        # Already correct
        if shape[1] == pos_len and shape[2] == freq_len:
            return arr
        # Try permutations
        for perm in ((0, 2, 1), (1, 0, 2), (1, 2, 0), (2, 0, 1), (2, 1, 0)):
            if shape[perm[1]] == pos_len and shape[perm[2]] == freq_len:
                return np.transpose(arr, perm)
        # Heuristic: if first axis equals freq_len, assume (freq, time, pos) or (freq, pos, time)
        if shape[0] == freq_len:
            if shape[1] == pos_len:
                return np.transpose(arr, (2, 1, 0))  # (time, pos, freq)
            elif shape[2] == pos_len:
                return np.transpose(arr, (1, 2, 0))  # (time, pos, freq)
        # Heuristic: if first axis equals pos_len, assume (pos, time, freq) or (pos, freq, time)
        if shape[0] == pos_len:
            if shape[1] == freq_len:
                return np.transpose(arr, (2, 0, 1))
            elif shape[2] == freq_len:
                return np.transpose(arr, (1, 0, 2))
        return arr  # fallback

    def _normalize_time_length(self, time: np.ndarray, ntime: int):
        """Match time array length to ntime if simulator returns a different length."""
        if time is None:
            return np.arange(ntime)
        if len(time) == ntime:
            return time
        if len(time) > 1:
            dt = (time[-1] - time[0]) / (len(time) - 1)
        else:
            dt = 1.0
        return np.arange(ntime) * dt

    def _spectrum_fft_len(self, n: int) -> int:
        """Choose an FFT length for smoother spectra."""
        # Next power of two with a minimum to avoid too few bins
        n = max(n, 8)
        n_fft = 1 << (n - 1).bit_length()
        # Apply a mild zero-padding to improve resolution without overkill
        n_fft = min(max(n_fft * 2, 512), 262144)
        return int(n_fft)

    def _playback_to_full_index(self, playback_idx: int) -> int:
        """Map a playback index to the corresponding full-resolution time index."""
        if self.playback_indices is None or len(self.playback_indices) == 0:
            return int(playback_idx)
        playback_idx = int(max(0, min(playback_idx, len(self.playback_indices) - 1)))
        return int(self.playback_indices[playback_idx])

    def _color_tuple(self, pg_color):
        """Convert a pyqtgraph color to an RGBA tuple for OpenGL items."""
        try:
            return pg_color.getRgbF()
        except Exception:
            try:
                return pg.mkColor(pg_color).getRgbF()
            except Exception:
                return (1, 0, 0, 1)

    def _build_playback_indices(self, total_frames: int) -> np.ndarray:
        """Construct (optionally downsampled) playback indices for animation."""
        # Display data must stay bounded even when opening an older project
        # containing millions of integration points. Raw results remain intact.
        spin_count = max(
            1, self.last_result["mx"].shape[1] * self.last_result["mx"].shape[2]
        )
        limit = max(2, min(20000, (64 * 1024**2) // (spin_count * 3 * 4)))
        return np.unique(
            np.linspace(0, total_frames - 1, min(total_frames, limit)).astype(int)
        )

    def _reset_playback_anchor(self, idx: Optional[int] = None):
        """Record the wall-clock anchor for the current playback position."""
        if self.playback_time_ms is None or len(self.playback_time_ms) == 0:
            self._playback_anchor_wall = None
            self._playback_anchor_time_ms = None
            return
        if idx is None:
            idx = getattr(self, "anim_index", 0)
        idx = int(max(0, min(idx, len(self.playback_time_ms) - 1)))
        self._playback_anchor_wall = time.monotonic()
        self._playback_anchor_time_ms = float(self.playback_time_ms[idx])
        self.anim_index = idx
        self._last_render_wall = None
        self._playback_frame_counter = 0

    def _select_vector_display(self, base_vectors, positions_m, mean_only: bool):
        """Pick the vectors the 3D view draws and arrange the view for them.

        ``base_vectors`` is (frames, positions, freqs, 3). Returns ``(anim,
        colors, position_means, net, shown_positions_m)``; the last three are
        None unless the vectors stand at their positions.
        """
        nframes, npos, nfreq, _ = base_vectors.shape
        mode = self.mag_3d.get_view_mode()
        selector = self.mag_3d.get_selector_index()
        spatial = (
            self.mag_3d.get_vector_arrangement()
            == self.mag_3d.ARRANGEMENT_ALONG_POSITION
            and npos > 1
            and mode != "Freqs @ position"
            and positions_m is not None
            and len(positions_m) == npos
        )
        if spatial:
            # Lines are subsampled along their axis, planes per axis.
            positions_m = np.asarray(positions_m)
            layout = infer_layout(positions_m)
            limit = self.mag_3d.get_max_display_positions()
            if layout.ndim >= 1:
                pos_idx = layout.grid_indices(limit)
                axis_counts = (
                    layout.counts
                    if layout.ndim > 1 and layout.is_grid
                    else layout.counts[:1]
                )
            else:
                pos_idx = self._display_subsample_indices(npos, limit)
                axis_counts = (npos,)
            self.mag_3d.set_position_grid_counts(axis_counts)
            selected = base_vectors[:, pos_idx]
            if mean_only:
                position_means = selected.mean(axis=2)
                anim = position_means[:, :, None, :]
                net = base_vectors.mean(axis=(1, 2))
            elif mode == "Positions @ freq":
                fi = min(max(selector, 0), nfreq - 1)
                anim = selected[:, :, fi : fi + 1, :]
                position_means = anim[:, :, 0, :]
                net = base_vectors[:, :, fi, :].mean(axis=1)
            else:
                position_means = selected.mean(axis=2)
                freq_idx = self._display_subsample_indices(
                    nfreq, self.SPATIAL_VECTOR_MAX_FREQUENCIES
                )
                anim = selected[:, :, freq_idx, :]
                net = base_vectors.mean(axis=(1, 2))
            spins_per_position = anim.shape[2]
            self.mag_3d.set_spatial_groups(
                positions_m[pos_idx] * 1000.0, spins_per_position
            )
            anim = anim.reshape(nframes, len(pos_idx) * spins_per_position, 3)
            return anim, None, position_means, net, positions_m[pos_idx]

        self.mag_3d.set_spatial_groups(None)
        self.mag_3d.set_position_grid_counts(())
        if mean_only or (npos == 1 and nfreq == 1):
            anim = np.mean(base_vectors, axis=(1, 2))[:, None, :]
            colors = [self._color_tuple(pg.mkColor("c"))]
        elif mode == "Positions @ freq":
            fi = min(max(selector, 0), nfreq - 1)
            anim = base_vectors[:, :, fi, :]
            colors = [
                self._color_tuple(self._vector_color_for_index(i, npos))
                for i in range(npos)
            ]
        elif mode == "Freqs @ position":
            pi = min(max(selector, 0), npos - 1)
            anim = base_vectors[:, pi, :, :]
            colors = [
                self._color_tuple(self._vector_color_for_index(i, nfreq))
                for i in range(nfreq)
            ]
        else:
            anim = base_vectors.reshape(nframes, npos * nfreq, 3)
            total = npos * nfreq
            colors = [
                self._color_tuple(self._vector_color_for_index(i, total))
                for i in range(total)
            ]

        return anim, colors, None, None, None

    def _refresh_vector_view(self, mean_only: bool = None, restart: bool = True):
        """Apply the current vector filter (all/pos/freq) to the 3D view."""
        if self.live_mode.is_active():
            self._render_live_frame(self.live_mode)
            return
        if (
            self.anim_vectors_full is None
            or self.playback_indices is None
            or self.playback_time is None
        ):
            return
        if mean_only is None:
            mean_only = self.mean_only_checkbox.isChecked()

        base_vectors = self.anim_vectors_full
        # Downsample to playback timeline if needed
        if base_vectors.shape[0] != len(self.playback_indices):
            base_vectors = base_vectors[self.playback_indices]

        anim, colors, position_means, net, shown_positions = (
            self._select_vector_display(base_vectors, self.last_positions, mean_only)
        )
        spatial = shown_positions is not None
        if spatial:
            self.mag_3d.set_spatial_fields(
                self.anim_b1, self.anim_gradients, shown_positions
            )
        self.anim_position_means = position_means
        self.anim_net = net

        self.anim_data = anim
        self.anim_colors = colors
        self.anim_time = self.playback_time

        # Update preview plot with mean vectors
        mean_vectors = self.anim_net if spatial else np.mean(anim, axis=1)
        self.mag_3d.set_preview_data(
            (
                self.playback_time_ms
                if self.playback_time_ms is not None
                else self.playback_time
            ),
            mean_vectors[:, 0],
            mean_vectors[:, 1],
            mean_vectors[:, 2],
        )
        # Ensure vector count matches filter
        self.mag_3d._ensure_vectors(anim.shape[1], colors=colors)
        if restart:
            self._start_vector_animation()
        else:
            if self.anim_index >= len(anim):
                self.anim_index = 0
            self._set_animation_index_from_slider(self.anim_index)

    def log_message(self, message: str):
        """Append a message to the log console."""
        timestamp = time.strftime("%Y-%m-%d %H:%M:%S")
        self.log_widget.append(f"[{timestamp}] {message}")
        self.log_widget.moveCursor(self.log_widget.textCursor().End)

    def _update_time_step(self, us_value: float):
        """Propagate desired time resolution (microseconds) to designers."""
        dt_s = max(us_value, 0.01) * 1e-6
        self.rf_designer.set_time_step(dt_s)
        self.sequence_designer.set_time_step(dt_s)
        self.sequence_designer.update_diagram(self.rf_designer.get_pulse())

    def _auto_update_ssfp_amplitude(self):
        """Refresh the SSFP preview after RF-designer changes."""
        try:
            if self.sequence_designer.sequence_type.currentText() != "SSFP (Loop)":
                return
            self.sequence_designer.update_diagram(self.rf_designer.get_pulse())
        except Exception:
            # Fail silently to avoid interrupting UI flow
            return

    def set_sweep_mode(self, enabled: bool):
        """Enable/disable sweep mode (skip heavy plotting during sweeps)."""
        self._sweep_mode = bool(enabled)
        if enabled:
            # Stop any running animation to save resources
            if hasattr(self, "anim_timer") and self.anim_timer.isActive():
                self.anim_timer.stop()
                self._sync_play_toggle(False)

    def _setup_time_synchronization(self):
        """Setup connections for universal time control synchronization."""
        # Connect universal time control to update all views
        self.time_control.time_changed.connect(self._on_universal_time_changed)

        # Connect play/pause/reset buttons
        self.time_control.play_pause_button.toggled.connect(
            self._handle_play_pause_toggle
        )
        self.time_control.reset_button.clicked.connect(self._handle_reset_clicked)
        self.time_control.speed_spin.valueChanged.connect(self._update_playback_speed)

        # Connect 3D vector position changes to universal control
        self.mag_3d.position_changed.connect(self._on_3d_vector_position_changed)
        # Clicking into the sequence diagram seeks playback to that time
        self.sequence_designer.time_clicked.connect(
            self._on_sequence_diagram_time_clicked
        )

    def _on_universal_time_changed(
        self, time_idx: int, skip_expensive_updates=False, reset_anchor=True
    ):
        """Central handler for universal time control changes - updates all views.

        Parameters
        ----------
        time_idx : int
            The time index to display
        skip_expensive_updates : bool
            If True, only update time cursors and skip expensive plot redraws.
            Use this during animation playback for better performance.
        reset_anchor : bool
            If True, reset the playback timing anchor (for manual scrubbing).
        """
        if not hasattr(self, "last_time") or self.last_time is None:
            return
        actual_idx = self._playback_to_full_index(time_idx)
        # Convert to ms for sequence diagram alignment
        if hasattr(self.sequence_designer, "set_cursor_time"):
            self.sequence_designer.set_cursor_time(float(self.last_time[actual_idx]))

        # Update sequence diagram cursor
        # Update 3D vector view
        self.mag_3d.set_cursor_index(time_idx)
        self._set_animation_index_from_slider(time_idx, reset_anchor=reset_anchor)
        self._update_b1_arrow(time_idx)

        # Get current visible tab to optimize updates (define early for all code paths)
        current_tab_index = self.tab_widget.currentIndex()

        # Pyqtgraph still processes updates for hidden tabs. Resolve visibility
        # through the stored indices so focused workspaces never trigger a plot
        # refresh merely because their index happens to match an old constant.
        free_mode = getattr(self, "workspace_mode", "free") == "free"
        spectrum_tab_visible = (
            free_mode and current_tab_index == self.spectrum_tab_index
        )
        spatial_tab_visible = free_mode and current_tab_index == self.spatial_tab_index

        # Always update visible spectrum/spatial views, even during playback
        if spatial_tab_visible:
            self.update_spatial_plot_from_last_result(time_idx=actual_idx)
            self._spatial_needs_update = False
        else:
            self._spatial_needs_update = True

        if spectrum_tab_visible:
            self._refresh_spectrum(time_idx=actual_idx, skip_fft=skip_expensive_updates)
            self._spectrum_needs_update = False
        else:
            self._spectrum_needs_update = True

    def _on_tab_changed(self, index: int):
        """Handle tab changes to optimize rendering.

        Disable updates on plots that aren't visible to speed up tab switching.
        """
        previous_index = self._last_main_tab_index
        self._last_main_tab_index = index
        if (
            previous_index == self.b1_tab_index
            and index != previous_index
            and self.b1_widget is not None
            and not self.b1_widget.confirm_pending_changes()
        ):
            self.tab_widget.setCurrentIndex(previous_index)
            return
        if (
            previous_index == self.b0_tab_index
            and index != previous_index
            and self.b0_widget is not None
        ):
            self.b0_widget.confirm_pending_changes()
        free_mode = getattr(self, "workspace_mode", "free") == "free"
        magnetization_active = free_mode and index == self.magnetization_tab_index
        signal_active = free_mode and index == self.signal_tab_index
        spectrum_active = free_mode and index == self.spectrum_tab_index
        spatial_active = free_mode and index == self.spatial_tab_index

        # Apply the final state directly. Briefly enabling every hidden plot on
        # each tab change schedules costly pyqtgraph repaints and made the
        # two-stage macOS OpenGL restore noticeably stall.
        for widget in (
            self.mxy_plot,
            self.mz_plot,
            self.mxy_heatmap_layout,
            self.mz_heatmap_layout,
        ):
            widget.setUpdatesEnabled(magnetization_active)
        for widget in (
            self.signal_plot,
            self.signal_heatmap_layout,
        ):
            widget.setUpdatesEnabled(signal_active)
        for widget in (
            self.spectrum_plot,
            self.spectrum_heatmap_layout,
        ):
            if widget is not None:
                widget.setUpdatesEnabled(spectrum_active)
        for widget in (
            self.spatial_mxy_plot,
            self.spatial_mz_plot,
            self.spatial_heatmap_container,
        ):
            widget.setUpdatesEnabled(spatial_active)

        if index == self.mag_3d_tab_index and free_mode:
            QTimer.singleShot(0, self._refresh_3d_viewport_after_layout)

        if spectrum_active:
            # Update spectrum if it's dirty
            if (
                self._spectrum_needs_update
                and hasattr(self, "last_result")
                and self.last_result is not None
            ):
                current_idx = (
                    self.time_control.time_slider.value()
                    if hasattr(self, "time_control")
                    else 0
                )
                actual_idx = self._playback_to_full_index(current_idx)
                self._refresh_spectrum(time_idx=actual_idx, skip_fft=False)
                self._spectrum_needs_update = False
        if spatial_active:
            # Update spatial if it's dirty
            if (
                self._spatial_needs_update
                and hasattr(self, "last_result")
                and self.last_result is not None
            ):
                current_idx = (
                    self.time_control.time_slider.value()
                    if hasattr(self, "time_control")
                    else 0
                )
                actual_idx = self._playback_to_full_index(current_idx)
                self.update_spatial_plot_from_last_result(time_idx=actual_idx)
                self._spatial_needs_update = False

    def _refresh_3d_viewport_after_layout(self):
        """Refresh the Free Mode OpenGL surface after its tab has settled."""
        if (
            getattr(self, "workspace_mode", None) == "free"
            and self.tab_widget.currentIndex() == self.mag_3d_tab_index
        ):
            self.mag_3d.refresh_viewport()

    def _start_vector_animation(self):
        """Start or restart the 3D vector animation if data exists."""
        # Playback takes the view back from the live mode.
        self.live_mode.set_active(False)
        # Prevent animation during parameter sweeps
        if getattr(self, "_sweep_mode", False):
            self._sync_play_toggle(False)
            return

        if self.anim_data is None or len(self.anim_data) == 0:
            self.anim_timer.stop()
            self._sync_play_toggle(False)
            return
        if self.mag_3d.track_path:
            self.mag_3d._clear_path()
        if self.anim_index >= len(self.anim_data):
            self.anim_index = 0
        self._reset_playback_anchor(self.anim_index)

        # Always recompute interval using current speed control
        self._recompute_anim_interval(
            self.time_control.speed_spin.value()
            if hasattr(self, "time_control")
            else None
        )
        self.anim_timer.start(self.anim_interval_ms)
        self._sync_play_toggle(True)

    def _resume_vector_animation(self):
        """Resume playback of the 3D vector."""
        self._start_vector_animation()

    def _pause_vector_animation(self):
        """Pause the 3D vector animation."""
        self.anim_timer.stop()
        self._sync_play_toggle(False)

        # When paused, refresh plots with current frame (full update)
        if hasattr(self, "anim_index"):
            self._on_universal_time_changed(
                self.anim_index, skip_expensive_updates=False
            )

    def _reset_vector_animation(self):
        """Reset the 3D vector to the first available frame."""
        self.anim_timer.stop()
        self._sync_play_toggle(False)

        self.anim_index = 0
        self.mag_3d._clear_path()
        self._reset_playback_anchor(0)
        if self.anim_data is not None and len(self.anim_data) > 0:
            self._show_vector_frame(0)
            self.mag_3d.set_cursor_index(0)
        if self.playback_time is not None:
            self.time_control.set_time_index(0)
            self._on_universal_time_changed(0)
        if self.mag_3d.b1_arrow is not None:
            self.mag_3d.b1_arrow.setVisible(False)

    def _recompute_anim_interval(self, sim_ms_per_s: float = None):
        """Compute animation interval so that wall time matches simulation time scaling."""
        if sim_ms_per_s is None:
            sim_ms_per_s = self.time_control.speed_spin.value()
        if sim_ms_per_s <= 0:
            sim_ms_per_s = 50.0  # fallback to reasonable speed
        total_frames = len(self.playback_time) if self.playback_time is not None else 0
        if total_frames < 2:
            self.anim_interval_ms = 30
            self._frame_step = 1
            return

        # Calculate time per frame in the simulation data
        duration_ms = max(
            float(self.playback_time[-1] - self.playback_time[0]) * 1000.0, 1e-6
        )
        time_per_frame_ms = duration_ms / (total_frames - 1)

        desired_interval_ms = time_per_frame_ms / sim_ms_per_s * 1000.0

        min_interval = getattr(self, "_min_anim_interval_ms", 2.0)
        interval_ms = max(min_interval, desired_interval_ms)
        self.anim_interval_ms = max(1, int(round(interval_ms)))
        self._frame_step = 1

    def _update_playback_speed(self, sim_ms_per_s: float):
        """Adjust playback speed (simulation ms per real second)."""
        self._recompute_anim_interval(sim_ms_per_s)
        self._reset_playback_anchor(self.anim_index)
        if self.anim_timer.isActive():
            self.anim_timer.start(self.anim_interval_ms)

    def _show_vector_frame(self, idx: int):
        """Draw one playback frame of the current vector selection in 3D."""
        if self.live_mode.is_active():
            return
        means = (
            self.anim_position_means[idx]
            if self.anim_position_means is not None
            else None
        )
        net = self.anim_net[idx] if self.anim_net is not None else None
        self.mag_3d.update_magnetization(
            self.anim_data[idx],
            colors=self.anim_colors,
            position_means=means,
            net=net,
        )

    def _live_context(self) -> LiveContext:
        """Spins of the Free Mode geometry and offsets for the live mode."""
        positions = self._build_position_grid()
        offsets = self._build_frequency_axis()
        limit = max(1, self.LIVE_MAX_ISOCHROMATS // max(len(positions), 1))
        if len(offsets) > limit:
            offsets = offsets[self._display_subsample_indices(len(offsets), limit)]
        tissue = self.tissue_widget.get_parameters()
        return LiveContext(
            positions_m=positions,
            offsets_hz=offsets,
            gamma_hz_per_t=NUCLEUS_GAMMA_HZ_PER_T[self.tissue_widget.get_nucleus()],
            t1_s=tissue.t1,
            t2_s=tissue.t2,
        )

    def _on_live_mode_changed(self, active: bool):
        """Hand the 3D view between the live mode and playback."""
        if active:
            self.anim_timer.stop()
            self._sync_play_toggle(False)
            self.mag_3d._clear_path()
            self._live_field_key = None
            self.mag_3d.begin_live_trace()
            return
        self.mag_3d._clear_path()
        self.mag_3d.b1_arrow.setVisible(False)
        self.mag_3d.end_live_trace()
        if self.anim_data is not None and len(self.anim_data) > 0:
            self._refresh_vector_view(restart=False)
        else:
            self.mag_3d.set_preview_data(None, None, None, None)
            self.mag_3d.set_spatial_groups(None)
            self.mag_3d.show_equilibrium_magnetization()

    def _render_live_frame(self, live):
        """Draw the live spins with the current 3D view filter."""
        system = live.system
        if system is None:
            return
        mean_only = self.mean_only_checkbox.isChecked()
        anim, colors, means, net, shown = self._select_vector_display(
            system.magnetization[None], system.positions_m, mean_only
        )
        if shown is not None:
            pulse = live.current_pulse()
            gradient = live.gradient_t_per_m()
            key = (pulse, tuple(gradient), shown.shape, live.field_readout())
            if key != getattr(self, "_live_field_key", None):
                self._live_field_key = key
                b1 = None if pulse is None else [np.exp(1j * np.radians(pulse[1]))]
                gradients = (
                    None
                    if not np.any(gradient)
                    else [gradient_t_per_m_to_g_per_cm(gradient)]
                )
                self.mag_3d.set_spatial_fields(
                    b1, gradients, shown, readout=live.field_readout()
                )
                self.mag_3d.show_field_frame(0)
            self.mag_3d.b1_arrow.setVisible(False)
        else:
            self._live_field_key = None
            self._draw_live_b1_arrow(live.current_pulse())
        self.mag_3d.update_magnetization(
            anim[0],
            colors=colors,
            position_means=None if means is None else means[0],
            net=None if net is None else net[0],
        )
        # Same mean as the run preview: the net vector of spatial spins,
        # otherwise the mean of the shown vectors.
        mean = net[0] if shown is not None and net is not None else anim[0].mean(0)
        self.mag_3d.add_live_trace_point(
            system.time_s * 1e3,
            mean,
            window_ms=LIVE_TRACE_WINDOW_S * live.speed_spin.value(),
        )
        self.mag_3d.set_live_fields(live.field_history, system.time_s * 1e3)

    def _draw_live_b1_arrow(self, pulse):
        """Show the B1 of a live pulse in the overlaid view (unit length)."""
        arrow = self.mag_3d.b1_arrow
        if pulse is None:
            arrow.setVisible(False)
            return
        # Along the rotation axis of the pulse, as in the playback overlay.
        phase = np.radians(pulse[1])
        tip = [-np.cos(phase), np.sin(phase), 0.0]
        arrow.setData(pos=np.array([[0.0, 0.0, 0.0], tip]))
        arrow.setVisible(True)

    @staticmethod
    def _display_subsample_indices(total: int, limit: int) -> np.ndarray:
        """Return at most ``limit`` uniformly strided indices into ``range(total)``."""
        return centered_stride_indices(total, limit)

    def _set_animation_index_from_slider(self, idx: int, reset_anchor=True):
        """Scrub animation position from the preview slider."""
        if self.anim_data is None or len(self.anim_data) == 0:
            return
        idx = int(max(0, min(idx, len(self.anim_data) - 1)))

        if idx == 0 and self.mag_3d.track_path and len(self.mag_3d.path_points) > 0:
            self.mag_3d._clear_path()

        self.anim_index = idx
        self._show_vector_frame(idx)
        self.mag_3d.set_cursor_index(idx)
        self._update_b1_arrow(idx)
        if reset_anchor:
            self._reset_playback_anchor(idx)

    def _on_sequence_diagram_time_clicked(self, time_s: float):
        """Seek playback to the frame closest to a time clicked in the diagram."""
        if self.playback_time is None or len(self.playback_time) == 0:
            return
        playback_time = np.asarray(self.playback_time, dtype=float)
        last_time = getattr(self, "last_time", None)
        origin = float(last_time[0]) if last_time is not None else 0.0
        idx = int(np.argmin(np.abs(playback_time - (origin + time_s))))
        self._on_3d_vector_position_changed(idx)

    def _on_3d_vector_position_changed(self, time_idx: int):
        """Handle 3D vector view position changes."""
        if not self.time_control._updating:
            self.time_control.set_time_index(time_idx)
        # Propagate the change to all synchronized views
        # When user is manually scrubbing, do full update (skip_expensive_updates=False)
        is_playing = (
            self.anim_timer.isActive() if hasattr(self, "anim_timer") else False
        )
        self._on_universal_time_changed(time_idx, skip_expensive_updates=is_playing)

    def _handle_play_pause_toggle(self, playing: bool):
        """Unified handler for play/pause toggle."""
        if playing:
            self._on_universal_play()
        else:
            self._on_universal_pause()

    def _handle_reset_clicked(self):
        """Reset playback and return to paused state."""
        self._on_universal_reset()
        self._sync_play_toggle(False)

    def _sync_play_toggle(self, playing: bool):
        """Keep the play/pause toggle in sync with actual playback."""
        if hasattr(self, "time_control"):
            self.time_control.sync_play_state(playing)

    def _on_universal_play(self):
        """Handle universal play button."""
        # Use latest speed setting
        self._recompute_anim_interval(self.time_control.speed_spin.value())
        self._resume_vector_animation()

    def _on_universal_pause(self):
        """Handle universal pause button."""
        self._pause_vector_animation()
        self._sync_play_toggle(False)

    def _on_universal_reset(self):
        """Handle universal reset button."""
        self._reset_vector_animation()
        self._sync_play_toggle(False)

    def _set_plot_ranges(self, plot_widget, x_min, x_max, y_min=None, y_max=None):
        """Apply consistent axis ranges."""
        x_min = max(0, x_min)
        # Avoid zero span which can break setRange/limits
        if x_min == x_max:
            x_min -= 0.5
            x_max += 0.5
        plot_widget.enableAutoRange(x=False)
        plot_widget.setXRange(x_min, x_max, padding=0)
        limits = {"xMin": 0, "xMax": x_max}
        if y_min is not None and y_max is not None:
            if y_min == y_max:
                y_min -= 0.5
                y_max += 0.5
            plot_widget.enableAutoRange(y=False)
            plot_widget.setYRange(y_min, y_max, padding=0)
            limits.update({"yMin": y_min, "yMax": y_max})
        plot_widget.setLimits(**limits)

    def _refresh_mag_plots(self):
        """Re-render magnetization plots using the current filter selection."""
        if self.last_result is not None:
            # Check plot type and switch visibility
            plot_type = (
                self.mag_plot_type.currentText()
                if hasattr(self, "mag_plot_type")
                else "Line"
            )
            if plot_type == "Heatmap":
                self.mxy_plot.hide()
                self.mz_plot.hide()
                self.mxy_heatmap_layout.show()
                self.mz_heatmap_layout.show()
                self._update_mag_heatmaps()
            else:
                self.mxy_plot.show()
                self.mz_plot.show()
                self.mxy_heatmap_layout.hide()
                self.mz_heatmap_layout.hide()
                self._render_mag_lines()

    def _render_mag_lines(self):
        """Render magnetization as lines."""
        if self.last_result is None:
            return

        mx_all = self.last_result["mx"]
        my_all = self.last_result["my"]
        mz_all = self.last_result["mz"]

        time_arr = (
            self.last_time
            if self.last_time is not None
            else self.last_result.get("time", None)
        )
        if time_arr is None:
            return
        time_ms = time_arr * 1000

        if mx_all.ndim == 2:
            # Steady-state / endpoint
            t_plot = (
                np.array([time_ms[0], time_ms[-1]])
                if len(time_ms) > 1
                else np.array([0, 1])
            )
            self._safe_clear_plot(self.mxy_plot)
            total_series = mx_all.shape[0] * mx_all.shape[1]
            self._reset_legend(self.mxy_plot, "mxy_legend", total_series > 1)
            idx = 0
            for pi in range(mx_all.shape[0]):
                for fi in range(mx_all.shape[1]):
                    color = self._color_for_index(idx, total_series)
                    self.mxy_plot.plot(
                        t_plot,
                        [mx_all[pi, fi], mx_all[pi, fi]],
                        pen=pg.mkPen(color, width=4),
                    )
                    self.mxy_plot.plot(
                        t_plot,
                        [my_all[pi, fi], my_all[pi, fi]],
                        pen=pg.mkPen(color, style=Qt.DashLine, width=2),
                    )
                    idx += 1

            self._safe_clear_plot(self.mz_plot)
            self._reset_legend(self.mz_plot, "mz_legend", total_series > 1)
            idx = 0
            for pi in range(mz_all.shape[0]):
                for fi in range(mz_all.shape[1]):
                    color = self._color_for_index(idx, total_series)
                    self.mz_plot.plot(
                        t_plot,
                        [mz_all[pi, fi], mz_all[pi, fi]],
                        pen=pg.mkPen(color, width=2),
                    )
                    idx += 1
        else:
            # Time-resolved
            indices = _display_time_indices(len(time_ms))
            time_ms = time_ms[indices]
            mx_all, my_all, mz_all = (arr[indices] for arr in (mx_all, my_all, mz_all))
            ntime, npos, nfreq = mx_all.shape
            mean_only = self.mean_only_checkbox.isChecked()

            self._safe_clear_plot(self.mxy_plot)
            if mean_only:
                mean_mx = np.mean(mx_all, axis=(1, 2))
                mean_my = np.mean(my_all, axis=(1, 2))
                self.mxy_plot.plot(time_ms, mean_mx, pen=pg.mkPen("c", width=4))
                self.mxy_plot.plot(
                    time_ms, mean_my, pen=pg.mkPen("c", width=4, style=Qt.DashLine)
                )
            else:
                total_series = npos * nfreq
                indices_to_plot = self._get_trace_indices_to_plot(total_series)
                for linear_idx in indices_to_plot:
                    pi = linear_idx // nfreq
                    fi = linear_idx % nfreq
                    color = self._color_for_index(linear_idx, total_series)
                    self.mxy_plot.plot(
                        time_ms, mx_all[:, pi, fi], pen=pg.mkPen(color, width=2)
                    )
                    self.mxy_plot.plot(
                        time_ms,
                        my_all[:, pi, fi],
                        pen=pg.mkPen(color, style=Qt.DashLine, width=2),
                    )

            self._safe_clear_plot(self.mz_plot)
            if mean_only:
                mean_mz = np.mean(mz_all, axis=(1, 2))
                self.mz_plot.plot(time_ms, mean_mz, pen=pg.mkPen("c", width=4))
            else:
                indices_to_plot = self._get_trace_indices_to_plot(npos * nfreq)
                for linear_idx in indices_to_plot:
                    pi = linear_idx // nfreq
                    fi = linear_idx % nfreq
                    color = self._color_for_index(linear_idx, npos * nfreq)
                    self.mz_plot.plot(
                        time_ms, mz_all[:, pi, fi], pen=pg.mkPen(color, width=2)
                    )

    def _refresh_signal_plots(self):
        """Re-render signal plots using the current filter selection."""
        if self.last_result is None:
            return
        # Check plot type and switch visibility
        plot_type = (
            self.signal_plot_type.currentText()
            if hasattr(self, "signal_plot_type")
            else "Heatmap"
        )
        if plot_type == "Heatmap":
            self.signal_plot.hide()
            self.signal_heatmap_layout.show()
            self._update_signal_heatmaps()
        else:
            self.signal_plot.show()
            self.signal_heatmap_layout.hide()
            self._render_signal_lines()

    def _render_signal_lines(self):
        """Render received signal as lines."""
        if self.last_result is None:
            return

        signal_all = self.last_result["signal"]
        time_arr = (
            self.last_time
            if self.last_time is not None
            else self.last_result.get("time", None)
        )
        if time_arr is None:
            return
        time_ms = time_arr * 1000
        component = (
            self.signal_component.currentText()
            if hasattr(self, "signal_component")
            else "Magnitude"
        )

        component_functions = {
            "Magnitude": np.abs,
            "Real": np.real,
            "Imaginary": np.imag,
            "Phase": np.angle,
        }
        component_function = component_functions.get(component, np.abs)
        component_label = (
            "Phase (rad)" if component == "Phase" else f"{component} signal"
        )

        self._safe_clear_plot(self.signal_plot)
        self.signal_plot.setLabel("left", component_label)
        self.signal_plot.setTitle(f"{component} Signal")

        if signal_all.ndim == 1:
            # Simple 1D signal
            self.signal_plot.plot(
                time_ms,
                component_function(signal_all),
                pen=pg.mkPen("w", width=2),
                name=component,
            )
        elif signal_all.ndim == 3:
            # Time-resolved 3D data (ntime, npos, nfreq)
            indices = _display_time_indices(len(time_ms))
            time_ms, signal_all = time_ms[indices], signal_all[indices]
            ntime, npos, nfreq = signal_all.shape
            mean_only = self.mean_only_checkbox.isChecked()

            if mean_only:
                mean_sig = np.mean(signal_all, axis=(1, 2))
                self.signal_plot.plot(
                    time_ms,
                    component_function(mean_sig),
                    pen=pg.mkPen("w", width=3),
                    name=f"Mean {component}",
                )
            else:
                total_series = npos * nfreq
                indices_to_plot = self._get_trace_indices_to_plot(total_series)
                for linear_idx in indices_to_plot:
                    pi = linear_idx // nfreq
                    fi = linear_idx % nfreq
                    color = self._color_for_index(linear_idx, total_series)
                    sig_trace = signal_all[:, pi, fi]
                    self.signal_plot.plot(
                        time_ms,
                        component_function(sig_trace),
                        pen=pg.mkPen(color, width=1.5),
                    )

    def _calc_symmetric_limits(self, *arrays, base=1.0, pad=1.1):
        """Compute symmetric y-limits with padding based on provided arrays."""
        max_abs = 0.0
        for arr in arrays:
            if arr is None:
                continue
            arr_np = np.asarray(arr)
            if arr_np.size == 0:
                continue
            with np.errstate(invalid="ignore"):
                current = np.nanmax(np.abs(arr_np))
            if np.isfinite(current):
                max_abs = max(max_abs, float(current))
        max_abs = max(base, max_abs)
        return -pad * max_abs, pad * max_abs

    def _reset_legend(self, plot_widget, attr_name: str, enable: bool):
        """Reset/add a legend on the given plot."""
        existing = getattr(self, attr_name, None)
        if existing is not None:
            try:
                # Check if the item is actually in this scene before removing
                if existing.scene() == plot_widget.scene():
                    plot_widget.scene().removeItem(existing)
            except (RuntimeError, AttributeError):
                # Item already deleted or scene mismatch
                pass
            setattr(self, attr_name, None)
        if enable:
            legend = plot_widget.addLegend(offset=(6, 6))
            legend.layout.setSpacing(4)
            setattr(self, attr_name, legend)
            return legend
        return None

    def set_heatmap_colormap(self, name: str):
        """Use ``name`` for all heatmaps and remember it."""
        if name not in COLORMAP_NAMES:
            return
        self.heatmap_colormap_name = name
        self.app_settings.setValue("view/heatmap_colormap", name)
        action = getattr(self, "heatmap_colormap_actions", {}).get(name)
        if action is not None:
            action.setChecked(True)
        self._apply_heatmap_colormap(name)

    def _show_free_mode_playback(self):
        """Reveal Playback Control once there is a time course to play."""
        self._free_mode_playback_shown = True
        if getattr(self, "workspace_mode", "free") == "free":
            self.free_mode_playback_header.setVisible(True)

    def _apply_heatmap_colormap(self, cmap_name: Optional[str] = None):
        """Apply a shared colormap to all heatmaps/colorbars."""
        if cmap_name is None:
            cmap_name = getattr(self, "heatmap_colormap_name", None)
        cmap_name = cmap_name or "viridis"
        try:
            cmap = colormap(cmap_name)
        except Exception:
            cmap = cmap_name  # fall back to string name if lookup fails

        def _set_cb(cb_item):
            if cb_item is None:
                return
            setter = getattr(cb_item, "setColorMap", None)
            if callable(setter):
                try:
                    setter(cmap)
                except Exception:
                    pass

        for cb in [
            getattr(self, "mxy_heatmap_colorbar", None),
            getattr(self, "mz_heatmap_colorbar", None),
            getattr(self, "signal_heatmap_colorbar", None),
            getattr(self, "spectrum_heatmap_colorbar", None),
            getattr(self, "spatial_heatmap_mxy_colorbar", None),
            getattr(self, "spatial_heatmap_mz_colorbar", None),
            getattr(self, "spatial_map_colorbars", {}).get("mxy"),
        ]:
            _set_cb(cb)

        lut = None
        if hasattr(cmap, "getLookupTable"):
            try:
                lut = cmap.getLookupTable()
            except Exception:
                lut = None
        if lut is not None:
            for img in [
                getattr(self, "mxy_heatmap_item", None),
                getattr(self, "mz_heatmap_item", None),
                getattr(self, "signal_heatmap_item", None),
                getattr(self, "spectrum_heatmap_item", None),
                getattr(self, "spatial_heatmap_mxy_item", None),
                getattr(self, "spatial_heatmap_mz_item", None),
                getattr(self, "spatial_map_items", {}).get("mxy"),
            ]:
                if img is not None and hasattr(img, "setLookupTable"):
                    try:
                        img.setLookupTable(lut)
                    except Exception:
                        pass

        # Keep a consistent palette for the status bar progress as well
        if hasattr(self, "status_progress_accent"):
            self.status_progress_accent.set_enabled(self._load_color_accents())

    def _update_mag_selector_limits(self, npos: int, nfreq: int, disable: bool = False):
        """Sync magnetization view selector with available pos/freq counts."""
        if not hasattr(self, "mag_view_mode"):
            return
        mode = self.mag_view_mode.currentText()
        slider = self.mag_view_selector
        display_frequencies = self._display_frequency_axis()

        # Helper to find index closest to 0
        def _get_zero_idx(arr):
            if arr is None or len(arr) == 0:
                return 0
            return int(np.argmin(np.abs(arr)))

        if disable:
            slider.setRange(0, 0)
            slider.setEnabled(False)
            self.mag_view_selector_label.setText("All spins")
        elif mode == "Positions @ freq":
            max_idx = max(0, nfreq - 1)
            old_max = slider.maximum()
            slider.setRange(0, max_idx)
            slider.setEnabled(nfreq > 1)

            # If current value is out of range or we just switched, try to set to 0 Hz
            if slider.value() > max_idx or old_max != max_idx:
                target = (
                    _get_zero_idx(display_frequencies)
                    if display_frequencies is not None
                    else 0
                )
                slider.setValue(target)

            idx = slider.value()
            freq_hz_val = (
                display_frequencies[idx]
                if display_frequencies is not None and idx < len(display_frequencies)
                else idx
            )
            self.mag_view_selector_label.setText(f"Freq: {freq_hz_val:.1f} Hz")
        elif mode == "Freqs @ position":
            max_idx = max(0, npos - 1)
            slider.setRange(0, max_idx)
            slider.setEnabled(npos > 1)

            # If current value is out of range or we just switched, try to set to 0 cm
            if slider.value() > max_idx:
                slider.setValue(self._center_position_index())

            idx = slider.value()
            self.mag_view_selector_label.setText(f"Pos: {self._position_label(idx)}")
        else:
            slider.setRange(0, 0)
            slider.setEnabled(False)
            self.mag_view_selector_label.setText("All spins")

    def _current_mag_filter(self, npos: int, nfreq: int):
        """Return the active magnetization view filter selection."""
        mode = (
            self.mag_view_mode.currentText()
            if hasattr(self, "mag_view_mode")
            else "All positions x freqs"
        )
        if mode == "Positions @ freq":
            idx = min(max(self.mag_view_selector.value(), 0), max(0, nfreq - 1))
        elif mode == "Freqs @ position":
            idx = min(max(self.mag_view_selector.value(), 0), max(0, npos - 1))
        else:
            idx = 0
        return mode, idx

    def _update_signal_selector_limits(
        self, npos: int, nfreq: int, disable: bool = False
    ):
        """Sync signal view selector with available pos/freq counts."""
        if not hasattr(self, "signal_view_mode"):
            return
        mode = self.signal_view_mode.currentText()
        slider = self.signal_view_selector
        display_frequencies = self._display_frequency_axis()
        old_max = slider.maximum()

        if disable:
            max_idx = 0
            prefix = "All"
            label_text = "All spins"
        elif mode == "Positions @ freq":
            max_idx = max(0, nfreq - 1)
            prefix = "Freq"
            idx = min(slider.value(), max_idx)
            freq_hz_val = (
                display_frequencies[idx]
                if display_frequencies is not None and idx < len(display_frequencies)
                else idx
            )
            label_text = f"{prefix}: {freq_hz_val:.1f} Hz"
        elif mode == "Freqs @ position":
            max_idx = max(0, npos - 1)
            prefix = "Pos"
            idx = min(slider.value(), max_idx)
            label_text = f"{prefix}: {self._position_label(idx)}"
        else:
            max_idx = 0
            prefix = "All"
            label_text = "All spins"

        slider.blockSignals(True)
        slider.setMaximum(max_idx)
        if mode == "Positions @ freq" and old_max != max_idx:
            target = (
                int(np.argmin(np.abs(display_frequencies)))
                if display_frequencies is not None and len(display_frequencies)
                else 0
            )
            slider.setValue(min(target, max_idx))
        else:
            slider.setValue(min(slider.value(), max_idx) if max_idx > 0 else 0)
        slider.setEnabled(not disable and max_idx > 0)
        slider.setVisible(max_idx > 0)
        slider.blockSignals(False)

        if mode == "Positions @ freq":
            idx = slider.value()
            freq_hz_val = (
                display_frequencies[idx]
                if display_frequencies is not None and idx < len(display_frequencies)
                else idx
            )
            label_text = f"Freq: {freq_hz_val:.1f} Hz"
        self.signal_view_selector_label.setText(label_text)

    def _apply_pulse_region(self, plot_widget, attr_name):
        """Highlight pulse duration on a plot."""
        existing = getattr(self, attr_name, None)
        if existing is not None:
            plot_widget.removeItem(existing)
        if self.last_pulse_range is None:
            setattr(self, attr_name, None)
            return
        start_ms = self.last_pulse_range[0] * 1000
        end_ms = self.last_pulse_range[1] * 1000
        region = pg.LinearRegionItem(
            values=[start_ms, end_ms],
            brush=pg.mkBrush(100, 100, 255, 40),
            movable=False,
        )
        region.setZValue(-10)
        plot_widget.addItem(region)
        setattr(self, attr_name, region)

    def update_spatial_plot_from_last_result(self, time_idx=None):
        """Update spatial plot with Mxy and Mz profiles across positions at selected time.

        For a given time point (or endpoint), plots:
        - Mxy (transverse magnetization) vs position
        - Mz (longitudinal magnetization) vs position

        Parameters
        ----------
        time_idx : int, optional
            Time index to display. If None, uses last time point for time-resolved data.
        """
        if self.last_result is None or self.last_positions is None:
            self.log_message("Spatial plot: missing result or positions")
            return

        result = self.last_result
        mx = result.get("mx")
        my = result.get("my")
        mz = result.get("mz")

        # Validate data
        if mx is None or my is None or mz is None:
            self.log_message("Spatial plot: missing mx, my, or mz data")
            return

        self.log_message(
            f"Spatial plot: mx shape = {mx.shape}, my shape = {my.shape}, mz shape = {mz.shape}"
        )

        # Handle time-resolved vs endpoint data
        is_time_resolved = len(mz.shape) == 3  # (ntime, npos, nfreq)

        if is_time_resolved:
            # Store the full time-resolved data
            self.spatial_mx_time_series = mx
            self.spatial_my_time_series = my
            self.spatial_mz_time_series = mz
            ntime = mz.shape[0]

            # Use provided time index or default to last time point
            if time_idx is None:
                time_idx = ntime - 1
            time_idx = int(min(max(0, time_idx), ntime - 1))

            mx_display = mx[time_idx, :, :]
            my_display = my[time_idx, :, :]
            mz_display = mz[time_idx, :, :]
        else:
            # Endpoint mode: (npos, nfreq)
            mx_display = mx
            my_display = my
            mz_display = mz
            self.spatial_mx_time_series = None
            self.spatial_my_time_series = None
            self.spatial_mz_time_series = None
            time_idx = 0

        # Frequency selection/averaging for spatial view
        freq_count = mx_display.shape[1]
        max_freq_idx = max(0, freq_count - 1)

        # Update slider range
        self.spatial_freq_slider.blockSignals(True)
        self.spatial_freq_slider.setMaximum(max_freq_idx)
        if self.spatial_freq_slider.value() > max_freq_idx:
            self.spatial_freq_slider.setValue(max_freq_idx)
        self.spatial_freq_slider.blockSignals(False)

        freq_sel = min(self.spatial_freq_slider.value(), max_freq_idx)

        # Update label
        actual_freq = 0.0
        display_frequencies = self._display_frequency_axis()
        if display_frequencies is not None and freq_sel < len(display_frequencies):
            actual_freq = display_frequencies[freq_sel]
            self.spatial_freq_label.setText(f"Freq: {actual_freq:.1f} Hz")
        else:
            self.spatial_freq_label.setText(f"Freq idx: {freq_sel}")

        spatial_view_mode = self.spatial_mode.currentText()
        if spatial_view_mode == "Mean over freqs":
            mxy_pos = np.sqrt(mx_display**2 + my_display**2).mean(axis=1)
            mz_pos = mz_display.mean(axis=1)
        elif (
            spatial_view_mode == "Mean + individuals"
        ):  # This mode is no longer in the dropdown, but keeping for safety
            mxy_pos = np.sqrt(mx_display**2 + my_display**2).mean(axis=1)
            mz_pos = mz_display.mean(axis=1)
        else:  # Individual freq
            mxy_pos = np.sqrt(
                mx_display[:, freq_sel] ** 2 + my_display[:, freq_sel] ** 2
            )
            mz_pos = mz_display[:, freq_sel]

        # A line is plotted against its own axis; a plane is shown as maps
        # plus a profile through one row or column of the grid. A volume is
        # shown like the plane of one selected slice.
        positions = np.asarray(self.last_positions)
        layout = self._position_layout()
        grid = (
            layout
            if layout is not None
            and layout.ndim in (2, 3)
            and layout.is_grid
            and layout.size == mx_display.shape[0]
            else None
        )
        volume = grid if grid is not None and grid.ndim == 3 else None
        self._sync_spatial_slice_controls(volume)
        grid_maps = None
        if grid is not None:
            grid_maps = (
                mxy_pos,
                self._spatial_phase_deg(
                    mx_display, my_display, freq_sel, spatial_view_mode
                ),
                mz_pos,
            )
        if volume is not None:
            slice_selection = self._spatial_slice_selection()
            slice_indices, plane = volume.slice_plane(*slice_selection)
            plane_maps = tuple(values[slice_indices] for values in grid_maps)
        else:
            slice_indices, plane, plane_maps = None, grid, grid_maps
        self._sync_spatial_profile_controls(plane)
        if plane is not None:
            local, axis_idx = self._spatial_profile_indices(plane)
            # ``local`` indexes the plane, ``profile`` all simulated positions
            profile = local if slice_indices is None else slice_indices[local]
            mx_display, my_display, mz_display = (
                values[profile] for values in (mx_display, my_display, mz_display)
            )
            mxy_pos, mz_pos = mxy_pos[profile], mz_pos[profile]
        else:
            profile = slice(None)
            axis_idx = layout.primary_axis if layout is not None else 2
        pos_distance_m = positions[profile, axis_idx]
        pos_distance_mm = pos_distance_m * 1000.0
        axis_name = AXIS_NAMES[axis_idx]

        self.log_message(
            f"Spatial plot: mxy_pos shape = {mxy_pos.shape}, mz_pos shape = {mz_pos.shape}, pos_distance shape = {pos_distance_m.shape}"
        )

        freq_axis = (
            np.asarray(display_frequencies)
            if display_frequencies is not None
            else np.arange(freq_count)
        )
        if freq_axis.shape[0] != freq_count:
            freq_axis = np.linspace(
                freq_axis.min() if freq_axis.size else 0.0,
                freq_axis.max() if freq_axis.size else float(freq_count - 1),
                freq_count,
            )

        # Cache data for export and heatmap updates
        self._last_spatial_export = {
            "position_m": pos_distance_m,
            "mxy": mxy_pos,
            "mz": mz_pos,
            "freq_index": freq_sel,
            "time_idx": time_idx,
            "time_s": (
                self.last_time[time_idx]
                if self.last_time is not None and len(self.last_time) > time_idx
                else None
            ),
            "mxy_per_freq": np.sqrt(mx_display**2 + my_display**2),
            "mz_per_freq": mz_display,
            "frequency_axis": freq_axis,
            "heatmap_mode": None,
            "position_axis": axis_name,
            "frequency_view": spatial_view_mode,
        }
        if grid is not None:
            # A volume is exported whole, not just the slice on screen
            self._last_spatial_export.update(
                {
                    "grid_axes": grid.axis_names,
                    "grid_coordinates_m": grid.coordinates,
                    "profile_indices": profile,
                    "mxy_map": grid.reshape(grid_maps[0]),
                    "phase_map_deg": grid.reshape(grid_maps[1]),
                    "mz_map": grid.reshape(grid_maps[2]),
                }
            )
        if volume is not None:
            along, index = slice_selection
            self._last_spatial_export.update(
                {
                    "slice_axis": AXIS_NAMES[volume.axes[along]],
                    "slice_position_m": float(volume.coordinates[along][index]),
                }
            )

        # Update plots
        plot_type = (
            self.spatial_plot_type.currentText()
            if hasattr(self, "spatial_plot_type")
            else "Line"
        )
        heatmap_mode = (
            self.spatial_heatmap_mode.currentText()
            if hasattr(self, "spatial_heatmap_mode")
            else "Position vs Frequency"
        )
        view = {"Heatmap": "heatmap", "Map": "map"}.get(plot_type, "line")
        if plane is None and view == "map":
            view = "line"
        self._set_spatial_plot_visibility(view)
        self._set_spatial_position_label(f"Position {axis_name}")
        if view == "map":
            self._update_spatial_maps(plane, *plane_maps)
        if view == "heatmap":
            # Heatmap mode
            if heatmap_mode == "Position vs Time" and is_time_resolved:
                mxy_time = np.sqrt(
                    self.spatial_mx_time_series[:, profile, freq_sel] ** 2
                    + self.spatial_my_time_series[:, profile, freq_sel] ** 2
                )
                mz_time = self.spatial_mz_time_series[:, profile, freq_sel]
                self._last_spatial_export.update(
                    {
                        "heatmap_mode": "time",
                        "mxy_time": mxy_time,
                        "mz_time": mz_time,
                    }
                )
                self._update_spatial_time_heatmaps(
                    pos_distance_mm, self.last_time, mxy_time, mz_time, freq_sel
                )
            elif heatmap_mode == "Position vs Time" and not is_time_resolved:
                self.log_message(
                    "Spatial heatmap time view requires time-resolved simulation; showing frequency view instead."
                )
                self._last_spatial_export["heatmap_mode"] = "frequency"
                self._update_spatial_heatmaps(
                    pos_distance_mm,
                    self._last_spatial_export["mxy_per_freq"],
                    mz_display,
                    freq_axis,
                )
            else:
                self._last_spatial_export["heatmap_mode"] = "frequency"
                self._update_spatial_heatmaps(
                    pos_distance_mm,
                    self._last_spatial_export["mxy_per_freq"],
                    mz_display,
                    freq_axis,
                )
        else:
            # Line plot mode (also the profile below the maps)
            slice_axis_combo = getattr(self.sequence_designer, "slice_axis_combo", None)
            slice_axis = (
                slice_axis_combo.currentText() if slice_axis_combo is not None else "z"
            )
            self._update_spatial_line_plots(
                pos_distance_mm,
                mxy_pos,
                mz_pos,
                mx_display,
                my_display,
                mz_display,
                freq_sel,
                spatial_view_mode,
                slice_guides=axis_name == slice_axis,
            )
            if plane is not None:
                where = self.spatial_profile_label.text()
                if volume is not None:
                    where += ", " + self.spatial_slice_label.text()
                self.spatial_mxy_plot.setTitle(
                    f"Transverse Magnetization along {axis_name} at {where}"
                )
                self.spatial_mz_plot.setTitle(
                    f"Longitudinal Magnetization along {axis_name} at {where}"
                )

        # Keep sequence diagram in sync but avoid time cursors on spatial (position) axes
        if hasattr(self, "spatial_mxy_time_line"):
            self.spatial_mxy_time_line.hide()
        if hasattr(self, "spatial_mz_time_line"):
            self.spatial_mz_time_line.hide()
        if is_time_resolved and time_idx < len(self.last_time):
            current_time = self.last_time[time_idx]
            # Synchronize sequence diagram playhead
            if hasattr(self, "sequence_designer") and hasattr(
                self.sequence_designer, "playhead_line"
            ):
                if self.sequence_designer.playhead_line is not None:
                    self.sequence_designer.playhead_line.setValue(current_time * 1000.0)
                    if not self.sequence_designer.playhead_line.isVisible():
                        self.sequence_designer.playhead_line.show()

    def _refresh_spatial_view(self, *_):
        """Redraw the Spatial tab at the current playback time."""
        if self.last_result is None or self.last_positions is None:
            return
        self.update_spatial_plot_from_last_result(
            time_idx=self._current_playback_index()
        )

    def _sync_spatial_profile_controls(self, plane):
        """Match the "Map" plot type and the profile controls to the grid.

        ``plane`` is the layout of a 2D position grid, or None for lines and
        single points (the controls are then hidden and "Map" disabled).
        """
        map_index = self.spatial_plot_type.findText("Map")
        self.spatial_plot_type.model().item(map_index).setEnabled(plane is not None)
        if plane is None and self.spatial_plot_type.currentIndex() == map_index:
            self.spatial_plot_type.blockSignals(True)
            self.spatial_plot_type.setCurrentText("Line")
            self.spatial_plot_type.blockSignals(False)
            self._update_spatial_controls_visibility("Line")
        self.spatial_profile_controls.setVisible(plane is not None)
        if plane is None:
            self._spatial_profile_state = None
            return

        combo, slider = self.spatial_profile_axis, self.spatial_profile_slider
        names = list(plane.axis_names)
        combo.blockSignals(True)
        slider.blockSignals(True)
        try:
            if [combo.itemText(i) for i in range(combo.count())] != names:
                along = combo.currentIndex()
                combo.clear()
                combo.addItems(names)
                combo.setCurrentIndex(min(max(along, 0), 1))
            across = 1 - combo.currentIndex()
            coords = np.asarray(plane.coordinates[across])
            slider.setRange(0, coords.size - 1)
            state = (plane.axes, plane.counts, across)
            if state != self._spatial_profile_state:
                # A new grid or profile axis starts at the grid centre
                middle = 0.5 * (coords.min() + coords.max())
                slider.setValue(int(np.argmin(np.abs(coords - middle))))
                self._spatial_profile_state = state
        finally:
            combo.blockSignals(False)
            slider.blockSignals(False)
        self.spatial_profile_label.setText(
            f"{AXIS_NAMES[plane.axes[across]]} = "
            f"{coords[slider.value()] * 1000.0:.2f} mm"
        )

    def _sync_spatial_slice_controls(self, volume):
        """Match the slice controls to a 3D position grid.

        ``volume`` is the layout of a volume, or None (the controls are then
        hidden). A new volume or slice axis starts at the middle slice; a
        regridded volume keeps the slice nearest the previous position.
        """
        self.spatial_slice_controls.setVisible(volume is not None)
        if volume is None:
            self._spatial_slice_state = None
            return
        combo, slider = self.spatial_slice_axis, self.spatial_slice_slider
        names = list(volume.axis_names)
        combo.blockSignals(True)
        slider.blockSignals(True)
        try:
            if [combo.itemText(i) for i in range(combo.count())] != names:
                across = combo.currentIndex()
                combo.clear()
                combo.addItems(names)
                combo.setCurrentIndex(min(max(across, 0), 2))
            along = combo.currentIndex()
            coords = np.asarray(volume.coordinates[along])
            previous = self._spatial_slice_state
            slider.setRange(0, coords.size - 1)
            if previous is None or previous[0] != volume.axes[along]:
                target = 0.5 * (coords.min() + coords.max())
            elif previous[1] != volume.counts:
                target = previous[2]
            else:
                target = coords[min(slider.value(), coords.size - 1)]
            slider.setValue(int(np.argmin(np.abs(coords - target))))
            self._spatial_slice_state = (
                volume.axes[along],
                volume.counts,
                float(coords[slider.value()]),
            )
        finally:
            combo.blockSignals(False)
            slider.blockSignals(False)
        self.spatial_slice_label.setText(
            f"{names[along]} = {coords[slider.value()] * 1000.0:.2f} mm"
        )

    def _spatial_slice_selection(self):
        """Position in the volume axes and index of the selected slice."""
        return (
            min(max(self.spatial_slice_axis.currentIndex(), 0), 2),
            self.spatial_slice_slider.value(),
        )

    def _spatial_profile_indices(self, plane):
        """Flat position indices and world axis of the selected profile."""
        along = min(max(self.spatial_profile_axis.currentIndex(), 0), 1)
        n_first, n_second = plane.counts
        index = self.spatial_profile_slider.value()
        if along == 0:
            indices = min(index, n_second - 1) * n_first + np.arange(n_first)
        else:
            indices = min(index, n_first - 1) + n_first * np.arange(n_second)
        return indices, plane.axes[along]

    def _spatial_phase_deg(self, mx, my, freq_sel, view_mode):
        """Transverse phase per position in degrees, NaN where |Mxy| vanishes.

        "Mean over freqs" takes the phase of the mean transverse vector,
        like the phase line plot.
        """
        if view_mode == "Mean over freqs":
            transverse = np.mean(mx + 1j * my, axis=1)
        else:
            transverse = mx[:, freq_sel] + 1j * my[:, freq_sel]
        phase = np.degrees(np.angle(transverse))
        mxy_max, _ = self._spatial_map_levels()
        phase[np.abs(transverse) < 1e-3 * mxy_max] = np.nan
        return phase

    def _spatial_map_levels(self):
        """Largest |Mxy| and |Mz| of the whole result, for fixed map levels.

        The maps keep these levels while the time slider moves, so colours
        stay comparable between frames.
        """
        cached = getattr(self, "_spatial_map_level_cache", None)
        if cached is not None and cached[0] is self.last_result:
            return cached[1]
        mx, my, mz = (np.asarray(self.last_result[key]) for key in ("mx", "my", "mz"))
        rows = mx.shape[0] if mx.ndim == 3 else 1
        mx, my, mz = (values.reshape(rows, -1) for values in (mx, my, mz))
        # Chunk over time to bound the temporary |Mxy| array
        step = max(1, 2_000_000 // max(mx.shape[1], 1))
        mxy_max = mz_max = 0.0
        for start in range(0, rows, step):
            block = slice(start, start + step)
            mxy_max = max(mxy_max, float(np.nanmax(np.hypot(mx[block], my[block]))))
            mz_max = max(mz_max, float(np.nanmax(np.abs(mz[block]))))
        levels = (max(mxy_max, 1e-6), max(mz_max, 1e-6))
        self._spatial_map_level_cache = (self.last_result, levels)
        return levels

    def _update_spatial_maps(self, plane, mxy, phase_deg, mz):
        """Draw |Mxy|, phase and Mz over the position grid."""
        mxy_max, mz_max = self._spatial_map_levels()
        first_mm, second_mm = plane.coordinates_mm()
        images = {
            "mxy": plane.reshape(mxy),
            "phase": plane.reshape(phase_deg),
            "mz": plane.reshape(mz),
        }
        # Image rows run along the second axis, columns along the first; sort
        # both ascending so the image rectangle maps straight onto them.
        if first_mm[-1] < first_mm[0]:
            first_mm = first_mm[::-1]
            images = {key: image[:, ::-1] for key, image in images.items()}
        if second_mm[-1] < second_mm[0]:
            second_mm = second_mm[::-1]
            images = {key: image[::-1] for key, image in images.items()}
        step_first = (first_mm[-1] - first_mm[0]) / (first_mm.size - 1)
        step_second = (second_mm[-1] - second_mm[0]) / (second_mm.size - 1)
        rect = QRectF(
            first_mm[0] - 0.5 * step_first,
            second_mm[0] - 0.5 * step_second,
            step_first * first_mm.size,
            step_second * second_mm.size,
        )
        levels = {
            "mxy": (0.0, mxy_max),
            "phase": (-180.0, 180.0),
            "mz": (-mz_max, mz_max),
        }
        along = min(max(self.spatial_profile_axis.currentIndex(), 0), 1)
        across_mm = plane.coordinates_mm()[1 - along]
        profile_at = float(
            across_mm[min(self.spatial_profile_slider.value(), across_mm.size - 1)]
        )
        frame = (rect.getRect(), plane.axis_names)
        new_frame = frame != getattr(self, "_spatial_map_frame", None)
        self._spatial_map_frame = frame
        for key, item in self.spatial_map_items.items():
            item.setImage(
                np.ascontiguousarray(images[key], dtype=float),
                autoLevels=False,
                levels=levels[key],
            )
            item.setRect(rect)
            self.spatial_map_colorbars[key].setLevels(levels[key])
            for line in self.spatial_map_profile_lines[key]:
                line.setAngle(0 if along == 0 else 90)
                line.setValue(profile_at)
            if new_frame:
                plot = self.spatial_map_plots[key]
                plot.setLabel("bottom", plane.axis_names[0], "mm")
                plot.setLabel("left", plane.axis_names[1], "mm")
                plot.setRange(rect=rect, padding=0.02)

    def _set_spatial_position_label(self, text):
        """Name the position axis of the Spatial line plots and heatmaps."""
        if text == getattr(self, "_spatial_position_label", None):
            return
        self._spatial_position_label = text
        for plot in (
            self.spatial_mxy_plot,
            self.spatial_mz_plot,
            self.spatial_heatmap_mxy,
            self.spatial_heatmap_mz,
        ):
            plot.setLabel("bottom", text, "mm")

    def _set_spatial_plot_visibility(self, view: str):
        """Show the line plots ("line"), the heatmaps ("heatmap") or the plane
        maps with the profile line plots below them ("map")."""
        show_lines = view in ("line", "map")
        if hasattr(self, "spatial_heatmap_container"):
            self.spatial_heatmap_container.setVisible(view == "heatmap")
        if hasattr(self, "spatial_map_widget"):
            self.spatial_map_widget.setVisible(view == "map")
        if hasattr(self, "spatial_mxy_plot"):
            self.spatial_mxy_plot.setVisible(show_lines)
        if hasattr(self, "spatial_mz_plot"):
            self.spatial_mz_plot.setVisible(show_lines)
        # Hide Mz plot when showing ONLY phase (wrapped or unwrapped)
        selected = self.spatial_component_combo.get_selected_items()
        if len(selected) > 0 and all(
            c in ["Phase", "Phase (unwrapped)"] for c in selected
        ):
            self.spatial_mz_plot.setVisible(False)

    def _update_spatial_line_plots(
        self,
        position,
        mxy,
        mz,
        mx_display=None,
        my_display=None,
        mz_display=None,
        freq_sel=0,
        spatial_mode="Mean only",
        slice_guides=True,
    ):
        """Update the Mxy and Mz line plots.

        ``slice_guides`` marks the slice thickness; it only makes sense when
        the plotted position axis is the slice-select axis.
        """
        try:
            # Safely clear plots while preserving persistent items
            persistent_mxy = [self.spatial_mxy_time_line] + self.spatial_slice_lines[
                "mxy"
            ]
            persistent_mz = [self.spatial_mz_time_line] + self.spatial_slice_lines["mz"]
            self._safe_clear_plot(self.spatial_mxy_plot, persistent_mxy)
            self._safe_clear_plot(self.spatial_mz_plot, persistent_mz)

            selected_components = self.spatial_component_combo.get_selected_items()

            # Plot Mxy vs position
            if (
                spatial_mode == "Mean + individuals"
                and mx_display is not None
                and my_display is not None
                and mz_display is not None
            ):
                total_series = mx_display.shape[1]
                self._reset_legend(
                    self.spatial_mxy_plot, "spatial_mxy_legend", total_series > 1
                )
                self._reset_legend(
                    self.spatial_mz_plot, "spatial_mz_legend", total_series > 1
                )
                for fi in range(total_series):
                    color = self._color_for_index(fi, total_series)
                    mxy_ind = np.sqrt(mx_display[:, fi] ** 2 + my_display[:, fi] ** 2)
                    self.spatial_mxy_plot.plot(
                        position, mxy_ind, pen=pg.mkPen(color, width=1), name=f"f{fi}"
                    )
                    self.spatial_mz_plot.plot(
                        position,
                        mz_display[:, fi],
                        pen=pg.mkPen(color, width=1),
                        name=f"f{fi}",
                    )

                if "Magnitude" in selected_components:
                    self.spatial_mxy_plot.plot(
                        position, mxy, pen=pg.mkPen("b", width=3), name="|Mxy| mean"
                    )
                if "Real" in selected_components:
                    mx_mean = np.mean(mx_display, axis=1)
                    self.spatial_mxy_plot.plot(
                        position,
                        mx_mean,
                        pen=pg.mkPen("r", style=Qt.DashLine, width=2),
                        name="Mx mean",
                    )
                if "Imaginary" in selected_components:
                    my_mean = np.mean(my_display, axis=1)
                    self.spatial_mxy_plot.plot(
                        position,
                        my_mean,
                        pen=pg.mkPen("g", style=Qt.DotLine, width=2),
                        name="My mean",
                    )
                if "Phase" in selected_components:
                    mx_mean = np.mean(mx_display, axis=1)
                    my_mean = np.mean(my_display, axis=1)
                    phase = np.angle(mx_mean + 1j * my_mean) / np.pi
                    self.spatial_mxy_plot.plot(
                        position, phase, pen=pg.mkPen("c", width=2), name="Phase mean"
                    )

                if "Phase (unwrapped)" in selected_components:
                    mx_mean = np.mean(mx_display, axis=1)
                    my_mean = np.mean(my_display, axis=1)
                    phase_unwrapped = (
                        np.unwrap(np.angle(mx_mean + 1j * my_mean)) / np.pi
                    )
                    self.spatial_mxy_plot.plot(
                        position,
                        phase_unwrapped,
                        pen=pg.mkPen("y", width=2),
                        name="Phase (unwrapped) mean",
                    )

                self.spatial_mz_plot.plot(
                    position, mz, pen=pg.mkPen("m", width=3), name="Mz mean"
                )
            else:
                self._reset_legend(self.spatial_mxy_plot, "spatial_mxy_legend", True)
                self._reset_legend(self.spatial_mz_plot, "spatial_mz_legend", False)

                self.spatial_mxy_plot.setLabel("left", "Mxy (transverse)")

                if "Phase" in selected_components:
                    if mx_display is not None and my_display is not None:
                        if spatial_mode == "Individual freq" and mx_display.ndim == 2:
                            phase = (
                                np.angle(
                                    mx_display[:, freq_sel]
                                    + 1j * my_display[:, freq_sel]
                                )
                                / np.pi
                                if freq_sel < mx_display.shape[1]
                                else np.zeros(mx_display.shape[0])
                            )
                        else:
                            mx_mean = np.mean(mx_display, axis=1)
                            my_mean = np.mean(my_display, axis=1)
                            phase = np.angle(mx_mean + 1j * my_mean) / np.pi
                        self.spatial_mxy_plot.plot(
                            position, phase, pen=pg.mkPen("c", width=2), name="Phase"
                        )

                if "Phase (unwrapped)" in selected_components:
                    if mx_display is not None and my_display is not None:
                        if spatial_mode == "Individual freq" and mx_display.ndim == 2:
                            phase_unwrapped = (
                                np.unwrap(
                                    np.angle(
                                        mx_display[:, freq_sel]
                                        + 1j * my_display[:, freq_sel]
                                    )
                                )
                                / np.pi
                                if freq_sel < mx_display.shape[1]
                                else np.zeros(mx_display.shape[0])
                            )
                        else:
                            mx_mean = np.mean(mx_display, axis=1)
                            my_mean = np.mean(my_display, axis=1)
                            phase_unwrapped = (
                                np.unwrap(np.angle(mx_mean + 1j * my_mean)) / np.pi
                            )
                        self.spatial_mxy_plot.plot(
                            position,
                            phase_unwrapped,
                            pen=pg.mkPen("y", width=2),
                            name="Phase (unwrapped)",
                        )

                if "Magnitude" in selected_components:
                    self.spatial_mxy_plot.plot(
                        position, mxy, pen=pg.mkPen("b", width=2), name="|Mxy|"
                    )

                if "Real" in selected_components:
                    if mx_display is not None:
                        if (
                            spatial_mode == "Individual freq"
                            and mx_display.ndim == 2
                            and freq_sel < mx_display.shape[1]
                        ):
                            mx_line = mx_display[:, freq_sel]
                        elif mx_display.ndim == 2:
                            mx_line = np.mean(mx_display, axis=1)
                        else:
                            mx_line = mx_display
                        self.spatial_mxy_plot.plot(
                            position,
                            mx_line,
                            pen=pg.mkPen("r", style=Qt.DashLine, width=2),
                            name="Mx",
                        )

                if "Imaginary" in selected_components:
                    if my_display is not None:
                        if (
                            spatial_mode == "Individual freq"
                            and my_display.ndim == 2
                            and freq_sel < my_display.shape[1]
                        ):
                            my_line = my_display[:, freq_sel]
                        elif my_display.ndim == 2:
                            my_line = np.mean(my_display, axis=1)
                        else:
                            my_line = my_display
                        self.spatial_mxy_plot.plot(
                            position,
                            my_line,
                            pen=pg.mkPen("g", style=Qt.DotLine, width=2),
                            name="My",
                        )

                self.spatial_mz_plot.plot(position, mz, pen=pg.mkPen("m", width=2))
            self.spatial_mxy_plot.setTitle("Transverse Magnetization")
            self.spatial_mz_plot.setTitle("Longitudinal Magnetization")

            # Set consistent axis ranges based on full series if available
            pos_min, pos_max = position.min(), position.max()
            pos_pad = (pos_max - pos_min) * 0.1 if pos_max > pos_min else 0.1

            if (
                self.spatial_mx_time_series is not None
                and self.spatial_my_time_series is not None
            ):
                mxy_series = np.sqrt(
                    self.spatial_mx_time_series**2 + self.spatial_my_time_series**2
                )
                mxy_min_all = float(np.nanmin(mxy_series))
                mxy_max_all = float(np.nanmax(mxy_series))
                mx_all = self.spatial_mx_time_series
                my_all = self.spatial_my_time_series
            else:
                mxy_min_all = float(np.nanmin(mxy))
                mxy_max_all = float(np.nanmax(mxy))
                mx_all = mx_display if mx_display is not None else None
                my_all = my_display if my_display is not None else None
            if self.spatial_mz_time_series is not None:
                mz_min_all = float(np.nanmin(self.spatial_mz_time_series))
                mz_max_all = float(np.nanmax(self.spatial_mz_time_series))
            else:
                mz_min_all = float(np.nanmin(mz))
                mz_max_all = float(np.nanmax(mz))

            # Expand transverse range to include real/imag components
            if mx_all is not None:
                mxy_min_all = min(mxy_min_all, float(np.nanmin(mx_all)))
                mxy_max_all = max(mxy_max_all, float(np.nanmax(mx_all)))
            if my_all is not None:
                mxy_min_all = min(mxy_min_all, float(np.nanmin(my_all)))
                mxy_max_all = max(mxy_max_all, float(np.nanmax(my_all)))

            def padded_range(vmin, vmax, scale=1.1):
                if np.isclose(vmin, vmax):
                    pad = max(abs(vmin) * 0.1, 0.1)
                    return vmin - pad, vmax + pad
                span = vmax - vmin
                mid = (vmax + vmin) / 2.0
                half = (span * scale) / 2.0
                return mid - half, mid + half

            is_only_phase = (
                all(c in ["Phase", "Phase (unwrapped)"] for c in selected_components)
                and len(selected_components) > 0
            )
            has_magnitude = any(
                c in selected_components for c in ["Magnitude", "Real", "Imaginary"]
            )
            has_unwrapped = "Phase (unwrapped)" in selected_components

            # Use pre-calculated stable ranges, adapted for the current selection
            if has_unwrapped:
                self.spatial_mxy_plot.enableAutoRange(
                    axis=pg.ViewBox.YAxis, enable=True
                )
            elif is_only_phase:
                mxy_ymin, mxy_ymax = -1.1, 1.1
                self.spatial_mxy_plot.setYRange(mxy_ymin, mxy_ymax, padding=0)
            elif hasattr(self, "spatial_mxy_yrange"):
                # If only "Magnitude" is selected (no Real/Imag), use [0, max]
                if (
                    len(selected_components) == 1
                    and selected_components[0] == "Magnitude"
                ):
                    mxy_ymin, mxy_ymax = (
                        -0.05 * self.spatial_mxy_yrange[1],
                        self.spatial_mxy_yrange[1],
                    )
                else:
                    mxy_ymin, mxy_ymax = self.spatial_mxy_yrange
                self.spatial_mxy_plot.setYRange(mxy_ymin, mxy_ymax, padding=0)
            else:
                mxy_ymin, mxy_ymax = padded_range(mxy_min_all, mxy_max_all, scale=1.1)
                self.spatial_mxy_plot.setYRange(mxy_ymin, mxy_ymax)

            if hasattr(self, "spatial_mz_yrange") and not is_only_phase:
                mz_ymin, mz_ymax = self.spatial_mz_yrange
                self.spatial_mz_plot.setYRange(mz_ymin, mz_ymax, padding=0)
            elif not is_only_phase:
                mz_ymin, mz_ymax = padded_range(mz_min_all, mz_max_all, scale=1.1)
                self.spatial_mz_plot.setYRange(mz_ymin, mz_ymax)

            self.spatial_mxy_plot.setXRange(pos_min - pos_pad, pos_max + pos_pad)
            self.spatial_mz_plot.setXRange(pos_min - pos_pad, pos_max + pos_pad)

            # Update slice thickness guides
            slice_thk = None
            try:
                slice_thk = self.sequence_designer._slice_thickness_m()
            except Exception:
                slice_thk = None
            if (
                slice_guides
                and slice_thk is not None
                and slice_thk > 0
                and np.isfinite(slice_thk)
            ):
                center = float(np.median(position))
                half_mm = slice_thk * 500.0
                positions = [center - half_mm, center + half_mm]
                for line, pos in zip(self.spatial_slice_lines["mxy"], positions):
                    line.setValue(pos)
                    line.setVisible(True)
                for line, pos in zip(self.spatial_slice_lines["mz"], positions):
                    line.setValue(pos)
                    line.setVisible(True)
            else:
                for line in (
                    self.spatial_slice_lines["mxy"] + self.spatial_slice_lines["mz"]
                ):
                    line.setVisible(False)

            # Add colored vertical markers if enabled
            if (
                self.spatial_markers_checkbox.isChecked()
                and mx_display is not None
                and my_display is not None
            ):
                # Determine what we're marking: frequencies or positions
                nfreq = mx_display.shape[1] if mx_display.ndim == 2 else 1
                npos = len(position)
                max_markers = min(
                    self.max_traces_spin.value(), 50
                )  # Limit for spatial markers

                # Broaden condition to show markers even in "Mean" mode if user enabled them
                if nfreq > 0:
                    # Downsample which frequencies to mark
                    if nfreq <= max_markers:
                        freq_indices_to_mark = list(range(nfreq))
                    else:
                        step = nfreq / max_markers
                        freq_indices_to_mark = [
                            int(i * step) for i in range(max_markers)
                        ]

                    # Downsample position points to draw stems at
                    if npos <= max_markers:
                        pos_indices_to_mark = list(range(npos))
                    else:
                        step_pos = npos / max_markers
                        pos_indices_to_mark = [
                            int(i * step_pos) for i in range(max_markers)
                        ]

                    # Mark selected frequencies with colored stem plots
                    for fi in freq_indices_to_mark:
                        # Ensure color is an RGBA tuple for consistent rendering
                        color = self._color_tuple(
                            self._vector_color_for_index(fi, nfreq)
                        )
                        mxy_val = np.sqrt(
                            mx_display[:, fi] ** 2 + my_display[:, fi] ** 2
                        )
                        mz_val = mz_display[:, fi]

                        # Downsample position points to draw stems at
                        if npos <= max_markers:
                            pos_indices_to_mark = list(range(npos))
                        else:
                            step_pos = npos / max_markers
                            pos_indices_to_mark = [
                                int(i * step_pos) for i in range(max_markers)
                            ]

                        # Draw stem lines from 0 to current value at selected positions
                        for pi in pos_indices_to_mark:
                            pos_val = position[pi]
                            # Mxy markers
                            line_mxy = pg.PlotCurveItem(
                                [pos_val, pos_val],
                                [0, mxy_val[pi]],
                                pen=pg.mkPen(color=color, width=1.5),
                            )
                            self.spatial_mxy_plot.addItem(line_mxy)
                            # Mz markers
                            line_mz = pg.PlotCurveItem(
                                [pos_val, pos_val],
                                [0, mz_val[pi]],
                                pen=pg.mkPen(color=color, width=1.5),
                            )
                            self.spatial_mz_plot.addItem(line_mz)

            self.log_message("Spatial plot: updated successfully")
        except Exception as e:
            self.log_message(f"Spatial plot: error updating plots: {e}")
            import traceback

            self.log_message(f"Spatial plot: traceback: {traceback.format_exc()}")

    def _update_spatial_heatmaps(self, position, mxy_per_freq, mz_per_freq, freq_axis):
        """Render spatial heatmaps (position vs frequency) for |Mxy| and Mz."""
        try:
            if mxy_per_freq is None or mz_per_freq is None:
                return
            pos = np.asarray(position)
            freq_axis = np.asarray(freq_axis)
            if pos.size == 0 or freq_axis.size == 0:
                return
            mxy_arr = np.abs(np.asarray(mxy_per_freq))
            mz_arr = np.asarray(mz_per_freq)
            if mxy_arr.ndim != 2 or mz_arr.ndim != 2:
                return
            # Ensure axis lengths match the data
            npos, nfreq = mxy_arr.shape
            if freq_axis.size != nfreq:
                freq_axis = np.linspace(
                    freq_axis.min() if freq_axis.size else 0.0,
                    freq_axis.max() if freq_axis.size else float(nfreq - 1),
                    nfreq,
                )

            pos_min, pos_max = float(np.nanmin(pos)), float(np.nanmax(pos))
            if (
                not np.isfinite(pos_min)
                or not np.isfinite(pos_max)
                or np.isclose(pos_min, pos_max)
            ):
                pos_min, pos_max = 0.0, float(max(npos - 1, 1))
            x_span = pos_max - pos_min if pos_max != pos_min else 1.0
            freq_min, freq_max = float(np.nanmin(freq_axis)), float(
                np.nanmax(freq_axis)
            )
            if (
                not np.isfinite(freq_min)
                or not np.isfinite(freq_max)
                or np.isclose(freq_min, freq_max)
            ):
                freq_min, freq_max = 0.0, float(max(nfreq - 1, 1))
            y_span = freq_max - freq_min if freq_max != freq_min else 1.0

            def _set_heatmap(
                plot_widget, img_item, colorbar, data, pos_min, y_min, x_span, y_span
            ):
                img_item.setImage(data, autoLevels=True, axisOrder="row-major")
                img_item.setRect(pos_min, y_min, x_span, y_span)
                plot_widget.setXRange(pos_min, pos_max, padding=0)
                plot_widget.setYRange(y_min, y_min + y_span, padding=0)
                plot_widget.setLabel("left", self._frequency_axis_label())
                if colorbar is not None:
                    finite_vals = data[np.isfinite(data)]
                    if finite_vals.size:
                        with np.errstate(invalid="ignore"):
                            vmin, vmax = float(np.nanmin(finite_vals)), float(
                                np.nanmax(finite_vals)
                            )
                        if (
                            np.isfinite(vmin)
                            and np.isfinite(vmax)
                            and not np.isclose(vmax, vmin)
                        ):
                            colorbar.setLevels([vmin, vmax])

            # ImageItem expects (rows, cols) = (y, x)
            _set_heatmap(
                self.spatial_heatmap_mxy,
                self.spatial_heatmap_mxy_item,
                getattr(self, "spatial_heatmap_mxy_colorbar", None),
                mxy_arr.T,
                pos_min,
                freq_min,
                x_span,
                y_span,
            )
            _set_heatmap(
                self.spatial_heatmap_mz,
                self.spatial_heatmap_mz_item,
                getattr(self, "spatial_heatmap_mz_colorbar", None),
                mz_arr.T,
                pos_min,
                freq_min,
                x_span,
                y_span,
            )
        except Exception as exc:
            self.log_message(f"Spatial heatmap update failed: {exc}")

    def _update_spatial_time_heatmaps(
        self, position, time_axis, mxy_time, mz_time, freq_sel
    ):
        """Render spatial heatmaps (position vs time) for a selected frequency."""
        try:
            pos = np.asarray(position)
            time_axis = (
                np.asarray(time_axis)
                if time_axis is not None
                else np.arange(mxy_time.shape[0])
            )
            if pos.size == 0 or time_axis.size == 0:
                return
            if mxy_time.ndim != 2 or mz_time.ndim != 2:
                return
            ntime, npos = mxy_time.shape
            if time_axis.size != ntime:
                time_axis = np.linspace(
                    time_axis.min() if time_axis.size else 0.0,
                    time_axis.max() if time_axis.size else float(ntime - 1),
                    ntime,
                )
            time_ms = time_axis * 1000.0

            pos_min, pos_max = float(np.nanmin(pos)), float(np.nanmax(pos))
            if (
                not np.isfinite(pos_min)
                or not np.isfinite(pos_max)
                or np.isclose(pos_min, pos_max)
            ):
                pos_min, pos_max = 0.0, float(max(npos - 1, 1))
            x_span = pos_max - pos_min if pos_max != pos_min else 1.0
            t_min, t_max = float(np.nanmin(time_ms)), float(np.nanmax(time_ms))
            if (
                not np.isfinite(t_min)
                or not np.isfinite(t_max)
                or np.isclose(t_min, t_max)
            ):
                t_min, t_max = 0.0, float(max(ntime - 1, 1))
            t_span = t_max - t_min if t_max != t_min else 1.0

            def _set_heatmap(plot_widget, img_item, colorbar, data, title):
                img_item.setImage(data, autoLevels=True, axisOrder="row-major")
                img_item.setRect(pos_min, t_min, x_span, t_span)
                plot_widget.setXRange(pos_min, pos_max, padding=0)
                plot_widget.setYRange(t_min, t_max, padding=0)
                plot_widget.setLabel("left", "Time", "ms")
                plot_widget.setTitle(title)
                if colorbar is not None:
                    finite_vals = data[np.isfinite(data)]
                    if finite_vals.size:
                        vmin = float(finite_vals.min())
                        vmax = float(finite_vals.max())
                        if np.isfinite(vmin) and np.isfinite(vmax) and vmax != vmin:
                            colorbar.setLevels((vmin, vmax))

            _set_heatmap(
                self.spatial_heatmap_mxy,
                self.spatial_heatmap_mxy_item,
                getattr(self, "spatial_heatmap_mxy_colorbar", None),
                np.abs(mxy_time),
                f"|Mxy| vs time @ freq {freq_sel}",
            )
            _set_heatmap(
                self.spatial_heatmap_mz,
                self.spatial_heatmap_mz_item,
                getattr(self, "spatial_heatmap_mz_colorbar", None),
                mz_time,
                f"Mz vs time @ freq {freq_sel}",
            )
        except Exception as exc:
            self.log_message(f"Spatial time heatmap update failed: {exc}")

    def _load_sequence_presets(self, seq_type: str):
        """Load sequence-specific parameter presets if enabled."""
        if not self.tissue_widget.sequence_presets_enabled:
            return

        presets = self.sequence_designer.get_sequence_preset_params(seq_type)
        if not presets:
            return

        # List of all widgets that might be updated
        widgets_to_block = [
            self.sequence_designer.te_spin,
            self.sequence_designer.tr_spin,
            self.sequence_designer.ti_spin,
            self.rf_designer.flip_angle,
            self.rf_designer.b1_amplitude,
            self.sequence_designer.ssfp_repeats,
            self.sequence_designer.ssfp_start_tr,
            self.sequence_designer.ssfp_use_ratios,
            self.sequence_designer.ssfp_tr_ratio,
            self.sequence_designer.ssfp_flip_ratio,
            self.sequence_designer.ssfp_start_flip,
            self.sequence_designer.ssfp_start_phase,
            self.sequence_designer.ssfp_alternate_phase,
            self.rf_designer.pulse_type,
            self.pos_spin,
            self.pos_range,
            self.freq_spin,
            self.freq_center,
            self.freq_range,
            self.rf_designer.duration,
            self.rf_designer.phase,
            self.time_step_spin,
        ]

        # Block signals temporarily to avoid triggering diagram updates multiple times
        for widget in widgets_to_block:
            widget.blockSignals(True)

        # Apply presets
        if "pulse_type" in presets:
            self.rf_designer.pulse_type.setCurrentText(presets["pulse_type"])
        if "te_ms" in presets:
            self.sequence_designer.te_spin.setValue(presets["te_ms"])
        if "tr_ms" in presets:
            self.sequence_designer.tr_spin.setValue(presets["tr_ms"])
        if "ti_ms" in presets:
            self.sequence_designer.ti_spin.setValue(presets["ti_ms"])
        if "flip_angle" in presets:
            self.rf_designer.flip_angle.setValue(presets["flip_angle"])
        if "phase" in presets:
            self.rf_designer.phase.setValue(presets["phase"])
        if "b1_amplitude" in presets:
            self.rf_designer.b1_amplitude.setValue(presets["b1_amplitude"])
        if "duration" in presets:
            self.rf_designer.duration.setValue(presets["duration"])

        # SSFP-specific parameters
        if "ssfp_repeats" in presets:
            self.sequence_designer.ssfp_repeats.setValue(presets["ssfp_repeats"])
        if "ssfp_use_ratios" in presets:
            self.sequence_designer.ssfp_use_ratios.setChecked(
                presets["ssfp_use_ratios"]
            )
        if "ssfp_tr_ratio" in presets:
            self.sequence_designer.ssfp_tr_ratio.setValue(presets["ssfp_tr_ratio"])
        if "ssfp_flip_ratio" in presets:
            self.sequence_designer.ssfp_flip_ratio.setValue(presets["ssfp_flip_ratio"])
        if "ssfp_start_tr" in presets:
            self.sequence_designer.ssfp_start_tr.setValue(presets["ssfp_start_tr"])
        elif "ssfp_start_delay" in presets:  # Backward compatibility
            self.sequence_designer.ssfp_start_tr.setValue(presets["ssfp_start_delay"])
        if "ssfp_start_flip" in presets:
            self.sequence_designer.ssfp_start_flip.setValue(presets["ssfp_start_flip"])
        if "ssfp_start_phase" in presets:
            self.sequence_designer.ssfp_start_phase.setValue(
                presets["ssfp_start_phase"]
            )
        if "ssfp_alternate_phase" in presets:
            self.sequence_designer.ssfp_alternate_phase.setChecked(
                presets["ssfp_alternate_phase"]
            )
        # A plane preset switches to a 2D grid of positions.
        if "position_plane" in presets:
            self.pos_geometry_combo.setCurrentText(self.POSITION_GEOMETRY_PLANE)
            self.pos_plane_combo.setCurrentText(presets["position_plane"])
            for count, span in (
                (self.pos_spin, self.pos_range),
                (self.pos2_spin, self.pos2_range),
            ):
                count.setValue(int(presets["plane_positions"]))
                span.setValue(float(presets["plane_range_mm"]))
        # Optional simulation grid presets. They describe a 1D line, so a
        # 2D plane or 3D volume keeps its grid when the sequence type changes.
        elif self._position_ndim() == 1:
            if "num_positions" in presets:
                self.pos_spin.setValue(int(presets["num_positions"]))
            if "position_range_cm" in presets:
                self.pos_range.setValue(float(presets["position_range_cm"]) * 10.0)
        if "num_frequencies" in presets:
            self.freq_spin.setValue(int(presets["num_frequencies"]))
        if "frequency_center_hz" in presets:
            self.freq_center.setValue(float(presets["frequency_center_hz"]))
        if "frequency_range_hz" in presets:
            self.freq_range.setValue(float(presets["frequency_range_hz"]))
        if "time_step" in presets:
            self.time_step_spin.setValue(float(presets["time_step"]))

        # Re-enable signals
        for widget in widgets_to_block:
            widget.blockSignals(False)
        self._update_frequency_summary()
        self._update_position_summary()

        # Force regeneration of the current pulse (Excitation) to match the new presets
        self.rf_designer.update_pulse()

        # Update diagram once with all new values
        self.sequence_designer.update_diagram()

        self.log_message(f"Loaded presets for {seq_type}: {presets}")

    def create_menu(self):
        """Create menu bar."""
        menubar = self.menuBar()

        # File menu
        file_menu = menubar.addMenu("File")
        file_menu.setObjectName("menu_file")

        project_explorer_action = file_menu.addAction("Project Explorer…")
        project_explorer_action.setObjectName("action_project_explorer")
        project_explorer_action.triggered.connect(self.show_project_explorer)

        open_project_action = file_menu.addAction("Open Project…")
        open_project_action.setObjectName("action_open_project")
        open_project_action.setShortcut("Ctrl+O")
        open_project_action.triggered.connect(self.open_project)

        save_project_action = file_menu.addAction("Save Project…")
        save_project_action.setObjectName("action_save_project")
        save_project_action.setShortcut("Ctrl+S")
        save_project_action.triggered.connect(self.save_project)

        file_menu.addSeparator()

        export_action = file_menu.addAction("Export Results...")
        export_action.setObjectName("action_export_results")
        export_action.triggered.connect(self.export_results)

        file_menu.addSeparator()

        exit_action = file_menu.addAction("Exit")
        exit_action.setObjectName("action_exit")
        exit_action.triggered.connect(self.close)

        # Tools menu
        tools_menu = menubar.addMenu("Tools")
        tools_menu.setObjectName("menu_tools")

        settings_action = tools_menu.addAction("Settings...")
        settings_action.setObjectName("action_settings")
        settings_action.triggered.connect(lambda: self.show_settings())

        # Ctrl+R is Cmd+R on macOS and runs whichever workspace is shown.
        run_action = tools_menu.addAction("Run Simulation")
        run_action.setObjectName("action_run_simulation")
        run_action.setShortcut(QKeySequence("Ctrl+R"))
        run_action.triggered.connect(self._run_active_workspace)
        self.run_simulation_action = run_action

        view_menu = menubar.addMenu("View")
        view_menu.setObjectName("menu_view")
        self.free_workspace_action = view_menu.addAction("Free Mode")
        self.free_workspace_action.setCheckable(True)
        self.free_workspace_action.triggered.connect(
            lambda: self._request_workspace_mode("free")
        )
        self.sequence_workspace_action = view_menu.addAction("Sequence Mode")
        self.sequence_workspace_action.setCheckable(True)
        self.sequence_workspace_action.triggered.connect(
            lambda: self._request_workspace_mode("sequence")
        )
        view_menu.addSeparator()
        colormap_menu = view_menu.addMenu("Heatmap Colormap")
        colormap_menu.setObjectName("menu_heatmap_colormap")
        colormap_menu.setToolTip(
            "Color map used by all Free Mode heatmaps. This changes only the "
            "display, not the simulation data."
        )
        colormap_group = QActionGroup(self)
        colormap_group.setExclusive(True)
        self.heatmap_colormap_actions = {}
        for name in COLORMAP_NAMES:
            action = colormap_menu.addAction(name)
            action.setCheckable(True)
            action.setChecked(name == self.heatmap_colormap_name)
            colormap_group.addAction(action)
            action.triggered.connect(
                lambda _checked=False, name=name: self.set_heatmap_colormap(name)
            )
            self.heatmap_colormap_actions[name] = action

        workspace_switch = QWidget()
        workspace_switch_layout = QHBoxLayout(workspace_switch)
        workspace_switch_layout.setContentsMargins(0, 0, 0, 0)
        self.workspace_mode_selector = QComboBox()
        self.workspace_mode_selector.setAccessibleName("Workspace")
        self.workspace_mode_selector.addItem("Free Mode", "free")
        self.workspace_mode_selector.addItem("Sequence Mode", "sequence")
        self.workspace_mode_selector.setToolTip(
            "Workspace: Free Mode shows the single-spin tools; Sequence Mode "
            "maximizes the sequence simulation and phantom workspaces."
        )
        workspace_switch_layout.addWidget(self.workspace_mode_selector)
        self.workspace_header_layout.addWidget(workspace_switch)
        self.workspace_switch = workspace_switch
        self._pending_workspace_mode = None
        self._workspace_switch_timer = QTimer(self)
        self._workspace_switch_timer.setSingleShot(True)
        self._workspace_switch_timer.setInterval(self.WORKSPACE_SWITCH_DELAY_MS)
        self._workspace_switch_timer.timeout.connect(self._apply_pending_workspace_mode)
        self.workspace_mode_selector.currentIndexChanged.connect(
            self._workspace_selector_changed
        )

        # Tutorials menu
        tut_menu = menubar.addMenu("Tutorials")
        tut_menu.setObjectName("menu_tutorials")

        record_action = tut_menu.addAction("Record New Tutorial...")
        record_action.setObjectName("action_record_tutorial")
        record_action.triggered.connect(self.record_tutorial)

        load_tut_action = tut_menu.addAction("Load Tutorial...")
        load_tut_action.setObjectName("action_load_tutorial")
        load_tut_action.triggered.connect(self.load_tutorial_dialog)

        tut_menu.addSeparator()

        self.stop_tut_action = tut_menu.addAction("Stop Recording/Playback")
        self.stop_tut_action.setObjectName("action_stop_tutorial")
        self.stop_tut_action.setEnabled(False)
        self.stop_tut_action.triggered.connect(self.stop_tutorial)

        # Help menu
        help_menu = menubar.addMenu("Help")
        help_menu.setObjectName("menu_help")

        about_action = help_menu.addAction("About")
        about_action.setObjectName("action_about")
        about_action.triggered.connect(self.show_about)

    def show_project_explorer(self):
        """Show the persistent metadata-only project browser."""
        if self.project_explorer_dialog is None:
            self.project_explorer_dialog = ProjectExplorerDialog(
                self,
                settings=self.app_settings,
                default_folders=(self._get_export_directory(),),
            )
            self.project_explorer_dialog.project_open_requested.connect(
                self._open_project_from_explorer
            )
        else:
            self.project_explorer_dialog.refresh()
        self.project_explorer_dialog.show()
        self.project_explorer_dialog.raise_()
        self.project_explorer_dialog.activateWindow()

    def _open_project_from_explorer(self, filename):
        self.project_explorer_dialog.hide()
        self.open_project(filename)

    def register_sequence_simulation_run(self, run):
        """Retain a completed sequence simulation for the current app session."""
        self._capture_sequence_simulation_run(run)
        self.simulation_explorer.add_run(run)
        self.statusBar().showMessage(
            f"{run.display_name} retained temporarily in Simulations", 5000
        )
        return run

    def _capture_sequence_simulation_run(self, run):
        """Capture GUI state without retaining the scientific data in a list."""
        project_state = copy.deepcopy(self._complete_project_state())
        run.state["project_state"] = project_state
        run.state["sequence_controls"] = copy.deepcopy(
            project_state.get("sequence_controls", {})
        )
        run.state["receiver_noise"] = copy.deepcopy(
            project_state.get("receiver_noise", {})
        )
        run.state["spoiler_configuration"] = copy.deepcopy(
            project_state.get("spoiler_configuration", {})
        )
        run.state["reconstruction_view"] = copy.deepcopy(
            project_state.get("reconstruction_view", {})
        )
        run.state["sequence_view_name"] = project_state.get(
            "sequence_view_name", "Signal"
        )
        if run.run_type == "spin_probe":
            run.state["sequence_view_name"] = "Spin Probe"
        b1_widget = getattr(self, "b1_widget", None)
        run.state["tx_field"] = None if b1_widget is None else b1_widget.tx_field
        run.state["rx_field"] = None if b1_widget is None else b1_widget.rx_field
        return run

    def _open_session_simulation_run(self, run):
        if self.sequence_simulation_widget is None:
            self._ensure_sequence_simulation_workspace(
                self.sequence_simulation_tab_index
            )
        sequence_widget = self.sequence_simulation_widget
        if sequence_widget._parameter_loop_state is not None:
            QMessageBox.warning(
                self,
                "Parameter loop running",
                "Cancel or finish the parameter loop before switching simulations.",
            )
            return
        sequence_widget._restoring_session_run = True
        try:
            self._restore_session_run_phantom(run)
            _restore_widget_state(
                sequence_widget,
                run.state.get("sequence_controls", {}),
                block_signals=True,
            )
            sequence_widget.receiver_noise.restore_state(
                run.state.get("receiver_noise")
            )
            if hasattr(sequence_widget, "motion_controls") and run.state.get(
                "motion_configuration"
            ):
                sequence_widget.motion_controls.restore_state(
                    run.state.get("motion_configuration")
                )
            spoiler_configuration = run.state.get("spoiler_configuration", {})
            if spoiler_configuration:
                sequence_widget.set_spoiler_configuration(
                    spoiler_configuration.get("mode", sequence_widget.spoiler_mode),
                    spoiler_configuration.get(
                        "counts_xyz", sequence_widget.subvoxel_spin_counts
                    ),
                    spoiler_configuration.get(
                        "sampling_method", sequence_widget.subvoxel_sampling_method
                    ),
                    # Older states keep their stored grid.
                    auto_adjust=spoiler_configuration.get("auto_adjust", False),
                )
            sequence_widget.refresh_after_session_control_restore()
            restored = sequence_widget.restore_session_simulation_run(run)
        finally:
            sequence_widget._restoring_session_run = False
        if restored:
            sequence_widget.reconstruction_explorer.restore_state(
                run.state.get("reconstruction_view", {})
            )
            view_index = sequence_widget.view_tab_index(
                run.state.get("sequence_view_name", "")
            )
            if view_index >= 0:
                sequence_widget.views.setCurrentIndex(view_index)
            self.tab_widget.setCurrentIndex(self.sequence_simulation_tab_index)

    def _restore_session_run_phantom(self, run):
        phantom = self.sequence_simulation_widget._snapshot_phantom_context(
            run.state.get("phantom")
        )
        object_source = run.state.get("sequence_controls", {}).get("object_source", {})
        uses_phantom_tab = int(object_source.get("index", -1)) == 0
        if phantom is not None and uses_phantom_tab:
            if self.phantom_widget is None:
                self._ensure_phantom_workspace(self.phantom_tab_index)
            creator = self.phantom_widget.phantom_creator
            creator.current_phantom = phantom
            creator._update_info()
            creator.save_btn.setEnabled(True)
            creator._update_edit_button()
            self.phantom_widget._on_phantom_created(phantom)
            creator.phantom_created.emit(phantom)

        if self.b1_widget is None and (
            run.state.get("tx_field") is not None
            or run.state.get("rx_field") is not None
        ):
            self._ensure_b1_workspace(self.b1_tab_index)
        if self.b1_widget is not None:
            if run.state.get("tx_field") is not None:
                self.b1_widget.tx_editor.set_field(run.state["tx_field"])
            if run.state.get("rx_field") is not None:
                self.b1_widget.rx_editor.set_field(run.state["rx_field"])

    def _delete_session_simulation_run(self, run):
        sequence_widget = getattr(self, "sequence_simulation_widget", None)
        if sequence_widget is not None:
            sequence_widget.forget_session_simulation_run(run)
        self.statusBar().showMessage(
            f"{run.display_name} deleted from this session", 5000
        )

    def _rename_session_simulation_run(self, run):
        sequence_widget = getattr(self, "sequence_simulation_widget", None)
        if sequence_widget is not None and run.run_type == "sequence":
            sequence_widget.reconstruction_explorer.add_session_run(run)
            sequence_widget.result_volume_viewer.add_session_run(run)
        elif sequence_widget is not None and run.run_type == "spin_probe":
            sequence_widget.add_probe_session_run(run)
        self.statusBar().showMessage(f"Simulation renamed to {run.display_name}", 5000)

    @staticmethod
    def _available_project_path(path):
        path = Path(path)
        if not path.exists():
            return path
        for suffix in range(2, 10000):
            candidate = path.with_name(f"{path.stem}_{suffix}{path.suffix}")
            if not candidate.exists():
                return candidate
        raise RuntimeError(f"No available export filename near {path.name}")

    @staticmethod
    def _session_run_timestamp(run):
        """Return the run completion time in the standard local filename format."""
        return project_timestamp(run.created_at_utc)

    @classmethod
    def _session_run_export_stem(cls, run):
        if not run.custom_name:
            return f"bloch_project_{cls._session_run_timestamp(run)}"
        name = str(run.display_name).strip()
        if name.lower().endswith(".blochproj"):
            name = name[: -len(".blochproj")]
        # Keep user-facing names intact where possible while removing characters
        # that are unsafe in common filesystems or could create nested paths.
        name = re.sub(r'[<>:"/\\|?*\x00-\x1f]', "_", name).strip().strip(".")
        return name or f"bloch_project_{cls._session_run_timestamp(run)}"

    def _save_session_run_project(self, run, filename):
        save_project(filename, **self._session_run_project_arguments(run))

    def _session_run_project_arguments(self, run):
        """Snapshot export arguments on the GUI thread before background I/O."""
        return self._simulation_project_arguments(run.state, run.result)

    def _simulation_project_arguments(self, run_state, result):
        state = copy.deepcopy(run_state.get("project_state", {}))
        state["workspace_mode"] = "sequence"
        state["active_tab"] = self.sequence_simulation_tab_index
        state["sequence_controls"] = copy.deepcopy(
            run_state.get("sequence_controls", {})
        )
        state["receiver_noise"] = copy.deepcopy(run_state.get("receiver_noise", {}))
        state["spoiler_configuration"] = copy.deepcopy(
            run_state.get("spoiler_configuration", {})
        )
        state["reconstruction_view"] = copy.deepcopy(
            run_state.get("reconstruction_view", {})
        )
        state["sequence_view_name"] = run_state.get("sequence_view_name", "Signal")
        return {
            "state": state,
            "phantom": run_state.get("phantom"),
            "tx_field": run_state.get("tx_field"),
            "rx_field": run_state.get("rx_field"),
            "program": run_state.get("program"),
            "sequence_result": result,
        }

    def _prompt_session_project_export(self, runs):
        examples = [
            (self._session_run_export_stem(run), self._session_run_timestamp(run))
            for run in runs
        ]
        dialog = SimulationProjectExportDialog(
            self._get_export_directory(),
            examples,
            self,
            naming=getattr(self, "_simulation_export_naming", None),
            write_notebook=getattr(self, "_simulation_export_notebook", False),
        )
        if dialog.exec_() != dialog.Accepted:
            return None
        directory, naming = dialog.export_options()
        self._simulation_export_naming = naming
        self._simulation_export_notebook = dialog.write_notebook.isChecked()
        return directory, naming

    def _export_session_simulation_runs(self, runs):
        runs = tuple(runs)
        if not runs:
            return
        export_directory = self._get_export_directory()
        paths = []
        write_notebook = False
        if len(runs) == 1:
            default_path = export_directory / (
                f"{self._session_run_export_stem(runs[0])}.blochproj"
            )
            filename, _ = QFileDialog.getSaveFileName(
                self,
                "Export simulation as project",
                str(default_path),
                "Bloch projects (*.blochproj)",
            )
            if not filename:
                return
            if not filename.lower().endswith(".blochproj"):
                filename += ".blochproj"
            paths.append((runs[0], Path(filename)))
        else:
            options = self._prompt_session_project_export(runs)
            if options is None:
                return
            directory, naming = options
            write_notebook = getattr(self, "_simulation_export_notebook", False)
            try:
                directory = Path(directory).resolve()
                directory.mkdir(parents=True, exist_ok=True)
                namer = ProjectExportNamer(directory, naming)
                paths = [
                    (
                        run,
                        namer.next_path(
                            self._session_run_export_stem(run),
                            self._session_run_timestamp(run),
                        ),
                    )
                    for run in runs
                ]
            except (ValueError, OSError) as exc:
                QMessageBox.critical(self, "Export simulation projects", str(exc))
                return

        exported = []
        try:
            for run, path in paths:
                self._save_session_run_project(run, path)
                exported.append(path)
        except Exception as exc:
            QMessageBox.critical(
                self,
                "Export simulation projects",
                f"The selected simulations could not all be exported:\n{exc}",
            )
            return
        if self.project_explorer_dialog is not None:
            self.project_explorer_dialog.refresh()
        message = (
            f"Project saved: {exported[0].name}"
            if len(exported) == 1
            else f"{len(exported)} simulation projects saved to {exported[0].parent}"
        )
        if write_notebook:
            try:
                notebook = write_project_loader_notebook(exported[0].parent)
                message += f"; example notebook {notebook.name} written"
            except OSError as exc:
                message += f"; example notebook could not be written: {exc}"
        self.statusBar().showMessage(message, 7000)

    def _free_mode_section(self, group_box, key):
        """Wrap a Free Mode settings group so its title folds it away."""
        section = CollapsibleSection(
            group_box, settings=self.app_settings, key=f"free_mode/{key}"
        )
        self.free_mode_sections[key] = section
        return section

    def _fit_free_mode_left_panel(self):
        """Size the Free Mode column to its folded or unfolded sections."""
        panel = self.free_mode_left_panel
        panel.setMinimumHeight(0)
        panel.adjustSize()
        panel.setMinimumHeight(panel.sizeHint().height() + 32)

    MAIN_TAB_GROUPS = (
        ("setup", "Setup"),
        ("results", "Results"),
        ("analysis", "Analysis"),
    )

    def _install_main_tab_groups(self):
        """Sort the main tabs into groups and put the group bar beside them."""
        groups = {
            "setup": (
                self.sequence_simulation_tab_index,
                self.phantom_tab_index,
                self.b1_tab_index,
                self.b0_tab_index,
                self.receiver_noise_tab_index,
                self.rf_design_tab_index,
            ),
            "results": (
                self.simulation_explorer_tab_index,
                self.magnetization_tab_index,
                self.mag_3d_tab_index,
                self.signal_tab_index,
                self.spectrum_tab_index,
                self.spatial_tab_index,
                self.log_tab_index,
            ),
            "analysis": (
                self.spoiling_analysis_tab_index,
                self.psf_analysis_tab_index,
                self.kspace_tab_index,
                self.sequence_parameter_loop_tab_index,
                self.imaging_simulation_tab_index,
                self.parameter_sweep_tab_index,
                self.slice_explorer_tab_index,
            ),
        }
        self._main_tab_group_of = {
            index: group
            for group, indices in groups.items()
            for index in indices
            if index >= 0
        }
        self.main_tab_group_bar = SegmentedButtons(self.MAIN_TAB_GROUPS, size="large")
        self.main_tab_group_bar.setObjectName("main_tab_groups")
        # The group names sit a size above the tab names so the two levels
        # of navigation read as heading and sub-heading.
        group_font = QFont(self.tab_widget.tabBar().font())
        group_font.setPointSizeF(group_font.pointSizeF() + 1)
        for button in self.main_tab_group_bar.buttons.values():
            button.setFont(group_font)
        self.main_tab_group_bar.buttons["setup"].setToolTip(
            "Sequence, phantom, B1, receiver, and RF pulse settings."
        )
        self.main_tab_group_bar.buttons["results"].setToolTip(
            "Simulated magnetization, signals, spectra, and session runs."
        )
        self.main_tab_group_bar.buttons["analysis"].setToolTip(
            "Point-spread function, k-space, spoiling, sweeps, and loops."
        )
        self.main_tab_group_bar.current_changed.connect(self._select_main_tab_group)
        # The groups and the workspace selector get a row of their own above
        # the tabs, so neither shares the tab row with the tab names.
        self.main_header = QWidget()
        self.main_header.setObjectName("main_header")
        self.main_header_layout = QHBoxLayout(self.main_header)
        self.main_header_layout.setContentsMargins(0, 2, 0, 2)
        self.main_header_layout.setSpacing(6)
        self.main_header_layout.addWidget(self.main_tab_group_bar)
        self.main_header_layout.addStretch(1)
        self.workspace_caption = QLabel("Workspace")
        self.workspace_caption.setProperty("role", "caption")
        self.main_header_layout.addWidget(self.workspace_caption)
        tabs_layout = self.tab_widget.parentWidget().layout()
        tabs_layout.insertWidget(tabs_layout.indexOf(self.tab_widget), self.main_header)
        self.main_tab_group_bar.show()
        self._show_main_tab_group(
            self._main_tab_group_of.get(self.tab_widget.currentIndex(), "results")
        )
        self.tab_widget.currentChanged.connect(self._follow_main_tab_group)

    def main_tab_available(self, index: int) -> bool:
        """Whether a main tab belongs to the active workspace (in any group)."""
        if not 0 <= index < self.tab_widget.count():
            return False
        return self._main_tab_available.get(index, True)

    def _main_tab_group_tabs(self, group):
        return [
            index
            for index in range(self.tab_widget.count())
            if self._main_tab_group_of.get(index) == group
            and self.main_tab_available(index)
        ]

    def _apply_main_tab_visibility(self, index: int):
        group = self._main_tab_group_of.get(index)
        visible = self.main_tab_available(index) and (
            group is None
            or self._main_tab_group is None
            or group == self._main_tab_group
        )
        if hasattr(self.tab_widget, "setTabVisible"):
            self.tab_widget.setTabVisible(index, visible)
        else:
            self.tab_widget.tabBar().setTabVisible(index, visible)

    def _set_main_tab_visible(self, index: int, visible: bool):
        """Make a main tab available in the workspace; its group shows it."""
        if not 0 <= index < self.tab_widget.count():
            return
        self._main_tab_available[index] = bool(visible)
        self._apply_main_tab_visibility(index)
        self._sync_main_tab_group_bar()

    def _show_main_tab_group(self, group, current=None):
        """Show ``group``'s tabs, selecting ``current`` before hiding others.

        Selecting first keeps Qt from walking through neighbouring tabs (and
        building their lazy workspaces) as the current tab disappears.
        QTabWidget also makes a newly shown tab current while the current tab
        is hidden, so a hidden current tab of this group is shown first.
        """
        self._main_tab_group = group
        members = set(self._main_tab_group_tabs(group))
        hidden_current = self.tab_widget.currentIndex()
        for index in sorted(members, key=lambda index: index != hidden_current):
            self._apply_main_tab_visibility(index)
        if current is not None and self.tab_widget.currentIndex() != current:
            self.tab_widget.setCurrentIndex(current)
        for index in range(self.tab_widget.count()):
            if index not in members:
                self._apply_main_tab_visibility(index)
        self._sync_main_tab_group_bar()

    def _select_main_tab_group(self, group):
        """Open the group's last used tab, or its first one."""
        if group == self._main_tab_group:
            return
        tabs = self._main_tab_group_tabs(group)
        if not tabs:
            self._sync_main_tab_group_bar()
            return
        mode = getattr(self, "workspace_mode", "free")
        target = self._main_tab_group_memory.get((mode, group))
        if target not in tabs:
            target = tabs[0]
        self._show_main_tab_group(group, current=target)

    def _follow_main_tab_group(self, index: int):
        """Switch the group bar to the group of a tab opened from elsewhere."""
        group = self._main_tab_group_of.get(index)
        if group is None or not self.main_tab_available(index):
            return
        mode = getattr(self, "workspace_mode", "free")
        self._main_tab_group_memory[(mode, group)] = index
        if group != self._main_tab_group:
            self._show_main_tab_group(group)

    def _sync_main_tab_group_bar(self):
        bar = getattr(self, "main_tab_group_bar", None)
        if bar is None:
            return
        for group, button in bar.buttons.items():
            button.setEnabled(bool(self._main_tab_group_tabs(group)))
        bar.set_current(self._main_tab_group)

    def _workspace_selector_changed(self, _index: int):
        """Queue a workspace change after the native combo popup has closed."""
        self._request_workspace_mode(str(self.workspace_mode_selector.currentData()))

    def _place_workspace_switch(self):
        """Keep the selector in the header row above the main tabs.

        Sharing the row with the group bar removes the otherwise empty
        application-header row.
        """
        if not hasattr(self, "workspace_switch") or not hasattr(self, "main_header"):
            return
        if self.workspace_switch.parentWidget() is not self.main_header:
            self.workspace_header_layout.removeWidget(self.workspace_switch)
            self.main_header_layout.addWidget(self.workspace_switch)
        # Reparenting a visible widget hides it; show it explicitly.
        self.workspace_switch.show()
        self.workspace_header.setVisible(False)

    def _request_workspace_mode(self, mode: str):
        """Coalesce workspace requests and execute them outside input handlers."""
        mode = str(mode).lower()
        if mode not in {"free", "sequence"}:
            return
        self._pending_workspace_mode = mode
        self._workspace_switch_timer.start()

    def _apply_pending_workspace_mode(self):
        """Apply a queued workspace request after releasing transient input state."""
        mode = self._pending_workspace_mode
        self._pending_workspace_mode = None
        if mode is None:
            return
        self._release_workspace_input_state()
        self.set_workspace_mode(mode)

    def _release_workspace_input_state(self):
        """Release native popup/focus grabs before changing OpenGL ancestors."""
        if hasattr(self, "workspace_mode_selector"):
            self.workspace_mode_selector.hidePopup()
            self.workspace_mode_selector.clearFocus()
        mouse_grabber = QWidget.mouseGrabber()
        if mouse_grabber is not None:
            try:
                mouse_grabber.releaseMouse()
            except RuntimeError:
                pass
        keyboard_grabber = QWidget.keyboardGrabber()
        if keyboard_grabber is not None:
            try:
                keyboard_grabber.releaseKeyboard()
            except RuntimeError:
                pass

    def set_workspace_mode(self, mode: str):
        """Switch between single-spin tools and the focused sequence workspace."""
        mode = str(mode).lower()
        if mode not in {"free", "sequence"}:
            raise ValueError("workspace mode must be 'free' or 'sequence'")
        if not hasattr(self, "tab_widget"):
            return

        sequence_mode = mode == "sequence"
        previous_mode = getattr(self, "workspace_mode", None)
        if previous_mode == mode:
            if hasattr(self, "workspace_mode_selector"):
                selector_index = self.workspace_mode_selector.findData(mode)
                blocked = self.workspace_mode_selector.blockSignals(True)
                self.workspace_mode_selector.setCurrentIndex(selector_index)
                self.workspace_mode_selector.blockSignals(blocked)
            if hasattr(self, "free_workspace_action"):
                self.free_workspace_action.setChecked(not sequence_mode)
                self.sequence_workspace_action.setChecked(sequence_mode)
            return
        if sequence_mode and previous_mode != "sequence":
            if self.isVisible():
                self._free_workspace_geometry = self.geometry()
            current = self.tab_widget.currentIndex()
            if current not in {
                self.sequence_simulation_tab_index,
                self.phantom_tab_index,
                self.b1_tab_index,
                self.b0_tab_index,
                self.receiver_noise_tab_index,
                self.spoiling_analysis_tab_index,
                self.psf_analysis_tab_index,
                self.kspace_tab_index,
                self.simulation_explorer_tab_index,
                self.sequence_parameter_loop_tab_index,
            }:
                self._free_mode_tab_index = current

            # A hidden animation would continue waking the event loop and
            # updating the OpenGL buffers during the workspace transition.
            # Pause it at the current frame; the user can resume after returning.
            self.live_mode.set_active(False)
            if self.anim_timer.isActive():
                self.anim_timer.stop()
                self._last_render_wall = None
                self._sync_play_toggle(False)

        self.workspace_mode = mode
        self._place_workspace_switch()
        self.free_mode_left_container.setVisible(not sequence_mode)
        self.free_mode_playback_header.setVisible(
            not sequence_mode and self._free_mode_playback_shown
        )
        self.status_run_bar.setVisible(not sequence_mode)

        if sequence_mode:
            # Sequence Simulation is hidden in Free Mode. Reveal and select it
            # before hiding the Free Mode tabs to avoid re-entrant tab changes.
            self._main_tab_group = "setup"
            self._set_main_tab_visible(self.sequence_simulation_tab_index, True)
            # Select the one tab that remains active before hiding the Free Mode
            # tabs. Otherwise Qt successively selects every next visible tab as
            # the current one disappears. Besides producing re-entrant tab
            # changes, that needlessly refreshes the Spectrum and Spatial plots
            # and can make repeated workspace switches appear to freeze.
            self.main_splitter.setSizes([0, max(1, self.width())])
            self.tab_widget.setCurrentIndex(self.sequence_simulation_tab_index)
            allowed_sequence_tabs = {
                self.sequence_simulation_tab_index,
                self.phantom_tab_index,
                self.b1_tab_index,
                self.b0_tab_index,
                self.receiver_noise_tab_index,
                self.psf_analysis_tab_index,
                self.kspace_tab_index,
                self.simulation_explorer_tab_index,
            }
            if self.sequence_parameter_loop_tab_opened:
                allowed_sequence_tabs.add(self.sequence_parameter_loop_tab_index)
            if self._spoiling_analysis_tab_wanted():
                allowed_sequence_tabs.add(self.spoiling_analysis_tab_index)
            for index in range(self.tab_widget.count()):
                self._set_main_tab_visible(index, index in allowed_sequence_tabs)
            sequence_widget = getattr(self, "sequence_simulation_widget", None)
            if sequence_widget is not None:
                sequence_widget.activate_focused_workspace_layout()
        else:
            # Reveal Free Mode tabs first, then leave the focused Sequence
            # Mode workspaces hidden. Selecting the restored tab before hiding
            # either current tab prevents re-entrant workspace activation.
            restore_index = getattr(self, "_free_mode_tab_index", 1)
            if not 0 <= restore_index < self.tab_widget.count():
                restore_index = self.magnetization_tab_index
            if (
                sys.platform == "darwin"
                and previous_mode == "sequence"
                and restore_index == self.mag_3d_tab_index
            ):
                # Re-entering a QOpenGLWidget from the same combo-box event can
                # block Cocoa's input queue until the application is reactivated.
                # Return to the regular plot page; 3D remains one click away once
                # the workspace transition is fully complete.
                restore_index = self.magnetization_tab_index
                self._free_mode_tab_index = restore_index
            self._main_tab_group = self._main_tab_group_of.get(restore_index, "results")
            for index in range(self.tab_widget.count()):
                if index not in {
                    self.sequence_simulation_tab_index,
                    self.phantom_tab_index,
                    self.b1_tab_index,
                    self.b0_tab_index,
                    self.receiver_noise_tab_index,
                    self.spoiling_analysis_tab_index,
                    self.psf_analysis_tab_index,
                    self.kspace_tab_index,
                    self.simulation_explorer_tab_index,
                    self.sequence_parameter_loop_tab_index,
                }:
                    self._set_main_tab_visible(index, True)
            self.main_splitter.setSizes([420, max(1, self.width() - 420)])
            self.tab_widget.setCurrentIndex(restore_index)
            self._set_main_tab_visible(self.sequence_simulation_tab_index, False)
            self._set_main_tab_visible(self.phantom_tab_index, False)
            self._set_main_tab_visible(self.b1_tab_index, False)
            self._set_main_tab_visible(self.b0_tab_index, False)
            self._set_main_tab_visible(self.receiver_noise_tab_index, False)
            self._set_main_tab_visible(self.spoiling_analysis_tab_index, False)
            self._set_main_tab_visible(self.psf_analysis_tab_index, False)
            self._set_main_tab_visible(self.kspace_tab_index, False)
            self._set_main_tab_visible(self.simulation_explorer_tab_index, False)
            self._set_main_tab_visible(self.sequence_parameter_loop_tab_index, False)
            free_geometry = getattr(self, "_free_workspace_geometry", None)
            if previous_mode == "sequence" and free_geometry is not None:
                # Opening the much larger focused workspace must not permanently
                # resize the compact Free Mode window.
                self.setGeometry(free_geometry)

        self._sync_main_tab_group_bar()
        if hasattr(self, "workspace_mode_selector"):
            index = self.workspace_mode_selector.findData(mode)
            blocked = self.workspace_mode_selector.blockSignals(True)
            self.workspace_mode_selector.setCurrentIndex(index)
            self.workspace_mode_selector.blockSignals(blocked)
        if hasattr(self, "free_workspace_action"):
            self.free_workspace_action.setChecked(not sequence_mode)
            self.sequence_workspace_action.setChecked(sequence_mode)
        self.statusBar().showMessage(
            "Sequence workspace" if sequence_mode else "Free simulation workspace"
        )

    def _load_memory_policy(self) -> MemoryPolicy:
        """Load the persistent simulation-memory policy."""
        try:
            mode = str(self.app_settings.value("memory/mode", "automatic"))
            reserve_gib = float(self.app_settings.value("memory/reserve_gib", 2.0))
            limit_gib = float(self.app_settings.value("memory/limit_gib", 8.0))
            return MemoryPolicy(
                mode=mode,
                reserve_bytes=int(reserve_gib * 1024**3),
                limit_bytes=int(limit_gib * 1024**3),
            )
        except (TypeError, ValueError):
            return MemoryPolicy()

    def _load_animation_memory_budget_mib(self) -> float:
        """Load the configurable temporary RAM cap for animation replay."""
        try:
            value = float(self.app_settings.value("memory/animation_replay_mib", 512.0))
        except (TypeError, ValueError):
            return 512.0
        return value if 16.0 <= value <= 1024.0 * 1024.0 else 512.0

    def _load_tooltips_enabled(self) -> bool:
        """Return whether explanatory tooltips are enabled."""
        return bool(
            self.app_settings.value("interface/tooltips_enabled", True, type=bool)
        )

    def _load_scanner_parameters(self):
        """Load the persistent scanner hardware limits and timing profile."""
        return load_scanner_parameters(self.app_settings)

    def _load_sequence_kernel(self) -> str:
        """Load the persistent event-based sequence kernel selection."""
        return load_kernel_settings(self.app_settings)[0]

    def _load_dynamic_sequence_kernel(self) -> str:
        """Load the persistent dynamic two-pool kernel selection."""
        return load_kernel_settings(self.app_settings)[1]

    def _load_sequence_spoiler_mode(self) -> str:
        """Load ideal-crusher or physical gradient-waveform spoiling."""
        mode = str(self.app_settings.value("sequence/spoiler_mode", "ideal"))
        return mode if mode in {"ideal", "gradient"} else "ideal"

    def _load_subvoxel_spin_counts(self):
        """Load persistent X/Y/Z intravoxel spin counts."""
        defaults = (1, 1, 9)
        counts = []
        for axis, default in zip("xyz", defaults):
            try:
                value = int(
                    self.app_settings.value(f"sequence/subvoxel_spins_{axis}", default)
                )
            except (TypeError, ValueError):
                value = default
            counts.append(value if 1 <= value <= 128 else default)
        return tuple(counts)

    def _load_subvoxel_sampling_method(self) -> str:
        """Load the deterministic intravoxel sampling rule."""
        method = str(
            self.app_settings.value("sequence/subvoxel_sampling_method", "midpoint")
        )
        return method if method in {"midpoint", "stratified"} else "midpoint"

    def _load_sequence_timestep_preset(self) -> str:
        """Load the persistent RF-active sequence time-step preset."""
        preset = str(
            self.app_settings.value(
                "sequence/timestep_preset", DEFAULT_SEQUENCE_TIMESTEP_PRESET
            )
        )
        presets = {key for _, key, _ in SEQUENCE_TIMESTEP_PRESETS}
        return preset if preset in presets else DEFAULT_SEQUENCE_TIMESTEP_PRESET

    def _load_sequence_timestep_us(self) -> float:
        """Resolve the configured RF-active sequence time step in microseconds."""
        preset = self._load_sequence_timestep_preset()
        preset_values = {
            key: value
            for _, key, value in SEQUENCE_TIMESTEP_PRESETS
            if value is not None
        }
        if preset in preset_values:
            return preset_values[preset]
        try:
            value = float(
                self.app_settings.value(
                    "sequence/timestep_us", DEFAULT_SEQUENCE_TIMESTEP_US
                )
            )
        except (TypeError, ValueError):
            return DEFAULT_SEQUENCE_TIMESTEP_US
        return value if 0.1 <= value <= 1000.0 else DEFAULT_SEQUENCE_TIMESTEP_US

    def _load_thread_mode(self) -> str:
        mode = str(self.app_settings.value("simulation/thread_mode", "automatic"))
        return mode if mode in {"automatic", "manual"} else "automatic"

    def _load_manual_thread_count(self) -> int:
        try:
            count = int(self.app_settings.value("simulation/manual_threads", 4))
        except (TypeError, ValueError):
            return 4
        return max(1, count)

    def _load_configured_num_threads(self):
        """Return None for automatic selection or the configured manual count."""
        if self._load_thread_mode() == "automatic":
            return None
        return self._load_manual_thread_count()

    def _set_tooltips_enabled(self, enabled: bool):
        """Apply tooltip visibility without discarding their explanatory text."""
        for widget, tooltip in getattr(self, "_tooltip_registry", []):
            widget.setToolTip(tooltip if enabled else "")
        for index, tooltip in getattr(self, "_tab_tooltip_registry", []):
            if 0 <= index < self.tab_widget.count():
                self.tab_widget.setTabToolTip(index, tooltip if enabled else "")

    def _load_interface_style(self) -> str:
        """Load the persistent application-wide appearance."""
        return normalize_interface_style(
            self.app_settings.value("interface/style", INTERFACE_STYLE_DEFAULT)
        )

    def _load_accent_color(self) -> str:
        """Load the persistent accent colour (``""`` keeps the theme's own)."""
        return normalize_accent(self.app_settings.value("interface/accent_color", ""))

    def _load_sequence_section_titles_bold(self) -> bool:
        """Load the application-wide sequence section-heading preference."""
        return bool(
            self.app_settings.value(
                "interface/bold_sequence_section_titles", True, type=bool
            )
        )

    def show_settings(self, initial_tab: str = "general"):
        """Show and persist application, simulation and scanner settings."""
        previous_scanner_parameters = self._load_scanner_parameters()
        previous_spin_grid = (
            self._load_subvoxel_sampling_method(),
            self._load_subvoxel_spin_counts(),
        )
        previous_workspace_defaults = WorkspaceDefaults.from_settings(self.app_settings)
        previous_interface_style = self._load_interface_style()
        previous_accent_color = self._load_accent_color()
        previous_sequence_section_titles_bold = (
            self._load_sequence_section_titles_bold()
        )
        loaded_pulseq_recommendation = None
        sequence_widget = getattr(self, "sequence_simulation_widget", None)
        recommendation_provider = getattr(
            sequence_widget, "loaded_pulseq_spoiler_recommendation", None
        )
        if callable(recommendation_provider):
            candidate = recommendation_provider()
            if isinstance(candidate, dict):
                loaded_pulseq_recommendation = candidate
        dialog = SettingsDialog(
            policy=self._load_memory_policy(),
            export_directory=self._get_export_directory(),
            tooltips_enabled=self._load_tooltips_enabled(),
            parent=self,
            initial_tab=initial_tab,
            sequence_live_progress_enabled=self.app_settings.value(
                "sequence/live_progress_enabled", True, type=bool
            ),
            sequence_kernel=self._load_sequence_kernel(),
            dynamic_sequence_kernel=self._load_dynamic_sequence_kernel(),
            sequence_timestep_preset=self._load_sequence_timestep_preset(),
            sequence_timestep_us=self._load_sequence_timestep_us(),
            sequence_spoiler_mode=self._load_sequence_spoiler_mode(),
            subvoxel_spin_counts=self._load_subvoxel_spin_counts(),
            subvoxel_sampling_method=self._load_subvoxel_sampling_method(),
            loaded_pulseq_recommendation=loaded_pulseq_recommendation,
            thread_mode=self._load_thread_mode(),
            manual_thread_count=self._load_manual_thread_count(),
            animation_memory_budget_mib=self._load_animation_memory_budget_mib(),
            detected_thread_count=resolve_num_threads(None),
            scanner_parameters=previous_scanner_parameters,
            scanner_profiles=load_scanner_profiles(self.app_settings),
            workspace_defaults=previous_workspace_defaults,
            interface_style=previous_interface_style,
            accent_color=previous_accent_color,
            signal_unit=self.app_settings.value("sequence/signal_unit", "physical"),
            sequence_section_titles_bold=previous_sequence_section_titles_bold,
            sequence_timing_visible=self.app_settings.value(
                "interface/show_sequence_timing_row", False, type=bool
            ),
            color_accents=self._load_color_accents(),
        )
        if dialog.exec_() != QDialog.Accepted:
            return

        export_directory = dialog.get_export_directory()
        try:
            export_directory.mkdir(parents=True, exist_ok=True)
        except OSError as exc:
            QMessageBox.warning(
                self,
                "Invalid Export Directory",
                f"The selected export directory cannot be created or written:\n{exc}",
            )
            return

        policy = dialog.get_policy()
        self.app_settings.setValue("memory/mode", policy.mode)
        self.app_settings.setValue("memory/reserve_gib", policy.reserve_bytes / 1024**3)
        self.app_settings.setValue("memory/limit_gib", policy.limit_bytes / 1024**3)
        animation_memory_budget_bytes = dialog.animation_memory_budget_bytes()
        self.app_settings.setValue(
            "memory/animation_replay_mib",
            animation_memory_budget_bytes / 1024**2,
        )
        self.app_settings.setValue(
            "general/export_directory", str(export_directory.resolve())
        )
        tooltips_enabled = dialog.tooltips_enabled()
        self.app_settings.setValue("interface/tooltips_enabled", tooltips_enabled)
        interface_style = normalize_interface_style(dialog.interface_style())
        self.app_settings.setValue("interface/style", interface_style)
        accent_color = normalize_accent(dialog.accent_color())
        self.app_settings.setValue("interface/accent_color", accent_color)
        signal_unit = normalize_signal_unit(dialog.signal_unit())
        self.app_settings.setValue("sequence/signal_unit", signal_unit)
        sequence_section_titles_bold = bool(dialog.sequence_section_titles_bold())
        self.app_settings.setValue(
            "interface/bold_sequence_section_titles", sequence_section_titles_bold
        )
        color_accents = bool(dialog.color_accents())
        self.app_settings.setValue("interface/color_accents", color_accents)
        live_progress_enabled = dialog.sequence_live_progress_enabled()
        sequence_timing_visible = bool(dialog.sequence_timing_visible())
        self.app_settings.setValue(
            "interface/show_sequence_timing_row", sequence_timing_visible
        )
        self.app_settings.setValue(
            "sequence/live_progress_enabled", live_progress_enabled
        )
        sequence_kernel = dialog.sequence_kernel()
        dynamic_sequence_kernel = dialog.dynamic_sequence_kernel()
        save_kernel_settings(
            self.app_settings, sequence_kernel, dynamic_sequence_kernel
        )
        timestep_preset = dialog.sequence_timestep_preset()
        timestep_us = dialog.sequence_timestep_us()
        self.app_settings.setValue("sequence/timestep_preset", timestep_preset)
        self.app_settings.setValue("sequence/timestep_us", timestep_us)
        spoiler_mode = dialog.sequence_spoiler_mode()
        subvoxel_spin_counts = dialog.subvoxel_spin_counts()
        subvoxel_sampling_method = dialog.subvoxel_sampling_method()
        self.app_settings.setValue("sequence/spoiler_mode", spoiler_mode)
        self.app_settings.setValue(
            "sequence/subvoxel_sampling_method", subvoxel_sampling_method
        )
        for axis, count in zip("xyz", subvoxel_spin_counts):
            self.app_settings.setValue(f"sequence/subvoxel_spins_{axis}", int(count))
        thread_mode = dialog.thread_mode()
        manual_thread_count = dialog.manual_thread_count()
        self.app_settings.setValue("simulation/thread_mode", thread_mode)
        self.app_settings.setValue("simulation/manual_threads", manual_thread_count)
        scanner_parameters = dialog.scanner_parameters()
        scanner_parameters_changed = scanner_parameters != previous_scanner_parameters
        save_scanner_parameters(self.app_settings, scanner_parameters)
        save_scanner_profiles(self.app_settings, dialog.scanner_profiles())
        workspace_defaults = dialog.workspace_defaults()
        workspace_defaults_changed = workspace_defaults != previous_workspace_defaults
        workspace_defaults.save(self.app_settings)
        if workspace_defaults_changed:
            self._synchronize_workspace_field_strength(
                workspace_defaults.field_strength_t
            )
            self._synchronize_workspace_nucleus(workspace_defaults.phantom_nucleus)
        self.app_settings.sync()
        # Without a sequence widget the persisted mode decides the tab.
        self._update_spoiling_analysis_tab_visibility()
        if (
            interface_style != previous_interface_style
            or accent_color != previous_accent_color
            or interface_style == INTERFACE_STYLE_MATCH_SYSTEM
        ):
            _apply_platform_style(
                QApplication.instance(),
                style_mode=interface_style,
                system_style_name=self._system_style_name,
                accent=accent_color,
            )
        set_default_memory_policy(policy)
        self._set_tooltips_enabled(tooltips_enabled)
        self._apply_color_accents(color_accents)
        if sequence_widget is not None:
            sequence_widget.set_color_accents(color_accents)
            sequence_widget.set_signal_unit(signal_unit)
            sequence_widget.set_sequence_section_titles_bold(
                sequence_section_titles_bold
            )
            sequence_widget.set_live_preview_enabled(live_progress_enabled)
            sequence_widget.set_sequence_timing_visible(sequence_timing_visible)
            sequence_widget.set_sequence_kernel(sequence_kernel)
            sequence_widget.set_dynamic_sequence_kernel(dynamic_sequence_kernel)
            sequence_widget.set_sequence_timestep_us(timestep_us)
            # A grid chosen by hand in Settings switches auto adjust off.
            grid_changed = (
                subvoxel_sampling_method,
                tuple(int(count) for count in subvoxel_spin_counts),
            ) != previous_spin_grid
            if grid_changed and spoiler_mode == "gradient":
                self.app_settings.setValue("sequence/subvoxel_auto_adjust", False)
                self.app_settings.sync()
            sequence_widget.set_spoiler_configuration(
                spoiler_mode,
                subvoxel_spin_counts,
                subvoxel_sampling_method,
                auto_adjust=(
                    False if grid_changed and spoiler_mode == "gradient" else None
                ),
            )
            sequence_widget.set_thread_configuration(thread_mode, manual_thread_count)
            sequence_widget.set_animation_memory_budget_bytes(
                animation_memory_budget_bytes
            )
            if scanner_parameters_changed:
                sequence_widget.set_scanner_parameters(scanner_parameters)
            if workspace_defaults_changed:
                sequence_widget.set_workspace_defaults(workspace_defaults)
        phantom_widget = getattr(self, "phantom_widget", None)
        if phantom_widget is not None and workspace_defaults_changed:
            phantom_widget.phantom_creator.set_workspace_defaults(workspace_defaults)
        self.simulator.sequence_kernel = sequence_kernel
        self.simulator.dynamic_sequence_kernel = dynamic_sequence_kernel
        self.simulator.num_threads = resolve_num_threads(
            None if thread_mode == "automatic" else manual_thread_count
        )
        self.statusBar().showMessage("Settings updated", 5000)

    def show_memory_settings(self):
        """Open the memory tab from RAM warnings and legacy call sites."""
        self.show_settings(initial_tab="memory")

    def _sync_preview_checkboxes(self, checked: bool):
        """Keep preview checkboxes in sync between footer and status bar."""
        if getattr(self, "_syncing_preview", False):
            return
        self._syncing_preview = True
        try:
            if (
                hasattr(self, "preview_checkbox")
                and self.preview_checkbox.isChecked() != checked
            ):
                self.preview_checkbox.setChecked(checked)
            if (
                hasattr(self, "status_preview_checkbox")
                and self.status_preview_checkbox.isChecked() != checked
            ):
                self.status_preview_checkbox.setChecked(checked)
            if (
                hasattr(self, "toolbar_preview_action")
                and self.toolbar_preview_action.isChecked() != checked
            ):
                was_blocked = self.toolbar_preview_action.blockSignals(True)
                self.toolbar_preview_action.setChecked(checked)
                self.toolbar_preview_action.blockSignals(was_blocked)
        finally:
            self._syncing_preview = False

    def _build_status_run_bar(self):
        """Add always-visible run controls to the status bar."""
        bar = QWidget()
        layout = QHBoxLayout()
        layout.setContentsMargins(4, 0, 4, 0)
        layout.setSpacing(8)

        self.status_run_button = QPushButton("Run Simulation")
        self.status_run_button.setObjectName("run_btn")
        self.status_run_button.setToolTip(
            "Run the Free Mode simulation ("
            + QKeySequence("Ctrl+R").toString(QKeySequence.NativeText)
            + ")"
        )
        self.status_run_button.clicked.connect(self.run_simulation)
        self.status_run_button.setSizePolicy(QSizePolicy.Fixed, QSizePolicy.Fixed)
        layout.addWidget(self.status_run_button)

        self.status_cancel_button = QPushButton("Cancel")
        self.status_cancel_button.setObjectName("cancel_btn")
        self.status_cancel_button.clicked.connect(self.cancel_simulation)
        self.status_cancel_button.setEnabled(False)
        self.status_cancel_button.setSizePolicy(QSizePolicy.Fixed, QSizePolicy.Fixed)
        layout.addWidget(self.status_cancel_button)

        self.status_preview_checkbox = QCheckBox("Preview")
        initial_preview = False
        if hasattr(self, "preview_checkbox"):
            initial_preview = self.preview_checkbox.isChecked()
        self.status_preview_checkbox.setChecked(initial_preview)
        self.status_preview_checkbox.toggled.connect(
            lambda val: self._sync_preview_checkboxes(val)
        )
        layout.addWidget(self.status_preview_checkbox)

        self.status_progress = QProgressBar()
        self.status_progress.setFixedWidth(180)
        initial_progress = 0
        if hasattr(self, "progress_bar"):
            initial_progress = self.progress_bar.value()
        self.status_progress.setValue(initial_progress)
        self.status_progress_accent = ProgressAccent(self.status_progress, False)
        layout.addWidget(self.status_progress)

        layout.addStretch()
        self.status_export_button = QPushButton("Export Results")
        self.status_export_button.setObjectName("status_export_btn")
        self.status_export_button.clicked.connect(self.export_results)
        self.status_export_button.setSizePolicy(QSizePolicy.Fixed, QSizePolicy.Fixed)
        layout.addWidget(self.status_export_button)

        bar.setLayout(layout)
        self.statusBar().addPermanentWidget(bar, 1)
        self.status_run_bar = bar
        self._apply_color_accents(self._load_color_accents())

    def _load_color_accents(self) -> bool:
        """Load the green-run-button and tinted-progress preference."""
        return bool(self.app_settings.value("interface/color_accents", True, type=bool))

    def _apply_color_accents(self, enabled: bool):
        """Apply colour accents to the Free Mode run controls."""
        self.status_run_button.setStyleSheet(RUN_BUTTON_ACCENT_STYLE if enabled else "")
        self.status_progress_accent.set_enabled(enabled)

    def _confirm_adiabatic_free_mode_run(self) -> bool:
        """Validate direct AHP/AFP amplitude without forcing a global 10 ns raster."""
        if getattr(self, "workspace_mode", "free") != "free":
            return True
        if not self.rf_designer.is_adiabatic_passage():
            return True

        pulse_name = self.rf_designer.pulse_type.currentText()
        b1_amplitude_g = self.rf_designer.b1_amplitude.value()
        if b1_amplitude_g <= 0.0:
            QMessageBox.warning(
                self,
                "Adiabatic pulse needs a B1 amplitude",
                f"{pulse_name} does not use the Flip Angle setting. Set "
                "B1 Amplitude directly to a value above 0 G before running.\n\n"
                "Adaptive AHP/AFP integration is available for Free Induction Decay.",
            )
            self.rf_designer.b1_amplitude.setFocus()
            return False

        return True

    def _release_free_simulation_result(self):
        """Release the previous Free Mode run before budgeting its replacement."""
        self.live_mode.set_active(False)
        self.anim_timer.stop()
        self._sync_play_toggle(False)
        self.time_control.setEnabled(False)
        self.time_control.set_time_range(None)
        self.mag_3d.set_preview_data(None, None, None, None)
        self._invalidate_plot_caches()
        for plot in (
            self.mxy_plot,
            self.mz_plot,
            self.signal_plot,
            self.spectrum_plot,
            self.spatial_mxy_plot,
            self.spatial_mz_plot,
        ):
            self._safe_clear_plot(plot)
        for name in (
            "mxy_heatmap_item",
            "mz_heatmap_item",
            "signal_heatmap_item",
            "spectrum_heatmap_item",
            "spatial_heatmap_mxy_item",
            "spatial_heatmap_mz_item",
        ):
            getattr(self, name).clear()
        for name in (
            "last_result",
            "last_time",
            "last_b1",
            "last_gradients",
            "last_waveform_time",
            "anim_data",
            "anim_position_means",
            "anim_net",
            "anim_time",
            "anim_vectors_full",
            "anim_b1",
            "anim_gradients",
            "playback_indices",
            "playback_time",
            "playback_time_ms",
            "spatial_mx_time_series",
            "spatial_my_time_series",
            "spatial_mz_time_series",
            "_last_spatial_export",
            "_last_spectrum_export",
            "_last_export_parameters",
        ):
            setattr(self, name, None)
        self.simulator.last_result = None
        self.simulation_thread = None

    def _run_active_workspace(self):
        """Run the simulation of the visible workspace, if it can run now."""
        if self.workspace_mode == "sequence":
            widget = getattr(self, "sequence_simulation_widget", None)
            button = getattr(widget, "run_button", None)
        else:
            button = getattr(self, "status_run_button", None)
        if button is not None and button.isEnabled() and button.isVisible():
            button.click()

    def run_simulation(self):
        """Run the Bloch simulation."""
        if not self._confirm_adiabatic_free_mode_run():
            return
        if self.simulation_thread is not None and self.simulation_thread.isRunning():
            return

        self._release_free_simulation_result()

        self.statusBar().showMessage("Running simulation...")
        self.simulate_button.setEnabled(False)
        self.cancel_button.setEnabled(True)
        if hasattr(self, "status_run_button"):
            self.status_run_button.setEnabled(False)
        if hasattr(self, "status_cancel_button"):
            self.status_cancel_button.setEnabled(True)
        if hasattr(self, "toolbar_run_action"):
            self.toolbar_run_action.setEnabled(False)
        if hasattr(self, "toolbar_cancel_action"):
            self.toolbar_cancel_action.setEnabled(True)
        self.progress_bar.setValue(0)
        if hasattr(self, "status_progress"):
            self.status_progress.setValue(0)
        if hasattr(self, "toolbar_progress"):
            self.toolbar_progress.setValue(0)
        if hasattr(self, "status_preview_checkbox"):
            self._sync_preview_checkboxes(self.status_preview_checkbox.isChecked())

        self.log_message("Starting simulation...")

        tissue = self.tissue_widget.get_parameters()
        dt_s = max(self.time_step_spin.value(), 0.01) * 1e-6
        adaptive_rf = (
            self.adaptive_rf_checkbox.isChecked()
            and self.rf_designer.is_adiabatic_passage()
            and self.sequence_designer.sequence_type.currentText()
            == "Free Induction Decay"
        )
        if adaptive_rf:
            # Input waveform accuracy is separate from solver step accuracy.
            dt_s = min(dt_s, 0.1e-6)
            self.rf_designer.set_time_step(dt_s)
        pulse = self.rf_designer.get_pulse()
        try:
            sequence_tuple = self.sequence_designer.compile_sequence(
                custom_pulse=pulse, dt=dt_s, log_info=True
            )
        except (SimulationMemoryError, ValueError) as exc:
            self.on_simulation_error(str(exc))
            return

        b1_arr, gradients_arr, time_arr = sequence_tuple
        if not self._sweep_mode:
            self.sequence_designer._render_sequence_diagram(
                b1_arr, gradients_arr, time_arr
            )
        self.last_b1 = np.asarray(b1_arr)
        self.last_gradients = np.asarray(gradients_arr)
        self.last_time = np.asarray(time_arr)
        self.last_waveform_time = self.last_time
        b1_abs = np.abs(self.last_b1)
        thr = b1_abs.max() * 1e-3 if b1_abs.size else 0.0
        mask = b1_abs > thr
        if mask.any():
            idx = np.where(mask)[0]
            self.last_pulse_range = (self.last_time[idx[0]], self.last_time[idx[-1]])
        else:
            self.last_pulse_range = None

        positions = self._build_position_grid()
        npos = positions.shape[0]
        position_counts, _ = self._position_counts_and_spans_mm()

        frequencies = self._build_frequency_axis()
        nfreq = frequencies.size
        mode = 2 if self.mode_combo.currentText() == "Time-resolved" else 0

        preview_on = self.preview_checkbox.isChecked() or (
            hasattr(self, "status_preview_checkbox")
            and self.status_preview_checkbox.isChecked()
        )
        if preview_on:
            freq_stride = max(1, int(np.ceil(nfreq / 16)))
            positions = self._preview_positions(positions, position_counts)
            npos = positions.shape[0]
            position_counts = [
                len(range(0, n, stride))
                for n, stride in zip(
                    position_counts, self._preview_strides(position_counts)
                )
            ]
            if freq_stride > 1:
                frequencies = frequencies[::freq_stride]
                nfreq = frequencies.shape[0]
            mode = 0
            dt_s *= 4

        m0 = self.tissue_widget.get_initial_mz()
        self.initial_mz = abs(m0) if np.isfinite(m0) else 1.0
        # The simulator expands this scalar only after its RAM preflight passes.
        m_init = m0
        self.mag_3d.set_length_scale(self.initial_mz)

        self.last_positions = positions
        self.last_frequencies = frequencies
        rf_carrier_offset = float(self.rf_designer.freq_offset.value())
        self.last_effective_frequencies = frequencies - rf_carrier_offset

        # Freeze export metadata at run start. Exporting must describe the
        # completed simulation, even if controls are edited afterwards. The
        # overrides record preview-mode reductions and its coarser effective
        # time step rather than the pre-preview UI requests.
        run_metadata = self._collect_all_parameters()
        run_simulation = run_metadata["simulation"]
        run_simulation.update(
            {
                "mode": "time-resolved" if mode == 2 else "endpoint",
                "time_step_us": dt_s * 1e6,
                "num_positions": int(positions.shape[0]),
                "position_counts": list(position_counts),
                "num_frequencies": int(frequencies.size),
                "position_axis": np.array(positions, copy=True),
                "frequency_axis": np.array(frequencies, copy=True),
                "effective_frequency_axis": np.array(
                    self.last_effective_frequencies, copy=True
                ),
                "rf_carrier_offset_hz": rf_carrier_offset,
                "preview_mode": bool(preview_on),
                "field_strength_t": self._workspace_field_strength_t,
                "nucleus": self._workspace_nucleus,
                "adaptive_rf": adaptive_rf,
                "output_step_us": self.output_step_spin.value(),
            }
        )
        self._pending_export_parameters = run_metadata

        self.simulation_thread = SimulationThread(
            self.simulator,
            sequence_tuple,
            tissue,
            positions,
            frequencies,
            mode,
            dt=dt_s,
            m_init=m_init,
            rf_carrier_offset=rf_carrier_offset,
            output_step_s=self.output_step_spin.value() * 1e-6 or None,
            adaptive_rf=adaptive_rf,
        )
        self.simulation_thread.finished.connect(self.on_simulation_finished)
        self.simulation_thread.cancelled.connect(self.on_simulation_cancelled)
        self.simulation_thread.error.connect(self.on_simulation_error)
        self.simulation_thread.progress.connect(self.progress_bar.setValue)
        if hasattr(self, "status_progress"):
            self.simulation_thread.progress.connect(self.status_progress.setValue)
        self.simulation_thread.start()

    def cancel_simulation(self):
        """Request cancellation of the current simulation."""
        thread = getattr(self, "simulation_thread", None)
        if thread is not None and thread.isRunning():
            thread.request_cancel()
            self.statusBar().showMessage("Cancellation requested...")
        if hasattr(self, "status_cancel_button"):
            self.status_cancel_button.setEnabled(False)

    def on_simulation_finished(self, result):
        """Handle simulation completion."""
        if self._pending_export_parameters is not None:
            self._last_export_parameters = self._pending_export_parameters
        self._pending_export_parameters = None
        self.statusBar().showMessage("Simulation complete")
        self.simulate_button.setEnabled(True)
        self.cancel_button.setEnabled(False)
        self.progress_bar.setValue(100)
        if hasattr(self, "status_run_button"):
            self.status_run_button.setEnabled(True)
        if hasattr(self, "status_cancel_button"):
            self.status_cancel_button.setEnabled(False)
        if hasattr(self, "status_progress"):
            self.status_progress.setValue(100)
        if hasattr(self, "toolbar_run_action"):
            self.toolbar_run_action.setEnabled(True)
        if hasattr(self, "toolbar_cancel_action"):
            self.toolbar_cancel_action.setEnabled(False)
        if hasattr(self, "toolbar_progress"):
            self.toolbar_progress.setValue(100)

        if result.get("mx", {}).ndim > 2:
            self._precompute_plot_ranges(result)
        self.mag_3d.last_positions = self.last_positions
        self.last_effective_frequencies = np.asarray(
            result.get(
                "effective_frequencies",
                np.asarray(self.last_frequencies)
                - float(result.get("rf_carrier_offset", 0.0)),
            )
        )
        self.mag_3d.last_frequencies = self._display_frequency_axis()

        # Prepare B1 for playback
        if hasattr(self, "last_b1") and self.last_b1 is not None:
            self.anim_b1 = np.asarray(self.last_b1)
            max_b1 = (
                float(np.nanmax(np.abs(self.anim_b1))) if self.anim_b1.size else 0.0
            )
            self.anim_b1_scale = 1.5 / max(
                max_b1, 1e-6
            )  # Scale to be slightly longer than unit sphere
        else:
            self.anim_b1 = None
            self.anim_b1_scale = 1.0
        gradients = getattr(self, "last_gradients", None)
        self.anim_gradients = None if gradients is None else np.asarray(gradients)

        self.update_plots(result)
        integration = result.get("integration")
        if integration is not None:
            self.log_message(
                f"Integration: {integration['solver']}; {len(result['time']):,} saved time points."
            )

    def on_simulation_error(self, error_msg):
        """Handle simulation error."""
        self._pending_export_parameters = None
        self.statusBar().showMessage("Simulation failed")
        self.simulate_button.setEnabled(True)
        self.cancel_button.setEnabled(False)
        self.progress_bar.setValue(0)
        if hasattr(self, "status_run_button"):
            self.status_run_button.setEnabled(True)
        if hasattr(self, "status_cancel_button"):
            self.status_cancel_button.setEnabled(False)
        if hasattr(self, "status_progress"):
            self.status_progress.setValue(0)
        if hasattr(self, "toolbar_run_action"):
            self.toolbar_run_action.setEnabled(True)
        if hasattr(self, "toolbar_cancel_action"):
            self.toolbar_cancel_action.setEnabled(False)
        if hasattr(self, "toolbar_progress"):
            self.toolbar_progress.setValue(0)
        if str(error_msg).startswith(MEMORY_ERROR_PREFIX):
            self.statusBar().showMessage("Simulation not started: RAM budget exceeded")
            self._show_memory_limit_warning(str(error_msg))
        else:
            QMessageBox.critical(self, "Simulation Error", error_msg)

    def _show_memory_limit_warning(self, error_msg: str):
        """Show actionable choices for a rejected high-memory simulation."""
        details = error_msg.removeprefix(MEMORY_ERROR_PREFIX).strip()
        dialog = QMessageBox(self)
        dialog.setIcon(QMessageBox.Warning)
        dialog.setWindowTitle("Simulation exceeds RAM budget")
        dialog.setText("The selected simulation would use too much RAM.")
        dialog.setInformativeText(details)

        endpoint_button = None
        if self.mode_combo.currentText() == "Time-resolved":
            endpoint_button = dialog.addButton(
                "Use Endpoint Mode", QMessageBox.AcceptRole
            )
        settings_button = dialog.addButton(
            "Open Memory Settings...", QMessageBox.ActionRole
        )
        dialog.addButton(QMessageBox.Cancel)
        dialog.exec_()

        clicked = dialog.clickedButton()
        if endpoint_button is not None and clicked is endpoint_button:
            self.mode_combo.setCurrentText("Endpoint")
            self.statusBar().showMessage(
                "Endpoint mode selected; press Simulate to run again", 7000
            )
        elif clicked is settings_button:
            self.show_memory_settings()

    def on_simulation_cancelled(self):
        """Handle user cancellation."""
        self._pending_export_parameters = None
        self.statusBar().showMessage("Simulation cancelled")
        self.simulate_button.setEnabled(True)
        self.cancel_button.setEnabled(False)
        self.progress_bar.setValue(0)
        if hasattr(self, "status_run_button"):
            self.status_run_button.setEnabled(True)
        if hasattr(self, "status_cancel_button"):
            self.status_cancel_button.setEnabled(False)
        if hasattr(self, "status_progress"):
            self.status_progress.setValue(0)
        if hasattr(self, "toolbar_run_action"):
            self.toolbar_run_action.setEnabled(True)
        if hasattr(self, "toolbar_cancel_action"):
            self.toolbar_cancel_action.setEnabled(False)
        if hasattr(self, "toolbar_progress"):
            self.toolbar_progress.setValue(0)

    def update_plots(self, result):
        """Update all visualization plots."""
        if self._plotting_in_progress:
            return
        self._plotting_in_progress = True

        try:
            self._invalidate_plot_caches()

            raw_time = result["time"]
            pos_len = (
                self.last_positions.shape[0]
                if self.last_positions is not None
                else result["mx"].shape[-2] if result["mx"].ndim == 3 else 1
            )
            freq_len = (
                self.last_frequencies.shape[0]
                if self.last_frequencies is not None
                else result["mx"].shape[-1] if result["mx"].ndim == 3 else 1
            )

            mx_arr = self._reshape_to_tpf(result["mx"], pos_len, freq_len)
            my_arr = self._reshape_to_tpf(result["my"], pos_len, freq_len)
            mz_arr = self._reshape_to_tpf(result["mz"], pos_len, freq_len)
            signal_arr = result["signal"]
            if signal_arr.ndim == 3:
                signal_arr = self._reshape_to_tpf(signal_arr, pos_len, freq_len)

            self.last_result = result.copy()
            self.last_result["mx"] = mx_arr
            self.last_result["my"] = my_arr
            self.last_result["mz"] = mz_arr
            self.last_result["signal"] = signal_arr
            try:
                self._compute_final_spectrum_range(signal_arr, self.last_time)
            except Exception:
                self._spectrum_final_range = None

            def _get_zero_idx(arr, length):
                if arr is None or len(arr) == 0:
                    return 0
                if len(arr) != length:
                    return 0
                return int(np.argmin(np.abs(arr)))

            display_frequencies = self._display_frequency_axis()
            f_idx = _get_zero_idx(display_frequencies, freq_len)
            if hasattr(self, "spatial_freq_slider"):
                self.spatial_freq_slider.setValue(f_idx)

            p_idx = (
                self._center_position_index()
                if self.last_positions is not None
                and len(self.last_positions) == pos_len
                else 0
            )
            if hasattr(self, "spectrum_pos_slider"):
                self.spectrum_pos_slider.setValue(p_idx)

            if hasattr(self, "mag_view_selector"):
                self.mag_view_selector.setValue(
                    f_idx
                    if self.mag_view_mode.currentText() == "Positions @ freq"
                    else 0
                )

            if hasattr(self, "signal_view_selector"):
                self.signal_view_selector.setValue(
                    f_idx
                    if self.signal_view_mode.currentText() == "Positions @ freq"
                    else 0
                )

            ntime = mx_arr.shape[0]
            time_ms = self._normalize_time_length(raw_time, ntime) * 1000
            self.last_time = self._normalize_time_length(raw_time, ntime)
            if len(time_ms) == 0:
                return
            x_min, x_max = time_ms[0], time_ms[-1]

            if getattr(self, "_sweep_mode", False):
                self._spectrum_needs_update = True
                self._spatial_needs_update = True
                return

            if mx_arr.ndim == 2:
                # Use common line rendering logic but extracted to method
                self._render_mag_lines()
                self._render_signal_lines()

                self.mag_3d.update_magnetization(
                    mx_arr.flatten(), my_arr.flatten(), mz_arr.flatten()
                )
                self.anim_timer.stop()

                self.update_spatial_plot_from_last_result()
                self.time_control.setEnabled(False)
            else:
                mx_all = mx_arr
                my_all = my_arr
                mz_all = mz_arr
                ntime, npos, nfreq = mx_all.shape
                mean_only = self.mean_only_checkbox.isChecked()

                self._update_mag_selector_limits(npos, nfreq, disable=mean_only)
                self._update_signal_selector_limits(npos, nfreq, disable=mean_only)

                # These methods now handle their own Line vs Heatmap logic
                self._refresh_mag_plots()
                self._refresh_signal_plots()

                self.playback_indices = self._build_playback_indices(ntime)
                self.anim_vectors_full = np.stack(
                    [
                        component[self.playback_indices]
                        for component in (mx_all, my_all, mz_all)
                    ],
                    axis=3,
                ).astype(np.float32)
                self.playback_time = self.last_time[self.playback_indices]
                self.playback_time_ms = self.playback_time * 1000.0

                # Prepare B1 for playback
                if hasattr(self, "last_b1") and self.last_b1 is not None:
                    waveform_time = getattr(self, "last_waveform_time", None)
                    if waveform_time is not None and len(waveform_time) == len(
                        self.last_b1
                    ):
                        self.anim_b1 = np.interp(
                            self.playback_time, waveform_time, self.last_b1
                        )
                    else:
                        self.anim_b1 = None
                    self.anim_gradients = self._playback_gradients(waveform_time)
                    max_b1 = (
                        float(np.nanmax(np.abs(self.anim_b1)))
                        if self.anim_b1 is not None and self.anim_b1.size
                        else 0.0
                    )
                    self.anim_b1_scale = 1.5 / max(max_b1, 1e-6)
                else:
                    self.anim_b1 = None
                    self.anim_b1_scale = 1.0
                    self.anim_gradients = self._playback_gradients(
                        getattr(self, "last_waveform_time", None)
                    )

                self.mag_3d.set_selector_limits(npos, nfreq, disable=mean_only)
                self.anim_index = 0
                self._refresh_vector_view(mean_only=mean_only)
                self.time_control.set_time_range(self.playback_time)
                self.time_control.setEnabled(True)
                self._show_free_mode_playback()

            self.update_spatial_plot_from_last_result()
        finally:
            self._plotting_in_progress = False

    def _precompute_plot_ranges(self, result):
        """Pre-calculate stable Y-ranges for plots based on the full dataset."""
        mx = result.get("mx")
        my = result.get("my")
        mz = result.get("mz")
        signal = result.get("signal")
        initial_mag = self.initial_mz

        if mx is not None and my is not None and mz is not None:
            max_abs_mxy = float(np.nanmax(np.abs(np.sqrt(mx**2 + my**2))))
            mxy_limit = max(initial_mag, max_abs_mxy) * 1.2

            # Spatial transverse components extrema
            mx_min = float(np.nanmin(mx))
            mx_max = float(np.nanmax(mx))
            my_min = float(np.nanmin(my))
            my_max = float(np.nanmax(my))

            spatial_trans_min = min(mx_min, my_min, -0.05 * mxy_limit)
            spatial_trans_max = max(mx_max, my_max, mxy_limit)
            self.spatial_mxy_yrange = (spatial_trans_min, spatial_trans_max)

            # Spatial longitudinal extrema
            mz_min = float(np.nanmin(mz))
            mz_max = float(np.nanmax(mz))
            mz_limit_min = min(mz_min, -initial_mag) * 1.1
            mz_limit_max = max(mz_max, initial_mag) * 1.1
            self.spatial_mz_yrange = (mz_limit_min, mz_limit_max)

        # Precompute extrema for Spectrum view (constant limits)
        if signal is not None and mz is not None:
            # We want global min/max across all positions and frequencies
            self.spectrum_global_extrema = {
                "Magnitude": (0.0, max(initial_mag, float(np.nanmax(np.abs(signal))))),
                "Real": (
                    float(np.nanmin(np.real(signal))),
                    float(np.nanmax(np.real(signal))),
                ),
                "Imaginary": (
                    float(np.nanmin(np.imag(signal))),
                    float(np.nanmax(np.imag(signal))),
                ),
                "Mz": (float(np.nanmin(mz)), float(np.nanmax(mz))),
            }
            # Add initial Mz to Mz range to ensure it's visible
            mz_min, mz_max = self.spectrum_global_extrema["Mz"]
            self.spectrum_global_extrema["Mz"] = (
                min(mz_min, -initial_mag),
                max(mz_max, initial_mag),
            )

    def _complete_project_state(self):
        sequence_widget = getattr(self, "sequence_simulation_widget", None)
        phantom_widget = getattr(self, "phantom_widget", None)
        b1_widget = getattr(self, "b1_widget", None)
        return {
            "application_version": __version__,
            "workspace_mode": getattr(self, "workspace_mode", "free"),
            "active_tab": self.tab_widget.currentIndex(),
            "tissue": self.tissue_widget.get_state(),
            "rf": self.rf_designer.get_state(),
            "sequence": self.sequence_designer.get_state(),
            "simulation": self._collect_simulation_parameters(internal_format=True),
            "main_controls": _capture_widget_state(self),
            "sequence_controls": (
                _capture_widget_state(sequence_widget)
                if sequence_widget is not None
                else {}
            ),
            "receiver_noise": (
                sequence_widget.receiver_noise.get_state()
                if sequence_widget is not None
                else {}
            ),
            "motion_configuration": (
                sequence_widget.motion_controls.get_state()
                if sequence_widget is not None
                and hasattr(sequence_widget, "motion_controls")
                else {}
            ),
            "sequence_rf_pulse": (
                sequence_widget.rf_designer_pulse_state()
                if sequence_widget is not None
                else None
            ),
            "sequence_spectral_spatial_pulse": (
                sequence_widget.spectral_spatial_pulse_state()
                if sequence_widget is not None
                else None
            ),
            "sequence_spectral_spatial_pulse_library": (
                sequence_widget.spectral_spatial_pulse_library_state()
                if sequence_widget is not None
                else None
            ),
            "sequence_spectral_spatial_schedule": (
                sequence_widget.spectral_spatial_schedule_state()
                if sequence_widget is not None
                else None
            ),
            "spoiler_configuration": (
                {
                    "mode": sequence_widget.spoiler_mode,
                    "counts_xyz": sequence_widget.subvoxel_spin_counts,
                    "sampling_method": sequence_widget.subvoxel_sampling_method,
                    "auto_adjust": sequence_widget.spoiling_auto_adjust.isChecked(),
                }
                if sequence_widget is not None
                else {}
            ),
            "reconstruction_view": (
                sequence_widget.reconstruction_explorer.get_state()
                if sequence_widget is not None
                else {}
            ),
            "sequence_view_tab": (
                sequence_widget.views.currentIndex()
                if sequence_widget is not None
                else 0
            ),
            "sequence_view_name": (
                sequence_widget.views.tabText(sequence_widget.views.currentIndex())
                if sequence_widget is not None
                else "Sequence"
            ),
            "phantom_controls": (
                _capture_widget_state(phantom_widget.phantom_creator)
                if phantom_widget is not None
                else {}
            ),
            "b1_controls": (
                _capture_widget_state(b1_widget) if b1_widget is not None else {}
            ),
            "b1_tx_controls": (
                _capture_widget_state(b1_widget.tx_editor)
                if b1_widget is not None
                else {}
            ),
            "b1_rx_controls": (
                _capture_widget_state(b1_widget.rx_editor)
                if b1_widget is not None
                else {}
            ),
        }

    def save_project(self):
        """Save all settings, loaded assets, programs, and results in one file."""
        timestamp = time.strftime("%Y%m%d_%H%M%S")
        default_path = (
            self._get_export_directory() / f"bloch_project_{timestamp}.blochproj"
        )
        filename, _ = QFileDialog.getSaveFileName(
            self, "Save Project", str(default_path), "Bloch projects (*.blochproj)"
        )
        if not filename:
            return
        if not filename.lower().endswith(".blochproj"):
            filename += ".blochproj"
        try:
            phantom_widget = getattr(self, "phantom_widget", None)
            phantom = None if phantom_widget is None else phantom_widget.current_phantom
            b1_widget = getattr(self, "b1_widget", None)
            sequence_widget = getattr(self, "sequence_simulation_widget", None)
            legacy_result = None
            if self.last_result is not None:
                legacy_result = dict(self.last_result)
                legacy_result["_project_positions"] = self.last_positions
                legacy_result["_project_frequencies"] = self.last_frequencies
                legacy_result["_project_effective_frequencies"] = (
                    self.last_effective_frequencies
                )
            project_arguments = {
                "state": self._complete_project_state(),
                "phantom": phantom,
                "tx_field": None if b1_widget is None else b1_widget.tx_field,
                "rx_field": None if b1_widget is None else b1_widget.rx_field,
                "program": (
                    None if sequence_widget is None else sequence_widget.program
                ),
                "legacy_result": legacy_result,
                "sequence_result": (
                    None
                    if sequence_widget is None
                    else (
                        sequence_widget.probe_result
                        if sequence_widget.views.tabText(
                            sequence_widget.views.currentIndex()
                        )
                        == "Spin Probe"
                        else sequence_widget.result
                    )
                ),
            }
            if self.workspace_mode == "sequence" and sequence_widget is not None:
                context = sequence_widget.project_export_context()
                if context is not None:
                    project_arguments.update(
                        self._simulation_project_arguments(*context)
                    )
            save_project(filename, **project_arguments)
            self.statusBar().showMessage(f"Project saved: {Path(filename).name}", 7000)
            self.log_message(f"Project saved to {filename}")
            if self.project_explorer_dialog is not None:
                self.project_explorer_dialog.refresh()
        except Exception as exc:
            QMessageBox.critical(
                self, "Save Project Error", f"The project could not be saved:\n{exc}"
            )

    def open_project(self, filename=None):
        """Restore a complete project and refresh all affected workspaces."""
        sequence_widget = self.sequence_simulation_widget
        if (
            sequence_widget is not None
            and sequence_widget._parameter_loop_state is not None
        ):
            QMessageBox.warning(
                self,
                "Parameter loop running",
                "Cancel or finish the parameter loop before opening a project.",
            )
            return
        # QAction.triggered may provide its checked state as a boolean.
        if not filename or isinstance(filename, bool):
            filename, _ = QFileDialog.getOpenFileName(
                self,
                "Open Project",
                str(self._get_export_directory()),
                "Bloch projects (*.blochproj);;All files (*)",
            )
        if not filename:
            return
        try:
            project = load_project(filename)
            state = project["state"]
            self.tissue_widget.set_state(state.get("tissue", {}))
            self._synchronize_workspace_field_strength(
                self.tissue_widget.get_field_strength()
            )
            self._synchronize_workspace_nucleus(self.tissue_widget.get_nucleus())
            project_field_strength_t = self.tissue_widget.get_field_strength()
            project_nucleus = self.tissue_widget.get_nucleus()
            self.rf_designer.set_state(state.get("rf", {}))
            self.sequence_designer.set_state(state.get("sequence", {}))
            main_controls = state.get("main_controls", {})
            if "pos_geometry_combo" not in main_controls:
                # Projects from before 2D sampling simulated a line along z.
                self._reset_position_geometry()
            _restore_widget_state(self, main_controls)

            # Instantiate lazy workspaces before assigning their stored objects.
            if getattr(self, "phantom_widget", None) is None:
                self._ensure_phantom_workspace(self.phantom_tab_index)
            if getattr(self, "b1_widget", None) is None:
                self._ensure_b1_workspace(self.b1_tab_index)
            if getattr(self, "sequence_simulation_widget", None) is None:
                self._ensure_sequence_simulation_workspace(
                    self.sequence_simulation_tab_index
                )

            _restore_widget_state(
                self.phantom_widget.phantom_creator, state.get("phantom_controls", {})
            )
            _restore_widget_state(self.b1_widget, state.get("b1_controls", {}))
            _restore_widget_state(
                self.b1_widget.tx_editor, state.get("b1_tx_controls", {})
            )
            _restore_widget_state(
                self.b1_widget.rx_editor, state.get("b1_rx_controls", {})
            )

            phantom = project["phantom"]
            if phantom is not None:
                self.phantom_widget.phantom_creator.current_phantom = phantom
                self.phantom_widget.phantom_creator._update_info()
                self.phantom_widget.phantom_creator.save_btn.setEnabled(True)
                self.phantom_widget.phantom_creator._update_edit_button()
                self.phantom_widget._on_phantom_created(phantom)
                self.phantom_widget.phantom_creator.phantom_created.emit(phantom)

            if project["tx_field"] is not None:
                self.b1_widget.tx_editor.set_field(project["tx_field"])
            if project["rx_field"] is not None:
                self.b1_widget.rx_editor.set_field(project["rx_field"])

            sequence_widget = self.sequence_simulation_widget
            sequence_widget._project_export_contexts.clear()
            sequence_widget._active_session_run_id = None
            sequence_widget.result = None
            sequence_widget.probe_result = None
            sequence_widget.restore_rf_designer_pulse_state(
                state.get("sequence_rf_pulse"), program=project["program"]
            )
            sequence_widget.restore_spectral_spatial_schedule_state(
                state.get("sequence_spectral_spatial_pulse_library"),
                state.get("sequence_spectral_spatial_schedule"),
                legacy_pulse_state=state.get("sequence_spectral_spatial_pulse"),
            )
            _restore_widget_state(sequence_widget, state.get("sequence_controls", {}))
            sequence_widget.receiver_noise.restore_state(state.get("receiver_noise"))
            if hasattr(sequence_widget, "motion_controls") and state.get(
                "motion_configuration"
            ):
                sequence_widget.motion_controls.restore_state(
                    state.get("motion_configuration")
                )
            spoiler_configuration = state.get("spoiler_configuration", {})
            if spoiler_configuration:
                sequence_widget.set_spoiler_configuration(
                    spoiler_configuration.get("mode", sequence_widget.spoiler_mode),
                    spoiler_configuration.get(
                        "counts_xyz", sequence_widget.subvoxel_spin_counts
                    ),
                    spoiler_configuration.get(
                        "sampling_method", sequence_widget.subvoxel_sampling_method
                    ),
                    # Older states keep their stored grid.
                    auto_adjust=spoiler_configuration.get("auto_adjust", False),
                )
            if project["program"] is not None:
                sequence_widget.program = project["program"]
                sequence_widget._generated_pulseq_sequence = None
                sequence_widget._infer_current_acquisition()
                sequence_widget._apply_probe_defaults_from_program()
                sequence_widget._configure_frame_selector()
                sequence_widget._configure_spectroscopy_selectors()
                sequence_widget._show_program()
            if project["sequence_result"] is not None:
                sequence_widget.phantom = phantom
                if isinstance(project["sequence_result"], SequenceProbeResult):
                    sequence_widget.probe_result = project["sequence_result"]
                    sequence_widget._show_probe_result()
                    sequence_widget.probe_status.setText(
                        "Spin probe loaded from project"
                    )
                else:
                    if project["program"] is not None:
                        sequence_widget.complete_result_acquisition(
                            project["sequence_result"]
                        )
                    sequence_widget._finished(
                        project["sequence_result"], record_run=False
                    )
                    sequence_widget.reconstruction_explorer.restore_state(
                        state.get("reconstruction_view", {})
                    )
                saved_view_index = sequence_widget.view_tab_index(
                    state.get("sequence_view_name", "")
                )
                if saved_view_index < 0:
                    # Before the combined 2D tab, k-space and reconstruction
                    # occupied indices 2 and 3 and shifted every later page by
                    # one. Both old 2D pages now restore to the combined page.
                    legacy_index = int(state.get("sequence_view_tab", 0))
                    if legacy_index == 3:
                        saved_view_index = sequence_widget.two_d_result_tab_index
                    else:
                        saved_view_index = (
                            legacy_index - 1 if legacy_index >= 4 else legacy_index
                        )
                        # Unnamed saves also predate the Geometry tab and
                        # the current tab order, so map them by name.
                        if saved_view_index >= 1:
                            saved_view_index += 1
                        legacy_names = (
                            "Sequence",
                            "Setup",
                            "Signal",
                            "2D k-space / Reconstruction",
                            "Reconstruction Explorer",
                            "Spatial Magnetization",
                            "3D Magnetization Animation",
                            "Spin Probe",
                            "Log",
                        )
                        if 0 <= saved_view_index < len(legacy_names):
                            legacy_index = sequence_widget.view_tab_index(
                                legacy_names[saved_view_index]
                            )
                            if legacy_index >= 0:
                                saved_view_index = legacy_index
                if saved_view_index == sequence_widget.two_d_result_tab_index:
                    # The combined 2D page is hidden behind the Explorer.
                    saved_view_index = sequence_widget.reconstruction_explorer_tab_index
                sequence_widget.views.setCurrentIndex(
                    max(0, min(saved_view_index, sequence_widget.views.count() - 1))
                )

            legacy_result = project["legacy_result"]
            if legacy_result is not None:
                self.last_positions = legacy_result.pop("_project_positions", None)
                self.last_frequencies = legacy_result.pop("_project_frequencies", None)
                self.last_effective_frequencies = legacy_result.pop(
                    "_project_effective_frequencies", None
                )
                self.update_plots(legacy_result)

            # Sequence-control restoration can replay old defaults after the
            # phantom has already been loaded. Resolve the final project state
            # from the phantom, or from the saved Free Mode controls when no
            # phantom is part of the project.
            if phantom is not None:
                self._on_shared_phantom_changed(phantom)
            else:
                self._synchronize_workspace_field_strength(project_field_strength_t)
                self._synchronize_workspace_nucleus(project_nucleus)

            loaded_result = project["sequence_result"]
            if loaded_result is not None:
                sequence_widget._active_session_run_id = None
                if isinstance(loaded_result, SequenceProbeResult):
                    sequence_widget._register_session_probe_run(
                        loaded_result, retain=False
                    )
                else:
                    sequence_widget._register_session_simulation_run(
                        loaded_result, retain=False
                    )

            mode = state.get("workspace_mode", "free")
            self.set_workspace_mode(mode if mode in {"free", "sequence"} else "free")
            tab = int(state.get("active_tab", 0))
            self.tab_widget.setCurrentIndex(
                max(0, min(tab, self.tab_widget.count() - 1))
            )
            self.statusBar().showMessage(f"Project loaded: {Path(filename).name}", 7000)
            self.log_message(f"Project loaded from {filename}")
        except Exception as exc:
            QMessageBox.critical(
                self, "Open Project Error", f"The project could not be loaded:\n{exc}"
            )
            self.log_message(f"Error loading project: {exc}")

    def _animate_vector(self):
        """Advance the 3D vector animation if data is available."""
        if (
            self.anim_data is None
            or self.playback_time_ms is None
            or len(self.playback_time_ms) == 0
        ):
            return
        now = time.monotonic()
        if self._last_render_wall is not None:
            delta_ms = (now - self._last_render_wall) * 1000.0
            if delta_ms < self._min_render_interval_ms:
                return
        if self._playback_anchor_wall is None or self._playback_anchor_time_ms is None:
            self._reset_playback_anchor(self.anim_index)
        if len(self.playback_time_ms) == 1:
            self.time_control.set_time_index(0)
            self._on_universal_time_changed(0)
            return

        elapsed_s = max(0.0, now - (self._playback_anchor_wall or now))
        sim_ms_per_s = max(self.time_control.speed_spin.value(), 0.001)

        start_ms = float(self.playback_time_ms[0])
        end_ms = float(self.playback_time_ms[-1])
        duration_ms = max(end_ms - start_ms, 1e-9)

        target_ms = (
            float(self._playback_anchor_time_ms or start_ms) + elapsed_s * sim_ms_per_s
        )
        wrapped = False
        if target_ms > end_ms:
            # Loop seamlessly: wrap to start while preserving speed
            target_rel = (target_ms - start_ms) % duration_ms
            target_ms = start_ms + target_rel
            wrapped = True
            self._playback_anchor_wall = now
            self._playback_anchor_time_ms = target_ms

        idx = int(np.searchsorted(self.playback_time_ms, target_ms, side="left"))
        idx = min(max(idx, 0), len(self.playback_time_ms) - 1)
        if idx > 0:
            prev_ms = float(self.playback_time_ms[idx - 1])
            curr_ms = float(self.playback_time_ms[idx])
            if abs(target_ms - prev_ms) < abs(curr_ms - target_ms):
                idx -= 1

        if wrapped and self.mag_3d.track_path:
            self.mag_3d._clear_path()

        # Move universal time control (label/slider) then propagate to all views
        self.time_control.set_time_index(idx)
        # During animation, skip expensive plot redraws (spatial FFT, spectrum FFT)
        # Only update time cursors and 3D view for smooth playback
        self._on_universal_time_changed(
            idx, skip_expensive_updates=True, reset_anchor=False
        )
        self._last_render_wall = now

    def _playback_gradients(self, waveform_time):
        """Interpolate the gradient waveform (G/cm) onto the playback time."""
        gradients = getattr(self, "last_gradients", None)
        if gradients is None or waveform_time is None or self.playback_time is None:
            return None
        gradients = np.asarray(gradients, dtype=float)
        if gradients.ndim == 1:
            gradients = gradients[:, None]
        if len(gradients) != len(waveform_time):
            return None
        return np.column_stack(
            [
                np.interp(self.playback_time, waveform_time, gradients[:, axis])
                for axis in range(gradients.shape[1])
            ]
        )

    def _update_b1_arrow(self, playback_idx: int):
        """Update the B1 direction/length indicator in the 3D view."""
        if self.live_mode.is_active():
            return
        if self.mag_3d is not None and self.mag_3d.is_spatial_layout_active():
            # The spatial layout draws B1 and gradient fields per position.
            self.mag_3d.b1_arrow.setVisible(False)
            self.mag_3d.show_field_frame(playback_idx)
            return
        if self.anim_b1 is None or self.mag_3d is None:
            return
        idx = int(max(0, min(playback_idx, len(self.anim_b1) - 1)))
        b1_val = self.anim_b1[idx]
        mag = abs(b1_val)
        if not np.isfinite(mag) or mag < 1e-9:
            self.mag_3d.b1_arrow.setVisible(False)
            return
        # Keep the established phase progression, but show the B1 vector on
        # the opposite side of the transverse plane.
        phase = np.pi - np.angle(b1_val)
        tip = np.array(
            [
                self.anim_b1_scale * mag * np.cos(phase),
                self.anim_b1_scale * mag * np.sin(phase),
                0.0,
            ]
        )
        pos = np.array([[0.0, 0.0, 0.0], tip])
        self.mag_3d.b1_arrow.setData(pos=pos)
        self.mag_3d.b1_arrow.setVisible(True)

    def _sequence_export_target(self):
        """Return the sequence workspace when File > Export should use it."""
        widget = self.sequence_simulation_widget
        if getattr(self, "workspace_mode", "free") == "sequence":
            return widget if widget is not None else False
        if self.last_result is None and getattr(widget, "result", None) is not None:
            return widget
        return None

    def export_results(self):
        """Export simulation results and parameters using the new multi-format dialog."""
        sequence_target = self._sequence_export_target()
        if sequence_target is False:
            QMessageBox.warning(
                self, "No Data", "Please run a sequence simulation first."
            )
            return
        if sequence_target is not None:
            sequence_target.export_results()
            return
        if self.last_result is None:
            QMessageBox.warning(self, "No Data", "Please run a simulation first.")
            return

        # Create the dialog
        dialog = ExportDataDialog(
            self,
            default_filename="simulation_results",
            default_directory=self._get_export_directory(),
            has_time_resolved=(self.last_time is not None and len(self.last_time) > 1),
        )

        if dialog.exec_() != QDialog.Accepted:
            return

        options = dialog.get_export_options()
        base_path = options["base_path"]
        exported_files = []

        # Use the parameters captured for the completed run. Reading live
        # controls here can attach settings from a not-yet-run configuration to
        # older result arrays.
        all_metadata = (
            self._last_export_parameters
            if self._last_export_parameters is not None
            else self._collect_all_parameters()
        )
        sequence_params = all_metadata["sequence"]
        simulation_params = all_metadata["simulation"]

        # 1. Image Export (Current Tab)
        if options["image"]:
            fmt = options["image_format"]
            current_tab_text = self.tab_widget.tabText(self.tab_widget.currentIndex())
            try:
                if current_tab_text == "Magnetization":
                    self._export_magnetization_image(default_format=fmt)
                elif current_tab_text == "3D Vector":
                    self.mag_3d._export_3d_screenshot(format=fmt)
                elif current_tab_text == "Signal":
                    self._export_signal_image(default_format=fmt)
                elif current_tab_text == "Spectrum":
                    self._export_spectrum_image(default_format=fmt)
                elif current_tab_text == "Spatial":
                    self._export_spatial_image(default_format=fmt)
                else:
                    # Generic widget grab if not a specific plot tab
                    if base_path:
                        img_path = f"{base_path}_view.{fmt}"
                    else:
                        safe_tab_name = current_tab_text.lower().replace(" ", "_")
                        default_path = (
                            self._get_export_directory() / f"{safe_tab_name}_view.{fmt}"
                        )
                        img_path, _ = QFileDialog.getSaveFileName(
                            self,
                            "Export Current View",
                            str(default_path),
                            f"{fmt.upper()} Files (*.{fmt})",
                        )
                        if not img_path:
                            img_path = None
                    if img_path:
                        exporter = ImageExporter()
                        result_path = exporter.export_widget_screenshot(
                            self.tab_widget.currentWidget(), img_path, format=fmt
                        )
                        self.log_message(f"Exported view image: {img_path}")
                        if result_path:
                            exported_files.append(str(result_path))
            except Exception as e:
                self.log_message(f"Failed to export image: {e}")

        # 2. Animation Export (Current Tab)
        if options["animation"]:
            current_tab_text = self.tab_widget.tabText(self.tab_widget.currentIndex())
            try:
                # We use the existing specialized animation methods
                if current_tab_text == "Magnetization":
                    self._export_magnetization_animation()
                elif current_tab_text == "3D Vector":
                    # Note: include_sequence is passed through the specialized dialog usually
                    # but here we'll just trigger the existing method
                    self._export_3d_animation()
                elif current_tab_text == "Signal":
                    self._export_signal_animation()
                elif current_tab_text == "Spectrum":
                    self._export_spectrum_animation()
                elif current_tab_text == "Spatial":
                    self._export_spatial_animation()
                else:
                    self.log_message(
                        f"Animation export not supported for tab: {current_tab_text}"
                    )
            except Exception as e:
                self.log_message(f"Failed to export animation: {e}")

        # 3. HDF5 Export. The analysis notebook loads this file, so it is
        # written whenever that notebook is requested.
        h5_path = f"{base_path}.h5" if base_path else None
        if options["hdf5"] or options["notebook_analysis"]:
            try:
                self.simulator.save_results(h5_path, sequence_params, simulation_params)
                self.log_message(f"Exported HDF5: {h5_path}")
                exported_files.append(h5_path)
            except Exception as e:
                QMessageBox.critical(
                    self, "HDF5 Export Error", f"Failed to export HDF5:\n{str(e)}"
                )

        # 4. Notebook Exports
        if options["notebook_analysis"] or options["notebook_repro"]:
            try:
                from ..notebook_exporter import export_notebook
            except ImportError:
                QMessageBox.warning(
                    self,
                    "Missing Dependency",
                    "Notebook export requires 'nbformat'.\nPlease install it: pip install nbformat",
                )
            else:
                tissue_params = all_metadata["tissue"]

                if options["notebook_analysis"]:
                    nb_path = f"{base_path}_analysis.ipynb"
                    try:
                        # Ensure HDF5 exists or was created
                        export_notebook(
                            mode="load_data",
                            filename=nb_path,
                            sequence_params=sequence_params,
                            simulation_params=simulation_params,
                            tissue_params=tissue_params,
                            h5_filename=Path(h5_path).name,
                            title="Bloch Simulation Analysis",
                        )
                        self.log_message(f"Exported Analysis Notebook: {nb_path}")
                        exported_files.append(nb_path)
                    except Exception as e:
                        self.log_message(f"Failed to export analysis notebook: {e}")

                if options["notebook_repro"]:
                    nb_path = f"{base_path}_repro.ipynb"
                    wf_path = f"{base_path}_waveforms.npz"
                    rf_waveform = None
                    if hasattr(self, "last_b1") and self.last_b1 is not None:
                        rf_waveform = (self.last_b1, self.last_time)

                    try:
                        export_notebook(
                            mode="resimulate",
                            filename=nb_path,
                            sequence_params=sequence_params,
                            simulation_params=simulation_params,
                            tissue_params=tissue_params,
                            rf_waveform=rf_waveform,
                            title="Bloch Simulation - Reproducible",
                            waveform_filename=wf_path,
                        )
                        self.log_message(f"Exported Repro Notebook: {nb_path}")
                        self.log_message(f"Exported Waveforms: {wf_path}")
                        exported_files.append(nb_path)
                        if Path(wf_path).exists():
                            exported_files.append(wf_path)
                    except Exception as e:
                        self.log_message(f"Failed to export repro notebook: {e}")

        # 5. CSV/Text Export
        if options["csv"]:
            fmt = options["csv_format"]
            csv_path = (
                f"{base_path}_data.{fmt}" if fmt != "npy" else f"{base_path}_data.npy"
            )
            try:
                if self.last_result:
                    time_arr = self.last_result.get("time")
                    mx = self.last_result.get("mx")
                    my = self.last_result.get("my")
                    mz = self.last_result.get("mz")
                    pos = self.last_result.get("positions")
                    freq = self.last_result.get("frequencies")

                    if time_arr is not None and mx is not None:
                        result_path = self.dataset_exporter.export_magnetization(
                            time_arr,
                            mx,
                            my,
                            mz,
                            pos,
                            freq,
                            csv_path,
                            format=fmt,
                            metadata=all_metadata,
                        )
                        self.log_message(f"Exported Data ({fmt}): {result_path}")
                        exported_files.append(str(result_path))
            except Exception as e:
                self.log_message(f"Failed to export CSV/Text data: {e}")

        self.statusBar().showMessage("Export completed")
        if exported_files:
            file_list = "\n".join(str(Path(path)) for path in exported_files)
            QMessageBox.information(
                self,
                "Export Complete",
                f"The following files were saved successfully:\n\n{file_list}",
            )

    def _export_final_state_data(self):
        """Export the final magnetization state (Mx, My, Mz) for all positions/frequencies."""
        if self.last_result is None:
            return

        # Get data
        mx = self.last_result.get("mx")
        my = self.last_result.get("my")
        mz = self.last_result.get("mz")

        if mx is None:
            return

        # A saved output raster need not contain the final integration step.
        exact_final = self.last_result.get("integration", {}).get("final_magnetization")
        if exact_final is not None:
            mx_final, my_final, mz_final = exact_final
        elif mx.ndim == 3:  # (ntime, npos, nfreq)
            mx_final = mx[-1]
            my_final = my[-1]
            mz_final = mz[-1]
        else:
            mx_final = mx
            my_final = my
            mz_final = mz

        # Prompt for file
        filename, selected_filter = QFileDialog.getSaveFileName(
            self,
            "Export Final State",
            str(self._get_export_directory() / "final_state.csv"),
            "CSV Files (*.csv);;NumPy Archive (*.npz)",
        )
        if not filename:
            return

        path = Path(filename)
        if "csv" in selected_filter.lower():
            if path.suffix.lower() != ".csv":
                path = path.with_suffix(".csv")

            import csv

            try:
                with open(path, "w", newline="") as f:
                    writer = csv.writer(f)
                    writer.writerow(
                        [
                            "Pos_Index",
                            "Freq_Index",
                            "Position_x_m",
                            "Position_y_m",
                            "Position_z_m",
                            "Frequency_Hz",
                            "Mx",
                            "My",
                            "Mz",
                            "Mxy_Complex",
                        ]
                    )

                    npos, nfreq = mx_final.shape
                    positions = (
                        np.asarray(self.last_positions)
                        if self.last_positions is not None
                        else np.zeros((npos, 3))
                    )
                    frequencies = (
                        self.last_frequencies
                        if self.last_frequencies is not None
                        else np.zeros(nfreq)
                    )

                    for p in range(npos):
                        pos_val = positions[p] if p < len(positions) else np.zeros(3)
                        for f_idx in range(nfreq):
                            freq_hz_val = (
                                frequencies[f_idx] if f_idx < len(frequencies) else 0
                            )
                            val_mx = float(mx_final[p, f_idx])
                            val_my = float(my_final[p, f_idx])
                            val_mz = float(mz_final[p, f_idx])
                            val_mxy_complex = complex(val_mx, val_my)

                            writer.writerow(
                                [
                                    p,
                                    f_idx,
                                    *(float(v) for v in pos_val),
                                    freq_hz_val,
                                    val_mx,
                                    val_my,
                                    val_mz,
                                    str(val_mxy_complex),
                                ]
                            )

                self.statusBar().showMessage(f"Final state exported to {path}")
                QMessageBox.information(
                    self,
                    "Export Successful",
                    f"Final state data saved to:\n{path.name}",
                )
            except Exception as e:
                QMessageBox.critical(
                    self, "Export Error", f"Failed to export CSV:\n{str(e)}"
                )

        else:  # NPZ
            if path.suffix.lower() != ".npz":
                path = path.with_suffix(".npz")

            mxy_complex = mx_final + 1j * my_final
            try:
                np.savez(
                    path,
                    mx=mx_final,
                    my=my_final,
                    mz=mz_final,
                    mxy=mxy_complex,
                    positions=self.last_positions,
                    frequencies=self.last_frequencies,
                )
                self.statusBar().showMessage(f"Final state exported to {path}")
                QMessageBox.information(
                    self,
                    "Export Successful",
                    f"Final state data saved to:\n{path.name}",
                )
            except Exception as e:
                QMessageBox.critical(
                    self, "Export Error", f"Failed to export NPZ:\n{str(e)}"
                )

    def _export_full_simulation_data(self):
        """Export full simulation data arrays."""
        if self.last_result is None:
            return

        filename, _ = QFileDialog.getSaveFileName(
            self,
            "Export Full Simulation Data",
            str(self._get_export_directory() / "full_simulation_data.npz"),
            "NumPy Archive (*.npz)",
        )
        if not filename:
            return

        path = Path(filename)
        if path.suffix.lower() != ".npz":
            path = path.with_suffix(".npz")

        mx = self.last_result.get("mx")
        my = self.last_result.get("my")
        mxy = None
        if mx is not None and my is not None:
            mxy = mx + 1j * my

        try:
            # Save all arrays
            np.savez(
                path,
                time=self.last_time,
                mx=mx,
                my=my,
                mz=self.last_result.get("mz"),
                mxy=mxy,
                signal=self.last_result.get("signal"),
                positions=self.last_positions,
                frequencies=self.last_frequencies,
                effective_frequencies=self.last_effective_frequencies,
                rf_carrier_offset_hz=float(
                    self.last_result.get("rf_carrier_offset", 0.0)
                ),
            )

            self.statusBar().showMessage(f"Full simulation data exported to {path}")
            QMessageBox.information(
                self,
                "Export Successful",
                f"Full simulation data saved to:\n{path.name}",
            )
        except Exception as e:
            QMessageBox.critical(
                self, "Export Error", f"Failed to export NPZ:\n{str(e)}"
            )

    def _collect_sequence_parameters(self):
        """Collect all pulse sequence parameters from GUI."""
        # Use the state from sequence designer as base
        params = self.sequence_designer.get_state()
        params["sequence_type"] = params["type"]

        # Add additional computed/internal parameters for export
        params["te_s"] = params["te"] / 1000.0
        params["tr_s"] = params["tr"] / 1000.0
        params["ti_s"] = params["ti"] / 1000.0

        # RF pulse parameters from designer
        rf_state = self.rf_designer.get_state()
        params["rf_pulse_type"] = rf_state.get("pulse_type", "sinc")
        params["rf_flip_angle"] = rf_state.get("flip_angle", 90.0)
        params["rf_duration_s"] = rf_state.get("duration", 1.0) / 1000.0
        params["rf_time_bw_product"] = rf_state.get("time_bw_product", 4.0)
        params["rf_phase"] = rf_state.get("phase", 0.0)
        params["rf_freq_offset"] = rf_state.get("freq_offset", 0.0)
        params["rf_b1_amplitude"] = rf_state.get("b1_amplitude", 0.0)
        params["rf_sinc_lobes"] = rf_state.get("sinc_lobes", 3)
        params["rf_slr_sharpness"] = rf_state.get("slr_sharpness", 1)
        params["rf_apodization"] = rf_state.get("apodization", "None")

        # Store RF waveform if available
        if hasattr(self, "last_b1") and self.last_b1 is not None:
            params["b1_waveform"] = self.last_b1
            params["time_waveform"] = getattr(self, "last_waveform_time", None)
            if params["time_waveform"] is None:
                params["time_waveform"] = self.last_time
            if hasattr(self, "last_gradients"):
                params["gradients_waveform"] = self.last_gradients

        return params

    def _collect_simulation_parameters(self, internal_format=False):
        """Collect all simulation parameters from GUI."""
        if internal_format:
            return {
                "mode": self.mode_combo.currentText(),
                "num_pos": self.pos_spin.value(),
                "pos_range_mm": self.pos_range.value(),
                "pos_geometry": self.pos_geometry_combo.currentText(),
                "pos_axis": self.pos_axis_combo.currentText(),
                "pos_plane": self.pos_plane_combo.currentText(),
                "num_pos_2": self.pos2_spin.value(),
                "pos_range_2_mm": self.pos2_range.value(),
                "num_pos_3": self.pos3_spin.value(),
                "pos_range_3_mm": self.pos3_range.value(),
                "pos_center_mm": self._position_center_mm().tolist(),
                "num_freq": self.freq_spin.value(),
                "freq_center": self.freq_center.value(),
                "freq_range": self.freq_range.value(),
                "freq_axis_mode": self.freq_axis_mode.currentText(),
                "time_step": self.time_step_spin.value(),
                "max_traces": self.max_traces_spin.value(),
                "output_step_us": self.output_step_spin.value(),
                "adaptive_rf": self.adaptive_rf_checkbox.isChecked(),
                "field_strength_t": self._workspace_field_strength_t,
                "nucleus": self._workspace_nucleus,
            }

        params = {
            "mode": (
                "time-resolved"
                if self.mode_combo.currentText() == "Time-resolved"
                else "endpoint"
            ),
            "time_step_us": self.time_step_spin.value(),
            "output_step_us": self.output_step_spin.value(),
            "adaptive_rf": bool(
                self.adaptive_rf_checkbox.isChecked()
                and self.rf_designer.is_adiabatic_passage()
                and self.sequence_designer.sequence_type.currentText()
                == "Free Induction Decay"
            ),
            "num_positions": int(np.prod(self._position_counts_and_spans_mm()[0])),
            "position_geometry": self._position_geometry_name(),
            "position_axes": "".join(AXIS_NAMES[a] for a in self._position_axes()),
            "position_counts": list(self._position_counts_and_spans_mm()[0]),
            "position_ranges_mm": list(self._position_counts_and_spans_mm()[1]),
            "position_center_mm": self._position_center_mm().tolist(),
            "position_range_mm": self.pos_range.value(),
            "position_range_cm": self.pos_range.value() / 10.0,
            "num_frequencies": self.freq_spin.value(),
            "frequency_center_hz": self.freq_center.value(),
            "frequency_range_hz": self.freq_range.value(),
            "use_parallel": self.simulator.use_parallel,
            "num_threads": self.simulator.num_threads,
            "field_strength_t": self._workspace_field_strength_t,
            "nucleus": self._workspace_nucleus,
            "preview_mode": (
                self.preview_checkbox.isChecked()
                if hasattr(self, "preview_checkbox")
                else False
            ),
        }

        # Include explicit axes if available
        if hasattr(self, "last_positions") and self.last_positions is not None:
            params["position_axis"] = self.last_positions
        else:
            params["position_axis"] = self._build_position_grid()

        if hasattr(self, "last_frequencies") and self.last_frequencies is not None:
            params["frequency_axis"] = self.last_frequencies
        else:
            params["frequency_axis"] = self._build_frequency_axis()
        params["rf_carrier_offset_hz"] = float(self.rf_designer.freq_offset.value())
        params["effective_frequency_axis"] = (
            np.asarray(params["frequency_axis"]) - params["rf_carrier_offset_hz"]
        )

        # Store initial magnetization
        params["initial_mz"] = self.tissue_widget.get_initial_mz()

        return params

    def _collect_all_parameters(self) -> Dict:
        """Collect all parameters (Tissue, Sequence, Simulation) for metadata export."""
        return {
            "tissue": self.tissue_widget.get_state(),
            "sequence": self._collect_sequence_parameters(),
            "simulation": self._collect_simulation_parameters(),
        }

    def _get_export_directory(self):
        """Get or create the default export directory."""
        override = os.environ.get("BLOCH_EXPORT_DIR")
        if override:
            export_dir = Path(override).expanduser()
        else:
            configured = str(
                self.app_settings.value("general/export_directory", "")
            ).strip()
            export_dir = (
                Path(configured).expanduser()
                if configured
                else get_app_data_dir() / "exports"
            )
        try:
            export_dir.mkdir(parents=True, exist_ok=True)
        except Exception:
            # Fallback to working directory if preferred location is unavailable
            export_dir = Path.cwd()
            export_dir.mkdir(parents=True, exist_ok=True)
        return export_dir

    def _show_not_implemented(self, feature_name):
        """Show a message for features not yet implemented."""
        QMessageBox.information(
            self,
            "Coming Soon",
            f"{feature_name} export will be available in a future update.\n\n"
            "Current available exports:\n"
            "- Static images (PNG, SVG)",
        )

    def _prompt_data_export_path(self, default_name: str):
        """Open a save dialog and return the chosen path and format."""
        export_dir = self._get_export_directory()
        default_path = export_dir / f"{default_name}.csv"
        filename, selected_filter = QFileDialog.getSaveFileName(
            self,
            "Export Data",
            str(default_path),
            "CSV (*.csv);;NumPy (*.npy);;DAT/TSV (*.dat *.tsv)",
        )
        if not filename:
            return None, None
        fmt = "csv"
        sel = (selected_filter or "").lower()
        path = Path(filename)
        suffix = path.suffix.lower()
        if "npy" in sel or suffix == ".npy":
            fmt = "npy"
            path = path.with_suffix(".npy")
        elif "dat" in sel or "tsv" in sel or suffix in (".dat", ".tsv"):
            fmt = "dat"
            path = path.with_suffix(".dat")
        else:
            fmt = "csv"
            path = path.with_suffix(".csv")
        path.parent.mkdir(parents=True, exist_ok=True)
        return path, fmt

    def _current_playback_index(self) -> int:
        """Return the current full-resolution time index based on the universal slider."""
        if hasattr(self, "time_control") and self.time_control.time_array is not None:
            playback_idx = int(self.time_control.time_slider.value())
            return int(self._playback_to_full_index(playback_idx))
        if self.last_time is not None:
            return len(self.last_time) - 1
        return 0

    def _calculate_spectrum_data(self, time_idx=None, compute_fft=True):
        """Compute spectrum arrays used for plotting or export."""
        if self.last_result is None:
            return None
        signal = self.last_result.get("signal")
        if signal is None:
            return None
        time_arr = (
            self.last_time
            if self.last_time is not None
            else self.last_result.get("time", None)
        )

        if time_arr is not None:
            time_arr = np.asarray(time_arr).reshape(-1)
        sig_arr = np.asarray(signal)
        if sig_arr.ndim == 1:
            sig_arr = sig_arr[:, None, None]
        elif sig_arr.ndim == 2:
            sig_arr = sig_arr[:, :, None]
        if time_idx is None:
            time_idx = sig_arr.shape[0] - 1
        time_idx = int(max(0, min(time_idx, sig_arr.shape[0] - 1)))
        sig_slice = sig_arr[: time_idx + 1]

        if time_arr is None or time_arr.size < 2:
            # A single-point result has no measurable sampling interval.  Use
            # a neutral fallback so its (DC-only) spectrum can still render.
            time_slice = np.arange(sig_slice.shape[0], dtype=float)
            dt = 1.0
        else:
            time_slice = time_arr[: time_idx + 1]
            if time_slice.size < 2:
                return None
            dt = float(time_slice[1] - time_slice[0])  # seconds per sample
            if not np.isfinite(dt) or dt == 0.0:
                return None

        spectrum_mode = (
            self.spectrum_view_mode.currentText()
            if hasattr(self, "spectrum_view_mode")
            else "Mean over positions"
        )
        pos_count = sig_slice.shape[1]

        # Fallback for original slider
        pos_sel = (
            min(self.spectrum_pos_slider.value(), pos_count - 1) if pos_count > 0 else 0
        )

        if self.last_positions is not None and pos_sel < len(self.last_positions):
            self.spectrum_pos_label.setText(f"Pos: {self._position_label(pos_sel)}")
        else:
            self.spectrum_pos_label.setText(f"Pos idx: {pos_sel}")

        spectrum = None
        spec_mean = None
        freq = None

        if compute_fft:
            if spectrum_mode == "Mean over positions":
                sig_for_fft = np.mean(sig_slice, axis=tuple(range(1, sig_slice.ndim)))
                spec_mean = np.fft.fftshift(
                    np.fft.fft(sig_for_fft, n=self._spectrum_fft_len(len(sig_for_fft)))
                )
            elif spectrum_mode == "Mean + individuals":
                sig_for_fft = np.mean(sig_slice, axis=tuple(range(1, sig_slice.ndim)))
                n_fft = self._spectrum_fft_len(len(sig_for_fft))
                spec_mean = np.fft.fftshift(np.fft.fft(sig_for_fft, n=n_fft))
            else:
                sig_for_fft = np.mean(sig_slice[:, pos_sel, :], axis=1)
                spec_mean = None

            n_fft = self._spectrum_fft_len(len(sig_for_fft))
            spectrum = np.fft.fftshift(np.fft.fft(sig_for_fft, n=n_fft))
            freq = np.fft.fftshift(np.fft.fftfreq(n_fft, dt))

        return {
            "freq": freq,
            "spectrum": spectrum,
            "spec_mean": spec_mean,
            "mode": spectrum_mode,
            "pos_count": pos_count,
            "pos_sel": pos_sel,
            "time_idx": time_idx,
            "time_slice": time_slice,
            "signal_slice": sig_slice,
        }

    def _update_spectrum_heatmap(self, time_idx=None):
        """Render a heatmap of spectra across all position/frequency spins."""
        if self.last_result is None:
            return
        signal = self.last_result.get("signal")
        time_arr = (
            self.last_time
            if self.last_time is not None
            else self.last_result.get("time", None)
        )
        if signal is None or time_arr is None:
            self.log_message("Spectrum heatmap: missing signal or time axis")
            return

        # Determine heatmap mode
        mode_text = (
            self.spectrum_heatmap_mode.currentText()
            if hasattr(self, "spectrum_heatmap_mode")
            else "Spin vs Frequency (FFT)"
        )
        show_evolution = mode_text == "Spin vs Time (Evolution)"

        sig_arr = np.asarray(signal)
        if sig_arr.ndim == 1:
            sig_arr = sig_arr[:, None, None]
        elif sig_arr.ndim == 2:
            sig_arr = sig_arr[:, :, None]

        ntime = sig_arr.shape[0]
        if ntime < 2:
            self.log_message("Spectrum heatmap: need at least two time points")
            return

        time_arr = np.asarray(time_arr)
        if time_arr.size < 2:
            self.log_message("Spectrum heatmap: invalid time array")
            return

        if time_idx is None:
            time_idx = ntime - 1
        time_idx = int(max(1, min(time_idx, ntime - 1)))

        sig_slice = sig_arr[: time_idx + 1]  # (ntime, npos, nfreq)
        npos, nfreq = sig_arr.shape[1], sig_arr.shape[2]

        if npos > 1 and nfreq == 1:
            y_label = "Position index"
        elif npos == 1 and nfreq > 1:
            y_label = "Frequency index (spin off-res)"
        else:
            y_label = "Spin index (pos×freq)"

        if show_evolution:
            # Direct spin magnitudes over time (no FFT)
            indices = _display_time_indices(time_idx + 1, limit=8000)
            sig_slice = sig_slice[indices]
            time_ms = time_arr[indices] * 1000.0

            # Reshape to (ntime, spin_count)
            mags = np.abs(sig_slice).reshape(sig_slice.shape[0], -1)
            data = mags.T  # (spin_count, ntime)

            spin_count = data.shape[0]
            try:
                self.spectrum_heatmap_item.setImage(
                    data, autoLevels=True, axisOrder="row-major"
                )
                time_span = float(time_ms[-1] - time_ms[0]) if len(time_ms) > 1 else 1.0
                self.spectrum_heatmap_item.setRect(
                    float(time_ms[0]),
                    0,
                    time_span if time_span != 0 else 1.0,
                    spin_count,
                )
                self.spectrum_heatmap.setLabel("left", y_label)
                self.spectrum_heatmap.setLabel("bottom", "Time", "ms")
                self.spectrum_heatmap.setTitle("Temporal Evolution (|Mxy| over time)")
                self.spectrum_heatmap.setXRange(
                    float(time_ms[0]), float(time_ms[-1]), padding=0
                )
                self.spectrum_heatmap.setYRange(0, spin_count, padding=0)
                if (
                    hasattr(self, "spectrum_heatmap_colorbar")
                    and self.spectrum_heatmap_colorbar is not None
                ):
                    finite_mag = data[np.isfinite(data)]
                    if finite_mag.size:
                        vmin = float(finite_mag.min())
                        vmax = float(finite_mag.max())
                        if np.isfinite(vmin) and np.isfinite(vmax) and vmax != vmin:
                            self.spectrum_heatmap_colorbar.setLevels((vmin, vmax))
            except Exception as exc:
                self.log_message(f"Spectrum heatmap update failed: {exc}")
        else:
            # FFT Mode: Stack of spectra
            dt = float(time_arr[1] - time_arr[0]) if len(time_arr) > 1 else 1e-3
            n_fft = self._spectrum_fft_len(sig_slice.shape[0])
            freq_axis = np.fft.fftshift(np.fft.fftfreq(n_fft, dt))

            sig_flat = sig_slice.reshape(sig_slice.shape[0], -1)  # (ntime, spin)
            spec = np.fft.fftshift(
                np.fft.fft(sig_flat, n=n_fft, axis=0), axes=0
            )  # (nfreqbins, spin)
            magnitude = np.abs(spec).T  # (spin, nfreqbins)

            spin_count = magnitude.shape[0]
            try:
                self.spectrum_heatmap_item.setImage(
                    magnitude, autoLevels=True, axisOrder="row-major"
                )
                span = float(freq_axis[-1] - freq_axis[0])
                self.spectrum_heatmap_item.setRect(
                    float(freq_axis[0]), 0, span if span != 0 else 1.0, spin_count
                )
                self.spectrum_heatmap.setLabel("left", y_label)
                self.spectrum_heatmap.setLabel(
                    "bottom", "Frequency (from signal FFT)", "Hz"
                )
                self.spectrum_heatmap.setTitle("Spectra Stack (FFT of signal per spin)")
                self.spectrum_heatmap.setXRange(
                    float(freq_axis[0]), float(freq_axis[-1]), padding=0
                )
                self.spectrum_heatmap.setYRange(0, spin_count, padding=0)
                if (
                    hasattr(self, "spectrum_heatmap_colorbar")
                    and self.spectrum_heatmap_colorbar is not None
                ):
                    finite_mag = magnitude[np.isfinite(magnitude)]
                    if finite_mag.size:
                        vmin = float(finite_mag.min())
                        vmax = float(finite_mag.max())
                        if np.isfinite(vmin) and np.isfinite(vmax) and vmax != vmin:
                            self.spectrum_heatmap_colorbar.setLevels((vmin, vmax))
            except Exception as exc:
                self.log_message(f"Spectrum heatmap update failed: {exc}")

    def _toggle_spectrum_3d_mode(self, checked):
        """Toggle between 2D and 3D spectrum visualization."""
        if checked:
            self.spectrum_plot.hide()
            self.spectrum_heatmap_layout.hide()
            self.spectrum_plot_3d.show()
            # Disable other controls that might not apply
            if hasattr(self, "spectrum_plot_type"):
                self.spectrum_plot_type.setEnabled(False)
        else:
            self.spectrum_plot_3d.hide()
            if hasattr(self, "spectrum_plot_type"):
                self.spectrum_plot_type.setEnabled(True)

            # Restore based on plot type
            is_heatmap = self.spectrum_plot_type.currentText() == "Heatmap"
            self.spectrum_plot.setVisible(not is_heatmap)
            self.spectrum_heatmap_layout.setVisible(is_heatmap)

        self._refresh_spectrum()

    def _update_spectrum_3d(self, time_idx=None):
        """Update the 3D spectrum plot."""
        self.spectrum_plot_3d.clear()

        # Add simple grid
        gx = gl.GLGridItem()
        gx.setSize(x=20, y=20, z=20)
        gx.rotate(90, 0, 1, 0)
        self.spectrum_plot_3d.addItem(gx)

        gy = gl.GLGridItem()
        gy.setSize(x=20, y=20, z=20)
        gy.rotate(90, 1, 0, 0)
        self.spectrum_plot_3d.addItem(gy)

        gz = gl.GLGridItem()
        gz.setSize(x=20, y=20, z=20)
        self.spectrum_plot_3d.addItem(gz)

        freqs = None
        data = None

        # 1. Try Off-Resonant (Direct Frequency Axis)
        if self.last_result is not None and self.last_frequencies is not None:
            sig = self.last_result.get("signal")
            if sig is not None:
                sig_arr = np.asarray(sig)
                ntime = sig_arr.shape[0]
                if ntime > 0:
                    if sig_arr.ndim == 1:
                        sig_arr = sig_arr[:, None, None]
                    elif sig_arr.ndim == 2:
                        # Assume (time, freq) or (time, pos)
                        if (
                            self.last_positions is not None
                            and sig_arr.shape[1] == self.last_positions.shape[0]
                        ):
                            sig_arr = sig_arr[:, :, None]  # (time, pos, freq=1)
                        else:
                            sig_arr = sig_arr[:, None, :]  # (time, pos=1, freq)

                    if time_idx is None:
                        time_idx = ntime - 1
                    t_idx = int(max(0, min(time_idx, ntime - 1)))

                    pos_count = sig_arr.shape[1]
                    pos_sel = (
                        min(self.spectrum_pos_slider.value(), pos_count - 1)
                        if pos_count > 0
                        else 0
                    )

                    snapshot = sig_arr[t_idx]  # (npos, nfreq)

                    if pos_count > 0:
                        data = snapshot[pos_sel]
                    else:
                        data = snapshot[0]

                    freqs = self._display_frequency_axis()

        # 2. If not found, Try FFT
        if data is None:
            # We must force compute_fft=True here to get data for 3D plot
            spec_data = self._calculate_spectrum_data(time_idx, compute_fft=True)
            if spec_data and spec_data.get("spectrum") is not None:
                data = spec_data["spectrum"]
                freqs = spec_data["freq"]

        if data is None or freqs is None or data.size != freqs.size:
            return

        # Prepare Points
        # Normalize Frequency for display [-10, 10]
        f_min, f_max = freqs.min(), freqs.max()
        f_range = f_max - f_min
        if f_range == 0:
            f_range = 1.0

        freq_norm = (freqs - f_min) / f_range * 20.0 - 10.0

        # Scale Magnitude for display
        mag_scale = 5.0

        # x=freq, y=real, z=imag
        pts = np.vstack(
            [freq_norm, np.real(data) * mag_scale, np.imag(data) * mag_scale]
        ).transpose()

        # Main signal line
        line = gl.GLLinePlotItem(pos=pts, color=(0, 1, 1, 1), width=2, antialias=True)
        self.spectrum_plot_3d.addItem(line)

        # Frequency baseline (Real/Imag = 0)
        baseline_pts = np.vstack(
            [freq_norm, np.zeros_like(freqs), np.zeros_like(freqs)]
        ).transpose()
        baseline = gl.GLLinePlotItem(
            pos=baseline_pts, color=(0.5, 0.5, 0.5, 0.5), width=1
        )
        self.spectrum_plot_3d.addItem(baseline)

    def _refresh_spectrum(self, time_idx=None, skip_fft=False):
        """Update spectrum plot using data up to the specified time index."""
        # 3D Mode Check
        if hasattr(self, "spectrum_3d_toggle") and self.spectrum_3d_toggle.isChecked():
            self._update_spectrum_3d(time_idx)
            return

        spec_data = self._calculate_spectrum_data(time_idx, compute_fft=not skip_fft)
        if spec_data is None:
            return

        spectrum_mode = spec_data["mode"]
        pos_count = spec_data["pos_count"]
        pos_sel = spec_data["pos_sel"]
        time_idx = spec_data.get("time_idx", time_idx)

        self.spectrum_pos_slider.setMaximum(max(0, pos_count - 1))
        # Disable slider based on mode and position count instead of hiding
        if hasattr(self, "spectrum_pos_slider"):
            is_individual = spectrum_mode == "Individual position"
            self.spectrum_pos_slider.setEnabled(is_individual and pos_count > 1)
            # Update tooltip to explain why disabled
            if not is_individual:
                self.spectrum_pos_slider.setToolTip(
                    "Switch to 'Individual position' view to select position"
                )
            elif pos_count <= 1:
                self.spectrum_pos_slider.setToolTip("Only one position available")
            else:
                self.spectrum_pos_slider.setToolTip("Select position to view")

        self.spectrum_pos_slider.blockSignals(True)
        self.spectrum_pos_slider.setValue(pos_sel)
        self.spectrum_pos_slider.blockSignals(False)
        plot_type = (
            self.spectrum_plot_type.currentText()
            if hasattr(self, "spectrum_plot_type")
            else "Line"
        )
        is_heatmap = plot_type == "Heatmap"

        # Show/hide heatmap mode selector
        if hasattr(self, "spectrum_heatmap_mode"):
            self.spectrum_heatmap_mode.setVisible(is_heatmap)
            self.spectrum_heatmap_mode_label.setVisible(is_heatmap)

        # Show/hide component selector (only for line plots)
        if hasattr(self, "spectrum_component_combo"):
            self.spectrum_component_combo.setVisible(not is_heatmap)
            if hasattr(self, "spectrum_component_label"):
                self.spectrum_component_label.setVisible(not is_heatmap)

        self.spectrum_plot.setVisible(not is_heatmap)
        if hasattr(self, "spectrum_heatmap"):
            self.spectrum_heatmap_layout.setVisible(is_heatmap)

        # Add colorbar to heatmap
        if is_heatmap and hasattr(self, "spectrum_heatmap_colorbar"):
            self.spectrum_heatmap_layout.addItem(
                self.spectrum_heatmap_colorbar, row=0, col=1
            )

        if is_heatmap:
            self._update_spectrum_heatmap(time_idx=time_idx)
        else:
            self._plot_off_resonant_spins(time_idx=time_idx)

    def _compute_final_spectrum_range(self, signal, time_arr):
        """Compute final-spectrum magnitude range for consistent y-limits."""
        self._spectrum_final_range = None
        if signal is None or time_arr is None:
            return
        time_arr = np.asarray(time_arr)
        sig_arr = np.asarray(signal)
        if sig_arr.ndim == 1:
            sig_arr = sig_arr[:, None, None]
        elif sig_arr.ndim == 2:
            sig_arr = sig_arr[:, :, None]
        if len(time_arr) < 2 or sig_arr.shape[0] != len(time_arr):
            return
        try:
            # Use mean across positions/frequencies
            sig_for_fft = np.mean(sig_arr, axis=tuple(range(1, sig_arr.ndim)))
            dt = float(time_arr[1] - time_arr[0])
            n_fft = self._spectrum_fft_len(len(sig_for_fft))
            spectrum = np.fft.fftshift(np.fft.fft(sig_for_fft, n=n_fft))
            mag = np.abs(spectrum)
            if mag.size:
                mag_min = float(np.nanmin(mag))
                mag_max = float(np.nanmax(mag))
                if not np.isfinite(mag_min):
                    mag_min = 0.0
                if not np.isfinite(mag_max) or mag_max <= 0:
                    mag_max = 1.0
                self._spectrum_final_range = (mag_min, mag_max * 1.05)
        except Exception:
            self._spectrum_final_range = None

    def _plot_off_resonant_spins(self, time_idx=None) -> bool:
        """Plot a spectrum built directly from the simulated off-resonant spins (no FFT)."""
        if self.last_result is None or self.last_frequencies is None:
            return False
        sig = self.last_result.get("signal")
        mz = self.last_result.get("mz")
        if sig is None or mz is None:
            return False
        sig_arr = np.asarray(sig)
        mz_arr = np.asarray(mz)
        ntime = sig_arr.shape[0]
        if ntime == 0:
            return False

        # Ensure consistent shapes (time, pos, freq)
        if sig_arr.ndim == 1:
            sig_arr = sig_arr[:, None, None]
        elif sig_arr.ndim == 2:
            if (
                self.last_positions is not None
                and sig_arr.shape[1] == self.last_positions.shape[0]
            ):
                sig_arr = sig_arr[:, :, None]
            else:
                sig_arr = sig_arr[:, None, :]

        if mz_arr.ndim == 1:
            mz_arr = mz_arr[:, None, None]
        elif mz_arr.ndim == 2:
            if (
                self.last_positions is not None
                and mz_arr.shape[1] == self.last_positions.shape[0]
            ):
                mz_arr = mz_arr[:, :, None]
            else:
                mz_arr = mz_arr[:, None, :]

        time_axis = (
            self.last_time
            if self.last_time is not None
            else np.arange(ntime, dtype=float)
        )
        if time_idx is None:
            time_idx = ntime - 1
        t_idx = int(max(0, min(time_idx, ntime - 1)))

        freq_axis = np.asarray(self._display_frequency_axis())
        if freq_axis.shape[0] != sig_arr.shape[2]:
            freq_axis = np.linspace(-0.5, 0.5, sig_arr.shape[2])

        pos_count = sig_arr.shape[1]
        spectrum_mode = (
            self.spectrum_mode.currentText()
            if hasattr(self, "spectrum_mode")
            else "Mean only"
        )
        pos_sel = (
            min(self.spectrum_pos_slider.value(), pos_count - 1) if pos_count > 0 else 0
        )

        # Snapshot spectrum at the selected time index
        snapshot_sig = sig_arr[t_idx]  # (npos, nfreq)
        snapshot_mz = mz_arr[t_idx]

        mean_sig = np.mean(snapshot_sig, axis=0) if pos_count > 0 else snapshot_sig
        mean_mz = np.mean(snapshot_mz, axis=0) if pos_count > 0 else snapshot_mz

        selected_sig = mean_sig
        selected_mz = mean_mz
        selected_label = "Mean"

        if spectrum_mode == "Mean + individuals":
            selected_sig = snapshot_sig[pos_sel] if pos_count else mean_sig
            selected_mz = snapshot_mz[pos_sel] if pos_count else mean_mz
            selected_label = f"Pos {pos_sel}"
        elif spectrum_mode == "Individual (select pos)":
            selected_sig = snapshot_sig[pos_sel] if pos_count else mean_sig
            selected_mz = snapshot_mz[pos_sel] if pos_count else mean_mz
            selected_label = f"Pos {pos_sel}"
            mean_sig = None
            mean_mz = None

        self.spectrum_plot.clear()
        selected_components = self.spectrum_component_combo.get_selected_items()

        def get_component(sig_data, mz_data, comp):
            if comp == "Magnitude":
                return np.abs(sig_data)
            if comp == "Phase":
                return np.angle(sig_data) / np.pi
            if comp == "Phase (unwrapped)":
                return np.unwrap(np.angle(sig_data)) / np.pi
            if comp == "Real":
                return np.real(sig_data)
            if comp == "Imaginary":
                return np.imag(sig_data)
            if comp == "Mz":
                return mz_data
            return np.abs(sig_data)

        # Track global limits for scaling
        all_visible_data = []

        # Plot each selected component
        for component in selected_components:
            if mean_sig is not None:
                # Use fixed colors for components in the Mean plot
                color = "c"  # Default Mean Magnitude
                if component == "Real":
                    color = "r"
                elif component == "Imaginary":
                    color = "g"
                elif component == "Phase" or component == "Phase (unwrapped)":
                    color = "y"
                elif component == "Mz":
                    color = "m"

                comp_data = get_component(mean_sig, mean_mz, component)
                all_visible_data.append(comp_data)

                self.spectrum_plot.plot(
                    freq_axis,
                    comp_data,
                    pen=pg.mkPen(color, width=3),
                    name=f"Mean {component}",
                )

            # Selected position plot
            if pos_count > 0:
                sel_color = (
                    self._color_for_index(pos_sel, max(pos_count, 1))
                    if pos_count > 1
                    else "w"
                )

                if len(selected_components) == 1:
                    pen = pg.mkPen(sel_color, width=2)
                else:
                    color = "b"  # Selected Magnitude
                    if component == "Real":
                        color = "r"
                    elif component == "Imaginary":
                        color = "g"
                    elif component == "Phase" or component == "Phase (unwrapped)":
                        color = "y"
                    elif component == "Mz":
                        color = "m"
                    pen = pg.mkPen(color, width=2)

                if component == "Real":
                    pen.setStyle(Qt.DashLine)
                elif component == "Imaginary":
                    pen.setStyle(Qt.DotLine)
                elif component == "Phase (unwrapped)":
                    pen.setStyle(Qt.SolidLine)

                comp_data = get_component(selected_sig, selected_mz, component)
                all_visible_data.append(comp_data)

                self.spectrum_plot.plot(
                    freq_axis,
                    comp_data,
                    pen=pen,
                    name=f"{selected_label} {component}",
                )

        self.spectrum_plot.setLabel("bottom", self._frequency_axis_label())
        y_label = (
            "Signal"
            if len(selected_components) > 1
            else selected_components[0] if selected_components else ""
        )
        if (
            "Phase" in selected_components or "Phase (unwrapped)" in selected_components
        ) and len(selected_components) == 1:
            y_label = f"{selected_components[0]} (units of π)"
        self.spectrum_plot.setLabel("left", y_label)

        if freq_axis is not None and freq_axis.size > 0:
            self.spectrum_plot.setXRange(
                float(np.nanmin(freq_axis)), float(np.nanmax(freq_axis)), padding=0.05
            )

        # Constant Y-limit calculation based on global extrema
        if hasattr(self, "spectrum_global_extrema"):
            selected_extrema_min = []
            selected_extrema_max = []

            for component in selected_components:
                # Use Magnitude extrema for Phase/Phase (unwrapped) if specific ones aren't stored
                lookup_comp = component
                if "Phase" in component:
                    # Special handling for phase is done below
                    continue

                if lookup_comp in self.spectrum_global_extrema:
                    c_min, c_max = self.spectrum_global_extrema[lookup_comp]
                    selected_extrema_min.append(c_min)
                    selected_extrema_max.append(c_max)

            if "Phase (unwrapped)" in selected_components:
                self.spectrum_plot.enableAutoRange(axis=pg.ViewBox.YAxis, enable=True)
            elif "Phase" in selected_components and len(selected_components) == 1:
                self.spectrum_plot.setYRange(-1.1, 1.1, padding=0)
            elif selected_extrema_min or selected_extrema_max:
                data_min = min(selected_extrema_min) if selected_extrema_min else 0.0
                data_max = max(selected_extrema_max) if selected_extrema_max else 1.0

                # If Magnitude is present and no "negative" components, min should be 0
                has_negative_possible = any(
                    c in selected_components for c in ["Real", "Imaginary", "Mz"]
                )

                y_min = 0.0
                if has_negative_possible:
                    y_min = data_min * 1.1 if data_min < 0 else 0.0

                y_max = max(abs(data_max), abs(data_min)) * 1.2
                if y_max <= 0:
                    y_max = 1.2

                self.spectrum_plot.setYRange(y_min, y_max, padding=0)

        export_entry = {
            "frequency": freq_axis,
            "selected_magnitude": np.abs(selected_sig),
            "selected_phase_rad": np.angle(selected_sig),
            "selected_mz": selected_mz,
            "mode": "off_res_spins_freq",
            "time_idx": t_idx,
            "time_s": float(time_axis[t_idx]) if t_idx < len(time_axis) else None,
        }
        if mean_sig is not None:
            export_entry["mean_magnitude"] = np.abs(mean_sig)
            export_entry["mean_phase_rad"] = np.angle(mean_sig)
            export_entry["mean_mz"] = mean_mz
        self._last_spectrum_export = export_entry
        return True

    def _grab_widget_array(
        self, widget: QWidget, target_height: int = None
    ) -> np.ndarray:
        """Grab a Qt widget as an RGB numpy array, optionally scaling height."""
        pixmap = widget.grab()
        image = pixmap.toImage().convertToFormat(QImage.Format_RGBA8888)
        if target_height and target_height > 0:
            image = image.scaledToHeight(target_height, Qt.SmoothTransformation)
        ptr = image.bits()
        ptr.setsize(image.byteCount())
        arr = np.frombuffer(ptr, dtype=np.uint8).reshape(
            (image.height(), image.width(), 4)
        )[:, :, :3]
        return arr

    def _grab_pyqtgraph_array(
        self, plot_widget: pg.PlotWidget, width: int = None, height: int = None
    ) -> np.ndarray:
        """Grab a pyqtgraph plot as an RGB numpy array using its faster internal exporter."""
        import pyqtgraph.exporters

        exporter = pg.exporters.ImageExporter(plot_widget.getPlotItem())
        if width:
            exporter.parameters()["width"] = width
        if height:
            exporter.parameters()["height"] = height

        image = exporter.export(toBytes=True)
        ptr = image.bits()
        ptr.setsize(image.byteCount())
        arr = np.frombuffer(ptr, dtype=np.uint8).reshape(
            (image.height(), image.width(), 4)
        )[:, :, :3]
        return arr

    def _ensure_even_frame(self, frame: np.ndarray) -> np.ndarray:
        """Crop frame to even width/height for video encoders."""
        h, w = frame.shape[:2]
        if h % 2 != 0:
            frame = frame[:-1, :, :]
        if w % 2 != 0:
            frame = frame[:, :-1, :]
        return frame

    def _compute_playback_indices(self, time_array, start_idx, end_idx, fps):
        """Compute indices to match the current playback speed setting."""
        speed_ms_per_s = self.time_control.speed_spin.value()
        if speed_ms_per_s <= 1e-6:
            speed_ms_per_s = 50.0

        t_start = time_array[start_idx]
        t_end = time_array[end_idx]

        # Simulation duration in seconds
        sim_dur_s = t_end - t_start

        # Real duration in seconds = (Sim ms) / (ms/s)
        real_dur_s = (sim_dur_s * 1000.0) / speed_ms_per_s

        # Total frames
        n_frames = int(max(2, np.ceil(real_dur_s * fps)))

        # Target times
        target_times = np.linspace(t_start, t_end, n_frames)

        # Find indices
        indices = np.searchsorted(time_array, target_times)
        indices = np.clip(indices, start_idx, end_idx)

        self.log_message(
            f"Exporting animation: {n_frames} frames to match {speed_ms_per_s} ms/s at {fps} FPS."
        )

        return indices

    def _export_widget_animation(
        self, widgets: list, default_filename: str, before_grab=None
    ):
        """Generic widget-grab animation exporter (GIF/MP4) for plot tabs."""
        if self.last_time is None:
            QMessageBox.warning(
                self, "No Data", "Please run a time-resolved simulation first."
            )
            return
        total_frames = (
            len(self.playback_time)
            if self.playback_time is not None
            else len(self.last_time)
        )
        if total_frames < 2:
            QMessageBox.warning(
                self,
                "No Time Series",
                "Need at least two time points to export animation.",
            )
            return

        dialog = ExportAnimationDialog(
            self,
            total_frames=total_frames,
            default_filename=default_filename,
            default_directory=self._get_export_directory(),
        )
        dialog.mean_only_checkbox.setVisible(False)
        dialog.include_sequence_checkbox.setVisible(False)

        if dialog.exec_() != QDialog.Accepted:
            return
        params = dialog.get_export_params()

        time_array = (
            self.playback_time if self.playback_time is not None else self.last_time
        )
        indices = self._compute_playback_indices(
            time_array, params["start_idx"], params["end_idx"], params["fps"]
        )

        fmt = params["format"]
        filepath = Path(params["filename"])
        if filepath.suffix.lower() != f".{fmt}":
            filepath = filepath.with_suffix(f".{fmt}")
        filepath.parent.mkdir(parents=True, exist_ok=True)

        if vz_imageio is None:
            QMessageBox.warning(
                self,
                "Missing Dependency",
                "Animation export requires the 'imageio' package.",
            )
            return

        exporter = AnimationExporter()
        if fmt == "gif":
            # ImageIO v3 deprecated 'fps' for GIFs, use 'duration' (in ms)
            duration_ms = 1000.0 / params["fps"]
            writer = vz_imageio.get_writer(
                str(filepath), mode="I", duration=duration_ms, format="GIF"
            )
        else:
            writer = vz_imageio.get_writer(
                str(filepath),
                fps=params["fps"],
                format="FFMPEG",
                codec="libx264",
                bitrate=exporter.default_bitrate,
                quality=8,
                macro_block_size=None,
            )

        progress = QProgressDialog(
            "Exporting animation...", "Cancel", 0, len(indices), self
        )
        progress.setWindowModality(Qt.WindowModal)
        progress.setAutoClose(True)
        progress.show()

        was_running = self.anim_timer.isActive()
        current_idx = self.anim_index
        self.anim_timer.stop()

        try:
            ui_update_interval = max(
                1, len(indices) // 50
            )  # keep UI responsive without slowing loop
            for i, idx in enumerate(indices):
                if progress.wasCanceled():
                    raise RuntimeError("Animation export cancelled")
                # Sync all plots/time lines
                self._set_animation_index_from_slider(int(idx))
                if before_grab:
                    try:
                        before_grab(int(idx))
                    except Exception:
                        pass
                QApplication.processEvents()
                frames = []
                target_h = params["height"] if params["height"] else None
                target_w = params["width"] if params["width"] else None
                for w in widgets:
                    if isinstance(w, pg.PlotWidget):
                        frames.append(
                            self._grab_pyqtgraph_array(
                                w, width=target_w, height=target_h
                            )
                        )
                    else:
                        frames.append(
                            self._grab_widget_array(w, target_height=target_h)
                        )
                # Normalize heights to smallest to stack horizontally
                min_h = min(f.shape[0] for f in frames)
                frames = [f if f.shape[0] == min_h else f[:min_h, :, :] for f in frames]
                combined = np.hstack(frames)
                target_w = params["width"] if params["width"] else combined.shape[1]
                target_h_final = (
                    params["height"] if params["height"] else combined.shape[0]
                )
                if target_w != combined.shape[1] or target_h_final != combined.shape[0]:
                    qimg = QImage(
                        combined.data,
                        combined.shape[1],
                        combined.shape[0],
                        combined.strides[0],
                        QImage.Format_RGB888,
                    )
                    # If both width/height are provided, honor exact resolution; otherwise keep aspect
                    aspect_mode = (
                        Qt.IgnoreAspectRatio
                        if (params["width"] and params["height"])
                        else Qt.KeepAspectRatio
                    )
                    qimg = qimg.copy().scaled(
                        target_w, target_h_final, aspect_mode, Qt.SmoothTransformation
                    )
                    ptr = qimg.bits()
                    ptr.setsize(qimg.byteCount())
                    # QImage bits are often 32-bit aligned/padded or RGBA even if Format_RGB888 was requested
                    # Check size to determine channels
                    n_bytes = qimg.byteCount()
                    n_pixels = qimg.width() * qimg.height()
                    n_channels = n_bytes // n_pixels

                    arr = np.frombuffer(ptr, dtype=np.uint8).reshape(
                        (qimg.height(), qimg.width(), n_channels)
                    )
                    # Keep only RGB channels (drop alpha if present)
                    combined = arr[:, :, :3]
                combined = self._ensure_even_frame(combined)
                writer.append_data(combined)
                progress.setValue(i + 1)
                if (i % ui_update_interval) == 0:
                    QApplication.processEvents()
        finally:
            writer.close()
            self._set_animation_index_from_slider(current_idx)
            if was_running:
                self._resume_vector_animation()
            progress.setValue(progress.maximum())

        QMessageBox.information(
            self,
            "Export Successful",
            f"Animation exported successfully:\n{filepath.name}",
        )
        self.log_message(f"Animation exported to {filepath}")

    def _export_magnetization_image(self, default_format="png"):
        """Export magnetization plots as an image."""
        if not self.last_result:
            QMessageBox.warning(self, "No Data", "Please run a simulation first.")
            return

        # Create export dialog with default directory
        export_dir = self._get_export_directory()
        dialog = ExportImageDialog(
            self, default_filename="magnetization", default_directory=export_dir
        )
        dialog.format_combo.setCurrentIndex(["png", "svg", "pdf"].index(default_format))

        if dialog.exec_() == QDialog.Accepted:
            params = dialog.get_export_params()
            exporter = ImageExporter()

            try:
                # Export both plots
                # For now, export them separately (multi-plot export is future work)
                base_path = Path(params["filename"])

                # Export Mxy plot
                mxy_path = base_path.parent / f"{base_path.stem}_mxy{base_path.suffix}"
                result_mxy = exporter.export_pyqtgraph_plot(
                    self.mxy_plot,
                    str(mxy_path),
                    format=params["format"],
                    width=params["width"],
                )

                # Export Mz plot
                mz_path = base_path.parent / f"{base_path.stem}_mz{base_path.suffix}"
                result_mz = exporter.export_pyqtgraph_plot(
                    self.mz_plot,
                    str(mz_path),
                    format=params["format"],
                    width=params["width"],
                )

                if result_mxy and result_mz:
                    self.log_message(
                        f"Exported magnetization plots to:\n  {result_mxy}\n  {result_mz}"
                    )
                    QMessageBox.information(
                        self,
                        "Export Successful",
                        f"Magnetization plots exported successfully:\n\n"
                        f"Mxy: {Path(result_mxy).name}\n"
                        f"Mz: {Path(result_mz).name}",
                    )
                else:
                    self.log_message("Export failed")
                    QMessageBox.warning(
                        self,
                        "Export Failed",
                        "Could not export plots. Check the log for details.",
                    )

            except Exception as e:
                self.log_message(f"Export error: {e}")
                QMessageBox.critical(self, "Export Error", f"An error occurred:\n{e}")

    def _export_magnetization_animation(self):
        """Export magnetization time-series as GIF/MP4."""
        if (
            not self.last_result
            or "mx" not in self.last_result
            or self.last_result["mx"] is None
        ):
            QMessageBox.warning(
                self, "No Data", "Please run a time-resolved simulation first."
            )
            return

        mx = self.last_result["mx"]
        my = self.last_result["my"]
        mz = self.last_result["mz"]
        if mx is None or mx.ndim != 3:
            QMessageBox.warning(
                self, "No Time Series", "Animation export requires time-resolved data."
            )
            return

        time_s = (
            np.asarray(self.last_time)
            if self.last_time is not None
            else np.asarray(self.last_result.get("time", []))
        )
        if time_s is None or len(time_s) == 0 or len(time_s) != mx.shape[0]:
            QMessageBox.warning(
                self,
                "Missing Time",
                "Could not determine time axis for animation export.",
            )
            return

        total_frames = len(time_s)
        dialog = ExportAnimationDialog(
            self,
            total_frames=total_frames,
            default_filename="magnetization",
            default_directory=self._get_export_directory(),
        )
        dialog.mean_only_checkbox.setChecked(self.mean_only_checkbox.isChecked())
        dialog.include_sequence_checkbox.setVisible(False)

        if dialog.exec_() != QDialog.Accepted:
            return

        params = dialog.get_export_params()
        start_idx = min(params["start_idx"], total_frames - 1)
        end_idx = max(start_idx, min(params["end_idx"], total_frames - 1))
        mean_only = params["mean_only"]

        def _select_component(arr):
            if arr.ndim == 3:
                if mean_only:
                    return np.mean(arr, axis=(1, 2))
                return arr[:, 0, 0]
            elif arr.ndim == 2:
                return arr[:, 0]
            return np.asarray(arr)

        mx_trace = _select_component(mx)
        my_trace = _select_component(my)
        mz_trace = _select_component(mz)

        groups = [
            {
                "title": "Transverse Magnetization (Mx/My)",
                "ylabel": "Magnetization",
                "series": [
                    {"data": mx_trace, "label": "Mx", "color": "r"},
                    {"data": my_trace, "label": "My", "color": "g", "style": "--"},
                ],
            },
            {
                "title": "Longitudinal Magnetization (Mz)",
                "ylabel": "Magnetization",
                "series": [{"data": mz_trace, "label": "Mz", "color": "b"}],
            },
        ]

        indices = self._compute_playback_indices(
            time_s, start_idx, end_idx, params["fps"]
        )
        progress = QProgressDialog("Exporting animation...", "Cancel", 0, 100, self)
        progress.setWindowModality(Qt.WindowModal)
        progress.setAutoClose(True)
        progress.show()

        def progress_cb(done, total):
            val = int(done / total * 100) if total else 0
            progress.setValue(val)
            QApplication.processEvents()

        def cancel_cb():
            return progress.wasCanceled()

        exporter = AnimationExporter()
        try:
            result = exporter.export_time_series_animation(
                time_s,
                groups,
                params["filename"],
                fps=params["fps"],
                max_frames=params["max_frames"],
                start_idx=start_idx,
                end_idx=end_idx,
                width=params["width"],
                height=params["height"],
                format=params["format"],
                progress_cb=progress_cb,
                cancel_cb=cancel_cb,
                indices=indices,
            )
            progress.setValue(100)
            if result:
                self.log_message(f"Animation exported to {result}")
                QMessageBox.information(
                    self,
                    "Export Successful",
                    f"Animation exported successfully:\n{Path(result).name}",
                )
        except Exception as e:
            progress.close()
            if isinstance(e, RuntimeError) and "cancelled" in str(e).lower():
                self.log_message("Animation export cancelled by user.")
            else:
                self.log_message(f"Animation export error: {e}")
                QMessageBox.critical(self, "Export Error", f"An error occurred:\n{e}")

    def _export_magnetization_data(self):
        """Export magnetization time series as CSV/NPY/DAT."""
        if not self.last_result or self.last_result.get("mx") is None:
            QMessageBox.warning(
                self, "No Data", "Please run a time-resolved simulation first."
            )
            return
        mx = self.last_result.get("mx")
        my = self.last_result.get("my")
        mz = self.last_result.get("mz")
        if mx is None or my is None or mz is None or mx.ndim != 3:
            QMessageBox.warning(
                self,
                "No Time Series",
                "Data export requires time-resolved magnetization data.",
            )
            return
        time_s = (
            np.asarray(self.last_time)
            if self.last_time is not None
            else np.asarray(self.last_result.get("time", []))
        )
        if time_s is None or len(time_s) != mx.shape[0]:
            QMessageBox.warning(
                self, "Missing Time", "Could not determine time axis for data export."
            )
            return

        path, fmt = self._prompt_data_export_path("magnetization")
        if not path:
            return
        try:
            all_metadata = self._collect_all_parameters()
            result_path = self.dataset_exporter.export_magnetization(
                time_s,
                mx,
                my,
                mz,
                self.last_positions,
                self.last_frequencies,
                str(path),
                format=fmt,
                metadata=all_metadata,
            )
            self.log_message(f"Magnetization data exported to {result_path}")
            QMessageBox.information(
                self,
                "Export Successful",
                f"Magnetization data saved:\n{Path(result_path).name}",
            )
        except Exception as e:
            self.log_message(f"Magnetization data export failed: {e}")
            QMessageBox.critical(
                self, "Export Error", f"Could not export magnetization data:\n{e}"
            )

    def _export_3d_animation(self):
        """Export the 3D vector view as a GIF/MP4."""
        if (
            self.anim_data is None
            or self.playback_time is None
            or len(self.anim_data) < 2
        ):
            QMessageBox.warning(
                self,
                "No Data",
                "3D animation export requires a time-resolved simulation.",
            )
            return
        # Check dependency - use local variable to avoid UnboundLocalError
        imageio_lib = vz_imageio
        if imageio_lib is None:
            try:
                import imageio

                imageio_lib = imageio
            except ImportError as e:
                QMessageBox.critical(
                    self,
                    "Missing Dependency",
                    f"Animation export requires 'imageio'. Install with: pip install imageio imageio-ffmpeg\n\nError: {e}",
                )
                return

        total_frames = len(self.anim_data)
        dialog = ExportAnimationDialog(
            self,
            total_frames=total_frames,
            default_filename="vector3d",
            default_directory=self._get_export_directory(),
        )
        # Mean-only not applicable for 3D view (already uses colored vectors); hide toggle
        dialog.mean_only_checkbox.setVisible(False)

        if dialog.exec_() != QDialog.Accepted:
            return

        params = dialog.get_export_params()
        indices = self._compute_playback_indices(
            self.playback_time, params["start_idx"], params["end_idx"], params["fps"]
        )

        # Prepare writers (main + optional sequence-only)
        fmt = params["format"]
        filepath = Path(params["filename"])
        if filepath.suffix.lower() != f".{fmt}":
            filepath = filepath.with_suffix(f".{fmt}")
        filepath.parent.mkdir(parents=True, exist_ok=True)

        exporter = AnimationExporter()

        def _make_writer(target_path: Path):
            if fmt == "gif":
                # ImageIO v3 deprecated 'fps' for GIFs, use 'duration' (in ms)
                duration_ms = 1000.0 / params["fps"]
                return imageio_lib.get_writer(
                    str(target_path), mode="I", duration=duration_ms, format="GIF"
                )
            return imageio_lib.get_writer(
                str(target_path),
                fps=params["fps"],
                format="FFMPEG",
                codec="libx264",
                bitrate=exporter.default_bitrate,
                quality=8,
                macro_block_size=None,
            )

        writer = _make_writer(filepath)
        seq_writer = None
        seq_filepath = None
        if params.get("include_sequence", False):
            seq_filepath = filepath.with_name(
                f"{filepath.stem}_sequence{filepath.suffix}"
            )
            seq_filepath.parent.mkdir(parents=True, exist_ok=True)
            seq_writer = _make_writer(seq_filepath)

        progress = QProgressDialog(
            "Exporting 3D animation...", "Cancel", 0, len(indices), self
        )
        progress.setWindowModality(Qt.WindowModal)
        progress.setAutoClose(True)
        progress.show()

        # Save state and pause playback to avoid interference
        was_running = self.anim_timer.isActive()
        current_idx = self.anim_index
        self.anim_timer.stop()

        def grab_sequence_frame():
            seq_pixmap = self.sequence_designer.diagram_widget.grab()
            seq_image = seq_pixmap.toImage()
            target_w = params["width"] if params["width"] else seq_image.width()
            target_h = params["height"] if params["height"] else seq_image.height()
            return _qimage_to_rgb(seq_image, target_w=target_w, target_h=target_h)

        def _qimage_to_rgb(image, target_w=None, target_h=None):
            if target_w and target_h:
                image = image.scaled(
                    target_w, target_h, Qt.KeepAspectRatio, Qt.SmoothTransformation
                )
            image = image.convertToFormat(QImage.Format_RGB888)
            ptr = image.bits()
            ptr.setsize(image.byteCount())
            return np.frombuffer(ptr, dtype=np.uint8).reshape(
                (image.height(), image.width(), 3)
            )

        try:
            ui_update_interval = max(1, len(indices) // 50)
            for i, idx in enumerate(indices):
                if progress.wasCanceled():
                    raise RuntimeError("Animation export cancelled")
                self._set_animation_index_from_slider(int(idx))
                QApplication.processEvents()  # Allow UI to update with new vector positions

                # Use fast off-screen rendering for the 3D view
                target_w = (
                    params["width"]
                    if params["width"]
                    else self.mag_3d.gl_widget.width()
                )
                target_h = (
                    params["height"]
                    if params["height"]
                    else self.mag_3d.gl_widget.height()
                )
                frame = self.mag_3d.gl_widget.renderToArray((target_w, target_h))
                frame = self._ensure_even_frame(
                    frame
                )  # Ensure dimensions are even for video codecs
                writer.append_data(frame)
                if seq_writer is not None:
                    seq_frame = grab_sequence_frame()
                    seq_writer.append_data(seq_frame)
                progress.setValue(i + 1)
                QApplication.processEvents()
        finally:
            writer.close()
            if seq_writer is not None:
                seq_writer.close()
            # Restore playback state
            self._set_animation_index_from_slider(current_idx)
            if was_running:
                self._resume_vector_animation()
            progress.setValue(progress.maximum())

        msg = f"3D animation exported successfully:\n{filepath.name}"
        if seq_filepath is not None:
            msg += f"\nSequence diagram exported:\n{seq_filepath.name}"
        QMessageBox.information(self, "Export Successful", msg)
        self.log_message(f"3D animation exported to {filepath}")
        if seq_filepath is not None:
            self.log_message(f"Sequence diagram exported to {seq_filepath}")

    def _export_sequence_diagram_animation(self):
        """Export the sequence diagram only (no combined views)."""
        self._export_widget_animation(
            [self.sequence_designer.diagram_widget], default_filename="sequence"
        )

    def _export_signal_image(self, default_format="png"):
        """Export signal plot as an image."""
        if not self.last_result:
            QMessageBox.warning(self, "No Data", "Please run a simulation first.")
            return

        export_dir = self._get_export_directory()
        dialog = ExportImageDialog(
            self, default_filename="signal", default_directory=export_dir
        )
        dialog.format_combo.setCurrentIndex(["png", "svg", "pdf"].index(default_format))

        if dialog.exec_() == QDialog.Accepted:
            params = dialog.get_export_params()
            exporter = ImageExporter()

            try:
                result = exporter.export_pyqtgraph_plot(
                    self.signal_plot,
                    params["filename"],
                    format=params["format"],
                    width=params["width"],
                )

                if result:
                    self.log_message(f"Exported signal plot to: {result}")
                    QMessageBox.information(
                        self,
                        "Export Successful",
                        f"Signal plot exported successfully:\n{Path(result).name}",
                    )
                else:
                    self.log_message("Export failed")
                    QMessageBox.warning(
                        self,
                        "Export Failed",
                        "Could not export plot. Check the log for details.",
                    )

            except Exception as e:
                self.log_message(f"Export error: {e}")
                QMessageBox.critical(self, "Export Error", f"An error occurred:\n{e}")

    def _export_signal_animation(self):
        """Export received signal as animation."""
        if not self.last_result or "signal" not in self.last_result:
            QMessageBox.warning(
                self, "No Data", "Please run a time-resolved simulation first."
            )
            return

        signal_arr = self.last_result["signal"]
        if signal_arr is None or signal_arr.ndim < 2:
            QMessageBox.warning(
                self, "No Time Series", "Animation export requires time-resolved data."
            )
            return

        time_s = (
            np.asarray(self.last_time)
            if self.last_time is not None
            else np.asarray(self.last_result.get("time", []))
        )
        if time_s is None or len(time_s) == 0:
            QMessageBox.warning(
                self,
                "Missing Time",
                "Could not determine time axis for animation export.",
            )
            return

        # Ensure alignment between time and signal length
        nframes = min(len(time_s), signal_arr.shape[0])
        if nframes < 2:
            QMessageBox.warning(
                self,
                "Insufficient Data",
                "Need at least two time points to export animation.",
            )
            return
        time_s = time_s[:nframes]

        dialog = ExportAnimationDialog(
            self,
            total_frames=nframes,
            default_filename="signal",
            default_directory=self._get_export_directory(),
        )
        dialog.mean_only_checkbox.setChecked(self.mean_only_checkbox.isChecked())
        dialog.include_sequence_checkbox.setVisible(False)
        if dialog.exec_() != QDialog.Accepted:
            return

        params = dialog.get_export_params()
        start_idx = min(params["start_idx"], nframes - 1)
        end_idx = max(start_idx, min(params["end_idx"], nframes - 1))
        mean_only = params["mean_only"]
        indices = self._compute_playback_indices(
            time_s, start_idx, end_idx, params["fps"]
        )

        def _select_signal(arr):
            if arr.ndim == 3:
                if mean_only:
                    return np.mean(arr, axis=(1, 2))
                return arr[:, 0, 0]
            if arr.ndim == 2:
                if mean_only:
                    return np.mean(arr, axis=1)
                return arr[:, 0]
            return np.asarray(arr)

        sig_trace = _select_signal(signal_arr)[:nframes]
        groups = [
            {
                "title": "Signal Magnitude",
                "ylabel": "|S|",
                "series": [{"data": np.abs(sig_trace), "label": "|S|", "color": "c"}],
            },
            {
                "title": "Signal Components",
                "ylabel": "Amplitude",
                "series": [
                    {"data": np.real(sig_trace), "label": "Real", "color": "m"},
                    {
                        "data": np.imag(sig_trace),
                        "label": "Imag",
                        "color": "y",
                        "style": "--",
                    },
                ],
            },
        ]

        progress = QProgressDialog("Exporting animation...", "Cancel", 0, 100, self)
        progress.setWindowModality(Qt.WindowModal)
        progress.setAutoClose(True)
        progress.show()

        def progress_cb(done, total):
            val = int(done / total * 100) if total else 0
            progress.setValue(val)
            QApplication.processEvents()

        def cancel_cb():
            return progress.wasCanceled()

        exporter = AnimationExporter()
        try:
            result = exporter.export_time_series_animation(
                time_s,
                groups,
                params["filename"],
                fps=params["fps"],
                max_frames=params["max_frames"],
                start_idx=start_idx,
                end_idx=end_idx,
                width=params["width"],
                height=params["height"],
                format=params["format"],
                progress_cb=progress_cb,
                cancel_cb=cancel_cb,
                indices=indices,
            )
            progress.setValue(100)
            if result:
                self.log_message(f"Signal animation exported to {result}")
                QMessageBox.information(
                    self,
                    "Export Successful",
                    f"Signal animation exported successfully:\n{Path(result).name}",
                )
        except Exception as e:
            progress.close()
            if isinstance(e, RuntimeError) and "cancelled" in str(e).lower():
                self.log_message("Signal animation export cancelled by user.")
            else:
                self.log_message(f"Signal animation export error: {e}")
                QMessageBox.critical(self, "Export Error", f"An error occurred:\n{e}")

    def _export_signal_data(self):
        """Export received signal traces as CSV/NPY/DAT."""
        if not self.last_result or self.last_result.get("signal") is None:
            QMessageBox.warning(
                self, "No Data", "Please run a time-resolved simulation first."
            )
            return
        signal_arr = self.last_result.get("signal")
        if signal_arr is None or signal_arr.ndim < 2:
            QMessageBox.warning(
                self,
                "No Time Series",
                "Data export requires time-resolved signal data.",
            )
            return

        time_s = (
            np.asarray(self.last_time)
            if self.last_time is not None
            else np.asarray(self.last_result.get("time", []))
        )
        nframes = min(len(time_s), signal_arr.shape[0])
        if nframes < 1:
            QMessageBox.warning(
                self, "Missing Time", "Could not determine time axis for data export."
            )
            return
        time_s = time_s[:nframes]
        signal_arr = signal_arr[:nframes]

        path, fmt = self._prompt_data_export_path("signal")
        if not path:
            return
        try:
            all_metadata = self._collect_all_parameters()
            result_path = self.dataset_exporter.export_signal(
                time_s, signal_arr, str(path), format=fmt, metadata=all_metadata
            )
            self.log_message(f"Signal data exported to {result_path}")
            QMessageBox.information(
                self,
                "Export Successful",
                f"Signal data saved:\n{Path(result_path).name}",
            )
        except Exception as e:
            self.log_message(f"Signal data export failed: {e}")
            QMessageBox.critical(
                self, "Export Error", f"Could not export signal data:\n{e}"
            )

    def _export_spectrum_animation(self):
        """Export spectrum plot animation via widget grab."""

        def updater(idx):
            actual_idx = self._playback_to_full_index(idx)
            self._refresh_spectrum(time_idx=actual_idx, skip_fft=False)

        self._export_widget_animation(
            [self.spectrum_plot], default_filename="spectrum", before_grab=updater
        )

    def _export_spatial_animation(self):
        """Export spatial plots animation via widget grab."""
        self._export_widget_animation(
            [self.spatial_mxy_plot, self.spatial_mz_plot], default_filename="spatial"
        )

    def _export_spectrum_image(self, default_format="png"):
        """Export spectrum plot as an image."""
        if not self.last_result:
            QMessageBox.warning(self, "No Data", "Please run a simulation first.")
            return

        export_dir = self._get_export_directory()
        dialog = ExportImageDialog(
            self, default_filename="spectrum", default_directory=export_dir
        )
        dialog.format_combo.setCurrentIndex(["png", "svg", "pdf"].index(default_format))

        if dialog.exec_() == QDialog.Accepted:
            params = dialog.get_export_params()
            exporter = ImageExporter()

            try:
                result = exporter.export_pyqtgraph_plot(
                    self.spectrum_plot,
                    params["filename"],
                    format=params["format"],
                    width=params["width"],
                )

                if result:
                    self.log_message(f"Exported spectrum plot to: {result}")
                    QMessageBox.information(
                        self,
                        "Export Successful",
                        f"Spectrum plot exported successfully:\n{Path(result).name}",
                    )
                else:
                    self.log_message("Export failed")
                    QMessageBox.warning(
                        self,
                        "Export Failed",
                        "Could not export plot. Check the log for details.",
                    )

            except Exception as e:
                self.log_message(f"Export error: {e}")
                QMessageBox.critical(self, "Export Error", f"An error occurred:\n{e}")

    def _export_spectrum_data(self):
        """Export spectrum data as CSV/NPY/DAT."""
        if self.last_result is None:
            QMessageBox.warning(self, "No Data", "Please run a simulation first.")
            return
        actual_idx = self._current_playback_index()
        self._refresh_spectrum(time_idx=actual_idx, skip_fft=False)
        export_cache = getattr(self, "_last_spectrum_export", None)
        if not export_cache:
            QMessageBox.warning(
                self, "No Spectrum", "Spectrum data is not available for export."
            )
            return

        freq = export_cache.get("frequency")
        if freq is None or len(freq) == 0:
            QMessageBox.warning(
                self, "No Spectrum", "Spectrum data is not available for export."
            )
            return
        series = {
            "selected_magnitude": export_cache.get("selected_magnitude"),
            "selected_phase_rad": export_cache.get("selected_phase_rad"),
        }
        if export_cache.get("mean_magnitude") is not None:
            series["mean_magnitude"] = export_cache.get("mean_magnitude")
        if export_cache.get("mean_phase_rad") is not None:
            series["mean_phase_rad"] = export_cache.get("mean_phase_rad")

        path, fmt = self._prompt_data_export_path("spectrum")
        if not path:
            return
        try:
            result_path = self.dataset_exporter.export_spectrum(
                freq, series, str(path), format=fmt
            )
            self.log_message(f"Spectrum data exported to {result_path}")
            QMessageBox.information(
                self,
                "Export Successful",
                f"Spectrum data saved:\n{Path(result_path).name}",
            )
        except Exception as e:
            self.log_message(f"Spectrum data export failed: {e}")
            QMessageBox.critical(
                self, "Export Error", f"Could not export spectrum data:\n{e}"
            )

    def _export_spatial_image(self, default_format="png"):
        """Export spatial plots as images."""
        if not self.last_result:
            QMessageBox.warning(self, "No Data", "Please run a simulation first.")
            return

        export_dir = self._get_export_directory()
        dialog = ExportImageDialog(
            self, default_filename="spatial", default_directory=export_dir
        )
        dialog.format_combo.setCurrentIndex(["png", "svg", "pdf"].index(default_format))

        if dialog.exec_() == QDialog.Accepted:
            params = dialog.get_export_params()
            exporter = ImageExporter()

            try:
                # Export both spatial plots
                base_path = Path(params["filename"])

                # Export Mxy spatial plot
                mxy_path = base_path.parent / f"{base_path.stem}_mxy{base_path.suffix}"
                result_mxy = exporter.export_pyqtgraph_plot(
                    self.spatial_mxy_plot,
                    str(mxy_path),
                    format=params["format"],
                    width=params["width"],
                )

                # Export Mz spatial plot
                mz_path = base_path.parent / f"{base_path.stem}_mz{base_path.suffix}"
                result_mz = exporter.export_pyqtgraph_plot(
                    self.spatial_mz_plot,
                    str(mz_path),
                    format=params["format"],
                    width=params["width"],
                )

                results = {"Mxy": result_mxy, "Mz": result_mz}
                if not self.spatial_map_widget.isHidden():
                    maps_path = (
                        base_path.parent / f"{base_path.stem}_maps{base_path.suffix}"
                    )
                    results["Maps"] = exporter.export_pyqtgraph_plot(
                        self.spatial_map_widget,
                        str(maps_path),
                        format=params["format"],
                        width=params["width"],
                    )

                if all(results.values()):
                    self.log_message(
                        "Exported spatial plots to:\n"
                        + "\n".join(f"  {path}" for path in results.values())
                    )
                    QMessageBox.information(
                        self,
                        "Export Successful",
                        "Spatial plots exported successfully:\n\n"
                        + "\n".join(
                            f"{name}: {Path(path).name}"
                            for name, path in results.items()
                        ),
                    )
                else:
                    self.log_message("Export failed")
                    QMessageBox.warning(
                        self,
                        "Export Failed",
                        "Could not export plots. Check the log for details.",
                    )

            except Exception as e:
                self.log_message(f"Export error: {e}")
                QMessageBox.critical(self, "Export Error", f"An error occurred:\n{e}")

    def _export_spatial_data(self):
        """Export spatial profiles as CSV/NPY/DAT."""
        if self.last_result is None or self.last_positions is None:
            QMessageBox.warning(self, "No Data", "Please run a simulation first.")
            return
        # Ensure cache reflects current frame
        self.update_spatial_plot_from_last_result(
            time_idx=self._current_playback_index()
        )
        cache = getattr(self, "_last_spatial_export", None)
        if not cache:
            QMessageBox.warning(
                self, "No Spatial Data", "Spatial data is not available for export."
            )
            return

        position = cache.get("position_m")
        mxy = cache.get("mxy")
        mz = cache.get("mz")
        if position is None or mxy is None or mz is None:
            QMessageBox.warning(
                self, "No Spatial Data", "Spatial data is not available for export."
            )
            return

        path, fmt = self._prompt_data_export_path("spatial")
        if not path:
            return
        try:
            result_path = self._write_spatial_export(cache, path, fmt)
            self.log_message(f"Spatial data exported to {result_path}")
            QMessageBox.information(
                self,
                "Export Successful",
                f"Spatial data saved:\n{Path(result_path).name}",
            )
        except Exception as e:
            self.log_message(f"Spatial data export failed: {e}")
            QMessageBox.critical(
                self, "Export Error", f"Could not export spatial data:\n{e}"
            )

    def _write_spatial_export(self, cache: dict, path, fmt: str) -> str:
        """Write the Spatial tab data: a plane or volume as maps over all grid
        positions, a line as profiles along its axis."""
        if cache.get("frequency_view") == "Mean over freqs":
            frequency = "mean over frequencies"
        else:
            frequency = f"index {cache.get('freq_index', 0)}"
        info = {"time_s": cache.get("time_s"), "frequency": frequency}
        if "mxy_map" in cache:
            counts = " x ".join(str(n) for n in reversed(cache["mxy_map"].shape))
            axes = cache["grid_axes"]
            info["grid"] = f"{counts} in {''.join(axes)} ({axes[0]} fastest)"
            info["phase_deg"] = "NaN where |Mxy| < 0.1 % of its maximum"
            return self.dataset_exporter.export_spatial_plane(
                self.last_positions,
                cache["mxy_map"],
                cache["phase_map_deg"],
                cache["mz_map"],
                str(path),
                format=fmt,
                metadata={"spatial": info},
            )
        info["position_axis"] = cache.get("position_axis", "z")
        return self.dataset_exporter.export_spatial(
            cache["position_m"],
            cache["mxy"],
            cache["mz"],
            str(path),
            format=fmt,
            mxy_per_freq=cache.get("mxy_per_freq"),
            mz_per_freq=cache.get("mz_per_freq"),
            metadata={"spatial": info},
        )

    def _update_mag_heatmaps(self):
        """Update magnetization heatmaps (Time vs Position/Frequency)."""
        if self.last_result is None:
            return

        mx_all = self.last_result["mx"]
        my_all = self.last_result["my"]
        mz_all = self.last_result["mz"]
        time_arr = (
            self.last_time
            if self.last_time is not None
            else self.last_result.get("time", None)
        )

        if time_arr is None or mx_all.ndim != 3:
            self.log_message("Heatmap requires time-resolved 3D data")
            return

        ntime, npos, nfreq = mx_all.shape
        indices = _display_time_indices(ntime, limit=8000)
        mx_all, my_all, mz_all = (arr[indices] for arr in (mx_all, my_all, mz_all))
        time_arr = time_arr[indices]
        ntime = len(indices)
        time_ms = time_arr * 1000  # Convert to ms

        # Get view mode
        view_mode = (
            self.mag_view_mode.currentText()
            if hasattr(self, "mag_view_mode")
            else "All positions x freqs"
        )
        selector = (
            self.mag_view_selector.value() if hasattr(self, "mag_view_selector") else 0
        )
        if hasattr(self, "mag_view_selector"):
            self.mag_view_selector.setVisible(True)
            self.mag_view_selector_label.setVisible(True)

        # Determine if view mode selector should be visible
        # Hide selector for single position/frequency cases
        if view_mode == "Positions @ freq" and nfreq == 1:
            # Only one frequency is available for the frequency selector.
            if hasattr(self, "mag_view_selector"):
                self.mag_view_selector.setVisible(False)
                self.mag_view_selector_label.setVisible(False)
        elif view_mode == "Freqs @ position" and npos == 1:
            # Only one position is available for the position selector.
            if hasattr(self, "mag_view_selector"):
                self.mag_view_selector.setVisible(False)
                self.mag_view_selector_label.setVisible(False)
        elif view_mode == "All positions x freqs" and npos * nfreq == 1:
            # Only 1 spin total
            if hasattr(self, "mag_view_selector"):
                self.mag_view_selector.setVisible(False)
                self.mag_view_selector_label.setVisible(False)

        # Get component selection
        component = (
            self.mag_component.currentText()
            if hasattr(self, "mag_component")
            else "Magnitude"
        )

        # Prepare data slices based on view mode
        y_min, y_max = 0, 0

        if view_mode == "Positions @ freq":
            # Show all positions at selected frequency
            fi = min(selector, nfreq - 1)
            mx_slice = mx_all[:, :, fi]  # (ntime, npos)
            my_slice = my_all[:, :, fi]
            mz_slice = mz_all[:, :, fi]

            n_y = npos
            y_label, pos_vals = self._position_plot_axis()
            if pos_vals is not None and len(pos_vals) == npos:
                y_min, y_max = pos_vals[0], pos_vals[-1]
            else:
                y_min, y_max = 0, npos

        elif view_mode == "Freqs @ position":
            # Show all frequencies at selected position
            pi = min(selector, npos - 1)
            mx_slice = mx_all[:, pi, :]  # (ntime, nfreq)
            my_slice = my_all[:, pi, :]
            mz_slice = mz_all[:, pi, :]

            y_label = self._frequency_axis_label()
            n_y = nfreq
            display_frequencies = self._display_frequency_axis()
            if display_frequencies is not None:
                y_min, y_max = display_frequencies[0], display_frequencies[-1]
            else:
                y_label = "Frequency Index"
                y_min, y_max = 0, nfreq
        else:
            # Show all spins (flatten position x frequency)
            mx_slice = mx_all.reshape(ntime, -1)  # (ntime, npos*nfreq)
            my_slice = my_all.reshape(ntime, -1)
            mz_slice = mz_all.reshape(ntime, -1)
            y_label = "Spin Index (pos×freq)"
            n_y = npos * nfreq
            y_min, y_max = 0, n_y

        # Handle degenerate range
        if np.isclose(y_min, y_max):
            y_max = y_min + (1.0 if n_y <= 1 else n_y)

        # Compute the selected component
        if component == "Magnitude":
            mxy_data = np.sqrt(mx_slice**2 + my_slice**2)  # (ntime, n_y)
            mz_data = np.abs(mz_slice)  # (ntime, n_y)
            mxy_title = "|Mxy| Heatmap"
            mz_title = "|Mz| Heatmap"
        elif component == "Real (Mx/Re)":
            mxy_data = mx_slice  # (ntime, n_y)
            mz_data = mz_slice  # (ntime, n_y)
            mxy_title = "Mx Heatmap"
            mz_title = "Mz Heatmap"
        elif component == "Imaginary (My/Im)":
            mxy_data = my_slice  # (ntime, n_y)
            mz_data = mz_slice  # (ntime, n_y)
            mxy_title = "My Heatmap"
            mz_title = "Mz Heatmap"
        elif component == "Phase":
            mxy_data = np.angle(mx_slice + 1j * my_slice)  # (ntime, n_y)
            mz_data = mz_slice  # (ntime, n_y)
            mxy_title = "Mxy Phase Heatmap"
            mz_title = "Mz Heatmap"
        elif component == "Mz":
            mxy_data = mz_slice  # (ntime, n_y)
            mz_data = mz_slice  # (ntime, n_y)
            mxy_title = "Mz Heatmap"
            mz_title = "Mz Heatmap"
        else:
            # Default to magnitude
            mxy_data = np.sqrt(mx_slice**2 + my_slice**2)
            mz_data = np.abs(mz_slice)
            mxy_title = "|Mxy| Heatmap"
            mz_title = "|Mz| Heatmap"

        # Update Mxy heatmap
        # pyqtgraph ImageItem convention: data[row, col] where row=Y, col=X
        # We have mxy_data as (ntime, n_y) meaning data[time, spin]
        # We want: X-axis = Time, Y-axis = Spin/Pos/Freq
        # So we need to transpose to get data[spin, time] = data[Y, X]
        self.mxy_heatmap_item.setImage(
            mxy_data.T, autoLevels=True, axisOrder="row-major"
        )
        # Now set the coordinate mapping using setRect(x, y, width, height)
        self.mxy_heatmap_item.setRect(
            time_ms[0], y_min, time_ms[-1] - time_ms[0], y_max - y_min
        )
        self.mxy_heatmap.setLabel("left", y_label)
        self.mxy_heatmap.setLabel("bottom", "Time", "ms")
        self.mxy_heatmap.setTitle(mxy_title)
        # Set view limits to show only actual data
        self.mxy_heatmap.setXRange(time_ms[0], time_ms[-1], padding=0)
        self.mxy_heatmap.setYRange(y_min, y_max, padding=0)

        # Update Mz heatmap
        self.mz_heatmap_item.setImage(mz_data.T, autoLevels=True, axisOrder="row-major")
        self.mz_heatmap_item.setRect(
            time_ms[0], y_min, time_ms[-1] - time_ms[0], y_max - y_min
        )
        self.mz_heatmap.setLabel("left", y_label)
        self.mz_heatmap.setLabel("bottom", "Time", "ms")
        self.mz_heatmap.setTitle(mz_title)
        # Set view limits to show only actual data
        self.mz_heatmap.setXRange(time_ms[0], time_ms[-1], padding=0)
        self.mz_heatmap.setYRange(y_min, y_max, padding=0)

    def _update_signal_heatmaps(self):
        """Update signal heatmaps (Time vs Position/Frequency)."""
        if self.last_result is None:
            return

        signal_all = self.last_result["signal"]
        time_arr = (
            self.last_time
            if self.last_time is not None
            else self.last_result.get("time", None)
        )

        if time_arr is None or signal_all.ndim != 3:
            self.log_message("Heatmap requires time-resolved 3D data")
            return

        ntime, npos, nfreq = signal_all.shape
        indices = _display_time_indices(ntime, limit=8000)
        signal_all, time_arr = signal_all[indices], time_arr[indices]
        ntime = len(indices)
        time_ms = time_arr * 1000  # Convert to ms

        # Get view mode
        view_mode = (
            self.signal_view_mode.currentText()
            if hasattr(self, "signal_view_mode")
            else "All positions x freqs"
        )
        selector = (
            self.signal_view_selector.value()
            if hasattr(self, "signal_view_selector")
            else 0
        )
        if hasattr(self, "signal_view_selector"):
            self.signal_view_selector.setVisible(True)
            self.signal_view_selector_label.setVisible(True)

        # Determine if view mode selector should be visible
        # Hide selector for single position/frequency cases
        if view_mode == "Positions @ freq" and nfreq == 1:
            # Only one frequency is available for the frequency selector.
            if hasattr(self, "signal_view_selector"):
                self.signal_view_selector.setVisible(False)
                self.signal_view_selector_label.setVisible(False)
        elif view_mode == "Freqs @ position" and npos == 1:
            # Only one position is available for the position selector.
            if hasattr(self, "signal_view_selector"):
                self.signal_view_selector.setVisible(False)
                self.signal_view_selector_label.setVisible(False)
        elif view_mode == "All positions x freqs" and npos * nfreq == 1:
            # Only 1 spin total
            if hasattr(self, "signal_view_selector"):
                self.signal_view_selector.setVisible(False)
                self.signal_view_selector_label.setVisible(False)

        # Get component selection
        component = (
            self.signal_component.currentText()
            if hasattr(self, "signal_component")
            else "Magnitude"
        )

        # Prepare data slices based on view mode
        y_min, y_max = 0, 0

        if view_mode == "Positions @ freq":
            # Show all positions at selected frequency
            fi = min(selector, nfreq - 1)
            signal_slice = signal_all[:, :, fi]  # (ntime, npos)

            n_y = npos
            y_label, pos_vals = self._position_plot_axis()
            if pos_vals is not None and len(pos_vals) == npos:
                y_min, y_max = pos_vals[0], pos_vals[-1]
            else:
                y_min, y_max = 0, npos

        elif view_mode == "Freqs @ position":
            # Show all frequencies at selected position
            pi = min(selector, npos - 1)
            signal_slice = signal_all[:, pi, :]  # (ntime, nfreq)

            y_label = self._frequency_axis_label()
            n_y = nfreq
            display_frequencies = self._display_frequency_axis()
            if display_frequencies is not None:
                y_min, y_max = display_frequencies[0], display_frequencies[-1]
            else:
                y_label = "Frequency Index"
                y_min, y_max = 0, nfreq
        else:
            # Show all spins (flatten position x frequency)
            signal_slice = signal_all.reshape(ntime, -1)  # (ntime, npos*nfreq)
            y_label = "Spin Index (pos×freq)"
            n_y = npos * nfreq
            y_min, y_max = 0, n_y

        # Handle degenerate range
        if np.isclose(y_min, y_max):
            y_max = y_min + (1.0 if n_y <= 1 else n_y)

        # Compute the selected component
        if component == "Magnitude":
            signal_data = np.abs(signal_slice)  # (ntime, n_y)
            title = "|Signal| Heatmap"
        elif component == "Real":
            signal_data = np.real(signal_slice)  # (ntime, n_y)
            title = "Re(Signal) Heatmap"
        elif component == "Imaginary":
            signal_data = np.imag(signal_slice)  # (ntime, n_y)
            title = "Im(Signal) Heatmap"
        elif component == "Phase":
            signal_data = np.angle(signal_slice)  # (ntime, n_y)
            title = "Phase(Signal) Heatmap"
        else:
            # Default to magnitude
            signal_data = np.abs(signal_slice)
            title = "|Signal| Heatmap"

        # Update signal heatmap
        # pyqtgraph ImageItem convention: data[row, col] where row=Y, col=X
        # We have signal_data as (ntime, n_y) meaning data[time, spin]
        # We want: X-axis = Time, Y-axis = Spin
        # So we need to transpose to get data[spin, time] = data[Y, X]
        self.signal_heatmap_item.setImage(
            signal_data.T, autoLevels=True, axisOrder="row-major"
        )
        # Set proper scale and position
        self.signal_heatmap_item.setRect(
            time_ms[0], y_min, time_ms[-1] - time_ms[0], y_max - y_min
        )
        self.signal_heatmap.setLabel("left", y_label)
        self.signal_heatmap.setLabel("bottom", "Time", "ms")
        self.signal_heatmap.setTitle(title)
        # Set view limits to show only actual data
        self.signal_heatmap.setXRange(time_ms[0], time_ms[-1], padding=0)
        self.signal_heatmap.setYRange(y_min, y_max, padding=0)

    # === TUTORIAL METHODS ===

    def record_tutorial(self):
        from PyQt5.QtWidgets import QInputDialog

        name, ok = QInputDialog.getText(self, "New Tutorial", "Enter tutorial name:")
        if ok and name:
            self.current_tutorial_name = name
            self.tutorial_manager.start_recording()
            self.statusBar().showMessage(f"Recording tutorial: {name}...")
            self.stop_tut_action.setEnabled(True)

    def load_tutorial_dialog(self):
        folder = os.path.join(os.getcwd(), "tutorials")
        if not os.path.exists(folder):
            os.makedirs(folder)

        path, _ = QFileDialog.getOpenFileName(
            self, "Load Tutorial", folder, "JSON Files (*.json)"
        )
        if path:
            name = Path(path).stem
            if self.tutorial_manager.load_tutorial(name):
                self._show_tutorial_overlay()
                self.tutorial_manager.start_playback()
                self.stop_tut_action.setEnabled(True)
                self.statusBar().showMessage(f"Playing tutorial: {name}")
            else:
                QMessageBox.warning(self, "Error", f"Could not load tutorial: {name}")

    def _show_tutorial_overlay(self):
        if self.tutorial_overlay is None:
            self.tutorial_overlay = TutorialOverlay(self)
            self.tutorial_overlay.next_clicked.connect(self.tutorial_manager.next_step)
            self.tutorial_overlay.prev_clicked.connect(self.tutorial_manager.prev_step)
            self.tutorial_overlay.stop_clicked.connect(self.stop_tutorial)

        # Position in top-right corner
        geo = self.geometry()
        x = geo.x() + geo.width() - 300
        y = geo.y() + 100
        self.tutorial_overlay.move(x, y)
        self.tutorial_overlay.show()

    def stop_tutorial(self):
        if self.tutorial_manager.is_recording:
            steps = self.tutorial_manager.stop_recording()
            if hasattr(self, "current_tutorial_name"):
                path = self.tutorial_manager.save_tutorial(self.current_tutorial_name)
                QMessageBox.information(
                    self, "Tutorial Saved", f"Saved {len(steps)} steps to:\n{path}"
                )
            self.statusBar().showMessage("Recording stopped.")
        elif self.tutorial_manager.is_playing:
            self.tutorial_manager.stop_playback()
            self.statusBar().showMessage("Tutorial playback stopped.")

        if self.tutorial_overlay:
            self.tutorial_overlay.hide()
            self.tutorial_overlay = None

        self.stop_tut_action.setEnabled(False)

    def _on_tutorial_step(self, current, total):
        msg = f"Tutorial Step {current + 1}/{total}"
        self.statusBar().showMessage(msg)
        if self.tutorial_overlay:
            instruction = self.tutorial_manager.get_current_instruction()
            description = self.tutorial_manager.get_current_description()
            self.tutorial_overlay.update_step(current, total, instruction, description)

    def _on_tutorial_finished(self):
        self.statusBar().showMessage("Tutorial Completed!")
        self.stop_tut_action.setEnabled(False)
        if self.tutorial_overlay:
            self.tutorial_overlay.hide()
            self.tutorial_overlay = None
        QMessageBox.information(self, "Tutorial", "Tutorial Completed!")

    def show_about(self):
        """Show about dialog."""
        QMessageBox.about(
            self,
            "About Bloch Simulator",
            "Bloch Equation Simulator\n\n"
            "A Python implementation of the Bloch equation solver\n"
            "originally developed by Brian Hargreaves.\n\n"
            "This GUI provides interactive visualization and\n"
            "parameter control for MRI pulse sequence simulation.\n\n"
            f"Version {__version__}\n"
            f"Python {sys.version_info.major}.{sys.version_info.minor}."
            f"{sys.version_info.micro}",
        )


def _remember_system_style(app) -> str:
    """Remember the style Qt selected before the application overrides it."""
    remembered = app.property(_SYSTEM_STYLE_PROPERTY)
    if remembered:
        return str(remembered)
    style_name = str(app.style().objectName())
    app.setProperty(_SYSTEM_STYLE_PROPERTY, style_name)
    return style_name


def _apply_platform_style(
    app,
    platform=None,
    *,
    style_mode=INTERFACE_STYLE_DEFAULT,
    system_style_name=None,
    accent=None,
):
    """Apply the selected appearance: a light or dark theme, or native."""
    return apply_appearance(
        app,
        style_mode,
        system_style_name=system_style_name,
        platform=platform,
        accent=accent,
    )


def main():
    """Main entry point for the GUI application."""
    # pyqtgraph 0.14 caches shader programs at class level.  The application
    # creates several GLViewWidgets, so their contexts must share those shader
    # resources; otherwise a shader compiled by one view is invalid when a
    # second view calls glUseProgram (GL_INVALID_OPERATION / error 1282).
    # Qt requires this attribute to be enabled before QApplication is created.
    QApplication.setAttribute(Qt.AA_ShareOpenGLContexts)
    app = QApplication(sys.argv)
    install_decimal_point_locale(app)
    install_spin_box_wheel_guard(app)

    system_style_name = _remember_system_style(app)
    settings = QSettings("BlochSimulator", "BlochSimulator")
    _apply_platform_style(
        app,
        style_mode=settings.value("interface/style", INTERFACE_STYLE_DEFAULT),
        system_style_name=system_style_name,
        accent=normalize_accent(settings.value("interface/accent_color", "")),
    )
    install_input_feedback(app)

    # Create and show main window
    window = BlochSimulatorGUI()
    window.show()

    sys.exit(app.exec_())
