"""Integrated desktop UI for event-based 3D sequence simulation."""

from __future__ import annotations

import html
import inspect
import copy
import dataclasses
import math
import re
import sys
import tempfile
import time
from dataclasses import dataclass, replace
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace
from typing import Optional
from uuid import uuid4

import numpy as np
import pyqtgraph as pg
from PyQt5.QtCore import QProcess, QRectF, Qt, QThread, QTimer, pyqtSignal
from PyQt5.QtGui import QColor, QKeySequence
from PyQt5.QtWidgets import (
    QAbstractItemView,
    QApplication,
    QCheckBox,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QFrame,
    QGridLayout,
    QGroupBox,
    QHeaderView,
    QHBoxLayout,
    QInputDialog,
    QLabel,
    QLineEdit,
    QMenu,
    QMessageBox,
    QPushButton,
    QProgressBar,
    QScrollArea,
    QSizePolicy,
    QSlider,
    QSpinBox,
    QStackedWidget,
    QSplitter,
    QStyle,
    QStyledItemDelegate,
    QStyleOptionComboBox,
    QStylePainter,
    QTabWidget,
    QTableWidget,
    QTableWidgetItem,
    QTextEdit,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from ..memory import MEMORY_ERROR_PREFIX
from ..kernel_capabilities import (
    DYNAMIC_KERNEL_NAMES,
    SEQUENCE_KERNEL_NAMES,
    SPIN_MAJOR_DISABLED_REASON,
    canonical_kernel_name,
)
from ..default_phantoms import (
    DEFAULT_COMPOUNDS,
    build_default_phantom,
    default_phantom_grid,
    default_single_voxel_grid,
    is_default_phantom,
)
from ..phantom import Phantom
from ..phantom_loop import phantom_loop_parameters, phantom_with_parameter
from ..probe_notebook import write_probe_loader_notebook
from ..project_notebook import write_project_loader_notebook
from ..notebook_exporter import export_pulseq_generation_notebook
from ..paths import workspace_directory
from ..project_naming import ProjectExportNamer, project_timestamp
from ..spectral_phantom import SpectralPhantom
from ..dynamic_phantom import DynamicSpectralPhantom
from ..sequence import (
    ADCEvent,
    PRESS_REFOCUSING_PULSE_TYPES,
    CartesianAcquisition,
    CartesianAcquisitionFrames,
    CartesianAcquisitionVolumes,
    EncodingFrame,
    SpiralAcquisition,
    SpectroscopicAcquisition,
    RFEvent,
    SequenceCompiler,
    SequenceProbeResult,
    SequenceProgram,
    ScannerParameters,
    SpectralSpatialPulseLibrary,
    SpectralSpatialSchedule,
    SpectralSpatialScheduleEntry,
    SpinSampling,
    analyze_adc_moment_train,
    analyze_repeated_spoiler_train,
    coherence_pathways_from_program,
    declares_ideal_spoilers,
    deduplicate_observations,
    ernst_angle_deg,
    estimate_dynamic_timestep_error,
    estimate_timestep_error,
    infer_cartesian_acquisition,
    infer_cartesian_acquisition_frames,
    infer_cartesian_acquisition_volumes,
    infer_spectroscopic_acquisition,
    infer_spiral_acquisition,
    load_pulseq,
    load_scanner_parameters,
    make_pulseq_bssfp,
    make_pulseq_csi,
    make_pulseq_epsi_mge,
    make_pulseq_epi,
    make_pulseq_flash,
    make_pulseq_inversion_recovery,
    make_pulseq_slice_selection,
    make_pulseq_me_bssfp,
    make_pulseq_press,
    make_pulseq_rare,
    make_pulseq_diffusion_epi,
    make_pulseq_fair_asl,
    RARE_REFOCUSING_PULSE_TYPES,
    make_pulseq_slice_fid,
    make_pulseq_radial_me_bssfp,
    make_pulseq_spectral_selective_bssfp,
    make_pulseq_spiral,
    migrate_spectral_spatial_state,
    recommend_spin_grid,
    recommend_spin_grid_for_pathways,
    recommend_spin_grid_for_phase_train,
    slice_inversion_times,
    timestep_error_inputs,
    variable_flip_angle_schedule,
    weighted_pathway_sampling_error,
)
from ..sequence.bruker_export import suggest_bruker_method
from ..sequence.compiler import IDEAL_SPOILER_DEFINITION
from ..sequence.convergence import DEFAULT_TIMESTEP_ERROR_INTERVAL_BUDGET
from ..sequence.gradient_load import GradientLoadEstimate
from ..sequence.encoding_order import (
    AXIS_ORDERS,
    ELLIPTICAL_CENTRIC,
    PAIRED_ORDERS,
    TWO_AXIS_ORDERS,
)
from ..sequence.encoding import (
    _axis_vector,
    numeric_definition_array,
    resolve_encoding_frame,
    slice_package_positions,
)
from ..sequence.export_bundle import existing_export_targets, perform_sequence_export
from ..sequence.internal_fid import make_internal_fid
from ..sequence.inversion_recovery import default_inversion_recovery_repetitions
from ..sequence.parameter_loop import (
    MAX_PARAMETER_LOOP_POINTS,
    manual_parameter_loop_values,
    parameter_loop_values,
)
from ..sequence.reference_scan import coil_dependent
from ..sequence.receiver import (
    ReceiverNoise,
    apply_receiver_noise,
    ideal_fid_amplitude,
    receiver_acquisition_metadata,
    with_voxel_volume_weighting,
)
from ..sequence.spin_sampling import phantom_voxel_basis_m
from ..phantom_polarization import rebase_phantom_polarization
from ..sequence.signal_units import (
    SignalDisplay,
    display_result,
    noise_only_result,
    normalize_signal_unit,
    realized_noise_std,
    signal_display,
)
from ..sequence.rf_pulses import (
    RF_PULSE_TYPE_LABELS,
    analytic_rf_shape_parameter,
    design_rf_envelope,
    rf_envelope_time_bandwidth_product,
)
from ..simulator import BlochSimulator, resolve_num_threads
from ..units import (
    NUCLEUS_GAMMA_HZ_PER_T,
    gradient_hz_per_m_to_t_per_m,
    ppm_to_hz,
    rf_gauss_to_hz,
    rf_hz_to_gauss_for_nucleus,
)
from .controls import UniversalTimeControl
from .default_settings import (
    DEFAULT_SEQUENCE_TIMESTEP_US,
    SEQUENCE_TIMESTEP_TOOLTIP,
    TIMESTEP_ERROR_DYNAMIC_RUNTIME_FRACTION,
    TIMESTEP_ERROR_DYNAMIC_SECONDS_PER_INTERVAL,
    TIMESTEP_ERROR_MIN_INTERVALS,
    TIMESTEP_ERROR_NOTE_THRESHOLD,
    TIMESTEP_ERROR_RUNTIME_FRACTION,
    TIMESTEP_ERROR_SECONDS_PER_INTERVAL,
)
from .dialogs import PulseImportDialog
from .metabolite_excitation_plan import MetaboliteExcitationPlanDialog
from .spectral_spatial_designer import (
    SpectralSpatialPulseDesignerDialog,
    SpectralSpatialScheduleDialog,
)
from .magnetization_viewer import MagnetizationViewer
from .motion_controls import MotionPresetWidget
from .run_progress import (
    LoopProgressEstimator,
    RunProgressEstimator,
    format_duration as _format_duration,
)
from .spectral_target_table import SpectralTargetTable
from .spin_minimum import ZeroToMinimum, minimum_ms_from_message, spin_boxes
from .spoiling_analysis_view import SpoilingAnalysisSnapshot, SpoilingAnalysisView
from .kspace_view import KSpaceContext, KSpaceView
from .psf_analysis_view import PSFAnalysisContext, PSFAnalysisView
from .plot_export import install_plot_context_export, make_export_button
from .plot_interaction import AXIS_ZOOM_TOOLTIP
from .probe_viewers import SequenceProbeSpatialViewer, SequenceProbeSpectrumViewer
from .project_export_dialog import ProjectExportNamingWidget
from .diffusion_perfusion_analysis import (
    DiffusionPerfusionAnalysisView,
    analysis_kind,
    analyze_diffusion_perfusion,
)
from .reconstruction_explorer import SequenceReconstructionExplorer
from .sequence_geometry_viewer import (
    OFFSET_ROLES,
    STALE_SEQUENCE_MESSAGE,
    SequenceGeometry,
    SequenceGeometryViewer,
    sequence_geometry_from_definitions,
)
from .receiver_noise import ReceiverNoiseWidget
from .sequence_presets import (
    STARTUP_PRESET_KEY,
    SequencePresetStore,
    apply_sequence_preset,
    capture_sequence_preset,
    read_preset_file,
    write_preset_file,
)
from .sequence_export_dialog import SequenceExportDialog
from .simulation_explorer import SessionSimulationRun
from .styles import (
    BOLD_GROUP_TITLES_STYLE,
    RESULT_READY_TAB_COLOR,
    RUN_BUTTON_ACCENT_STYLE,
    ProgressAccent,
)
from .theme import set_tone, tone_of
from .volume_viewer import (
    SequenceMagnetizationAnimationViewer,
    SequenceResultVolumeViewer,
)
from .widgets import (
    IMAGE_CANVAS_BACKGROUND,
    CollapsibleSection,
    GroupedComboBox,
    HeaderTabWidget,
    compact_image_histogram,
    install_tab_bar_wheel_scroll,
    style_image_item,
)
from .default_settings import WorkspaceDefaults, load_kernel_settings
from .fundamental_inputs import (
    B0_REASON,
    NUCLEUS_REASON,
    REFERENCE_REASON,
    ConfirmedComboBox,
    ConfirmedDoubleSpinBox,
)
from ..simulation_defaults import DEFAULT_SIMULATION_TIMESTEP_S


# Run progress is drawn in permille so time extrapolation moves smoothly.
RUN_PROGRESS_SCALE = 1000

# File filters of the Pulseq export dialog; the Export menu preselects one.
PULSEQ_EXPORT_BOTH_FILTER = "Pulseq + Jupyter notebook (*.seq)"
PULSEQ_EXPORT_SEQUENCE_FILTER = "Pulseq sequence only (*.seq)"
PULSEQ_EXPORT_NOTEBOOK_FILTER = "Jupyter notebook only (*.ipynb)"

# Display names of the subvoxel spin-grid methods in diagnostics.
_SPIN_GRID_METHOD_LABELS = {
    "midpoint": "regular midpoint",
    "stratified": "jittered stratified",
}


class _DisplayTextDelegate(QStyledItemDelegate):
    """Popup delegate that shows a combo's display overrides."""

    def __init__(self, combo):
        super().__init__(combo)
        self._combo = combo

    def initStyleOption(self, option, index):
        super().initStyleOption(option, index)
        override = self._combo.display_text(index.data())
        if override is not None:
            option.text = override


class _RfPulseTypeComboBox(QComboBox):
    """Combo box whose items can be shown under a different visible label.

    ``currentText()`` keeps returning the stable item text that presets and
    builders rely on; only the painted label changes.
    """

    def __init__(self, parent=None):
        super().__init__(parent)
        self._display_overrides = {}
        self.setItemDelegate(_DisplayTextDelegate(self))

    def display_text(self, item_text):
        return self._display_overrides.get(item_text)

    def set_display_text(self, item_text, display_text=None):
        if display_text is None:
            self._display_overrides.pop(item_text, None)
        else:
            self._display_overrides[item_text] = str(display_text)
        self.updateGeometry()
        self.update()

    def displayed_text(self):
        override = self.display_text(self.currentText())
        return self.currentText() if override is None else override

    def paintEvent(self, event):
        override = self.display_text(self.currentText())
        if override is None:
            super().paintEvent(event)
            return
        painter = QStylePainter(self)
        option = QStyleOptionComboBox()
        self.initStyleOption(option)
        option.currentText = override
        painter.drawComplexControl(QStyle.CC_ComboBox, option)
        painter.drawControl(QStyle.CE_ComboBoxLabel, option)


def _left_aligned_form(parent=None):
    """Create a form whose parameter names read from the left edge."""
    form = QFormLayout(parent)
    form.setLabelAlignment(Qt.AlignLeft | Qt.AlignVCenter)
    return form


_ENCODING_ORDER_LABELS = {ELLIPTICAL_CENTRIC: "elliptical centric"}
# Signal weighting choices; index 1 (physical) is the default.
SIGNAL_WEIGHTING_RELATIVE = "Relative (sum of spin densities)"
SIGNAL_WEIGHTING_PHYSICAL = "Physical (voxel volume, 3D)"

_ENCODING_ORDER_TOOLTIP = (
    "Chronological phase-encoding order. Linear runs -N/2 ... N/2-1, centric "
    "0, -1, +1, -2, +2, ... . Two axes combine one mode per axis (first-second); "
    "the inner-loop axis runs through all its steps before the other advances. "
    "Elliptical centric sorts all steps by their k-space radius."
)


def _encoding_order_combo(orders, *, aliases=None) -> QComboBox:
    """Return a phase-encoding order combo holding canonical names as data."""
    combo = QComboBox()
    for name in orders:
        combo.addItem(_ENCODING_ORDER_LABELS.get(name, name), name)
    combo.setToolTip(_ENCODING_ORDER_TOOLTIP)
    if aliases:
        # Saved projects and presets name these items by their older texts.
        combo.setProperty("state_aliases", dict(aliases))
    return combo


def _encoding_inner_axis_combo(axis_names, order_combo: QComboBox) -> QComboBox:
    """Return the inner-loop axis combo, enabled for the paired orders only."""
    combo = QComboBox()
    combo.addItems(list(axis_names))
    combo.setToolTip(
        "Phase-encoding axis of the inner loop of a paired order; joint orders "
        "such as elliptical centric ignore it"
    )

    def update(*_):
        combo.setEnabled(order_combo.currentData() in PAIRED_ORDERS)

    order_combo.currentIndexChanged.connect(update)
    update()
    return combo


def _add_form_section(form: QFormLayout, title: str) -> None:
    """Add a compact horizontal separator and bold section title to a form."""
    separator = QFrame()
    separator.setFrameShape(QFrame.HLine)
    separator.setFrameShadow(QFrame.Sunken)
    label = QLabel(str(title))
    label.setObjectName("sequence_section_title")
    font = label.font()
    font.setBold(True)
    label.setFont(font)
    form.addRow(separator)
    form.addRow(label)


# Rows that rarely change between scans; they fold into "Advanced".
_ADVANCED_ROW_PATTERN = re.compile(
    r"_(read|phase|slice|partition)_gradient_axis$"
    r"|_rf_spoiling_increment_deg$"
    r"|_auto_spoiler$"
    r"|_spoiler_cycles_per_(slice|voxel)$"
    r"|_spoiler_duration_ms$"
)


def _shown_within(widget: QWidget, ancestor: QWidget) -> bool:
    """Like ``isVisibleTo`` but a folded section still counts as shown."""
    while widget is not None and widget is not ancestor:
        if widget.isHidden() and not widget.property(CollapsibleSection.BODY_PROPERTY):
            return False
        widget = widget.parentWidget()
    return widget is ancestor


def _set_form_row_visible(form: QFormLayout, field: QWidget, visible: bool) -> None:
    """Show or collapse a labelled form row as one UI unit."""
    label = form.labelForField(field)
    if label is not None:
        label.setVisible(bool(visible))
    field.setVisible(bool(visible))


def _representative_sample_indices(values, max_samples):
    """Select raster cells without losing event endpoints or extrema."""
    values = np.asarray(values)
    count = int(values.size)
    max_samples = max(2, int(max_samples))
    if count <= max_samples:
        return np.arange(count, dtype=int)
    base_count = max(2, max_samples - 2)
    selected = set(np.linspace(0, count - 1, base_count, dtype=int))
    selected.add(int(np.argmin(values)))
    selected.add(int(np.argmax(values)))
    return np.asarray(sorted(selected), dtype=int)


def _sequence_preview_range_ms(program):
    """Use one declared TR without guessing repetition boundaries from RF pulses."""
    duration_s = max(float(program.duration_s), 1e-9)
    definitions = {
        str(key).lower(): value
        for key, value in program.metadata.get("definitions", {}).items()
    }
    for name in ("tr", "repetitiontime"):
        try:
            values = np.asarray(definitions.get(name), dtype=float).reshape(-1)
            repetition_s = float(values[0]) if values.size == 1 else np.nan
        except (TypeError, ValueError):
            continue
        if np.isfinite(repetition_s) and repetition_s > 0.0:
            return 0.0, min(repetition_s, duration_s) * 1000.0
    return 0.0, duration_s * 1000.0


def _sequence_timing_values(program, names):
    """Read valid declared times in seconds with the same aliases for text and plots."""
    definitions = {
        str(key).lower(): value
        for key, value in program.metadata.get("definitions", {}).items()
    }
    for name in names:
        try:
            values = np.asarray(definitions.get(name), dtype=float).reshape(-1)
        except (TypeError, ValueError):
            continue
        if values.size and np.all(np.isfinite(values) & (values > 0)):
            return np.unique(values)
    return np.empty(0)


def _sequence_preview_timing_text(program):
    """Format declared timings in milliseconds, including multi-echo sequences."""

    def timing(names):
        values = _sequence_timing_values(program, names) * 1000.0
        if not values.size:
            return "not specified"
        if values.size > 6:
            return f"{values[0]:.6g}–{values[-1]:.6g} ms ({values.size} values)"
        return ", ".join(f"{value:.6g}" for value in values) + " ms"

    echo = timing(("echotimes", "te", "echotime"))
    repetition = timing(("tr", "repetitiontime"))
    text = f"Echo time (TE): {echo}    |    Repetition time (TR): {repetition}"
    image_time = _sequence_image_time_text(program)
    if image_time:
        text += f"    |    Time per image: {image_time}"
    return text


def _sequence_image_time_text(program):
    """Format the start-to-start time of one complete image acquisition.

    Generated sequences declare ``AcquisitionInterval`` for one full image or
    volume, including every slice of a multi-slice acquisition. Sequences
    without that declaration return an empty string.
    """
    interval = _sequence_timing_values(
        program, ("acquisitioninterval", "volumeinterval")
    )
    if not interval.size:
        return ""

    def duration(seconds):
        if seconds >= 1.0:
            return f"{seconds:.4g} s"
        return f"{seconds * 1000.0:.4g} ms"

    text = duration(float(interval.max()))
    details = []
    definitions = {
        str(key).lower(): value
        for key, value in program.metadata.get("definitions", {}).items()
    }
    try:
        slices = np.asarray(definitions.get("slicepositions", ()), dtype=float).size
    except (TypeError, ValueError):
        slices = 0
    if slices > 1:
        details.append(f"{slices} slices")
    minimum = _sequence_timing_values(program, ("minimumacquisitioninterval",))
    if minimum.size and float(minimum.max()) < float(interval.max()) - 1e-9:
        details.append(f"minimum {duration(float(minimum.max()))}")
    if details:
        text += f" ({', '.join(details)})"
    return text


def _sequence_preview_timing_markers(program):
    """Locate declared echoes relative to acquired RF excitations, in seconds."""
    echo_times = _sequence_timing_values(program, ("echotimes", "te", "echotime"))
    repetition = _sequence_timing_values(program, ("tr", "repetitiontime"))
    timing = {item["start_s"]: item for item in program.metadata.get("rf_timing", ())}
    rf_events = [
        rf
        for rf in program.rf_events
        if timing.get(rf.start_s, {}).get("use", "undefined")
        in {"excitation", "undefined", ""}
    ]
    if not rf_events:
        return []
    rf_ends = np.asarray([rf.end_s for rf in rf_events])
    acquisitions = {}
    for adc in program.adc_events:
        index = int(np.searchsorted(rf_ends, adc.start_s + 1e-12, side="right")) - 1
        if index >= 0:
            first, last = acquisitions.get(
                index, (adc.start_s, adc.end_s + adc.dwell_s)
            )
            acquisitions[index] = (
                min(first, adc.start_s),
                max(last, adc.end_s + adc.dwell_s),
            )
    markers = []
    center_offsets = {}
    for index, (first_adc, last_adc) in acquisitions.items():
        rf = rf_events[index]
        info = timing.get(rf.start_s)
        if info is not None:
            center = info["center_s"]
        else:
            # Match Pulseq's peak/plateau convention for older saved programs.
            key = id(rf.samples_hz)
            if key not in center_offsets:
                magnitude = np.abs(rf.samples_hz)
                peak = np.max(magnitude)
                if peak == 0.0:
                    continue
                indices = np.flatnonzero(magnitude >= peak * 0.99999)
                center_offsets[key] = (indices[0] + indices[-1] + 1) * rf.raster_s / 2
            center = rf.start_s + center_offsets[key]
        for echo_index, echo in enumerate(echo_times):
            position = center + echo
            if first_adc - 1e-12 <= position <= last_adc + 1e-12:
                name = "TE" if echo_times.size == 1 else f"TE{echo_index + 1}"
                markers.append((position, f"{name} = {echo * 1000:.6g} ms", "#80cbc4"))
    if repetition.size == 1:
        # TR boundaries start at the acquisition block; preparation RF pulses
        # without ADC must not move the repetition reference.
        previous = -np.inf
        for index in acquisitions:
            rf = rf_events[index]
            start = timing.get(rf.start_s, {}).get("block_start_s", rf.start_s)
            if start < previous - 1e-12:
                continue
            boundary = start + float(repetition[0])
            if boundary <= program.duration_s + 1e-12:
                markers.append(
                    (boundary, f"TR = {repetition[0] * 1000:.6g} ms", "#b39ddb")
                )
            previous = boundary
    return sorted(markers)


class _SequenceOverviewPlot(pg.PlotItem):
    """Small full-sequence navigator anchored inside a waveform plot."""

    def __init__(self, main_plot):
        super().__init__(enableMenu=False)
        # Attach after construction so the nested ViewBox receives its scene
        # change and connects the transform updates required before painting.
        self.setParentItem(main_plot.plotItem)
        self._main_plot = main_plot
        self._syncing_region = False
        self._duration_ms = 0.0
        self.setZValue(1000)
        self.setTitle("Full sequence", size="8pt", color="#b0bec5")
        self.hideAxis("left")
        self.hideAxis("bottom")
        self.hideButtons()
        self.layout.setContentsMargins(3, 1, 3, 3)
        self.vb.setBackgroundColor("#151a20")
        self.vb.setBorder(pg.mkPen("#607078"))
        self.setMouseEnabled(x=False, y=False)
        self.disableAutoRange()
        # It shows the whole sequence, including its trailing silence.
        self.vb.auto_data_limits = False
        self.region = pg.LinearRegionItem(
            values=(0.0, 1.0),
            brush=pg.mkBrush(128, 203, 235, 65),
            pen=pg.mkPen("#a9e4ff", width=1.5),
        )
        self.region.setZValue(10)
        self.region.setToolTip("Highlighted time range. Drag to navigate the sequence.")
        self.addItem(self.region, ignoreBounds=True)
        self.region.sigRegionChanged.connect(self._region_changed)
        main_plot.sigXRangeChanged.connect(self._sync_region)
        main_plot.getViewBox().sigResized.connect(self._update_geometry)
        self.setVisible(False)

    def set_waveforms(self, waveforms, duration_ms):
        """Replace bounded overview curves; keep the navigator across plot clears."""
        for item in self.listDataItems():
            self.removeItem(item)
        low, high = 0.0, 0.0
        for x, y, color in waveforms:
            self.plot(x, y, pen=pg.mkPen(color, width=1), connect="finite")
            finite = y[np.isfinite(y)]
            if finite.size:
                low = min(low, float(np.min(finite)))
                high = max(high, float(np.max(finite)))
        self._duration_ms = max(float(duration_ms), 1e-6)
        self._syncing_region = True
        try:
            self.region.setBounds((0.0, self._duration_ms))
        finally:
            self._syncing_region = False
        self.setXRange(0.0, self._duration_ms, padding=0)
        self.setYRange(low, max(high, low + 1e-12), padding=0.08)
        self.setVisible(True)
        self._sync_region(None, self._main_plot.getViewBox().viewRange()[0])
        self._update_geometry()

    def _update_geometry(self, *_):
        view = self._main_plot.getViewBox()
        bounds = view.mapRectToItem(self.parentItem(), view.rect())
        width = min(190.0, bounds.width() * 0.32)
        height = min(82.0, bounds.height() * 0.30)
        self.setGeometry(
            QRectF(
                bounds.right() - width - 8, bounds.bottom() - height - 8, width, height
            )
        )
        # This inset lives outside the main plot's managed layout. Resolve its
        # layout and transform now so its curves are visible on the first paint.
        self.layout.activate()
        self.vb.updateMatrix()

    def _sync_region(self, _view, x_range):
        if self._syncing_region or self._duration_ms <= 0.0:
            return
        self._syncing_region = True
        try:
            self.region.setRegion(np.clip(x_range, 0.0, self._duration_ms))
        finally:
            self._syncing_region = False

    def _region_changed(self):
        if self._syncing_region:
            return
        start_ms, end_ms = self.region.getRegion()
        if end_ms > start_ms:
            self._main_plot.setXRange(start_ms, end_ms, padding=0)


def _event_step_plot_data(
    events,
    *,
    samples_attribute,
    start_s,
    end_s,
    scale=1.0,
    magnitude=False,
    max_vertices=50000,
):
    """Build zoom-aware connected waveforms from canonical sequence events.

    Events are separated by NaNs so silent gaps remain silent. Representative
    raster samples are connected inside each event, making short RF and
    gradient events visible even in a long-sequence overview. Per-event extrema
    are retained, while zoomed ranges expose many more native raster samples.
    """
    start_s = float(start_s)
    end_s = float(end_s)
    visible = [
        event for event in events if event.end_s > start_s and event.start_s < end_s
    ]
    if not visible:
        return np.empty(0), np.empty(0)
    minimum_vertices_per_event = 9
    maximum_events = max(1, int(max_vertices) // minimum_vertices_per_event)
    if len(visible) > maximum_events:
        event_indices = np.linspace(0, len(visible) - 1, maximum_events, dtype=int)
        visible = [visible[index] for index in event_indices]
    samples_per_event = max(4, int(max_vertices // len(visible)) - 5)
    x_parts = []
    y_parts = []
    for event in visible:
        raw = np.asarray(getattr(event, samples_attribute))
        values = np.abs(raw) if magnitude else np.asarray(raw, dtype=float)
        first = max(0, int(np.floor((start_s - event.start_s) / event.raster_s)))
        stop = min(
            values.size,
            int(np.ceil((end_s - event.start_s) / event.raster_s)),
        )
        if stop <= first:
            continue
        window = values[first:stop] * float(scale)
        local_indices = _representative_sample_indices(window, samples_per_event)
        indices = first + local_indices
        visible_start = max(event.start_s, start_s)
        visible_end = min(event.end_s, end_s)
        sample_centres = np.clip(
            event.start_s + (indices + 0.5) * event.raster_s,
            visible_start,
            visible_end,
        )
        x = (
            np.concatenate(
                (
                    [visible_start, visible_start],
                    sample_centres,
                    [visible_end, visible_end, np.nan],
                )
            )
            * 1000.0
        )
        selected_values = window[local_indices]
        y = np.concatenate(
            (
                [0.0, selected_values[0]],
                selected_values,
                [selected_values[-1], 0.0, np.nan],
            )
        )
        x_parts.append(x)
        y_parts.append(y)
    if not x_parts:
        return np.empty(0), np.empty(0)
    return np.concatenate(x_parts), np.concatenate(y_parts)


def _rf_phase_plot_data(events, *, start_s, end_s, max_vertices=50000):
    """Build the effective RF phase waveform in wrapped degrees.

    The displayed phase includes the complex RF envelope, the programmed
    phase offset, and the event-local carrier evolution used by the compiler.
    Wrap discontinuities are separated so the plot does not draw misleading
    vertical lines between +180 and -180 degrees.
    """
    start_s = float(start_s)
    end_s = float(end_s)
    visible = [
        event for event in events if event.end_s > start_s and event.start_s < end_s
    ]
    if not visible:
        return np.empty(0), np.empty(0)
    maximum_events = max(1, int(max_vertices) // 6)
    if len(visible) > maximum_events:
        event_indices = np.linspace(0, len(visible) - 1, maximum_events, dtype=int)
        visible = [visible[index] for index in event_indices]
    samples_per_event = max(2, int(max_vertices // len(visible)) - 2)
    x_parts = []
    y_parts = []
    for event in visible:
        samples = np.asarray(event.samples_hz, dtype=np.complex128)
        first = max(0, int(np.floor((start_s - event.start_s) / event.raster_s)))
        stop = min(
            samples.size,
            int(np.ceil((end_s - event.start_s) / event.raster_s)),
        )
        if stop <= first:
            continue
        indices = first + _representative_sample_indices(
            np.abs(samples[first:stop]), samples_per_event
        )
        relative_times = indices.astype(float) * event.raster_s
        effective = samples[indices] * np.exp(
            1j
            * (
                event.phase_offset_rad
                + 2.0 * np.pi * event.frequency_offset_hz * relative_times
            )
        )
        phase_deg = (np.rad2deg(np.angle(effective)) + 180.0) % 360.0 - 180.0
        phase_deg[np.abs(effective) <= np.finfo(float).eps] = np.nan
        times_ms = (event.start_s + (indices + 0.5) * event.raster_s) * 1000.0
        if phase_deg.size > 1:
            wrap_indices = np.flatnonzero(np.abs(np.diff(phase_deg)) > 180.0) + 1
            times_ms = np.insert(times_ms, wrap_indices, np.nan)
            phase_deg = np.insert(phase_deg, wrap_indices, np.nan)
        x_parts.append(np.concatenate((times_ms, [np.nan])))
        y_parts.append(np.concatenate((phase_deg, [np.nan])))
    if not x_parts:
        return np.empty(0), np.empty(0)
    return np.concatenate(x_parts), np.concatenate(y_parts)


@dataclass(frozen=True)
class _SequenceLoadPayload:
    program: SequenceProgram
    compiled: object
    acquisition: Optional[CartesianAcquisition]
    acquisition_frames: Optional[CartesianAcquisitionFrames]
    acquisition_volumes: Optional[CartesianAcquisitionVolumes]
    spectroscopic_acquisition: Optional[SpectroscopicAcquisition]
    spiral_acquisition: Optional[SpiralAcquisition]
    acquisition_note: str


@dataclass(frozen=True)
class _ErnstAngleContext:
    angle_deg: float
    angle_range_deg: tuple[float, float]
    repetition_time_s: float
    effective_t1_s: float
    t1_range_s: tuple[float, float]
    source: str


@dataclass(frozen=True)
class _MagnetizationAnimationData:
    """Reduced-precision spatial states kept only for post-run playback."""

    time_s: np.ndarray
    magnetization: np.ndarray
    pool_magnetization: Optional[np.ndarray]
    pool_names: tuple
    storage_dtype: str
    storage_note: str = ""


@dataclass(frozen=True)
class _SequenceSimulationPayload:
    """Separate the scientific result from optional UI-only animation data."""

    result: object
    animation: Optional[_MagnetizationAnimationData]
    animation_message: str = ""


@dataclass(frozen=True)
class _SequenceLoopParameter:
    """One scalar parameter exposed by the generic sequence loop runner.

    ``category`` separates sequence/simulation settings from properties of the
    simulated object. Parameters with ``phantom_key`` rebuild the selected
    designed phantom from its authoring configuration for every loop value.
    """

    key: str
    label: str
    unit: str
    minimum: float
    maximum: float
    decimals: int
    integer: bool = False
    widget: object = None
    category: str = "sequence"
    phantom_key: Optional[str] = None
    value: float = 1.0

    def current_value(self):
        if self.widget is None:
            return self.value
        return self.widget.value()


def _animation_checkpoint_times(
    program,
    *,
    time_resolution_s,
    maximum_frames,
    checkpoints_s=(),
    simulation_timestep_s=None,
):
    """Select time-resolved frames while preserving RF integration boundaries.

    Targets in RF-free intervals remain at the requested times. Targets inside
    an RF-active interval are snapped to the nearest boundary from the original
    compilation so animation capture cannot alter RF integration accuracy.
    """
    time_resolution_s = float(time_resolution_s)
    maximum_frames = int(maximum_frames)
    if (
        not np.isfinite(time_resolution_s)
        or time_resolution_s <= 0.0
        or maximum_frames < 2
    ):
        return np.zeros(0, dtype=np.float64)
    duration_s = float(program.duration_s)
    if not np.isfinite(duration_s) or duration_s <= 0.0:
        return np.zeros(0, dtype=np.float64)
    compiled = SequenceCompiler().compile(
        program,
        checkpoints_s=tuple(checkpoints_s),
        simulation_timestep_s=simulation_timestep_s,
    )
    state_times = np.concatenate(
        (
            np.asarray([0.0], dtype=np.float64),
            np.asarray(compiled.interval_end_s, dtype=np.float64),
        )
    )
    complete_steps = int(np.floor(duration_s / time_resolution_s))
    last_regular_s = complete_steps * time_resolution_s
    endpoint_tolerance = max(1e-14, duration_s * 1e-12)
    endpoint_is_regular = abs(last_regular_s - duration_s) <= endpoint_tolerance
    requested_frames = complete_steps + 1 + (0 if endpoint_is_regular else 1)
    if requested_frames > maximum_frames:
        targets = np.linspace(0.0, duration_s, maximum_frames, dtype=np.float64)
    else:
        targets = np.arange(complete_steps + 1, dtype=np.float64)
        targets *= time_resolution_s
        if endpoint_is_regular:
            targets[-1] = duration_s
        else:
            targets = np.concatenate((targets, np.asarray([duration_s])))

    interval_indices = np.searchsorted(
        np.asarray(compiled.interval_end_s), targets, side="left"
    )
    interval_indices = np.clip(interval_indices, 0, compiled.n_intervals - 1)
    rf_active = np.abs(np.asarray(compiled.rf_hz)[interval_indices]) > 0.0
    if np.any(rf_active):
        rf_targets = targets[rf_active]
        right = np.searchsorted(state_times, rf_targets, side="left")
        right = np.clip(right, 0, state_times.size - 1)
        left = np.maximum(right - 1, 0)
        choose_left = np.abs(rf_targets - state_times[left]) <= np.abs(
            state_times[right] - rf_targets
        )
        targets[rf_active] = state_times[np.where(choose_left, left, right)]
    targets[0] = 0.0
    targets[-1] = duration_s
    selected = np.unique(targets)
    return selected if selected.size >= 2 else np.zeros(0, dtype=np.float64)


def _checkpoint_indices(available_times, requested_times):
    """Return indices of requested checkpoint times with float-safe matching."""
    available = np.asarray(available_times, dtype=np.float64)
    requested = np.asarray(requested_times, dtype=np.float64)
    if requested.size == 0:
        return np.zeros(0, dtype=np.intp)
    if available.size == 0:
        raise RuntimeError("animation checkpoint times are missing from the result")
    indices = np.searchsorted(available, requested, side="left")
    indices = np.clip(indices, 0, max(0, available.size - 1))
    previous = np.maximum(indices - 1, 0)
    use_previous = np.abs(available[previous] - requested) < np.abs(
        available[indices] - requested
    )
    indices = np.where(use_previous, previous, indices)
    tolerance = np.maximum(1e-14, np.abs(requested) * 1e-11)
    if np.any(np.abs(available[indices] - requested) > tolerance):
        raise RuntimeError("animation checkpoint times are missing from the result")
    return indices.astype(np.intp, copy=False)


def _split_animation_result(result, user_checkpoints_s, animation_times_s, dtype):
    """Extract UI animation frames and restore the requested result checkpoints."""
    animation_times = np.asarray(animation_times_s, dtype=np.float64)
    if animation_times.size == 0:
        return result, None
    checkpoints = getattr(result, "checkpoint_magnetization", None)
    if checkpoints is None:
        raise RuntimeError("simulation did not return animation checkpoints")
    available_times = np.asarray(result.checkpoint_times_s, dtype=np.float64)
    animation_indices = _checkpoint_indices(available_times, animation_times)
    storage_dtype = np.dtype(dtype)
    pool_source = getattr(result, "checkpoint_pool_magnetization", None)
    all_animation_frames = np.array_equal(
        animation_indices, np.arange(available_times.size, dtype=np.intp)
    )
    selected_magnetization = (
        np.asarray(checkpoints)
        if all_animation_frames
        else np.asarray(checkpoints)[animation_indices]
    )
    selected_pool = None
    if pool_source is not None:
        selected_pool = (
            np.asarray(pool_source)
            if all_animation_frames
            else np.asarray(pool_source)[animation_indices]
        )
    storage_note = ""
    if storage_dtype == np.dtype(np.float16):
        float16_limit = float(np.finfo(np.float16).max)
        maximum = float(np.nanmax(np.abs(selected_magnetization)))
        if selected_pool is not None:
            maximum = max(maximum, float(np.nanmax(np.abs(selected_pool))))
        if not np.isfinite(maximum) or maximum > float16_limit:
            storage_dtype = np.dtype(np.float32)
            if not np.isfinite(maximum):
                reason = "one or more stored values are not finite"
            else:
                reason = (
                    f"the maximum stored magnitude ({maximum:.4g}) exceeds "
                    f"the float16 limit ({float16_limit:.0f})"
                )
            storage_note = (
                "float16 was requested but the animation was stored as float32 "
                f"because {reason}."
            )
    animation_magnetization = selected_magnetization.astype(
        storage_dtype, copy=selected_magnetization.dtype != storage_dtype
    )
    animation_pool = (
        None
        if selected_pool is None
        else selected_pool.astype(
            storage_dtype, copy=selected_pool.dtype != storage_dtype
        )
    )

    user_times = np.asarray(tuple(user_checkpoints_s), dtype=np.float64)
    user_indices = _checkpoint_indices(available_times, user_times)
    user_checkpoints = (
        None
        if user_times.size == 0
        else np.array(np.asarray(checkpoints)[user_indices], copy=True)
    )
    user_pool = (
        None
        if user_times.size == 0 or pool_source is None
        else np.array(np.asarray(pool_source)[user_indices], copy=True)
    )
    clean_result = replace(
        result,
        checkpoint_magnetization=user_checkpoints,
        checkpoint_times_s=user_times,
        checkpoint_pool_magnetization=user_pool,
    )
    animation = _MagnetizationAnimationData(
        time_s=animation_times,
        magnetization=animation_magnetization,
        pool_magnetization=animation_pool,
        pool_names=tuple(getattr(result, "pool_names", ())),
        storage_dtype=storage_dtype.name,
        storage_note=storage_note,
    )
    return clean_result, animation


def _infer_sequence_acquisition(program, compiled):
    """Infer an acquisition layout without touching Qt widget state."""
    acquisition = None
    acquisition_frames = None
    acquisition_volumes = None
    spectroscopic_acquisition = None
    spiral_acquisition = None
    definitions = program.metadata.get("definitions", {})
    if not program.adc_events:
        return _SequenceLoadPayload(
            program,
            compiled,
            acquisition,
            acquisition_frames,
            acquisition_volumes,
            spectroscopic_acquisition,
            spiral_acquisition,
            "Spatial magnetization after excitation; no ADC acquisition.",
        )
    if definitions.get("TrajectoryType") == "radial_3d_spiral_phyllotaxis":
        spokes = int(definitions.get("SpokesPerMeasurement", 0))
        measurements = int(definitions.get("Measurements", 0))
        echoes = int(definitions.get("Echoes", 0))
        samples = int(definitions.get("ReadoutSamples", 0))
        note = (
            f"3D radial ME-bSSFP: {measurements} measurement(s) × {spokes} "
            f"spokes × {echoes} echoes × {samples} samples. Non-Cartesian "
            "signal simulation is available; radial gridding/IDEAL "
            "reconstruction is not yet attached."
        )
        return _SequenceLoadPayload(
            program,
            compiled,
            acquisition,
            acquisition_frames,
            acquisition_volumes,
            spectroscopic_acquisition,
            spiral_acquisition,
            note,
        )
    try:
        spiral_acquisition = infer_spiral_acquisition(program, compiled=compiled)
        spiral = spiral_acquisition
        axes = ", ".join(spiral.varying_axes) or "single frame"
        note = (
            f"{spiral.num_frames} spiral 2D frame(s) inferred "
            f"({spiral.matrix[0]}×{spiral.matrix[1]}; {axes})"
        )
        metadata = dict(program.metadata)
        metadata["spiral_acquisition"] = spiral.to_metadata()
        program = SequenceProgram(
            events=program.events,
            duration_s=program.duration_s,
            source=program.source,
            version=program.version,
            metadata=metadata,
        )
        return _SequenceLoadPayload(
            program,
            compiled,
            acquisition,
            acquisition_frames,
            acquisition_volumes,
            spectroscopic_acquisition,
            spiral_acquisition,
            note,
        )
    except ValueError as exc:
        spiral_error = str(exc)
    try:
        spectroscopic_acquisition = infer_spectroscopic_acquisition(
            program, compiled=compiled
        )
        csi = spectroscopic_acquisition
        if definitions.get("TrajectoryType") == "single_voxel_press":
            note = (
                f"PRESS single voxel; {csi.spectral_points} points; "
                f"repetitions={csi.num_repetitions}; "
                f"BW={csi.spectral_bandwidth_hz:.6g} Hz"
            )
        elif definitions.get("TrajectoryType") == "slice_selective_fid":
            note = (
                f"Slice-selective FID; {csi.spectral_points} points; "
                f"repetitions={csi.num_repetitions}; "
                f"BW={csi.spectral_bandwidth_hz:.6g} Hz"
            )
        else:
            note = (
                f"2D CSI {csi.matrix[0]}×{csi.matrix[1]}×{csi.spectral_points}; "
                f"repetitions={csi.num_repetitions}; "
                f"BW={csi.spectral_bandwidth_hz:.6g} Hz"
            )
        return _SequenceLoadPayload(
            program,
            compiled,
            acquisition,
            acquisition_frames,
            acquisition_volumes,
            spectroscopic_acquisition,
            spiral_acquisition,
            note,
        )
    except ValueError as exc:
        spectroscopy_error = str(exc)

    single_error = None
    try:
        acquisition = infer_cartesian_acquisition(program, compiled=compiled)
        return _SequenceLoadPayload(
            program,
            compiled,
            acquisition,
            acquisition_frames,
            acquisition_volumes,
            spectroscopic_acquisition,
            spiral_acquisition,
            "Cartesian acquisition inferred from ADC moments",
        )
    except ValueError as exc:
        single_error = str(exc)

    try:
        acquisition_frames = infer_cartesian_acquisition_frames(
            program, compiled=compiled
        )
        try:
            acquisition_volumes = infer_cartesian_acquisition_volumes(
                program,
                compiled=compiled,
                frames=acquisition_frames,
            )
        except ValueError:
            acquisition_volumes = None
        acquisition = acquisition_frames.acquisitions[0]
        metadata = dict(program.metadata)
        metadata["acquisition_dimensions"] = acquisition_frames.dimensions.to_metadata()
        metadata["cartesian_acquisition_frames"] = acquisition_frames.to_metadata()
        if acquisition_volumes is not None:
            metadata["cartesian_acquisition_volumes"] = (
                acquisition_volumes.to_metadata()
            )
        program = SequenceProgram(
            events=program.events,
            duration_s=program.duration_s,
            source=program.source,
            version=program.version,
            metadata=metadata,
        )
        if acquisition_volumes is not None:
            nx, ny, nz = acquisition_volumes.matrix
            if definitions.get("TrajectoryType") == "cartesian_3d_multi_echo":
                echoes = int(definitions.get("Echoes", 0))
                repetitions = int(definitions.get("Repetitions", 0))
                strategy = str(definitions.get("ReadoutStrategy", "unknown"))
                note = (
                    f"Cartesian 3D ME-bSSFP: {repetitions} dynamic volume(s) × "
                    f"{echoes} echoes, {nx}×{ny}×{nz}, {strategy} readout. "
                    "Echo volumes are available; IDEAL metabolite separation "
                    "is not yet attached."
                )
            else:
                axes = ", ".join(acquisition_volumes.varying_axes) or "single volume"
                note = (
                    f"{acquisition_volumes.num_volumes} Cartesian 3D volume(s) "
                    f"inferred ({nx}×{ny}×{nz}; {axes})"
                )
        else:
            axes = ", ".join(acquisition_frames.varying_axes)
            if definitions.get("TrajectoryType") == "cartesian_2d_multi_echo":
                echoes = int(definitions.get("Echoes", 0))
                repetitions = int(definitions.get("Repetitions", 0))
                strategy = str(definitions.get("ReadoutStrategy", "unknown"))
                echo_spacing_ms = 1000.0 * float(definitions.get("EchoSpacing", 0.0))
                note = (
                    f"EPSI / MGE: {repetitions} measurement(s) × {echoes} "
                    f"echoes, {acquisition.read_matrix}×{acquisition.phase_matrix}, "
                    f"{strategy} readout, echo spacing {echo_spacing_ms:.6g} ms. "
                    "Echoes are available as Cartesian MGE frames and as "
                    "uniform EPSI spectral-time samples."
                )
            else:
                note = (
                    f"{acquisition_frames.num_frames} Cartesian 2D frames "
                    f"inferred ({axes})"
                )
    except ValueError as frame_error:
        acquisition = None
        note = (
            f"Acquisition inference unavailable: CSI: {spectroscopy_error}; "
            f"spiral: {spiral_error}; Cartesian: {single_error}; frames: {frame_error}"
        )
    return _SequenceLoadPayload(
        program,
        compiled,
        acquisition,
        acquisition_frames,
        acquisition_volumes,
        spectroscopic_acquisition,
        spiral_acquisition,
        note,
    )


def _prepare_pulseq_load(filename, status_callback=None):
    """Read and infer one Pulseq file for synchronous or threaded callers."""
    status = status_callback if status_callback is not None else lambda _message: None
    status("Reading Pulseq file…")
    program = load_pulseq(filename)
    status("Compiling ADC timing and gradient moments…")
    compiled = SequenceCompiler().compile_acquisition(program, status_callback=status)
    status("Inferring Cartesian/CSI acquisition layout…")
    return _infer_sequence_acquisition(program, compiled)


class PulseqLoadThread(QThread):
    """Read and validate a Pulseq file without blocking the Qt event loop."""

    stage = pyqtSignal(str)
    result_ready = pyqtSignal(object)
    failed = pyqtSignal(str)

    def __init__(self, filename):
        super().__init__()
        self.filename = str(filename)

    def run(self):
        try:
            payload = _prepare_pulseq_load(
                self.filename, status_callback=self.stage.emit
            )
            self.result_ready.emit(payload)
        except Exception as exc:
            self.failed.emit(str(exc))


@dataclass(frozen=True)
class _GeneratedSequenceResult:
    sequence: object
    payload: _SequenceLoadPayload


@dataclass(frozen=True)
class _GeneratedSequenceJob:
    """Build, import and analyse one generated sequence without touching Qt.

    The builder arguments and the workspace definitions are read from the
    form beforehand, so the job can run in a worker thread.
    """

    builder: object
    parameters: dict
    source: str
    definitions: dict

    def run(self, status_callback=None):
        status = (
            status_callback if status_callback is not None else lambda _message: None
        )
        status("Building sequence…")
        sequence = self.builder(**self.parameters)
        for name, value in self.definitions.items():
            sequence.set_definition(name, value)
        status("Reading generated Pulseq events…")
        with tempfile.TemporaryDirectory(prefix="blochsimulator-pulseq-") as directory:
            path = Path(directory) / "generated.seq"
            sequence.write(str(path), v141_compat=True)
            imported = load_pulseq(path)
        program = SequenceProgram(
            events=imported.events,
            duration_s=imported.duration_s,
            source=self.source,
            version=imported.version,
            metadata=imported.metadata,
        )
        status("Compiling ADC timing and gradient moments…")
        compiled = SequenceCompiler().compile_acquisition(
            program, status_callback=status
        )
        status("Inferring acquisition layout…")
        payload = _infer_sequence_acquisition(program, compiled)
        return _GeneratedSequenceResult(sequence, payload)


class SequenceGenerationThread(QThread):
    """Run the pure part of sequence generation off the Qt event loop."""

    stage = pyqtSignal(object, str)
    result_ready = pyqtSignal(object, object)
    failed = pyqtSignal(object, object)

    def __init__(self, job, token):
        super().__init__()
        self.job = job
        self.token = token

    def run(self):
        try:
            result = self.job.run(
                status_callback=lambda message: self.stage.emit(self.token, message)
            )
        except Exception as exc:
            self.failed.emit(self.token, exc)
        else:
            self.result_ready.emit(self.token, result)


@dataclass(eq=False)
class _SequenceGeneration:
    """One reload of the selected generated sequence, inline or in a worker.

    ``revision`` is the form revision the job was built from; a result for an
    older revision is discarded. Continuations receive True after success,
    False after a failure and None when the generation was abandoned.
    """

    source_index: int
    loader: object
    previous_state: dict
    preserve_plot_range: bool
    routine: object = None
    revision: Optional[int] = None
    stale: bool = False
    thread: object = None
    continuations: list = dataclasses.field(default_factory=list)


class ParameterLoopSaveThread(QThread):
    """Save exactly one run before allowing the parameter loop to continue."""

    def __init__(self, filename, simulation_run, arguments):
        super().__init__()
        self.filename = Path(filename)
        self.simulation_run = simulation_run
        self.arguments = arguments
        self.error = ""

    def run(self):
        from ..project_io import save_project

        try:
            save_project(self.filename, **self.arguments)
        except Exception as exc:
            self.error = str(exc) or type(exc).__name__
        finally:
            self.arguments = None


class SequenceSimulationThread(QThread):
    """Run chunked sequence simulation without blocking Qt."""

    progress = pyqtSignal(int, int)
    stage = pyqtSignal(str)
    preview = pyqtSignal(float, object)
    result_ready = pyqtSignal(object)
    failed = pyqtSignal(str)

    def __init__(
        self,
        simulator,
        program,
        phantom,
        checkpoints_s,
        signal_weighting="voxel",
        field_strength_t=7.0,
        nucleus="C13",
        live_preview=True,
        chunk_voxels=None,
        simulation_timestep_s=DEFAULT_SIMULATION_TIMESTEP_S,
        spin_sampling=None,
        spoiler_mode="ideal",
        animation_time_resolution_s=None,
        animation_maximum_frames=0,
        animation_storage_dtype="float32",
        animation_note="",
        sequence_reference_ppm=0.0,
        receiver_noise=None,
        motion=None,
        motion_config=None,
        sequence_kernel=None,
    ):
        super().__init__()
        self.simulator = simulator
        self.sequence_kernel = sequence_kernel
        self.program = program
        self.phantom = phantom
        self.checkpoints_s = checkpoints_s
        self.signal_weighting = signal_weighting
        self.field_strength_t = field_strength_t
        self.nucleus = nucleus
        self.sequence_reference_ppm = float(sequence_reference_ppm)
        self.receiver_noise = receiver_noise or ReceiverNoise()
        self.motion = motion
        self.motion_config = motion_config
        self.live_preview = bool(live_preview)
        self.chunk_voxels = chunk_voxels
        self.simulation_timestep_s = simulation_timestep_s
        self.spin_sampling = spin_sampling
        self.spoiler_mode = spoiler_mode
        self.animation_time_resolution_s = (
            None
            if animation_time_resolution_s is None
            else float(animation_time_resolution_s)
        )
        self.animation_maximum_frames = max(0, int(animation_maximum_frames))
        if animation_storage_dtype not in {"float16", "float32"}:
            raise ValueError("animation storage dtype must be float16 or float32")
        self.animation_storage_dtype = animation_storage_dtype
        self.animation_note = str(animation_note)
        self._cancel_requested = False

    def request_cancel(self):
        self._cancel_requested = True

    @staticmethod
    def _timestep_error_budget(
        main_runtime_s,
        seconds_per_interval=TIMESTEP_ERROR_SECONDS_PER_INTERVAL,
        fraction=None,
    ):
        """Quarter-step RF intervals the check may use after a run this long.

        ``fraction`` is the share of the main run's wall time; by default
        ``TIMESTEP_ERROR_RUNTIME_FRACTION``.
        """

        if fraction is None:
            fraction = TIMESTEP_ERROR_RUNTIME_FRACTION
        share = float(fraction) * max(0.0, float(main_runtime_s))
        intervals = share / float(seconds_per_interval)
        return int(
            min(
                DEFAULT_TIMESTEP_ERROR_INTERVAL_BUDGET,
                max(TIMESTEP_ERROR_MIN_INTERVALS, intervals),
            )
        )

    def _timestep_error_metadata(self, main_runtime_s=0.0, effective_timestep_s=None):
        """Repeat the sequence at a quarter step and compare.

        Static and spectral phantoms use a few probe spins with the phantom's
        extent, off-resonances and T1/T2. Dynamic phantoms repeat the dynamic
        kernel itself on a few voxels (extremes of B0, kPL, inflow and the
        other maps), with exchange, inflow and washout. A separate serial
        simulator keeps the main simulator's last result. The interval budget
        keeps the check near a tenth of the main run (half for dynamic
        phantoms, whose error builds up over long pulse trains); a cut check
        covers the start of the sequence. The metadata name the source.
        """

        step_s = (
            self.simulation_timestep_s
            if effective_timestep_s is None
            else effective_timestep_s
        )
        if step_s is not None:
            self.stage.emit("Checking the RF time step against a quarter step…")
        if isinstance(self.phantom, DynamicSpectralPhantom):
            return self._dynamic_timestep_error_metadata(
                main_runtime_s, effective_timestep_s=step_s
            )
        try:
            inputs = timestep_error_inputs(
                self.phantom,
                field_strength_t=self.field_strength_t,
                nucleus=self.nucleus,
                sequence_reference_ppm=self.sequence_reference_ppm,
            )
            checker = BlochSimulator(
                use_parallel=False,
                sequence_kernel=getattr(
                    self.simulator, "sequence_kernel", "production"
                ),
            )
            estimate = estimate_timestep_error(
                self.program,
                step_s,
                spoiler_mode=self.spoiler_mode,
                simulator=checker,
                max_reference_intervals=self._timestep_error_budget(main_runtime_s),
                cancel_callback=lambda: self._cancel_requested,
                **inputs,
            )
        except Exception as exc:
            if self._cancel_requested:
                raise
            return self._failed_timestep_error("static_probes", exc)
        return estimate.to_metadata()

    def _dynamic_timestep_error_metadata(
        self, main_runtime_s, effective_timestep_s=None
    ):
        """Run the dynamic kernel at the step and a quarter step on few voxels."""

        step_s = (
            self.simulation_timestep_s
            if effective_timestep_s is None
            else effective_timestep_s
        )
        try:
            checker = BlochSimulator(
                use_parallel=False,
                dynamic_sequence_kernel=getattr(
                    self.simulator, "dynamic_sequence_kernel", "production"
                ),
            )
            estimate = estimate_dynamic_timestep_error(
                self.program,
                self.phantom,
                step_s,
                field_strength_t=self.field_strength_t,
                nucleus=self.nucleus,
                sequence_reference_ppm=self.sequence_reference_ppm,
                spoiler_mode=self.spoiler_mode,
                spin_sampling=self.spin_sampling,
                simulator=checker,
                max_reference_intervals=self._timestep_error_budget(
                    main_runtime_s,
                    TIMESTEP_ERROR_DYNAMIC_SECONDS_PER_INTERVAL,
                    TIMESTEP_ERROR_DYNAMIC_RUNTIME_FRACTION,
                ),
                cancel_callback=lambda: self._cancel_requested,
            )
        except Exception as exc:
            if self._cancel_requested:
                raise
            return self._failed_timestep_error("dynamic_kernel", exc)
        return estimate.to_metadata()

    @staticmethod
    def _failed_timestep_error(source, exc):
        return {
            "status": "failed",
            "source": source,
            "error": f"{type(exc).__name__}: {exc}",
        }

    def run(self):
        try:
            if isinstance(self.phantom, DynamicSpectralPhantom):
                simulate = self.simulator.simulate_dynamic_sequence
            elif isinstance(self.phantom, SpectralPhantom):
                simulate = self.simulator.simulate_spectral_sequence
            else:
                simulate = self.simulator.simulate_sequence
            animation_times = np.zeros(0, dtype=np.float64)
            animation_allowed = (
                self.animation_time_resolution_s is not None
                and self.animation_time_resolution_s > 0.0
                and self.animation_maximum_frames >= 2
            )
            animation_message = self.animation_note if not animation_allowed else ""
            if self.animation_note:
                self.stage.emit(self.animation_note)
            if animation_allowed:
                self.stage.emit("Selecting sparse 3D animation states…")
                animation_times = _animation_checkpoint_times(
                    self.program,
                    time_resolution_s=self.animation_time_resolution_s,
                    maximum_frames=self.animation_maximum_frames,
                    checkpoints_s=self.checkpoints_s,
                    simulation_timestep_s=self.simulation_timestep_s,
                )
            progress_phases = 2 if animation_times.size else 1
            kwargs = {
                "checkpoints_s": tuple(self.checkpoints_s),
                "signal_weighting": self.signal_weighting,
                "progress_callback": lambda done, total: self.progress.emit(
                    done, total * progress_phases
                ),
                "cancel_callback": lambda: self._cancel_requested,
                "status_callback": lambda message: self.stage.emit(message),
                "simulation_timestep_s": self.simulation_timestep_s,
                "spin_sampling": self.spin_sampling,
                "spoiler_mode": self.spoiler_mode,
            }
            # The dynamic solver sizes its blocks from the memory budget.
            if not isinstance(self.phantom, DynamicSpectralPhantom):
                kwargs["chunk_voxels"] = self.chunk_voxels
            if self.live_preview:
                kwargs["preview_callback"] = lambda fraction, signal: self.preview.emit(
                    fraction, signal
                )
            if isinstance(self.phantom, (SpectralPhantom, DynamicSpectralPhantom)):
                kwargs.update(
                    field_strength_t=self.field_strength_t,
                    nucleus=self.nucleus,
                    sequence_reference_ppm=self.sequence_reference_ppm,
                )
            if self.motion is not None:
                kwargs["motion"] = self.motion
            if self.motion_config is not None:
                kwargs["motion_config"] = self.motion_config
            if self.sequence_kernel is not None and simulate in (
                self.simulator.simulate_sequence,
                self.simulator.simulate_spectral_sequence,
            ):
                kwargs["sequence_kernel"] = self.sequence_kernel
            main_started = time.perf_counter()
            result = simulate(self.program, self.phantom, **kwargs)
            main_runtime_s = time.perf_counter() - main_started
            result.metadata["receiver_acquisition"] = receiver_acquisition_metadata(
                self.program,
                nucleus=self.nucleus,
                field_strength_t=self.field_strength_t,
                phantom=self.phantom,
                signal_weighting=self.signal_weighting,
            )
            result = apply_receiver_noise(result, self.receiver_noise)
            effective_dt = result.metadata.get(
                "simulation_timestep_s", self.simulation_timestep_s
            )
            if not self._cancel_requested:
                result.metadata["timestep_error"] = self._timestep_error_metadata(
                    main_runtime_s, effective_timestep_s=effective_dt
                )
            if not self._cancel_requested:
                animation = None
                if animation_times.size:
                    self.stage.emit(
                        "Scientific simulation complete; capturing 3D animation "
                        "states in a separate replay…"
                    )
                    replay_kwargs = dict(kwargs)
                    replay_kwargs["simulation_timestep_s"] = effective_dt
                    replay_kwargs["rf_aliasing"] = "ignore"
                    replay_kwargs["checkpoints_s"] = tuple(animation_times)
                    if replay_kwargs.get("motion_config") is not None:
                        replay_kwargs["motion_config"] = replace(
                            replay_kwargs["motion_config"],
                            return_particle_snapshots=False,
                        )
                    # Animation replay is UI-only. A float32 staging buffer keeps
                    # its peak memory well below the scientific float64 result.
                    replay_kwargs["checkpoint_dtype"] = "float32"
                    replay_kwargs["progress_callback"] = lambda done, total: (
                        self.progress.emit(total + done, 2 * total)
                    )
                    replay_kwargs.pop("preview_callback", None)
                    try:
                        replay_result = simulate(
                            self.program, self.phantom, **replay_kwargs
                        )
                        _, animation = _split_animation_result(
                            replay_result,
                            (),
                            animation_times,
                            self.animation_storage_dtype,
                        )
                        if animation.storage_note:
                            animation_message = " ".join(
                                part
                                for part in (
                                    self.animation_note,
                                    animation.storage_note,
                                )
                                if part
                            )
                    except Exception as exc:
                        if self._cancel_requested:
                            raise
                        animation_message = (
                            "Scientific result is complete, but the separate 3D "
                            f"animation replay failed: {exc}"
                        )
                        self.stage.emit(animation_message)
                if animation is None:
                    if animation_message:
                        self.result_ready.emit(
                            _SequenceSimulationPayload(
                                result, None, animation_message=animation_message
                            )
                        )
                    else:
                        self.result_ready.emit(result)
                else:
                    self.result_ready.emit(
                        _SequenceSimulationPayload(
                            result,
                            animation,
                            animation_message=animation_message or self.animation_note,
                        )
                    )
        except Exception as exc:
            if self._cancel_requested:
                self.failed.emit("Simulation cancelled")
            else:
                self.failed.emit(str(exc))


class SequenceProbeThread(QThread):
    """Run explicit spin probes without blocking Qt."""

    progress = pyqtSignal(int, int)
    stage = pyqtSignal(str)
    result_ready = pyqtSignal(object)
    failed = pyqtSignal(str)

    def __init__(
        self,
        simulator,
        program,
        positions_m,
        frequency_offsets_hz,
        checkpoints_s,
        t1_s,
        t2_s,
        initial_magnetization=(0.0, 0.0, 1.0),
        simulation_timestep_s=DEFAULT_SIMULATION_TIMESTEP_S,
        equilibrium_mz=1.0,
        ideal_spoiling=True,
    ):
        super().__init__()
        self.simulator = simulator
        self.program = program
        self.positions_m = positions_m
        self.frequency_offsets_hz = frequency_offsets_hz
        self.checkpoints_s = checkpoints_s
        self.t1_s = t1_s
        self.t2_s = t2_s
        self.initial_magnetization = initial_magnetization
        self.simulation_timestep_s = simulation_timestep_s
        self.equilibrium_mz = equilibrium_mz
        self.ideal_spoiling = ideal_spoiling
        self._cancel_requested = False

    def request_cancel(self):
        self._cancel_requested = True

    def run(self):
        try:
            result = self.simulator.simulate_sequence_probes(
                self.program,
                self.positions_m,
                self.frequency_offsets_hz,
                checkpoints_s=self.checkpoints_s,
                t1_s=self.t1_s,
                t2_s=self.t2_s,
                initial_magnetization=self.initial_magnetization,
                progress_callback=lambda done, total: self.progress.emit(done, total),
                cancel_callback=lambda: self._cancel_requested,
                status_callback=lambda message: self.stage.emit(message),
                simulation_timestep_s=self.simulation_timestep_s,
                equilibrium_mz=self.equilibrium_mz,
                ideal_spoiling=self.ideal_spoiling,
            )
            adc_events = self.program.adc_events
            result.metadata.update(
                {
                    "stored_timeline": "configured_checkpoints",
                    "configured_playback_times_s": np.asarray(
                        self.checkpoints_s, dtype=float
                    ),
                    "adc_times_s": (
                        np.concatenate([event.sample_times_s for event in adc_events])
                        if adc_events
                        else np.zeros(0, dtype=float)
                    ),
                    "adc_event_indices": (
                        np.concatenate(
                            [
                                np.full(event.num_samples, index, dtype=np.int64)
                                for index, event in enumerate(adc_events)
                            ]
                        )
                        if adc_events
                        else np.zeros(0, dtype=np.int64)
                    ),
                    "adc_sample_dwell_s": (
                        np.concatenate(
                            [
                                np.full(event.num_samples, event.dwell_s, dtype=float)
                                for event in adc_events
                            ]
                        )
                        if adc_events
                        else np.zeros(0, dtype=float)
                    ),
                    "adc_windows_s": np.asarray(
                        [
                            (
                                event.start_s,
                                min(
                                    self.program.duration_s,
                                    event.start_s + event.num_samples * event.dwell_s,
                                ),
                            )
                            for event in adc_events
                        ],
                        dtype=float,
                    ).reshape(-1, 2),
                }
            )
            if not self._cancel_requested:
                self.result_ready.emit(result)
        except Exception as exc:
            if self._cancel_requested:
                self.failed.emit("Probe simulation cancelled")
            else:
                self.failed.emit(str(exc))


class ReceiverNoiseSetupError(ValueError):
    """The receiver noise settings cannot be used for the requested run."""


def _adc_only_time_axis(time_ms):
    """Acquisition-only time axis for ADC samples taken at ``time_ms``.

    Gaps between readouts are replaced by one sample spacing, so consecutive
    events sit end to end. Returns the new axis, a ``connect`` mask that
    breaks the line between events, and the start of every event on the new
    axis.
    """
    time_ms = np.asarray(time_ms, dtype=float).reshape(-1)
    steps = np.diff(time_ms)
    positive = steps[steps > 0]
    spacing = float(np.median(positive)) if positive.size else 0.0
    # A step clearly longer than the sample spacing leaves one event.
    gap = steps > 1.5 * spacing
    compressed = np.where(gap, spacing, steps)
    axis = np.concatenate(([0.0], np.cumsum(compressed)))
    connect = np.ones(time_ms.size, dtype=bool)
    connect[:-1] = ~gap
    starts = np.concatenate(([0], np.flatnonzero(gap) + 1))
    return axis, connect, axis[starts]


class SequenceSimulationWidget(QWidget):
    """Load/build sequences, configure a 3D object, and inspect sparse output."""

    physical_b1_changed = pyqtSignal(object)
    parameter_loop_requested = pyqtSignal()
    # Emitted with "ideal" or "gradient" whenever the spoiler mode is applied.
    spoiler_mode_changed = pyqtSignal(str)
    spoiling_analysis_requested = pyqtSignal()
    psf_analysis_requested = pyqtSignal()
    kspace_requested = pyqtSignal()
    receiver_noise_requested = pyqtSignal()

    # Generated-sequence forms (notably EPI, CSI, and FLASH) need enough
    # room for a label and its editor alongside the vertical scroll bar.
    # Keeping the focused panel at this width avoids a horizontal scroll bar
    # when switching away from the compact internal FID controls.
    FOCUSED_CONTROL_WIDTH = 600
    # Includes the vertical scrollbar and frame around the controls viewport.
    # At 560 px the viewport is narrower than the controls' minimum size hint,
    # which causes an unnecessary horizontal scrollbar on headless Qt.
    MINIMUM_FOCUSED_CONTROL_WIDTH = 576
    MINIMUM_FOCUSED_VIEWER_WIDTH = 540
    # Below this height the Spin Probe page scrolls instead of shrinking.
    PROBE_PAGE_MINIMUM_HEIGHT = 760
    # Generate, live preview and Run build sequences in a worker thread, so a
    # long build does not freeze the window. Other callers that need the
    # sequence at once build it inline.
    background_sequence_generation = True
    INTERNAL_SOURCE = 0
    EPI_SOURCE = 1
    CSI_SOURCE = 2
    BSSFP_SOURCE = 3
    SS_BSSFP_SOURCE = 4
    RADIAL_ME_BSSFP_SOURCE = 5
    ME_BSSFP_SOURCE = 6
    FLASH_SOURCE = 7
    EPSI_MGE_SOURCE = 8
    PULSEQ_SOURCE = 9
    SLICE_SELECTION_SOURCE = 10
    PRESS_SOURCE = 11
    INVERSION_RECOVERY_SOURCE = 12
    SLICE_FID_SOURCE = 13
    RARE_SOURCE = 14
    DIFFUSION_EPI_SOURCE = 15
    FAIR_ASL_SOURCE = 16
    # Subvoxel spins along the slice normal that resolve the RARE crushers.
    RARE_SLICE_SUBVOXEL_SPINS = 16
    GENERATED_SOURCES = frozenset(
        (
            *range(EPI_SOURCE, EPSI_MGE_SOURCE + 1),
            SLICE_SELECTION_SOURCE,
            PRESS_SOURCE,
            INVERSION_RECOVERY_SOURCE,
            SLICE_FID_SOURCE,
            RARE_SOURCE,
            DIFFUSION_EPI_SOURCE,
            FAIR_ASL_SOURCE,
        )
    )
    CONFIGURABLE_SOURCES = GENERATED_SOURCES | {INTERNAL_SOURCE}
    CARTESIAN_3D_SOURCES = frozenset((BSSFP_SOURCE, SS_BSSFP_SOURCE, ME_BSSFP_SOURCE))
    # Field-name prefix of the forms with read and phase offsets.
    OFFSET_FORM_PREFIXES = {
        EPI_SOURCE: "epi",
        CSI_SOURCE: "csi",
        BSSFP_SOURCE: "bssfp",
        SS_BSSFP_SOURCE: "ss_bssfp",
        RADIAL_ME_BSSFP_SOURCE: "radial_me",
        ME_BSSFP_SOURCE: "me_bssfp",
        FLASH_SOURCE: "flash",
        EPSI_MGE_SOURCE: "epsi",
        PRESS_SOURCE: "press",
        INVERSION_RECOVERY_SOURCE: "ir",
        RARE_SOURCE: "rare",
        DIFFUSION_EPI_SOURCE: "dwi",
        FAIR_ASL_SOURCE: "asl",
    }
    # Tooltip endings of the read/phase offset fields, by where the shift is
    # applied.
    OFFSET_IN_SEQUENCE = (
        "The sequence encodes the shift in the receiver frequency and phase, "
        "as a scanner does, so the exported .seq carries it as well."
    )
    OFFSET_IN_EPI_OR_SPIRAL = (
        "EPI encodes the shift in the receiver frequency and phase, as a "
        "scanner does. A spiral readout applies it as a k-space phase ramp in "
        "the reconstruction; its exported .seq records the offsets."
    )
    OFFSET_IN_CSI = (
        "The phase-encoding steps carry the shift as a receiver phase ramp, so "
        "the exported .seq carries it as well."
    )
    OFFSET_IN_RECONSTRUCTION = (
        "The reconstruction applies the shift as a k-space phase ramp, as a "
        "scanner does for radial readouts; the exported .seq records the "
        "offsets."
    )
    NO_PHANTOM_MESSAGE = (
        "No phantom is loaded in the Phantom tab. Create or load one first."
    )

    def __init__(self, parent=None):
        super().__init__(parent)
        self.program: Optional[SequenceProgram] = None
        self._generated_pulseq_sequence = None
        self._sequence_generation_pending = False
        self._sequence_generation_failed = False
        self._sequence_status_detail = ""
        self._generated_sequence_source_index = None
        self._selected_sequence_source_index = 0
        self._generation_error = ""
        self._generation_recovery_note = ""
        self._probe_frequency_defaults_initialized = False
        self.acquisition: Optional[CartesianAcquisition] = None
        self.acquisition_frames: Optional[CartesianAcquisitionFrames] = None
        self.acquisition_volumes: Optional[CartesianAcquisitionVolumes] = None
        self.spiral_acquisition: Optional[SpiralAcquisition] = None
        self.spectroscopic_acquisition: Optional[SpectroscopicAcquisition] = None
        self.phantom: Optional[Phantom] = None
        self.result = None
        self.magnetization_animation = None
        self._active_session_run_id = None
        self._project_export_contexts = {}
        self._restoring_session_run = False
        self.probe_result = None
        self._probe_session_runs = {}
        self._sequence_revision = 0
        self._probe_sequence_revision = None
        self._split_csi_data = None
        self._csi_click_view_initialized = False
        self.worker = None
        self.probe_worker = None
        self.pulseq_load_worker = None
        self._sequence_generation = None
        self._sequence_generation_restart = False
        # Generation threads stay referenced until Qt reports them finished.
        self._sequence_generation_threads = []
        self._run_waiting_for_generation = False
        self._pulseq_spoiler_warning_dialog = None
        self.script_process = None
        self.script_output_dialog = None
        self.script_output = None
        self._script_path = None
        self._script_sequence_snapshot = {}
        self._acquisition_compiled = None
        self._simulation_started_at = None
        self._simulation_started_at_utc = None
        self._probe_started_at = None
        self._probe_started_at_utc = None
        # Progress estimate of the sequence run or spin probe in the run area.
        self._run_progress = None
        self._loop_progress = None
        self._progress_format_before_save = ""
        self._probe_playback_anchor_wall = None
        self._probe_playback_anchor_time_ms = None
        self._probe_playback_indices = np.zeros(0, dtype=np.int64)
        self._probe_playback_clock_ms = np.zeros(0, dtype=float)
        self._sequence_plot_window_s = None
        self._sequence_plot_pending_window_s = None
        self._sequence_plot_default_range_ms = None
        self._syncing_sequence_plot_ranges = False
        self._preserve_sequence_plot_range_on_next_show = False
        self._rf_waveform_item = None
        self._rf_phase_item = None
        self._gradient_load_cache = None
        self._gradient_waveform_items = {}
        self._sequence_spoiler_markers = []
        self._sequence_timing_markers = []
        self._sequence_timing_marker_data = None
        self._rf_designer = None
        self._rf_designer_pulse_data = None
        self._rf_designer_pulse_error = "No RF Pulse Designer waveform is available"
        self._spectral_spatial_pulse_data = None
        self._spectral_spatial_pulse_library = SpectralSpatialPulseLibrary()
        self._spectral_spatial_schedule = SpectralSpatialSchedule()
        self._spectral_spatial_selected_pulse_id = None
        self._spectral_spatial_pulse_error = (
            "No spectral-spatial pulse has been designed"
        )
        self._parameter_loop_state = None
        # Phantom rebuilt for the current value of a phantom loop parameter.
        self._parameter_loop_phantom = None
        self._parameter_loop_save_worker = None
        QApplication.instance().aboutToQuit.connect(self._wait_for_parameter_loop_save)
        QApplication.instance().aboutToQuit.connect(
            self._wait_for_sequence_generation_threads
        )
        self.probe_playback_timer = QTimer(self)
        self.probe_playback_timer.setInterval(16)
        self.probe_playback_timer.timeout.connect(self._advance_probe_playback)
        self._resolving_epsi_timing = False
        self._epsi_timing_notes: list[str] = []
        self.epsi_timing_settle_timer = QTimer(self)
        self.epsi_timing_settle_timer.setSingleShot(True)
        self.epsi_timing_settle_timer.setInterval(600)
        self.epsi_timing_settle_timer.timeout.connect(self._settle_epsi_mge_timing)
        self._resolving_flash_timing = False
        self._flash_timing_notes: list[str] = []
        self.flash_timing_settle_timer = QTimer(self)
        self.flash_timing_settle_timer.setSingleShot(True)
        self.flash_timing_settle_timer.setInterval(600)
        self.flash_timing_settle_timer.timeout.connect(self._settle_flash_timing)
        self._resolving_ir_timing = False
        self._ir_timing_notes: list[str] = []
        self.ir_timing_settle_timer = QTimer(self)
        self.ir_timing_settle_timer.setSingleShot(True)
        self.ir_timing_settle_timer.setInterval(600)
        self.ir_timing_settle_timer.timeout.connect(self._settle_ir_timing)
        self._resolving_rare_timing = False
        self._rare_timing_notes: list[str] = []
        self.rare_timing_settle_timer = QTimer(self)
        self.rare_timing_settle_timer.setSingleShot(True)
        self.rare_timing_settle_timer.setInterval(600)
        self.rare_timing_settle_timer.timeout.connect(self._settle_rare_timing)
        self._resolving_dwi_timing = False
        self.dwi_timing_settle_timer = QTimer(self)
        self.dwi_timing_settle_timer.setSingleShot(True)
        self.dwi_timing_settle_timer.setInterval(600)
        self.dwi_timing_settle_timer.timeout.connect(self._settle_dwi_timing)
        self._resolving_asl_timing = False
        self.asl_timing_settle_timer = QTimer(self)
        self.asl_timing_settle_timer.setSingleShot(True)
        self.asl_timing_settle_timer.setInterval(600)
        self.asl_timing_settle_timer.timeout.connect(self._settle_asl_timing)
        self._resolving_epi_timing = False
        self._epi_timing_notes: list[str] = []
        self._last_timing_status = None
        self.epi_timing_settle_timer = QTimer(self)
        self.epi_timing_settle_timer.setSingleShot(True)
        self.epi_timing_settle_timer.setInterval(600)
        self.epi_timing_settle_timer.timeout.connect(self._settle_epi_timing)
        self.sequence_plot_refresh_timer = QTimer(self)
        self.sequence_plot_refresh_timer.setSingleShot(True)
        self.sequence_plot_refresh_timer.setInterval(60)
        self.sequence_plot_refresh_timer.timeout.connect(
            self._refresh_pending_sequence_plot
        )
        self.simulation_time_timer = QTimer(self)
        self.simulation_time_timer.setInterval(1000)
        self.simulation_time_timer.timeout.connect(self._update_run_progress_display)
        settings = getattr(parent, "app_settings", None)
        self.app_settings = settings
        self.signal_unit = normalize_signal_unit(
            settings.value("sequence/signal_unit", "physical")
            if settings is not None
            else "physical"
        )
        self.workspace_defaults = WorkspaceDefaults.from_settings(settings)
        self.sequence_preset_store = SequencePresetStore()
        self.scanner_parameters = load_scanner_parameters(settings)
        try:
            animation_memory_budget_mib = float(
                settings.value("memory/animation_replay_mib", 512.0)
                if settings is not None
                else 512.0
            )
        except (TypeError, ValueError):
            animation_memory_budget_mib = 512.0
        if not np.isfinite(animation_memory_budget_mib) or not (
            16.0 <= animation_memory_budget_mib <= 1024.0 * 1024.0
        ):
            animation_memory_budget_mib = 512.0
        self.animation_memory_budget_bytes = int(animation_memory_budget_mib * 1024**2)
        self.live_preview_enabled = (
            bool(settings.value("sequence/live_progress_enabled", True, type=bool))
            if settings is not None
            else True
        )
        sequence_kernel, dynamic_sequence_kernel = load_kernel_settings(settings)
        spoiler_mode = (
            str(settings.value("sequence/spoiler_mode", "ideal"))
            if settings is not None
            else "ideal"
        )
        if spoiler_mode not in {"ideal", "gradient"}:
            spoiler_mode = "ideal"
        default_subvoxel_counts = (1, 1, 9)
        subvoxel_counts = []
        for axis, default in zip("xyz", default_subvoxel_counts):
            try:
                count = int(
                    settings.value(f"sequence/subvoxel_spins_{axis}", default)
                    if settings is not None
                    else default
                )
            except (TypeError, ValueError):
                count = default
            subvoxel_counts.append(count if 1 <= count <= 128 else default)
        subvoxel_sampling_method = (
            str(settings.value("sequence/subvoxel_sampling_method", "midpoint"))
            if settings is not None
            else "midpoint"
        )
        if subvoxel_sampling_method not in {"midpoint", "stratified"}:
            subvoxel_sampling_method = "midpoint"
        try:
            sequence_timestep_us = float(
                settings.value("sequence/timestep_us", DEFAULT_SEQUENCE_TIMESTEP_US)
                if settings is not None
                else DEFAULT_SEQUENCE_TIMESTEP_US
            )
        except (TypeError, ValueError):
            sequence_timestep_us = DEFAULT_SEQUENCE_TIMESTEP_US
        if (
            not np.isfinite(sequence_timestep_us)
            or not 0.1 <= sequence_timestep_us <= 1000.0
        ):
            sequence_timestep_us = DEFAULT_SEQUENCE_TIMESTEP_US
        thread_mode = (
            str(settings.value("simulation/thread_mode", "automatic"))
            if settings is not None
            else "automatic"
        )
        try:
            manual_threads = int(
                settings.value("simulation/manual_threads", 4)
                if settings is not None
                else 4
            )
        except (TypeError, ValueError):
            manual_threads = 4
        if thread_mode not in {"automatic", "manual"}:
            thread_mode = "automatic"
        configured_threads = (
            None if thread_mode == "automatic" else max(1, manual_threads)
        )
        self.acquisition_note = ""
        self.simulator = BlochSimulator(
            use_parallel=True,
            num_threads=configured_threads,
            sequence_kernel=sequence_kernel,
            dynamic_sequence_kernel=dynamic_sequence_kernel,
        )
        self._initial_sequence_timestep_us = sequence_timestep_us
        self._sequence_section_titles_bold = (
            bool(
                settings.value(
                    "interface/bold_sequence_section_titles", True, type=bool
                )
            )
            if settings is not None
            else True
        )
        self._color_accents = (
            bool(settings.value("interface/color_accents", True, type=bool))
            if settings is not None
            else True
        )
        self._sequence_timing_visible = (
            bool(settings.value("interface/show_sequence_timing_row", False, type=bool))
            if settings is not None
            else False
        )
        self.spoiler_mode = spoiler_mode
        self.subvoxel_spin_counts = (
            tuple(subvoxel_counts) if spoiler_mode == "gradient" else (1, 1, 1)
        )
        self.subvoxel_sampling_method = subvoxel_sampling_method
        self._build_ui()
        self.set_sequence_section_titles_bold(self._sequence_section_titles_bold)
        self._last_valid_epi_bandwidth_khz = self.sampling_bandwidth_khz.value()
        self._last_valid_flash_bandwidth_khz = self.flash_sampling_bandwidth_khz.value()
        self._last_valid_ir_bandwidth_khz = self.ir_sampling_bandwidth_khz.value()
        self._last_valid_rare_bandwidth_khz = self.rare_sampling_bandwidth_khz.value()
        self._last_valid_dwi_bandwidth_khz = self.dwi_sampling_bandwidth_khz.value()
        self._run_motion_phantom = None
        self._last_valid_asl_bandwidth_khz = self.asl_sampling_bandwidth_khz.value()
        self._connect_rf_designer(parent)
        self._load_default_sequence()
        # Typing 0 into a field picks the smallest value the sequence allows.
        self.zero_to_minimum = ZeroToMinimum(
            self._sequence_form_accepts, self._sequence_form_minimum_hint, self
        )
        self.zero_to_minimum.install(spin_boxes(self))
        # Show the planned geometry first; results replace it only on request.
        self.views.setCurrentIndex(self.geometry_tab_index)

    def _load_default_sequence(self) -> None:
        """Start with a generated 2D FLASH and fall back to the internal FID.

        A startup preset chosen in the Presets menu replaces the FLASH default.
        """
        self.sequence_source.setCurrentIndex(self.FLASH_SOURCE)
        if not self._reload_selected_generated_sequence():
            self.sequence_source.setCurrentIndex(self.INTERNAL_SOURCE)
        startup = self.startup_sequence_preset()
        if startup and self.sequence_preset_store.exists(startup):
            try:
                apply_sequence_preset(self, self.sequence_preset_store.load(startup))
            except Exception as exc:
                self.status.setText(f"Startup preset {startup!r} not loaded: {exc}")

    def startup_sequence_preset(self) -> str:
        if self.app_settings is None:
            return ""
        return str(self.app_settings.value(STARTUP_PRESET_KEY, "") or "")

    def set_startup_sequence_preset(self, name: str) -> None:
        if self.app_settings is not None:
            self.app_settings.setValue(STARTUP_PRESET_KEY, name)

    def _rebuild_sequence_presets_menu(self) -> None:
        menu = self.sequence_presets_menu
        menu.clear()
        menu.addAction(
            "Save current settings as preset…", self._save_sequence_preset_dialog
        )
        names = self.sequence_preset_store.names()
        load_menu = menu.addMenu("Load preset")
        delete_menu = menu.addMenu("Delete preset")
        startup_menu = menu.addMenu("Startup preset")
        startup = self.startup_sequence_preset()
        default_action = startup_menu.addAction("Built-in default (FLASH)")
        default_action.setCheckable(True)
        default_action.setChecked(startup not in names)
        default_action.triggered.connect(lambda: self.set_startup_sequence_preset(""))
        startup_menu.addSeparator()
        for name in names:
            load_menu.addAction(name, lambda name=name: self.load_sequence_preset(name))
            delete_menu.addAction(
                name, lambda name=name: self._delete_sequence_preset(name)
            )
            action = startup_menu.addAction(name)
            action.setCheckable(True)
            action.setChecked(name == startup)
            action.triggered.connect(
                lambda _checked=False, name=name: self.set_startup_sequence_preset(name)
            )
        for submenu in (load_menu, delete_menu):
            submenu.setEnabled(bool(names))
        menu.addSeparator()
        menu.addAction("Import preset file…", self._import_sequence_preset)
        menu.addAction("Export current settings…", self._export_sequence_preset)

    def save_sequence_preset(self, name: str):
        """Store the current sequence settings under a preset name."""
        path = self.sequence_preset_store.save(name, capture_sequence_preset(self))
        self.status.setText(f"Sequence preset saved: {path.stem}")
        return path

    def load_sequence_preset(self, name: str) -> None:
        """Apply a stored preset to every sequence form and regenerate."""
        try:
            apply_sequence_preset(self, self.sequence_preset_store.load(name))
        except Exception as exc:
            QMessageBox.warning(self, "Load sequence preset", str(exc))
            return
        self.status.setText(f"Sequence preset loaded: {name}")

    def _save_sequence_preset_dialog(self) -> None:
        name, accepted = QInputDialog.getText(
            self,
            "Save sequence preset",
            "Preset name (sequence settings only, no phantom or results):",
            text=self.sequence_source.currentText(),
        )
        name = name.strip()
        if not accepted or not name:
            return
        if self.sequence_preset_store.exists(name):
            answer = QMessageBox.question(
                self,
                "Save sequence preset",
                f"Replace the existing preset {name!r}?",
            )
            if answer != QMessageBox.Yes:
                return
        try:
            self.save_sequence_preset(name)
        except Exception as exc:
            QMessageBox.warning(self, "Save sequence preset", str(exc))

    def _delete_sequence_preset(self, name: str) -> None:
        answer = QMessageBox.question(
            self, "Delete sequence preset", f"Delete the preset {name!r}?"
        )
        if answer != QMessageBox.Yes:
            return
        self.sequence_preset_store.delete(name)
        if self.startup_sequence_preset() == name:
            self.set_startup_sequence_preset("")
        self.status.setText(f"Sequence preset deleted: {name}")

    def _import_sequence_preset(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self, "Import sequence preset", "", "Sequence preset (*.json)"
        )
        if not path:
            return
        try:
            preset = read_preset_file(Path(path))
            self.sequence_preset_store.save(Path(path).stem, preset)
            apply_sequence_preset(self, preset)
        except Exception as exc:
            QMessageBox.warning(self, "Import sequence preset", str(exc))
            return
        self.status.setText(f"Sequence preset imported: {Path(path).stem}")

    def _export_sequence_preset(self) -> None:
        path, _ = QFileDialog.getSaveFileName(
            self,
            "Export sequence preset",
            f"{self.sequence_source.currentText()}.json",
            "Sequence preset (*.json)",
        )
        if not path:
            return
        try:
            write_preset_file(Path(path), capture_sequence_preset(self))
        except Exception as exc:
            QMessageBox.warning(self, "Export sequence preset", str(exc))

    def _connect_rf_designer(self, parent) -> None:
        """Subscribe to the main RF designer when hosted by the desktop app."""
        designer = getattr(parent, "rf_designer", None)
        if designer is None:
            return
        self._rf_designer = designer
        self.set_rf_designer_pulse(designer.get_pulse(), reload_sequence=False)
        designer.pulse_changed.connect(self.set_rf_designer_pulse)

    def set_sequence_section_titles_bold(self, enabled: bool) -> None:
        """Set the shared weight of section headings across every sequence form."""
        self._sequence_section_titles_bold = bool(enabled)
        weight = "bold" if self._sequence_section_titles_bold else "normal"
        for label in self.findChildren(QLabel, "sequence_section_title"):
            font = label.font()
            font.setBold(self._sequence_section_titles_bold)
            label.setFont(font)
            # The enclosing QGroupBox stylesheet normalizes child widgets on
            # some Qt styles, so make this preference explicit on each title.
            label.setStyleSheet(f"font-weight: {weight};")

    def set_color_accents(self, enabled: bool) -> None:
        """Green run button and a progress bar tinted orange to green."""
        self._color_accents = bool(enabled)
        accent = RUN_BUTTON_ACCENT_STYLE if self._color_accents else ""
        self.run_button.setStyleSheet(accent)
        self.progress_accent.set_enabled(self._color_accents)
        self.loop_progress_accent.set_enabled(self._color_accents)

    def set_sequence_timing_visible(self, enabled: bool) -> None:
        """Apply the preview preference immediately without regenerating a sequence."""
        self._sequence_timing_visible = bool(enabled)
        self.sequence_timing_summary.setVisible(self._sequence_timing_visible)
        self._refresh_sequence_timing_markers()

    def _refresh_sequence_timing_markers(self) -> None:
        """Redraw declared TE/TR markers for the displayed preview window."""
        for marker in self._sequence_timing_markers:
            for plot in (self.rf_plot, self.gradient_plot):
                plot.removeItem(marker)
        self._sequence_timing_markers = []
        window = self._sequence_plot_window_s
        if not self._sequence_timing_visible or self.program is None or window is None:
            return
        if self._sequence_timing_marker_data is None:
            self._sequence_timing_marker_data = _sequence_preview_timing_markers(
                self.program
            )
        # Long sequences declare one TR boundary per repetition, so only the
        # markers inside the visible window become scene items.
        for position_s, label, color in self._sequence_timing_marker_data:
            if not window[0] - 1e-12 <= position_s <= window[1] + 1e-12:
                continue
            pen = pg.mkPen(color, width=1.25, style=Qt.DotLine)
            for plot, text in ((self.rf_plot, label), (self.gradient_plot, None)):
                marker = pg.InfiniteLine(
                    pos=position_s * 1000.0,
                    angle=90,
                    movable=False,
                    pen=pen,
                    label=text,
                    labelOpts={"position": 0.92, "color": color},
                )
                marker.setToolTip(label)
                plot.addItem(marker, ignoreBounds=True)
                self._sequence_timing_markers.append(marker)

    def set_default_fov_mm(self, fov_mm) -> None:
        """Apply newly saved FOV defaults to editable generated-sequence controls."""
        x, y, z = (float(value) for value in fov_mm)
        controls = (
            (self.epi_read_fov_mm, x),
            (self.epi_phase_fov_mm, y),
            (self.epsi_read_fov_mm, x),
            (self.epsi_phase_fov_mm, y),
            (self.csi_read_fov_mm, x),
            (self.csi_phase_fov_mm, y),
            (self.flash_read_fov_mm, x),
            (self.flash_phase_fov_mm, y),
            (self.ir_read_fov_mm, x),
            (self.ir_phase_fov_mm, y),
            (self.rare_read_fov_mm, x),
            (self.rare_phase_fov_mm, y),
            (self.bssfp_read_fov_mm, x),
            (self.bssfp_phase_fov_mm, y),
            (self.bssfp_partition_fov_mm, z),
            (self.fov_mm, x),
            (self.fov_z_mm, z),
        )
        for control, value in controls:
            control.setValue(value)

    def set_workspace_defaults(self, defaults: WorkspaceDefaults) -> None:
        """Immediately apply newly saved defaults to the active workspace."""
        self.workspace_defaults = defaults
        self.set_default_fov_mm(defaults.sequence_fov_mm)
        self.field_strength_t.setValue(defaults.field_strength_t)
        self.nucleus.setCurrentText(defaults.phantom_nucleus)
        self.sequence_reference_ppm.setValue(
            defaults.sequence_reference_ppm(self.nucleus.currentText())
        )

    def _export_directory(self) -> Path:
        """Resolve the application-wide configured export directory."""
        provider = getattr(self.window(), "_get_export_directory", None)
        if callable(provider):
            try:
                path = Path(provider())
                path.mkdir(parents=True, exist_ok=True)
                return path
            except Exception:
                pass
        return workspace_directory("exports")

    def set_rf_designer_pulse(
        self, pulse, state=None, *, reload_sequence: bool = True
    ) -> None:
        """Import the current RF Designer waveform as a reusable excitation shape."""
        try:
            if pulse is None or len(pulse) != 2:
                raise ValueError("design a valid RF pulse in the RF Design tab first")
            b1_gauss, time_s = pulse
            b1_gauss = np.asarray(b1_gauss, dtype=np.complex128).reshape(-1)
            time_s = np.asarray(time_s, dtype=float).reshape(-1)
            if (
                b1_gauss.size == 0
                or b1_gauss.size != time_s.size
                or not np.all(np.isfinite(b1_gauss))
                or not np.all(np.isfinite(time_s))
            ):
                raise ValueError("RF Designer waveform and time axis must be finite")
            if time_s.size > 1 and np.any(np.diff(time_s) <= 0):
                raise ValueError("RF Designer time axis must be strictly increasing")

            if state is None and self._rf_designer is not None:
                state = self._rf_designer.get_state()
            state = dict(state or {})
            duration_s = float(state.get("duration", 0.0)) / 1000.0
            if not np.isfinite(duration_s) or duration_s <= 0:
                duration_s = (
                    float(np.median(np.diff(time_s))) * time_s.size
                    if time_s.size > 1
                    else self.scanner_parameters.rf_raster_time_s
                )
            raster_s = duration_s / b1_gauss.size
            waveform_hz = np.asarray(rf_gauss_to_hz(b1_gauss), np.complex128)
            time_bandwidth_product = state.get("time_bandwidth_product", 0.0)
            time_bandwidth_product = (
                float(time_bandwidth_product)
                if time_bandwidth_product is not None
                else 0.0
            )
            if not np.isfinite(time_bandwidth_product) or time_bandwidth_product <= 0:
                time_bandwidth_product = rf_envelope_time_bandwidth_product(
                    waveform_hz, raster_s
                )
            reference_flip_angle_deg = float(state.get("flip_angle", 0.0))
            if (
                not np.isfinite(reference_flip_angle_deg)
                or reference_flip_angle_deg <= 0
            ):
                reference_flip_angle_deg = 360.0 * abs(np.sum(waveform_hz) * raster_s)
            if reference_flip_angle_deg <= 0:
                raise ValueError(
                    "RF Designer pulse needs a positive reference flip angle"
                )
            waveform_hz.setflags(write=False)
            self._rf_designer_pulse_data = {
                "waveform_hz": waveform_hz,
                "raster_s": raster_s,
                "duration_s": duration_s,
                "flip_angle_deg": reference_flip_angle_deg,
                "name": str(state.get("pulse_type", "custom")),
                "frequency_offset_hz": float(state.get("freq_offset", 0.0)),
                "time_bandwidth_product": time_bandwidth_product,
                "loaded_file": state.get("loaded_file"),
            }
            self._rf_designer_pulse_error = ""
            self._update_rf_designer_item_labels()
            for prefix in (
                "fid",
                "epi",
                "epsi",
                "csi",
                "flash",
                "bssfp",
                "ss_bssfp",
                "radial_me",
                "me_bssfp",
                "slice_selection",
                "press",
                "ir",
                "slice_fid",
                "rare",
            ):
                duration_control = getattr(self, f"{prefix}_rf_duration_ms", None)
                if duration_control is None:
                    continue
                previous = duration_control.blockSignals(True)
                if self._selected_shared_rf_pulse_type(prefix) == "designer":
                    duration_control.setValue(duration_s * 1000.0)
                duration_control.blockSignals(previous)
                if self._selected_shared_rf_pulse_type(prefix) == "designer":
                    self._update_shared_rf_controls(prefix)
        except Exception as exc:
            self._rf_designer_pulse_data = None
            self._rf_designer_pulse_error = str(exc)

        if reload_sequence and any(
            hasattr(self, f"{prefix}_rf_pulse_type")
            and self._selected_shared_rf_pulse_type(prefix) == "designer"
            for prefix in (
                "fid",
                "epi",
                "epsi",
                "csi",
                "flash",
                "bssfp",
                "ss_bssfp",
                "radial_me",
                "me_bssfp",
                "slice_selection",
                "press",
                "ir",
                "slice_fid",
                "rare",
            )
        ):
            self._request_generated_sequence_refresh()

    def rf_designer_pulse_state(self):
        """Return the Sequence Mode RF waveform in project-safe form."""
        if self._rf_designer_pulse_data is None:
            return None
        state = dict(self._rf_designer_pulse_data)
        state["waveform_hz"] = np.array(state["waveform_hz"], copy=True)
        return state

    def spectral_spatial_pulse_state(self):
        """Return the selected pulse in the historical singleton format."""
        if self._spectral_spatial_pulse_data is None:
            return None
        return self._spectral_spatial_pulse_data.to_dict()

    def spectral_spatial_pulse_library_state(self):
        """Return the complete reusable SPSP pulse library."""
        return self._spectral_spatial_pulse_library.to_dict()

    def spectral_spatial_schedule_state(self):
        """Return the ordered cyclic SPSP schedule."""
        return self._spectral_spatial_schedule.to_dict()

    def restore_spectral_spatial_schedule_state(
        self, library_state, schedule_state, *, legacy_pulse_state=None
    ):
        """Restore new SPSP state or migrate an old singleton project."""
        library, schedule, _ = migrate_spectral_spatial_state(
            library=library_state,
            schedule=schedule_state,
            legacy_pulse=legacy_pulse_state,
        )
        self._spectral_spatial_pulse_library = library
        self._spectral_spatial_schedule = schedule
        selected_id = None
        if schedule.entries:
            selected_id = schedule.entries[0].pulse_id
        elif library.pulses:
            selected_id = next(iter(library.pulses))
        self._spectral_spatial_selected_pulse_id = selected_id
        self._spectral_spatial_pulse_data = (
            None if selected_id is None else library.get(selected_id)
        )
        self._spectral_spatial_pulse_error = (
            "No spectral-spatial pulse has been designed"
            if self._spectral_spatial_pulse_data is None
            else ""
        )
        for prefix in (
            "fid",
            "epi",
            "epsi",
            "csi",
            "flash",
            "bssfp",
            "ss_bssfp",
            "radial_me",
            "me_bssfp",
            "slice_selection",
            "press",
            "ir",
            "slice_fid",
            "rare",
        ):
            if hasattr(self, f"{prefix}_rf_pulse_type"):
                self._update_shared_rf_controls(prefix)
        return self._spectral_spatial_pulse_data is not None

    def restore_spectral_spatial_pulse_state(self, state):
        """Restore the historical singleton SPSP project representation."""
        if not state:
            return False
        return self.restore_spectral_spatial_schedule_state(
            None, None, legacy_pulse_state=state
        )

    @staticmethod
    def _rf_designer_pulse_state_from_program(program):
        """Recover a missing legacy designer waveform from a saved program."""
        if program is None or not program.rf_events:
            return None
        definitions = dict(program.metadata.get("definitions", {}))
        if str(definitions.get("RFPulseType", "")).lower() != "designer":
            return None

        try:
            target_flip_angle_deg = float(definitions.get("FlipAngleDeg"))
        except (TypeError, ValueError):
            target_flip_angle_deg = float("nan")

        # Preparation pulses can precede the main excitation.  Prefer the RF
        # event whose coherent flip is closest to the sequence's nominal flip.
        candidates = []
        for event in program.rf_events:
            waveform_hz = np.asarray(event.samples_hz, dtype=np.complex128)
            flip_angle_deg = 360.0 * abs(np.sum(waveform_hz) * event.raster_s)
            distance = (
                abs(flip_angle_deg - target_flip_angle_deg)
                if np.isfinite(target_flip_angle_deg)
                else -flip_angle_deg
            )
            candidates.append((distance, -flip_angle_deg, event, waveform_hz))
        _, _, event, waveform_hz = min(candidates, key=lambda item: item[:2])
        actual_flip_angle_deg = 360.0 * abs(np.sum(waveform_hz) * event.raster_s)
        reference_flip_angle_deg = (
            target_flip_angle_deg
            if np.isfinite(target_flip_angle_deg) and target_flip_angle_deg > 0.0
            else actual_flip_angle_deg
        )
        time_bandwidth_product = definitions.get("RFTimeBandwidthProduct", 0.0)
        try:
            time_bandwidth_product = float(time_bandwidth_product)
        except (TypeError, ValueError):
            time_bandwidth_product = 0.0
        if not np.isfinite(time_bandwidth_product) or time_bandwidth_product <= 0.0:
            time_bandwidth_product = rf_envelope_time_bandwidth_product(
                waveform_hz, event.raster_s
            )
        return {
            "waveform_hz": np.array(waveform_hz, copy=True),
            "raster_s": float(event.raster_s),
            "duration_s": float(waveform_hz.size * event.raster_s),
            "flip_angle_deg": float(reference_flip_angle_deg),
            "name": str(definitions.get("RFDesignerPulseName", "designer")),
            "frequency_offset_hz": float(
                definitions.get("RFFrequencyOffset", event.frequency_offset_hz)
            ),
            "time_bandwidth_product": float(time_bandwidth_product),
        }

    def restore_rf_designer_pulse_state(self, state, *, program=None):
        """Restore a persisted waveform, with migration for legacy projects."""
        if not state:
            state = self._rf_designer_pulse_state_from_program(program)
        if not state:
            return False

        waveform_hz = np.asarray(
            state.get("waveform_hz", ()), dtype=np.complex128
        ).reshape(-1)
        raster_s = float(state.get("raster_s", 0.0))
        if (
            waveform_hz.size == 0
            or not np.all(np.isfinite(waveform_hz))
            or not np.isfinite(raster_s)
            or raster_s <= 0.0
        ):
            raise ValueError("Saved RF Designer waveform is invalid")
        flip_angle_deg = float(state.get("flip_angle_deg", 0.0))
        if not np.isfinite(flip_angle_deg) or flip_angle_deg <= 0.0:
            raise ValueError("Saved RF Designer flip angle is invalid")
        time_bandwidth_product = float(state.get("time_bandwidth_product", 0.0))
        if not np.isfinite(time_bandwidth_product) or time_bandwidth_product <= 0.0:
            time_bandwidth_product = rf_envelope_time_bandwidth_product(
                waveform_hz, raster_s
            )
        frequency_offset_hz = float(state.get("frequency_offset_hz", 0.0))
        if not np.isfinite(frequency_offset_hz):
            raise ValueError("Saved RF Designer frequency offset is invalid")
        waveform_hz = np.array(waveform_hz, copy=True)
        waveform_hz.setflags(write=False)
        self._rf_designer_pulse_data = {
            "waveform_hz": waveform_hz,
            "raster_s": raster_s,
            "duration_s": float(waveform_hz.size * raster_s),
            "flip_angle_deg": flip_angle_deg,
            "name": str(state.get("name", "designer")),
            "frequency_offset_hz": frequency_offset_hz,
            "time_bandwidth_product": time_bandwidth_product,
        }
        self._rf_designer_pulse_error = ""
        for prefix in (
            "fid",
            "epi",
            "epsi",
            "csi",
            "flash",
            "bssfp",
            "ss_bssfp",
            "radial_me",
            "me_bssfp",
            "slice_selection",
            "press",
            "ir",
            "slice_fid",
            "rare",
        ):
            if self._selected_shared_rf_pulse_type(prefix) == "designer":
                self._update_shared_rf_controls(prefix)
        return True

    def _update_rf_designer_item_labels(self):
        """Show a loaded file name instead of "RF Pulse Designer"."""
        data = self._rf_designer_pulse_data or {}
        loaded_file = data.get("loaded_file")
        label = f"Loaded: {loaded_file}" if loaded_file else None
        for prefix in (
            "fid",
            "epi",
            "epsi",
            "csi",
            "flash",
            "bssfp",
            "ss_bssfp",
            "radial_me",
            "me_bssfp",
            "slice_selection",
            "press",
            "ir",
            "slice_fid",
            "rare",
        ):
            combo = getattr(self, f"{prefix}_rf_pulse_type", None)
            if isinstance(combo, _RfPulseTypeComboBox):
                combo.set_display_text("RF Pulse Designer", label)

    def _load_sequence_rf_pulse(self, prefix):
        """Load a Free-Mode-compatible RF file directly from Sequence Mode."""
        filename, _ = QFileDialog.getOpenFileName(
            self,
            "Load RF Pulse",
            "",
            "Pulse Files (*.exc *.dat *.txt *.csv);;All Files (*)",
        )
        if not filename:
            return
        try:
            path = Path(filename)
            if path.suffix.lower() == ".exc":
                from ..pulse_loader import load_pulse_from_file

                b1_gauss, time_s, metadata = load_pulse_from_file(path)
            else:
                dialog = PulseImportDialog(self, str(path))
                if dialog.exec_() != QDialog.Accepted:
                    return
                options = dialog.get_options()
                from ..pulse_loader import load_pulse_from_file

                b1_gauss, time_s, metadata = load_pulse_from_file(
                    path,
                    duration_s=options["duration_s"],
                    amplitude_unit=options["amp_unit"],
                    phase_unit=options["phase_unit"],
                    layout=options["layout"],
                )
            duration_s = float(getattr(metadata, "duration", 0.0))
            if duration_s <= 0:
                time_values = np.asarray(time_s, dtype=float)
                duration_s = (
                    float(np.median(np.diff(time_values))) * time_values.size
                    if time_values.size > 1
                    else self.scanner_parameters.rf_raster_time_s
                )
            flip_angle = float(getattr(metadata, "flip_angle", 0.0))
            bandwidth_factor = getattr(metadata, "bwfac", 0.0)
            bandwidth_factor = (
                float(bandwidth_factor) if bandwidth_factor is not None else 0.0
            )
            self.set_rf_designer_pulse(
                (b1_gauss, time_s),
                {
                    "duration": duration_s * 1000.0,
                    "flip_angle": flip_angle,
                    "pulse_type": path.name,
                    "freq_offset": 0.0,
                    "time_bandwidth_product": bandwidth_factor,
                    "loaded_file": path.name,
                },
                reload_sequence=False,
            )
            if self._rf_designer_pulse_data is None:
                raise ValueError(self._rf_designer_pulse_error)
            pulse_type = getattr(self, f"{prefix}_rf_pulse_type")
            designer_was_selected = pulse_type.currentText() == "RF Pulse Designer"
            pulse_type.setCurrentText("RF Pulse Designer")
            self._update_shared_rf_controls(prefix)
            # The first loaded waveform normally triggers regeneration through
            # the combo-box change. Replacing it does not change the selection,
            # so explicitly invalidate the generated program in that case.
            if designer_was_selected:
                self._request_generated_sequence_refresh()
        except Exception as exc:
            QMessageBox.critical(self, "RF pulse load failed", str(exc))

    def _shared_rf_target_thickness_m(self, prefix):
        """Return the current slice or slab thickness for an RF form."""
        controls = {
            "epi": self.epi_slice_thickness_mm,
            "epsi": self.epsi_slice_thickness_mm,
            "csi": self.csi_slice_thickness_mm,
            "flash": self.flash_slice_thickness_mm,
            "bssfp": self.bssfp_partition_fov_mm,
            "ss_bssfp": self.ss_bssfp_partition_fov_mm,
            "radial_me": self.radial_me_fov_mm,
            "me_bssfp": self.me_bssfp_partition_fov_mm,
            "slice_selection": self.slice_selection_thickness_mm,
            "press": self.press_slice_size_mm,
            "ir": self.ir_slice_thickness_mm,
            "rare": self.rare_slice_thickness_mm,
            "dwi": self.dwi_slice_thickness_mm,
            "asl": self.asl_slice_thickness_mm,
            "slice_fid": self.slice_fid_thickness_mm,
        }
        return float(controls[prefix].value()) / 1000.0

    def _design_spectral_spatial_pulse(self, prefix):
        """Open the coupled RF/gradient designer for one Sequence Mode form."""
        nucleus = self.nucleus.currentText()
        initial_pulse = self._spectral_spatial_pulse_data
        if initial_pulse is not None and initial_pulse.nucleus != nucleus:
            initial_pulse = None
        dialog = SpectralSpatialPulseDesignerDialog(
            self,
            scanner_parameters=self.scanner_parameters,
            nucleus=nucleus,
            field_strength_t=self.field_strength_t.value(),
            sequence_reference_ppm=self.sequence_reference_ppm.value(),
            carrier_offset_hz=getattr(self, f"{prefix}_rf_offset_hz").value(),
            target_thickness_m=self._shared_rf_target_thickness_m(prefix),
            initial_pulse=initial_pulse,
            phantom=self._loaded_designed_phantom(),
        )
        if dialog.exec_() != QDialog.Accepted:
            return
        pulse = dialog.pulse()
        if pulse is None:
            return
        pulse_id = self._spectral_spatial_selected_pulse_id
        if (
            pulse_id is not None
            and pulse_id in self._spectral_spatial_pulse_library.pulses
        ):
            self._spectral_spatial_pulse_library.replace(pulse_id, pulse)
        else:
            pulse_id = self._spectral_spatial_pulse_library.add(pulse)
            self._spectral_spatial_selected_pulse_id = pulse_id
            if not self._spectral_spatial_schedule.entries:
                self._spectral_spatial_schedule.add(
                    SpectralSpatialScheduleEntry(
                        pulse_id=pulse_id,
                        display_name=pulse.name,
                        target_metabolite=(pulse.bands[0].name if pulse.bands else ""),
                    )
                )
        self._spectral_spatial_pulse_data = pulse
        self._spectral_spatial_pulse_error = ""
        pulse_type = getattr(self, f"{prefix}_rf_pulse_type")
        already_selected = pulse_type.currentText() == "Spectral-spatial Designer"
        pulse_type.setCurrentText("Spectral-spatial Designer")
        for control_prefix in (
            "fid",
            "epi",
            "epsi",
            "csi",
            "flash",
            "bssfp",
            "ss_bssfp",
            "radial_me",
            "me_bssfp",
            "slice_selection",
            "press",
            "ir",
            "slice_fid",
            "rare",
        ):
            if hasattr(self, f"{control_prefix}_rf_pulse_type"):
                self._update_shared_rf_controls(control_prefix)
        if already_selected:
            self._request_generated_sequence_refresh()

    def _plan_metabolite_excitation(self, prefix):
        """Open the metabolite-first planner and select its SPSP pulses."""
        if (
            not self._spectral_spatial_pulse_library.pulses
            and self._spectral_spatial_pulse_data is not None
        ):
            self.restore_spectral_spatial_pulse_state(
                self._spectral_spatial_pulse_data.to_dict()
            )
        nucleus = self.nucleus.currentText()
        library = self._spectral_spatial_pulse_library
        if any(pulse.nucleus != nucleus for pulse in library.pulses.values()):
            # Pulses of another nucleus cannot be reused; start a fresh plan.
            library, schedule, selected_id = None, None, None
        else:
            schedule = self._spectral_spatial_schedule
            selected_id = self._spectral_spatial_selected_pulse_id
        dialog = MetaboliteExcitationPlanDialog(
            self,
            scanner_parameters=self.scanner_parameters,
            nucleus=nucleus,
            field_strength_t=self.field_strength_t.value(),
            sequence_reference_ppm=self.sequence_reference_ppm.value(),
            carrier_offset_hz=getattr(self, f"{prefix}_rf_offset_hz").value(),
            target_thickness_m=self._shared_rf_target_thickness_m(prefix),
            phantom=self._loaded_designed_phantom(),
            library=library,
            schedule=schedule,
            selected_pulse_id=selected_id,
            allow_multiple_steps=self._spectral_spatial_schedule_supported(prefix),
        )
        if dialog.exec_() != QDialog.Accepted:
            return
        self._spectral_spatial_pulse_library = dialog.pulse_library()
        self._spectral_spatial_schedule = dialog.pulse_schedule()
        selected_id = dialog.selected_pulse_id()
        self._spectral_spatial_selected_pulse_id = selected_id
        self._spectral_spatial_pulse_data = self._spectral_spatial_pulse_library.get(
            selected_id
        )
        self._spectral_spatial_pulse_error = ""
        pulse_type = getattr(self, f"{prefix}_rf_pulse_type")
        already_selected = pulse_type.currentText() == "Spectral-spatial Designer"
        pulse_type.setCurrentText("Spectral-spatial Designer")
        for control_prefix in (
            "fid",
            "epi",
            "epsi",
            "csi",
            "flash",
            "bssfp",
            "ss_bssfp",
            "radial_me",
            "me_bssfp",
            "slice_selection",
            "press",
            "ir",
            "slice_fid",
            "rare",
        ):
            if hasattr(self, f"{control_prefix}_rf_pulse_type"):
                self._update_shared_rf_controls(control_prefix)
        if already_selected:
            self._request_generated_sequence_refresh()

    def _spectral_spatial_plan_summary(self, prefix):
        """Return a one-line metabolite plan such as ``Pyr 10° → Lac 30°``."""
        pulse = self._spectral_spatial_pulse_data
        schedule = self._spectral_spatial_schedule
        if self._spectral_spatial_schedule_supported(prefix) and schedule.entries:
            steps = []
            for entry in schedule.entries:
                if not entry.enabled:
                    continue
                try:
                    flip = entry.effective_flip_angle_deg(
                        self._spectral_spatial_pulse_library.get(entry.pulse_id)
                    )
                except KeyError:
                    continue
                name = entry.target_metabolite or entry.display_name or "pulse"
                repeat = f" ×{entry.repeat_count}" if entry.repeat_count > 1 else ""
                steps.append(f"{name} {flip:g}°{repeat}")
            if steps:
                level = "frame" if schedule.selection_level == "frame" else "TR"
                return " → ".join(steps) + f" (next step per {level})"
        if pulse is not None:
            selective = pulse.design_metadata.get("metabolite_selective", {})
            if isinstance(selective, dict) and selective.get("target"):
                return f"Excites {selective['target']}"
        return ""

    def _manage_spectral_spatial_schedule(self, prefix):
        """Open the reusable library/schedule editor and adopt its state."""
        if (
            not self._spectral_spatial_pulse_library.pulses
            and self._spectral_spatial_pulse_data is not None
        ):
            self.restore_spectral_spatial_pulse_state(
                self._spectral_spatial_pulse_data.to_dict()
            )
        pulse_spacing_s = 0.0
        if prefix == "flash":
            pulse_spacing_s = float(self.flash_repetition_time_ms.value()) / 1000.0
        elif prefix == "epi":
            # Spins of one slice see the next schedule step one interval later.
            pulse_spacing_s = float(self.epi_repetition_time_ms.value()) / 1000.0
        dialog = SpectralSpatialScheduleDialog(
            self,
            library=self._spectral_spatial_pulse_library,
            schedule=self._spectral_spatial_schedule,
            scanner_parameters=self.scanner_parameters,
            nucleus=self.nucleus.currentText(),
            field_strength_t=self.field_strength_t.value(),
            sequence_reference_ppm=self.sequence_reference_ppm.value(),
            carrier_offset_hz=getattr(self, f"{prefix}_rf_offset_hz").value(),
            target_thickness_m=self._shared_rf_target_thickness_m(prefix),
            phantom=self._loaded_designed_phantom(),
            pulse_spacing_s=pulse_spacing_s,
            spoiling="ideal" if self.spoiler_mode == "ideal" else "none",
        )
        if dialog.exec_() != QDialog.Accepted:
            return
        self._spectral_spatial_pulse_library = dialog.pulse_library()
        self._spectral_spatial_schedule = dialog.pulse_schedule()
        if self._spectral_spatial_schedule.entries:
            selected_id = self._spectral_spatial_schedule.entries[0].pulse_id
        elif self._spectral_spatial_pulse_library.pulses:
            selected_id = next(iter(self._spectral_spatial_pulse_library.pulses))
        else:
            selected_id = None
        self._spectral_spatial_selected_pulse_id = selected_id
        self._spectral_spatial_pulse_data = (
            None
            if selected_id is None
            else self._spectral_spatial_pulse_library.get(selected_id)
        )
        self._spectral_spatial_pulse_error = (
            "No spectral-spatial pulse has been designed"
            if self._spectral_spatial_pulse_data is None
            else ""
        )
        for control_prefix in (
            "fid",
            "epi",
            "epsi",
            "csi",
            "flash",
            "bssfp",
            "ss_bssfp",
            "radial_me",
            "me_bssfp",
            "slice_selection",
            "press",
            "ir",
            "slice_fid",
            "rare",
        ):
            if hasattr(self, f"{control_prefix}_rf_pulse_type"):
                self._update_shared_rf_controls(control_prefix)
        self._request_generated_sequence_refresh()

    def _build_ui(self):
        self.setStyleSheet(BOLD_GROUP_TITLES_STYLE)
        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(4)
        # The view tabs sit in this row above both the parameter column and
        # the views, so they keep their place when the column shows or hides.
        views_header = QHBoxLayout()
        views_header.setContentsMargins(0, 0, 0, 0)
        root.addLayout(views_header)
        splitter = QSplitter()
        splitter.setHandleWidth(6)
        splitter.setChildrenCollapsible(False)
        root.addWidget(splitter, 1)

        control_column = QWidget()
        self.control_column = control_column
        control_column_layout = QVBoxLayout(control_column)
        control_column_layout.setContentsMargins(0, 0, 0, 0)

        controls = QWidget()
        controls_layout = QVBoxLayout(controls)
        self.controls_scroll = QScrollArea()
        self.controls_scroll.setWidgetResizable(True)
        self.controls_scroll.setWidget(controls)
        self.controls_scroll.setMinimumWidth(self.MINIMUM_FOCUSED_CONTROL_WIDTH)
        self.controls_scroll.setMaximumWidth(680)
        control_column_layout.addWidget(self.controls_scroll, 1)
        splitter.addWidget(control_column)
        self.workspace_splitter = splitter

        # The section is a form: aligned label/field rows, a rule, then the
        # actions and a one-line status of the generated sequence.
        sequence_group = QGroupBox()
        sequence_layout = QGridLayout(sequence_group)
        sequence_layout.setHorizontalSpacing(10)
        sequence_layout.setVerticalSpacing(8)
        sequence_layout.setColumnStretch(1, 1)
        sequence_layout.setColumnStretch(3, 1)
        sequence_title = QLabel("Sequence")
        sequence_title_font = sequence_title.font()
        sequence_title_font.setBold(True)
        sequence_title_font.setPointSize(max(sequence_title_font.pointSize() + 2, 12))
        sequence_title.setFont(sequence_title_font)
        # The cross-platform group-title stylesheet resets contained widgets
        # to normal weight, so explicitly retain this custom section heading.
        sequence_title.setStyleSheet("font-weight: bold;")
        self.sequence_title = sequence_title
        self.sequence_presets_button = QToolButton()
        self.sequence_presets_button.setText("Presets")
        self.sequence_presets_button.setPopupMode(QToolButton.InstantPopup)
        self.sequence_presets_button.setToolTip(
            "Save and load named sequence settings (all sequence forms, RF "
            "pulse, receiver noise and spoiler) without phantom or results, "
            "and choose a preset to load at startup"
        )
        self.sequence_presets_menu = QMenu(self.sequence_presets_button)
        self.sequence_presets_menu.aboutToShow.connect(
            self._rebuild_sequence_presets_menu
        )
        self.sequence_presets_button.setMenu(self.sequence_presets_menu)
        heading_row = QHBoxLayout()
        heading_row.addWidget(sequence_title)
        heading_row.addStretch(1)
        heading_row.addWidget(self.sequence_presets_button)
        sequence_layout.addLayout(heading_row, 0, 0, 1, 4)

        self.sequence_source = GroupedComboBox()
        self.sequence_source.setObjectName("sequence_source")
        self.sequence_source.addItems(
            [
                "Internal FID",
                "EPI",
                "CSI",
                "bSSFP (3D)",
                "SS-bSSFP (3D)",
                "Radial ME-bSSFP (3D)",
                "ME-bSSFP (3D, Cartesian)",
                "FLASH (2D)",
                "EPSI / MGE (2D)",
                "Pulseq .seq file",
                "RF + Slice Selection",
                "PRESS (single voxel)",
                "Inversion Recovery (2D)",
                "Slice-selective FID (spectroscopy)",
                "RARE / TSE (2D)",
                "Diffusion SE-EPI (2D, ADC/DTI)",
                "FAIR ASL (2D EPI)",
            ]
        )
        self.sequence_source.setItemData(
            self.PULSEQ_SOURCE,
            "The Pulseq file loaded last; use Load Pulseq .seq file… to open another",
            Qt.ToolTipRole,
        )
        self.sequence_source.currentIndexChanged.connect(self._source_changed)
        self.sequence_source.setToolTip(
            "Build a sequence interactively (spectroscopy, spectroscopic "
            "imaging, imaging, bSSFP or an RF + slice-selection check), or "
            "import one from a Pulseq file or a Python script"
        )
        sequence_layout.addWidget(QLabel("Source"), 1, 0)
        sequence_layout.addWidget(self.sequence_source, 1, 1, 1, 3)

        self.nucleus_label = QLabel("Nucleus")
        self.nucleus = ConfirmedComboBox("the nucleus", NUCLEUS_REASON)
        self.nucleus.setObjectName("sequence_nucleus")
        self.nucleus.addItems(list(NUCLEUS_GAMMA_HZ_PER_T))
        self.nucleus.setCurrentText(self.workspace_defaults.phantom_nucleus)
        self.nucleus.setToolTip(
            "Reference nucleus for this sequence, ppm-to-Hz conversion and "
            "physical RF/gradient units"
        )
        self.sequence_reference_label = QLabel("Reference")
        self.sequence_reference_ppm = ConfirmedDoubleSpinBox(
            "the sequence reference", REFERENCE_REASON
        )
        self.sequence_reference_ppm.setObjectName("sequence_reference_ppm")
        self.sequence_reference_ppm.setRange(-10000.0, 10000.0)
        self.sequence_reference_ppm.setDecimals(4)
        self.sequence_reference_ppm.setSingleStep(0.1)
        self.sequence_reference_ppm.setSuffix(" ppm")
        self.sequence_reference_ppm.setValue(
            self.workspace_defaults.sequence_reference_ppm(self.nucleus.currentText())
        )
        self.sequence_reference_ppm.setToolTip(
            "Absolute sequence frequency taken as 0 Hz. RF and receiver carrier "
            "offsets are applied relative to this reference; the phantom's "
            "spectrum centre and bandwidth remain independent."
        )
        self.sequence_reference_label.setToolTip(self.sequence_reference_ppm.toolTip())
        sequence_layout.addWidget(self.nucleus_label, 2, 0)
        sequence_layout.addWidget(self.nucleus, 2, 1)
        sequence_layout.addWidget(self.sequence_reference_label, 2, 2)
        sequence_layout.addWidget(self.sequence_reference_ppm, 2, 3)

        self.simulation_timestep_us = QDoubleSpinBox()
        self.simulation_timestep_us.setObjectName("sequence_simulation_timestep_us")
        self.simulation_timestep_us.setRange(0.1, 1000.0)
        self.simulation_timestep_us.setDecimals(2)
        self.simulation_timestep_us.setSingleStep(0.1)
        self.simulation_timestep_us.setValue(self._initial_sequence_timestep_us)
        self.simulation_timestep_us.setSuffix(" µs")
        self.simulation_timestep_us.setToolTip(SEQUENCE_TIMESTEP_TOOLTIP)
        self.sequence_live_preview = QCheckBox("Live preview")
        self.sequence_live_preview.setChecked(False)
        self.sequence_live_preview.setToolTip(
            "Regenerate the selected sequence after every parameter change. "
            "Leave this off for long sequences and generate once after setup."
        )
        self.sequence_live_preview.toggled.connect(self._sequence_live_preview_changed)
        sequence_layout.addWidget(QLabel("Time step"), 3, 0)
        sequence_layout.addWidget(self.simulation_timestep_us, 3, 1)
        sequence_layout.addWidget(self.sequence_live_preview, 3, 2, 1, 2)
        self.timestep_check_label = QLabel()
        self.timestep_check_label.setObjectName("sequence_timestep_check")
        self.timestep_check_label.setWordWrap(True)
        self.timestep_check_label.setToolTip(
            "After each run a few probe spins (centre and lines along the "
            "RF-active gradients, at the phantom's off-resonances and T1/T2) "
            "repeat the sequence at a quarter of the time step. The largest "
            "magnetization difference estimates the time-step error."
        )
        self.timestep_check_label.hide()
        self.simulation_timestep_us.valueChanged.connect(
            lambda _value: self._refresh_rf_aliasing_hint()
        )
        sequence_layout.addWidget(self.timestep_check_label, 4, 0, 1, 4)

        rule = QFrame()
        rule.setProperty("role", "rule")
        rule.setFrameShape(QFrame.HLine)
        sequence_layout.addWidget(rule, 5, 0, 1, 4)

        self.generate_sequence_button = QPushButton("Generate sequence")
        self.generate_sequence_button.setToolTip(
            "Generate the sequence from the current parameters and refresh the timeline"
        )
        self.generate_sequence_button.clicked.connect(self._generate_sequence_clicked)
        self.generate_sequence_button.setProperty("primary", True)

        self.import_sequence_button = QToolButton()
        self.import_sequence_button.setText("Import")
        self.import_sequence_button.setPopupMode(QToolButton.InstantPopup)
        self.import_sequence_button.setToolTip(
            "Load a Pulseq .seq file, or run a Python sequence-generation "
            "script inside the GUI (a newly written Pulseq file is loaded "
            "automatically)"
        )
        import_menu = QMenu(self.import_sequence_button)
        self.load_pulseq_action = import_menu.addAction("Load Pulseq .seq file…")
        self.load_pulseq_action.triggered.connect(
            lambda _checked=False: self._load_pulseq_file()
        )
        self.run_script_action = import_menu.addAction("Run Python script…")
        self.run_script_action.triggered.connect(
            lambda _checked=False: self._run_python_script()
        )
        self.import_sequence_button.setMenu(import_menu)

        self.export_pulseq_button = QToolButton()
        self.export_pulseq_button.setText("Export")
        self.export_pulseq_button.setPopupMode(QToolButton.InstantPopup)
        self.export_pulseq_button.setEnabled(False)
        self.export_pulseq_button.setToolTip(
            "Export the generated sequence as Pulseq, a reproducing Jupyter "
            "notebook, or both"
        )
        export_menu = QMenu(self.export_pulseq_button)
        for text, file_filter in (
            ("Pulseq + Jupyter notebook…", PULSEQ_EXPORT_BOTH_FILTER),
            ("Pulseq sequence only…", PULSEQ_EXPORT_SEQUENCE_FILTER),
            ("Jupyter notebook only…", PULSEQ_EXPORT_NOTEBOOK_FILTER),
        ):
            export_menu.addAction(text).triggered.connect(
                lambda _checked=False, file_filter=file_filter: self._export_pulseq(
                    file_filter
                )
            )
        self.export_pulseq_button.setMenu(export_menu)

        actions_row = QHBoxLayout()
        actions_row.setSpacing(6)
        actions_row.addWidget(self.generate_sequence_button, 1)
        actions_row.addWidget(self.import_sequence_button)
        actions_row.addWidget(self.export_pulseq_button)
        sequence_layout.addLayout(actions_row, 6, 0, 1, 4)

        self.sequence_source.set_groups(
            [
                (
                    "Spectroscopy",
                    [self.INTERNAL_SOURCE, self.SLICE_FID_SOURCE, self.PRESS_SOURCE],
                ),
                ("Spectroscopic imaging", [self.CSI_SOURCE, self.EPSI_MGE_SOURCE]),
                (
                    "Imaging",
                    [
                        self.FLASH_SOURCE,
                        self.EPI_SOURCE,
                        self.RARE_SOURCE,
                        self.INVERSION_RECOVERY_SOURCE,
                    ],
                ),
                (
                    "bSSFP",
                    [
                        self.BSSFP_SOURCE,
                        self.SS_BSSFP_SOURCE,
                        self.ME_BSSFP_SOURCE,
                        self.RADIAL_ME_BSSFP_SOURCE,
                    ],
                ),
                (
                    "Diffusion / perfusion",
                    [self.DIFFUSION_EPI_SOURCE, self.FAIR_ASL_SOURCE],
                ),
                ("RF pulse", [self.SLICE_SELECTION_SOURCE]),
                (
                    "Import",
                    [
                        ("Load Pulseq .seq file…", lambda: self._load_pulseq_file()),
                        ("Run Python script…", lambda: self._run_python_script()),
                        self.PULSEQ_SOURCE,
                    ],
                ),
            ]
        )

        # Messages that need more than the status line (errors, the
        # generation that restarts) appear here.
        self.sequence_info = QLabel()
        self.sequence_info.setWordWrap(True)
        self.sequence_info.setVisible(False)
        sequence_layout.addWidget(self.sequence_info, 7, 0, 1, 4)
        self.sequence_status_label = QLabel()
        self.sequence_status_label.setObjectName("sequence_status")
        self.sequence_status_label.setWordWrap(True)
        self.psf_analysis_link = QLabel(
            "<a href='psf-analysis' style='text-decoration: none'>PSF Analysis</a>"
            " · <a href='kspace' style='text-decoration: none'>k-space "
            "trajectory</a> ›"
        )
        self.psf_analysis_link.setTextInteractionFlags(Qt.LinksAccessibleByMouse)
        self.psf_analysis_link.setToolTip(
            "PSF Analysis simulates the point-spread function and slice "
            "profile of this sequence; k-Space shows its trajectory, gradient "
            "timing and sampling PSF."
        )
        self.psf_analysis_link.linkActivated.connect(self._analysis_link_activated)
        status_row = QHBoxLayout()
        status_row.addWidget(self.sequence_status_label, 1)
        status_row.addWidget(self.psf_analysis_link, 0, Qt.AlignRight | Qt.AlignTop)
        sequence_layout.addLayout(status_row, 8, 0, 1, 4)
        # The name of the generated sequence is in the status line; the table
        # keeps the summary rows for scripts and tests.
        self.sequence_summary_table = QTableWidget(0, 2)
        self.sequence_summary_table.setHorizontalHeaderLabels(["Parameter", "Value"])
        self.sequence_summary_table.verticalHeader().setVisible(False)
        self.sequence_summary_table.horizontalHeader().setSectionResizeMode(
            0, QHeaderView.ResizeToContents
        )
        self.sequence_summary_table.horizontalHeader().setSectionResizeMode(
            1, QHeaderView.Stretch
        )
        self.sequence_summary_table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.sequence_summary_table.setSelectionMode(QAbstractItemView.NoSelection)
        self.sequence_summary_table.setAlternatingRowColors(True)
        self.sequence_summary_table.setWordWrap(True)
        self.sequence_summary_table.setShowGrid(False)
        self.sequence_summary_table.setVisible(False)
        self.sequence_summary_table.horizontalHeader().sectionResized.connect(
            self._schedule_sequence_summary_table_fit
        )
        controls_layout.addWidget(sequence_group)

        self.fid_group = QGroupBox("Internal FID")
        fid_form = _left_aligned_form(self.fid_group)
        self.fid_flip_angle_deg = self._parameter_spin(0.0, 50_000.0, 90.0, "°")
        self.fid_rf_phase_deg = self._parameter_spin(-360.0, 360.0, 0.0, "°")
        fid_form.addRow("Flip angle", self.fid_flip_angle_deg)
        fid_form.addRow("RF phase", self.fid_rf_phase_deg)
        self._add_shared_rf_controls(fid_form, "fid", pulse_type="Block")
        # Internal FID is gradient-free; SPSP requires its coupled gradient.
        self.fid_rf_pulse_type.removeItem(
            self.fid_rf_pulse_type.findText("Spectral-spatial Designer")
        )
        _add_form_section(fid_form, "FID acquisition")
        self.fid_points = QSpinBox()
        self.fid_points.setRange(1, 1_000_000)
        self.fid_points.setValue(256)
        self.fid_points.setToolTip("Number of complex ADC samples per repetition")
        self.fid_bandwidth_khz = self._parameter_spin(0.001, 2000.0, 10.0, " kHz")
        self.fid_bandwidth_khz.setToolTip(
            "Total sampling bandwidth. ADC dwell = 1 / bandwidth."
        )
        self.fid_adc_delay_ms = self._parameter_spin(0.0, 1_000_000.0, 0.0, " ms")
        self.fid_adc_delay_ms.setToolTip("Delay from RF end to the ADC window")
        self.fid_receiver_offset_hz = self._parameter_spin(
            -1_000_000.0, 1_000_000.0, 0.0, " Hz"
        )
        self.fid_receiver_offset_hz.setToolTip(
            "Receiver carrier offset relative to the sequence reference frequency"
        )
        self.fid_repetitions = QSpinBox()
        self.fid_repetitions.setRange(1, 100_000)
        self.fid_repetitions.setValue(1)
        self.fid_repetitions.setToolTip(
            "Repeat excitation and FID with continuous magnetization evolution; "
            "no reset, averaging or spoiling between repetitions."
        )
        self.fid_repetition_time_ms = self._parameter_spin(0.0, 1_000_000.0, 0.0, " ms")
        self.fid_repetition_time_ms.setSpecialValueText("Shortest possible")
        self.fid_repetition_time_ms.setToolTip(
            "RF-start to RF-start interval. Zero uses RF duration + ADC delay + "
            "FID duration. The sequence ends after the final FID."
        )
        fid_form.addRow("FID points / repetition", self.fid_points)
        fid_form.addRow("Sampling bandwidth", self.fid_bandwidth_khz)
        fid_form.addRow("ADC delay after RF", self.fid_adc_delay_ms)
        fid_form.addRow("Receiver frequency offset", self.fid_receiver_offset_hz)
        fid_form.addRow("Repetitions", self.fid_repetitions)
        fid_form.addRow("TR (start-to-start)", self.fid_repetition_time_ms)
        self.fid_sampling_info = QLabel()
        self.fid_sampling_info.setWordWrap(True)
        fid_form.addRow("Derived sampling", self.fid_sampling_info)
        controls_layout.addWidget(self.fid_group)

        self.acquisition_group = QGroupBox("2D acquisition (EPI / spiral)")
        acquisition_form = _left_aligned_form(self.acquisition_group)
        self.epi_form = acquisition_form
        self.acquisition_hint = QLabel(
            "Choose a bipolar Cartesian EPI echo train, a monopolar Flyback "
            "train, or a continuous centre-out spiral readout."
        )
        self.acquisition_hint.setWordWrap(True)
        self.epi_readout_trajectory = QComboBox()
        self.epi_readout_trajectory.setObjectName("epi_readout_trajectory")
        self.epi_readout_trajectory.addItems(["Cartesian EPI", "Flyback", "Spiral"])
        self.epi_readout_trajectory.setToolTip(
            "Cartesian EPI alternates readout polarity; Flyback acquires every "
            "line in the same direction; Spiral uses one centre-out interleaf"
        )
        self.read_matrix = QSpinBox()
        self.read_matrix.setRange(2, 512)
        self.read_matrix.setValue(16)
        self.phase_matrix = QSpinBox()
        self.phase_matrix.setRange(2, 512)
        self.phase_matrix.setValue(16)
        default_fov_x, default_fov_y, default_fov_z = (
            self.workspace_defaults.sequence_fov_mm
        )
        self.epi_read_fov_mm = self._parameter_spin(0.1, 10000.0, default_fov_x, " mm")
        self.epi_phase_fov_mm = self._parameter_spin(0.1, 10000.0, default_fov_y, " mm")
        self.epi_read_offset_mm, self.epi_phase_offset_mm = self._in_plane_offset_spins(
            "epi", self.OFFSET_IN_EPI_OR_SPIRAL
        )
        self.sampling_bandwidth_khz = self._sampling_bandwidth_spin(50.0)
        self.epi_flip_angle_deg = QDoubleSpinBox()
        self.epi_flip_angle_deg.setRange(0.1, 360.0)
        self.epi_flip_angle_deg.setDecimals(2)
        self.epi_flip_angle_deg.setValue(90.0)
        self.epi_flip_angle_deg.setSuffix("°")
        self.epi_use_ernst_angle = QCheckBox("Use phantom-derived angle")
        self.epi_use_ernst_angle.setToolTip(
            "Set the constant flip angle to acos(exp(-TR/T1)). This ideal "
            "spoiled steady-state model assumes transverse spoiling, but does "
            "not specifically require RF spoiling and does not depend on T2."
        )
        self.epi_ernst_info = QLabel()
        self.epi_ernst_info.setWordWrap(True)
        self.epi_variable_flip_angle = QCheckBox("Enable across repetitions")
        self.epi_variable_flip_angle.setToolTip(
            "Use a hyperpolarized variable-flip-angle schedule that changes "
            "once per complete EPI repetition"
        )
        self.epi_vfa_final_flip_angle_deg = self._parameter_spin(0.1, 90.0, 90.0, "°")
        self.epi_vfa_final_flip_angle_deg.setToolTip(
            "Terminal angle of the backwards-calculated schedule; 90° fully "
            "uses the idealized remaining longitudinal magnetization"
        )
        self.epi_vfa_final_flip_angle_deg.setEnabled(False)
        self.epi_vfa_info = QLabel("Off")
        self.epi_vfa_info.setToolTip(
            "Nagashima VFA schedule without T1-decay compensation "
            "(doi:10.1016/j.jmr.2007.10.011)"
        )
        self.epi_slice_count = QSpinBox()
        self.epi_slice_count.setRange(1, 128)
        self.epi_slice_count.setValue(1)
        self.epi_repetitions = QSpinBox()
        self.epi_repetitions.setRange(1, 10000)
        self.epi_repetitions.setValue(1)
        self.epi_repetition_time_ms = QDoubleSpinBox()
        self.epi_repetition_time_ms.setRange(0.1, 100000.0)
        self.epi_repetition_time_ms.setDecimals(3)
        self.epi_repetition_time_ms.setValue(1000.0)
        self.epi_repetition_time_ms.setSuffix(" ms")
        self.epi_repetition_time_ms.setToolTip(
            "Start-to-start interval between complete EPI or spiral slice-package "
            "acquisitions"
        )
        self.epi_slice_thickness_mm = QDoubleSpinBox()
        self.epi_slice_thickness_mm.setRange(0.05, 100.0)
        self.epi_slice_thickness_mm.setDecimals(3)
        self.epi_slice_thickness_mm.setValue(3.0)
        self.epi_slice_thickness_mm.setSuffix(" mm")
        self.epi_slice_gap_mm = QDoubleSpinBox()
        self.epi_slice_gap_mm.setObjectName("epi_slice_gap_mm")
        self.epi_slice_gap_mm.setRange(0.0, 100.0)
        self.epi_slice_gap_mm.setDecimals(3)
        self.epi_slice_gap_mm.setValue(0.0)
        self.epi_slice_gap_mm.setSuffix(" mm")
        self.epi_slice_gap_mm.setToolTip(
            "Edge-to-edge gap between adjacent slices; slice-centre spacing "
            "is thickness plus gap"
        )
        (
            self.epi_slice_orientation,
            self.epi_read_gradient_axis,
            self.epi_phase_gradient_axis,
            self.epi_slice_gradient_axis,
        ) = self._two_dimensional_orientation_controls("epi")
        self.epi_slice_offset_mm = self._parameter_spin(-10000.0, 10000.0, 0.0, " mm")
        self.epi_slice_offset_mm.setObjectName("epi_slice_offset_mm")
        self.epi_slice_offset_mm.setToolTip(
            "Offset of the centre of the complete slice package along the "
            "selected slice-normal direction"
        )
        self.epi_echo_time_ms = self._parameter_spin(0.1, 10000.0, 20.0, " ms")
        self.epi_echo_time_ms.setObjectName("epi_echo_time_ms")
        self.epi_echo_time_ms.setToolTip(
            "Time from the excitation centre to the centre of EPI k-space; "
            "for centre-out spiral this is the first ADC sample"
        )
        self.epi_spiral_turns = QDoubleSpinBox()
        self.epi_spiral_turns.setObjectName("epi_spiral_turns")
        self.epi_spiral_turns.setRange(0.25, 512.0)
        self.epi_spiral_turns.setDecimals(2)
        self.epi_spiral_turns.setValue(8.0)
        self.epi_spiral_turns.setSuffix(" turns")
        self.epi_spiral_turns.setToolTip(
            "Number of revolutions in the single centre-out spiral interleaf"
        )
        self.epi_spiral_turns.setEnabled(False)
        self.epi_spiral_design_button = QPushButton("Design…")
        self.epi_spiral_design_button.setObjectName("epi_spiral_design_button")
        self.epi_spiral_design_button.setToolTip(
            "Open the spiral trajectory designer: k-space, gradients and slew "
            "against the scanner limits for the sequence nucleus, and the "
            "sampling PSF"
        )
        self.epi_spiral_design_button.setEnabled(False)
        self.epi_spiral_design_button.clicked.connect(self.open_spiral_designer)
        self.spiral_designer = None
        self.epi_spoil_after_slice = QCheckBox("Enable after each slice")
        self.epi_spoil_after_slice.setChecked(True)
        self.epi_spoil_after_slice.setToolTip(
            "Apply the configured gradient spoiler after every EPI slice readout"
        )
        self.epi_rf_spoiling = QCheckBox("Enable RF spoiling")
        self.epi_rf_spoiling.setChecked(False)
        self.epi_rf_spoiling_increment_deg = self._parameter_spin(
            -360.0, 360.0, 117.0, "°"
        )
        self.epi_spoiler_cycles_per_slice = QDoubleSpinBox()
        self.epi_spoiler_cycles_per_slice.setRange(0.0, 1000.0)
        self.epi_spoiler_cycles_per_slice.setDecimals(3)
        self.epi_spoiler_cycles_per_slice.setValue(8.0)
        self.epi_spoiler_cycles_per_slice.setSuffix(" cycles/slice")
        self.epi_spoiler_cycles_per_slice.setToolTip(
            "Through-slice dephasing across one slice thickness"
        )
        self.epi_spoiler_cycles_per_voxel = QDoubleSpinBox()
        self.epi_spoiler_cycles_per_voxel.setRange(0.0, 1000.0)
        self.epi_spoiler_cycles_per_voxel.setDecimals(3)
        self.epi_spoiler_cycles_per_voxel.setValue(0.0)
        self.epi_spoiler_cycles_per_voxel.setSuffix(" cycles/voxel")
        self.epi_spoiler_cycles_per_voxel.setToolTip(
            "Additional x/y dephasing across one acquired voxel; a non-integer "
            "value avoids exact refocusing on the voxel grid"
        )
        self.epi_spoiler_duration_ms = QDoubleSpinBox()
        self.epi_spoiler_duration_ms.setRange(0.001, 1000.0)
        self.epi_spoiler_duration_ms.setDecimals(3)
        self.epi_spoiler_duration_ms.setValue(4.0)
        self.epi_spoiler_duration_ms.setSuffix(" ms")
        self.dwell_info = QLabel()
        self.pixel_bandwidth_info = QLabel()
        acquisition_form.addRow(self.acquisition_hint)
        _add_form_section(acquisition_form, "Spatial encoding")
        acquisition_form.addRow("Readout trajectory", self.epi_readout_trajectory)
        acquisition_form.addRow("Read matrix", self.read_matrix)
        acquisition_form.addRow("Phase matrix", self.phase_matrix)
        acquisition_form.addRow("Read FOV", self.epi_read_fov_mm)
        acquisition_form.addRow("Phase FOV", self.epi_phase_fov_mm)
        acquisition_form.addRow("Read offset", self.epi_read_offset_mm)
        acquisition_form.addRow("Phase offset", self.epi_phase_offset_mm)
        acquisition_form.addRow("Sampling bandwidth", self.sampling_bandwidth_khz)
        spiral_turns_row = QHBoxLayout()
        spiral_turns_row.setContentsMargins(0, 0, 0, 0)
        spiral_turns_row.addWidget(self.epi_spiral_turns, 1)
        spiral_turns_row.addWidget(self.epi_spiral_design_button)
        acquisition_form.addRow("Spiral revolutions", spiral_turns_row)
        _add_form_section(acquisition_form, "RF pulse")
        acquisition_form.addRow("Flip angle (constant)", self.epi_flip_angle_deg)
        acquisition_form.addRow("Ernst angle", self.epi_use_ernst_angle)
        acquisition_form.addRow("Ernst calculation", self.epi_ernst_info)
        acquisition_form.addRow("Variable flip angle", self.epi_variable_flip_angle)
        acquisition_form.addRow(
            "VFA final flip angle", self.epi_vfa_final_flip_angle_deg
        )
        acquisition_form.addRow("VFA schedule", self.epi_vfa_info)
        self._add_shared_rf_controls(
            acquisition_form,
            "epi",
            pulse_type="Sinc",
            duration_ms=3.0,
            sinc_lobes=3,
        )
        _add_form_section(acquisition_form, "Slice selection")
        acquisition_form.addRow("Plane preset", self.epi_slice_orientation)
        acquisition_form.addRow("Read gradient direction", self.epi_read_gradient_axis)
        acquisition_form.addRow(
            "Phase gradient direction", self.epi_phase_gradient_axis
        )
        acquisition_form.addRow(
            "Slice gradient direction", self.epi_slice_gradient_axis
        )
        acquisition_form.addRow("Slices", self.epi_slice_count)
        acquisition_form.addRow("Slice thickness", self.epi_slice_thickness_mm)
        acquisition_form.addRow("Slice gap", self.epi_slice_gap_mm)
        acquisition_form.addRow("Slice package offset", self.epi_slice_offset_mm)
        _add_form_section(acquisition_form, "Timing")
        acquisition_form.addRow("Echo time (TE)", self.epi_echo_time_ms)
        acquisition_form.addRow(
            "Acquisition interval (start-to-start)",
            self.epi_repetition_time_ms,
        )
        acquisition_form.addRow("Repetitions", self.epi_repetitions)
        _add_form_section(acquisition_form, "Spoiling")
        acquisition_form.addRow("RF spoiling", self.epi_rf_spoiling)
        acquisition_form.addRow(
            "RF spoiling increment", self.epi_rf_spoiling_increment_deg
        )
        acquisition_form.addRow("Gradient spoiler", self.epi_spoil_after_slice)
        acquisition_form.addRow(
            "Through-slice spoiler", self.epi_spoiler_cycles_per_slice
        )
        acquisition_form.addRow("In-plane spoiler", self.epi_spoiler_cycles_per_voxel)
        acquisition_form.addRow("Spoiler duration", self.epi_spoiler_duration_ms)
        _add_form_section(acquisition_form, "Derived sampling")
        acquisition_form.addRow("ADC dwell", self.dwell_info)
        acquisition_form.addRow("Pixel bandwidth", self.pixel_bandwidth_info)
        self.acquisition_group.setVisible(False)
        controls_layout.addWidget(self.acquisition_group)

        self.epsi_mge_group = QGroupBox("EPSI / MGE acquisition (2D)")
        epsi_form = _left_aligned_form(self.epsi_mge_group)
        epsi_hint = QLabel(
            "Phase-encoded multi-gradient-echo imaging. Echo images can be "
            "inspected directly as MGE frames; the uniformly spaced echo "
            "dimension also provides EPSI spectral-time samples."
        )
        epsi_hint.setWordWrap(True)
        self.epsi_readout_strategy = QComboBox()
        self.epsi_readout_strategy.setObjectName("epsi_readout_strategy")
        self.epsi_readout_strategy.addItems(["Bipolar", "Flyback"])
        self.epsi_readout_strategy.setToolTip(
            "Bipolar alternates echo polarity; Flyback rewinds kx so every "
            "echo is acquired in the same direction"
        )
        self.epsi_read_matrix = QSpinBox()
        self.epsi_read_matrix.setRange(2, 512)
        self.epsi_read_matrix.setValue(16)
        self.epsi_phase_matrix = QSpinBox()
        self.epsi_phase_matrix.setRange(2, 512)
        self.epsi_phase_matrix.setValue(16)
        self.epsi_read_fov_mm = self._parameter_spin(0.1, 10000.0, default_fov_x, " mm")
        self.epsi_phase_fov_mm = self._parameter_spin(
            0.1, 10000.0, default_fov_y, " mm"
        )
        self.epsi_read_offset_mm, self.epsi_phase_offset_mm = (
            self._in_plane_offset_spins("epsi", self.OFFSET_IN_SEQUENCE)
        )
        self.epsi_sampling_bandwidth_khz = self._sampling_bandwidth_spin(50.0)
        self.epsi_phase_encoding_order = _encoding_order_combo(AXIS_ORDERS)
        self.epsi_echoes = QSpinBox()
        self.epsi_echoes.setRange(1, 1024)
        self.epsi_echoes.setValue(8)
        self.epsi_echo_spacing_ms = self._parameter_spin(0.001, 1000.0, 2.0, " ms")
        self.epsi_echo_spacing_ms.setToolTip(
            "Centre-to-centre spacing of consecutive gradient echoes; its "
            "inverse is the EPSI spectral bandwidth"
        )
        self.epsi_echo_time_ms = self._parameter_spin(0.1, 10000.0, 6.0, " ms")
        self.epsi_echo_time_ms.setToolTip(
            "Time from the excitation centre to the centre of the first echo"
        )
        self.epsi_flip_angle_deg = self._parameter_spin(0.1, 360.0, 15.0, "°")
        (
            self.epsi_slice_orientation,
            self.epsi_read_gradient_axis,
            self.epsi_phase_gradient_axis,
            self.epsi_slice_gradient_axis,
        ) = self._two_dimensional_orientation_controls("epsi")
        self.epsi_slice_count = QSpinBox()
        self.epsi_slice_count.setRange(1, 128)
        self.epsi_slice_count.setValue(1)
        self.epsi_slice_thickness_mm = self._parameter_spin(0.05, 100.0, 3.0, " mm")
        self.epsi_slice_gap_mm = self._parameter_spin(0.0, 100.0, 0.0, " mm")
        self.epsi_slice_offset_mm = self._parameter_spin(-10000.0, 10000.0, 0.0, " mm")
        self.epsi_repetition_time_ms = self._parameter_spin(0.1, 100000.0, 50.0, " ms")
        self.epsi_repetition_time_ms.setToolTip(
            "RF-to-RF repetition time for each phase-encoding line"
        )
        self.epsi_repetitions = QSpinBox()
        self.epsi_repetitions.setRange(1, 10000)
        self.epsi_repetitions.setValue(1)
        self.epsi_acquisition_interval_ms = self._acquisition_interval_spin()
        self.epsi_rf_spoiling = QCheckBox("Enable RF spoiling")
        self.epsi_rf_spoiling.setChecked(True)
        self.epsi_rf_spoiling_increment_deg = self._parameter_spin(
            -360.0, 360.0, 117.0, "°"
        )
        self.epsi_spoil_after_readout = QCheckBox("Enable after each echo train")
        self.epsi_spoil_after_readout.setChecked(True)
        self.epsi_spoiler_cycles_per_slice = self._parameter_spin(
            0.0, 1000.0, 4.0, " cycles/slice"
        )
        self.epsi_spoiler_cycles_per_voxel = self._parameter_spin(
            0.0, 1000.0, 0.0, " cycles/voxel"
        )
        self.epsi_spoiler_duration_ms = self._parameter_spin(0.001, 1000.0, 2.0, " ms")
        self.epsi_dwell_info = QLabel()
        self.epsi_pixel_bandwidth_info = QLabel()
        self.epsi_spectral_info = QLabel()

        epsi_form.addRow(epsi_hint)
        _add_form_section(epsi_form, "Spatial and echo encoding")
        epsi_form.addRow("Readout strategy", self.epsi_readout_strategy)
        epsi_form.addRow("Read matrix", self.epsi_read_matrix)
        epsi_form.addRow("Phase matrix", self.epsi_phase_matrix)
        epsi_form.addRow("Read FOV", self.epsi_read_fov_mm)
        epsi_form.addRow("Phase FOV", self.epsi_phase_fov_mm)
        epsi_form.addRow("Read offset", self.epsi_read_offset_mm)
        epsi_form.addRow("Phase offset", self.epsi_phase_offset_mm)
        epsi_form.addRow("Phase encoding order", self.epsi_phase_encoding_order)
        epsi_form.addRow("Sampling bandwidth", self.epsi_sampling_bandwidth_khz)
        epsi_form.addRow("Echoes / spectral points", self.epsi_echoes)
        epsi_form.addRow("Echo spacing", self.epsi_echo_spacing_ms)
        epsi_form.addRow("First echo time (TE1)", self.epsi_echo_time_ms)
        _add_form_section(epsi_form, "RF pulse")
        epsi_form.addRow("Flip angle", self.epsi_flip_angle_deg)
        self._add_shared_rf_controls(
            epsi_form,
            "epsi",
            pulse_type="Sinc",
            duration_ms=3.0,
            sinc_lobes=3,
        )
        _add_form_section(epsi_form, "Slice selection")
        epsi_form.addRow("Plane preset", self.epsi_slice_orientation)
        epsi_form.addRow("Read gradient direction", self.epsi_read_gradient_axis)
        epsi_form.addRow("Phase gradient direction", self.epsi_phase_gradient_axis)
        epsi_form.addRow("Slice gradient direction", self.epsi_slice_gradient_axis)
        epsi_form.addRow("Slices", self.epsi_slice_count)
        epsi_form.addRow("Slice thickness", self.epsi_slice_thickness_mm)
        epsi_form.addRow("Slice gap", self.epsi_slice_gap_mm)
        epsi_form.addRow("Slice package offset", self.epsi_slice_offset_mm)
        _add_form_section(epsi_form, "Timing")
        epsi_form.addRow("TR (per phase line)", self.epsi_repetition_time_ms)
        epsi_form.addRow("Measurements", self.epsi_repetitions)
        epsi_form.addRow(
            "Measurement interval (start-to-start)",
            self.epsi_acquisition_interval_ms,
        )
        _add_form_section(epsi_form, "Spoiling")
        epsi_form.addRow("RF spoiling", self.epsi_rf_spoiling)
        epsi_form.addRow("RF spoiling increment", self.epsi_rf_spoiling_increment_deg)
        epsi_form.addRow("Gradient spoiler", self.epsi_spoil_after_readout)
        epsi_form.addRow("Through-slice spoiler", self.epsi_spoiler_cycles_per_slice)
        epsi_form.addRow("In-plane spoiler", self.epsi_spoiler_cycles_per_voxel)
        epsi_form.addRow("Spoiler duration", self.epsi_spoiler_duration_ms)
        _add_form_section(epsi_form, "Derived sampling")
        epsi_form.addRow("ADC dwell", self.epsi_dwell_info)
        epsi_form.addRow("Pixel bandwidth", self.epsi_pixel_bandwidth_info)
        epsi_form.addRow("EPSI spectrum", self.epsi_spectral_info)
        self.epsi_mge_group.setVisible(False)
        controls_layout.addWidget(self.epsi_mge_group)

        self.csi_group = QGroupBox("CSI acquisition")
        csi_form = _left_aligned_form(self.csi_group)
        self.csi_form = csi_form
        csi_hint = QLabel(
            "2D phase-encoded chemical-shift imaging with one FID per k-space "
            "location. Spectral bandwidth and points define the FID."
        )
        csi_hint.setWordWrap(True)
        self.csi_read_matrix = QSpinBox()
        self.csi_read_matrix.setRange(1, 128)
        self.csi_read_matrix.setValue(16)
        self.csi_phase_matrix = QSpinBox()
        self.csi_phase_matrix.setRange(1, 128)
        self.csi_phase_matrix.setValue(16)
        self.csi_read_fov_mm = self._parameter_spin(0.1, 10000.0, default_fov_x, " mm")
        self.csi_phase_fov_mm = self._parameter_spin(0.1, 10000.0, default_fov_y, " mm")
        self.csi_read_offset_mm, self.csi_phase_offset_mm = self._in_plane_offset_spins(
            "csi", self.OFFSET_IN_CSI
        )
        self.csi_spectral_points = QSpinBox()
        self.csi_spectral_points.setRange(2, 8192)
        self.csi_spectral_points.setValue(128)
        self.csi_bandwidth_hz = QDoubleSpinBox()
        self.csi_bandwidth_hz.setRange(10.0, 1_000_000.0)
        self.csi_bandwidth_hz.setDecimals(3)
        self.csi_bandwidth_hz.setValue(4000.0)
        self.csi_bandwidth_hz.setSuffix(" Hz")
        self.csi_encoding_order = _encoding_order_combo(
            TWO_AXIS_ORDERS,
            aliases={"linear": "linear-linear", "centric": "elliptical centric"},
        )
        self.csi_encoding_inner_axis = _encoding_inner_axis_combo(
            ("kx", "ky"), self.csi_encoding_order
        )
        self.csi_flip_angle_deg = self._parameter_spin(0.1, 360.0, 15.0, "°")
        self.csi_use_ernst_angle = QCheckBox("Use phantom-derived angle")
        self.csi_use_ernst_angle.setToolTip(
            "Set the constant flip angle to acos(exp(-TR/T1)). This ideal "
            "spoiled steady-state model assumes transverse spoiling, but does "
            "not specifically require RF spoiling and does not depend on T2."
        )
        self.csi_ernst_info = QLabel()
        self.csi_ernst_info.setWordWrap(True)
        self.csi_variable_flip_angle = QCheckBox("Enable across phase encodes")
        self.csi_variable_flip_angle.setToolTip(
            "Change the excitation angle at every CSI phase-encoding step and "
            "restart the schedule for each repetition"
        )
        self.csi_vfa_final_flip_angle_deg = self._parameter_spin(0.1, 90.0, 90.0, "°")
        self.csi_vfa_final_flip_angle_deg.setToolTip(
            "Terminal angle of the backwards-calculated schedule; 90° fully "
            "uses the idealized remaining longitudinal magnetization"
        )
        self.csi_vfa_final_flip_angle_deg.setEnabled(False)
        self.csi_vfa_info = QLabel("Off")
        self.csi_vfa_info.setToolTip(
            "Nagashima VFA schedule without T1-decay compensation "
            "(doi:10.1016/j.jmr.2007.10.011)"
        )
        self.csi_slice_thickness_mm = self._parameter_spin(0.05, 100.0, 3.0, " mm")
        (
            self.csi_slice_orientation,
            self.csi_read_gradient_axis,
            self.csi_phase_gradient_axis,
            self.csi_slice_gradient_axis,
        ) = self._two_dimensional_orientation_controls("csi")
        self.csi_slice_offset_mm = self._parameter_spin(-10000.0, 10000.0, 0.0, " mm")
        self.csi_slice_offset_mm.setObjectName("csi_slice_offset_mm")
        self.csi_echo_time_ms = self._parameter_spin(0.1, 10000.0, 6.0, " ms")
        self.csi_repetition_time_ms = self._parameter_spin(0.1, 100000.0, 100.0, " ms")
        self.csi_repetitions = QSpinBox()
        self.csi_repetitions.setRange(1, 10000)
        self.csi_repetitions.setValue(1)
        self.csi_acquisition_interval_ms = self._acquisition_interval_spin()
        self.csi_rf_spoiling = QCheckBox("Enable RF spoiling")
        self.csi_rf_spoiling.setChecked(False)
        self.csi_rf_spoiling_increment_deg = self._parameter_spin(
            -360.0, 360.0, 117.0, "°"
        )
        self.csi_spoil_after_readout = QCheckBox("Enable after each FID")
        self.csi_spoil_after_readout.setChecked(True)
        self.csi_spoiler_cycles_per_slice = self._parameter_spin(
            0.0, 1000.0, 4.0, " cycles/slice"
        )
        self.csi_spoiler_cycles_per_voxel = self._parameter_spin(
            0.0, 1000.0, 0.0, " cycles/voxel"
        )
        self.csi_spoiler_duration_ms = self._parameter_spin(0.001, 1000.0, 2.0, " ms")
        self.csi_dwell_info = QLabel()
        self.csi_resolution_info = QLabel()
        csi_form.addRow(csi_hint)
        _add_form_section(csi_form, "Spatial encoding")
        csi_form.addRow("Read phase matrix", self.csi_read_matrix)
        csi_form.addRow("Phase phase matrix", self.csi_phase_matrix)
        csi_form.addRow("Read FOV", self.csi_read_fov_mm)
        csi_form.addRow("Phase FOV", self.csi_phase_fov_mm)
        csi_form.addRow("Read offset", self.csi_read_offset_mm)
        csi_form.addRow("Phase offset", self.csi_phase_offset_mm)
        csi_form.addRow("Encoding order (kx-ky)", self.csi_encoding_order)
        csi_form.addRow("Inner encoding loop", self.csi_encoding_inner_axis)
        _add_form_section(csi_form, "Spectral sampling")
        csi_form.addRow("Spectral points", self.csi_spectral_points)
        csi_form.addRow("Spectral bandwidth", self.csi_bandwidth_hz)
        _add_form_section(csi_form, "RF pulse")
        csi_form.addRow("Flip angle (constant)", self.csi_flip_angle_deg)
        csi_form.addRow("Ernst angle", self.csi_use_ernst_angle)
        csi_form.addRow("Ernst calculation", self.csi_ernst_info)
        csi_form.addRow("Variable flip angle", self.csi_variable_flip_angle)
        csi_form.addRow("VFA final flip angle", self.csi_vfa_final_flip_angle_deg)
        csi_form.addRow("VFA schedule", self.csi_vfa_info)
        self._add_shared_rf_controls(
            csi_form,
            "csi",
            pulse_type="Sinc",
            duration_ms=3.0,
            sinc_lobes=3,
        )
        _add_form_section(csi_form, "Slice selection")
        csi_form.addRow("Plane preset", self.csi_slice_orientation)
        csi_form.addRow("Read gradient direction", self.csi_read_gradient_axis)
        csi_form.addRow("Phase gradient direction", self.csi_phase_gradient_axis)
        csi_form.addRow("Slice gradient direction", self.csi_slice_gradient_axis)
        csi_form.addRow("Slice thickness", self.csi_slice_thickness_mm)
        csi_form.addRow("Slice offset", self.csi_slice_offset_mm)
        _add_form_section(csi_form, "Timing")
        csi_form.addRow("Echo time (TE)", self.csi_echo_time_ms)
        csi_form.addRow("Repetition time (TR)", self.csi_repetition_time_ms)
        csi_form.addRow("Repetitions", self.csi_repetitions)
        csi_form.addRow(
            "Acquisition interval (start-to-start)",
            self.csi_acquisition_interval_ms,
        )
        _add_form_section(csi_form, "Spoiling")
        csi_form.addRow("RF spoiling", self.csi_rf_spoiling)
        csi_form.addRow("RF spoiling increment", self.csi_rf_spoiling_increment_deg)
        csi_form.addRow("Gradient spoiler", self.csi_spoil_after_readout)
        csi_form.addRow("Through-slice spoiler", self.csi_spoiler_cycles_per_slice)
        csi_form.addRow("In-plane spoiler", self.csi_spoiler_cycles_per_voxel)
        csi_form.addRow("Spoiler duration", self.csi_spoiler_duration_ms)
        _add_form_section(csi_form, "Derived sampling")
        csi_form.addRow("ADC dwell", self.csi_dwell_info)
        csi_form.addRow("Spectral resolution", self.csi_resolution_info)
        self.csi_group.setVisible(False)
        controls_layout.addWidget(self.csi_group)

        self.press_group = QGroupBox("PRESS single-voxel spectroscopy")
        press_form = _left_aligned_form(self.press_group)
        press_hint = QLabel(
            "Point-resolved spectroscopy: a slice-selective excitation on the "
            "partition axis and two slice-selective 180° pulses on the phase "
            "and read axes refocus a double spin echo from the voxel where the "
            "three slabs intersect. Crusher pairs around each 180° dephase "
            "signal from outside the voxel; the FID is acquired from the echo "
            "top."
        )
        press_hint.setWordWrap(True)
        self.press_read_size_mm = self._parameter_spin(0.1, 1000.0, 10.0, " mm")
        self.press_phase_size_mm = self._parameter_spin(0.1, 1000.0, 10.0, " mm")
        self.press_slice_size_mm = self._parameter_spin(0.1, 1000.0, 10.0, " mm")
        press_offsets = []
        for role in OFFSET_ROLES:
            spin = self._parameter_spin(-10000.0, 10000.0, 0.0, " mm")
            spin.setObjectName(f"press_{role}_offset_mm")
            spin.setToolTip(
                f"Move the voxel centre along the {role} direction. Each slab "
                "pulse shifts its RF frequency, as a scanner does, so the "
                "exported .seq carries the offset as well."
            )
            press_offsets.append(spin)
        (
            self.press_read_offset_mm,
            self.press_phase_offset_mm,
            self.press_slice_offset_mm,
        ) = press_offsets
        (
            self.press_read_gradient_axis,
            self.press_phase_gradient_axis,
            self.press_partition_gradient_axis,
        ) = self._three_dimensional_orientation_controls("press")
        self.press_spectral_points = QSpinBox()
        self.press_spectral_points.setRange(2, 65536)
        self.press_spectral_points.setValue(512)
        self.press_bandwidth_hz = QDoubleSpinBox()
        self.press_bandwidth_hz.setRange(10.0, 1_000_000.0)
        self.press_bandwidth_hz.setDecimals(3)
        self.press_bandwidth_hz.setValue(4000.0)
        self.press_bandwidth_hz.setSuffix(" Hz")
        self.press_flip_angle_deg = self._parameter_spin(0.1, 360.0, 90.0, "°")
        self.press_refocusing_pulse_type = QComboBox()
        for pulse_type in PRESS_REFOCUSING_PULSE_TYPES:
            self.press_refocusing_pulse_type.addItem(pulse_type.title(), pulse_type)
        self.press_refocusing_flip_angle_deg = self._parameter_spin(
            0.1, 360.0, 180.0, "°"
        )
        self.press_refocusing_duration_ms = self._parameter_spin(
            0.01, 100.0, 4.0, " ms"
        )
        self.press_refocusing_tbw = self._parameter_spin(0.5, 100.0, 4.0, "")
        self.press_refocusing_tbw.setToolTip(
            "Time-bandwidth product of the refocusing pulses. A sinc scaled to "
            "180° refocuses a narrower profile than its small-tip slab: at 4 "
            "the echo falls to half at about two thirds of the voxel width."
        )
        self.press_refocusing_apodization = self._parameter_spin(0.0, 1.0, 0.5, "")
        self.press_refocusing_apodization.setSingleStep(0.05)
        self.press_echo_time_ms = self._parameter_spin(0.1, 10000.0, 30.0, " ms")
        self.press_first_echo_time_ms = self._parameter_spin(0.0, 10000.0, 0.0, " ms")
        self.press_first_echo_time_ms.setSpecialValueText("TE / 2")
        self.press_first_echo_time_ms.setToolTip(
            "Time from the excitation to the first spin echo (TE1); the first "
            "refocusing pulse sits at TE1 / 2. 0 places it symmetrically at "
            "TE / 2."
        )
        self.press_repetition_time_ms = self._parameter_spin(
            0.1, 100000.0, 2000.0, " ms"
        )
        self.press_repetitions = QSpinBox()
        self.press_repetitions.setRange(1, 10000)
        self.press_repetitions.setValue(1)
        self.press_crusher_cycles_per_voxel = self._parameter_spin(
            0.0, 1000.0, 4.0, " cycles/voxel"
        )
        self.press_crusher_cycles_per_voxel.setToolTip(
            "Area of each crusher around a refocusing pulse along that pulse's "
            "slab axis. Crushing needs isochromats spread across each phantom "
            "voxel; a single isochromat outside the PRESS voxel keeps its "
            "magnitude."
        )
        self.press_crusher_duration_ms = self._parameter_spin(0.001, 1000.0, 1.5, " ms")
        self.press_spoil_after_readout = QCheckBox("Enable after each FID")
        self.press_spoil_after_readout.setChecked(True)
        self.press_spoiler_cycles_per_voxel = self._parameter_spin(
            0.0, 1000.0, 4.0, " cycles/voxel"
        )
        self.press_spoiler_duration_ms = self._parameter_spin(0.001, 1000.0, 2.0, " ms")
        self.press_timing_info = QLabel()
        self.press_timing_info.setWordWrap(True)
        self.press_dwell_info = QLabel()
        self.press_dwell_info.setWordWrap(True)
        self.press_resolution_info = QLabel()
        press_form.addRow(press_hint)
        _add_form_section(press_form, "Voxel")
        press_form.addRow("Read gradient direction", self.press_read_gradient_axis)
        press_form.addRow("Phase gradient direction", self.press_phase_gradient_axis)
        press_form.addRow(
            "Partition gradient direction", self.press_partition_gradient_axis
        )
        press_form.addRow("Voxel size (read)", self.press_read_size_mm)
        press_form.addRow("Voxel size (phase)", self.press_phase_size_mm)
        press_form.addRow("Voxel size (partition)", self.press_slice_size_mm)
        press_form.addRow("Read offset", self.press_read_offset_mm)
        press_form.addRow("Phase offset", self.press_phase_offset_mm)
        press_form.addRow("Partition offset", self.press_slice_offset_mm)
        _add_form_section(press_form, "Spectral sampling")
        press_form.addRow("Spectral points", self.press_spectral_points)
        press_form.addRow("Spectral bandwidth", self.press_bandwidth_hz)
        _add_form_section(press_form, "Excitation (partition axis)")
        press_form.addRow("Flip angle", self.press_flip_angle_deg)
        self._add_shared_rf_controls(
            press_form,
            "press",
            pulse_type="Sinc",
            duration_ms=2.6,
            sinc_lobes=3,
        )
        _add_form_section(press_form, "Refocusing (phase and read axes)")
        press_form.addRow("Refocusing pulse", self.press_refocusing_pulse_type)
        press_form.addRow("Refocusing flip angle", self.press_refocusing_flip_angle_deg)
        press_form.addRow("Refocusing duration", self.press_refocusing_duration_ms)
        press_form.addRow("Refocusing TBW", self.press_refocusing_tbw)
        press_form.addRow("Refocusing apodization", self.press_refocusing_apodization)
        press_form.addRow("Crusher area", self.press_crusher_cycles_per_voxel)
        press_form.addRow("Crusher duration", self.press_crusher_duration_ms)
        _add_form_section(press_form, "Timing")
        press_form.addRow("Echo time (TE)", self.press_echo_time_ms)
        press_form.addRow("First echo time (TE1)", self.press_first_echo_time_ms)
        press_form.addRow("Repetition time (TR)", self.press_repetition_time_ms)
        press_form.addRow("Repetitions", self.press_repetitions)
        press_form.addRow("Shortest timing", self.press_timing_info)
        _add_form_section(press_form, "Spoiling")
        press_form.addRow("Gradient spoiler", self.press_spoil_after_readout)
        press_form.addRow("Spoiler area", self.press_spoiler_cycles_per_voxel)
        press_form.addRow("Spoiler duration", self.press_spoiler_duration_ms)
        _add_form_section(press_form, "Derived sampling")
        press_form.addRow("ADC dwell", self.press_dwell_info)
        press_form.addRow("Spectral resolution", self.press_resolution_info)
        self.press_group.setVisible(False)
        controls_layout.addWidget(self.press_group)

        self.slice_fid_group = QGroupBox("Slice-selective FID spectroscopy")
        slice_fid_form = _left_aligned_form(self.slice_fid_group)
        slice_fid_hint = QLabel(
            "Pulse-acquire spectroscopy from one slice: a slice-selective "
            "excitation, a rewinder of the slice-selection moment and an FID "
            "acquired without a readout gradient, so the spectrum sums every "
            "spin in the slice. A spoiler across the slice thickness follows "
            "each FID when enabled."
        )
        slice_fid_hint.setWordWrap(True)
        self.slice_fid_axis = QComboBox()
        self.slice_fid_axis.addItems(["+X", "-X", "+Y", "-Y", "+Z", "-Z"])
        self.slice_fid_axis.setCurrentText("+Z")
        self.slice_fid_thickness_mm = self._parameter_spin(0.1, 1000.0, 5.0, " mm")
        self.slice_fid_offset_mm = self._parameter_spin(-10000.0, 10000.0, 0.0, " mm")
        self.slice_fid_offset_mm.setToolTip(
            "Move the slice along its normal. The excitation shifts its RF "
            "frequency, as a scanner does, so the exported .seq carries the "
            "offset as well."
        )
        self.slice_fid_spectral_points = QSpinBox()
        self.slice_fid_spectral_points.setRange(2, 65536)
        self.slice_fid_spectral_points.setValue(512)
        self.slice_fid_bandwidth_hz = QDoubleSpinBox()
        self.slice_fid_bandwidth_hz.setRange(10.0, 1_000_000.0)
        self.slice_fid_bandwidth_hz.setDecimals(3)
        self.slice_fid_bandwidth_hz.setValue(4000.0)
        self.slice_fid_bandwidth_hz.setSuffix(" Hz")
        self.slice_fid_flip_angle_deg = self._parameter_spin(0.1, 360.0, 90.0, "°")
        self.slice_fid_rephase_duration_ms = self._parameter_spin(
            0.01, 100.0, 1.0, " ms"
        )
        self.slice_fid_acquisition_delay_ms = self._parameter_spin(
            0.0, 10000.0, 0.0, " ms"
        )
        self.slice_fid_acquisition_delay_ms.setSpecialValueText("Shortest")
        self.slice_fid_acquisition_delay_ms.setToolTip(
            "Time from the RF centre to the first FID sample. 0 takes the "
            "shortest delay the rewinder allows."
        )
        self.slice_fid_repetition_time_ms = self._parameter_spin(
            0.1, 100000.0, 1000.0, " ms"
        )
        self.slice_fid_repetitions = QSpinBox()
        self.slice_fid_repetitions.setRange(1, 10000)
        self.slice_fid_repetitions.setValue(1)
        self.slice_fid_spoil_after_readout = QCheckBox("Enable after each FID")
        self.slice_fid_spoil_after_readout.setChecked(True)
        self.slice_fid_spoiler_cycles_per_slice = self._parameter_spin(
            0.0, 1000.0, 4.0, " cycles/slice"
        )
        self.slice_fid_spoiler_duration_ms = self._parameter_spin(
            0.001, 1000.0, 2.0, " ms"
        )
        self.slice_fid_timing_info = QLabel()
        self.slice_fid_timing_info.setWordWrap(True)
        self.slice_fid_dwell_info = QLabel()
        self.slice_fid_dwell_info.setWordWrap(True)
        self.slice_fid_resolution_info = QLabel()
        slice_fid_form.addRow(slice_fid_hint)
        _add_form_section(slice_fid_form, "Slice")
        slice_fid_form.addRow("Slice normal", self.slice_fid_axis)
        slice_fid_form.addRow("Slice thickness", self.slice_fid_thickness_mm)
        slice_fid_form.addRow("Slice offset", self.slice_fid_offset_mm)
        _add_form_section(slice_fid_form, "Spectral sampling")
        slice_fid_form.addRow("Spectral points", self.slice_fid_spectral_points)
        slice_fid_form.addRow("Spectral bandwidth", self.slice_fid_bandwidth_hz)
        _add_form_section(slice_fid_form, "Excitation")
        slice_fid_form.addRow("Flip angle", self.slice_fid_flip_angle_deg)
        self._add_shared_rf_controls(
            slice_fid_form,
            "slice_fid",
            pulse_type="Sinc",
            duration_ms=2.6,
            sinc_lobes=3,
        )
        slice_fid_form.addRow("Rewinder duration", self.slice_fid_rephase_duration_ms)
        _add_form_section(slice_fid_form, "Timing")
        slice_fid_form.addRow("Acquisition delay", self.slice_fid_acquisition_delay_ms)
        slice_fid_form.addRow("Repetition time (TR)", self.slice_fid_repetition_time_ms)
        slice_fid_form.addRow("Repetitions", self.slice_fid_repetitions)
        slice_fid_form.addRow("Shortest timing", self.slice_fid_timing_info)
        _add_form_section(slice_fid_form, "Spoiling")
        slice_fid_form.addRow("Gradient spoiler", self.slice_fid_spoil_after_readout)
        slice_fid_form.addRow("Spoiler area", self.slice_fid_spoiler_cycles_per_slice)
        slice_fid_form.addRow("Spoiler duration", self.slice_fid_spoiler_duration_ms)
        _add_form_section(slice_fid_form, "Derived sampling")
        slice_fid_form.addRow("ADC dwell", self.slice_fid_dwell_info)
        slice_fid_form.addRow("Spectral resolution", self.slice_fid_resolution_info)
        self.slice_fid_group.setVisible(False)
        controls_layout.addWidget(self.slice_fid_group)

        self.flash_group = QGroupBox("FLASH acquisition (2D)")
        flash_form = _left_aligned_form(self.flash_group)
        self.flash_form = flash_form
        flash_hint = QLabel(
            "Slice-selective Cartesian spoiled gradient echo with configurable "
            "RF and gradient spoiling. One readout line is acquired per TR."
        )
        flash_hint.setWordWrap(True)
        self.flash_read_matrix = QSpinBox()
        self.flash_read_matrix.setRange(2, 512)
        self.flash_read_matrix.setValue(64)
        self.flash_phase_matrix = QSpinBox()
        self.flash_phase_matrix.setRange(1, 512)
        self.flash_phase_matrix.setValue(64)
        self.flash_read_fov_mm = self._parameter_spin(
            0.1, 10000.0, default_fov_x, " mm"
        )
        self.flash_phase_fov_mm = self._parameter_spin(
            0.1, 10000.0, default_fov_y, " mm"
        )
        self.flash_sampling_bandwidth_khz = self._sampling_bandwidth_spin(100.0)
        self.flash_phase_encoding_order = _encoding_order_combo(AXIS_ORDERS)
        self.flash_flip_angle_deg = self._parameter_spin(0.1, 360.0, 15.0, "°")
        self.flash_use_ernst_angle = QCheckBox("Use phantom-derived angle")
        self.flash_use_ernst_angle.setToolTip(
            "Set the flip angle to acos(exp(-TR/T1)). This ideal spoiled "
            "steady-state model assumes transverse spoiling, but does not "
            "specifically require RF spoiling and does not depend on T2."
        )
        self.flash_ernst_info = QLabel()
        self.flash_ernst_info.setWordWrap(True)
        (
            self.flash_slice_orientation,
            self.flash_read_gradient_axis,
            self.flash_phase_gradient_axis,
            self.flash_slice_gradient_axis,
        ) = self._two_dimensional_orientation_controls("flash")
        self.flash_slice_count = QSpinBox()
        self.flash_slice_count.setRange(1, 128)
        self.flash_slice_count.setValue(1)
        self.flash_slice_thickness_mm = self._parameter_spin(0.05, 100.0, 3.0, " mm")
        self.flash_slice_gap_mm = self._parameter_spin(0.0, 100.0, 0.0, " mm")
        self.flash_slice_offset_mm = self._parameter_spin(-10000.0, 10000.0, 0.0, " mm")
        self.flash_read_offset_mm, self.flash_phase_offset_mm = (
            self._in_plane_offset_spins("flash", self.OFFSET_IN_SEQUENCE)
        )
        self.flash_echo_time_ms = self._parameter_spin(0.1, 10000.0, 5.0, " ms")
        self.flash_repetition_time_ms = self._parameter_spin(0.1, 100000.0, 15.0, " ms")
        self.flash_repetitions = QSpinBox()
        self.flash_repetitions.setRange(1, 10000)
        self.flash_repetitions.setValue(1)
        self.flash_acquisition_interval_ms = self._acquisition_interval_spin()
        self.flash_rf_spoiling = QCheckBox("Enable RF spoiling")
        self.flash_rf_spoiling.setChecked(True)
        self.flash_rf_spoiling_increment_deg = self._parameter_spin(
            -360.0, 360.0, 117.0, "°"
        )
        self.flash_auto_spoiler = QCheckBox("Minimize coherent signal automatically")
        self.flash_auto_spoiler.setChecked(True)
        self.flash_auto_spoiler.setToolTip(
            "Choose the smallest through-slice and in-plane spoiler moments that "
            "reach a first coherence null across the imaging voxel (or across "
            "the phantom voxel when explicit gradient subvoxel sampling is "
            "active), bounded by the configured spoiler duration and scanner "
            "gradient limits. Disable this option to edit both spoiler "
            "strengths manually."
        )
        self.flash_spoiler_cycles_per_slice = self._parameter_spin(
            0.0, 1000.0, 4.0, " cycles/slice"
        )
        self.flash_spoiler_cycles_per_voxel = self._parameter_spin(
            0.0, 1000.0, 0.0, " cycles/voxel"
        )
        self.flash_spoiler_cycles_per_slice.setDisabled(True)
        self.flash_spoiler_cycles_per_voxel.setDisabled(True)
        self.flash_spoiler_duration_ms = self._parameter_spin(0.001, 1000.0, 2.0, " ms")
        self.flash_dwell_info = QLabel()
        # Retain the original FLASH-specific objects as a compatibility surface
        # for callers that inspect the per-sequence check directly.  The visible
        # UI uses the shared Spoiling quality unit created below.
        self.flash_spoiler_info = QLabel()
        self.flash_spoiler_info.setWordWrap(True)
        self.flash_apply_recommended_grid = QPushButton(
            "Apply train-safe subvoxel grid"
        )
        self.flash_apply_recommended_grid.setToolTip(
            "Apply the smallest tested regular midpoint grid whose retained "
            "coherence follows the continuous voxel throughout this FLASH train."
        )
        flash_form.addRow(flash_hint)
        _add_form_section(flash_form, "Spatial encoding")
        flash_form.addRow("Read matrix", self.flash_read_matrix)
        flash_form.addRow("Phase matrix", self.flash_phase_matrix)
        flash_form.addRow("Read FOV", self.flash_read_fov_mm)
        flash_form.addRow("Phase FOV", self.flash_phase_fov_mm)
        flash_form.addRow("Read offset", self.flash_read_offset_mm)
        flash_form.addRow("Phase offset", self.flash_phase_offset_mm)
        flash_form.addRow("Phase encoding order", self.flash_phase_encoding_order)
        flash_form.addRow("Sampling bandwidth", self.flash_sampling_bandwidth_khz)
        _add_form_section(flash_form, "RF pulse")
        flash_form.addRow("Flip angle", self.flash_flip_angle_deg)
        flash_form.addRow("Ernst angle", self.flash_use_ernst_angle)
        flash_form.addRow("Ernst calculation", self.flash_ernst_info)
        self._add_shared_rf_controls(
            flash_form,
            "flash",
            pulse_type="Sinc",
            duration_ms=1.0,
            sinc_lobes=3,
        )
        _add_form_section(flash_form, "Slice selection")
        flash_form.addRow("Plane preset", self.flash_slice_orientation)
        flash_form.addRow("Read gradient direction", self.flash_read_gradient_axis)
        flash_form.addRow("Phase gradient direction", self.flash_phase_gradient_axis)
        flash_form.addRow("Slice gradient direction", self.flash_slice_gradient_axis)
        flash_form.addRow("Slices", self.flash_slice_count)
        flash_form.addRow("Slice thickness", self.flash_slice_thickness_mm)
        flash_form.addRow("Slice gap", self.flash_slice_gap_mm)
        flash_form.addRow("Slice package offset", self.flash_slice_offset_mm)
        _add_form_section(flash_form, "Timing")
        flash_form.addRow("Echo time (TE)", self.flash_echo_time_ms)
        flash_form.addRow("Repetition time (TR)", self.flash_repetition_time_ms)
        flash_form.addRow("Dynamic repetitions", self.flash_repetitions)
        flash_form.addRow(
            "Acquisition interval (start-to-start)",
            self.flash_acquisition_interval_ms,
        )
        _add_form_section(flash_form, "Spoiling")
        flash_form.addRow("RF spoiling", self.flash_rf_spoiling)
        flash_form.addRow("RF spoiling increment", self.flash_rf_spoiling_increment_deg)
        flash_form.addRow("Auto spoiler", self.flash_auto_spoiler)
        flash_form.addRow("Through-slice spoiler", self.flash_spoiler_cycles_per_slice)
        flash_form.addRow("In-plane spoiler", self.flash_spoiler_cycles_per_voxel)
        flash_form.addRow("Spoiler duration", self.flash_spoiler_duration_ms)
        _add_form_section(flash_form, "Derived sampling")
        flash_form.addRow("ADC dwell", self.flash_dwell_info)
        self.flash_group.setVisible(False)
        controls_layout.addWidget(self.flash_group)

        self.ir_group = QGroupBox("Inversion recovery (2D, T1 mapping)")
        ir_form = _left_aligned_form(self.ir_group)
        ir_hint = QLabel(
            "Multi-slice inversion recovery for T1 mapping. A global "
            "non-selective 180° is followed by TI and the excitation of every "
            "slice in turn (180° - TI - 90° slice 1 - 90° slice 2 ...), so "
            "later slices see TI plus the earlier excitations and readouts. "
            "Slice-selective inversion inverts each slice right before it and "
            "gives every slice the requested TI."
        )
        ir_hint.setWordWrap(True)
        self.ir_readout = QComboBox()
        for label, value in self.INVERSION_RECOVERY_READOUT_CHOICES:
            self.ir_readout.addItem(label, value)
        self.ir_readout.setToolTip(
            "EPI acquires each slice in one shot after the inversion. The "
            "gradient echo repeats the inversion for every phase-encoding "
            "line (classic IR); TurboFLASH acquires a low-flip image after "
            "each inversion and times TI to the k-space centre line"
        )
        self.ir_epi_readout_strategy = QComboBox()
        self.ir_epi_readout_strategy.addItems(["Bipolar", "Flyback"])
        self.ir_read_matrix = QSpinBox()
        self.ir_read_matrix.setRange(2, 512)
        self.ir_read_matrix.setValue(32)
        self.ir_phase_matrix = QSpinBox()
        self.ir_phase_matrix.setRange(1, 512)
        self.ir_phase_matrix.setValue(32)
        self.ir_read_fov_mm = self._parameter_spin(0.1, 10000.0, default_fov_x, " mm")
        self.ir_phase_fov_mm = self._parameter_spin(0.1, 10000.0, default_fov_y, " mm")
        self.ir_read_offset_mm, self.ir_phase_offset_mm = self._in_plane_offset_spins(
            "ir", self.OFFSET_IN_SEQUENCE
        )
        self.ir_sampling_bandwidth_khz = self._sampling_bandwidth_spin(100.0)
        self.ir_phase_encoding_order = _encoding_order_combo(AXIS_ORDERS)
        ir_defaults = self.INVERSION_RECOVERY_READOUT_DEFAULTS["epi"]
        self._ir_previous_readout = "epi"
        self.ir_flip_angle_deg = self._parameter_spin(
            0.1, 360.0, ir_defaults["flip_angle_deg"], "°"
        )
        self.ir_flip_angle_deg.setToolTip(
            "Excitation flip angle; the readout choice sets 90° for EPI and the "
            "gradient echo and 10° for TurboFLASH while the angle is unchanged"
        )
        (
            self.ir_slice_orientation,
            self.ir_read_gradient_axis,
            self.ir_phase_gradient_axis,
            self.ir_slice_gradient_axis,
        ) = self._two_dimensional_orientation_controls("ir")
        self.ir_slice_count = QSpinBox()
        self.ir_slice_count.setRange(1, 128)
        self.ir_slice_count.setValue(3)
        self.ir_slice_thickness_mm = self._parameter_spin(0.05, 100.0, 3.0, " mm")
        self.ir_slice_gap_mm = self._parameter_spin(0.0, 100.0, 1.0, " mm")
        self.ir_slice_offset_mm = self._parameter_spin(-10000.0, 10000.0, 0.0, " mm")
        self.ir_slice_order = QComboBox()
        for label, value in self.SLICE_ORDER_CHOICES:
            self.ir_slice_order.addItem(label, value)
        self.ir_slice_order.setToolTip(
            "Order of the slices after each inversion. Cyclic rotates the "
            "first slice from one TI series to the next, so with a global "
            "inversion every slice is sampled at every train position"
        )
        self.ir_echo_time_ms = self._parameter_spin(
            0.1, 10000.0, ir_defaults["echo_time_ms"], " ms"
        )
        self.ir_line_repetition_time_ms = self._parameter_spin(
            0.1, 100000.0, 10.0, " ms"
        )
        self.ir_line_repetition_time_ms.setToolTip(
            "Gradient-echo line TR. With the global inversion one inversion "
            "is followed by one line of every slice"
        )
        self.ir_repetition_time_ms = self._parameter_spin(
            0.1, 100_000_000.0, 5000.0, " ms"
        )
        self.ir_repetition_time_ms.setToolTip(
            "Inversion-to-inversion time. Choose it several T1 long for full "
            "recovery between inversions; type 0 for the shortest"
        )
        self.ir_repetitions = QSpinBox()
        self.ir_repetitions.setRange(0, 10000)
        self.ir_repetitions.setValue(0)
        self.ir_repetitions.setSpecialValueText("One TI series")
        self.ir_repetitions.setToolTip(
            "Images per slice; the TI list cycles from one repetition to the "
            "next. One TI series samples every TI once, and the cyclic order "
            "repeats it once per slice"
        )
        self.ir_rf_spoiling = QCheckBox("Enable RF spoiling")
        self.ir_rf_spoiling.setChecked(True)
        self.ir_rf_spoiling_increment_deg = self._parameter_spin(
            -360.0, 360.0, 117.0, "°"
        )
        self.ir_spoiler_cycles_per_slice = self._parameter_spin(
            0.0, 1000.0, 4.0, " cycles/slice"
        )
        self.ir_spoiler_cycles_per_voxel = self._parameter_spin(
            0.0, 1000.0, 0.0, " cycles/voxel"
        )
        self.ir_spoiler_duration_ms = self._parameter_spin(0.001, 1000.0, 2.0, " ms")
        self.ir_timing_info = QLabel()
        self.ir_timing_info.setWordWrap(True)
        self.ir_slice_ti_info = QLabel()
        self.ir_slice_ti_info.setWordWrap(True)
        self.ir_dwell_info = QLabel()
        ir_form.addRow(ir_hint)
        _add_form_section(ir_form, "Readout")
        ir_form.addRow("Readout", self.ir_readout)
        ir_form.addRow("EPI trajectory", self.ir_epi_readout_strategy)
        _add_form_section(ir_form, "Spatial encoding")
        ir_form.addRow("Read matrix", self.ir_read_matrix)
        ir_form.addRow("Phase matrix", self.ir_phase_matrix)
        ir_form.addRow("Read FOV", self.ir_read_fov_mm)
        ir_form.addRow("Phase FOV", self.ir_phase_fov_mm)
        ir_form.addRow("Read offset", self.ir_read_offset_mm)
        ir_form.addRow("Phase offset", self.ir_phase_offset_mm)
        ir_form.addRow("Phase encoding order", self.ir_phase_encoding_order)
        ir_form.addRow("Sampling bandwidth", self.ir_sampling_bandwidth_khz)
        _add_form_section(ir_form, "RF pulse")
        ir_form.addRow("Flip angle", self.ir_flip_angle_deg)
        self._add_shared_rf_controls(
            ir_form,
            "ir",
            pulse_type="Sinc",
            duration_ms=2.0,
            sinc_lobes=3,
        )
        _add_form_section(ir_form, "Slice selection")
        ir_form.addRow("Plane preset", self.ir_slice_orientation)
        ir_form.addRow("Read gradient direction", self.ir_read_gradient_axis)
        ir_form.addRow("Phase gradient direction", self.ir_phase_gradient_axis)
        ir_form.addRow("Slice gradient direction", self.ir_slice_gradient_axis)
        ir_form.addRow("Slices", self.ir_slice_count)
        ir_form.addRow("Slice thickness", self.ir_slice_thickness_mm)
        ir_form.addRow("Slice gap", self.ir_slice_gap_mm)
        ir_form.addRow("Slice package offset", self.ir_slice_offset_mm)
        ir_form.addRow("Slice order", self.ir_slice_order)
        self._add_inversion_controls(ir_form, "ir", lambda *_: self._ir_changed())
        ir_form.addRow("Slice TIs", self.ir_slice_ti_info)
        _add_form_section(ir_form, "Timing")
        ir_form.addRow("Echo time (TE)", self.ir_echo_time_ms)
        ir_form.addRow("Line TR", self.ir_line_repetition_time_ms)
        ir_form.addRow("Inversion TR", self.ir_repetition_time_ms)
        ir_form.addRow("Repetitions", self.ir_repetitions)
        ir_form.addRow("Shortest timing", self.ir_timing_info)
        _add_form_section(ir_form, "Spoiling")
        ir_form.addRow("RF spoiling", self.ir_rf_spoiling)
        ir_form.addRow("RF spoiling increment", self.ir_rf_spoiling_increment_deg)
        ir_form.addRow("Through-slice spoiler", self.ir_spoiler_cycles_per_slice)
        ir_form.addRow("In-plane spoiler", self.ir_spoiler_cycles_per_voxel)
        ir_form.addRow("Spoiler duration", self.ir_spoiler_duration_ms)
        _add_form_section(ir_form, "Derived sampling")
        ir_form.addRow("ADC dwell", self.ir_dwell_info)
        self.ir_group.setVisible(False)
        controls_layout.addWidget(self.ir_group)

        self.rare_group = QGroupBox("RARE / turbo spin echo (2D)")
        rare_form = _left_aligned_form(self.rare_group)
        rare_hint = QLabel(
            "Multi-slice RARE (TSE / FSE): one excitation is followed by a "
            "train of slice-selective refocusing pulses with CPMG phase, and "
            "every echo acquires its own phase-encoding line. The phase matrix "
            "is split into echo-train-length segments; the effective echo "
            "acquires the k-space centre and sets the effective TE. Crushers "
            "around every refocusing pulse remove its FID. An echo train "
            "length of 1 gives a conventional multi-slice spin echo."
        )
        rare_hint.setWordWrap(True)
        self.rare_read_matrix = QSpinBox()
        self.rare_read_matrix.setRange(2, 512)
        self.rare_read_matrix.setValue(32)
        self.rare_phase_matrix = QSpinBox()
        self.rare_phase_matrix.setRange(1, 512)
        self.rare_phase_matrix.setValue(32)
        self.rare_phase_matrix.setToolTip(
            "Phase-encoding lines; must be a multiple of the echo train length"
        )
        self.rare_read_fov_mm = self._parameter_spin(0.1, 10000.0, default_fov_x, " mm")
        self.rare_phase_fov_mm = self._parameter_spin(
            0.1, 10000.0, default_fov_y, " mm"
        )
        self.rare_read_offset_mm, self.rare_phase_offset_mm = (
            self._in_plane_offset_spins("rare", self.OFFSET_IN_SEQUENCE)
        )
        self.rare_sampling_bandwidth_khz = self._sampling_bandwidth_spin(50.0)
        self.rare_echo_train_length = QSpinBox()
        self.rare_echo_train_length.setRange(1, 512)
        self.rare_echo_train_length.setValue(8)
        self.rare_echo_train_length.setToolTip(
            "Echoes (phase-encoding lines) per excitation, the turbo factor. "
            "The phase matrix must be a multiple of it"
        )
        self.rare_echo_spacing_ms = self._parameter_spin(0.01, 10000.0, 10.0, " ms")
        self.rare_echo_spacing_ms.setToolTip(
            "Time between successive echoes and refocusing pulses (ESP). "
            "Type 0 for the shortest"
        )
        self.rare_phase_encoding_order = QComboBox()
        self.rare_phase_encoding_order.addItem("Linear (segmented)", "linear")
        self.rare_phase_encoding_order.addItem("Centric (centre first)", "centric")
        self.rare_phase_encoding_order.setToolTip(
            "Linear keeps the segments in ky order and puts the k-space centre "
            "on the effective echo. Centric acquires the centre with the "
            "first echo (shortest effective TE, proton-density weighting) and "
            "alternates outwards"
        )
        self.rare_effective_echo = QSpinBox()
        self.rare_effective_echo.setRange(1, 8)
        self.rare_effective_echo.setValue(5)
        self.rare_effective_echo.setToolTip(
            "Echo that acquires ky = 0. Its echo time is the effective TE "
            "that sets the T2 contrast"
        )
        self.rare_effective_te_info = QLabel()
        self.rare_effective_te_info.setWordWrap(True)
        self.rare_flip_angle_deg = self._parameter_spin(0.1, 360.0, 90.0, "°")
        self.rare_refocusing_pulse_type = QComboBox()
        for pulse_type in RARE_REFOCUSING_PULSE_TYPES:
            self.rare_refocusing_pulse_type.addItem(pulse_type.title(), pulse_type)
        self.rare_refocusing_flip_angle_deg = self._parameter_spin(
            1.0, 360.0, 180.0, "°"
        )
        self.rare_refocusing_flip_angle_deg.setToolTip(
            "Refocusing flip angle. Below 180° the CPMG train settles to a "
            "stable pseudo steady state with lower SAR"
        )
        self.rare_refocusing_duration_ms = self._parameter_spin(0.01, 100.0, 2.5, " ms")
        self.rare_refocusing_tbw = self._parameter_spin(0.5, 100.0, 4.0, "")
        self.rare_refocusing_apodization = self._parameter_spin(0.0, 1.0, 0.5, "")
        self.rare_refocusing_apodization.setSingleStep(0.05)
        self.rare_refocusing_thickness_factor = self._parameter_spin(
            0.1, 10.0, 1.0, "×"
        )
        self.rare_refocusing_thickness_factor.setToolTip(
            "Refocused slice relative to the excited slice. Above 1 the "
            "refocusing profile is flat across the excited slice"
        )
        self.rare_crusher_cycles_per_slice = self._parameter_spin(
            0.0, 1000.0, 3.0, " cycles/slice"
        )
        self.rare_crusher_cycles_per_slice.setToolTip(
            "Crusher area on each side of every refocusing pulse; it dephases "
            "the refocusing FID across the slice. Single isochromats need "
            "spins spread through the slice to see it"
        )
        self.rare_crusher_duration_ms = self._parameter_spin(0.001, 1000.0, 0.8, " ms")
        self.rare_crusher_notice = QLabel()
        self.rare_crusher_notice.setWordWrap(True)
        self.rare_crusher_notice.setStyleSheet("color: #b45309;")
        self.rare_use_gradient_crushers = QPushButton("Simulate crushers")
        self.rare_use_gradient_crushers.setToolTip(
            "Switch to gradient spoiling with "
            f"{self.RARE_SLICE_SUBVOXEL_SPINS} subvoxel spins along the slice "
            "normal and remember it in Settings."
        )
        self.rare_use_gradient_crushers.clicked.connect(
            self._use_rare_gradient_crushers
        )
        (
            self.rare_slice_orientation,
            self.rare_read_gradient_axis,
            self.rare_phase_gradient_axis,
            self.rare_slice_gradient_axis,
        ) = self._two_dimensional_orientation_controls("rare")
        self.rare_slice_count = QSpinBox()
        self.rare_slice_count.setRange(1, 128)
        self.rare_slice_count.setValue(1)
        self.rare_slice_thickness_mm = self._parameter_spin(0.05, 100.0, 3.0, " mm")
        self.rare_slice_gap_mm = self._parameter_spin(0.0, 100.0, 1.0, " mm")
        self.rare_slice_offset_mm = self._parameter_spin(-10000.0, 10000.0, 0.0, " mm")
        self.rare_slice_order = QComboBox()
        for label, value in self.SLICE_ORDER_CHOICES:
            if value != "cyclic":
                self.rare_slice_order.addItem(label, value)
        self.rare_repetition_time_ms = self._parameter_spin(
            0.1, 100_000_000.0, 2000.0, " ms"
        )
        self.rare_repetition_time_ms.setToolTip(
            "Time between excitations of the same slice; the echo trains of "
            "all slices share it. Type 0 for the shortest"
        )
        self.rare_repetitions = QSpinBox()
        self.rare_repetitions.setRange(1, 10000)
        self.rare_repetitions.setValue(1)
        self.rare_dummy_shots = QSpinBox()
        self.rare_dummy_shots.setRange(0, 1000)
        self.rare_dummy_shots.setValue(1)
        self.rare_dummy_shots.setToolTip(
            "Echo trains of every slice played without ADC before the first "
            "image. Without them the first shot starts from full Mz and the "
            "later shots from partially recovered Mz, which ghosts the image "
            "along the phase direction"
        )
        self.rare_spoiler_cycles_per_slice = self._parameter_spin(
            0.0, 1000.0, 4.0, " cycles/slice"
        )
        self.rare_spoiler_cycles_per_voxel = self._parameter_spin(
            0.0, 1000.0, 0.0, " cycles/voxel"
        )
        self.rare_spoiler_duration_ms = self._parameter_spin(0.001, 1000.0, 2.0, " ms")
        self.rare_timing_info = QLabel()
        self.rare_timing_info.setWordWrap(True)
        self.rare_dwell_info = QLabel()
        rare_form.addRow(rare_hint)
        _add_form_section(rare_form, "Spatial encoding")
        rare_form.addRow("Read matrix", self.rare_read_matrix)
        rare_form.addRow("Phase matrix", self.rare_phase_matrix)
        rare_form.addRow("Read FOV", self.rare_read_fov_mm)
        rare_form.addRow("Phase FOV", self.rare_phase_fov_mm)
        rare_form.addRow("Read offset", self.rare_read_offset_mm)
        rare_form.addRow("Phase offset", self.rare_phase_offset_mm)
        rare_form.addRow("Sampling bandwidth", self.rare_sampling_bandwidth_khz)
        _add_form_section(rare_form, "Echo train")
        rare_form.addRow("Echo train length", self.rare_echo_train_length)
        rare_form.addRow("Echo spacing (ESP)", self.rare_echo_spacing_ms)
        rare_form.addRow("Phase encoding order", self.rare_phase_encoding_order)
        rare_form.addRow("Effective echo", self.rare_effective_echo)
        rare_form.addRow("Effective TE", self.rare_effective_te_info)
        _add_form_section(rare_form, "Excitation pulse")
        rare_form.addRow("Flip angle", self.rare_flip_angle_deg)
        self._add_shared_rf_controls(
            rare_form,
            "rare",
            pulse_type="Sinc",
            duration_ms=2.0,
            sinc_lobes=3,
        )
        _add_form_section(rare_form, "Refocusing pulses")
        rare_form.addRow("Refocusing pulse", self.rare_refocusing_pulse_type)
        rare_form.addRow("Refocusing flip angle", self.rare_refocusing_flip_angle_deg)
        rare_form.addRow("Refocusing duration", self.rare_refocusing_duration_ms)
        rare_form.addRow("Refocusing TBW", self.rare_refocusing_tbw)
        rare_form.addRow("Refocusing apodization", self.rare_refocusing_apodization)
        rare_form.addRow("Refocused slice width", self.rare_refocusing_thickness_factor)
        rare_form.addRow("Crusher area", self.rare_crusher_cycles_per_slice)
        rare_form.addRow("Crusher duration", self.rare_crusher_duration_ms)
        rare_form.addRow(self.rare_crusher_notice)
        rare_form.addRow("", self.rare_use_gradient_crushers)
        _add_form_section(rare_form, "Slice selection")
        rare_form.addRow("Plane preset", self.rare_slice_orientation)
        rare_form.addRow("Read gradient direction", self.rare_read_gradient_axis)
        rare_form.addRow("Phase gradient direction", self.rare_phase_gradient_axis)
        rare_form.addRow("Slice gradient direction", self.rare_slice_gradient_axis)
        rare_form.addRow("Slices", self.rare_slice_count)
        rare_form.addRow("Slice thickness", self.rare_slice_thickness_mm)
        rare_form.addRow("Slice gap", self.rare_slice_gap_mm)
        rare_form.addRow("Slice package offset", self.rare_slice_offset_mm)
        rare_form.addRow("Slice order", self.rare_slice_order)
        _add_form_section(rare_form, "Timing")
        rare_form.addRow("Repetition time (TR)", self.rare_repetition_time_ms)
        rare_form.addRow("Repetitions", self.rare_repetitions)
        rare_form.addRow("Dummy shots", self.rare_dummy_shots)
        rare_form.addRow("Shortest timing", self.rare_timing_info)
        _add_form_section(rare_form, "Spoiling")
        rare_form.addRow("Through-slice spoiler", self.rare_spoiler_cycles_per_slice)
        rare_form.addRow("In-plane spoiler", self.rare_spoiler_cycles_per_voxel)
        rare_form.addRow("Spoiler duration", self.rare_spoiler_duration_ms)
        _add_form_section(rare_form, "Derived sampling")
        rare_form.addRow("ADC dwell", self.rare_dwell_info)
        self.rare_group.setVisible(False)
        controls_layout.addWidget(self.rare_group)

        self.dwi_group = QGroupBox("Diffusion-weighted spin-echo EPI (2D)")
        dwi_form = _left_aligned_form(self.dwi_group)
        dwi_hint = QLabel(
            "Stejskal–Tanner spin-echo EPI: two diffusion gradients around a "
            "slice-selective 180° pulse, single-shot EPI readout. One image "
            "(repetition) is acquired per b-value and direction, b = 0 first. "
            "Create or edit a Diffusion Phantom (ADC / DTI) in the Phantom tab "
            "(or add diffusion to any shape in the Phantom Designer). After "
            "the run the Diffusion / ASL tab shows ADC, MD, FA, DEC-FA and IVIM."
        )
        dwi_hint.setWordWrap(True)
        self.dwi_read_matrix = QSpinBox()
        self.dwi_read_matrix.setRange(2, 512)
        self.dwi_read_matrix.setValue(32)
        self.dwi_phase_matrix = QSpinBox()
        self.dwi_phase_matrix.setRange(2, 512)
        self.dwi_phase_matrix.setValue(32)
        self.dwi_read_fov_mm = self._parameter_spin(0.1, 10000.0, 150.0, " mm")
        self.dwi_phase_fov_mm = self._parameter_spin(0.1, 10000.0, 150.0, " mm")
        self.dwi_read_offset_mm, self.dwi_phase_offset_mm = self._in_plane_offset_spins(
            "dwi", self.OFFSET_IN_SEQUENCE
        )
        self.dwi_sampling_bandwidth_khz = self._sampling_bandwidth_spin(50.0)
        self.dwi_b_values = QLineEdit("0, 1000")
        self.dwi_b_values.setObjectName("dwi_b_values")
        self.dwi_b_values.setToolTip(
            "b-values in s/mm², separated by commas. b = 0 is acquired once; "
            "every other b-value along every direction. The ADC fit needs at "
            "least two distinct b-values, the tensor fit b = 0 plus six "
            "directions"
        )
        self.dwi_directions = QComboBox()
        self.dwi_directions.setObjectName("dwi_directions")
        for label, key in (
            ("6 directions (DTI: MD, FA)", "6dir"),
            ("x, y, z (trace ADC)", "xyz"),
            ("x only", "x"),
            ("y only", "y"),
            ("z only", "z"),
        ):
            self.dwi_directions.addItem(label, key)
        self.dwi_directions.setToolTip(
            "Diffusion-gradient directions in scanner coordinates. Six "
            "non-collinear directions allow a full tensor fit"
        )
        self.dwi_diffusion_duration_ms = self._parameter_spin(0.0, 1000.0, 0.0, " ms")
        self.dwi_diffusion_duration_ms.setSpecialValueText("Shortest")
        self.dwi_diffusion_duration_ms.setToolTip(
            "Duration δ of each diffusion lobe (flat top plus ramps). "
            "Shortest reaches the largest b-value at 95 % of the gradient "
            "limit; Δ follows from the refocusing pulse"
        )
        self.dwi_b_info = QLabel()
        self.dwi_b_info.setWordWrap(True)
        self.dwi_crusher_cycles_per_slice = self._parameter_spin(
            0.0, 1000.0, 4.0, " cycles/slice"
        )
        self.dwi_crusher_cycles_per_slice.setToolTip(
            "Crusher area on each side of the refocusing pulse"
        )
        (
            self.dwi_slice_orientation,
            self.dwi_read_gradient_axis,
            self.dwi_phase_gradient_axis,
            self.dwi_slice_gradient_axis,
        ) = self._two_dimensional_orientation_controls("dwi")
        self.dwi_slice_count = QSpinBox()
        self.dwi_slice_count.setRange(1, 128)
        self.dwi_slice_count.setValue(1)
        self.dwi_slice_thickness_mm = self._parameter_spin(0.05, 100.0, 5.0, " mm")
        self.dwi_slice_gap_mm = self._parameter_spin(0.0, 100.0, 0.0, " mm")
        self.dwi_slice_offset_mm = self._parameter_spin(-10000.0, 10000.0, 0.0, " mm")
        self.dwi_echo_time_ms = self._parameter_spin(0.01, 100_000.0, 80.0, " ms")
        self.dwi_echo_time_ms.setToolTip(
            "Spin-echo time; values below the shortest TE are raised. Type 0 "
            "for the shortest"
        )
        self.dwi_repetition_time_ms = self._parameter_spin(
            0.1, 100_000_000.0, 2000.0, " ms"
        )
        self.dwi_repetition_time_ms.setToolTip(
            "Time between excitations of the same slice. Type 0 for the shortest"
        )
        self.dwi_dummy_scans = QSpinBox()
        self.dwi_dummy_scans.setRange(0, 1000)
        self.dwi_dummy_scans.setValue(1)
        self.dwi_dummy_scans.setToolTip(
            "Repetitions without ADC before the first image, so every image "
            "starts from the same longitudinal steady state"
        )
        self.dwi_spoiler_cycles_per_slice = self._parameter_spin(
            0.0, 1000.0, 4.0, " cycles/slice"
        )
        self.dwi_spoiler_duration_ms = self._parameter_spin(0.001, 1000.0, 2.0, " ms")
        self.dwi_timing_info = QLabel()
        self.dwi_timing_info.setWordWrap(True)
        dwi_form.addRow(dwi_hint)
        _add_form_section(dwi_form, "Spatial encoding")
        dwi_form.addRow("Read matrix", self.dwi_read_matrix)
        dwi_form.addRow("Phase matrix", self.dwi_phase_matrix)
        dwi_form.addRow("Read FOV", self.dwi_read_fov_mm)
        dwi_form.addRow("Phase FOV", self.dwi_phase_fov_mm)
        dwi_form.addRow("Read offset", self.dwi_read_offset_mm)
        dwi_form.addRow("Phase offset", self.dwi_phase_offset_mm)
        dwi_form.addRow("Sampling bandwidth", self.dwi_sampling_bandwidth_khz)
        _add_form_section(dwi_form, "Diffusion weighting")
        dwi_form.addRow("b-values (s/mm²)", self.dwi_b_values)
        dwi_form.addRow("Directions", self.dwi_directions)
        dwi_form.addRow("Lobe duration δ", self.dwi_diffusion_duration_ms)
        dwi_form.addRow("Diffusion timing", self.dwi_b_info)
        dwi_form.addRow("Crusher area", self.dwi_crusher_cycles_per_slice)
        _add_form_section(dwi_form, "Slice selection")
        dwi_form.addRow("Plane preset", self.dwi_slice_orientation)
        dwi_form.addRow("Read gradient direction", self.dwi_read_gradient_axis)
        dwi_form.addRow("Phase gradient direction", self.dwi_phase_gradient_axis)
        dwi_form.addRow("Slice gradient direction", self.dwi_slice_gradient_axis)
        dwi_form.addRow("Slices", self.dwi_slice_count)
        dwi_form.addRow("Slice thickness", self.dwi_slice_thickness_mm)
        dwi_form.addRow("Slice gap", self.dwi_slice_gap_mm)
        dwi_form.addRow("Slice package offset", self.dwi_slice_offset_mm)
        _add_form_section(dwi_form, "Timing")
        dwi_form.addRow("Echo time (TE)", self.dwi_echo_time_ms)
        dwi_form.addRow("Repetition time (TR)", self.dwi_repetition_time_ms)
        dwi_form.addRow("Dummy scans", self.dwi_dummy_scans)
        dwi_form.addRow("Shortest timing", self.dwi_timing_info)
        _add_form_section(dwi_form, "Spoiling")
        dwi_form.addRow("Through-slice spoiler", self.dwi_spoiler_cycles_per_slice)
        dwi_form.addRow("Spoiler duration", self.dwi_spoiler_duration_ms)
        self.dwi_group.setVisible(False)
        controls_layout.addWidget(self.dwi_group)

        self.asl_group = QGroupBox("FAIR arterial spin labelling (2D EPI)")
        asl_form = _left_aligned_form(self.asl_group)
        asl_hint = QLabel(
            "Pulsed ASL with flow-sensitive alternating inversion recovery "
            "(FAIR): a hyperbolic-secant inversion is either slab-selective "
            "around the imaging slice (control) or non-selective (label). "
            "After TI a gradient-echo EPI images the slice; control − label "
            "leaves the inflowing labelled blood. Images: control/label "
            "pairs, then M0. Create or edit a Perfusion Phantom (ASL / DCE) "
            "in the Phantom tab (or add flow in the Phantom Designer); "
            "the Diffusion / ASL tab shows ΔM/M0 and the perfusion map."
        )
        asl_hint.setWordWrap(True)
        self.asl_read_matrix = QSpinBox()
        self.asl_read_matrix.setRange(2, 512)
        self.asl_read_matrix.setValue(32)
        self.asl_phase_matrix = QSpinBox()
        self.asl_phase_matrix.setRange(2, 512)
        self.asl_phase_matrix.setValue(32)
        self.asl_read_fov_mm = self._parameter_spin(0.1, 10000.0, 80.0, " mm")
        self.asl_phase_fov_mm = self._parameter_spin(0.1, 10000.0, 80.0, " mm")
        self.asl_read_offset_mm, self.asl_phase_offset_mm = self._in_plane_offset_spins(
            "asl", self.OFFSET_IN_SEQUENCE
        )
        self.asl_sampling_bandwidth_khz = self._sampling_bandwidth_spin(50.0)
        self.asl_inversion_time_ms = self._parameter_spin(0.1, 100_000.0, 1200.0, " ms")
        self.asl_inversion_time_ms.setToolTip(
            "From the centre of the inversion pulse to the excitation of the "
            "first slice. Later slices see a longer TI"
        )
        self.asl_label_control_pairs = QSpinBox()
        self.asl_label_control_pairs.setRange(1, 1000)
        self.asl_label_control_pairs.setValue(2)
        self.asl_m0_scans = QSpinBox()
        self.asl_m0_scans.setRange(0, 100)
        self.asl_m0_scans.setValue(1)
        self.asl_m0_scans.setToolTip(
            "Images without inversion at the end, for ΔM/M0 and perfusion"
        )
        self.asl_inversion_slab_factor = self._parameter_spin(1.0, 100.0, 2.0, "×")
        self.asl_inversion_slab_factor.setToolTip(
            "Control inversion slab relative to the slice package thickness"
        )
        self.asl_flip_angle_deg = self._parameter_spin(0.1, 180.0, 90.0, "°")
        (
            self.asl_slice_orientation,
            self.asl_read_gradient_axis,
            self.asl_phase_gradient_axis,
            self.asl_slice_gradient_axis,
        ) = self._two_dimensional_orientation_controls("asl")
        self.asl_slice_count = QSpinBox()
        self.asl_slice_count.setRange(1, 128)
        self.asl_slice_count.setValue(1)
        self.asl_slice_thickness_mm = self._parameter_spin(0.05, 100.0, 6.0, " mm")
        self.asl_slice_gap_mm = self._parameter_spin(0.0, 100.0, 0.0, " mm")
        self.asl_slice_offset_mm = self._parameter_spin(-10000.0, 10000.0, 0.0, " mm")
        self.asl_echo_time_ms = self._parameter_spin(0.01, 100_000.0, 15.0, " ms")
        self.asl_echo_time_ms.setToolTip(
            "Gradient-echo time; values below the shortest TE are raised. "
            "Type 0 for the shortest"
        )
        self.asl_repetition_time_ms = self._parameter_spin(
            0.1, 100_000_000.0, 4000.0, " ms"
        )
        self.asl_repetition_time_ms.setToolTip(
            "Time between inversions. Type 0 for the shortest"
        )
        self.asl_dummy_scans = QSpinBox()
        self.asl_dummy_scans.setRange(0, 1000)
        self.asl_dummy_scans.setValue(1)
        self.asl_dummy_scans.setToolTip(
            "Control repetitions without ADC before the first image"
        )
        self.asl_spoiler_cycles_per_slice = self._parameter_spin(
            0.0, 1000.0, 4.0, " cycles/slice"
        )
        self.asl_spoiler_duration_ms = self._parameter_spin(0.001, 1000.0, 2.0, " ms")
        self.asl_timing_info = QLabel()
        self.asl_timing_info.setWordWrap(True)
        asl_form.addRow(asl_hint)
        _add_form_section(asl_form, "Spatial encoding")
        asl_form.addRow("Read matrix", self.asl_read_matrix)
        asl_form.addRow("Phase matrix", self.asl_phase_matrix)
        asl_form.addRow("Read FOV", self.asl_read_fov_mm)
        asl_form.addRow("Phase FOV", self.asl_phase_fov_mm)
        asl_form.addRow("Read offset", self.asl_read_offset_mm)
        asl_form.addRow("Phase offset", self.asl_phase_offset_mm)
        asl_form.addRow("Sampling bandwidth", self.asl_sampling_bandwidth_khz)
        _add_form_section(asl_form, "Labelling")
        asl_form.addRow("Inversion time (TI)", self.asl_inversion_time_ms)
        asl_form.addRow("Control/label pairs", self.asl_label_control_pairs)
        asl_form.addRow("M0 images", self.asl_m0_scans)
        asl_form.addRow("Control slab width", self.asl_inversion_slab_factor)
        asl_form.addRow("Flip angle", self.asl_flip_angle_deg)
        _add_form_section(asl_form, "Slice selection")
        asl_form.addRow("Plane preset", self.asl_slice_orientation)
        asl_form.addRow("Read gradient direction", self.asl_read_gradient_axis)
        asl_form.addRow("Phase gradient direction", self.asl_phase_gradient_axis)
        asl_form.addRow("Slice gradient direction", self.asl_slice_gradient_axis)
        asl_form.addRow("Slices", self.asl_slice_count)
        asl_form.addRow("Slice thickness", self.asl_slice_thickness_mm)
        asl_form.addRow("Slice gap", self.asl_slice_gap_mm)
        asl_form.addRow("Slice package offset", self.asl_slice_offset_mm)
        _add_form_section(asl_form, "Timing")
        asl_form.addRow("Echo time (TE)", self.asl_echo_time_ms)
        asl_form.addRow("Repetition time (TR)", self.asl_repetition_time_ms)
        asl_form.addRow("Dummy scans", self.asl_dummy_scans)
        asl_form.addRow("Shortest timing", self.asl_timing_info)
        _add_form_section(asl_form, "Spoiling")
        asl_form.addRow("Through-slice spoiler", self.asl_spoiler_cycles_per_slice)
        asl_form.addRow("Spoiler duration", self.asl_spoiler_duration_ms)
        self.asl_group.setVisible(False)
        controls_layout.addWidget(self.asl_group)

        self.bssfp_group = QGroupBox("bSSFP acquisition (3D)")
        bssfp_form = _left_aligned_form(self.bssfp_group)
        self.bssfp_form = bssfp_form
        bssfp_hint = QLabel(
            "Fully balanced non-selective 3D Cartesian bSSFP. Phase and "
            "partition gradients are rewound in every TR."
        )
        bssfp_hint.setWordWrap(True)
        (
            self.bssfp_read_gradient_axis,
            self.bssfp_phase_gradient_axis,
            self.bssfp_partition_gradient_axis,
        ) = self._three_dimensional_orientation_controls("bssfp")
        self.bssfp_read_matrix = QSpinBox()
        self.bssfp_read_matrix.setRange(2, 256)
        self.bssfp_read_matrix.setValue(8)
        self.bssfp_phase_matrix = QSpinBox()
        self.bssfp_phase_matrix.setRange(1, 256)
        self.bssfp_phase_matrix.setValue(8)
        self.bssfp_partition_matrix = QSpinBox()
        self.bssfp_partition_matrix.setRange(1, 256)
        self.bssfp_partition_matrix.setValue(4)
        self.bssfp_read_fov_mm = self._parameter_spin(
            0.1, 10000.0, default_fov_x, " mm"
        )
        self.bssfp_phase_fov_mm = self._parameter_spin(
            0.1, 10000.0, default_fov_y, " mm"
        )
        self.bssfp_partition_fov_mm = self._parameter_spin(
            0.1, 10000.0, default_fov_z, " mm"
        )
        self.bssfp_read_offset_mm, self.bssfp_phase_offset_mm = (
            self._in_plane_offset_spins("bssfp", self.OFFSET_IN_SEQUENCE)
        )
        self.bssfp_bandwidth_khz = self._sampling_bandwidth_spin(10.0)
        self.bssfp_phase_encoding_order = _encoding_order_combo(
            PAIRED_ORDERS + (ELLIPTICAL_CENTRIC,)
        )
        self.bssfp_phase_encoding_inner_axis = _encoding_inner_axis_combo(
            ("ky", "kz"), self.bssfp_phase_encoding_order
        )
        self.bssfp_flip_angle_deg = self._parameter_spin(0.1, 360.0, 15.0, "°")
        self.bssfp_repetition_time_ms = self._parameter_spin(0.1, 10000.0, 10.0, " ms")
        self.bssfp_phase_start_deg = self._parameter_spin(-360.0, 360.0, 180.0, "°")
        self.bssfp_phase_start_deg.setToolTip(
            "Phase of the first regular RF pulse. Later regular pulses advance "
            "by RF phase increment; the separate startup pulse is unaffected."
        )
        self.bssfp_phase_increment_deg = self._parameter_spin(-360.0, 360.0, 180.0, "°")
        self.bssfp_alpha_half_phase_deg = self._parameter_spin(-360.0, 360.0, 0.0, "°")
        self.bssfp_alpha_half_phase_deg.setToolTip(
            "Absolute phase of only the α/2 preparation RF pulse. Regular "
            "pulses use RF phase start/increment. For constant 0° full pulses "
            "at the 180° passband center, use +90°."
        )
        self.bssfp_alpha_half_use_ratios = QCheckBox("Use ratios for startup pulse")
        self.bssfp_alpha_half_use_ratios.setChecked(True)
        self.bssfp_alpha_half_tr_ratio = self._parameter_spin(0.0, 2.0, 0.5, " × TR")
        self.bssfp_alpha_half_tr_ratio.setSingleStep(0.1)
        self.bssfp_alpha_half_tr_ratio.setToolTip(
            "Center-to-center spacing from the startup pulse to the first "
            "regular RF pulse, relative to the regular TR."
        )
        self.bssfp_alpha_half_flip_ratio = self._parameter_spin(0.0, 2.0, 0.5, " × FA")
        self.bssfp_alpha_half_flip_ratio.setSingleStep(0.1)
        self.bssfp_alpha_half_flip_ratio.setToolTip(
            "Startup flip angle relative to the regular bSSFP flip angle."
        )
        self.bssfp_alpha_half_center_spacing_ms = self._parameter_spin(
            0.0, 10000.0, 5.0, " ms"
        )
        self.bssfp_alpha_half_center_spacing_ms.setToolTip(
            "Explicit center-to-center spacing from the startup pulse to the "
            "first regular RF pulse."
        )
        self.bssfp_alpha_half_flip_angle_deg = self._parameter_spin(
            0.0, 720.0, 7.5, "°"
        )
        self.bssfp_alpha_half_flip_angle_deg.setToolTip(
            "Explicit flip angle of the startup preparation pulse."
        )

        self.bssfp_alpha_half_ratio_container = QWidget()
        bssfp_alpha_half_ratio_form = _left_aligned_form(
            self.bssfp_alpha_half_ratio_container
        )
        bssfp_alpha_half_ratio_form.setContentsMargins(0, 0, 0, 0)
        bssfp_alpha_half_ratio_form.addRow(
            "First TR ratio", self.bssfp_alpha_half_tr_ratio
        )
        bssfp_alpha_half_ratio_form.addRow(
            "First flip ratio", self.bssfp_alpha_half_flip_ratio
        )

        self.bssfp_alpha_half_absolute_container = QWidget()
        bssfp_alpha_half_absolute_form = _left_aligned_form(
            self.bssfp_alpha_half_absolute_container
        )
        bssfp_alpha_half_absolute_form.setContentsMargins(0, 0, 0, 0)
        bssfp_alpha_half_absolute_form.addRow(
            "First TR", self.bssfp_alpha_half_center_spacing_ms
        )
        bssfp_alpha_half_absolute_form.addRow(
            "First flip angle", self.bssfp_alpha_half_flip_angle_deg
        )
        self.bssfp_dummy_repetitions = QSpinBox()
        self.bssfp_dummy_repetitions.setRange(0, 10000)
        self.bssfp_dummy_repetitions.setValue(1)
        self.bssfp_repetitions = QSpinBox()
        self.bssfp_repetitions.setRange(1, 10000)
        self.bssfp_repetitions.setValue(1)
        self.bssfp_acquisition_interval_ms = self._acquisition_interval_spin()
        self.bssfp_alpha_half = QCheckBox("Enable startup pulse (α/2 default)")
        self.bssfp_alpha_half.setChecked(True)
        self.bssfp_dwell_info = QLabel()
        bssfp_form.addRow(bssfp_hint)
        _add_form_section(bssfp_form, "Spatial encoding")
        bssfp_form.addRow("Read gradient direction", self.bssfp_read_gradient_axis)
        bssfp_form.addRow("Phase gradient direction", self.bssfp_phase_gradient_axis)
        bssfp_form.addRow(
            "Partition gradient direction", self.bssfp_partition_gradient_axis
        )
        bssfp_form.addRow("Read matrix", self.bssfp_read_matrix)
        bssfp_form.addRow("Phase matrix", self.bssfp_phase_matrix)
        bssfp_form.addRow("Partition matrix", self.bssfp_partition_matrix)
        bssfp_form.addRow("Read FOV", self.bssfp_read_fov_mm)
        bssfp_form.addRow("Phase FOV", self.bssfp_phase_fov_mm)
        bssfp_form.addRow("Partition FOV", self.bssfp_partition_fov_mm)
        bssfp_form.addRow("Read offset", self.bssfp_read_offset_mm)
        bssfp_form.addRow("Phase offset", self.bssfp_phase_offset_mm)
        bssfp_form.addRow(
            "Phase encoding order (ky-kz)", self.bssfp_phase_encoding_order
        )
        bssfp_form.addRow("Inner encoding loop", self.bssfp_phase_encoding_inner_axis)
        bssfp_form.addRow("Sampling bandwidth", self.bssfp_bandwidth_khz)
        _add_form_section(bssfp_form, "RF pulse and timing")
        bssfp_form.addRow("Flip angle", self.bssfp_flip_angle_deg)
        self._add_shared_rf_controls(
            bssfp_form,
            "bssfp",
            pulse_type="Block",
            duration_ms=1.0,
            sinc_lobes=3,
        )
        bssfp_form.addRow("Repetition time (TR)", self.bssfp_repetition_time_ms)
        bssfp_form.addRow("RF phase start", self.bssfp_phase_start_deg)
        bssfp_form.addRow("RF phase increment", self.bssfp_phase_increment_deg)
        _add_form_section(bssfp_form, "Preparation and dynamics")
        bssfp_form.addRow("Dummy repetitions", self.bssfp_dummy_repetitions)
        bssfp_form.addRow("Dynamic volumes", self.bssfp_repetitions)
        bssfp_form.addRow(
            "Volume interval (start-to-start)",
            self.bssfp_acquisition_interval_ms,
        )
        bssfp_form.addRow("Preparation", self.bssfp_alpha_half)
        bssfp_form.addRow("Startup value mode", self.bssfp_alpha_half_use_ratios)
        bssfp_form.addRow(self.bssfp_alpha_half_ratio_container)
        bssfp_form.addRow(self.bssfp_alpha_half_absolute_container)
        bssfp_form.addRow("Startup pulse phase", self.bssfp_alpha_half_phase_deg)
        _add_form_section(bssfp_form, "Derived sampling")
        bssfp_form.addRow("ADC dwell", self.bssfp_dwell_info)
        self.bssfp_group.setVisible(False)
        controls_layout.addWidget(self.bssfp_group)

        self.ss_bssfp_group = QGroupBox("Spectrally selective bSSFP (3D)")
        ss_form = _left_aligned_form(self.ss_bssfp_group)
        self.ss_bssfp_form = ss_form
        ss_hint = QLabel(
            "Alternating-frequency Cartesian 3D SS-bSSFP following Skinner "
            "et al. (doi:10.1002/mrm.29676). One target is acquired per volume."
        )
        ss_hint.setWordWrap(True)
        (
            self.ss_bssfp_read_gradient_axis,
            self.ss_bssfp_phase_gradient_axis,
            self.ss_bssfp_partition_gradient_axis,
        ) = self._three_dimensional_orientation_controls(
            "ss_bssfp", default_read_axis="+z"
        )
        self.ss_bssfp_read_matrix = QSpinBox()
        self.ss_bssfp_read_matrix.setRange(2, 256)
        self.ss_bssfp_read_matrix.setValue(32)
        self.ss_bssfp_phase_matrix = QSpinBox()
        self.ss_bssfp_phase_matrix.setRange(1, 256)
        self.ss_bssfp_phase_matrix.setValue(16)
        self.ss_bssfp_partition_matrix = QSpinBox()
        self.ss_bssfp_partition_matrix.setRange(1, 256)
        self.ss_bssfp_partition_matrix.setValue(12)
        self.ss_bssfp_read_fov_mm = self._parameter_spin(0.1, 10000.0, 56.0, " mm")
        self.ss_bssfp_phase_fov_mm = self._parameter_spin(0.1, 10000.0, 28.0, " mm")
        self.ss_bssfp_partition_fov_mm = self._parameter_spin(0.1, 10000.0, 21.0, " mm")
        self.ss_bssfp_read_offset_mm, self.ss_bssfp_phase_offset_mm = (
            self._in_plane_offset_spins("ss_bssfp", self.OFFSET_IN_SEQUENCE)
        )
        self.ss_bssfp_target_names = QLineEdit("Lac, Py")
        self.ss_bssfp_target_names.setToolTip(
            "Comma-separated names; one name per RF/receiver frequency pair"
        )
        self.ss_bssfp_target_offsets_hz = QLineEdit("1655, -245")
        self.ss_bssfp_target_offsets_hz.setToolTip(
            "Comma-separated RF carrier offsets in Hz, relative to sequence centre"
        )
        self.ss_bssfp_receiver_offsets_hz = QLineEdit("925.44725, 0")
        self.ss_bssfp_receiver_offsets_hz.setToolTip(
            "Comma-separated ADC demodulation offsets in Hz"
        )
        self.ss_bssfp_flip_angles_deg = QLineEdit("90, 4")
        self.ss_bssfp_flip_angles_deg.setToolTip(
            "Comma-separated nominal flip angles matching the target list"
        )
        self.ss_bssfp_bandwidth_khz = self._sampling_bandwidth_spin(10.0)
        self.ss_bssfp_phase_encoding_order = _encoding_order_combo(
            PAIRED_ORDERS + (ELLIPTICAL_CENTRIC,)
        )
        self.ss_bssfp_phase_encoding_inner_axis = _encoding_inner_axis_combo(
            ("ky", "kz"), self.ss_bssfp_phase_encoding_order
        )
        self.ss_bssfp_encoding_duration_ms = self._parameter_spin(
            0.01, 100.0, 0.2, " ms"
        )
        self.ss_bssfp_encoding_duration_ms.setEnabled(False)
        self.ss_bssfp_encoding_duration_ms.setToolTip(
            "Automatically calculated from FOV, matrix, sampling bandwidth, "
            "and the configured scanner gradient limits"
        )
        self.ss_bssfp_repetition_time_ms = self._parameter_spin(
            0.1, 10000.0, 6.29, " ms"
        )
        self.ss_bssfp_phase_start_deg = self._parameter_spin(-360.0, 360.0, 0.0, "°")
        self.ss_bssfp_phase_start_deg.setToolTip(
            "Sets the absolute phase of the first RF pulse. The receiver reference "
            "follows the RF phase, so magnitude-only results can remain unchanged; "
            "inspect the RF phase trace in the Sequence tab."
        )
        self.ss_bssfp_phase_increment_deg = self._parameter_spin(
            -360.0, 360.0, 0.0, "°"
        )
        self.ss_bssfp_dummy_repetitions = QSpinBox()
        self.ss_bssfp_dummy_repetitions.setRange(0, 10000)
        self.ss_bssfp_dummy_repetitions.setValue(0)
        self.ss_bssfp_repetitions = QSpinBox()
        self.ss_bssfp_repetitions.setRange(1, 10000)
        self.ss_bssfp_repetitions.setValue(2)
        self.ss_bssfp_acquisition_interval_ms = self._acquisition_interval_spin()
        self.ss_bssfp_alpha_half = QCheckBox(
            "Enable startup pulse before each target volume"
        )
        self.ss_bssfp_alpha_half.setChecked(True)
        self.ss_bssfp_alpha_half_use_ratios = QCheckBox("Use ratios for startup pulse")
        self.ss_bssfp_alpha_half_use_ratios.setChecked(False)
        self.ss_bssfp_alpha_half_tr_ratio = self._parameter_spin(
            0.0, 2.0, 4.31 / 6.29, " × TR"
        )
        self.ss_bssfp_alpha_half_tr_ratio.setSingleStep(0.1)
        self.ss_bssfp_alpha_half_flip_ratio = self._parameter_spin(
            0.0, 2.0, 0.5, " × FA"
        )
        self.ss_bssfp_alpha_half_flip_ratio.setSingleStep(0.1)
        self.ss_bssfp_alpha_half_spacing_ms = self._parameter_spin(
            0.01, 10000.0, 4.31, " ms"
        )
        self.ss_bssfp_alpha_half_flip_angles_deg = QLineEdit("45, 2")
        self.ss_bssfp_alpha_half_flip_angles_deg.setToolTip(
            "Explicit startup flip angles matching the spectral target list"
        )
        self.ss_bssfp_alpha_half_ratio_container = QWidget()
        ss_alpha_half_ratio_form = _left_aligned_form(
            self.ss_bssfp_alpha_half_ratio_container
        )
        ss_alpha_half_ratio_form.setContentsMargins(0, 0, 0, 0)
        ss_alpha_half_ratio_form.addRow(
            "First TR ratio", self.ss_bssfp_alpha_half_tr_ratio
        )
        ss_alpha_half_ratio_form.addRow(
            "First flip ratio", self.ss_bssfp_alpha_half_flip_ratio
        )
        self.ss_bssfp_alpha_half_absolute_container = QWidget()
        ss_alpha_half_absolute_form = _left_aligned_form(
            self.ss_bssfp_alpha_half_absolute_container
        )
        ss_alpha_half_absolute_form.setContentsMargins(0, 0, 0, 0)
        ss_alpha_half_absolute_form.addRow(
            "First TR", self.ss_bssfp_alpha_half_spacing_ms
        )
        self.ss_bssfp_spoiler_cycles = self._parameter_spin(
            0.0, 1000.0, 0.0, " cycles/FOV"
        )
        self.ss_bssfp_spoiler_cycles.setToolTip(
            "Optional legacy moment spread over the complete imaging FOV"
        )
        self.ss_bssfp_spoiler_cycles_per_voxel = self._parameter_spin(
            0.0, 1000.0, 1.0, " cycles/voxel"
        )
        self.ss_bssfp_spoiler_cycles_per_voxel.setToolTip(
            "Crusher phase across each actual simulation-phantom voxel. "
            "One cycle per voxel fully cancels a uniform voxel in the ideal limit."
        )
        self.ss_bssfp_spoiler_duration_ms = self._parameter_spin(
            0.001, 1000.0, 1.0, " ms"
        )
        self.ss_bssfp_dwell_info = QLabel()
        # Keep the sequence-specific report as a programmatic compatibility
        # surface.  All user-facing spoiler diagnostics are presented by the
        # shared Spoiling quality unit below, so every sequence follows the
        # same ideal/gradient visibility rule.
        self.ss_bssfp_spoiler_info = QLabel()
        self.ss_bssfp_spoiler_info.setWordWrap(True)
        ss_form.addRow(ss_hint)
        _add_form_section(ss_form, "Spatial encoding")
        ss_form.addRow("Read gradient direction", self.ss_bssfp_read_gradient_axis)
        ss_form.addRow("Phase gradient direction", self.ss_bssfp_phase_gradient_axis)
        ss_form.addRow(
            "Partition gradient direction", self.ss_bssfp_partition_gradient_axis
        )
        ss_form.addRow("Read matrix", self.ss_bssfp_read_matrix)
        ss_form.addRow("Phase matrix", self.ss_bssfp_phase_matrix)
        ss_form.addRow("Partition matrix", self.ss_bssfp_partition_matrix)
        ss_form.addRow("Read FOV", self.ss_bssfp_read_fov_mm)
        ss_form.addRow("Phase FOV", self.ss_bssfp_phase_fov_mm)
        ss_form.addRow("Partition FOV", self.ss_bssfp_partition_fov_mm)
        ss_form.addRow("Read offset", self.ss_bssfp_read_offset_mm)
        ss_form.addRow("Phase offset", self.ss_bssfp_phase_offset_mm)
        ss_form.addRow(
            "Phase encoding order (ky-kz)", self.ss_bssfp_phase_encoding_order
        )
        ss_form.addRow("Inner encoding loop", self.ss_bssfp_phase_encoding_inner_axis)
        _add_form_section(ss_form, "Spectral targets and RF pulse")
        # One row per metabolite. The comma-separated line edits stay as the
        # hidden canonical values that projects, presets and the sequence
        # builder read; the table mirrors them in both directions.
        self.ss_bssfp_target_table = SpectralTargetTable(prefix="ss_bssfp_target")
        for line_edit in self._ss_bssfp_target_line_edits().values():
            line_edit.setParent(self.ss_bssfp_target_table)
            line_edit.setVisible(False)
        self._syncing_ss_bssfp_targets = False
        self._sync_ss_bssfp_target_table_from_text()
        ss_form.addRow(self.ss_bssfp_target_table)
        self._add_shared_rf_controls(
            ss_form,
            "ss_bssfp",
            pulse_type="SLR",
            duration_ms=2.33,
            sinc_lobes=3,
            apodization=0.0,
            slr_sharpness=1,
            label_prefix="Spectral RF",
        )
        _add_form_section(ss_form, "Readout and timing")
        ss_form.addRow("Sampling bandwidth", self.ss_bssfp_bandwidth_khz)
        ss_form.addRow(
            "Encoding lobe duration (auto)",
            self.ss_bssfp_encoding_duration_ms,
        )
        ss_form.addRow("Repetition time (TR)", self.ss_bssfp_repetition_time_ms)
        ss_form.addRow("RF phase start", self.ss_bssfp_phase_start_deg)
        ss_form.addRow("RF phase increment", self.ss_bssfp_phase_increment_deg)
        _add_form_section(ss_form, "Preparation, dynamics, and spoiling")
        ss_form.addRow("Dummy repetitions", self.ss_bssfp_dummy_repetitions)
        ss_form.addRow("Dynamic volumes", self.ss_bssfp_repetitions)
        ss_form.addRow(
            "Volume interval (start-to-start)",
            self.ss_bssfp_acquisition_interval_ms,
        )
        ss_form.addRow("Preparation", self.ss_bssfp_alpha_half)
        ss_form.addRow("Startup value mode", self.ss_bssfp_alpha_half_use_ratios)
        ss_form.addRow(self.ss_bssfp_alpha_half_ratio_container)
        ss_form.addRow(self.ss_bssfp_alpha_half_absolute_container)
        ss_form.addRow(
            "Voxel-referenced spoiler", self.ss_bssfp_spoiler_cycles_per_voxel
        )
        ss_form.addRow("Additional FOV spoiler", self.ss_bssfp_spoiler_cycles)
        ss_form.addRow("Spoiler duration", self.ss_bssfp_spoiler_duration_ms)
        _add_form_section(ss_form, "Derived sampling")
        ss_form.addRow("ADC dwell", self.ss_bssfp_dwell_info)
        self.ss_bssfp_group.setVisible(False)
        controls_layout.addWidget(self.ss_bssfp_group)

        self.radial_me_bssfp_group = QGroupBox("Radial multi-echo bSSFP (3D)")
        radial_form = _left_aligned_form(self.radial_me_bssfp_group)
        self.radial_me_form = radial_form
        radial_hint = QLabel(
            "Center-through 3D radial ME-bSSFP with spiral phyllotaxis and "
            "monopolar echoes following Wang et al. (doi:10.1002/mrm.30614). "
            "The trajectory axes orient the complete phyllotaxis coordinate "
            "system; each individual spoke has its own readout direction."
        )
        radial_hint.setWordWrap(True)
        (
            self.radial_me_read_gradient_axis,
            self.radial_me_phase_gradient_axis,
            self.radial_me_partition_gradient_axis,
        ) = self._three_dimensional_orientation_controls("radial_me")
        self.radial_me_fov_mm = self._parameter_spin(0.1, 10000.0, 356.0, " mm")
        self.radial_me_read_offset_mm, self.radial_me_phase_offset_mm = (
            self._in_plane_offset_spins("radial_me", self.OFFSET_IN_RECONSTRUCTION)
        )
        self.radial_me_base_resolution = QSpinBox()
        self.radial_me_base_resolution.setRange(2, 256)
        self.radial_me_base_resolution.setValue(8)
        self.radial_me_readout_oversampling = QSpinBox()
        self.radial_me_readout_oversampling.setRange(1, 16)
        self.radial_me_readout_oversampling.setValue(2)
        self.radial_me_spokes = QSpinBox()
        self.radial_me_spokes.setRange(1, 100000)
        self.radial_me_spokes.setValue(16)
        self.radial_me_measurements = QSpinBox()
        self.radial_me_measurements.setRange(1, 10000)
        self.radial_me_measurements.setValue(1)
        self.radial_me_acquisition_interval_ms = self._acquisition_interval_spin()
        self.radial_me_echoes = QSpinBox()
        self.radial_me_echoes.setRange(1, 31)
        self.radial_me_echoes.setSingleStep(2)
        self.radial_me_echoes.setValue(5)
        self.radial_me_echo_spacing_ms = self._parameter_spin(0.01, 1000.0, 2.0, " ms")
        self.radial_me_pixel_bandwidth_hz = self._parameter_spin(
            0.1, 1_000_000.0, 1000.0, " Hz/px"
        )
        self.radial_me_flip_angle_deg = self._parameter_spin(0.1, 360.0, 10.0, "°")
        self.radial_me_repetition_time_ms = self._parameter_spin(
            0.1, 10000.0, 16.0, " ms"
        )
        self.radial_me_phase_start_deg = self._parameter_spin(-360.0, 360.0, 0.0, "°")
        self.radial_me_phase_increment_deg = self._parameter_spin(
            -360.0, 360.0, 180.0, "°"
        )
        self.radial_me_alpha_half = QCheckBox("Enable startup pulse (α/2 default)")
        self.radial_me_alpha_half.setChecked(True)
        self.radial_me_alpha_half_use_ratios = QCheckBox("Use ratios for startup pulse")
        self.radial_me_alpha_half_use_ratios.setChecked(True)
        self.radial_me_alpha_half_tr_ratio = self._parameter_spin(
            0.0, 2.0, 0.5, " × TR"
        )
        self.radial_me_alpha_half_tr_ratio.setSingleStep(0.1)
        self.radial_me_alpha_half_flip_ratio = self._parameter_spin(
            0.0, 2.0, 0.5, " × FA"
        )
        self.radial_me_alpha_half_flip_ratio.setSingleStep(0.1)
        self.radial_me_alpha_half_center_spacing_ms = self._parameter_spin(
            0.0, 10000.0, 8.0, " ms"
        )
        self.radial_me_alpha_half_flip_angle_deg = self._parameter_spin(
            0.0, 720.0, 5.0, "°"
        )
        self.radial_me_alpha_half_ratio_container = QWidget()
        radial_alpha_half_ratio_form = _left_aligned_form(
            self.radial_me_alpha_half_ratio_container
        )
        radial_alpha_half_ratio_form.setContentsMargins(0, 0, 0, 0)
        radial_alpha_half_ratio_form.addRow(
            "First TR ratio", self.radial_me_alpha_half_tr_ratio
        )
        radial_alpha_half_ratio_form.addRow(
            "First flip ratio", self.radial_me_alpha_half_flip_ratio
        )
        self.radial_me_alpha_half_absolute_container = QWidget()
        radial_alpha_half_absolute_form = _left_aligned_form(
            self.radial_me_alpha_half_absolute_container
        )
        radial_alpha_half_absolute_form.setContentsMargins(0, 0, 0, 0)
        radial_alpha_half_absolute_form.addRow(
            "First TR", self.radial_me_alpha_half_center_spacing_ms
        )
        radial_alpha_half_absolute_form.addRow(
            "First flip angle", self.radial_me_alpha_half_flip_angle_deg
        )
        self.radial_me_tip_back = QCheckBox("Enable −α/2 tip-back")
        self.radial_me_tip_back.setChecked(True)
        self.radial_me_prephaser_duration_ms = self._parameter_spin(
            0.01, 100.0, 0.5, " ms"
        )
        self.radial_me_rotation_deg = self._parameter_spin(
            -360.0, 360.0, 137.507764, "°"
        )
        self.radial_me_sampling_info = QLabel()
        radial_form.addRow(radial_hint)
        _add_form_section(radial_form, "Spatial and radial encoding")
        radial_form.addRow("Trajectory read axis", self.radial_me_read_gradient_axis)
        radial_form.addRow("Trajectory phase axis", self.radial_me_phase_gradient_axis)
        radial_form.addRow(
            "Trajectory partition axis", self.radial_me_partition_gradient_axis
        )
        radial_form.addRow("Isotropic FOV", self.radial_me_fov_mm)
        radial_form.addRow("Read offset", self.radial_me_read_offset_mm)
        radial_form.addRow("Phase offset", self.radial_me_phase_offset_mm)
        radial_form.addRow("Base resolution", self.radial_me_base_resolution)
        radial_form.addRow("Readout oversampling", self.radial_me_readout_oversampling)
        radial_form.addRow("Spokes / measurement", self.radial_me_spokes)
        radial_form.addRow("Dynamic measurements", self.radial_me_measurements)
        radial_form.addRow("Echoes", self.radial_me_echoes)
        radial_form.addRow("Echo spacing", self.radial_me_echo_spacing_ms)
        radial_form.addRow("Pixel bandwidth", self.radial_me_pixel_bandwidth_hz)
        _add_form_section(radial_form, "RF pulse and timing")
        radial_form.addRow("Flip angle", self.radial_me_flip_angle_deg)
        self._add_shared_rf_controls(
            radial_form,
            "radial_me",
            pulse_type="Block",
            duration_ms=0.5,
            sinc_lobes=3,
        )
        radial_form.addRow("Repetition time (TR)", self.radial_me_repetition_time_ms)
        radial_form.addRow(
            "Measurement interval (start-to-start)",
            self.radial_me_acquisition_interval_ms,
        )
        radial_form.addRow("RF phase start", self.radial_me_phase_start_deg)
        radial_form.addRow("RF phase increment", self.radial_me_phase_increment_deg)
        _add_form_section(radial_form, "Preparation and trajectory")
        radial_form.addRow("Preparation", self.radial_me_alpha_half)
        radial_form.addRow("Startup value mode", self.radial_me_alpha_half_use_ratios)
        radial_form.addRow(self.radial_me_alpha_half_ratio_container)
        radial_form.addRow(self.radial_me_alpha_half_absolute_container)
        radial_form.addRow("Tip-back", self.radial_me_tip_back)
        radial_form.addRow(
            "Pre-/postphaser duration", self.radial_me_prephaser_duration_ms
        )
        radial_form.addRow("Rotation between measurements", self.radial_me_rotation_deg)
        _add_form_section(radial_form, "Derived sampling")
        radial_form.addRow("Readout", self.radial_me_sampling_info)
        self.radial_me_bssfp_group.setVisible(False)
        controls_layout.addWidget(self.radial_me_bssfp_group)

        self.me_bssfp_group = QGroupBox("Cartesian multi-echo bSSFP (3D)")
        me_form = _left_aligned_form(self.me_bssfp_group)
        self.me_bssfp_form = me_form
        me_hint = QLabel(
            "Balanced Cartesian 3D ME-bSSFP following Gaubatz (2023), with "
            "selectable monopolar flyback or symmetric bipolar readout."
        )
        me_hint.setWordWrap(True)
        (
            self.me_bssfp_read_gradient_axis,
            self.me_bssfp_phase_gradient_axis,
            self.me_bssfp_partition_gradient_axis,
        ) = self._three_dimensional_orientation_controls(
            "me_bssfp", default_read_axis="+z"
        )
        self.me_bssfp_read_matrix = QSpinBox()
        self.me_bssfp_read_matrix.setRange(2, 256)
        self.me_bssfp_read_matrix.setValue(8)
        self.me_bssfp_phase_matrix = QSpinBox()
        self.me_bssfp_phase_matrix.setRange(1, 256)
        self.me_bssfp_phase_matrix.setValue(8)
        self.me_bssfp_partition_matrix = QSpinBox()
        self.me_bssfp_partition_matrix.setRange(1, 256)
        self.me_bssfp_partition_matrix.setValue(4)
        self.me_bssfp_read_fov_mm = self._parameter_spin(0.1, 10000.0, 56.0, " mm")
        self.me_bssfp_phase_fov_mm = self._parameter_spin(0.1, 10000.0, 28.0, " mm")
        self.me_bssfp_partition_fov_mm = self._parameter_spin(0.1, 10000.0, 24.5, " mm")
        self.me_bssfp_read_offset_mm, self.me_bssfp_phase_offset_mm = (
            self._in_plane_offset_spins("me_bssfp", self.OFFSET_IN_SEQUENCE)
        )
        self.me_bssfp_echoes = QSpinBox()
        self.me_bssfp_echoes.setRange(1, 31)
        self.me_bssfp_echoes.setSingleStep(2)
        self.me_bssfp_echoes.setValue(5)
        self.me_bssfp_echo_spacing_ms = self._parameter_spin(0.01, 1000.0, 1.32, " ms")
        self.me_bssfp_readout_strategy = QComboBox()
        self.me_bssfp_readout_strategy.addItems(["Flyback", "Symmetric bipolar"])
        self.me_bssfp_bandwidth_khz = self._sampling_bandwidth_spin(39.6825)
        self.me_bssfp_phase_encoding_order = _encoding_order_combo(
            PAIRED_ORDERS + (ELLIPTICAL_CENTRIC,)
        )
        self.me_bssfp_phase_encoding_inner_axis = _encoding_inner_axis_combo(
            ("ky", "kz"), self.me_bssfp_phase_encoding_order
        )
        self.me_bssfp_flip_angle_deg = self._parameter_spin(0.1, 360.0, 3.5, "°")
        self.me_bssfp_receiver_offset_hz = self._parameter_spin(
            -1_000_000.0, 1_000_000.0, -460.0, " Hz"
        )
        self.me_bssfp_encoding_duration_ms = self._parameter_spin(
            0.01, 100.0, 0.5, " ms"
        )
        self.me_bssfp_repetition_time_ms = self._parameter_spin(
            0.1, 10000.0, 8.696, " ms"
        )
        self.me_bssfp_phase_start_deg = self._parameter_spin(-360.0, 360.0, 0.0, "°")
        self.me_bssfp_phase_increment_deg = self._parameter_spin(
            -360.0, 360.0, 180.0, "°"
        )
        self.me_bssfp_dummy_repetitions = QSpinBox()
        self.me_bssfp_dummy_repetitions.setRange(0, 10000)
        self.me_bssfp_dummy_repetitions.setValue(0)
        self.me_bssfp_repetitions = QSpinBox()
        self.me_bssfp_repetitions.setRange(1, 10000)
        self.me_bssfp_repetitions.setValue(1)
        self.me_bssfp_acquisition_interval_ms = self._acquisition_interval_spin()
        self.me_bssfp_alpha_half = QCheckBox("Enable startup pulse (α/2 default)")
        self.me_bssfp_alpha_half.setChecked(True)
        self.me_bssfp_alpha_half_use_ratios = QCheckBox("Use ratios for startup pulse")
        self.me_bssfp_alpha_half_use_ratios.setChecked(True)
        self.me_bssfp_alpha_half_tr_ratio = self._parameter_spin(0.0, 2.0, 0.5, " × TR")
        self.me_bssfp_alpha_half_tr_ratio.setSingleStep(0.1)
        self.me_bssfp_alpha_half_flip_ratio = self._parameter_spin(
            0.0, 2.0, 0.5, " × FA"
        )
        self.me_bssfp_alpha_half_flip_ratio.setSingleStep(0.1)
        self.me_bssfp_alpha_half_center_spacing_ms = self._parameter_spin(
            0.0, 10000.0, 4.348, " ms"
        )
        self.me_bssfp_alpha_half_flip_angle_deg = self._parameter_spin(
            0.0, 720.0, 1.75, "°"
        )
        self.me_bssfp_alpha_half_ratio_container = QWidget()
        me_alpha_half_ratio_form = _left_aligned_form(
            self.me_bssfp_alpha_half_ratio_container
        )
        me_alpha_half_ratio_form.setContentsMargins(0, 0, 0, 0)
        me_alpha_half_ratio_form.addRow(
            "First TR ratio", self.me_bssfp_alpha_half_tr_ratio
        )
        me_alpha_half_ratio_form.addRow(
            "First flip ratio", self.me_bssfp_alpha_half_flip_ratio
        )
        self.me_bssfp_alpha_half_absolute_container = QWidget()
        me_alpha_half_absolute_form = _left_aligned_form(
            self.me_bssfp_alpha_half_absolute_container
        )
        me_alpha_half_absolute_form.setContentsMargins(0, 0, 0, 0)
        me_alpha_half_absolute_form.addRow(
            "First TR", self.me_bssfp_alpha_half_center_spacing_ms
        )
        me_alpha_half_absolute_form.addRow(
            "First flip angle", self.me_bssfp_alpha_half_flip_angle_deg
        )
        self.me_bssfp_sampling_info = QLabel()
        me_form.addRow(me_hint)
        _add_form_section(me_form, "Spatial encoding")
        me_form.addRow("Read gradient direction", self.me_bssfp_read_gradient_axis)
        me_form.addRow("Phase gradient direction", self.me_bssfp_phase_gradient_axis)
        me_form.addRow(
            "Partition gradient direction", self.me_bssfp_partition_gradient_axis
        )
        me_form.addRow("Read matrix", self.me_bssfp_read_matrix)
        me_form.addRow("Phase matrix", self.me_bssfp_phase_matrix)
        me_form.addRow("Partition matrix", self.me_bssfp_partition_matrix)
        me_form.addRow("Read FOV", self.me_bssfp_read_fov_mm)
        me_form.addRow("Phase FOV", self.me_bssfp_phase_fov_mm)
        me_form.addRow("Partition FOV", self.me_bssfp_partition_fov_mm)
        me_form.addRow("Read offset", self.me_bssfp_read_offset_mm)
        me_form.addRow("Phase offset", self.me_bssfp_phase_offset_mm)
        me_form.addRow(
            "Phase encoding order (ky-kz)", self.me_bssfp_phase_encoding_order
        )
        me_form.addRow("Inner encoding loop", self.me_bssfp_phase_encoding_inner_axis)
        me_form.addRow("Echoes", self.me_bssfp_echoes)
        me_form.addRow("Echo spacing", self.me_bssfp_echo_spacing_ms)
        me_form.addRow("Readout strategy", self.me_bssfp_readout_strategy)
        me_form.addRow("Sampling bandwidth", self.me_bssfp_bandwidth_khz)
        _add_form_section(me_form, "RF pulse and frequency")
        me_form.addRow("Flip angle", self.me_bssfp_flip_angle_deg)
        self._add_shared_rf_controls(
            me_form,
            "me_bssfp",
            pulse_type="Gaussian",
            duration_ms=0.5,
            sinc_lobes=3,
        )
        me_form.addRow("Receiver offset", self.me_bssfp_receiver_offset_hz)
        _add_form_section(me_form, "Timing")
        me_form.addRow("Encoding lobe duration", self.me_bssfp_encoding_duration_ms)
        me_form.addRow("Repetition time (TR)", self.me_bssfp_repetition_time_ms)
        me_form.addRow("RF phase start", self.me_bssfp_phase_start_deg)
        me_form.addRow("RF phase increment", self.me_bssfp_phase_increment_deg)
        _add_form_section(me_form, "Preparation and dynamics")
        me_form.addRow("Dummy repetitions", self.me_bssfp_dummy_repetitions)
        me_form.addRow("Dynamic volumes", self.me_bssfp_repetitions)
        me_form.addRow(
            "Volume interval (start-to-start)",
            self.me_bssfp_acquisition_interval_ms,
        )
        me_form.addRow("Preparation", self.me_bssfp_alpha_half)
        me_form.addRow("Startup value mode", self.me_bssfp_alpha_half_use_ratios)
        me_form.addRow(self.me_bssfp_alpha_half_ratio_container)
        me_form.addRow(self.me_bssfp_alpha_half_absolute_container)
        _add_form_section(me_form, "Derived sampling")
        me_form.addRow("ADC dwell", self.me_bssfp_sampling_info)
        self.me_bssfp_group.setVisible(False)
        controls_layout.addWidget(self.me_bssfp_group)

        self.slice_selection_group = QGroupBox("RF + Slice Selection")
        selection_form = _left_aligned_form(self.slice_selection_group)
        hint = QLabel(
            "Simulate one excitation on the full phantom volume. The final state "
            "is taken after RF excitation, slice selection, or optional rephasing."
        )
        hint.setWordWrap(True)
        selection_form.addRow(hint)
        self.slice_selection_flip_angle_deg = self._parameter_spin(
            0.001, 50_000.0, 90.0, "°"
        )
        self.slice_selection_rf_phase_deg = self._parameter_spin(
            -360.0, 360.0, 0.0, "°"
        )
        self.slice_selection_thickness_mm = self._parameter_spin(
            0.01, 1000.0, 3.0, " mm"
        )
        self.slice_selection_offset_mm = self._parameter_spin(
            -1000.0, 1000.0, 0.0, " mm"
        )
        self.slice_selection_axis = QComboBox()
        self.slice_selection_axis.addItems(["+X", "-X", "+Y", "-Y", "+Z", "-Z"])
        self.slice_selection_axis.setCurrentText("+Z")
        self.slice_selection_gradient_enabled = QCheckBox(
            "Apply slice-selection gradient"
        )
        self.slice_selection_gradient_enabled.setChecked(True)
        self.slice_selection_gradient_enabled.setToolTip(
            "Disable to apply the RF pulse alone to the full phantom. "
            "Slice position and rephasing are then inactive."
        )
        self.slice_selection_rephase = QCheckBox("Add slice rephasing gradient")
        self.slice_selection_rephase.setChecked(True)
        self.slice_selection_rephase_duration_ms = self._parameter_spin(
            0.01, 100.0, 3.0, " ms"
        )
        self.slice_selection_rephase.setToolTip(
            "Rewind the slice-gradient moment after the RF centre. Both the "
            "state before rephasing and the final state are retained."
        )
        selection_form.addRow("Flip angle", self.slice_selection_flip_angle_deg)
        selection_form.addRow("RF phase", self.slice_selection_rf_phase_deg)
        selection_form.addRow("Slice selection", self.slice_selection_gradient_enabled)
        selection_form.addRow("Slice thickness", self.slice_selection_thickness_mm)
        selection_form.addRow("Slice offset", self.slice_selection_offset_mm)
        selection_form.addRow("Slice normal", self.slice_selection_axis)
        self._add_shared_rf_controls(selection_form, "slice_selection", duration_ms=5.0)
        selection_form.addRow("Rephasing", self.slice_selection_rephase)
        selection_form.addRow(
            "Rephasing duration", self.slice_selection_rephase_duration_ms
        )
        self.slice_selection_group.hide()
        controls_layout.addWidget(self.slice_selection_group)

        # The main window shows these views as their own tabs.
        self.psf_analysis_view = PSFAnalysisView()
        self.psf_analysis_view.context_provider = self._psf_analysis_context
        self.psf_analysis_view.token_provider = self._psf_analysis_token
        self.psf_analysis_view.nucleus_provider = lambda: self.nucleus.currentText()
        self.kspace_trajectory_view = KSpaceView()
        self.psf_analysis_view.imperfections_provider = (
            self.kspace_trajectory_view.imperfections
        )
        self.kspace_trajectory_view.context_provider = self._kspace_context
        self.kspace_trajectory_view.token_provider = self._psf_analysis_token
        self.kspace_trajectory_view.psf_analysis_requested.connect(
            self.psf_analysis_requested
        )
        self.spoiling_analysis_view = SpoilingAnalysisView()
        self.spoiling_analysis_view.apply_recommendation_requested.connect(
            self._apply_current_recommended_spin_grid
        )
        self.spoiling_quality_group = QGroupBox("Spoiling")
        spoiling_group_layout = QVBoxLayout(self.spoiling_quality_group)
        spoiling_quality_layout = QHBoxLayout()
        spoiling_group_layout.addLayout(spoiling_quality_layout)
        spoiling_quality_layout.addWidget(QLabel("Quality"))
        self.spoiling_quality_button = QToolButton()
        self.spoiling_quality_button.setObjectName("spoiling_quality_info_button")
        self.spoiling_quality_button.setText("ⓘ")
        self.spoiling_quality_button.setAutoRaise(True)
        self.spoiling_quality_button.setCursor(Qt.WhatsThisCursor)
        self.spoiling_quality_button.setToolTipDuration(30000)
        self.spoiling_quality_button.setAccessibleName("Spoiling quality details")
        spoiling_quality_layout.addWidget(self.spoiling_quality_button)
        self.spoiling_quality_status = QLabel("Details on hover")
        set_tone(self.spoiling_quality_status, "muted")
        spoiling_quality_layout.addWidget(self.spoiling_quality_status)
        spoiling_quality_layout.addStretch()
        # Retain the plain-text value for programmatic access and backwards
        # compatibility; the user-facing presentation is the hover table.
        self.spoiling_quality_info = QLabel()
        self.spoiling_quality_info.setWordWrap(True)
        self.spoiling_quality_info.setAlignment(Qt.AlignLeft | Qt.AlignTop)
        self.spoiling_quality_info.hide()
        self.spoiling_apply_recommended_grid = QPushButton(
            "Apply recommended subvoxel grid"
        )
        self.spoiling_apply_recommended_grid.setToolTip(
            "Apply the smallest tested regular midpoint grid whose retained "
            "coherence follows the continuous voxel throughout this spoiler train."
        )
        spoiling_quality_layout.addWidget(self.spoiling_apply_recommended_grid)
        spoiling_auto_layout = QHBoxLayout()
        spoiling_group_layout.addLayout(spoiling_auto_layout)
        self.spoiling_auto_adjust = QCheckBox("Auto adjust subvoxel grid")
        self.spoiling_auto_adjust.setToolTip(
            "Always use the recommended subvoxel grid. The grid follows every "
            "change of sequence, spoiler or phantom. Uncheck to choose the grid "
            "yourself in Settings."
        )
        self.spoiling_auto_adjust.setChecked(
            bool(
                self.app_settings.value(
                    "sequence/subvoxel_auto_adjust", True, type=bool
                )
            )
            if self.app_settings is not None
            else True
        )
        self.spoiling_auto_adjust.toggled.connect(self._spin_grid_auto_adjust_toggled)
        spoiling_auto_layout.addWidget(self.spoiling_auto_adjust)
        spoiling_auto_layout.addStretch()
        self.spoiling_analysis_link = QLabel(
            "<a href='spoiling-analysis'>Show Spoiling Analysis</a>"
        )
        self.spoiling_analysis_link.setTextInteractionFlags(Qt.LinksAccessibleByMouse)
        self.spoiling_analysis_link.setToolTip(
            "Open the Spoiling Analysis tab with the plots behind this rating."
        )
        self.spoiling_analysis_link.linkActivated.connect(
            lambda _link: self.spoiling_analysis_requested.emit()
        )
        spoiling_auto_layout.addWidget(self.spoiling_analysis_link)
        self._auto_spin_grid_pending = False
        self._auto_spin_grid_history = []
        self._auto_spin_grid_time = 0.0
        self.ideal_crusher_banner = QFrame()
        self.ideal_crusher_banner.setObjectName("ideal_crusher_banner")
        self.ideal_crusher_banner.setStyleSheet(
            "QFrame#ideal_crusher_banner {background: #fef3c7; "
            "border: 1px solid #f59e0b; border-radius: 4px;}"
            "QFrame#ideal_crusher_banner QLabel {color: #78350f;}"
        )
        crusher_banner_layout = QVBoxLayout(self.ideal_crusher_banner)
        self.ideal_crusher_banner_label = QLabel(
            "Gradient spoiling simulates every crusher with subvoxel spins and "
            "is much slower. For sequences generated here, the ideal crusher "
            "is usually sufficient."
        )
        self.ideal_crusher_banner_label.setWordWrap(True)
        crusher_banner_layout.addWidget(self.ideal_crusher_banner_label)
        crusher_banner_buttons = QHBoxLayout()
        crusher_banner_layout.addLayout(crusher_banner_buttons)
        self.ideal_crusher_accept_button = QPushButton("Use ideal crusher")
        self.ideal_crusher_accept_button.setToolTip(
            "Switch the spoiler simulation to ideal crushers and remember it."
        )
        self.ideal_crusher_accept_button.clicked.connect(self._accept_ideal_crusher)
        crusher_banner_buttons.addWidget(self.ideal_crusher_accept_button)
        self.ideal_crusher_settings_link = QLabel(
            "<a href='settings'>Open Settings</a>"
        )
        self.ideal_crusher_settings_link.setTextInteractionFlags(
            Qt.LinksAccessibleByMouse
        )
        self.ideal_crusher_settings_link.linkActivated.connect(
            lambda _link: self._show_simulation_settings()
        )
        crusher_banner_buttons.addWidget(self.ideal_crusher_settings_link)
        crusher_banner_buttons.addStretch()
        self.ideal_crusher_dismiss_button = QPushButton("Keep gradient spoiling")
        self.ideal_crusher_dismiss_button.setToolTip(
            "Hide this reminder until the application is restarted."
        )
        self.ideal_crusher_dismiss_button.clicked.connect(
            self._dismiss_ideal_crusher_reminder
        )
        crusher_banner_buttons.addWidget(self.ideal_crusher_dismiss_button)
        self._ideal_crusher_reminder_dismissed = False
        # Lives above the scroll area so the reminder stays visible while the
        # sequence settings are hidden.
        control_column_layout.insertWidget(0, self.ideal_crusher_banner)
        self._update_spoiling_quality_visibility()
        controls_layout.addWidget(self.spoiling_quality_group)

        object_group = QGroupBox("Simulation object")
        object_form = _left_aligned_form(object_group)
        self.object_form = object_form
        self.object_source = QComboBox()
        self.object_source.addItems(
            ["Phantom tab / designer", "Built-in quick object", "Spin probe"]
        )
        object_form.addRow("Source", self.object_source)
        self.field_strength_t = ConfirmedDoubleSpinBox("B0", B0_REASON)
        self.field_strength_t.setRange(0.01, 30.0)
        self.field_strength_t.setDecimals(4)
        self.field_strength_t.setValue(self.workspace_defaults.field_strength_t)
        self.field_strength_t.setSuffix(" T")
        self.field_strength_t.setToolTip(
            "Converts field-independent phantom frequency offsets from ppm to Hz"
        )
        object_form.addRow("Field strength B0", self.field_strength_t)
        self.field_strength_label = object_form.labelForField(self.field_strength_t)
        self.frequency_reference_info = QLabel()
        self.frequency_reference_info.setWordWrap(True)
        self.frequency_reference_info.setMinimumWidth(0)
        self.frequency_reference_info.setSizePolicy(
            QSizePolicy.Expanding, QSizePolicy.Minimum
        )
        self.frequency_reference_info.setAlignment(Qt.AlignLeft | Qt.AlignTop)
        self.frequency_reference_info.setMinimumHeight(
            3 * self.frequency_reference_info.fontMetrics().lineSpacing()
        )
        object_form.addRow("Frequency model", self.frequency_reference_info)
        self.frequency_reference_label = object_form.labelForField(
            self.frequency_reference_info
        )

        self.built_in_properties_group = QGroupBox("Built-in phantom properties")
        built_in_form = _left_aligned_form(self.built_in_properties_group)
        self.object_type = QComboBox()
        self.object_type.addItems(
            ["None — defined in Phantom tab", "Uniform cube", "Sphere"]
        )
        built_in_form.addRow("Type", self.object_type)
        self.matrix_size = QSpinBox()
        self.matrix_size.setRange(2, 128)
        self.matrix_size.setValue(16)
        built_in_form.addRow("In-plane matrix", self.matrix_size)
        self.z_matrix_size = QSpinBox()
        self.z_matrix_size.setRange(1, 128)
        self.z_matrix_size.setValue(16)
        built_in_form.addRow("Through-plane matrix", self.z_matrix_size)
        self.fov_mm = QDoubleSpinBox()
        self.fov_mm.setRange(1.0, 1000.0)
        self.fov_mm.setDecimals(3)
        self.fov_mm.setValue(default_fov_x)
        self.fov_mm.setSuffix(" mm")
        built_in_form.addRow("In-plane FOV", self.fov_mm)
        self.fov_z_mm = QDoubleSpinBox()
        self.fov_z_mm.setRange(0.01, 1000.0)
        self.fov_z_mm.setDecimals(3)
        self.fov_z_mm.setValue(default_fov_z)
        self.fov_z_mm.setSuffix(" mm")
        built_in_form.addRow("Through-plane FOV", self.fov_z_mm)
        self.t1_ms = self._parameter_spin(1.0, 10000.0, 1000.0, " ms")
        self.t2_ms = self._parameter_spin(0.1, 5000.0, 100.0, " ms")
        self.pd = self._parameter_spin(0.0, 10.0, 1.0, "")
        self.b0_ppm = self._parameter_spin(-1000.0, 1000.0, 0.0, " ppm")
        self.chemical_ppm = self._parameter_spin(-1000.0, 1000.0, 0.0, " ppm")
        built_in_form.addRow("T1", self.t1_ms)
        built_in_form.addRow("T2", self.t2_ms)
        built_in_form.addRow("Proton density", self.pd)
        built_in_form.addRow("B0 inhomogeneity", self.b0_ppm)
        built_in_form.addRow("Chemical shift", self.chemical_ppm)
        object_form.addRow(self.built_in_properties_group)
        self.phantom_summary = QLabel()
        self.phantom_summary.setWordWrap(True)
        self.phantom_summary.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Minimum)
        self.phantom_summary.setAlignment(Qt.AlignLeft | Qt.AlignTop)
        self.phantom_summary.setMinimumHeight(
            3 * self.phantom_summary.fontMetrics().lineSpacing()
        )
        object_form.addRow("Selected phantom", self.phantom_summary)
        self.phantom_summary_label = object_form.labelForField(self.phantom_summary)
        self.simulation_object_table = QTableWidget(0, 2)
        self.simulation_object_table.setHorizontalHeaderLabels(["Parameter", "Value"])
        self.simulation_object_table.verticalHeader().setVisible(False)
        self.simulation_object_table.horizontalHeader().setSectionResizeMode(
            0, QHeaderView.ResizeToContents
        )
        self.simulation_object_table.horizontalHeader().setSectionResizeMode(
            1, QHeaderView.Stretch
        )
        self.simulation_object_table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.simulation_object_table.setSelectionMode(QAbstractItemView.NoSelection)
        self.simulation_object_table.setAlternatingRowColors(True)
        self.simulation_object_table.setWordWrap(True)
        self.simulation_object_table.setShowGrid(False)
        self.simulation_object_table.horizontalHeader().sectionResized.connect(
            self._schedule_simulation_object_table_fit
        )
        object_form.addRow(self.simulation_object_table)
        # Keep the old labels populated for API/test compatibility, but replace
        # their multiline presentation with the structured table above.
        self.frequency_reference_info.hide()
        self.frequency_reference_label.hide()
        self.phantom_summary.hide()
        self.phantom_summary_label.hide()
        self.open_phantom_button = QPushButton("Open Phantom tab…")
        self.open_phantom_button.clicked.connect(self._open_phantom_tab)
        object_form.addRow(self.open_phantom_button)
        controls_layout.addWidget(object_group)

        self.motion_controls = MotionPresetWidget(self)
        self.motion_controls.motion_changed.connect(
            self._update_simulation_object_table
        )
        controls_layout.addWidget(self.motion_controls)

        self._built_in_object_widgets = (
            self.object_type,
            self.matrix_size,
            self.z_matrix_size,
            self.fov_mm,
            self.fov_z_mm,
            self.t1_ms,
            self.t2_ms,
            self.pd,
            self.b0_ppm,
            self.chemical_ppm,
        )
        self.object_source.currentIndexChanged.connect(self._object_source_changed)

        self.receiver_noise = ReceiverNoiseWidget(self)
        self.receiver_noise.hide()
        self.receiver_noise.calibration_requested.connect(
            self._capture_noise_calibration
        )
        self.receiver_noise.apply_requested.connect(self._apply_noise_to_result)
        self.receiver_noise.mode_changed.connect(self._receiver_mode_changed)

        self.output_group = QGroupBox("Sparse output")
        output_form = _left_aligned_form(self.output_group)
        self.checkpoints = QLineEdit()
        self.checkpoints.setPlaceholderText("e.g. 1.0, 5.0 (ms)")
        output_form.addRow("Checkpoints", self.checkpoints)
        self.signal_weighting = QComboBox()
        self.signal_weighting.addItems(
            [SIGNAL_WEIGHTING_RELATIVE, SIGNAL_WEIGHTING_PHYSICAL]
        )
        self.signal_weighting.setProperty(
            "state_aliases",
            {
                "Relative voxel sum": SIGNAL_WEIGHTING_RELATIVE,
                "Physical voxel volume (3D)": SIGNAL_WEIGHTING_PHYSICAL,
            },
        )
        self.signal_weighting.setCurrentIndex(1)
        self.signal_weighting.setToolTip(
            "Physical (default): every voxel counts with its volume in m³, so "
            "the signal is in mol × polarization and calibrated receiver noise "
            "applies directly. 2D phantoms have no voxel volume and always use "
            "the relative sum.\n"
            "Relative: every voxel counts with its spin density alone, so "
            "signals are of order one whatever the voxel size. A finished "
            "relative result is rescaled when calibrated noise is applied."
        )
        output_form.addRow("Signal weighting", self.signal_weighting)
        # Keep the combo as the internal frame-to-label mapping used by the
        # existing reconstruction paths.  The visible control is the slider
        # below, so multi-slice 2D data can be browsed continuously.
        self.frame_selector = QComboBox(self.output_group)
        self.frame_selector.setEnabled(False)
        self.frame_selector.hide()
        self.frame_selector.currentIndexChanged.connect(self._frame_changed)
        self.frame_slider = QSlider(Qt.Horizontal)
        self.frame_slider.setRange(0, 0)
        self.frame_slider.setEnabled(False)
        self.frame_slider.setTracking(True)
        self.frame_slider.setToolTip(
            "Browse inferred slice, repetition, echo, segment, or partition frames"
        )
        self.frame_slider.valueChanged.connect(self._frame_slider_changed)
        self.frame_value_label = QLabel("Single frame")
        self.frame_value_label.setWordWrap(True)
        self.frame_value_label.setMinimumWidth(150)
        frame_control = QWidget()
        frame_control_layout = QHBoxLayout(frame_control)
        frame_control_layout.setContentsMargins(0, 0, 0, 0)
        frame_control_layout.addWidget(self.frame_slider, 1)
        frame_control_layout.addWidget(self.frame_value_label)
        output_form.addRow("2D slice / frame", frame_control)
        self.csi_repetition_selector = QSpinBox()
        self.csi_repetition_selector.setRange(0, 0)
        self.csi_repetition_selector.setEnabled(False)
        self.csi_repetition_selector.valueChanged.connect(self._spectral_view_changed)
        self.csi_repetition_selector.setToolTip(
            "CSI repetition shown in k-space, image, FID, and spectrum views"
        )
        output_form.addRow("CSI repetition", self.csi_repetition_selector)
        self.spectral_point_selector = QSpinBox()
        self.spectral_point_selector.setRange(0, 0)
        self.spectral_point_selector.setEnabled(False)
        self.spectral_point_selector.valueChanged.connect(self._spectral_view_changed)
        self.spectral_point_selector.setToolTip(
            "FID sample shown in spatial k-space and the spatial reconstruction"
        )
        self.spectral_point_slider = QSlider(Qt.Horizontal)
        self.spectral_point_slider.setRange(0, 0)
        self.spectral_point_slider.setEnabled(False)
        self.spectral_point_slider.setTracking(True)
        self.spectral_point_slider.setToolTip(
            "Browse the FID time dimension shown in k-space and image space"
        )
        self.spectral_point_slider.valueChanged.connect(
            self.spectral_point_selector.setValue
        )
        self.spectral_point_selector.valueChanged.connect(
            self.spectral_point_slider.setValue
        )
        spectral_point_control = QWidget()
        spectral_point_layout = QHBoxLayout(spectral_point_control)
        spectral_point_layout.setContentsMargins(0, 0, 0, 0)
        spectral_point_layout.addWidget(self.spectral_point_slider, 1)
        spectral_point_layout.addWidget(self.spectral_point_selector)
        output_form.addRow("CSI FID sample", spectral_point_control)
        controls_layout.addWidget(self.output_group)
        self.output_group.hide()

        self.probe_group = QGroupBox("Spin probe configuration")
        probe_group_layout = QVBoxLayout(self.probe_group)
        self.probe_controls = QWidget()
        probe_form = _left_aligned_form(self.probe_controls)
        self.probe_points = QSpinBox()
        self.probe_points.setRange(2, 65536)
        self.probe_points.setValue(1024)
        probe_form.addRow("Spectral points", self.probe_points)
        self.probe_frequency_units = QComboBox()
        self.probe_frequency_units.addItems(["Hz", "ppm"])
        self.probe_frequency_units.setCurrentText("Hz")
        self._probe_frequency_unit = "Hz"
        self.probe_frequency_units.currentTextChanged.connect(
            self._probe_frequency_unit_changed
        )
        probe_form.addRow("Frequency units", self.probe_frequency_units)
        self.probe_ppm_min = QDoubleSpinBox()
        self.probe_ppm_min.setRange(-1e7, 1e7)
        self.probe_ppm_min.setDecimals(4)
        self.probe_ppm_min.setValue(-2500.0)
        self.probe_ppm_min.setSuffix(" Hz")
        probe_form.addRow("Frequency min", self.probe_ppm_min)
        self.probe_ppm_max = QDoubleSpinBox()
        self.probe_ppm_max.setRange(-1e7, 1e7)
        self.probe_ppm_max.setDecimals(4)
        self.probe_ppm_max.setValue(2500.0)
        self.probe_ppm_max.setSuffix(" Hz")
        probe_form.addRow("Frequency max", self.probe_ppm_max)
        self.probe_frequency_ppm = QDoubleSpinBox()
        self.probe_frequency_ppm.setRange(-1e7, 1e7)
        self.probe_frequency_ppm.setDecimals(4)
        self.probe_frequency_ppm.setValue(0.0)
        self.probe_frequency_ppm.setSuffix(" Hz")
        self.probe_frequency_ppm.setToolTip("Frequency offset used for geometry probes")
        probe_form.addRow("Single frequency", self.probe_frequency_ppm)
        self.probe_position_x_mm = QDoubleSpinBox()
        self.probe_position_y_mm = QDoubleSpinBox()
        self.probe_position_z_mm = QDoubleSpinBox()
        for spin in (
            self.probe_position_x_mm,
            self.probe_position_y_mm,
            self.probe_position_z_mm,
        ):
            spin.setRange(-1000.0, 1000.0)
            spin.setDecimals(4)
            spin.setSuffix(" mm")
        probe_form.addRow("Position x", self.probe_position_x_mm)
        probe_form.addRow("Position y", self.probe_position_y_mm)
        probe_form.addRow("Position z", self.probe_position_z_mm)
        self.probe_t1_ms = QDoubleSpinBox()
        self.probe_t1_ms.setRange(0.001, 1e9)
        self.probe_t1_ms.setDecimals(4)
        self.probe_t1_ms.setValue(25000.0)
        self.probe_t1_ms.setSuffix(" ms")
        probe_form.addRow("Probe T1", self.probe_t1_ms)
        self.probe_t2_ms = QDoubleSpinBox()
        self.probe_t2_ms.setRange(0.001, 1e9)
        self.probe_t2_ms.setDecimals(4)
        self.probe_t2_ms.setValue(300.0)
        self.probe_t2_ms.setSuffix(" ms")
        probe_form.addRow("Probe T2/T2*", self.probe_t2_ms)
        self.probe_initial_mz = QDoubleSpinBox()
        self.probe_initial_mz.setRange(0.0, 1e7)
        self.probe_initial_mz.setDecimals(4)
        self.probe_initial_mz.setValue(1.0)
        self.probe_initial_mz.setToolTip(
            "Longitudinal magnetization Mz at the start. With thermal "
            "polarization it is relative to thermal equilibrium M0 = 1, so a "
            "hyperpolarized start can also be entered as its enhancement. With "
            "hyperpolarized polarization it is relative to the initial "
            "hyperpolarized magnetization (1 = fully polarized)."
        )
        probe_form.addRow("Initial Mz", self.probe_initial_mz)
        self.probe_polarization = QComboBox()
        self.probe_polarization.addItems(["Thermal", "Hyperpolarized"])
        self.probe_polarization.setToolTip(
            "Thermal: Mz is in units of thermal equilibrium M0 and T1 recovery "
            "approaches 1. Hyperpolarized: Mz is normalized to the "
            "hyperpolarized magnetization, which is ε times M0. T1 relaxes it "
            "from above toward the thermal level 1/ε, and after RF depletes "
            "it, it recovers only to 1/ε."
        )
        probe_form.addRow("Polarization", self.probe_polarization)
        self.probe_hp_enhancement = QDoubleSpinBox()
        self.probe_hp_enhancement.setRange(1.0, 1e9)
        self.probe_hp_enhancement.setDecimals(1)
        self.probe_hp_enhancement.setValue(10000.0)
        self.probe_hp_enhancement.setPrefix("ε = ")
        self.probe_hp_enhancement.setToolTip(
            "Polarization enhancement ε of the hyperpolarized magnetization over "
            "thermal equilibrium at this field. Normalized Mz relaxes toward the "
            "thermal level 1/ε. Used only with hyperpolarized polarization."
        )
        probe_form.addRow("HP enhancement", self.probe_hp_enhancement)
        self.probe_ideal_spoiling = QCheckBox("Apply declared ideal spoilers")
        self.probe_ideal_spoiling.setChecked(True)
        self.probe_ideal_spoiling.setToolTip(
            "Set Mxy to zero at the sequence's IdealSpoilerEndTimes. When off, "
            "spoiler gradients only change each probe spin's phase, so a single "
            "position cannot be spoiled."
        )
        probe_form.addRow("Spoiling", self.probe_ideal_spoiling)
        self.probe_time_points = QSpinBox()
        self.probe_time_points.setRange(2, 20000)
        self.probe_time_points.setValue(512)
        probe_form.addRow("Time samples", self.probe_time_points)
        self.probe_time_sampling = QComboBox()
        self.probe_time_sampling.addItems(["RF pulse ends", "Uniform timeline"])
        self.probe_time_sampling.setToolTip(
            "RF pulse ends shows the response after each individual RF pulse; "
            "uniform sampling is intended for continuous playback. Every "
            "simulation step is stored independently and remains available in "
            "the playback mode selector."
        )
        self.probe_time_sampling.currentIndexChanged.connect(
            lambda index: self.probe_time_points.setEnabled(index == 1)
        )
        self.probe_time_points.setEnabled(False)
        probe_form.addRow("Time sampling", self.probe_time_sampling)
        self.probe_max_positions = QSpinBox()
        self.probe_max_positions.setRange(1, 200000)
        self.probe_max_positions.setValue(8192)
        self.probe_max_positions.setToolTip(
            "Maximum active phantom positions used by a geometry probe"
        )
        probe_form.addRow("Max geometry positions", self.probe_max_positions)

        # Probe buttons
        probe_buttons = QWidget()
        probe_button_layout = QGridLayout(probe_buttons)
        probe_button_layout.setContentsMargins(0, 0, 0, 0)
        for column in range(2):
            probe_button_layout.setColumnStretch(column, 1)
        self.probe_button_layout = probe_button_layout
        self.run_probe_button = QPushButton("Spectral Probe")
        self.run_probe_button.clicked.connect(self._run_spectral_probe)
        self.run_geometry_probe_button = QPushButton("Geometry Probe")
        self.run_geometry_probe_button.clicked.connect(self._run_geometry_probe)
        probe_button_layout.addWidget(self.run_probe_button, 0, 0)
        probe_button_layout.addWidget(self.run_geometry_probe_button, 0, 1)
        # probe_form.addRow(probe_buttons)
        self.probe_status = QLabel("No spin probe result")
        self.probe_status.setWordWrap(True)
        probe_form.addRow(self.probe_status)
        self.probe_stale_warning = QLabel(
            "⚠ The sequence parameters changed after this probe ran. The "
            "displayed result no longer reflects the current parameters; "
            "run the probe again to update it."
        )
        self.probe_stale_warning.setWordWrap(True)
        set_tone(self.probe_stale_warning, "warning", "font-weight: bold;")
        self.probe_stale_warning.setVisible(False)
        probe_form.addRow(self.probe_stale_warning)
        probe_group_layout.addWidget(self.probe_controls)
        self.probe_controls.setVisible(True)
        self.probe_group.setVisible(False)
        controls_layout.addWidget(self.probe_group)
        controls_layout.addStretch()
        self._fold_advanced_rows()

        run_panel = QGroupBox("Run")
        run_panel_layout = QVBoxLayout(run_panel)
        self.open_parameter_loop_button = QPushButton("Param. Loop")
        self.open_parameter_loop_button.setObjectName("open_sequence_parameter_loop")
        self.open_parameter_loop_button.setToolTip(
            "Open the Parameter Loop tab to configure and run a sequence parameter loop"
        )
        self.open_parameter_loop_button.clicked.connect(
            self.parameter_loop_requested.emit
        )
        self.run_button = QPushButton("Run Simulation")
        self.run_button.setToolTip(
            "Run the sequence simulation ("
            + QKeySequence("Ctrl+R").toString(QKeySequence.NativeText)
            + ")"
        )
        self.run_button.clicked.connect(self._run)
        probe_button_layout.addWidget(self.open_parameter_loop_button, 1, 0)
        probe_button_layout.addWidget(self.run_button, 1, 1)
        run_panel_layout.addWidget(probe_buttons)
        # Native platform styles barely mark disabled buttons; the theme
        # greys out buttons with this property.
        for button in (
            self.run_probe_button,
            self.run_geometry_probe_button,
            self.open_parameter_loop_button,
            self.run_button,
        ):
            button.setProperty("dimWhenDisabled", True)

        # The loop editor is hosted by the main window in a dedicated tab. It
        # remains owned here so the loop logic and discovered controls stay
        # sequence-agnostic and can also be exercised without the main window.
        self.parameter_loop_group = QGroupBox("Parameter loop", self)
        self.parameter_loop_group.setMaximumWidth(680)
        parameter_loop_form = _left_aligned_form(self.parameter_loop_group)
        self.parameter_loop_category = QComboBox()
        self.parameter_loop_category.setObjectName("sequence_parameter_loop_category")
        self.parameter_loop_category.addItem("Sequence parameters", "sequence")
        self.parameter_loop_category.addItem("Phantom parameters", "phantom")
        self.parameter_loop_category.addItem("Spin probe parameters", "probe")
        self.parameter_loop_category.setToolTip(
            "Sequence parameters change the generated sequence or the simulation "
            "settings; the phantom stays fixed.\n"
            "Phantom parameters change the simulated object; the sequence stays "
            "fixed. Designed and mouse phantoms are rebuilt from their designer "
            "settings for every value (e.g. circulation delay, kPL, T1); other "
            "phantoms vary their T1/T2 values.\n"
            "Spin probe parameters change the spin probe configuration (T1, T2, "
            "initial Mz, position, frequencies); the sequence stays fixed.\n"
            "With Spin probe selected as the object, every loop value runs a "
            "spin probe instead of a sequence simulation."
        )
        self.parameter_loop_category.currentIndexChanged.connect(
            self._refresh_parameter_loop_parameters
        )
        parameter_loop_form.addRow("Loop over", self.parameter_loop_category)
        self.parameter_loop_parameter = QComboBox()
        self.parameter_loop_parameter.setObjectName("sequence_parameter_loop_parameter")
        self.parameter_loop_parameter.currentIndexChanged.connect(
            self._parameter_loop_parameter_changed
        )
        parameter_loop_form.addRow("Parameter", self.parameter_loop_parameter)
        self.parameter_loop_probe_mode = QComboBox()
        self.parameter_loop_probe_mode.setObjectName(
            "sequence_parameter_loop_probe_mode"
        )
        self.parameter_loop_probe_mode.addItem("Spectral probe", "spectral")
        self.parameter_loop_probe_mode.addItem("Geometry probe", "geometry")
        self.parameter_loop_probe_mode.setToolTip(
            "Probe run for every loop value while Spin probe is the simulated object"
        )
        parameter_loop_form.addRow("Probe run", self.parameter_loop_probe_mode)
        self.parameter_loop_parameter_info = QLabel()
        self.parameter_loop_parameter_info.setObjectName(
            "sequence_parameter_loop_parameter_info"
        )
        self.parameter_loop_parameter_info.setWordWrap(True)
        parameter_loop_form.addRow(self.parameter_loop_parameter_info)

        self.parameter_loop_input_mode = QComboBox()
        self.parameter_loop_input_mode.setObjectName(
            "sequence_parameter_loop_input_mode"
        )
        self.parameter_loop_input_mode.addItem("Formula", "formula")
        self.parameter_loop_input_mode.addItem("Manual values", "manual")
        parameter_loop_form.addRow("Values from", self.parameter_loop_input_mode)

        self.parameter_loop_manual_values = QLineEdit()
        self.parameter_loop_manual_values.setObjectName(
            "sequence_parameter_loop_manual_values"
        )
        self.parameter_loop_manual_values.setPlaceholderText("0.5, 1, 1.5")
        self.parameter_loop_manual_values.setToolTip(
            "Enter comma-separated numbers in simulation order. "
            "Use a dot for decimals; scientific notation such as 1e-3 is supported. "
            f"At most {MAX_PARAMETER_LOOP_POINTS} values."
        )
        parameter_loop_form.addRow("Manual values", self.parameter_loop_manual_values)

        self.parameter_loop_formula = QLineEdit("x")
        self.parameter_loop_formula.setObjectName("sequence_parameter_loop_formula")
        self.parameter_loop_formula.setToolTip(
            "Apply this formula to x = linspace(start, end, number of points). "
            "Examples: x, x^2, sin(x), exp(x), or y = x^2. "
            "Trigonometric functions use radians; pi and e are available."
        )
        parameter_loop_form.addRow("Formula y =", self.parameter_loop_formula)

        parameter_range = QWidget()
        parameter_range_layout = QHBoxLayout(parameter_range)
        parameter_range_layout.setContentsMargins(0, 0, 0, 0)
        self.parameter_loop_start = QDoubleSpinBox()
        self.parameter_loop_start.setObjectName("sequence_parameter_loop_start")
        self.parameter_loop_stop = QDoubleSpinBox()
        self.parameter_loop_stop.setObjectName("sequence_parameter_loop_stop")
        for control in (self.parameter_loop_start, self.parameter_loop_stop):
            control.setDecimals(8)
            control.setRange(-1e12, 1e12)
            control.setToolTip("Endpoint of the evenly spaced x values")
        parameter_range_layout.addWidget(QLabel("Start"))
        parameter_range_layout.addWidget(self.parameter_loop_start, 1)
        parameter_range_layout.addWidget(QLabel("End"))
        parameter_range_layout.addWidget(self.parameter_loop_stop, 1)
        parameter_loop_form.addRow("x range", parameter_range)

        self.parameter_loop_steps = QSpinBox()
        self.parameter_loop_steps.setObjectName("sequence_parameter_loop_steps")
        self.parameter_loop_steps.setRange(1, MAX_PARAMETER_LOOP_POINTS)
        self.parameter_loop_steps.setValue(5)
        self.parameter_loop_steps.setToolTip(
            "Number of evenly spaced x points and simulations, including "
            "both endpoints when there is more than one point"
        )
        parameter_loop_form.addRow("Number of points", self.parameter_loop_steps)

        self.parameter_loop_help = QLabel()
        self.parameter_loop_help.setWordWrap(True)
        parameter_loop_form.addRow(self.parameter_loop_help)
        self.parameter_loop_preview = QLabel()
        self.parameter_loop_preview.setWordWrap(True)
        self.parameter_loop_preview.setTextFormat(Qt.PlainText)
        parameter_loop_form.addRow("Values", self.parameter_loop_preview)
        self.parameter_loop_plot = pg.PlotWidget(self)
        self.parameter_loop_plot.setObjectName("sequence_parameter_loop_plot")
        self.parameter_loop_plot.setFixedHeight(220)
        self.parameter_loop_plot.setLabel("bottom", "Index")
        self.parameter_loop_plot.setLabel("left", "Parameter value")
        for axis in ("left", "bottom"):
            self.parameter_loop_plot.getAxis(axis).enableAutoSIPrefix(False)
        self.parameter_loop_plot.showGrid(x=True, y=True, alpha=0.15)
        self.parameter_loop_plot.setMouseEnabled(x=False, y=False)
        self.parameter_loop_plot.setMenuEnabled(False)
        self.parameter_loop_plot.hideButtons()
        self.parameter_loop_plot_curve = self.parameter_loop_plot.plot(
            pen=pg.mkPen("#47a8f5", width=2),
            symbol="o",
            symbolSize=5,
            symbolBrush="#47a8f5",
            symbolPen=None,
        )
        self.parameter_loop_plot.hide()
        self.parameter_loop_formula.textChanged.connect(
            self._update_parameter_loop_preview
        )
        self.parameter_loop_manual_values.textChanged.connect(
            self._update_parameter_loop_preview
        )
        self.parameter_loop_input_mode.currentIndexChanged.connect(
            self._update_parameter_loop_input_controls
        )
        for control in (
            self.parameter_loop_start,
            self.parameter_loop_stop,
            self.parameter_loop_steps,
        ):
            control.valueChanged.connect(self._update_parameter_loop_preview)

        self.parameter_loop_output_mode = QComboBox()
        self.parameter_loop_output_mode.setObjectName(
            "sequence_parameter_loop_output_mode"
        )
        self.parameter_loop_output_mode.addItem("Keep in memory", "memory")
        self.parameter_loop_output_mode.addItem("Save to folder (limit RAM)", "disk")
        parameter_loop_form.addRow("Results", self.parameter_loop_output_mode)
        output_folder = QWidget()
        output_folder_layout = QHBoxLayout(output_folder)
        output_folder_layout.setContentsMargins(0, 0, 0, 0)
        self.parameter_loop_output_directory = QLineEdit()
        self.parameter_loop_output_directory.setObjectName(
            "sequence_parameter_loop_output_directory"
        )
        self.parameter_loop_output_directory.setPlaceholderText("Select output folder")
        self.parameter_loop_output_directory.setToolTip(
            "Save every completed loop run as a separate Bloch project in this folder. "
            "Previous loop results are released from RAM; reopen them from disk."
        )
        output_folder_layout.addWidget(self.parameter_loop_output_directory, 1)
        self.parameter_loop_output_browse = QPushButton("Browse…")
        self.parameter_loop_output_browse.clicked.connect(
            self._browse_parameter_loop_output_directory
        )
        output_folder_layout.addWidget(self.parameter_loop_output_browse)
        parameter_loop_form.addRow("Output folder", output_folder)
        self.parameter_loop_export_naming = ProjectExportNamingWidget(
            object_prefix="sequence_parameter_loop_export"
        )
        self._update_parameter_loop_naming_preview()
        parameter_loop_form.addRow(self.parameter_loop_export_naming)
        self.parameter_loop_write_notebook = QCheckBox(
            "Write example notebook (load_simulations.ipynb)"
        )
        self.parameter_loop_write_notebook.setObjectName(
            "sequence_parameter_loop_write_notebook"
        )
        self.parameter_loop_write_notebook.setToolTip(
            "Save a Jupyter notebook next to the projects that shows how to load "
            "them and access the sequence, phantom, results and loop parameters."
        )
        parameter_loop_form.addRow(self.parameter_loop_write_notebook)
        self.parameter_loop_output_directory.textChanged.connect(
            self._update_parameter_loop_naming_preview
        )
        self.parameter_loop_storage_help = QLabel()
        self.parameter_loop_storage_help.setWordWrap(True)
        parameter_loop_form.addRow(self.parameter_loop_storage_help)
        self.parameter_loop_output_mode.currentIndexChanged.connect(
            self._update_parameter_loop_input_controls
        )

        self.parameter_loop_button = QPushButton("Run parameter loop")
        self.parameter_loop_button.setObjectName("run_sequence_parameter_loop")
        self.parameter_loop_button.setProperty("dimWhenDisabled", True)
        self.parameter_loop_button.clicked.connect(self._start_parameter_loop)
        parameter_loop_form.addRow(self.parameter_loop_button)
        self._update_parameter_loop_input_controls()
        self.parameter_loop_group.hide()

        self.cancel_button = QPushButton("Cancel")
        self.cancel_button.setEnabled(False)
        self.cancel_button.clicked.connect(self._cancel_active_run)
        self.cancel_probe_button = self.cancel_button
        self.progress = QProgressBar()
        self.progress.setRange(0, 100)
        self.progress.setValue(0)
        self.progress.setTextVisible(True)
        self.progress.setFormat("Not started")
        self.progress_accent = ProgressAccent(self.progress, self._color_accents)
        # Parameter loops add a second bar for the whole loop.
        self.loop_progress = QProgressBar()
        self.loop_progress.setTextVisible(True)
        self.loop_progress.hide()
        self.loop_progress_accent = ProgressAccent(
            self.loop_progress, self._color_accents
        )
        self.set_color_accents(self._color_accents)
        run_panel_layout.addWidget(self.progress)
        run_panel_layout.addWidget(self.loop_progress)
        self.export_button = QPushButton("Export results…")
        self.export_button.setEnabled(False)
        self.export_button.clicked.connect(self._export_results)
        self.open_result_button = QPushButton("Open result…")
        self.open_result_button.setToolTip(
            "Open an exported sequence result (.nc) in the Reconstruction "
            "Explorer, or an exported spin probe (.nc or .npz) in the Spin "
            "Probe tab"
        )
        self.open_result_button.clicked.connect(self._open_reconstruction_result)
        export_cancel_row = QHBoxLayout()
        self.export_cancel_layout = export_cancel_row
        export_cancel_row.addWidget(self.export_button, 1)
        export_cancel_row.addWidget(self.open_result_button, 1)
        export_cancel_row.addWidget(self.cancel_button, 1)
        run_panel_layout.addLayout(export_cancel_row)
        self.status = QLabel("Ready")
        self.status.setTextFormat(Qt.PlainText)
        self.status.setWordWrap(True)
        run_panel_layout.addWidget(self.status)
        self._sequence_run_widgets = (
            self.run_button,
            self.open_parameter_loop_button,
            self.progress,
            self.export_button,
            self.status,
        )
        control_column_layout.addWidget(run_panel)

        self.read_matrix.valueChanged.connect(self._acquisition_changed)
        self.phase_matrix.valueChanged.connect(self._acquisition_changed)
        self.epi_readout_trajectory.currentIndexChanged.connect(
            self._readout_trajectory_changed
        )
        # Typed values are applied on Enter / focus loss instead of per keystroke,
        # so the timing resolver never sees a half-typed number such as the "3"
        # of "3000".
        for control in (
            self.sampling_bandwidth_khz,
            self.epi_echo_time_ms,
            self.epi_repetition_time_ms,
            self.flash_sampling_bandwidth_khz,
            self.flash_echo_time_ms,
            self.flash_repetition_time_ms,
            self.flash_acquisition_interval_ms,
            self.epsi_sampling_bandwidth_khz,
            self.epsi_echo_spacing_ms,
            self.epsi_echo_time_ms,
            self.epsi_repetition_time_ms,
            self.epsi_acquisition_interval_ms,
        ):
            control.setKeyboardTracking(False)
        self.epi_read_fov_mm.valueChanged.connect(self._acquisition_changed)
        self.epi_phase_fov_mm.valueChanged.connect(self._acquisition_changed)
        self.sampling_bandwidth_khz.valueChanged.connect(self._acquisition_changed)
        self.epi_flip_angle_deg.valueChanged.connect(self._acquisition_changed)
        self.epi_vfa_final_flip_angle_deg.valueChanged.connect(
            self._acquisition_changed
        )
        self.epi_variable_flip_angle.toggled.connect(self._acquisition_changed)
        self.epi_use_ernst_angle.toggled.connect(self._acquisition_changed)
        self.epi_rf_spoiling.toggled.connect(self._acquisition_changed)
        self.epi_rf_spoiling_increment_deg.valueChanged.connect(
            self._acquisition_changed
        )
        self.epi_slice_count.valueChanged.connect(self._acquisition_changed)
        self.epi_repetitions.valueChanged.connect(self._acquisition_changed)
        self.epi_repetition_time_ms.valueChanged.connect(self._acquisition_changed)
        self.epi_echo_time_ms.valueChanged.connect(self._acquisition_changed)
        self.epi_slice_thickness_mm.valueChanged.connect(self._acquisition_changed)
        self.epi_slice_gap_mm.valueChanged.connect(self._acquisition_changed)
        self.epi_slice_offset_mm.valueChanged.connect(self._acquisition_changed)
        self.epi_read_offset_mm.valueChanged.connect(self._acquisition_changed)
        self.epi_phase_offset_mm.valueChanged.connect(self._acquisition_changed)
        self._connect_two_dimensional_orientation_controls(
            self.epi_slice_orientation,
            self.epi_read_gradient_axis,
            self.epi_phase_gradient_axis,
            self.epi_slice_gradient_axis,
            self._acquisition_changed,
        )
        self.epi_spiral_turns.valueChanged.connect(self._acquisition_changed)
        self.epi_spoil_after_slice.toggled.connect(self._acquisition_changed)
        self.epi_spoiler_cycles_per_slice.valueChanged.connect(
            self._acquisition_changed
        )
        self.epi_spoiler_cycles_per_voxel.valueChanged.connect(
            self._acquisition_changed
        )
        self.epi_spoiler_duration_ms.valueChanged.connect(self._acquisition_changed)
        self.epi_spoil_after_slice.toggled.connect(
            self.epi_spoiler_cycles_per_slice.setEnabled
        )
        self.epi_spoil_after_slice.toggled.connect(
            self.epi_spoiler_cycles_per_voxel.setEnabled
        )
        self.epi_spoil_after_slice.toggled.connect(
            self.epi_spoiler_duration_ms.setEnabled
        )
        for widget in (
            self.epsi_read_matrix,
            self.epsi_phase_matrix,
            self.epsi_read_fov_mm,
            self.epsi_phase_fov_mm,
            self.epsi_sampling_bandwidth_khz,
            self.epsi_echoes,
            self.epsi_echo_spacing_ms,
            self.epsi_echo_time_ms,
            self.epsi_flip_angle_deg,
            self.epsi_slice_count,
            self.epsi_slice_thickness_mm,
            self.epsi_slice_gap_mm,
            self.epsi_slice_offset_mm,
            self.epsi_read_offset_mm,
            self.epsi_phase_offset_mm,
            self.epsi_repetition_time_ms,
            self.epsi_repetitions,
            self.epsi_acquisition_interval_ms,
            self.epsi_rf_spoiling_increment_deg,
            self.epsi_spoiler_cycles_per_slice,
            self.epsi_spoiler_cycles_per_voxel,
            self.epsi_spoiler_duration_ms,
        ):
            widget.valueChanged.connect(self._epsi_mge_changed)
        self.epsi_readout_strategy.currentIndexChanged.connect(self._epsi_mge_changed)
        self.epsi_phase_encoding_order.currentIndexChanged.connect(
            self._epsi_mge_changed
        )
        self.epsi_rf_spoiling.toggled.connect(self._epsi_mge_changed)
        self.epsi_spoil_after_readout.toggled.connect(self._epsi_mge_changed)
        self.epsi_spoil_after_readout.toggled.connect(
            self.epsi_spoiler_cycles_per_slice.setEnabled
        )
        self.epsi_spoil_after_readout.toggled.connect(
            self.epsi_spoiler_cycles_per_voxel.setEnabled
        )
        self.epsi_spoil_after_readout.toggled.connect(
            self.epsi_spoiler_duration_ms.setEnabled
        )
        self._connect_two_dimensional_orientation_controls(
            self.epsi_slice_orientation,
            self.epsi_read_gradient_axis,
            self.epsi_phase_gradient_axis,
            self.epsi_slice_gradient_axis,
            self._epsi_mge_changed,
        )
        for widget in (
            self.csi_read_matrix,
            self.csi_phase_matrix,
            self.csi_read_fov_mm,
            self.csi_phase_fov_mm,
            self.csi_spectral_points,
            self.csi_bandwidth_hz,
            self.csi_flip_angle_deg,
            self.csi_vfa_final_flip_angle_deg,
            self.csi_rf_duration_ms,
            self.csi_rf_apodization,
            self.csi_rf_slr_sharpness,
            self.csi_slice_thickness_mm,
            self.csi_slice_offset_mm,
            self.csi_read_offset_mm,
            self.csi_phase_offset_mm,
            self.csi_echo_time_ms,
            self.csi_repetition_time_ms,
            self.csi_repetitions,
            self.csi_acquisition_interval_ms,
            self.csi_rf_spoiling_increment_deg,
            self.csi_spoiler_cycles_per_slice,
            self.csi_spoiler_cycles_per_voxel,
            self.csi_spoiler_duration_ms,
        ):
            widget.valueChanged.connect(self._csi_changed)
        self.csi_encoding_order.currentIndexChanged.connect(self._csi_changed)
        self.csi_encoding_inner_axis.currentIndexChanged.connect(self._csi_changed)
        self.csi_rf_pulse_type.currentIndexChanged.connect(self._csi_changed)
        self._connect_two_dimensional_orientation_controls(
            self.csi_slice_orientation,
            self.csi_read_gradient_axis,
            self.csi_phase_gradient_axis,
            self.csi_slice_gradient_axis,
            self._csi_changed,
        )
        self.csi_variable_flip_angle.toggled.connect(self._csi_changed)
        for widget in (
            self.ir_read_matrix,
            self.ir_phase_matrix,
            self.ir_read_fov_mm,
            self.ir_phase_fov_mm,
            self.ir_read_offset_mm,
            self.ir_phase_offset_mm,
            self.ir_sampling_bandwidth_khz,
            self.ir_flip_angle_deg,
            self.ir_slice_count,
            self.ir_slice_thickness_mm,
            self.ir_slice_gap_mm,
            self.ir_slice_offset_mm,
            self.ir_echo_time_ms,
            self.ir_line_repetition_time_ms,
            self.ir_repetition_time_ms,
            self.ir_repetitions,
            self.ir_rf_spoiling_increment_deg,
            self.ir_spoiler_cycles_per_slice,
            self.ir_spoiler_cycles_per_voxel,
            self.ir_spoiler_duration_ms,
        ):
            widget.valueChanged.connect(self._ir_changed)
        self.ir_readout.currentIndexChanged.connect(self._ir_readout_changed)
        self.ir_epi_readout_strategy.currentIndexChanged.connect(self._ir_changed)
        self.ir_slice_order.currentIndexChanged.connect(self._ir_changed)
        self.ir_phase_encoding_order.currentIndexChanged.connect(self._ir_changed)
        self.ir_rf_spoiling.toggled.connect(self._ir_changed)
        self._connect_two_dimensional_orientation_controls(
            self.ir_slice_orientation,
            self.ir_read_gradient_axis,
            self.ir_phase_gradient_axis,
            self.ir_slice_gradient_axis,
            self._ir_changed,
        )
        for widget in (
            self.rare_read_matrix,
            self.rare_phase_matrix,
            self.rare_read_fov_mm,
            self.rare_phase_fov_mm,
            self.rare_read_offset_mm,
            self.rare_phase_offset_mm,
            self.rare_sampling_bandwidth_khz,
            self.rare_echo_train_length,
            self.rare_echo_spacing_ms,
            self.rare_effective_echo,
            self.rare_flip_angle_deg,
            self.rare_refocusing_flip_angle_deg,
            self.rare_refocusing_duration_ms,
            self.rare_refocusing_tbw,
            self.rare_refocusing_apodization,
            self.rare_refocusing_thickness_factor,
            self.rare_crusher_cycles_per_slice,
            self.rare_crusher_duration_ms,
            self.rare_slice_count,
            self.rare_slice_thickness_mm,
            self.rare_slice_gap_mm,
            self.rare_slice_offset_mm,
            self.rare_repetition_time_ms,
            self.rare_repetitions,
            self.rare_dummy_shots,
            self.rare_spoiler_cycles_per_slice,
            self.rare_spoiler_cycles_per_voxel,
            self.rare_spoiler_duration_ms,
        ):
            widget.valueChanged.connect(self._rare_changed)
        for combo in (
            self.rare_phase_encoding_order,
            self.rare_refocusing_pulse_type,
            self.rare_slice_order,
        ):
            combo.currentIndexChanged.connect(self._rare_changed)
        self._connect_two_dimensional_orientation_controls(
            self.rare_slice_orientation,
            self.rare_read_gradient_axis,
            self.rare_phase_gradient_axis,
            self.rare_slice_gradient_axis,
            self._rare_changed,
        )
        self._connect_diffusion_perfusion_controls()
        self.csi_use_ernst_angle.toggled.connect(self._csi_changed)
        self.csi_rf_spoiling.toggled.connect(self._csi_changed)
        self.csi_spoil_after_readout.toggled.connect(self._csi_changed)
        self.csi_spoil_after_readout.toggled.connect(
            self.csi_spoiler_cycles_per_slice.setEnabled
        )
        self.csi_spoil_after_readout.toggled.connect(
            self.csi_spoiler_cycles_per_voxel.setEnabled
        )
        self.csi_spoil_after_readout.toggled.connect(
            self.csi_spoiler_duration_ms.setEnabled
        )
        for widget in (
            self.press_read_size_mm,
            self.press_phase_size_mm,
            self.press_slice_size_mm,
            self.press_read_offset_mm,
            self.press_phase_offset_mm,
            self.press_slice_offset_mm,
            self.press_spectral_points,
            self.press_bandwidth_hz,
            self.press_flip_angle_deg,
            self.press_refocusing_flip_angle_deg,
            self.press_refocusing_duration_ms,
            self.press_refocusing_tbw,
            self.press_refocusing_apodization,
            self.press_crusher_cycles_per_voxel,
            self.press_crusher_duration_ms,
            self.press_echo_time_ms,
            self.press_first_echo_time_ms,
            self.press_repetition_time_ms,
            self.press_repetitions,
            self.press_spoiler_cycles_per_voxel,
            self.press_spoiler_duration_ms,
        ):
            widget.valueChanged.connect(self._press_changed)
        self.press_refocusing_pulse_type.currentIndexChanged.connect(
            self._press_changed
        )
        self.press_spoil_after_readout.toggled.connect(self._press_changed)
        for widget in (
            self.slice_fid_thickness_mm,
            self.slice_fid_offset_mm,
            self.slice_fid_spectral_points,
            self.slice_fid_bandwidth_hz,
            self.slice_fid_flip_angle_deg,
            self.slice_fid_rephase_duration_ms,
            self.slice_fid_acquisition_delay_ms,
            self.slice_fid_repetition_time_ms,
            self.slice_fid_repetitions,
            self.slice_fid_spoiler_cycles_per_slice,
            self.slice_fid_spoiler_duration_ms,
        ):
            widget.valueChanged.connect(self._slice_fid_changed)
        self.slice_fid_axis.currentTextChanged.connect(self._slice_fid_changed)
        self.slice_fid_spoil_after_readout.toggled.connect(self._slice_fid_changed)
        self._connect_three_dimensional_orientation_controls(
            self.press_read_gradient_axis,
            self.press_phase_gradient_axis,
            self.press_partition_gradient_axis,
            self._press_changed,
        )
        for widget in (
            self.flash_read_matrix,
            self.flash_phase_matrix,
            self.flash_read_fov_mm,
            self.flash_phase_fov_mm,
            self.flash_sampling_bandwidth_khz,
            self.flash_flip_angle_deg,
            self.flash_rf_duration_ms,
            self.flash_rf_apodization,
            self.flash_rf_slr_sharpness,
            self.flash_slice_count,
            self.flash_slice_thickness_mm,
            self.flash_slice_gap_mm,
            self.flash_slice_offset_mm,
            self.flash_read_offset_mm,
            self.flash_phase_offset_mm,
            self.flash_echo_time_ms,
            self.flash_repetition_time_ms,
            self.flash_repetitions,
            self.flash_acquisition_interval_ms,
            self.flash_rf_spoiling_increment_deg,
            self.flash_spoiler_cycles_per_slice,
            self.flash_spoiler_cycles_per_voxel,
            self.flash_spoiler_duration_ms,
        ):
            widget.valueChanged.connect(self._flash_changed)
        self.flash_use_ernst_angle.toggled.connect(self._flash_changed)
        self.flash_rf_spoiling.toggled.connect(self._flash_changed)
        self.flash_auto_spoiler.toggled.connect(self._flash_auto_spoiler_toggled)
        self.flash_apply_recommended_grid.clicked.connect(
            self._apply_flash_recommended_spin_grid
        )
        self.spoiling_apply_recommended_grid.clicked.connect(
            self._apply_current_recommended_spin_grid
        )
        self.flash_rf_pulse_type.currentIndexChanged.connect(self._flash_changed)
        self.flash_phase_encoding_order.currentIndexChanged.connect(self._flash_changed)
        self._connect_two_dimensional_orientation_controls(
            self.flash_slice_orientation,
            self.flash_read_gradient_axis,
            self.flash_phase_gradient_axis,
            self.flash_slice_gradient_axis,
            self._flash_changed,
        )
        for widget in (
            self.bssfp_read_matrix,
            self.bssfp_phase_matrix,
            self.bssfp_partition_matrix,
            self.bssfp_read_fov_mm,
            self.bssfp_phase_fov_mm,
            self.bssfp_partition_fov_mm,
            self.bssfp_read_offset_mm,
            self.bssfp_phase_offset_mm,
            self.bssfp_bandwidth_khz,
            self.bssfp_flip_angle_deg,
            self.bssfp_rf_duration_ms,
            self.bssfp_repetition_time_ms,
            self.bssfp_phase_start_deg,
            self.bssfp_phase_increment_deg,
            self.bssfp_alpha_half_phase_deg,
            self.bssfp_alpha_half_tr_ratio,
            self.bssfp_alpha_half_flip_ratio,
            self.bssfp_alpha_half_center_spacing_ms,
            self.bssfp_alpha_half_flip_angle_deg,
            self.bssfp_dummy_repetitions,
            self.bssfp_repetitions,
            self.bssfp_acquisition_interval_ms,
        ):
            widget.valueChanged.connect(self._bssfp_changed)
        self.bssfp_alpha_half.toggled.connect(self._bssfp_changed)
        self.bssfp_phase_encoding_order.currentIndexChanged.connect(self._bssfp_changed)
        self.bssfp_phase_encoding_inner_axis.currentIndexChanged.connect(
            self._bssfp_changed
        )
        self.bssfp_alpha_half_use_ratios.toggled.connect(self._bssfp_changed)
        for widget in (
            self.ss_bssfp_read_matrix,
            self.ss_bssfp_phase_matrix,
            self.ss_bssfp_partition_matrix,
            self.ss_bssfp_read_fov_mm,
            self.ss_bssfp_phase_fov_mm,
            self.ss_bssfp_partition_fov_mm,
            self.ss_bssfp_read_offset_mm,
            self.ss_bssfp_phase_offset_mm,
            self.ss_bssfp_rf_duration_ms,
            self.ss_bssfp_rf_sinc_lobes,
            self.ss_bssfp_rf_slr_sharpness,
            self.ss_bssfp_bandwidth_khz,
            self.ss_bssfp_repetition_time_ms,
            self.ss_bssfp_phase_start_deg,
            self.ss_bssfp_phase_increment_deg,
            self.ss_bssfp_dummy_repetitions,
            self.ss_bssfp_repetitions,
            self.ss_bssfp_acquisition_interval_ms,
            self.ss_bssfp_alpha_half_tr_ratio,
            self.ss_bssfp_alpha_half_flip_ratio,
            self.ss_bssfp_alpha_half_spacing_ms,
            self.ss_bssfp_spoiler_cycles,
            self.ss_bssfp_spoiler_cycles_per_voxel,
            self.ss_bssfp_spoiler_duration_ms,
        ):
            widget.valueChanged.connect(self._ss_bssfp_changed)
        for widget in (
            self.ss_bssfp_target_names,
            self.ss_bssfp_target_offsets_hz,
            self.ss_bssfp_receiver_offsets_hz,
            self.ss_bssfp_flip_angles_deg,
            self.ss_bssfp_alpha_half_flip_angles_deg,
        ):
            widget.editingFinished.connect(self._ss_bssfp_changed)
            widget.textChanged.connect(self._sync_ss_bssfp_target_table_from_text)
        self.ss_bssfp_target_table.changed.connect(self._ss_bssfp_target_table_changed)
        self.ss_bssfp_rf_pulse_type.currentIndexChanged.connect(self._ss_bssfp_changed)
        self.ss_bssfp_alpha_half.toggled.connect(self._ss_bssfp_changed)
        self.ss_bssfp_phase_encoding_order.currentIndexChanged.connect(
            self._ss_bssfp_changed
        )
        self.ss_bssfp_phase_encoding_inner_axis.currentIndexChanged.connect(
            self._ss_bssfp_changed
        )
        self.ss_bssfp_alpha_half_use_ratios.toggled.connect(self._ss_bssfp_changed)
        for widget in (
            self.radial_me_fov_mm,
            self.radial_me_read_offset_mm,
            self.radial_me_phase_offset_mm,
            self.radial_me_base_resolution,
            self.radial_me_readout_oversampling,
            self.radial_me_spokes,
            self.radial_me_measurements,
            self.radial_me_acquisition_interval_ms,
            self.radial_me_echoes,
            self.radial_me_echo_spacing_ms,
            self.radial_me_pixel_bandwidth_hz,
            self.radial_me_flip_angle_deg,
            self.radial_me_rf_duration_ms,
            self.radial_me_repetition_time_ms,
            self.radial_me_phase_start_deg,
            self.radial_me_phase_increment_deg,
            self.radial_me_alpha_half_tr_ratio,
            self.radial_me_alpha_half_flip_ratio,
            self.radial_me_alpha_half_center_spacing_ms,
            self.radial_me_alpha_half_flip_angle_deg,
            self.radial_me_prephaser_duration_ms,
            self.radial_me_rotation_deg,
        ):
            widget.valueChanged.connect(self._radial_me_bssfp_changed)
        self.radial_me_alpha_half.toggled.connect(self._radial_me_bssfp_changed)
        self.radial_me_alpha_half_use_ratios.toggled.connect(
            self._radial_me_bssfp_changed
        )
        self.radial_me_tip_back.toggled.connect(self._radial_me_bssfp_changed)
        for widget in (
            self.me_bssfp_read_matrix,
            self.me_bssfp_phase_matrix,
            self.me_bssfp_partition_matrix,
            self.me_bssfp_read_fov_mm,
            self.me_bssfp_phase_fov_mm,
            self.me_bssfp_partition_fov_mm,
            self.me_bssfp_read_offset_mm,
            self.me_bssfp_phase_offset_mm,
            self.me_bssfp_echoes,
            self.me_bssfp_echo_spacing_ms,
            self.me_bssfp_bandwidth_khz,
            self.me_bssfp_flip_angle_deg,
            self.me_bssfp_rf_duration_ms,
            self.me_bssfp_rf_offset_hz,
            self.me_bssfp_receiver_offset_hz,
            self.me_bssfp_encoding_duration_ms,
            self.me_bssfp_repetition_time_ms,
            self.me_bssfp_phase_start_deg,
            self.me_bssfp_phase_increment_deg,
            self.me_bssfp_alpha_half_tr_ratio,
            self.me_bssfp_alpha_half_flip_ratio,
            self.me_bssfp_alpha_half_center_spacing_ms,
            self.me_bssfp_alpha_half_flip_angle_deg,
            self.me_bssfp_dummy_repetitions,
            self.me_bssfp_repetitions,
            self.me_bssfp_acquisition_interval_ms,
        ):
            widget.valueChanged.connect(self._me_bssfp_changed)
        self.me_bssfp_readout_strategy.currentIndexChanged.connect(
            self._me_bssfp_changed
        )
        self.me_bssfp_rf_pulse_type.currentIndexChanged.connect(self._me_bssfp_changed)
        self.me_bssfp_alpha_half.toggled.connect(self._me_bssfp_changed)
        self.me_bssfp_phase_encoding_order.currentIndexChanged.connect(
            self._me_bssfp_changed
        )
        self.me_bssfp_phase_encoding_inner_axis.currentIndexChanged.connect(
            self._me_bssfp_changed
        )
        self.me_bssfp_alpha_half_use_ratios.toggled.connect(self._me_bssfp_changed)
        self._connect_three_dimensional_orientation_controls(
            self.bssfp_read_gradient_axis,
            self.bssfp_phase_gradient_axis,
            self.bssfp_partition_gradient_axis,
            self._bssfp_changed,
        )
        self._connect_three_dimensional_orientation_controls(
            self.ss_bssfp_read_gradient_axis,
            self.ss_bssfp_phase_gradient_axis,
            self.ss_bssfp_partition_gradient_axis,
            self._ss_bssfp_changed,
        )
        self._connect_three_dimensional_orientation_controls(
            self.radial_me_read_gradient_axis,
            self.radial_me_phase_gradient_axis,
            self.radial_me_partition_gradient_axis,
            self._radial_me_bssfp_changed,
        )
        self._connect_three_dimensional_orientation_controls(
            self.me_bssfp_read_gradient_axis,
            self.me_bssfp_phase_gradient_axis,
            self.me_bssfp_partition_gradient_axis,
            self._me_bssfp_changed,
        )
        for prefix, callback in (
            ("fid", self._fid_changed),
            ("epi", self._acquisition_changed),
            ("epsi", self._epsi_mge_changed),
            ("csi", self._csi_changed),
            ("flash", self._flash_changed),
            ("bssfp", self._bssfp_changed),
            ("ss_bssfp", self._ss_bssfp_changed),
            ("radial_me", self._radial_me_bssfp_changed),
            ("me_bssfp", self._me_bssfp_changed),
            ("slice_selection", self._slice_selection_changed),
            ("press", self._press_changed),
            ("ir", self._ir_changed),
            ("rare", self._rare_changed),
            ("slice_fid", self._slice_fid_changed),
        ):
            self._connect_shared_rf_controls(prefix, callback)
        for control in (
            self.fid_flip_angle_deg,
            self.fid_rf_phase_deg,
            self.fid_points,
            self.fid_bandwidth_khz,
            self.fid_adc_delay_ms,
            self.fid_receiver_offset_hz,
            self.fid_repetitions,
            self.fid_repetition_time_ms,
        ):
            control.valueChanged.connect(self._fid_changed)
        for control in (
            self.slice_selection_flip_angle_deg,
            self.slice_selection_rf_phase_deg,
            self.slice_selection_thickness_mm,
            self.slice_selection_offset_mm,
            self.slice_selection_rephase_duration_ms,
        ):
            control.valueChanged.connect(self._slice_selection_changed)
        self.slice_selection_axis.currentTextChanged.connect(
            self._slice_selection_changed
        )
        self.slice_selection_rephase.toggled.connect(self._slice_selection_changed)
        self.slice_selection_gradient_enabled.toggled.connect(
            self._slice_selection_changed
        )
        self.fov_mm.valueChanged.connect(self._acquisition_changed)
        self.fov_z_mm.valueChanged.connect(self._acquisition_changed)
        self.t1_ms.valueChanged.connect(self._phantom_relaxation_changed)
        self.probe_t1_ms.valueChanged.connect(self._phantom_relaxation_changed)
        self.object_type.currentIndexChanged.connect(self._phantom_relaxation_changed)
        self.object_type.currentIndexChanged.connect(
            self._update_simulation_object_table
        )
        for widget in self._built_in_object_widgets[1:]:
            widget.valueChanged.connect(self._update_simulation_object_table)
        for widget in (
            self.matrix_size,
            self.z_matrix_size,
            self.fov_mm,
            self.fov_z_mm,
        ):
            widget.valueChanged.connect(self._update_spoiling_quality)
        for widget in (
            self.probe_points,
            self.probe_ppm_min,
            self.probe_ppm_max,
            self.probe_frequency_ppm,
            self.probe_position_x_mm,
            self.probe_position_y_mm,
            self.probe_position_z_mm,
            self.probe_t1_ms,
            self.probe_t2_ms,
        ):
            widget.valueChanged.connect(self._update_simulation_object_table)
        self.probe_frequency_units.currentIndexChanged.connect(
            self._update_simulation_object_table
        )
        self.probe_polarization.currentIndexChanged.connect(
            self._update_simulation_object_table
        )
        self.probe_hp_enhancement.valueChanged.connect(
            self._update_simulation_object_table
        )
        self.probe_ideal_spoiling.toggled.connect(self._update_simulation_object_table)
        self._update_bandwidth_labels()
        self._update_epsi_mge_labels()
        self._update_csi_labels()
        self._update_flash_labels()
        self._update_bssfp_labels()
        self._update_ss_bssfp_labels()
        self._update_radial_me_bssfp_labels()
        self._update_me_bssfp_labels()
        self._update_press_labels()
        self._update_ir_labels()
        self._update_slice_fid_labels()
        self._object_source_changed()
        self._refresh_parameter_loop_parameters()

        viewer_column = QWidget()
        viewer_column_layout = QVBoxLayout(viewer_column)
        viewer_column_layout.setContentsMargins(0, 0, 0, 0)
        view_mode_row = QHBoxLayout()
        self.split_view_checkbox = QCheckBox("Split view")
        self.split_view_checkbox.setEnabled(False)
        self.split_view_checkbox.setToolTip(
            "Show image or k-space beside the selected voxel FID or spectrum"
        )
        self.split_view_checkbox.toggled.connect(self._toggle_split_view)
        view_mode_row.addWidget(self.split_view_checkbox)
        view_mode_row.addWidget(QLabel("Left"))
        self.split_image_source = QComboBox()
        self.split_image_source.addItems(["Reconstruction", "K-space"])
        self.split_image_source.setEnabled(False)
        self.split_image_source.currentIndexChanged.connect(self._refresh_split_view)
        view_mode_row.addWidget(self.split_image_source)
        view_mode_row.addWidget(QLabel("Right"))
        self.split_signal_source = QComboBox()
        self.split_signal_source.addItems(["Spectrum", "FID"])
        self.split_signal_source.setEnabled(False)
        self.split_signal_source.currentIndexChanged.connect(self._refresh_split_view)
        view_mode_row.addWidget(self.split_signal_source)
        view_mode_row.addSpacing(16)
        self.signal_adc_only_checkbox = QCheckBox("ADC samples only")
        self.signal_adc_only_checkbox.setObjectName("signal_adc_only")
        self.signal_adc_only_checkbox.setToolTip(
            "Join the ADC events end to end so the plot shows only acquired "
            "samples, without the time between readouts. The time axis then "
            "counts acquisition time only; dotted lines mark event boundaries."
        )
        self.signal_adc_only_checkbox.toggled.connect(self._signal_adc_only_toggled)
        view_mode_row.addWidget(self.signal_adc_only_checkbox)
        view_mode_row.addStretch()
        self.signal_export_plot_button = make_export_button(
            self,
            lambda: self.view_stack.currentWidget(),
            "signal",
            object_name="signal_export_plot",
        )
        view_mode_row.addWidget(self.signal_export_plot_button)
        views = HeaderTabWidget()
        self.views = views
        install_tab_bar_wheel_scroll(views)
        # The sequence parameter column takes a large share of the window, so
        # each tab remembers its own choice: only the Geometry tab starts with
        # the column shown, the others offer this button to bring it back.
        self._sequence_settings_shown_by_tab = {}
        self.sequence_settings_toggle = QPushButton("Show sequence settings")
        self.sequence_settings_toggle.setObjectName("sequence_settings_toggle")
        self.sequence_settings_toggle.setCheckable(True)
        self.sequence_settings_toggle.setToolTip(
            "Show or hide the sequence parameter column next to the views"
        )
        self.sequence_settings_toggle.toggled.connect(
            self._explorer_sequence_settings_requested
        )
        # Hiding the toggle on the Explorer tab must not change the row height.
        toggle_policy = self.sequence_settings_toggle.sizePolicy()
        toggle_policy.setRetainSizeWhenHidden(True)
        self.sequence_settings_toggle.setSizePolicy(toggle_policy)
        views_header.addWidget(views.tabBar(), 1)
        views_header.addWidget(self.sequence_settings_toggle)
        views_font = views.tabBar().font()
        views_font.setBold(True)
        views.tabBar().setFont(views_font)
        viewer_column_layout.addWidget(views, 1)
        splitter.addWidget(viewer_column)
        splitter.setStretchFactor(0, 0)
        splitter.setStretchFactor(1, 1)

        timeline = QWidget()
        timeline_layout = QVBoxLayout(timeline)
        waveform_controls = QHBoxLayout()
        waveform_controls.addWidget(QLabel("Waveform units"))
        self.waveform_units = QComboBox()
        self.waveform_units.addItem("Physical (G, T/m)", "physical")
        self.waveform_units.addItem("Simulation (Hz, kHz/m)", "simulation")
        self.waveform_units.setToolTip(
            "Display RF as physical B1 in gauss and gradients in T/m, or show "
            "the canonical simulation frequency units"
        )
        self.waveform_units.currentIndexChanged.connect(self._waveform_units_changed)
        self.nucleus.currentTextChanged.connect(self._waveform_units_changed)
        self.field_strength_t.valueChanged.connect(self._frequency_reference_changed)
        self.nucleus.currentTextChanged.connect(self._sequence_nucleus_changed)
        self.sequence_reference_ppm.valueChanged.connect(
            self._frequency_reference_changed
        )
        waveform_controls.addWidget(self.waveform_units)
        self.waveform_nucleus_label = QLabel("Conversion: H1")
        waveform_controls.addWidget(self.waveform_nucleus_label)
        self.gradient_load_toggle = QCheckBox("Gradient load")
        self.gradient_load_toggle.setChecked(True)
        self.gradient_load_toggle.setToolTip(
            "Show a rough estimate of gradient amplitude and slew rate as a "
            "percentage of the scanner limits (Settings → Scanner)"
        )
        self.gradient_load_toggle.toggled.connect(self._gradient_load_toggled)
        waveform_controls.addWidget(self.gradient_load_toggle)
        waveform_controls.addStretch()
        self.sequence_export_plot_button = make_export_button(
            self,
            lambda: self.sequence_plot_area,
            "sequence_waveforms",
            object_name="sequence_export_plot",
        )
        waveform_controls.addWidget(self.sequence_export_plot_button)
        timeline_layout.addLayout(waveform_controls)
        self.waveform_value_summary = QLabel("No sequence waveforms")
        self.waveform_value_summary.setWordWrap(True)
        timeline_layout.addWidget(self.waveform_value_summary)
        self.sequence_timing_summary = QLabel("No sequence timing available")
        self.sequence_timing_summary.setObjectName("sequence_timing_summary")
        self.sequence_timing_summary.setWordWrap(True)
        self.sequence_timing_summary.setToolTip(
            "TE and TR declared by the current sequence, in milliseconds. "
            "Echo markers are placed relative to the RF excitation center; "
            "TR markers show repetition boundaries. Time per image is the "
            "start-to-start time of one complete image or volume, including "
            "all slices."
        )
        self.sequence_timing_summary.setVisible(self._sequence_timing_visible)
        timeline_layout.addWidget(self.sequence_timing_summary)
        self.rf_plot = pg.PlotWidget(title="RF magnitude and phase")
        self.rf_plot.setLabel("left", "B1", "G")
        self.rf_plot.setLabel("bottom", "Time", "ms")
        self.rf_plot.plotItem.showAxis("right")
        self.rf_plot.plotItem.getAxis("right").setLabel(
            "RF phase", units="°", color="#00bcd4"
        )
        self._rf_phase_view = pg.ViewBox()
        self.rf_plot.scene().addItem(self._rf_phase_view)
        self.rf_plot.plotItem.getAxis("right").linkToView(self._rf_phase_view)
        self._rf_phase_view.setXLink(self.rf_plot.plotItem.vb)
        self._rf_phase_view.setYRange(-180.0, 180.0, padding=0)
        self.rf_plot.plotItem.vb.sigResized.connect(self._sync_rf_phase_view)
        self._sync_rf_phase_view()
        self.gradient_plot = pg.PlotWidget(title="Gradients and ADC")
        self.gradient_plot.setLabel("left", "Gradient", "T/m")
        self.gradient_plot.setLabel("bottom", "Time", "ms")
        self.gradient_plot.addLegend()
        # These plots only hold the visible time window, so their zoom range
        # is bounded by the sequence duration, not by the data currently
        # drawn.
        for view_box in (
            self.rf_plot.getViewBox(),
            self.gradient_plot.getViewBox(),
            self._rf_phase_view,
        ):
            view_box.auto_data_limits = False
        self.gradient_load_plot = pg.PlotWidget(title="Gradient load (estimate)")
        self.gradient_load_plot.setLabel("left", "Load", "%")
        self.gradient_load_plot.setLabel("bottom", "Time", "ms")
        self.gradient_load_plot.addLegend()
        self.gradient_load_plot.getViewBox().auto_data_limits = False
        self.gradient_load_plot.setMouseEnabled(x=True, y=False)
        self.gradient_load_warning = QLabel(
            "Visualization only — do not rely on this for hardware safety. "
            "Peak amplitude and slew rate per axis as % of the scanner "
            "limits; no coil heating, duty cycle, amplifier, or PNS model."
        )
        self.gradient_load_warning.setObjectName("gradient_load_warning")
        self.gradient_load_warning.setWordWrap(True)
        set_tone(self.gradient_load_warning, "warning")
        self.gradient_load_summary = QLabel("No gradient load available")
        self.gradient_load_summary.setObjectName("gradient_load_summary")
        self.gradient_load_summary.setWordWrap(True)
        self.gradient_load_summary.setToolTip(
            "Peak values are the largest per-axis amplitude and slew rate in "
            "the sequence. RMS is the time-averaged gradient amplitude of the "
            "busiest axis, a crude indicator of sustained load."
        )
        # Equal left axes keep the time axes of the stacked plots aligned.
        for plot in (self.rf_plot, self.gradient_plot, self.gradient_load_plot):
            plot.getAxis("left").setWidth(64)
        self.rf_overview = _SequenceOverviewPlot(self.rf_plot)
        self.gradient_overview = _SequenceOverviewPlot(self.gradient_plot)
        zero_line_pen = pg.mkPen("#757575", width=1)
        self.rf_zero_line = pg.InfiniteLine(
            pos=0.0, angle=0, movable=False, pen=zero_line_pen
        )
        self.gradient_zero_line = pg.InfiniteLine(
            pos=0.0, angle=0, movable=False, pen=zero_line_pen
        )
        self.rf_zero_line.setZValue(-100)
        self.gradient_zero_line.setZValue(-100)
        self.rf_plot.sigXRangeChanged.connect(self._sequence_plot_range_changed)
        self.gradient_plot.sigXRangeChanged.connect(self._sequence_plot_range_changed)
        self.gradient_load_plot.sigXRangeChanged.connect(
            self._sequence_plot_range_changed
        )
        self.rf_progress_cursor = pg.InfiniteLine(
            pos=0.0, angle=90, movable=False, pen=pg.mkPen("y", width=2)
        )
        self.gradient_progress_cursor = pg.InfiniteLine(
            pos=0.0, angle=90, movable=False, pen=pg.mkPen("y", width=2)
        )
        self.rf_progress_cursor.setVisible(self.live_preview_enabled)
        self.gradient_progress_cursor.setVisible(self.live_preview_enabled)
        # The plots sit in their own page so "Export plot…" saves them
        # without the controls above.
        self.sequence_plot_area = QWidget()
        sequence_plot_layout = QVBoxLayout(self.sequence_plot_area)
        sequence_plot_layout.setContentsMargins(0, 0, 0, 0)
        sequence_plot_layout.addWidget(self.rf_plot, 3)
        sequence_plot_layout.addWidget(self.gradient_plot, 3)
        sequence_plot_layout.addWidget(self.gradient_load_warning)
        sequence_plot_layout.addWidget(self.gradient_load_summary)
        sequence_plot_layout.addWidget(self.gradient_load_plot, 2)
        timeline_layout.addWidget(self.sequence_plot_area, 1)
        self.sequence_tab_index = views.addTab(timeline, "Sequence")
        views.setTabToolTip(
            self.sequence_tab_index,
            "Inspect the generated RF, gradient, and ADC sequence waveforms.",
        )
        self.geometry_viewer = SequenceGeometryViewer()
        self.geometry_viewer.update_requested.connect(self._geometry_update_requested)
        self.geometry_viewer.geometry_offset_requested.connect(
            self._geometry_offset_requested
        )
        self.geometry_tab_index = views.addTab(self.geometry_viewer, "Setup")
        views.setTabToolTip(
            self.geometry_tab_index,
            "Check object, simulated grid, sequence FOV and slices before running.",
        )
        self._geometry_viewer_stale = True
        self._geometry_overlays_stale = False
        views.currentChanged.connect(self._views_current_changed)

        two_d_page = QWidget()
        two_d_layout = QVBoxLayout(two_d_page)
        two_d_splitter = QSplitter(Qt.Horizontal)
        two_d_layout.addWidget(two_d_splitter, 1)

        kspace_page = QWidget()
        kspace_layout = QVBoxLayout(kspace_page)
        kspace_title = QLabel("2D k-space")
        kspace_title_font = kspace_title.font()
        kspace_title_font.setBold(True)
        kspace_title.setFont(kspace_title_font)
        kspace_layout.addWidget(kspace_title)
        self.kspace_view = pg.ImageView()
        self.kspace_view.ui.roiBtn.hide()
        self.kspace_view.ui.menuBtn.hide()
        self._format_colorbar(self.kspace_view)
        kspace_layout.addWidget(self.kspace_view)
        self.kspace_zoom_info = QLabel("Zoom: —")
        kspace_layout.addWidget(self.kspace_zoom_info)
        self.kspace_info = QLabel("No 2D Cartesian result")
        kspace_layout.addWidget(self.kspace_info)
        two_d_splitter.addWidget(kspace_page)

        reconstruction_page = QWidget()
        reconstruction_layout = QVBoxLayout(reconstruction_page)
        reconstruction_title = QLabel("2D Reconstruction")
        reconstruction_title_font = reconstruction_title.font()
        reconstruction_title_font.setBold(True)
        reconstruction_title.setFont(reconstruction_title_font)
        reconstruction_layout.addWidget(reconstruction_title)
        self.reconstruction_view = pg.ImageView()
        self.reconstruction_view.ui.roiBtn.hide()
        self.reconstruction_view.ui.menuBtn.hide()
        self._format_colorbar(self.reconstruction_view)
        reconstruction_layout.addWidget(self.reconstruction_view)
        self.reconstruction_zoom_info = QLabel("Zoom: —")
        reconstruction_layout.addWidget(self.reconstruction_zoom_info)
        self.reconstruction_info = QLabel("No 2D Cartesian result")
        reconstruction_layout.addWidget(self.reconstruction_info)
        two_d_splitter.addWidget(reconstruction_page)
        two_d_splitter.setSizes([1, 1])
        self.two_d_result_tab_index = views.addTab(
            two_d_page, "2D k-space / Reconstruction"
        )
        views.setTabToolTip(
            self.two_d_result_tab_index,
            "Inspect Cartesian 2D k-space and its reconstructed image.",
        )
        # The Reconstruction Explorer covers this page; the views stay
        # populated for exports and saved projects but are not shown.
        views.setTabVisible(self.two_d_result_tab_index, False)

        self.reconstruction_explorer = SequenceReconstructionExplorer()
        self.reconstruction_explorer.gradient_error_provider = (
            self._explorer_gradient_error
        )
        self.reconstruction_explorer_tab_index = views.addTab(
            self.reconstruction_explorer, "Reconstruction Explorer"
        )
        self.reconstruction_explorer.sequence_settings_visibility_requested.connect(
            self._explorer_sequence_settings_requested
        )
        self._sequence_settings_shown_by_tab[self.geometry_tab_index] = True
        self._update_control_column_visibility()
        views.setTabToolTip(
            self.reconstruction_explorer_tab_index,
            "Browse reconstructed 2D, 3D, dynamic, and spectroscopic results.",
        )

        self.diffusion_perfusion_view = DiffusionPerfusionAnalysisView()
        self.diffusion_perfusion_tab_index = views.addTab(
            self.diffusion_perfusion_view, "Diffusion / ASL"
        )
        views.setTabToolTip(
            self.diffusion_perfusion_tab_index,
            "ADC, mean diffusivity and FA maps of a diffusion EPI run, or "
            "ΔM/M0 and perfusion maps of a FAIR ASL run, with region values.",
        )

        probe_page = QWidget()
        probe_layout = QVBoxLayout(probe_page)
        probe_run_row = QHBoxLayout()
        probe_run_row.addWidget(QLabel("Spin probe"))
        self.probe_run_combo = QComboBox()
        self.probe_run_combo.setObjectName("sequence_probe_run_selector")
        self.probe_run_combo.setSizeAdjustPolicy(
            QComboBox.AdjustToMinimumContentsLengthWithIcon
        )
        self.probe_run_combo.setMinimumContentsLength(30)
        self.probe_run_combo.setPlaceholderText("Run a spin probe first")
        self.probe_run_combo.setEnabled(False)
        self.probe_run_combo.setToolTip(
            "Choose a completed spin probe of this session, including individual "
            "parameter-loop runs. This changes the probe view without changing "
            "the sequence setup."
        )
        self.probe_run_combo.currentIndexChanged.connect(self._probe_run_selected)
        probe_run_row.addWidget(self.probe_run_combo, 1)
        self.probe_export_button = QToolButton()
        self.probe_export_button.setObjectName("sequence_probe_export")
        self.probe_export_button.setText("Export…")
        self.probe_export_button.setPopupMode(QToolButton.InstantPopup)
        self.probe_export_button.setToolTip(
            "Save spin probes as NetCDF with a Jupyter notebook that loads them."
        )
        probe_export_menu = QMenu(self.probe_export_button)
        self.probe_export_selected_action = probe_export_menu.addAction(
            "Shown spin probe…", self._export_probe_results
        )
        self.probe_export_all_action = probe_export_menu.addAction(
            "All spin probes of this session…", self._export_all_probe_results
        )
        self.probe_export_button.setMenu(probe_export_menu)
        self.probe_export_button.setEnabled(False)
        probe_run_row.addWidget(self.probe_export_button)
        self.probe_export_plot_button = make_export_button(
            self,
            lambda: self.probe_views.currentWidget(),
            "spin_probe",
            object_name="sequence_probe_export_plot",
        )
        probe_run_row.addWidget(self.probe_export_plot_button)
        probe_layout.addLayout(probe_run_row)
        self.probe_empty_hint = QLabel(
            "<b>No spin probe has run yet.</b> In the Sequence tab, set "
            "<i>Simulation object → Source</i> to <i>Spin probe</i>, then run a "
            "<i>Spectral Probe</i> or <i>Geometry Probe</i>."
        )
        self.probe_empty_hint.setObjectName("sequence_probe_empty_hint")
        self.probe_empty_hint.setWordWrap(True)
        self.probe_empty_hint.setStyleSheet(
            "QLabel { border: 1px solid palette(mid); border-radius: 4px; "
            "padding: 8px; }"
        )
        probe_layout.addWidget(self.probe_empty_hint)
        self.probe_info = QLabel("Run a spin probe to populate these views")
        self.probe_info.setWordWrap(True)
        probe_layout.addWidget(self.probe_info)
        self.probe_coherence_info = QLabel()
        self.probe_coherence_info.setWordWrap(True)
        probe_layout.addWidget(self.probe_coherence_info)
        playback_mode_row = QHBoxLayout()
        playback_mode_row.addWidget(QLabel("Playback mode:"))
        self.probe_playback_mode = QComboBox()
        self.probe_playback_mode.setObjectName("sequence_probe_playback_mode")
        self.probe_playback_mode.addItems(
            [
                "Configured checkpoints",
                "ADC only",
                "All simulation steps",
            ]
        )
        self.probe_playback_mode.setToolTip(
            "Use the configured checkpoint view, skip directly between ADC "
            "samples, or inspect every stored simulation state."
        )
        self.probe_playback_mode.setEnabled(False)
        self.probe_playback_mode.currentIndexChanged.connect(
            self._probe_playback_mode_changed
        )
        playback_mode_row.addWidget(self.probe_playback_mode)
        self.probe_adc_status = QLabel("ADC: off")
        self.probe_adc_status.setObjectName("sequence_probe_adc_status")
        self.probe_adc_status.setVisible(False)
        playback_mode_row.addWidget(self.probe_adc_status)
        playback_mode_row.addSpacing(12)
        self.probe_previous_adc_button = QToolButton()
        self.probe_previous_adc_button.setObjectName("sequence_probe_previous_adc")
        self.probe_previous_adc_button.setText("◀ ADC")
        self.probe_previous_adc_button.setToolTip(
            "Jump back to the start of the previous ADC event."
        )
        self.probe_previous_adc_button.clicked.connect(
            lambda: self._jump_probe_adc_event(-1)
        )
        playback_mode_row.addWidget(self.probe_previous_adc_button)
        self.probe_adc_event_label = QLabel("ADC –")
        self.probe_adc_event_label.setObjectName("sequence_probe_adc_event")
        self.probe_adc_event_label.setToolTip(
            "ADC event (readout) at the shown time, counted over the whole "
            "sequence. Between two events the label names the last one."
        )
        playback_mode_row.addWidget(self.probe_adc_event_label)
        self.probe_next_adc_button = QToolButton()
        self.probe_next_adc_button.setObjectName("sequence_probe_next_adc")
        self.probe_next_adc_button.setText("ADC ▶")
        self.probe_next_adc_button.setToolTip(
            "Jump forward to the start of the next ADC event."
        )
        self.probe_next_adc_button.clicked.connect(
            lambda: self._jump_probe_adc_event(1)
        )
        playback_mode_row.addWidget(self.probe_next_adc_button)
        for control in (
            self.probe_previous_adc_button,
            self.probe_next_adc_button,
        ):
            control.setEnabled(False)
        playback_mode_row.addStretch()
        probe_layout.addLayout(playback_mode_row)
        self.probe_time_control = UniversalTimeControl()
        self.probe_time_control.setObjectName("sequence_probe_playback_control")
        self.probe_time_control.setEnabled(False)
        self.probe_time_control.time_changed.connect(self._set_probe_time_index)
        self.probe_time_control.play_pause_button.toggled.connect(
            self._probe_playback_toggled
        )
        self.probe_time_control.reset_button.clicked.connect(self._reset_probe_playback)
        self.probe_time_control.speed_spin.valueChanged.connect(
            self._probe_playback_speed_changed
        )
        probe_layout.addWidget(self.probe_time_control)
        self.probe_views = QTabWidget()
        install_tab_bar_wheel_scroll(self.probe_views)
        self.probe_spectrum_viewer = SequenceProbeSpectrumViewer()
        self.probe_spatial_viewer = SequenceProbeSpatialViewer()
        self.probe_magnetization_viewer = MagnetizationViewer()
        self.probe_magnetization_viewer.export_3d_btn.setVisible(False)
        self.probe_magnetization_viewer.header_container.setVisible(False)
        self.probe_magnetization_viewer.position_changed.connect(
            self._update_probe_vector
        )
        self.probe_magnetization_viewer.view_filter_changed.connect(
            self._update_probe_vector
        )
        probe_spectrum_index = self.probe_views.addTab(
            self.probe_spectrum_viewer, "Spectrum"
        )
        self.probe_views.setTabToolTip(
            probe_spectrum_index, "Inspect the spectral spin-probe response."
        )
        probe_spatial_index = self.probe_views.addTab(
            self.probe_spatial_viewer, "Spatial"
        )
        self.probe_views.setTabToolTip(
            probe_spatial_index, "Inspect the spatial spin-probe response."
        )
        probe_vector_index = self.probe_views.addTab(
            self.probe_magnetization_viewer, "3D Vector"
        )
        self.probe_views.setTabToolTip(
            probe_vector_index, "Inspect the selected probe magnetization in 3D."
        )
        self.probe_views.currentChanged.connect(self._probe_view_changed)
        probe_layout.addWidget(self.probe_views, 1)
        # On short windows the page scrolls as a whole instead of squeezing
        # the probe plots below a usable height.
        probe_page.setMinimumHeight(self.PROBE_PAGE_MINIMUM_HEIGHT)
        self.probe_scroll = QScrollArea()
        self.probe_scroll.setObjectName("sequence_probe_scroll")
        self.probe_scroll.setWidgetResizable(True)
        self.probe_scroll.setFrameShape(QFrame.NoFrame)
        self.probe_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.probe_scroll.setWidget(probe_page)
        spin_probe_index = views.addTab(self.probe_scroll, "Spin Probe")
        self.spin_probe_tab_index = spin_probe_index
        views.setTabToolTip(
            spin_probe_index,
            "Run and inspect spectral or geometry spin probes.",
        )

        signal_page = QWidget()
        self.signal_page = signal_page
        signal_layout = QVBoxLayout(signal_page)
        # Split View is a Signal-tab inspection mode. Keeping these
        # controls inside this page leaves the result tabs aligned with the
        # Phantom workspace tabs.
        signal_layout.addLayout(view_mode_row)
        self.view_stack = QStackedWidget()
        signal_layout.addWidget(self.view_stack, 1)
        normal_signal_page = QWidget()
        self.normal_signal_page = normal_signal_page
        normal_signal_layout = QVBoxLayout(normal_signal_page)
        self.view_stack.addWidget(normal_signal_page)
        # CSI voxel coordinates remain as internal state controls for the
        # reconstruction code. Voxel selection itself is performed directly
        # in the clickable reconstruction image below, so the result plot no
        # longer loses a full row to two wide sliders.
        self.spectrum_x_selector = QSpinBox(signal_page)
        self.spectrum_y_selector = QSpinBox(signal_page)
        self.spectrum_x_slider = QSlider(Qt.Horizontal, signal_page)
        self.spectrum_y_slider = QSlider(Qt.Horizontal, signal_page)
        for axis, selector, slider in (
            ("x", self.spectrum_x_selector, self.spectrum_x_slider),
            ("y", self.spectrum_y_selector, self.spectrum_y_slider),
        ):
            selector.setRange(0, 0)
            selector.setEnabled(False)
            selector.valueChanged.connect(self._spectral_view_changed)
            slider.setRange(0, 0)
            slider.setEnabled(False)
            slider.setTracking(True)
            slider.setMinimumWidth(100)
            tooltip = f"Browse the reconstructed CSI voxel {axis} coordinate"
            selector.setToolTip(tooltip)
            slider.setToolTip(tooltip)
            slider.valueChanged.connect(selector.setValue)
            selector.valueChanged.connect(slider.setValue)
            selector.hide()
            slider.hide()
        self.signal_plot = pg.PlotWidget(title="Received ADC signal")
        self.signal_plot.setLabel("left", "Signal", "a.u.")
        self.signal_plot.setLabel("bottom", "Time", "ms")
        self.signal_plot.addLegend()
        normal_signal_layout.addWidget(self.signal_plot)
        self.spectrum_info = QLabel("No spectroscopic result")
        normal_signal_layout.addWidget(self.spectrum_info)
        self.signal_tab_index = views.addTab(signal_page, "Signal")
        views.setTabToolTip(
            self.signal_tab_index,
            "Inspect the received ADC signal, FID, or CSI voxel spectrum.",
        )

        self.result_volume_viewer = SequenceResultVolumeViewer()
        spatial_magnetization_index = views.addTab(
            self.result_volume_viewer, "Spatial Magnetization"
        )
        views.setTabToolTip(
            spatial_magnetization_index,
            "Inspect the final or checkpoint magnetization throughout the phantom.",
        )

        self.magnetization_animation_viewer = SequenceMagnetizationAnimationViewer()
        # Aliases keep these user-editable next-run settings in the normal
        # project-state capture while their visible controls live in this tab.
        self.animation_enabled = self.magnetization_animation_viewer.capture_enabled
        self.animation_time_resolution_ms = (
            self.magnetization_animation_viewer.time_resolution_ms
        )
        self.animation_storage_dtype = (
            self.magnetization_animation_viewer.storage_dtype_combo
        )
        self.animation_tab_index = views.addTab(
            self.magnetization_animation_viewer, "3D Animation"
        )
        views.setTabToolTip(
            self.animation_tab_index,
            "3D Magnetization Animation: configure and play a sparse 3D "
            "magnetization animation.",
        )

        self.log_widget = QTextEdit()
        self.log_widget.setReadOnly(True)
        main_log = getattr(self.parentWidget(), "log_widget", None)
        if main_log is not None:
            self.log_widget.setDocument(main_log.document())
        self.log_tab_index = views.addTab(self.log_widget, "Log")
        views.setTabToolTip(
            self.log_tab_index,
            "Review simulator status messages, warnings, and export activity.",
        )

        split_page = QWidget()
        split_page_layout = QVBoxLayout(split_page)
        split_views = QSplitter(Qt.Horizontal)
        split_page_layout.addWidget(split_views, 1)

        split_image_panel = QWidget()
        split_image_layout = QVBoxLayout(split_image_panel)
        self.split_image_plot = pg.PlotWidget(title="CSI reconstruction")
        self.split_image_plot.setBackground(IMAGE_CANVAS_BACKGROUND)
        self.split_image_plot.setAspectLocked(True)
        self.split_image_plot.setLabel("bottom", "x index")
        self.split_image_plot.setLabel("left", "y index")
        self.split_image_item = pg.ImageItem()
        style_image_item(self.split_image_item)
        self.split_image_plot.addItem(self.split_image_item)
        self.split_voxel_marker = pg.ScatterPlotItem(
            size=15,
            symbol="s",
            pen=pg.mkPen("y", width=2),
            brush=pg.mkBrush(0, 0, 0, 0),
        )
        self.split_image_plot.addItem(self.split_voxel_marker)
        self.split_image_plot.scene().sigMouseClicked.connect(self._split_image_clicked)
        split_image_layout.addWidget(self.split_image_plot, 1)
        self.split_image_info = QLabel("Run a CSI simulation to populate this view")
        self.split_image_info.setWordWrap(True)
        split_image_layout.addWidget(self.split_image_info)
        split_views.addWidget(split_image_panel)

        split_signal_panel = QWidget()
        split_signal_layout = QVBoxLayout(split_signal_panel)
        self.split_signal_plot = pg.PlotWidget(title="Voxel spectrum")
        self.split_signal_plot.setLabel("left", "Signal", "a.u.")
        self.split_signal_plot.setLabel("bottom", "Frequency", "Hz")
        self.split_signal_plot.addLegend()
        for plot in (
            self.rf_plot,
            self.gradient_plot,
            self.gradient_load_plot,
            self.signal_plot,
            self.split_signal_plot,
        ):
            plot.setToolTip(AXIS_ZOOM_TOOLTIP)
        split_signal_layout.addWidget(self.split_signal_plot, 1)
        self.split_signal_info = QLabel("Select a voxel in the image")
        self.split_signal_info.setWordWrap(True)
        split_signal_layout.addWidget(self.split_signal_info)
        split_views.addWidget(split_signal_panel)
        split_views.setSizes([1, 1])
        self.view_stack.addWidget(split_page)
        # Every result plot with a menu also offers "Export plot…" there.
        install_plot_context_export(views)

        for view, label in (
            (self.kspace_view, self.kspace_zoom_info),
            (self.reconstruction_view, self.reconstruction_zoom_info),
        ):
            view.getView().sigRangeChanged.connect(
                lambda *_, image_view=view, zoom_label=label: self._update_zoom_label(
                    image_view, zoom_label
                )
            )

    # Earlier names of view tabs, still found in saved projects.
    RENAMED_VIEW_TABS = {
        "Geometry": "Setup",
        "3D Magnetization Animation": "3D Animation",
    }

    def view_tab_index(self, name):
        """Return the index of the view tab called ``name``, or -1."""
        name = str(name or "")
        name = self.RENAMED_VIEW_TABS.get(name, name)
        for index in range(self.views.count()):
            if name and self.views.tabText(index) == name:
                return index
        return -1

    def apply_focused_workspace_layout(self):
        """Use an adaptive control/viewer split in the focused workspace."""
        available = int(self.workspace_splitter.width())
        if available <= 0:
            available = sum(self.workspace_splitter.sizes())
        if available <= 0:
            self.workspace_splitter.setSizes([self.FOCUSED_CONTROL_WIDTH, 1000])
            return
        preferred_control_width = min(
            self.FOCUSED_CONTROL_WIDTH,
            max(self.MINIMUM_FOCUSED_CONTROL_WIDTH, round(available * 0.30)),
        )
        control_width = min(
            preferred_control_width,
            max(1, available - self.MINIMUM_FOCUSED_VIEWER_WIDTH),
        )
        self.workspace_splitter.setSizes(
            [control_width, max(1, available - control_width)]
        )

    def activate_focused_workspace_layout(self):
        """Apply the focused split now and once more after Qt finishes layout."""
        self.apply_focused_workspace_layout()
        QTimer.singleShot(0, self.apply_focused_workspace_layout)

    @staticmethod
    def _format_colorbar(view):
        compact_image_histogram(view)
        view.ui.histogram.axis.tickStrings = lambda values, scale, spacing: [
            f"{value * scale:.2f}" for value in values
        ]

    @staticmethod
    def _update_zoom_label(view, label):
        image = getattr(view, "image", None)
        if image is None or np.asarray(image).ndim < 2:
            label.setText("Zoom: —")
            return
        x_range, y_range = view.getView().viewRange()
        visible_x = max(float(x_range[1] - x_range[0]), 1e-12)
        visible_y = max(float(y_range[1] - y_range[0]), 1e-12)
        shape = np.asarray(image).shape
        zoom = max(1.0, min(shape[0] / visible_x, shape[1] / visible_y))
        label.setText(f"Zoom: {zoom:.2f}×")

    @staticmethod
    def _parameter_spin(minimum, maximum, value, suffix):
        widget = QDoubleSpinBox()
        widget.setRange(minimum, maximum)
        widget.setDecimals(4)
        widget.setValue(value)
        widget.setSuffix(suffix)
        return widget

    def _in_plane_offset_spins(self, prefix, mechanism):
        """Create the read and phase FOV-offset fields of one sequence form."""
        spins = []
        for role in ("read", "phase"):
            spin = self._parameter_spin(-10000.0, 10000.0, 0.0, " mm")
            spin.setObjectName(f"{prefix}_{role}_offset_mm")
            spin.setToolTip(
                f"Move the FOV centre along the {role} gradient direction. " + mechanism
            )
            spins.append(spin)
        return tuple(spins)

    @staticmethod
    def _sampling_bandwidth_spin(default_khz):
        """Create the common total ADC-bandwidth field for imaging readouts."""
        widget = QDoubleSpinBox()
        widget.setRange(0.1, 2000.0)
        widget.setDecimals(3)
        widget.setSingleStep(1.0)
        widget.setValue(default_khz)
        widget.setSuffix(" kHz")
        widget.setToolTip(
            "Total ADC sampling bandwidth; dwell is derived as 1 / bandwidth "
            "and rounded to the scanner ADC raster. After generation, this field "
            "shows the nearest hardware-compatible bandwidth actually used."
        )
        return widget

    def _add_shared_rf_controls(
        self,
        form,
        prefix,
        *,
        pulse_type="Sinc",
        duration_ms=1.0,
        sinc_lobes=3,
        apodization=0.5,
        slr_sharpness=1,
        frequency_offset_hz=0.0,
        label_prefix="RF",
    ):
        """Create the common RF field set used by every generated sequence."""
        pulse_type_control = _RfPulseTypeComboBox()
        pulse_type_control.setObjectName(f"{prefix}_rf_pulse_type")
        pulse_type_control.addItems(RF_PULSE_TYPE_LABELS)
        pulse_type_control.addItem("Load RF pulse…")
        loaded_file = (getattr(self, "_rf_designer_pulse_data", None) or {}).get(
            "loaded_file"
        )
        if loaded_file:
            pulse_type_control.set_display_text(
                "RF Pulse Designer", f"Loaded: {loaded_file}"
            )
        pulse_type_control.setCurrentText(pulse_type)
        pulse_type_control.setProperty("selected_rf_pulse_type", pulse_type)
        pulse_type_control.setToolTip(
            "All generated sequences use the same global RF envelope designer. "
            "RF Pulse Designer uses the waveform designed or loaded in Free Mode. "
            "Choose Load RF pulse… to import a waveform into Sequence Mode."
        )
        duration = self._parameter_spin(0.001, 100.0, duration_ms, " ms")
        duration.setObjectName(f"{prefix}_rf_duration_ms")
        duration.setDecimals(3)
        tbw = self._parameter_spin(0.001, 1000.0, 1.0, "")
        tbw.setObjectName(f"{prefix}_rf_time_bandwidth_product")
        tbw.setReadOnly(True)
        tbw.setButtonSymbols(QDoubleSpinBox.NoButtons)
        tbw.setEnabled(False)
        tbw.setToolTip("Calculated automatically from the completed RF pulse shape")
        lobes = QSpinBox()
        lobes.setObjectName(f"{prefix}_rf_sinc_lobes")
        lobes.setRange(1, 100)
        lobes.setValue(max(1, int(sinc_lobes)))
        lobes.setToolTip(
            "Displayed Sinc lobe count; changing it changes the pulse shape and "
            "therefore its automatically calculated TBW"
        )
        apod = self._parameter_spin(0.0, 1.0, apodization, "")
        apod.setObjectName(f"{prefix}_rf_apodization")
        apod.setSingleStep(0.05)
        apod.setToolTip(
            "Non-negative Sinc apodization: 0 is rectangular, 0.5 is Hann, "
            "and 1 is Hann squared"
        )
        sharpness = QSpinBox()
        sharpness.setRange(1, 20)
        sharpness.setValue(max(1, int(slr_sharpness)))
        sharpness.setObjectName(f"{prefix}_rf_slr_sharpness")
        sharpness.setToolTip(
            "SLR sharpness sets the designed time-bandwidth product "
            "(TBW = sharpness + 1). Sharpness 1 is a single central lobe; "
            "higher values sharpen the slice profile and add temporal side lobes"
        )
        bandwidth = self._parameter_spin(0.1, 1_000_000.0, 1.0, " Hz")
        bandwidth.setObjectName(f"{prefix}_rf_bandwidth_hz")
        bandwidth.setEnabled(False)
        bandwidth.setToolTip("Calculated as automatic TBW divided by RF duration")
        frequency_offset = self._parameter_spin(
            -1_000_000.0, 1_000_000.0, frequency_offset_hz, " Hz"
        )
        frequency_offset.setObjectName(f"{prefix}_rf_offset_hz")
        frequency_offset.setToolTip(
            "RF carrier offset relative to the sequence reference frequency"
        )
        spsp_plan_button = QPushButton("Plan metabolite excitation…")
        spsp_plan_button.setObjectName(f"{prefix}_rf_spsp_plan_button")
        spsp_plan_button.setToolTip(
            "List the metabolites in the sample and choose which one to excite"
            + (" in each step" if prefix in ("flash", "epi") else "")
            + "; a selective spectral-spatial pulse is designed and checked for "
            "every target automatically"
        )
        spsp_button = QPushButton("Detailed pulse designer…")
        spsp_button.setObjectName(f"{prefix}_rf_spsp_design_button")
        spsp_button.setToolTip(
            "Define spatial and spectral target ranges, design a coupled RF and "
            "slice/slab-gradient waveform, and validate its position-frequency "
            "response on a configurable Bloch simulation grid"
        )
        spsp_schedule_button = QPushButton("Pulse library and schedule…")
        spsp_schedule_button.setObjectName(f"{prefix}_rf_spsp_schedule_button")
        spsp_schedule_button.setToolTip(
            "Create, duplicate, edit, delete, and order several SPSP pulses. "
            "FLASH and Cartesian EPI apply one schedule step to a complete "
            "image frame by default."
        )
        spsp_summary = QLabel("No spectral-spatial pulse designed")
        spsp_summary.setObjectName(f"{prefix}_rf_spsp_summary")
        spsp_summary.setWordWrap(True)

        for suffix, control in {
            "pulse_type": pulse_type_control,
            "duration_ms": duration,
            "time_bandwidth_product": tbw,
            "sinc_lobes": lobes,
            "apodization": apod,
            "slr_sharpness": sharpness,
            "bandwidth_hz": bandwidth,
            "offset_hz": frequency_offset,
            "spsp_plan_button": spsp_plan_button,
            "spsp_design_button": spsp_button,
            "spsp_schedule_button": spsp_schedule_button,
            "spsp_summary": spsp_summary,
        }.items():
            setattr(self, f"{prefix}_rf_{suffix}", control)

        form.addRow(f"{label_prefix} pulse type", pulse_type_control)
        form.addRow(f"{label_prefix} duration", duration)
        tbw_label = QLabel(f"{label_prefix} time-bandwidth product")
        tbw_label.setEnabled(False)
        form.addRow(tbw_label, tbw)
        setattr(self, f"{prefix}_rf_time_bandwidth_product_label", tbw_label)
        sinc_lobes_label = QLabel("Sinc lobes")
        sinc_apodization_label = QLabel("Sinc apodization")
        slr_sharpness_label = QLabel("SLR sharpness")
        form.addRow(sinc_lobes_label, lobes)
        form.addRow(sinc_apodization_label, apod)
        form.addRow(slr_sharpness_label, sharpness)
        setattr(self, f"{prefix}_rf_sinc_lobes_label", sinc_lobes_label)
        setattr(
            self,
            f"{prefix}_rf_apodization_label",
            sinc_apodization_label,
        )
        setattr(self, f"{prefix}_rf_slr_sharpness_label", slr_sharpness_label)
        bandwidth_label = QLabel(f"{label_prefix} bandwidth (auto)")
        form.addRow(bandwidth_label, bandwidth)
        setattr(self, f"{prefix}_rf_bandwidth_hz_label", bandwidth_label)
        setattr(
            self,
            f"{prefix}_rf_bandwidth_default_label",
            f"{label_prefix} bandwidth (auto)",
        )
        form.addRow(f"{label_prefix} frequency offset", frequency_offset)
        spsp_plan_button_label = QLabel("Metabolite excitation")
        form.addRow(spsp_plan_button_label, spsp_plan_button)
        setattr(self, f"{prefix}_rf_spsp_plan_button_label", spsp_plan_button_label)
        spsp_button_label = QLabel("Manual SPSP pulse")
        spsp_summary_label = QLabel("SPSP design")
        form.addRow(spsp_button_label, spsp_button)
        spsp_schedule_button_label = QLabel("Manual SPSP schedule")
        form.addRow(spsp_schedule_button_label, spsp_schedule_button)
        form.addRow(spsp_summary_label, spsp_summary)
        setattr(self, f"{prefix}_rf_spsp_design_button_label", spsp_button_label)
        setattr(
            self,
            f"{prefix}_rf_spsp_schedule_button_label",
            spsp_schedule_button_label,
        )
        setattr(self, f"{prefix}_rf_spsp_summary_label", spsp_summary_label)
        # Handle the file action before generation callbacks see the selection.
        pulse_type_control.currentIndexChanged.connect(
            lambda *_: self._shared_rf_pulse_type_selected(prefix)
        )
        return pulse_type_control

    def _shared_rf_pulse_type_selected(self, prefix):
        pulse_type = getattr(self, f"{prefix}_rf_pulse_type")
        if pulse_type.currentText() != "Load RF pulse…":
            pulse_type.setProperty("selected_rf_pulse_type", pulse_type.currentText())
            return
        previous = pulse_type.blockSignals(True)
        pulse_type.setCurrentText(pulse_type.property("selected_rf_pulse_type"))
        pulse_type.blockSignals(previous)
        self._load_sequence_rf_pulse(prefix)

    def _connect_shared_rf_controls(self, prefix, callback):
        pulse_type = getattr(self, f"{prefix}_rf_pulse_type")
        pulse_type.currentTextChanged.connect(
            lambda *_: self._shared_rf_control_changed(prefix, callback)
        )
        for suffix in (
            "duration_ms",
            "sinc_lobes",
            "apodization",
            "slr_sharpness",
            "offset_hz",
        ):
            control = getattr(self, f"{prefix}_rf_{suffix}")
            control.valueChanged.connect(
                lambda *_, p=prefix, cb=callback: self._shared_rf_control_changed(p, cb)
            )
        getattr(self, f"{prefix}_rf_spsp_plan_button").clicked.connect(
            lambda *_: self._plan_metabolite_excitation(prefix)
        )
        getattr(self, f"{prefix}_rf_spsp_design_button").clicked.connect(
            lambda *_: self._design_spectral_spatial_pulse(prefix)
        )
        getattr(self, f"{prefix}_rf_spsp_schedule_button").clicked.connect(
            lambda *_: self._manage_spectral_spatial_schedule(prefix)
        )
        self._update_shared_rf_controls(prefix)

    def _shared_rf_control_changed(self, prefix, callback):
        self._update_shared_rf_controls(prefix)
        callback()

    def _selected_shared_rf_pulse_type(self, prefix):
        text = getattr(self, f"{prefix}_rf_pulse_type").currentText()
        if text == "RF Pulse Designer":
            return "designer"
        if text == "Spectral-spatial Designer":
            return "spectral_spatial"
        return text.lower()

    def _shared_rf_shape_parameter(self, prefix):
        """Return the fixed construction input, distinct from calculated TBW."""
        pulse_type = self._selected_shared_rf_pulse_type(prefix)
        if pulse_type == "designer":
            if self._rf_designer_pulse_data is not None:
                return self._rf_designer_pulse_data["time_bandwidth_product"]
            return 1.0
        if pulse_type == "spectral_spatial":
            if self._spectral_spatial_pulse_data is not None:
                return self._spectral_spatial_pulse_data.spatial_time_bandwidth_product
            return 1.0
        return analytic_rf_shape_parameter(
            pulse_type, getattr(self, f"{prefix}_rf_sinc_lobes").value()
        )

    def _spectral_spatial_reference_mismatch(self, pulse, prefix):
        """Return whether a peak-linked SPSP prescription needs retargeting."""
        prescription = pulse.design_metadata.get("frequency_prescription", {})
        selective = pulse.design_metadata.get("metabolite_selective", {})
        if isinstance(selective, dict) and "reference" in selective:
            reference = selective["reference"]
        elif isinstance(prescription, dict) and prescription.get(
            "bands_linked_to_peak_table", False
        ):
            reference = prescription.get("reference", {})
        else:
            return False
        if not isinstance(reference, dict):
            return False
        try:
            return bool(
                str(reference["nucleus"]) != self.nucleus.currentText()
                or not np.isclose(
                    float(reference["field_strength_t"]),
                    self.field_strength_t.value(),
                    atol=1e-12,
                    rtol=0.0,
                )
                or not np.isclose(
                    float(reference["sequence_reference_ppm"]),
                    self.sequence_reference_ppm.value(),
                    atol=1e-12,
                    rtol=0.0,
                )
                or not np.isclose(
                    float(reference["rf_carrier_offset_hz"]),
                    getattr(self, f"{prefix}_rf_offset_hz").value(),
                    atol=1e-9,
                    rtol=0.0,
                )
            )
        except (KeyError, TypeError, ValueError):
            return False

    def _update_shared_rf_controls(self, prefix):
        pulse_type = self._selected_shared_rf_pulse_type(prefix)
        loaded = pulse_type == "designer"
        spectral_spatial = pulse_type == "spectral_spatial"
        getattr(self, f"{prefix}_rf_duration_ms").setEnabled(
            not (loaded or spectral_spatial)
        )
        getattr(self, f"{prefix}_rf_time_bandwidth_product").setEnabled(False)
        for suffix, visible in (
            ("sinc_lobes", pulse_type == "sinc"),
            ("apodization", pulse_type == "sinc"),
            ("slr_sharpness", pulse_type == "slr"),
        ):
            control = getattr(self, f"{prefix}_rf_{suffix}")
            control.setVisible(visible)
            control.setEnabled(visible)
            getattr(self, f"{prefix}_rf_{suffix}_label").setVisible(visible)
        offset = getattr(self, f"{prefix}_rf_offset_hz")
        offset.setEnabled(not loaded)
        bandwidth_label = getattr(self, f"{prefix}_rf_bandwidth_hz_label")
        bandwidth_label.setText(
            "SPSP alias spacing"
            if spectral_spatial
            else getattr(self, f"{prefix}_rf_bandwidth_default_label")
        )
        if loaded and self._rf_designer_pulse_data is not None:
            duration = getattr(self, f"{prefix}_rf_duration_ms")
            previous = duration.blockSignals(True)
            duration.setValue(self._rf_designer_pulse_data["duration_s"] * 1000.0)
            duration.blockSignals(previous)
            previous = offset.blockSignals(True)
            offset.setValue(self._rf_designer_pulse_data["frequency_offset_hz"])
            offset.blockSignals(previous)
        if spectral_spatial and self._spectral_spatial_pulse_data is not None:
            duration = getattr(self, f"{prefix}_rf_duration_ms")
            previous = duration.blockSignals(True)
            duration.setValue(self._spectral_spatial_pulse_data.duration_s * 1000.0)
            duration.blockSignals(previous)

        for suffix in (
            "spsp_plan_button",
            "spsp_design_button",
            "spsp_schedule_button",
            "spsp_summary",
        ):
            getattr(self, f"{prefix}_rf_{suffix}").setVisible(spectral_spatial)
            getattr(self, f"{prefix}_rf_{suffix}_label").setVisible(spectral_spatial)
        summary = getattr(self, f"{prefix}_rf_spsp_summary")
        if self._spectral_spatial_pulse_data is None:
            summary.setText("No spectral-spatial pulse designed")
        else:
            pulse = self._spectral_spatial_pulse_data
            mismatch = (
                " · nucleus mismatch"
                if pulse.nucleus != self.nucleus.currentText()
                else ""
            )
            if self._spectral_spatial_reference_mismatch(pulse, prefix):
                mismatch += (
                    " · frequency reference changed: reopen the plan to redesign"
                )
            spatial_low_mm = (
                pulse.reference_spatial_center_m - pulse.reference_thickness_m / 2.0
            ) * 1000.0
            spatial_high_mm = (
                pulse.reference_spatial_center_m + pulse.reference_thickness_m / 2.0
            ) * 1000.0
            spectral_targets = ", ".join(
                f"{band.center_hz - band.width_hz / 2.0:g}…"
                f"{band.center_hz + band.width_hz / 2.0:g} Hz"
                for band in pulse.bands
            )
            plan = self._spectral_spatial_plan_summary(prefix)
            summary.setText(
                (f"{plan}\n" if plan else "")
                + f"{pulse.name} · {pulse.duration_s * 1000:.3f} ms · "
                f"alias spacing {pulse.spectral_alias_bandwidth_hz:.1f} Hz · "
                f"target z {spatial_low_mm:g}…{spatial_high_mm:g} mm · "
                f"target f {spectral_targets} · {pulse.nucleus}{mismatch} · "
                f"library {len(self._spectral_spatial_pulse_library)} pulse(s), "
                f"schedule {len(self._spectral_spatial_schedule.expanded_entries())} "
                f"enabled step(s), {self._spectral_spatial_schedule.selection_level} level"
            )
        duration_s = getattr(self, f"{prefix}_rf_duration_ms").value() / 1000.0
        if loaded and self._rf_designer_pulse_data is not None:
            tbw = self._rf_designer_pulse_data["time_bandwidth_product"]
        elif spectral_spatial and self._spectral_spatial_pulse_data is not None:
            tbw = self._spectral_spatial_pulse_data.spatial_time_bandwidth_product
        else:
            shape_parameter = self._shared_rf_shape_parameter(prefix)
            try:
                _, _, tbw, _ = design_rf_envelope(
                    pulse_type=pulse_type,
                    duration_s=duration_s,
                    raster_s=self.scanner_parameters.rf_raster_time_s,
                    time_bandwidth_product=shape_parameter,
                    apodization=getattr(self, f"{prefix}_rf_apodization").value(),
                    slr_sharpness=getattr(self, f"{prefix}_rf_slr_sharpness").value(),
                )
            except (TypeError, ValueError):
                # Keep the UI responsive while another invalid RF parameter is
                # still being edited; sequence generation will report details.
                tbw = shape_parameter
        tbw_control = getattr(self, f"{prefix}_rf_time_bandwidth_product")
        previous = tbw_control.blockSignals(True)
        tbw_control.setValue(tbw)
        tbw_control.blockSignals(previous)
        bandwidth = getattr(self, f"{prefix}_rf_bandwidth_hz")
        previous = bandwidth.blockSignals(True)
        if spectral_spatial and self._spectral_spatial_pulse_data is not None:
            bandwidth.setValue(
                self._spectral_spatial_pulse_data.spectral_alias_bandwidth_hz
            )
        else:
            bandwidth.setValue(tbw / duration_s)
        bandwidth.blockSignals(previous)

    def _spectral_spatial_schedule_supported(self, prefix):
        """FLASH and Cartesian EPI cycle an SPSP schedule; others use one pulse."""
        if prefix == "flash":
            return True
        return prefix == "epi" and self.epi_readout_trajectory.currentText() != "Spiral"

    INVERSION_PULSE_CHOICES = (
        ("Hyperbolic secant", "hyperbolic_secant"),
        ("Sinc", "sinc"),
        ("Block", "block"),
    )
    INVERSION_MODE_CHOICES = (
        ("Global (non-selective)", "global"),
        ("Slice-selective", "slice_selective"),
    )
    SLICE_ORDER_CHOICES = (
        ("Sequential", "sequential"),
        ("Interleaved", "interleaved"),
        ("Cyclic (rotate per TI series)", "cyclic"),
    )
    INVERSION_RECOVERY_READOUT_CHOICES = (
        ("EPI (one image per slice and inversion)", "epi"),
        ("Gradient echo (one line per inversion)", "gre"),
        ("TurboFLASH (one image per inversion)", "turboflash"),
    )
    # Per-readout defaults; switching the readout replaces only values the
    # user left at the previous readout's default.
    INVERSION_RECOVERY_READOUT_DEFAULTS = {
        "epi": {
            "flip_angle_deg": 90.0,
            "echo_time_ms": 20.0,
            "inversion_times_ms": "100, 400, 1000, 2500",
        },
        "gre": {
            "flip_angle_deg": 90.0,
            "echo_time_ms": 4.0,
            "inversion_times_ms": "100, 400, 1000, 2500",
        },
        # TurboFLASH times TI to the centre line, half an image after the
        # inversion.
        "turboflash": {
            "flip_angle_deg": 10.0,
            "echo_time_ms": 4.0,
            "inversion_times_ms": "250, 500, 1000, 2500",
        },
    }

    def _add_inversion_controls(self, form, prefix, changed):
        """Add the inversion-recovery section of a form that always inverts."""
        mode = QComboBox()
        for label, value in self.INVERSION_MODE_CHOICES:
            mode.addItem(label, value)
        mode.setToolTip(
            "Global: one non-selective 180° before the slice train, so slice k "
            "sees TI plus the k earlier excitations and readouts. "
            "Slice-selective: a selective 180° right before each slice gives "
            "every slice the requested TI"
        )
        slab_factor = self._parameter_spin(0.1, 100.0, 1.0, " × slice")
        slab_factor.setToolTip(
            "Thickness of the slice-selective inversion slab relative to the "
            "slice; values above 1 cover the slice profile edges"
        )
        times = QLineEdit("100, 400, 1000, 2500")
        times.setToolTip(
            "Inversion times in ms, separated by commas. Repetitions cycle "
            "through the list, so set Repetitions to a multiple of its length "
            "for complete T1 series"
        )
        pulse_type = QComboBox()
        for label, value in self.INVERSION_PULSE_CHOICES:
            pulse_type.addItem(label, value)
        pulse_type.setToolTip(
            "The adiabatic hyperbolic secant inverts robustly across B1 "
            "inhomogeneity; sinc and block pulses are scaled to 180°. "
            "Slice-selective inversion needs a shaped pulse"
        )
        duration = self._parameter_spin(0.5, 100.0, 10.0, " ms")
        crusher = self._parameter_spin(0.0, 1000.0, 8.0, " cycles/slice")
        crusher.setToolTip(
            "Through-slice crusher after the inversion; its end is an ideal "
            "spoiler time when ideal spoiling is selected"
        )
        info = QLabel()
        info.setWordWrap(True)
        for suffix, control in (
            ("mode", mode),
            ("slab_factor", slab_factor),
            ("times_ms", times),
            ("pulse_type", pulse_type),
            ("duration_ms", duration),
            ("crusher_cycles_per_slice", crusher),
            ("info", info),
        ):
            control.setObjectName(f"{prefix}_inversion_{suffix}")
            setattr(self, f"{prefix}_inversion_{suffix}", control)
        _add_form_section(form, "Inversion recovery")
        form.addRow("Inversion mode", mode)
        form.addRow("Inversion slab", slab_factor)
        form.addRow("Inversion times (TI)", times)
        form.addRow("Inversion pulse", pulse_type)
        form.addRow("Inversion pulse duration", duration)
        form.addRow("Inversion crusher", crusher)
        form.addRow("TI timing", info)
        mode.currentIndexChanged.connect(
            lambda *_: self._update_inversion_controls(prefix)
        )
        mode.currentIndexChanged.connect(changed)
        slab_factor.valueChanged.connect(changed)
        times.editingFinished.connect(changed)
        pulse_type.currentIndexChanged.connect(changed)
        duration.valueChanged.connect(changed)
        crusher.valueChanged.connect(changed)
        self._update_inversion_controls(prefix)

    def _update_inversion_controls(self, prefix):
        getattr(self, f"{prefix}_inversion_slab_factor").setEnabled(
            getattr(self, f"{prefix}_inversion_mode").currentData() == "slice_selective"
        )

    def _inversion_parameters(self, prefix):
        """Inversion-recovery builder arguments of a form."""
        text = getattr(self, f"{prefix}_inversion_times_ms").text()
        try:
            times_ms = [
                float(value)
                for value in text.replace(";", ",").split(",")
                if value.strip()
            ]
        except ValueError:
            raise ValueError(
                f"Inversion times must be numbers in ms separated by commas, "
                f"not {text!r}"
            ) from None
        if not times_ms:
            raise ValueError("Enter at least one inversion time")
        return {
            "inversion_times_s": tuple(value / 1000.0 for value in times_ms),
            "inversion_mode": getattr(self, f"{prefix}_inversion_mode").currentData(),
            "inversion_slab_factor": getattr(
                self, f"{prefix}_inversion_slab_factor"
            ).value(),
            "inversion_pulse_type": getattr(
                self, f"{prefix}_inversion_pulse_type"
            ).currentData(),
            "inversion_duration_s": (
                getattr(self, f"{prefix}_inversion_duration_ms").value() / 1000.0
            ),
            "inversion_spoiler_cycles_per_slice": getattr(
                self, f"{prefix}_inversion_crusher_cycles_per_slice"
            ).value(),
        }

    def _shared_rf_parameters(self, prefix):
        pulse_type = self._selected_shared_rf_pulse_type(prefix)
        parameters = {
            "rf_pulse_type": pulse_type,
            "rf_duration_s": getattr(self, f"{prefix}_rf_duration_ms").value() / 1000.0,
            "rf_time_bandwidth_product": self._shared_rf_shape_parameter(prefix),
            "rf_apodization": getattr(self, f"{prefix}_rf_apodization").value(),
            "rf_slr_sharpness": getattr(self, f"{prefix}_rf_slr_sharpness").value(),
            "rf_frequency_offset_hz": getattr(self, f"{prefix}_rf_offset_hz").value(),
        }
        if pulse_type == "designer":
            if self._rf_designer_pulse_data is None:
                raise ValueError(self._rf_designer_pulse_error)
            data = self._rf_designer_pulse_data
            parameters.update(
                rf_duration_s=data["duration_s"],
                rf_custom_waveform_hz=tuple(
                    complex(value) for value in data["waveform_hz"]
                ),
                rf_custom_raster_s=data["raster_s"],
                rf_custom_flip_angle_deg=data["flip_angle_deg"],
                rf_custom_name=data["name"],
                rf_frequency_offset_hz=data["frequency_offset_hz"],
            )
        elif pulse_type == "spectral_spatial":
            if self._spectral_spatial_pulse_data is None:
                raise ValueError(self._spectral_spatial_pulse_error)
            pulse = self._spectral_spatial_pulse_data
            if pulse.nucleus != self.nucleus.currentText():
                raise ValueError(
                    f"The spectral-spatial pulse was designed for {pulse.nucleus}, "
                    f"but Sequence Mode currently uses {self.nucleus.currentText()}. "
                    "Open the SPSP designer and redesign the pulse."
                )
            if self._spectral_spatial_reference_mismatch(pulse, prefix):
                raise ValueError(
                    "The sequence reference, B0 or RF carrier changed after this "
                    "metabolite-targeted spectral-spatial pulse was designed. "
                    "Open the SPSP designer once to recalculate the peak offsets "
                    "and redesign the pulse."
                )
            parameters.update(
                rf_duration_s=pulse.duration_s,
                rf_time_bandwidth_product=(pulse.spatial_time_bandwidth_product),
                rf_spectral_spatial_pulse=pulse.to_dict(),
            )
            if (
                self._spectral_spatial_schedule_supported(prefix)
                and self._spectral_spatial_schedule.entries
            ):
                parameters.update(
                    rf_spectral_spatial_library=(
                        self._spectral_spatial_pulse_library.to_dict()
                    ),
                    rf_spectral_spatial_schedule=(
                        self._spectral_spatial_schedule.to_dict()
                    ),
                )
        return parameters

    @staticmethod
    def _acquisition_interval_spin():
        widget = QDoubleSpinBox()
        widget.setRange(0.0, 100_000_000.0)
        widget.setDecimals(3)
        widget.setSingleStep(100.0)
        widget.setValue(0.0)
        widget.setSuffix(" ms")
        widget.setSpecialValueText("Back-to-back")
        widget.setToolTip(
            "Start-to-start interval between complete images, volumes, or "
            "measurements. Back-to-back uses the shortest possible interval."
        )
        return widget

    @staticmethod
    def _optional_acquisition_interval_s(widget):
        value_ms = float(widget.value())
        return None if value_ms <= 0.0 else value_ms / 1000.0

    @staticmethod
    def _slice_orientation_combo():
        combo = QComboBox()
        combo.addItem("Axial (XY)", ("+x", "+y", "+z"))
        combo.addItem("Coronal (XZ)", ("+x", "+z", "-y"))
        combo.addItem("Sagittal (YZ)", ("+y", "+z", "+x"))
        combo.addItem("Custom", None)
        combo.setToolTip(
            "Choose a common scanner-plane preset. Read and phase directions "
            "remain separately editable below."
        )
        return combo

    @staticmethod
    def _gradient_axis_combo():
        combo = QComboBox()
        for axis in ("x", "y", "z"):
            combo.addItem(f"+{axis.upper()}", f"+{axis}")
            combo.addItem(f"-{axis.upper()}", f"-{axis}")
        return combo

    def _two_dimensional_orientation_controls(self, prefix):
        preset = self._slice_orientation_combo()
        preset.setObjectName(f"{prefix}_slice_orientation")
        read = self._gradient_axis_combo()
        read.setObjectName(f"{prefix}_read_gradient_axis")
        read.setToolTip(
            "Physical scanner axis and polarity used for the readout gradient"
        )
        phase = self._gradient_axis_combo()
        phase.setObjectName(f"{prefix}_phase_gradient_axis")
        phase.setToolTip(
            "Physical scanner axis and polarity used for the phase-encoding gradient"
        )
        phase.setCurrentIndex(2)
        slice_axis = QLabel()
        slice_axis.setObjectName(f"{prefix}_slice_gradient_axis")
        slice_axis.setWordWrap(True)
        slice_axis.setToolTip(
            "Automatically derived as Read × Phase so the encoding frame stays "
            "right-handed"
        )
        return preset, read, phase, slice_axis

    def _three_dimensional_orientation_controls(
        self,
        prefix,
        *,
        default_read_axis="+x",
        default_phase_axis="+y",
    ):
        read = self._gradient_axis_combo()
        read.setObjectName(f"{prefix}_read_gradient_axis")
        self._set_combo_data(read, default_read_axis)
        read.setToolTip(
            "Physical scanner axis and polarity used for the logical read direction"
        )
        phase = self._gradient_axis_combo()
        phase.setObjectName(f"{prefix}_phase_gradient_axis")
        self._set_combo_data(phase, default_phase_axis)
        phase.setToolTip(
            "Physical scanner axis and polarity used for the logical phase direction"
        )
        partition = QLabel()
        partition.setObjectName(f"{prefix}_partition_gradient_axis")
        partition.setWordWrap(True)
        partition.setToolTip(
            "Automatically derived as Read × Phase so the encoding frame stays "
            "right-handed"
        )
        return read, phase, partition

    def _update_three_dimensional_orientation_state(self, read, phase, partition):
        frame = EncodingFrame.from_read_phase_axes(
            str(read.currentData()), str(phase.currentData())
        )
        partition_code = frame.axis_codes[2]
        partition.setText(f"{partition_code.upper()} — derived as Read × Phase")

    def _connect_three_dimensional_orientation_controls(
        self, read, phase, partition, changed_callback
    ):
        def axes_changed(changed):
            read_axis = str(read.currentData())
            phase_axis = str(phase.currentData())
            if read_axis[-1:] == phase_axis[-1:]:
                other = phase if changed is read else read
                occupied_axis = str(changed.currentData())[-1:]
                replacement = next(
                    f"+{axis}" for axis in ("x", "y", "z") if axis != occupied_axis
                )
                previous = other.blockSignals(True)
                self._set_combo_data(other, replacement)
                other.blockSignals(previous)
            self._update_three_dimensional_orientation_state(read, phase, partition)
            changed_callback()

        read.currentIndexChanged.connect(lambda *_: axes_changed(read))
        phase.currentIndexChanged.connect(lambda *_: axes_changed(phase))
        self._update_three_dimensional_orientation_state(read, phase, partition)

    @staticmethod
    def _set_combo_data(combo, value):
        index = combo.findData(value)
        if index >= 0:
            combo.setCurrentIndex(index)

    @staticmethod
    def _plane_name_for_slice_axis(axis_code):
        return {
            "x": "Sagittal (YZ)",
            "y": "Coronal (XZ)",
            "z": "Axial (XY)",
        }[str(axis_code)[-1].lower()]

    def _update_two_dimensional_orientation_state(
        self, preset, read, phase, slice_axis
    ):
        read_axis = str(read.currentData())
        phase_axis = str(phase.currentData())
        try:
            frame = EncodingFrame.from_read_phase_axes(read_axis, phase_axis)
        except ValueError:
            slice_axis.setText("Invalid — Read and Phase must use different axes")
            set_tone(slice_axis, "error")
            target_preset = preset.findText("Custom")
        else:
            read_code, phase_code, partition_code = frame.axis_codes
            plane = self._plane_name_for_slice_axis(partition_code)
            slice_axis.setText(
                f"{partition_code.upper()} — {plane} (derived as Read × Phase)"
            )
            slice_axis.setStyleSheet("")
            target_preset = preset.findText("Custom")
            for index in range(preset.count()):
                axes = preset.itemData(index)
                if axes is not None and tuple(axes[:2]) == (read_code, phase_code):
                    target_preset = index
                    break
        previous = preset.blockSignals(True)
        preset.setCurrentIndex(target_preset)
        preset.blockSignals(previous)

    def _connect_two_dimensional_orientation_controls(
        self, preset, read, phase, slice_axis, changed_callback
    ):
        def preset_changed(*_):
            axes = preset.currentData()
            if axes is not None:
                read_previous = read.blockSignals(True)
                phase_previous = phase.blockSignals(True)
                self._set_combo_data(read, axes[0])
                self._set_combo_data(phase, axes[1])
                read.blockSignals(read_previous)
                phase.blockSignals(phase_previous)
            self._update_two_dimensional_orientation_state(
                preset, read, phase, slice_axis
            )
            changed_callback()

        def axes_changed(changed):
            read_axis = str(read.currentData())
            phase_axis = str(phase.currentData())
            if read_axis[-1:] == phase_axis[-1:]:
                other = phase if changed is read else read
                occupied_axis = str(changed.currentData())[-1:]
                replacement = next(
                    f"+{axis}" for axis in ("x", "y", "z") if axis != occupied_axis
                )
                previous = other.blockSignals(True)
                self._set_combo_data(other, replacement)
                other.blockSignals(previous)
            self._update_two_dimensional_orientation_state(
                preset, read, phase, slice_axis
            )
            changed_callback()

        preset.currentIndexChanged.connect(preset_changed)
        read.currentIndexChanged.connect(lambda *_: axes_changed(read))
        phase.currentIndexChanged.connect(lambda *_: axes_changed(phase))
        self._update_two_dimensional_orientation_state(preset, read, phase, slice_axis)

    def _active_sequence_parameter_group(self):
        """Return the visible generated-sequence form without naming a sequence."""
        controls = self.controls_scroll.widget()
        if controls is None:
            return None
        for group in controls.findChildren(
            QGroupBox, options=Qt.FindDirectChildrenOnly
        ):
            if group.isHidden() or not isinstance(group.layout(), QFormLayout):
                continue
            if group.isAncestorOf(self.object_source):
                continue
            return group
        return None

    @staticmethod
    def _plain_parameter_label(text):
        text = html.unescape(re.sub(r"<[^>]+>", "", str(text or "")))
        return " ".join(text.replace("&", "").split())

    def _fold_advanced_rows(self):
        """Move rarely changed rows of each sequence form into "Advanced".

        Gradient directions and spoiler details keep their labels and stay
        loopable; the folded state is remembered per sequence group.
        """
        rows_by_group = {}
        for name, widget in vars(self).items():
            if not isinstance(widget, QWidget) or not _ADVANCED_ROW_PATTERN.search(
                name
            ):
                continue
            group = widget.parentWidget()
            form = group.layout() if isinstance(group, QGroupBox) else None
            if not isinstance(form, QFormLayout):
                continue
            row, _role = form.getWidgetPosition(widget)
            if row >= 0:
                rows_by_group.setdefault(group, []).append((row, widget))
        group_names = {
            id(widget): name
            for name, widget in vars(self).items()
            if isinstance(widget, QGroupBox)
        }
        self.advanced_sections = {}
        for group, rows in rows_by_group.items():
            form = group.layout()
            body = QWidget()
            advanced_form = _left_aligned_form(body)
            advanced_form.setContentsMargins(0, 0, 0, 0)
            for _row, field in sorted(rows, key=lambda item: item[0]):
                taken = form.takeRow(field)
                label = taken.labelItem.widget() if taken.labelItem else None
                if label is not None:
                    advanced_form.addRow(label, field)
                else:
                    advanced_form.addRow(field)
            name = group_names.get(id(group), group.objectName() or "sequence")
            section = CollapsibleSection(
                body,
                "Advanced",
                expanded=False,
                settings=self.app_settings,
                key=f"sequence/{name}",
            )
            section.header.setToolTip(
                "Show or hide gradient directions and spoiler details"
            )
            form.addRow(section)
            self.advanced_sections[name] = section

    def _form_label_for_parameter(self, group, widget):
        forms = []
        if isinstance(group.layout(), QFormLayout):
            forms.append(group.layout())
        forms.extend(group.findChildren(QFormLayout))
        for form in forms:
            label = form.labelForField(widget)
            if isinstance(label, QLabel):
                text = self._plain_parameter_label(label.text())
                if text:
                    return text
        return ""

    def _sequence_loop_parameters(self):
        """Discover loopable controls without knowing the active sequence type."""
        parameters = [
            _SequenceLoopParameter(
                key="__rf_scale__",
                label="RF / flip-angle scale (all pulses)",
                unit="×",
                minimum=0.0,
                maximum=10.0,
                decimals=4,
            ),
            _SequenceLoopParameter(
                key="sequence_reference_ppm",
                label="Sequence reference",
                unit="ppm",
                minimum=float(self.sequence_reference_ppm.minimum()),
                maximum=float(self.sequence_reference_ppm.maximum()),
                decimals=int(self.sequence_reference_ppm.decimals()),
                widget=self.sequence_reference_ppm,
            ),
            _SequenceLoopParameter(
                key="simulation_timestep_us",
                label="Simulation time resolution",
                unit="µs",
                minimum=float(self.simulation_timestep_us.minimum()),
                maximum=float(self.simulation_timestep_us.maximum()),
                decimals=int(self.simulation_timestep_us.decimals()),
                widget=self.simulation_timestep_us,
            ),
        ]
        group = self._active_sequence_parameter_group()
        if group is None:
            return parameters

        discovered = self._form_loop_parameters(group, category="sequence")
        discovered.extend(self._spectral_target_loop_parameters(group))
        # Flip-angle controls are the most common loop target. The remaining
        # controls retain construction order, which follows their form order.
        discovered.sort(
            key=lambda parameter: (0 if "flip angle" in parameter.label.lower() else 1,)
        )
        parameters.extend(discovered)
        return parameters

    def _spectral_target_loop_parameters(self, group):
        """Per-metabolite RF/receiver offsets and flip angles of a target table."""
        table = self.ss_bssfp_target_table
        if not group.isAncestorOf(table) or not table.isVisibleTo(group):
            return []
        return [
            _SequenceLoopParameter(
                key=key,
                label=label,
                unit=self._plain_parameter_label(spin.suffix()),
                minimum=float(spin.minimum()),
                maximum=float(spin.maximum()),
                decimals=int(spin.decimals()),
                widget=spin,
                category="sequence",
            )
            for key, label, spin in table.loop_controls()
        ]

    def _form_loop_parameters(self, group, *, category):
        """Return the enabled numeric controls of ``group`` as loop parameters."""
        discovered = []
        seen_widgets = set()
        for key, widget in vars(self).items():
            if not isinstance(widget, (QSpinBox, QDoubleSpinBox)):
                continue
            if widget in seen_widgets or not group.isAncestorOf(widget):
                continue
            if not widget.isEnabled() or not _shown_within(widget, group):
                continue
            seen_widgets.add(widget)
            label = self._form_label_for_parameter(group, widget)
            if not label:
                label = " ".join(part.capitalize() for part in key.split("_"))
            suffix = self._plain_parameter_label(widget.suffix())
            discovered.append(
                _SequenceLoopParameter(
                    key=key,
                    label=label,
                    unit=suffix,
                    minimum=float(widget.minimum()),
                    maximum=float(widget.maximum()),
                    decimals=(
                        int(widget.decimals())
                        if isinstance(widget, QDoubleSpinBox)
                        else 0
                    ),
                    integer=isinstance(widget, QSpinBox),
                    widget=widget,
                    category=category,
                )
            )
        labels = {}
        for parameter in discovered:
            labels[parameter.label] = labels.get(parameter.label, 0) + 1
        return [
            (
                replace(parameter, label=f"{parameter.label} ({parameter.key})")
                if labels[parameter.label] > 1
                else parameter
            )
            for parameter in discovered
        ]

    def _phantom_loop_parameters(self):
        """Discover loopable properties of the object selected for simulation."""
        source_index = self.object_source.currentIndex()
        if source_index == 1:
            return self._form_loop_parameters(
                self.built_in_properties_group, category="phantom"
            )
        if source_index != 0:
            return []
        try:
            authored = phantom_loop_parameters(self._selected_designed_phantom())
        except Exception:
            # A phantom with an unreadable designer configuration simply
            # offers no phantom loop parameters.
            return []
        return [
            _SequenceLoopParameter(
                key=item.key,
                label=item.label,
                unit=item.unit,
                minimum=item.minimum,
                maximum=item.maximum,
                decimals=item.decimals,
                integer=item.integer,
                category="phantom",
                phantom_key=item.key,
                value=item.value,
            )
            for item in authored
        ]

    def _probe_loop_parameters(self):
        """Discover the numeric spin-probe settings while a probe is selected."""
        if self.object_source.currentIndex() != 2:
            return []
        return self._form_loop_parameters(self.probe_controls, category="probe")

    def _parameter_loop_parameters(self):
        category = self.parameter_loop_category.currentData()
        if category == "phantom":
            return self._phantom_loop_parameters()
        if category == "probe":
            return self._probe_loop_parameters()
        return self._sequence_loop_parameters()

    def _update_parameter_loop_parameter_info(self, has_parameters):
        category = self.parameter_loop_category.currentData()
        source_index = self.object_source.currentIndex()
        probe_runs = " Every value runs a spin probe." if source_index == 2 else ""
        if category == "sequence":
            text = (
                "Controls of the active sequence form plus the RF/flip-angle "
                "scale, sequence reference and simulation time resolution. "
                "The phantom stays fixed." + probe_runs
            )
        elif category == "probe":
            text = (
                "Settings of the spin probe configuration. The sequence stays "
                "fixed; every value runs a spin probe."
                if source_index == 2
                else "Select Spin probe as the simulated object to loop over "
                "spin probe settings."
            )
        elif source_index == 2:
            text = (
                "Spin probe mode has no simulation phantom. Select a phantom or "
                "the built-in quick object."
            )
        elif source_index == 1:
            text = "Properties of the built-in quick object. The sequence stays fixed."
        elif has_parameters:
            text = (
                "Designer settings of the selected phantom. The phantom is rebuilt "
                "for every value; the Phantom tab keeps its original phantom and "
                "the sequence stays fixed."
            )
        else:
            text = (
                "The selected phantom has no designer settings or relaxation "
                "times to vary. Create it with the phantom designer or the mouse "
                "designer, or use the built-in quick object."
            )
        self.parameter_loop_parameter_info.setText(text)
        self.parameter_loop_probe_mode.setVisible(source_index == 2)
        form = self.parameter_loop_group.layout()
        label = form.labelForField(self.parameter_loop_probe_mode)
        if label is not None:
            label.setVisible(source_index == 2)
        self.parameter_loop_parameter.setToolTip(text)

    def _refresh_parameter_loop_parameters(self):
        if not hasattr(self, "parameter_loop_parameter"):
            return
        if self._parameter_loop_state is not None:
            return
        selected = self.parameter_loop_parameter.currentData()
        selected_key = getattr(selected, "key", None)
        previous = self.parameter_loop_parameter.blockSignals(True)
        self.parameter_loop_parameter.clear()
        selected_index = -1
        parameters = self._parameter_loop_parameters()
        for index, parameter in enumerate(parameters):
            self.parameter_loop_parameter.addItem(parameter.label, parameter)
            if parameter.key == selected_key:
                selected_index = index
        if selected_index >= 0:
            self.parameter_loop_parameter.setCurrentIndex(selected_index)
        self.parameter_loop_parameter.blockSignals(previous)
        self._update_parameter_loop_parameter_info(bool(parameters))
        self._parameter_loop_parameter_changed()
        self._update_run_action_availability()

    def prepare_parameter_loop_workspace(self):
        """Synchronize the on-demand loop editor with the active sequence."""
        self._refresh_parameter_loop_parameters()
        self._update_run_action_availability()

    def _parameter_loop_parameter_changed(self, *_):
        parameter = self.parameter_loop_parameter.currentData()
        if not isinstance(parameter, _SequenceLoopParameter):
            self.parameter_loop_button.setEnabled(False)
            return
        decimals = max(0, int(parameter.decimals))
        current = float(parameter.current_value())
        if np.isclose(current, 0.0):
            delta = max(
                10.0 ** (-decimals),
                (
                    float(parameter.widget.singleStep())
                    if parameter.widget is not None
                    else 0.25
                ),
            )
            start = max(parameter.minimum, current - 2.0 * delta)
            stop = min(parameter.maximum, current + 2.0 * delta)
        else:
            start = max(parameter.minimum, min(parameter.maximum, 0.5 * current))
            stop = max(parameter.minimum, min(parameter.maximum, 1.5 * current))
        self.parameter_loop_start.setValue(start)
        self.parameter_loop_stop.setValue(stop)
        self._update_parameter_loop_preview()
        self._update_run_action_availability()

    @staticmethod
    def _program_with_rf_scale(program, scale):
        """Scale every RF event while preserving all timing and acquisition data."""
        scale = float(scale)
        events = tuple(
            (
                replace(event, samples_hz=np.asarray(event.samples_hz) * scale)
                if isinstance(event, RFEvent)
                else event
            )
            for event in program.events
        )
        metadata = dict(program.metadata)
        metadata["ParameterLoopRFScale"] = scale
        return replace(program, events=events, metadata=metadata)

    def _parameter_loop_values(self, parameter):
        if self.parameter_loop_input_mode.currentData() == "manual":
            values = manual_parameter_loop_values(
                self.parameter_loop_manual_values.text()
            )
        else:
            values = parameter_loop_values(
                self.parameter_loop_formula.text(),
                self.parameter_loop_start.value(),
                self.parameter_loop_stop.value(),
                self.parameter_loop_steps.value(),
            )
        if parameter.integer:
            # QSpinBox uses signed 32-bit integers. Reject values it cannot
            # represent instead of silently overflowing or clipping them.
            limits = np.iinfo(np.int32)
            rounded = np.rint(values)
            if np.any(rounded < limits.min) or np.any(rounded > limits.max):
                raise ValueError("Integer parameter values must fit a 32-bit integer.")
            values = rounded.astype(np.int64)
        return values

    def _update_parameter_loop_preview(self, *_):
        parameter = self.parameter_loop_parameter.currentData()
        self.parameter_loop_plot_curve.clear()
        if not isinstance(parameter, _SequenceLoopParameter):
            self.parameter_loop_preview.setText("Select a loop parameter.")
            self.parameter_loop_plot.setTitle("Select a loop parameter")
            return
        self.parameter_loop_plot.setLabel(
            "left", "Parameter value", units=parameter.unit
        )
        try:
            values = self._parameter_loop_values(parameter)
        except ValueError as exc:
            self.parameter_loop_preview.setText(str(exc))
            self.parameter_loop_plot.setTitle("Enter valid loop values")
            return
        preview_parameter = replace(parameter, unit="")
        labels = [
            self._format_parameter_loop_value(preview_parameter, value)
            for value in values
        ]
        if len(labels) > 12:
            labels = labels[:6] + ["…"] + labels[-3:]
        text = ", ".join(labels)
        if parameter.unit:
            text += f" {parameter.unit}"
        self.parameter_loop_preview.setText(text)
        self.parameter_loop_plot.setTitle(parameter.label)
        self.parameter_loop_plot_curve.setData(np.arange(len(values)), values)
        ticks = np.unique(
            np.linspace(0, len(values) - 1, min(len(values), 6), dtype=int)
        )
        self.parameter_loop_plot.getAxis("bottom").setTicks(
            [[(int(index), str(index)) for index in ticks]]
        )
        self.parameter_loop_plot.autoRange()

    def _update_parameter_loop_input_controls(self, *_):
        manual = self.parameter_loop_input_mode.currentData() == "manual"
        locked = self._parameter_loop_state is not None
        self.parameter_loop_manual_values.setEnabled(manual and not locked)
        for control in (
            self.parameter_loop_formula,
            self.parameter_loop_start,
            self.parameter_loop_stop,
            self.parameter_loop_steps,
        ):
            control.setEnabled(not manual and not locked)
        self.parameter_loop_help.setText(
            "One run per value, in the entered order. Integer parameters are rounded."
            if manual
            else "The formula maps evenly spaced x values. Integer parameters "
            "are rounded."
        )
        disk = self.parameter_loop_output_mode.currentData() == "disk"
        self.parameter_loop_output_directory.setEnabled(disk and not locked)
        self.parameter_loop_output_browse.setEnabled(disk and not locked)
        self.parameter_loop_export_naming.setEnabled(disk and not locked)
        self.parameter_loop_write_notebook.setEnabled(disk and not locked)
        self.parameter_loop_export_naming._update_controls()
        self.parameter_loop_storage_help.setText(
            "Save each run as a .blochproj; keep only the current result in RAM."
            if disk
            else "Completed runs stay in Simulations until the app closes."
        )
        self._update_parameter_loop_preview()

    def _update_parameter_loop_naming_preview(self, *_):
        self.parameter_loop_export_naming.set_preview_context(
            self.parameter_loop_output_directory.text(),
            [
                (
                    f"parameter_loop_DATE_TIME_ID_{index:03d}_parameter_value",
                    "DATE_TIME",
                )
                for index in range(1, 4)
            ],
        )

    def _browse_parameter_loop_output_directory(self):
        directory = QFileDialog.getExistingDirectory(
            self,
            "Save parameter loop results",
            self.parameter_loop_output_directory.text()
            or str(self._export_directory()),
        )
        if directory:
            self.parameter_loop_output_directory.setText(directory)

    def _set_parameter_loop_controls_locked(self, locked):
        for control in (
            self.sequence_source,
            self.object_source,
            self.parameter_loop_category,
            self.parameter_loop_parameter,
            self.parameter_loop_probe_mode,
            self.parameter_loop_input_mode,
            self.parameter_loop_output_mode,
            self.probe_controls,
        ):
            control.setEnabled(not locked)
        self._update_parameter_loop_input_controls()
        group = self._active_sequence_parameter_group()
        if group is not None:
            group.setEnabled(not locked)
        self.built_in_properties_group.setEnabled(
            not locked and self.object_source.currentIndex() == 1
        )
        self.parameter_loop_button.setEnabled(False if locked else True)

    def _start_parameter_loop(self):
        if self._parameter_loop_state is not None:
            return
        parameter = self.parameter_loop_parameter.currentData()
        if not isinstance(parameter, _SequenceLoopParameter):
            QMessageBox.warning(self, "Parameter loop", "Select a loop parameter.")
            return
        try:
            values = self._parameter_loop_values(parameter)
            output_directory = None
            file_namer = None
            if self.parameter_loop_output_mode.currentData() == "disk":
                naming = self.parameter_loop_export_naming.options()
                directory = self.parameter_loop_output_directory.text().strip()
                if not directory:
                    raise ValueError("Choose an output folder for the loop results.")
                output_directory = Path(directory).expanduser().resolve()
                output_directory.mkdir(parents=True, exist_ok=True)
                # Check write access before starting an expensive simulation.
                with tempfile.TemporaryFile(dir=output_directory):
                    pass
                file_namer = ProjectExportNamer(output_directory, naming)
        except (ValueError, OSError) as exc:
            QMessageBox.warning(self, "Parameter loop", str(exc))
            return
        if self.sequence_source.currentIndex() in self.CONFIGURABLE_SOURCES:
            if not self._ensure_current_generated_sequence():
                self._show_generation_error_dialog()
                return
        if self.program is None:
            QMessageBox.warning(
                self, "No sequence", "Load or generate a sequence first."
            )
            return
        base_phantom = None
        if parameter.phantom_key is not None:
            # Every value rebuilds this snapshot, so edits in the Phantom tab
            # during the loop cannot leak into later runs.
            base_phantom = (
                self._selected_designed_phantom()
                if self.object_source.currentIndex() == 0
                else None
            )
            available = (
                {item.key for item in phantom_loop_parameters(base_phantom)}
                if base_phantom is not None
                else set()
            )
            if parameter.phantom_key not in available:
                QMessageBox.warning(
                    self,
                    "Parameter loop",
                    "The selected phantom no longer provides this parameter. "
                    "Select the loop parameter again.",
                )
                self._refresh_parameter_loop_parameters()
                return

        manual = self.parameter_loop_input_mode.currentData() == "manual"
        loop_id = uuid4().hex[:8]
        self._parameter_loop_state = {
            "parameter": parameter,
            "base_phantom": base_phantom,
            "values": values,
            "output_directory": output_directory,
            "file_namer": file_namer,
            "loop_id": loop_id,
            "write_notebook": (
                output_directory is not None
                and self.parameter_loop_write_notebook.isChecked()
            ),
            "probe_mode": (
                self.parameter_loop_probe_mode.currentData()
                if self.object_source.currentIndex() == 2
                else None
            ),
            "output_prefix": (
                f"parameter_loop_{datetime.now().strftime('%Y%m%d_%H%M%S')}_"
                f"{loop_id}"
            ),
            "saved": 0,
            "input_mode": self.parameter_loop_input_mode.currentData(),
            "manual_values": (
                self.parameter_loop_manual_values.text().strip() if manual else None
            ),
            "formula": None if manual else self.parameter_loop_formula.text().strip(),
            "x_values": (
                None
                if manual
                else np.linspace(
                    self.parameter_loop_start.value(),
                    self.parameter_loop_stop.value(),
                    self.parameter_loop_steps.value(),
                )
            ),
            "index": 0,
            "completed": 0,
            "cancel_requested": False,
            "base_program": self.program,
            "current_value": None,
        }
        self._set_parameter_loop_controls_locked(True)
        self.run_button.setEnabled(False)
        self.export_button.setEnabled(False)
        self.cancel_button.setEnabled(True)
        self._loop_progress = LoopProgressEstimator(time.monotonic(), len(values))
        self.loop_progress.setRange(0, RUN_PROGRESS_SCALE)
        self.loop_progress.setValue(0)
        self.loop_progress.show()
        self.simulation_time_timer.start()
        self._update_run_progress_display()
        self._run_parameter_loop_iteration()

    def _run_parameter_loop_iteration(self):
        state = self._parameter_loop_state
        if state is None:
            return
        if state["cancel_requested"] or state["index"] >= len(state["values"]):
            self._finish_parameter_loop(cancelled=state["cancel_requested"])
            return
        parameter = state["parameter"]
        requested_value = state["values"][state["index"]]
        if parameter.phantom_key is not None:
            actual_value = float(requested_value)
            self._status_update(
                f"Rebuilding phantom for {parameter.label} = "
                f"{self._format_parameter_loop_value(parameter, actual_value)}"
            )
            try:
                self._parameter_loop_phantom = phantom_with_parameter(
                    state["base_phantom"], parameter.phantom_key, actual_value
                )
            except Exception as exc:
                self._finish_parameter_loop(error=f"Phantom rebuild failed: {exc}")
                return
        elif parameter.widget is None:
            actual_value = float(requested_value)
            self.program = self._program_with_rf_scale(
                state["base_program"], actual_value
            )
            self._show_program(compiled=self._acquisition_compiled)
        else:
            value = (
                int(requested_value) if parameter.integer else float(requested_value)
            )
            # The form's default range is a convenient editing range, not a
            # constraint on a sweep. Expand it before assigning the value so
            # Qt and sequence generation receive the requested parameter.
            parameter.widget.setRange(
                min(parameter.widget.minimum(), value),
                max(parameter.widget.maximum(), value),
            )
            parameter.widget.setValue(value)
            actual_value = parameter.widget.value()
        state["current_value"] = float(actual_value)
        self._status_update(
            f"Preparing {parameter.label} = "
            f"{self._format_parameter_loop_value(parameter, actual_value)}"
        )
        started = (
            self._run_parameter_loop_probe()
            if state["probe_mode"] is not None
            else self._run()
        )
        if not started:
            self._finish_parameter_loop(
                error="The next loop simulation could not start."
            )

    def _run_parameter_loop_probe(self):
        """Start the configured spin probe for the current loop value."""
        state = self._parameter_loop_state
        if self.probe_worker is not None:
            # The previous probe emits its result just before its thread ends.
            self.probe_worker.wait()
        if state["probe_mode"] == "geometry":
            started = self._run_geometry_probe()
        else:
            started = self._run_spectral_probe()
        parameter = state["parameter"]
        if started and parameter.widget is not None:
            # Sequence generation may round the requested value.
            state["current_value"] = float(parameter.widget.value())
        return started

    @staticmethod
    def _format_parameter_loop_value(parameter, value):
        if parameter.integer:
            number = str(int(round(float(value))))
        else:
            number = f"{float(value):.{max(1, parameter.decimals)}g}"
        if not parameter.unit:
            return number
        separator = "" if parameter.unit in {"°", "×"} else " "
        return f"{number}{separator}{parameter.unit}"

    def _parameter_loop_metadata(self):
        state = self._parameter_loop_state
        if state is None or state["current_value"] is None:
            return None
        parameter = state["parameter"]
        metadata = {
            "loop_id": state["loop_id"],
            "category": parameter.category,
            "parameter_key": parameter.key,
            "parameter_label": parameter.label,
            "value": float(state["current_value"]),
            "unit": parameter.unit,
            "decimals": int(parameter.decimals),
            "integer": bool(parameter.integer),
            "input_mode": state["input_mode"],
            "index": int(state["index"]),
            "count": int(len(state["values"])),
        }
        if state["input_mode"] == "manual":
            metadata["manual_values"] = state["manual_values"]
        else:
            metadata.update(
                formula=state["formula"],
                x=float(state["x_values"][state["index"]]),
                x_start=float(state["x_values"][0]),
                x_stop=float(self.parameter_loop_stop.value()),
            )
        return metadata

    def _parameter_loop_iteration_finished(self):
        state = self._parameter_loop_state
        if state is None:
            return
        state["completed"] += 1
        state["index"] += 1
        if self._loop_progress is not None:
            self._loop_progress.run_finished(time.monotonic())
        if state["cancel_requested"] or state["index"] >= len(state["values"]):
            self._finish_parameter_loop(cancelled=state["cancel_requested"])
        else:
            QTimer.singleShot(0, self._run_parameter_loop_iteration)

    def _save_parameter_loop_run(self, run):
        state = self._parameter_loop_state
        parameter = state["parameter"]
        key = re.sub(r"[^A-Za-z0-9_-]", "_", parameter.key).strip("_")
        existing_stem = (
            f"{state['output_prefix']}_{state['index'] + 1:03d}_"
            f"{key}_{state['current_value']:g}"
        )
        try:
            filename = state["file_namer"].next_path(
                existing_stem, project_timestamp(run.created_at_utc)
            )
            snapshot = getattr(self.window(), "_session_run_project_arguments", None)
            arguments = (
                snapshot(run)
                if callable(snapshot)
                else {
                    "state": {"workspace_mode": "sequence"},
                    "phantom": run.state.get("phantom"),
                    "program": run.state.get("program"),
                    "sequence_result": run.result,
                }
            )
            worker = ParameterLoopSaveThread(filename, run, arguments)
            worker.finished.connect(self._parameter_loop_save_finished)
            self._parameter_loop_save_worker = worker
            self.cancel_button.setEnabled(True)
            self.export_button.setEnabled(False)
            self._progress_format_before_save = self.progress.format()
            self.progress.setFormat("Saving loop result…")
            self._status_update(f"Saving {filename.name}…")
            worker.start()
        except Exception as exc:
            self._parameter_loop_save_failed(run, str(exc))

    def _parameter_loop_save_finished(self):
        worker = self._parameter_loop_save_worker
        if worker is None:
            return
        self._parameter_loop_save_worker = None
        run, error = worker.simulation_run, worker.error
        worker.simulation_run = None
        worker.deleteLater()
        self.progress.setFormat(self._progress_format_before_save)
        if error:
            self._parameter_loop_save_failed(run, error)
            return
        state = self._parameter_loop_state
        if state is None:
            return
        state["saved"] += 1
        self.export_button.setEnabled(True)
        self._parameter_loop_iteration_finished()

    def _parameter_loop_save_failed(self, run, error):
        # Keep the unsaved run available for manual export and stop the loop.
        self._retain_session_simulation_run(run)
        self.export_button.setEnabled(True)
        self._finish_parameter_loop(error=f"Saving failed: {error}")
        QMessageBox.critical(
            self,
            "Parameter loop saving failed",
            f"{error}\n\nThe loop has stopped. Earlier project files remain saved. "
            "The unsaved result is retained in Simulations for manual export.",
        )

    def _wait_for_parameter_loop_save(self):
        worker = self._parameter_loop_save_worker
        if worker is not None:
            worker.wait()

    def _finish_parameter_loop(self, *, cancelled=False, error=""):
        state = self._parameter_loop_state
        if state is None:
            return
        completed = int(state["completed"])
        total = int(len(state["values"]))
        notebook_note = ""
        if state["write_notebook"] and state["saved"]:
            try:
                notebook = write_project_loader_notebook(
                    state["output_directory"], loop_id=state["loop_id"]
                )
                notebook_note = f"; notebook {notebook.name} written"
                if state["probe_mode"] is not None:
                    probe_notebook = write_probe_loader_notebook(
                        state["output_directory"], loop_id=state["loop_id"]
                    )
                    notebook_note += (
                        f"; spin-probe notebook {probe_notebook.name} written"
                    )
            except OSError as exc:
                notebook_note = f"; notebook could not be written: {exc}"
        self._parameter_loop_state = None
        self._parameter_loop_phantom = None
        loop_progress = self._loop_progress
        self._loop_progress = None
        if self._run_progress is None:
            self.simulation_time_timer.stop()
        loop_elapsed = (
            ""
            if loop_progress is None
            else " in " + _format_duration(time.monotonic() - loop_progress.started_at)
        )
        if error or cancelled:
            self.loop_progress.setFormat(
                f"Loop {'stopped' if error else 'cancelled'} after "
                f"{completed}/{total} runs{loop_elapsed}"
            )
        else:
            self.loop_progress.setValue(self.loop_progress.maximum())
            self.loop_progress.setFormat(
                f"Loop complete · {completed}/{total} runs{loop_elapsed}"
            )
        self._set_parameter_loop_controls_locked(False)
        self._update_run_action_availability()
        QTimer.singleShot(0, self._update_run_action_availability)
        self.cancel_button.setEnabled(False)
        if error:
            self.status.setText(
                f"Parameter loop stopped after {completed}/{total}: {error}"
                f"{notebook_note}"
            )
        elif cancelled:
            self.status.setText(
                f"Parameter loop cancelled after {completed}/{total} runs"
                f"{notebook_note}"
            )
        else:
            if state["output_directory"] is not None:
                self.status.setText(
                    f"Parameter loop complete — {state['saved']} projects saved to "
                    f"{state['output_directory']}; only the current result kept in RAM"
                    f"{notebook_note}"
                )
            else:
                self.status.setText(
                    f"Parameter loop complete — {completed} simulations retained in "
                    "Session simulations; select a run in Reconstruction Explorer"
                )

    def _parameter_loop_prefix(self):
        state = self._parameter_loop_state
        if state is None:
            return ""
        return f"Loop {state['index'] + 1}/{len(state['values'])} · "

    def _object_source_changed(self, *_):
        """Expose controls only for the object source that actually owns them."""
        source_index = self.object_source.currentIndex()
        phantom_selected = source_index == 0
        built_in_selected = source_index == 1
        probe_selected = source_index == 2
        self.object_type.blockSignals(True)
        if phantom_selected:
            self.object_type.setCurrentIndex(0)
        elif built_in_selected and self.object_type.currentIndex() == 0:
            self.object_type.setCurrentIndex(1)
        self.object_type.blockSignals(False)
        for widget in self._built_in_object_widgets:
            widget.setEnabled(built_in_selected)
        self.built_in_properties_group.setVisible(built_in_selected)
        self.built_in_properties_group.setEnabled(built_in_selected)
        self.phantom_summary.hide()
        self.phantom_summary_label.hide()
        self.frequency_reference_info.hide()
        self.frequency_reference_label.hide()
        self.open_phantom_button.setVisible(phantom_selected)
        self.probe_group.setVisible(probe_selected)
        self._update_run_action_availability()
        loop_category = getattr(self, "parameter_loop_category", None)
        if loop_category is not None and loop_category.currentData() != "phantom":
            # Probe settings and the probe-run choice follow the object source.
            self._refresh_parameter_loop_parameters()
        self.refresh_object_summary()
        self._update_all_ernst_controls()
        self._update_frequency_reference_info()
        self._update_spoiling_quality()
        if probe_selected:
            phantom = self._loaded_designed_phantom()
            if isinstance(phantom, (SpectralPhantom, DynamicSpectralPhantom)):
                self.field_strength_t.setValue(phantom.field_strength)
                nucleus_index = self.nucleus.findText(phantom.nucleus)
                if nucleus_index >= 0:
                    self.nucleus.setCurrentIndex(nucleus_index)
                self._apply_probe_defaults_from_phantom(phantom)

    def _update_probe_button_hints(self, probe_selected):
        """Say on the probe buttons what a click does or why they are dimmed."""
        if not probe_selected:
            hint = (
                "Click to select <b>Spin probe</b> as <b>Source</b> under "
                "Simulation object and edit the probe settings; click again "
                "to run the probe."
            )
        elif self.program is None:
            hint = "Generate or load a sequence first."
        else:
            hint = ""
        for button, action in (
            (
                self.run_probe_button,
                "Probe the sequence response over a range of frequency offsets.",
            ),
            (
                self.run_geometry_probe_button,
                "Probe the sequence response over a range of positions.",
            ),
        ):
            button.setToolTip(action if not hint else f"{action}<br><br>{hint}")

    def _update_run_action_availability(self):
        """Dim actions that do not apply to the selected simulation object."""
        probe_selected = self.object_source.currentIndex() == 2
        probe_running = self.probe_worker is not None and self.probe_worker.isRunning()
        sequence_running = self.worker is not None and self.worker.isRunning()
        loop_running = self._parameter_loop_state is not None
        idle = (
            not probe_running
            and not sequence_running
            and not loop_running
            and not self._run_waiting_for_generation
        )
        # With another source a click switches to the spin probe instead.
        probe_available = idle and (not probe_selected or self.program is not None)
        self.run_probe_button.setEnabled(probe_available)
        self.run_geometry_probe_button.setEnabled(probe_available)
        self._update_probe_button_hints(probe_selected)
        self.run_button.setEnabled(
            not probe_selected and self.program is not None and idle
        )
        self.parameter_loop_button.setEnabled(
            isinstance(
                self.parameter_loop_parameter.currentData(),
                _SequenceLoopParameter,
            )
            and idle
        )

    def _selected_designed_phantom(self):
        phantom = self._loaded_designed_phantom()
        if phantom is not None:
            return phantom
        return self._default_sequence_phantom()

    def _loaded_designed_phantom(self):
        """Return the Phantom-tab phantom without the automatic default.

        Sequence design inputs (RF plans, spoiler voxel sizes, SS-bSSFP peak
        offsets, probe defaults) use this, because the default sphere's grid
        itself follows the generated sequence.
        """
        main_window = self.window()
        phantom_widget = getattr(main_window, "phantom_widget", None)
        return getattr(phantom_widget, "current_phantom", None)

    def _default_sequence_phantom(self):
        """Return the on-resonance sphere used while the Phantom tab is empty.

        The sphere is rebuilt only when nucleus, sequence reference or the
        encoded grid change, so the many callers that inspect the selected
        phantom share one cached object.
        """
        if not hasattr(self, "sequence_reference_ppm"):
            return None
        nucleus = self.nucleus.currentText()
        if nucleus not in DEFAULT_COMPOUNDS:
            return None
        geometry = (
            self._sequence_geometry()
            if getattr(self, "program", None) is not None
            else None
        )
        if geometry is None:
            side_m, cells = default_phantom_grid()
        elif (
            self.program.metadata.get("definitions", {}).get("TrajectoryType")
            == "single_voxel_press"
        ):
            # PRESS encodes no grid: the sphere is sized around the selected
            # voxel so the whole voxel lies inside the object.
            center = tuple(getattr(geometry, "in_plane_center_m", None) or (0.0,) * 2)
            slices = tuple(geometry.slice_positions_m) or (0.0,)
            side_m, cells = default_single_voxel_grid(
                (*geometry.fov_m[:2], geometry.slice_thickness_m),
                (*center[:2], max(slices, key=abs)),
            )
        else:
            side_m, cells = default_phantom_grid(
                geometry.fov_m,
                geometry.matrix,
                geometry.frame,
                slice_thickness_m=geometry.slice_thickness_m,
                slice_normal=geometry.frame[:, 2],
            )
        reference_ppm = round(float(self.sequence_reference_ppm.value()), 6)
        key = (nucleus, reference_ppm, round(side_m, 9), cells)
        cached = getattr(self, "_default_phantom_cache", None)
        if cached is None or cached[0] != key:
            phantom = build_default_phantom(
                nucleus,
                field_strength_t=self.field_strength_t.value(),
                sequence_reference_ppm=reference_ppm,
                side_m=side_m,
                matrix=cells,
            )
            cached = (key, phantom)
            self._default_phantom_cache = cached
        phantom = cached[1]
        phantom.field_strength = self.field_strength_t.value()
        return phantom

    def refresh_object_summary(self, *_):
        """Refresh the read-only summary of the shared Phantom-tab object."""
        loop_category = getattr(self, "parameter_loop_category", None)
        if loop_category is not None and loop_category.currentData() == "phantom":
            self._refresh_parameter_loop_parameters()
        if self.object_source.currentIndex() != 0:
            self._update_simulation_object_table()
            self._update_spoiling_quality()
            return
        phantom = self._selected_designed_phantom()
        if phantom is None:
            self.phantom_summary.setText(
                "No phantom selected. Create or load one in the Phantom tab."
            )
            self._update_simulation_object_table()
            auto_changed = self._apply_flash_auto_spoilers()
            self._update_flash_spoiler_info()
            self._update_spoiling_quality()
            if (
                auto_changed
                and self.sequence_source.currentIndex() == self.FLASH_SOURCE
            ):
                self._request_generated_sequence_refresh()
            self._phantom_relaxation_changed()
            return
        active = np.asarray(phantom.mask, dtype=bool)
        if isinstance(
            phantom, (SpectralPhantom, DynamicSpectralPhantom)
        ) and not is_default_phantom(phantom):
            self.field_strength_t.setValue(phantom.field_strength)
            nucleus_index = self.nucleus.findText(phantom.nucleus)
            if nucleus_index >= 0:
                self.nucleus.setCurrentIndex(nucleus_index)
            self._apply_probe_defaults_from_phantom(phantom)
        t1 = np.asarray(phantom.t1_map)[active] * 1000.0
        t2 = np.asarray(phantom.t2_map)[active] * 1000.0
        fov_mm = " × ".join(f"{value * 1000:.4g}" for value in phantom.fov)
        relaxation_text = (
            f"T1 {t1.min():.4g}–{t1.max():.4g} ms; "
            f"T2/T2* {t2.min():.4g}–{t2.max():.4g} ms"
            if t1.size and t2.size
            else "No active tissue voxels"
        )
        b0_text = ""
        if isinstance(phantom, SpectralPhantom):
            b0_hz = phantom.get_b0_offset_map_hz(
                phantom.field_strength, phantom.nucleus
            )
        elif isinstance(phantom, DynamicSpectralPhantom):
            b0_hz = phantom.b0_offset_hz(phantom.field_strength, phantom.nucleus)
        else:
            b0_hz = None
        if b0_hz is not None:
            active_b0 = np.asarray(b0_hz, dtype=float)[active]
            if active_b0.size:
                b0_text = (
                    f"\nB0 {phantom.field_strength:g} T {phantom.nucleus}; "
                    f"offset {active_b0.min():.4g}–{active_b0.max():.4g} Hz"
                )
        tx_map = getattr(phantom, "tx_sensitivity_map", None)
        rx_maps = getattr(phantom, "rx_sensitivity_maps", None)
        b1_text = ""
        if tx_map is not None:
            active_tx = np.abs(np.asarray(tx_map))[active]
            if active_tx.size:
                b1_text += f"\nB1+ |scale| {active_tx.min():.4g}–{active_tx.max():.4g}"
        if rx_maps is not None:
            rx_array = np.asarray(rx_maps)
            b1_text += f"; B1− {rx_array.shape[0]} receive channel(s)"
        self.phantom_summary.setText(
            f"{phantom.name}\n"
            f"{phantom.ndim}D, matrix {tuple(phantom.shape)}, "
            f"FOV {fov_mm} mm, {phantom.n_active} active voxels\n"
            f"{relaxation_text}{b0_text}{b1_text}"
        )
        auto_changed = self._apply_flash_auto_spoilers()
        self._update_flash_spoiler_info()
        if auto_changed and self.sequence_source.currentIndex() == self.FLASH_SOURCE:
            self._request_generated_sequence_refresh()
        self._update_ss_bssfp_spoiler_info()
        self._update_frequency_reference_info()
        self._update_spoiling_quality()
        if hasattr(self, "waveform_value_summary"):
            self._update_waveform_value_summary()
        self._phantom_relaxation_changed()

    def _mark_sequence_generation_pending(self):
        source_index = self.sequence_source.currentIndex()
        if source_index not in self.CONFIGURABLE_SOURCES:
            return
        self._sequence_generation_pending = True
        self._sequence_generation_failed = False
        self._sequence_revision += 1
        self._update_probe_stale_warning()
        self._schedule_geometry_refresh(sequence_only=True)
        self._update_generation_controls()
        generation = self._sequence_generation
        if generation is not None and self._sequence_generation_restarts(generation):
            self._show_generation_restart_message()
            self._emit_physical_b1_changed()
            return
        if self.program is None:
            preview_text = "No generated sequence is loaded yet."
        else:
            preview_text = "The timeline still shows the previously loaded sequence."
        self._show_sequence_message(
            "Sequence parameters changed. Click Generate sequence to refresh.\n"
            f"{preview_text}",
            in_status=True,
        )
        self._emit_physical_b1_changed()

    def _update_probe_stale_warning(self):
        stale = (
            self.probe_result is not None
            and self._probe_sequence_revision != self._sequence_revision
        )
        self.probe_stale_warning.setVisible(stale)

    def _request_generated_sequence_refresh(self):
        self._refresh_parameter_loop_parameters()
        if self._restoring_session_run:
            return False
        if self.sequence_source.currentIndex() not in self.CONFIGURABLE_SOURCES:
            return False
        self._mark_sequence_generation_pending()
        if self.sequence_live_preview.isChecked():
            return self._generate_selected_sequence()
        return False

    def _sequence_live_preview_changed(self, enabled):
        if enabled and self.sequence_source.currentIndex() in self.CONFIGURABLE_SOURCES:
            self._generate_selected_sequence()

    def _generate_sequence_clicked(self):
        self._generate_selected_sequence(self._generation_clicked_finished)

    def _generation_clicked_finished(self, success):
        if success is False:
            self._show_generation_error_dialog()

    def _generated_sequence_needs_reload(self):
        source_index = self.sequence_source.currentIndex()
        return source_index in self.CONFIGURABLE_SOURCES and (
            self.program is None
            or self._sequence_generation_pending
            or self._generated_sequence_source_index != source_index
        )

    def _ensure_current_generated_sequence(self):
        if self.sequence_source.currentIndex() not in self.CONFIGURABLE_SOURCES:
            return self.program is not None
        # A background generation may still replace the program, so callers
        # that need the sequence now generate it inline.
        if (
            self._sequence_generation is not None
            or self._generated_sequence_needs_reload()
        ):
            return self._reload_selected_generated_sequence()
        return True

    def _generated_sequence_loader(self, source_index):
        loaders = {
            self.INTERNAL_SOURCE: self._load_internal_sequence,
            self.SLICE_SELECTION_SOURCE: self._load_slice_selection,
            self.PRESS_SOURCE: self._load_press,
            self.INVERSION_RECOVERY_SOURCE: self._load_inversion_recovery,
            self.RARE_SOURCE: self._load_rare,
            self.DIFFUSION_EPI_SOURCE: self._load_diffusion_epi,
            self.FAIR_ASL_SOURCE: self._load_fair_asl,
            self.SLICE_FID_SOURCE: self._load_slice_fid,
            1: self._load_cartesian_epi,
            2: self._load_csi,
            3: self._load_bssfp,
            4: self._load_ss_bssfp,
            5: self._load_radial_me_bssfp,
            6: self._load_me_bssfp,
            self.FLASH_SOURCE: self._load_flash,
            self.EPSI_MGE_SOURCE: self._load_epsi_mge,
        }
        return loaders.get(source_index)

    def _reload_selected_generated_sequence(self):
        """Generate the selected sequence inline and return whether it worked."""
        generation = self._begin_sequence_generation()
        if generation is None:
            return False
        job, success = self._advance_sequence_generation(generation)
        while job is not None:
            try:
                result = job.run()
            except Exception as exc:
                job, success = self._advance_sequence_generation(generation, error=exc)
            else:
                job, success = self._advance_sequence_generation(
                    generation, result=result
                )
        return self._finish_sequence_generation(generation, success)

    def _begin_sequence_generation(self):
        """Start a reload of the selected source, or return None without loader."""
        # A new reload supersedes one that is still running in the background.
        self._abandon_sequence_generation()
        source_index = self.sequence_source.currentIndex()
        loader = self._generated_sequence_loader(source_index)
        if loader is None:
            return None
        state_names = (
            "program",
            "_generated_pulseq_sequence",
            "_acquisition_compiled",
            "acquisition",
            "acquisition_frames",
            "acquisition_volumes",
            "spiral_acquisition",
            "spectroscopic_acquisition",
            "acquisition_note",
        )
        self._generation_error = ""
        self._generation_recovery_note = ""
        return _SequenceGeneration(
            source_index=source_index,
            loader=loader,
            previous_state={name: getattr(self, name) for name in state_names},
            preserve_plot_range=bool(
                self.program is not None
                and self._generated_sequence_source_index == source_index
            ),
        )

    def _advance_sequence_generation(self, generation, result=None, error=None):
        """Run the loader up to its next job.

        Returns ``(job, None)`` while a job remains, otherwise
        ``(None, success)``.
        """
        self._preserve_sequence_plot_range_on_next_show = generation.preserve_plot_range
        try:
            if generation.routine is None:
                outcome = generation.loader()
                if not inspect.isgenerator(outcome):
                    return None, bool(outcome)
                generation.routine = outcome
                job = next(outcome)
            elif error is not None:
                job = generation.routine.throw(error)
            else:
                job = generation.routine.send(result)
        except StopIteration as stop:
            return None, bool(stop.value)
        finally:
            self._preserve_sequence_plot_range_on_next_show = False
        return job, None

    def _finish_sequence_generation(self, generation, success):
        source_index = generation.source_index
        if success:
            self._sequence_generation_pending = False
            self._sequence_generation_failed = False
            self._generated_sequence_source_index = source_index
            self._generation_error = ""
            if source_index == self.FLASH_SOURCE:
                self._update_flash_spoiler_info()
            self._update_spoiling_quality()
            self._update_geometry_stale_notice()
            self._emit_physical_b1_changed()
            self._refresh_sequence_status()
            return True
        for name, value in generation.previous_state.items():
            setattr(self, name, value)
        self._sequence_generation_pending = True
        self._sequence_generation_failed = True
        message = self._generation_error or "Sequence generation failed."
        if self._generation_recovery_note:
            message += f"\n{self._generation_recovery_note}"
        if self.program is None:
            message += "\nNo usable sequence is currently loaded."
        else:
            message += "\nThe timeline still shows the last valid sequence preview."
        self._show_sequence_message(message)
        self._emit_physical_b1_changed()
        return False

    def _generate_selected_sequence(self, continuation=None):
        """Generate the selected sequence, in a worker thread when enabled.

        ``continuation`` is called with True after success, False after a
        failure and None when the generation was abandoned. Without a worker
        thread it runs before this method returns. Returns whether the
        sequence was generated, or True while a background generation runs.
        """
        if not self.background_sequence_generation:
            success = self._reload_selected_generated_sequence()
            if continuation is not None:
                continuation(success)
            return success
        active = self._sequence_generation
        if active is not None:
            if continuation is not None:
                active.continuations.append(continuation)
            if not self._sequence_generation_current(active):
                self._sequence_generation_restart = True
                self._show_generation_restart_message()
                self._update_generation_controls()
            return True
        self._start_background_generation(
            [] if continuation is None else [continuation]
        )
        return True

    def _start_background_generation(self, continuations):
        generation = self._begin_sequence_generation()
        if generation is None:
            self._call_generation_continuations(continuations, False)
            return
        generation.continuations = list(continuations)
        self._sequence_generation = generation
        self._sequence_generation_restart = False
        self._update_generation_controls()
        job, success = self._advance_sequence_generation(generation)
        # The loader resolves timing before it reads the form, which can bump
        # the revision; the job reflects the form as it is now.
        generation.revision = self._sequence_revision
        if job is None:
            self._complete_background_generation(generation, success)
        else:
            self._start_generation_job(generation, job)

    def _show_generation_restart_message(self):
        self._show_sequence_message(
            "Generating sequence…\nSettings changed; the sequence is generated "
            "again with the new values.",
            in_status=True,
        )

    def _sequence_generation_current(self, generation):
        return (
            not generation.stale
            and generation.revision in (None, self._sequence_revision)
            and generation.source_index == self.sequence_source.currentIndex()
        )

    def _start_generation_job(self, generation, job):
        thread = SequenceGenerationThread(job, generation)
        generation.thread = thread
        thread.stage.connect(self._sequence_generation_stage)
        thread.result_ready.connect(self._sequence_generation_job_finished)
        thread.failed.connect(self._sequence_generation_job_failed)
        thread.finished.connect(self._sequence_generation_thread_finished)
        self._sequence_generation_threads.append(thread)
        self._show_sequence_message("Generating sequence…", in_status=True)
        thread.start()

    def _sequence_generation_stage(self, generation, message):
        if generation is not self._sequence_generation:
            return
        if not self._sequence_generation_current(generation):
            return
        self._show_sequence_message(f"Generating sequence…\n{message}", in_status=True)
        if self._run_waiting_for_generation:
            self._status_update(f"Generating sequence: {message}")

    def _sequence_generation_job_finished(self, generation, result):
        self._resume_background_generation(generation, result=result)

    def _sequence_generation_job_failed(self, generation, error):
        self._resume_background_generation(generation, error=error)

    def _resume_background_generation(self, generation, result=None, error=None):
        if generation is not self._sequence_generation:
            return
        generation.thread = None
        if not self._sequence_generation_current(generation):
            continuations = generation.continuations
            restart = self._sequence_generation_restarts(generation)
            generation.continuations = []
            self._abandon_sequence_generation()
            if restart:
                self._start_background_generation(continuations)
            return
        job, success = self._advance_sequence_generation(
            generation, result=result, error=error
        )
        if job is None:
            self._complete_background_generation(generation, success)
        else:
            self._start_generation_job(generation, job)

    def _complete_background_generation(self, generation, success):
        self._sequence_generation = None
        success = self._finish_sequence_generation(generation, success)
        self._update_generation_controls()
        self._call_generation_continuations(generation.continuations, success)

    def _abandon_sequence_generation(self):
        """Discard the background generation and restore the previous state."""
        generation = self._sequence_generation
        if generation is None:
            return
        self._sequence_generation = None
        self._sequence_generation_restart = False
        if generation.routine is not None:
            generation.routine.close()
        for name, value in generation.previous_state.items():
            setattr(self, name, value)
        self._update_generation_controls()
        self._call_generation_continuations(generation.continuations, None)

    def _call_generation_continuations(self, continuations, success):
        for continuation in continuations:
            continuation(success)

    def _sequence_generation_restarts(self, generation):
        """Whether an outdated generation is started again with new settings."""
        return (
            bool(generation.continuations)
            or self._sequence_generation_restart
            or self.sequence_live_preview.isChecked()
        )

    def _sequence_generation_inputs_changed(self):
        """Discard a running job built from settings that have since changed."""
        if self._sequence_generation is not None:
            self._sequence_generation.stale = True
            self._update_generation_controls()

    def _sequence_generating(self):
        generation = self._sequence_generation
        # An outdated generation that will not restart leaves Generate free.
        return generation is not None and (
            self._sequence_generation_current(generation)
            or self._sequence_generation_restarts(generation)
        )

    def _update_generation_controls(self):
        generating = self._sequence_generating()
        configurable = self.sequence_source.currentIndex() in self.CONFIGURABLE_SOURCES
        self.generate_sequence_button.setEnabled(configurable and not generating)
        self.generate_sequence_button.setText(
            "Generating sequence…" if generating else "Generate sequence"
        )
        self._refresh_sequence_status()

    def _sequence_status_name(self):
        source = str(getattr(self.program, "source", "") or "sequence")
        if "/" in source or "\\" in source:
            source = Path(source).name
        return source

    def _refresh_sequence_status(self):
        """Summarize the loaded sequence and its state in one coloured line."""
        label = getattr(self, "sequence_status_label", None)
        if label is None:
            return
        configurable = self.sequence_source.currentIndex() in self.CONFIGURABLE_SOURCES
        if self._sequence_generating():
            text, tone = "Generating sequence…", "info"
            if self._sequence_status_detail:
                text += f" · {self._sequence_status_detail}"
        elif self._sequence_generation_failed:
            text, tone = "Generation failed", "error"
            if self.program is not None:
                text += f" · showing {self._sequence_status_name()}"
        elif self.program is None:
            text, tone = "No sequence yet · click Generate sequence", "muted"
        elif self._sequence_generation_pending and configurable:
            text = f"{self._sequence_status_name()} · settings changed, generate again"
            tone = "warning"
        else:
            text, tone = f"{self._sequence_status_name()} · up to date", "ok"
            lengthened = self._lengthened_rf_pulses()
            if lengthened:
                text += " · " + "; ".join(
                    f"{name} lengthened {requested * 1e3:.3g} → {actual * 1e3:.3g} ms"
                    for name, requested, actual in lengthened
                )
                tone = "warning"
        label.setText(f"● {text}")
        set_tone(label, tone)
        label.setToolTip(
            "A slice-selective pulse is stretched when its slice gradient "
            "would exceed the scanner's maximum gradient; the slice gradient "
            "follows the FWHM of the profile at the played flip angle."
            if self.program is not None and self._lengthened_rf_pulses()
            else ""
        )

    def _lengthened_rf_pulses(self):
        """Return (name, requested, played) for RF pulses the builder stretched."""
        definitions = (
            dict(getattr(self.program, "metadata", {}) or {}).get("definitions", {})
            if self.program is not None
            else {}
        )
        lengthened = []
        for key, requested in definitions.items():
            if not str(key).endswith("RequestedRFDuration"):
                continue
            prefix = str(key)[: -len("RequestedRFDuration")]
            try:
                requested = float(np.ravel(requested)[0])
                actual = float(np.ravel(definitions[f"{prefix}RFDuration"])[0])
            except (KeyError, IndexError, TypeError, ValueError):
                continue
            # Raster rounding changes the duration by at most a few µs.
            if actual > requested + 20e-6:
                name = f"{prefix} RF pulse" if prefix else "RF pulse"
                lengthened.append((name, requested, actual))
        return lengthened

    def _sequence_generation_thread_finished(self):
        for thread in list(self._sequence_generation_threads):
            if thread.isFinished():
                self._sequence_generation_threads.remove(thread)
                thread.deleteLater()

    def _wait_for_sequence_generation_threads(self, timeout_ms=60000):
        for thread in list(self._sequence_generation_threads):
            thread.wait(timeout_ms)

    def _update_frequency_reference_info(self):
        source_index = self.object_source.currentIndex()
        if source_index == 1:
            text = "Built-in B0 and chemical-shift values are entered in ppm."
            conversion_enabled = True
        elif source_index == 2:
            text = (
                "Spin-probe frequency axes in ppm use the selected field strength "
                "and nucleus for conversion to Hz."
            )
            conversion_enabled = True
        else:
            phantom = self._selected_designed_phantom()
            if isinstance(phantom, (SpectralPhantom, DynamicSpectralPhantom)):
                text = (
                    "Spectral B0 and absolute peak positions are converted from ppm "
                    "at run time. The sequence reference defines 0 Hz; spectrum "
                    "centre and bandwidth remain independent."
                )
                conversion_enabled = True
            elif phantom is not None:
                text = (
                    "This conventional phantom stores fixed frequency maps in Hz; "
                    "field/nucleus conversion applies only to ppm spectral designs."
                )
                conversion_enabled = False
            else:
                text = "ppm conversion applies after a spectral phantom is selected."
                conversion_enabled = False
        self.field_strength_t.setEnabled(conversion_enabled)
        self.field_strength_t.setVisible(conversion_enabled)
        self.field_strength_label.setVisible(conversion_enabled)
        # Nucleus is sequence state as well as a ppm conversion setting. Keep
        # it available even for conventional fixed-Hz phantoms.
        self.nucleus.setEnabled(True)
        self.nucleus.setVisible(True)
        self.nucleus_label.setVisible(True)
        self.frequency_reference_info.setText(text)
        self.frequency_reference_info.hide()
        self.frequency_reference_label.hide()
        self._update_simulation_object_table()

    def _simulation_object_summary_rows(self):
        rows = [
            ("Sequence nucleus", self.nucleus.currentText()),
            (
                "Sequence reference",
                f"{self.sequence_reference_ppm.value():g} ppm (sequence 0 Hz)",
            ),
            ("Frequency model", self.frequency_reference_info.text()),
        ]
        if self.field_strength_t.isEnabled():
            rows.append(
                (
                    "Frequency reference",
                    f"B0 {self.field_strength_t.value():g} T; "
                    f"nucleus {self.nucleus.currentText()}",
                )
            )

        source_index = self.object_source.currentIndex()
        if source_index == 1:
            rows.extend(
                (
                    ("Simulation object", self.object_type.currentText()),
                    (
                        "Geometry",
                        f"matrix ({self.matrix_size.value()}, "
                        f"{self.matrix_size.value()}, {self.z_matrix_size.value()}); "
                        f"FOV {self.fov_mm.value():g} × {self.fov_mm.value():g} × "
                        f"{self.fov_z_mm.value():g} mm",
                    ),
                    (
                        "Relaxation / density",
                        f"T1 {self.t1_ms.value():g} ms; T2/T2* "
                        f"{self.t2_ms.value():g} ms; density {self.pd.value():g}",
                    ),
                    (
                        "Frequency offsets",
                        f"B0 {self.b0_ppm.value():g} ppm; chemical shift "
                        f"{self.chemical_ppm.value():g} ppm",
                    ),
                )
            )
            return rows

        if source_index == 2:
            unit = self.probe_frequency_units.currentText()
            rows.extend(
                (
                    ("Simulation object", "Spin probe"),
                    (
                        "Frequency samples",
                        f"{self.probe_points.value()} points from "
                        f"{self.probe_ppm_min.value():g} to "
                        f"{self.probe_ppm_max.value():g} {unit}",
                    ),
                    (
                        "Position",
                        f"({self.probe_position_x_mm.value():g}, "
                        f"{self.probe_position_y_mm.value():g}, "
                        f"{self.probe_position_z_mm.value():g}) mm",
                    ),
                    (
                        "Relaxation",
                        f"T1 {self.probe_t1_ms.value():g} ms; T2/T2* "
                        f"{self.probe_t2_ms.value():g} ms",
                    ),
                    ("Polarization", self._probe_polarization_text()),
                    (
                        "Ideal spoilers",
                        (
                            "Mxy set to zero at IdealSpoilerEndTimes"
                            if self.probe_ideal_spoiling.isChecked()
                            else "Off: spoiler gradients only change phase"
                        ),
                    ),
                )
            )
            return rows

        phantom = self._selected_designed_phantom()
        if phantom is None:
            rows.append(
                (
                    "Selected phantom",
                    "No phantom selected. Create or load one in the Phantom tab.",
                )
            )
            return rows

        active = np.asarray(phantom.mask, dtype=bool)
        t1 = np.asarray(phantom.t1_map)[active] * 1000.0
        t2 = np.asarray(phantom.t2_map)[active] * 1000.0
        fov_mm = " × ".join(f"{value * 1000:.4g}" for value in phantom.fov)
        phantom_name = phantom.name
        if is_default_phantom(phantom):
            phantom_name += (
                " — automatic default, on resonance at the sequence reference. "
                "Create or load a phantom in the Phantom tab to replace it."
            )
        rows.extend(
            (
                ("Selected phantom", phantom_name),
                (
                    "Geometry",
                    f"{phantom.ndim}D; matrix {tuple(phantom.shape)}; "
                    f"FOV {fov_mm} mm; {phantom.n_active} active voxels",
                ),
                (
                    "Relaxation",
                    (
                        f"T1 {t1.min():.4g}–{t1.max():.4g} ms; "
                        f"T2/T2* {t2.min():.4g}–{t2.max():.4g} ms"
                        if t1.size and t2.size
                        else "No active tissue voxels"
                    ),
                ),
            )
        )
        if isinstance(phantom, SpectralPhantom):
            b0_hz = phantom.get_b0_offset_map_hz(
                phantom.field_strength, phantom.nucleus
            )
        elif isinstance(phantom, DynamicSpectralPhantom):
            b0_hz = phantom.b0_offset_hz(phantom.field_strength, phantom.nucleus)
        else:
            b0_hz = None
        if b0_hz is not None:
            active_b0 = np.asarray(b0_hz, dtype=float)[active]
            if active_b0.size:
                rows.append(
                    (
                        "B0",
                        f"{phantom.field_strength:g} T {phantom.nucleus}; offset "
                        f"{active_b0.min():.4g}–{active_b0.max():.4g} Hz",
                    )
                )
        tx_map = getattr(phantom, "tx_sensitivity_map", None)
        rx_maps = getattr(phantom, "rx_sensitivity_maps", None)
        sensitivity_parts = []
        if tx_map is not None:
            active_tx = np.abs(np.asarray(tx_map))[active]
            if active_tx.size:
                sensitivity_parts.append(
                    f"B1+ |scale| {active_tx.min():.4g}–{active_tx.max():.4g}"
                )
        if rx_maps is not None:
            sensitivity_parts.append(
                f"B1− {np.asarray(rx_maps).shape[0]} receive channel(s)"
            )
        if sensitivity_parts:
            rows.append(("RF sensitivity", "; ".join(sensitivity_parts)))
        if hasattr(self, "motion_controls"):
            self.motion_controls.set_phantom_context(phantom)
            if self.motion_controls.is_motion_active(phantom) or hasattr(
                phantom, "build_vascular_motion"
            ):
                rows.append(("Spin motion", self.motion_controls.summary_text(phantom)))
        return rows

    def _update_simulation_object_table(self, *_):
        if not hasattr(self, "simulation_object_table"):
            return
        self._schedule_geometry_refresh()
        table = self.simulation_object_table
        rows = self._simulation_object_summary_rows()
        table.setRowCount(len(rows))
        for row, (parameter, value) in enumerate(rows):
            parameter_item = QTableWidgetItem(str(parameter))
            value_item = QTableWidgetItem(str(value))
            parameter_item.setTextAlignment(Qt.AlignLeft | Qt.AlignTop)
            value_item.setTextAlignment(Qt.AlignLeft | Qt.AlignTop)
            table.setItem(row, 0, parameter_item)
            table.setItem(row, 1, value_item)
        self._fit_summary_table(table, 360)

    @staticmethod
    def _fit_summary_table(table, maximum_height):
        table.resizeRowsToContents()
        content_height = table.horizontalHeader().height() + 2 * table.frameWidth()
        content_height += sum(table.rowHeight(row) for row in range(table.rowCount()))
        table.setFixedHeight(min(maximum_height, max(80, content_height)))

    def _schedule_simulation_object_table_fit(self, *_):
        QTimer.singleShot(
            0, lambda: self._fit_summary_table(self.simulation_object_table, 360)
        )

    def _schedule_sequence_summary_table_fit(self, *_):
        QTimer.singleShot(
            0, lambda: self._fit_summary_table(self.sequence_summary_table, 340)
        )

    def _open_phantom_tab(self):
        main_window = self.window()
        tab_widget = getattr(main_window, "tab_widget", None)
        tab_index = getattr(main_window, "phantom_tab_index", -1)
        if tab_widget is not None and tab_index >= 0:
            tab_widget.setCurrentIndex(tab_index)
        else:
            QMessageBox.information(
                self,
                "Phantom workspace unavailable",
                "Open this widget inside the main application to use the Phantom tab.",
            )

    def _show_no_phantom_dialog(self):
        """Show the missing-phantom error with an in-app navigation link."""
        dialog = QMessageBox(self)
        dialog.setIcon(QMessageBox.Critical)
        dialog.setWindowTitle("Invalid simulation")
        dialog.setTextFormat(Qt.RichText)
        dialog.setText(
            "No phantom is loaded in the Phantom tab. Create or load one first."
            "<br><br><a href='open-phantom'>Open the Phantom tab</a>"
        )
        dialog.setStandardButtons(QMessageBox.Ok)

        def open_phantom(_link):
            dialog.accept()
            self._open_phantom_tab()

        for label in dialog.findChildren(QLabel):
            label.setOpenExternalLinks(False)
            label.linkActivated.connect(open_phantom)
        dialog.exec_()

    def _source_changed(self, *_):
        source_index = self.sequence_source.currentIndex()
        source_changed = source_index != self._selected_sequence_source_index
        self._selected_sequence_source_index = source_index
        self._update_ideal_crusher_reminder()
        self.fid_group.setVisible(source_index == self.INTERNAL_SOURCE)
        self.fid_group.setEnabled(source_index == self.INTERNAL_SOURCE)
        epi_selected = source_index == self.EPI_SOURCE
        csi_selected = source_index == self.CSI_SOURCE
        bssfp_selected = source_index == self.BSSFP_SOURCE
        ss_bssfp_selected = source_index == self.SS_BSSFP_SOURCE
        radial_me_selected = source_index == self.RADIAL_ME_BSSFP_SOURCE
        me_bssfp_selected = source_index == self.ME_BSSFP_SOURCE
        flash_selected = source_index == self.FLASH_SOURCE
        epsi_mge_selected = source_index == self.EPSI_MGE_SOURCE
        self.slice_selection_group.setVisible(
            source_index == self.SLICE_SELECTION_SOURCE
        )
        self.slice_selection_group.setEnabled(
            source_index == self.SLICE_SELECTION_SOURCE
        )
        self._update_slice_selection_controls()
        press_selected = source_index == self.PRESS_SOURCE
        self.press_group.setVisible(press_selected)
        self.press_group.setEnabled(press_selected)
        ir_selected = source_index == self.INVERSION_RECOVERY_SOURCE
        self.ir_group.setVisible(ir_selected)
        self.ir_group.setEnabled(ir_selected)
        rare_selected = source_index == self.RARE_SOURCE
        self.rare_group.setVisible(rare_selected)
        self.rare_group.setEnabled(rare_selected)
        dwi_selected = source_index == self.DIFFUSION_EPI_SOURCE
        self.dwi_group.setVisible(dwi_selected)
        self.dwi_group.setEnabled(dwi_selected)
        asl_selected = source_index == self.FAIR_ASL_SOURCE
        self.asl_group.setVisible(asl_selected)
        self.asl_group.setEnabled(asl_selected)
        slice_fid_selected = source_index == self.SLICE_FID_SOURCE
        self.slice_fid_group.setVisible(slice_fid_selected)
        self.slice_fid_group.setEnabled(slice_fid_selected)
        self.acquisition_group.setVisible(epi_selected)
        self.acquisition_group.setEnabled(epi_selected)
        self.epsi_mge_group.setVisible(epsi_mge_selected)
        self.epsi_mge_group.setEnabled(epsi_mge_selected)
        self.csi_group.setVisible(csi_selected)
        self.csi_group.setEnabled(csi_selected)
        self.bssfp_group.setVisible(bssfp_selected)
        self.bssfp_group.setEnabled(bssfp_selected)
        self.ss_bssfp_group.setVisible(ss_bssfp_selected)
        self.ss_bssfp_group.setEnabled(ss_bssfp_selected)
        self.radial_me_bssfp_group.setVisible(radial_me_selected)
        self.radial_me_bssfp_group.setEnabled(radial_me_selected)
        self.me_bssfp_group.setVisible(me_bssfp_selected)
        self.me_bssfp_group.setEnabled(me_bssfp_selected)
        self.flash_group.setVisible(flash_selected)
        self.flash_group.setEnabled(flash_selected)
        generated_selected = source_index in self.GENERATED_SOURCES
        configurable_selected = source_index in self.CONFIGURABLE_SOURCES
        self.sequence_live_preview.setEnabled(configurable_selected)
        self._update_generation_controls()
        self.export_pulseq_button.setEnabled(generated_selected)
        self.acquisition_hint.setText(
            "Read/phase matrix and sampling bandwidth define each 2D frame. "
            "Choose bipolar Cartesian EPI, monopolar Flyback, or a "
            "single-interleaf centre-out spiral; slices are acquired "
            "sequentially without kz encoding."
            if epi_selected
            else "Select EPI under Source / mode to enable these settings."
        )
        if self._restoring_session_run:
            self._update_spoiling_quality()
            self._refresh_parameter_loop_parameters()
            return
        if source_index == self.INTERNAL_SOURCE:
            self._reload_selected_generated_sequence()
        elif generated_selected:
            if source_changed or self._generated_sequence_source_index != source_index:
                self._mark_sequence_generation_pending()
            if self.sequence_live_preview.isChecked():
                self._generate_selected_sequence()
        self._update_spoiling_quality()
        self._refresh_parameter_loop_parameters()

    def _three_dimensional_encoding_frame(self, source_index=None):
        if source_index is None:
            source_index = self.sequence_source.currentIndex()
        controls = {
            self.BSSFP_SOURCE: (
                self.bssfp_read_gradient_axis,
                self.bssfp_phase_gradient_axis,
            ),
            self.SS_BSSFP_SOURCE: (
                self.ss_bssfp_read_gradient_axis,
                self.ss_bssfp_phase_gradient_axis,
            ),
            self.RADIAL_ME_BSSFP_SOURCE: (
                self.radial_me_read_gradient_axis,
                self.radial_me_phase_gradient_axis,
            ),
            self.ME_BSSFP_SOURCE: (
                self.me_bssfp_read_gradient_axis,
                self.me_bssfp_phase_gradient_axis,
            ),
            self.PRESS_SOURCE: (
                self.press_read_gradient_axis,
                self.press_phase_gradient_axis,
            ),
        }
        try:
            read, phase = controls[source_index]
        except KeyError as exc:
            raise ValueError("Source has no three-dimensional encoding frame") from exc
        return EncodingFrame.from_read_phase_axes(
            str(read.currentData()), str(phase.currentData())
        )

    def _acquisition_changed(self, *_):
        if self._cartesian_epi_timing_active():
            self._resolve_epi_timing(protected=self.sender())
            self.epi_timing_settle_timer.start()
        self._update_bandwidth_labels()
        self._update_spoiling_quality()
        self._request_generated_sequence_refresh()

    def _cartesian_epi_timing_active(self):
        return (
            self.sequence_source.currentIndex() == self.EPI_SOURCE
            and self.epi_readout_trajectory.currentText() != "Spiral"
        )

    def _settle_epi_timing(self):
        """Correct the field the user last edited once input has paused."""
        if not self._cartesian_epi_timing_active():
            return
        if self._resolve_epi_timing(protected=None, keep_notes=True):
            self._update_bandwidth_labels()
            self._request_generated_sequence_refresh()

    def _resolve_epi_timing(self, protected=None, keep_notes=False):
        """Raise Cartesian EPI bandwidth, TE and TR to mutually valid values.

        Same policy as FLASH and EPSI / MGE: values below the shortest feasible
        timing are raised, never lowered, and the control being edited is left
        alone until input settles.  Returns whether any control changed.
        """
        if self._resolving_epi_timing or self._restoring_session_run:
            return False
        self._resolving_epi_timing = True
        notes: list[str] = []
        plan = None
        try:
            for _ in range(5):
                try:
                    plan = make_pulseq_epi(
                        **self._epi_pulseq_parameters(), timing_only=True
                    )
                except Exception as exc:
                    self._show_epi_timing_status(None, notes, error=str(exc))
                    return bool(notes)
                if not self._apply_epi_timing_plan(plan, protected, notes):
                    break
            if notes or not keep_notes:
                self._epi_timing_notes = notes
            self._show_epi_timing_status(plan, self._epi_timing_notes)
        finally:
            self._resolving_epi_timing = False
        return bool(notes)

    def _apply_epi_timing_plan(self, plan, protected, notes):
        changed = False
        control = self.sampling_bandwidth_khz
        if control is not protected:
            bandwidth_khz = self._ceil_spin_value(
                plan.sampling_bandwidth_hz / 1000.0, control.decimals()
            )
            if abs(control.value() - bandwidth_khz) > 0.5 * 10.0 ** -control.decimals():
                self._set_timing_control(
                    control, bandwidth_khz, "Bandwidth", "kHz", notes
                )
                changed = True
        for control, minimum_s, label in (
            (self.epi_echo_time_ms, plan.minimum_echo_time_s, "TE"),
            (
                self.epi_repetition_time_ms,
                plan.minimum_repetition_time_s,
                "Acquisition interval",
            ),
        ):
            changed |= self._raise_timing_control(
                control, minimum_s, label, protected, notes
            )
        return changed

    def _show_epi_timing_status(self, plan, notes, error=None):
        minimum_text = (
            ""
            if plan is None
            else (
                f"Shortest possible: TE {plan.minimum_echo_time_s * 1e3:.4g} ms, "
                f"interval {plan.minimum_repetition_time_s * 1e3:.4g} ms."
            )
        )
        self._show_timing_status("EPI", minimum_text, notes, error=error)

    def _show_timing_status(self, source, minimum_text, notes, error=None):
        """Keep timing feedback in the run area and retain it in the log."""
        if self._restoring_session_run:
            return
        if error is not None:
            message = f"Timing cannot be resolved: {error}"
        else:
            lines = []
            if notes:
                lines.append("Adjusted automatically: " + "; ".join(notes) + ".")
            lines.append(minimum_text)
            message = "\n".join(lines)
        timing_status = (source, message)
        if timing_status == self._last_timing_status:
            return
        self._last_timing_status = timing_status
        self.status.setText(message)
        level = "Error" if error is not None else "Warning" if notes else "Info"
        self._log_message(f"{source} timing [{level}]: {message}")

    def _log_message(self, message):
        """Use the shared application log, with a local log when run standalone."""
        logger = getattr(self.window(), "log_message", None)
        if callable(logger):
            logger(message)
            return
        timestamp = time.strftime("%Y-%m-%d %H:%M:%S")
        cursor = self.log_widget.textCursor()
        cursor.movePosition(cursor.End)
        if not self.log_widget.document().isEmpty():
            cursor.insertBlock()
        cursor.insertText(f"[{timestamp}] {message}")
        self.log_widget.setTextCursor(cursor)
        self.log_widget.ensureCursorVisible()

    def _readout_trajectory_changed(self, *_):
        spiral = self.epi_readout_trajectory.currentText() == "Spiral"
        self.epi_spiral_turns.setEnabled(spiral)
        self.epi_spiral_design_button.setEnabled(spiral)
        self.pixel_bandwidth_info.setVisible(not spiral)
        label = self.acquisition_group.layout().labelForField(self.pixel_bandwidth_info)
        if label is not None:
            label.setVisible(not spiral)
        self._acquisition_changed()

    def _rf_pulse_type_changed(self, *_):
        self._update_shared_rf_controls("epi")
        self._acquisition_changed()

    def _epi_sinc_lobes_changed(self, *_):
        self._shared_rf_control_changed("epi", self._acquisition_changed)

    def _selected_rf_pulse_type(self) -> str:
        return self._selected_shared_rf_pulse_type("epi")

    def _epi_rf_parameters(self) -> dict:
        return self._shared_rf_parameters("epi")

    def _epsi_mge_changed(self, *_):
        if self.sequence_source.currentIndex() == self.EPSI_MGE_SOURCE:
            # Fields other than the one being edited follow it immediately; the
            # edited field itself is only corrected once typing has settled.
            self._resolve_epsi_mge_timing(protected=self.sender())
            self.epsi_timing_settle_timer.start()
        self._update_epsi_mge_labels()
        self._update_spoiling_quality()
        if self.sequence_source.currentIndex() == self.EPSI_MGE_SOURCE:
            self._request_generated_sequence_refresh()

    def _settle_epsi_mge_timing(self):
        """Correct the field the user last edited once input has paused."""
        if self.sequence_source.currentIndex() != self.EPSI_MGE_SOURCE:
            return
        if self._resolve_epsi_mge_timing(protected=None, keep_notes=True):
            self._update_epsi_mge_labels()
            self._request_generated_sequence_refresh()

    def _sequence_builder(self):
        """Callable generating the selected sequence form, or None."""
        source = self.sequence_source.currentIndex()
        if source == self.EPI_SOURCE and not self._cartesian_epi_timing_active():
            return lambda: make_pulseq_spiral(**self._spiral_pulseq_parameters())
        builders = {
            self.INTERNAL_SOURCE: (make_internal_fid, self._internal_fid_parameters),
            self.SLICE_SELECTION_SOURCE: (
                make_pulseq_slice_selection,
                self._slice_selection_pulseq_parameters,
            ),
            self.EPI_SOURCE: (make_pulseq_epi, self._epi_pulseq_parameters),
            self.CSI_SOURCE: (make_pulseq_csi, self._csi_pulseq_parameters),
            self.BSSFP_SOURCE: (make_pulseq_bssfp, self._bssfp_pulseq_parameters),
            self.SS_BSSFP_SOURCE: (
                make_pulseq_spectral_selective_bssfp,
                self._ss_bssfp_pulseq_parameters,
            ),
            self.RADIAL_ME_BSSFP_SOURCE: (
                make_pulseq_radial_me_bssfp,
                self._radial_me_bssfp_pulseq_parameters,
            ),
            self.ME_BSSFP_SOURCE: (
                make_pulseq_me_bssfp,
                self._me_bssfp_pulseq_parameters,
            ),
            self.FLASH_SOURCE: (make_pulseq_flash, self._flash_pulseq_parameters),
            self.EPSI_MGE_SOURCE: (
                make_pulseq_epsi_mge,
                self._epsi_mge_pulseq_parameters,
            ),
            self.PRESS_SOURCE: (make_pulseq_press, self._press_pulseq_parameters),
            self.INVERSION_RECOVERY_SOURCE: (
                make_pulseq_inversion_recovery,
                self._ir_pulseq_parameters,
            ),
            self.RARE_SOURCE: (make_pulseq_rare, self._rare_pulseq_parameters),
            self.DIFFUSION_EPI_SOURCE: (
                make_pulseq_diffusion_epi,
                self._dwi_pulseq_parameters,
            ),
            self.FAIR_ASL_SOURCE: (
                make_pulseq_fair_asl,
                self._asl_pulseq_parameters,
            ),
            self.SLICE_FID_SOURCE: (
                make_pulseq_slice_fid,
                self._slice_fid_pulseq_parameters,
            ),
        }
        if source not in builders:
            return None
        builder, parameters = builders[source]
        return lambda: builder(**parameters())

    def _timing_minimums_ms(self):
        """Shortest feasible value of each timing field, or None.

        Only FLASH, Cartesian EPI, EPSI / MGE, PRESS, inversion recovery and
        RARE have timing-only plans; the limits are rounded up to each field's
        precision.
        """
        source = self.sequence_source.currentIndex()
        if source == self.FLASH_SOURCE:
            plan = make_pulseq_flash(
                **self._flash_pulseq_parameters(), timing_only=True
            )
            limits = [
                (self.flash_echo_time_ms, plan.minimum_echo_time_s),
                (self.flash_repetition_time_ms, plan.minimum_repetition_time_s),
                (
                    self.flash_acquisition_interval_ms,
                    plan.minimum_acquisition_interval_s,
                ),
            ]
        elif self._cartesian_epi_timing_active():
            plan = make_pulseq_epi(**self._epi_pulseq_parameters(), timing_only=True)
            limits = [
                (self.epi_echo_time_ms, plan.minimum_echo_time_s),
                (self.epi_repetition_time_ms, plan.minimum_repetition_time_s),
            ]
        elif source == self.EPSI_MGE_SOURCE:
            plan = make_pulseq_epsi_mge(
                **self._epsi_mge_pulseq_parameters(), timing_only=True
            )
            limits = [
                (self.epsi_echo_spacing_ms, plan.minimum_echo_spacing_s),
                (self.epsi_echo_time_ms, plan.minimum_echo_time_s),
                (self.epsi_repetition_time_ms, plan.minimum_repetition_time_s),
                (
                    self.epsi_acquisition_interval_ms,
                    plan.minimum_acquisition_interval_s,
                ),
            ]
        elif source == self.PRESS_SOURCE:
            plan = make_pulseq_press(
                **self._press_pulseq_parameters(), timing_only=True
            )
            limits = [
                (self.press_first_echo_time_ms, plan.minimum_first_echo_time_s),
                (self.press_echo_time_ms, plan.minimum_echo_time_s),
                (self.press_repetition_time_ms, plan.minimum_repetition_time_s),
            ]
        elif source == self.SLICE_FID_SOURCE:
            plan = make_pulseq_slice_fid(
                **self._slice_fid_pulseq_parameters(), timing_only=True
            )
            # A zero delay shows as "Shortest" and is never raised.
            limits = [
                (self.slice_fid_repetition_time_ms, plan.minimum_repetition_time_s),
            ]
            if self.slice_fid_acquisition_delay_ms.value() > 0.0:
                limits.append(
                    (
                        self.slice_fid_acquisition_delay_ms,
                        plan.minimum_acquisition_delay_s,
                    )
                )
        elif source == self.INVERSION_RECOVERY_SOURCE:
            plan = make_pulseq_inversion_recovery(
                **self._ir_pulseq_parameters(), timing_only=True
            )
            limits = [
                (self.ir_echo_time_ms, plan.minimum_echo_time_s),
                (self.ir_repetition_time_ms, plan.minimum_repetition_time_s),
            ]
            if plan.minimum_readout_repetition_time_s is not None:
                limits.append(
                    (
                        self.ir_line_repetition_time_ms,
                        plan.minimum_readout_repetition_time_s,
                    )
                )
        elif source == self.RARE_SOURCE:
            plan = make_pulseq_rare(**self._rare_pulseq_parameters(), timing_only=True)
            limits = [
                (self.rare_echo_spacing_ms, plan.minimum_echo_spacing_s),
                (self.rare_repetition_time_ms, plan.minimum_repetition_time_s),
            ]
        elif source == self.DIFFUSION_EPI_SOURCE:
            limits = list(self._dwi_timing_minimums_s().items())
        elif source == self.FAIR_ASL_SOURCE:
            limits = list(self._asl_timing_minimums_s().items())
        else:
            return None
        return {
            control: self._ceil_spin_value(minimum_s * 1000.0, control.decimals())
            for control, minimum_s in limits
            # A zero measurement interval switches the interval off.
            if control.value() > 0.0
        }

    def _sequence_form_accepts(self, control):
        """Whether the selected sequence works with every field as it is.

        ``control`` is the field being probed; the check covers the whole form
        so that no other field would have to change.
        """
        minimums = self._timing_minimums_ms()
        if minimums is not None and any(
            spin.value() < minimum - 1e-9 for spin, minimum in minimums.items()
        ):
            return False
        builder = self._sequence_builder()
        if builder is not None:
            builder()
        return True

    def _sequence_form_minimum_hint(self, control):
        """Candidate minimum of ``control`` in its own unit, or None."""
        try:
            minimums = self._timing_minimums_ms()
            if minimums is not None and control in minimums:
                return minimums[control]
            builder = self._sequence_builder()
            if builder is not None:
                builder()
        except Exception as exc:
            if control.suffix().strip() == "ms":
                return minimum_ms_from_message(exc)
        return None

    @staticmethod
    def _ceil_spin_value(value, decimals):
        """Round up to a spin box's precision so the minimum stays satisfied."""
        scale = 10.0**decimals
        return float(np.ceil(float(value) * scale - 1e-6) / scale)

    def _resolve_epsi_mge_timing(self, protected=None, keep_notes=False):
        """Bring EPSI / MGE bandwidth and timings into a mutually valid state.

        The scanner's ADC / RF rasters fix the achievable sampling bandwidth, and
        bandwidth, matrix, RF, echo count and spoilers fix the shortest possible
        echo spacing, TE1, TR and measurement interval.  Values below those limits
        are raised; larger values are never reduced.  ``protected`` is the control
        the user is currently editing and is left untouched.  Returns whether any
        control changed.
        """
        if self._resolving_epsi_timing or self._restoring_session_run:
            return False
        self._resolving_epsi_timing = True
        notes: list[str] = []
        plan = None
        try:
            for _ in range(5):
                try:
                    plan = make_pulseq_epsi_mge(
                        **self._epsi_mge_pulseq_parameters(), timing_only=True
                    )
                except Exception as exc:
                    self._show_epsi_timing_status(None, notes, error=str(exc))
                    return bool(notes)
                if not self._apply_epsi_timing_plan(plan, protected, notes):
                    break
            if notes or not keep_notes:
                self._epsi_timing_notes = notes
            self._show_epsi_timing_status(plan, self._epsi_timing_notes)
        finally:
            self._resolving_epsi_timing = False
        return bool(notes)

    @staticmethod
    def _set_timing_control(control, value, label, unit, notes):
        """Set a spin box without emitting signals and record the change."""
        previous = control.value()
        previous_signals = control.blockSignals(True)
        control.setValue(value)
        control.blockSignals(previous_signals)
        notes.append(f"{label} {previous:.4g} → {control.value():.6g} {unit}")

    def _raise_timing_control(self, control, minimum_s, label, protected, notes):
        """Raise a millisecond control to ``minimum_s``; never lower it."""
        if control is protected:
            return False
        minimum_ms = self._ceil_spin_value(minimum_s * 1000.0, control.decimals())
        if control.value() >= minimum_ms - 1e-9:
            return False
        self._set_timing_control(control, minimum_ms, label, "ms", notes)
        return True

    def _apply_epsi_timing_plan(self, plan, protected, notes):
        """Raise controls below their limits; return whether any was changed."""
        changed = False

        def set_value(control, value, label, unit, decimals):
            nonlocal changed
            self._set_timing_control(control, value, label, unit, notes)
            changed = True

        control = self.epsi_sampling_bandwidth_khz
        if control is not protected:
            bandwidth_khz = self._ceil_spin_value(
                plan.sampling_bandwidth_hz / 1000.0, control.decimals()
            )
            if abs(control.value() - bandwidth_khz) > 0.5 * 10.0 ** -control.decimals():
                set_value(control, bandwidth_khz, "Bandwidth", "kHz", 6)
        for control, minimum_s, label, decimals in (
            (
                self.epsi_echo_spacing_ms,
                plan.minimum_echo_spacing_s,
                "Echo spacing",
                self.epsi_echo_spacing_ms.decimals(),
            ),
            (
                self.epsi_echo_time_ms,
                plan.minimum_echo_time_s,
                "TE1",
                self.epsi_echo_time_ms.decimals(),
            ),
            (
                self.epsi_repetition_time_ms,
                plan.minimum_repetition_time_s,
                "TR",
                self.epsi_repetition_time_ms.decimals(),
            ),
        ):
            if control is protected:
                continue
            minimum_ms = self._ceil_spin_value(minimum_s * 1000.0, decimals)
            if control.value() < minimum_ms - 1e-9:
                set_value(control, minimum_ms, label, "ms", 6)
        control = self.epsi_acquisition_interval_ms
        if control is not protected and control.value() > 0.0:
            minimum_ms = self._ceil_spin_value(
                plan.minimum_acquisition_interval_s * 1000.0, control.decimals()
            )
            if control.value() < minimum_ms - 1e-9:
                set_value(control, minimum_ms, "Measurement interval", "ms", 8)
        return changed

    def _show_epsi_timing_status(self, plan, notes, error=None):
        minimum_text = (
            ""
            if plan is None
            else (
                f"Shortest possible: echo spacing {plan.minimum_echo_spacing_s * 1e3:.4g} ms, "
                f"TE1 {plan.minimum_echo_time_s * 1e3:.4g} ms, "
                f"TR {plan.minimum_repetition_time_s * 1e3:.4g} ms."
            )
        )
        self._show_timing_status("EPSI / MGE", minimum_text, notes, error=error)

    def _csi_changed(self, *_):
        self._update_csi_labels()
        self._update_spoiling_quality()
        if self.sequence_source.currentIndex() == 2:
            self._request_generated_sequence_refresh()

    def _press_changed(self, *_):
        self._update_press_labels()
        self._update_spoiling_quality()
        if self.sequence_source.currentIndex() == self.PRESS_SOURCE:
            self._request_generated_sequence_refresh()

    def _update_press_labels(self):
        pulse_type = self.press_refocusing_pulse_type.currentData()
        self.press_refocusing_tbw.setEnabled(pulse_type != "block")
        self.press_refocusing_apodization.setEnabled(pulse_type == "sinc")
        spoiler = self.press_spoil_after_readout.isChecked()
        self.press_spoiler_cycles_per_voxel.setEnabled(spoiler)
        self.press_spoiler_duration_ms.setEnabled(spoiler)
        try:
            plan = make_pulseq_press(
                **self._press_pulseq_parameters(), timing_only=True
            )
        except Exception as exc:
            self.press_timing_info.setText(f"Timing cannot be resolved: {exc}")
            self.press_dwell_info.setText("")
            self.press_resolution_info.setText("")
            return
        self.press_timing_info.setText(
            f"TE1 {plan.minimum_first_echo_time_s * 1e3:.4g} ms, "
            f"TE {plan.minimum_echo_time_s * 1e3:.4g} ms, "
            f"TR {plan.minimum_repetition_time_s * 1e3:.4g} ms"
        )
        points = self.press_spectral_points.value()
        self.press_dwell_info.setText(
            f"{plan.dwell_s * 1e6:.6g} µs; actual bandwidth "
            f"{plan.spectral_bandwidth_hz:.6g} Hz; FID "
            f"{points * plan.dwell_s * 1e3:.6g} ms"
        )
        self.press_resolution_info.setText(
            f"{plan.spectral_bandwidth_hz / points:.6g} Hz"
        )

    def _slice_fid_changed(self, *_):
        self._update_slice_fid_labels()
        self._update_spoiling_quality()
        if self.sequence_source.currentIndex() == self.SLICE_FID_SOURCE:
            self._request_generated_sequence_refresh()

    def _update_slice_fid_labels(self):
        spoiler = self.slice_fid_spoil_after_readout.isChecked()
        self.slice_fid_spoiler_cycles_per_slice.setEnabled(spoiler)
        self.slice_fid_spoiler_duration_ms.setEnabled(spoiler)
        try:
            plan = make_pulseq_slice_fid(
                **self._slice_fid_pulseq_parameters(), timing_only=True
            )
        except Exception as exc:
            self.slice_fid_timing_info.setText(f"Timing cannot be resolved: {exc}")
            self.slice_fid_dwell_info.setText("")
            self.slice_fid_resolution_info.setText("")
            return
        self.slice_fid_timing_info.setText(
            f"Acquisition delay {plan.minimum_acquisition_delay_s * 1e3:.4g} ms, "
            f"TR {plan.minimum_repetition_time_s * 1e3:.4g} ms"
        )
        points = self.slice_fid_spectral_points.value()
        self.slice_fid_dwell_info.setText(
            f"{plan.dwell_s * 1e6:.6g} µs; actual bandwidth "
            f"{plan.spectral_bandwidth_hz:.6g} Hz; FID "
            f"{points * plan.dwell_s * 1e3:.6g} ms"
        )
        self.slice_fid_resolution_info.setText(
            f"{plan.spectral_bandwidth_hz / points:.6g} Hz"
        )

    def _ir_changed(self, *_):
        ir_selected = self.sequence_source.currentIndex() == (
            self.INVERSION_RECOVERY_SOURCE
        )
        if ir_selected:
            self._resolve_ir_timing(protected=self.sender())
            self.ir_timing_settle_timer.start()
        self._update_ir_labels()
        self._update_spoiling_quality()
        if ir_selected:
            self.ir_slice_ti_info.setText("Listed once the sequence is generated")
            self._request_generated_sequence_refresh()

    def _settle_ir_timing(self):
        """Correct the field the user last edited once input has paused."""
        if self.sequence_source.currentIndex() != self.INVERSION_RECOVERY_SOURCE:
            return
        if self._resolve_ir_timing(protected=None, keep_notes=True):
            self._update_ir_labels()
            self._request_generated_sequence_refresh()

    def _resolve_ir_timing(self, protected=None, keep_notes=False):
        """Raise IR bandwidth, TE, line TR and inversion TR to valid values.

        Same policy as FLASH: values below the shortest feasible timing are
        raised and larger ones are never reduced, so switching to the longer
        slice-selective train keeps a raised inversion TR.  Returns whether
        any control changed.
        """
        if self._resolving_ir_timing or self._restoring_session_run:
            return False
        self._resolving_ir_timing = True
        notes: list[str] = []
        plan = None
        try:
            for _ in range(5):
                try:
                    plan = make_pulseq_inversion_recovery(
                        **self._ir_pulseq_parameters(), timing_only=True
                    )
                except Exception as exc:
                    self._show_ir_timing_status(None, notes, error=str(exc))
                    return bool(notes)
                if not self._apply_ir_timing_plan(plan, protected, notes):
                    break
            if notes or not keep_notes:
                self._ir_timing_notes = notes
            self._show_ir_timing_status(plan, self._ir_timing_notes)
        finally:
            self._resolving_ir_timing = False
        return bool(notes)

    def _apply_ir_timing_plan(self, plan, protected, notes):
        changed = False
        control = self.ir_sampling_bandwidth_khz
        if control is not protected:
            bandwidth_khz = self._ceil_spin_value(
                plan.sampling_bandwidth_hz / 1000.0, control.decimals()
            )
            if abs(control.value() - bandwidth_khz) > 0.5 * 10.0 ** -control.decimals():
                self._set_timing_control(
                    control, bandwidth_khz, "Bandwidth", "kHz", notes
                )
                changed = True
        limits = [(self.ir_echo_time_ms, plan.minimum_echo_time_s, "TE")]
        if plan.minimum_readout_repetition_time_s is not None:
            limits.append(
                (
                    self.ir_line_repetition_time_ms,
                    plan.minimum_readout_repetition_time_s,
                    "Line TR",
                )
            )
        limits.append(
            (self.ir_repetition_time_ms, plan.minimum_repetition_time_s, "Inversion TR")
        )
        for control, minimum_s, label in limits:
            changed |= self._raise_timing_control(
                control, minimum_s, label, protected, notes
            )
        return changed

    def _show_ir_timing_status(self, plan, notes, error=None):
        minimum_text = (
            ""
            if plan is None
            else "Shortest possible: " + self._ir_minimum_timing_text(plan) + "."
        )
        self._show_timing_status("Inversion recovery", minimum_text, notes, error=error)

    @staticmethod
    def _ir_minimum_timing_text(plan):
        parts = [f"TE {plan.minimum_echo_time_s * 1e3:.4g} ms"]
        if plan.minimum_readout_repetition_time_s is not None:
            parts.append(
                f"line TR {plan.minimum_readout_repetition_time_s * 1e3:.4g} ms"
            )
        parts.append(f"inversion TR {plan.minimum_repetition_time_s * 1e3:.5g} ms")
        return ", ".join(parts)

    def _ir_readout_changed(self, *_):
        previous = self.INVERSION_RECOVERY_READOUT_DEFAULTS[self._ir_previous_readout]
        readout = self.ir_readout.currentData()
        self._ir_previous_readout = readout
        for name, value in self.INVERSION_RECOVERY_READOUT_DEFAULTS[readout].items():
            control = getattr(self, f"ir_{name}")
            blocked = control.blockSignals(True)
            if isinstance(control, QLineEdit):
                if control.text().strip() == previous[name]:
                    control.setText(value)
            elif math.isclose(control.value(), previous[name]):
                control.setValue(value)
            control.blockSignals(blocked)
        self._ir_changed()

    def _update_ir_labels(self):
        readout = self.ir_readout.currentData()
        self.ir_epi_readout_strategy.setEnabled(readout == "epi")
        self.ir_line_repetition_time_ms.setEnabled(readout != "epi")
        # EPI acquires all lines in one train; only FLASH lines can be reordered.
        self.ir_phase_encoding_order.setEnabled(readout != "epi")
        self.ir_rf_spoiling_increment_deg.setEnabled(self.ir_rf_spoiling.isChecked())
        self._update_inversion_controls("ir")
        try:
            plan = make_pulseq_inversion_recovery(
                **self._ir_pulseq_parameters(), timing_only=True
            )
            count = len(self._inversion_parameters("ir")["inversion_times_s"])
        except Exception as exc:
            self.ir_timing_info.setText(f"Timing cannot be resolved: {exc}")
            self.ir_dwell_info.setText("")
            self.ir_inversion_info.setText("")
            return
        self.ir_timing_info.setText(self._ir_minimum_timing_text(plan))
        self.ir_dwell_info.setText(
            f"{plan.dwell_s * 1e6:.6g} µs; actual bandwidth "
            f"{plan.sampling_bandwidth_hz / 1000.0:.6g} kHz"
        )
        repetitions = self._ir_repetition_count()
        inversions = repetitions * (
            self.ir_phase_matrix.value() if readout == "gre" else 1
        )
        if self.ir_inversion_mode.currentData() == "slice_selective":
            inversions *= self.ir_slice_count.value()
        cycles = (
            f"{repetitions // count} complete TI series"
            if repetitions % count == 0
            else f"{repetitions} repetitions do not complete the {count}-TI cycle"
        )
        self.ir_inversion_info.setText(
            f"Shortest TI {plan.minimum_inversion_time_s * 1e3:.4g} ms; "
            f"{inversions} inversions, {cycles}."
        )

    def _show_ir_slice_inversion_times(self, sequence):
        """List how much later than TI each slice is excited after inversion."""
        times = slice_inversion_times(sequence.definitions, slice_axis="last")
        offsets_ms = (times[0] - times[0].min()) * 1000.0
        if np.all(offsets_ms < 1e-6):
            self.ir_slice_ti_info.setText("Every slice sees the requested TI.")
            return
        values = [f"{value:.4g}" for value in offsets_ms]
        if len(values) > 8:
            values = [*values[:3], "…", values[-1]]
        text = f"TI + {' / '.join(values)} ms for slices 1–{offsets_ms.size}"
        if self.ir_slice_order.currentData() == "cyclic":
            text += " in the first series; each series rotates the slice train"
        self.ir_slice_ti_info.setText(text + ".")

    def _rare_changed(self, *_):
        rare_selected = self.sequence_source.currentIndex() == self.RARE_SOURCE
        if rare_selected:
            self._resolve_rare_timing(protected=self.sender())
            self.rare_timing_settle_timer.start()
        self._update_rare_labels()
        self._update_spoiling_quality()
        if rare_selected:
            self._request_generated_sequence_refresh()

    def _settle_rare_timing(self):
        """Correct the field the user last edited once input has paused."""
        if self.sequence_source.currentIndex() != self.RARE_SOURCE:
            return
        if self._resolve_rare_timing(protected=None, keep_notes=True):
            self._update_rare_labels()
            self._request_generated_sequence_refresh()

    def _resolve_rare_timing(self, protected=None, keep_notes=False):
        """Raise RARE bandwidth, echo spacing and TR to valid values.

        Same policy as FLASH: values below the shortest feasible timing are
        raised and larger ones are never reduced. Returns whether any control
        changed.
        """
        if self._resolving_rare_timing or self._restoring_session_run:
            return False
        self._resolving_rare_timing = True
        notes: list[str] = []
        plan = None
        try:
            for _ in range(5):
                try:
                    plan = make_pulseq_rare(
                        **self._rare_pulseq_parameters(), timing_only=True
                    )
                except Exception as exc:
                    self._show_timing_status("RARE", "", notes, error=str(exc))
                    return bool(notes)
                if not self._apply_rare_timing_plan(plan, protected, notes):
                    break
            if notes or not keep_notes:
                self._rare_timing_notes = notes
            self._show_timing_status(
                "RARE",
                "Shortest possible: " + self._rare_minimum_timing_text(plan) + ".",
                self._rare_timing_notes,
            )
        finally:
            self._resolving_rare_timing = False
        return bool(notes)

    def _apply_rare_timing_plan(self, plan, protected, notes):
        changed = False
        control = self.rare_sampling_bandwidth_khz
        if control is not protected:
            bandwidth_khz = self._ceil_spin_value(
                plan.sampling_bandwidth_hz / 1000.0, control.decimals()
            )
            if abs(control.value() - bandwidth_khz) > 0.5 * 10.0 ** -control.decimals():
                self._set_timing_control(
                    control, bandwidth_khz, "Bandwidth", "kHz", notes
                )
                changed = True
        for control, minimum_s, label in (
            (self.rare_echo_spacing_ms, plan.minimum_echo_spacing_s, "ESP"),
            (self.rare_repetition_time_ms, plan.minimum_repetition_time_s, "TR"),
        ):
            changed |= self._raise_timing_control(
                control, minimum_s, label, protected, notes
            )
        return changed

    @staticmethod
    def _rare_minimum_timing_text(plan):
        return (
            f"ESP {plan.minimum_echo_spacing_s * 1e3:.4g} ms, "
            f"TR {plan.minimum_repetition_time_s * 1e3:.5g} ms"
        )

    def _update_rare_labels(self):
        pulse_type = self.rare_refocusing_pulse_type.currentData()
        self.rare_refocusing_tbw.setEnabled(pulse_type != "block")
        self.rare_refocusing_apodization.setEnabled(pulse_type == "sinc")
        self._update_rare_crusher_notice()
        etl = self.rare_echo_train_length.value()
        centric = self.rare_phase_encoding_order.currentData() == "centric"
        blocked = self.rare_effective_echo.blockSignals(True)
        self.rare_effective_echo.setMaximum(etl)
        if centric:
            self.rare_effective_echo.setValue(1)
        self.rare_effective_echo.blockSignals(blocked)
        self.rare_effective_echo.setEnabled(not centric and etl > 1)
        try:
            plan = make_pulseq_rare(**self._rare_pulseq_parameters(), timing_only=True)
        except Exception as exc:
            self.rare_timing_info.setText(f"Timing cannot be resolved: {exc}")
            self.rare_effective_te_info.setText("")
            self.rare_dwell_info.setText("")
            return
        self.rare_timing_info.setText(
            self._rare_minimum_timing_text(plan)
            + f"; echo train {plan.train_duration_s * 1e3:.4g} ms, "
            f"{plan.shots} shot{'s' if plan.shots != 1 else ''} per slice"
        )
        self.rare_effective_te_info.setText(
            f"{plan.effective_echo_time_s * 1e3:.4g} ms "
            f"(echo {plan.effective_echo} of {plan.echo_train_length}, "
            f"ESP {plan.echo_spacing_s * 1e3:.4g} ms)"
        )
        self.rare_dwell_info.setText(
            f"{plan.dwell_s * 1e6:.6g} µs; actual bandwidth "
            f"{plan.sampling_bandwidth_hz / 1000.0:.6g} kHz"
        )

    def _flash_changed(self, *_):
        flash_selected = self.sequence_source.currentIndex() == self.FLASH_SOURCE
        if flash_selected:
            self._resolve_flash_timing(protected=self.sender())
            self.flash_timing_settle_timer.start()
        self._update_flash_labels()
        self._update_spoiling_quality()
        if flash_selected:
            self._request_generated_sequence_refresh()

    def _settle_flash_timing(self):
        """Correct the field the user last edited once input has paused."""
        if self.sequence_source.currentIndex() != self.FLASH_SOURCE:
            return
        if self._resolve_flash_timing(protected=None, keep_notes=True):
            self._update_flash_labels()
            self._request_generated_sequence_refresh()

    def _resolve_flash_timing(self, protected=None, keep_notes=False):
        """Raise FLASH bandwidth, TE, TR and interval to mutually valid values.

        Same policy as EPSI / MGE: values below the shortest feasible timing are
        raised, larger values are never reduced, and the control being edited is
        left alone until input settles.  Returns whether any control changed.
        """
        if self._resolving_flash_timing or self._restoring_session_run:
            return False
        self._resolving_flash_timing = True
        notes: list[str] = []
        plan = None
        try:
            for _ in range(5):
                try:
                    plan = make_pulseq_flash(
                        **self._flash_pulseq_parameters(), timing_only=True
                    )
                except Exception as exc:
                    self._show_flash_timing_status(None, notes, error=str(exc))
                    return bool(notes)
                if not self._apply_flash_timing_plan(plan, protected, notes):
                    break
            if notes or not keep_notes:
                self._flash_timing_notes = notes
            self._show_flash_timing_status(plan, self._flash_timing_notes)
        finally:
            self._resolving_flash_timing = False
        return bool(notes)

    def _apply_flash_timing_plan(self, plan, protected, notes):
        changed = False
        control = self.flash_sampling_bandwidth_khz
        if control is not protected:
            bandwidth_khz = self._ceil_spin_value(
                plan.sampling_bandwidth_hz / 1000.0, control.decimals()
            )
            if abs(control.value() - bandwidth_khz) > 0.5 * 10.0 ** -control.decimals():
                self._set_timing_control(
                    control, bandwidth_khz, "Bandwidth", "kHz", notes
                )
                changed = True
        for control, minimum_s, label in (
            (self.flash_echo_time_ms, plan.minimum_echo_time_s, "TE"),
            (self.flash_repetition_time_ms, plan.minimum_repetition_time_s, "TR"),
        ):
            changed |= self._raise_timing_control(
                control, minimum_s, label, protected, notes
            )
        if self.flash_acquisition_interval_ms.value() > 0.0:
            changed |= self._raise_timing_control(
                self.flash_acquisition_interval_ms,
                plan.minimum_acquisition_interval_s,
                "Acquisition interval",
                protected,
                notes,
            )
        return changed

    def _show_flash_timing_status(self, plan, notes, error=None):
        minimum_text = (
            ""
            if plan is None
            else (
                f"Shortest possible: TE {plan.minimum_echo_time_s * 1e3:.4g} ms, "
                f"TR {plan.minimum_repetition_time_s * 1e3:.4g} ms."
            )
        )
        self._show_timing_status("FLASH", minimum_text, notes, error=error)

    def _flash_auto_spoiler_toggled(self, enabled):
        self.flash_spoiler_cycles_per_slice.setDisabled(enabled)
        self.flash_spoiler_cycles_per_voxel.setDisabled(enabled)
        self._flash_changed()

    def _bssfp_changed(self, *_):
        self._update_bssfp_labels()
        self._update_spoiling_quality()
        if self.sequence_source.currentIndex() == 3:
            self._request_generated_sequence_refresh()

    def _ss_bssfp_changed(self, *_):
        self._update_ss_bssfp_labels()
        self._update_spoiling_quality()
        if self.sequence_source.currentIndex() == 4:
            self._request_generated_sequence_refresh()

    @staticmethod
    def _metabolite_key(name):
        normalized = "".join(
            character for character in str(name).lower() if character.isalnum()
        )
        if "lactate" in normalized or normalized.startswith("lac"):
            return "lactate"
        if (
            "pyruvate" in normalized
            or normalized.startswith("pyr")
            or normalized == "py"
        ):
            return "pyruvate"
        return normalized

    def _ss_bssfp_phantom_peak_offsets(self):
        phantom = self._loaded_designed_phantom()
        if isinstance(phantom, SpectralPhantom):
            components = phantom.species
        elif isinstance(phantom, DynamicSpectralPhantom):
            components = phantom.pools
        else:
            return None
        reference_shift_hz = float(
            ppm_to_hz(
                float(phantom.spectral_reference_ppm)
                - self.sequence_reference_ppm.value(),
                self.field_strength_t.value(),
                self.nucleus.currentText(),
            )
        )
        by_key = {
            self._metabolite_key(component.name): (
                phantom.get_frequency_offset(
                    component.name,
                    self.field_strength_t.value(),
                    self.nucleus.currentText(),
                )
                + reference_shift_hz
            )
            for component in components
        }
        target_names = tuple(
            value.strip()
            for value in self.ss_bssfp_target_names.text().split(",")
            if value.strip()
        )
        if not target_names:
            return None
        offsets = []
        for target_name in target_names:
            key = self._metabolite_key(target_name)
            matches = [
                value
                for component_key, value in by_key.items()
                if key == component_key or key in component_key or component_key in key
            ]
            if len(matches) != 1:
                return None
            offsets.append(float(matches[0]))
        return tuple(offsets)

    def _phantom_voxel_sizes_xyz_m(self):
        source_index = self.object_source.currentIndex()
        if source_index == 1:
            return (
                self.fov_mm.value() / (1000.0 * self.matrix_size.value()),
                self.fov_mm.value() / (1000.0 * self.matrix_size.value()),
                self.fov_z_mm.value() / (1000.0 * self.z_matrix_size.value()),
            )
        if source_index == 2:
            return None
        phantom = self._loaded_designed_phantom()
        if phantom is None and not is_default_phantom(self.phantom):
            phantom = self.phantom
        if phantom is None or int(getattr(phantom, "ndim", 0)) != 3:
            return None
        affine = np.asarray(phantom.affine_ijk_to_xyz_m, dtype=float)
        if affine.shape != (4, 4) or not np.all(np.isfinite(affine)):
            return None
        extents = np.sum(np.abs(affine[:3, :3]), axis=1)
        if np.any(extents <= 0):
            return None
        return tuple(float(value) for value in extents)

    def _sync_ss_bssfp_frequencies_from_phantom(self):
        offsets = self._ss_bssfp_phantom_peak_offsets()
        print(f"Syncing SS-BSSFP frequencies from phantom: {offsets}")
        if offsets is None:
            return False
        text = ", ".join(f"{value:.9g}" for value in offsets)
        self.ss_bssfp_target_offsets_hz.setText(text)
        print(f"SS-BSSFP target offsets updated: {text}")
        self.ss_bssfp_receiver_offsets_hz.setText(text)
        return True

    def _ss_bssfp_reference_voxel_sizes_m(self):
        phantom_voxel_sizes = self._phantom_voxel_sizes_xyz_m()
        if phantom_voxel_sizes is not None:
            return phantom_voxel_sizes

        logical_sizes = np.asarray(self._ss_bssfp_fov_m(), dtype=float) / np.asarray(
            (
                self.ss_bssfp_read_matrix.value(),
                self.ss_bssfp_phase_matrix.value(),
                self.ss_bssfp_partition_matrix.value(),
            ),
            dtype=float,
        )
        frame = self._three_dimensional_encoding_frame(self.SS_BSSFP_SOURCE)
        physical_sizes = np.zeros(3, dtype=float)
        for role, size in zip(("read", "phase", "partition"), logical_sizes):
            axis, _ = frame.axis_and_sign(role)
            physical_sizes["xyz".index(axis)] = size
        return tuple(float(value) for value in physical_sizes)

    def _flash_reference_voxel_sizes_m(self):
        phantom_voxel_sizes = self._phantom_voxel_sizes_xyz_m()
        if phantom_voxel_sizes is not None:
            return phantom_voxel_sizes
        frame = self._two_dimensional_encoding_frame(self.FLASH_SOURCE)
        physical_sizes = np.zeros(3, dtype=float)
        for role, size in zip(
            ("read", "phase", "partition"),
            (
                self.flash_read_fov_mm.value()
                / (1000.0 * self.flash_read_matrix.value()),
                self.flash_phase_fov_mm.value()
                / (1000.0 * self.flash_phase_matrix.value()),
                self.flash_slice_thickness_mm.value() / 1000.0,
            ),
        ):
            axis, _ = frame.axis_and_sign(role)
            physical_sizes["xyz".index(axis)] = size
        return tuple(float(value) for value in physical_sizes)

    def _flash_hardware_spoiler_limits(self):
        """Return hardware-feasible (slice_cycles, in_plane_cycles) for the
        current FLASH spoiler duration, nucleus, and scanner gradient limits."""
        nucleus = self.nucleus.currentText()
        gamma_hz_per_t = float(
            NUCLEUS_GAMMA_HZ_PER_T.get(nucleus, NUCLEUS_GAMMA_HZ_PER_T["H1"])
        )
        max_grad_hz_m = (
            float(self.scanner_parameters.max_grad_mtm) * 1e-3 * gamma_hz_per_t
        )
        max_slew_hz_m_s = float(self.scanner_parameters.max_slew_tms) * gamma_hz_per_t
        raster_s = max(float(self.scanner_parameters.grad_raster_time_s), 1e-7)
        duration_s = max(
            float(self.flash_spoiler_duration_ms.value()) / 1000.0, raster_s
        )

        if max_grad_hz_m <= 0.0 or max_slew_hz_m_s <= 0.0:
            return float("inf"), float("inf")

        ideal_rise_s = min(max_grad_hz_m / max_slew_hz_m_s, 0.5 * duration_s)
        rise_s = math.ceil(ideal_rise_s / raster_s) * raster_s
        if 2.0 * rise_s > duration_s:
            rise_s = max(raster_s, math.floor(0.5 * duration_s / raster_s) * raster_s)
        flat_s = max(0.0, duration_s - 2.0 * rise_s)
        peak_grad = min(max_grad_hz_m, max_slew_hz_m_s * rise_s)
        # Keep a 4% margin so Pulseq raster rounding never rejects the lobe.
        max_area_hz_s_m = 0.96 * peak_grad * (flat_s + rise_s)

        fov_read_m = self.flash_read_fov_mm.value() / 1000.0
        n_read = self.flash_read_matrix.value()
        fov_phase_m = self.flash_phase_fov_mm.value() / 1000.0
        n_phase = self.flash_phase_matrix.value()
        slice_thickness_m = self.flash_slice_thickness_mm.value() / 1000.0

        read_voxel_m = fov_read_m / n_read
        phase_voxel_m = fov_phase_m / n_phase
        max_phase_rewind_area = (n_phase // 2) / fov_phase_m
        read_rewind_area = 0.5 * n_read / fov_read_m

        max_in_plane_read = max(
            0.0, (max_area_hz_s_m + read_rewind_area) * read_voxel_m
        )
        max_in_plane_phase = max(
            0.0, (max_area_hz_s_m - max_phase_rewind_area) * phase_voxel_m
        )
        max_in_plane_cycles = min(max_in_plane_read, max_in_plane_phase)
        max_slice_cycles = max(0.0, max_area_hz_s_m * slice_thickness_m)
        return max_slice_cycles, max_in_plane_cycles

    def _flash_auto_spoiler_values(self):
        """Return first-null FLASH spoiler strengths for the current geometry.

        When explicit gradient subvoxel sampling is active (``spoiler_mode ==
        "gradient"`` with more than one spin per phantom voxel on at least one
        axis), target the first coherence null across the phantom voxel.
        Otherwise target the imaging voxel / slice directly (1 cycle per slice
        and 1 cycle per imaging voxel) so refining the phantom grid does not
        alter the FLASH sequence or exceed scanner gradient limits.
        """
        use_subvoxel_target = self.spoiler_mode == "gradient" and any(
            int(count) > 1 for count in self.subvoxel_spin_counts
        )
        if not use_subvoxel_target:
            return 1.0, 1.0

        voxel_sizes = np.asarray(self._flash_reference_voxel_sizes_m(), dtype=float)
        frame = self._two_dimensional_encoding_frame(self.FLASH_SOURCE)
        role_reference_sizes = {
            "read": self.flash_read_fov_mm.value()
            / (1000.0 * self.flash_read_matrix.value()),
            "phase": self.flash_phase_fov_mm.value()
            / (1000.0 * self.flash_phase_matrix.value()),
            "partition": self.flash_slice_thickness_mm.value() / 1000.0,
        }

        targets = {}
        axis_indices = {}
        for role, reference_size in role_reference_sizes.items():
            axis, _ = frame.axis_and_sign(role)
            axis_index = "xyz".index(axis)
            axis_indices[role] = axis_index
            targets[role] = reference_size / voxel_sizes[axis_index]

        # FLASH exposes one shared in-plane value. Prefer an axis represented by
        # multiple subvoxel spins so its first null is also present on the
        # simulated midpoint grid, then choose the smaller required moment.
        in_plane_role = min(
            ("read", "phase"),
            key=lambda role: (
                self.subvoxel_spin_counts[axis_indices[role]] <= 1,
                targets[role],
            ),
        )
        return targets["partition"], targets[in_plane_role]

    def _apply_flash_auto_spoilers(self):
        if not self.flash_auto_spoiler.isChecked():
            return False
        slice_cycles, in_plane_cycles = self._flash_auto_spoiler_values()
        max_slice_cycles, max_in_plane_cycles = self._flash_hardware_spoiler_limits()
        changed = False
        clipped = False
        for control, value, hw_limit in (
            (self.flash_spoiler_cycles_per_slice, slice_cycles, max_slice_cycles),
            (
                self.flash_spoiler_cycles_per_voxel,
                in_plane_cycles,
                max_in_plane_cycles,
            ),
        ):
            upper = min(control.maximum(), float(hw_limit))
            bounded = min(upper, max(control.minimum(), float(value)))
            clipped = clipped or not np.isclose(
                float(value), bounded, rtol=0.0, atol=5e-5
            )
            if not np.isclose(control.value(), bounded, rtol=0.0, atol=5e-5):
                previous = control.blockSignals(True)
                control.setValue(bounded)
                control.blockSignals(previous)
                changed = True
        self._flash_auto_spoiler_clipped = clipped
        return changed

    def _update_flash_spoiler_info(self):
        voxel_sizes = np.asarray(self._flash_reference_voxel_sizes_m())
        frame = self._two_dimensional_encoding_frame(self.FLASH_SOURCE)
        cycles_xyz = np.zeros(3, dtype=float)
        role_reference_sizes = (
            self.flash_read_fov_mm.value() / (1000.0 * self.flash_read_matrix.value()),
            self.flash_phase_fov_mm.value()
            / (1000.0 * self.flash_phase_matrix.value()),
            self.flash_slice_thickness_mm.value() / 1000.0,
        )
        role_cycles = (
            self.flash_spoiler_cycles_per_voxel.value(),
            self.flash_spoiler_cycles_per_voxel.value(),
            self.flash_spoiler_cycles_per_slice.value(),
        )
        for role, cycles, reference_size in zip(
            ("read", "phase", "partition"), role_cycles, role_reference_sizes
        ):
            axis, _ = frame.axis_and_sign(role)
            axis_index = "xyz".index(axis)
            cycles_xyz[axis_index] = cycles * voxel_sizes[axis_index] / reference_size
        counts = tuple(int(value) for value in self.subvoxel_spin_counts)
        excitation_count = (
            self.flash_phase_matrix.value()
            * self.flash_slice_count.value()
            * self.flash_repetitions.value()
        )
        analyzed_excitation_count = min(excitation_count, 1024)
        sampling = SpinSampling(counts, method=self.subvoxel_sampling_method)
        report = analyze_repeated_spoiler_train(
            tuple(float(value) for value in cycles_xyz),
            sampling,
            analyzed_excitation_count,
        )
        report_source = "configured repeated crusher"
        phase_train_for_recommendation = None
        if (
            not self._sequence_generation_pending
            and self._generated_sequence_source_index == self.FLASH_SOURCE
            and self.acquisition is not None
        ):
            selected_phantom = self._selected_designed_phantom()
            moment_origins = np.asarray(
                self.acquisition.moment_origins_cyc_per_m, dtype=float
            )
            if selected_phantom is not None and moment_origins.shape[0] >= 2:
                limited_moments = moment_origins[: min(moment_origins.shape[0], 1025)]
                report = analyze_adc_moment_train(
                    limited_moments,
                    phantom_voxel_basis_m(selected_phantom),
                    sampling,
                )
                phase_train_for_recommendation = np.asarray(
                    report.phase_cycles_per_voxel, dtype=float
                )
                report_source = "actual ADC moment origins"

        minimum_counts = [1, 1, 1]
        for role, reference_size in zip(
            ("read", "phase", "partition"), role_reference_sizes
        ):
            axis, _ = frame.axis_and_sign(role)
            axis_index = "xyz".index(axis)
            minimum_counts[axis_index] = max(
                1, int(np.ceil(voxel_sizes[axis_index] / reference_size - 1e-12))
            )
        # A centered singleton cannot resolve gradient phase or slice-selective
        # RF evolution along that axis, even when another axis happens to keep
        # the product coherence near zero. Require at least two points on every
        # axis that carries a crusher moment before optimizing train recurrence.
        for axis_index, cycles in enumerate(cycles_xyz):
            if abs(cycles) > 1e-12:
                minimum_counts[axis_index] = max(2, minimum_counts[axis_index])
        maximum_spins = max(512, int(np.prod(minimum_counts)))
        if phase_train_for_recommendation is None:
            recommendation = recommend_spin_grid(
                tuple(float(np.round(value, 12)) for value in cycles_xyz),
                analyzed_excitation_count,
                tuple(minimum_counts),
                "midpoint",
                0.01,
                maximum_spins,
                max(32, max(minimum_counts)),
            )
        else:
            recommendation = recommend_spin_grid_for_phase_train(
                phase_train_for_recommendation,
                tuple(minimum_counts),
                "midpoint",
                0.01,
                maximum_spins,
                max(32, max(minimum_counts)),
            )
        self._flash_spin_grid_recommendation = recommendation
        recommendation_counts = recommendation.counts_xyz
        recommended_text = (
            f"{recommendation_counts[0]}×{recommendation_counts[1]}"
            f"×{recommendation_counts[2]} regular midpoint spins "
            f"({recommendation.spins_per_voxel} total; train error "
            f"{100 * recommendation.maximum_sampling_error:.3g}%)"
        )
        message = (
            "Effective cycles/phantom voxel XYZ: "
            + ", ".join(f"{value:.4g}" for value in cycles_xyz)
            + ". Remaining coherent signal after one crusher: "
            + f"ideal {100 * report.single_continuous_coherence:.3g}%, "
            + f"{counts[0]}×{counts[1]}×{counts[2]} "
            + f"{_SPIN_GRID_METHOD_LABELS[self.subvoxel_sampling_method]} grid "
            + f"{100 * report.single_sampled_coherence:.3g}%. "
            + f"Across {max(1, report.n_observations)} accumulated "
            + f"orders ({report_source}), maximum sampling error is "
            + f"{100 * report.maximum_sampling_error:.3g}%"
        )
        if report.worst_error_observation is not None:
            message += f" at order {report.worst_error_observation}."
        else:
            message += "."
        warning = (
            report.single_continuous_coherence > 0.05
            or report.maximum_sampling_error > 0.05
        )
        if report.first_alias_observation is not None:
            message += (
                " Warning: artificial subvoxel rephasing starts at crusher "
                f"order {report.first_alias_observation}."
            )
        if report.n_observations < excitation_count - 1:
            message += (
                f" The GUI check is limited to the first "
                f"{report.n_observations} orders of {excitation_count - 1}."
            )
        message += f" Recommended: {recommended_text}."
        if not recommendation.meets_target:
            message += " No tested grid reached the 1% train-error target."
        if self.flash_auto_spoiler.isChecked() and getattr(
            self, "_flash_auto_spoiler_clipped", False
        ):
            message += (
                " Auto spoiler reached the control or gradient limit before its target."
            )
        elif self.flash_auto_spoiler.isChecked():
            message += " Auto spoiler targets the first coherence null."
        self._flash_spoiling_quality_rows = [
            ("Sequence", "FLASH (2D)"),
            (
                "Cycles / phantom voxel XYZ",
                ", ".join(f"{value:.4g}" for value in cycles_xyz),
            ),
            (
                "Current subvoxel grid",
                f"{counts[0]}×{counts[1]}×{counts[2]} "
                f"{self.subvoxel_sampling_method}",
            ),
            (
                "Ideal coherence after one crusher",
                f"{100 * report.single_continuous_coherence:.3g}%",
            ),
            (
                "Sampled coherence after one crusher",
                f"{100 * report.single_sampled_coherence:.3g}%",
            ),
            (
                "Maximum train sampling error",
                f"{100 * report.maximum_sampling_error:.3g}%",
            ),
            ("Evaluation source", report_source),
            (
                "Recommended grid",
                f"{recommendation_counts[0]}×{recommendation_counts[1]}×"
                f"{recommendation_counts[2]} midpoint "
                f"({recommendation.spins_per_voxel} spins; "
                f"{100 * recommendation.maximum_sampling_error:.3g}% error)",
            ),
        ]
        if report.first_alias_observation is not None:
            self._flash_spoiling_quality_rows.append(
                (
                    "First artificial rephasing",
                    f"Order {report.first_alias_observation}",
                )
            )
        self.flash_spoiler_info.setText(message)
        set_tone(self.flash_spoiler_info, "warning" if warning else "ok")
        phases = np.asarray(report.phase_cycles_per_voxel, dtype=float).reshape(-1, 3)
        adc_rows = report_source == "actual ADC moment origins"
        # ADC rows are relative to the first ADC, so they start at ADC 2.
        first_observation = 2 if adc_rows else 1
        self._flash_spoiling_analysis = SpoilingAnalysisSnapshot(
            title="FLASH (2D): repeated gradient crusher",
            summary=message,
            phases=phases,
            weights=np.ones(phases.shape[0]),
            observation=np.arange(phases.shape[0]) + first_observation,
            observation_label="ADC number" if adc_rows else "Crusher order",
            sampling=sampling,
            recommendation=recommendation,
            weighted=False,
            warning=warning,
        )
        recommendation_is_current = (
            self.subvoxel_sampling_method == recommendation.method
            and counts == recommendation.counts_xyz
        )
        self.flash_apply_recommended_grid.setEnabled(not recommendation_is_current)
        self.flash_apply_recommended_grid.setText(
            "Grid already train-safe"
            if recommendation_is_current
            else f"Apply {recommendation_counts[0]}×{recommendation_counts[1]}"
            f"×{recommendation_counts[2]} midpoint grid"
        )
        if (
            hasattr(self, "spoiling_quality_info")
            and self.sequence_source.currentIndex() == self.FLASH_SOURCE
        ):
            self._sync_flash_spoiling_quality()

    def _apply_flash_recommended_spin_grid(self):
        recommendation = getattr(self, "_flash_spin_grid_recommendation", None)
        if recommendation is None:
            return
        if self.app_settings is not None:
            self.app_settings.setValue(
                "sequence/subvoxel_sampling_method", recommendation.method
            )
            for axis, count in zip("xyz", recommendation.counts_xyz):
                self.app_settings.setValue(
                    f"sequence/subvoxel_spins_{axis}", int(count)
                )
            self.app_settings.sync()
        self.set_spoiler_configuration(
            self.spoiler_mode, recommendation.counts_xyz, recommendation.method
        )

    def _apply_current_recommended_spin_grid(self):
        recommendation = getattr(self, "_spoiling_spin_grid_recommendation", None)
        if recommendation is None:
            return
        if self.app_settings is not None:
            self.app_settings.setValue(
                "sequence/subvoxel_sampling_method", recommendation.method
            )
            for axis, count in zip("xyz", recommendation.counts_xyz):
                self.app_settings.setValue(
                    f"sequence/subvoxel_spins_{axis}", int(count)
                )
            self.app_settings.sync()
        self.set_spoiler_configuration(
            self.spoiler_mode, recommendation.counts_xyz, recommendation.method
        )

    def _two_dimensional_spoiler_spec(self, source_index):
        if source_index == self.EPI_SOURCE:
            enabled = self.epi_spoil_after_slice.isChecked()
            role_reference_sizes = (
                self.epi_read_fov_mm.value() / (1000.0 * self.read_matrix.value()),
                self.epi_phase_fov_mm.value() / (1000.0 * self.phase_matrix.value()),
                self.epi_slice_thickness_mm.value() / 1000.0,
            )
            role_cycles = (
                self.epi_spoiler_cycles_per_voxel.value(),
                self.epi_spoiler_cycles_per_voxel.value(),
                self.epi_spoiler_cycles_per_slice.value(),
            )
            excitation_count = (
                self.epi_slice_count.value() * self.epi_repetitions.value()
            )
            name = "EPI / spiral end-of-slice spoiler"
        elif source_index == self.CSI_SOURCE:
            enabled = self.csi_spoil_after_readout.isChecked()
            role_reference_sizes = (
                self.csi_read_fov_mm.value() / (1000.0 * self.csi_read_matrix.value()),
                self.csi_phase_fov_mm.value()
                / (1000.0 * self.csi_phase_matrix.value()),
                self.csi_slice_thickness_mm.value() / 1000.0,
            )
            role_cycles = (
                self.csi_spoiler_cycles_per_voxel.value(),
                self.csi_spoiler_cycles_per_voxel.value(),
                self.csi_spoiler_cycles_per_slice.value(),
            )
            excitation_count = (
                self.csi_read_matrix.value()
                * self.csi_phase_matrix.value()
                * self.csi_repetitions.value()
            )
            name = "CSI end-of-FID spoiler"
        elif source_index == self.EPSI_MGE_SOURCE:
            enabled = self.epsi_spoil_after_readout.isChecked()
            role_reference_sizes = (
                self.epsi_read_fov_mm.value()
                / (1000.0 * self.epsi_read_matrix.value()),
                self.epsi_phase_fov_mm.value()
                / (1000.0 * self.epsi_phase_matrix.value()),
                self.epsi_slice_thickness_mm.value() / 1000.0,
            )
            role_cycles = (
                self.epsi_spoiler_cycles_per_voxel.value(),
                self.epsi_spoiler_cycles_per_voxel.value(),
                self.epsi_spoiler_cycles_per_slice.value(),
            )
            excitation_count = (
                self.epsi_phase_matrix.value()
                * self.epsi_slice_count.value()
                * self.epsi_repetitions.value()
            )
            name = "EPSI / MGE end-of-echo-train spoiler"
        elif source_index == self.INVERSION_RECOVERY_SOURCE:
            role_cycles = (
                self.ir_spoiler_cycles_per_voxel.value(),
                self.ir_spoiler_cycles_per_voxel.value(),
                self.ir_spoiler_cycles_per_slice.value(),
            )
            enabled = any(cycles > 0.0 for cycles in role_cycles)
            role_reference_sizes = (
                self.ir_read_fov_mm.value() / (1000.0 * self.ir_read_matrix.value()),
                self.ir_phase_fov_mm.value() / (1000.0 * self.ir_phase_matrix.value()),
                self.ir_slice_thickness_mm.value() / 1000.0,
            )
            excitation_count = self.ir_slice_count.value() * self._ir_repetition_count()
            if self.ir_readout.currentData() != "epi":
                excitation_count *= self.ir_phase_matrix.value()
            name = "Inversion recovery end-of-readout spoiler"
        elif source_index == self.RARE_SOURCE:
            role_cycles = (
                self.rare_spoiler_cycles_per_voxel.value(),
                self.rare_spoiler_cycles_per_voxel.value(),
                self.rare_spoiler_cycles_per_slice.value(),
            )
            enabled = any(cycles > 0.0 for cycles in role_cycles)
            role_reference_sizes = (
                self.rare_read_fov_mm.value()
                / (1000.0 * self.rare_read_matrix.value()),
                self.rare_phase_fov_mm.value()
                / (1000.0 * self.rare_phase_matrix.value()),
                self.rare_slice_thickness_mm.value() / 1000.0,
            )
            shots = max(
                1,
                self.rare_phase_matrix.value()
                // max(1, self.rare_echo_train_length.value()),
            )
            excitation_count = (
                self.rare_slice_count.value()
                * shots
                * (self.rare_repetitions.value() + self.rare_dummy_shots.value())
            )
            name = "RARE end-of-echo-train spoiler"
        else:
            raise ValueError("Source has no two-dimensional spoiler configuration")

        frame = self._two_dimensional_encoding_frame(source_index)
        phantom_voxel_sizes = self._phantom_voxel_sizes_xyz_m()
        if phantom_voxel_sizes is None:
            voxel_sizes = np.zeros(3, dtype=float)
            for role, size in zip(("read", "phase", "partition"), role_reference_sizes):
                axis, _ = frame.axis_and_sign(role)
                voxel_sizes["xyz".index(axis)] = size
        else:
            voxel_sizes = np.asarray(phantom_voxel_sizes, dtype=float)

        cycles_xyz = np.zeros(3, dtype=float)
        minimum_counts = [1, 1, 1]
        for role, cycles, reference_size in zip(
            ("read", "phase", "partition"), role_cycles, role_reference_sizes
        ):
            axis, _ = frame.axis_and_sign(role)
            axis_index = "xyz".index(axis)
            cycles_xyz[axis_index] = (
                cycles * voxel_sizes[axis_index] / reference_size if enabled else 0.0
            )
            minimum_counts[axis_index] = max(
                1,
                int(np.ceil(voxel_sizes[axis_index] / reference_size - 1e-12)),
            )
        return {
            "name": name,
            "enabled": enabled,
            "cycles_xyz": cycles_xyz,
            "minimum_counts": minimum_counts,
            "excitation_count": excitation_count,
        }

    def _ss_bssfp_spoiler_spec(self):
        voxel_sizes = np.asarray(self._ss_bssfp_reference_voxel_sizes_m())
        frame = self._three_dimensional_encoding_frame(self.SS_BSSFP_SOURCE)
        minimum_counts = [1, 1, 1]
        for role, role_fov, matrix_size in zip(
            ("read", "phase", "partition"),
            self._ss_bssfp_fov_m(),
            (
                self.ss_bssfp_read_matrix.value(),
                self.ss_bssfp_phase_matrix.value(),
                self.ss_bssfp_partition_matrix.value(),
            ),
        ):
            axis, _ = frame.axis_and_sign(role)
            axis_index = "xyz".index(axis)
            reference_size = role_fov / matrix_size
            minimum_counts[axis_index] = max(
                1,
                int(np.ceil(voxel_sizes[axis_index] / reference_size - 1e-12)),
            )
        cycles_xyz = self._ss_bssfp_effective_spoiler_cycles_xyz()
        return {
            "name": "Spectral-spatial bSSFP end-of-volume spoiler",
            "enabled": bool(np.any(np.abs(cycles_xyz) > 1e-12)),
            "cycles_xyz": cycles_xyz,
            "minimum_counts": minimum_counts,
            "excitation_count": self.ss_bssfp_repetitions.value(),
        }

    def _set_spoiling_quality_table(self, rows, *, warning=False):
        """Render spoiling quality as a rich table in the info-button tooltip."""
        if not hasattr(self, "spoiling_quality_button"):
            return
        tone = "warning" if warning else "ok"
        status = "Review recommended" if warning else "Quality available"
        body = "".join(
            "<tr>"
            f"<th align='left' valign='top'>{html.escape(str(parameter))}</th>"
            f"<td>{html.escape(str(value))}</td>"
            "</tr>"
            for parameter, value in rows
        )
        self.spoiling_quality_button.setToolTip(
            "<div style='white-space:normal'>"
            "<b>Spoiling quality</b><br><br>"
            "<table cellspacing='0' cellpadding='4'>"
            f"{body}"
            "</table></div>"
        )
        set_tone(self.spoiling_quality_button, tone)
        self.spoiling_quality_status.setText(status)
        set_tone(self.spoiling_quality_status, tone)

    def _set_spoiling_quality_unavailable(self, message, warning=False):
        if not hasattr(self, "spoiling_quality_info"):
            return
        self._spoiling_spin_grid_recommendation = None
        self.spoiling_quality_info.setText(message)
        set_tone(self.spoiling_quality_info, "warning" if warning else "muted")
        self._set_spoiling_quality_table(
            (("Status", "Warning" if warning else "Information"), ("Details", message)),
            warning=warning,
        )
        self.spoiling_apply_recommended_grid.setEnabled(False)
        self.spoiling_apply_recommended_grid.setVisible(False)
        self._publish_spoiling_analysis(None, message)

    def _publish_spoiling_analysis(self, snapshot, message=None):
        view = getattr(self, "spoiling_analysis_view", None)
        if view is not None:
            view.set_snapshot(snapshot, message)
        if snapshot is not None and not self._auto_spin_grid_pending:
            # Deferred, so the caller finishes its update before the grid
            # changes and triggers the next one.
            self._auto_spin_grid_pending = True
            QTimer.singleShot(0, self._auto_adjust_spin_grid)

    def _spin_grid_auto_adjust_toggled(self, checked):
        if self.app_settings is not None:
            self.app_settings.setValue("sequence/subvoxel_auto_adjust", bool(checked))
            self.app_settings.sync()
        if checked:
            self._auto_spin_grid_history = []
            self._auto_adjust_spin_grid()

    def _auto_adjust_spin_grid(self):
        """Select the recommended subvoxel grid when auto adjust is enabled."""
        self._auto_spin_grid_pending = False
        recommendation = getattr(self, "_spoiling_spin_grid_recommendation", None)
        if (
            self.spoiler_mode != "gradient"
            or not self.spoiling_auto_adjust.isChecked()
            or recommendation is None
        ):
            return
        target = (recommendation.method, tuple(recommendation.counts_xyz))
        current = (
            self.subvoxel_sampling_method,
            tuple(int(value) for value in self.subvoxel_spin_counts),
        )
        if target == current:
            return
        # FLASH auto spoilers depend on the grid, so a grid change can change
        # the recommendation. Stop when a quick chain of adjustments would
        # return to a grid it has just left.
        now = time.monotonic()
        if now - self._auto_spin_grid_time > 1.0:
            self._auto_spin_grid_history = []
        if target in self._auto_spin_grid_history:
            return
        self._auto_spin_grid_history.append(current)
        self._auto_spin_grid_time = now
        self._apply_current_recommended_spin_grid()

    def _set_configured_spoiling_quality(self, spec):
        cycles_xyz = np.asarray(spec["cycles_xyz"], dtype=float)
        counts = tuple(int(value) for value in self.subvoxel_spin_counts)
        if not spec["enabled"] or not np.any(np.abs(cycles_xyz) > 1e-12):
            self._set_spoiling_quality_unavailable(
                f"{spec['name']}: no gradient spoiler is active. Expected "
                "remaining coherent signal is 100% for this spoiler unit.",
                warning=True,
            )
            return

        minimum_counts = [int(value) for value in spec["minimum_counts"]]
        for axis_index, cycles in enumerate(cycles_xyz):
            if abs(cycles) > 1e-12:
                minimum_counts[axis_index] = max(2, minimum_counts[axis_index])
        excitation_count = max(1, int(spec["excitation_count"]))
        analyzed_excitation_count = min(excitation_count, 1024)
        sampling = SpinSampling(counts, method=self.subvoxel_sampling_method)
        report = analyze_repeated_spoiler_train(
            tuple(float(value) for value in cycles_xyz),
            sampling,
            analyzed_excitation_count,
        )
        maximum_spins = max(512, int(np.prod(minimum_counts)))
        recommendation = recommend_spin_grid(
            tuple(float(np.round(value, 12)) for value in cycles_xyz),
            analyzed_excitation_count,
            tuple(minimum_counts),
            "midpoint",
            0.01,
            maximum_spins,
            max(32, max(minimum_counts)),
        )
        self._spoiling_spin_grid_recommendation = recommendation
        recommendation_counts = recommendation.counts_xyz
        message = (
            f"{spec['name']}. Effective cycles/phantom voxel XYZ: "
            + ", ".join(f"{value:.4g}" for value in cycles_xyz)
            + ". Remaining coherent signal after one spoiler: "
            + f"ideal {100 * report.single_continuous_coherence:.3g}%, "
            + f"{counts[0]}×{counts[1]}×{counts[2]} "
            + f"{_SPIN_GRID_METHOD_LABELS[self.subvoxel_sampling_method]} grid "
            + f"{100 * report.single_sampled_coherence:.3g}%. "
            + f"Across {max(1, report.n_observations)} accumulated spoiler "
            + "orders, maximum sampling error is "
            + f"{100 * report.maximum_sampling_error:.3g}%."
        )
        if report.first_alias_observation is not None:
            message += (
                " Warning: artificial subvoxel rephasing starts at spoiler "
                f"order {report.first_alias_observation}."
            )
        if report.n_observations < excitation_count - 1:
            message += (
                f" The check is limited to the first {report.n_observations} "
                f"orders of {excitation_count - 1}."
            )
        message += (
            f" Recommended: {recommendation_counts[0]}×"
            f"{recommendation_counts[1]}×{recommendation_counts[2]} regular "
            f"midpoint spins ({recommendation.spins_per_voxel} total; train "
            f"error {100 * recommendation.maximum_sampling_error:.3g}%)."
        )
        if not recommendation.meets_target:
            message += " No tested grid reached the 1% train-error target."
        warning = (
            report.single_continuous_coherence > 0.05
            or report.maximum_sampling_error > 0.05
        )
        self.spoiling_quality_info.setText(message)
        set_tone(self.spoiling_quality_info, "warning" if warning else "ok")
        quality_rows = [
            ("Sequence", spec["name"]),
            (
                "Cycles / phantom voxel XYZ",
                ", ".join(f"{value:.4g}" for value in cycles_xyz),
            ),
            (
                "Current subvoxel grid",
                f"{counts[0]}×{counts[1]}×{counts[2]} "
                f"{_SPIN_GRID_METHOD_LABELS[self.subvoxel_sampling_method]}",
            ),
            (
                "Ideal coherence after one spoiler",
                f"{100 * report.single_continuous_coherence:.3g}%",
            ),
            (
                "Sampled coherence after one spoiler",
                f"{100 * report.single_sampled_coherence:.3g}%",
            ),
            (
                "Maximum train sampling error",
                f"{100 * report.maximum_sampling_error:.3g}%",
            ),
            ("Evaluated spoiler orders", str(max(1, report.n_observations))),
            (
                "Recommended grid",
                f"{recommendation_counts[0]}×{recommendation_counts[1]}×"
                f"{recommendation_counts[2]} midpoint "
                f"({recommendation.spins_per_voxel} spins; "
                f"{100 * recommendation.maximum_sampling_error:.3g}% error)",
            ),
        ]
        if report.first_alias_observation is not None:
            quality_rows.append(
                (
                    "First artificial rephasing",
                    f"Order {report.first_alias_observation}",
                )
            )
        if not recommendation.meets_target:
            quality_rows.append(("1% target", "No tested grid reached the target"))
        self._set_spoiling_quality_table(quality_rows, warning=warning)
        recommendation_is_current = (
            self.subvoxel_sampling_method == recommendation.method
            and counts == recommendation.counts_xyz
        )
        self.spoiling_apply_recommended_grid.setVisible(True)
        self.spoiling_apply_recommended_grid.setEnabled(not recommendation_is_current)
        self.spoiling_apply_recommended_grid.setText(
            "Grid already train-safe"
            if recommendation_is_current
            else f"Apply {recommendation_counts[0]}×{recommendation_counts[1]}"
            f"×{recommendation_counts[2]} midpoint grid"
        )
        phases = np.asarray(report.phase_cycles_per_voxel, dtype=float).reshape(-1, 3)
        self._publish_spoiling_analysis(
            SpoilingAnalysisSnapshot(
                title=f"{spec['name']}: repeated gradient spoiler",
                summary=message,
                phases=phases,
                weights=np.ones(phases.shape[0]),
                observation=np.arange(1, phases.shape[0] + 1),
                observation_label="Spoiler order",
                sampling=sampling,
                recommendation=recommendation,
                weighted=False,
                warning=warning,
            )
        )

    def _sync_flash_spoiling_quality(self):
        if not hasattr(self, "spoiling_quality_info"):
            return
        self._spoiling_spin_grid_recommendation = getattr(
            self, "_flash_spin_grid_recommendation", None
        )
        self.spoiling_quality_info.setText(
            "FLASH (2D). " + self.flash_spoiler_info.text()
        )
        set_tone(self.spoiling_quality_info, tone_of(self.flash_spoiler_info))
        flash_rows = getattr(
            self,
            "_flash_spoiling_quality_rows",
            (("Sequence", "FLASH (2D)"), ("Details", self.flash_spoiler_info.text())),
        )
        self._set_spoiling_quality_table(
            flash_rows,
            warning=tone_of(self.flash_spoiler_info) == "warning",
        )
        self.spoiling_apply_recommended_grid.setVisible(True)
        self.spoiling_apply_recommended_grid.setEnabled(
            self.flash_apply_recommended_grid.isEnabled()
        )
        self.spoiling_apply_recommended_grid.setText(
            self.flash_apply_recommended_grid.text()
        )
        self._publish_spoiling_analysis(
            getattr(self, "_flash_spoiling_analysis", None),
            "FLASH spoiling analysis is not available yet.",
        )

    def _spoiling_object_relaxation(self, phantom):
        """Return the longest T1/T2 and relative equilibrium Mz of the object.

        The longest times keep pathways alive longest, so the estimate stays
        conservative for heterogeneous phantoms. Hyperpolarized phantoms do not
        recover towards their initial magnetization, which is modeled as zero
        relative equilibrium.
        """
        if self.object_source.currentIndex() == 1:
            return self.t1_ms.value() / 1000.0, self.t2_ms.value() / 1000.0, 1.0
        relaxation = []
        for name in ("t1_map", "t2_map"):
            values = np.asarray(getattr(phantom, name, ()), dtype=float).ravel()
            values = values[np.isfinite(values) & (values > 0.0)]
            relaxation.append(float(np.max(values)) if values.size else np.inf)
        equilibrium = 0.0 if hasattr(phantom, "pools") else 1.0
        return relaxation[0], relaxation[1], equilibrium

    def _imported_pulseq_pathway_analysis(self, voxel_basis, relaxation):
        """Return cached pathways, deduplicated rows and grid recommendation."""
        program = self.program
        key = (
            np.asarray(voxel_basis, dtype=float).tobytes(),
            tuple(float(value) for value in relaxation),
        )
        cached = getattr(self, "_imported_pulseq_pathway_cache", None)
        if cached is not None and cached[0] is program and cached[1] == key:
            return cached[2]
        t1_s, t2_s, equilibrium = relaxation
        train = coherence_pathways_from_program(
            program,
            voxel_basis,
            t1_s=t1_s,
            t2_s=t2_s,
            longitudinal_equilibrium=equilibrium,
        )
        phases, weights = deduplicate_observations(
            train.phase_cycles_per_voxel, train.weights
        )
        gradient_axes = np.zeros(3, dtype=bool)
        for event in program.gradient_events:
            if np.any(np.abs(np.asarray(event.samples_hz_per_m, dtype=float)) > 1e-12):
                gradient_axes["xyz".index(event.axis)] = True
        gradient_resolved_voxel_axes = np.any(
            np.abs(np.asarray(voxel_basis, dtype=float)[gradient_axes, :]) > 1e-15,
            axis=0,
        )
        # A centred singleton cannot resolve gradient phase or slice-selective
        # RF evolution, so every gradient-resolved voxel axis keeps two points.
        minimum_counts = tuple(
            (
                2
                if gradient_resolved_voxel_axes[axis]
                or np.any(np.abs(phases[:, axis]) > 1e-12)
                else 1
            )
            for axis in range(3)
        )
        recommendation = recommend_spin_grid_for_pathways(
            phases,
            weights,
            minimum_counts,
            0.01,
            max(512, int(np.prod(minimum_counts))),
            max(32, max(minimum_counts)),
        )
        result = (train, phases, weights, recommendation)
        self._imported_pulseq_pathway_cache = (program, key, result)
        return result

    def _set_imported_pulseq_spoiling_quality(self):
        phantom = None
        voxel_basis = None
        if self.object_source.currentIndex() == 0:
            phantom = self._selected_designed_phantom()
            if phantom is None:
                phantom = self.phantom
        elif self.object_source.currentIndex() == 1:
            voxel_sizes = self._phantom_voxel_sizes_xyz_m()
            if voxel_sizes is not None:
                voxel_basis = np.diag(np.asarray(voxel_sizes, dtype=float))
        if phantom is not None:
            voxel_basis = phantom_voxel_basis_m(phantom)
        if self.program is None or voxel_basis is None:
            self._set_spoiling_quality_unavailable(
                "Imported Pulseq sequence: select a 3D phantom and load a "
                "sequence with RF pulses and ADCs to estimate spoiling quality."
            )
            return
        if self._loaded_pulseq_declares_ideal_spoilers():
            self._set_spoiling_quality_unavailable(
                "Imported Pulseq sequence declares ideal spoilers "
                f"({IDEAL_SPOILER_DEFINITION}). Use the Ideal spoiler mode; "
                "its gradient waveforms need no subvoxel spin grid."
            )
            return
        relaxation = self._spoiling_object_relaxation(phantom)
        try:
            train, phases, weights, recommendation = (
                self._imported_pulseq_pathway_analysis(voxel_basis, relaxation)
            )
        except ValueError as exc:
            self._set_spoiling_quality_unavailable(
                f"Imported Pulseq sequence: spoiling quality is unavailable ({exc})."
            )
            return
        if train.evaluated_adc_count == 0:
            self._set_spoiling_quality_unavailable(
                "Imported Pulseq sequence: the sequence has no ADC after an RF "
                "pulse, so no coherence pathway can be evaluated."
            )
            return
        self._spoiling_spin_grid_recommendation = recommendation
        sampling = SpinSampling(
            tuple(int(value) for value in self.subvoxel_spin_counts),
            method=self.subvoxel_sampling_method,
        )
        current = weighted_pathway_sampling_error(phases, weights, sampling)
        counts = sampling.counts_xyz
        recommended_counts = recommendation.counts_xyz
        current_grid = (
            f"{counts[0]}×{counts[1]}×{counts[2]} "
            f"{_SPIN_GRID_METHOD_LABELS[sampling.method]}"
        )
        recommended_grid = (
            f"{recommended_counts[0]}×{recommended_counts[1]}×"
            f"{recommended_counts[2]} "
            f"{_SPIN_GRID_METHOD_LABELS[recommendation.method]}"
        )

        def error_text(value, is_rms):
            return f"{100 * value:.3g}%" + (" RMS" if is_rms else "")

        t1_s, t2_s, equilibrium = relaxation
        relaxation_text = ", ".join(
            f"{name} {'∞' if not np.isfinite(value) else f'{1000 * value:.4g} ms'}"
            for name, value in (("T1", t1_s), ("T2", t2_s))
        )
        if equilibrium == 0.0:
            relaxation_text += ", no Mz recovery (hyperpolarized)"
        message = (
            "Imported Pulseq sequence: coherence pathways of "
            f"{train.evaluated_adc_count} "
            f"ADCs after {train.rf_pulse_count} RF pulses "
            f"({train.refocusing_pulse_count} refocusing) were followed with "
            f"{relaxation_text}. {weights.size} pathway phases reach at least "
            "1% of the strongest coherence at an ADC (strongest "
            f"{100 * max(train.maximum_weight, 0.0):.3g}%). Weighted subvoxel "
            f"sampling error of the {current_grid} grid: "
            f"{error_text(current.maximum_error, current.error_is_rms)}. "
            f"Recommended: {recommended_grid} "
            f"({recommendation.spins_per_voxel} spins/voxel; "
            f"{error_text(recommendation.maximum_sampling_error, recommendation.error_is_rms)})."
        )
        if not recommendation.meets_target:
            message += (
                " No tested grid reached the 1% target; check convergence by "
                "repeating the simulation with more spins."
            )
        if train.evaluated_adc_count < train.total_adc_count:
            message += (
                f" The check is limited to the first {train.evaluated_adc_count} "
                f"ADCs of {train.total_adc_count}."
            )
        if train.states_were_capped:
            message += (
                " The number of tracked pathways hit its limit, so weak "
                "pathways were dropped."
            )
        warning = current.maximum_error > 0.05
        self.spoiling_quality_info.setText(message)
        set_tone(self.spoiling_quality_info, "warning" if warning else "ok")
        quality_rows = [
            ("Sequence", "Imported Pulseq coherence pathways"),
            (
                "Evaluated ADCs",
                f"{train.evaluated_adc_count} of {train.total_adc_count}",
            ),
            (
                "RF pulses",
                f"{train.rf_pulse_count} ({train.refocusing_pulse_count} refocusing)",
            ),
            ("Relaxation", relaxation_text),
            ("Pathway phases ≥ 1%", str(weights.size)),
            ("Current subvoxel grid", current_grid),
            (
                "Weighted sampling error",
                error_text(current.maximum_error, current.error_is_rms),
            ),
            (
                "Recommended grid",
                f"{recommended_grid} ({recommendation.spins_per_voxel} spins; "
                f"{error_text(recommendation.maximum_sampling_error, recommendation.error_is_rms)})",
            ),
        ]
        if current.worst_phase_cycles_per_voxel is not None:
            quality_rows.append(
                (
                    "Worst pathway (cycles/voxel XYZ)",
                    ", ".join(
                        f"{value:.3g}" for value in current.worst_phase_cycles_per_voxel
                    )
                    + f"; weight {100 * current.worst_weight:.3g}%",
                )
            )
        if not recommendation.meets_target:
            quality_rows.append(("1% target", "No tested grid reached the target"))
        self._set_spoiling_quality_table(quality_rows, warning=warning)
        recommendation_is_current = (
            sampling.method == recommendation.method and counts == recommended_counts
        )
        self.spoiling_apply_recommended_grid.setVisible(True)
        self.spoiling_apply_recommended_grid.setEnabled(not recommendation_is_current)
        self.spoiling_apply_recommended_grid.setText(
            "Recommended grid already selected"
            if recommendation_is_current
            else f"Apply {recommended_grid} grid"
        )
        self._publish_spoiling_analysis(
            SpoilingAnalysisSnapshot(
                title="Imported Pulseq sequence: coherence pathways",
                summary=message,
                phases=np.asarray(train.phase_cycles_per_voxel, dtype=float).reshape(
                    -1, 3
                ),
                weights=np.asarray(train.weights, dtype=float),
                observation=np.asarray(train.adc_indices, dtype=float) + 1.0,
                observation_label="ADC number",
                sampling=sampling,
                recommendation=recommendation,
                weighted=True,
                warning=warning,
            )
        )

    def _update_spoiling_quality(self, *_):
        if not hasattr(self, "spoiling_quality_info"):
            return
        source_index = self.sequence_source.currentIndex()
        if source_index in {
            self.EPI_SOURCE,
            self.CSI_SOURCE,
            self.EPSI_MGE_SOURCE,
            self.INVERSION_RECOVERY_SOURCE,
            self.RARE_SOURCE,
        }:
            self._set_configured_spoiling_quality(
                self._two_dimensional_spoiler_spec(source_index)
            )
        elif source_index == self.FLASH_SOURCE:
            self._sync_flash_spoiling_quality()
        elif source_index == self.SS_BSSFP_SOURCE:
            self._set_configured_spoiling_quality(self._ss_bssfp_spoiler_spec())
        elif source_index in {
            self.BSSFP_SOURCE,
            self.RADIAL_ME_BSSFP_SOURCE,
            self.ME_BSSFP_SOURCE,
        }:
            self._set_spoiling_quality_unavailable(
                "Effective net spoiler: 0 cycles/voxel. Expected remaining "
                "coherent signal is 100% because this sequence is fully balanced "
                "during acquisition and intentionally retains transverse coherence."
            )
        elif source_index == self.SLICE_SELECTION_SOURCE:
            self._set_spoiling_quality_unavailable(
                "RF + Slice Selection has no spoiler. Inspect the local "
                "magnetization under Spatial Magnetization."
            )
        elif source_index == self.PRESS_SOURCE:
            self._set_spoiling_quality_unavailable(
                "PRESS crushers bracket each refocusing pulse and dephase "
                "signal from outside the voxel across its isochromats; a single "
                "isochromat keeps its magnitude. The end spoiler is applied "
                "after each FID when enabled."
            )
        elif source_index == self.SLICE_FID_SOURCE:
            cycles = self.slice_fid_spoiler_cycles_per_slice.value()
            if not self.slice_fid_spoil_after_readout.isChecked():
                cycles = 0.0
            self._set_spoiling_quality_unavailable(
                f"Slice-selective FID spoiler: {cycles:.4g} cycles across the "
                "slice thickness after each FID. It dephases the slice's "
                "isochromats along the slice normal; a single isochromat keeps "
                "its magnitude."
            )
        elif source_index == self.INTERNAL_SOURCE:
            self._set_spoiling_quality_unavailable(
                "Internal FID has no gradient spoiler (0 cycles/voxel). Expected "
                "remaining coherent signal from gradient spoiling is 100%."
            )
        else:
            self._set_imported_pulseq_spoiling_quality()

    def _update_spoiling_quality_visibility(self):
        """Show physical spoiler diagnostics only for gradient simulation."""
        if hasattr(self, "spoiling_quality_group"):
            self.spoiling_quality_group.setVisible(self.spoiler_mode == "gradient")
        self._update_ideal_crusher_reminder()

    def _update_ideal_crusher_reminder(self):
        """Suggest the ideal crusher when a generated sequence uses gradients."""
        banner = getattr(self, "ideal_crusher_banner", None)
        source = getattr(self, "sequence_source", None)
        if banner is None or source is None:
            return
        banner.setVisible(
            self.spoiler_mode == "gradient"
            and source.currentIndex() in self.GENERATED_SOURCES
            # RARE needs the gradient crushers around its refocusing pulses.
            and source.currentIndex() != self.RARE_SOURCE
            and not self._ideal_crusher_reminder_dismissed
        )

    def _accept_ideal_crusher(self):
        """Switch to ideal crushers and persist the choice like Settings does."""
        if self.app_settings is not None:
            self.app_settings.setValue("sequence/spoiler_mode", "ideal")
            self.app_settings.sync()
        self.set_spoiler_configuration(
            "ideal", (1, 1, 1), self.subvoxel_sampling_method
        )

    def _rare_slice_axis_index(self):
        frame = self._two_dimensional_encoding_frame(self.RARE_SOURCE)
        axis, _ = frame.axis_and_sign("partition")
        return "xyz".index(axis)

    def _update_rare_crusher_notice(self):
        """Explain when the RARE crushers cannot act on the simulated spins."""
        if not hasattr(self, "rare_crusher_notice"):
            return
        crushers = self.rare_crusher_cycles_per_slice.value() > 0.0
        try:
            slice_spins = int(self.subvoxel_spin_counts[self._rare_slice_axis_index()])
        except Exception:
            slice_spins = 1
        if self.spoiler_mode != "gradient":
            text = (
                "Ideal spoiler mode simulates one spin per voxel, so the "
                "crushers cannot remove the refocusing-pulse FIDs and "
                "unwanted echo pathways. Voxels at the slice edges then cause "
                "ghosts along the phase direction. Simulate the crushers for "
                "realistic RARE images."
            )
        elif slice_spins < 8:
            text = (
                f"Only {slice_spins} subvoxel spin"
                f"{'s' if slice_spins != 1 else ''} along the slice normal; "
                "the crushers need about 8 or more to dephase the unwanted "
                "echo pathways."
            )
        else:
            text = ""
        show = bool(text) and crushers
        self.rare_crusher_notice.setText(text)
        self.rare_crusher_notice.setVisible(show)
        self.rare_use_gradient_crushers.setVisible(show)

    def _use_rare_gradient_crushers(self):
        """Switch to gradient spoiling with spins along the RARE slice normal."""
        counts = (
            list(self.subvoxel_spin_counts)
            if self.spoiler_mode == "gradient"
            else [1, 1, 1]
        )
        axis_index = self._rare_slice_axis_index()
        counts[axis_index] = max(
            int(counts[axis_index]), self.RARE_SLICE_SUBVOXEL_SPINS
        )
        if self.app_settings is not None:
            self.app_settings.setValue("sequence/spoiler_mode", "gradient")
            for axis, count in zip("xyz", counts):
                self.app_settings.setValue(
                    f"sequence/subvoxel_spins_{axis}", int(count)
                )
            self.app_settings.setValue("sequence/subvoxel_auto_adjust", False)
            self.app_settings.sync()
        self.set_spoiler_configuration(
            "gradient", tuple(counts), self.subvoxel_sampling_method, auto_adjust=False
        )
        self._update_rare_crusher_notice()

    def _dismiss_ideal_crusher_reminder(self):
        self._ideal_crusher_reminder_dismissed = True
        self._update_ideal_crusher_reminder()

    def _ss_bssfp_effective_spoiler_cycles_xyz(self):
        voxel_sizes = np.asarray(self._ss_bssfp_reference_voxel_sizes_m())
        cycles_xyz = np.full(
            3, self.ss_bssfp_spoiler_cycles_per_voxel.value(), dtype=float
        )
        fov_cycles = self.ss_bssfp_spoiler_cycles.value()
        frame = self._three_dimensional_encoding_frame(self.SS_BSSFP_SOURCE)
        for role, role_fov in zip(
            ("read", "phase", "partition"), self._ss_bssfp_fov_m()
        ):
            axis, _ = frame.axis_and_sign(role)
            axis_index = "xyz".index(axis)
            cycles_xyz[axis_index] += fov_cycles * voxel_sizes[axis_index] / role_fov
        return cycles_xyz

    def _update_ss_bssfp_spoiler_info(self):
        voxel_sizes = np.asarray(self._ss_bssfp_reference_voxel_sizes_m())
        cycles_xyz = self._ss_bssfp_effective_spoiler_cycles_xyz()
        continuous = float(np.prod(np.abs(np.sinc(cycles_xyz))))
        counts = tuple(int(value) for value in self.subvoxel_spin_counts)
        discrete = 1.0
        for cycles, count in zip(cycles_xyz, counts):
            offsets = (np.arange(count, dtype=float) + 0.5) / count - 0.5
            discrete *= abs(np.mean(np.exp(2j * np.pi * cycles * offsets)))

        messages = [
            "Voxel "
            + " × ".join(f"{value * 1e3:.4g}" for value in voxel_sizes)
            + " mm; effective cycles/voxel "
            + ", ".join(f"{value:.4g}" for value in cycles_xyz)
            + f". Remaining coherent signal: ideal {100 * continuous:.3g}%, "
            + f"{counts[0]}×{counts[1]}×{counts[2]} grid {100 * discrete:.3g}%."
        ]
        warning = continuous > 0.05 or discrete > 0.05
        if continuous < 0.01 and discrete > 0.05:
            messages.append(
                "Warning: this regular subvoxel grid aliases the selected spoiler."
            )

        peak_offsets = self._ss_bssfp_phantom_peak_offsets()
        try:
            receiver_offsets = self._comma_separated_floats(
                self.ss_bssfp_receiver_offsets_hz.text(), "Receiver offsets"
            )
        except ValueError:
            receiver_offsets = ()
        if peak_offsets is None:
            messages.append("Peak matching unavailable for the selected phantom.")
        elif len(receiver_offsets) == len(peak_offsets):
            detuning = np.asarray(receiver_offsets) - np.asarray(peak_offsets)
            if np.max(np.abs(detuning), initial=0.0) > 1e-6:
                warning = True
                messages.append(
                    "Receiver/phantom mismatch: "
                    + ", ".join(f"{value:+.4g} Hz" for value in detuning)
                    + "."
                )
            else:
                messages.append("Receiver offsets match the named phantom peaks.")
        self.ss_bssfp_spoiler_info.setText(" ".join(messages))
        set_tone(self.ss_bssfp_spoiler_info, "warning" if warning else "ok")
        if (
            hasattr(self, "spoiling_quality_info")
            and self.sequence_source.currentIndex() == self.SS_BSSFP_SOURCE
        ):
            self._update_spoiling_quality()

    def _radial_me_bssfp_changed(self, *_):
        self._update_radial_me_bssfp_labels()
        self._update_spoiling_quality()
        if self.sequence_source.currentIndex() == 5:
            self._request_generated_sequence_refresh()

    def _me_bssfp_changed(self, *_):
        self._update_me_bssfp_labels()
        self._update_spoiling_quality()
        if self.sequence_source.currentIndex() == 6:
            self._request_generated_sequence_refresh()

    def _sequence_nucleus_changed(self, nucleus):
        previous = self.sequence_reference_ppm.blockSignals(True)
        self.sequence_reference_ppm.setValue(
            self.workspace_defaults.sequence_reference_ppm(nucleus)
        )
        self.sequence_reference_ppm.blockSignals(previous)
        self._frequency_reference_changed()

    def _frequency_reference_changed(self, *_):
        self._update_frequency_reference_info()
        active_spsp = False
        for prefix in (
            "fid",
            "epi",
            "epsi",
            "csi",
            "flash",
            "bssfp",
            "ss_bssfp",
            "radial_me",
            "me_bssfp",
            "slice_selection",
            "press",
            "ir",
            "slice_fid",
            "rare",
        ):
            if not hasattr(self, f"{prefix}_rf_pulse_type"):
                continue
            self._update_shared_rf_controls(prefix)
            active_spsp = active_spsp or (
                self._selected_shared_rf_pulse_type(prefix) == "spectral_spatial"
            )
        # Phantom peaks in Hz depend on field strength and sequence reference,
        # so the receiver/phantom match must be re-evaluated here.
        if hasattr(self, "ss_bssfp_spoiler_info"):
            self._update_ss_bssfp_spoiler_info()
        phantom = self._selected_designed_phantom()
        if isinstance(phantom, (SpectralPhantom, DynamicSpectralPhantom)):
            phantom.metadata["sequence_reference_ppm"] = (
                self.sequence_reference_ppm.value()
            )
            phantom_widget = getattr(self.window(), "phantom_widget", None)
            viewer = getattr(phantom_widget, "viewer", None)
            if viewer is not None and viewer.volume_inspector.phantom is phantom:
                viewer.refresh_spectrum()
        # A job in flight still carries the previous frequency definitions.
        self._sequence_generation_inputs_changed()
        generated_sequence = self._generated_pulseq_sequence
        if generated_sequence is not None:
            self._apply_workspace_frequency_reference(generated_sequence)
            if self.program is not None:
                definitions = self.program.metadata.setdefault("definitions", {})
                definitions["FieldStrengthT"] = self.field_strength_t.value()
                definitions["Nucleus"] = self.nucleus.currentText()
                definitions["SequenceReferencePpm"] = (
                    self.sequence_reference_ppm.value()
                )
        if self.sequence_source.currentIndex() in {4, 5, 6} or active_spsp:
            self._request_generated_sequence_refresh()

    def _ernst_angle_context(self, repetition_time_s):
        """Resolve the representative phantom T1 used by one global RF pulse."""
        source_index = self.object_source.currentIndex()
        if source_index == 1:
            t1_values = np.asarray([self.t1_ms.value() / 1000.0], dtype=float)
            weights = np.ones(1, dtype=float)
            source = "built-in phantom"
        elif source_index == 2:
            t1_values = np.asarray([self.probe_t1_ms.value() / 1000.0], dtype=float)
            weights = np.ones(1, dtype=float)
            source = "spin probe"
        else:
            phantom = self._selected_designed_phantom()
            if phantom is None:
                return None
            mask = np.asarray(phantom.mask, dtype=bool)
            t1_map = np.asarray(phantom.t1_map, dtype=float)
            if t1_map.shape != mask.shape:
                return None
            t1_values = t1_map[mask]
            pd_map = getattr(phantom, "pd_map", None)
            if pd_map is None or np.asarray(pd_map).shape != mask.shape:
                weights = np.ones(t1_values.shape, dtype=float)
            else:
                weights = np.maximum(np.asarray(pd_map, dtype=float)[mask], 0.0)
            source = str(getattr(phantom, "name", "selected phantom"))
        valid = np.isfinite(t1_values) & (t1_values > 0.0)
        t1_values = t1_values[valid]
        weights = np.asarray(weights, dtype=float)[valid]
        if t1_values.size == 0:
            return None
        if not np.any(np.isfinite(weights) & (weights > 0.0)):
            weights = np.ones(t1_values.shape, dtype=float)
        else:
            weights = np.where(np.isfinite(weights) & (weights > 0.0), weights, 0.0)
        effective_t1_s = float(np.average(t1_values, weights=weights))
        angles = np.asarray(ernst_angle_deg(repetition_time_s, t1_values), dtype=float)
        return _ErnstAngleContext(
            angle_deg=float(ernst_angle_deg(repetition_time_s, effective_t1_s)),
            angle_range_deg=(float(np.min(angles)), float(np.max(angles))),
            repetition_time_s=float(repetition_time_s),
            effective_t1_s=effective_t1_s,
            t1_range_s=(float(np.min(t1_values)), float(np.max(t1_values))),
            source=source,
        )

    def _update_ernst_controls(self, prefix, repetition_time_ms, *, has_vfa=False):
        use_control = getattr(self, f"{prefix}_use_ernst_angle")
        rf_spoiling = getattr(self, f"{prefix}_rf_spoiling")
        increment = getattr(self, f"{prefix}_rf_spoiling_increment_deg")
        flip_control = getattr(self, f"{prefix}_flip_angle_deg")
        info = getattr(self, f"{prefix}_ernst_info")
        variable_control = (
            getattr(self, f"{prefix}_variable_flip_angle") if has_vfa else None
        )
        variable_enabled = bool(
            variable_control is not None and variable_control.isChecked()
        )
        context = self._ernst_angle_context(float(repetition_time_ms) / 1000.0)
        rf_requested = rf_spoiling.isChecked()
        can_use = not variable_enabled and context is not None
        if use_control.isChecked() and not can_use:
            previous = use_control.blockSignals(True)
            use_control.setChecked(False)
            use_control.blockSignals(previous)
        use_control.setEnabled(can_use)
        increment.setEnabled(rf_requested)
        use_ernst = can_use and use_control.isChecked()
        flip_control.setEnabled(not variable_enabled and not use_ernst)
        form = getattr(self, f"{prefix}_form")
        _set_form_row_visible(form, info, use_ernst)
        if variable_control is not None:
            variable_control.setEnabled(not use_ernst)
            final_flip = getattr(self, f"{prefix}_vfa_final_flip_angle_deg")
            schedule_info = getattr(self, f"{prefix}_vfa_info")
            final_flip.setEnabled(variable_enabled)
            _set_form_row_visible(form, final_flip, variable_enabled)
            _set_form_row_visible(form, schedule_info, variable_enabled)
        if variable_enabled:
            info.setText("Unavailable while variable flip angle is enabled.")
        elif context is None:
            info.setText("Unavailable — the selected simulation object has no T1.")
        else:
            t1_min, t1_max = (1000.0 * value for value in context.t1_range_s)
            angle_min, angle_max = context.angle_range_deg
            range_text = ""
            if not np.isclose(t1_min, t1_max):
                range_text = (
                    f"; T1 range {t1_min:.4g}–{t1_max:.4g} ms gives "
                    f"{angle_min:.4g}–{angle_max:.4g}°"
                )
            info.setText(
                f"{context.angle_deg:.4g}° from TR "
                f"{1000.0 * context.repetition_time_s:.4g} ms and "
                f"effective T1 {1000.0 * context.effective_t1_s:.4g} ms "
                f"({context.source}){range_text}. T2 is not used."
            )
            if use_ernst:
                previous = flip_control.blockSignals(True)
                flip_control.setValue(context.angle_deg)
                flip_control.blockSignals(previous)
        return context if use_ernst else None

    def _rf_spoiling_is_effective(self, prefix):
        enabled = getattr(self, f"{prefix}_rf_spoiling").isChecked()
        increment = getattr(self, f"{prefix}_rf_spoiling_increment_deg").value()
        return enabled and not np.isclose(increment % 360.0, 0.0)

    def _update_all_ernst_controls(self):
        return (
            self._update_ernst_controls(
                "epi", self.epi_repetition_time_ms.value(), has_vfa=True
            ),
            self._update_ernst_controls(
                "csi", self.csi_repetition_time_ms.value(), has_vfa=True
            ),
            self._update_ernst_controls("flash", self.flash_repetition_time_ms.value()),
        )

    def _phantom_relaxation_changed(self, *_):
        self._update_all_ernst_controls()
        source = self.sequence_source.currentIndex()
        active = {
            self.EPI_SOURCE: self.epi_use_ernst_angle.isChecked(),
            self.CSI_SOURCE: self.csi_use_ernst_angle.isChecked(),
            self.FLASH_SOURCE: self.flash_use_ernst_angle.isChecked(),
        }
        if active.get(source, False):
            self._request_generated_sequence_refresh()

    def _update_bandwidth_labels(self):
        self._update_shared_rf_controls("epi")
        self._update_ernst_controls(
            "epi", self.epi_repetition_time_ms.value(), has_vfa=True
        )
        bandwidth_hz = self.sampling_bandwidth_khz.value() * 1000.0
        dwell_us = 1e6 / bandwidth_hz
        pixel_bandwidth_hz = bandwidth_hz / self.read_matrix.value()
        self.dwell_info.setText(f"{dwell_us:.3f} µs")
        self.pixel_bandwidth_info.setText(f"{pixel_bandwidth_hz:.3f} Hz/px")
        if self.epi_variable_flip_angle.isChecked():
            schedule = variable_flip_angle_schedule(
                self.epi_repetitions.value(),
                final_flip_angle_deg=self.epi_vfa_final_flip_angle_deg.value(),
            )
            self.epi_vfa_info.setText(
                f"{schedule[0]:.4g}° → {schedule[-1]:.4g}° "
                f"({schedule.size} repetitions)"
            )
        else:
            self.epi_vfa_info.setText("Off")

    def _update_epsi_mge_labels(self):
        self._update_shared_rf_controls("epsi")
        bandwidth_hz = self.epsi_sampling_bandwidth_khz.value() * 1000.0
        dwell_us = 1e6 / bandwidth_hz
        pixel_bandwidth_hz = bandwidth_hz / self.epsi_read_matrix.value()
        echo_spacing_s = self.epsi_echo_spacing_ms.value() / 1000.0
        spectral_bandwidth_hz = 1.0 / echo_spacing_s
        spectral_resolution_hz = spectral_bandwidth_hz / self.epsi_echoes.value()
        self.epsi_dwell_info.setText(f"{dwell_us:.3f} µs")
        self.epsi_pixel_bandwidth_info.setText(f"{pixel_bandwidth_hz:.3f} Hz/px")
        self.epsi_spectral_info.setText(
            f"BW {spectral_bandwidth_hz:.6g} Hz; "
            f"resolution {spectral_resolution_hz:.6g} Hz"
        )

    def _update_csi_labels(self):
        self._update_shared_rf_controls("csi")
        self._update_ernst_controls(
            "csi", self.csi_repetition_time_ms.value(), has_vfa=True
        )
        bandwidth_hz = self.csi_bandwidth_hz.value()
        points = self.csi_spectral_points.value()
        self.csi_dwell_info.setText(f"{1e6 / bandwidth_hz:.3f} µs")
        self.csi_resolution_info.setText(f"{bandwidth_hz / points:.6g} Hz")
        if self.csi_variable_flip_angle.isChecked():
            phase_encodes = self.csi_read_matrix.value() * self.csi_phase_matrix.value()
            schedule = variable_flip_angle_schedule(
                phase_encodes,
                final_flip_angle_deg=self.csi_vfa_final_flip_angle_deg.value(),
            )
            self.csi_vfa_info.setText(
                f"{schedule[0]:.4g}° → {schedule[-1]:.4g}° "
                f"({phase_encodes} phase encodes; reset per repetition)"
            )
        else:
            self.csi_vfa_info.setText("Off")

    def _update_flash_labels(self):
        self._update_shared_rf_controls("flash")
        self._update_ernst_controls("flash", self.flash_repetition_time_ms.value())
        self._apply_flash_auto_spoilers()
        bandwidth_hz = self.flash_sampling_bandwidth_khz.value() * 1000.0
        self.flash_dwell_info.setText(f"{1e6 / bandwidth_hz:.3f} µs")
        self._update_flash_spoiler_info()

    def _update_bssfp_labels(self):
        self._update_shared_rf_controls("bssfp")
        bandwidth_hz = self.bssfp_bandwidth_khz.value() * 1000.0
        self.bssfp_dwell_info.setText(f"{1e6 / bandwidth_hz:.3f} µs")
        self._update_bssfp_preparation_controls()

    def _update_bssfp_preparation_controls(self):
        self._update_bssfp_startup_value_controls("bssfp")

    def _update_bssfp_startup_value_controls(self, prefix):
        enabled = getattr(self, f"{prefix}_alpha_half").isChecked()
        use_ratios_control = getattr(self, f"{prefix}_alpha_half_use_ratios")
        use_ratios = use_ratios_control.isChecked()
        ratio_container = getattr(self, f"{prefix}_alpha_half_ratio_container")
        absolute_container = getattr(self, f"{prefix}_alpha_half_absolute_container")
        form = getattr(self, f"{prefix}_form")
        use_ratios_control.setEnabled(enabled)
        _set_form_row_visible(form, use_ratios_control, enabled)
        ratio_container.setVisible(enabled and use_ratios)
        ratio_container.setEnabled(enabled)
        absolute_container.setVisible(enabled and not use_ratios)
        absolute_container.setEnabled(enabled)
        phase_control = getattr(self, f"{prefix}_alpha_half_phase_deg", None)
        if phase_control is not None:
            phase_control.setEnabled(enabled)
            _set_form_row_visible(form, phase_control, enabled)

    def _update_ss_bssfp_labels(self):
        self._update_shared_rf_controls("ss_bssfp")
        bandwidth_hz = self.ss_bssfp_bandwidth_khz.value() * 1000.0
        self.ss_bssfp_dwell_info.setText(f"{1e6 / bandwidth_hz:.3f} µs")
        self._update_bssfp_startup_value_controls("ss_bssfp")
        self._sync_ss_bssfp_target_table_from_text()
        self.ss_bssfp_target_table.set_startup_visible(
            self.ss_bssfp_alpha_half.isChecked()
            and not self.ss_bssfp_alpha_half_use_ratios.isChecked()
        )
        self._update_ss_bssfp_spoiler_info()

    def _ss_bssfp_target_line_edits(self):
        """Map table fields to the comma-separated line edits that store them."""
        return {
            "name": self.ss_bssfp_target_names,
            "rf_offset_hz": self.ss_bssfp_target_offsets_hz,
            "receiver_offset_hz": self.ss_bssfp_receiver_offsets_hz,
            "flip_angle_deg": self.ss_bssfp_flip_angles_deg,
            "startup_flip_angle_deg": self.ss_bssfp_alpha_half_flip_angles_deg,
        }

    def _sync_ss_bssfp_target_table_from_text(self, *_):
        if getattr(self, "_syncing_ss_bssfp_targets", True):
            return
        edits = self._ss_bssfp_target_line_edits()
        names = [
            value.strip()
            for value in edits.pop("name").text().split(",")
            if value.strip()
        ]
        values = {}
        try:
            for field, line_edit in edits.items():
                values[field] = self._comma_separated_floats(line_edit.text(), field)
        except ValueError:
            # Keep the last valid table while a value is half typed.
            return
        if not names:
            names = [
                f"Target {index + 1}" for index in range(len(values["rf_offset_hz"]))
            ]
        self._syncing_ss_bssfp_targets = True
        try:
            self.ss_bssfp_target_table.set_targets(names, values)
        finally:
            self._syncing_ss_bssfp_targets = False

    def _ss_bssfp_target_table_changed(self):
        if self._syncing_ss_bssfp_targets:
            return
        names, values = self.ss_bssfp_target_table.targets()
        edits = self._ss_bssfp_target_line_edits()
        self._syncing_ss_bssfp_targets = True
        try:
            edits.pop("name").setText(", ".join(names))
            for field, line_edit in edits.items():
                line_edit.setText(", ".join(f"{value:.9g}" for value in values[field]))
        finally:
            self._syncing_ss_bssfp_targets = False
        self._ss_bssfp_changed()

    def _update_radial_me_bssfp_labels(self):
        self._update_shared_rf_controls("radial_me")
        samples = (
            self.radial_me_base_resolution.value()
            * self.radial_me_readout_oversampling.value()
        )
        dwell_us = 1e6 / (self.radial_me_pixel_bandwidth_hz.value() * samples)
        self.radial_me_sampling_info.setText(
            f"{samples} samples; requested dwell {dwell_us:.3f} µs"
        )
        self._update_bssfp_startup_value_controls("radial_me")

    def _update_me_bssfp_labels(self):
        self._update_shared_rf_controls("me_bssfp")
        bandwidth_hz = self.me_bssfp_bandwidth_khz.value() * 1000.0
        self.me_bssfp_sampling_info.setText(
            f"requested dwell {1e6 / bandwidth_hz:.3f} µs"
        )
        self._update_bssfp_startup_value_controls("me_bssfp")

    def _epi_fov_m(self):
        return (
            self.epi_read_fov_mm.value() / 1000.0,
            self.epi_phase_fov_mm.value() / 1000.0,
        )

    def _csi_fov_m(self):
        return (
            self.csi_read_fov_mm.value() / 1000.0,
            self.csi_phase_fov_mm.value() / 1000.0,
        )

    def _flash_fov_m(self):
        return (
            self.flash_read_fov_mm.value() / 1000.0,
            self.flash_phase_fov_mm.value() / 1000.0,
        )

    def _ir_fov_m(self):
        return (
            self.ir_read_fov_mm.value() / 1000.0,
            self.ir_phase_fov_mm.value() / 1000.0,
        )

    def _rare_fov_m(self):
        return (
            self.rare_read_fov_mm.value() / 1000.0,
            self.rare_phase_fov_mm.value() / 1000.0,
        )

    def _two_dimensional_encoding_frame(self, source_index=None):
        source_index = (
            self.sequence_source.currentIndex()
            if source_index is None
            else int(source_index)
        )
        controls = {
            self.EPI_SOURCE: (
                self.epi_read_gradient_axis,
                self.epi_phase_gradient_axis,
            ),
            self.CSI_SOURCE: (
                self.csi_read_gradient_axis,
                self.csi_phase_gradient_axis,
            ),
            self.FLASH_SOURCE: (
                self.flash_read_gradient_axis,
                self.flash_phase_gradient_axis,
            ),
            self.EPSI_MGE_SOURCE: (
                self.epsi_read_gradient_axis,
                self.epsi_phase_gradient_axis,
            ),
            self.INVERSION_RECOVERY_SOURCE: (
                self.ir_read_gradient_axis,
                self.ir_phase_gradient_axis,
            ),
            self.RARE_SOURCE: (
                self.rare_read_gradient_axis,
                self.rare_phase_gradient_axis,
            ),
            self.DIFFUSION_EPI_SOURCE: (
                self.dwi_read_gradient_axis,
                self.dwi_phase_gradient_axis,
            ),
            self.FAIR_ASL_SOURCE: (
                self.asl_read_gradient_axis,
                self.asl_phase_gradient_axis,
            ),
        }
        read_phase = controls.get(source_index)
        if read_phase is None:
            return EncodingFrame.identity()
        read, phase = read_phase
        return EncodingFrame.from_read_phase_axes(
            read.currentData(), phase.currentData()
        )

    def _bssfp_fov_m(self):
        return (
            self.bssfp_read_fov_mm.value() / 1000.0,
            self.bssfp_phase_fov_mm.value() / 1000.0,
            self.bssfp_partition_fov_mm.value() / 1000.0,
        )

    def _ss_bssfp_fov_m(self):
        return (
            self.ss_bssfp_read_fov_mm.value() / 1000.0,
            self.ss_bssfp_phase_fov_mm.value() / 1000.0,
            self.ss_bssfp_partition_fov_mm.value() / 1000.0,
        )

    def _me_bssfp_fov_m(self):
        return (
            self.me_bssfp_read_fov_mm.value() / 1000.0,
            self.me_bssfp_phase_fov_mm.value() / 1000.0,
            self.me_bssfp_partition_fov_mm.value() / 1000.0,
        )

    def _generated_sequence_fov_m(self):
        """Return spatial coverage for the currently generated sequence."""
        source_index = self.sequence_source.currentIndex()
        if source_index == 1:
            return (
                *self._epi_fov_m(),
                (
                    self.epi_slice_thickness_mm.value() * self.epi_slice_count.value()
                    + self.epi_slice_gap_mm.value()
                    * max(0, self.epi_slice_count.value() - 1)
                )
                / 1000.0,
            )
        if source_index == 2:
            return (
                *self._csi_fov_m(),
                self.csi_slice_thickness_mm.value() / 1000.0,
            )
        if source_index == 3:
            return self._bssfp_fov_m()
        if source_index == 4:
            return self._ss_bssfp_fov_m()
        if source_index == 5:
            fov = self.radial_me_fov_mm.value() / 1000.0
            return (fov, fov, fov)
        if source_index == 6:
            return self._me_bssfp_fov_m()
        if source_index == self.FLASH_SOURCE:
            return (
                *self._flash_fov_m(),
                (
                    self.flash_slice_thickness_mm.value()
                    * self.flash_slice_count.value()
                    + self.flash_slice_gap_mm.value()
                    * max(0, self.flash_slice_count.value() - 1)
                )
                / 1000.0,
            )
        if source_index == self.EPSI_MGE_SOURCE:
            return (
                self.epsi_read_fov_mm.value() / 1000.0,
                self.epsi_phase_fov_mm.value() / 1000.0,
                (
                    self.epsi_slice_thickness_mm.value() * self.epsi_slice_count.value()
                    + self.epsi_slice_gap_mm.value()
                    * max(0, self.epsi_slice_count.value() - 1)
                )
                / 1000.0,
            )
        if source_index == self.INVERSION_RECOVERY_SOURCE:
            return (
                *self._ir_fov_m(),
                (
                    self.ir_slice_thickness_mm.value() * self.ir_slice_count.value()
                    + self.ir_slice_gap_mm.value()
                    * max(0, self.ir_slice_count.value() - 1)
                )
                / 1000.0,
            )
        if source_index in (self.DIFFUSION_EPI_SOURCE, self.FAIR_ASL_SOURCE):
            prefix = self.OFFSET_FORM_PREFIXES[source_index]
            count = getattr(self, f"{prefix}_slice_count").value()
            return (
                *self._diffusion_perfusion_fov_m(prefix),
                (
                    getattr(self, f"{prefix}_slice_thickness_mm").value() * count
                    + getattr(self, f"{prefix}_slice_gap_mm").value()
                    * max(0, count - 1)
                )
                / 1000.0,
            )
        if source_index == self.RARE_SOURCE:
            return (
                *self._rare_fov_m(),
                (
                    self.rare_slice_thickness_mm.value() * self.rare_slice_count.value()
                    + self.rare_slice_gap_mm.value()
                    * max(0, self.rare_slice_count.value() - 1)
                )
                / 1000.0,
            )
        return None

    def _confirm_generated_sequence_fov(self):
        """Warn before a generated acquisition undersamples in-plane extent."""
        sequence_fov = self._generated_sequence_fov_m()
        if sequence_fov is None or self.phantom is None:
            return True

        phantom_fov = tuple(float(value) for value in self.phantom.fov)
        source_index = self.sequence_source.currentIndex()
        if source_index in self.CARTESIAN_3D_SOURCES:
            scanner_extents = np.zeros(3, dtype=float)
            scanner_extents[: min(3, len(phantom_fov))] = phantom_fov[:3]
            frame = self._three_dimensional_encoding_frame(source_index)
            required_fov = frame.required_encoding_extents(scanner_extents)
            axis_names = tuple(
                f"{role.title()} / {axis}"
                for role, axis in zip(
                    ("read", "phase", "partition"),
                    frame.axis_codes,
                )
            )
            comparisons = zip(sequence_fov[:3], required_fov)
        elif source_index in {
            self.EPI_SOURCE,
            self.CSI_SOURCE,
            self.FLASH_SOURCE,
            self.EPSI_MGE_SOURCE,
            self.INVERSION_RECOVERY_SOURCE,
            self.RARE_SOURCE,
            self.DIFFUSION_EPI_SOURCE,
            self.FAIR_ASL_SOURCE,
        }:
            frame = self._two_dimensional_encoding_frame(source_index)
            scanner_extents = np.zeros(3, dtype=float)
            scanner_extents[: min(3, len(phantom_fov))] = phantom_fov[:3]
            required_fov = frame.required_encoding_extents(scanner_extents)
            read, phase, _ = frame.axis_codes
            axis_names = (f"Read / {read[-1]}", f"Phase / {phase[-1]}")
            comparisons = zip(sequence_fov[:2], required_fov[:2])
        else:
            axis_names = ("Read / x", "Phase / y")
            comparisons = zip(sequence_fov[:2], phantom_fov[:2])
        undersized = [
            (axis_names[index], sequence_extent, phantom_extent)
            for index, (sequence_extent, phantom_extent) in enumerate(comparisons)
            if sequence_extent < phantom_extent
            and not np.isclose(sequence_extent, phantom_extent, rtol=1e-9, atol=1e-12)
        ]
        if not undersized:
            return True

        details = "\n".join(
            f"• {axis}: sequence {sequence_extent * 1000:.4g} mm < "
            f"phantom {phantom_extent * 1000:.4g} mm"
            for axis, sequence_extent, phantom_extent in undersized
        )
        sequence_name = self.sequence_source.currentText()
        answer = QMessageBox.warning(
            self,
            "Sequence FOV is smaller than the phantom",
            f"The generated {sequence_name} sequence does not cover the full "
            f"phantom extent:\n\n{details}\n\n"
            "Signal outside this coverage may be aliased or excluded. "
            "Continue the simulation anyway?",
            QMessageBox.Yes | QMessageBox.No,
            QMessageBox.No,
        )
        return answer == QMessageBox.Yes

    def _slice_package_parameters(self, prefix):
        return {
            "slice_thickness_m": (
                getattr(self, f"{prefix}_slice_thickness_mm").value() / 1000.0
            ),
            "slice_gap_m": getattr(self, f"{prefix}_slice_gap_mm").value() / 1000.0,
            "n_slices": getattr(self, f"{prefix}_slice_count").value(),
            "slice_offset_m": (
                getattr(self, f"{prefix}_slice_offset_mm").value() / 1000.0
            ),
        }

    def _in_plane_offset_parameters(self, prefix):
        return {
            f"{role}_offset_m": (
                getattr(self, f"{prefix}_{role}_offset_mm").value() / 1000.0
            )
            for role in ("read", "phase")
        }

    def _geometry_offset_spins(self, source_index):
        """Return the offset fields a drag in the Geometry tab sets, by role."""
        if source_index == self.SLICE_SELECTION_SOURCE:
            return {"slice": self.slice_selection_offset_mm}
        if source_index == self.SLICE_FID_SOURCE:
            return {"slice": self.slice_fid_offset_mm}
        prefix = self.OFFSET_FORM_PREFIXES.get(source_index)
        if prefix is None:
            return {}
        spins = {
            role: getattr(self, f"{prefix}_{role}_offset_mm", None)
            for role in OFFSET_ROLES
        }
        return {role: spin for role, spin in spins.items() if spin is not None}

    def _geometry_offset_requested(self, read_m, phase_m, slice_m):
        """Write offsets dragged in the Geometry tab into the sequence form."""
        values_m = dict(zip(OFFSET_ROLES, (read_m, phase_m, slice_m)))
        spins = self._geometry_offset_spins(self.sequence_source.currentIndex())
        changed = False
        for role, spin in spins.items():
            value_mm = values_m[role] * 1000.0
            if abs(spin.value() - value_mm) < 1e-9:
                continue
            # Offsets leave timing alone, so one refresh below replaces the
            # change handling of each field.
            spin.blockSignals(True)
            try:
                spin.setValue(value_mm)
            finally:
                spin.blockSignals(False)
            changed = True
        if changed:
            self._request_generated_sequence_refresh()

    def _sequence_geometry_parameters(self, source_index):
        """Return the form values that place a generated sequence in space.

        The Pulseq parameter builders take these entries unchanged, so the
        geometry preview cannot drift from the generated sequence. Reading
        them designs no RF pulse and changes no control. Mismatched read and
        phase axes raise ValueError.
        """
        source_index = int(source_index)
        if source_index == self.SLICE_SELECTION_SOURCE:
            return {
                "slice_thickness_m": (
                    self.slice_selection_thickness_mm.value() / 1000.0
                ),
                "slice_offset_m": self.slice_selection_offset_mm.value() / 1000.0,
                "slice_axis": self.slice_selection_axis.currentText().lower(),
            }
        if source_index == self.SLICE_FID_SOURCE:
            return {
                "slice_thickness_m": self.slice_fid_thickness_mm.value() / 1000.0,
                "slice_offset_m": self.slice_fid_offset_mm.value() / 1000.0,
                "slice_axis": self.slice_fid_axis.currentText().lower(),
            }
        if source_index == self.PRESS_SOURCE:
            return {
                "voxel_size_m": tuple(
                    getattr(self, f"press_{role}_size_mm").value() / 1000.0
                    for role in OFFSET_ROLES
                ),
                "voxel_offset_m": tuple(
                    getattr(self, f"press_{role}_offset_mm").value() / 1000.0
                    for role in OFFSET_ROLES
                ),
                "encoding_axes": self._three_dimensional_encoding_frame(
                    source_index
                ).axis_codes,
            }
        if source_index == self.RADIAL_ME_BSSFP_SOURCE:
            return {
                "fov_m": self.radial_me_fov_mm.value() / 1000.0,
                "base_resolution": self.radial_me_base_resolution.value(),
                "readout_oversampling": self.radial_me_readout_oversampling.value(),
                "encoding_axes": self._three_dimensional_encoding_frame(
                    source_index
                ).axis_codes,
                **self._in_plane_offset_parameters("radial_me"),
            }
        if source_index in self.CARTESIAN_3D_SOURCES:
            prefix, fov_m, matrix = {
                self.BSSFP_SOURCE: (
                    "bssfp",
                    self._bssfp_fov_m(),
                    (
                        self.bssfp_read_matrix,
                        self.bssfp_phase_matrix,
                        self.bssfp_partition_matrix,
                    ),
                ),
                self.SS_BSSFP_SOURCE: (
                    "ss_bssfp",
                    self._ss_bssfp_fov_m(),
                    (
                        self.ss_bssfp_read_matrix,
                        self.ss_bssfp_phase_matrix,
                        self.ss_bssfp_partition_matrix,
                    ),
                ),
                self.ME_BSSFP_SOURCE: (
                    "me_bssfp",
                    self._me_bssfp_fov_m(),
                    (
                        self.me_bssfp_read_matrix,
                        self.me_bssfp_phase_matrix,
                        self.me_bssfp_partition_matrix,
                    ),
                ),
            }[source_index]
            return {
                "fov_m": fov_m,
                "matrix": tuple(spin.value() for spin in matrix),
                "encoding_axes": self._three_dimensional_encoding_frame(
                    source_index
                ).axis_codes,
                **self._in_plane_offset_parameters(prefix),
            }
        two_dimensional = {
            self.EPI_SOURCE: (
                self._epi_fov_m(),
                (self.read_matrix, self.phase_matrix),
                {
                    **self._slice_package_parameters("epi"),
                    **self._in_plane_offset_parameters("epi"),
                },
            ),
            self.EPSI_MGE_SOURCE: (
                (
                    self.epsi_read_fov_mm.value() / 1000.0,
                    self.epsi_phase_fov_mm.value() / 1000.0,
                ),
                (self.epsi_read_matrix, self.epsi_phase_matrix),
                {
                    **self._slice_package_parameters("epsi"),
                    **self._in_plane_offset_parameters("epsi"),
                },
            ),
            self.FLASH_SOURCE: (
                self._flash_fov_m(),
                (self.flash_read_matrix, self.flash_phase_matrix),
                {
                    **self._slice_package_parameters("flash"),
                    **self._in_plane_offset_parameters("flash"),
                },
            ),
            self.INVERSION_RECOVERY_SOURCE: (
                self._ir_fov_m(),
                (self.ir_read_matrix, self.ir_phase_matrix),
                {
                    **self._slice_package_parameters("ir"),
                    **self._in_plane_offset_parameters("ir"),
                },
            ),
            self.RARE_SOURCE: (
                self._rare_fov_m(),
                (self.rare_read_matrix, self.rare_phase_matrix),
                {
                    **self._slice_package_parameters("rare"),
                    **self._in_plane_offset_parameters("rare"),
                },
            ),
            self.DIFFUSION_EPI_SOURCE: (
                self._diffusion_perfusion_fov_m("dwi"),
                (self.dwi_read_matrix, self.dwi_phase_matrix),
                {
                    **self._slice_package_parameters("dwi"),
                    **self._in_plane_offset_parameters("dwi"),
                },
            ),
            self.FAIR_ASL_SOURCE: (
                self._diffusion_perfusion_fov_m("asl"),
                (self.asl_read_matrix, self.asl_phase_matrix),
                {
                    **self._slice_package_parameters("asl"),
                    **self._in_plane_offset_parameters("asl"),
                },
            ),
            # CSI excites a single slice.
            self.CSI_SOURCE: (
                self._csi_fov_m(),
                (self.csi_read_matrix, self.csi_phase_matrix),
                {
                    "slice_thickness_m": self.csi_slice_thickness_mm.value() / 1000.0,
                    "slice_offset_m": self.csi_slice_offset_mm.value() / 1000.0,
                    **self._in_plane_offset_parameters("csi"),
                },
            ),
        }.get(source_index)
        if two_dimensional is None:
            return {}
        fov_m, matrix, slices = two_dimensional
        frame = self._two_dimensional_encoding_frame(source_index)
        return {
            "fov_m": fov_m,
            "matrix": tuple(spin.value() for spin in matrix),
            **slices,
            "encoding_axes": frame.axis_codes,
        }

    def _epi_pulseq_parameters(self):
        ernst = self._update_ernst_controls(
            "epi", self.epi_repetition_time_ms.value(), has_vfa=True
        )
        parameters = {
            **self._sequence_geometry_parameters(self.EPI_SOURCE),
            "sampling_bandwidth_hz": self.sampling_bandwidth_khz.value() * 1000.0,
            "readout_strategy": (
                "flyback"
                if self.epi_readout_trajectory.currentText() == "Flyback"
                else "bipolar"
            ),
            "flip_angle_deg": (
                ernst.angle_deg
                if ernst is not None
                else self.epi_flip_angle_deg.value()
            ),
            "variable_flip_angle": self.epi_variable_flip_angle.isChecked(),
            "vfa_final_flip_angle_deg": self.epi_vfa_final_flip_angle_deg.value(),
            "repetitions": self.epi_repetitions.value(),
            "echo_time_s": self.epi_echo_time_ms.value() / 1000.0,
            "repetition_time_s": self.epi_repetition_time_ms.value() / 1000.0,
            "rf_spoiling": self._rf_spoiling_is_effective("epi"),
            "rf_spoiling_increment_deg": (self.epi_rf_spoiling_increment_deg.value()),
            "spoil_after_slice": self.epi_spoil_after_slice.isChecked(),
            "spoiler_cycles_per_slice": self.epi_spoiler_cycles_per_slice.value(),
            "spoiler_cycles_per_voxel": self.epi_spoiler_cycles_per_voxel.value(),
            "spoiler_duration_s": self.epi_spoiler_duration_ms.value() / 1000.0,
            "nucleus": self.nucleus.currentText(),
            "scanner_parameters": self.scanner_parameters.to_dict(),
        }
        parameters.update(self._epi_rf_parameters())
        return parameters

    def open_spiral_designer(self):
        """Open the spiral designer with the current spiral parameters."""
        from .spiral_trajectory_designer import SpiralTrajectoryDesigner

        if self.spiral_designer is not None:
            self.spiral_designer.close()
        self.spiral_designer = SpiralTrajectoryDesigner(
            fov_m=self._epi_fov_m(),
            matrix=(self.read_matrix.value(), self.phase_matrix.value()),
            sampling_bandwidth_hz=self.sampling_bandwidth_khz.value() * 1000.0,
            turns=self.epi_spiral_turns.value(),
            nucleus=self.nucleus.currentText(),
            scanner_parameters=self.scanner_parameters,
            parent=self,
        )
        self.spiral_designer.applied.connect(self.apply_spiral_design)
        self.spiral_designer.show()
        return self.spiral_designer

    def apply_spiral_design(self, parameters):
        """Set the spiral form fields from the designer's ``applied`` signal."""
        fov_x, fov_y = parameters["fov_m"]
        matrix_x, matrix_y = parameters["matrix"]
        self.epi_read_fov_mm.setValue(fov_x * 1000.0)
        self.epi_phase_fov_mm.setValue(fov_y * 1000.0)
        self.read_matrix.setValue(int(matrix_x))
        self.phase_matrix.setValue(int(matrix_y))
        self.epi_spiral_turns.setValue(float(parameters["turns"]))
        self.sampling_bandwidth_khz.setValue(
            parameters["sampling_bandwidth_hz"] / 1000.0
        )
        self._log_message(
            "Applied spiral design: "
            f"{parameters['turns']:g} turns, "
            f"{parameters['sampling_bandwidth_hz'] / 1000.0:.3f} kHz"
        )

    def _spiral_pulseq_parameters(self):
        parameters = self._epi_pulseq_parameters()
        parameters.pop("readout_strategy", None)
        parameters["spiral_turns"] = self.epi_spiral_turns.value()
        return parameters

    def _epsi_mge_pulseq_parameters(self):
        parameters = {
            **self._sequence_geometry_parameters(self.EPSI_MGE_SOURCE),
            "echoes": self.epsi_echoes.value(),
            "echo_spacing_s": self.epsi_echo_spacing_ms.value() / 1000.0,
            "readout_strategy": (
                "flyback"
                if self.epsi_readout_strategy.currentText() == "Flyback"
                else "bipolar"
            ),
            "sampling_bandwidth_hz": (
                self.epsi_sampling_bandwidth_khz.value() * 1000.0
            ),
            "flip_angle_deg": self.epsi_flip_angle_deg.value(),
            "echo_time_s": self.epsi_echo_time_ms.value() / 1000.0,
            "repetition_time_s": self.epsi_repetition_time_ms.value() / 1000.0,
            "repetitions": self.epsi_repetitions.value(),
            "acquisition_interval_s": self._optional_acquisition_interval_s(
                self.epsi_acquisition_interval_ms
            ),
            "rf_spoiling": self._rf_spoiling_is_effective("epsi"),
            "rf_spoiling_increment_deg": (self.epsi_rf_spoiling_increment_deg.value()),
            "spoil_after_readout": self.epsi_spoil_after_readout.isChecked(),
            "spoiler_cycles_per_slice": (self.epsi_spoiler_cycles_per_slice.value()),
            "spoiler_cycles_per_voxel": (self.epsi_spoiler_cycles_per_voxel.value()),
            "spoiler_duration_s": self.epsi_spoiler_duration_ms.value() / 1000.0,
            "phase_encoding_order": self.epsi_phase_encoding_order.currentData(),
            "nucleus": self.nucleus.currentText(),
            "scanner_parameters": self.scanner_parameters.to_dict(),
        }
        parameters.update(self._shared_rf_parameters("epsi"))
        return parameters

    def _csi_pulseq_parameters(self):
        ernst = self._update_ernst_controls(
            "csi", self.csi_repetition_time_ms.value(), has_vfa=True
        )
        parameters = {
            **self._sequence_geometry_parameters(self.CSI_SOURCE),
            "spectral_bandwidth_hz": self.csi_bandwidth_hz.value(),
            "spectral_points": self.csi_spectral_points.value(),
            "phase_encoding_order": self.csi_encoding_order.currentData(),
            "phase_encoding_inner_axis": self.csi_encoding_inner_axis.currentText(),
            "flip_angle_deg": (
                ernst.angle_deg
                if ernst is not None
                else self.csi_flip_angle_deg.value()
            ),
            "variable_flip_angle": self.csi_variable_flip_angle.isChecked(),
            "vfa_final_flip_angle_deg": self.csi_vfa_final_flip_angle_deg.value(),
            "echo_time_s": self.csi_echo_time_ms.value() / 1000.0,
            "repetition_time_s": self.csi_repetition_time_ms.value() / 1000.0,
            "repetitions": self.csi_repetitions.value(),
            "rf_spoiling": self._rf_spoiling_is_effective("csi"),
            "rf_spoiling_increment_deg": (self.csi_rf_spoiling_increment_deg.value()),
            "acquisition_interval_s": self._optional_acquisition_interval_s(
                self.csi_acquisition_interval_ms
            ),
            "spoil_after_readout": self.csi_spoil_after_readout.isChecked(),
            "spoiler_cycles_per_slice": self.csi_spoiler_cycles_per_slice.value(),
            "spoiler_cycles_per_voxel": self.csi_spoiler_cycles_per_voxel.value(),
            "spoiler_duration_s": self.csi_spoiler_duration_ms.value() / 1000.0,
            "nucleus": self.nucleus.currentText(),
            "scanner_parameters": self.scanner_parameters.to_dict(),
        }
        parameters.update(self._shared_rf_parameters("csi"))
        return parameters

    def _press_pulseq_parameters(self):
        first_echo_ms = self.press_first_echo_time_ms.value()
        parameters = {
            **self._sequence_geometry_parameters(self.PRESS_SOURCE),
            "spectral_bandwidth_hz": self.press_bandwidth_hz.value(),
            "spectral_points": self.press_spectral_points.value(),
            "echo_time_s": self.press_echo_time_ms.value() / 1000.0,
            # Zero shows as "TE / 2", the builder default.
            "first_echo_time_s": first_echo_ms / 1000.0 if first_echo_ms else None,
            "repetition_time_s": self.press_repetition_time_ms.value() / 1000.0,
            "repetitions": self.press_repetitions.value(),
            "flip_angle_deg": self.press_flip_angle_deg.value(),
            "refocusing_flip_angle_deg": (self.press_refocusing_flip_angle_deg.value()),
            "refocusing_pulse_type": self.press_refocusing_pulse_type.currentData(),
            "refocusing_duration_s": self.press_refocusing_duration_ms.value() / 1000.0,
            "refocusing_time_bandwidth_product": self.press_refocusing_tbw.value(),
            "refocusing_apodization": self.press_refocusing_apodization.value(),
            "crusher_cycles_per_voxel": self.press_crusher_cycles_per_voxel.value(),
            "crusher_duration_s": self.press_crusher_duration_ms.value() / 1000.0,
            "spoil_after_readout": self.press_spoil_after_readout.isChecked(),
            "spoiler_cycles_per_voxel": self.press_spoiler_cycles_per_voxel.value(),
            "spoiler_duration_s": self.press_spoiler_duration_ms.value() / 1000.0,
            "nucleus": self.nucleus.currentText(),
            "scanner_parameters": self.scanner_parameters.to_dict(),
        }
        parameters.update(self._shared_rf_parameters("press"))
        return parameters

    def _slice_fid_pulseq_parameters(self):
        delay_ms = self.slice_fid_acquisition_delay_ms.value()
        parameters = {
            **self._sequence_geometry_parameters(self.SLICE_FID_SOURCE),
            "spectral_bandwidth_hz": self.slice_fid_bandwidth_hz.value(),
            "spectral_points": self.slice_fid_spectral_points.value(),
            # Zero shows as "Shortest", the builder default.
            "acquisition_delay_s": delay_ms / 1000.0 if delay_ms else None,
            "repetition_time_s": self.slice_fid_repetition_time_ms.value() / 1000.0,
            "repetitions": self.slice_fid_repetitions.value(),
            "flip_angle_deg": self.slice_fid_flip_angle_deg.value(),
            "rephase_duration_s": (self.slice_fid_rephase_duration_ms.value() / 1000.0),
            "spoil_after_readout": self.slice_fid_spoil_after_readout.isChecked(),
            "spoiler_cycles_per_slice": (
                self.slice_fid_spoiler_cycles_per_slice.value()
            ),
            "spoiler_duration_s": self.slice_fid_spoiler_duration_ms.value() / 1000.0,
            "nucleus": self.nucleus.currentText(),
            "scanner_parameters": self.scanner_parameters.to_dict(),
        }
        parameters.update(self._shared_rf_parameters("slice_fid"))
        return parameters

    def _ir_pulseq_parameters(self):
        readout = self.ir_readout.currentData()
        parameters = {
            **self._sequence_geometry_parameters(self.INVERSION_RECOVERY_SOURCE),
            "readout": readout,
            "sampling_bandwidth_hz": self.ir_sampling_bandwidth_khz.value() * 1000.0,
            "flip_angle_deg": self.ir_flip_angle_deg.value(),
            "echo_time_s": self.ir_echo_time_ms.value() / 1000.0,
            "repetition_time_s": self.ir_repetition_time_ms.value() / 1000.0,
            # Zero shows as "One TI series", the builder default.
            "repetitions": self.ir_repetitions.value() or None,
            "slice_order": self.ir_slice_order.currentData(),
            "rf_spoiling": self._rf_spoiling_is_effective("ir"),
            "rf_spoiling_increment_deg": self.ir_rf_spoiling_increment_deg.value(),
            "spoiler_cycles_per_slice": self.ir_spoiler_cycles_per_slice.value(),
            "spoiler_cycles_per_voxel": self.ir_spoiler_cycles_per_voxel.value(),
            "spoiler_duration_s": self.ir_spoiler_duration_ms.value() / 1000.0,
            "nucleus": self.nucleus.currentText(),
            "scanner_parameters": self.scanner_parameters.to_dict(),
        }
        if readout == "epi":
            parameters["readout_strategy"] = (
                self.ir_epi_readout_strategy.currentText().lower()
            )
        else:
            parameters["readout_repetition_time_s"] = (
                self.ir_line_repetition_time_ms.value() / 1000.0
            )
            parameters["phase_encoding_order"] = (
                self.ir_phase_encoding_order.currentData()
            )
        parameters.update(self._shared_rf_parameters("ir"))
        parameters.update(self._inversion_parameters("ir"))
        return parameters

    def _rare_pulseq_parameters(self):
        parameters = {
            **self._sequence_geometry_parameters(self.RARE_SOURCE),
            "sampling_bandwidth_hz": (
                self.rare_sampling_bandwidth_khz.value() * 1000.0
            ),
            "echo_train_length": self.rare_echo_train_length.value(),
            "echo_spacing_s": self.rare_echo_spacing_ms.value() / 1000.0,
            "phase_encoding_order": self.rare_phase_encoding_order.currentData(),
            "effective_echo": (
                1
                if self.rare_phase_encoding_order.currentData() == "centric"
                else min(
                    self.rare_effective_echo.value(),
                    self.rare_echo_train_length.value(),
                )
            ),
            "repetition_time_s": self.rare_repetition_time_ms.value() / 1000.0,
            "repetitions": self.rare_repetitions.value(),
            "dummy_shots": self.rare_dummy_shots.value(),
            "flip_angle_deg": self.rare_flip_angle_deg.value(),
            "refocusing_flip_angle_deg": (self.rare_refocusing_flip_angle_deg.value()),
            "refocusing_pulse_type": self.rare_refocusing_pulse_type.currentData(),
            "refocusing_duration_s": self.rare_refocusing_duration_ms.value() / 1000.0,
            "refocusing_time_bandwidth_product": self.rare_refocusing_tbw.value(),
            "refocusing_apodization": self.rare_refocusing_apodization.value(),
            "refocusing_thickness_factor": (
                self.rare_refocusing_thickness_factor.value()
            ),
            "crusher_cycles_per_slice": self.rare_crusher_cycles_per_slice.value(),
            "crusher_duration_s": self.rare_crusher_duration_ms.value() / 1000.0,
            "slice_order": self.rare_slice_order.currentData(),
            "spoiler_cycles_per_slice": self.rare_spoiler_cycles_per_slice.value(),
            "spoiler_cycles_per_voxel": self.rare_spoiler_cycles_per_voxel.value(),
            "spoiler_duration_s": self.rare_spoiler_duration_ms.value() / 1000.0,
            "nucleus": self.nucleus.currentText(),
            "scanner_parameters": self.scanner_parameters.to_dict(),
        }
        parameters.update(self._shared_rf_parameters("rare"))
        return parameters

    # --- Diffusion SE-EPI and FAIR ASL -------------------------------------

    def _connect_diffusion_perfusion_controls(self):
        for prefix, callback in (
            ("dwi", self._dwi_changed),
            ("asl", self._asl_changed),
        ):
            for name in (
                "read_matrix",
                "phase_matrix",
                "read_fov_mm",
                "phase_fov_mm",
                "read_offset_mm",
                "phase_offset_mm",
                "sampling_bandwidth_khz",
                "slice_count",
                "slice_thickness_mm",
                "slice_gap_mm",
                "slice_offset_mm",
                "echo_time_ms",
                "repetition_time_ms",
                "dummy_scans",
                "spoiler_cycles_per_slice",
                "spoiler_duration_ms",
            ):
                getattr(self, f"{prefix}_{name}").valueChanged.connect(callback)
            self._connect_two_dimensional_orientation_controls(
                getattr(self, f"{prefix}_slice_orientation"),
                getattr(self, f"{prefix}_read_gradient_axis"),
                getattr(self, f"{prefix}_phase_gradient_axis"),
                getattr(self, f"{prefix}_slice_gradient_axis"),
                callback,
            )
        for widget in (
            self.dwi_diffusion_duration_ms,
            self.dwi_crusher_cycles_per_slice,
        ):
            widget.valueChanged.connect(self._dwi_changed)
        self.dwi_b_values.editingFinished.connect(self._dwi_changed)
        self.dwi_directions.currentIndexChanged.connect(self._dwi_changed)
        for widget in (
            self.asl_inversion_time_ms,
            self.asl_label_control_pairs,
            self.asl_m0_scans,
            self.asl_inversion_slab_factor,
            self.asl_flip_angle_deg,
        ):
            widget.valueChanged.connect(self._asl_changed)

    def _diffusion_perfusion_fov_m(self, prefix):
        return (
            getattr(self, f"{prefix}_read_fov_mm").value() / 1000.0,
            getattr(self, f"{prefix}_phase_fov_mm").value() / 1000.0,
        )

    def _dwi_b_values_s_per_mm2(self):
        """Parse the b-value field; raises ValueError for unusable input."""
        tokens = [
            token
            for token in re.split(r"[,;\s]+", self.dwi_b_values.text().strip())
            if token
        ]
        if not tokens:
            raise ValueError("enter at least one b-value")
        try:
            values = tuple(float(token) for token in tokens)
        except ValueError as exc:
            raise ValueError(f"b-values must be numbers: {exc}") from exc
        return values

    def _dwi_pulseq_parameters(self):
        duration_ms = self.dwi_diffusion_duration_ms.value()
        return {
            **self._sequence_geometry_parameters(self.DIFFUSION_EPI_SOURCE),
            "sampling_bandwidth_hz": self.dwi_sampling_bandwidth_khz.value() * 1000.0,
            "b_values_s_per_mm2": self._dwi_b_values_s_per_mm2(),
            "diffusion_directions": self.dwi_directions.currentData(),
            "diffusion_gradient_duration_s": (
                duration_ms / 1000.0 if duration_ms > 0.0 else None
            ),
            "crusher_cycles_per_slice": self.dwi_crusher_cycles_per_slice.value(),
            "echo_time_s": self.dwi_echo_time_ms.value() / 1000.0,
            "repetition_time_s": self.dwi_repetition_time_ms.value() / 1000.0,
            "dummy_scans": self.dwi_dummy_scans.value(),
            "spoiler_cycles_per_slice": self.dwi_spoiler_cycles_per_slice.value(),
            "spoiler_duration_s": self.dwi_spoiler_duration_ms.value() / 1000.0,
            "nucleus": self.nucleus.currentText(),
            "scanner_parameters": self.scanner_parameters.to_dict(),
        }

    def _asl_pulseq_parameters(self):
        return {
            **self._sequence_geometry_parameters(self.FAIR_ASL_SOURCE),
            "sampling_bandwidth_hz": self.asl_sampling_bandwidth_khz.value() * 1000.0,
            "inversion_time_s": self.asl_inversion_time_ms.value() / 1000.0,
            "label_control_pairs": self.asl_label_control_pairs.value(),
            "m0_scans": self.asl_m0_scans.value(),
            "dummy_scans": self.asl_dummy_scans.value(),
            "inversion_slab_factor": self.asl_inversion_slab_factor.value(),
            "flip_angle_deg": self.asl_flip_angle_deg.value(),
            "echo_time_s": self.asl_echo_time_ms.value() / 1000.0,
            "repetition_time_s": self.asl_repetition_time_ms.value() / 1000.0,
            "spoiler_cycles_per_slice": self.asl_spoiler_cycles_per_slice.value(),
            "spoiler_duration_s": self.asl_spoiler_duration_ms.value() / 1000.0,
            "nucleus": self.nucleus.currentText(),
            "scanner_parameters": self.scanner_parameters.to_dict(),
        }

    def _dwi_timing_plans(self):
        """Return ``(shortest-TE plan, plan at the form TE with shortest TR)``."""
        parameters = self._dwi_pulseq_parameters()
        shortest = make_pulseq_diffusion_epi(
            **{**parameters, "echo_time_s": None, "repetition_time_s": None},
            timing_only=True,
        )
        echo_time_s = max(parameters["echo_time_s"], shortest.minimum_echo_time_s)
        at_te = make_pulseq_diffusion_epi(
            **{**parameters, "echo_time_s": echo_time_s, "repetition_time_s": None},
            timing_only=True,
        )
        return shortest, at_te

    def _dwi_timing_minimums_s(self):
        shortest, at_te = self._dwi_timing_plans()
        return {
            self.dwi_echo_time_ms: shortest.minimum_echo_time_s,
            self.dwi_repetition_time_ms: at_te.minimum_repetition_time_s,
        }

    def _asl_timing_plans(self):
        """Return ``(plan with shortest TE/TR, plan at form TE/TI)``."""
        parameters = self._asl_pulseq_parameters()
        shortest = make_pulseq_fair_asl(
            **{
                **parameters,
                "echo_time_s": None,
                "repetition_time_s": None,
                "inversion_time_s": max(parameters["inversion_time_s"], 60.0),
            },
            timing_only=True,
        )
        at_form = make_pulseq_fair_asl(
            **{
                **parameters,
                "echo_time_s": max(
                    parameters["echo_time_s"], shortest.minimum_echo_time_s
                ),
                "inversion_time_s": max(
                    parameters["inversion_time_s"], shortest.minimum_inversion_time_s
                ),
                "repetition_time_s": None,
            },
            timing_only=True,
        )
        return shortest, at_form

    def _asl_timing_minimums_s(self):
        shortest, at_form = self._asl_timing_plans()
        return {
            self.asl_echo_time_ms: shortest.minimum_echo_time_s,
            self.asl_inversion_time_ms: shortest.minimum_inversion_time_s,
            self.asl_repetition_time_ms: at_form.minimum_repetition_time_s,
        }

    _DIFFUSION_PERFUSION_TIMING_LABELS = {
        "echo_time_ms": "TE",
        "inversion_time_ms": "TI",
        "repetition_time_ms": "TR",
    }

    def _resolve_diffusion_perfusion_timing(
        self, prefix, title, minimums_fn, protected=None, keep_notes=False
    ):
        """Raise TE, TI and TR of the DWI or ASL form to their minimum.

        Larger values are never reduced, as for FLASH and RARE. Returns
        whether any control changed.
        """
        flag = f"_resolving_{prefix}_timing"
        if getattr(self, flag) or self._restoring_session_run:
            return False
        setattr(self, flag, True)
        notes: list[str] = []
        try:
            minimums = {}
            for _ in range(4):
                try:
                    minimums = minimums_fn()
                except Exception as exc:
                    self._show_timing_status(title, "", notes, error=str(exc))
                    return bool(notes)
                changed = False
                for control, minimum_s in minimums.items():
                    label = self._timing_label_for(prefix, control)
                    changed |= self._raise_timing_control(
                        control, minimum_s, label, protected, notes
                    )
                if not changed:
                    break
            attribute = f"_{prefix}_timing_notes"
            if notes or not keep_notes:
                setattr(self, attribute, notes)
            text = ", ".join(
                f"{self._timing_label_for(prefix, control)} "
                f"{minimum_s * 1e3:.5g} ms"
                for control, minimum_s in minimums.items()
            )
            self._show_timing_status(
                title,
                f"Shortest possible: {text}.",
                getattr(self, attribute, []),
            )
        finally:
            setattr(self, flag, False)
        return bool(notes)

    def _timing_label_for(self, prefix, control):
        for suffix, text in self._DIFFUSION_PERFUSION_TIMING_LABELS.items():
            if getattr(self, f"{prefix}_{suffix}", None) is control:
                return text
        return control.objectName()

    def _resolve_dwi_timing(self, protected=None, keep_notes=False):
        return self._resolve_diffusion_perfusion_timing(
            "dwi",
            "Diffusion EPI",
            self._dwi_timing_minimums_s,
            protected=protected,
            keep_notes=keep_notes,
        )

    def _resolve_asl_timing(self, protected=None, keep_notes=False):
        return self._resolve_diffusion_perfusion_timing(
            "asl",
            "FAIR ASL",
            self._asl_timing_minimums_s,
            protected=protected,
            keep_notes=keep_notes,
        )

    def _dwi_changed(self, *_):
        selected = self.sequence_source.currentIndex() == self.DIFFUSION_EPI_SOURCE
        if selected:
            self._resolve_dwi_timing(protected=self.sender())
            self.dwi_timing_settle_timer.start()
        self._update_dwi_labels()
        if selected:
            self._request_generated_sequence_refresh()

    def _asl_changed(self, *_):
        selected = self.sequence_source.currentIndex() == self.FAIR_ASL_SOURCE
        if selected:
            self._resolve_asl_timing(protected=self.sender())
            self.asl_timing_settle_timer.start()
        self._update_asl_labels()
        if selected:
            self._request_generated_sequence_refresh()

    def _settle_dwi_timing(self):
        if self.sequence_source.currentIndex() != self.DIFFUSION_EPI_SOURCE:
            return
        if self._resolve_dwi_timing(protected=None, keep_notes=True):
            self._update_dwi_labels()
            self._request_generated_sequence_refresh()

    def _settle_asl_timing(self):
        if self.sequence_source.currentIndex() != self.FAIR_ASL_SOURCE:
            return
        if self._resolve_asl_timing(protected=None, keep_notes=True):
            self._update_asl_labels()
            self._request_generated_sequence_refresh()

    def _update_dwi_labels(self):
        if not hasattr(self, "dwi_timing_info"):
            return
        try:
            shortest, at_te = self._dwi_timing_plans()
        except Exception as exc:
            self.dwi_timing_info.setText(f"Timing cannot be resolved: {exc}")
            self.dwi_b_info.setText("")
            return
        self.dwi_timing_info.setText(
            f"TE {shortest.minimum_echo_time_s * 1e3:.4g} ms, "
            f"TR {at_te.minimum_repetition_time_s * 1e3:.5g} ms"
        )
        b_text = ", ".join(f"{b:g}" for b in sorted(set(at_te.b_values_s_per_mm2)))
        self.dwi_b_info.setText(
            f"δ {at_te.diffusion_gradient_duration_s * 1e3:.4g} ms, "
            f"Δ {at_te.diffusion_gradient_separation_s * 1e3:.4g} ms, "
            f"G {at_te.diffusion_gradient_amplitude_hz_per_m / 42.577478e3:.3g} mT/m "
            f"(¹H); {at_te.repetitions} images (b = {b_text} s/mm²), "
            f"scan {at_te.repetitions * self.dwi_repetition_time_ms.value() / 1e3:.4g} s "
            "plus dummy scans"
        )

    def _update_asl_labels(self):
        if not hasattr(self, "asl_timing_info"):
            return
        try:
            shortest, at_form = self._asl_timing_plans()
        except Exception as exc:
            self.asl_timing_info.setText(f"Timing cannot be resolved: {exc}")
            return
        order = " ".join(
            {"control": "C", "label": "L", "m0": "M0"}.get(kind, kind)
            for kind in at_form.image_types
        )
        self.asl_timing_info.setText(
            f"TE {shortest.minimum_echo_time_s * 1e3:.4g} ms, "
            f"TI {shortest.minimum_inversion_time_s * 1e3:.4g} ms, "
            f"TR {at_form.minimum_repetition_time_s * 1e3:.5g} ms; "
            f"inversion slab {at_form.inversion_slab_thickness_m * 1e3:.3g} mm; "
            f"images {order}"
        )

    def _load_diffusion_perfusion(self, prefix, title, builder, parameters_fn, name):
        resolve = getattr(self, f"_resolve_{prefix}_timing")
        update = getattr(self, f"_update_{prefix}_labels")
        bandwidth = getattr(self, f"{prefix}_sampling_bandwidth_khz")
        last_valid = f"_last_valid_{prefix}_bandwidth_khz"
        try:
            resolve(keep_notes=True)
            update()
            sequence = yield from self._build_generated_pulseq(
                builder, parameters_fn(), name
            )
            self._sync_sampling_bandwidth_control(bandwidth, sequence)
            setattr(self, last_valid, bandwidth.value())
            update()
            return True
        except Exception as exc:
            self._generated_pulseq_sequence = None
            self.program = None
            self._acquisition_compiled = None
            self.acquisition = None
            self.acquisition_frames = None
            self.acquisition_volumes = None
            self.spiral_acquisition = None
            self.spectroscopic_acquisition = None
            self._generation_error = f"Invalid {title} sequence: {exc}"
            self._restore_sampling_bandwidth_after_failure(
                bandwidth, getattr(self, last_valid), exc
            )
            return False

    def _load_diffusion_epi(self):
        return (
            yield from self._load_diffusion_perfusion(
                "dwi",
                "diffusion EPI",
                make_pulseq_diffusion_epi,
                self._dwi_pulseq_parameters,
                "internal-diffusion-se-epi-2d",
            )
        )

    def _load_fair_asl(self):
        return (
            yield from self._load_diffusion_perfusion(
                "asl",
                "FAIR ASL",
                make_pulseq_fair_asl,
                self._asl_pulseq_parameters,
                "internal-fair-asl-2d",
            )
        )

    def _ir_repetition_count(self):
        """Repetitions of the IR form, with "One TI series" resolved."""
        if self.ir_repetitions.value():
            return self.ir_repetitions.value()
        try:
            times = self._inversion_parameters("ir")["inversion_times_s"]
        except ValueError:
            times = (0.0,)
        return default_inversion_recovery_repetitions(
            times,
            n_slices=self.ir_slice_count.value(),
            slice_order=self.ir_slice_order.currentData(),
        )

    def _flash_pulseq_parameters(self):
        ernst = self._update_ernst_controls(
            "flash", self.flash_repetition_time_ms.value()
        )
        parameters = {
            **self._sequence_geometry_parameters(self.FLASH_SOURCE),
            "sampling_bandwidth_hz": (
                self.flash_sampling_bandwidth_khz.value() * 1000.0
            ),
            "flip_angle_deg": (
                ernst.angle_deg
                if ernst is not None
                else self.flash_flip_angle_deg.value()
            ),
            "echo_time_s": self.flash_echo_time_ms.value() / 1000.0,
            "repetition_time_s": (self.flash_repetition_time_ms.value() / 1000.0),
            "repetitions": self.flash_repetitions.value(),
            "acquisition_interval_s": self._optional_acquisition_interval_s(
                self.flash_acquisition_interval_ms
            ),
            "rf_spoiling": self._rf_spoiling_is_effective("flash"),
            "rf_spoiling_increment_deg": (self.flash_rf_spoiling_increment_deg.value()),
            "spoiler_cycles_per_slice": (self.flash_spoiler_cycles_per_slice.value()),
            "spoiler_cycles_per_voxel": (self.flash_spoiler_cycles_per_voxel.value()),
            "spoiler_duration_s": self.flash_spoiler_duration_ms.value() / 1000.0,
            "phase_encoding_order": self.flash_phase_encoding_order.currentData(),
            "nucleus": self.nucleus.currentText(),
            "scanner_parameters": self.scanner_parameters.to_dict(),
        }
        parameters.update(self._shared_rf_parameters("flash"))
        return parameters

    def _bssfp_pulseq_parameters(self):
        parameters = {
            **self._sequence_geometry_parameters(self.BSSFP_SOURCE),
            "sampling_bandwidth_hz": self.bssfp_bandwidth_khz.value() * 1000.0,
            "flip_angle_deg": self.bssfp_flip_angle_deg.value(),
            "repetition_time_s": self.bssfp_repetition_time_ms.value() / 1000.0,
            "rf_phase_start_deg": self.bssfp_phase_start_deg.value(),
            "rf_phase_increment_deg": self.bssfp_phase_increment_deg.value(),
            "alpha_half_phase_deg": self.bssfp_alpha_half_phase_deg.value(),
            "alpha_half_use_ratios": self.bssfp_alpha_half_use_ratios.isChecked(),
            "alpha_half_tr_ratio": self.bssfp_alpha_half_tr_ratio.value(),
            "alpha_half_flip_ratio": self.bssfp_alpha_half_flip_ratio.value(),
            "alpha_half_center_spacing_s": (
                self.bssfp_alpha_half_center_spacing_ms.value() / 1000.0
            ),
            "alpha_half_flip_angle_deg": (self.bssfp_alpha_half_flip_angle_deg.value()),
            "dummy_repetitions": self.bssfp_dummy_repetitions.value(),
            "repetitions": self.bssfp_repetitions.value(),
            "acquisition_interval_s": self._optional_acquisition_interval_s(
                self.bssfp_acquisition_interval_ms
            ),
            "use_alpha_half": self.bssfp_alpha_half.isChecked(),
            "phase_encoding_order": (self.bssfp_phase_encoding_order.currentData()),
            "phase_encoding_inner_axis": (
                self.bssfp_phase_encoding_inner_axis.currentText()
            ),
            "nucleus": self.nucleus.currentText(),
            "scanner_parameters": self.scanner_parameters.to_dict(),
        }
        parameters.update(self._shared_rf_parameters("bssfp"))
        return parameters

    @staticmethod
    def _comma_separated_floats(text, name):
        try:
            values = tuple(
                float(value.strip()) for value in str(text).split(",") if value.strip()
            )
        except ValueError as exc:
            raise ValueError(f"{name} must be a comma-separated number list") from exc
        if not values or not np.all(np.isfinite(values)):
            raise ValueError(f"{name} must contain finite numbers")
        return values

    def _ss_bssfp_pulseq_parameters(self):
        target_names = tuple(
            value.strip()
            for value in self.ss_bssfp_target_names.text().split(",")
            if value.strip()
        )
        if not target_names:
            raise ValueError("Target names must not be empty")
        parameters = {
            **self._sequence_geometry_parameters(self.SS_BSSFP_SOURCE),
            "target_frequency_offsets_hz": self._comma_separated_floats(
                self.ss_bssfp_target_offsets_hz.text(), "RF target offsets"
            ),
            "receiver_frequency_offsets_hz": self._comma_separated_floats(
                self.ss_bssfp_receiver_offsets_hz.text(), "Receiver offsets"
            ),
            "target_metabolite_names": target_names,
            "flip_angle_deg": self._comma_separated_floats(
                self.ss_bssfp_flip_angles_deg.text(), "Target flip angles"
            ),
            "spectral_rf_bandwidth_hz": None,
            "spectral_rf_bandwidth_factor_hz_ms": (
                self._shared_rf_shape_parameter("ss_bssfp") * 1000.0
            ),
            "sampling_bandwidth_hz": self.ss_bssfp_bandwidth_khz.value() * 1000.0,
            "encoding_duration_s": None,
            "repetition_time_s": self.ss_bssfp_repetition_time_ms.value() / 1000.0,
            "rf_phase_start_deg": self.ss_bssfp_phase_start_deg.value(),
            "rf_phase_increment_deg": self.ss_bssfp_phase_increment_deg.value(),
            "dummy_repetitions": self.ss_bssfp_dummy_repetitions.value(),
            "repetitions": self.ss_bssfp_repetitions.value(),
            "acquisition_interval_s": self._optional_acquisition_interval_s(
                self.ss_bssfp_acquisition_interval_ms
            ),
            "use_alpha_half": self.ss_bssfp_alpha_half.isChecked(),
            "phase_encoding_order": (self.ss_bssfp_phase_encoding_order.currentData()),
            "phase_encoding_inner_axis": (
                self.ss_bssfp_phase_encoding_inner_axis.currentText()
            ),
            "alpha_half_use_ratios": (self.ss_bssfp_alpha_half_use_ratios.isChecked()),
            "alpha_half_tr_ratio": self.ss_bssfp_alpha_half_tr_ratio.value(),
            "alpha_half_flip_ratio": self.ss_bssfp_alpha_half_flip_ratio.value(),
            "alpha_half_center_spacing_s": (
                self.ss_bssfp_alpha_half_spacing_ms.value() / 1000.0
            ),
            "alpha_half_flip_angle_deg": (
                None
                if self.ss_bssfp_alpha_half_use_ratios.isChecked()
                else self._comma_separated_floats(
                    self.ss_bssfp_alpha_half_flip_angles_deg.text(),
                    "Startup flip angles",
                )
            ),
            "end_image_spoiler_cycles_per_fov": self.ss_bssfp_spoiler_cycles.value(),
            "end_image_spoiler_cycles_per_voxel": (
                self.ss_bssfp_spoiler_cycles_per_voxel.value()
            ),
            "end_image_spoiler_voxel_size_m": (
                self._ss_bssfp_reference_voxel_sizes_m()
            ),
            "end_image_spoiler_duration_s": (
                self.ss_bssfp_spoiler_duration_ms.value() / 1000.0
            ),
            "field_strength_t": self.field_strength_t.value(),
            "nucleus": self.nucleus.currentText(),
            "scanner_parameters": self.scanner_parameters.to_dict(),
        }
        shared_rf = self._shared_rf_parameters("ss_bssfp")
        parameters.update(
            {
                "spectral_rf_pulse_type": shared_rf.pop("rf_pulse_type"),
                "spectral_rf_duration_s": shared_rf.pop("rf_duration_s"),
                "spectral_rf_sinc_lobes": self.ss_bssfp_rf_sinc_lobes.value(),
                "spectral_rf_apodization": shared_rf.pop("rf_apodization"),
                "spectral_rf_slr_sharpness": shared_rf.pop("rf_slr_sharpness"),
            }
        )
        shared_rf.pop("rf_time_bandwidth_product", None)
        for name, value in shared_rf.items():
            parameters[f"spectral_{name}"] = value
        return parameters

    def _radial_me_bssfp_pulseq_parameters(self):
        parameters = {
            **self._sequence_geometry_parameters(self.RADIAL_ME_BSSFP_SOURCE),
            "spokes_per_measurement": self.radial_me_spokes.value(),
            "measurements": self.radial_me_measurements.value(),
            "acquisition_interval_s": self._optional_acquisition_interval_s(
                self.radial_me_acquisition_interval_ms
            ),
            "echoes": self.radial_me_echoes.value(),
            "echo_spacing_s": self.radial_me_echo_spacing_ms.value() / 1000.0,
            "pixel_bandwidth_hz": self.radial_me_pixel_bandwidth_hz.value(),
            "flip_angle_deg": self.radial_me_flip_angle_deg.value(),
            "repetition_time_s": self.radial_me_repetition_time_ms.value() / 1000.0,
            "rf_phase_start_deg": self.radial_me_phase_start_deg.value(),
            "rf_phase_increment_deg": self.radial_me_phase_increment_deg.value(),
            "use_alpha_half": self.radial_me_alpha_half.isChecked(),
            "alpha_half_use_ratios": (self.radial_me_alpha_half_use_ratios.isChecked()),
            "alpha_half_tr_ratio": self.radial_me_alpha_half_tr_ratio.value(),
            "alpha_half_flip_ratio": self.radial_me_alpha_half_flip_ratio.value(),
            "alpha_half_center_spacing_s": (
                self.radial_me_alpha_half_center_spacing_ms.value() / 1000.0
            ),
            "alpha_half_flip_angle_deg": (
                self.radial_me_alpha_half_flip_angle_deg.value()
            ),
            "use_tip_back": self.radial_me_tip_back.isChecked(),
            "prephaser_duration_s": self.radial_me_prephaser_duration_ms.value()
            / 1000.0,
            "inter_measurement_rotation_deg": self.radial_me_rotation_deg.value(),
            "field_strength_t": self.field_strength_t.value(),
            "nucleus": self.nucleus.currentText(),
            "scanner_parameters": self.scanner_parameters.to_dict(),
        }
        parameters.update(self._shared_rf_parameters("radial_me"))
        return parameters

    def _me_bssfp_pulseq_parameters(self):
        parameters = {
            **self._sequence_geometry_parameters(self.ME_BSSFP_SOURCE),
            "echoes": self.me_bssfp_echoes.value(),
            "echo_spacing_s": self.me_bssfp_echo_spacing_ms.value() / 1000.0,
            "readout_strategy": (
                "flyback"
                if self.me_bssfp_readout_strategy.currentIndex() == 0
                else "symmetric"
            ),
            "sampling_bandwidth_hz": self.me_bssfp_bandwidth_khz.value() * 1000.0,
            "flip_angle_deg": self.me_bssfp_flip_angle_deg.value(),
            "rf_bandwidth_hz": self.me_bssfp_rf_bandwidth_hz.value(),
            "receiver_frequency_offset_hz": (self.me_bssfp_receiver_offset_hz.value()),
            "encoding_duration_s": (
                self.me_bssfp_encoding_duration_ms.value() / 1000.0
            ),
            "repetition_time_s": self.me_bssfp_repetition_time_ms.value() / 1000.0,
            "rf_phase_start_deg": self.me_bssfp_phase_start_deg.value(),
            "rf_phase_increment_deg": self.me_bssfp_phase_increment_deg.value(),
            "dummy_repetitions": self.me_bssfp_dummy_repetitions.value(),
            "repetitions": self.me_bssfp_repetitions.value(),
            "acquisition_interval_s": self._optional_acquisition_interval_s(
                self.me_bssfp_acquisition_interval_ms
            ),
            "use_alpha_half": self.me_bssfp_alpha_half.isChecked(),
            "phase_encoding_order": (self.me_bssfp_phase_encoding_order.currentData()),
            "phase_encoding_inner_axis": (
                self.me_bssfp_phase_encoding_inner_axis.currentText()
            ),
            "alpha_half_use_ratios": (self.me_bssfp_alpha_half_use_ratios.isChecked()),
            "alpha_half_tr_ratio": self.me_bssfp_alpha_half_tr_ratio.value(),
            "alpha_half_flip_ratio": self.me_bssfp_alpha_half_flip_ratio.value(),
            "alpha_half_center_spacing_s": (
                self.me_bssfp_alpha_half_center_spacing_ms.value() / 1000.0
            ),
            "alpha_half_flip_angle_deg": (
                self.me_bssfp_alpha_half_flip_angle_deg.value()
            ),
            "field_strength_t": self.field_strength_t.value(),
            "nucleus": self.nucleus.currentText(),
            "scanner_parameters": self.scanner_parameters.to_dict(),
        }
        parameters.update(self._shared_rf_parameters("me_bssfp"))
        # ME-bSSFP retains the legacy explicit bandwidth argument for scripts;
        # the builder prefers the shared TBW when both are supplied.
        return parameters

    def _pulseq_export_spec(self):
        source_index = self.sequence_source.currentIndex()
        if source_index == self.SLICE_SELECTION_SOURCE:
            return (
                "slice_selection",
                self._slice_selection_pulseq_parameters(),
                "rf_slice_selection.seq",
            )
        if source_index == 1:
            if self.epi_readout_trajectory.currentText() == "Spiral":
                return "spiral", self._spiral_pulseq_parameters(), "spiral.seq"
            return "epi", self._epi_pulseq_parameters(), "epi.seq"
        if source_index == 2:
            return "csi", self._csi_pulseq_parameters(), "csi.seq"
        if source_index == 3:
            return "bssfp_3d", self._bssfp_pulseq_parameters(), "bssfp_3d.seq"
        if source_index == 4:
            return (
                "spectral_bssfp_3d",
                self._ss_bssfp_pulseq_parameters(),
                "spectral_bssfp_3d.seq",
            )
        if source_index == 5:
            return (
                "radial_me_bssfp_3d",
                self._radial_me_bssfp_pulseq_parameters(),
                "radial_me_bssfp_3d.seq",
            )
        if source_index == 6:
            return (
                "me_bssfp_3d",
                self._me_bssfp_pulseq_parameters(),
                "me_bssfp_3d.seq",
            )
        if source_index == self.FLASH_SOURCE:
            return "flash", self._flash_pulseq_parameters(), "flash_2d.seq"
        if source_index == self.EPSI_MGE_SOURCE:
            return (
                "epsi_mge",
                self._epsi_mge_pulseq_parameters(),
                "epsi_mge_2d.seq",
            )
        if source_index == self.PRESS_SOURCE:
            return "press", self._press_pulseq_parameters(), "press_svs.seq"
        if source_index == self.SLICE_FID_SOURCE:
            return "slice_fid", self._slice_fid_pulseq_parameters(), "slice_fid.seq"
        if source_index == self.INVERSION_RECOVERY_SOURCE:
            return (
                "inversion_recovery",
                self._ir_pulseq_parameters(),
                f"ir_{self.ir_readout.currentData()}_2d.seq",
            )
        if source_index == self.RARE_SOURCE:
            return "rare", self._rare_pulseq_parameters(), "rare_2d.seq"
        if source_index == self.DIFFUSION_EPI_SOURCE:
            return (
                "diffusion_epi",
                self._dwi_pulseq_parameters(),
                "diffusion_se_epi_2d.seq",
            )
        if source_index == self.FAIR_ASL_SOURCE:
            return "fair_asl", self._asl_pulseq_parameters(), "fair_asl_2d.seq"
        raise ValueError("Select a generated sequence")

    def _slice_selection_changed(self, *_):
        self._update_slice_selection_controls()
        self._request_generated_sequence_refresh()

    def _update_slice_selection_controls(self):
        enabled = self.slice_selection_gradient_enabled.isChecked()
        for control in (
            self.slice_selection_thickness_mm,
            self.slice_selection_offset_mm,
            self.slice_selection_axis,
            self.slice_selection_rephase,
        ):
            control.setEnabled(enabled)
        self.slice_selection_rephase_duration_ms.setEnabled(
            enabled and self.slice_selection_rephase.isChecked()
        )

    def _slice_selection_pulseq_parameters(self):
        parameters = self._shared_rf_parameters("slice_selection")
        parameters.update(
            flip_angle_deg=self.slice_selection_flip_angle_deg.value(),
            rf_phase_deg=self.slice_selection_rf_phase_deg.value(),
            **self._sequence_geometry_parameters(self.SLICE_SELECTION_SOURCE),
            slice_gradient_enabled=self.slice_selection_gradient_enabled.isChecked(),
            rephase=(
                self.slice_selection_gradient_enabled.isChecked()
                and self.slice_selection_rephase.isChecked()
            ),
            rephase_duration_s=self.slice_selection_rephase_duration_ms.value()
            / 1000.0,
            scanner_parameters=self.scanner_parameters.to_dict(),
            nucleus=self.nucleus.currentText(),
        )
        return parameters

    def _load_slice_selection(self):
        try:
            yield from self._build_generated_pulseq(
                make_pulseq_slice_selection,
                self._slice_selection_pulseq_parameters(),
                "internal-rf-slice-selection",
            )
            return True
        except Exception as exc:
            self._generation_error = f"Invalid RF + Slice Selection: {exc}"
            return False

    def _fid_changed(self, *_):
        self._update_fid_sampling_info()
        if self.sequence_source.currentIndex() == self.INTERNAL_SOURCE:
            self._request_generated_sequence_refresh()

    def _update_fid_sampling_info(self):
        dwell_us = 1000.0 / self.fid_bandwidth_khz.value()
        duration_ms = self.fid_points.value() * dwell_us / 1000.0
        self.fid_sampling_info.setText(
            f"Dwell {dwell_us:.6g} µs; FID duration {duration_ms:.6g} ms; "
            f"{self.fid_points.value() * self.fid_repetitions.value()} total samples"
        )

    def _internal_fid_parameters(self):
        return dict(
            **self._shared_rf_parameters("fid"),
            rf_raster_s=self.scanner_parameters.rf_raster_time_s,
            flip_angle_deg=self.fid_flip_angle_deg.value(),
            rf_phase_deg=self.fid_rf_phase_deg.value(),
            num_samples=self.fid_points.value(),
            sampling_bandwidth_hz=self.fid_bandwidth_khz.value() * 1000.0,
            adc_delay_s=self.fid_adc_delay_ms.value() / 1000.0,
            receiver_frequency_offset_hz=self.fid_receiver_offset_hz.value(),
            repetitions=self.fid_repetitions.value(),
            repetition_time_s=self.fid_repetition_time_ms.value() / 1000.0,
        )

    def _load_internal_sequence(self):
        try:
            program = make_internal_fid(**self._internal_fid_parameters())
        except (TypeError, ValueError) as exc:
            self._generation_error = f"Invalid Internal FID: {exc}"
            return False
        self._generated_pulseq_sequence = None
        self._sequence_generation_pending = False
        self._generated_sequence_source_index = self.INTERNAL_SOURCE
        self._generation_error = ""
        self._acquisition_compiled = None
        self.export_pulseq_button.setEnabled(False)
        self.acquisition = None
        self.acquisition_frames = None
        self.acquisition_volumes = None
        self.spiral_acquisition = None
        self.spectroscopic_acquisition = None
        self.acquisition_note = ""
        self.program = program
        self._update_fid_sampling_info()
        self._apply_probe_defaults_from_program()
        self._configure_frame_selector()
        self._configure_spectroscopy_selectors()
        self._show_program()
        return True

    def _load_cartesian_epi(self):
        if self.epi_readout_trajectory.currentText() == "Spiral":
            return (yield from self._load_spiral())
        try:
            self._resolve_epi_timing(keep_notes=True)
            self._update_bandwidth_labels()
            sequence = yield from self._build_generated_pulseq(
                make_pulseq_epi, self._epi_pulseq_parameters(), "internal-cartesian-epi"
            )
            self._sync_sampling_bandwidth_control(self.sampling_bandwidth_khz, sequence)
            self._last_valid_epi_bandwidth_khz = self.sampling_bandwidth_khz.value()
            self._update_bandwidth_labels()
            return True
        except Exception as exc:
            self._generated_pulseq_sequence = None
            self.acquisition = None
            self.program = None
            self._acquisition_compiled = None
            self._generation_error = f"Invalid Cartesian acquisition: {exc}"
            self._restore_sampling_bandwidth_after_failure(
                self.sampling_bandwidth_khz,
                self._last_valid_epi_bandwidth_khz,
                exc,
            )
            return False

    def _load_spiral(self):
        self.export_pulseq_button.setEnabled(True)
        try:
            yield from self._build_generated_pulseq(
                make_pulseq_spiral, self._spiral_pulseq_parameters(), "internal-spiral"
            )
            return True
        except Exception as exc:
            self._generated_pulseq_sequence = None
            self.program = None
            self._acquisition_compiled = None
            self.acquisition = None
            self.acquisition_frames = None
            self.acquisition_volumes = None
            self.spiral_acquisition = None
            self.spectroscopic_acquisition = None
            self._generation_error = f"Invalid spiral acquisition: {exc}"
            return False

    def _load_csi(self):
        try:
            yield from self._build_generated_pulseq(
                make_pulseq_csi, self._csi_pulseq_parameters(), "internal-csi"
            )
            return True
        except Exception as exc:
            self._generated_pulseq_sequence = None
            self.program = None
            self._acquisition_compiled = None
            self.acquisition = None
            self.spiral_acquisition = None
            self.spectroscopic_acquisition = None
            self._generation_error = f"Invalid CSI sequence: {exc}"
            return False

    def _load_slice_fid(self):
        try:
            yield from self._build_generated_pulseq(
                make_pulseq_slice_fid,
                self._slice_fid_pulseq_parameters(),
                "internal-slice-fid",
            )
            return True
        except Exception as exc:
            self._generated_pulseq_sequence = None
            self.program = None
            self._acquisition_compiled = None
            self.acquisition = None
            self.spiral_acquisition = None
            self.spectroscopic_acquisition = None
            self._generation_error = f"Invalid slice-selective FID sequence: {exc}"
            return False

    def _load_press(self):
        try:
            yield from self._build_generated_pulseq(
                make_pulseq_press, self._press_pulseq_parameters(), "internal-press"
            )
            return True
        except Exception as exc:
            self._generated_pulseq_sequence = None
            self.program = None
            self._acquisition_compiled = None
            self.acquisition = None
            self.spiral_acquisition = None
            self.spectroscopic_acquisition = None
            self._generation_error = f"Invalid PRESS sequence: {exc}"
            return False

    def _load_inversion_recovery(self):
        try:
            self._resolve_ir_timing(keep_notes=True)
            self._update_ir_labels()
            sequence = yield from self._build_generated_pulseq(
                make_pulseq_inversion_recovery,
                self._ir_pulseq_parameters(),
                "internal-inversion-recovery-2d",
            )
            self._sync_sampling_bandwidth_control(
                self.ir_sampling_bandwidth_khz, sequence
            )
            self._last_valid_ir_bandwidth_khz = self.ir_sampling_bandwidth_khz.value()
            self._update_ir_labels()
            self._show_ir_slice_inversion_times(sequence)
            return True
        except Exception as exc:
            self._generated_pulseq_sequence = None
            self.program = None
            self._acquisition_compiled = None
            self.acquisition = None
            self.acquisition_frames = None
            self.acquisition_volumes = None
            self.spiral_acquisition = None
            self.spectroscopic_acquisition = None
            self._generation_error = f"Invalid inversion-recovery sequence: {exc}"
            self._restore_sampling_bandwidth_after_failure(
                self.ir_sampling_bandwidth_khz,
                self._last_valid_ir_bandwidth_khz,
                exc,
            )
            return False

    def _load_rare(self):
        try:
            self._resolve_rare_timing(keep_notes=True)
            self._update_rare_labels()
            sequence = yield from self._build_generated_pulseq(
                make_pulseq_rare, self._rare_pulseq_parameters(), "internal-rare-2d"
            )
            self._sync_sampling_bandwidth_control(
                self.rare_sampling_bandwidth_khz, sequence
            )
            self._last_valid_rare_bandwidth_khz = (
                self.rare_sampling_bandwidth_khz.value()
            )
            self._update_rare_labels()
            return True
        except Exception as exc:
            self._generated_pulseq_sequence = None
            self.program = None
            self._acquisition_compiled = None
            self.acquisition = None
            self.acquisition_frames = None
            self.acquisition_volumes = None
            self.spiral_acquisition = None
            self.spectroscopic_acquisition = None
            self._generation_error = f"Invalid RARE sequence: {exc}"
            self._restore_sampling_bandwidth_after_failure(
                self.rare_sampling_bandwidth_khz,
                self._last_valid_rare_bandwidth_khz,
                exc,
            )
            return False

    def _load_epsi_mge(self):
        try:
            self._resolve_epsi_mge_timing(keep_notes=True)
            self._update_epsi_mge_labels()
            yield from self._build_generated_pulseq(
                make_pulseq_epsi_mge,
                self._epsi_mge_pulseq_parameters(),
                "internal-epsi-mge-2d",
            )
            return True
        except Exception as exc:
            self._generated_pulseq_sequence = None
            self.program = None
            self._acquisition_compiled = None
            self.acquisition = None
            self.acquisition_frames = None
            self.acquisition_volumes = None
            self.spiral_acquisition = None
            self.spectroscopic_acquisition = None
            self._generation_error = f"Invalid EPSI / MGE sequence: {exc}"
            return False

    def _load_flash(self):
        try:
            self._resolve_flash_timing(keep_notes=True)
            self._update_flash_labels()
            sequence = yield from self._build_generated_pulseq(
                make_pulseq_flash, self._flash_pulseq_parameters(), "internal-flash-2d"
            )
            self._sync_sampling_bandwidth_control(
                self.flash_sampling_bandwidth_khz, sequence
            )
            self._last_valid_flash_bandwidth_khz = (
                self.flash_sampling_bandwidth_khz.value()
            )
            self._update_flash_labels()
            return True
        except Exception as exc:
            self._generated_pulseq_sequence = None
            self.program = None
            self._acquisition_compiled = None
            self.acquisition = None
            self.acquisition_frames = None
            self.acquisition_volumes = None
            self.spiral_acquisition = None
            self.spectroscopic_acquisition = None
            self._generation_error = f"Invalid FLASH sequence: {exc}"
            self._restore_sampling_bandwidth_after_failure(
                self.flash_sampling_bandwidth_khz,
                self._last_valid_flash_bandwidth_khz,
                exc,
            )
            return False

    def _load_bssfp(self):
        try:
            yield from self._build_generated_pulseq(
                make_pulseq_bssfp, self._bssfp_pulseq_parameters(), "internal-bssfp-3d"
            )
            return True
        except Exception as exc:
            self._generated_pulseq_sequence = None
            self.program = None
            self._acquisition_compiled = None
            self.acquisition = None
            self.acquisition_frames = None
            self.acquisition_volumes = None
            self.spiral_acquisition = None
            self._generation_error = f"Invalid bSSFP sequence: {exc}"
            return False

    def _load_ss_bssfp(self):
        try:
            sequence = yield from self._build_generated_pulseq(
                make_pulseq_spectral_selective_bssfp,
                self._ss_bssfp_pulseq_parameters(),
                "internal-spectral-selective-bssfp-3d",
            )
            encoding_duration_ms = (
                float(sequence.definitions["EncodingLobeDuration"]) * 1000.0
            )
            previous = self.ss_bssfp_encoding_duration_ms.blockSignals(True)
            self.ss_bssfp_encoding_duration_ms.setValue(encoding_duration_ms)
            self.ss_bssfp_encoding_duration_ms.blockSignals(previous)
            return True
        except Exception as exc:
            self._generated_pulseq_sequence = None
            self.program = None
            self._acquisition_compiled = None
            self.acquisition = None
            self.acquisition_frames = None
            self.acquisition_volumes = None
            self.spiral_acquisition = None
            self._generation_error = f"Invalid SS-bSSFP sequence: {exc}"
            return False

    def _load_radial_me_bssfp(self):
        try:
            yield from self._build_generated_pulseq(
                make_pulseq_radial_me_bssfp,
                self._radial_me_bssfp_pulseq_parameters(),
                "internal-radial-me-bssfp-3d",
            )
            return True
        except Exception as exc:
            self._generated_pulseq_sequence = None
            self.program = None
            self._acquisition_compiled = None
            self.acquisition = None
            self.acquisition_frames = None
            self.acquisition_volumes = None
            self.spiral_acquisition = None
            self._generation_error = f"Invalid radial ME-bSSFP sequence: {exc}"
            return False

    def _load_me_bssfp(self):
        try:
            yield from self._build_generated_pulseq(
                make_pulseq_me_bssfp,
                self._me_bssfp_pulseq_parameters(),
                "internal-me-bssfp-3d",
            )
            return True
        except Exception as exc:
            self._generated_pulseq_sequence = None
            self.program = None
            self._acquisition_compiled = None
            self.acquisition = None
            self.acquisition_frames = None
            self.acquisition_volumes = None
            self.spiral_acquisition = None
            self._generation_error = f"Invalid Cartesian ME-bSSFP sequence: {exc}"
            return False

    def _build_generated_pulseq(self, builder, parameters, source):
        """Build a generated sequence and show it; use with ``yield from``.

        The pure build, import and analysis is yielded as a job, so the
        generation driver can run it inline or in a worker thread. The rest
        updates the widget when the result is sent back.
        """
        job = _GeneratedSequenceJob(
            builder, parameters, source, self._workspace_frequency_definitions()
        )
        result = yield job
        self._generated_pulseq_sequence = result.sequence
        self._apply_acquisition_payload(result.payload)
        self._apply_probe_defaults_from_program()
        self._configure_frame_selector()
        self._configure_spectroscopy_selectors()
        self._show_program()
        return result.sequence

    @staticmethod
    def _sync_sampling_bandwidth_control(control, sequence):
        """Show the hardware-compatible bandwidth selected by the builder."""
        try:
            actual_khz = float(sequence.definitions["SamplingBandwidth"]) / 1000.0
        except (AttributeError, KeyError, TypeError, ValueError):
            return
        if not np.isfinite(actual_khz) or actual_khz <= 0:
            return
        # Round up to the control's precision: rounding to nearest can land just
        # below the achieved dwell's bandwidth, so the next build would pick the
        # next slower dwell and the shown bandwidth would creep downwards.
        scale = 10.0 ** control.decimals()
        actual_khz = float(np.ceil(actual_khz * scale - 1e-6) / scale)
        previous = control.blockSignals(True)
        control.setValue(actual_khz)
        control.blockSignals(previous)

    def _restore_sampling_bandwidth_after_failure(self, control, last_valid_khz, error):
        """Restore a changed bandwidth when the failure points to readout limits."""
        error_text = str(error).lower()
        bandwidth_related = any(
            phrase in error_text
            for phrase in (
                "bandwidth",
                "adc",
                "raster",
                "amplitude",
                "gradient",
                "slew",
                "larger than max",
                "system limits",
            )
        )
        if not bandwidth_related or np.isclose(control.value(), last_valid_khz):
            return
        previous = control.blockSignals(True)
        control.setValue(last_valid_khz)
        control.blockSignals(previous)
        self._generation_recovery_note = (
            f"Sampling bandwidth was restored to the last valid value, "
            f"{control.value():.3f} kHz."
        )

    def _infer_current_acquisition(self, compiled=None):
        """Attach CSI, 2D-frame, or 3D-volume layout to the current program."""
        if compiled is None:
            compiled = SequenceCompiler().compile_acquisition(self.program)
        payload = _infer_sequence_acquisition(self.program, compiled)
        self._apply_acquisition_payload(payload)
        return compiled

    def _apply_acquisition_payload(self, payload):
        self.program = payload.program
        self._acquisition_compiled = payload.compiled
        self.acquisition = payload.acquisition
        self.acquisition_frames = payload.acquisition_frames
        self.acquisition_volumes = payload.acquisition_volumes
        self.spectroscopic_acquisition = payload.spectroscopic_acquisition
        self.spiral_acquisition = payload.spiral_acquisition
        self.acquisition_note = payload.acquisition_note
        self._refresh_rf_aliasing_hint()

    def complete_result_acquisition(self, result):
        """Attach the current program's layout to a result saved without one.

        Results simulated before a layout could be inferred (for example
        undeclared spirals) otherwise only offer the raw-signal fallback.
        """
        layouts = {
            "spiral_acquisition": self.spiral_acquisition,
            "cartesian_acquisition": self.acquisition,
            "cartesian_acquisition_frames": self.acquisition_frames,
            "cartesian_acquisition_volumes": self.acquisition_volumes,
            "spectroscopic_acquisition": self.spectroscopic_acquisition,
        }
        metadata = result.metadata
        if any(metadata.get(key) is not None for key in layouts):
            return False
        attached = False
        for key, layout in layouts.items():
            if layout is None:
                continue
            metadata[key] = layout.to_metadata()
            try:
                # The result properties check the sample count.
                getattr(result, key)
            except (AttributeError, ValueError):
                metadata[key] = None
            else:
                attached = True
        return attached

    def _run_python_script(self):
        """Select and run a Python sequence-generation script without a shell."""
        if (
            self.script_process is not None
            and self.script_process.state() != QProcess.NotRunning
        ):
            QMessageBox.information(
                self, "Python script", "A Python script is already running."
            )
            return
        filename, _ = QFileDialog.getOpenFileName(
            self,
            "Run Python sequence script",
            str(workspace_directory("sequences")),
            "Python script (*.py);;All files (*)",
        )
        if not filename:
            return

        self._script_path = Path(filename).resolve()
        self._script_sequence_snapshot = self._sequence_file_snapshot(self._script_path)
        dialog = QDialog(self)
        dialog.setWindowTitle(f"Python script · {self._script_path.name}")
        dialog.resize(760, 480)
        layout = QVBoxLayout(dialog)
        output = QTextEdit()
        output.setReadOnly(True)
        output.setLineWrapMode(QTextEdit.NoWrap)
        output.setPlainText(
            f"Running {self._script_path.name}\n"
            f"Python: {sys.executable}\n"
            f"Working directory: {self._script_path.parent}\n\n"
        )
        layout.addWidget(output, 1)
        buttons = QHBoxLayout()
        stop_button = QPushButton("Stop script")
        close_button = QPushButton("Close")
        close_button.setEnabled(False)
        stop_button.clicked.connect(self._cancel_python_script)
        close_button.clicked.connect(dialog.close)
        buttons.addStretch(1)
        buttons.addWidget(stop_button)
        buttons.addWidget(close_button)
        layout.addLayout(buttons)

        process = QProcess(self)
        process.setProcessChannelMode(QProcess.MergedChannels)
        process.setWorkingDirectory(str(self._script_path.parent))
        process.setProgram(sys.executable)
        process.setArguments([str(self._script_path)])
        process.readyReadStandardOutput.connect(self._read_python_script_output)
        process.errorOccurred.connect(self._python_script_error)
        process.finished.connect(self._python_script_finished)
        self.script_process = process
        self.script_output_dialog = dialog
        self.script_output = output
        self.script_stop_button = stop_button
        self.script_close_button = close_button
        self.run_script_action.setEnabled(False)
        self.status.setText(f"Running Python script {self._script_path.name}…")
        process.start()
        dialog.show()

    def _script_sequence_roots(self, script_path):
        roots = {
            Path(script_path).parent,
            workspace_directory("sequences"),
        }
        return tuple(root for root in roots if root.exists() and root.is_dir())

    def _sequence_file_snapshot(self, script_path):
        snapshot = {}
        for root in self._script_sequence_roots(script_path):
            try:
                files = root.rglob("*.seq")
                for path in files:
                    try:
                        stat = path.stat()
                    except OSError:
                        continue
                    snapshot[path.resolve()] = (stat.st_mtime_ns, stat.st_size)
            except OSError:
                continue
        return snapshot

    def _read_python_script_output(self):
        process = self.script_process
        if process is None:
            return
        data = bytes(process.readAllStandardOutput()).decode("utf-8", errors="replace")
        if data and self.script_output is not None:
            self.script_output.moveCursor(self.script_output.textCursor().End)
            self.script_output.insertPlainText(data)
            self.script_output.ensureCursorVisible()

    def _cancel_python_script(self):
        process = self.script_process
        if process is not None and process.state() != QProcess.NotRunning:
            process.terminate()
            QTimer.singleShot(
                2000,
                lambda active_process=process: (
                    active_process.kill()
                    if active_process.state() != QProcess.NotRunning
                    else None
                ),
            )
            if self.script_output is not None:
                self.script_output.append("\nStopping script…")

    def _python_script_error(self, error):
        if self.script_output is not None:
            self.script_output.append(f"\nProcess error: {error}")
        if error == QProcess.FailedToStart:
            self.run_script_action.setEnabled(True)
            if hasattr(self, "script_stop_button"):
                self.script_stop_button.setEnabled(False)
            if hasattr(self, "script_close_button"):
                self.script_close_button.setEnabled(True)
            self.status.setText("Python script could not be started")

    def _python_script_finished(self, exit_code, exit_status):
        self._read_python_script_output()
        process = self.script_process
        script_path = self._script_path
        self.run_script_action.setEnabled(True)
        if hasattr(self, "script_stop_button"):
            self.script_stop_button.setEnabled(False)
        if hasattr(self, "script_close_button"):
            self.script_close_button.setEnabled(True)
        normal_exit = exit_status == QProcess.NormalExit and int(exit_code) == 0
        if self.script_output is not None:
            self.script_output.append(
                f"\nScript finished with exit code {int(exit_code)}."
            )
        self.script_process = None
        if process is not None:
            process.deleteLater()
        if not normal_exit or script_path is None:
            self.status.setText(f"Python script failed with exit code {int(exit_code)}")
            return

        current = self._sequence_file_snapshot(script_path)
        changed = [
            path
            for path, signature in current.items()
            if self._script_sequence_snapshot.get(path) != signature
        ]
        if not changed:
            self.status.setText(
                f"{script_path.name} completed; no new or updated .seq file found"
            )
            return
        generated = max(changed, key=lambda path: current[path][0])
        if self.script_output is not None:
            self.script_output.append(f"Loading generated sequence: {generated}")
        self.status.setText(f"Loading generated {generated.name}…")
        self._start_pulseq_load(generated)

    def _load_pulseq_file(self):
        if self.pulseq_load_worker is not None and self.pulseq_load_worker.isRunning():
            QMessageBox.information(
                self, "Pulseq import", "A Pulseq file is already being loaded."
            )
            return
        filename, _ = QFileDialog.getOpenFileName(
            self,
            "Load Pulseq sequence",
            str(workspace_directory("sequences")),
            "Pulseq sequence (*.seq);;All files (*)",
        )
        if not filename:
            return

        self._start_pulseq_load(filename)

    def _show_simulation_settings(self):
        """Open the simulation tab."""
        main_window = self.window()

        if not hasattr(main_window, "show_settings"):
            QMessageBox.warning(
                self,
                "Settings unavailable",
                "The main window does not provide a settings dialog.",
            )
            return

        main_window.show_settings(initial_tab="simulation")

    def _display_pulseq_spoiler_warning(self):
        """Warn after a Pulseq file was loaded and link to simulation settings."""
        existing = self._pulseq_spoiler_warning_dialog
        if existing is not None and existing.isVisible():
            existing.raise_()
            existing.activateWindow()
            return
        recommendation = self.loaded_pulseq_spoiler_recommendation() or {}
        recommended_counts = recommendation.get("counts_xyz")
        if recommended_counts is None:
            grid_text = (
                "A sequence-specific X/Y/Z grid is not available yet. Select the "
                "simulation phantom and verify the subvoxel counts by convergence."
            )
        elif recommendation.get("counts_are_fallback", False):
            grid_text = (
                "A sequence-specific grid could not be derived yet. The settings "
                f"therefore use a conservative <b>{int(recommended_counts[0])}"
                f"&times;{int(recommended_counts[1])}&times;"
                f"{int(recommended_counts[2])}</b> regular midpoint starting "
                "grid. Verify it by doubling the spins per axis."
            )
        else:
            grid_text = (
                "For the current sequence and phantom, the train-wide analysis "
                f"recommends <b>{int(recommended_counts[0])}&times;"
                f"{int(recommended_counts[1])}&times;"
                f"{int(recommended_counts[2])}</b> "
                f"{_SPIN_GRID_METHOD_LABELS[recommendation['sampling_method']]} "
                "subvoxel spins per axis."
            )
        dialog = QMessageBox(self)
        dialog.setIcon(QMessageBox.Warning)
        dialog.setWindowTitle("Pulseq import spoiler settings")
        dialog.setTextFormat(Qt.RichText)
        dialog.setText(
            "A custom <code>.seq</code> file does not provide explicit ideal-crusher "
            "markers. <b>Set Spoiler simulation from Ideal crusher to Gradient "
            "waveform (subvoxel spins)</b>; otherwise crusher dephasing can be "
            "missed because only one spin per voxel is simulated.<br><br>"
            f"{grid_text}<br><br>"
            "<a href='open-settings'>Open Simulation Settings</a>"
        )
        dialog.setStandardButtons(QMessageBox.Ok)

        def open_settings(_link):
            dialog.accept()
            self._show_simulation_settings()

        for label in dialog.findChildren(QLabel):
            label.setOpenExternalLinks(False)
            label.linkActivated.connect(open_settings)
        dialog.finished.connect(self._pulseq_spoiler_warning_finished)
        self._pulseq_spoiler_warning_dialog = dialog
        dialog.open()

    def loaded_pulseq_spoiler_recommendation(self):
        """Return settings hints for the currently loaded custom Pulseq file."""
        if (
            self.program is None
            or self.sequence_source.currentIndex() != self.PULSEQ_SOURCE
            or not str(getattr(self.program, "source", "")).lower().endswith(".seq")
            or self._loaded_pulseq_declares_ideal_spoilers()
        ):
            return None
        self._update_spoiling_quality()
        recommendation = getattr(self, "_spoiling_spin_grid_recommendation", None)
        sequence_name = self._session_sequence_name(self.program)
        if recommendation is None:
            selected_phantom = self._selected_designed_phantom()
            if selected_phantom is None:
                selected_phantom = self.phantom
            phantom_ndim = int(getattr(selected_phantom, "ndim", 3))
            # A regular grid makes any aliasing deterministic, so doubling the
            # counts in a convergence check shows it as a changed signal. Two
            # jittered points per axis would hide it in voxel-to-voxel noise.
            fallback_counts = tuple(
                4 if axis < min(3, max(1, phantom_ndim)) else 1 for axis in range(3)
            )
            detail = (
                f"{sequence_name}: no sequence-specific grid could be derived yet. "
                "Select a 3D simulation phantom so the coherence pathways of the "
                "sequence can be evaluated. Until then, a regular midpoint "
                f"{fallback_counts[0]}×{fallback_counts[1]}×{fallback_counts[2]} "
                "starting grid is used; confirm it by doubling the spins per axis "
                "and checking that the signal does not change."
            )
            return {
                "sequence_name": sequence_name,
                "spoiler_mode": "gradient",
                "sampling_method": "midpoint",
                "counts_xyz": fallback_counts,
                "counts_are_fallback": True,
                "detail": detail,
            }
        target_status = (
            "meets the 1% train-error target"
            if recommendation.meets_target
            else "is the best tested grid but does not meet the 1% train-error target"
        )
        return {
            "sequence_name": sequence_name,
            "spoiler_mode": "gradient",
            "sampling_method": recommendation.method,
            "counts_xyz": recommendation.counts_xyz,
            "counts_are_fallback": False,
            "detail": (
                f"{sequence_name}: {recommendation.counts_xyz[0]}×"
                f"{recommendation.counts_xyz[1]}×"
                f"{recommendation.counts_xyz[2]} "
                f"{_SPIN_GRID_METHOD_LABELS[recommendation.method]} sampling "
                f"{target_status} ("
                + ("RMS" if recommendation.error_is_rms else "maximum")
                + f" error {100 * recommendation.maximum_sampling_error:.3g}%)."
            ),
        }

    def _pulseq_spoiler_warning_finished(self, _result):
        self._pulseq_spoiler_warning_dialog = None

    def _start_pulseq_load(self, filename):
        """Start the shared background Pulseq import path for a known file."""
        if self.pulseq_load_worker is not None and self.pulseq_load_worker.isRunning():
            QMessageBox.information(
                self, "Pulseq import", "A Pulseq file is already being loaded."
            )
            return
        self.load_pulseq_action.setEnabled(False)
        self.run_button.setEnabled(False)
        self.progress.setRange(0, 0)
        self.progress.setFormat("Loading Pulseq…")
        self.status.setText(f"Loading {Path(filename).name}…")
        self.pulseq_load_worker = PulseqLoadThread(str(filename))
        self.pulseq_load_worker.stage.connect(self._pulseq_load_status)
        self.pulseq_load_worker.result_ready.connect(
            lambda payload, source=filename: self._pulseq_load_finished(payload, source)
        )
        self.pulseq_load_worker.failed.connect(self._pulseq_load_failed)
        self.pulseq_load_worker.finished.connect(self._pulseq_load_thread_finished)
        self.pulseq_load_worker.start()

    def _pulseq_load_status(self, message):
        self.status.setText(str(message))
        self._log_message(f"Pulseq import: {message}")

    def _pulseq_load_finished(self, payload, filename):
        self._apply_loaded_pulseq(payload, filename)
        self._reset_pulseq_load_controls("Pulseq loaded")
        if not self._loaded_pulseq_declares_ideal_spoilers():
            self._display_pulseq_spoiler_warning()

    def _loaded_pulseq_declares_ideal_spoilers(self):
        # Files exported by this simulator mark their crushers, so the fast
        # ideal crusher already reproduces them exactly.
        return self.program is not None and declares_ideal_spoilers(self.program)

    def _pulseq_load_failed(self, message):
        self._reset_pulseq_load_controls("Pulseq import failed")
        QMessageBox.critical(self, "Pulseq import failed", str(message))

    def _reset_pulseq_load_controls(self, progress_text):
        self.load_pulseq_action.setEnabled(True)
        self.run_button.setEnabled(
            self.program is not None and self.object_source.currentIndex() != 2
        )
        self.progress.setRange(0, 100)
        self.progress.setValue(0)
        self.progress.setFormat(progress_text)

    def _pulseq_load_thread_finished(self):
        worker = self.pulseq_load_worker
        self.pulseq_load_worker = None
        if worker is not None:
            worker.deleteLater()

    def _build_epi_pulseq(self):
        if self.epi_readout_trajectory.currentText() == "Spiral":
            sequence = make_pulseq_spiral(**self._spiral_pulseq_parameters())
        else:
            sequence = make_pulseq_epi(**self._epi_pulseq_parameters())
        return self._apply_workspace_frequency_reference(sequence)

    def _ernst_pulseq_definitions(self):
        source_index = self.sequence_source.currentIndex()
        ernst_specs = {
            self.EPI_SOURCE: (
                "epi",
                self.epi_repetition_time_ms.value(),
                True,
            ),
            self.CSI_SOURCE: (
                "csi",
                self.csi_repetition_time_ms.value(),
                True,
            ),
            self.FLASH_SOURCE: (
                "flash",
                self.flash_repetition_time_ms.value(),
                False,
            ),
        }
        if source_index not in ernst_specs:
            return {}
        prefix, repetition_time_ms, has_vfa = ernst_specs[source_index]
        context = self._update_ernst_controls(
            prefix, repetition_time_ms, has_vfa=has_vfa
        )
        if context is None:
            return {}
        return {
            "UseErnstAngle": True,
            "ErnstUsesT2": False,
            "ErnstAngleDeg": context.angle_deg,
            "ErnstRepetitionTime": context.repetition_time_s,
            "ErnstEffectiveT1": context.effective_t1_s,
            "ErnstT1Range": list(context.t1_range_s),
            "ErnstT1Source": context.source,
        }

    def _workspace_frequency_definitions(self):
        """Return the active scanner and sequence reference definitions."""
        return {
            "FieldStrengthT": self.field_strength_t.value(),
            "Nucleus": self.nucleus.currentText(),
            "SequenceReferencePpm": self.sequence_reference_ppm.value(),
            **self._ernst_pulseq_definitions(),
        }

    def _apply_workspace_frequency_reference(self, sequence):
        """Attach the active scanner and sequence reference definitions."""
        for name, value in self._workspace_frequency_definitions().items():
            sequence.set_definition(name, value)
        return sequence

    def _write_pulseq_path(self, filename, *, export_spec=None):
        """Write the selected generated sequence and return the final path."""
        sequence_kind, parameters, _ = export_spec or self._pulseq_export_spec()
        builders = {
            "epi": make_pulseq_epi,
            "epsi_mge": make_pulseq_epsi_mge,
            "spiral": make_pulseq_spiral,
            "csi": make_pulseq_csi,
            "flash": make_pulseq_flash,
            "slice_selection": make_pulseq_slice_selection,
            "press": make_pulseq_press,
            "slice_fid": make_pulseq_slice_fid,
            "inversion_recovery": make_pulseq_inversion_recovery,
            "rare": make_pulseq_rare,
            "diffusion_epi": make_pulseq_diffusion_epi,
            "fair_asl": make_pulseq_fair_asl,
            "bssfp_3d": make_pulseq_bssfp,
            "spectral_bssfp_3d": make_pulseq_spectral_selective_bssfp,
            "me_bssfp_3d": make_pulseq_me_bssfp,
            "radial_me_bssfp_3d": make_pulseq_radial_me_bssfp,
        }
        sequence = builders[sequence_kind](**parameters)
        self._apply_workspace_frequency_reference(sequence)
        path = Path(filename)
        if path.suffix.lower() != ".seq":
            path = path.with_suffix(".seq")
        path.parent.mkdir(parents=True, exist_ok=True)
        sequence.write(str(path), v141_compat=True)
        return path

    def _export_pulseq(self, initial_filter=PULSEQ_EXPORT_BOTH_FILTER):
        try:
            export_spec = self._pulseq_export_spec()
        except ValueError:
            QMessageBox.warning(
                self,
                "No generated sequence",
                "Select a generated sequence before exporting Pulseq.",
            )
            return
        sequence_kind, parameters, default_name = export_spec
        both_filter = PULSEQ_EXPORT_BOTH_FILTER
        sequence_filter = PULSEQ_EXPORT_SEQUENCE_FILTER
        notebook_filter = PULSEQ_EXPORT_NOTEBOOK_FILTER
        default_path = self._export_directory() / default_name
        if initial_filter == notebook_filter:
            default_path = default_path.with_suffix(".ipynb")
        filename, selected_filter = QFileDialog.getSaveFileName(
            self,
            "Export generated Pulseq sequence",
            str(default_path),
            f"{both_filter};;{sequence_filter};;{notebook_filter}",
            initial_filter,
        )
        if not filename:
            return
        try:
            requested_path = Path(filename)
            exported_paths = []
            sequence_path = requested_path.with_suffix(".seq")
            notebook_path = requested_path.with_suffix(".ipynb")
            if selected_filter != notebook_filter:
                sequence_path = self._write_pulseq_path(
                    sequence_path,
                    export_spec=export_spec,
                )
                exported_paths.append(sequence_path)
            if selected_filter != sequence_filter:
                notebook_path = export_pulseq_generation_notebook(
                    str(notebook_path),
                    sequence_kind,
                    parameters,
                    seq_filename=sequence_path.name,
                    pulseq_definitions={
                        "FieldStrengthT": self.field_strength_t.value(),
                        "Nucleus": self.nucleus.currentText(),
                        "SequenceReferencePpm": (self.sequence_reference_ppm.value()),
                        **self._ernst_pulseq_definitions(),
                    },
                )
                exported_paths.append(notebook_path)
            QMessageBox.information(
                self,
                "Pulseq export complete",
                "Exported to "
                f"{requested_path.parent}:\n"
                + "\n".join(path.name for path in exported_paths),
            )
        except Exception as exc:
            QMessageBox.critical(self, "Pulseq export failed", str(exc))

    def _load_pulseq_path(self, filename):
        """Load a Pulseq file and attach a validated 2D Cartesian layout."""
        payload = _prepare_pulseq_load(filename)
        self._apply_loaded_pulseq(payload, filename)

    def _apply_loaded_pulseq(self, payload, filename):
        """Apply a prepared Pulseq payload on the Qt GUI thread."""
        self._generated_pulseq_sequence = None
        self._sequence_generation_pending = False
        self._generated_sequence_source_index = None
        self._generation_error = ""
        self._apply_acquisition_payload(payload)
        self.sequence_source.setCurrentIndex(self.PULSEQ_SOURCE)
        self._apply_pulseq_fov()
        self._apply_pulseq_frequency_reference()
        self._apply_probe_defaults_from_program()
        self._show_program(compiled=payload.compiled)
        self._configure_frame_selector()
        self._configure_spectroscopy_selectors()
        status = f"Loaded {Path(filename).name}"
        if self.acquisition_note:
            status += f"; {self.acquisition_note}"
        self.status.setText(status)

    def _apply_pulseq_fov(self):
        definitions = dict(self.program.metadata.get("definitions", {}))
        fov_value = next(
            (
                value
                for key, value in definitions.items()
                if str(key).lower() == "encodingfov"
            ),
            None,
        )
        if fov_value is None:
            fov_value = next(
                (
                    value
                    for key, value in definitions.items()
                    if str(key).lower() == "fov"
                ),
                None,
            )
        if fov_value is None:
            return
        fov = np.asarray(fov_value, dtype=float).reshape(-1)
        if fov.size >= 3:
            frame = EncodingFrame.from_definitions(definitions)
            fov = np.abs(frame.matrix) @ fov[:3]
        if fov.size >= 2 and np.all(np.isfinite(fov[:2])) and np.all(fov[:2] > 0):
            if np.isclose(fov[0], fov[1], rtol=1e-6, atol=1e-12):
                self.fov_mm.setValue(float(fov[0]) * 1000.0)
        if fov.size >= 3 and np.isfinite(fov[2]) and fov[2] > 0:
            self.fov_z_mm.setValue(float(fov[2]) * 1000.0)

    def _apply_pulseq_frequency_reference(self):
        definitions = {
            str(key).lower(): value
            for key, value in self.program.metadata.get("definitions", {}).items()
        }
        # Inside the desktop workspace B0 is application state shared with
        # Free Mode and the Phantom designer. A Pulseq definition documents the
        # file that was loaded, but must not silently reset that shared value
        # (many files contain the conventional 3 T default). Standalone widget
        # use still adopts a valid file definition as before.
        shared_field_strength = getattr(
            self.window(), "_workspace_field_strength_t", None
        )
        if shared_field_strength is not None:
            self.field_strength_t.setValue(float(shared_field_strength))
        else:
            field_value = definitions.get("fieldstrengtht")
            try:
                field_strength = float(np.asarray(field_value).reshape(-1)[0])
            except (TypeError, ValueError, IndexError):
                field_strength = np.nan
            if np.isfinite(field_strength) and field_strength > 0:
                self.field_strength_t.setValue(field_strength)
        shared_nucleus = getattr(self.window(), "_workspace_nucleus", None)
        if shared_nucleus in NUCLEUS_GAMMA_HZ_PER_T:
            self.nucleus.setCurrentText(shared_nucleus)
        else:
            nucleus_value = definitions.get("nucleus")
            if nucleus_value is not None:
                nucleus = str(nucleus_value).strip()
                nucleus_index = self.nucleus.findText(nucleus)
                if nucleus_index >= 0:
                    self.nucleus.setCurrentIndex(nucleus_index)
        reference_value = definitions.get("sequencereferenceppm")
        try:
            reference_ppm = float(np.asarray(reference_value).reshape(-1)[0])
        except (TypeError, ValueError, IndexError):
            reference_ppm = np.nan
        if np.isfinite(reference_ppm):
            self.sequence_reference_ppm.setValue(reference_ppm)

    def _waveform_nucleus(self) -> str:
        nucleus = str(self.nucleus.currentText()).strip()
        return nucleus if nucleus in NUCLEUS_GAMMA_HZ_PER_T else "H1"

    def _sync_rf_phase_view(self):
        """Keep the phase axis aligned with the RF amplitude plot."""
        self._rf_phase_view.setGeometry(self.rf_plot.plotItem.vb.sceneBoundingRect())
        self._rf_phase_view.linkedViewChanged(
            self.rf_plot.plotItem.vb, self._rf_phase_view.XAxis
        )

    def _waveform_scales(self):
        nucleus = self._waveform_nucleus()
        if self.waveform_units.currentData() == "physical":
            rf_scale = float(rf_hz_to_gauss_for_nucleus(1.0, nucleus))
            gradient_scale = float(gradient_hz_per_m_to_t_per_m(1.0, nucleus))
            return rf_scale, gradient_scale, "B1", "G", "Gradient", "T/m"
        return 1.0, 1e-3, "RF", "Hz", "Gradient", "kHz/m"

    def _waveform_units_changed(self, *_):
        rf_scale, gradient_scale, rf_name, rf_unit, grad_name, grad_unit = (
            self._waveform_scales()
        )
        del rf_scale, gradient_scale
        self.rf_plot.setLabel("left", rf_name, rf_unit)
        self.gradient_plot.setLabel("left", grad_name, grad_unit)
        self.waveform_nucleus_label.setText(f"Conversion: {self._waveform_nucleus()}")
        self._sequence_plot_window_s = None
        if self.program is not None:
            x_range = self.rf_plot.getViewBox().viewRange()[0]
            start_s = max(0.0, float(x_range[0]) / 1000.0)
            end_s = min(float(self.program.duration_s), float(x_range[1]) / 1000.0)
            if end_s <= start_s:
                start_s, end_s = 0.0, float(self.program.duration_s)
            self._refresh_sequence_waveforms(start_s, end_s)
            self._refresh_sequence_overviews()
            self._update_waveform_y_ranges()
            self._update_waveform_value_summary()
            self._update_gradient_load_summary()
        self._emit_physical_b1_changed()

    def physical_b1_display_context(self):
        """Describe the nominal peak B1 represented by the loaded sequence."""
        nucleus = self._waveform_nucleus()
        peak_b1_gauss = None
        source = ""
        if self.program is not None:
            source = str(self.program.source)
            peak_hz = max(
                (
                    float(np.max(np.abs(event.samples_hz)))
                    for event in self.program.rf_events
                ),
                default=0.0,
            )
            peak_b1_gauss = float(rf_hz_to_gauss_for_nucleus(peak_hz, nucleus))
        return {
            "nominal_peak_b1_gauss": peak_b1_gauss,
            "nucleus": nucleus,
            "sequence_source": source,
            "parameters_pending": bool(self._sequence_generation_pending),
        }

    def _emit_physical_b1_changed(self):
        self.physical_b1_changed.emit(self.physical_b1_display_context())

    def _update_waveform_y_ranges(self):
        if self.program is None:
            return
        rf_scale, gradient_scale, *_labels = self._waveform_scales()
        if self.program.rf_events:
            rf_peak = max(
                float(np.max(np.abs(event.samples_hz)))
                for event in self.program.rf_events
            )
            self.rf_plot.setYRange(
                0.0, max(rf_peak * rf_scale * 1.05, 1e-12), padding=0
            )
        gradient_values = [
            np.asarray(event.samples_hz_per_m, dtype=float) * gradient_scale
            for event in self.program.gradient_events
        ]
        if gradient_values:
            gradient_limit = max(
                float(np.max(np.abs(values))) for values in gradient_values
            )
            self.gradient_plot.setYRange(
                -max(gradient_limit * 1.05, 1e-12),
                max(gradient_limit * 1.05, 1e-12),
                padding=0,
            )

    def _update_waveform_value_summary(self):
        if self.program is None:
            self.waveform_value_summary.setText("No sequence waveforms")
            return
        nucleus = self._waveform_nucleus()
        rf_peak_hz = max(
            (
                float(np.max(np.abs(event.samples_hz)))
                for event in self.program.rf_events
            ),
            default=0.0,
        )
        rf_peak_gauss = float(rf_hz_to_gauss_for_nucleus(rf_peak_hz, nucleus))
        gradient_peaks = {}
        for axis in "xyz":
            peak_hz_per_m = max(
                (
                    float(np.max(np.abs(event.samples_hz_per_m)))
                    for event in self.program.gradient_events
                    if event.axis == axis
                ),
                default=0.0,
            )
            gradient_peaks[axis] = float(
                gradient_hz_per_m_to_t_per_m(peak_hz_per_m, nucleus)
            )
        effective_text = ""
        phantom = getattr(self, "phantom", None)
        if phantom is None and self.object_source.currentIndex() == 0:
            phantom = self._selected_designed_phantom()
        if phantom is not None:
            tx_source = getattr(phantom, "tx_sensitivity_map", None)
            if tx_source is None:
                tx_source = np.ones(phantom.shape)
            tx = np.asarray(tx_source)
            mask = np.asarray(phantom.mask, dtype=bool)
            active_tx = np.abs(tx)[mask]
            if active_tx.size:
                effective = rf_peak_gauss * active_tx
                effective_text = (
                    f"; effective B1+ {effective.min():.5g}–"
                    f"{effective.max():.5g} G in active voxels"
                )
        self.waveform_nucleus_label.setText(f"Conversion: {nucleus}")
        self.waveform_value_summary.setText(
            f"Used physical values ({nucleus}): nominal peak B1 "
            f"{rf_peak_gauss:.5g} G{effective_text}; peak gradients "
            f"Gx {gradient_peaks['x']:.5g}, Gy {gradient_peaks['y']:.5g}, "
            f"Gz {gradient_peaks['z']:.5g} T/m. These waveform arrays and the "
            "per-voxel max-B1 map are included in result exports."
        )

    def _show_sequence_message(self, message, *, in_status=False):
        """Show ``message`` below the actions.

        With ``in_status`` the status line already says it; only the lines
        after the first are added there as detail.
        """
        lines = str(message).splitlines()
        self._sequence_status_detail = " ".join(lines[1:]).strip() if in_status else ""
        self.sequence_info.setText(str(message))
        self.sequence_info.setVisible(not in_status)
        self._refresh_sequence_status()

    def _generation_error_guidance(self, error):
        """Translate low-level sequence errors into a useful next action."""
        error = str(error or "Sequence generation failed.")
        minimum_match = re.search(
            r"(echo_time_s|repetition_time_s|acquisition_interval_s) is too short; "
            r"minimum is ([0-9.eE+-]+) s",
            error,
        )
        if minimum_match:
            field, minimum_s = minimum_match.groups()
            label = {
                "echo_time_s": "echo time (TE)",
                "repetition_time_s": "repetition time (TR)",
                "acquisition_interval_s": "acquisition interval",
            }[field]
            return (
                f"Increase the {label} to at least "
                f"{float(minimum_s) * 1000.0:.6g} ms."
            )
        if "error_type='RASTER'" in error or "does not align" in error.lower():
            return (
                "An event falls between the scanner's supported timing-raster "
                "points. Try a nearby sampling bandwidth or timing value."
            )
        if "sampling bandwidth exceeds the ADC raster capability" in error.lower():
            maximum_khz = 1.0 / self.scanner_parameters.adc_raster_time_s / 1000.0
            return (
                "Reduce the sampling bandwidth to no more than "
                f"{maximum_khz:.6g} kHz for the current ADC raster."
            )
        if any(
            phrase in error.lower()
            for phrase in (
                "max_grad",
                "maximum gradient",
                "larger than max",
                "mt/m limit",
                "amplitude",
                "slew",
                "system limits",
            )
        ):
            if "slice-selective rf pulse needs" in error.lower() or (
                self.sequence_source.currentIndex()
                in {
                    self.SLICE_SELECTION_SOURCE,
                    self.SLICE_FID_SOURCE,
                }
            ):
                return (
                    "Increase the RF duration or slice thickness to reduce the "
                    "slice gradient. For a rephasing-gradient error, increase "
                    "the rephasing duration."
                )
            return (
                "The requested readout exceeds the scanner gradient or slew-rate "
                "limits. Reduce bandwidth or matrix size, or increase the FOV or "
                "available readout time."
            )
        return (
            "Adjust the sequence parameters indicated by the technical details, "
            "then generate the sequence again."
        )

    def _show_generation_error_dialog(self):
        """Show concise recovery guidance with the complete error log attached."""
        error = self._generation_error or "Sequence generation failed."
        retained = (
            "The last valid sequence remains loaded."
            if self.program is not None
            else "No valid generated sequence is currently loaded."
        )
        recovery = (
            f"{self._generation_recovery_note}\n"
            if self._generation_recovery_note
            else ""
        )
        dialog = QMessageBox(self)
        dialog.setIcon(QMessageBox.Critical)
        dialog.setWindowTitle("Sequence settings not valid")
        dialog.setText("The current settings cannot produce a valid sequence.")
        dialog.setInformativeText(
            f"{self._generation_error_guidance(error)}\n\n{recovery}{retained}"
        )
        dialog.setDetailedText(error)
        dialog.setStandardButtons(QMessageBox.Ok)
        dialog.exec_()

    def _set_sequence_summary(self, rows, plain_text):
        """Keep the sequence name for the status line and the full text for APIs."""
        sequence_rows = [
            ("Sequence name", value)
            for parameter, value in rows
            if str(parameter).strip().lower() in {"sequence", "sequence name"}
        ]
        if not sequence_rows and self.program is not None:
            sequence_rows = [("Sequence name", self.program.source)]
        table = self.sequence_summary_table
        table.setRowCount(len(sequence_rows))
        for row, (parameter, value) in enumerate(sequence_rows):
            parameter_item = QTableWidgetItem(str(parameter))
            value_item = QTableWidgetItem(str(value))
            parameter_item.setTextAlignment(Qt.AlignLeft | Qt.AlignTop)
            value_item.setTextAlignment(Qt.AlignLeft | Qt.AlignTop)
            table.setItem(row, 0, parameter_item)
            table.setItem(row, 1, value_item)
        self.sequence_info.setText(str(plain_text))
        self.sequence_info.setVisible(False)
        self._refresh_sequence_status()

    def _show_program(self, compiled=None):
        if self.program is None:
            return
        self.sequence_timing_summary.setText(
            _sequence_preview_timing_text(self.program)
        )
        preserved_x_range_ms = None
        if self._preserve_sequence_plot_range_on_next_show:
            current_range = self.rf_plot.getViewBox().viewRange()[0]
            default_range = self._sequence_plot_default_range_ms
            was_default = default_range is not None and np.allclose(
                current_range, default_range, rtol=0.0, atol=1e-6
            )
            if (
                not was_default
                and len(current_range) == 2
                and np.all(np.isfinite(current_range))
            ):
                preserved_x_range_ms = tuple(float(value) for value in current_range)
        try:
            if compiled is None:
                compiled = self._acquisition_compiled
            if compiled is None:
                compiled = SequenceCompiler().compile_acquisition(self.program)
            self._acquisition_compiled = compiled
        except Exception as exc:
            self._show_sequence_message(f"Invalid sequence: {exc}")
            return
        summary_rows = []
        acquisition_text = ""
        if self.acquisition is not None:
            offsets = ""
            if self.acquisition.kx_offset_cells or self.acquisition.ky_offset_cells:
                offsets = (
                    f"; offsets=({self.acquisition.kx_offset_cells:.3g}, "
                    f"{self.acquisition.ky_offset_cells:.3g}) cells"
                )
            acquisition_text = (
                f"\nGrid: {self.acquisition.phase_matrix}×"
                f"{self.acquisition.read_matrix}; "
                f"BW: {self.acquisition.sampling_bandwidth_hz / 1000:.3f} kHz"
                f"{offsets}"
            )
            summary_rows.extend(
                (
                    (
                        "Cartesian grid",
                        f"{self.acquisition.phase_matrix} × "
                        f"{self.acquisition.read_matrix}",
                    ),
                    (
                        "Sampling bandwidth",
                        f"{self.acquisition.sampling_bandwidth_hz / 1000:.3f} kHz",
                    ),
                )
            )
            if offsets:
                summary_rows.append(
                    (
                        "k-space offset",
                        f"({self.acquisition.kx_offset_cells:.3g}, "
                        f"{self.acquisition.ky_offset_cells:.3g}) cells",
                    )
                )
            if self.acquisition_frames is not None:
                acquisition_text += (
                    f"; frames={self.acquisition_frames.num_frames} "
                    f"({', '.join(self.acquisition_frames.varying_axes)})"
                )
                summary_rows.append(
                    (
                        "2D frames",
                        f"{self.acquisition_frames.num_frames} "
                        f"({', '.join(self.acquisition_frames.varying_axes)})",
                    )
                )
            if self.acquisition_volumes is not None:
                read_axis, phase_axis, partition_axis = (
                    self.acquisition_volumes.encoding_frame.axis_codes
                )
                acquisition_text += (
                    f"; 3D volumes={self.acquisition_volumes.num_volumes}, "
                    f"matrix={self.acquisition_volumes.matrix[0]}×"
                    f"{self.acquisition_volumes.matrix[1]}×"
                    f"{self.acquisition_volumes.matrix[2]}; encoding="
                    f"read {read_axis}, phase {phase_axis}, partition {partition_axis}"
                )
                summary_rows.append(
                    (
                        "3D volumes",
                        f"{self.acquisition_volumes.num_volumes}; matrix "
                        f"{self.acquisition_volumes.matrix[0]} × "
                        f"{self.acquisition_volumes.matrix[1]} × "
                        f"{self.acquisition_volumes.matrix[2]}; read {read_axis}, "
                        f"phase {phase_axis}, partition {partition_axis}",
                    )
                )
        elif self.spectroscopic_acquisition is not None:
            csi = self.spectroscopic_acquisition
            acquisition_text = (
                f"\nCSI grid: {csi.matrix[1]}×{csi.matrix[0]}; "
                f"spectral points={csi.spectral_points}; "
                f"repetitions={csi.num_repetitions}; "
                f"BW={csi.spectral_bandwidth_hz:.6g} Hz; "
                f"resolution={csi.spectral_resolution_hz:.6g} Hz"
            )
            summary_rows.extend(
                (
                    (
                        "CSI grid",
                        f"{csi.matrix[1]} × {csi.matrix[0]}; "
                        f"{csi.num_repetitions} repetition(s)",
                    ),
                    (
                        "Spectral sampling",
                        f"{csi.spectral_points} points; "
                        f"{csi.spectral_bandwidth_hz:.6g} Hz bandwidth; "
                        f"{csi.spectral_resolution_hz:.6g} Hz resolution",
                    ),
                )
            )
        elif self.spiral_acquisition is not None:
            spiral = self.spiral_acquisition
            self.dwell_info.setText(f"{spiral.dwell_s * 1e6:.3f} µs (actual)")
            acquisition_text = (
                f"\nSpiral: {spiral.matrix[1]}×{spiral.matrix[0]} target grid; "
                f"samples/frame={spiral.samples_per_frame}; "
                f"BW={spiral.sampling_bandwidth_hz / 1000:.3f} kHz; "
                f"frames={spiral.num_frames}"
            )
            summary_rows.extend(
                (
                    (
                        "Spiral target grid",
                        f"{spiral.matrix[1]} × {spiral.matrix[0]}; "
                        f"{spiral.num_frames} frame(s)",
                    ),
                    (
                        "Spiral sampling",
                        f"{spiral.samples_per_frame} samples/frame; "
                        f"{spiral.sampling_bandwidth_hz / 1000:.3f} kHz",
                    ),
                )
            )
        elif self.acquisition_note:
            acquisition_text = f"\n{self.acquisition_note}"
            summary_rows.append(("Acquisition", self.acquisition_note))
        definitions = dict(self.program.metadata.get("definitions", {}))
        end_image_spoilers = "EndImageSpoilerEndTimes" in definitions
        spoiler_end_times = np.asarray(
            definitions.get(
                "EndImageSpoilerEndTimes",
                definitions.get("SpoilerEndTimes", ()),
            ),
            dtype=float,
        ).reshape(-1)
        spoiler_end_times = spoiler_end_times[np.isfinite(spoiler_end_times)]
        spoiler_text = ""
        if spoiler_end_times.size:
            if end_image_spoilers:
                fov_cycles = definitions.get("EndImageSpoilerCyclesPerFOV", "?")
                voxel_cycles = definitions.get("EndImageSpoilerCyclesPerVoxel", 0)
                axes = definitions.get("EndImageSpoilerAxes", "xyz")
                spoiler_text = (
                    f"\nEnd-image spoilers: {spoiler_end_times.size}; "
                    f"{voxel_cycles} cycles/voxel + {fov_cycles} cycles/FOV "
                    f"on {axes}"
                )
                summary_rows.append(
                    (
                        "End-image spoilers",
                        f"{spoiler_end_times.size}; {voxel_cycles} cycles/voxel + "
                        f"{fov_cycles} cycles/FOV on {axes}",
                    )
                )
            else:
                slice_cycles = definitions.get("SpoilerCyclesPerSlice", "?")
                voxel_cycles = definitions.get("SpoilerCyclesPerVoxel", "?")
                axes = definitions.get("SpoilerAxes", "?")
                spoiler_text = (
                    f"\nSpoilers: {spoiler_end_times.size}; "
                    f"{slice_cycles} cycles/slice, {voxel_cycles} cycles/voxel "
                    f"on {axes}"
                )
                summary_rows.append(
                    (
                        "Gradient spoilers",
                        f"{spoiler_end_times.size}; {slice_cycles} cycles/slice, "
                        f"{voxel_cycles} cycles/voxel on {axes}",
                    )
                )
        acquisition_interval_text = ""
        if "AcquisitionInterval" in definitions:
            actual_interval_ms = float(definitions["AcquisitionInterval"]) * 1000.0
            minimum_interval_ms = (
                float(definitions.get("MinimumAcquisitionInterval", 0.0)) * 1000.0
            )
            acquisition_interval_text = (
                f"\nAcquisition interval: {actual_interval_ms:.4g} ms "
                f"start-to-start; minimum {minimum_interval_ms:.4g} ms"
            )
            summary_rows.append(
                (
                    "Acquisition interval",
                    f"{actual_interval_ms:.4g} ms start-to-start; "
                    f"minimum {minimum_interval_ms:.4g} ms",
                )
            )
        interval_label = (
            "acquisition intervals"
            if compiled.metadata.get("acquisition_only")
            else "intervals"
        )
        plain_text = (
            f"{self.program.source}\nDuration: {self.program.duration_s * 1000:.3f} ms\n"
            f"Events: {len(self.program.events)}, {interval_label}: "
            f"{compiled.n_intervals}, "
            f"ADC samples: {compiled.adc_times_s.size}{acquisition_text}"
            f"{acquisition_interval_text}{spoiler_text}"
        )
        base_rows = [
            ("Sequence", self.program.source),
            ("Duration", f"{self.program.duration_s * 1000:.3f} ms"),
            (
                "Timeline",
                f"{len(self.program.events)} events; {compiled.n_intervals} "
                f"{interval_label}; {compiled.adc_times_s.size} ADC samples",
            ),
        ]
        if "FlipAngleDeg" in definitions:
            flip_angles = np.asarray(definitions["FlipAngleDeg"], dtype=float).reshape(
                -1
            )
            flip_text = ", ".join(f"{value:.4g}°" for value in flip_angles)
            if bool(definitions.get("UseErnstAngle", False)):
                flip_text += " (Ernst angle)"
            summary_rows.append(("Flip angle", flip_text))
        if "ReadoutStrategy" in definitions:
            summary_rows.append(
                ("Readout strategy", str(definitions["ReadoutStrategy"]))
            )
        if "Echoes" in definitions:
            echoes = int(definitions["Echoes"])
            echo_text = f"{echoes}"
            if "EchoSpacing" in definitions:
                echo_text += (
                    f"; spacing {1000.0 * float(definitions['EchoSpacing']):.6g} ms"
                )
            if "EchoSpectralBandwidth" in definitions:
                echo_text += (
                    f"; spectral BW "
                    f"{float(definitions['EchoSpectralBandwidth']):.6g} Hz"
                )
            summary_rows.append(("Echo train", echo_text))
        if "RFSpoiling" in definitions:
            rf_spoiling_text = "Off"
            if bool(definitions["RFSpoiling"]):
                rf_spoiling_text = (
                    f"On; {float(definitions.get('RFSpoilingIncrementDeg', 0.0)):.4g}° "
                    "increment"
                )
            summary_rows.append(("RF spoiling", rf_spoiling_text))
        if bool(definitions.get("UseErnstAngle", False)):
            summary_rows.append(
                (
                    "Ernst model",
                    f"effective T1 "
                    f"{1000.0 * float(definitions['ErnstEffectiveT1']):.4g} ms; "
                    "T2 not used",
                )
            )
        self._set_sequence_summary(base_rows + summary_rows, plain_text)
        self._update_waveform_value_summary()
        self.rf_plot.clear()
        self._rf_phase_view.clear()
        self.gradient_plot.clear()
        self._sequence_timing_markers = []
        self._sequence_timing_marker_data = None
        self.rf_plot.addItem(self.rf_zero_line)
        self.gradient_plot.addItem(self.gradient_zero_line)
        self._rf_waveform_item = self.rf_plot.plot(
            np.empty(0), np.empty(0), pen=pg.mkPen("m", width=1.5)
        )
        self._rf_phase_item = pg.PlotDataItem(
            np.empty(0), np.empty(0), pen=pg.mkPen("c", width=1.25)
        )
        self._rf_phase_view.addItem(self._rf_phase_item)
        self._rf_phase_view.setYRange(-180.0, 180.0, padding=0)
        self._gradient_waveform_items = {
            axis: self.gradient_plot.plot(
                np.empty(0),
                np.empty(0),
                pen=pg.mkPen(color, width=1.25),
                name=f"G{axis}",
            )
            for axis, color in zip("xyz", ("r", "g", "b"))
        }
        if compiled.adc_times_s.size:
            adc_indices = _representative_sample_indices(
                compiled.adc_times_s, max_samples=5000
            )
            displayed_adc_times = compiled.adc_times_s[adc_indices]
            self.gradient_plot.plot(
                displayed_adc_times * 1000,
                np.zeros_like(displayed_adc_times),
                pen=None,
                symbol="o",
                symbolSize=3,
                symbolBrush=pg.mkBrush(255, 230, 0, 180),
                name="ADC",
            )
        self._sequence_spoiler_markers = []
        for spoiler_end in spoiler_end_times:
            marker = pg.InfiniteLine(
                pos=float(spoiler_end) * 1000.0,
                angle=90,
                movable=False,
                pen=pg.mkPen("#ff9800", width=1.5, style=Qt.DashLine),
            )
            marker.setToolTip(
                "End-image spoiler" if end_image_spoilers else "Gradient spoiler"
            )
            self.gradient_plot.addItem(marker)
            self._sequence_spoiler_markers.append(marker)
        self.rf_plot.addItem(self.rf_progress_cursor)
        self.gradient_plot.addItem(self.gradient_progress_cursor)
        self._reset_gradient_load_plot()
        self._sequence_plot_window_s = None
        duration = max(float(self.program.duration_s), 1e-9)
        duration_ms = duration * 1000.0
        self._sequence_plot_default_range_ms = _sequence_preview_range_ms(self.program)
        if preserved_x_range_ms is None:
            start_ms, end_ms = self._sequence_plot_default_range_ms
        else:
            start_ms, end_ms = preserved_x_range_ms
            visible_span_ms = min(max(end_ms - start_ms, 1e-9), duration_ms)
            start_ms = min(max(start_ms, 0.0), duration_ms - visible_span_ms)
            end_ms = start_ms + visible_span_ms
        # Keep zoom and pan inside the sequence so the time axis starts at 0.
        for plot in (self.rf_plot, self.gradient_plot, self.gradient_load_plot):
            plot.setLimits(xMin=0.0, xMax=duration_ms)
        self.rf_plot.setXRange(start_ms, end_ms, padding=0)
        self._refresh_sequence_waveforms(start_ms / 1000.0, end_ms / 1000.0)
        self._refresh_sequence_overviews()
        self._update_waveform_y_ranges()
        self._set_sequence_cursor(0.0)
        self._update_run_action_availability()
        self._emit_physical_b1_changed()
        # The default phantom follows the encoded grid, so its summary changes
        # with every newly shown sequence.
        self._update_simulation_object_table()

    def _views_current_changed(self, index):
        if index == getattr(self, "geometry_tab_index", -1):
            self._schedule_geometry_refresh()
        self._update_control_column_visibility()

    def _sequence_settings_shown(self):
        return self._sequence_settings_shown_by_tab.get(
            self.views.currentIndex(), False
        )

    def _update_control_column_visibility(self):
        visible = self._sequence_settings_shown()
        # Hide the whole column (run controls included) so the views get the
        # full width, as the Reconstruction Explorer always did.
        self.control_column.setVisible(visible)
        blocked = self.sequence_settings_toggle.blockSignals(True)
        self.sequence_settings_toggle.setChecked(visible)
        self.sequence_settings_toggle.blockSignals(blocked)
        self.sequence_settings_toggle.setText(
            "Hide sequence settings" if visible else "Show sequence settings"
        )
        # The Explorer carries its own button next to the simulation selector.
        self.sequence_settings_toggle.setVisible(
            self.views.currentIndex() != self.reconstruction_explorer_tab_index
        )
        self.reconstruction_explorer.set_sequence_settings_visible(visible)

    def _explorer_sequence_settings_requested(self, visible):
        """Show or hide the parameter column for the current tab."""
        self._sequence_settings_shown_by_tab[self.views.currentIndex()] = bool(visible)
        self._update_control_column_visibility()

    def _update_geometry_stale_notice(self, previewing=None):
        """Ask for an update while the drawn sequence lags its parameters."""
        if not hasattr(self, "geometry_viewer"):
            return
        stale = (
            self._sequence_generation_pending
            and self.sequence_source.currentIndex() in self.CONFIGURABLE_SOURCES
        )
        planned = self._planned_sequence_geometry()
        if previewing is None:
            previewing = planned is not None
        if previewing:
            if stale and self._geometry_matches_sequence(planned):
                # Timing-only edits such as TE or TR leave FOV and slices
                # as drawn, so the views are not outdated.
                stale = False
            if self.program is None:
                message = (
                    "No sequence has been generated yet; the views show the FOV "
                    "and slices of the current parameters."
                )
            else:
                message = (
                    "Sequence parameters changed. The views show the new FOV "
                    "and slices, but timing and k-space are not regenerated yet."
                )
            self.geometry_viewer.set_stale(stale, message, "Generate the sequence now?")
            return
        if self.program is None:
            message = "No sequence has been generated for these parameters yet."
        else:
            message = STALE_SEQUENCE_MESSAGE
        self.geometry_viewer.set_stale(stale, message)

    def _geometry_matches_sequence(self, planned):
        """Return whether the planned FOV and slices equal the shown ones."""
        if planned is None or self.program is None:
            return False
        generated = self._sequence_geometry()
        if generated is None or not planned.covers_same_region(generated):
            return False
        if planned.matrix is None or generated.matrix is None:
            return planned.matrix is None and generated.matrix is None
        return tuple(planned.matrix) == tuple(generated.matrix)

    def _geometry_update_requested(self):
        self._generate_sequence_clicked()
        self._schedule_geometry_refresh(sequence_only=True)

    def _schedule_geometry_refresh(self, *, sequence_only=False):
        """Redraw the geometry tab once, and only while it is visible.

        ``sequence_only`` keeps the object projections and redraws just the
        FOV and slice overlays; a pending full redraw still wins.
        """
        if not hasattr(self, "geometry_viewer"):
            return
        if sequence_only:
            self._geometry_overlays_stale = True
        else:
            self._geometry_viewer_stale = True
        if self.views.currentIndex() != self.geometry_tab_index:
            self._update_geometry_stale_notice()
            return
        if getattr(self, "_geometry_refresh_queued", False):
            return
        self._geometry_refresh_queued = True
        QTimer.singleShot(0, self._refresh_geometry_viewer)

    def _geometry_preview_active(self):
        """Return whether the geometry tab should show unsent form values."""
        return self.sequence_source.currentIndex() in self.GENERATED_SOURCES and (
            self._sequence_generation_pending or self.program is None
        )

    def _planned_sequence_geometry(self):
        """Return the FOV and slices the current form values would generate.

        Returns None when the shown sequence is current, for sources without
        a form, and while the form holds an invalid axis combination.
        """
        if not self._geometry_preview_active():
            return None
        source_index = self.sequence_source.currentIndex()
        try:
            parameters = self._sequence_geometry_parameters(source_index)
        except ValueError:
            return None
        name = self.sequence_source.currentText()
        if source_index in {self.SLICE_SELECTION_SOURCE, self.SLICE_FID_SOURCE}:
            return SequenceGeometry(
                frame=self._slice_axis_frame(parameters["slice_axis"]),
                slice_positions_m=(parameters["slice_offset_m"],),
                slice_thickness_m=parameters["slice_thickness_m"],
                name=name,
            )
        frame = resolve_encoding_frame(parameters["encoding_axes"]).matrix
        if source_index == self.PRESS_SOURCE:
            # The voxel is the in-plane FOV of a 1x1 grid on its partition slab.
            read, phase, partition = parameters["voxel_size_m"]
            read_offset, phase_offset, slice_offset = parameters["voxel_offset_m"]
            return SequenceGeometry(
                frame=frame,
                fov_m=(read, phase),
                matrix=(1, 1),
                slice_positions_m=(slice_offset,),
                slice_thickness_m=partition,
                name=name,
                in_plane_center_m=(read_offset, phase_offset),
            )
        if source_index == self.RADIAL_ME_BSSFP_SOURCE:
            samples = parameters["base_resolution"] * parameters["readout_oversampling"]
            return SequenceGeometry(
                frame=frame,
                fov_m=(parameters["fov_m"],) * 3,
                matrix=(samples,) * 3,
                name=name,
                in_plane_center_m=(
                    parameters["read_offset_m"],
                    parameters["phase_offset_m"],
                ),
            )
        thickness = parameters.get("slice_thickness_m")
        positions = ()
        if thickness is not None:
            positions = tuple(
                slice_package_positions(
                    parameters.get("n_slices", 1),
                    thickness,
                    parameters.get("slice_gap_m", 0.0),
                    parameters["slice_offset_m"],
                )
            )
        return SequenceGeometry(
            frame=frame,
            fov_m=tuple(parameters["fov_m"]),
            matrix=tuple(parameters["matrix"]),
            slice_positions_m=positions,
            slice_thickness_m=thickness,
            name=name,
            in_plane_center_m=(
                parameters.get("read_offset_m", 0.0),
                parameters.get("phase_offset_m", 0.0),
            ),
        )

    @staticmethod
    def _slice_axis_frame(axis_code):
        """Return a frame whose third column is the given slice normal."""
        normal = _axis_vector(str(axis_code), "slice axis")
        axis = int(np.flatnonzero(np.abs(normal) > 0.5)[0])
        in_plane = [index for index in range(3) if index != axis]
        return np.column_stack(
            (np.eye(3)[:, in_plane[0]], np.eye(3)[:, in_plane[1]], normal)
        )

    def current_sequence_geometry(self):
        """Return the geometry the Geometry tab places.

        While form values wait for generation these are the planned FOV and
        slices, otherwise those of the shown sequence.
        """
        planned = self._planned_sequence_geometry()
        return planned if planned is not None else self._sequence_geometry()

    def _sequence_geometry(self):
        """Return the encoded FOV and slices of the shown sequence."""
        if self.program is None:
            return None
        definitions = dict(self.program.metadata.get("definitions", {}))
        name = str(definitions.get("Name", self.sequence_source.currentText()))
        grid = self._sequence_spatial_grid_for_resolution_warning()
        if grid is not None:
            matrix, fov_m, frame = grid
            return sequence_geometry_from_definitions(
                definitions, frame.matrix, fov_m=fov_m, matrix=matrix, name=name
            )
        normalized = {str(key).lower(): value for key, value in definitions.items()}
        frame_matrix = np.eye(3)
        axis_code = normalized.get("slicegradientaxis")
        if axis_code is not None:
            try:
                frame_matrix = self._slice_axis_frame(axis_code)
            except ValueError:
                pass
        else:
            try:
                frame_matrix = EncodingFrame.from_definitions(definitions).matrix
            except (TypeError, ValueError):
                pass
        return sequence_geometry_from_definitions(definitions, frame_matrix, name=name)

    def _geometry_viewer_object(self):
        """Return the object shown in the geometry tab and its label."""
        source_index = self.object_source.currentIndex()
        if source_index == 2:
            return None, "Spin probe (no spatial object)"
        if source_index == 1:
            n = self.matrix_size.value()
            nz = self.z_matrix_size.value()
            fov = self.fov_mm.value() / 1000.0
            fov_z = self.fov_z_mm.value() / 1000.0
            if self.object_type.currentIndex() == 1:
                mask = np.ones((n, n, nz), dtype=bool)
            else:
                coordinate = (np.arange(n) + 0.5) / n - 0.5
                coordinate_z = (np.arange(nz) + 0.5) / nz - 0.5
                x, y, z = np.meshgrid(
                    coordinate, coordinate, coordinate_z, indexing="ij"
                )
                mask = x * x + y * y + z * z <= 0.4**2
            quick_object = SimpleNamespace(
                shape=(n, n, nz), fov=(fov, fov, fov_z), mask=mask, pd_map=None
            )
            return (
                quick_object,
                f"Built-in quick object: {self.object_type.currentText()}",
            )
        phantom = self._selected_designed_phantom()
        if phantom is None:
            return None, "No phantom selected"
        label = str(phantom.name)
        if is_default_phantom(phantom):
            label += " — automatic default (Phantom tab is empty)"
        return phantom, label

    def _refresh_geometry_viewer(self):
        self._geometry_refresh_queued = False
        full = self._geometry_viewer_stale
        if not full and not self._geometry_overlays_stale:
            return
        self._geometry_viewer_stale = False
        self._geometry_overlays_stale = False
        # While parameters wait for generation, the views follow the form and
        # keep the last generated placement as a dotted reference.
        generated = self._sequence_geometry()
        sequence = self._planned_sequence_geometry()
        self._update_geometry_stale_notice(previewing=sequence is not None)
        if sequence is None:
            sequence, generated = generated, None
        adjustable = tuple(
            self._geometry_offset_spins(self.sequence_source.currentIndex())
        )
        if not full:
            self.geometry_viewer.set_sequence_geometry(
                sequence, generated_sequence=generated, adjustable_offsets=adjustable
            )
            return
        phantom, label = self._geometry_viewer_object()
        probe_position = None
        if self.object_source.currentIndex() == 2:
            probe_position = tuple(
                spin.value() / 1000.0
                for spin in (
                    self.probe_position_x_mm,
                    self.probe_position_y_mm,
                    self.probe_position_z_mm,
                )
            )
        self.geometry_viewer.update_geometry(
            phantom,
            sequence,
            object_label=label,
            probe_position_m=probe_position,
            generated_sequence=generated,
            adjustable_offsets=adjustable,
        )

    def _sequence_plot_range_changed(self, _view_box, x_range):
        if self._syncing_sequence_plot_ranges or x_range is None or len(x_range) != 2:
            return
        # ViewBox.setXLink aligns pixels, which gives different time ranges when
        # the RF phase axis makes one plot narrower. Share the actual range so
        # both previews show exactly the same repetition, also after resizing.
        self._syncing_sequence_plot_ranges = True
        try:
            for other_plot in (
                self.rf_plot,
                self.gradient_plot,
                self.gradient_load_plot,
            ):
                if other_plot.getViewBox() is not _view_box:
                    other_plot.setXRange(*x_range, padding=0)
        finally:
            self._syncing_sequence_plot_ranges = False
        if self.program is None:
            return
        start_s = max(0.0, float(x_range[0]) / 1000.0)
        end_s = min(float(self.program.duration_s), float(x_range[1]) / 1000.0)
        if end_s <= start_s:
            return
        self._sequence_plot_pending_window_s = (start_s, end_s)
        self.sequence_plot_refresh_timer.start()

    def _refresh_sequence_overviews(self):
        if self.program is None:
            return
        duration_s = max(float(self.program.duration_s), 1e-9)
        rf_scale, gradient_scale, *_labels = self._waveform_scales()
        rf_x, rf_y = _event_step_plot_data(
            self.program.rf_events,
            samples_attribute="samples_hz",
            start_s=0.0,
            end_s=duration_s,
            scale=rf_scale,
            magnitude=True,
            max_vertices=1800,
        )
        self.rf_overview.set_waveforms([(rf_x, rf_y, "m")], duration_s * 1000.0)
        gradients = self.program.gradient_events
        waveforms = []
        for axis, color in zip("xyz", ("r", "g", "b")):
            x, y = _event_step_plot_data(
                tuple(event for event in gradients if event.axis == axis),
                samples_attribute="samples_hz_per_m",
                start_s=0.0,
                end_s=duration_s,
                scale=gradient_scale,
                max_vertices=1800,
            )
            waveforms.append((x, y, color))
        self.gradient_overview.set_waveforms(waveforms, duration_s * 1000.0)

    def _refresh_pending_sequence_plot(self):
        if self._sequence_plot_pending_window_s is None:
            return
        start_s, end_s = self._sequence_plot_pending_window_s
        self._sequence_plot_pending_window_s = None
        self._refresh_sequence_waveforms(start_s, end_s)

    def _refresh_sequence_waveforms(self, start_s, end_s):
        if self.program is None or self._rf_waveform_item is None:
            return
        window = (float(start_s), float(end_s))
        if self._sequence_plot_window_s is not None and np.allclose(
            window, self._sequence_plot_window_s, rtol=0.0, atol=1e-12
        ):
            return
        self._sequence_plot_window_s = window
        rf_scale, gradient_scale, *_labels = self._waveform_scales()
        rf_x, rf_y = _event_step_plot_data(
            self.program.rf_events,
            samples_attribute="samples_hz",
            start_s=window[0],
            end_s=window[1],
            scale=rf_scale,
            magnitude=True,
        )
        self._rf_waveform_item.setData(rf_x, rf_y, connect="finite")
        phase_x, phase_y = _rf_phase_plot_data(
            self.program.rf_events,
            start_s=window[0],
            end_s=window[1],
        )
        self._rf_phase_item.setData(phase_x, phase_y, connect="finite")
        gradients = self.program.gradient_events
        for axis in "xyz":
            events = tuple(event for event in gradients if event.axis == axis)
            grad_x, grad_y = _event_step_plot_data(
                events,
                samples_attribute="samples_hz_per_m",
                start_s=window[0],
                end_s=window[1],
                scale=gradient_scale,
            )
            self._gradient_waveform_items[axis].setData(
                grad_x, grad_y, connect="finite"
            )
        self._refresh_gradient_load_plot()
        self._refresh_sequence_timing_markers()

    def _gradient_load_estimate(self):
        """Return the cached gradient load of the shown program, if any."""
        if self.program is None:
            return None
        nucleus = self._waveform_nucleus()
        gamma_hz_per_t = float(NUCLEUS_GAMMA_HZ_PER_T[nucleus])
        max_gradient_mtm = float(self.scanner_parameters.max_grad_mtm)
        max_slew_tms = float(self.scanner_parameters.max_slew_tms)
        key = (id(self.program), gamma_hz_per_t, max_gradient_mtm, max_slew_tms)
        if self._gradient_load_cache is not None:
            cached_key, cached_program, estimate = self._gradient_load_cache
            if cached_key == key and cached_program is self.program:
                return estimate
        try:
            estimate = GradientLoadEstimate(
                self.program.gradient_events,
                duration_s=float(self.program.duration_s),
                max_gradient_hz_per_m=max_gradient_mtm * 1e-3 * gamma_hz_per_t,
                max_slew_hz_per_m_s=max_slew_tms * gamma_hz_per_t,
            )
        except ValueError:
            estimate = None
        self._gradient_load_cache = (key, self.program, estimate)
        return estimate

    def _reset_gradient_load_plot(self):
        plot = self.gradient_load_plot
        plot.clear()
        limit_line = pg.InfiniteLine(
            pos=100.0,
            angle=0,
            movable=False,
            pen=pg.mkPen("#e53935", width=1.25, style=Qt.DashLine),
            label="100 %",
            labelOpts={"position": 0.02, "color": "#e53935"},
        )
        limit_line.setZValue(-50)
        plot.addItem(limit_line, ignoreBounds=True)
        self._gradient_load_items = {
            "amplitude": plot.plot(
                np.zeros(1),
                np.zeros(0),
                stepMode="center",
                pen=pg.mkPen("#43a047", width=1.25),
                name="Amplitude",
            ),
            "slew": plot.plot(
                np.zeros(1),
                np.zeros(0),
                stepMode="center",
                pen=pg.mkPen("#fb8c00", width=1.25),
                name="Slew rate",
            ),
        }
        self._update_gradient_load_summary()

    def _refresh_gradient_load_plot(self):
        items = getattr(self, "_gradient_load_items", None)
        window = self._sequence_plot_window_s
        if not items or window is None or not self.gradient_load_toggle.isChecked():
            return
        estimate = self._gradient_load_estimate()
        if estimate is None:
            for item in items.values():
                item.setData(np.zeros(1), np.zeros(0), stepMode="center")
            return
        # One bin per few pixels keeps short ramps visible without drawing
        # every raster cell of a long acquisition.
        width_px = max(int(self.gradient_load_plot.width()), 400)
        edges, amplitude, slew = estimate.binned(
            window[0], window[1], min(2000, width_px)
        )
        edges_ms = edges * 1000.0
        items["amplitude"].setData(edges_ms, 100.0 * amplitude, stepMode="center")
        items["slew"].setData(edges_ms, 100.0 * slew, stepMode="center")
        peak = max(
            100.0,
            float(np.max(amplitude, initial=0.0)) * 100.0,
            float(np.max(slew, initial=0.0)) * 100.0,
        )
        self.gradient_load_plot.setYRange(0.0, 1.05 * peak, padding=0)

    def _update_gradient_load_summary(self):
        estimate = self._gradient_load_estimate()
        if estimate is None:
            self.gradient_load_summary.setText("No gradient load available")
            return
        amplitude, amplitude_axis = estimate.peak_amplitude()
        slew, slew_axis = estimate.peak_slew()
        rms, rms_axis = estimate.rms_amplitude()

        def describe(value, axis):
            return f"{100.0 * value:.1f} %" + (f" (G{axis})" if axis else "")

        limits = (
            f"{float(self.scanner_parameters.max_grad_mtm):.4g} mT/m, "
            f"{float(self.scanner_parameters.max_slew_tms):.4g} T/m/s"
        )
        text = (
            f"Peak amplitude {describe(amplitude, amplitude_axis)} · "
            f"peak slew {describe(slew, slew_axis)} · "
            f"RMS amplitude {describe(rms, rms_axis)} · limits {limits} "
            f"({self._waveform_nucleus()})"
        )
        self.gradient_load_summary.setText(text)
        over_limit = amplitude > 1.0 + 1e-6 or slew > 1.0 + 1e-6
        set_tone(self.gradient_load_summary, "error" if over_limit else "muted")

    def _gradient_load_toggled(self, visible):
        for widget in (
            self.gradient_load_plot,
            self.gradient_load_warning,
            self.gradient_load_summary,
        ):
            widget.setVisible(bool(visible))
        if visible:
            self._refresh_gradient_load_plot()

    def _build_phantom(self):
        source_index = self.object_source.currentIndex()
        self._run_motion_phantom = None
        if source_index == 0:
            designed = self._parameter_loop_phantom
            if designed is None:
                designed = self._selected_designed_phantom()
            if designed is None:
                raise ValueError(self.NO_PHANTOM_MESSAGE)
            self.phantom = designed
            if isinstance(self.phantom, (SpectralPhantom, DynamicSpectralPhantom)):
                rebase_phantom_polarization(
                    self.phantom,
                    field_strength_t=self.field_strength_t.value(),
                    nucleus=self.nucleus.currentText(),
                )
                self.phantom.field_strength = self.field_strength_t.value()
                self.phantom.nucleus = self.nucleus.currentText()
                self.phantom.metadata["sequence_reference_ppm"] = (
                    self.sequence_reference_ppm.value()
                )
                design_metadata = self.phantom.metadata.get("phantom_design")
                if isinstance(design_metadata, dict):
                    design_metadata["field_strength_t"] = self.field_strength_t.value()
                    design_metadata["nucleus"] = self.nucleus.currentText()
            else:
                # Conventional phantoms store their frequency maps in Hz, but
                # the selected scanner field and nucleus still belong in the
                # run metadata and all exported result formats.
                self.phantom.metadata["field_strength_t"] = (
                    self.field_strength_t.value()
                )
                self.phantom.metadata["field_strength"] = self.field_strength_t.value()
                self.phantom.metadata["nucleus"] = self.nucleus.currentText()
            return
        if source_index == 2:
            raise ValueError(
                "Spin probe mode does not create a simulation phantom. "
                "Use Run spectral probe or Run geometry probe instead."
            )
        self.phantom = self._built_in_phantom()

    def _built_in_phantom(self):
        n = self.matrix_size.value()
        nz = self.z_matrix_size.value()
        shape = (n, n, nz)
        fov = self.fov_mm.value() / 1000.0
        fov_z = self.fov_z_mm.value() / 1000.0
        t1 = self.t1_ms.value() / 1000.0
        t2 = self.t2_ms.value() / 1000.0
        pd = self.pd.value()
        if self.object_type.currentIndex() == 1:
            mask = np.ones(shape, dtype=bool)
        else:
            coordinate = (np.arange(n) + 0.5) / n - 0.5
            coordinate_z = (np.arange(nz) + 0.5) / nz - 0.5
            x, y, z = np.meshgrid(coordinate, coordinate, coordinate_z, indexing="ij")
            mask = x * x + y * y + z * z <= 0.4**2
        return Phantom(
            shape=shape,
            fov=(fov, fov, fov_z),
            t1_map=np.where(mask, t1, 0.0),
            t2_map=np.where(mask, t2, 0.0),
            pd_map=np.where(mask, pd, 0.0),
            b0_map=np.where(
                mask,
                ppm_to_hz(
                    self.b0_ppm.value(),
                    self.field_strength_t.value(),
                    self.nucleus.currentText(),
                ),
                0.0,
            ),
            chemical_shift_map=np.where(
                mask,
                ppm_to_hz(
                    self.chemical_ppm.value(),
                    self.field_strength_t.value(),
                    self.nucleus.currentText(),
                ),
                0.0,
            ),
            mask=mask,
            name="Sequence simulation object",
            metadata={
                "field_strength_t": self.field_strength_t.value(),
                "nucleus": self.nucleus.currentText(),
                "b0_inhomogeneity_ppm": self.b0_ppm.value(),
                "chemical_shift_ppm": self.chemical_ppm.value(),
            },
        )

    def receiver_budget_context(self):
        """Object, sequence and last result for the receiver SNR budget.

        Reads the selected object without the run-time metadata updates of
        ``_build_phantom``.
        """
        source_index = self.object_source.currentIndex()
        if source_index == 0:
            phantom = self._selected_designed_phantom()
        elif source_index == 1:
            phantom = self._built_in_phantom()
        else:
            phantom = None
        return {
            "phantom": phantom,
            "signal_weighting": self._signal_weighting_mode(phantom),
            "program": self.program,
            "grid": self._sequence_spatial_grid_for_resolution_warning(),
            "result": self.result,
            "nucleus": self.nucleus.currentText(),
            "field_strength_t": self.field_strength_t.value(),
            "signal_unit": self.signal_unit,
        }

    def _checkpoint_seconds(self):
        text = self.checkpoints.text().strip()
        values = (
            [float(value.strip()) / 1000.0 for value in text.split(",")] if text else []
        )
        if self.program is not None:
            definitions = self.program.metadata.get("definitions", {})
            values.extend(
                np.asarray(
                    definitions.get("MagnetizationCheckpointTimes", ()), dtype=float
                ).reshape(-1)
            )
        return tuple(np.unique(values))

    def _animation_request(self):
        """Return resolution, memory-bounded frame limit, and status text."""
        if (
            not self.animation_enabled.isChecked()
            or self.phantom is None
            or self.program is None
        ):
            return None, 0, ""
        resolution_s = float(self.animation_time_resolution_ms.value()) * 1e-3
        duration_s = float(self.program.duration_s)
        complete_steps = int(np.floor(duration_s / resolution_s))
        last_regular_s = complete_steps * resolution_s
        endpoint_tolerance = max(1e-14, duration_s * 1e-12)
        requested = complete_steps + 1
        if abs(last_regular_s - duration_s) > endpoint_tolerance:
            requested += 1
        requested = max(2, requested)
        # The replay stores checkpoints in float32 before applying the selected
        # final animation dtype. Account for both the replay's overlapping state
        # arrays and the final combined/pool animation arrays.
        state_sets = 2
        stored_state_sets = 1
        if isinstance(self.phantom, DynamicSpectralPhantom):
            # Two pool states plus their combined spatial state coexist when
            # the dynamic result is assembled.
            state_sets = 3
            stored_state_sets = 3
        elif isinstance(self.phantom, SpectralPhantom):
            state_sets = max(2, 2 * int(self.phantom.n_species) + 3)
            stored_state_sets = 1 + int(self.phantom.n_species)
        storage_itemsize = np.dtype(self.animation_storage_dtype.currentText()).itemsize
        bytes_per_frame = max(
            1,
            int(self.phantom.nvoxels)
            * 3
            * (4 * state_sets + storage_itemsize * stored_state_sets),
        )
        temporary_budget_bytes = self.animation_memory_budget_bytes
        permitted = int(temporary_budget_bytes // bytes_per_frame)
        if permitted < 2:
            return (
                None,
                0,
                (
                    "3D animation disabled for this object because even two "
                    "temporary checkpoint states would exceed the 512 MiB "
                    "animation budget."
                ),
            )
        actual = min(requested, int(permitted))
        note = ""
        if actual < requested:
            effective_resolution_ms = duration_s * 1000.0 / max(1, actual - 1)
            note = (
                f"3D animation limited to {actual} states for this object "
                f"(effective time resolution about {effective_resolution_ms:.4g} "
                f"ms; {requested} requested) to bound temporary checkpoint RAM "
                f"({temporary_budget_bytes / 1024**2:.0f} MiB limit)."
            )
        return resolution_s, actual, note

    def _probe_hz_per_ppm(self):
        return float(
            ppm_to_hz(
                1.0,
                self.field_strength_t.value(),
                self.nucleus.currentText(),
            )
        )

    def _probe_frequency_unit_changed(self, unit):
        unit = str(unit)
        previous = getattr(self, "_probe_frequency_unit", unit)
        if unit == previous:
            return
        factor = self._probe_hz_per_ppm()
        conversion = 1.0 / factor if previous == "Hz" and unit == "ppm" else factor
        widgets = (self.probe_ppm_min, self.probe_ppm_max, self.probe_frequency_ppm)
        for spin in widgets:
            spin.blockSignals(True)
            spin.setValue(float(spin.value()) * conversion)
            spin.setSuffix(f" {unit}")
            spin.blockSignals(False)
        self._probe_frequency_unit = unit

    def _apply_probe_defaults_from_program(self):
        if (
            self._probe_frequency_defaults_initialized
            or self.program is None
            or not self.program.rf_events
        ):
            return
        # Use a stable, symmetric default that is immediately comparable
        # across sequences. Users can still narrow or expand it afterwards.
        self.probe_frequency_units.setCurrentText("Hz")
        self.probe_ppm_min.setValue(-2500.0)
        self.probe_ppm_max.setValue(2500.0)
        self._probe_frequency_defaults_initialized = True

    def _probe_frequency_axis_hz(self):
        points = int(self.probe_points.value())
        frequency_min = float(self.probe_ppm_min.value())
        frequency_max = float(self.probe_ppm_max.value())
        if frequency_min >= frequency_max:
            raise ValueError("probe frequency min must be smaller than max")
        display_axis = np.linspace(frequency_min, frequency_max, points)
        if self.probe_frequency_units.currentText() == "Hz":
            hz_axis = display_axis
        else:
            hz_axis = ppm_to_hz(
                display_axis,
                self.field_strength_t.value(),
                self.nucleus.currentText(),
            )
        return display_axis, np.asarray(hz_axis, dtype=float)

    def _probe_single_frequency_axis_hz(self):
        display_axis = np.asarray(
            [float(self.probe_frequency_ppm.value())], dtype=float
        )
        if self.probe_frequency_units.currentText() == "Hz":
            hz_axis = display_axis
        else:
            hz_axis = ppm_to_hz(
                display_axis,
                self.field_strength_t.value(),
                self.nucleus.currentText(),
            )
        return display_axis, np.asarray(hz_axis, dtype=float)

    def _probe_checkpoints_s(self):
        if self.program is None:
            raise ValueError("Choose or load a sequence first")
        if self.probe_time_sampling.currentIndex() == 0:
            checkpoints = [0.0]
            checkpoints.extend(event.end_s for event in self.program.rf_events)
            definitions = dict(self.program.metadata.get("definitions", {}))
            spoiler_times = definitions.get(
                "EndImageSpoilerEndTimes",
                definitions.get("SpoilerEndTimes", ()),
            )
            try:
                checkpoints.extend(np.asarray(spoiler_times, dtype=float).reshape(-1))
            except (TypeError, ValueError):
                pass
            checkpoints.append(float(self.program.duration_s))
            return np.unique(
                np.clip(
                    np.asarray(checkpoints, dtype=float), 0.0, self.program.duration_s
                )
            )
        return np.linspace(
            0.0,
            float(self.program.duration_s),
            int(self.probe_time_points.value()),
        )

    def _probe_position_m(self):
        return np.asarray(
            [
                [
                    self.probe_position_x_mm.value() / 1000.0,
                    self.probe_position_y_mm.value() / 1000.0,
                    self.probe_position_z_mm.value() / 1000.0,
                ]
            ],
            dtype=float,
        )

    def _probe_geometry_positions_m(self):
        if self.phantom is None:
            raise ValueError(
                "Choose or build a phantom before running a geometry probe"
            )
        positions = np.asarray(getattr(self.phantom, "positions", ()), dtype=float)
        if positions.ndim != 2 or positions.shape[1] != 3 or positions.shape[0] == 0:
            raise ValueError("current phantom does not expose 3D spin positions")
        mask = np.asarray(
            getattr(self.phantom, "mask", np.ones(positions.shape[0], dtype=bool)),
            dtype=bool,
        ).ravel()
        if mask.size == positions.shape[0]:
            positions = positions[mask]
        if positions.shape[0] == 0:
            raise ValueError("current phantom contains no active spin positions")
        max_positions = int(self.probe_max_positions.value())
        if positions.shape[0] > max_positions:
            indices = np.linspace(0, positions.shape[0] - 1, max_positions, dtype=int)
            positions = positions[indices]
        return positions

    def _apply_probe_defaults_from_phantom(self, phantom):
        if not isinstance(phantom, (SpectralPhantom, DynamicSpectralPhantom)):
            return
        half_bandwidth = float(phantom.spectral_bandwidth_ppm) / 2.0
        if np.isfinite(half_bandwidth) and half_bandwidth > 0:
            window_center = float(
                getattr(
                    phantom,
                    "spectral_window_center_ppm",
                    phantom.spectral_reference_ppm,
                )
            )
            relative_center = window_center - self.sequence_reference_ppm.value()
            frequency_min = relative_center - half_bandwidth
            frequency_max = relative_center + half_bandwidth
            if self.probe_frequency_units.currentText() == "Hz":
                factor = self._probe_hz_per_ppm()
                frequency_min *= factor
                frequency_max *= factor
            self.probe_ppm_min.setValue(frequency_min)
            self.probe_ppm_max.setValue(frequency_max)
        points = int(getattr(phantom, "spectral_points", self.probe_points.value()))
        if self.probe_points.minimum() <= points <= self.probe_points.maximum():
            self.probe_points.setValue(points)

    def _psf_analysis_token(self):
        return (self._sequence_revision, id(self.program))

    def _psf_analysis_context(self):
        """Return the current sequence for the PSF Analysis tab.

        Raises ``ValueError`` with a message for the user instead of opening
        dialogs, because the tab shows it next to its Compute button.
        """
        if self.sequence_source.currentIndex() in self.CONFIGURABLE_SOURCES:
            if not self._ensure_current_generated_sequence():
                raise ValueError(
                    self._generation_error
                    or "Generate a valid sequence before computing the PSF."
                )
        if self.program is None:
            raise ValueError(
                "Choose or load a sequence in Sequence Mode, or click Generate "
                "sequence first."
            )
        if self.worker is not None and self.worker.isRunning():
            raise ValueError("Wait for the sequence simulation to finish.")
        if self.probe_worker is not None and self.probe_worker.isRunning():
            raise ValueError("Wait for the spin probe to finish.")
        # A separate simulator keeps the PSF thread from racing a later
        # sequence simulation over shared state such as last_result.
        simulator = BlochSimulator(
            use_parallel=True,
            num_threads=self.simulator.num_threads,
            sequence_kernel=self.simulator.sequence_kernel,
            dynamic_sequence_kernel=self.simulator.dynamic_sequence_kernel,
        )
        return PSFAnalysisContext(
            program=self.program,
            simulator=simulator,
            simulation_timestep_s=self.simulation_timestep_us.value() * 1e-6,
            title=self.sequence_source.currentText(),
            token=self._psf_analysis_token(),
        )

    def _analysis_link_activated(self, link):
        if link == "kspace":
            self.kspace_requested.emit()
        else:
            self.psf_analysis_requested.emit()

    def _explorer_gradient_error(self, result):
        """Δk per ADC sample of ``result`` for the k-space tab's imperfections.

        Uses the current sequence, which must have the result's ADC stream.
        """
        imperfections = self.kspace_trajectory_view.imperfections()
        if imperfections.is_ideal:
            raise ValueError("No gradient imperfections are set in the k-space tab")
        program = self.program
        if program is None:
            raise ValueError("No sequence is loaded to compute gradient errors")
        key = (id(program), repr(imperfections.to_dict()))
        cached = getattr(self, "_explorer_gradient_error_cache", None)
        if cached is None or cached[0] != key:
            from ..sequence.kspace_trajectory import gradient_error

            cached = (key, gradient_error(program, imperfections))
            self._explorer_gradient_error_cache = cached
        delta = cached[1]
        samples = np.asarray(result.adc_times_s).size
        if delta.shape[0] != samples:
            raise ValueError(
                f"The current sequence has {delta.shape[0]} ADC samples, the "
                f"result {samples}"
            )
        return delta

    def _kspace_context(self):
        """Return the current sequence for the k-Space tab.

        Raises ``ValueError`` with a message for the user, shown next to the
        tab's Recalculate button.
        """
        if self.sequence_source.currentIndex() in self.CONFIGURABLE_SOURCES:
            if not self._ensure_current_generated_sequence():
                raise ValueError(
                    self._generation_error
                    or "Generate a valid sequence to see its trajectory."
                )
        if self.program is None:
            raise ValueError(
                "Choose or load a sequence in Sequence Mode, or click Generate "
                "sequence first."
            )
        return KSpaceContext(
            program=self.program,
            title=self.sequence_source.currentText(),
            token=self._psf_analysis_token(),
            nucleus=self.nucleus.currentText(),
            field_strength_t=float(self.field_strength_t.value()),
        )

    def _can_start_probe(self):
        if self.sequence_source.currentIndex() in self.CONFIGURABLE_SOURCES:
            if not self._ensure_current_generated_sequence():
                QMessageBox.warning(
                    self,
                    "Sequence generation failed",
                    self._generation_error
                    or "Generate a valid sequence before running a spin probe.",
                )
                return False
        if self.program is None:
            QMessageBox.warning(
                self,
                "No sequence",
                "Choose or load a sequence, or click Generate sequence first.",
            )
            return False
        if self.worker is not None and self.worker.isRunning():
            QMessageBox.warning(
                self,
                "Simulation running",
                "Wait for the sequence simulation to finish before running a probe.",
            )
            return False
        if self.probe_worker is not None and self.probe_worker.isRunning():
            QMessageBox.warning(
                self, "Probe running", "Cancel the current probe first."
            )
            return False
        return True

    def _select_probe_source_for_editing(self, mode):
        """Switch the source to the spin probe and show its settings."""
        self.object_source.setCurrentIndex(2)
        self._sequence_settings_shown_by_tab[self.views.currentIndex()] = True
        self._update_control_column_visibility()
        self.probe_status.setText(
            f"Spin probe selected. Adjust the settings, then click {mode} "
            "Probe to run it."
        )

        def reveal():
            # The probe settings sit at the end of the column.
            bar = self.controls_scroll.verticalScrollBar()
            bar.setValue(bar.maximum())
            self.controls_scroll.ensureWidgetVisible(self.probe_group, 0, 0)
            self.probe_points.setFocus(Qt.OtherFocusReason)

        QTimer.singleShot(0, reveal)

    def _run_spectral_probe(self):
        if self.object_source.currentIndex() != 2:
            self._select_probe_source_for_editing("Spectral")
            return False
        if not self._can_start_probe():
            return False
        try:
            display_axis, hz_axis = self._probe_frequency_axis_hz()
            checkpoints = self._probe_checkpoints_s()
            positions = self._probe_position_m()
        except Exception as exc:
            QMessageBox.critical(self, "Invalid spin probe", str(exc))
            return False
        self._start_probe(positions, hz_axis, display_axis, checkpoints, "spectral")
        return True

    def _run_geometry_probe(self):
        if self.object_source.currentIndex() != 2:
            self._select_probe_source_for_editing("Geometry")
            return False
        if not self._can_start_probe():
            return False
        try:
            if self.object_source.currentIndex() == 2:
                self.phantom = self._selected_designed_phantom()
                if self.phantom is None:
                    raise ValueError(
                        "Create or load a phantom in the Phantom tab before "
                        "running a geometry probe"
                    )
            display_axis, hz_axis = self._probe_single_frequency_axis_hz()
            checkpoints = self._probe_checkpoints_s()
            positions = self._probe_geometry_positions_m()
        except Exception as exc:
            QMessageBox.critical(self, "Invalid geometry probe", str(exc))
            return False
        self._start_probe(positions, hz_axis, display_axis, checkpoints, "geometry")
        return True

    def _start_probe(self, positions, hz_axis, display_axis, checkpoints, label):
        self._stop_probe_playback()
        self.probe_time_control.setEnabled(False)
        self.probe_time_control.set_time_range(None)
        self.probe_playback_mode.setEnabled(False)
        self.run_probe_button.setEnabled(False)
        self.run_geometry_probe_button.setEnabled(False)
        self.cancel_probe_button.setEnabled(True)
        self._mark_result_tab_ready(self.spin_probe_tab_index, False)
        self.probe_status.setText(f"Preparing {label} probe…")
        self.probe_result = None
        self.probe_empty_hint.setVisible(False)
        self._probe_sequence_revision = self._sequence_revision
        self._update_probe_stale_warning()
        self._probe_started_at = time.monotonic()
        self._probe_started_at_utc = datetime.now(timezone.utc)
        self._run_progress = RunProgressEstimator(self._probe_started_at)
        if self._parameter_loop_state is None:
            self._loop_progress = None
            self.loop_progress.hide()
        self.simulation_time_timer.start()
        self._update_run_progress_display()
        self.probe_worker = SequenceProbeThread(
            self.simulator,
            self.program,
            positions,
            hz_axis,
            checkpoints,
            self.probe_t1_ms.value() / 1000.0,
            self.probe_t2_ms.value() / 1000.0,
            initial_magnetization=(0.0, 0.0, self.probe_initial_mz.value()),
            simulation_timestep_s=self.simulation_timestep_us.value() * 1e-6,
            equilibrium_mz=self._probe_equilibrium_mz(),
            ideal_spoiling=self.probe_ideal_spoiling.isChecked(),
        )
        self.probe_worker.stage.connect(self._probe_status_update)
        self.probe_worker.progress.connect(self._probe_progress)
        self.probe_worker.result_ready.connect(
            lambda result, axis=display_axis, unit=self.probe_frequency_units.currentText(), mode=label: (
                self._probe_finished(result, axis, unit, mode)
            )
        )
        self.probe_worker.failed.connect(self._probe_failed)
        self.probe_worker.start()

    def _cancel_probe(self):
        if self.probe_worker is not None:
            self.probe_worker.request_cancel()
            self.probe_status.setText("Cancelling spin probe…")

    def _cancel_active_run(self):
        """Cancel whichever sequence or probe worker currently owns the run area."""
        if self._parameter_loop_state is not None:
            self._parameter_loop_state["cancel_requested"] = True
            if self._parameter_loop_save_worker is not None:
                self.cancel_button.setEnabled(False)
                self._status_update(
                    "Finishing the current file before stopping the loop…"
                )
                return
        if self._run_waiting_for_generation:
            # The generation goes on for the sequence preview; only the run
            # that waited for it is dropped.
            generation = self._sequence_generation
            if (
                generation is not None
                and self._run_after_generation in generation.continuations
            ):
                generation.continuations.remove(self._run_after_generation)
            self._run_after_generation(None)
            return
        probe_running = self.probe_worker is not None and self.probe_worker.isRunning()
        sequence_running = self.worker is not None and self.worker.isRunning()
        if probe_running:
            self._cancel_probe()
        if sequence_running:
            self._cancel()

    def _probe_progress(self, done, total):
        now = time.monotonic()
        if self._run_progress is None:
            self._run_progress = RunProgressEstimator(
                now if self._probe_started_at is None else self._probe_started_at
            )
        self._run_progress.report(done, total, now)
        self.probe_status.setText(f"Probe isochromats {done:,}/{total:,}")
        self._update_run_progress_display(now=now)

    def _probe_status_update(self, message):
        message = str(message)
        self.probe_status.setText(message)
        self._log_message(f"Sequence probe: {message}")

    def _probe_failed(self, message):
        self.cancel_probe_button.setEnabled(False)
        self._update_run_action_availability()
        self.probe_status.setText(message)
        self._update_probe_empty_hint()
        self._show_run_end(self._probe_started_at, False)
        cancelled = message == "Probe simulation cancelled"
        if self._parameter_loop_state is not None:
            self._finish_parameter_loop(
                cancelled=cancelled, error="" if cancelled else str(message)
            )
        if not cancelled:
            self._show_simulation_failure("Spin probe failed", message)

    def _probe_finished(self, result, frequency_axis, frequency_unit, mode=None):
        self._stop_probe_playback()
        self.probe_result = result
        finished_at = datetime.now(timezone.utc)
        if self._probe_started_at is not None:
            result.metadata.setdefault(
                "simulation_wall_time_s",
                max(0.0, time.monotonic() - self._probe_started_at),
            )
        self._show_run_end(
            self._probe_started_at,
            True,
            result.metadata.get("simulation_wall_time_s"),
        )
        result.metadata.setdefault(
            "simulation_finished_at_utc", finished_at.isoformat()
        )
        frequency_axis = np.asarray(frequency_axis, dtype=float)
        result.metadata["frequency_axis_unit"] = str(frequency_unit)
        result.metadata[f"frequency_offsets_{str(frequency_unit).lower()}"] = (
            frequency_axis
        )
        if mode is not None:
            result.metadata["ui_probe_mode"] = str(mode)
        loop_metadata = self._parameter_loop_metadata()
        if loop_metadata is not None:
            result.metadata["parameter_loop"] = loop_metadata
        self.cancel_probe_button.setEnabled(False)
        self._update_run_action_availability()
        self.probe_status.setText("Spin probe complete")
        self._mark_result_tab_ready(self.spin_probe_tab_index, True)
        self._update_probe_stale_warning()
        self._show_probe_result()
        self.export_button.setEnabled(True)
        save_to_disk = (
            loop_metadata is not None
            and self._parameter_loop_state["output_directory"] is not None
        )
        run = self._register_session_probe_run(
            result, mode=mode, retain=not save_to_disk
        )
        if save_to_disk and run is not None:
            self._save_parameter_loop_run(run)
        elif loop_metadata is not None:
            self._parameter_loop_iteration_finished()

    def _probe_session_run_label(self, run):
        number = list(self._probe_session_runs).index(run.run_id) + 1
        return run.display_name or f"Spin probe {number} · {run.phantom_name}"

    def add_probe_session_run(self, run, *, current=False):
        """List a retained spin probe in the Spin Probe tab's selector."""
        self._probe_session_runs[run.run_id] = run
        combo = self.probe_run_combo
        index = combo.findData(run.run_id)
        previous = combo.blockSignals(True)
        if index < 0:
            index = combo.count()
            combo.addItem(self._probe_session_run_label(run), run.run_id)
        else:
            combo.setItemText(index, self._probe_session_run_label(run))
        combo.setItemData(
            index, f"{run.sequence_name} · {run.phantom_name}", Qt.ToolTipRole
        )
        if current or self.probe_result is run.result:
            combo.setCurrentIndex(index)
        combo.blockSignals(previous)
        combo.setEnabled(True)
        combo.setPlaceholderText("Select a completed spin probe")
        self._update_probe_empty_hint()

    def remove_probe_session_run(self, run):
        """Drop a deleted run from the selector; True if it was the shown one."""
        if self._probe_session_runs.pop(run.run_id, None) is None:
            return False
        combo = self.probe_run_combo
        index = combo.findData(run.run_id)
        shown = self.probe_result is run.result
        previous = combo.blockSignals(True)
        if index >= 0:
            combo.removeItem(index)
        if shown:
            combo.setCurrentIndex(-1)
        combo.blockSignals(previous)
        combo.setEnabled(bool(self._probe_session_runs))
        if not self._probe_session_runs:
            combo.setPlaceholderText("Run a spin probe first")
        return shown

    def _probe_run_selected(self, *_):
        run = self._probe_session_runs.get(self.probe_run_combo.currentData())
        if run is None or run.result is self.probe_result:
            return
        if self.probe_worker is not None and self.probe_worker.isRunning():
            QMessageBox.warning(
                self,
                "Spin probe running",
                "Cancel or finish the current spin probe before switching runs.",
            )
            self._select_shown_probe_run()
            return
        self._stop_probe_playback()
        self.probe_result = run.result
        self._project_export_contexts["spin_probe"] = (run.state, run.result)
        # A run keeps the sequence revision it was simulated with, so the
        # stale warning still tells whether it matches the current setup.
        self._probe_sequence_revision = run.state.get("probe_sequence_revision")
        self._update_probe_stale_warning()
        self._show_probe_result()
        self.export_button.setEnabled(True)
        self.probe_status.setText(f"Showing {run.display_name or 'spin probe'}")

    def _select_shown_probe_run(self):
        combo = self.probe_run_combo
        run_id = next(
            (
                run_id
                for run_id, run in self._probe_session_runs.items()
                if run.result is self.probe_result
            ),
            None,
        )
        previous = combo.blockSignals(True)
        combo.setCurrentIndex(-1 if run_id is None else combo.findData(run_id))
        combo.blockSignals(previous)

    def _update_probe_empty_hint(self):
        running = self.probe_worker is not None and self.probe_worker.isRunning()
        empty = self.probe_result is None and not self._probe_session_runs
        self.probe_empty_hint.setVisible(empty and not running)
        self.probe_export_button.setEnabled(
            self.probe_result is not None or bool(self._probe_session_runs)
        )
        self.probe_export_selected_action.setEnabled(self.probe_result is not None)
        self.probe_export_all_action.setEnabled(bool(self._probe_session_runs))

    def _export_probe_results(self):
        """Save the shown spin probe as NetCDF plus a loader notebook."""
        result = self.probe_result
        if result is None:
            QMessageBox.warning(self, "No spin probe", "Run a spin probe first.")
            return
        mode = str(
            result.metadata.get("ui_probe_mode")
            or result.metadata.get("probe_type")
            or "spin"
        )
        timestamp = project_timestamp(result.metadata.get("simulation_finished_at_utc"))
        default = self._export_directory() / f"{mode}_probe_{timestamp}.nc"
        filename, _ = QFileDialog.getSaveFileName(
            self,
            "Export spin probe",
            str(default),
            "xarray NetCDF (*.nc);;NumPy archive (*.npz)",
        )
        if not filename:
            return
        path = Path(filename)
        if path.suffix.lower() not in (".nc", ".npz"):
            path = path.with_suffix(".nc")
        notebook_path = path.with_suffix(".ipynb")
        QApplication.setOverrideCursor(Qt.WaitCursor)
        try:
            result.save(path)
            write_probe_loader_notebook(
                path.parent,
                data_file=path.name,
                filename=notebook_path.name,
                overwrite=True,
            )
        except Exception as exc:
            QApplication.restoreOverrideCursor()
            QMessageBox.critical(self, "Export failed", str(exc))
            return
        QApplication.restoreOverrideCursor()
        self._log_message(f"Spin probe exported to {path}")
        QMessageBox.information(
            self,
            "Export complete",
            f"Exported to {path.parent}:\n  Spin probe: {path.name}\n"
            f"  Jupyter notebook: {notebook_path.name}",
        )

    def _export_all_probe_results(self):
        """Save every retained spin probe into one folder with one notebook."""
        runs = list(self._probe_session_runs.values())
        if not runs:
            QMessageBox.warning(self, "No spin probe", "Run a spin probe first.")
            return
        directory = QFileDialog.getExistingDirectory(
            self, "Export all spin probes to folder", str(self._export_directory())
        )
        if not directory:
            return
        directory = Path(directory)
        prefix = f"spin_probes_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        written = []
        QApplication.setOverrideCursor(Qt.WaitCursor)
        try:
            for number, run in enumerate(runs, start=1):
                label = re.sub(
                    r"[^A-Za-z0-9.+-]+", "_", self._probe_session_run_label(run)
                ).strip("_")
                path = directory / f"{prefix}_{number:03d}_{label[:60]}.nc"
                run.result.save(path)
                written.append(path)
            notebook = write_probe_loader_notebook(directory)
        except Exception as exc:
            QApplication.restoreOverrideCursor()
            QMessageBox.critical(self, "Export failed", str(exc))
            return
        QApplication.restoreOverrideCursor()
        self._log_message(f"{len(written)} spin probes exported to {directory}")
        QMessageBox.information(
            self,
            "Export complete",
            f"Exported {len(written)} spin probes to {directory}\n"
            f"Jupyter notebook: {notebook.name}",
        )

    def _show_probe_result(self):
        result = self.probe_result
        self._update_probe_empty_hint()
        if result is None or result.time_s.size == 0:
            return
        previous_result = self.probe_spectrum_viewer.result
        previous_time_s = None
        if previous_result is not None and previous_result.time_s.size:
            previous_index = int(
                np.clip(
                    self.probe_spectrum_viewer.time_index,
                    0,
                    previous_result.time_s.size - 1,
                )
            )
            previous_time_s = float(previous_result.time_s[previous_index])
        time_ms = result.time_s * 1000.0
        probe_type = str(result.metadata.get("probe_type", "grid"))
        if probe_type == "spectral":
            info = (
                f"Spectral probe: {result.frequency_offsets_hz.size} frequencies, "
                f"{result.time_s.size} time samples, "
                f"{self.field_strength_t.value():.4g} T {self.nucleus.currentText()}"
            )
        elif probe_type == "geometry":
            info = (
                f"Geometry probe: {result.positions_m.shape[0]} positions, "
                f"{result.time_s.size} time samples, "
                f"frequency {result.frequency_offsets_hz[0]:.5g} Hz"
            )
        else:
            info = (
                f"Spin probe grid: {result.positions_m.shape[0]} positions, "
                f"{result.frequency_offsets_hz.size} frequencies, "
                f"{result.time_s.size} time samples"
            )
        self.probe_info.setText(info)
        self.probe_spectrum_viewer.set_result(result)
        self.probe_spatial_viewer.set_result(result)
        self.probe_magnetization_viewer.last_positions = result.positions_m
        self.probe_magnetization_viewer.last_frequencies = result.frequency_offsets_hz
        self.probe_magnetization_viewer.set_selector_limits(
            result.positions_m.shape[0],
            result.frequency_offsets_hz.size,
            disable=False,
        )
        mean = result.magnetization.mean(axis=(1, 2))
        self.probe_magnetization_viewer.set_length_scale(
            max(1e-9, float(np.nanmax(np.linalg.norm(result.magnetization, axis=-1))))
        )
        self.probe_magnetization_viewer.set_preview_data(
            time_ms,
            mean[:, 0],
            mean[:, 1],
            mean[:, 2],
        )
        has_complete_timeline = (
            result.metadata.get("stored_timeline") != "configured_checkpoints"
        )
        model = self.probe_playback_mode.model()
        for index in (1, 2):
            item = model.item(index) if hasattr(model, "item") else None
            if item is not None:
                item.setEnabled(has_complete_timeline)
        if not has_complete_timeline:
            self.probe_playback_mode.setCurrentIndex(0)
            self.probe_playback_mode.setToolTip(
                "This memory-efficient probe stores only the configured checkpoints."
            )
        else:
            self.probe_playback_mode.setToolTip(
                "Use the configured checkpoint view, skip directly between ADC "
                "samples, or inspect every stored simulation state."
            )
        self.probe_playback_mode.setEnabled(True)
        if previous_time_s is None:
            self._configure_probe_playback_mode()
            initial_index = 1 if self._probe_playback_indices.size > 1 else 0
            self._set_probe_time_index(initial_index)
        else:
            nearest_result_index = int(
                np.argmin(np.abs(np.asarray(result.time_s) - previous_time_s))
            )
            self._configure_probe_playback_mode(nearest_result_index)

    @staticmethod
    def _matching_probe_time_indices(result_times_s, selected_times_s):
        result_times = np.asarray(result_times_s, dtype=float)
        selected_times = np.asarray(selected_times_s, dtype=float).reshape(-1)
        if result_times.size == 0 or selected_times.size == 0:
            return np.zeros(0, dtype=np.int64)
        right = np.searchsorted(result_times, selected_times, side="left")
        right = np.clip(right, 0, result_times.size - 1)
        left = np.maximum(right - 1, 0)
        choose_left = np.abs(selected_times - result_times[left]) < np.abs(
            result_times[right] - selected_times
        )
        indices = np.where(choose_left, left, right)
        return np.unique(indices.astype(np.int64, copy=False))

    def _configured_probe_playback_indices(self):
        result = self.probe_result
        if result is None:
            return np.zeros(0, dtype=np.int64)
        configured_times = result.metadata.get("configured_playback_times_s")
        if configured_times is None:
            return np.arange(result.time_s.size, dtype=np.int64)
        return self._matching_probe_time_indices(result.time_s, configured_times)

    def _adc_probe_playback_indices(self):
        result = self.probe_result
        if result is None:
            return np.zeros(0, dtype=np.int64)
        return self._matching_probe_time_indices(
            result.time_s,
            result.metadata.get("adc_times_s", ()),
        )

    def _adc_probe_playback_clock_ms(self, indices):
        result = self.probe_result
        if result is None or len(indices) == 0:
            return np.zeros(0, dtype=float)
        actual_times = np.asarray(result.time_s, dtype=float)[indices]
        if actual_times.size < 2:
            return np.zeros(actual_times.size, dtype=float)
        adc_times = np.asarray(result.metadata.get("adc_times_s", ()), dtype=float)
        event_indices = np.asarray(
            result.metadata.get("adc_event_indices", ()), dtype=np.int64
        )
        dwell_s = np.asarray(result.metadata.get("adc_sample_dwell_s", ()), dtype=float)
        if not (
            adc_times.size == event_indices.size == dwell_s.size == actual_times.size
        ):
            return (actual_times - actual_times[0]) * 1000.0
        delta_s = np.diff(actual_times)
        event_changed = np.diff(event_indices) != 0
        transition_s = np.minimum(dwell_s[:-1], dwell_s[1:])
        delta_s[event_changed] = transition_s[event_changed]
        return np.concatenate(([0.0], np.cumsum(delta_s))) * 1000.0

    def _configure_probe_playback_mode(self, preserve_result_index=None):
        result = self.probe_result
        if result is None or result.time_s.size == 0:
            self._probe_playback_indices = np.zeros(0, dtype=np.int64)
            self._probe_playback_clock_ms = np.zeros(0, dtype=float)
            self.probe_time_control.setEnabled(False)
            self.probe_time_control.set_time_range(None)
            return
        mode = self.probe_playback_mode.currentIndex()
        if mode == 0:
            indices = self._configured_probe_playback_indices()
        elif mode == 1:
            indices = self._adc_probe_playback_indices()
        else:
            indices = np.arange(result.time_s.size, dtype=np.int64)
        self._probe_playback_indices = np.asarray(indices, dtype=np.int64)
        display_times = np.asarray(result.time_s, dtype=float)[indices]
        if mode == 1:
            self._probe_playback_clock_ms = self._adc_probe_playback_clock_ms(indices)
        else:
            self._probe_playback_clock_ms = display_times * 1000.0
        has_times = indices.size > 0
        self.probe_time_control.setEnabled(has_times)
        self.probe_time_control.set_time_range(display_times if has_times else None)
        self.probe_adc_status.setVisible(mode == 2)
        if not has_times:
            self.probe_adc_status.setText("ADC: no samples")
            return
        if preserve_result_index is None:
            display_index = 0
        else:
            display_index = int(np.argmin(np.abs(indices - preserve_result_index)))
        self.probe_time_control.set_time_index(display_index)
        self._update_probe_vector(int(indices[display_index]))

    def _probe_playback_mode_changed(self, _mode):
        result_index = None
        if self._probe_playback_indices.size:
            display_index = int(
                np.clip(
                    self.probe_time_control.time_slider.value(),
                    0,
                    self._probe_playback_indices.size - 1,
                )
            )
            result_index = int(self._probe_playback_indices[display_index])
        self._stop_probe_playback()
        self._configure_probe_playback_mode(result_index)

    def _probe_result_index(self, playback_index=None):
        if self._probe_playback_indices.size == 0:
            return None
        if playback_index is None:
            playback_index = self.probe_time_control.time_slider.value()
        playback_index = int(
            np.clip(playback_index, 0, self._probe_playback_indices.size - 1)
        )
        return int(self._probe_playback_indices[playback_index])

    def _set_probe_time_index(self, time_index):
        result = self.probe_result
        if (
            result is None
            or result.time_s.size == 0
            or self._probe_playback_indices.size == 0
        ):
            return
        time_index = int(np.clip(time_index, 0, self._probe_playback_indices.size - 1))
        self.probe_time_control.set_time_index(time_index)
        self._update_probe_vector(int(self._probe_playback_indices[time_index]))
        if self.probe_playback_timer.isActive():
            self._reset_probe_playback_anchor(time_index)

    def _reset_probe_playback_anchor(self, time_index=None):
        if self._probe_playback_indices.size == 0:
            self._probe_playback_anchor_wall = None
            self._probe_playback_anchor_time_ms = None
            return
        if time_index is None:
            time_index = self.probe_time_control.time_slider.value()
        time_index = int(np.clip(time_index, 0, self._probe_playback_indices.size - 1))
        self._probe_playback_anchor_wall = time.monotonic()
        self._probe_playback_anchor_time_ms = float(
            self._probe_playback_clock_ms[time_index]
        )

    def _probe_playback_toggled(self, playing):
        result = self.probe_result
        if not playing:
            self._stop_probe_playback()
            return
        if result is None or self._probe_playback_indices.size < 2:
            self._stop_probe_playback()
            return

        time_index = self.probe_time_control.time_slider.value()
        if time_index >= self._probe_playback_indices.size - 1:
            time_index = 0
            self.probe_magnetization_viewer._clear_path()
            self._set_probe_time_index(time_index)
        self._reset_probe_playback_anchor(time_index)
        self.probe_playback_timer.start()

    def _stop_probe_playback(self):
        self.probe_playback_timer.stop()
        self._probe_playback_anchor_wall = None
        self._probe_playback_anchor_time_ms = None
        if hasattr(self, "probe_time_control"):
            self.probe_time_control.sync_play_state(False)

    def _reset_probe_playback(self):
        self._stop_probe_playback()
        if self.probe_result is None or self._probe_playback_indices.size == 0:
            return
        self.probe_magnetization_viewer._clear_path()
        self._set_probe_time_index(0)

    def _probe_playback_speed_changed(self, _speed):
        if self.probe_playback_timer.isActive():
            self._reset_probe_playback_anchor()

    def _advance_probe_playback(self):
        result = self.probe_result
        if result is None or self._probe_playback_indices.size < 2:
            self._stop_probe_playback()
            return
        if (
            self._probe_playback_anchor_wall is None
            or self._probe_playback_anchor_time_ms is None
        ):
            self._reset_probe_playback_anchor()
            return

        time_ms = self._probe_playback_clock_ms
        start_ms = float(time_ms[0])
        end_ms = float(time_ms[-1])
        duration_ms = end_ms - start_ms
        if not np.isfinite(duration_ms) or duration_ms <= 0:
            self._stop_probe_playback()
            return

        now = time.monotonic()
        elapsed_s = max(0.0, now - self._probe_playback_anchor_wall)
        target_ms = self._probe_playback_anchor_time_ms + elapsed_s * max(
            float(self.probe_time_control.speed_spin.value()), 0.001
        )
        if target_ms > end_ms:
            target_ms = start_ms + (target_ms - start_ms) % duration_ms
            self._probe_playback_anchor_wall = now
            self._probe_playback_anchor_time_ms = target_ms
            self.probe_magnetization_viewer._clear_path()

        time_index = int(np.searchsorted(time_ms, target_ms, side="left"))
        time_index = min(max(time_index, 0), time_ms.size - 1)
        if time_index > 0 and abs(target_ms - time_ms[time_index - 1]) < abs(
            time_ms[time_index] - target_ms
        ):
            time_index -= 1
        if time_index == self.probe_time_control.time_slider.value():
            return
        self._set_probe_time_index(time_index)

    def _probe_view_changed(self, _index):
        if self.probe_result is None or self.probe_result.time_s.size == 0:
            return
        time_index = self._probe_result_index()
        if time_index is not None:
            self._update_probe_vector(time_index)

    def _probe_hyperpolarized(self):
        return self.probe_polarization.currentIndex() == 1

    def _probe_equilibrium_mz(self):
        """Return thermal equilibrium Mz in the units of the probe's Mz."""
        if self._probe_hyperpolarized():
            return 1.0 / self.probe_hp_enhancement.value()
        return 1.0

    def _probe_polarization_text(self):
        if not self._probe_hyperpolarized():
            return "Thermal: Mz recovers toward M0 = 1"
        return (
            f"Hyperpolarized, ε = {self.probe_hp_enhancement.value():g}: Mz "
            f"relaxes from above toward thermal {self._probe_equilibrium_mz():.3g}"
        )

    @staticmethod
    def _probe_ideal_spoiler_note(metadata):
        """Describe how declared ideal spoilers affected a probe result."""
        declared = metadata.get("declared_ideal_spoiler_end_times_s")
        if declared is None:
            # Older probe results always applied the declared ideal spoilers.
            return "Declared ideal spoilers (IdealSpoilerEndTimes) set Mxy to zero."
        count = len(declared)
        if count == 0:
            return "The sequence declares no ideal spoilers (IdealSpoilerEndTimes)."
        times = "time" if count == 1 else "times"
        if metadata.get("ideal_spoiling_applied"):
            return (
                f"Mxy is set to zero at {count} declared ideal spoiler {times} "
                "(IdealSpoilerEndTimes)."
            )
        verb = "is" if count == 1 else "are"
        return (
            f"Ideal spoiling is off, so {count} declared ideal spoiler {times} "
            f"(IdealSpoilerEndTimes) {verb} ignored."
        )

    def _update_probe_vector(self, time_index=None):
        result = self.probe_result
        if result is None or result.time_s.size == 0:
            return
        if time_index is None:
            time_index = self.probe_magnetization_viewer.time_slider.value()
        time_index = int(np.clip(time_index, 0, result.time_s.size - 1))
        self._update_probe_adc_status(time_index)
        coherent = result.coherent_mxy_magnitude[time_index]
        mean_spin_magnitude = np.mean(np.abs(result.mxy[time_index]), axis=0)
        ideal_note = self._probe_ideal_spoiler_note(result.metadata)
        if result.positions_m.shape[0] == 1:
            self.probe_coherence_info.setText(
                f"Single-position probe: {ideal_note} Spoiler gradients only "
                "change the spin's phase and cannot reduce its |Mxy|; at position "
                "(0, 0, 0) even that phase is zero. Use Geometry Probe to inspect "
                "gradient spoiling."
            )
        else:
            self.probe_coherence_info.setText(
                "Coherent ensemble |mean(Mxy)|: "
                f"{float(np.mean(coherent)):.5g}; mean individual |Mxy|: "
                f"{float(np.mean(mean_spin_magnitude)):.5g}. Spoiler gradients "
                f"lower the coherent value, not each spin magnitude. {ideal_note}"
            )
        self.probe_magnetization_viewer.set_cursor_index(time_index)
        self.probe_spectrum_viewer.time_index = time_index
        self.probe_spatial_viewer.time_index = time_index

        current_view = self.probe_views.currentIndex()
        if current_view == 0:
            self.probe_spectrum_viewer.refresh()
            return
        if current_view == 1:
            self.probe_spatial_viewer.refresh()
            return

        frame = result.magnetization[time_index]
        mode = self.probe_magnetization_viewer.get_view_mode()
        selector = self.probe_magnetization_viewer.get_selector_index()
        if mode == "Positions @ freq":
            index = min(selector, frame.shape[1] - 1)
            vectors = frame[:, index, :]
        elif mode == "Freqs @ position":
            index = min(selector, frame.shape[0] - 1)
            vectors = frame[index, :, :]
        else:
            vectors = frame.reshape(-1, 3)
        self.probe_magnetization_viewer.update_magnetization(vectors)

    def _probe_adc_windows(self):
        """``(start, end)`` times in seconds of every ADC event of the probe."""
        result = self.probe_result
        if result is None:
            return np.zeros((0, 2), dtype=float)
        windows = np.asarray(result.metadata.get("adc_windows_s", ()), dtype=float)
        if windows.size:
            return windows.reshape(-1, 2)
        times = np.asarray(result.metadata.get("adc_times_s", ()), dtype=float)
        events = np.asarray(result.metadata.get("adc_event_indices", ()), dtype=int)
        if times.size == 0 or times.size != events.size:
            return np.zeros((0, 2), dtype=float)
        return np.asarray(
            [
                (times[events == event].min(), times[events == event].max())
                for event in np.unique(events)
            ],
            dtype=float,
        )

    def _probe_adc_event_position(self, time_s):
        """Index of the last ADC event starting at or before ``time_s`` and
        whether ``time_s`` lies inside it; ``(-1, False)`` before the first."""
        windows = self._probe_adc_windows()
        if windows.shape[0] == 0:
            return -1, False
        tolerance = max(1e-12, abs(float(time_s)) * 1e-9)
        started = np.flatnonzero(windows[:, 0] <= time_s + tolerance)
        if started.size == 0:
            return -1, False
        index = int(started[-1])
        return index, bool(time_s <= windows[index, 1] + tolerance)

    def _jump_probe_adc_event(self, step):
        """Move the probe playback to the start of the next/previous ADC event."""
        result = self.probe_result
        indices = self._probe_playback_indices
        windows = self._probe_adc_windows()
        if result is None or indices.size == 0 or windows.shape[0] == 0:
            return
        current_index = self._probe_result_index()
        current_time = float(result.time_s[current_index])
        event, inside = self._probe_adc_event_position(current_time)
        tolerance = max(1e-12, abs(current_time) * 1e-9)
        if step > 0:
            target_event = event + 1
        elif inside and current_time > windows[event, 0] + tolerance:
            # Inside an event the first step back returns to its start.
            target_event = event
        else:
            target_event = event - 1 if inside else event
        target_event = int(np.clip(target_event, 0, windows.shape[0] - 1))
        target_time = windows[target_event, 0]
        playback_times = np.asarray(result.time_s, dtype=float)[indices]
        # The first stored state inside the event; otherwise the nearest one.
        inside_target = np.flatnonzero(
            (playback_times >= target_time - tolerance)
            & (playback_times <= windows[target_event, 1] + tolerance)
        )
        if inside_target.size:
            playback_index = int(inside_target[0])
        else:
            playback_index = int(np.argmin(np.abs(playback_times - target_time)))
        self._set_probe_time_index(playback_index)

    def _update_probe_adc_event_label(self, time_s):
        windows = self._probe_adc_windows()
        count = windows.shape[0]
        for control in (
            self.probe_previous_adc_button,
            self.probe_next_adc_button,
        ):
            control.setEnabled(count > 0 and self._probe_playback_indices.size > 0)
        if count == 0:
            self.probe_adc_event_label.setText("No ADC")
            return
        event, inside = self._probe_adc_event_position(time_s)
        if event < 0:
            self.probe_adc_event_label.setText(f"Before ADC 1 / {count}")
        elif inside:
            self.probe_adc_event_label.setText(f"ADC {event + 1} / {count}")
        else:
            self.probe_adc_event_label.setText(f"After ADC {event + 1} / {count}")

    def _update_probe_adc_status(self, time_index):
        result = self.probe_result
        if result is None or result.time_s.size == 0:
            self.probe_adc_status.setText("ADC: off")
            self.probe_adc_event_label.setText("ADC –")
            return
        self._update_probe_adc_event_label(float(result.time_s[time_index]))
        time_s = float(result.time_s[time_index])
        windows = np.asarray(result.metadata.get("adc_windows_s", ()), dtype=float)
        active = False
        if windows.size:
            windows = windows.reshape(-1, 2)
            tolerance = max(1e-15, abs(time_s) * 1e-12)
            active = bool(
                np.any(
                    (windows[:, 0] - tolerance <= time_s)
                    & (time_s <= windows[:, 1] + tolerance)
                )
            )
        self.probe_adc_status.setText("ADC: on" if active else "ADC: off")

    def _signal_weighting_mode(self, phantom=None):
        """Kernel weighting for ``phantom`` (default: the current phantom).

        Physical weighting needs a voxel volume, so 2D phantoms fall back to
        the relative sum unless calibrated noise demands physical units.
        """
        if self.receiver_noise.mode.currentData() == "calibrated":
            return "voxel_volume"
        if self.signal_weighting.currentIndex() != 1:
            return "voxel"
        phantom = self.phantom if phantom is None else phantom
        if phantom is not None and len(getattr(phantom, "shape", ())) != 3:
            return "voxel"
        return "voxel_volume"

    def _receiver_mode_changed(self):
        calibrated = self.receiver_noise.mode.currentData() == "calibrated"
        self.signal_weighting.setEnabled(not calibrated)
        if calibrated:
            self.signal_weighting.setCurrentIndex(1)

    def _capture_noise_calibration(self):
        try:
            self.receiver_noise.capture_calibration(
                nucleus=self.nucleus.currentText(),
                field_strength_t=self.field_strength_t.value(),
            )
        except Exception as exc:
            QMessageBox.warning(self, "Receiver calibration", str(exc))

    def _show_receiver_noise_error(self, message):
        """Explain a receiver noise problem and offer the Receiver / Noise tab."""
        dialog = QMessageBox(
            QMessageBox.Warning,
            "Receiver noise",
            f"{message}.\n\nFix the setting in the Receiver / Noise tab, set the "
            "calibration again, or switch the noise off there.",
            QMessageBox.Cancel,
            self,
        )
        open_tab = dialog.addButton("Open Receiver / Noise", QMessageBox.AcceptRole)
        dialog.setDefaultButton(open_tab)
        dialog.exec_()
        if dialog.clickedButton() is open_tab:
            self.receiver_noise_requested.emit()

    def _checked_receiver_noise(self):
        """Receiver noise settings for a run on the current phantom.

        Raises ReceiverNoiseSetupError when they cannot be used.
        """
        try:
            receiver_noise = self.receiver_noise.settings(
                nucleus=self.nucleus.currentText(),
                field_strength_t=self.field_strength_t.value(),
            )
            receive_maps = getattr(self.phantom, "rx_sensitivity_maps", None)
            if (
                receiver_noise.mode != "off"
                and receive_maps is not None
                and len(receive_maps) != 1
            ):
                raise ValueError(
                    "Receiver noise currently supports one receive channel"
                )
            if receiver_noise.mode == "calibrated" and self.phantom.ndim != 3:
                raise ValueError(
                    "Calibrated receiver noise requires a 3D phantom with "
                    "physical volume"
                )
            unit_b1 = all(
                maps is None or np.all(np.asarray(maps) == 1)
                for maps in (
                    receive_maps,
                    getattr(self.phantom, "tx_sensitivity_map", None),
                )
            )
            if (
                unit_b1
                and receiver_noise.calibration is not None
                and coil_dependent(receiver_noise.calibration)
            ):
                raise ValueError(
                    "The receiver calibration models the B1 workspace coil, but "
                    "the simulated object has no B1 maps. Apply the B1 fields to "
                    "the phantom or clear 'Use B1 workspace coil fields' and set "
                    "the calibration again"
                )
            if receiver_noise.mode == "relative":
                # Fail before the run instead of after it.
                ideal_fid_amplitude(self.phantom, self._signal_weighting_mode())
        except ValueError as exc:
            raise ReceiverNoiseSetupError(str(exc).rstrip(".")) from exc
        return receiver_noise

    def _apply_noise_to_result(self):
        if self.result is None or (self.worker is not None and self.worker.isRunning()):
            return
        try:
            # The result's own scanner context is checked when noise is applied.
            settings = self.receiver_noise.settings()
        except ValueError as exc:
            self._show_receiver_noise_error(str(exc).rstrip("."))
            return
        result = self.result
        rescaled = False
        if (
            settings.mode == "calibrated"
            and result.metadata.get("signal_weighting") != "voxel_volume"
        ):
            # The voxel volume is one global factor, so a relative voxel sum
            # converts exactly to physical units without a new run.
            physical = with_voxel_volume_weighting(result)
            if physical is None:
                dialog = QMessageBox(
                    QMessageBox.Information,
                    "Receiver noise",
                    "Calibrated noise is in mol × polarization, so it needs the "
                    "signal in physical units. The current result cannot be "
                    "converted: it comes from a 2D phantom or from an older "
                    "run that did not record the voxel volume.\n\n"
                    "Run the simulation again with the calibrated noise mode "
                    "selected (Signal weighting then switches to 'Physical "
                    "(voxel volume, 3D)').",
                    QMessageBox.Cancel,
                    self,
                )
                rerun = dialog.addButton("Run again", QMessageBox.AcceptRole)
                dialog.setDefaultButton(rerun)
                dialog.exec_()
                if dialog.clickedButton() is rerun:
                    self._run()
                return
            result, rescaled = physical, True
        try:
            result = apply_receiver_noise(result, settings)
        except Exception as exc:
            self._show_receiver_noise_error(str(exc).rstrip("."))
            return
        animation = self.magnetization_animation
        self._finished(_SequenceSimulationPayload(result, animation), record_run=False)
        if rescaled:
            self.status.setText(
                "Calibrated noise applied; the relative result was rescaled "
                f"by the voxel volume ({result.metadata['voxel_volume_m3']:.3g} m³) "
                "to physical units"
            )

    def _confirm_sequence_reference_for_run(self) -> bool:
        """Require confirmation when sequence zero is outside the spectrum."""
        phantom = self.phantom
        if not isinstance(phantom, (SpectralPhantom, DynamicSpectralPhantom)):
            return True
        centre_ppm = float(phantom.spectral_window_center_ppm)
        half_bandwidth_ppm = float(phantom.spectral_bandwidth_ppm) / 2.0
        lower_ppm = centre_ppm - half_bandwidth_ppm
        upper_ppm = centre_ppm + half_bandwidth_ppm
        reference_ppm = float(self.sequence_reference_ppm.value())
        tolerance = max(1e-12, abs(upper_ppm - lower_ppm) * 1e-12)
        if lower_ppm - tolerance <= reference_ppm <= upper_ppm + tolerance:
            return True
        dialog = QMessageBox(
            QMessageBox.Warning,
            "Sequence reference outside spectrum",
            f"The sequence reference ({reference_ppm:g} ppm) is outside the "
            f"simulated spectral window ({lower_ppm:g} to {upper_ppm:g} ppm).\n\n"
            "The sequence zero-frequency point is not included in the configured "
            "spectrum. Continue with the simulation anyway?",
            QMessageBox.Yes | QMessageBox.Cancel,
            self,
        )
        dialog.button(QMessageBox.Yes).setText("Continue")
        dialog.setDefaultButton(QMessageBox.Cancel)
        dialog.setEscapeButton(QMessageBox.Cancel)
        return dialog.exec_() == QMessageBox.Yes

    def _sequence_spatial_grid_for_resolution_warning(self):
        """Return the reconstructed spatial grid in read/phase/partition order."""
        if self.program is None:
            return None
        definitions = dict(self.program.metadata.get("definitions", {}))
        if self.acquisition_volumes is not None:
            acquisition = self.acquisition_volumes
            return acquisition.matrix, acquisition.fov_m, acquisition.encoding_frame
        if self.acquisition is not None:
            acquisition = self.acquisition
            return (
                (acquisition.read_matrix, acquisition.phase_matrix),
                acquisition.fov_m,
                acquisition.encoding_frame,
            )
        try:
            frame = EncodingFrame.from_definitions(definitions)
        except (TypeError, ValueError):
            return None
        if self.spectroscopic_acquisition is not None:
            acquisition = self.spectroscopic_acquisition
            return acquisition.matrix, acquisition.fov_m, frame
        if self.spiral_acquisition is not None:
            acquisition = self.spiral_acquisition
            return acquisition.matrix, acquisition.fov_m, frame

        # Radial and some imported Pulseq acquisitions have no Cartesian
        # layout, but may still declare a reconstructable spatial grid.
        normalized = {str(key).lower(): value for key, value in definitions.items()}
        matrix_value = normalized.get(
            "encodingmatrixsize", normalized.get("matrixsize")
        )
        fov_value = normalized.get("encodingfov", normalized.get("fov"))
        if matrix_value is None or fov_value is None:
            return None
        try:
            matrix = numeric_definition_array(matrix_value, "spatial matrix")
            fov = numeric_definition_array(fov_value, "spatial FOV")
        except ValueError:
            return None
        dimensions = min(matrix.size, fov.size, 3)
        if dimensions < 2:
            return None
        if dimensions == 3 and (
            matrix[2] <= 1
            or (
                "spectralpoints" in normalized
                and "encodingmatrixsize" not in normalized
            )
        ):
            dimensions = 2
        matrix = matrix[:dimensions]
        fov = fov[:dimensions]
        if (
            not np.all(np.isfinite(matrix))
            or not np.all(np.isfinite(fov))
            or np.any(matrix <= 0)
            or np.any(fov <= 0)
            or not np.allclose(matrix, np.rint(matrix))
        ):
            return None
        return tuple(int(value) for value in matrix), tuple(fov), frame

    def _confirm_phantom_resolution_for_run(self) -> bool:
        """Warn when the phantom cells are wider than sequence image pixels."""
        if self.phantom is None:
            return True
        grid = self._sequence_spatial_grid_for_resolution_warning()
        if grid is None:
            return True
        matrix, fov_m, frame = grid
        voxel_basis = phantom_voxel_basis_m(self.phantom)
        phantom_widths = np.sum(np.abs(frame.matrix.T @ voxel_basis), axis=1)
        sequence_widths = np.asarray(fov_m, dtype=float) / np.asarray(
            matrix, dtype=float
        )
        roles = ("Read", "Phase", "Partition")
        axis_names = (
            tuple(code[-1] for code in frame.axis_codes)
            if frame.is_axis_aligned
            else ("oblique", "oblique", "oblique")
        )
        undersampled = [
            (
                f"{roles[index]} / {axis_names[index]}",
                phantom_width,
                sequence_width,
            )
            for index, (phantom_width, sequence_width) in enumerate(
                zip(phantom_widths, sequence_widths)
            )
            if phantom_width > sequence_width
            and not np.isclose(phantom_width, sequence_width, rtol=1e-9, atol=1e-12)
        ]
        if not undersampled:
            return True
        details = "\n".join(
            f"• {axis}: phantom voxel {phantom_width * 1000:.4g} mm > "
            f"sequence pixel {sequence_width * 1000:.4g} mm"
            for axis, phantom_width, sequence_width in undersampled
        )
        answer = QMessageBox.warning(
            self,
            "Phantom resolution is lower than sequence resolution",
            "The phantom grid is coarser than the sequence's spatial sampling "
            f"in the following direction(s):\n\n{details}\n\n"
            "This can cause artificial stripes or ringing, especially with "
            "one spin per phantom voxel. Increase the phantom resolution or "
            "reduce the sequence matrix. Continue the simulation anyway?",
            QMessageBox.Yes | QMessageBox.No,
            QMessageBox.No,
        )
        return answer == QMessageBox.Yes

    def _run(self):
        if not self._sequence_run_allowed():
            return False
        # Apply a pending auto-adjusted grid before the sequence is checked.
        if self._auto_spin_grid_pending:
            self._auto_adjust_spin_grid()
        if self.sequence_source.currentIndex() in self.CONFIGURABLE_SOURCES:
            if self.background_sequence_generation and (
                self._sequence_generation is not None
                or self._generated_sequence_needs_reload()
            ):
                return self._run_when_sequence_generated()
            if not self._ensure_current_generated_sequence():
                self._show_generation_error_dialog()
                return False
        return self._start_sequence_run()

    def _run_when_sequence_generated(self):
        """Generate the sequence in the background, then start the run.

        Returns True: the run area reports a failure or cancellation once
        the generation has ended.
        """
        self._run_waiting_for_generation = True
        self.cancel_button.setEnabled(True)
        self._update_run_action_availability()
        self.progress.setRange(0, 0)
        self.progress.setFormat("Generating sequence…")
        self._status_update("Generating sequence…")
        self._generate_selected_sequence(self._run_after_generation)
        return True

    def _run_after_generation(self, success):
        """Start the waiting run, or report why it does not start."""
        if not self._run_waiting_for_generation:
            return
        self._run_waiting_for_generation = False
        if success and self._sequence_run_allowed() and self._start_sequence_run():
            return
        self.progress.setRange(0, 100)
        self.progress.setValue(0)
        self.progress.setFormat("Stopped" if success is None else "Not started")
        loop_running = self._parameter_loop_state is not None
        if not loop_running:
            self.cancel_button.setEnabled(False)
        self._update_run_action_availability()
        if success is None:
            if loop_running:
                self._finish_parameter_loop(cancelled=True)
            else:
                self.status.setText("Run cancelled before the sequence was ready")
            return
        if success is False:
            self.status.setText("Sequence generation failed")
            self._show_generation_error_dialog()
        if loop_running:
            self._finish_parameter_loop(
                error="The next loop simulation could not start."
            )

    def _sequence_run_allowed(self):
        if self.probe_worker is not None and self.probe_worker.isRunning():
            QMessageBox.warning(
                self,
                "Probe running",
                "Cancel the spin probe before running a sequence simulation.",
            )
            return False
        if self.object_source.currentIndex() == 2:
            QMessageBox.information(
                self,
                "Spin probe mode",
                "Use Run spectral probe or Run geometry probe in the spin-probe "
                "configuration panel.",
            )
            return False
        return True

    def _start_sequence_run(self):
        """Start the simulation worker for the loaded sequence."""
        loop_state = self._parameter_loop_state
        if loop_state is not None:
            loop_parameter = loop_state["parameter"]
            if loop_parameter.widget is not None:
                loop_state["current_value"] = float(loop_parameter.widget.value())
        if self.program is None:
            QMessageBox.warning(
                self,
                "No sequence",
                "Choose or load a sequence, or click Generate sequence first.",
            )
            return False
        try:
            self._build_phantom()
            checkpoints = self._checkpoint_seconds()
            motion, motion_config, extra_snapshot_times = (
                self.motion_controls.build_motion_and_config(
                    self.phantom,
                    self.program.duration_s,
                    existing_checkpoints_s=tuple(checkpoints),
                )
            )
            if extra_snapshot_times:
                checkpoints = tuple(extra_snapshot_times)
            receiver_noise = self._checked_receiver_noise()
            (
                animation_time_resolution_s,
                animation_maximum_frames,
                animation_note,
            ) = self._animation_request()
        except Exception as exc:
            if str(exc) == self.NO_PHANTOM_MESSAGE:
                self._show_no_phantom_dialog()
            elif isinstance(exc, ReceiverNoiseSetupError):
                self._show_receiver_noise_error(str(exc))
            else:
                QMessageBox.critical(self, "Invalid simulation", str(exc))
            return False
        if not self._confirm_sequence_reference_for_run():
            return False
        if not self._confirm_generated_sequence_fov():
            return False
        if not self._confirm_phantom_resolution_for_run():
            return False
        self.run_button.setEnabled(False)
        self.cancel_button.setEnabled(True)
        self.export_button.setEnabled(False)
        self.receiver_noise.setEnabled(False)
        work_units = self._estimated_work_units()
        self._clear_previous_simulation_views()
        self._simulation_started_at = time.monotonic()
        self._simulation_started_at_utc = datetime.now(timezone.utc).isoformat()
        self._run_progress = RunProgressEstimator(
            self._simulation_started_at, work_units
        )
        if self._parameter_loop_state is None:
            self._loop_progress = None
            self.loop_progress.hide()
        self.simulation_time_timer.start()
        self._update_run_progress_display()
        self._status_update("Preparing and compiling sequence…")
        chunk_voxels = self._preview_chunk_voxels()
        self.worker = SequenceSimulationThread(
            self.simulator,
            self.program,
            self.phantom,
            checkpoints,
            self._signal_weighting_mode(),
            self.field_strength_t.value(),
            self.nucleus.currentText(),
            self.live_preview_enabled,
            chunk_voxels,
            simulation_timestep_s=self.simulation_timestep_us.value() * 1e-6,
            spin_sampling=self._run_spin_sampling(),
            spoiler_mode=self.spoiler_mode,
            animation_time_resolution_s=animation_time_resolution_s,
            animation_maximum_frames=animation_maximum_frames,
            animation_storage_dtype=self.animation_storage_dtype.currentText(),
            animation_note=animation_note,
            sequence_reference_ppm=self.sequence_reference_ppm.value(),
            receiver_noise=receiver_noise,
            motion=motion,
            motion_config=motion_config,
            sequence_kernel=self.motion_controls.effective_sequence_kernel(
                self.phantom
            ),
        )
        self.worker.progress.connect(self._progress)
        self.worker.stage.connect(self._status_update)
        self.worker.preview.connect(self._preview)
        self.worker.result_ready.connect(self._finished)
        self.worker.failed.connect(self._failed)
        self.worker.start()
        return True

    def _status_update(self, message):
        """Show worker stages in both the workspace and the main log."""
        message = str(message)
        display_message = f"{self._parameter_loop_prefix()}{message}"
        self.status.setText(display_message)
        self._log_message(f"Sequence simulation: {display_message}")

    def _progress(self, done, total):
        now = time.monotonic()
        if self._simulation_started_at is None:
            self._simulation_started_at = now
        if self._run_progress is None:
            self._run_progress = RunProgressEstimator(self._simulation_started_at)
        self._run_progress.report(done, total, now)
        done, total = self._run_progress.done, self._run_progress.total
        if hasattr(self, "motion_controls") and self.motion_controls.is_motion_active(
            self.phantom
        ):
            unit = "Particle"
        elif isinstance(self.phantom, DynamicSpectralPhantom):
            unit = "Interval"
        else:
            unit = "Voxel"
        self.status.setText(f"{self._parameter_loop_prefix()}{unit} {done:,}/{total:,}")
        self._update_run_progress_display(now=now)

    def _update_run_progress_display(self, now=None):
        """Show progress, elapsed time, and remaining time in the progress bars.

        The run bar follows the sequence run or spin probe in the run area;
        the loop bar, shown during parameter loops, covers the whole loop.
        """
        now = time.monotonic() if now is None else float(now)
        run = self._run_progress
        run_fraction, run_remaining_s = 0.0, None
        if run is not None:
            run_fraction, text = run.status(now)
            run_remaining_s = run.remaining_s(now)
            self.progress.setRange(0, RUN_PROGRESS_SCALE)
            self.progress.setValue(int(round(run_fraction * RUN_PROGRESS_SCALE)))
            self.progress.setFormat(text)
        loop = self._loop_progress
        if loop is not None and self._parameter_loop_state is not None:
            fraction, text = loop.status(now, run_fraction, run_remaining_s)
            self.loop_progress.setRange(0, RUN_PROGRESS_SCALE)
            self.loop_progress.setValue(int(round(fraction * RUN_PROGRESS_SCALE)))
            self.loop_progress.setFormat(text)

    def _estimated_work_units(self):
        if isinstance(self.phantom, DynamicSpectralPhantom):
            compiled = self._acquisition_compiled
            if compiled is None:
                compiled = SequenceCompiler().compile_acquisition(self.program)
                self._acquisition_compiled = compiled
            return max(1, compiled.n_intervals)
        if isinstance(self.phantom, SpectralPhantom):
            return max(
                1,
                sum(
                    int(np.count_nonzero(values > 0))
                    for values in self.phantom.concentration_maps.values()
                ),
            )
        return max(1, int(self.phantom.n_active))

    def _preview_chunk_voxels(self):
        if not self.live_preview_enabled or isinstance(
            self.phantom, (SpectralPhantom, DynamicSpectralPhantom)
        ):
            return None
        max_parent_voxels = max(
            1, 65536 // self._configured_spin_sampling().spins_per_voxel
        )
        return min(
            max_parent_voxels,
            max(1, int(np.ceil(self.phantom.n_active / 32))),
        )

    def _run_spin_sampling(self):
        """Spin sampling of the next run; moving-spin controls override when active."""
        counts = (
            self.motion_controls.effective_spin_counts(self.phantom)
            if hasattr(self, "motion_controls")
            else None
        )
        if counts is not None:
            return SpinSampling(counts, method="stratified")
        return self._configured_spin_sampling()

    def _configured_spin_sampling(self):
        counts = (
            self.subvoxel_spin_counts if self.spoiler_mode == "gradient" else (1, 1, 1)
        )
        return SpinSampling(counts, method=self.subvoxel_sampling_method)

    def set_live_preview_enabled(self, enabled):
        """Apply the persisted live sequence visualization preference."""
        self.live_preview_enabled = bool(enabled)
        self.rf_progress_cursor.setVisible(self.live_preview_enabled)
        self.gradient_progress_cursor.setVisible(self.live_preview_enabled)

    def set_sequence_kernel(self, kernel):
        """Apply the persistent sequence-kernel setting to future runs."""
        try:
            canonical_kernel_name("sequence", kernel)
        except ValueError:
            raise ValueError(
                "sequence kernel must be one of " + ", ".join(SEQUENCE_KERNEL_NAMES)
            ) from None
        self.simulator.sequence_kernel = kernel

    def set_dynamic_sequence_kernel(self, kernel):
        """Apply the dynamic two-pool kernel setting to future runs."""
        try:
            canonical_kernel_name("dynamic", kernel)
        except ValueError:
            raise ValueError(
                "dynamic sequence kernel must be one of "
                + ", ".join(DYNAMIC_KERNEL_NAMES)
            ) from None
        self.simulator.dynamic_sequence_kernel = kernel

    def set_sequence_timestep_us(self, value):
        """Apply the persistent RF-active time-step default."""
        value = float(value)
        if not np.isfinite(value) or not 0.1 <= value <= 1000.0:
            raise ValueError("sequence time step must be between 0.1 and 1000 µs")
        self.simulation_timestep_us.setValue(value)

    def set_spoiler_configuration(
        self, mode, counts_xyz, sampling_method=None, auto_adjust=None
    ):
        """Apply persistent ideal or physical-gradient spoiler settings.

        ``auto_adjust`` sets the auto-adjust checkbox without saving it; None
        keeps the current state.
        """
        mode = str(mode).strip().lower()
        if mode not in {"ideal", "gradient"}:
            raise ValueError("spoiler mode must be 'ideal' or 'gradient'")
        method = (
            self.subvoxel_sampling_method
            if sampling_method is None
            else str(sampling_method).strip().lower()
        )
        sampling = SpinSampling(tuple(counts_xyz), method=method)
        self.spoiler_mode = mode
        self.subvoxel_spin_counts = (
            sampling.counts_xyz if mode == "gradient" else (1, 1, 1)
        )
        self.subvoxel_sampling_method = sampling.method
        if auto_adjust is not None:
            previous = self.spoiling_auto_adjust.blockSignals(True)
            self.spoiling_auto_adjust.setChecked(bool(auto_adjust))
            self.spoiling_auto_adjust.blockSignals(previous)
        self._update_spoiling_quality_visibility()
        self._update_rare_crusher_notice()
        self.spoiler_mode_changed.emit(mode)
        auto_changed = self._apply_flash_auto_spoilers()
        self._update_flash_spoiler_info()
        if auto_changed and self.sequence_source.currentIndex() == self.FLASH_SOURCE:
            self._request_generated_sequence_refresh()
        self._update_ss_bssfp_spoiler_info()
        self._update_spoiling_quality()

    def set_thread_configuration(self, mode, manual_thread_count):
        """Apply automatic or manual native worker selection."""
        if mode not in {"automatic", "manual"}:
            raise ValueError("thread mode must be 'automatic' or 'manual'")
        requested = None if mode == "automatic" else manual_thread_count
        self.simulator.num_threads = resolve_num_threads(requested)

    def set_animation_memory_budget_bytes(self, value):
        """Apply the persistent temporary RAM cap to future animation replays."""
        value = int(value)
        minimum = 16 * 1024**2
        maximum = 1024 * 1024**3
        if not minimum <= value <= maximum:
            raise ValueError("animation memory budget must be between 16 MiB and 1 TiB")
        self.animation_memory_budget_bytes = value

    def set_scanner_parameters(self, parameters):
        """Apply scanner hardware limits to generated sequences and exports."""
        self.scanner_parameters = ScannerParameters.from_mapping(parameters)
        if self.program is not None and hasattr(self, "gradient_load_summary"):
            self._update_gradient_load_summary()
            self._refresh_gradient_load_plot()
        for prefix in (
            "fid",
            "epi",
            "epsi",
            "csi",
            "flash",
            "bssfp",
            "ss_bssfp",
            "radial_me",
            "me_bssfp",
            "slice_selection",
            "press",
            "ir",
            "slice_fid",
            "rare",
        ):
            if hasattr(self, f"{prefix}_rf_pulse_type"):
                self._update_shared_rf_controls(prefix)
        if hasattr(self, "sequence_source"):
            self._request_generated_sequence_refresh()

    def _set_sequence_cursor(self, fraction):
        duration_ms = self.program.duration_s * 1000.0 if self.program else 0.0
        position = float(np.clip(fraction, 0.0, 1.0)) * duration_ms
        self.rf_progress_cursor.setPos(position)
        self.gradient_progress_cursor.setPos(position)

    def _clear_previous_simulation_views(
        self, *, clear_reconstruction=True, clear_spatial_magnetization=True
    ):
        """Remove stale result data before the next simulation starts."""
        self.receiver_noise.set_result_available(False)
        self._active_session_run_id = None
        self._project_export_contexts.pop("sequence", None)
        self.result = None
        self.magnetization_animation = None
        self._split_csi_data = None
        self.signal_plot.clear()
        self.signal_plot.setLimits(xMin=None, xMax=None)
        self.signal_plot.setTitle("Received ADC signal — current simulation")
        for plot in (self.signal_plot, self.split_signal_plot):
            self._set_signal_axis(plot, SignalDisplay("simulation"))
        self.signal_plot.setLabel("bottom", "Time", "ms")
        self.kspace_view.clear()
        self.reconstruction_view.clear()
        self.kspace_zoom_info.setText("Zoom: —")
        self.reconstruction_zoom_info.setText("Zoom: —")
        if self.live_preview_enabled:
            message = "Waiting for data from the current simulation…"
        else:
            message = "Current simulation running; live preview is disabled"
        self.spectrum_info.setText(message)
        self.kspace_info.setText(message)
        self.reconstruction_info.setText(message)
        if clear_reconstruction:
            self.reconstruction_explorer.clear(message)
            self._mark_reconstruction_ready(False)
            self.diffusion_perfusion_view.clear(message)
            self._mark_result_tab_ready(self.diffusion_perfusion_tab_index, False)
        if clear_spatial_magnetization:
            self.result_volume_viewer.clear(message)
        self.magnetization_animation_viewer.clear(
            "Animation states will be available after the simulation completes."
            if self.animation_enabled.isChecked()
            else "3D animation was disabled for this simulation."
        )
        self._set_sequence_cursor(0.0)

    def _preview(self, fraction, signal):
        """Render a throttled intermediate timeline, k-space and image state."""
        if not self.live_preview_enabled or self.program is None:
            return
        fraction = float(np.clip(fraction, 0.0, 1.0))
        self._set_sequence_cursor(fraction)
        if (
            self.acquisition is None
            and self.spectroscopic_acquisition is None
            and self.spiral_acquisition is None
        ):
            return
        adc_times = (
            np.concatenate([event.sample_times_s for event in self.program.adc_events])
            if self.program.adc_events
            else np.empty(0)
        )
        acquired = int(
            np.count_nonzero(adc_times <= fraction * self.program.duration_s)
        )
        partial_signal = np.array(signal, copy=True)
        if isinstance(self.phantom, DynamicSpectralPhantom):
            visible_samples = acquired
            partial_signal[..., visible_samples:] = 0.0
            preview_summary = f"{visible_samples}/{adc_times.size} ADC samples"
        else:
            # Static and spectral previews accumulate complete-sequence signal
            # contributions one voxel chunk or spectral component at a time.
            visible_samples = adc_times.size
            preview_summary = f"{int(round(fraction * 100.0))}% of simulation work"
        self._show_live_signal(
            partial_signal,
            adc_times,
            visible_samples,
            preview_summary,
        )
        if self.spectroscopic_acquisition is not None:
            self._show_live_spectroscopy(partial_signal, preview_summary)
        elif self.spiral_acquisition is not None:
            self._show_live_spiral(partial_signal, preview_summary)
        else:
            self._show_live_cartesian(partial_signal, preview_summary)

    def _show_live_signal(self, signal, adc_times, visible_samples, preview_summary):
        """Plot only ADC data produced by the simulation currently running."""
        self.signal_plot.clear()
        self.signal_plot.setLimits(xMin=None, xMax=None)
        self.signal_plot.setTitle("Live received ADC signal")
        self.signal_plot.setLimits(xMin=0.0)
        self._set_signal_axis(self.signal_plot, SignalDisplay("simulation"))
        self.signal_plot.setLabel("bottom", "Time", "ms")
        visible_samples = min(int(visible_samples), int(adc_times.size))
        if visible_samples > 0:
            live_signal = np.asarray(signal)[..., :visible_samples]
            live_time_ms = np.asarray(adc_times[:visible_samples]) * 1000.0
            if live_signal.ndim == 1:
                self.signal_plot.plot(
                    live_time_ms, np.abs(live_signal), pen="w", name="Magnitude"
                )
                self.signal_plot.plot(
                    live_time_ms, live_signal.real, pen="g", name="Real"
                )
                self.signal_plot.plot(
                    live_time_ms, live_signal.imag, pen="r", name="Imaginary"
                )
            else:
                for coil, coil_signal in enumerate(live_signal):
                    self.signal_plot.plot(
                        live_time_ms,
                        np.abs(coil_signal),
                        pen=pg.intColor(coil, hues=live_signal.shape[0]),
                        name=f"Coil {coil + 1}",
                    )
        self.spectrum_info.setText(f"Current simulation: {preview_summary}")

    def _show_live_spectroscopy(self, signal, preview_summary):
        csi = self.spectroscopic_acquisition
        point = min(self.spectral_point_selector.value(), csi.spectral_points - 1)
        kspace = self._selected_csi_repetition(csi.reshape_signal(signal))
        fid = self._selected_csi_repetition(csi.reconstruct_spatial(signal))
        if kspace.ndim == 4:
            kspace_image = np.sqrt(np.sum(np.abs(kspace[..., point]) ** 2, axis=0))
            spatial_image = np.sqrt(np.sum(np.abs(fid[..., point]) ** 2, axis=0))
        else:
            kspace_image = np.abs(kspace[..., point])
            spatial_image = np.abs(fid[..., point])
        self.kspace_view.setImage(np.log1p(kspace_image).T, autoLevels=True)
        self.reconstruction_view.setImage(spatial_image.T, autoLevels=True)
        self.kspace_info.setText(
            f"Live CSI k-space, FID sample {point + 1}/{csi.spectral_points}; "
            f"{preview_summary}"
        )
        self.reconstruction_info.setText("Live spatial 2D IFFT of CSI FID")

    def _show_live_cartesian(self, signal, preview_summary):
        selected = self.frame_selector.currentData()
        selected_index = max(
            0, 0 if selected is None or int(selected) < 0 else int(selected)
        )
        if self.acquisition_volumes is not None:
            volume = min(selected_index, self.acquisition_volumes.num_volumes - 1)
            frame = self.acquisition_volumes.volume_frame_indices[volume][
                self.acquisition_volumes.partition_matrix // 2
            ]
        else:
            frame = selected_index
        if self.acquisition_frames is not None:
            acquisition = self.acquisition_frames.acquisitions[frame]
            frame_signal = self.acquisition_frames._frame_values(signal, frame)
        else:
            acquisition = self.acquisition
            frame_signal = signal
        kspace = acquisition.reshape_signal(frame_signal)
        if kspace.ndim == 3:
            kspace_magnitude = np.sqrt(np.sum(np.abs(kspace) ** 2, axis=0))
            image = acquisition.reconstruct(frame_signal, coil_combine="rss")
        else:
            kspace_magnitude = np.abs(kspace)
            image = acquisition.reconstruct(frame_signal)
        self.kspace_view.setImage(np.log1p(kspace_magnitude).T, autoLevels=True)
        self.reconstruction_view.setImage(np.abs(image).T, autoLevels=True)
        self.kspace_info.setText(f"Live k-space: {preview_summary}")
        reconstruction_kind = (
            "central-kz hybrid |IFFT2|"
            if self.acquisition_volumes is not None
            else "|IFFT2|"
        )
        self.reconstruction_info.setText(
            f"Live {reconstruction_kind} from {preview_summary}"
        )

    def _show_live_spiral(self, signal, preview_summary):
        spiral = self.spiral_acquisition
        selected = self.frame_selector.currentData()
        frame = max(0, 0 if selected is None or int(selected) < 0 else int(selected))
        result = SimpleNamespace(
            signal=signal,
            adc_gradient_moment_cyc_per_m=(
                self._acquisition_compiled.adc_gradient_moment_cyc_per_m
            ),
        )
        kspace = spiral.grid_kspace(result, frame)
        image = spiral.reconstruct(result, frame)
        if kspace.ndim == 3:
            kspace_display = np.sqrt(np.sum(np.abs(kspace) ** 2, axis=0))
            image_display = np.sqrt(np.sum(np.abs(image) ** 2, axis=0))
        else:
            kspace_display = np.abs(kspace)
            image_display = np.abs(image)
        self.kspace_view.setImage(np.log1p(kspace_display).T, autoLevels=True)
        self.reconstruction_view.setImage(image_display.T, autoLevels=True)
        self.kspace_info.setText(
            f"Live spiral k-space ({spiral.reconstruction_label}): {preview_summary}"
        )
        self.reconstruction_info.setText(
            f"Live spiral {spiral.reconstruction_label} from {preview_summary}"
        )

    def _cancel(self):
        if self.worker is not None:
            self.worker.request_cancel()
            self.status.setText("Cancelling after current chunk…")

    def closeEvent(self, event):
        # Ignore the result of a generation that is still running.
        self._sequence_generation = None
        self._wait_for_sequence_generation_threads()
        process = self.script_process
        if process is not None and process.state() != QProcess.NotRunning:
            process.kill()
            process.waitForFinished(1000)
        super().closeEvent(event)

    @staticmethod
    def _set_signal_axis(plot, display):
        plot.setLabel("left", display.axis_label, units=display.axis_units or "")

    def set_signal_unit(self, unit):
        """Redraw received data in the chosen unit without changing the run."""
        unit = normalize_signal_unit(unit)
        if unit == self.signal_unit:
            return
        self.signal_unit = unit
        if self.result is not None:
            self._plot_received_signal(self.result)
            if self.spectroscopic_acquisition is not None:
                self._show_spectroscopic_result(self.result)
            elif self.spiral_acquisition is not None:
                self._show_spiral_result(self.result)
            else:
                self._show_cartesian_result(self.result)
        else:
            for plot in (self.signal_plot, self.split_signal_plot):
                self._set_signal_axis(plot, SignalDisplay("simulation"))
        self.receiver_noise.preview_changed.emit()

    def _signal_adc_only_toggled(self, _checked):
        if self.result is not None:
            self._plot_received_signal(self.result)

    def _plot_received_signal(self, result):
        display = signal_display(result, self.signal_unit)
        result = display_result(result, display)
        self.signal_plot.clear()
        self.signal_plot.setLimits(xMin=None, xMax=None)
        self.signal_plot.setTitle("Received ADC signal")
        self.signal_plot.setLabel("bottom", "Time", "ms")
        self._set_signal_axis(self.signal_plot, display)
        self._set_signal_axis(self.split_signal_plot, display)
        time_ms = result.adc_times_s * 1000
        signal = np.asarray(result.signal)
        connect = "all"
        event_starts_ms = ()
        if self.spectroscopic_acquisition is not None:
            csi = self.spectroscopic_acquisition
            center_event = csi.encoding_event_index(
                self.csi_repetition_selector.value(),
                csi.matrix[0] // 2,
                csi.matrix[1] // 2,
            )
            start = center_event * csi.spectral_points
            stop = start + csi.spectral_points
            plot_signal = signal[..., start:stop]
            plot_time = csi.spectral_time_s * 1000.0
        else:
            plot_signal = signal
            plot_time = time_ms
            if self.signal_adc_only_checkbox.isChecked() and np.size(time_ms) > 1:
                plot_time, connect, event_starts_ms = _adc_only_time_axis(time_ms)
                self.signal_plot.setLabel(
                    "bottom", "Acquisition time (gaps removed)", "ms"
                )
        if plot_signal.ndim == 1:
            self.signal_plot.plot(
                plot_time,
                np.abs(plot_signal),
                pen="w",
                name="Magnitude",
                connect=connect,
            )
            self.signal_plot.plot(
                plot_time, plot_signal.real, pen="g", name="Real", connect=connect
            )
            self.signal_plot.plot(
                plot_time,
                plot_signal.imag,
                pen="r",
                name="Imaginary",
                connect=connect,
            )
        else:
            for coil, coil_signal in enumerate(plot_signal):
                self.signal_plot.plot(
                    plot_time,
                    np.abs(coil_signal),
                    pen=pg.intColor(coil, hues=plot_signal.shape[0]),
                    name=f"Coil {coil + 1}",
                    connect=connect,
                )
        if (
            (signal.ndim == 1 or signal.shape[0] == 1)
            and result.signal_noiseless is not None
            and self.spectroscopic_acquisition is None
        ):
            self.signal_plot.plot(
                plot_time,
                np.abs(np.asarray(result.signal_noiseless).reshape(-1)),
                pen=pg.mkPen("#a0a0a0", style=Qt.DashLine),
                name="Noiseless magnitude",
                connect=connect,
            )
        if result.species_signal is not None:
            pool_signal = np.asarray(result.species_signal)
            if self.spectroscopic_acquisition is not None:
                pool_signal = pool_signal[..., start:stop]
            colors = ("#ffb000", "#00b7ff", "#d95fef", "#7ad151")
            for pool_index, name in enumerate(result.pool_names):
                pool_values = pool_signal[pool_index]
                magnitude = (
                    np.sqrt(np.sum(np.abs(pool_values) ** 2, axis=0))
                    if pool_values.ndim == 2
                    else np.abs(pool_values)
                )
                self.signal_plot.plot(
                    plot_time,
                    magnitude,
                    pen=pg.mkPen(colors[pool_index % len(colors)], width=2),
                    name=f"|{name}|",
                    connect=connect,
                )
        # Too many boundary lines would hide the signal itself.
        if 1 < len(event_starts_ms) <= 512:
            boundary_pen = pg.mkPen("#808080", width=1, style=Qt.DotLine)
            for start_ms in event_starts_ms[1:]:
                self.signal_plot.addItem(
                    pg.InfiniteLine(pos=start_ms, angle=90, pen=boundary_pen)
                )
        # Zooming out stops at the measurement, from 0 to its end.
        measurement_ms = 1000.0 * float(result.metadata.get("duration_s") or 0.0)
        if len(event_starts_ms):
            measurement_ms = 0.0
        if np.size(plot_time):
            self.signal_plot.setLimits(
                xMin=0.0, xMax=max(measurement_ms, float(np.max(plot_time)))
            )
        self.spectrum_info.setText(display.note or display.description)

    def _finished(self, result, *, record_run=True):
        animation = None
        animation_message = ""
        if isinstance(result, _SequenceSimulationPayload):
            animation = result.animation
            animation_message = result.animation_message
            result = result.result
        loop_metadata = self._parameter_loop_metadata() if record_run else None
        if loop_metadata is not None:
            result.metadata["parameter_loop"] = loop_metadata
        if record_run:
            elapsed_s = self._record_simulation_timing(result)
        else:
            elapsed_s = result.metadata.get("simulation_wall_time_s")
        self.result = result
        self.receiver_noise.set_result_available(True)
        self.magnetization_animation = animation
        self._reset_run_controls(completed=True, elapsed_s=elapsed_s)
        self.export_button.setEnabled(True)
        self._status_update(self._execution_completion_message(result.metadata))
        self._show_timestep_check(
            result.metadata.get("timestep_error"),
            rf_aliasing=result.metadata.get("rf_aliasing_check"),
        )
        self._set_sequence_cursor(1.0)
        self._configure_frame_selector()
        self._configure_spectroscopy_selectors()
        self._plot_received_signal(result)
        self.result_volume_viewer.set_result(result, self.phantom)
        if not result.adc_times_s.size:
            self.signal_plot.setTitle("Spatial magnetization — no ADC acquisition")
            self.views.setCurrentWidget(self.result_volume_viewer)
        if animation is None:
            self.magnetization_animation_viewer.clear(
                animation_message
                or "No post-run animation data are available for this result."
            )
        else:
            self.magnetization_animation_viewer.set_animation(
                animation.time_s,
                animation.magnetization,
                phantom=self.phantom,
                pool_magnetization=animation.pool_magnetization,
                pool_names=animation.pool_names,
                storage_dtype=animation.storage_dtype,
                capture_note=animation_message,
            )
        try:
            if result.adc_times_s.size:
                self.reconstruction_explorer.set_result(result, self.phantom)
                self._mark_reconstruction_ready(True)
            else:
                self.reconstruction_explorer.clear(
                    "Inspect the excitation volume under Spatial Magnetization."
                )
        except Exception as exc:
            self.reconstruction_explorer.clear(
                f"Interactive reconstruction unavailable: {exc}"
            )
        self._show_diffusion_perfusion_analysis(result)
        if self.spectroscopic_acquisition is not None:
            self._show_spectroscopic_result(result)
        elif self.spiral_acquisition is not None:
            self._show_spiral_result(result)
        else:
            self._show_cartesian_result(result)
        if record_run:
            save_to_disk = (
                loop_metadata is not None
                and self._parameter_loop_state["output_directory"] is not None
            )
            run = self._register_session_simulation_run(
                result,
                animation=animation,
                animation_message=animation_message,
                retain=not save_to_disk,
            )
            if save_to_disk:
                self._save_parameter_loop_run(run)
            elif loop_metadata is not None:
                self._parameter_loop_iteration_finished()

    @staticmethod
    def _execution_completion_message(metadata):
        """Return a readable summary of the requested and actual backend."""
        metadata = dict(metadata or {})
        kernel_labels = {
            "production": "Production",
            "metal": "Apple Metal GPU",
            "cpu_fast": "Fast CPU SIMD",
            "numpy": "NumPy",
            "reference": "Reference",
            "strict_reference": "Strict reference",
            # Results written before the renaming carry the old names.
            "legacy": "Legacy fast-math",
            "optimized": "Optimized CPU",
            "native_parallel": "Native automatic",
            "native_serial": "Native serial",
        }
        contract_labels = {
            "bitwise": "bitwise contract",
            "float64-close": "tight Float64 contract",
            "strict-float64": "strict Float64 contract",
            "mixed-ds": "mixed double-single contract",
            "fast-fp32": "fast Float32 contract",
            "legacy-fast-math": "Float64 with fast-math (standard C build)",
        }

        actual = str(metadata.get("sequence_kernel") or "").strip()
        requested = str(
            metadata.get("contrast_kernel_fallback_from")
            or metadata.get("requested_sequence_kernel")
            or actual
        ).strip()
        actual_label = kernel_labels.get(actual, actual or "unknown CPU path")
        requested_label = kernel_labels.get(requested, requested or "unknown path")
        if requested and actual and requested != actual:
            message = (
                f"Simulation complete — requested {requested_label}; "
                f"used {actual_label}"
            )
        else:
            message = f"Simulation complete — used {actual_label}"

        details = []
        metal_device = metadata.get("metal_device")
        metal_gpu_s = metadata.get("metal_gpu_s")
        if actual == "metal":
            dev_name = (
                metal_device.get("device_name")
                if isinstance(metal_device, dict)
                else None
            )
            if dev_name and metal_gpu_s is not None:
                details.append(f"{dev_name} ({float(metal_gpu_s) * 1e3:.1f} ms GPU)")
            elif dev_name:
                details.append(str(dev_name))
        else:
            effective_threads = metadata.get("effective_threads")
            if effective_threads is None:
                effective_threads = metadata.get("native_parallel_threads")
            try:
                effective_threads = int(effective_threads)
            except (TypeError, ValueError):
                effective_threads = 0
            if effective_threads > 0:
                suffix = "thread" if effective_threads == 1 else "threads"
                details.append(f"{effective_threads} CPU {suffix}")

        contract = str(metadata.get("numerical_contract") or "").strip()
        if contract:
            details.append(contract_labels.get(contract, contract))

        if metadata.get("transport_solver") == "lagrangian_moving_spins":
            n_part = metadata.get("n_lagrangian_particles")
            part_txt = f" ({int(n_part):,} particles)" if n_part else ""
            details.append(f"Lagrangian moving spins{part_txt}")
        elif metadata.get("motion_active"):
            details.append("moving spins")
        if metadata.get("breathing_model") == "active_bloch":
            details.append("active breathing")

        if metadata.get("native_full_plan_enabled"):
            model = str(metadata.get("native_full_plan_model") or "").replace("-", " ")
            details.append(f"complete native plan{f' ({model})' if model else ''}")

        fallback_reason = (
            metadata.get("native_fallback_reason")
            or metadata.get("fast_backend_fallback_reason")
            or metadata.get("fallback_reason")
        )
        if metadata.get("contrast_kernel_fallback_from"):
            contrast_reason = metadata.get("contrast_kernel_fallback_reason")
            fallback_reason = "contrast relaxation needs the spin-major kernel" + (
                f" ({contrast_reason})" if contrast_reason else ""
            )
        fallback_used = bool(requested and actual and requested != actual)
        spin_major_reason = metadata.get("native_spin_major_fallback_reason")
        if (
            not fallback_used
            and (metadata.get("dynamic_kernel_path") or actual)
            in {"native_serial", "native_parallel"}
            and not metadata.get("native_spin_major_enabled")
            and spin_major_reason
            and spin_major_reason != SPIN_MAJOR_DISABLED_REASON
        ):
            details.append(
                f"slower path, spin-major kernel not used: {spin_major_reason}"
            )
        static_reason = metadata.get("static_spin_major_fallback_reason")
        if static_reason and not metadata.get("static_spin_major"):
            details.append(
                "strict reference kernel used, spin-major not possible: "
                f"{static_reason}"
            )
        if fallback_used:
            details.append(
                f"fallback: {fallback_reason}" if fallback_reason else "fallback used"
            )

        detection = metadata.get("acquisition_detection")
        detection_errors = (
            detection.get("errors") if isinstance(detection, dict) else None
        )
        for key, reason in dict(detection_errors or {}).items():
            details.append(f"{str(key).replace('_', ' ')} detection failed: {reason}")

        rf_alias_note = SequenceSimulationWidget._rf_aliasing_note(
            metadata.get("rf_aliasing_check")
        )
        if rf_alias_note:
            details.append(rf_alias_note)

        timestep_note = SequenceSimulationWidget._timestep_error_note(
            metadata.get("timestep_error")
        )
        if timestep_note:
            details.append(timestep_note)

        if details:
            message += "; " + "; ".join(details)
        return message

    def _refresh_rf_aliasing_hint(self):
        """Show an immediate pre-run RF-aliasing warning when step is too coarse."""
        if getattr(self, "program", None) is None:
            self._show_timestep_check(None)
            return
        phantom = getattr(self, "phantom", None)
        if phantom is None and hasattr(self, "_selected_designed_phantom"):
            try:
                phantom = self._selected_designed_phantom()
            except Exception:
                phantom = None
        if phantom is None:
            self._show_timestep_check(None)
            return
        try:
            from ..sequence.rf_aliasing import analyze_rf_aliasing

            report = analyze_rf_aliasing(
                self.program,
                phantom,
                self.simulation_timestep_us.value() * 1e-6,
                field_strength_t=self.field_strength_t.value(),
                nucleus=self.nucleus.currentText(),
                sequence_reference_ppm=self.sequence_reference_ppm.value(),
            )
        except Exception:
            self._show_timestep_check(None)
            return
        if report.has_aliasing and report.recommended_timestep_s is not None:
            rec_us = 1e6 * float(report.recommended_timestep_s)
            text = (
                f"RF aliasing risk: {report.summary} "
                f"Will auto-refine to {rec_us:g} µs when running."
            )
            self.timestep_check_label.setText(text)
            set_tone(self.timestep_check_label, "warning")
            self.timestep_check_label.setVisible(True)
        else:
            self._show_timestep_check(None)

    @staticmethod
    def _rf_aliasing_note(rf_aliasing):
        if not isinstance(rf_aliasing, dict):
            return ""
        if rf_aliasing.get("was_refined"):
            req = rf_aliasing.get("requested_timestep_s")
            eff = rf_aliasing.get("effective_timestep_s")
            if eff is not None:
                req_str = "native raster" if req is None else f"{1e6 * float(req):g} µs"
                return (
                    f"RF time step auto-refined {req_str} → "
                    f"{1e6 * float(eff):g} µs (anti-aliasing)"
                )
        elif rf_aliasing.get("has_aliasing"):
            return str(rf_aliasing.get("summary") or "RF aliasing detected")
        return ""

    def _show_timestep_check(self, check, rf_aliasing=None):
        """Show the last run's time-step check below the time-step field."""

        label = self.timestep_check_label
        text = ""
        tone = "muted"
        alias_prefix = self._rf_aliasing_note(rf_aliasing)
        if alias_prefix:
            tone = (
                "warning"
                if not (
                    isinstance(rf_aliasing, dict) and rf_aliasing.get("was_refined")
                )
                else "muted"
            )
        if isinstance(check, dict):
            status = check.get("status")
            error = check.get("max_vector_error")
            if status == "failed":
                text = f"Time-step check failed: {check.get('error')}"
                tone = "warning"
            elif status == "identical_discretization":
                text = (
                    "Time-step check: the RF raster is not finer than the step, "
                    "so the step adds no error."
                )
            elif status in ("checked", "truncated") and error is not None:
                step_us = 1e6 * float(check["simulation_timestep_s"])
                reference_us = 1e6 * float(check["reference_timestep_s"])
                percent = 100.0 * float(error)
                bound = "< 0.01%" if percent < 0.01 else f"{percent:.2g}%"
                if check.get("source") == "dynamic_kernel":
                    quantity, unit = "pool magnetization", "of each pool's peak"
                else:
                    quantity, unit = "probe magnetization", "of M0"
                text = (
                    f"Last run at {step_us:g} µs: {quantity} within "
                    f"{bound} {unit} of a {reference_us:g} µs run"
                )
                if status == "truncated":
                    text += (
                        f" (first {float(check['checked_duration_s']):.4g} s "
                        "checked)"
                    )
                if float(error) > TIMESTEP_ERROR_NOTE_THRESHOLD:
                    text += " — consider a smaller step."
                    tone = "warning"
                else:
                    text += "."
        if alias_prefix:
            text = f"{alias_prefix}. {text}" if text else f"{alias_prefix}."
        label.setText(text)
        set_tone(label, tone)
        label.setVisible(bool(text))

    @staticmethod
    def _timestep_error_note(check, threshold=TIMESTEP_ERROR_NOTE_THRESHOLD):
        """Return a note when the time-step check failed or exceeds threshold."""

        if not isinstance(check, dict):
            return ""
        if check.get("status") == "failed":
            return f"RF time-step check failed: {check.get('error')}"
        error = check.get("max_vector_error")
        if check.get("status") not in ("checked", "truncated") or error is None:
            return ""
        if not float(error) > float(threshold):
            return ""
        step_us = 1e6 * float(check["simulation_timestep_s"])
        reference_us = 1e6 * float(check["reference_timestep_s"])
        if check.get("source") == "dynamic_kernel":
            quantity, unit = "pool magnetization", "of the pool's peak"
        else:
            quantity, unit = "probe magnetization", "of M0"
        note = (
            f"RF time step {step_us:g} µs: {quantity} differs by up to "
            f"{100.0 * float(error):.3g}% {unit} from a {reference_us:g} µs run"
        )
        probe = check.get("worst_probe")
        if isinstance(probe, dict) and probe.get("frequency_offset_hz") is not None:
            pool = f"{probe['pool']} " if probe.get("pool") else ""
            note += f" ({pool}at {float(probe['frequency_offset_hz']):+.6g} Hz)"
        if check.get("status") == "truncated":
            note += f", first {float(check['checked_duration_s']):.4g} s checked"
        return note + " — consider a smaller step"

    @staticmethod
    def _session_sequence_name(program):
        source = str(getattr(program, "source", "Sequence") or "Sequence")
        if "/" in source or "\\" in source:
            return Path(source).name
        return source

    def _register_session_simulation_run(
        self, result, *, animation=None, animation_message="", retain=True
    ):
        """Hand one completed run to the main window's session explorer."""
        if self.program is None or self.phantom is None:
            return None
        metadata = dict(getattr(result, "metadata", {}))
        run = SessionSimulationRun(
            run_id=uuid4().hex,
            created_at_utc=str(
                metadata.get("simulation_finished_at_utc")
                or datetime.now(timezone.utc).isoformat()
            ),
            sequence_name=self._session_sequence_name(self.program),
            phantom_name=str(getattr(self.phantom, "name", "Phantom")),
            phantom_shape=tuple(getattr(self.phantom, "shape", ())),
            sequence_duration_s=float(self.program.duration_s),
            adc_samples=int(np.asarray(getattr(result, "adc_times_s", ())).size),
            runtime_s=metadata.get("simulation_wall_time_s"),
            kernel=str(
                metadata.get("sequence_kernel")
                or metadata.get("requested_sequence_kernel")
                or ""
            ),
            result=result,
            state=self._session_run_state(
                phantom=self.phantom,
                animation=animation,
                animation_message=animation_message,
            ),
        )
        self._apply_parameter_loop_display_name(run, metadata)
        self._project_export_contexts["sequence"] = (run.state, result)
        if retain:
            self._retain_session_simulation_run(run)
        else:
            capture = getattr(self.window(), "_capture_sequence_simulation_run", None)
            if callable(capture):
                capture(run)
        return run

    def _apply_parameter_loop_display_name(self, run, metadata):
        """Name a loop run after its index and parameter value."""
        loop_metadata = metadata.get("parameter_loop")
        if isinstance(loop_metadata, dict):
            parameter = _SequenceLoopParameter(
                key=str(loop_metadata.get("parameter_key", "")),
                label=str(loop_metadata.get("parameter_label", "Parameter")),
                unit=str(loop_metadata.get("unit", "")),
                minimum=-np.inf,
                maximum=np.inf,
                decimals=int(loop_metadata.get("decimals", 6)),
                integer=bool(loop_metadata.get("integer", False)),
            )
            index = int(loop_metadata.get("index", 0)) + 1
            count = int(loop_metadata.get("count", 1))
            value = self._format_parameter_loop_value(
                parameter, loop_metadata.get("value", 0.0)
            )
            run.display_name = f"Loop {index}/{count} · {parameter.label} = {value}"

    def _show_diffusion_perfusion_analysis(self, result):
        """Fit ADC/DTI or FAIR maps when the run used such a sequence."""
        definitions = (self.program.metadata or {}).get("definitions") or {}
        if analysis_kind(definitions) is None or not result.adc_times_s.size:
            self.diffusion_perfusion_view.clear(
                "Run a Diffusion SE-EPI or FAIR ASL sequence to see ADC/FA or "
                "ΔM/M0 and perfusion maps here."
            )
            self._mark_result_tab_ready(self.diffusion_perfusion_tab_index, False)
            return
        try:
            motion_ph = getattr(self, "_run_motion_phantom", None)
            ph = getattr(self, "phantom", None)
            self.diffusion_perfusion_view.set_run_context(
                result, definitions, motion_ph, ph
            )
            analysis = analyze_diffusion_perfusion(
                result,
                definitions,
                motion_ph,
                phantom=ph,
                blood_t1_s=self.diffusion_perfusion_view.asl_blood_t1_ms.value() * 1e-3,
                partition_coefficient=self.diffusion_perfusion_view.asl_lambda_spin.value(),
                inversion_efficiency=self.diffusion_perfusion_view.asl_alpha_spin.value(),
            )
        except Exception as exc:
            self.diffusion_perfusion_view.clear(f"Analysis unavailable: {exc}")
            self._mark_result_tab_ready(self.diffusion_perfusion_tab_index, False)
            return
        self.diffusion_perfusion_view.set_analysis(analysis)
        self._mark_result_tab_ready(self.diffusion_perfusion_tab_index, True)

    def _mark_reconstruction_ready(self, ready):
        """Colour the Reconstruction Explorer tab green while it shows a new result."""
        self._mark_result_tab_ready(self.reconstruction_explorer_tab_index, ready)

    def _mark_result_tab_ready(self, index, ready):
        """Colour a result tab green while it shows a new result."""
        color = QColor(RESULT_READY_TAB_COLOR) if ready else QColor()
        # An invalid colour returns the tab to the style's text colour.
        self.views.tabBar().setTabTextColor(index, color)

    def _retain_session_simulation_run(self, run):
        register = getattr(self.window(), "register_sequence_simulation_run", None)
        if callable(register):
            register(run)
            self._active_session_run_id = run.run_id
        self.reconstruction_explorer.add_session_run(run, current=True)
        self.result_volume_viewer.add_session_run(run, current=True)

    @staticmethod
    def _snapshot_phantom_context(phantom):
        """Detach editable phantom context while sharing its voxel arrays."""
        if phantom is None:
            return None
        snapshot = copy.copy(phantom)
        snapshot.metadata = copy.deepcopy(phantom.metadata)
        return snapshot

    @staticmethod
    def _snapshot_generated_sequence(sequence):
        if sequence is None:
            return None
        snapshot = copy.copy(sequence)
        snapshot.definitions = copy.deepcopy(sequence.definitions)
        return snapshot

    def project_export_context(self):
        """Return the saved context belonging to the result selected for export."""
        probe_selected = self.views.tabText(self.views.currentIndex()) == "Spin Probe"
        run_type = "spin_probe" if probe_selected else "sequence"
        result = self.probe_result if probe_selected else self.result
        context = self._project_export_contexts.get(run_type)
        return context if context is not None and context[1] is result else None

    def _session_run_state(self, *, phantom, **extra):
        state = {
            "receiver_noise": self.receiver_noise.get_state(),
            "motion_configuration": (
                self.motion_controls.get_state()
                if hasattr(self, "motion_controls")
                else {}
            ),
            "program": replace(
                self.program, metadata=copy.deepcopy(self.program.metadata)
            ),
            "phantom": self._snapshot_phantom_context(phantom),
            "generated_pulseq_sequence": self._snapshot_generated_sequence(
                self._generated_pulseq_sequence
            ),
            "generated_sequence_source_index": self._generated_sequence_source_index,
            "run_motion_phantom": getattr(self, "_run_motion_phantom", None),
            "sequence_generation_pending": self._sequence_generation_pending,
            "sequence_source_index": self.sequence_source.currentIndex(),
            "acquisition": self.acquisition,
            "acquisition_frames": self.acquisition_frames,
            "acquisition_volumes": self.acquisition_volumes,
            "spectroscopic_acquisition": self.spectroscopic_acquisition,
            "spiral_acquisition": self.spiral_acquisition,
            "acquisition_note": self.acquisition_note,
            "acquisition_compiled": self._acquisition_compiled,
        }
        state.update(extra)
        return state

    def _register_session_probe_run(self, result, *, mode=None, retain=True):
        """Hand one completed spin-probe run to the session explorer."""
        if self.program is None:
            return None
        metadata = dict(getattr(result, "metadata", {}))
        probe_mode = str(mode or metadata.get("probe_type") or "spin")
        probe_phantom = self.phantom if probe_mode == "geometry" else None
        if probe_phantom is not None:
            context_name = str(getattr(probe_phantom, "name", "Geometry phantom"))
        else:
            context_name = f"{probe_mode.title()} spin probe"
        run = SessionSimulationRun(
            run_id=uuid4().hex,
            created_at_utc=str(
                metadata.get("simulation_finished_at_utc")
                or datetime.now(timezone.utc).isoformat()
            ),
            sequence_name=self._session_sequence_name(self.program),
            phantom_name=context_name,
            phantom_shape=(
                int(result.positions_m.shape[0]),
                int(result.frequency_offsets_hz.size),
            ),
            sequence_duration_s=float(self.program.duration_s),
            adc_samples=int(np.asarray(metadata.get("adc_times_s", ())).size),
            runtime_s=metadata.get("simulation_wall_time_s"),
            kernel=str(metadata.get("sequence_kernel") or ""),
            result=result,
            state=self._session_run_state(
                phantom=probe_phantom,
                probe_mode=probe_mode,
                probe_sequence_revision=self._probe_sequence_revision,
            ),
            run_type="spin_probe",
        )
        self._apply_parameter_loop_display_name(run, metadata)
        self._project_export_contexts["spin_probe"] = (run.state, result)
        if retain:
            register = getattr(self.window(), "register_sequence_simulation_run", None)
            if callable(register):
                register(run)
                self._active_session_run_id = run.run_id
            self.add_probe_session_run(run, current=True)
        else:
            capture = getattr(self.window(), "_capture_sequence_simulation_run", None)
            if callable(capture):
                capture(run)
        return run

    def restore_session_simulation_run(self, run):
        """Restore the scientific objects and result views for a retained run."""
        if self.worker is not None and self.worker.isRunning():
            QMessageBox.warning(
                self,
                "Simulation running",
                "Cancel or finish the current simulation before switching runs.",
            )
            return False
        state = dict(run.state)
        self.program = replace(
            state["program"], metadata=copy.deepcopy(state["program"].metadata)
        )
        self.phantom = self._snapshot_phantom_context(state["phantom"])
        self._generated_pulseq_sequence = self._snapshot_generated_sequence(
            state.get("generated_pulseq_sequence")
        )
        self._run_motion_phantom = state.get("run_motion_phantom")
        self._generated_sequence_source_index = state.get(
            "generated_sequence_source_index"
        )
        self._sequence_generation_pending = bool(
            state.get("sequence_generation_pending", False)
        )
        self.acquisition = state.get("acquisition")
        self.acquisition_frames = state.get("acquisition_frames")
        self.acquisition_volumes = state.get("acquisition_volumes")
        self.spectroscopic_acquisition = state.get("spectroscopic_acquisition")
        self.spiral_acquisition = state.get("spiral_acquisition")
        self.acquisition_note = state.get("acquisition_note", "")
        self._acquisition_compiled = state.get("acquisition_compiled")
        self._active_session_run_id = run.run_id
        self._project_export_contexts[run.run_type] = (run.state, run.result)
        self._show_program(compiled=self._acquisition_compiled)
        if run.run_type == "spin_probe":
            self.result = None
            self.probe_result = run.result
            self._probe_sequence_revision = self._sequence_revision
            self._update_probe_stale_warning()
            self._show_probe_result()
            self.add_probe_session_run(run, current=True)
            self.probe_status.setText(f"Showing {run.display_name} from this session")
            for index in range(self.views.count()):
                if self.views.tabText(index) == "Spin Probe":
                    self.views.setCurrentIndex(index)
                    break
            self._status_update(f"Showing {run.display_name} from this session")
            return True
        self._finished(
            _SequenceSimulationPayload(
                run.result,
                state.get("animation"),
                animation_message=state.get("animation_message", ""),
            ),
            record_run=False,
        )
        self._active_session_run_id = run.run_id
        self._status_update(f"Showing {run.display_name} from this session")
        return True

    def refresh_after_session_control_restore(self):
        """Refresh dependent labels and panel visibility without regenerating."""
        self._source_changed()
        self._object_source_changed()
        self._update_parameter_loop_input_controls()
        # Restored with signals blocked, so the readout-default swap must not
        # compare against the readout chosen before the restore.
        self._ir_previous_readout = self.ir_readout.currentData()
        for update in (
            self._update_bandwidth_labels,
            self._update_csi_labels,
            self._update_flash_labels,
            self._update_bssfp_labels,
            self._update_ss_bssfp_labels,
            self._update_radial_me_bssfp_labels,
            self._update_me_bssfp_labels,
            self._update_press_labels,
            self._update_ir_labels,
            self._update_rare_labels,
            self._update_dwi_labels,
            self._update_asl_labels,
            self._update_slice_fid_labels,
        ):
            update()
        self._update_simulation_object_table()
        self._update_spoiling_quality()

    def forget_session_simulation_run(self, run):
        """Clear result views when the run currently being shown is deleted."""
        context = self._project_export_contexts.get(run.run_type)
        if context is not None and context[0] is run.state:
            self._project_export_contexts.pop(run.run_type)
        self.reconstruction_explorer.remove_session_run(run)
        self.result_volume_viewer.remove_session_run(run)
        shown_probe_deleted = self.remove_probe_session_run(run)
        if shown_probe_deleted and self._active_session_run_id != run.run_id:
            self._stop_probe_playback()
            self.probe_result = None
            self.probe_spectrum_viewer.result = None
            self.probe_spatial_viewer.result = None
            self.probe_info.setText("The displayed spin-probe run was deleted")
            self._update_probe_stale_warning()
            self._update_probe_empty_hint()
        if self._active_session_run_id != run.run_id:
            return
        if run.run_type == "spin_probe":
            self._stop_probe_playback()
            self.probe_result = None
            self._update_probe_stale_warning()
            self.probe_spectrum_viewer.result = None
            self.probe_spatial_viewer.result = None
            self.probe_info.setText("The displayed spin-probe run was deleted")
            self.probe_status.setText("Spin-probe run deleted")
            self._active_session_run_id = None
            self._update_probe_empty_hint()
            return
        self._clear_previous_simulation_views(
            clear_reconstruction=False, clear_spatial_magnetization=False
        )
        self.export_button.setEnabled(False)
        self.progress.setRange(0, 100)
        self.progress.setValue(0)
        self.progress.setFormat("Run deleted")
        self.status.setText("The displayed session simulation was deleted")

    def _record_simulation_timing(self, result, *, now=None, finished_at_utc=None):
        """Attach the UI-observed wall-clock timing to a completed result."""
        now = time.monotonic() if now is None else float(now)
        elapsed_s = (
            None
            if self._simulation_started_at is None
            else max(0.0, now - self._simulation_started_at)
        )
        if elapsed_s is not None:
            if finished_at_utc is None:
                finished_at_utc = datetime.now(timezone.utc).isoformat()
            result.metadata.update(
                {
                    "simulation_wall_time_s": float(elapsed_s),
                    "simulation_started_at_utc": self._simulation_started_at_utc,
                    "simulation_finished_at_utc": str(finished_at_utc),
                    "simulation_time_measurement": "wall_clock",
                }
            )
        return elapsed_s

    def _configure_frame_selector(self):
        self.frame_selector.blockSignals(True)
        self.frame_slider.blockSignals(True)
        self.frame_selector.clear()
        if self.acquisition_volumes is not None:
            self.frame_selector.addItem(
                f"All {self.acquisition_volumes.num_volumes} volumes (montage)", -1
            )
            for volume in range(self.acquisition_volumes.num_volumes):
                self.frame_selector.addItem(
                    self.acquisition_volumes.volume_label(volume), volume
                )
            self.frame_selector.setEnabled(True)
            self.frame_slider.setRange(-1, self.acquisition_volumes.num_volumes - 1)
            self.frame_slider.setValue(-1)
            self.frame_slider.setEnabled(True)
        elif self.spiral_acquisition is not None:
            spiral = self.spiral_acquisition
            if spiral.num_frames == 1:
                self.frame_selector.addItem("Single spiral frame", 0)
                self.frame_selector.setEnabled(False)
                self.frame_slider.setRange(0, 0)
                self.frame_slider.setValue(0)
                self.frame_slider.setEnabled(False)
            else:
                self.frame_selector.addItem(
                    f"All {spiral.num_frames} spiral frames (montage)", -1
                )
                for frame in range(spiral.num_frames):
                    self.frame_selector.addItem(spiral.frame_label(frame), frame)
                self.frame_selector.setEnabled(True)
                self.frame_slider.setRange(-1, spiral.num_frames - 1)
                self.frame_slider.setValue(-1)
                self.frame_slider.setEnabled(True)
        elif self.acquisition_frames is None:
            self.frame_selector.addItem("Single 2D frame", 0)
            self.frame_selector.setEnabled(False)
            self.frame_slider.setRange(0, 0)
            self.frame_slider.setValue(0)
            self.frame_slider.setEnabled(False)
        else:
            self.frame_selector.addItem(
                f"All {self.acquisition_frames.num_frames} frames (montage)", -1
            )
            for frame in range(self.acquisition_frames.num_frames):
                self.frame_selector.addItem(
                    self.acquisition_frames.frame_label(frame), frame
                )
            self.frame_selector.setEnabled(True)
            self.frame_slider.setRange(-1, self.acquisition_frames.num_frames - 1)
            self.frame_slider.setValue(-1)
            self.frame_slider.setEnabled(True)
        self.frame_selector.blockSignals(False)
        self.frame_slider.blockSignals(False)
        selected_index = self.frame_selector.findData(self.frame_slider.value())
        self.frame_value_label.setText(
            self.frame_selector.itemText(selected_index)
            if selected_index >= 0
            else "Single frame"
        )

    def _configure_spectroscopy_selectors(self):
        csi = self.spectroscopic_acquisition
        selectors = (
            self.csi_repetition_selector,
            self.spectral_point_selector,
            self.spectral_point_slider,
            self.spectrum_x_selector,
            self.spectrum_x_slider,
            self.spectrum_y_selector,
            self.spectrum_y_slider,
        )
        for selector in selectors:
            selector.blockSignals(True)
        try:
            if csi is None:
                self._split_csi_data = None
                self._csi_click_view_initialized = False
                self.split_view_checkbox.setChecked(False)
                self.split_view_checkbox.setEnabled(False)
                self.split_image_source.setEnabled(False)
                self.split_signal_source.setEnabled(False)
                for selector in selectors:
                    selector.setRange(0, 0)
                    selector.setValue(0)
                    selector.setEnabled(False)
                return
            self.split_view_checkbox.setEnabled(True)
            self.split_image_source.setEnabled(self.split_view_checkbox.isChecked())
            self.split_signal_source.setEnabled(self.split_view_checkbox.isChecked())
            self.csi_repetition_selector.setRange(0, csi.num_repetitions - 1)
            self.csi_repetition_selector.setValue(0)
            self.csi_repetition_selector.setEnabled(csi.num_repetitions > 1)
            self.spectral_point_selector.setRange(0, csi.spectral_points - 1)
            self.spectral_point_selector.setValue(0)
            self.spectral_point_slider.setRange(0, csi.spectral_points - 1)
            self.spectral_point_slider.setValue(0)
            self.spectrum_x_selector.setRange(0, csi.matrix[0] - 1)
            self.spectrum_x_selector.setValue(csi.matrix[0] // 2)
            self.spectrum_x_slider.setRange(0, csi.matrix[0] - 1)
            self.spectrum_x_slider.setValue(csi.matrix[0] // 2)
            self.spectrum_y_selector.setRange(0, csi.matrix[1] - 1)
            self.spectrum_y_selector.setValue(csi.matrix[1] // 2)
            self.spectrum_y_slider.setRange(0, csi.matrix[1] - 1)
            self.spectrum_y_slider.setValue(csi.matrix[1] // 2)
            for selector in selectors:
                selector.setEnabled(True)
        finally:
            for selector in selectors:
                selector.blockSignals(False)

    def _spectral_view_changed(self, *_):
        if self.result is not None and self.spectroscopic_acquisition is not None:
            self._show_spectroscopic_result(self.result)

    def _selected_csi_repetition(self, values):
        csi = self.spectroscopic_acquisition
        if csi is None or csi.num_repetitions == 1:
            return values
        repetition = min(self.csi_repetition_selector.value(), csi.num_repetitions - 1)
        return np.take(values, repetition, axis=-4)

    def _toggle_split_view(self, enabled):
        enabled = bool(enabled)
        self.view_stack.setCurrentIndex(1 if enabled else 0)
        active = enabled and self.spectroscopic_acquisition is not None
        self.split_image_source.setEnabled(active)
        self.split_signal_source.setEnabled(active)
        if active:
            self._refresh_split_view()

    def _refresh_split_view(self, *_):
        if self._split_csi_data is None:
            return
        self._update_split_view(*self._split_csi_data)

    def _set_csi_voxel(self, x_index, y_index):
        csi = self.spectroscopic_acquisition
        if csi is None:
            return
        x_index = int(np.clip(x_index, 0, csi.matrix[0] - 1))
        y_index = int(np.clip(y_index, 0, csi.matrix[1] - 1))
        controls = (
            (self.spectrum_x_selector, x_index),
            (self.spectrum_x_slider, x_index),
            (self.spectrum_y_selector, y_index),
            (self.spectrum_y_slider, y_index),
        )
        for control, value in controls:
            control.blockSignals(True)
            control.setValue(value)
            control.blockSignals(False)
        if self.result is not None:
            self._show_spectroscopic_result(self.result)
        else:
            self._refresh_split_view()

    def _split_image_clicked(self, event):
        if self._split_csi_data is None or event.button() != Qt.LeftButton:
            return
        view_box = self.split_image_plot.getViewBox()
        if not view_box.sceneBoundingRect().contains(event.scenePos()):
            return
        point = view_box.mapSceneToView(event.scenePos())
        self._set_csi_voxel(round(point.x()), round(point.y()))

    def _update_split_view(self, csi, kspace, spatial_fid, spectra):
        display = signal_display(self.result, self.signal_unit)
        self._set_signal_axis(self.split_signal_plot, display)
        self._split_csi_data = (csi, kspace, spatial_fid, spectra)
        point = min(self.spectral_point_selector.value(), csi.spectral_points - 1)
        x_index = min(self.spectrum_x_selector.value(), csi.matrix[0] - 1)
        y_index = min(self.spectrum_y_selector.value(), csi.matrix[1] - 1)

        if self.split_image_source.currentText() == "K-space":
            values = kspace[..., point]
            title = "CSI k-space"
            image_note = (
                "Click maps the displayed grid index to the corresponding image "
                "voxel selector. K-space coordinates themselves are not voxels."
            )
        else:
            values = spatial_fid[..., point]
            title = "CSI spatial reconstruction"
            image_note = "Click a voxel to update the FID or spectrum."
        if values.ndim == 3:
            image = np.sqrt(np.sum(np.abs(values) ** 2, axis=0))
        else:
            image = np.abs(values)
        self.split_image_item.setImage(np.asarray(image).T, autoLevels=True)
        self.split_image_item.setRect(QRectF(-0.5, -0.5, csi.matrix[0], csi.matrix[1]))
        self.split_image_plot.setTitle(
            f"{title} — FID sample {point}/{csi.spectral_points - 1}"
        )
        self.split_voxel_marker.setData([x_index], [y_index])
        self.split_image_info.setText(
            f"{image_note} {display.note or display.description}"
        )

        self.split_signal_plot.clear()
        if self.split_signal_source.currentText() == "FID":
            voxel_signal = spatial_fid[..., y_index, x_index, :]
            x_values = csi.spectral_time_s * 1000.0
            self.split_signal_plot.setTitle("Spatially reconstructed voxel FID")
            self.split_signal_plot.setLabel("bottom", "Time", "ms")
            self.split_signal_plot.setLimits(xMin=0.0)
        else:
            voxel_signal = spectra[..., y_index, x_index, :]
            x_values = csi.frequency_hz
            self.split_signal_plot.setTitle("Spatially reconstructed voxel spectrum")
            self.split_signal_plot.setLabel("bottom", "Frequency", "Hz")
            self.split_signal_plot.setLimits(xMin=None)
        if voxel_signal.ndim == 2:
            magnitude = np.sqrt(np.sum(np.abs(voxel_signal) ** 2, axis=0))
            self.split_signal_plot.plot(
                x_values, magnitude, pen="w", name="Magnitude (RSS)"
            )
        else:
            self.split_signal_plot.plot(
                x_values, np.abs(voxel_signal), pen="w", name="Magnitude"
            )
            self.split_signal_plot.plot(
                x_values, voxel_signal.real, pen="g", name="Real"
            )
            self.split_signal_plot.plot(
                x_values, voxel_signal.imag, pen="r", name="Imaginary"
            )
        x_mm = ((x_index + 0.5) / csi.matrix[0] - 0.5) * csi.fov_m[0] * 1000
        y_mm = ((y_index + 0.5) / csi.matrix[1] - 0.5) * csi.fov_m[1] * 1000
        self.split_signal_info.setText(
            f"Voxel (x={x_index}, y={y_index}) at ({x_mm:.4g}, {y_mm:.4g}) mm; "
            f"{display.note or display.description}"
        )

    def _show_spectroscopic_result(self, result):
        display = signal_display(result, self.signal_unit)
        result = display_result(result, display)
        self._set_signal_axis(self.signal_plot, display)
        csi = self.spectroscopic_acquisition
        try:
            csi.validate_adc_times(result.adc_times_s)
            if result.adc_gradient_moment_cyc_per_m is not None:
                csi.validate_gradient_moments(result.adc_gradient_moment_cyc_per_m)
            kspace = self._selected_csi_repetition(csi.reshape_signal(result.signal))
            spatial_fid = self._selected_csi_repetition(
                csi.reconstruct_spatial(result.signal, norm=display.image_norm)
            )
            spectra = self._selected_csi_repetition(
                csi.reconstruct_spectra(result.signal, norm=display.image_norm)
                * display.spectrum_scale(csi.spectral_points)
            )
            point = min(self.spectral_point_selector.value(), csi.spectral_points - 1)
            if kspace.ndim == 4:
                kspace_image = np.sqrt(np.sum(np.abs(kspace[..., point]) ** 2, axis=0))
                spatial_image = np.sqrt(
                    np.sum(np.abs(spatial_fid[..., point]) ** 2, axis=0)
                )
                coil_text = f", {kspace.shape[0]} coils (RSS)"
            else:
                kspace_image = np.abs(kspace[..., point])
                spatial_image = np.abs(spatial_fid[..., point])
                coil_text = ""
            self.kspace_view.setImage(np.log1p(kspace_image).T, autoLevels=True)
            self.reconstruction_view.setImage(spatial_image.T, autoLevels=True)
            self._update_zoom_label(self.kspace_view, self.kspace_zoom_info)
            self._update_zoom_label(
                self.reconstruction_view, self.reconstruction_zoom_info
            )
            time_ms = csi.spectral_time_s[point] * 1000.0
            self.kspace_info.setText(
                f"CSI log(1+|k|), grid={csi.matrix[1]}×{csi.matrix[0]}, "
                f"FID sample={point} ({time_ms:.4g} ms){coil_text}; "
                f"{display.note or display.description}"
            )
            self.reconstruction_info.setText(
                f"CSI spatial |IFFT2| at FID sample {point}; "
                f"min={display.format_value(spatial_image.min())}, "
                f"max={display.format_value(spatial_image.max())}"
                f"{coil_text}; {display.note or display.description}; "
                "spectral FFT is shown in the signal tab"
            )

            x_index = min(self.spectrum_x_selector.value(), csi.matrix[0] - 1)
            y_index = min(self.spectrum_y_selector.value(), csi.matrix[1] - 1)
            voxel_spectrum = spectra[..., y_index, x_index, :]
            self.signal_plot.clear()
            self.signal_plot.setTitle("Spatially reconstructed CSI spectrum")
            self.signal_plot.setLabel("bottom", "Frequency", "Hz")
            self.signal_plot.setLimits(xMin=None, xMax=None)
            if voxel_spectrum.ndim == 2:
                magnitude = np.sqrt(np.sum(np.abs(voxel_spectrum) ** 2, axis=0))
                self.signal_plot.plot(
                    csi.frequency_hz, magnitude, pen="w", name="Magnitude (RSS)"
                )
            else:
                magnitude = np.abs(voxel_spectrum)
                self.signal_plot.plot(
                    csi.frequency_hz, magnitude, pen="w", name="Magnitude"
                )
                self.signal_plot.plot(
                    csi.frequency_hz, voxel_spectrum.real, pen="g", name="Real"
                )
                self.signal_plot.plot(
                    csi.frequency_hz, voxel_spectrum.imag, pen="r", name="Imaginary"
                )
            x_mm = ((x_index + 0.5) / csi.matrix[0] - 0.5) * csi.fov_m[0] * 1000
            y_mm = ((y_index + 0.5) / csi.matrix[1] - 0.5) * csi.fov_m[1] * 1000
            self.spectrum_info.setText(
                f"Voxel (x={x_index}, y={y_index}) at ({x_mm:.4g}, {y_mm:.4g}) mm; "
                f"repetition={self.csi_repetition_selector.value()}; "
                f"BW={csi.spectral_bandwidth_hz:.6g} Hz; "
                f"resolution={csi.spectral_resolution_hz:.6g} Hz; "
                f"{display.note or display.description}"
            )
            self._update_split_view(csi, kspace, spatial_fid, spectra)
            if not self._csi_click_view_initialized:
                self._csi_click_view_initialized = True
                self.split_view_checkbox.setChecked(True)
        except Exception as exc:
            self.kspace_view.clear()
            self.reconstruction_view.clear()
            self.signal_plot.clear()
            message = f"CSI reconstruction unavailable: {exc}"
            self.kspace_info.setText(message)
            self.reconstruction_info.setText(message)
            self.spectrum_info.setText(message)

    def _frame_changed(self, *_):
        selected = self.frame_selector.currentData()
        if selected is not None:
            self.frame_slider.blockSignals(True)
            self.frame_slider.setValue(int(selected))
            self.frame_slider.blockSignals(False)
            self.frame_value_label.setText(self.frame_selector.currentText())
        if self.result is not None:
            if self.spiral_acquisition is not None:
                self._show_spiral_result(self.result)
            else:
                self._show_cartesian_result(self.result)

    def _frame_slider_changed(self, frame):
        combo_index = self.frame_selector.findData(int(frame))
        if combo_index >= 0:
            self.frame_selector.setCurrentIndex(combo_index)
            self.frame_value_label.setText(self.frame_selector.itemText(combo_index))

    def _show_spiral_result(self, result):
        spiral = self.spiral_acquisition
        if spiral is None:
            return
        try:
            display = signal_display(result, self.signal_unit)
            result = display_result(result, display)
            noise_result = noise_only_result(result) if display.snr else None
            selected = self.frame_selector.currentData()
            selected = 0 if selected is None else int(selected)
            frames = (
                range(spiral.num_frames)
                if selected < 0
                else (min(selected, spiral.num_frames - 1),)
            )
            views = []
            coil_text = ""
            for frame in frames:
                kspace = spiral.grid_kspace(result, frame)
                if kspace.ndim == 3:
                    kspace_magnitude = np.sqrt(np.sum(np.abs(kspace) ** 2, axis=0))
                    image = spiral.reconstruct(result, frame, coil_combine="rss")
                    coil_text = f", {kspace.shape[0]} coils (RSS)"
                else:
                    kspace_magnitude = np.abs(kspace)
                    image = np.abs(spiral.reconstruct(result, frame))
                if noise_result is not None:
                    sigma = realized_noise_std(spiral.reconstruct(noise_result, frame))
                    if not np.isfinite(sigma) or sigma <= 0:
                        raise ValueError("Cannot estimate spiral image noise std")
                    image = image / sigma
                views.append((np.asarray(kspace_magnitude), np.asarray(image)))
            kspace_display = self._montage([view[0] for view in views])
            image_display = self._montage([view[1] for view in views])
            frame_text = (
                f", montage of {spiral.num_frames} frames"
                if selected < 0
                else f", {spiral.frame_label(selected)}"
            )
            self.kspace_view.setImage(np.log1p(kspace_display).T, autoLevels=True)
            self.reconstruction_view.setImage(np.abs(image_display).T, autoLevels=True)
            self._update_zoom_label(self.kspace_view, self.kspace_zoom_info)
            self._update_zoom_label(
                self.reconstruction_view, self.reconstruction_zoom_info
            )
            self.kspace_info.setText(
                f"2D spiral samples ({spiral.reconstruction_label}) on "
                f"{spiral.matrix[1]}×{spiral.matrix[0]}{coil_text}{frame_text}; "
                f"{display.note or display.description}"
            )
            self.reconstruction_info.setText(
                f"Spiral {spiral.reconstruction_label}, "
                f"min={display.format_value(np.min(np.abs(image_display)))}, "
                f"max={display.format_value(np.max(np.abs(image_display)))}"
                f"{coil_text}{frame_text}; slice-selective 2D frames (no kz encoding); "
                f"{display.note or display.description}"
                + (
                    "; image σ estimated per frame from this noise realization "
                    "(global RMS; spatial noise can vary)"
                    if display.snr
                    else ""
                )
            )
        except Exception as exc:
            self.kspace_view.clear()
            self.reconstruction_view.clear()
            message = f"Spiral reconstruction unavailable: {exc}"
            self.kspace_info.setText(message)
            self.reconstruction_info.setText(message)

    def _show_cartesian_result(self, result):
        display = signal_display(result, self.signal_unit)
        if self.acquisition is None:
            self.kspace_view.clear()
            self.reconstruction_view.clear()
            message = (
                "Inspect the excitation volume under Spatial Magnetization."
                if not result.adc_times_s.size
                else "No Cartesian acquisition metadata"
            )
            self.kspace_info.setText(message)
            self.reconstruction_info.setText(message)
            return
        if self.acquisition_volumes is not None:
            self._show_cartesian_volume_result(result)
            return
        try:
            selected_frame = self.frame_selector.currentData()
            selected_frame = 0 if selected_frame is None else int(selected_frame)
            if self.acquisition_frames is not None and selected_frame < 0:
                frame_views = [
                    self._cartesian_frame_views(result, frame)
                    for frame in range(self.acquisition_frames.num_frames)
                ]
                kspace_magnitude = self._montage([item[0] for item in frame_views])
                image = self._montage([item[1] for item in frame_views])
                acquisition = frame_views[0][2]
                coil_text = frame_views[0][3]
                frame_text = f", montage of {self.acquisition_frames.num_frames} frames"
            else:
                frame = max(0, selected_frame)
                kspace_magnitude, image, acquisition, coil_text = (
                    self._cartesian_frame_views(result, frame)
                )
                frame_text = (
                    f", {self.acquisition_frames.frame_label(frame)}"
                    if self.acquisition_frames is not None
                    else ""
                )
            self.kspace_view.setImage(np.log1p(kspace_magnitude).T, autoLevels=True)
            self.reconstruction_view.setImage(
                np.asarray(np.abs(image)).T, autoLevels=True
            )
            self._update_zoom_label(self.kspace_view, self.kspace_zoom_info)
            self._update_zoom_label(
                self.reconstruction_view, self.reconstruction_zoom_info
            )
            self.kspace_info.setText(
                f"2D log(1+|k|), grid={acquisition.phase_matrix}×"
                f"{acquisition.read_matrix}{coil_text}{frame_text}; "
                f"{display.note or display.description}"
            )
            if self.acquisition_volumes is not None:
                z_note = (
                    "; xy-IFFT hybrid-space plane I(x,y,kz); "
                    "validated 3D IFFT available in export"
                )
            elif (
                self.acquisition_frames is not None
                and "slice" in self.acquisition_frames.varying_axes
            ):
                z_note = "; slice-selective 2D frames (no kz encoding)"
            elif self.phantom.ndim == 3 and self.phantom.shape[2] > 1:
                z_note = "; z-integrated signal (no kz encoding)"
            else:
                z_note = "; no kz encoding"
            self.reconstruction_info.setText(
                f"2D |IFFT2|, min={display.format_value(np.min(np.abs(image)))}, "
                f"max={display.format_value(np.max(np.abs(image)))}{coil_text}{frame_text}{z_note}; {display.note or display.description}"
            )
        except Exception as exc:
            self.kspace_view.clear()
            self.reconstruction_view.clear()
            message = f"Cartesian reconstruction unavailable: {exc}"
            self.kspace_info.setText(message)
            self.reconstruction_info.setText(message)

    def _show_cartesian_volume_result(self, result):
        display = signal_display(result, self.signal_unit)
        try:
            selected = self.frame_selector.currentData()
            selected = 0 if selected is None else int(selected)
            if selected < 0:
                views = [
                    self._cartesian_volume_views(result, volume)
                    for volume in range(self.acquisition_volumes.num_volumes)
                ]
                kspace_magnitude = self._montage([item[0] for item in views])
                image = self._montage([item[1] for item in views])
                coil_text = views[0][2]
                volume_text = (
                    f", montage of {self.acquisition_volumes.num_volumes} volumes"
                )
            else:
                volume = min(selected, self.acquisition_volumes.num_volumes - 1)
                kspace_magnitude, image, coil_text = self._cartesian_volume_views(
                    result, volume
                )
                volume_text = f", {self.acquisition_volumes.volume_label(volume)}"
            self.kspace_view.setImage(np.log1p(kspace_magnitude).T, autoLevels=True)
            self.reconstruction_view.setImage(np.asarray(image).T, autoLevels=True)
            self._update_zoom_label(self.kspace_view, self.kspace_zoom_info)
            self._update_zoom_label(
                self.reconstruction_view, self.reconstruction_zoom_info
            )
            nx, ny, nz = self.acquisition_volumes.matrix
            read_axis, phase_axis, partition_axis = (
                self.acquisition_volumes.encoding_frame.axis_codes
            )
            self.kspace_info.setText(
                f"3D log(1+|k|), central partition ({partition_axis}) plane, "
                f"grid={nz}×{ny}×{nx}; read={read_axis}, phase={phase_axis}"
                f"{coil_text}{volume_text}; {display.note or display.description}"
            )
            z_index = nz // 2
            z_mm = ((z_index + 0.5) / nz - 0.5) * self.acquisition_volumes.fov_z_m * 1e3
            partition_scanner_axis, partition_sign = (
                self.acquisition_volumes.encoding_frame.axis_and_sign("partition")
            )
            scanner_position_mm = partition_sign * z_mm
            self.reconstruction_info.setText(
                f"3D |IFFT3|, central {partition_scanner_axis}="
                f"{scanner_position_mm:.4g} mm, "
                f"min={display.format_value(np.min(image))}, "
                f"max={display.format_value(np.max(image))}"
                f"{coil_text}{volume_text}; {display.note or display.description}"
            )
        except Exception as exc:
            self.kspace_view.clear()
            self.reconstruction_view.clear()
            message = f"Cartesian 3D reconstruction unavailable: {exc}"
            self.kspace_info.setText(message)
            self.reconstruction_info.setText(message)

    def _cartesian_volume_views(self, result, volume):
        display = signal_display(result, self.signal_unit)
        result = display_result(result, display)
        kspace = self.acquisition_volumes.to_cartesian_kspace(result, volume)
        if kspace.ndim == 4:
            kspace_magnitude = np.sqrt(np.sum(np.abs(kspace) ** 2, axis=0))
            image = self.acquisition_volumes.reconstruct(
                result, volume, norm=display.image_norm, coil_combine="rss"
            )
            coil_text = f", {kspace.shape[0]} coils (RSS)"
        else:
            kspace_magnitude = np.abs(kspace)
            image = np.abs(
                self.acquisition_volumes.reconstruct(
                    result, volume, norm=display.image_norm
                )
            )
            coil_text = ""
        centre = self.acquisition_volumes.partition_matrix // 2
        return (
            np.asarray(kspace_magnitude[centre]),
            np.asarray(np.abs(image[centre])),
            coil_text,
        )

    def _cartesian_frame_views(self, result, frame):
        display = signal_display(result, self.signal_unit)
        result = display_result(result, display)
        if self.acquisition_frames is not None:
            acquisition = self.acquisition_frames.acquisitions[frame]
            kspace = self.acquisition_frames.to_cartesian_kspace(result, frame)
        else:
            acquisition = self.acquisition
            kspace = result.to_cartesian_kspace(acquisition)
        if kspace.ndim == 3:
            kspace_magnitude = np.sqrt(np.sum(np.abs(kspace) ** 2, axis=0))
            if self.acquisition_frames is not None:
                image = self.acquisition_frames.reconstruct(
                    result, frame, norm=display.image_norm, coil_combine="rss"
                )
            else:
                image = result.reconstruct_cartesian(
                    acquisition, norm=display.image_norm, coil_combine="rss"
                )
            coil_text = f", {kspace.shape[0]} coils (RSS)"
        else:
            kspace_magnitude = np.abs(kspace)
            if self.acquisition_frames is not None:
                image = np.abs(
                    self.acquisition_frames.reconstruct(
                        result, frame, norm=display.image_norm
                    )
                )
            else:
                image = np.abs(
                    result.reconstruct_cartesian(acquisition, norm=display.image_norm)
                )
            coil_text = ""
        return (
            np.asarray(kspace_magnitude),
            np.asarray(np.abs(image)),
            acquisition,
            coil_text,
        )

    @staticmethod
    def _montage(images, *, maximum_columns=4, gap=1):
        arrays = [np.asarray(image) for image in images]
        if not arrays or any(array.ndim != 2 for array in arrays):
            raise ValueError("montage requires at least one 2D image")
        columns = min(len(arrays), int(maximum_columns))
        rows = int(np.ceil(len(arrays) / columns))
        height = max(array.shape[0] for array in arrays)
        width = max(array.shape[1] for array in arrays)
        canvas = np.zeros(
            (
                rows * height + (rows - 1) * gap,
                columns * width + (columns - 1) * gap,
            ),
            dtype=np.result_type(*arrays),
        )
        for index, array in enumerate(arrays):
            row, column = divmod(index, columns)
            y = row * (height + gap)
            x = column * (width + gap)
            canvas[y : y + array.shape[0], x : x + array.shape[1]] = array
        return canvas

    def _failed(self, message):
        self._reset_run_controls()
        loop_running = self._parameter_loop_state is not None
        if loop_running:
            self._finish_parameter_loop(
                cancelled=message == "Simulation cancelled",
                error="" if message == "Simulation cancelled" else str(message),
            )
        else:
            self.status.setText(message)
        if message != "Simulation cancelled":
            self._show_simulation_failure("Sequence simulation failed", message)

    def _show_simulation_failure(self, title, message):
        """Route RAM rejections to the application's actionable warning dialog."""
        message = str(message)
        window = self.window()
        show_memory_warning = getattr(window, "_show_memory_limit_warning", None)
        if message.startswith(MEMORY_ERROR_PREFIX) and callable(show_memory_warning):
            show_memory_warning(message)
            return
        QMessageBox.critical(self, str(title), message)

    def _reset_run_controls(self, *, completed=False, elapsed_s=None):
        self.receiver_noise.setEnabled(True)
        self.run_button.setEnabled(
            self._parameter_loop_state is None
            and self.program is not None
            and self.object_source.currentIndex() != 2
        )
        self.parameter_loop_button.setEnabled(
            self._parameter_loop_state is None
            and isinstance(
                self.parameter_loop_parameter.currentData(),
                _SequenceLoopParameter,
            )
        )
        self.cancel_button.setEnabled(False)
        self._show_run_end(self._simulation_started_at, completed, elapsed_s)
        self._simulation_started_at = None
        self._simulation_started_at_utc = None

    def _show_run_end(self, started_at, completed, elapsed_s=None):
        """Show the outcome of the run in the run area and stop its estimate."""
        if self._parameter_loop_state is None:
            self.simulation_time_timer.stop()
        if elapsed_s is None and started_at is not None:
            elapsed_s = max(0.0, time.monotonic() - started_at)
        if completed:
            self.progress.setValue(self.progress.maximum())
            if elapsed_s is None:
                self.progress.setFormat("100% · Complete")
            else:
                self.progress.setFormat(
                    f"100% · Complete in {_format_duration(elapsed_s)}"
                )
        else:
            self.progress.setRange(0, 100)
            self.progress.setValue(0)
            self.progress.setFormat(
                "Stopped"
                if elapsed_s is None
                else f"Stopped after {_format_duration(elapsed_s)}"
            )
        self._run_progress = None

    def export_results(self):
        """Open the sequence export dialog (also used by File > Export)."""
        self._export_results()

    def _export_results(self):
        if self.object_source.currentIndex() == 2 and self.probe_result is not None:
            self._export_probe_results()
            return
        if self.result is None:
            QMessageBox.warning(self, "No result", "Run a simulation first.")
            return
        request = self._prompt_export_request()
        if request is None:
            return
        existing = existing_export_targets(request)
        if existing:
            names = "\n".join(str(path) for path in existing[:8])
            more = f"\n... and {len(existing) - 8} more" if len(existing) > 8 else ""
            answer = QMessageBox.question(
                self,
                "Replace existing export?",
                f"These outputs already exist and will be replaced:\n{names}{more}",
                QMessageBox.Yes | QMessageBox.No,
                QMessageBox.No,
            )
            if answer != QMessageBox.Yes:
                return
            request = replace(request, overwrite=True)
        QApplication.setOverrideCursor(Qt.WaitCursor)
        try:
            report = perform_sequence_export(
                request,
                self.result,
                program=self.program,
                phantom=self.phantom,
                acquisition=self.acquisition,
                acquisition_frames=self.acquisition_frames,
            )
        except Exception as exc:
            QApplication.restoreOverrideCursor()
            QMessageBox.critical(self, "Export failed", str(exc))
            return
        QApplication.restoreOverrideCursor()
        QMessageBox.information(self, "Export complete", report.summary_text())

    def _prompt_export_request(self):
        """Show the export dialog and return its request (``None`` if cancelled)."""

        try:
            matrix, fov_m = self._default_bruker_spatial_metadata()
        except Exception:
            matrix, fov_m = (1, 1), (0.1, 0.1)
        try:
            profile_method, slice_thickness_mm, raw_data_files = (
                self._default_bruker_export_profile()
            )
        except Exception:
            profile_method, slice_thickness_mm, raw_data_files = (None, 1.0, None)
        method = profile_method if profile_method != "Bruker:RARE" else None
        if method is None:
            try:
                method = suggest_bruker_method(
                    self.result,
                    acquisition=self.acquisition,
                    acquisition_frames=self.acquisition_frames,
                )
            except Exception:
                method = "Bruker:FLASH"
        scan_name = "BlochSimulator sequence"
        if self.program is not None and getattr(self.program, "source", None):
            scan_name = f"BlochSimulator {Path(self.program.source).name}"
        dialog = SequenceExportDialog(
            self,
            directory=self._export_directory(),
            formats=getattr(self, "_last_export_formats", ("netcdf", "notebook")),
            suggested_method=method,
            scan_name=scan_name,
            matrix=matrix,
            fov_m=fov_m,
            slice_thickness_mm=slice_thickness_mm,
            raw_data_files=raw_data_files,
            template=getattr(self, "_export_template", None),
        )
        if dialog.exec_() != QDialog.Accepted:
            return None
        request = dialog.request()
        self._export_template = dialog.template()
        self._last_export_formats = request.formats
        return request

    def _open_reconstruction_result(self):
        filename, _ = QFileDialog.getOpenFileName(
            self,
            "Open sequence result or spin probe",
            str(self._export_directory()),
            "Results (*.nc *.npz);;xarray NetCDF (*.nc);;NumPy archive (*.npz)",
        )
        if not filename:
            return
        self.open_result_file(filename)

    def open_result_file(self, filename):
        """Show an exported result in the Explorer, or a spin probe in its tab."""
        path = Path(filename)
        try:
            probe = SequenceProbeResult.load(path)
        except Exception:
            probe = None
        try:
            if probe is not None:
                self._show_loaded_probe_result(probe, path)
                return True
            from ..sequence.reconstruction import load_reconstruction_dataset

            dataset = load_reconstruction_dataset(path)
            self.reconstruction_explorer.set_dataset(dataset, source=str(path))
            self._mark_result_tab_ready(self.reconstruction_explorer_tab_index, True)
            self.views.setCurrentIndex(self.reconstruction_explorer_tab_index)
            self._status_update(f"Opened result {path.name}")
            return True
        except Exception as exc:
            QMessageBox.critical(self, "Open result failed", str(exc))
            return False

    def _show_loaded_probe_result(self, result, path):
        """Show a spin probe read from disk in the Spin Probe tab."""
        self._stop_probe_playback()
        self.probe_result = result
        self.probe_status.setText(f"Spin probe loaded from {path.name}")
        # A loaded probe belongs to its file, not to the current sequence.
        self._probe_sequence_revision = self._sequence_revision
        self._mark_result_tab_ready(self.spin_probe_tab_index, True)
        self._update_probe_stale_warning()
        self._show_probe_result()
        self.export_button.setEnabled(True)
        self.views.setCurrentIndex(self.spin_probe_tab_index)
        self._status_update(f"Opened spin probe {path.name}")

    def _default_bruker_spatial_metadata(self):
        acquisition = self.acquisition
        if acquisition is not None:
            return (
                (acquisition.read_matrix, acquisition.phase_matrix),
                acquisition.fov_m,
            )
        spiral = self.spiral_acquisition
        if spiral is None and self.result is not None:
            try:
                spiral = self.result.spiral_acquisition
            except Exception:
                spiral = None
        if spiral is not None:
            return (spiral.matrix, spiral.fov_m)
        spectroscopy = self.spectroscopic_acquisition
        if spectroscopy is None and self.result is not None:
            try:
                spectroscopy = self.result.spectroscopic_acquisition
            except Exception:
                spectroscopy = None
        if spectroscopy is not None:
            return (spectroscopy.matrix, spectroscopy.fov_m)
        if self.phantom is not None and hasattr(self.phantom, "fov"):
            fov = tuple(float(value) for value in self.phantom.fov)
            if len(fov) >= 2:
                return ((self.result.signal.shape[-1], 1), (fov[0], fov[1]))
            if len(fov) == 1:
                return ((self.result.signal.shape[-1], 1), (fov[0], fov[0]))
        return ((self.result.signal.shape[-1], 1), (1.0, 1.0))

    def _default_bruker_export_profile(self):
        spectroscopy = self.spectroscopic_acquisition
        if spectroscopy is None and self.result is not None:
            try:
                spectroscopy = self.result.spectroscopic_acquisition
            except Exception:
                spectroscopy = None

        definitions = {}
        if self.program is not None:
            candidate = self.program.metadata.get("definitions", {})
            if isinstance(candidate, dict):
                definitions = candidate

        slice_thickness_mm = 1.0
        try:
            fov = np.asarray(definitions.get("FOV", ()), dtype=float).reshape(-1)
        except (TypeError, ValueError):
            fov = np.empty(0, dtype=float)
        if fov.size >= 3 and np.isfinite(fov[2]) and fov[2] > 0:
            slice_thickness_mm = float(fov[2]) * 1000.0
        elif spectroscopy is not None and hasattr(self, "csi_slice_thickness_mm"):
            slice_thickness_mm = float(self.csi_slice_thickness_mm.value())

        if spectroscopy is None:
            return ("Bruker:RARE", slice_thickness_mm, "fid")

        order = str(definitions.get("PhaseEncodingOrder", "")).strip().lower()
        if not order:
            n_x, n_y = spectroscopy.matrix
            indices = tuple(
                index
                for index, repetition in zip(
                    spectroscopy.encoding_indices,
                    spectroscopy.repetition_indices,
                )
                if repetition == 0
            )
            radii = np.asarray(
                [
                    np.hypot(
                        (x - n_x // 2) / spectroscopy.fov_m[0],
                        (y - n_y // 2) / spectroscopy.fov_m[1],
                    )
                    for x, y in indices
                ],
                dtype=float,
            )
            if radii.size and np.all(np.diff(radii) >= -1e-12):
                order = "centric"

        # Older sequences call the elliptical-centric CSI order "centric".
        luca_csi4 = order in ("centric", ELLIPTICAL_CENTRIC)
        method = "User:lucaCSI4" if luca_csi4 else "Bruker:CSI"
        return (method, slice_thickness_mm, "both")
