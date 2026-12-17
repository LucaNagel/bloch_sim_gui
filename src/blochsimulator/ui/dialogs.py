from PyQt5.QtCore import Qt
from PyQt5.QtGui import QColor, QIcon, QPixmap
from PyQt5.QtWidgets import (
    QColorDialog,
    QDialog,
    QVBoxLayout,
    QFormLayout,
    QLabel,
    QComboBox,
    QDoubleSpinBox,
    QSpinBox,
    QDialogButtonBox,
    QFileDialog,
    QInputDialog,
    QMessageBox,
    QCheckBox,
    QHBoxLayout,
    QLineEdit,
    QPushButton,
    QTabWidget,
    QWidget,
)
from math import prod
from typing import Mapping, Optional
from pathlib import Path

from ..memory import MemoryPolicy, format_bytes, resolve_memory_budget
from ..kernel_capabilities import detect_kernel_capabilities, resolve_kernel_request
from ..sequence.scanner import ScannerParameters
from ..units import NUCLEUS_GAMMA_HZ_PER_T
from .default_settings import (
    DEFAULT_SEQUENCE_TIMESTEP_PRESET,
    DEFAULT_SEQUENCE_TIMESTEP_US,
    SEQUENCE_TIMESTEP_PRESETS,
    SEQUENCE_TIMESTEP_TOOLTIP,
    WorkspaceDefaults,
)
from .styles import (
    INTERFACE_STYLE_CHOICES,
    INTERFACE_STYLE_DEFAULT,
    normalize_interface_style,
)
from ..sequence.signal_units import SIGNAL_UNITS, normalize_signal_unit
from .theme import ACCENT_CHOICES, ACCENT_DEFAULT, normalize_accent, set_tone


class SettingsDialog(QDialog):
    """Configure persistent application, scanner and simulation settings."""

    MODES = (
        ("Automatic reserve (recommended)", "automatic"),
        ("Custom free-memory reserve", "custom_reserve"),
        ("Fixed simulation limit", "fixed_limit"),
    )
    # Offered kernels must match GUI_*_KERNEL_NAMES in kernel_capabilities.py.
    # Other kernels (dynamic "numpy" and "reference") remain available from
    # Python for benchmarks and validation.
    SEQUENCE_KERNELS = (
        ("Production (recommended)", "production"),
        ("Apple Metal GPU (fast, mixed-DS)", "metal"),
        ("Fast CPU SIMD (fast, FP32)", "cpu_fast"),
    )
    SEQUENCE_KERNEL_EXTRAS = (("Strict reference (validation)", "strict_reference"),)
    DYNAMIC_SEQUENCE_KERNELS = (
        ("Production (recommended)", "production"),
        ("Apple Metal GPU (fast, mixed-DS)", "metal"),
    )
    DYNAMIC_SEQUENCE_KERNEL_EXTRAS = ()
    SEQUENCE_KERNEL_TOOLTIPS = {
        "production": (
            "Recommended for ordinary Bloch simulations. Runs on the Float64 "
            "spin-major executor that also runs dynamic phantoms, with multiple "
            "CPU workers. Objects it cannot run fall back to Strict reference "
            "with a warning."
        ),
        "metal": (
            "Native Apple Silicon GPU backend using compact sequence bytecode, "
            "zero-atomic deterministic reduction, and mixed double-single phase "
            "arithmetic (typical NRMSE < 1e-4 vs Float64). Supports continuous "
            "T1/T2 maps without group batching. Falls back safely to Fast CPU "
            "SIMD when no Metal GPU is present."
        ),
        "cpu_fast": (
            "Accelerated multi-threaded CPU SIMD bytecode kernel with vectorized "
            "trigonometric/exponential evaluation, readout phasor recurrence, "
            "and direct per-spin T1/T2 support (typical NRMSE < 1e-4 vs Float64)."
        ),
        "strict_reference": (
            "Validation option. Uses a separately compiled Float64 C kernel "
            "without fast-math or floating-point contraction that rotates each "
            "constant RF sample exactly. It is slower and not intended as a "
            "speed setting. The physical reference for static simulations is "
            "the Python Gold reference used by the validation tests."
        ),
    }
    DYNAMIC_SEQUENCE_KERNEL_TOOLTIPS = {
        "production": (
            "Recommended for dynamic spectral simulations. Uses a compiled complete "
            "plan for supported two-pool and multi-pool models, including spatial "
            "transmit sensitivity and inflow, and automatically enables multiple CPU "
            "workers. Unsupported cases fall back safely to the compiled "
            "interval-wise path or to NumPy."
        ),
        "metal": (
            "Native Apple Silicon GPU backend for multi-pool dynamic phantoms "
            "(1-6 pools, including MousePerfusionPhantom, spatial arrival delays, "
            "washout, contrast relaxation, spatial Tx, multi-coil Rx, and GPU-cached "
            "RF propagators). Uses mixed double-single phase and longitudinal "
            "arithmetic (typical NRMSE < 1e-4 vs Float64) with zero-atomic "
            "deterministic reduction. Falls back safely to CPU Production when "
            "no Metal GPU is present."
        ),
    }
    SEQUENCE_TIMESTEP_PRESETS = SEQUENCE_TIMESTEP_PRESETS
    SPOILER_MODES = (
        ("Ideal crusher (fast, current behavior)", "ideal"),
        ("Gradient waveform (subvoxel spins)", "gradient"),
    )
    SPIN_SAMPLING_METHODS = (
        ("Regular midpoint grid", "midpoint"),
        ("Jittered stratified points (per voxel)", "stratified"),
    )

    @classmethod
    def _add_kernel_choices(cls, combo, primary, extras, tooltips):
        """Populate a kernel selector with recommended and extra choices."""
        for label, kernel in primary:
            combo.addItem(label, kernel)
            combo.setItemData(combo.count() - 1, tooltips[kernel], Qt.ToolTipRole)
        if extras:
            combo.insertSeparator(combo.count())
        for label, kernel in extras:
            combo.addItem(label, kernel)
            combo.setItemData(combo.count() - 1, tooltips[kernel], Qt.ToolTipRole)

    @staticmethod
    def _annotate_kernel_capabilities(combo, capabilities):
        """Append runtime availability and fallback behavior to each tooltip."""
        for index in range(combo.count()):
            kernel = combo.itemData(index)
            capability = capabilities.get(kernel)
            if capability is None:
                continue
            tooltip = str(combo.itemData(index, Qt.ToolTipRole) or "").rstrip()
            if capability.available:
                device_name = (capability.details or {}).get("device_name")
                if device_name:
                    status = f"Current capability: available ({device_name})."
                else:
                    status = "Current capability: available in this installation."
            elif capability.fallback_supported:
                status = (
                    "Current accelerator capability: unavailable"
                    f" ({capability.reason}). A request remains safe and uses the "
                    "documented CPU fallback."
                )
            else:
                status = (
                    "Current capability: unavailable"
                    f" ({capability.reason}). Rebuild the required extension before use."
                )
                item = combo.model().item(index)
                if item is not None:
                    item.setEnabled(False)
            combo.setItemData(index, f"{tooltip} {status}", Qt.ToolTipRole)

    @staticmethod
    def _recommended_sequence_field(control, hint, object_name):
        """Place a loaded-sequence recommendation beside one settings control."""
        container = QWidget()
        field_layout = QHBoxLayout(container)
        field_layout.setContentsMargins(0, 0, 0, 0)
        field_layout.setSpacing(10)
        field_layout.addWidget(control, 1)
        recommendation = QLabel(str(hint))
        recommendation.setObjectName(object_name)
        recommendation.setWordWrap(True)
        set_tone(recommendation, "accent", "font-size: 11px;")
        recommendation.setVisible(bool(hint))
        field_layout.addWidget(recommendation, 1)
        return container, recommendation

    def __init__(
        self,
        policy: MemoryPolicy,
        export_directory: Path,
        tooltips_enabled: bool,
        parent=None,
        initial_tab: str = "general",
        sequence_live_progress_enabled: bool = True,
        sequence_kernel: str = "production",
        dynamic_sequence_kernel: str = "production",
        sequence_timestep_preset: str = DEFAULT_SEQUENCE_TIMESTEP_PRESET,
        sequence_timestep_us: float = DEFAULT_SEQUENCE_TIMESTEP_US,
        sequence_spoiler_mode: str = "ideal",
        subvoxel_spin_counts=(1, 1, 9),
        subvoxel_sampling_method: str = "midpoint",
        loaded_pulseq_recommendation: Optional[dict] = None,
        thread_mode: str = "automatic",
        manual_thread_count: int = 4,
        animation_memory_budget_mib: float = 512.0,
        detected_thread_count: Optional[int] = None,
        scanner_parameters: Optional[ScannerParameters] = None,
        scanner_profiles: Optional[Mapping[str, ScannerParameters]] = None,
        workspace_defaults: Optional[WorkspaceDefaults] = None,
        interface_style: str = INTERFACE_STYLE_DEFAULT,
        sequence_section_titles_bold: bool = True,
        sequence_timing_visible: bool = False,
        color_accents: bool = True,
        signal_unit: str = "physical",
        accent_color: str = ACCENT_DEFAULT,
    ):
        super().__init__(parent)
        scanner_parameters = ScannerParameters.from_mapping(scanner_parameters)
        workspace_defaults = workspace_defaults or WorkspaceDefaults()
        loaded_pulseq_recommendation = (
            dict(loaded_pulseq_recommendation)
            if isinstance(loaded_pulseq_recommendation, dict)
            else None
        )
        if loaded_pulseq_recommendation is not None:
            sequence_spoiler_mode = "gradient"
            recommended_method = loaded_pulseq_recommendation.get("sampling_method")
            if recommended_method in {"midpoint", "stratified"}:
                subvoxel_sampling_method = recommended_method
            recommended_counts = loaded_pulseq_recommendation.get("counts_xyz")
            if (
                isinstance(recommended_counts, (tuple, list))
                and len(recommended_counts) == 3
            ):
                try:
                    validated_counts = tuple(int(value) for value in recommended_counts)
                except (TypeError, ValueError):
                    validated_counts = ()
                if len(validated_counts) == 3 and all(
                    1 <= value <= 128 for value in validated_counts
                ):
                    subvoxel_spin_counts = validated_counts
                    loaded_pulseq_recommendation["counts_xyz"] = validated_counts
                else:
                    loaded_pulseq_recommendation["counts_xyz"] = None
            else:
                loaded_pulseq_recommendation["counts_xyz"] = None
        self.loaded_pulseq_recommendation = loaded_pulseq_recommendation
        self.setWindowTitle("Settings")
        self.setMinimumWidth(600)

        layout = QVBoxLayout(self)
        self.tabs = QTabWidget()
        self.tabs.setObjectName("settings_tabs")
        layout.addWidget(self.tabs)

        general_tab = QWidget()
        general_form = QFormLayout(general_tab)
        export_layout = QHBoxLayout()
        self.export_directory_edit = QLineEdit(str(export_directory))
        self.export_directory_edit.setObjectName("default_export_directory")
        self.export_directory_edit.setToolTip(
            "Default folder offered for projects, results, generated Pulseq files, "
            "images, animations, data and notebooks."
        )
        export_layout.addWidget(self.export_directory_edit, 1)
        self.export_browse_button = QPushButton("Browse...")
        self.export_browse_button.setToolTip(
            "Choose an existing folder as the default export location."
        )
        self.export_browse_button.clicked.connect(self._browse_export_directory)
        export_layout.addWidget(self.export_browse_button)
        general_form.addRow("Default export directory:", export_layout)
        self.tabs.addTab(general_tab, "General")

        defaults_tab = QWidget()
        defaults_form = QFormLayout(defaults_tab)

        self.sequence_fov_spins = []
        for axis, value in zip("XYZ", workspace_defaults.sequence_fov_mm):
            spin = QDoubleSpinBox()
            spin.setObjectName(f"default_sequence_fov_{axis.lower()}_mm")
            spin.setRange(0.1, 10000.0)
            spin.setDecimals(3)
            spin.setSuffix(" mm")
            spin.setValue(float(value))
            spin.setToolTip(
                f"Default {axis}-axis FOV for generated sequences and the built-in quick object."
            )
            defaults_form.addRow(f"Sequence FOV {axis}:", spin)
            self.sequence_fov_spins.append(spin)

        self.phantom_fov_spins = []
        for axis, value in zip("XYZ", workspace_defaults.phantom_fov_mm):
            spin = QDoubleSpinBox()
            spin.setObjectName(f"default_phantom_fov_{axis.lower()}_mm")
            spin.setRange(0.01, 1000.0)
            spin.setDecimals(3)
            spin.setSuffix(" mm")
            spin.setValue(float(value))
            spin.setToolTip(f"Default {axis}-axis FOV for newly designed phantoms.")
            defaults_form.addRow(f"Phantom FOV {axis}:", spin)
            self.phantom_fov_spins.append(spin)

        self.phantom_nucleus_combo = QComboBox()
        self.phantom_nucleus_combo.setObjectName("default_phantom_nucleus")
        for nucleus in sorted(NUCLEUS_GAMMA_HZ_PER_T):
            self.phantom_nucleus_combo.addItem(nucleus, nucleus)
        nucleus_index = self.phantom_nucleus_combo.findData(
            workspace_defaults.phantom_nucleus
        )
        self.phantom_nucleus_combo.setCurrentIndex(max(0, nucleus_index))
        self.phantom_nucleus_combo.setToolTip(
            "Shared default nucleus for Free Mode, Phantom and Sequence Mode."
        )
        defaults_form.addRow("Nucleus:", self.phantom_nucleus_combo)

        self._sequence_reference_ppm_by_nucleus = dict(
            workspace_defaults.sequence_reference_ppm_by_nucleus
        )
        self.default_sequence_reference_spin = QDoubleSpinBox()
        self.default_sequence_reference_spin.setObjectName(
            "default_sequence_reference_ppm"
        )
        self.default_sequence_reference_spin.setRange(-10000.0, 10000.0)
        self.default_sequence_reference_spin.setDecimals(4)
        self.default_sequence_reference_spin.setSingleStep(0.1)
        self.default_sequence_reference_spin.setSuffix(" ppm")
        self.default_sequence_reference_spin.setValue(
            workspace_defaults.sequence_reference_ppm(
                self.phantom_nucleus_combo.currentData()
            )
        )
        self.default_sequence_reference_spin.setToolTip(
            "Default absolute frequency taken as 0 Hz in Sequence Mode for the "
            "nucleus selected above. A separate value is saved for each nucleus; "
            "the initial C13 default is 171 ppm."
        )
        self.default_sequence_reference_spin.valueChanged.connect(
            self._default_sequence_reference_changed
        )
        self.phantom_nucleus_combo.currentIndexChanged.connect(
            self._default_reference_nucleus_changed
        )
        defaults_form.addRow(
            "Sequence reference:", self.default_sequence_reference_spin
        )

        self.default_field_strength_spin = QDoubleSpinBox()
        self.default_field_strength_spin.setObjectName("default_field_strength_t")
        self.default_field_strength_spin.setRange(0.01, 30.0)
        self.default_field_strength_spin.setDecimals(4)
        self.default_field_strength_spin.setSuffix(" T")
        self.default_field_strength_spin.setValue(workspace_defaults.field_strength_t)
        self.default_field_strength_spin.setToolTip(
            "Shared default B0 field strength for Free Mode, Phantom and Sequence Mode."
        )
        defaults_form.addRow("B0 field strength:", self.default_field_strength_spin)
        self.tabs.addTab(defaults_tab, "Defaults")

        simulation_tab = QWidget()
        simulation_form = QFormLayout(simulation_tab)

        self.sequence_timestep_preset_combo = QComboBox()
        self.sequence_timestep_preset_combo.setObjectName("sequence_timestep_preset")
        for label, preset, _ in self.SEQUENCE_TIMESTEP_PRESETS:
            self.sequence_timestep_preset_combo.addItem(label, preset)
        preset_index = self.sequence_timestep_preset_combo.findData(
            sequence_timestep_preset
        )
        self.sequence_timestep_preset_combo.setCurrentIndex(max(0, preset_index))
        self.sequence_timestep_preset_combo.setToolTip(SEQUENCE_TIMESTEP_TOOLTIP)
        simulation_form.addRow(
            "Sequence time-step preset:", self.sequence_timestep_preset_combo
        )

        self.sequence_timestep_us_spin = QDoubleSpinBox()
        self.sequence_timestep_us_spin.setObjectName("sequence_timestep_us")
        self.sequence_timestep_us_spin.setRange(0.1, 1000.0)
        self.sequence_timestep_us_spin.setDecimals(2)
        self.sequence_timestep_us_spin.setSingleStep(0.1)
        self.sequence_timestep_us_spin.setSuffix(" µs")
        self.sequence_timestep_us_spin.setValue(float(sequence_timestep_us))
        self.sequence_timestep_us_spin.setToolTip(SEQUENCE_TIMESTEP_TOOLTIP)
        simulation_form.addRow(
            "RF-active simulation time step:", self.sequence_timestep_us_spin
        )
        self.sequence_timestep_control_label = simulation_form.labelForField(
            self.sequence_timestep_us_spin
        )

        detected_threads = max(1, int(detected_thread_count or 1))
        self.thread_mode_combo = QComboBox()
        self.thread_mode_combo.setObjectName("simulation_thread_mode")
        self.thread_mode_combo.addItem(
            f"Automatic ({detected_threads} threads)", "automatic"
        )
        self.thread_mode_combo.addItem("Manual", "manual")
        thread_mode_index = self.thread_mode_combo.findData(thread_mode)
        self.thread_mode_combo.setCurrentIndex(max(0, thread_mode_index))
        self.thread_mode_combo.setToolTip(
            "Automatic uses all logical processors reported by the operating system."
        )
        simulation_form.addRow("CPU threads:", self.thread_mode_combo)

        self.manual_thread_count_spin = QSpinBox()
        self.manual_thread_count_spin.setObjectName("simulation_manual_threads")
        self.manual_thread_count_spin.setRange(1, max(256, detected_threads * 4))
        self.manual_thread_count_spin.setValue(max(1, int(manual_thread_count)))
        self.manual_thread_count_spin.setToolTip(
            "Native worker count used when CPU thread selection is manual."
        )
        simulation_form.addRow("Manual thread count:", self.manual_thread_count_spin)
        self.manual_thread_count_control_label = simulation_form.labelForField(
            self.manual_thread_count_spin
        )

        kernel_capabilities = detect_kernel_capabilities()
        self.sequence_kernel_combo = QComboBox()
        self.sequence_kernel_combo.setObjectName("sequence_simulation_kernel")
        self._add_kernel_choices(
            self.sequence_kernel_combo,
            self.SEQUENCE_KERNELS,
            self.SEQUENCE_KERNEL_EXTRAS,
            self.SEQUENCE_KERNEL_TOOLTIPS,
        )
        self._annotate_kernel_capabilities(
            self.sequence_kernel_combo, kernel_capabilities["sequence"]
        )
        sequence_kernel = resolve_kernel_request("sequence", sequence_kernel)
        kernel_index = self.sequence_kernel_combo.findData(sequence_kernel)
        self.sequence_kernel_combo.setCurrentIndex(max(0, kernel_index))
        self.sequence_kernel_combo.setToolTip(
            "Choose the implementation for ordinary Bloch propagation. Production "
            "is recommended for simulations; Strict reference is a slower Float64 "
            "validation kernel. Hover over an option for details."
        )
        simulation_form.addRow("Sequence Bloch kernel:", self.sequence_kernel_combo)

        self.dynamic_sequence_kernel_combo = QComboBox()
        self.dynamic_sequence_kernel_combo.setObjectName(
            "dynamic_sequence_simulation_kernel"
        )
        self._add_kernel_choices(
            self.dynamic_sequence_kernel_combo,
            self.DYNAMIC_SEQUENCE_KERNELS,
            self.DYNAMIC_SEQUENCE_KERNEL_EXTRAS,
            self.DYNAMIC_SEQUENCE_KERNEL_TOOLTIPS,
        )
        self._annotate_kernel_capabilities(
            self.dynamic_sequence_kernel_combo, kernel_capabilities["dynamic"]
        )
        dynamic_sequence_kernel = resolve_kernel_request(
            "dynamic", dynamic_sequence_kernel
        )
        dynamic_kernel_index = self.dynamic_sequence_kernel_combo.findData(
            dynamic_sequence_kernel
        )
        self.dynamic_sequence_kernel_combo.setCurrentIndex(max(0, dynamic_kernel_index))
        self.dynamic_sequence_kernel_combo.setToolTip(
            "Choose the implementation for dynamic spectral simulation. Production "
            "uses the compiled kernels and falls back safely for unsupported "
            "models. The NumPy and reference paths remain available from Python "
            "for validation. Hover over an option for details."
        )
        simulation_form.addRow(
            "Dynamic spectral kernel:", self.dynamic_sequence_kernel_combo
        )

        self.sequence_spoiler_mode_combo = QComboBox()
        self.sequence_spoiler_mode_combo.setObjectName("sequence_spoiler_mode")
        for label, mode in self.SPOILER_MODES:
            self.sequence_spoiler_mode_combo.addItem(label, mode)
        spoiler_index = self.sequence_spoiler_mode_combo.findData(sequence_spoiler_mode)
        self.sequence_spoiler_mode_combo.setCurrentIndex(max(0, spoiler_index))
        self.sequence_spoiler_mode_combo.setToolTip(
            "Ideal crusher applies explicit sequence spoiler markers by setting "
            "transverse magnetization to zero. Gradient waveform keeps every "
            "subvoxel spin coherent and derives spoiling from the actual gradients."
        )
        spoiler_field, self.sequence_spoiler_recommendation_label = (
            self._recommended_sequence_field(
                self.sequence_spoiler_mode_combo,
                (
                    "Loaded .seq: Gradient waveform"
                    if loaded_pulseq_recommendation is not None
                    else ""
                ),
                "sequence_spoiler_recommendation",
            )
        )
        simulation_form.addRow("Spoiler simulation:", spoiler_field)

        self.subvoxel_sampling_method_combo = QComboBox()
        self.subvoxel_sampling_method_combo.setObjectName("subvoxel_sampling_method")
        for label, method in self.SPIN_SAMPLING_METHODS:
            self.subvoxel_sampling_method_combo.addItem(label, method)
        sampling_index = self.subvoxel_sampling_method_combo.findData(
            subvoxel_sampling_method
        )
        self.subvoxel_sampling_method_combo.setCurrentIndex(max(0, sampling_index))
        self.subvoxel_sampling_method_combo.setToolTip(
            "Regular midpoint grid: the same evenly spaced points in every "
            "voxel. Accurate and the first choice, but a long spoiler train can "
            "rephase it artificially when a dephasing order reaches a multiple "
            "of the count. Jittered stratified points: one reproducible random "
            "point per grid cell, different in every voxel. The voxel signal "
            "stays unbiased and aliasing turns into voxel-to-voxel noise, at "
            "the cost of more spins for the same accuracy."
        )
        method_labels = {method: label for label, method in self.SPIN_SAMPLING_METHODS}
        if loaded_pulseq_recommendation is None:
            sampling_hint = ""
        elif loaded_pulseq_recommendation.get("counts_are_fallback", False):
            sampling_hint = (
                f"Loaded .seq fallback: {method_labels[subvoxel_sampling_method]}"
            )
        else:
            sampling_hint = f"Loaded .seq: {method_labels[subvoxel_sampling_method]}"
        sampling_field, self.subvoxel_sampling_recommendation_label = (
            self._recommended_sequence_field(
                self.subvoxel_sampling_method_combo,
                sampling_hint,
                "subvoxel_sampling_recommendation",
            )
        )
        simulation_form.addRow("Subvoxel sampling:", sampling_field)
        self.subvoxel_control_labels = [simulation_form.labelForField(sampling_field)]
        self.subvoxel_control_fields = [sampling_field]

        counts = tuple(subvoxel_spin_counts)
        if len(counts) != 3:
            counts = (1, 1, 9)
        self.subvoxel_spin_count_spins = []
        self.subvoxel_spin_recommendation_labels = []
        recommendation_counts = (
            loaded_pulseq_recommendation.get("counts_xyz")
            if loaded_pulseq_recommendation is not None
            else None
        )
        for axis, value in zip("XYZ", counts):
            spin = QSpinBox()
            spin.setObjectName(f"subvoxel_spin_count_{axis.lower()}")
            spin.setRange(1, 128)
            spin.setValue(max(1, int(value)))
            spin.setSuffix(" along " + axis)
            spin.setToolTip(
                f"Spins along voxel axis {axis} in every phantom voxel. Each "
                "phantom voxel holds X × Y × Z spins, and runtime grows with "
                "that product. Changing the grid here switches off Auto adjust "
                "in the sequence Spoiling panel."
            )
            axis_index = "XYZ".index(axis)
            if recommendation_counts is None:
                count_hint = (
                    "Loaded .seq: convergence analysis needed"
                    if loaded_pulseq_recommendation is not None
                    else ""
                )
            else:
                recommended_count = int(recommendation_counts[axis_index])
                if loaded_pulseq_recommendation.get("counts_are_fallback", False):
                    count_hint = (
                        f"Loaded .seq start: {recommended_count}; verify convergence"
                    )
                else:
                    count_hint = f"Loaded .seq: {recommended_count} along {axis}"
            spin_field, recommendation_label = self._recommended_sequence_field(
                spin,
                count_hint,
                f"subvoxel_spin_{axis.lower()}_recommendation",
            )
            simulation_form.addRow(f"Subvoxel spins along {axis}:", spin_field)
            self.subvoxel_spin_count_spins.append(spin)
            self.subvoxel_spin_recommendation_labels.append(recommendation_label)
            self.subvoxel_control_labels.append(
                simulation_form.labelForField(spin_field)
            )
            self.subvoxel_control_fields.append(spin_field)
            spin.valueChanged.connect(self._update_subvoxel_spin_total)
        self.subvoxel_spin_total_label = QLabel()
        self.subvoxel_spin_total_label.setObjectName("subvoxel_spin_total")
        self.subvoxel_spin_total_label.setToolTip(
            "Total spins simulated in every phantom voxel. The simulated spin "
            "count is this value times the number of phantom voxels."
        )
        simulation_form.addRow("Spins per voxel:", self.subvoxel_spin_total_label)
        self.subvoxel_control_labels.append(
            simulation_form.labelForField(self.subvoxel_spin_total_label)
        )
        self.subvoxel_control_fields.append(self.subvoxel_spin_total_label)
        self._update_subvoxel_spin_total()
        if loaded_pulseq_recommendation is not None:
            recommendation_note = str(
                loaded_pulseq_recommendation.get("detail", "")
            ).strip()
            for label in (
                self.sequence_spoiler_recommendation_label,
                self.subvoxel_sampling_recommendation_label,
                *self.subvoxel_spin_recommendation_labels,
            ):
                label.setToolTip(recommendation_note)
        self.tabs.addTab(simulation_tab, "Simulation")

        scanner_tab = QWidget()
        scanner_layout = QVBoxLayout(scanner_tab)
        scanner_form = QFormLayout()

        self._scanner_profiles = dict(scanner_profiles or {})
        profile_row = QHBoxLayout()
        self.scanner_profile_combo = QComboBox()
        self.scanner_profile_combo.setObjectName("scanner_profile_combo")
        self.scanner_profile_combo.setToolTip(
            "Stored scanner configurations. Choosing one fills in all values below."
        )
        profile_row.addWidget(self.scanner_profile_combo, 1)
        self.scanner_profile_save_button = QPushButton("Save as…")
        self.scanner_profile_save_button.setObjectName("scanner_profile_save")
        self.scanner_profile_save_button.setToolTip(
            "Store the current values under a scanner name."
        )
        self.scanner_profile_save_button.clicked.connect(self._save_scanner_profile)
        profile_row.addWidget(self.scanner_profile_save_button)
        self.scanner_profile_delete_button = QPushButton("Delete")
        self.scanner_profile_delete_button.setObjectName("scanner_profile_delete")
        self.scanner_profile_delete_button.setToolTip(
            "Remove the selected scanner configuration."
        )
        self.scanner_profile_delete_button.clicked.connect(self._delete_scanner_profile)
        profile_row.addWidget(self.scanner_profile_delete_button)
        scanner_form.addRow("Scanner:", profile_row)

        self.scanner_max_grad_spin = QDoubleSpinBox()
        self.scanner_max_grad_spin.setObjectName("scanner_max_grad_mtm")
        self.scanner_max_grad_spin.setRange(0.1, 1000.0)
        self.scanner_max_grad_spin.setDecimals(2)
        self.scanner_max_grad_spin.setSingleStep(1.0)
        self.scanner_max_grad_spin.setSuffix(" mT/m")
        self.scanner_max_grad_spin.setValue(scanner_parameters.max_grad_mtm)
        self.scanner_max_grad_spin.setToolTip(
            "Maximum gradient amplitude used when generated Pulseq sequences are designed."
        )
        scanner_form.addRow("Maximum gradient:", self.scanner_max_grad_spin)

        self.scanner_max_slew_spin = QDoubleSpinBox()
        self.scanner_max_slew_spin.setObjectName("scanner_max_slew_tms")
        self.scanner_max_slew_spin.setRange(0.1, 10000.0)
        self.scanner_max_slew_spin.setDecimals(2)
        self.scanner_max_slew_spin.setSingleStep(5.0)
        self.scanner_max_slew_spin.setSuffix(" T/m/s")
        self.scanner_max_slew_spin.setValue(scanner_parameters.max_slew_tms)
        self.scanner_max_slew_spin.setToolTip(
            "Maximum gradient slew rate used for generated Pulseq waveforms."
        )
        scanner_form.addRow("Maximum slew rate:", self.scanner_max_slew_spin)

        def timing_spin(
            object_name: str,
            value_s: float,
            *,
            allow_zero: bool = False,
        ) -> QDoubleSpinBox:
            spin = QDoubleSpinBox()
            spin.setObjectName(object_name)
            spin.setRange(0.0 if allow_zero else 0.001, 1_000_000.0)
            spin.setDecimals(3)
            spin.setSingleStep(0.1)
            spin.setSuffix(" µs")
            spin.setValue(float(value_s) * 1e6)
            return spin

        self.scanner_grad_raster_spin = timing_spin(
            "scanner_grad_raster_time_us", scanner_parameters.grad_raster_time_s
        )
        self.scanner_grad_raster_spin.setToolTip(
            "Gradient waveform raster interval used by the scanner."
        )
        scanner_form.addRow("Gradient raster time:", self.scanner_grad_raster_spin)

        self.scanner_rf_raster_spin = timing_spin(
            "scanner_rf_raster_time_us", scanner_parameters.rf_raster_time_s
        )
        self.scanner_rf_raster_spin.setToolTip(
            "RF waveform raster interval used by the scanner."
        )
        scanner_form.addRow("RF raster time:", self.scanner_rf_raster_spin)

        self.scanner_adc_raster_spin = timing_spin(
            "scanner_adc_raster_time_us", scanner_parameters.adc_raster_time_s
        )
        self.scanner_adc_raster_spin.setToolTip(
            "ADC dwell-time raster used to quantize generated acquisitions."
        )
        scanner_form.addRow("ADC raster time:", self.scanner_adc_raster_spin)

        self.scanner_block_raster_spin = timing_spin(
            "scanner_block_duration_raster_us",
            scanner_parameters.block_duration_raster_s,
        )
        self.scanner_block_raster_spin.setToolTip(
            "Raster to which complete Pulseq block durations are aligned."
        )
        scanner_form.addRow("Block-duration raster:", self.scanner_block_raster_spin)

        self.scanner_rf_ringdown_spin = timing_spin(
            "scanner_rf_ringdown_time_us",
            scanner_parameters.rf_ringdown_time_s,
            allow_zero=True,
        )
        self.scanner_rf_ringdown_spin.setToolTip(
            "Required RF ringdown interval after transmit events."
        )
        scanner_form.addRow("RF ringdown time:", self.scanner_rf_ringdown_spin)

        self.scanner_rf_dead_time_spin = timing_spin(
            "scanner_rf_dead_time_us",
            scanner_parameters.rf_dead_time_s,
            allow_zero=True,
        )
        self.scanner_rf_dead_time_spin.setToolTip(
            "Required scanner dead time before RF events."
        )
        scanner_form.addRow("RF dead time:", self.scanner_rf_dead_time_spin)

        self.scanner_adc_dead_time_spin = timing_spin(
            "scanner_adc_dead_time_us",
            scanner_parameters.adc_dead_time_s,
            allow_zero=True,
        )
        self.scanner_adc_dead_time_spin.setToolTip(
            "Required scanner dead time before ADC sampling."
        )
        scanner_form.addRow("ADC dead time:", self.scanner_adc_dead_time_spin)

        scanner_layout.addLayout(scanner_form)
        self._scanner_spins = (
            self.scanner_max_grad_spin,
            self.scanner_max_slew_spin,
            self.scanner_grad_raster_spin,
            self.scanner_rf_raster_spin,
            self.scanner_adc_raster_spin,
            self.scanner_block_raster_spin,
            self.scanner_rf_ringdown_spin,
            self.scanner_rf_dead_time_spin,
            self.scanner_adc_dead_time_spin,
        )
        self._refresh_scanner_profile_combo()
        self.scanner_profile_combo.currentIndexChanged.connect(
            self._scanner_profile_selected
        )
        for spin in self._scanner_spins:
            spin.valueChanged.connect(self._sync_scanner_profile_selection)
        scanner_explanation = QLabel(
            "These limits are applied to all EPI, spiral, CSI and bSSFP "
            "sequences generated after the settings are saved. Imported "
            "Pulseq files keep their own event timing."
        )
        scanner_explanation.setWordWrap(True)
        scanner_layout.addWidget(scanner_explanation)
        scanner_layout.addStretch()
        self.tabs.addTab(scanner_tab, "Scanner")

        memory_tab = QWidget()
        memory_layout = QVBoxLayout(memory_tab)
        form = QFormLayout()

        self.mode_combo = QComboBox()
        self.mode_combo.setObjectName("memory_policy_mode")
        for label, mode in self.MODES:
            self.mode_combo.addItem(label, mode)
        mode_index = self.mode_combo.findData(policy.mode)
        self.mode_combo.setCurrentIndex(max(0, mode_index))
        self.mode_combo.setToolTip(
            "Choose automatic RAM reservation, a custom amount of memory kept "
            "free, or a fixed maximum allocation per simulation."
        )
        form.addRow("Policy:", self.mode_combo)

        self.reserve_spin = QDoubleSpinBox()
        self.reserve_spin.setObjectName("memory_reserve_gib")
        self.reserve_spin.setRange(0.25, 256.0)
        self.reserve_spin.setDecimals(2)
        self.reserve_spin.setSingleStep(0.5)
        self.reserve_spin.setSuffix(" GiB")
        self.reserve_spin.setValue(policy.reserve_bytes / 1024**3)
        self.reserve_spin.setToolTip(
            "Amount of currently available RAM that must remain unused by the simulation."
        )
        form.addRow("Keep free:", self.reserve_spin)
        self.memory_reserve_control_label = form.labelForField(self.reserve_spin)

        self.limit_spin = QDoubleSpinBox()
        self.limit_spin.setObjectName("memory_limit_gib")
        self.limit_spin.setRange(0.25, 1024.0)
        self.limit_spin.setDecimals(2)
        self.limit_spin.setSingleStep(1.0)
        self.limit_spin.setSuffix(" GiB")
        self.limit_spin.setValue(policy.limit_bytes / 1024**3)
        self.limit_spin.setToolTip(
            "Maximum estimated RAM allocation permitted for one simulation."
        )
        form.addRow("Maximum per simulation:", self.limit_spin)
        self.memory_limit_control_label = form.labelForField(self.limit_spin)

        self.animation_memory_budget_spin = QDoubleSpinBox()
        self.animation_memory_budget_spin.setObjectName("animation_memory_budget_mib")
        self.animation_memory_budget_spin.setRange(16.0, 1024.0 * 1024.0)
        self.animation_memory_budget_spin.setDecimals(0)
        self.animation_memory_budget_spin.setSingleStep(256.0)
        self.animation_memory_budget_spin.setSuffix(" MiB")
        self.animation_memory_budget_spin.setValue(float(animation_memory_budget_mib))
        self.animation_memory_budget_spin.setToolTip(
            "Maximum temporary RAM used by the separate 3D magnetization "
            "animation replay. A higher limit permits more frames but may make "
            "the computer less responsive. Animation frames are kept in RAM; "
            "they are not streamed to disk."
        )
        form.addRow("3D animation replay RAM cap:", self.animation_memory_budget_spin)

        memory_layout.addLayout(form)

        explanation = QLabel(
            "Automatic mode keeps at least 2 GiB or 10% of total system RAM "
            "free, whichever is larger. The fixed limit still preserves a "
            "512 MiB emergency reserve."
        )
        explanation.setWordWrap(True)
        memory_layout.addWidget(explanation)

        self.status_label = QLabel()
        self.status_label.setObjectName("memory_budget_summary")
        self.status_label.setWordWrap(True)
        memory_layout.addWidget(self.status_label)
        memory_layout.addStretch()
        self.tabs.addTab(memory_tab, "Memory")

        interface_tab = QWidget()
        interface_layout = QVBoxLayout(interface_tab)
        interface_form = QFormLayout()
        self.interface_style_combo = QComboBox()
        self.interface_style_combo.setObjectName("interface_style")
        for label, style in INTERFACE_STYLE_CHOICES:
            self.interface_style_combo.addItem(label, style)
        style_index = self.interface_style_combo.findData(
            normalize_interface_style(interface_style)
        )
        self.interface_style_combo.setCurrentIndex(max(0, style_index))
        self.interface_style_combo.setToolTip(
            "Light and Dark give the whole application one modern look on "
            "every platform; Match system follows the light or dark setting "
            "of the operating system when the application starts or this "
            "setting is accepted; Native platform controls keeps the "
            "operating system's own widgets. The change takes effect "
            "immediately after the settings are accepted."
        )
        interface_form.addRow("Appearance:", self.interface_style_combo)
        self.accent_color_combo = QComboBox()
        self.accent_color_combo.setObjectName("accent_color")
        for label, accent in ACCENT_CHOICES:
            self.accent_color_combo.addItem(self._accent_swatch(accent), label, accent)
        self.accent_color_combo.addItem("Custom…", "custom")
        self._set_accent_color(accent_color)
        self.accent_color_combo.activated.connect(self._accent_color_activated)
        self.accent_color_combo.setToolTip(
            "Colour of selected tabs, primary buttons, focus frames and "
            "selections. Custom… picks any colour; the dark theme uses a "
            "lighter shade of it. The change takes effect immediately after "
            "the settings are accepted."
        )
        interface_form.addRow("Accent colour:", self.accent_color_combo)
        self.signal_unit_combo = QComboBox()
        self.signal_unit_combo.setObjectName("signal_unit")
        for label, unit in SIGNAL_UNITS:
            self.signal_unit_combo.addItem(label, unit)
        self.signal_unit_combo.setCurrentIndex(
            self.signal_unit_combo.findData(normalize_signal_unit(signal_unit))
        )
        self.signal_unit_combo.setToolTip(
            "Sequence signal, image and spectrum units. Physical amounts need "
            "a calibrated receiver; SNR units need receiver noise. Otherwise "
            "simulation units are shown. Applies to the current result immediately."
        )
        interface_form.addRow("Signal units:", self.signal_unit_combo)
        interface_layout.addLayout(interface_form)
        self.sequence_section_titles_bold_checkbox = QCheckBox(
            "Bold sequence section titles"
        )
        self.sequence_section_titles_bold_checkbox.setObjectName(
            "bold_sequence_section_titles"
        )
        self.sequence_section_titles_bold_checkbox.setChecked(
            bool(sequence_section_titles_bold)
        )
        self.sequence_section_titles_bold_checkbox.setToolTip(
            "Apply bold section headings such as RF pulse and spatial encoding "
            "to every sequence form."
        )
        interface_layout.addWidget(self.sequence_section_titles_bold_checkbox)
        self.color_accents_checkbox = QCheckBox("Colour accents")
        self.color_accents_checkbox.setObjectName("color_accents")
        self.color_accents_checkbox.setChecked(bool(color_accents))
        self.color_accents_checkbox.setToolTip(
            "Show the run buttons in green and tint the sequence progress bar "
            "from orange to green as a run advances."
        )
        interface_layout.addWidget(self.color_accents_checkbox)
        self.sequence_timing_checkbox = QCheckBox(
            "Show echo time (TE) and repetition time (TR) in sequence preview"
        )
        self.sequence_timing_checkbox.setObjectName("show_sequence_timing")
        self.sequence_timing_checkbox.setChecked(bool(sequence_timing_visible))
        self.sequence_timing_checkbox.setToolTip(
            "Display the current sequence's declared TE and TR above the waveform "
            "plots. The change takes effect when the settings are accepted."
        )
        interface_layout.addWidget(self.sequence_timing_checkbox)
        self.tooltips_checkbox = QCheckBox("Show explanatory tooltips")
        self.tooltips_checkbox.setObjectName("tooltips_enabled")
        self.tooltips_checkbox.setChecked(bool(tooltips_enabled))
        self.tooltips_checkbox.setToolTip(
            "Show short explanations when the pointer rests over controls and input fields."
        )
        interface_layout.addWidget(self.tooltips_checkbox)
        self.sequence_live_progress_checkbox = QCheckBox(
            "Show live progress during sequence simulations"
        )
        self.sequence_live_progress_checkbox.setObjectName(
            "sequence_live_progress_enabled"
        )
        self.sequence_live_progress_checkbox.setChecked(
            bool(sequence_live_progress_enabled)
        )
        self.sequence_live_progress_checkbox.setToolTip(
            "Move a cursor through the sequence and update k-space and the "
            "intermediate reconstruction while a sequence simulation runs."
        )
        interface_layout.addWidget(self.sequence_live_progress_checkbox)
        interface_layout.addStretch()
        self.tabs.addTab(interface_tab, "Interface")

        buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)

        self.mode_combo.currentIndexChanged.connect(self._update_summary)
        self.reserve_spin.valueChanged.connect(self._update_summary)
        self.limit_spin.valueChanged.connect(self._update_summary)
        self.sequence_timestep_preset_combo.currentIndexChanged.connect(
            self._update_simulation_controls
        )
        self.thread_mode_combo.currentIndexChanged.connect(
            self._update_simulation_controls
        )
        self.sequence_spoiler_mode_combo.currentIndexChanged.connect(
            self._update_simulation_controls
        )
        self.dynamic_sequence_kernel_combo.currentIndexChanged.connect(
            self._update_simulation_controls
        )
        self._update_summary()
        self._update_simulation_controls()

        tab_names = {
            "general": 0,
            "defaults": 1,
            "simulation": 2,
            "scanner": 3,
            "memory": 4,
            "interface": 5,
        }
        self.tabs.setCurrentIndex(tab_names.get(initial_tab, 0))

    def get_policy(self) -> MemoryPolicy:
        return MemoryPolicy(
            mode=str(self.mode_combo.currentData()),
            reserve_bytes=int(self.reserve_spin.value() * 1024**3),
            limit_bytes=int(self.limit_spin.value() * 1024**3),
        )

    def animation_memory_budget_bytes(self) -> int:
        """Return the configured temporary RAM cap for 3D animation replay."""
        return int(self.animation_memory_budget_spin.value() * 1024**2)

    def get_export_directory(self) -> Path:
        return Path(self.export_directory_edit.text()).expanduser()

    def tooltips_enabled(self) -> bool:
        return self.tooltips_checkbox.isChecked()

    def sequence_timing_visible(self) -> bool:
        return self.sequence_timing_checkbox.isChecked()

    def interface_style(self) -> str:
        return normalize_interface_style(self.interface_style_combo.currentData())

    @staticmethod
    def _accent_swatch(accent):
        pixmap = QPixmap(14, 14)
        pixmap.fill(QColor(accent or "#0b7a8f"))
        return QIcon(pixmap)

    def _set_accent_color(self, accent):
        """Select ``accent`` in the combo, adding it as a custom entry if new."""
        accent = normalize_accent(accent)
        index = self.accent_color_combo.findData(accent)
        if index < 0:
            index = self.accent_color_combo.count() - 1
            self.accent_color_combo.insertItem(
                index, self._accent_swatch(accent), f"Custom ({accent})", accent
            )
        self.accent_color_combo.setCurrentIndex(index)
        self._accent_index = index

    def _accent_color_activated(self, index):
        if self.accent_color_combo.itemData(index) != "custom":
            self._accent_index = index
            return
        current = self.accent_color() or "#0b7a8f"
        chosen = QColorDialog.getColor(QColor(current), self, "Accent colour")
        if chosen.isValid():
            self._set_accent_color(chosen.name())
        else:
            self.accent_color_combo.setCurrentIndex(self._accent_index)

    def accent_color(self) -> str:
        data = self.accent_color_combo.itemData(self._accent_index)
        return normalize_accent(data if data != "custom" else "")

    def signal_unit(self) -> str:
        return normalize_signal_unit(self.signal_unit_combo.currentData())

    def sequence_section_titles_bold(self) -> bool:
        return self.sequence_section_titles_bold_checkbox.isChecked()

    def color_accents(self) -> bool:
        return self.color_accents_checkbox.isChecked()

    def sequence_live_progress_enabled(self) -> bool:
        return self.sequence_live_progress_checkbox.isChecked()

    def sequence_kernel(self) -> str:
        return str(self.sequence_kernel_combo.currentData())

    def dynamic_sequence_kernel(self) -> str:
        return str(self.dynamic_sequence_kernel_combo.currentData())

    def sequence_timestep_preset(self) -> str:
        return str(self.sequence_timestep_preset_combo.currentData())

    def sequence_timestep_us(self) -> float:
        return float(self.sequence_timestep_us_spin.value())

    def sequence_spoiler_mode(self) -> str:
        return str(self.sequence_spoiler_mode_combo.currentData())

    def subvoxel_spin_counts(self) -> tuple[int, int, int]:
        return tuple(int(spin.value()) for spin in self.subvoxel_spin_count_spins)

    def subvoxel_sampling_method(self) -> str:
        return str(self.subvoxel_sampling_method_combo.currentData())

    def thread_mode(self) -> str:
        return str(self.thread_mode_combo.currentData())

    def manual_thread_count(self) -> int:
        return int(self.manual_thread_count_spin.value())

    def scanner_parameters(self) -> ScannerParameters:
        """Return the validated scanner hardware profile selected in the dialog."""
        return ScannerParameters(
            max_grad_mtm=float(self.scanner_max_grad_spin.value()),
            max_slew_tms=float(self.scanner_max_slew_spin.value()),
            grad_raster_time_s=float(self.scanner_grad_raster_spin.value()) * 1e-6,
            rf_raster_time_s=float(self.scanner_rf_raster_spin.value()) * 1e-6,
            adc_raster_time_s=float(self.scanner_adc_raster_spin.value()) * 1e-6,
            block_duration_raster_s=(
                float(self.scanner_block_raster_spin.value()) * 1e-6
            ),
            rf_ringdown_time_s=(float(self.scanner_rf_ringdown_spin.value()) * 1e-6),
            rf_dead_time_s=float(self.scanner_rf_dead_time_spin.value()) * 1e-6,
            adc_dead_time_s=float(self.scanner_adc_dead_time_spin.value()) * 1e-6,
        )

    def scanner_profiles(self) -> dict[str, ScannerParameters]:
        """Return the named scanner profiles as edited in the dialog."""
        return dict(self._scanner_profiles)

    @staticmethod
    def _same_scanner_parameters(
        first: Optional[ScannerParameters], second: Optional[ScannerParameters]
    ) -> bool:
        """Compare profiles up to the rounding of the µs spin-box conversion."""
        if first is None or second is None:
            return False
        a, b = first.to_dict(), second.to_dict()
        return all(abs(a[key] - b[key]) <= 1e-9 * max(abs(a[key]), 1e-12) for key in a)

    def _current_scanner_parameters_or_none(self) -> Optional[ScannerParameters]:
        try:
            return self.scanner_parameters()
        except ValueError:
            return None

    def _refresh_scanner_profile_combo(self, selected: Optional[str] = None):
        """Rebuild the profile list and select the profile matching the values."""
        if selected is None:
            current = self._current_scanner_parameters_or_none()
            selected = next(
                (
                    name
                    for name, profile in self._scanner_profiles.items()
                    if self._same_scanner_parameters(profile, current)
                ),
                None,
            )
        combo = self.scanner_profile_combo
        combo.blockSignals(True)
        combo.clear()
        combo.addItem("Custom", None)
        for name in sorted(self._scanner_profiles, key=str.lower):
            combo.addItem(name, name)
        combo.setCurrentIndex(max(0, combo.findData(selected)))
        combo.blockSignals(False)
        self.scanner_profile_delete_button.setEnabled(combo.currentData() is not None)

    def _scanner_profile_selected(self, _index: int):
        name = self.scanner_profile_combo.currentData()
        self.scanner_profile_delete_button.setEnabled(name is not None)
        profile = self._scanner_profiles.get(name)
        if profile is None:
            return
        values = (
            profile.max_grad_mtm,
            profile.max_slew_tms,
            profile.grad_raster_time_s * 1e6,
            profile.rf_raster_time_s * 1e6,
            profile.adc_raster_time_s * 1e6,
            profile.block_duration_raster_s * 1e6,
            profile.rf_ringdown_time_s * 1e6,
            profile.rf_dead_time_s * 1e6,
            profile.adc_dead_time_s * 1e6,
        )
        for spin, value in zip(self._scanner_spins, values):
            spin.blockSignals(True)
            spin.setValue(float(value))
            spin.blockSignals(False)

    def _sync_scanner_profile_selection(self, *_args):
        """Fall back to "Custom" once the values no longer match the profile."""
        name = self.scanner_profile_combo.currentData()
        if name is not None and not self._same_scanner_parameters(
            self._scanner_profiles.get(name),
            self._current_scanner_parameters_or_none(),
        ):
            self._refresh_scanner_profile_combo(None)

    def _save_scanner_profile(self):
        name, accepted = QInputDialog.getText(
            self,
            "Save scanner",
            "Scanner name:",
            text=self.scanner_profile_combo.currentData() or "",
        )
        name = name.strip()
        if not accepted or not name:
            return
        existing = next(
            (key for key in self._scanner_profiles if key.lower() == name.lower()),
            None,
        )
        if existing is not None:
            answer = QMessageBox.question(
                self,
                "Overwrite scanner",
                f"A scanner named '{existing}' already exists. Overwrite it?",
            )
            if answer != QMessageBox.Yes:
                return
            name = existing
        self._scanner_profiles[name] = self.scanner_parameters()
        self._refresh_scanner_profile_combo(name)

    def _delete_scanner_profile(self):
        name = self.scanner_profile_combo.currentData()
        if name is None:
            return
        self._scanner_profiles.pop(name, None)
        self._refresh_scanner_profile_combo(None)

    def _default_sequence_reference_changed(self, value):
        self._sequence_reference_ppm_by_nucleus[
            self.phantom_nucleus_combo.currentData()
        ] = float(value)

    def _default_reference_nucleus_changed(self, *_):
        self.default_sequence_reference_spin.setValue(
            self._sequence_reference_ppm_by_nucleus[
                self.phantom_nucleus_combo.currentData()
            ]
        )

    def workspace_defaults(self) -> WorkspaceDefaults:
        """Return defaults used for newly created sequences and phantoms."""
        return WorkspaceDefaults(
            sequence_fov_mm=tuple(
                float(spin.value()) for spin in self.sequence_fov_spins
            ),
            phantom_fov_mm=tuple(
                float(spin.value()) for spin in self.phantom_fov_spins
            ),
            phantom_nucleus=self.phantom_nucleus_combo.currentData(),
            field_strength_t=float(self.default_field_strength_spin.value()),
            sequence_reference_ppm_by_nucleus=dict(
                self._sequence_reference_ppm_by_nucleus
            ),
        )

    def _update_simulation_controls(self):
        preset = self.sequence_timestep_preset()
        preset_values = {key: value for _, key, value in self.SEQUENCE_TIMESTEP_PRESETS}
        if preset != "custom":
            self.sequence_timestep_us_spin.setValue(preset_values[preset])
        self._set_control_enabled(
            self.sequence_timestep_us_spin,
            self.sequence_timestep_control_label,
            preset == "custom",
        )
        self._set_control_enabled(
            self.manual_thread_count_spin,
            self.manual_thread_count_control_label,
            self.thread_mode() == "manual",
        )
        enabled = self.sequence_spoiler_mode() == "gradient"
        if not enabled:
            for spin in self.subvoxel_spin_count_spins:
                spin.setValue(1)
        for field, label in zip(
            self.subvoxel_control_fields, self.subvoxel_control_labels
        ):
            self._set_control_enabled(field, label, enabled)

    def _update_subvoxel_spin_total(self, *_):
        counts = self.subvoxel_spin_counts()
        self.subvoxel_spin_total_label.setText(
            " × ".join(str(count) for count in counts) + f" = {prod(counts)} spins"
        )

    def _browse_export_directory(self):
        current = str(self.get_export_directory())
        selected = QFileDialog.getExistingDirectory(
            self, "Select Default Export Directory", current
        )
        if selected:
            self.export_directory_edit.setText(selected)

    def _update_summary(self):
        mode = str(self.mode_combo.currentData())
        self._set_control_enabled(
            self.reserve_spin,
            self.memory_reserve_control_label,
            mode == "custom_reserve",
        )
        self._set_control_enabled(
            self.limit_spin,
            self.memory_limit_control_label,
            mode == "fixed_limit",
        )

        budget = resolve_memory_budget(policy=self.get_policy())
        if budget.available_bytes is None:
            summary = (
                f"Hardware memory could not be detected. Effective budget: "
                f"{format_bytes(budget.limit_bytes)}."
            )
        else:
            summary = (
                f"System RAM: {format_bytes(budget.total_bytes or 0)} total, "
                f"{format_bytes(budget.available_bytes)} currently available. "
                f"Effective budget now: {format_bytes(budget.limit_bytes)}."
            )
        self.status_label.setText(summary)

    @staticmethod
    def _set_control_enabled(control: QWidget, label: Optional[QLabel], enabled: bool):
        """Keep an unavailable input and its form label visually in sync."""
        control.setEnabled(enabled)
        if label is not None:
            label.setEnabled(enabled)


class PulseImportDialog(QDialog):
    """Dialog to configure loading of custom amp/phase pulse files."""

    def __init__(self, parent=None, filename: Optional[str] = None):
        super().__init__(parent)
        self.setWindowTitle("Import RF Pulse Options")
        layout = QVBoxLayout()
        form = QFormLayout()

        if filename:
            form.addRow(QLabel(f"File: {Path(filename).name}"))

        self.layout_mode = QComboBox()
        self.layout_mode.setObjectName("import_layout_mode")
        self.layout_mode.addItems(
            [
                "Interleaved: amp, phase, amp, phase",
                "Interleaved: phase, amp, phase, amp",
                "Columns: amp | phase per row",
            ]
        )
        self.layout_mode.setCurrentIndex(0)
        self.layout_mode.setToolTip(
            "Describe how amplitude and phase values are arranged in the imported text file."
        )
        form.addRow("Data layout:", self.layout_mode)

        self.amp_unit = QComboBox()
        self.amp_unit.setObjectName("import_amp_unit")
        self.amp_unit.addItems(
            [
                "Percent (0-100)",
                "Fraction (0-1)",
                "Gauss",
                "mT",
                "uT",
            ]
        )
        self.amp_unit.setCurrentIndex(0)
        self.amp_unit.setToolTip(
            "Physical or relative unit used by the imported RF amplitude values."
        )
        form.addRow("Amplitude unit:", self.amp_unit)

        self.phase_unit = QComboBox()
        self.phase_unit.setObjectName("import_phase_unit")
        self.phase_unit.addItems(["Degrees", "Radians"])
        self.phase_unit.setCurrentIndex(0)
        self.phase_unit.setToolTip("Angular unit used by imported RF phase values.")
        form.addRow("Phase unit:", self.phase_unit)

        self.duration_ms = QDoubleSpinBox()
        self.duration_ms.setObjectName("import_duration_ms")
        self.duration_ms.setRange(0.001, 100000.0)
        self.duration_ms.setDecimals(3)
        self.duration_ms.setSingleStep(0.1)
        self.duration_ms.setValue(1.0)
        self.duration_ms.setToolTip(
            "Total duration assigned to the imported RF waveform, in milliseconds."
        )
        form.addRow("Duration (ms):", self.duration_ms)

        layout.addLayout(form)
        layout.addWidget(
            QLabel(
                "Tip: Percent/fraction amplitudes are treated as relative and rescaled from flip angle."
            )
        )

        buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)
        self.setLayout(layout)

    def get_options(self) -> dict:
        layout_choice = self.layout_mode.currentText()
        if layout_choice.startswith("Interleaved: amp"):
            layout = "amp_phase_interleaved"
        elif layout_choice.startswith("Interleaved: phase"):
            layout = "phase_amp_interleaved"
        else:
            layout = "columns"

        amp_unit_text = self.amp_unit.currentText().lower()
        if "percent" in amp_unit_text:
            amp_unit = "percent"
        elif "fraction" in amp_unit_text:
            amp_unit = "fraction"
        elif amp_unit_text.startswith("mt"):
            amp_unit = "mt"
        elif amp_unit_text.startswith("ut"):
            amp_unit = "ut"
        else:
            amp_unit = "gauss"

        phase_unit = (
            "deg" if self.phase_unit.currentText().lower().startswith("deg") else "rad"
        )

        return {
            "layout": layout,
            "amp_unit": amp_unit,
            "phase_unit": phase_unit,
            "duration_s": float(self.duration_ms.value()) / 1000.0,
        }
