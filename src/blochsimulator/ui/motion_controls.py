"""Sequence Mode motion-preset controls for Lagrangian moving-spin simulations.

Provides :class:`MotionPresetWidget`, a compact QGroupBox embedded in
``SequenceSimulationWidget`` that exposes built-in motion presets (plug flow,
Poiseuille laminar flow, respiratory motion, Brownian diffusion, combined
flow + diffusion, and Mouse-phantom Lagrangian override) plus execution and
``ParticleSnapshot`` capture settings.
"""

from __future__ import annotations

import copy
from dataclasses import replace
from typing import Dict, Optional, Tuple

import numpy as np
from PyQt5.QtCore import Qt, pyqtSignal
from PyQt5.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from ..motion import (
    BreathingMotion,
    CompositeMotion,
    DiffusionMotion,
    MovingSpinConfig,
    VelocityFieldMotion,
    coerce_motion,
)

MOTION_PRESETS: Tuple[Tuple[str, str], ...] = (
    ("none", "None (static / phantom default)"),
    ("plug_flow", "Plug flow (constant velocity)"),
    ("poiseuille_flow", "Laminar tube flow (Poiseuille)"),
    ("breathing", "Respiratory motion (breathing)"),
    ("diffusion", "Free Brownian diffusion (ADC)"),
    ("flow_and_diffusion", "Flow + Diffusion (combined)"),
    ("mouse_perfusion_override", "Mouse perfusion (Lagrangian override)"),
)


def moving_metal_available() -> bool:
    """Whether the Metal moving-spin backend can run on this machine."""
    try:
        from ..moving_metal_cy import is_metal_available
    except Exception:
        return False
    try:
        return bool(is_metal_available())
    except Exception:
        return False


# Typical apparent diffusion coefficients in 10^-3 mm^2/s (= 10^-9 m^2/s).
DIFFUSION_TISSUE_PRESETS: Tuple[Tuple[str, Optional[float]], ...] = (
    ("Custom", None),
    ("Free water (20 °C) — 2.0", 2.0),
    ("Free water (37 °C) — 3.0", 3.0),
    ("Brain parenchyma — 0.8", 0.8),
    ("Kidney / liver — 1.4", 1.4),
    ("Tumor (restricted) — 1.1", 1.1),
)

BOUNDARY_MODES: Tuple[Tuple[str, str], ...] = (
    ("periodic", "Periodic wrap"),
    ("absorb", "Absorb at boundary"),
    ("reflect", "Reflect at boundary"),
    ("open", "Open (unbounded)"),
)


def _double_spin(
    minimum: float,
    maximum: float,
    value: float,
    *,
    decimals: int = 2,
    step: float = 0.5,
    suffix: str = "",
) -> QDoubleSpinBox:
    spin = QDoubleSpinBox()
    spin.setRange(minimum, maximum)
    spin.setDecimals(decimals)
    spin.setSingleStep(step)
    spin.setValue(value)
    if suffix:
        spin.setSuffix(suffix)
    spin.setKeyboardTracking(False)
    return spin


def _is_mouse_phantom(phantom) -> bool:
    return (
        phantom is not None
        and hasattr(phantom, "config")
        and hasattr(phantom, "build_vascular_motion")
        and hasattr(phantom, "build_moving_config")
    )


def _mouse_phantom_is_lagrangian(phantom) -> bool:
    return _is_mouse_phantom(phantom) and (
        getattr(phantom.config, "transport_mode", "delayed_source") == "lagrangian"
    )


def _phantom_builtin_motion(phantom) -> Optional[CompositeMotion]:
    """Return active ``CompositeMotion`` attached directly to ``phantom``, else None."""
    if phantom is None or _is_mouse_phantom(phantom):
        return None
    comp = coerce_motion(getattr(phantom, "motion", None))
    if comp is not None and comp.is_active:
        return comp
    return None


def _builtin_motion_description(motion: CompositeMotion) -> str:
    parts = []
    if motion.diffusion is not None:
        d = motion.diffusion
        if d.is_anisotropic:
            desc = "anisotropic DTI"
        elif d.is_spatial:
            desc = "spatial ADC"
        else:
            desc = f"ADC {d.scalar_diffusivity * 1e9:g}×10⁻³ mm²/s"
        if d.has_ivim:
            desc += " + IVIM"
        if d.restricted_mask is not None:
            desc += " + barriers"
        parts.append(f"diffusion ({desc})")
    if motion.velocity is not None and motion.velocity.has_nonzero_motion:
        v = motion.velocity
        desc = "hybrid tissue/fluid" if v.hybrid_blood is not None else "velocity field"
        parts.append(f"flow ({desc}, {v.boundary_mode})")
    if motion.breathing is not None:
        parts.append(f"breathing ({motion.breathing.rate_hz:g} Hz)")
    return ", ".join(parts) or "active motion"


def _recommended_spins_for_motion(motion: CompositeMotion, phantom) -> Tuple[int, int]:
    """Return recommended ``(inplane_per_axis, through_slice)`` spin counts."""
    shape = tuple(int(v) for v in getattr(phantom, "shape", (1, 1, 1)))
    nz = shape[2] if len(shape) >= 3 else 1
    nxy = shape[0] * (shape[1] if len(shape) >= 2 else 1)
    if motion.velocity is not None and motion.velocity.has_nonzero_motion:
        return (3, 8) if nz > 1 else (4, 1)
    if motion.diffusion is not None:
        if nz == 1 and nxy <= 3000:
            return (16, 1)
        return (8, 1)
    return (1, 1)


FLOW_PROFILE_TOOLTIP = (
    "Velocity distribution across the circular vessel cross-section.\n"
    "• Poiseuille (laminar parabolic): center velocity is 2× mean velocity "
    "and slows near the vessel wall (realistic flow dephasing and bolus dispersion).\n"
    "• Plug (uniform velocity): all spins across the lumen move at the same speed."
)


def _phantom_temperature_c(phantom) -> Optional[float]:
    """Return phantom temperature in Celsius if available, else None."""
    if phantom is None:
        return None
    temp_k = None
    cfg = getattr(phantom, "config", None)
    if cfg is not None and hasattr(cfg, "temperature_k"):
        temp_k = getattr(cfg, "temperature_k")
    if temp_k is None:
        meta = getattr(phantom, "metadata", None)
        if isinstance(meta, dict) and "temperature_k" in meta:
            temp_k = meta.get("temperature_k")
    if temp_k is None:
        return None
    try:
        val = float(temp_k)
    except (TypeError, ValueError):
        return None
    return val - 273.15 if np.isfinite(val) else None


def _mouse_stationary_tissue_count(phantom) -> int:
    """Return number of active stationary tissue voxels for 1H mouse phantoms, else 0."""
    if not _is_mouse_phantom(phantom):
        return 0
    try:
        from ..mouse_phantom import uses_tissue_water

        if not uses_tissue_water(phantom.config.nucleus):
            return 0
        labels = getattr(phantom, "anatomy_labels", None)
        if labels is None:
            return 0
        arr = np.asarray(labels)
        # Non-zero tissue labels excluding pure blood labels (9, 10) and vessel mask
        mask = (arr > 0) & (arr != 9) & (arr != 10)
        vmask = getattr(phantom, "vessel_mask", None)
        if vmask is not None:
            vm = np.asarray(vmask, dtype=bool)
            if vm.shape == mask.shape:
                mask = mask & (~vm)
        return int(np.count_nonzero(mask))
    except Exception:
        return 0


class MotionPresetWidget(QGroupBox):
    """Collapsible motion-preset and Lagrangian particle snapshot settings."""

    motion_changed = pyqtSignal()

    def __init__(self, parent=None):
        super().__init__("Spin motion", parent)
        self._phantom = None
        self._user_edited_diffusivity = False
        self._user_edited_spins = False
        self._build_ui()
        self._update_visibility()

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(8, 8, 8, 8)
        root.setSpacing(6)

        top_form = QFormLayout()
        top_form.setFieldGrowthPolicy(QFormLayout.ExpandingFieldsGrow)
        top_form.setLabelAlignment(Qt.AlignLeft | Qt.AlignVCenter)
        top_form.setFormAlignment(Qt.AlignLeft | Qt.AlignTop)

        self.preset_combo = QComboBox()
        for key, label in MOTION_PRESETS:
            self.preset_combo.addItem(label, key)
        self.preset_combo.setToolTip(
            "Select a spatial spin-motion preset for Lagrangian CPU/Metal simulation. "
            "'None' uses static spins, or automatically uses a MousePerfusionPhantom's "
            "Lagrangian vascular perfusion when enabled in the Mouse Phantom Designer."
        )
        self.preset_combo.currentIndexChanged.connect(self._on_preset_changed)
        top_form.addRow("Preset", self.preset_combo)
        root.addLayout(top_form)

        self.context_banner = QLabel()
        self.context_banner.setWordWrap(True)
        self.context_banner.setStyleSheet("QLabel { color: #2e7d32; font-size: 11px; }")
        self.context_banner.hide()
        root.addWidget(self.context_banner)

        # --- Plug flow controls ---
        self.plug_widget = QWidget()
        plug_form = QFormLayout(self.plug_widget)
        plug_form.setContentsMargins(0, 0, 0, 0)
        self.plug_vx = _double_spin(
            -500.0, 500.0, 0.0, decimals=2, step=1.0, suffix=" cm/s"
        )
        self.plug_vy = _double_spin(
            -500.0, 500.0, 0.0, decimals=2, step=1.0, suffix=" cm/s"
        )
        self.plug_vz = _double_spin(
            -500.0, 500.0, 5.0, decimals=2, step=1.0, suffix=" cm/s"
        )
        vel_row = QHBoxLayout()
        vel_row.setContentsMargins(0, 0, 0, 0)
        for lbl, sp in (("x", self.plug_vx), ("y", self.plug_vy), ("z", self.plug_vz)):
            vel_row.addWidget(QLabel(lbl))
            vel_row.addWidget(sp)
            sp.valueChanged.connect(self._emit_changed)
        vel_holder = QWidget()
        vel_holder.setLayout(vel_row)
        plug_form.addRow("Velocity", vel_holder)
        root.addWidget(self.plug_widget)

        # --- Poiseuille laminar flow controls ---
        self.poiseuille_widget = QWidget()
        pois_form = QFormLayout(self.poiseuille_widget)
        pois_form.setContentsMargins(0, 0, 0, 0)
        self.poiseuille_axis = QComboBox()
        self.poiseuille_axis.addItem("Z axis", 2)
        self.poiseuille_axis.addItem("Y axis", 1)
        self.poiseuille_axis.addItem("X axis", 0)
        self.poiseuille_axis.currentIndexChanged.connect(self._emit_changed)
        self.poiseuille_radius_mm = _double_spin(
            0.1, 200.0, 5.0, decimals=2, step=0.5, suffix=" mm"
        )
        self.poiseuille_vmax_cm_s = _double_spin(
            -500.0, 500.0, 10.0, decimals=2, step=1.0, suffix=" cm/s"
        )
        self.poiseuille_radius_mm.valueChanged.connect(self._emit_changed)
        self.poiseuille_vmax_cm_s.valueChanged.connect(self._emit_changed)
        pois_form.addRow("Tube axis", self.poiseuille_axis)
        pois_form.addRow("Tube radius", self.poiseuille_radius_mm)
        pois_form.addRow("Peak velocity", self.poiseuille_vmax_cm_s)
        root.addWidget(self.poiseuille_widget)

        # --- Shared velocity boundary mode ---
        self.boundary_widget = QWidget()
        bnd_form = QFormLayout(self.boundary_widget)
        bnd_form.setContentsMargins(0, 0, 0, 0)
        self.boundary_mode = QComboBox()
        for code, label in BOUNDARY_MODES:
            self.boundary_mode.addItem(label, code)
        self.boundary_mode.currentIndexChanged.connect(self._emit_changed)
        bnd_form.addRow("Boundary", self.boundary_mode)
        root.addWidget(self.boundary_widget)

        # --- Respiratory motion controls ---
        self.breathing_widget = QWidget()
        br_form = QFormLayout(self.breathing_widget)
        br_form.setContentsMargins(0, 0, 0, 0)
        self.breath_rate_hz = _double_spin(
            0.0, 10.0, 1.2, decimals=2, step=0.1, suffix=" Hz"
        )
        self.breath_ax_mm = _double_spin(
            -50.0, 50.0, 0.0, decimals=2, step=0.2, suffix=" mm"
        )
        self.breath_ay_mm = _double_spin(
            -50.0, 50.0, 0.0, decimals=2, step=0.2, suffix=" mm"
        )
        self.breath_az_mm = _double_spin(
            -50.0, 50.0, 2.0, decimals=2, step=0.2, suffix=" mm"
        )
        amp_row = QHBoxLayout()
        amp_row.setContentsMargins(0, 0, 0, 0)
        for lbl, sp in (
            ("x", self.breath_ax_mm),
            ("y", self.breath_ay_mm),
            ("z", self.breath_az_mm),
        ):
            amp_row.addWidget(QLabel(lbl))
            amp_row.addWidget(sp)
            sp.valueChanged.connect(self._emit_changed)
        amp_holder = QWidget()
        amp_holder.setLayout(amp_row)
        self.breath_phase_deg = _double_spin(
            -360.0, 360.0, 0.0, decimals=1, step=15.0, suffix=" °"
        )
        self.breath_sigma_mm = _double_spin(
            0.0, 500.0, 0.0, decimals=1, step=5.0, suffix=" mm"
        )
        self.breath_sigma_mm.setSpecialValueText("Uniform (no envelope)")
        self.breath_rate_hz.valueChanged.connect(self._emit_changed)
        self.breath_phase_deg.valueChanged.connect(self._emit_changed)
        self.breath_sigma_mm.valueChanged.connect(self._emit_changed)
        br_form.addRow("Rate", self.breath_rate_hz)
        br_form.addRow("Amplitude", amp_holder)
        br_form.addRow("Phase", self.breath_phase_deg)
        br_form.addRow("Envelope σ", self.breath_sigma_mm)
        root.addWidget(self.breathing_widget)

        # --- Brownian diffusion controls ---
        self.diffusion_widget = QWidget()
        diff_form = QFormLayout(self.diffusion_widget)
        diff_form.setContentsMargins(0, 0, 0, 0)
        self.diffusion_tissue_combo = QComboBox()
        for label, val in DIFFUSION_TISSUE_PRESETS:
            self.diffusion_tissue_combo.addItem(label, val)
        self.diffusion_tissue_combo.setCurrentIndex(1)  # Free water 2.0
        self.diffusion_tissue_combo.currentIndexChanged.connect(
            self._on_diffusion_tissue_changed
        )
        self.diffusivity_e3_mm2_s = _double_spin(
            0.0, 50.0, 2.0, decimals=3, step=0.1, suffix=" ×10⁻³ mm²/s"
        )
        self.diffusivity_e3_mm2_s.valueChanged.connect(self._on_diffusivity_edited)
        diff_form.addRow("ADC preset", self.diffusion_tissue_combo)
        diff_form.addRow("Diffusivity D", self.diffusivity_e3_mm2_s)
        root.addWidget(self.diffusion_widget)

        # --- Mouse perfusion override controls ---
        self.mouse_override_widget = QWidget()
        mouse_form = QFormLayout(self.mouse_override_widget)
        mouse_form.setContentsMargins(0, 0, 0, 0)
        self.mouse_override_mode = QComboBox()
        self.mouse_override_mode.addItem(
            "Lagrangian moving spins (GPU/CPU)", "lagrangian"
        )
        self.mouse_override_mode.addItem(
            "Delayed local source (Eulerian)", "delayed_source"
        )
        self.mouse_override_mode.currentIndexChanged.connect(
            self._on_mouse_override_changed
        )
        self.mouse_override_particles = QSpinBox()
        self.mouse_override_particles.setRange(1_000, 5_000_000)
        self.mouse_override_particles.setSingleStep(25_000)
        self.mouse_override_particles.setValue(100_000)
        self.mouse_override_particles.valueChanged.connect(self._emit_changed)
        self.mouse_override_profile = QComboBox()
        self.mouse_override_profile.addItem(
            "Poiseuille (laminar parabolic)", "poiseuille"
        )
        self.mouse_override_profile.addItem("Plug (uniform velocity)", "plug")
        self.mouse_override_profile.setToolTip(FLOW_PROFILE_TOOLTIP)
        self.mouse_override_profile.currentIndexChanged.connect(self._emit_changed)
        self.mouse_override_recirculation = QCheckBox("Venous return & recirculation")
        self.mouse_override_recirculation.setChecked(True)
        self.mouse_override_recirculation.toggled.connect(self._emit_changed)
        self.mouse_override_breathing = QCheckBox("Include active breathing")
        self.mouse_override_breathing.setChecked(False)
        self.mouse_override_breathing.toggled.connect(self._emit_changed)
        mouse_form.addRow("Transport", self.mouse_override_mode)
        mouse_form.addRow("Bolus particles", self.mouse_override_particles)
        mouse_form.addRow("Flow profile", self.mouse_override_profile)
        mouse_form.addRow(self.mouse_override_recirculation)
        mouse_form.addRow(self.mouse_override_breathing)
        root.addWidget(self.mouse_override_widget)

        # --- Built-in / moving-spin sampling & Metal GPU controls ---
        self.sampling_widget = QWidget()
        sampling_form = QFormLayout(self.sampling_widget)
        sampling_form.setContentsMargins(0, 0, 0, 0)
        self.motion_inplane_spins = QSpinBox()
        self.motion_inplane_spins.setObjectName("motion_inplane_spins")
        self.motion_inplane_spins.setRange(1, 64)
        self.motion_inplane_spins.setValue(1)
        self.motion_inplane_spins.setToolTip(
            "Moving spins per voxel along each in-plane axis (X and Y). "
            "Diffusion gradients dephase spins within a voxel, so accurate ADC "
            "attenuation needs multiple spins per voxel (e.g. 8–16 per axis)."
        )
        self.motion_inplane_spins.valueChanged.connect(self._on_spins_edited)
        self.motion_slice_spins = QSpinBox()
        self.motion_slice_spins.setObjectName("motion_slice_spins")
        self.motion_slice_spins.setRange(1, 64)
        self.motion_slice_spins.setValue(1)
        self.motion_slice_spins.setToolTip(
            "Moving spins per voxel along the third axis (Z / through-slice). "
            "3D ASL / slice-inflow simulations benefit from 4–8 spins through the slice."
        )
        self.motion_slice_spins.valueChanged.connect(self._on_spins_edited)
        self.use_metal_gpu = QCheckBox("Run moving spins on Metal GPU")
        self.use_metal_gpu.setObjectName("motion_use_metal_gpu")
        self.use_metal_gpu.setToolTip(
            "Execute Lagrangian moving-spin simulation on the Apple Metal GPU "
            "(significantly faster than CPU with ~1e-4 relative accuracy)."
        )
        metal = moving_metal_available()
        self.use_metal_gpu.setChecked(metal)
        self.use_metal_gpu.setEnabled(metal)
        if not metal:
            self.use_metal_gpu.setText("Run moving spins on Metal GPU (unavailable)")
        self.use_metal_gpu.toggled.connect(self._emit_changed)
        sampling_form.addRow("In-plane spins/voxel", self.motion_inplane_spins)
        sampling_form.addRow("Third-axis spins/voxel", self.motion_slice_spins)
        sampling_form.addRow(self.use_metal_gpu)
        root.addWidget(self.sampling_widget)

        # --- Shared execution & snapshot controls ---
        self.execution_widget = QWidget()
        exec_form = QFormLayout(self.execution_widget)
        exec_form.setContentsMargins(0, 0, 0, 0)
        self.motion_timestep_ms = _double_spin(
            0.05, 50.0, 1.0, decimals=2, step=0.25, suffix=" ms"
        )
        self.motion_timestep_ms.setToolTip(
            "Maximum Lagrangian position-update sub-step during RF-free intervals"
        )
        self.motion_timestep_ms.valueChanged.connect(self._emit_changed)
        self.motion_seed = QSpinBox()
        self.motion_seed.setRange(0, 2_147_483_647)
        self.motion_seed.setValue(42)
        self.motion_seed.valueChanged.connect(self._emit_changed)
        self.capture_snapshots = QCheckBox("Capture particle snapshots")
        self.capture_snapshots.setChecked(True)
        self.capture_snapshots.setToolTip(
            "Store particle positions, magnetization, and compartments "
            "(Vessel / Capillary / Tissue) for the Spatial Magnetization particle viewer"
        )
        self.capture_snapshots.toggled.connect(self._on_capture_toggled)
        self.auto_snapshot_frames = QSpinBox()
        self.auto_snapshot_frames.setRange(0, 64)
        self.auto_snapshot_frames.setValue(8)
        self.auto_snapshot_frames.setSpecialValueText("Final + manual checkpoints only")
        self.auto_snapshot_frames.setToolTip(
            "When no manual checkpoints are specified, capture this many evenly spaced "
            "snapshot checkpoints across the sequence duration."
        )
        self.auto_snapshot_frames.valueChanged.connect(self._emit_changed)
        exec_form.addRow("Motion sub-step", self.motion_timestep_ms)
        exec_form.addRow("Random seed", self.motion_seed)
        exec_form.addRow(self.capture_snapshots)
        exec_form.addRow("Snapshot frames", self.auto_snapshot_frames)
        root.addWidget(self.execution_widget)

    def current_preset_key(self) -> str:
        return str(self.preset_combo.currentData() or "none")

    def set_preset_key(self, key: str) -> None:
        idx = self.preset_combo.findData(str(key))
        if idx >= 0:
            self.preset_combo.setCurrentIndex(idx)

    def effective_spin_counts(self, phantom=None) -> Optional[Tuple[int, int, int]]:
        """Spins per voxel ``(x, y, z)`` when moving-spin sampling is configured."""
        target = self._phantom if phantom is None else phantom
        if not self.is_motion_active(target):
            return None
        if _is_mouse_phantom(target):
            return None
        nx = int(self.motion_inplane_spins.value())
        nz = int(self.motion_slice_spins.value())
        if nx <= 1 and nz <= 1:
            return None
        return (nx, nx, nz)

    def effective_sequence_kernel(self, phantom=None) -> Optional[str]:
        """``"metal"`` when GPU execution is enabled for an active moving-spin run."""
        target = self._phantom if phantom is None else phantom
        if (
            self.is_motion_active(target)
            and self.use_metal_gpu.isEnabled()
            and self.use_metal_gpu.isChecked()
        ):
            return "metal"
        return None

    def set_phantom_context(self, phantom) -> None:
        self._phantom = phantom
        builtin = _phantom_builtin_motion(phantom)
        if builtin is not None and not self._user_edited_spins:
            inplane, through = _recommended_spins_for_motion(builtin, phantom)
            self.motion_inplane_spins.blockSignals(True)
            self.motion_slice_spins.blockSignals(True)
            self.motion_inplane_spins.setValue(inplane)
            self.motion_slice_spins.setValue(through)
            self.motion_inplane_spins.blockSignals(False)
            self.motion_slice_spins.blockSignals(False)
            # Default particle snapshots off for high spin-count diffusion/flow runs.
            if inplane * inplane * through >= 16:
                self.capture_snapshots.blockSignals(True)
                self.capture_snapshots.setChecked(False)
                self.capture_snapshots.blockSignals(False)
        if not self._user_edited_diffusivity:
            temp_c = _phantom_temperature_c(phantom)
            if temp_c is not None:
                # Match default free-water diffusivity to phantom temperature (~37 C vs ~20 C)
                target_idx = 2 if temp_c >= 30.0 else 1
                target_val = 3.0 if temp_c >= 30.0 else 2.0
                self.diffusion_tissue_combo.blockSignals(True)
                self.diffusivity_e3_mm2_s.blockSignals(True)
                self.diffusion_tissue_combo.setCurrentIndex(target_idx)
                self.diffusivity_e3_mm2_s.setValue(target_val)
                self.diffusion_tissue_combo.blockSignals(False)
                self.diffusivity_e3_mm2_s.blockSignals(False)
        if _is_mouse_phantom(phantom):
            cfg = phantom.config
            # Sync override defaults only when not actively in override mode
            if self.current_preset_key() != "mouse_perfusion_override":
                self.mouse_override_particles.blockSignals(True)
                self.mouse_override_particles.setValue(
                    int(cfg.lagrangian_num_particles)
                )
                self.mouse_override_particles.blockSignals(False)
                self.mouse_override_profile.blockSignals(True)
                self.mouse_override_profile.setCurrentIndex(
                    max(
                        0,
                        self.mouse_override_profile.findData(
                            cfg.lagrangian_velocity_profile
                        ),
                    )
                )
                self.mouse_override_profile.blockSignals(False)
                self.mouse_override_recirculation.blockSignals(True)
                self.mouse_override_recirculation.setChecked(
                    bool(cfg.lagrangian_recirculation)
                )
                self.mouse_override_recirculation.blockSignals(False)
                self.mouse_override_breathing.blockSignals(True)
                self.mouse_override_breathing.setChecked(bool(cfg.breathing_enabled))
                self.mouse_override_breathing.blockSignals(False)
        self._update_visibility()

    def is_motion_active(self, phantom=None) -> bool:
        target = self._phantom if phantom is None else phantom
        key = self.current_preset_key()
        if key == "none":
            return _mouse_phantom_is_lagrangian(target) or (
                _phantom_builtin_motion(target) is not None
            )
        if key == "mouse_perfusion_override":
            if not _is_mouse_phantom(target):
                return False
            return str(self.mouse_override_mode.currentData()) == "lagrangian"
        return True

    def summary_text(self, phantom=None) -> str:
        target = self._phantom if phantom is None else phantom
        key = self.current_preset_key()
        if key == "none":
            if _mouse_phantom_is_lagrangian(target):
                cfg = target.config
                br = ", active breathing" if cfg.breathing_enabled else ""
                return (
                    f"Mouse Phantom Lagrangian ({cfg.lagrangian_num_particles:,} particles, "
                    f"{cfg.lagrangian_velocity_profile}{br})"
                )
            builtin = _phantom_builtin_motion(target)
            if builtin is not None:
                nx = int(self.motion_inplane_spins.value())
                nz = int(self.motion_slice_spins.value())
                dev = "Metal GPU" if self.effective_sequence_kernel(target) else "CPU"
                return (
                    f"Phantom built-in: {_builtin_motion_description(builtin)} "
                    f"({nx}×{nx}×{nz} spins/voxel, {dev})"
                )
            return "Static (no spin motion)"
        if key == "plug_flow":
            return (
                f"Plug flow ({self.plug_vx.value():g}, {self.plug_vy.value():g}, "
                f"{self.plug_vz.value():g}) cm/s"
            )
        if key == "poiseuille_flow":
            axis_name = ("X", "Y", "Z")[int(self.poiseuille_axis.currentData())]
            return (
                f"Poiseuille {axis_name} (R={self.poiseuille_radius_mm.value():g} mm, "
                f"vmax={self.poiseuille_vmax_cm_s.value():g} cm/s)"
            )
        if key == "breathing":
            return (
                f"Breathing {self.breath_rate_hz.value():g} Hz, "
                f"({self.breath_ax_mm.value():g}, {self.breath_ay_mm.value():g}, "
                f"{self.breath_az_mm.value():g}) mm"
            )
        if key == "diffusion":
            return f"Diffusion D={self.diffusivity_e3_mm2_s.value():g}×10⁻³ mm²/s"
        if key == "flow_and_diffusion":
            return (
                f"Flow ({self.plug_vx.value():g}, {self.plug_vy.value():g}, "
                f"{self.plug_vz.value():g}) cm/s + "
                f"D={self.diffusivity_e3_mm2_s.value():g}×10⁻³ mm²/s"
            )
        if key == "mouse_perfusion_override":
            if not _is_mouse_phantom(target):
                return "Mouse override (requires MousePerfusionPhantom)"
            mode = str(self.mouse_override_mode.currentData())
            if mode != "lagrangian":
                return "Mouse override: Eulerian delayed source"
            return (
                f"Mouse override: Lagrangian ({self.mouse_override_particles.value():,} "
                f"particles, {self.mouse_override_profile.currentData()})"
            )
        return "Static"

    def build_motion_and_config(
        self,
        phantom,
        duration_s: float = 0.0,
        *,
        existing_checkpoints_s: Tuple[float, ...] = (),
    ) -> Tuple[
        Optional[CompositeMotion], Optional[MovingSpinConfig], Tuple[float, ...]
    ]:
        """Build ``(motion, motion_config, extra_checkpoints_s)`` for a run."""
        key = self.current_preset_key()
        capture = self.capture_snapshots.isChecked()
        dt_s = float(self.motion_timestep_ms.value()) * 1e-3
        seed = int(self.motion_seed.value())

        def _auto_ckpts() -> Tuple[float, ...]:
            if not capture or len(existing_checkpoints_s) > 0:
                return ()
            n_frames = int(self.auto_snapshot_frames.value())
            dur = float(duration_s)
            if n_frames <= 0 or not np.isfinite(dur) or dur <= 0.0:
                return ()
            # Place n_frames checkpoints strictly inside (0, duration_s); final state adds +1.
            pts = np.linspace(0.0, dur, n_frames + 2, dtype=np.float64)[1:-1]
            return tuple(float(t) for t in pts if 0.0 < t < dur)

        if key == "none":
            if _mouse_phantom_is_lagrangian(phantom):
                # Preset 'None' uses phantom defaults cleanly with 0 snapshot frames.
                cfg = phantom.build_moving_config(return_particle_snapshots=False)
                return None, cfg, ()
            if _phantom_builtin_motion(phantom) is not None:
                mcfg = MovingSpinConfig(
                    motion_timestep_s=dt_s,
                    seed=seed,
                    return_particle_snapshots=capture,
                )
                return None, mcfg, _auto_ckpts()
            return None, None, ()

        if key == "mouse_perfusion_override":
            if not _is_mouse_phantom(phantom):
                raise ValueError(
                    "The 'Mouse perfusion (Lagrangian override)' preset requires a "
                    "MousePerfusionPhantom loaded from the Mouse Phantom Designer."
                )
            if str(self.mouse_override_mode.currentData()) != "lagrangian":
                # Explicit inactive CompositeMotion forces Eulerian delayed_source
                return CompositeMotion(), None, ()
            base_comp = phantom.build_vascular_motion()
            vasc = base_comp.vascular
            if vasc is None:
                raise RuntimeError("MousePerfusionPhantom produced no vascular motion")
            profile = str(self.mouse_override_profile.currentData())
            prof_exp = 2.0 if profile == "poiseuille" else 0.0
            n_edges = int(vasc.edge_profile_exp.size)
            vasc_override = replace(
                vasc,
                edge_profile_exp=np.full(n_edges, prof_exp, dtype=np.float64),
                velocity_profile=profile,
                recirculation=self.mouse_override_recirculation.isChecked(),
                num_particles=int(self.mouse_override_particles.value()),
            )
            breathing = None
            if self.mouse_override_breathing.isChecked():
                breathing = phantom.build_breathing_motion()
                if breathing is None:
                    # Fallback mouse respiratory parameters when disabled on phantom
                    breathing = BreathingMotion(
                        rate_hz=float(phantom.config.breathing_rate_hz),
                        amplitude_m=(0.0, 0.0, 1.5e-3),
                        phase_rad=float(phantom.config.breathing_phase_rad),
                    )
            comp = CompositeMotion(vascular=vasc_override, breathing=breathing)
            mcfg = MovingSpinConfig(
                motion_timestep_s=dt_s,
                seed=seed,
                return_particle_snapshots=capture,
                num_particles=int(self.mouse_override_particles.value()),
            )
            return comp, mcfg, _auto_ckpts()

        bmode = str(self.boundary_mode.currentData() or "periodic")
        velocity = None
        diffusion = None
        breathing = None

        if key in ("plug_flow", "flow_and_diffusion"):
            velocity = VelocityFieldMotion(
                constant_velocity_m_s=(
                    float(self.plug_vx.value()) * 1e-2,
                    float(self.plug_vy.value()) * 1e-2,
                    float(self.plug_vz.value()) * 1e-2,
                ),
                boundary_mode=bmode,
            )
        elif key == "poiseuille_flow":
            velocity = VelocityFieldMotion(
                poiseuille_axis=int(self.poiseuille_axis.currentData()),
                poiseuille_center_m=(0.0, 0.0),
                poiseuille_radius_m=float(self.poiseuille_radius_mm.value()) * 1e-3,
                poiseuille_vmax_m_s=float(self.poiseuille_vmax_cm_s.value()) * 1e-2,
                boundary_mode=bmode,
            )

        if key in ("diffusion", "flow_and_diffusion"):
            diffusion = DiffusionMotion(
                diffusivity_m2_s=float(self.diffusivity_e3_mm2_s.value()) * 1e-9
            )

        if key == "breathing":
            sigma_mm = float(self.breath_sigma_mm.value())
            breathing = BreathingMotion(
                rate_hz=float(self.breath_rate_hz.value()),
                amplitude_m=(
                    float(self.breath_ax_mm.value()) * 1e-3,
                    float(self.breath_ay_mm.value()) * 1e-3,
                    float(self.breath_az_mm.value()) * 1e-3,
                ),
                phase_rad=float(np.deg2rad(self.breath_phase_deg.value())),
                envelope_axis=2,
                envelope_center_m=0.0,
                envelope_sigma_m=sigma_mm * 1e-3 if sigma_mm > 0.0 else None,
            )

        comp = CompositeMotion(
            velocity=velocity,
            diffusion=diffusion,
            breathing=breathing,
        )
        mcfg = MovingSpinConfig(
            motion_timestep_s=dt_s,
            seed=seed,
            return_particle_snapshots=capture,
        )
        return comp, mcfg, _auto_ckpts()

    def get_state(self) -> Dict[str, object]:
        return {
            "preset": self.current_preset_key(),
            "plug_vx_cm_s": float(self.plug_vx.value()),
            "plug_vy_cm_s": float(self.plug_vy.value()),
            "plug_vz_cm_s": float(self.plug_vz.value()),
            "poiseuille_axis": int(self.poiseuille_axis.currentData()),
            "poiseuille_radius_mm": float(self.poiseuille_radius_mm.value()),
            "poiseuille_vmax_cm_s": float(self.poiseuille_vmax_cm_s.value()),
            "boundary_mode": str(self.boundary_mode.currentData()),
            "breath_rate_hz": float(self.breath_rate_hz.value()),
            "breath_ax_mm": float(self.breath_ax_mm.value()),
            "breath_ay_mm": float(self.breath_ay_mm.value()),
            "breath_az_mm": float(self.breath_az_mm.value()),
            "breath_phase_deg": float(self.breath_phase_deg.value()),
            "breath_sigma_mm": float(self.breath_sigma_mm.value()),
            "diffusivity_e3_mm2_s": float(self.diffusivity_e3_mm2_s.value()),
            "mouse_override_mode": str(self.mouse_override_mode.currentData()),
            "mouse_override_particles": int(self.mouse_override_particles.value()),
            "mouse_override_profile": str(self.mouse_override_profile.currentData()),
            "mouse_override_recirculation": bool(
                self.mouse_override_recirculation.isChecked()
            ),
            "mouse_override_breathing": bool(self.mouse_override_breathing.isChecked()),
            "motion_timestep_ms": float(self.motion_timestep_ms.value()),
            "motion_seed": int(self.motion_seed.value()),
            "capture_snapshots": bool(self.capture_snapshots.isChecked()),
            "auto_snapshot_frames": int(self.auto_snapshot_frames.value()),
            "motion_inplane_spins": int(self.motion_inplane_spins.value()),
            "motion_slice_spins": int(self.motion_slice_spins.value()),
            "use_metal_gpu": bool(self.use_metal_gpu.isChecked()),
        }

    def restore_state(self, state: Optional[Dict[str, object]]) -> None:
        if not isinstance(state, dict):
            return
        widgets = (
            self.preset_combo,
            self.plug_vx,
            self.plug_vy,
            self.plug_vz,
            self.poiseuille_axis,
            self.poiseuille_radius_mm,
            self.poiseuille_vmax_cm_s,
            self.boundary_mode,
            self.breath_rate_hz,
            self.breath_ax_mm,
            self.breath_ay_mm,
            self.breath_az_mm,
            self.breath_phase_deg,
            self.breath_sigma_mm,
            self.diffusivity_e3_mm2_s,
            self.mouse_override_mode,
            self.mouse_override_particles,
            self.mouse_override_profile,
            self.mouse_override_recirculation,
            self.mouse_override_breathing,
            self.motion_timestep_ms,
            self.motion_seed,
            self.capture_snapshots,
            self.auto_snapshot_frames,
            self.motion_inplane_spins,
            self.motion_slice_spins,
            self.use_metal_gpu,
        )
        prev = [w.blockSignals(True) for w in widgets]
        try:
            if "preset" in state:
                idx = self.preset_combo.findData(str(state["preset"]))
                if idx >= 0:
                    self.preset_combo.setCurrentIndex(idx)
            for key, spin in (
                ("plug_vx_cm_s", self.plug_vx),
                ("plug_vy_cm_s", self.plug_vy),
                ("plug_vz_cm_s", self.plug_vz),
                ("poiseuille_radius_mm", self.poiseuille_radius_mm),
                ("poiseuille_vmax_cm_s", self.poiseuille_vmax_cm_s),
                ("breath_rate_hz", self.breath_rate_hz),
                ("breath_ax_mm", self.breath_ax_mm),
                ("breath_ay_mm", self.breath_ay_mm),
                ("breath_az_mm", self.breath_az_mm),
                ("breath_phase_deg", self.breath_phase_deg),
                ("breath_sigma_mm", self.breath_sigma_mm),
                ("diffusivity_e3_mm2_s", self.diffusivity_e3_mm2_s),
                ("motion_timestep_ms", self.motion_timestep_ms),
            ):
                if key in state and state[key] is not None:
                    spin.setValue(float(state[key]))
            for key, spin in (
                ("mouse_override_particles", self.mouse_override_particles),
                ("motion_seed", self.motion_seed),
                ("auto_snapshot_frames", self.auto_snapshot_frames),
                ("motion_inplane_spins", self.motion_inplane_spins),
                ("motion_slice_spins", self.motion_slice_spins),
            ):
                if key in state and state[key] is not None:
                    spin.setValue(int(state[key]))
            for key, combo in (
                ("poiseuille_axis", self.poiseuille_axis),
                ("boundary_mode", self.boundary_mode),
                ("mouse_override_mode", self.mouse_override_mode),
                ("mouse_override_profile", self.mouse_override_profile),
            ):
                if key in state and state[key] is not None:
                    idx = combo.findData(state[key])
                    if idx >= 0:
                        combo.setCurrentIndex(idx)
            for key, cb in (
                ("mouse_override_recirculation", self.mouse_override_recirculation),
                ("mouse_override_breathing", self.mouse_override_breathing),
                ("capture_snapshots", self.capture_snapshots),
                ("use_metal_gpu", self.use_metal_gpu),
            ):
                if key in state and state[key] is not None:
                    cb.setChecked(bool(state[key]))
        finally:
            for w, was in zip(widgets, prev):
                w.blockSignals(was)
        self._update_visibility()
        self.motion_changed.emit()

    def _on_preset_changed(self, *_args) -> None:
        key = self.current_preset_key()
        if key in ("diffusion", "flow_and_diffusion") and not self._user_edited_spins:
            self.motion_inplane_spins.blockSignals(True)
            self.motion_inplane_spins.setValue(8)
            self.motion_inplane_spins.blockSignals(False)
        self._update_visibility()
        self.motion_changed.emit()

    def _on_spins_edited(self, *_args) -> None:
        self._user_edited_spins = True
        self._emit_changed()

    def _on_diffusion_tissue_changed(self, *_args) -> None:
        self._user_edited_diffusivity = True
        val = self.diffusion_tissue_combo.currentData()
        if val is not None:
            self.diffusivity_e3_mm2_s.blockSignals(True)
            self.diffusivity_e3_mm2_s.setValue(float(val))
            self.diffusivity_e3_mm2_s.blockSignals(False)
        self._emit_changed()

    def _on_diffusivity_edited(self, *_args) -> None:
        self._user_edited_diffusivity = True
        self._emit_changed()

    def _on_mouse_override_changed(self, *_args) -> None:
        self._update_visibility()
        self.motion_changed.emit()

    def _on_capture_toggled(self, checked: bool) -> None:
        self.auto_snapshot_frames.setEnabled(bool(checked))
        self.motion_changed.emit()

    def _emit_changed(self, *_args) -> None:
        self.motion_changed.emit()

    def _update_visibility(self) -> None:
        key = self.current_preset_key()
        mouse_lag = _mouse_phantom_is_lagrangian(self._phantom)
        builtin = _phantom_builtin_motion(self._phantom)
        self.plug_widget.setVisible(key in ("plug_flow", "flow_and_diffusion"))
        self.poiseuille_widget.setVisible(key == "poiseuille_flow")
        self.boundary_widget.setVisible(
            key in ("plug_flow", "poiseuille_flow", "flow_and_diffusion")
        )
        self.breathing_widget.setVisible(key == "breathing")
        self.diffusion_widget.setVisible(key in ("diffusion", "flow_and_diffusion"))
        self.mouse_override_widget.setVisible(key == "mouse_perfusion_override")

        override_is_lag = str(self.mouse_override_mode.currentData()) == "lagrangian"
        for w in (
            self.mouse_override_particles,
            self.mouse_override_profile,
            self.mouse_override_recirculation,
            self.mouse_override_breathing,
        ):
            w.setEnabled(override_is_lag)

        active_non_mouse = (key == "none" and builtin is not None) or (
            key not in ("none", "mouse_perfusion_override")
        )
        show_exec = active_non_mouse or (
            key == "mouse_perfusion_override" and override_is_lag
        )
        self.sampling_widget.setVisible(active_non_mouse)
        self.execution_widget.setVisible(show_exec)
        self.capture_snapshots.setEnabled(True)
        self.auto_snapshot_frames.setEnabled(self.capture_snapshots.isChecked())
        self.motion_timestep_ms.setEnabled(True)
        self.motion_seed.setEnabled(True)

        if key == "none" and mouse_lag:
            cfg = self._phantom.config
            br = ", active breathing" if cfg.breathing_enabled else ""
            n_stat = _mouse_stationary_tissue_count(self._phantom)
            if n_stat > 0:
                part_desc = (
                    f"{cfg.lagrangian_num_particles:,} blood + "
                    f"{n_stat:,} tissue particles"
                )
            else:
                part_desc = f"{cfg.lagrangian_num_particles:,} bolus particles"
            self.context_banner.setStyleSheet(
                "QLabel { color: #2e7d32; font-size: 11px; }"
            )
            self.context_banner.setText(
                f"Active from Mouse Phantom: Lagrangian perfusion "
                f"({part_desc}, {cfg.lagrangian_velocity_profile}{br})"
            )
            self.context_banner.show()
        elif key == "none" and builtin is not None:
            self.context_banner.setStyleSheet(
                "QLabel { color: #2e7d32; font-size: 11px; }"
            )
            self.context_banner.setText(
                f"Active from loaded Phantom: {_builtin_motion_description(builtin)}. "
                "Edit shapes, ADC/DTI, or flow in the Phantom Designer."
            )
            self.context_banner.show()
        elif key == "mouse_perfusion_override" and not _is_mouse_phantom(self._phantom):
            self.context_banner.setStyleSheet(
                "QLabel { color: #c62828; font-size: 11px; }"
            )
            self.context_banner.setText(
                "Load a MousePerfusionPhantom in the Mouse Phantom Designer to use this override."
            )
            self.context_banner.show()
        else:
            self.context_banner.hide()
