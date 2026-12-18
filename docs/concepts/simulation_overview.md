# Simulation Overview & Settings Guide

This page provides a high-level map of how **Bloch Simulator** turns a
**phantom**, an **MRI sequence**, and optional **spin motion** into simulated
signals and images — and explains which kernel and GUI settings apply at each
stage.

---

## 1. End-to-End Simulation Flow

```{image} ../_static/media/simulation_flow.svg
:alt: End-to-end Sequence Simulation Flow from Phantom, Sequence and Spin Motion through the Bytecode Compiler to the Bloch, Dynamic Spectral, and Lagrangian Moving-Spin Kernels
:width: 100%
```

Every Sequence Mode run follows four stages:

1. **Inputs**: A 1D/2D/3D **Phantom** (tissue geometry, $T_1, T_2$, proton
   density, $B_0/B_1^+$ maps, and optional metabolic/water pools), a
   **SequenceProgram** (built-in FLASH, bSSFP, EPI, spiral, or an imported
   Pulseq `.seq` file), and an optional **Spin Motion** model.
2. **Sequence Compiler & Bytecode IR**: The sequence is compiled into a
   compact instruction stream (`SequenceBytecode`: `FREE`, `RF_BLOCK`,
   `CRUSH`, `ADC`, `CHECKPOINT`). RF-free intervals are kept exact; only
   RF-active intervals are discretized at the **RF time step**.
3. **Automatic Engine Dispatch**: Based on the phantom type and whether spin
   motion is active, the simulator routes execution to the right solver on
   either CPU or Apple Silicon Metal GPU.
4. **Outputs**: Raw k-space signals (`signal`, per-pool `species_signal`),
   reconstructed images, 3D magnetization/concentration maps, and optional
   time-resolved **Particle Snapshots** for the 2D/3D particle viewer.

---

## 2. The Three Simulation Engines (Why Multiple Kernels Exist)

In the GUI settings you choose two hardware targets — **Sequence (Bloch)
kernel** and **Dynamic spectral kernel** — while the simulator automatically
picks the appropriate physics engine underneath:

| Engine | When it runs | CPU backend | GPU backend (macOS) | Key characteristics |
|---|---|---|---|---|
| **Bloch Sequence Kernel** *(static, 1 pool)* | Standard `Phantom` (e.g. geometry, head phantom) **without** spin motion | `production` (spin-major SIMD), `cpu_fast`, `strict_reference` (FP64) | `metal` (`bloch_metal.m`) | Caches repeated RF propagators and fuses constant-gradient readouts for maximum static throughput. |
| **Dynamic Spectral Kernel** *(Eulerian, up to 6 pools)* | `DynamicSpectralPhantom` or `MousePerfusionPhantom` with **Delayed local source (Eulerian)** | `production` (multi-threaded C), `numpy`, `reference` | `metal` (`bloch_dynamic_metal.m`) | Fixed 3D voxels with delayed bolus inflow, multi-pool chemical conversion ($k_{\text{PL}}, k_{\text{PA}}$), and washout. |
| **Lagrangian Moving-Spin Engine** *(moving particles, up to 8 pools)* | Active whenever a **Spin motion** preset is chosen **or** a Mouse Phantom uses **Lagrangian** transport | `production` → `moving_cpu` (OpenMP Float64 oracle) | `metal` → `moving_metal` (Double-Single precision) | Tracks individual spin packets along 3D trajectories $\mathbf{r}(t)$ with RF saturation memory, gradient flow phase, and bit-compatible Philox RNG. Automatically uses a fast 1-pool path for zero-conversion disjoint-pool phantoms (such as 8-pool 1H mice). |

:::{admonition} Practical recommendation
:class: tip
On Apple Silicon Macs (M1/M2/M3/M4), set **both** the Sequence kernel and the
Dynamic spectral kernel to **Metal**. The simulator will then automatically use
the GPU for static, Eulerian dynamic, and Lagrangian moving-spin runs. Keep
`production` (strict Float64 CPU) for reference verification or machines
without Metal.
:::

---

## 3. Motion, Flow, Diffusion, and Perfusion Models

```{image} ../_static/media/motion_models.svg
:alt: Composable spin motion models (VelocityFieldMotion, DiffusionMotion, BreathingMotion, VascularPerfusionMotion) and Eulerian vs Lagrangian transport comparison
:width: 100%
```

All motion specifications live in `blochsimulator.motion` and can be freely
combined via `CompositeMotion`:

* **`VelocityFieldMotion`**: Constant plug flow, analytic laminar Poiseuille
  tube flow, or arbitrary 3D velocity fields with optional pulsatility and
  boundary conditions (`periodic`, `absorb`, `reflect`, `open`). Supports
  hybrid stationary tissue + flowing blood via `stationary_mask` or
  partial-volume `HybridTissueBloodSpec` (for 1H TOF and ASL).
* **`DiffusionMotion`**: Brownian random walk with exact correlated
  Wiener-integral gradient dephasing (coarse-timestep invariant):
  * Isotropic ADC (scalar or 3D map)
  * Anisotropic $3 \times 3$ **DTI tensors** (precomputed FP64 Cholesky factor,
    exact $\exp(-\mathbf{b}:\mathbf{D})$ attenuation)
  * **Semi-permeable compartment barriers** on `restricted_mask` (direct
    transmission probability $p_{\text{trans}}$ or timestep-invariant physical
    permeability $\kappa$ in m/s)
  * Bi-exponential **IVIM** perfusion ($(1-f)e^{-b D} + f e^{-b D^*}$, also
    combinable with DTI as IVIM-DTI)
* **`BreathingMotion`**: Smooth sinusoidal respiratory displacement field with
  optional Gaussian spatial envelope, evaluated continuously during RF,
  gradients, $B_0/B_1$, and ADC.
* **`VascularPerfusionMotion`**: Directed 3D vascular-graph advection with
  exact continuous-time Markov chain (CTMC) capillary extravasation, organ
  tissue metabolism, and venous recirculation. Supports both injected boluses
  (13C/19F) and **1H hybrid mode** (`include_stationary_tissue=True`,
  `prefill_vessels=True`) for realistic whole-mouse 1H TOF and ASL.

### Particle Compartments (Particle Snapshot Viewer)

| Compartment | Color | Physical meaning |
|---|---|---|
| **Vessel** | Red | Blood packet traveling along an arterial or venous vascular edge |
| **Capillary** | Orange | Packet inside an organ capillary bed awaiting extravasation or venous exit |
| **Tissue** | Green | Extravasated tissue packet (metabolic conversion $k_{\text{PL}}/k_{\text{PA}}$ occurs here) |
| **Flow** | Cyan | Flowing single-pool spin under `VelocityFieldMotion` |
| **IVIM** | Purple | Microvascular pseudo-diffusion subpopulation ($D^*$) |
| **Static** | Gray | Strictly stationary background tissue (no bulk flow advection; still responds to breathing and tissue diffusion) |
| **Exited** | Blue | Packet that left the domain (absorbing boundary or venous sink without recirculation) |
| **Unborn** | Pale gray | Bolus packet before its injection birth time $t_{\text{birth}}$ |

---

## 4. GUI Settings Reference

### Mouse Phantom Designer → *Spin transport physics*

| Setting | What it controls | Recommended value |
|---|---|---|
| **Transport model** | *Delayed local source (Eulerian)* vs. *Moving spins along vessels (Lagrangian GPU/CPU)*. | Use **Eulerian** for fast 13C/19F kinetic curves; use **Lagrangian** for TOF inflow, ASL, flow phase, or downstream RF saturation. |
| **Bolus particles** | Number of Lagrangian vascular packets. For **13C**, this is the total particle count. For **1H** (`tissue water only`), active stationary organ voxels are simulated alongside the blood particles. | `5,000–20,000` (with a modest grid such as `24×24×40` for 1H) for fast interactive exploration; `50,000–200,000` for publication-grade smoothness. |
| **Flow profile** | Cross-sectional velocity profile inside vessels: **Poiseuille** (parabolic laminar profile: peak $2\bar{v}$ at center, slow near walls) vs. **Plug** (uniform speed $\bar{v}$). | **Poiseuille** for realistic laminar dephasing and bolus dispersion; **Plug** for simple analytic checks. |
| **Motion sub-step** | Maximum Lagrangian time step during RF-free intervals. | `1–2 ms` for typical perfusion/flow; `0.2–0.5 ms` for very fast flow or tight barrier diffusion. |
| **Venous return & recirculation** | Routes venous outflow back through the right heart and lungs into systemic circulation instead of exiting. | Enabled for multi-pass dynamics and 1H blood circulation. |

### Sequence Mode → *Spin motion*

| Setting | What it controls | Notes |
|---|---|---|
| **Preset** | `None (static / phantom default)` inherits the loaded phantom's transport configuration (displaying a green status banner for Lagrangian mouse phantoms and hiding all override controls with 0 snapshot frames). Other presets override the phantom with single-pool flow, diffusion, breathing, or custom mouse transport settings. | Leave on `None` when using the Mouse Phantom Designer's built-in Lagrangian configuration, or select `Mouse perfusion (Lagrangian override)` to enable snapshot capture or tweak particle count without rebuilding the phantom. |
| **Boundary mode** | Domain-edge behavior for flowing single-pool spins (`Periodic wrap`, `Absorb`, `Reflect`, `Open`). | **Periodic wrap** resets wrapped spins to thermal equilibrium $M_0$ (ideal for TOF inflow); use **Open** for phase-contrast flow or ASL. |
| **ADC preset / Diffusivity D** | Free diffusion coefficient $D$ in $10^{-3}\,\text{mm}^2/\text{s}$ ($= 10^{-9}\,\text{m}^2/\text{s}$). | Automatically initializes to `3.0` (37 °C free water) for physiological phantoms and `2.0` (20 °C) for room-temperature phantoms unless manually edited. |
| **Motion sub-step & Random seed** | Maximum motion step $\Delta t_{\max}$ and deterministic Philox PRNG seed. | Identical seeds produce matching trajectories across CPU and Metal GPU. |
| **Capture particle snapshots & Snapshot frames** | Records particle positions, magnetization, and compartments across evenly spaced checkpoints for the **Volume Viewer → Particles** tab. | GPU cost is negligible (~1 %); post-processing splatting adds a modest per-frame cost proportional to particle count. |

### Sequence Mode → *RF Time Step*

| Setting | What it controls | Performance impact |
|---|---|---|
| **RF time step** (`1 / 5 / 10 / 20 µs`) | Discretization step **only while RF is active** (RF-free delays stay exact). | **Biggest speed lever** for FLASH/bSSFP: `20 µs` (*Very fast*) is up to 10× faster than `1 µs` with `< 0.1 %` error on standard block/sinc pulses. Use `1–5 µs` only for spectral-spatial (SPSP) or narrowband SS-bSSFP pulses. |
