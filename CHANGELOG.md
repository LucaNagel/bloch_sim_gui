# Changelog

All notable changes to BlochSimulator are documented in this file.

The project follows [Semantic Versioning](https://semver.org/).

## [Unreleased]

## [2.9.8] - 2026-11-25

### Breaking changes

- All sequence simulation entry points default to
  `simulation_timestep_s = 20 µs` (`DEFAULT_SIMULATION_TIMESTEP_S`), like the
  GUI. Static calls previously used the native sequence raster (`None`) and
  dynamic calls 1 µs. Pass `None` or a smaller step explicitly to restore the
  old behaviour; spectrally selective and SPSP pulses need 5 µs or 1 µs.
- Kernel names are unified: static `production` and `strict_reference`,
  dynamic `production`, `numpy` and `reference`. The old names (`optimized`,
  `legacy`, `native_parallel`, `native_serial`) remain aliases, and saved GUI
  settings migrate.
- Static phantoms run on the Float64 spin-major executor by default (second
  order, half the error of the previous kernel against the exact reference).
  Results change slightly; cases it cannot run fall back to
  `strict_reference` with a `KernelFallbackWarning`.
- The static fast-math sequence kernel and the interval-wise native dynamic
  path (`dynamic_bloch_cy`) are removed. Dynamic phantoms run on the
  spin-major executor or the NumPy kernel.
- Time-dependent B0 drift is removed from the GUI and the Python API
  (`DynamicB0`). A drift stored in an older phantom or design is dropped with
  a warning on load; the static B0 map is kept.
- Dynamic runs reject unknown keyword options with a `TypeError`, and
  `equilibrium_polarization > 0` without initial spin density maps raises a
  `ValueError` (older files with that pairing load with polarization 0).

### Added

- The mouse kidney can collect urine in a renal pelvis compartment at the
  hilum, inside the kidney slab, before it enters the ureter. Projects saved
  before load with the pelvis off.
- Metabolism & pH > Renal pH model offers nephron segments after Layton &
  Layton (2019) and Bokacheva et al. (2009) as an alternative to the regional
  cortex/medulla/urine pH, with proximal and distal/collecting tubular pH.
- The Anatomy viewer of the mouse renal perfusion phantom scrolls through
  axial, coronal and sagittal slices, and a click moves the crosshair to that
  voxel. Hovering shows the tissue, its pH and Z-OMPD shifts, perfusion,
  filtration and transit parameters, and a preview of its time course.
- The Reconstruction Explorer shows spectra in Hz or ppm. A click into the
  spectrum marks that frequency, and the image shows its spatial distribution
  ("Frequency map", on by default) for CSI spectra and EPSI echo spectra.
- A B0 Field tab between B1 Fields and Receiver / Noise edits the B0 field of
  any phantom, including the mouse perfusion phantom: a spatial pattern and
  constant offsets per shape or tissue. It replaces the B0 tab of the Phantom
  Designer. Dragging in its slice preview moves the pattern centre (cyan
  crosshair) instead of panning the view.
- PSF estimation for phase-encoded 2D CSI: the spatial PSF of the spectral
  line and its line shape (FWHM, shift, side lobes), shown as plot 5 of the
  PSF Analysis tab.
- PSF results are saved as a zip with the data and an example notebook.
  Plot 1 switches between the PSF image and the k-space weights; the ideal
  PSF is labelled as uniform k-space weighting.
- "Export plot…" for all result plots (PSF, k-space, Setup/Geometry,
  Spoiling Analysis, Reconstruction Explorer, sequence timeline, signal,
  spin probes, sequence designer diagram): PNG/SVG/PDF and the plotted data
  as CSV/NPZ. Interactive plots also offer it in their right-click menu.
- After each GUI run, a time-step check compares the run with a finer step on
  a few probes (or, for dynamic phantoms, voxels of the dynamic kernel) and
  reports the estimated error.
- The Gold reference (`simulate_reference_sequence`) gains a Hargreaves mode,
  several pools with exchange, a piecewise-linear source, concentrations,
  washout, contrast relaxation and a steady-state start.
- `DEFAULT_SIMULATION_TIMESTEP_S` is exported from `blochsimulator`.

### Changed

- The Phantom tab opens the mouse perfusion phantom on its anatomy labels.
- In the Phantom Designer, shapes have the same colour in the XY drag/resize
  view as in the live 3D preview; the selected shape is lightly shaded.
- Changing B0, the nucleus or the sequence reference asks for confirmation in
  Sequence Mode, Free Mode and both phantom designers; the mouse wheel no
  longer changes them.
- The GUI uses "." as decimal separator regardless of the OS region; the comma
  key types "." in decimal fields.
- Too-short SS-bSSFP TRs name the limiting scanner limit (slew rate or
  gradient amplitude) and what the requested TR would need.
- Sequence compilation and the dynamic plan are vectorized (dynamic SS-bSSFP
  8x8x4 2.2 -> 0.27 s on an M3) with bit-identical results.
- RF samples longer than the simulation time step are divided into equal parts
  no longer than the step.
- Contrast phantoms with more than six pools, small memory budgets and static
  phantoms with more than 256 relaxation groups stay on the spin-major
  executor instead of falling back.
- Benchmarks use synthetic default phantoms and the public kernel names;
  `docs/simulation_kernels.md` lists measured runtimes.

### Fixed

- Holding a B0/nucleus arrow no longer keeps stepping and asking.
- Contrast relaxation rates change at their epoch boundaries instead of at the
  midpoint of a long free interval.
- PSF images scale their colours to the shown plane's peak.
- Rounding differences between platforms in RF phase offsets (x86 Linux CI).
- The stretched 13C EPI slice rephaser no longer fails with pypulseq on Linux.
- Kernel fallbacks always raise a `KernelFallbackWarning`, and real acquisition
  metadata errors are no longer swallowed.
- RF pulse plot view, 5 ms slice-select TR, first-TR default diagram view and
  Slice Explorer plot heights.

## [2.9.7] - 2026-11-01

### Added

- The main tabs are grouped into Setup, Results and Analysis. A header row
  above the tabs holds a segmented group bar that shows the tabs of one group,
  and the workspace switch on the right.
- Settings > Interface > Appearance offers a light theme (the default), a dark theme, one
  that follows the system, and the native platform controls. Status texts,
  warnings and hints take their colours from the theme, so they stay readable
  in the dark theme.
- Sequence forms fold rarely changed rows into an "Advanced" section.
- Live mode plays rectangular pulses of finite length that turn about the
  effective field, including off-resonance and gradients. RF and gradient traces
  follow the played fields, and 3D Vector shows the B1 arrow.
- Parameter loops and spin probes show progress, elapsed and remaining time;
  loops also show the current run.
- The sequence source list is grouped by sequence type and opens Pulseq files
  and Python scripts directly.
- Calibrated receiver noise rescales a finished relative voxel sum result
  instead of asking for a new run.
- The focused input field is highlighted, and disabled controls and their
  labels are greyed out.
- `docs/ui_module_split_plan.md` plans splitting `main_window.py` and
  `sequence_simulation_widget.py` into topic modules.
- The Sequence tab shows a gradient load plot: amplitude and slew rate per
  axis against the scanner limits at the gamma of the imaged nucleus, with a
  warning (display only, the sequence is not changed).
- The birdcage coil offers 4, 6, 8, 12 or 16 rungs.
- Settings > Interface > Appearance has an accent colour for the light theme.
- Spin probes: "Open Result" opens a finished run in the Reconstruction
  Explorer or the probe view, the ADC samples can be jumped to and scrolled
  through, and the Signal view can show "ADC samples only".
- The k-space view offers a dB scale.

### Changed

- Physical voxel-volume signal weighting is the default for 3D phantoms.
- 3D Vector keeps its plot settings behind "Plot options"; with live mode off a
  single line replaces the disabled live controls.
- The RF pulse designer shows the calculated time-bandwidth product and RF
  bandwidth as "(auto)" rows.
- Axes in ms, mm, ppm or mT/m keep their unit instead of gaining an SI prefix
  such as "mms".
- The "3D Magnetization Animation" view is called "3D Animation"; saved projects
  still restore it.
- Main tabs scroll instead of shortening their names, the Free Mode parameter
  panel keeps its width when the window grows, and the first window scales with
  the screen.
- Sequence runs report progress every few seconds. The remaining time follows
  the recent rate and grows when a report is overdue.
- Generate sequence, live preview and Run build the sequence in a background
  thread, so the window stays responsive while a long sequence is built and
  analysed. Run waits for the sequence and can be cancelled meanwhile; settings
  changed during a build start it again with the new values. The compiler
  looks up the intervals of all events in one search, so a compiling worker no
  longer starves the window.
- The spin-grid recommendation for gradient spoilers reuses per-axis factors
  across candidate grids, which makes it about 30 times faster with identical
  results.
- The sequence section is a compact form: Source, Nucleus with reference,
  Time step with live preview, then Generate sequence next to Import and Export
  menus. A status line says whether the sequence is up to date, being
  generated, outdated by changed settings or failed, and links to the PSF
  Analysis tab; it replaces the sequence summary table.
- The RF bandwidth is the full width at half maximum of a simulated slice
  profile. Slice-selection gradients follow the profile at the played flip
  angle; analytic pulses whose slice gradient would exceed the scanner limit
  are lengthened and the status line says so.
- The setup viewer keeps its tab bar on the left.
- PSF Analysis shows the full profiles, the spin probe buttons are always
  enabled, and Free Mode shows the maximum per axis.

### Fixed

- A decimal point typed while only the integer part of a value is selected
  replaces the old fraction, so "32.00 mm" can be changed to 64.30.
- Starting long multi-repetition sequences no longer blocks the window for many
  seconds; sequence duration queries took quadratic time.
- The parameter loop progress bar no longer stays at "Saving loop result…".
- On short screens the B1 Fields editor column scrolls instead of drawing the
  field source rows on top of each other.

## [2.9.6] - 2026-10-30

### Added

- Reconstruction Explorer: repetitions are browsed by clicking the time course
  or stepping the frame bar, and metabolites are labelled with colours and
  contrast. Voxel plots of echo trains (EPSI, MGE) show the complex echo train
  ("Echoes") and its Fourier transform ("Spectrum"). The voxel plot has mode
  buttons for Spectrum, FID and Time course, so CSI switches without the
  settings column.
- Explorer shows FID and spectrum for unencoded acquisitions such as the
  internal single pulse instead of an empty reconstruction.
- Spiral reconstruction in the Reconstruction Explorer with density-compensated
  NUFFT, CG-NUFFT or linear gridding, optionally on k - Δk for the gradient
  errors of the k-space tab.
- k-Space Trajectory tab in the sequence workspace: k-space per readout or
  frame, gradient/RF/ADC timeline, k(t), sampling PSF, and gradient delay, scale
  and eddy-current settings applied live against the ideal trajectory.
- Spiral trajectory designer ("Design…" next to the spiral revolutions) with
  gradient and slew limits of the imaged nucleus, the gridding PSF, Apply to the
  sequence and Export as `.npz`.
- `nufft.py` with a Kaiser–Bessel NUFFT, Pipe–Menon density compensation and CG
  reconstruction; spirals without a declared acquisition are detected from the
  trajectory. The export notebooks explain which reconstruction fits each
  readout and rerun spiral and radial reconstructions
  (`spiral_acquisition_from_metadata`, `reconstruct_spiral_frames`).
- PSF Analysis handles 2D spiral frames (point-source signal gridded with the
  Pipe–Menon weights) and the gradient-error modes of the k-space tab.
- Phantom designer: a "Simulated region" tab simulates only part of the phantom
  (FOV around the isocentre and a ppm range), the default sphere is editable,
  and a warning shows when the sequence FOV reaches beyond the simulated phantom
  FOV.
- Ideal-crusher banner when a generated sequence runs with gradient spoiling.
- Bruker loader reads the applied gain (`ACQ_CalibratedRG`) and warns below
  RG 10; SNR budget flags whole-object FID or brightest voxel below SNR 1 with
  the averaging needed for SNR 3.

### Changed

- The Geometry tab is called Setup and zooms freely. Phantom + B1 is a sub-tab of
  both Phantom and B1 Fields.
- Sequence settings are shown per tab and hidden by default. Tab bars scroll
  with two-finger gestures, and trackpad slice scrolling accumulates before a
  slice step.
- The "Sequence parameters changed" notice in Setup appears only when FOV,
  matrix, slices or offsets change, not for timing edits such as TE or TR.
- Analysis plots (PSF, spin probe, signal, Explorer) cannot be zoomed beyond the
  data range. PSF plots are static.
- SS-bSSFP defaults to the SLR pulse with sharpness 1.
- The default scanner profile has gradient limits of 400 mT/m and 3000 T/m/s.
  The advanced 13C bSSFP builders default to 400 mT/m and 4000 T/m/s.

### Fixed

- Sequence gradients use the gyromagnetic ratio of the imaged nucleus. 13C
  sequences had about four times the physical gradient limit, and unknown
  nuclei are rejected.
- Readout ramps are at least the ADC dead time, and bSSFP keeps a centred ADC
  at any bandwidth.
- ADC time tolerance scales with scan duration, so long multi-repetition scans
  no longer fall back to a wrong Cartesian reconstruction.
- Loaded results saved without an acquisition layout get the inferred one, so
  spirals saved before undeclared-spiral detection no longer show as a 1×N
  image.
- PSF Analysis no longer fails with `NoneType` after switching the k-space
  plane.
- Noise scans with non-white noise use the spectral-median sigma.
- The PSF k-space modulation plot keeps a minimum y range.
- Sequence preset files serialise numpy arrays, and pyqtgraph image items guard
  against degenerate levels.
- ParaVision exports write date stamps with English day and month names
  whatever the locale of the exporting machine.

## [2.9.5] - 2026-10-26

### Added

- Reconstruction Explorer: **Average repetitions** option that shows the complex
  mean over all repetitions (before receive-channel combination), whichever
  component is displayed.
- Selectable phase-encoding orders: FLASH, IR-FLASH and EPSI-MGE acquire lines
  linearly or centrically; CSI and the 3D bSSFP family (bSSFP, SS-bSSFP,
  ME-bSSFP) combine one order per axis with a swappable inner loop axis, plus
  elliptical-centric. The Bruker export stores signed `EncSteps` and
  `CENTRIC_ENC`, and falls back to k-space order with a warning for 3D orders
  that are not a ky-inner loop.
- Spin probe export (`.nc`/`.npz`, `SequenceProbeResult.save/load`) with a
  `load_spin_probes.ipynb` loader notebook, a selector for every retained probe
  of the session and a hint in the Spin Probe tab while no probe has run. The
  tabs are reordered: Sequence, Geometry, Reconstruction Explorer, Spin Probe,
  Signal, Spatial Magnetization, 3D Magnetization Animation, Log.
- Parameter loops over spin probe parameters and over phantom T1/T2 (pool values
  or scaled maps), with `loop_id` in the loop metadata and an optional
  `load_simulations.ipynb` next to disk loops and batch project exports.
- SS-bSSFP targets are edited in a per-metabolite table (RF offset, receiver
  offset, flip angle, startup flip); every table value can be looped.
- Phantom designer: isotope (¹³C) enrichment, volume and observed amount; peak
  amplitudes are molecule concentrations in mM, the receiver calibration scales
  its noise by the enrichment and the SNR budget lists it. The default spectral
  window is 5 ppm with 257 points. Receiver noise errors open a warning with a
  button to the Receiver / Noise tab.
- User guide rewritten around non-obvious behaviour, kernel internals moved to
  `docs/simulation_kernels.md`, and a README/guide section on Bloch projects
  versus exported results with loader notebooks.

### Changed

- Python 3.10 or later is required (pypulseq 1.5.0 does not import on 3.9).
- PyQt5, pyqtgraph, PyOpenGL and pypulseq are regular dependencies, so
  `pip install blochsimulator` installs the GUI and Pulseq support; the `gui`
  and `pulseq` extras remain as empty aliases.

### Fixed

- SLR pulses are now real Shinnar–Le Roux designs (least-squares beta
  polynomial, minimum-phase alpha, inverse SLR per flip angle). The former
  equiripple design produced end spikes hidden by a Tukey taper, visible
  shoulders and a Nyquist zigzag for odd sample counts. SLR sharpness now sets
  the time-bandwidth product (TBW = sharpness + 1), which is also used for the
  slice-select gradient.
- The phantom designer spectrum preview redraws after each peak edit instead of
  showing a stale peak position, and its reference line uses the sequence
  reference. The Phantom and Phantom + B1 tabs show the sequence's default
  sphere until a phantom is created or loaded.
- Sequence compile errors are shown in a dialog, and cancelling without a
  running simulation thread no longer fails.

## [2.9.4] - 2026-10-25

### Added

- PSF Analysis tab: point-spread function and slice profile of Cartesian 2D,
  EPI and 3D sequences from point sources simulated through the real sequence,
  with FWHM, broadening, peak shift, side lobe and slice cross-talk metrics.
- Standalone multi-slice Inversion Recovery (2D) sequence with global or
  slice-selective inversion, EPI, gradient-echo or TurboFLASH readout and
  per-slice TI definitions; voxelwise T1 fit
  (`relaxometry.fit_inversion_recovery_t1`).
- PRESS single-voxel spectroscopy and slice-selective FID spectroscopy sources.
- Spectral-spatial schedules in EPI and a compressed sensing module
  (`sequence.compressed_sensing`, retrospective).
- Sequence presets (save, load, import/export, startup preset) and a shared
  colormap list.
- Reconstruction Explorer: phantom resampled onto the image grid next to
  reconstructions, region outlines, voxel composition and a synced 3D phantom
  tab.
- Mouse phantom: ¹H nucleus with eight tissue-water pools (per-tissue PD, T1,
  T2) and gadolinium DCE (extended Tofts, whole-body kinetics, ΔR1/ΔR2 epochs in
  the reference and spin-major kernels); nucleus selector and nucleus-matching
  compounds in the designer.

### Changed

- The inversion-recovery options were removed from the 2D FLASH and EPI forms;
  use the Inversion Recovery (2D) source.
- The Reconstruction Explorer tab turns green after a run, phantom outlines are
  drawn at the phantom's resolution, and the voxel plot defaults to manual
  contrast.
- Clearer message when calibrated receiver noise is applied to a result without
  voxel-volume weighting.

### Fixed

- Coronal and sagittal CSI are reconstructed in their encoding frame; the
  Reconstruction Explorer no longer fails with `KeyError` for them.
- Merged per-pool pass results name every pool, and old projects are repaired
  on load.
- Writing a `.seq` file from the RF + Slice Selection source no longer raises
  `KeyError`.
- The reappearing voxel plot keeps its height.

## [2.9.3] - 2026-10-23

### Added

- Free Mode: 3D volume positions (xyz) drawn as a lattice with a slice filter,
  volume slices as maps in the Spatial tab and in exported notebooks, 10 mm
  default volume FOV.
- Free Mode 3D Vector view: live mode for hand-played 90°/180° pulses and
  Gx/Gy/Gz gradients; Gradient & RF Tour with longer lobes, flip-back to z and
  tip-path tracking off by default.
- Subvoxel pathway recommendation: weighted coherence-pathway (EPG) grid
  recommendation with per-voxel jitter, a Spoiling Analysis tab, and automatic
  adjustment of the subvoxel grid to the recommendation.
- Named scanner profiles in the Scanner settings tab.
- Phantom geometry buttons that copy the sequence FOV per axis or double the
  matrix.

### Changed

- The default RF time step is 20 µs (`very_fast`).
- Free Mode timing fields: typing 0 selects the shortest allowed TR/TE; live
  trace fading and colour accents.
- Free Mode Slice Select + Rephase defaults to a 3 ms 90° sinc pulse.

### Fixed

- Free Mode Slice Select + Rephase TR.
- Display math in two developer docs no longer parsed as a list or heading.

## [2.9.2] - 2026-10-22

### Added

- Receiver noise calibration and SNR budget with a reference scan model
  (saturation, T2* decay, coil fields) and loading of measured FID and noise
  scans.
- Reconstruction Explorer: larger layout, geometry sections, designer starting
  from a default sphere, voxel Spectrum/FID/time-course view.
- Geometry tab: live preview from the form, ETA and contrast, draggable FOV and
  slice package, read/phase FOV offsets for all generated sequences.
- Free Mode: repetitions, global B1/gradient field arrows, gradient integral
  of extra lobes, Labels checkbox in the 3D vector view.
- Dynamic simulations on the native RF raster.

### Changed

- The RF pulse library ships as package data.

### Fixed

- Mouse designer polarization for legacy values and rebased nuclei.
- Simulation ETA, AHP library pulse amplitude units, decimal pulse durations
  in amp/phase file names, CustomPulse duration/flip angle on resampling.

### Added

- The Mouse Phantom Designer accepts absolute polarization in percent, with
  the thermal multiple shown alongside it using nucleus, B0 and a saved
  temperature; mouse injections use mM × µl with a derived µmol dose and
  polarized amount, and legacy dose-only files retain their amount without an
  inferred recipe. The spectral Phantom Designer keeps "× thermal" and gains
  a sample temperature with the thermal polarization it stands for. Calibrated
  noise and physical signal display use the phantom's explicit temperature
  when available.
- Settings → Interface offers persistent Sequence signal units: physical
  fully polarized amounts (mol with SI prefixes, by default) or SNR units
  (noise σ = 1 per quadrature). Existing results redraw immediately across
  signal, Cartesian frame/volume, CSI and split views; spiral images use a
  labelled per-frame noise estimate. The reference FID follows SNR units with
  ±1 noise lines. Missing calibration/noise metadata falls back explicitly to
  simulation units; live previews retain simulation units.
- Sequence Mode receiver noise from a relative SNR or a `ReceiverCalibration`
  from a measured phantom FID (concentration in mM, volume in ml, averages,
  bandwidth, flip angle, enrichment, temperatures and a loading noise factor),
  reproducible seeds, and new realizations without rerunning Bloch
  simulation. Relative SNR is the single-scan SNR of the ideal 90° FID of the
  whole object (initial magnetization plus any delivered bolus dose) at a
  reference bandwidth, so it is independent of grid and signal weighting; runs
  record that amplitude as `receiver_acquisition["ideal_fid_amplitude"]`.
  Noise scales with √(bandwidth) per ADC event; calibrated noise also with
  √(averages) of the reference scan. Projects and result exports retain the
  clean ADC stream and receiver settings.
- `units.thermal_polarization(nucleus, field_strength_t, temperature_k)`
  returns the Boltzmann polarization for spin-1/2 and higher-spin nuclei.
- Receiver / Noise has its own tab between Phantom + B1 and Simulations with
  an SNR budget instead of example images: reference phantom (nuclei,
  polarization, sensitivity per µmol), ideal whole-object FID SNR, SNR per
  readout bandwidth, image-voxel shares of the object and, after a run, the
  matched-filter SNR (also per species) with a sum-rule estimate for the
  brightest voxel. A reference FID draws the setting with ±σ. Entered
  calibration values are previewed before they are set.
- The relative SNR and measured noise std support adaptive spin-box arrows and
  scientific notation.
- An optional reference scan model in the receiver calibration describes how
  the phantom FID was measured: T1 saturation from TR, dummy scans and
  averages, T2* decay until the measured point, and the B1 workspace coil
  sampled over a sphere or cylinder at the phantom position. Its amplitude per
  ideal 90° FID (`ReceiverCalibration.signal_efficiency`, from
  `reference_signal_efficiency`) replaces sin α, so a saturated, decayed or
  off-centre reference no longer reads as lower receiver sensitivity. The SNR
  budget lists the factor and its inputs; runs reject a coil-dependent
  calibration for an object without B1 maps.
- **Load FID…** and **Load noise scan…** fill the receiver calibration from
  measured data. They read ParaVision 1-D raw data (`fid` or `rawdata.job0`
  with `acqp`, integer or float, either byte order) or complex arrays
  (`.npy`, `.txt`, `.csv`, `.dat`). The FID amplitude is extrapolated through
  the digital-filter group delay with T2*. The noise std comes from a
  matching 0° noise scan (same NA, receiver gain and bandwidth) or the FID
  tail. Averages, bandwidth, flip angle, TR, dummy scans and the amplitude
  delay come from the scan parameters, and warnings flag a non-white tail or
  low SNR (`sequence.measured_fid`). **Set calibration** refuses a loaded FID
  of another nucleus or field strength.
- The Geometry tab colours the object by the phantom property with the
  largest spatial differences: anatomy labels or dominant species regions
  first, otherwise the widest map (concentration, T1/T2, kPL, delivery,
  shifts, B0, ...). A selector overrides the automatic choice and the summary
  shows a legend.
- The Geometry tab follows FOV, matrix and slice edits in the sequence form
  without generating the sequence; the last generated placement stays as a
  dotted outline. A notice says that timing and k-space are not regenerated
  yet and offers to generate the sequence.
- Generated FLASH takes read and phase offsets that move the FOV centre in
  the sequence itself: the ADC frequency offset shifts the read FOV and the
  receiver phase per phase-encoding step shifts the phase FOV, so the
  exported `.seq` carries them too (`ReadOffset`/`PhaseOffset` definitions).
  Image coordinates, DICOM, NIfTI and Bruker export, the Geometry tab and its
  coverage notes follow the shifted centre.
- EPI, EPSI, CSI, 3D bSSFP, SS-bSSFP and ME-bSSFP take read and phase offsets
  the same way: Cartesian readouts shift the ADC frequency (reversed lobes
  with the opposite sign) and the receiver phase, CSI ramps the phase of its
  encoding steps. Spiral and 3D radial readouts store the offsets with
  `OffsetEncoding = reconstruction`; their reconstruction applies the
  matching k-space phase ramp before gridding. Every sequence form has Read
  offset and Phase offset fields, and the Geometry tab previews them.
- The FOV and slice package can be dragged in the Geometry tab views: the
  drag maps to read, phase and slice offsets through the sequence frame,
  snaps to 0.1 mm, shows the shift while dragging and fills the sequence form
  (the live preview follows). Shift keeps the largest axis only, a right
  click cancels, and dragging outside the FOV still pans the view.

### Changed

- Sequence-mode ETA now uses cumulative post-compilation throughput, preventing
  individual uneven work chunks from causing abrupt remaining-time changes.

### Fixed

- 3D radial image coordinates and exported positions sat half a voxel off:
  voxel N // 2 holds the FOV centre, as the reconstruction places it.
- The Sequence-mode ETA counts completed voxels instead of a misscaled chunk
  count and gets an early run rate from a small first chunk, so it no longer
  jumps or stalls. Progress, elapsed and remaining time share one line.
- `CustomPulse.compile` keeps the duration and flip angle of loaded pulses on
  any raster (a 1 ms hard pulse resampled to 3 us rotated by 89.4 instead of
  90 deg) and resamples custom gradients together with B1.
- Dynamic sequence simulations with `simulation_timestep_s=None` (native RF
  raster) no longer fail while writing the result metadata.
- Library pulse names such as `load_pulse("bruker/13C_Ultimate_SPSP_Pulse_QuEMRT")`
  and `CustomPulse("AHP_5ms_Hsn")` resolve in source checkouts and pip
  installs. The `.exc`/`.dat` pulses now ship as package data; before, only
  the PyInstaller app contained them.
- `load_amp_phase_dat` reads decimal durations from file names: `pulse_2.5ms.dat`
  lasted 5 ms and `HS_0.25MS.dat` 25 ms. The GUI import dialog always passes
  its own duration and was not affected.
- The library pulse `AHP_5ms_Hsn` stores its amplitudes in percent and now
  peaks at `max_b1_gauss` (1 G) instead of 100 G, by name and by file path.
  A JSON file next to an amp/phase pulse (`AHP_5ms_Hsn.json`) records its
  import options; `load_pulse_from_file` uses them for options it is not
  given. The GUI import dialog asks for the unit and rescales to the flip
  angle, so it was not affected.

## [2.9.1] - 2026-10-21

### Added

- Sequence results export as Bruker ParaVision studies
  (`export_bruker_dataset`): `subject`, scan folder with `acqp`, `method`,
  `fid` and/or `rawdata.job0`, and reconstructed `pdata/1` (`2dseq`,
  `visu_pars`, `reco`, ...). ParaVision 7.0.0 (default) and 6.0.1 are checked
  against scanner data, 5.1 and 360 V3.6 against public example datasets
  (BrukerAPI test data, PV360_StdData). The method
  (FLASH, MGE, EPI, CSI, SPIRAL, NSPECT) is suggested from the acquisition, a new
  study is created by default, and a scan can be appended to an existing study.
- Real ParaVision datasets can serve as templates (`load_bruker_template`):
  owner, operator, station, subject, study, coils and reference frequencies
  flow into the exported study and can be edited or anonymized
  (`anonymize_template`) before export.
- DICOM export (`export_dicom`, MR Image Storage, one file per image) with
  scanner geometry, echo/repetition indices, separate pool and phase series,
  and CSI metabolite maps. NIfTI export (`export_nifti`) writes one RAS-oriented
  volume per series with a BIDS-style JSON sidecar. Both share the subject and
  study of a Bruker export from the same run and need the new `export` extra
  (`pip install blochsimulator[export]` for pydicom and nibabel).
- One export dialog for sequence results (File → Export and the sequence
  workspace) selects NetCDF, notebook, HDF5, NPZ, Bruker, DICOM and NIfTI
  together, with ParaVision version, raw files, method, scan name, geometry,
  template preview/editing, anonymization and new-study/append options. Raw
  data are stored complex-conjugated by default, like measured ParaVision data
  (`RECO_qopts = COMPLEX_CONJUGATE`); the option can be switched off.
- Free Mode samples positions along a line (x, y or z) or on an xy, xz or yz
  grid. The Spatial tab shows planes as |Mxy|, phase and Mz maps with
  row/column profiles, the 3D view lays positions out as rows and floor
  lattices, and sweeps, notebooks and spatial exports record the geometry.
- Free Mode sequence design has a slice-axis selector, extra gradient lobes on
  any axis and an internal FID sequence. The sequence diagram shows one lane
  per channel on a shared time axis, and the preview has an overview strip with
  optional timing markers.
- Dynamic phantoms gain per-voxel washout (clearance, renal excretion into
  ureters and bladder) and voxelwise per-pool chemical-shift maps (ppm) with
  co-labelled pyruvate inflow. The mouse phantom uses them for urinary
  transport and pH-dependent shifts.
- The Sequence workspace falls back to an on-resonance default sphere per
  nucleus when no phantom is loaded and shows a Geometry tab (object, simulated
  grid, FOV, slice package) before the run. The parameter loop can sweep
  phantom parameters.
- The spin probe offers hyperpolarized or thermal longitudinal equilibrium and
  declared ideal spoiling.

### Changed

- The spin-major kernel (executor API 5) runs two to six pools with delayed
  per-voxel inflow, caches RF propagators for N-pool phantoms and RF-spoiling
  phase, supports per-pool frequency offsets and folds washout into its cached
  coefficients. Repeated RF pulses compile identically in a pulse-local frame,
  so all repeats share one cache key. The three-pool `dyn_epsi_test` run drops
  from ~115 s to ~84 s, and the mouse washout case is ~18x faster than the
  optimized kernel. The native multi-pool plan applies washout too.
- FLASH is the default sequence and the CSI matrix defaults to 16x16. The mouse
  phantom defaults to a 32x32x105 mm FOV.
- Mouse perfusion pools decay with T2* by default (switchable to T2), and the
  injection is specified by concentration and volume.
- The phantom designer shows inherited peak values, polarization as "x thermal"
  and has a dedicated B0 tab.
- EPSI / MGE parameters now resolve against each other as you edit them. The
  sampling bandwidth snaps to the nearest ADC/RF-raster-compatible value
  (fixing the ADC-delay raster error at e.g. 150 kHz), and echo spacing, TE1,
  TR and the measurement interval are raised when a change pushes them below
  their shortest possible value. Values are never lowered automatically, and a
  status line under "Timing" lists the adjustments and the current minima.
  `make_pulseq_epsi_mge(timing_only=True)` returns these limits without
  building a sequence.
- FLASH uses the same automatic timing resolution: bandwidth, TE, TR and the
  acquisition interval are raised to the shortest feasible values (per RF pulse
  of an SPSP schedule), with a status line under the timing fields.
  `make_pulseq_flash(timing_only=True)` returns the limits.
- Cartesian EPI resolves bandwidth, TE and the acquisition interval the same way
  (`make_pulseq_epi(timing_only=True)` returns the limits); spiral is unchanged.
- The timing fields that are resolved automatically (bandwidth, TE, TR, echo
  spacing, acquisition interval) apply typed values on Enter or focus loss, so a
  half-typed number such as the "3" of "3000" is never corrected.
- The sampling-bandwidth field of FLASH and Cartesian EPI is now rounded up when
  it shows the bandwidth the builder achieved, so repeated generation no longer
  lowers the bandwidth step by step (150 → 142.9 → 133.3 → 125 kHz).

### Fixed

- RF designer flip angles are exact (a 90 deg hard pulse no longer rotates by
  90.9 deg), and spin echo, inversion recovery and similar builders keep pulse
  area when resampling custom pulses.
- bSSFP builders use the realised alpha/2 spacings, lock multi-echo receiver
  phase to the exciting pulse and centre radial echo trains. SSFP startup
  spacing follows the Pulseq centre-to-centre convention.
- Hyperpolarized spin probes relax toward the thermal level from above instead
  of toward zero.
- The sequence preview can no longer be zoomed or panned before time 0.
- SS-bSSFP receiver/phantom matching refreshes when the reference or field
  changes.

## [2.9.0] - 2026-10-17

### Added

- Added a strict Float64 spin-major dynamic executor with bounded work buffers,
  deterministic thread reduction, and cached affine propagators for repeated
  RF segments. Two-pool models support spatial complex Tx sensitivity,
  multiple receive coils, subvoxel sampling, and existing inflow modes.
- "Plan metabolite excitation…" in the RF settings of generated sequences
  designs one metabolite-selective spectral-spatial pulse per target
  (`design_metabolite_selective_pulse`) from a metabolite list. For FLASH,
  the ordered steps (for example pyruvate 10°, then lactate 30°) become the
  pulse schedule. A flip-angle matrix shows how much each pulse excites
  the other peaks.

### Changed

- The spectral-spatial pulse designer opens without simulating. Its excitation
  map runs in a background thread and is cached, so reopening the designer
  for an unchanged pulse is immediate.

- The settings dialog offers only Optimized and Strict reference sequence
  kernels and Native automatic (`native_parallel`, now the default) and
  Optimized NumPy dynamic kernels. Saved choices that are no longer offered
  fall back to the default.
- The kernel benchmark compares Sequence Bloch kernels against
  `strict_reference` instead of `reference`.
- `scripts/validate_dynamic_precision.py` compares dynamic kernels against the
  optimized Float64 result instead of a Float32 shadow run.

### Fixed

- Dynamic precision validation now executes requested subvoxel sampling and
  checks every pool, final state, checkpoint, and available reconstruction
  against explicit Float64 tolerances. Failed comparisons return a failing
  exit status; native-path variants and timestep refinement can be compared.

### Removed

- Removed the experimental Metal backend, including the `metal_hybrid`
  dynamic kernel and the Metal feasibility probe.
- Removed Float32 dynamic simulation. Dynamic state is always integrated in
  Float64; `BlochSimulator(dynamic_sequence_precision=...)` and
  `simulate_dynamic_sequence(simulation_precision=...)` no longer exist.
- Removed the Python-only `sequence_kernel="reference"`. Use
  `"strict_reference"`, which runs the same general rotation-matrix path
  without fast math.
- Removed the unused `simulate_phantom_grouped` extension function and the
  ineffective `use_grouped` argument of `BlochSimulator.simulate_phantom`.

## [2.8.4] - 2026-10-16

### Added

- Added manually entered, comma-separated parameter-loop values. The entered
  order and repeated values are retained, with a preview plot beside the
  existing formula workflow.
- Added export of parameter-loop results directly to separate project files to
  limit memory use, including configurable, collision-safe file names.
- Added configurable batch export names for simulations retained in the
  session.

### Changed

- Project archives are written atomically and stream compressed arrays directly
  into the archive, avoiding duplicate in-memory magnetization arrays.
- Added `ipympl` to the notebook dependencies and documented the Conda setup
  for notebooks and the Python API.

### Fixed

- Prevent switching the displayed session simulation while a parameter loop is
  running.

## [2.8.3] - 2026-10-14

### Added

- Disable the slice-selection gradient in RF + Slice Selection to inspect
  the full spatial magnetization after RF alone. Slice controls and rephasing
  become inactive, and the viewer labels the result After RF excitation.

### Fixed

- Update sequence progress and remaining-time estimates after each spectral
  component chunk, including single-component phantoms. Start timing the
  simulation rate after compilation and allocation.

## [2.8.2] - 2026-10-12

### Added

- Added RF + Slice Selection in Sequence Mode for 3D magnetization volumes
  after one excitation, with selectable slice normal and offset, shared RF
  pulse controls, optional slice rephasing, and Pulseq/notebook export.
- Automatically retain the state before optional rephasing and label both
  states in Spatial Magnetization. Results and controls persist in projects.
- Select individual parameter-loop runs directly in Spatial Magnetization,
  preserving the chosen map, observation stage, and pool when available.

### Fixed

- Use the sequence's declared nucleus when exporting physical RF and
  gradient waveforms for spectral component phantoms.

## [2.8.1] - 2026-10-11

### Added

- Added formula-based parameter loops with an editable expression, start and
  end values, point count, and a preview of the generated values. Expressions
  such as `sin(x)` and `x^2` are applied to evenly spaced input points.
- Added a simulation selector to Reconstruction Explorer so individual loop
  iterations can be inspected directly, with parameter values in their names.
- Added adaptive AHP/AFP integration for Free Induction Decay in Free Mode,
  with independent waveform sampling, internal integration, and saved output
  spacing, plus numerical validation and usage guidance.

### Changed

- Parameter loops accept finite values outside the sequence form's default
  ranges, including negative RF scales and scales above 10. Form controls
  expand to preserve requested values instead of silently clipping them.
- Reduced Free Mode memory use by storing a configurable output raster,
  bounding plot and animation samples, and releasing previous result views
  before a new simulation starts.
- Improved cancellation, progress reporting, and UI responsiveness during
  Free Mode simulations, including releasing the Python interpreter lock
  while the serial native kernel computes.

### Fixed

- Kept Reconstruction Explorer's simulation list synchronized with renamed
  and deleted session runs.
- Preserved exact final magnetization when the saved output raster does not
  include the last integration point.
- Corrected Free Induction Decay tail timing and kept RF waveform timing
  independent of saved result sampling in plots and notebook exports.
- Included the strict reference kernel's Cython source in source distributions
  so the package can be rebuilt from the published source archive.
- Made the commit test hook use the active Python environment instead of a
  machine-specific interpreter path.

### Compatibility notes

- Integer loop parameters remain rounded to the form's integer representation;
  the sequence builders still validate physical requirements such as positive
  durations and matrix sizes.
- Adaptive Free Mode integration retains the existing proton-based kernel
  convention. It does not correct non-proton nucleus scaling in that legacy
  path; see [AHP/AFP validation and limitations](https://github.com/LucaNagel/bloch_sim_gui/blob/main/docs/free_mode_ahp_performance.md).

## [2.8.0] - 2026-09-30

### Added

- Added spectral-spatial RF pulse design with two-dimensional excitation-map
  validation, metabolite-target presets, Pulseq export, and reusable pulse
  libraries with deterministic cyclic schedules for generated sequences.
- Added a strict Float64 sequence-simulation reference kernel, explicit
  numerical-contract metadata, and a shared capability registry for selecting
  and reporting available simulation backends.
- Added a bounded native execution plan for dynamic spectral simulations,
  supporting reproducible parent-voxel chunking, receive coils, spatial
  transmit fields, dynamic $B_0$, delayed kinetics, multi-pool conversion, and
  controlled fallback to the established NumPy path.
- Added expanded mouse-perfusion authoring and preview controls, including
  independent physical anatomy size and position, live perfusion views, and
  voxel-specific spectra.

### Changed

- Improved dynamic-simulation throughput with persistent native RF blocks,
  bounded coefficient tables, deterministic signal reduction, and automatic
  OpenMP parallelization for suitably large simulations.
- Improved sequence-simulation and reconstruction interfaces with clearer
  backend status, kernel availability, and retained project display state.
- Extended benchmarks, validation utilities, and developer documentation for
  native kernels, numerical contracts, and acceleration evidence.

### Compatibility notes

- The optimized dynamic native paths have a `float64-close` numerical
  contract; use the strict reference kernel when reproducible validation is
  required. Unsupported capabilities, constrained memory, and unavailable
  experimental hardware continue to fall back to the compatible CPU path.
- Spectral-spatial schedules are stored separately from pulse definitions.
  Existing projects containing the former single pulse setting are migrated to
  a deterministic legacy schedule.

## [2.6.3] - 2026-08-31

### Added

- Added an explicit sequence reference frequency for spectral and dynamic
  simulations, including Pulseq metadata, frequency validation, visualization,
  and Bruker export propagation.
- Added per-shape pyruvate-to-lactate conversion rates with optional spatial
  overrides, linearly interpolated inflow controls, and selectable set-value or
  simulated-value kinetics previews.
- Added the `T1_multiphantom.npz` spectral phantom as a downloadable GitHub
  Release asset.

### Changed

- Unified analytic RF pulse sampling between Free Mode and Sequence Mode and
  made pulse samples symmetric on the RF raster.
- Improved GUI layout, group-title styling, B1 preview synchronization,
  reconstruction contrast handling across slices and repetitions, and result
  tab guidance.
- Limited subvoxel sampling and physical spoiler diagnostics to
  gradient-waveform spoiling; ideal spoilers consistently use one spin per
  voxel.

### Fixed

- Corrected spectral reference offsets across static and dynamic phantoms and
  exports.
- Fixed spoiler-control visibility and consistency across generated and loaded
  sequence sources.

## [2.5.0] - 2026-08-25

### Added

- Added train-wide gradient-spoiler coherence analysis, automatic FLASH spoiler
  moments, and train-safe subvoxel-grid recommendations based on the actual ADC
  moment history.
- Added deterministic stratified subvoxel sampling as an alternative to the
  regular midpoint grid, together with memory-limit checks and convergence
  tests for large subvoxel simulations.
- Added a FLASH spoiler-train benchmark, flip-angle sweep tooling, and an
  expanded SS-bSSFP spoiling-validation tutorial.
- Added direct RF Pulse Designer and waveform-file input to all generated
  sequence families, including retained complex phase, carrier offset, and
  reference-flip-angle scaling.

### Changed

- Unified analytic RF generation across Free Mode, the GUI sequence builders,
  and standalone scripts. Sinc, SLR, Gaussian, and block pulses now report TBW
  and bandwidth from the completed pulse shape; SLR sharpness also controls the
  temporal lobe structure.
- Standardized generated-sequence RF fields, sampling-bandwidth handling, and
  scanner-raster rounding across Cartesian, radial, spectral, and multi-echo
  builders.
- Improved sequence-workspace memory guidance, B1 controls, slice exploration,
  and reconstruction contrast controls, including a series-wide contrast range
  with display headroom.

### Compatibility notes

- RF time-bandwidth product and bandwidth metadata for analytic pulses now
  describe the generated waveform rather than echoing a legacy construction
  parameter. Code that compares these fields to user input should use the
  reported values from the generated sequence.
- Existing midpoint subvoxel sampling remains the default; deterministic
  stratified sampling is opt-in.

## [2.4.0] - 2026-08-16

### Added

- Added a private, macOS-only Metal numerical-feasibility probe and expanded
  dynamic precision validator with `.blochproj` loading, species/phase/
  low-signal/error-growth metrics, deterministic-repeat checks, memory
  enforcement, and machine-readable Apple M3 gate evidence. The Metal probe
  is not a selectable simulation backend because it failed the provisional
  accuracy gate.
- Added an opt-in CPU/Metal subvoxel hybrid to the validator and GUI dynamic
  kernel setting. It runs disjoint centre-symmetric Float64 calibration and
  validation samples concurrently with bounded GPU spin chunks, applies a
  complex phase/amplitude correction, and returns the untouched Float64 CPU
  result whenever the held-out accuracy check fails or Metal cannot be used.

- Added spatial transmit (B1+) and receive (B1-) field support to phantom and
  sequence simulations, including multi-channel receive sensitivity maps.
- Added a B1 field workspace for generating presets, importing field maps,
  transforming and previewing fields, and applying them to phantoms.
- Added self-contained `.blochproj` project files for saving and restoring the
  workspace state, phantom, B1 fields, sequence program, and simulation results.
- Added physical RF and gradient waveform data, effective B1 maps, and related
  metadata to sequence results and exports.
- Added advanced 3D multi-echo and spectral-selective bSSFP sequence builders,
  together with improved acquisition-frame and encoding metadata.
- Added additional sequence controls, result views, probe visualizations, and
  notebook export content.
- Added rotatable cylinder geometry in the phantom designer.
- Added phantom-voxel-referenced SS-bSSFP end-volume spoilers, validation of
  named receiver offsets against spectral-phantom peaks, exact 0° target
  pulses, and in-GUI FLASH/SS-bSSFP coherence and regular-grid alias checks.
- Static spectral sequence results now retain component-resolved signals for
  metabolite-specific reconstruction. A Python validator and Jupyter tutorial
  reproduce spoiler convergence and crosstalk checks from saved projects.

### Changed

- Dynamic pyruvate/lactate simulations now cache concentration coefficients,
  fuse coupled inflow/concentration kinetics in a native voxel kernel, and
  execute repeated RF raster intervals in persistent OpenMP waveform blocks.
  Single-coil ADC observation also avoids an all-ones weighting temporary.
- Sequence ETA calculation now excludes import/compilation time and uses a
  smoothed measured solver throughput after the first progress sample.
- Generated spoilers are now treated as ideal transverse crushers: at the
  explicitly marked spoiler end, transverse magnetization (`Mx` and `My`) is
  set to zero while longitudinal magnetization (`Mz`) and the remaining
  simulation dynamics are preserved. This avoids implying unresolved
  intravoxel dephasing when gradient-waveform subvoxel simulation is not
  selected.
- Expanded sequence result export with physical units and improved Cartesian,
  spiral, and multi-receive-channel acquisition handling.
- Refined the sequence simulation workspace, phantom tools, volume viewer, and
  application layout.

### Compatibility notes

- CPU Float64 remains the reference and default. The unchecked Metal probe is
  not exposed as a simulation backend. The GUI offers only the experimental
  checked CPU/Metal hybrid with automatic exact-CPU fallback; CPU-only imports
  and builds remain supported.

- The ideal spoiler behavior is applied only to spoiler endpoints explicitly
  identified by generated sequence metadata; arbitrary gradients are not
  automatically classified as spoilers.
- Existing projects and simulations without spatial B1 fields continue to use
  uniform transmit and receive sensitivity.

[2.6.3]: https://github.com/LucaNagel/bloch_sim_gui/compare/v2.6.2...v2.6.3
[2.8.0]: https://github.com/LucaNagel/bloch_sim_gui/compare/v2.7.0...v2.8.0
[2.5.0]: https://github.com/LucaNagel/bloch_sim_gui/compare/v2.4.0...v2.5.0
[2.4.0]: https://github.com/LucaNagel/bloch_sim_gui/compare/v2.3.0...v2.4.0
