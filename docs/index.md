---
html_theme.sidebar_secondary.remove: true
---

# Bloch Simulator

**Simulate MRI spin physics and complete scanner acquisitions, from a single
isochromat to a hyperpolarized mouse.**

Bloch Simulator solves the Bloch equations with a fast C core, based on the
solver by Brian Hargreaves (Stanford). It comes with an interactive desktop
GUI and a Python API:

- **Free Mode** shows how spins respond to RF pulses, gradients, relaxation
  and off-resonance, over frequency and position.
- **Sequence Mode** runs a complete [Pulseq](https://github.com/pulseq/pypulseq)
  sequence on a 3D phantom with spectra, kinetics, B0 and B1 fields, and
  reconstructs what the scanner would measure.

```bash
pip install blochsimulator
blochsimulator-gui
```

```{image} _static/media/sequence_mode_demo.gif
:alt: Sequence Mode workflow: phantom design, B0 and B1 fields, simulation and reconstruction
:class: hero
```

::::{grid} 1 2 2 4
:gutter: 3

:::{grid-item-card} {octicon}`rocket` Getting started
:link: getting_started/index
:link-type: doc

Install the package, open the GUI and run a first simulation in Python.
:::

:::{grid-item-card} {octicon}`book` User guide
:link: user_guide/index
:link-type: doc

How the workspaces fit together and which settings are easy to get wrong.
:::

:::{grid-item-card} {octicon}`mortar-board` Tutorials
:link: tutorials/index
:link-type: doc

Notebooks: run the simulator without the GUI and load saved results.
:::

:::{grid-item-card} {octicon}`code` API reference
:link: api/index
:link-type: doc

Simulator, sequences, phantoms and fields, grouped by task.
:::
::::

## What you can simulate

::::{grid} 1 1 2 2
:gutter: 3

:::{grid-item}
**Free Mode**

- Endpoint or time-resolved simulation of tissues with T1, T2 and proton density
- RF pulses: rectangular, sinc, Gaussian, adiabatic, BIR-4 or loaded from file
- FID, spin echo, gradient echo, inversion recovery, slice selection, EPI, SSFP
- Magnetization, spectrum, spatial profile, heatmap and 3D vector views
- Parameter sweeps and GIF/MP4 export
:::

:::{grid-item}
**Sequence Mode**

- Generated or loaded Pulseq sequences: FLASH, EPI, spiral, EPSI, CSI,
  RARE/TSE, PRESS, inversion recovery, 3D bSSFP variants
- Spectral-spatial RF design with per-metabolite pulse schedules
- 3D spectral phantoms, hyperpolarized pyruvate → lactate kinetics, mouse
  perfusion and human head phantoms
- Receiver noise calibrated from a measured phantom FID
- Reconstruction Explorer, PSF and spoiling analysis, export to `.seq`,
  NetCDF, HDF5, Bruker, DICOM and NIfTI
:::
::::

```{toctree}
:hidden:
:maxdepth: 2

getting_started/index
user_guide/index
tutorials/index
concepts/index
api/index
development/index
```

Bloch Simulator is research software and not a medical device. If you use it
in a publication, please cite it; see {doc}`development/citation`.
