# First steps in the GUI

Start the GUI from a terminal:

```bash
blochsimulator-gui
```

From a local Jupyter notebook, `!blochsimulator-gui` works too (not on remote
servers or Colab).

## Two workspaces

Switch between them with the **Workspace** selector at the top right. The bar
on the left shows the tabs of one group: **Setup**, **Results** or
**Analysis**.

| | Free Mode | Sequence Mode |
| --- | --- | --- |
| Purpose | Understand spin behaviour: RF pulses, relaxation, off-resonance, slice profiles | Simulate a complete acquisition as a scanner would |
| Object | A set of isochromats over frequency and/or position | A 3D phantom (shapes, spectra, kinetics) with B1 Tx/Rx fields |
| Sequence | Built-in waveform sequences (FID, SE, GRE, IR, …) | Pulseq `.seq`, generated in the GUI or loaded |
| Output | Magnetization, signal, spectrum, spatial profile, 3D vector | ADC data, k-space, reconstructed images and spectra |

### Free Mode

Choose a sequence and a tissue, then press **Run**. *Time-resolved* mode is
needed for the 3D vector animation and the spatial heatmap; *Endpoint* is much
faster when only the final state matters.

```{image} ../_static/media/free_mode_demo.gif
:alt: Free Mode: a 1D spin echo and a 2D RF and gradient tour
```

### Sequence Mode

The usual order is **Sequence → Phantom → B1 → Run → Reconstruction
Explorer**. Starting a run without a phantom opens the Phantom Designer.

```{image} ../_static/media/sequence_mode_basic.png
:alt: Sequence Mode with the sequence timeline
```

The result tab is not switched automatically after a run: look in *Signal*
for the ADC signal, FID or CSI spectrum, or in the *Reconstruction Explorer*,
whose tab turns green when a new result is ready.

```{image} ../_static/media/sequence_mode_reconstruction_explorer.png
:alt: Reconstruction Explorer with image, phantom and voxel spectrum
```

## Light and dark theme

**Tools → Settings → Interface → Appearance** picks a light or dark theme, one
that follows the system, or the native platform controls.

```{image} ../_static/media/dark_bright_mode_example.png
:alt: The GUI in light and dark theme
```

## Next steps

The {doc}`../user_guide/index` explains the settings that behave differently
from what you might expect, such as the sequence reference, spoiling and
hyperpolarized polarization.
