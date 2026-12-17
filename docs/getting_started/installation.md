# Installation

## Python package

The package contains the GUI, Pulseq support and the Python API. It needs
Python 3.10 or newer; wheels with the compiled kernels are published for
macOS, Linux and Windows.

```bash
pip install blochsimulator
```

In a Jupyter notebook, use `%pip install blochsimulator` so the package is
installed into the notebook's own environment.

Optional extras:

| Extra | Adds |
| --- | --- |
| `blochsimulator[export]` | DICOM and NIfTI export (`pydicom`, `nibabel`) |
| `blochsimulator[mcp]` | MCP server for AI assistants, see [AI assistants](ai_assistants.md) |
| `blochsimulator[docs]` | Tools to build this documentation |

## Desktop application

Standalone apps for macOS and Windows need no Python installation. Download
them from [GitHub Releases](https://github.com/LucaNagel/bloch_sim_gui/releases).
Builds target 64-bit systems and are mainly tested on macOS 26.

:::{dropdown} macOS: the app is blocked on first launch
The app is not signed with an Apple Developer ID, so macOS quarantines it.
Move `BlochSimulator.app` to **Applications** and launch it. If it is blocked:

1. Dismiss the warning.
2. Open **System Settings → Privacy & Security** and scroll to **Security**.
3. Click **Open Anyway** next to the `BlochSimulator.app` message.
4. Launch **BlochSimulator** again.

If you trust the download, you can instead remove the quarantine flag:

```bash
xattr -cr /Applications/BlochSimulator.app
```
:::

## From source

Building from source compiles the C/Cython kernels and needs a C compiler
(Xcode command line tools on macOS, `build-essential` on Linux, Visual Studio
Build Tools on Windows):

```bash
git clone https://github.com/LucaNagel/bloch_sim_gui.git
cd bloch_sim_gui
pip install -e ".[export]"
```

See the {doc}`../DEVELOPER_GUIDE` for a conda environment, tests and
releases.
