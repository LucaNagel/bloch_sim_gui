# AI assistants (MCP server)

The package includes an [MCP](https://modelcontextprotocol.io) server,
`blochsim-mcp`. It lets an AI assistant such as Claude design phantoms and
sequences, check them against each other, run the Bloch simulation and look
at the result. The tools apply the simulator's own rules. The assistant gets
exact errors and warnings, such as a peak outside the receiver bandwidth or a
slice that misses the object, so it does not have to guess.

## Installation

```bash
pip install "blochsimulator[mcp]"
```

Register the server with your assistant. In Claude Code:

```bash
claude mcp add blochsim --scope user --env BLOCHSIM_MCP_OUTPUT_DIR=$HOME/blochsim_phantoms -- blochsim-mcp
```

In Claude Desktop, add an entry to `claude_desktop_config.json`:

```json
{
  "mcpServers": {
    "blochsim": {
      "command": "blochsim-mcp",
      "env": {"BLOCHSIM_MCP_OUTPUT_DIR": "/Users/me/blochsim_phantoms"}
    }
  }
}
```

If `blochsim-mcp` is not on the assistant's `PATH`, use the full path to the
script, or `python -m blochsimulator.agent_api.server`. Restart the server
after updating the package.

**Files.** The server writes only into `BLOCHSIM_MCP_OUTPUT_DIR`, or
`./blochsim_phantoms` when that variable is not set. File names must be bare
names (`vials.npz`, not a path), and existing files are never overwritten.
Phantom, sequence and result files can be read by bare name from that folder
or by absolute path.

## Tools

| Area | Tools |
| --- | --- |
| Reference | `list_nuclei`, `list_compounds` (shifts and relaxation times with sources) |
| Phantoms | `get_phantom_schema`, `default_phantom`, `list_examples`, `get_example`, `validate_phantom`, `render_phantom`, `save_phantom`, `load_phantom` |
| Mouse phantoms | `get_mouse_schema`, `default_mouse_phantom`, `validate_mouse_phantom`, `render_mouse_phantom`, `save_mouse_phantom` |
| Sequences | `list_sequences`, `get_sequence_schema`, `default_sequence`, `list_sequence_examples`, `get_sequence_example`, `validate_sequence`, `render_sequence`, `render_kspace`, `save_sequence`, `load_sequence` |
| GUI projects | `load_project` |
| Simulation | `check_study`, `simulate`, `simulation_status`, `cancel_simulation`, `render_simulation`, `export_simulation` |
| Analysis | `analyze_simulation`, `sweep_study`, `point_spread_function` |

The server also sends the assistant instructions on how to use these tools.
Two guides are available as resources: `blochsim://guide/phantom` and
`blochsim://guide/sequence`.

### Phantoms and sequences

A **phantom design** is a JSON object with:

- the voxel matrix (`shape`), field of view (`fov_m`), field strength and
  nucleus;
- geometric `shapes` (ellipsoid, box, cylinder), each holding Lorentzian
  peaks.

The **mouse phantom** is described by its configuration fields instead:
anatomy, injection, perfusion, metabolic rates and renal excretion.

A **sequence design** names one of the simulator's Pulseq builders together
with its parameters. Parameter names carry their SI unit (`_s`, `_m`, `_hz`,
`_deg`).

`validate_*` reports errors with the path of the offending field. `render_*`
returns a picture. `save_*` writes files the GUI loads:

- `.npz` / `.h5` for phantoms;
- `.seq` for sequences, saved together with their design.

**`render_kspace(design or path)`** draws the k-space trajectory the
readouts sample, as the GUI's k-space tab does: the path per readout with
the nominal k_max box, the gradients of the first readout, and the sampling
PSF in dB. The report gives the readout shape, the coverage of the nominal
k_max, the largest gap between samples per 1/FOV (above 0.5 the trajectory
aliases inside the FOV, `alias_free_fov_mm`) and the peak slew rate.
`frame` (0-based) or `readouts` `[first, last]` (1-based) select what is
shown. `imperfections` (`delay_s`, `scale`, `eddy_amplitudes`,
`eddy_time_constants_s`; one number or one value per axis) draws the
distorted path next to the ideal one and reports the largest deviation in
k-space cells.

### GUI projects

**`load_project(path)`** reads a `.blochproj` file saved by the GUI and
reports:

- the phantom, with an editable design for shape phantoms;
- the stored sequence program, its summary and the GUI form settings;
- the stored simulation result;
- the `simulate` options (time step, spoiler, relative noise) that
  reproduce the GUI run.

A project can be passed as `phantom_path` and `sequence_path` to
`check_study`, `simulate`, `render_sequence` and `render_kspace`.
`extract_result="name.nc"` writes the stored result so that
`render_simulation`, `analyze_simulation` and `export_simulation` can read
it. The GUI form is not a sequence design: to change the sequence, rebuild
it with `default_sequence` from the reported settings.

### Simulation

1. **`check_study(phantom, sequence)`** compares the two without simulating;
   it takes well under a second. It reports:
   - **Errors:** nucleus or field-strength mismatches.
   - **Spectra:** where each peak sits (absolute ppm and offset in Hz),
     whether it fits in the receiver bandwidth, and the chemical-shift
     displacement in pixels.
   - **Geometry:** an empty or thin slice, an object larger or much smaller
     than the FOV, and phantom voxels coarser than imaging voxels.
   - **Hyperpolarized signal:** how much is left at the last excitation.
   - **Mouse bolus:** whether the bolus peak falls inside the acquisition
     window.
   - **Runtime estimate.**
2. **`simulate(filename="name.nc", ...)`** runs the same simulation as the
   GUI. It saves the result (`.nc`) and a `name.study.json` file holding both
   designs. It waits up to `wait_s` (at most 240 s). Longer runs continue in
   the background and return a `job_id` for `simulation_status`. The answer
   summarizes the reconstruction: spectral peaks in ppm, image statistics per
   pool, and the time course per repetition or metabolite. `snr` adds
   receiver noise as the GUI's relative mode: it sets the single-scan SNR of
   the whole object's ideal 90° FID, so a single image voxel sees far less.
3. **`render_simulation(path or job_id)`** draws the result:

   | Result | Picture |
   | --- | --- |
   | Slice FID or PRESS | FID and spectrum |
   | CSI | Metabolite maps and summed spectrum |
   | Images | Total and per pool, on one grey scale |
   | Dynamic or SPSP series | One row of frames per metabolite, with a time course |
   | 3D | Three central slices |

### Analysis

**`analyze_simulation(path or job_id, roi)`** measures a region of interest
of a result and returns numbers plus a picture of the ROI outline and curves.
The ROI is one of:

| `roi` | Meaning |
| --- | --- |
| `{"region": "kidney"}` | An organ or tissue of the mouse or head phantom, or a shape of a phantom design. Every label whose words start with the query's words counts: `"kidney"` is both cortices and medullae, `"left kidney cortex"` one label. |
| `{"box_mm": {"x": [-3, 3], "y": [-3, 3]}}` | A box in scanner millimetres; a missing axis is unbounded. |
| `{"voxel": [row, col]}` | One image voxel. |
| omitted | The whole image. |

An image voxel belongs to the ROI when the region fills at least
`min_coverage` of it (default 0.5). The report holds:

- **Dynamic and SPSP series:** per metabolite the ROI time course, its peak,
  time to peak, area under the curve and AUC ratio to the first metabolite,
  and the purity (the metabolite's share of the ROI signal, known only in a
  simulation).
- **CSI:** the ROI spectrum with the height and position of each pool's peak.
- **Single images:** mean, standard deviation and maximum, per pool too.
- **SNR** when the result has receiver noise, from the background outside
  the object.

Results saved before the phantom design was recorded in the
`.study.json` file need `phantom_path` for `region` and `box_mm`; mouse
results always know their phantom.

**`sweep_study(filename="name.sweep.json", parameter, values, ...)`**
simulates one study for up to 12 values of one design field and tabulates
the ROI metrics of `analyze_simulation` per value. `parameter` is a dotted
path into the phantom or sequence design, for example
`sequence.parameters.flip_angle_deg`,
`sequence.parameters.metabolites[1].flip_angle_deg` or
`phantom.left_cortex_kpl_s_inv`. The swept side must be a design, not a
file. A value that makes the study invalid becomes an error row. The table is
saved as `.sweep.json` and plotted as `.sweep.png`; `save_results` also keeps
each run as `name_NN.nc`. Sweeps estimated to take more than an hour are
refused.

**`point_spread_function(filename="name.psf.json", sequence, ...)`**
Bloch-simulates a point source (position, T1, T2, T2*, off-resonance, and
hyperpolarization through `polarization_enhancement`) through the sequence
and reconstructs it, as the GUI's PSF tab does. It reports per encoding axis
the FWHM in millimetres and voxels, the broadening against flat k-space
weighting, peak shift and sidelobe ratio, the energy kept in the source
voxel, the spectral line width for CSI, and for 2D sequences the slice
profile per frame (FWHM against the nominal thickness, centre shift,
out-of-slice fraction).

Sweeps and PSFs run as background jobs like `simulate`: follow them with
`simulation_status` and stop them with `cancel_simulation`.

### Export

**`export_simulation(path, formats)`** writes a result as the GUI's Export
dialog does, into a folder of the output directory (`directory`, default
`<result>_export`):

| Format | Output |
| --- | --- |
| `netcdf`, `hdf5`, `npz` | The full result |
| `notebook` | A Jupyter notebook that loads the NetCDF file (written along) |
| `bruker` | A ParaVision study (`method`, `acqp`, raw data, `2dseq`); `paravision_version` 7.0.0 (default), 6.0.1, 5.1 or 360.3.6; the method follows from the acquisition unless `method_name` is given |
| `dicom`, `nifti` | Reconstructed images, per pool with `include_pools` and with phase images with `include_phase` |

Each Bruker export adds a new timestamped study folder. Existing files are
only replaced with `overwrite=true`.

Open `.nc` results in the GUI's Reconstruction Explorer, or in Python:

```python
from blochsimulator.sequence.reconstruction import SequenceReconstructionModel

model = SequenceReconstructionModel.from_file("blochsim_phantoms/mouse_spsp.nc")
```

**Limits:**

- One job (simulation, sweep or PSF) runs at a time.
- Phantoms are limited to 8 million voxels.
- `simulate` refuses studies estimated to take more than 4 hours.
- Simulation time grows with the number of voxels, so start small: tens of
  thousands of voxels simulate in seconds.

## Example prompt

```text
Build the default 13C pyruvate mouse (shape 24×24×40) and the
"c13_spsp_epi_mouse_7t" sequence example with 6 frames. Run check_study and
explain the warnings, then simulate it as mouse_spsp.nc and tell me when
pyruvate, lactate and alanine peak. Show me render_simulation.
```

```text
Analyze mouse_spsp.nc in the kidneys: what is the lactate/pyruvate AUC ratio?
Then sweep the lactate flip angle (sequence.parameters.metabolites[1].
flip_angle_deg) over 10, 20, 30, 45 and 60 degrees and tell me which gives
the largest kidney lactate AUC.
```
