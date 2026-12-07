---
file_format: mystnb
kernelspec:
  name: python3
  display_name: Python 3
---

# First simulation in Python

Everything the GUI does is also available from Python. This page runs on
every documentation build, so the output below comes from the current
version.

## A 90° hard pulse

```{code-cell} ipython3
import numpy as np
import matplotlib.pyplot as plt
from blochsimulator import BlochSimulator, TissueParameters

sim = BlochSimulator()
tissue = TissueParameters(name="Gray matter", t1=1.33, t2=0.083)

# A 90° hard pulse in the first 10 µs sample, then free precession.
dt = 10e-6
time = np.arange(2000) * dt
b1 = np.zeros(time.size, dtype=complex)
b1[0] = 0.0235  # gauss
gradients = np.zeros((time.size, 3))

result = sim.simulate(sequence=(b1, gradients, time), tissue=tissue, mode=2)
result["mz"].shape  # (time, position, frequency)
```

`mode=2` stores every time point; `mode=0` stores only the final state and is
much faster.

```{code-cell} ipython3
fig, ax = plt.subplots(figsize=(6, 3))
ax.plot(time * 1e3, result["mz"][:, 0, 0], label="$M_z$")
ax.plot(time * 1e3, np.abs(result["signal"][:, 0, 0]), label="$|M_{xy}|$")
ax.set_xlabel("time [ms]")
ax.set_ylabel("magnetization")
ax.legend()
plt.show()
```

## Spin echo over off-resonance

Built-in sequences compile to RF and gradient waveforms. With several
off-resonance frequencies, the spins dephase after excitation and refocus at
the echo time.

```{code-cell} ipython3
from blochsimulator import SpinEcho

sequence = SpinEcho(te=20e-3, tr=100e-3)
tissue = TissueParameters.white_matter(3.0)
frequencies = np.linspace(-50, 50, 11)  # Hz

result = sim.simulate(sequence, tissue, frequencies=frequencies, mode=2)
signal = result["signal"].mean(axis=(1, 2))  # average over all isochromats
t = result["time"]
```

```{code-cell} ipython3
fig, ax = plt.subplots(figsize=(6, 3))
ax.plot(t * 1e3, np.abs(signal))
ax.axvline(20, color="0.5", linestyle="--", label="TE")
ax.set_xlabel("time [ms]")
ax.set_ylabel("|signal|")
ax.legend()
plt.show()
```

## Results as xarray

```{code-cell} ipython3
ds = sim.get_results_as_xarray()
ds
```

## Saved projects and exported results

Projects saved in the GUI (`.blochproj`) load with
`blochsimulator.project_io.load_project`; exported results (`.nc`, `.h5`,
`.npz`) open with xarray, h5py or NumPy. See {doc}`../user_guide/saving_and_loading`.
