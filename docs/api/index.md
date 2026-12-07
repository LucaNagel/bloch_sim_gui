# API reference

The names below are importable from the top-level package, e.g.
`from blochsimulator import BlochSimulator`. The modules at the end of this
page hold more specialised functions.

## Simulator and tissues

```{eval-rst}
.. currentmodule:: blochsimulator

.. autosummary::
   :toctree: generated
   :nosignatures:

   BlochSimulator
   TissueParameters
   design_rf_pulse
   apply_rf_carrier
```

## Free Mode sequences

```{eval-rst}
.. currentmodule:: blochsimulator

.. autosummary::
   :toctree: generated
   :nosignatures:

   PulseSequence
   SpinEcho
   SpinEchoTipAxis
   GradientEcho
   InversionRecovery
   SliceSelectRephase
   CustomPulse
```

## Pulseq sequences and sequence simulation

```{eval-rst}
.. currentmodule:: blochsimulator

.. autosummary::
   :toctree: generated
   :nosignatures:

   load_pulseq
   SequenceProgram
   SequenceCompiler
   CompiledSequence
   SequenceSimulationResult
   SpinSampling
   RFEvent
   GradientEvent
   ADCEvent
   CartesianAcquisition
   infer_cartesian_acquisition
   make_cartesian_epi
```

## Phantoms

```{eval-rst}
.. currentmodule:: blochsimulator

.. autosummary::
   :toctree: generated
   :nosignatures:

   SpectralPhantom
   ChemicalSpecies
   PhantomDesign
   ShapeDefinition
   SpectralPeakDefinition
   DynamicSpectralPhantom
   KineticRegionDefinition
   PyruvateInflow
   TimeCurve
   simulate_two_pool_kinetics
   MousePerfusionPhantom
   MousePerfusionConfig
   HumanHeadPhantom
   HeadPhantomConfig
```

## B1 fields

```{eval-rst}
.. currentmodule:: blochsimulator

.. autosummary::
   :toctree: generated
   :nosignatures:

   B1Field
   create_b1_preset
   load_b1_field
   b1_preset_options
```

## Kernels

```{eval-rst}
.. currentmodule:: blochsimulator

.. autosummary::
   :toctree: generated
   :nosignatures:

   detect_kernel_capabilities
   resolve_kernel_request
   canonical_kernel_name
   KernelFallbackWarning
```

## Modules

```{eval-rst}
.. autosummary::
   :toctree: generated
   :nosignatures:

   blochsimulator.project_io
   blochsimulator.pulse_loader
   blochsimulator.kspace
   blochsimulator.b0_field
   blochsimulator.sequence.pulseq_builders
   blochsimulator.sequence.reconstruction
   blochsimulator.sequence.relaxometry
   blochsimulator.sequence.psf
   blochsimulator.sequence.spoiling
   blochsimulator.sequence.receiver
   blochsimulator.sequence.spectral_spatial
   blochsimulator.sequence.compressed_sensing
   blochsimulator.sequence.kspace_trajectory
   blochsimulator.sequence.nufft
```
