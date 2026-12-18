__version__ = "2.9.8"

from .simulator import (
    BlochSimulator,
    TissueParameters,
    PulseSequence,
    SpinEcho,
    SpinEchoTipAxis,
    InversionRecovery,
    GradientEcho,
    SliceSelectRephase,
    CustomPulse,
    design_rf_pulse,
    apply_rf_carrier,
)  # noqa: F401
from .sequence.acquisition import (  # noqa: F401
    AcquisitionDetectionWarning,
    AcquisitionNotRecognized,
)
from .simulation_defaults import DEFAULT_SIMULATION_TIMESTEP_S  # noqa: F401
from .kernel_capabilities import (  # noqa: F401
    DYNAMIC_KERNEL_NAMES,
    KERNEL_ALIASES,
    SEQUENCE_KERNEL_NAMES,
    KernelFallbackWarning,
    canonical_kernel_name,
    detect_kernel_capabilities,
    dynamic_kernel_fallback,
    kernel_capability_metadata,
    resolve_kernel_request,
)

try:
    from . import notebook_exporter
except ImportError:
    pass

# visualization is available but not imported by default to avoid PyQt5 dependencies
# from . import visualization
from . import kspace  # noqa: F401
from . import phantom  # noqa: F401
from .b1_fields import (  # noqa: F401
    B1Field,
    b1_preset_options,
    create_b1_preset,
    load_b1_field,
)
from .phantom_design import (  # noqa: F401
    PhantomDesign,
    ShapeDefinition,
    SpectralPeakDefinition,
)
from .spectral_phantom import ChemicalSpecies, SpectralPhantom  # noqa: F401
from .dynamic_phantom import (  # noqa: F401
    DynamicSpectralPhantom,
    KineticRegionDefinition,
    PyruvateInflow,
    TimeCurve,
    rasterize_kpl_regions,
    simulate_two_pool_kinetics,
)
from .motion import (  # noqa: F401
    BreathingMotion,
    CompositeMotion,
    DiffusionMotion,
    HybridTissueBloodSpec,
    MovingSpinConfig,
    ParticleSnapshot,
    VascularPerfusionMotion,
    VelocityFieldMotion,
)
from .mouse_phantom import (  # noqa: F401
    INJECTION_COMPOUNDS,
    MOUSE_TISSUE_LABELS,
    MousePerfusionConfig,
    MousePerfusionPhantom,
    VascularEdge,
    VascularGraph,
    VascularNode,
    build_reference_mouse_anatomy,
    reference_mouse_vascular_graph,
)
from .head_phantom import (  # noqa: F401
    HEAD_TISSUE_LABELS,
    HeadPhantomConfig,
    HumanHeadPhantom,
    build_head_anatomy,
    head_tissue_table,
    is_head_phantom,
)
from . import pulse_loader  # noqa: F401
from .sequence import (  # noqa: F401
    ADCEvent,
    AcquisitionDimensions,
    CartesianAcquisition,
    CartesianAcquisitionFrames,
    CartesianAcquisitionVolumes,
    CompiledSequence,
    GradientEvent,
    RFEvent,
    SequenceCompiler,
    SequenceProgram,
    SequenceSimulationResult,
    SpinSampling,
    UnsupportedPulseqVersionError,
    infer_cartesian_acquisition,
    infer_cartesian_acquisition_frames,
    infer_cartesian_acquisition_volumes,
    load_pulseq,
    make_cartesian_epi,
)
