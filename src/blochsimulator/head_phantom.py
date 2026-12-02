"""Procedural 3D human head phantom for clinical 1H simulations.

The anatomy is analytic: smooth-union ellipsoids and tubes describe the
skull, scalp, face, sinuses, orbits, neck, ventricles, deep grey matter,
cerebellum, brainstem and the major vessels; a superposition of plane waves
folds the cerebral cortex into gyri and sulci, and a sagittal fan of planes
cuts the cerebellar folia.  Because the shapes are analytic, any matrix size
rasterizes the same head.

Every voxel carries one of the ``HEAD_TISSUE_LABELS``.  Tissue water, the
six-peak fat model and (optionally) the main brain metabolites are spectral
species; the tissue water uses per-voxel T1/T2* maps, so one water pool covers
all tissues and the solver cost stays that of a single pool per resonance.

Relaxation times are tabulated at 1.5, 3 and 7 T and interpolated
log-log in the field strength (power law between the table points).  The
static B0 map is the susceptibility field of the tissue/air/bone/fat
distribution (dipole kernel in k-space) after a least-squares shim over the
brain.

Main sources: Stanisz et al., MRM 54:507 (2005); Rooney et al., MRM 57:308
(2007); Peters et al., MRI 25:748 (2007); de Bazelaire et al., Radiology
230:652 (2004); Lu et al., MRM 54:1403 (2005); Hamilton et al., NMR Biomed
24:784 (2011) for the fat spectrum; Govindaraju et al., NMR Biomed 13:129
(2000) and Pouwels & Frahm, MRM 39:53 (1998) for metabolite shifts and
concentrations; Mollink/Schweser-type susceptibility values (air +9.4 ppm,
cortical bone -2 ppm, fat +0.65 ppm relative to water).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from functools import lru_cache
from typing import Dict, Optional, Sequence, Tuple

import numpy as np

from .phantom import Phantom
from .spectral_phantom import ChemicalSpecies, SpectralPhantom

WATER_PPM = 4.7
TABLE_FIELDS_T = (1.5, 3.0, 7.0)
HEAD_PHANTOM_FAMILY = "human_head"
HEAD_CONFIG_KEY = "head_phantom_config"

TRANSVERSE_DECAY_MODES = {
    "t2_star": "T2* (FID / gradient-echo readout)",
    "t2": "T2 (refocused readout, e.g. spin echo / bSSFP)",
}
FAT_MODELS = {
    "multipeak": "Multi-peak fat (5 resonances)",
    "single": "Single fat peak (1.3 ppm)",
    "none": "No fat",
}


@dataclass(frozen=True)
class HeadTissue:
    """Water/fat content, relaxation and susceptibility of one tissue label.

    ``t1_ms``, ``t2_ms`` and ``t2_star_ms`` hold values at 1.5, 3 and 7 T.
    ``pd_water`` and ``pd_fat`` are proton densities relative to pure water.
    ``chi_ppm`` is the volume susceptibility relative to water (SI, ppm).
    ``metabolites`` selects the brain metabolite concentrations ("gm"/"wm").
    """

    name: str
    color: Tuple[int, int, int]
    pd_water: float
    t1_ms: Tuple[float, float, float]
    t2_ms: Tuple[float, float, float]
    t2_star_ms: Tuple[float, float, float]
    pd_fat: float = 0.0
    chi_ppm: float = 0.0
    metabolites: Optional[str] = None


BACKGROUND = 0
SKIN = 1
SUBCUTANEOUS_FAT = 2
MUSCLE = 3
CORTICAL_BONE = 4
BONE_MARROW = 5
DURA = 6
CSF = 7
GREY_MATTER = 8
WHITE_MATTER = 9
CORPUS_CALLOSUM = 10
CAUDATE = 11
PUTAMEN = 12
GLOBUS_PALLIDUS = 13
THALAMUS = 14
HIPPOCAMPUS = 15
CEREBELLAR_CORTEX = 16
CEREBELLAR_WM = 17
BRAINSTEM = 18
SPINAL_CORD = 19
VENOUS_BLOOD = 20
ARTERIAL_BLOOD = 21
VITREOUS = 22
LENS = 23
ORBITAL_FAT = 24
OPTIC_NERVE = 25
AIR = 26

_AIR_CHI_PPM = 9.4

# Relaxation in ms at (1.5, 3, 7) T.  Brain values: Stanisz 2005 (1.5/3 T),
# Rooney 2007 (T1 at 7 T), Peters 2007 (T2* of GM/WM), deep grey matter T2*
# following its iron content (Peters 2007; Yao 2009).  Bone water: UTE
# literature (Du/Reichert); fat-tissue water and marrow are estimates.
HEAD_TISSUES: Dict[int, HeadTissue] = {
    BACKGROUND: HeadTissue(
        "Background",
        (20, 22, 26),
        0.0,
        (1000,) * 3,
        (50,) * 3,
        (30,) * 3,
        chi_ppm=_AIR_CHI_PPM,
    ),
    SKIN: HeadTissue(
        "Skin",
        (222, 178, 150),
        0.70,
        (800, 1000, 1300),
        (40, 35, 25),
        (30, 22, 12),
    ),
    SUBCUTANEOUS_FAT: HeadTissue(
        "Subcutaneous fat",
        (240, 214, 120),
        0.10,
        (700, 900, 1200),
        (40, 35, 25),
        (25, 18, 9),
        pd_fat=0.85,
        chi_ppm=0.55,
    ),
    MUSCLE: HeadTissue(
        "Muscle",
        (178, 74, 70),
        0.75,
        (1008, 1412, 1900),
        (44, 50, 25),
        (30, 25, 15),
    ),
    CORTICAL_BONE: HeadTissue(
        "Cortical bone",
        (236, 236, 222),
        0.15,
        (200, 250, 300),
        (0.6, 0.5, 0.4),
        (0.45, 0.4, 0.3),
        chi_ppm=-2.0,
    ),
    BONE_MARROW: HeadTissue(
        "Bone marrow (diploë)",
        (205, 178, 118),
        0.35,
        (900, 1100, 1400),
        (50, 45, 30),
        (8, 5, 2.5),
        pd_fat=0.55,
        chi_ppm=-0.3,
    ),
    DURA: HeadTissue(
        "Dura",
        (150, 120, 150),
        0.70,
        (800, 1000, 1300),
        (20, 18, 12),
        (12, 10, 6),
    ),
    CSF: HeadTissue(
        "CSF",
        (70, 130, 220),
        1.00,
        (4200, 4300, 4400),
        (1800, 1500, 1000),
        (300, 200, 100),
    ),
    GREY_MATTER: HeadTissue(
        "Cortical grey matter",
        (150, 150, 150),
        0.80,
        (1124, 1820, 2132),
        (95, 99, 55),
        (84, 66, 33),
        metabolites="gm",
    ),
    WHITE_MATTER: HeadTissue(
        "White matter",
        (232, 232, 232),
        0.69,
        (884, 1084, 1220),
        (72, 69, 46),
        (66, 53, 27),
        chi_ppm=-0.03,
        metabolites="wm",
    ),
    CORPUS_CALLOSUM: HeadTissue(
        "Corpus callosum",
        (245, 245, 205),
        0.67,
        (850, 1030, 1160),
        (68, 66, 44),
        (58, 47, 24),
        chi_ppm=-0.03,
        metabolites="wm",
    ),
    CAUDATE: HeadTissue(
        "Caudate",
        (126, 170, 112),
        0.82,
        (1050, 1450, 1684),
        (80, 75, 48),
        (66, 50, 26),
        chi_ppm=0.06,
        metabolites="gm",
    ),
    PUTAMEN: HeadTissue(
        "Putamen",
        (190, 120, 165),
        0.80,
        (1000, 1350, 1700),
        (72, 65, 42),
        (52, 40, 20),
        chi_ppm=0.08,
        metabolites="gm",
    ),
    GLOBUS_PALLIDUS: HeadTissue(
        "Globus pallidus",
        (110, 90, 170),
        0.72,
        (750, 1000, 1150),
        (60, 50, 32),
        (42, 30, 14),
        chi_ppm=0.15,
        metabolites="gm",
    ),
    THALAMUS: HeadTissue(
        "Thalamus",
        (95, 150, 165),
        0.75,
        (900, 1200, 1400),
        (75, 70, 45),
        (62, 50, 25),
        chi_ppm=0.02,
        metabolites="gm",
    ),
    HIPPOCAMPUS: HeadTissue(
        "Hippocampus",
        (214, 150, 70),
        0.82,
        (1200, 1700, 2000),
        (100, 95, 58),
        (75, 60, 30),
        metabolites="gm",
    ),
    CEREBELLAR_CORTEX: HeadTissue(
        "Cerebellar cortex",
        (125, 125, 140),
        0.80,
        (1150, 1650, 1900),
        (90, 85, 55),
        (80, 62, 31),
        metabolites="gm",
    ),
    CEREBELLAR_WM: HeadTissue(
        "Cerebellar white matter",
        (215, 215, 228),
        0.70,
        (900, 1100, 1250),
        (70, 66, 45),
        (62, 50, 25),
        chi_ppm=-0.03,
        metabolites="wm",
    ),
    BRAINSTEM: HeadTissue(
        "Brainstem",
        (200, 190, 170),
        0.72,
        (1000, 1200, 1400),
        (80, 75, 50),
        (60, 48, 24),
        metabolites="wm",
    ),
    SPINAL_CORD: HeadTissue(
        "Spinal cord",
        (190, 200, 160),
        0.75,
        (900, 1100, 1300),
        (80, 75, 50),
        (45, 35, 18),
        metabolites="wm",
    ),
    VENOUS_BLOOD: HeadTissue(
        "Venous blood",
        (70, 90, 210),
        0.87,
        (1400, 1650, 2100),
        (180, 60, 15),
        (100, 35, 8),
        chi_ppm=0.30,
    ),
    ARTERIAL_BLOOD: HeadTissue(
        "Arterial blood",
        (230, 50, 50),
        0.87,
        (1441, 1932, 2587),
        (290, 275, 68),
        (180, 100, 40),
        chi_ppm=0.03,
    ),
    VITREOUS: HeadTissue(
        "Vitreous",
        (120, 200, 230),
        0.98,
        (3400, 3800, 4200),
        (1000, 900, 700),
        (300, 150, 60),
    ),
    LENS: HeadTissue(
        "Lens",
        (250, 250, 180),
        0.65,
        (1000, 1200, 1500),
        (30, 30, 30),
        (25, 20, 12),
    ),
    ORBITAL_FAT: HeadTissue(
        "Orbital fat",
        (250, 200, 90),
        0.10,
        (700, 900, 1200),
        (40, 35, 25),
        (25, 18, 9),
        pd_fat=0.85,
        chi_ppm=0.55,
    ),
    OPTIC_NERVE: HeadTissue(
        "Optic nerve",
        (240, 160, 210),
        0.70,
        (900, 1100, 1300),
        (75, 70, 48),
        (45, 35, 18),
        metabolites="wm",
    ),
    AIR: HeadTissue(
        "Air (sinuses, airway)",
        (0, 0, 0),
        0.0,
        (1000,) * 3,
        (50,) * 3,
        (30,) * 3,
        chi_ppm=_AIR_CHI_PPM,
    ),
}
HEAD_TISSUE_LABELS = {label: tissue.name for label, tissue in HEAD_TISSUES.items()}
HEAD_TISSUE_COLORS = tuple(HEAD_TISSUES[label].color for label in sorted(HEAD_TISSUES))
BRAIN_LABELS = tuple(
    label
    for label, tissue in HEAD_TISSUES.items()
    if tissue.metabolites is not None and label not in (SPINAL_CORD, OPTIC_NERVE)
)

# Fat: Hamilton 2011 six-peak liver/adipose spectrum (ppm relative to water
# and relative amplitude); the 0.4 % peak at 2.76 ppm is merged into 2.10 ppm
# so water + fat fit into one six-pool solver pass.
FAT_PEAKS = (
    (-3.80, 0.087),
    (-3.40, 0.693),
    (-2.60, 0.132),
    (-0.39, 0.039),
    (0.60, 0.048),
)
# Fat relaxation (de Bazelaire 2004 at 1.5/3 T; 7 T extrapolated).
FAT_T1_MS = (343.0, 382.0, 550.0)
FAT_T2_MS = (58.0, 68.0, 50.0)
# Static dephasing rate R2' of adipose tissue at 3 T (scales with B0).
FAT_R2_PRIME_3T = 15.0


@dataclass(frozen=True)
class HeadMetabolite:
    name: str
    ppm: float
    protons: int
    gm_mm: float
    wm_mm: float
    t1_3t_s: float
    t2_3t_s: float


# Shifts: Govindaraju 2000.  Concentrations: Pouwels & Frahm 1998.
# Relaxation at 3 T: Mlynárik 2001, Träber 2004.
HEAD_METABOLITES = (
    HeadMetabolite("NAA", 2.008, 3, 8.0, 7.5, 1.40, 0.25),
    HeadMetabolite("tCr CH3", 3.027, 3, 7.5, 5.5, 1.35, 0.15),
    HeadMetabolite("tCr CH2", 3.913, 2, 7.5, 5.5, 1.10, 0.11),
    HeadMetabolite("tCho", 3.200, 9, 1.4, 2.0, 1.15, 0.20),
    HeadMetabolite("mI", 3.560, 4, 4.0, 3.5, 1.10, 0.20),
    HeadMetabolite("Glu", 2.350, 2, 9.5, 6.0, 1.20, 0.18),
    HeadMetabolite("Gln", 2.450, 2, 3.0, 2.0, 1.20, 0.12),
    HeadMetabolite("Lac", 1.310, 3, 0.5, 0.5, 1.50, 0.24),
)
WATER_PROTONS_MM = 111_000.0


LOW_FIELD_MAX_EXPONENT = 0.4


def interpolate_field(values: Sequence[float], field_strength_t: float) -> float:
    """Power-law interpolation of a 1.5/3/7 T table at ``field_strength_t``.

    Below 1.5 T the exponent is limited to |0.4| (Bottomley et al. 1984 found
    T1 ∝ B0^≈0.38 in brain); the steeper 1.5–3 T slope of some tissues would
    otherwise invert the grey/white contrast at low field.
    """

    log_fields = np.log(TABLE_FIELDS_T)
    log_values = np.log(np.asarray(values, dtype=float))
    x = np.log(float(field_strength_t))
    segment = 0 if x <= log_fields[1] else 1
    slope = (log_values[segment + 1] - log_values[segment]) / (
        log_fields[segment + 1] - log_fields[segment]
    )
    if x < log_fields[0]:
        slope = float(np.clip(slope, -LOW_FIELD_MAX_EXPONENT, LOW_FIELD_MAX_EXPONENT))
    return float(np.exp(log_values[segment] + slope * (x - log_fields[segment])))


def tissue_relaxation_s(tissue: HeadTissue, field_strength_t: float):
    """Return (T1, T2, T2*) in seconds at the given field."""

    t1 = interpolate_field(tissue.t1_ms, field_strength_t) / 1e3
    t2 = min(interpolate_field(tissue.t2_ms, field_strength_t) / 1e3, t1)
    t2_star = min(interpolate_field(tissue.t2_star_ms, field_strength_t) / 1e3, t2)
    return t1, t2, t2_star


def head_tissue_table(field_strength_t: float) -> Dict[int, Dict[str, float]]:
    """Per-label parameters at one field strength (for display and docs)."""

    table = {}
    for label, tissue in HEAD_TISSUES.items():
        t1, t2, t2_star = tissue_relaxation_s(tissue, field_strength_t)
        table[label] = {
            "name": tissue.name,
            "pd_water": tissue.pd_water,
            "pd_fat": tissue.pd_fat,
            "t1_s": t1,
            "t2_s": t2,
            "t2_star_s": t2_star,
            "chi_ppm": tissue.chi_ppm,
        }
    return table


def _brain_r2_prime(field_strength_t: float) -> float:
    rates = []
    for label in (GREY_MATTER, WHITE_MATTER):
        _t1, t2, t2_star = tissue_relaxation_s(HEAD_TISSUES[label], field_strength_t)
        rates.append(1.0 / t2_star - 1.0 / t2)
    return float(np.mean(rates))


# ---------------------------------------------------------------------------
# Analytic geometry (millimetres; +x subject left, +y anterior, +z superior,
# z along B0).  The brain centre sits near the origin.
# ---------------------------------------------------------------------------
_BIG = 1.0e4


def _smoothstep(edge0, edge1, x):
    t = np.clip((x - edge0) / (edge1 - edge0), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def _smin(a, b, k):
    """Polynomial smooth minimum (union of two signed distances)."""

    h = np.clip(0.5 + 0.5 * (b - a) / k, 0.0, 1.0)
    return b * (1.0 - h) + a * h - k * h * (1.0 - h)


def _ellipsoid_sd(x, y, z, center, radii):
    """Approximate signed distance (mm) to an ellipsoid surface."""

    u = (x - center[0]) / radii[0]
    v = (y - center[1]) / radii[1]
    w = (z - center[2]) / radii[2]
    k0 = np.sqrt(u * u + v * v + w * w)
    k1 = np.sqrt((u / radii[0]) ** 2 + (v / radii[1]) ** 2 + (w / radii[2]) ** 2)
    return np.where(
        k1 > 1e-12, k0 * (k0 - 1.0) / np.maximum(k1, 1e-12), -float(min(radii))
    )


def _ellipse2d_sd(a, b, center, radii):
    u = (a - center[0]) / radii[0]
    v = (b - center[1]) / radii[1]
    k0 = np.sqrt(u * u + v * v)
    k1 = np.sqrt((u / radii[0]) ** 2 + (v / radii[1]) ** 2)
    return np.where(
        k1 > 1e-12, k0 * (k0 - 1.0) / np.maximum(k1, 1e-12), -float(min(radii))
    )


def _catmull_rom(points, radii, step_mm=4.0):
    """Densify a control polyline into a smooth curve with radii."""

    points = np.asarray(points, dtype=float)
    radii = np.broadcast_to(np.asarray(radii, dtype=float), (len(points),))
    if len(points) < 3:
        return points, np.array(radii)
    padded = np.vstack([2 * points[0] - points[1], points, 2 * points[-1] - points[-2]])
    out_points = [points[0]]
    out_radii = [radii[0]]
    for i in range(len(points) - 1):
        p0, p1, p2, p3 = padded[i : i + 4]
        count = max(2, int(np.ceil(np.linalg.norm(p2 - p1) / step_mm)))
        for t in np.linspace(0.0, 1.0, count + 1)[1:]:
            t2, t3 = t * t, t * t * t
            out_points.append(
                0.5
                * (
                    2 * p1
                    + (-p0 + p2) * t
                    + (2 * p0 - 5 * p1 + 4 * p2 - p3) * t2
                    + (-p0 + 3 * p1 - 3 * p2 + p3) * t3
                )
            )
            out_radii.append(radii[i] + (radii[i + 1] - radii[i]) * t)
    return np.asarray(out_points), np.asarray(out_radii)


class _Slab:
    """A z-slab of the voxel grid with 1D coordinate vectors in mm."""

    def __init__(self, x, y, z, voxel_mm):
        self.x, self.y, self.z = x, y, z
        self.shape = (len(x), len(y), len(z))
        self.voxel_mm = voxel_mm
        self.X = x[:, None, None]
        self.Y = y[None, :, None]
        self.Z = z[None, None, :]

    def box(self, lo, hi):
        slices = []
        for values, a, b in zip((self.x, self.y, self.z), lo, hi):
            i0 = int(np.searchsorted(values, a, "left"))
            i1 = int(np.searchsorted(values, b, "right"))
            if i1 <= i0:
                return None
            slices.append(slice(i0, i1))
        return tuple(slices)

    def grids(self, box):
        return (
            self.x[box[0]][:, None, None],
            self.y[box[1]][None, :, None],
            self.z[box[2]][None, None, :],
        )

    def ellipsoid(self, center, radii, margin=0.0):
        """(box, sd) of an ellipsoid inside its bounding box, or None."""

        lo = [c - r - margin for c, r in zip(center, radii)]
        hi = [c + r + margin for c, r in zip(center, radii)]
        box = self.box(lo, hi)
        if box is None:
            return None
        return box, _ellipsoid_sd(*self.grids(box), center, radii)

    def tube(self, points, radii, margin=0.0, min_radius=0.0):
        """(box, sd) of a smooth tube along a control polyline, or None."""

        points, radii = _catmull_rom(points, radii)
        radii = np.maximum(radii, min_radius)
        extent = float(np.max(radii)) + margin
        box = self.box(points.min(axis=0) - extent, points.max(axis=0) + extent)
        if box is None:
            return None
        gx, gy, gz = self.grids(box)
        shape = (gx.shape[0], gy.shape[1], gz.shape[2])
        sd = np.full(shape, _BIG)
        offsets = (box[0].start, box[1].start, box[2].start)
        for i in range(len(points) - 1):
            p0, p1 = points[i], points[i + 1]
            r0, r1 = radii[i], radii[i + 1]
            pad = max(r0, r1) + margin
            sub = self.box(np.minimum(p0, p1) - pad, np.maximum(p0, p1) + pad)
            if sub is None:
                continue
            sub = tuple(
                slice(max(s.start, o) - o, min(s.stop, o + n) - o)
                for s, o, n in zip(sub, offsets, shape)
            )
            if any(s.stop <= s.start for s in sub):
                continue
            sx = gx[sub[0]]
            sy = gy[:, sub[1]]
            sz = gz[:, :, sub[2]]
            v = p1 - p0
            length2 = float(v @ v)
            t = ((sx - p0[0]) * v[0] + (sy - p0[1]) * v[1] + (sz - p0[2]) * v[2]) / max(
                length2, 1e-12
            )
            t = np.clip(t, 0.0, 1.0)
            dx = sx - p0[0] - t * v[0]
            dy = sy - p0[1] - t * v[1]
            dz = sz - p0[2] - t * v[2]
            dist = np.sqrt(dx * dx + dy * dy + dz * dz) - (r0 + (r1 - r0) * t)
            np.minimum(sd[sub], dist, out=sd[sub])
        return box, sd

    def full(self, item):
        """Expand a (box, sd) pair to a full-slab array (outside = _BIG)."""

        result = np.full(self.shape, _BIG)
        if item is not None:
            box, sd = item
            result[box] = sd
        return result


def _paint(labels, item, value, where=None, threshold=0.0):
    if item is None:
        return
    box, sd = item
    mask = sd < threshold
    if where is not None:
        mask &= where[box]
    labels[box][mask] = value


def _mirror(points):
    return [(-p[0], p[1], p[2]) for p in points]


# Interior of the skull (cranial cavity), the brain parts and the face.
_E1_CENTER, _E1_RADII = (0.0, 0.0, 12.0), (70.0, 86.0, 63.0)
_E2_CENTER, _E2_RADII = (0.0, -48.0, -28.0), (54.0, 34.0, 28.0)
_E3_CENTER, _E3_RADII = (0.0, -12.0, -35.0), (16.0, 14.0, 24.0)
_CEREBRUM_CENTER, _CEREBRUM_RADII = (0.0, 0.0, 12.0), (67.0, 83.0, 60.0)
_CEREBELLUM_CENTER, _CEREBELLUM_RADII = (0.0, -52.0, -31.0), (48.0, 28.0, 22.0)
_ORBIT_CENTER, _ORBIT_RADII = (31.0, 64.0, -18.0), (19.0, 22.0, 17.0)
_GLOBE_CENTER, _GLOBE_RADIUS = (31.0, 74.0, -17.0), 12.0
_CANAL = [(0, -26, -45), (0, -27, -75), (0, -28, -100), (0, -25, -150)]
_CORD = [(0, -26, -56), (0, -27, -75), (0, -28, -100), (0, -25, -150)]
_BRAINSTEM = [(0, -10, 2), (0, -16, -12), (0, -20, -28), (0, -23, -45), (0, -26, -58)]
_BRAINSTEM_RADII = [10.0, 11.0, 12.0, 9.0, 7.0]
_AIRWAY = [(0, 42, -46), (0, 24, -54), (0, 12, -74), (0, 9, -100), (0, 11, -150)]
_MANDIBLE = [(48, -8, -52), (46, 0, -78), (40, 20, -88), (25, 45, -92), (0, 58, -94)]
_SSS = [
    (0.0, (86.0 - 5.0) * np.cos(phi), 12.0 + (63.0 - 5.0) * np.sin(phi))
    for phi in np.radians(np.linspace(20.0, 195.0, 12))
] + [(0.0, -80.0, -10.0)]
_TRANSVERSE = [
    (0, -80, -10),
    (25, -78, -14),
    (45, -62, -20),
    (52, -42, -28),
    (45, -32, -42),
    (36, -26, -55),
    (30, -15, -70),
    (28, -5, -95),
    (28, 0, -150),
]
_TRANSVERSE_RADII = [3.5, 3.5, 3.5, 3.5, 3.5, 4.5, 5.0, 5.5, 5.5]
_STRAIGHT_SINUS = [(0, -30, 12), (0, -55, 3), (0, -80, -10)]
_ICA = [
    (22, 8, -150),
    (22, 10, -90),
    (20, 10, -62),
    (18, 14, -45),
    (16, 20, -30),
    (15, 14, -22),
    (15, 12, -16),
]
_MCA = [(15, 12, -16), (30, 14, -12), (42, 8, -6), (50, 0, 0)]
_ACA = [
    (15, 12, -16),
    (4, 26, -10),
    (2.5, 38, 0),
    (2.5, 40, 18),
    (2.5, 20, 32),
    (2.5, -10, 34),
]
_VERTEBRAL = [
    (14, -12, -150),
    (13, -15, -80),
    (11, -22, -62),
    (5, -12, -48),
    (0, -8, -45),
]
_BASILAR = [(0, -8, -45), (0, -6, -30), (0, -5, -15)]
_PCA = [(0, -5, -15), (12, -12, -10), (25, -30, -5)]
_OPTIC = [(31, 62, -17), (20, 44, -16), (8, 24, -15), (0, 18, -15)]
_OPTIC_TRACT = [(0, 18, -15), (8, 12, -12), (14, 0, -8), (16, -8, -6)]
_RECTUS_APEX = (24.0, 44.0, -17.0)


def _fold_waves(seed=20261202, count=18):
    rng = np.random.default_rng(seed)
    directions = rng.normal(size=(count, 3))
    directions /= np.linalg.norm(directions, axis=1, keepdims=True)
    wavelengths = rng.uniform(17.0, 24.0, count)
    k = directions * (2.0 * np.pi / wavelengths)[:, None]
    phases = rng.uniform(0.0, 2.0 * np.pi, count)
    amplitudes = rng.uniform(0.7, 1.3, count)
    depth_direction = rng.normal(size=3)
    depth_direction *= 2.0 * np.pi / 60.0 / np.linalg.norm(depth_direction)
    return k, phases, amplitudes, depth_direction


_FOLD_WAVES = _fold_waves()


def _sulcus_distance(px, py, pz, depth):
    """Distance (mm) to the folded sulcal surfaces of the cerebral cortex."""

    k, phases, amplitudes, depth_k = _FOLD_WAVES
    value = np.zeros_like(px)
    gx = np.zeros_like(px)
    gy = np.zeros_like(px)
    gz = np.zeros_like(px)
    for (kx, ky, kz), phase, amp in zip(k, phases, amplitudes):
        arg = kx * px + ky * py + kz * pz + phase
        value += amp * np.sin(arg)
        c = amp * np.cos(arg)
        gx += kx * c
        gy += ky * c
        gz += kz * c
    surface = np.abs(value) / np.maximum(np.sqrt(gx * gx + gy * gy + gz * gz), 1e-6)
    sulcus_depth = 15.0 + 4.0 * np.sin(
        depth_k[0] * px + depth_k[1] * py + depth_k[2] * pz
    )
    beyond = np.maximum(depth - sulcus_depth, 0.0)
    return np.sqrt(surface * surface + beyond * beyond)


def _label_slab(slab: _Slab) -> np.ndarray:
    X, Y, Z = slab.X, slab.Y, slab.Z
    voxel = slab.voxel_mm
    labels = np.zeros(slab.shape, dtype=np.uint8)
    thin = max(1.0, 0.55 * voxel)  # keeps 1 mm layers connected on coarse grids

    # Orbits (both sides), cranial cavity with skull base, canal.
    orbit = np.minimum(
        _ellipsoid_sd(X, Y, Z, _ORBIT_CENTER, _ORBIT_RADII),
        _ellipsoid_sd(X, Y, Z, (-_ORBIT_CENTER[0],) + _ORBIT_CENTER[1:], _ORBIT_RADII),
    )
    ax = np.abs(X)
    floor_mid = -22.0 - 16.0 * _smoothstep(14.0, 26.0, ax)
    anterior = _smoothstep(28.0, 42.0, Y)
    floor = -12.0 * anterior + floor_mid * (1.0 - anterior)
    posterior = _smoothstep(-18.0, -6.0, Y)
    floor = floor * posterior - 200.0 * (1.0 - posterior)
    e1 = np.maximum(_ellipsoid_sd(X, Y, Z, _E1_CENTER, _E1_RADII), floor - Z)
    icv = _smin(e1, _ellipsoid_sd(X, Y, Z, _E2_CENTER, _E2_RADII), 6.0)
    icv = _smin(icv, _ellipsoid_sd(X, Y, Z, _E3_CENTER, _E3_RADII), 6.0)
    canal = slab.full(slab.tube(_CANAL, 8.5, margin=6.0))
    icv = _smin(icv, canal, 4.0)
    icv = np.maximum(icv, -(orbit - 2.0))

    # Outer surface of the head and neck.
    face = _ellipsoid_sd(X, Y, Z, (0.0, 48.0, -52.0), (46.0, 40.0, 40.0))
    nose = _ellipsoid_sd(X, Y, Z, (0.0, 88.0, -40.0), (9.0, 12.0, 20.0))
    neck = np.maximum(_ellipse2d_sd(X, Y, (0.0, -12.0), (52.0, 55.0)), Z + 50.0)
    body = _smin(icv - 11.5, face, 12.0)
    body = _smin(body, orbit - 3.0, 6.0)
    body = _smin(body, nose, 8.0)
    body = _smin(body, neck, 20.0)

    inside = body < 0.0
    labels[inside] = MUSCLE
    labels[inside & (body > -5.0)] = SUBCUTANEOUS_FAT
    labels[inside & (body > -2.0)] = SKIN

    # Skull: inner table, diploë, outer table (above the foramen magnum).
    cranium = inside & (Z > -60.0)
    inner = max(1.5, thin)
    outer_start = inner + 3.0
    outer_end = outer_start + max(2.0, thin)
    labels[cranium & (icv >= 0.0) & (icv < outer_end)] = CORTICAL_BONE
    labels[cranium & (icv >= inner) & (icv < outer_start)] = BONE_MARROW

    # Cervical spine: arch around the canal, vertebral bodies, processes.
    spine = inside & (Z <= -60.0)
    labels[spine & (canal >= 0.0) & (canal < 4.0)] = CORTICAL_BONE
    for z_body in np.arange(-66.0, -160.0, -18.0):
        centre = (0.0, -10.0, z_body)
        _paint(labels, slab.ellipsoid(centre, (10.0, 9.0, 7.0)), CORTICAL_BONE)
        _paint(labels, slab.ellipsoid(centre, (8.5, 7.5, 5.5)), BONE_MARROW)
        _paint(
            labels,
            slab.tube([(0, -36, z_body), (0, -56, z_body - 8)], 3.5),
            CORTICAL_BONE,
        )
    # Mandible: cortical shell with marrow core.
    for points in (_MANDIBLE, _mirror(_MANDIBLE)):
        _paint(labels, slab.tube(points, 7.0), CORTICAL_BONE)
        _paint(labels, slab.tube(points, 4.5), BONE_MARROW)

    # Air spaces with thin bony walls.
    sinus_ok = inside & (icv > inner) & (body < -3.0)
    sinuses = [
        ((0.0, 88.0, -2.0), (13.0, 5.5, 9.0)),  # frontal
        ((27.0, 52.0, -45.0), (13.0, 15.0, 15.0)),  # maxillary
        ((-27.0, 52.0, -45.0), (13.0, 15.0, 15.0)),
        ((0.0, 62.0, -42.0), (7.0, 24.0, 15.0)),  # nasal cavity
        ((0.0, 22.0, -32.0), (10.0, 9.0, 8.0)),  # sphenoid
        ((0.0, 82.0, -44.0), (5.0, 9.0, 10.0)),  # nasal vestibule
    ]
    for center, radii in sinuses:
        wall = tuple(r + 1.5 for r in radii)
        _paint(labels, slab.ellipsoid(center, wall), CORTICAL_BONE, where=sinus_ok)
    for center, radii in sinuses:
        _paint(labels, slab.ellipsoid(center, radii), AIR, where=sinus_ok)
    _paint(labels, slab.tube(_AIRWAY, 7.0), AIR, where=inside)

    # Orbits: fat, extraocular muscles, globe, lens.
    labels[inside & (orbit < 0.0)] = ORBITAL_FAT
    for side in (1.0, -1.0):
        gc = (side * _GLOBE_CENTER[0], _GLOBE_CENTER[1], _GLOBE_CENTER[2])
        apex = (side * _RECTUS_APEX[0],) + _RECTUS_APEX[1:]
        for dx, dz in ((11.0, 0.0), (-11.0, 0.0), (0.0, 11.0), (0.0, -11.0)):
            insertion = (gc[0] + dx, gc[1] - 2.0, gc[2] + dz)
            _paint(labels, slab.tube([insertion, apex], 2.2), MUSCLE, where=inside)
        _paint(labels, slab.ellipsoid(gc, (_GLOBE_RADIUS,) * 3), VITREOUS)
        _paint(
            labels,
            slab.ellipsoid((gc[0], gc[1] + 7.0, gc[2]), (4.5, 2.0, 4.5)),
            LENS,
        )

    # Cranial cavity: CSF and dura, then the brain.
    cavity = icv < 0.0
    labels[cavity] = CSF
    labels[cavity & (icv > -thin)] = DURA

    cerebellum = np.maximum(
        _ellipsoid_sd(X, Y, Z, _CEREBELLUM_CENTER, _CEREBELLUM_RADII), icv + 1.5
    )
    cerebrum = np.maximum(
        _ellipsoid_sd(X, Y, Z, _CEREBRUM_CENTER, _CEREBRUM_RADII), floor + 3.0 - Z
    )
    cerebrum = np.maximum(cerebrum, -(cerebellum - 3.5))
    cerebrum = np.maximum(cerebrum, -(orbit - 5.0))
    cerebrum = np.maximum(
        cerebrum, -_ellipsoid_sd(X, Y, Z, (0.0, -6.0, -40.0), (18.0, 24.0, 22.0))
    )
    cerebrum = np.maximum(cerebrum, icv + 2.0)

    # Corpus callosum arch (sagittal ellipse) and the fissure above it.
    cc_sd = _ellipse2d_sd(Y, Z, (-2.0, 8.0), (36.0, 16.0))
    cc_half = 3.0 + 2.5 * np.minimum(np.abs(Y + 2.0) / 36.0, 1.0) ** 4
    core = (Z < 10.0) & (Y > -30.0) & (Y < 25.0)
    fissure_zone = (cc_sd > cc_half) & ~core

    brain = cerebrum < 0.0
    depth = np.broadcast_to(-cerebrum, slab.shape)[brain]
    px = np.broadcast_to(X, slab.shape)[brain]
    py = np.broadcast_to(Y, slab.shape)[brain]
    pz = np.broadcast_to(Z, slab.shape)[brain]
    sulcus = _sulcus_distance(px, py, pz, depth)
    # Sylvian fissure: tilted plane between temporal and frontoparietal lobes.
    sylvian = np.abs(pz - (-2.0 - 0.3 * py)) / np.sqrt(1.09)
    sylvian_zone = (np.abs(px) > 30.0) & (py > -40.0) & (py < 30.0)
    sylvian = np.where(
        sylvian_zone,
        np.sqrt(sylvian**2 + np.maximum(depth - 22.0, 0.0) ** 2),
        _BIG,
    )
    fissure = np.where(
        np.broadcast_to(fissure_zone, slab.shape)[brain], np.abs(px), _BIG
    )
    surface = np.minimum(np.minimum(depth, sulcus), np.minimum(sylvian, fissure))
    brain_labels = np.where(surface < 3.0, GREY_MATTER, WHITE_MATTER).astype(np.uint8)
    brain_labels[(sulcus < 0.6) | (sylvian < 0.8) | (fissure < 1.0)] = CSF
    labels[brain] = brain_labels

    white = np.isin(labels, (WHITE_MATTER, GREY_MATTER)) & brain
    labels[white & (np.abs(cc_sd) < cc_half) & (np.abs(X) < 16.0) & (Z > 2.0)] = (
        CORPUS_CALLOSUM
    )

    # Deep grey matter (both hemispheres).
    for side in (1.0, -1.0):
        for value, center, radii in (
            (CAUDATE, (17.0, 16.0, 9.0), (5.0, 11.0, 8.0)),
            (PUTAMEN, (25.0, 6.0, 0.0), (5.5, 14.0, 10.0)),
            (GLOBUS_PALLIDUS, (19.0, 2.0, -2.0), (4.0, 8.0, 6.0)),
            (THALAMUS, (10.0, -14.0, 4.0), (8.0, 14.0, 8.0)),
            (HIPPOCAMPUS, (27.0, -18.0, -18.0), (6.0, 17.0, 6.0)),
        ):
            c = (side * center[0], center[1], center[2])
            _paint(labels, slab.ellipsoid(c, radii), value, where=brain)

    # Cerebellum: folia cut by a sagittal fan of planes.
    cb = cerebellum < 0.0
    if np.any(cb):
        cb_depth = np.broadcast_to(-cerebellum, slab.shape)[cb]
        cy = np.broadcast_to(Y, slab.shape)[cb] + 34.0
        cz = np.broadcast_to(Z, slab.shape)[cb] + 30.0
        radius = np.sqrt(cy * cy + cz * cz)
        turns = 18.0 * np.arctan2(cz, cy) / np.pi
        angular = np.abs(turns - np.round(turns)) * np.pi / 18.0
        folium = np.sqrt((radius * angular) ** 2 + np.maximum(cb_depth - 9.0, 0.0) ** 2)
        cb_labels = np.where(
            np.minimum(cb_depth, folium) < 2.0, CEREBELLAR_CORTEX, CEREBELLAR_WM
        ).astype(np.uint8)
        cb_labels[folium < 0.4] = CSF
        labels[cb] = cb_labels
    # Tentorium between cerebellum and occipital lobes.
    labels[
        cavity
        & (cerebellum > 1.0)
        & (cerebellum < 1.0 + thin)
        & (Z > -31.0)
        & (cerebrum > 0.0)
        & (Y < -20.0)
    ] = DURA

    # Brainstem, cord and ventricles.
    _paint(labels, slab.tube(_BRAINSTEM, _BRAINSTEM_RADII), BRAINSTEM, where=cavity)
    _paint(
        labels,
        slab.ellipsoid((0.0, -17.0, -30.0), (15.0, 11.0, 12.0)),
        BRAINSTEM,
        where=cavity,
    )
    _paint(
        labels, slab.tube(_CORD, [6.0, 5.5, 5.0, 5.0]), SPINAL_CORD, where=canal < 0.0
    )
    ventricles = [
        slab.ellipsoid((0.0, -6.0, 2.0), (2.5, 14.0, 9.0)),
        slab.ellipsoid((0.0, -31.0, -33.0), (6.0, 4.0, 9.0)),
        slab.tube([(0, -22, -2), (0, -28, -22)], 1.2, min_radius=0.5 * voxel),
    ]
    for side in (1.0, -1.0):
        ventricles += [
            slab.ellipsoid((side * 10.0, -4.0, 16.0), (5.5, 24.0, 5.0)),
            slab.ellipsoid((side * 12.0, 20.0, 12.0), (5.0, 10.0, 7.0)),
            slab.ellipsoid((side * 18.0, -32.0, 10.0), (6.0, 12.0, 6.0)),
            slab.tube(
                [
                    (side * 20, -30, 8),
                    (side * 28, -28, -5),
                    (side * 30, -14, -16),
                    (side * 28, 2, -20),
                ],
                2.5,
            ),
        ]
    for item in ventricles:
        _paint(labels, item, CSF, where=cavity)

    # Optic nerves, chiasm and tracts.
    min_r = 0.5 * voxel
    for side in (1.0, -1.0):
        for path in (_OPTIC, _OPTIC_TRACT):
            pts = [(side * p[0], p[1], p[2]) for p in path]
            _paint(
                labels, slab.tube(pts, 2.0, min_radius=min_r), OPTIC_NERVE, where=inside
            )

    # Vessels: dural venous sinuses, jugular veins, arteries.
    _paint(labels, slab.tube(_SSS, 3.0, min_radius=min_r), VENOUS_BLOOD, where=inside)
    _paint(
        labels,
        slab.tube(_STRAIGHT_SINUS, 2.0, min_radius=min_r),
        VENOUS_BLOOD,
        where=inside,
    )
    for points in (_TRANSVERSE, _mirror(_TRANSVERSE)):
        _paint(
            labels,
            slab.tube(points, _TRANSVERSE_RADII, min_radius=min_r),
            VENOUS_BLOOD,
            where=inside,
        )
    _paint(
        labels, slab.tube(_BASILAR, 1.6, min_radius=min_r), ARTERIAL_BLOOD, where=inside
    )
    for mirror in (False, True):
        for points, radius in (
            (_ICA, [3.0, 3.0, 2.5, 2.2, 2.0, 2.0, 2.0]),
            (_MCA, 1.5),
            (_ACA, 1.2),
            (_VERTEBRAL, 1.8),
            (_PCA, 1.2),
        ):
            pts = _mirror(points) if mirror else points
            _paint(
                labels,
                slab.tube(pts, radius, min_radius=min_r),
                ARTERIAL_BLOOD,
                where=inside,
            )
    return labels


def _grid_mm(shape, fov_m, head_offset_m):
    affine = Phantom.default_affine(tuple(shape), tuple(fov_m))
    coords = Phantom.coordinate_vectors(tuple(shape), affine)
    return tuple(
        (np.asarray(c, dtype=float) - float(o)) * 1e3
        for c, o in zip(coords, head_offset_m)
    )


def build_head_anatomy(
    shape: Tuple[int, int, int],
    fov_m: Tuple[float, float, float],
    head_offset_m: Tuple[float, float, float] = (0.0, 0.0, 0.0),
) -> np.ndarray:
    """Rasterize the head tissue labels (uint8) on a centred voxel grid."""

    shape = tuple(int(n) for n in shape)
    if len(shape) != 3:
        raise ValueError("the head phantom needs a 3D matrix")
    x, y, z = _grid_mm(shape, fov_m, head_offset_m)
    voxel_mm = float(np.max([f * 1e3 / n for f, n in zip(fov_m, shape)]))
    labels = np.zeros(shape, dtype=np.uint8)
    slab_depth = max(1, int(1_500_000 // max(1, shape[0] * shape[1])))
    for start in range(0, shape[2], slab_depth):
        stop = min(shape[2], start + slab_depth)
        labels[:, :, start:stop] = _label_slab(_Slab(x, y, z[start:stop], voxel_mm))
    return labels


@lru_cache(maxsize=3)
def _cached_head_anatomy(shape, fov_m, head_offset_m) -> np.ndarray:
    labels = build_head_anatomy(shape, fov_m, head_offset_m)
    labels.setflags(write=False)
    return labels


# ---------------------------------------------------------------------------
# Susceptibility field
# ---------------------------------------------------------------------------
_MAX_FIELD_GRID = 128


def _shim(field_ppm, region, order, voxel_axes):
    if order is None or order < 0 or not np.any(region):
        return field_ppm
    idx = np.flatnonzero(region.ravel())
    if idx.size > 200_000:
        idx = idx[:: int(np.ceil(idx.size / 200_000))]
    coords = np.unravel_index(idx, field_ppm.shape)
    pts = [axis[c] / 100.0 for axis, c in zip(voxel_axes, coords)]

    def basis(px, py, pz):
        terms = [np.ones_like(px)]
        if order >= 1:
            terms += [px, py, pz]
        if order >= 2:
            terms += [px * px, py * py, pz * pz, px * py, px * pz, py * pz]
        return terms

    a = np.stack(basis(*pts), axis=1)
    coeffs, *_ = np.linalg.lstsq(a, field_ppm.ravel()[idx], rcond=None)
    gx = voxel_axes[0][:, None, None] / 100.0
    gy = voxel_axes[1][None, :, None] / 100.0
    gz = voxel_axes[2][None, None, :] / 100.0
    fit = sum(c * term for c, term in zip(coeffs, basis(gx, gy, gz)))
    return field_ppm - np.broadcast_to(fit, field_ppm.shape)


def susceptibility_b0_ppm(
    labels: np.ndarray,
    fov_m: Tuple[float, float, float],
    shim_order: int = 2,
) -> np.ndarray:
    """B0 offset (ppm) of the label susceptibility distribution, shimmed.

    The field of the susceptibility map follows from the dipole kernel
    ``1/3 - kz^2/k^2`` (B0 along z) on a zero-padded grid; air is the
    reference, so padding extends the surrounding air.  The field is fitted
    with spherical-harmonic-like polynomials up to ``shim_order`` over the
    brain and the fit is subtracted, as a scanner shim would.
    """

    from scipy import fft as sp_fft
    from scipy.ndimage import zoom

    shape = labels.shape
    chi_lut = np.array(
        [HEAD_TISSUES[i].chi_ppm - _AIR_CHI_PPM for i in sorted(HEAD_TISSUES)]
    )
    chi = chi_lut[labels]
    factor = min(1.0, _MAX_FIELD_GRID / max(shape))
    if factor < 1.0:
        coarse_shape = tuple(max(8, int(round(n * factor))) for n in shape)
        chi = zoom(
            chi,
            np.divide(coarse_shape, shape),
            order=1,
            grid_mode=True,
            mode="nearest",
        )
    voxel = [f / n for f, n in zip(fov_m, chi.shape)]
    padded = tuple(2 * n for n in chi.shape)
    spectrum = sp_fft.rfftn(chi, s=padded, workers=-1)
    kx = np.fft.fftfreq(padded[0], d=voxel[0])[:, None, None]
    ky = np.fft.fftfreq(padded[1], d=voxel[1])[None, :, None]
    kz = np.fft.rfftfreq(padded[2], d=voxel[2])[None, None, :]
    k2 = kx * kx + ky * ky + kz * kz
    with np.errstate(invalid="ignore", divide="ignore"):
        kernel = 1.0 / 3.0 - kz * kz / k2
    kernel[0, 0, 0] = 0.0
    spectrum *= kernel
    del kernel, k2
    field = sp_fft.irfftn(spectrum, s=padded, workers=-1)
    field = np.ascontiguousarray(field[: chi.shape[0], : chi.shape[1], : chi.shape[2]])
    if factor < 1.0:
        field = zoom(
            field,
            np.divide(shape, field.shape),
            order=1,
            grid_mode=True,
            mode="nearest",
        )
        field = field[: shape[0], : shape[1], : shape[2]]
    axes = Phantom.coordinate_vectors(shape, Phantom.default_affine(shape, fov_m))
    field = _shim(field, np.isin(labels, BRAIN_LABELS), shim_order, axes)
    body = (labels != BACKGROUND) & (labels != AIR)
    return np.where(body, field, 0.0)


@lru_cache(maxsize=3)
def _cached_susceptibility(shape, fov_m, head_offset_m, shim_order):
    field = susceptibility_b0_ppm(
        _cached_head_anatomy(shape, fov_m, head_offset_m), fov_m, shim_order
    )
    field.setflags(write=False)
    return field


# ---------------------------------------------------------------------------
# Configuration and phantom
# ---------------------------------------------------------------------------
@dataclass
class HeadPhantomConfig:
    """Editable parameters of the human head phantom."""

    name: str = "Human head"
    shape: Tuple[int, int, int] = (128, 128, 128)
    fov_m: Tuple[float, float, float] = (0.24, 0.24, 0.24)
    field_strength_t: float = 3.0
    nucleus: str = "H1"
    transverse_decay: str = "t2_star"
    fat_model: str = "multipeak"
    include_water: bool = True
    include_metabolites: bool = False
    susceptibility_b0: bool = True
    shim_order: int = 2
    head_offset_m: Tuple[float, float, float] = (0.0, 0.0, 0.0)
    spectral_bandwidth_ppm: float = 10.0
    spectral_points: int = 2048
    extra: Dict = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.shape = tuple(int(n) for n in self.shape)
        self.fov_m = tuple(float(v) for v in self.fov_m)
        self.head_offset_m = tuple(float(v) for v in self.head_offset_m)
        self.validate()

    def validate(self) -> None:
        if len(self.shape) != 3 or any(n < 4 or n > 384 for n in self.shape):
            raise ValueError(
                "head phantom matrix must be 3D with 4-384 voxels per axis"
            )
        if len(self.fov_m) != 3 or any(not 0.02 <= v <= 0.6 for v in self.fov_m):
            raise ValueError("head phantom FOV must be 3 values between 2 and 60 cm")
        if len(self.head_offset_m) != 3 or not np.all(np.isfinite(self.head_offset_m)):
            raise ValueError("head offset needs three finite values")
        if not 0.2 <= float(self.field_strength_t) <= 14.1:
            raise ValueError("field strength must lie between 0.2 and 14.1 T")
        if str(self.nucleus).upper() != "H1":
            raise ValueError("the human head phantom models 1H only")
        if self.transverse_decay not in TRANSVERSE_DECAY_MODES:
            raise ValueError(f"unknown transverse decay {self.transverse_decay!r}")
        if self.fat_model not in FAT_MODELS:
            raise ValueError(f"unknown fat model {self.fat_model!r}")
        if int(self.shim_order) not in (-1, 0, 1, 2):
            raise ValueError("shim order must be -1 (none), 0, 1 or 2")
        if not (
            self.include_water or self.include_metabolites or self.fat_model != "none"
        ):
            raise ValueError("the head phantom needs water, fat or metabolites")
        if self.spectral_bandwidth_ppm <= 0 or int(self.spectral_points) < 16:
            raise ValueError("invalid spectral window")

    @property
    def voxel_size_mm(self) -> Tuple[float, float, float]:
        return tuple(f * 1e3 / n for f, n in zip(self.fov_m, self.shape))

    def to_dict(self) -> Dict:
        values = asdict(self)
        for key in ("shape", "fov_m", "head_offset_m"):
            values[key] = list(values[key])
        return values

    @classmethod
    def from_dict(cls, values: Dict) -> "HeadPhantomConfig":
        known = {f for f in cls.__dataclass_fields__}
        return cls(**{k: v for k, v in dict(values).items() if k in known})

    def build(self) -> "HumanHeadPhantom":
        return HumanHeadPhantom.from_config(self)


def _relaxation_luts(field_strength_t, decay):
    labels = sorted(HEAD_TISSUES)
    t1 = np.empty(len(labels))
    t2 = np.empty(len(labels))
    for i in labels:
        r1, r2, r2s = tissue_relaxation_s(HEAD_TISSUES[i], field_strength_t)
        t1[i] = r1
        t2[i] = r2s if decay == "t2_star" else r2
    return t1, t2


def _fat_relaxation(field_strength_t, decay):
    t1 = interpolate_field(FAT_T1_MS, field_strength_t) / 1e3
    t2 = min(interpolate_field(FAT_T2_MS, field_strength_t) / 1e3, t1)
    r2_prime = FAT_R2_PRIME_3T * float(field_strength_t) / 3.0
    t2_star = 1.0 / (1.0 / t2 + r2_prime)
    return t1, t2, t2_star


class HumanHeadPhantom(SpectralPhantom):
    """Spectral phantom of the procedural human head (1H)."""

    @classmethod
    def from_config(cls, config: HeadPhantomConfig) -> "HumanHeadPhantom":
        config.validate()
        b0 = float(config.field_strength_t)
        key = (config.shape, config.fov_m, config.head_offset_m)
        labels = _cached_head_anatomy(*key)
        species = []
        concentrations: Dict[str, np.ndarray] = {}
        t1_maps: Dict[str, np.ndarray] = {}
        t2_maps: Dict[str, np.ndarray] = {}
        lut = sorted(HEAD_TISSUES)
        pd_water = np.array([HEAD_TISSUES[i].pd_water for i in lut])
        pd_fat = np.array([HEAD_TISSUES[i].pd_fat for i in lut])

        if config.include_water:
            t1_lut, t2_lut = _relaxation_luts(b0, config.transverse_decay)
            _t1, t2_gm, _t2s = tissue_relaxation_s(HEAD_TISSUES[GREY_MATTER], b0)
            species.append(
                ChemicalSpecies(
                    "Water", 0.0, t1_lut[GREY_MATTER], t2_gm, t2_lut[GREY_MATTER]
                )
            )
            concentrations["Water"] = pd_water[labels]
            t1_maps["Water"] = t1_lut[labels]
            t2_maps["Water"] = t2_lut[labels]

        if config.fat_model != "none":
            fat_t1, fat_t2, fat_t2s = _fat_relaxation(b0, config.transverse_decay)
            fat_map = pd_fat[labels]
            peaks = FAT_PEAKS if config.fat_model == "multipeak" else ((-3.40, 1.0),)
            total = sum(amp for _shift, amp in peaks)
            for shift, amp in peaks:
                name = f"Fat {WATER_PPM + shift:.2f} ppm"
                species.append(
                    ChemicalSpecies(
                        name,
                        shift,
                        fat_t1,
                        fat_t2,
                        fat_t2s if config.transverse_decay == "t2_star" else fat_t2,
                    )
                )
                concentrations[name] = fat_map * (amp / total)

        if config.include_metabolites:
            r2_prime = _brain_r2_prime(b0)
            gm = np.zeros(len(lut), dtype=bool)
            wm = np.zeros(len(lut), dtype=bool)
            for i in lut:
                gm[i] = HEAD_TISSUES[i].metabolites == "gm"
                wm[i] = HEAD_TISSUES[i].metabolites == "wm"
            for metabolite in HEAD_METABOLITES:
                t1 = metabolite.t1_3t_s * (b0 / 3.0) ** 0.1
                t2 = min(metabolite.t2_3t_s * (b0 / 3.0) ** -0.5, t1)
                t2_star = 1.0 / (1.0 / t2 + r2_prime)
                per_label = (
                    (gm * metabolite.gm_mm + wm * metabolite.wm_mm)
                    * metabolite.protons
                    / WATER_PROTONS_MM
                )
                species.append(
                    ChemicalSpecies(
                        metabolite.name,
                        metabolite.ppm - WATER_PPM,
                        t1,
                        t2,
                        t2_star if config.transverse_decay == "t2_star" else t2,
                    )
                )
                concentrations[metabolite.name] = per_label[labels]

        b0_ppm = None
        if config.susceptibility_b0:
            b0_ppm = np.array(_cached_susceptibility(*key, int(config.shim_order)))

        metadata = {
            "phantom_family": HEAD_PHANTOM_FAMILY,
            HEAD_CONFIG_KEY: config.to_dict(),
            "tissue_labels": {str(k): v for k, v in HEAD_TISSUE_LABELS.items()},
            "transverse_decay": config.transverse_decay,
            "description": (
                "Procedural human head (1H): skull, scalp, sinuses, orbits, "
                "folded cortex, deep grey matter, cerebellum, vessels; "
                "literature T1/T2/T2*/PD, multi-peak fat, susceptibility B0."
            ),
        }
        phantom = cls(
            shape=config.shape,
            fov=config.fov_m,
            species=species,
            concentration_maps=concentrations,
            b0_map_ppm=b0_ppm,
            field_strength=b0,
            nucleus="H1",
            spectral_reference_ppm=WATER_PPM,
            spectral_window_center_ppm=3.0,
            spectral_bandwidth_ppm=float(config.spectral_bandwidth_ppm),
            spectral_points=int(config.spectral_points),
            name=config.name,
            metadata=metadata,
            t1_maps=t1_maps or None,
            t2_star_maps=t2_maps or None,
        )
        return phantom

    @classmethod
    def from_spectral_phantom(cls, phantom: SpectralPhantom) -> "HumanHeadPhantom":
        if not is_head_phantom(phantom):
            raise ValueError("spectral phantom has no human head configuration")
        result = cls.__new__(cls)
        result.__dict__.update(phantom.__dict__)
        return result

    @classmethod
    def load(cls, filename) -> "HumanHeadPhantom":
        return cls.from_spectral_phantom(SpectralPhantom.load(filename))

    @property
    def head_config(self) -> HeadPhantomConfig:
        return HeadPhantomConfig.from_dict(self.metadata[HEAD_CONFIG_KEY])

    @property
    def anatomy_labels(self) -> Optional[np.ndarray]:
        config = self.head_config
        if tuple(config.shape) != tuple(self.shape):
            return None
        return _cached_head_anatomy(config.shape, config.fov_m, config.head_offset_m)

    @property
    def tissue_label_names(self) -> Dict[int, str]:
        return dict(HEAD_TISSUE_LABELS)

    @property
    def tissue_label_colors(self) -> Tuple[Tuple[int, int, int], ...]:
        return HEAD_TISSUE_COLORS


def is_head_phantom(phantom) -> bool:
    metadata = getattr(phantom, "metadata", None) or {}
    return (
        metadata.get("phantom_family") == HEAD_PHANTOM_FAMILY
        and HEAD_CONFIG_KEY in metadata
    )
