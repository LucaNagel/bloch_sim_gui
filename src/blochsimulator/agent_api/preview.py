"""Load phantom files and draw them, without the GUI.

``load_phantom_object`` mirrors the GUI loader but never imports Qt, so the
MCP server and scripts can use it.  ``render_phantom_png`` draws three
orthogonal slices with an outline per component, which lets an assistant
check the geometry it built.
"""

from __future__ import annotations

import io
from pathlib import Path
from typing import Any, Dict, Optional, Sequence, Tuple

import numpy as np

from .catalog import _json_ready

LOADABLE_SUFFIXES = (".npz", ".h5", ".hdf5", ".nc", ".blochproj")
# Outlines get muddled beyond this many components; the rest is still in the
# grey background and listed in the caption.
MAX_OUTLINED_COMPONENTS = 10
KPL_COLOUR = "magenta"


def load_phantom_object(path) -> Any:
    """Load any phantom file the GUI loads (spectral, dynamic, conventional)."""
    from ..dynamic_phantom import DynamicSpectralPhantom
    from ..phantom import Phantom
    from ..spectral_phantom import SpectralPhantom

    path = Path(path)
    if path.name.lower().endswith(".blochproj"):
        from .projects import load_project_phantom

        return load_project_phantom(path)
    try:
        phantom = DynamicSpectralPhantom.load(path)
        if phantom.metadata.get("phantom_family") == "mouse_perfusion":
            from ..mouse_phantom import MousePerfusionPhantom

            phantom = MousePerfusionPhantom.from_dynamic_phantom(phantom)
    except ValueError:
        try:
            phantom = SpectralPhantom.load(path)
        except ValueError as spectral_error:
            try:
                phantom = Phantom.load(path)
            except Exception:
                raise spectral_error
    if isinstance(phantom, SpectralPhantom):
        from ..head_phantom import HumanHeadPhantom, is_head_phantom

        if is_head_phantom(phantom):
            phantom = HumanHeadPhantom.from_spectral_phantom(phantom)
    return phantom


def _grid(phantom) -> Tuple[Tuple[int, int, int], Tuple[float, float, float]]:
    """Matrix and FOV padded to 3D (a 2D phantom is one voxel thick)."""
    if getattr(phantom, "has_explicit_positions", False):
        raise ValueError("phantoms given as point positions have no voxel grid")
    shape = [int(n) for n in phantom.shape]
    fov = [float(f) for f in phantom.fov]
    if not 1 <= len(shape) <= 3 or len(fov) != len(shape):
        raise ValueError(f"cannot show a phantom with shape {tuple(shape)}")
    thickness = min(f / n for f, n in zip(fov, shape))
    while len(shape) < 3:
        shape.append(1)
        fov.append(thickness)
    return tuple(shape), tuple(fov)


def component_maps(phantom) -> Dict[str, np.ndarray]:
    """Spin-density-like 3D map per component, in file order."""
    shape, _ = _grid(phantom)
    return {
        name: np.asarray(values, dtype=float).reshape(shape)
        for name, values in _raw_component_maps(phantom).items()
    }


def _raw_component_maps(phantom) -> Dict[str, np.ndarray]:
    from ..dynamic_phantom import DynamicSpectralPhantom
    from ..spectral_phantom import SpectralPhantom

    if isinstance(phantom, DynamicSpectralPhantom):
        maps = phantom.initial_concentration_maps
        return {pool.name: np.asarray(maps[pool.name]) for pool in phantom.pools}
    if isinstance(phantom, SpectralPhantom):
        maps = phantom.concentration_maps
        return {item.name: np.asarray(maps[item.name]) for item in phantom.species}
    return {"Proton density": np.asarray(phantom.pd_map)}


def _kpl_map(phantom) -> Optional[np.ndarray]:
    values = getattr(phantom, "kpl_map_s_inv", None)
    if values is None:
        return None
    values = np.asarray(values, dtype=float)
    if np.ptp(values) <= 0:
        return None
    return values.reshape(_grid(phantom)[0])


def describe_phantom(phantom) -> Dict[str, Any]:
    """Geometry and per-component totals of a built phantom."""
    shape, fov = _grid(phantom)
    voxel_mm = [1e3 * f / n for f, n in zip(fov, shape)]
    components = []
    for name, values in component_maps(phantom).items():
        occupied = values > 0
        entry = {"name": name, "voxels": int(np.count_nonzero(occupied))}
        if entry["voxels"]:
            index = np.argwhere(occupied)
            low = index.min(axis=0)
            high = index.max(axis=0) + 1
            entry["extent_mm"] = [
                [round(_index_to_mm(i, n, f), 3) for i in (lo, hi)]
                for lo, hi, n, f in zip(low, high, shape, fov)
            ]
            entry["total"] = float(values.sum())
            entry["max"] = float(values.max())
        components.append(entry)
    summary = {
        "type": type(phantom).__name__,
        "name": getattr(phantom, "name", None),
        "matrix": list(shape),
        "fov_mm": [1e3 * f for f in fov],
        "voxel_size_mm": voxel_mm,
        "voxel_count": int(np.prod(shape)),
        "components": components,
    }
    for attribute, key in (
        ("nucleus", "nucleus"),
        ("field_strength", "field_strength_t"),
        ("spectral_reference_ppm", "spectral_reference_ppm"),
        ("spectral_bandwidth_ppm", "spectral_bandwidth_ppm"),
    ):
        value = getattr(phantom, attribute, None)
        if value is not None:
            summary[key] = value
    kpl = _kpl_map(phantom)
    if kpl is not None:
        summary["kpl_s_inv_values"] = sorted(float(v) for v in np.unique(kpl))
    return _json_ready(summary)


def _index_to_mm(index: float, n: int, fov_m: float) -> float:
    """Voxel edge index → position in mm, origin at the FOV centre."""
    return 1e3 * fov_m * (index / n - 0.5)


def load_phantom_report(path) -> Dict[str, Any]:
    """Load a phantom file; return its editable design when it has one."""
    from ..phantom_design import PhantomDesign

    phantom = load_phantom_object(path)
    report: Dict[str, Any] = {"path": str(path), "summary": describe_phantom(phantom)}
    if hasattr(phantom, "anatomy_labels") and hasattr(phantom, "config"):
        from .mouse import mouse_design_from_phantom

        report["editable"] = True
        report["kind"] = "mouse"
        report["design"] = mouse_design_from_phantom(phantom)
        report["note"] = (
            "A mouse perfusion phantom: edit the design and check it with "
            "validate_mouse_phantom, save it with save_mouse_phantom."
        )
        return report
    data = getattr(phantom, "metadata", {}).get("phantom_design")
    if data is None:
        report["editable"] = False
        report["design"] = None
        report["note"] = (
            "This file holds voxel maps only (e.g. a mouse, head or "
            "conventional phantom), not designer shapes, so it cannot be "
            "edited as a design. It can still be rendered and simulated."
        )
        return report
    design = PhantomDesign.from_phantom(phantom)
    report["editable"] = True
    report["kind"] = "shapes"
    report["design"] = _json_ready(design.to_dict())
    return report


def _slice_indices(
    total: np.ndarray, center: Optional[Sequence[float]]
) -> Tuple[int, int, int]:
    shape = total.shape
    if center is None:
        # The plane holding the most signal per axis; a centre of mass can
        # fall into the gap between two objects.  Ties go to the middle.
        indices = []
        for axis, n in enumerate(shape):
            others = tuple(i for i in range(3) if i != axis)
            weight = total.sum(axis=others)
            best = np.flatnonzero(weight >= weight.max() * (1 - 1e-9))
            middle = (n - 1) / 2.0
            indices.append(int(best[np.argmin(np.abs(best - middle))]))
        return tuple(indices)
    if len(center) != 3:
        raise ValueError("slice_center needs three values [x, y, z] in 0..1")
    indices = []
    for value, n in zip(center, shape):
        value = float(value)
        if not 0.0 <= value <= 1.0:
            raise ValueError("slice_center values must lie in 0..1 of the FOV")
        indices.append(min(int(value * n), n - 1))
    return tuple(indices)


def render_phantom_png(
    phantom,
    *,
    slice_center: Optional[Sequence[float]] = None,
    title: Optional[str] = None,
) -> Tuple[bytes, Dict[str, Any]]:
    """Axial, coronal and sagittal slices as PNG bytes, plus what they show.

    Grey is the summed density of all components; each component gets a
    coloured outline, kPL regions a dashed white one.  Slices pass through
    ``slice_center`` (fractions of the FOV) or the density's centre of mass.
    """
    import matplotlib

    matplotlib.use("Agg", force=False)
    from matplotlib.figure import Figure
    from matplotlib.lines import Line2D

    maps = component_maps(phantom)
    shape, fov = _grid(phantom)
    total = np.zeros(shape)
    for values in maps.values():
        total += np.abs(values)
    ix, iy, iz = _slice_indices(total, slice_center)
    kpl = _kpl_map(phantom)
    half = [500.0 * f for f in fov]

    views = (
        ("axial", (slice(None), slice(None), iz), (0, 1), "z", 2, iz),
        ("coronal", (slice(None), iy, slice(None)), (0, 2), "y", 1, iy),
        ("sagittal", (ix, slice(None), slice(None)), (1, 2), "x", 0, ix),
    )
    colours = matplotlib.colormaps["tab10"].colors
    outlined = list(maps)[:MAX_OUTLINED_COMPONENTS]
    vmax = float(total.max()) or 1.0

    figure = Figure(figsize=(12, 4.6), dpi=100, layout="constrained")
    axes = figure.subplots(1, 3)
    positions = {}
    for axis, (label, index, (a, b), fixed, fixed_axis, fixed_index) in zip(
        axes, views
    ):
        extent = (-half[a], half[a], -half[b], half[b])
        axis.imshow(
            total[index].T,
            origin="lower",
            extent=extent,
            cmap="gray",
            vmin=0.0,
            vmax=vmax,
            interpolation="nearest",
        )
        x = np.linspace(-half[a], half[a], shape[a] + 1)
        y = np.linspace(-half[b], half[b], shape[b] + 1)
        xc, yc = 0.5 * (x[1:] + x[:-1]), 0.5 * (y[1:] + y[:-1])
        for number, name in enumerate(outlined):
            plane = np.asarray(maps[name])[index] > 0
            if plane.any() and not plane.all() and min(plane.shape) > 1:
                axis.contour(
                    xc,
                    yc,
                    plane.T.astype(float),
                    levels=[0.5],
                    colors=[colours[number % len(colours)]],
                    linewidths=1.5,
                )
        if kpl is not None:
            plane = kpl[index]
            levels = np.unique(plane)
            if levels.size > 1 and min(plane.shape) > 1:
                axis.contour(
                    xc,
                    yc,
                    plane.T,
                    levels=0.5 * (levels[1:] + levels[:-1]),
                    colors=[KPL_COLOUR],
                    linestyles="--",
                    linewidths=1.5,
                )
        position = _index_to_mm(fixed_index + 0.5, shape[fixed_axis], fov[fixed_axis])
        positions[label] = {fixed: round(position, 3)}
        axis.set_title(f"{label} ({fixed} = {position:.1f} mm)")
        axis.set_xlabel(f"{'xyz'[a]} (mm)")
        axis.set_ylabel(f"{'xyz'[b]} (mm)")
        axis.set_aspect("equal")

    empty = [name for name in maps if not np.any(maps[name])]
    handles = [
        Line2D(
            [],
            [],
            color=colours[n % len(colours)],
            lw=2,
            label=f"{name} (empty)" if name in empty else name,
        )
        for n, name in enumerate(outlined)
    ]
    if kpl is not None:
        handles.append(
            Line2D([], [], color=KPL_COLOUR, ls="--", lw=1.5, label="kPL region")
        )
    figure.legend(
        handles=handles,
        loc="outside lower center",
        ncol=min(len(handles), 5) or 1,
        frameon=False,
    )
    heading = title or getattr(phantom, "name", None) or type(phantom).__name__
    figure.suptitle(
        f"{heading} — {shape[0]}×{shape[1]}×{shape[2]} voxels, "
        f"FOV {2 * half[0]:.0f}×{2 * half[1]:.0f}×{2 * half[2]:.0f} mm"
    )
    buffer = io.BytesIO()
    figure.savefig(buffer, format="png")
    caption = {
        "slices_mm": positions,
        "outlined_components": outlined,
        "not_outlined": list(maps)[MAX_OUTLINED_COMPONENTS:],
        "grey": "summed density of all components",
        "empty_components": empty,
        "kpl_regions_dashed_magenta": kpl is not None,
        "axes": "x right, y up in axial; origin at the FOV centre",
    }
    return buffer.getvalue(), caption
