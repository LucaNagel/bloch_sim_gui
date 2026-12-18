"""Numbers from simulation results: ROI analysis, parameter sweeps, PSFs.

* :func:`analyze_dataset` measures a region of interest of a reconstructed
  result: an organ or tissue of an anatomical phantom, a shape of a phantom
  design, a box in scanner millimetres or one voxel. It returns the ROI time
  course per metabolite (peak, time to peak, area under the curve and its
  ratio to the first metabolite) for dynamic series, the ROI spectrum and
  peak heights for CSI, and mean/std/max per pool for single images.
* :func:`start_sweep` simulates one study for a list of values of one design
  parameter and tabulates the ROI metrics per value.
* :func:`start_point_spread` simulates a point source through a sequence and
  reports the PSF widths per encoding axis and, for 2D sequences, the slice
  profile.
"""

from __future__ import annotations

import copy
import io
import json
import re
import time
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from . import sequences, simulation
from .simulation import _round, _short_pool

DEFAULT_MIN_COVERAGE = 0.5
MAX_COURSE_POINTS = 200
MAX_SWEEP_VALUES = 12
MAX_SWEEP_ESTIMATE_S = 3600.0
# Mean of a Rayleigh distribution in units of the Gaussian sigma.
RAYLEIGH_MEAN_PER_SIGMA = float(np.sqrt(np.pi / 2.0))
MIN_BACKGROUND_VOXELS = 8
ROI_COLOUR = "#ff2bd6"


# --------------------------------------------------------------------------
# The phantom of a result
# --------------------------------------------------------------------------


def result_phantom(path: Path, dataset=None):
    """Rebuild the phantom of a saved result, or ``None`` if unknown.

    Uses the design or file recorded in the ``.study.json`` sidecar, else the
    mouse configuration stored in the result.
    """
    sidecar = simulation.study_sidecar_path(Path(path))
    info: Dict[str, Any] = {}
    if sidecar.is_file():
        try:
            info = json.loads(sidecar.read_text(encoding="utf-8"))
        except ValueError:
            info = {}
    design = info.get("phantom_design")
    if isinstance(design, Mapping):
        return simulation._build_phantom(dict(design))[0]
    source = (info.get("phantom") or {}).get("path")
    if source and Path(source).is_file():
        return simulation._build_phantom(Path(source))[0]
    if dataset is not None:
        try:
            metadata = json.loads(str(dataset.attrs.get("metadata_json") or "{}"))
        except ValueError:
            metadata = {}
        config = (metadata.get("phantom_metadata") or {}).get("mouse_perfusion_config")
        if isinstance(config, Mapping):
            from ..mouse_phantom import MousePerfusionConfig

            return MousePerfusionConfig.from_dict(dict(config)).build()
    return None


def _tokens(text: str) -> List[str]:
    words = re.findall(r"[a-z0-9]+", str(text).lower())
    return [w[:-1] if len(w) > 3 and w.endswith("s") else w for w in words]


def phantom_regions(phantom) -> Dict[str, np.ndarray]:
    """Named regions of a phantom as volume fractions on its grid.

    Anatomical phantoms (mouse, head) give their tissue labels; phantoms
    built from a design give their shapes, later shapes covering earlier
    ones as in the build.
    """
    if phantom is None:
        return {}
    shape = tuple(int(v) for v in phantom.shape)
    labels = getattr(phantom, "anatomy_labels", None)
    names = getattr(phantom, "tissue_label_names", None)
    if labels is not None and names:
        labels = np.asarray(labels).reshape(shape)
        present = set(np.unique(labels).tolist())
        return {
            str(name): (labels == key).astype(float)
            for key, name in sorted(dict(names).items())
            if key != 0 and key in present
        }
    design = (getattr(phantom, "metadata", None) or {}).get("phantom_design")
    if not isinstance(design, Mapping):
        return {}
    from ..phantom_design import PhantomDesign

    built = PhantomDesign.from_dict(
        {k: v for k, v in design.items() if k != "schema_version"}
    )
    masks = [np.asarray(built.rasterize_mask(item), float) for item in built.shapes]
    if any(mask.shape != shape for mask in masks):
        return {}
    regions: Dict[str, np.ndarray] = {}
    for index, (item, mask) in enumerate(zip(built.shapes, masks)):
        visible = mask.copy()
        for later in masks[index + 1 :]:
            visible *= 1.0 - later
        name = str(item.name) or f"shape {index}"
        if name in regions:
            name = f"{name} #{index}"
        regions[name] = visible
    return regions


def _object_support(phantom, regions) -> Optional[np.ndarray]:
    labels = getattr(phantom, "anatomy_labels", None)
    if labels is not None:
        return (np.asarray(labels) > 0).astype(float).reshape(phantom.shape)
    if regions:
        return np.clip(sum(regions.values()), 0.0, 1.0)
    mask = getattr(phantom, "mask", None)
    if mask is not None:
        return (np.asarray(mask) > 0).astype(float)
    return None


def match_region(regions: Mapping[str, np.ndarray], query: str):
    """Membership volume and names of the regions a query names.

    An exact (case-insensitive) name wins; otherwise every word of the query
    must start a word of the name ("kidney" matches all kidney labels,
    "left kidney cortex" one).
    """
    if not regions:
        raise ValueError(
            "this phantom has no named regions (only anatomical phantoms and "
            "phantom designs do); use box_mm or voxel"
        )
    wanted = str(query).strip().lower()
    names = [name for name in regions if name.lower() == wanted]
    if not names:
        query_tokens = _tokens(query)
        names = [
            name
            for name in regions
            if query_tokens
            and all(
                any(word.startswith(token) for word in _tokens(name))
                for token in query_tokens
            )
        ]
    if not names:
        raise ValueError(f"no region matches {query!r}; regions: " + ", ".join(regions))
    membership = np.clip(sum(regions[name] for name in names), 0.0, 1.0)
    return membership, names


# --------------------------------------------------------------------------
# Image layout and ROI masks
# --------------------------------------------------------------------------

_PLANAR = {"cartesian_2d", "spiral_2d", "csi"}
_VOLUME = {"cartesian_3d", "radial_3d"}


class _Layout:
    """Arrays of one reconstruction in display order, with their grid."""

    def __init__(self, model, base_selections):
        self.model = model
        self.kind = model.kind
        self.volume = self.kind in _VOLUME
        if self.kind not in _PLANAR | _VOLUME:
            raise ValueError(
                f"a {self.kind or 'raw'} result has no image to place an ROI in"
            )
        self.dims = tuple(model.spatial_dims[:2]) if not self.volume else ()
        self.base = dict(base_selections)

    def array(self, name, selections=None, pool_index=None, coil_mode="rss"):
        sel = {**self.base, **(selections or {})}
        data = self.model.select(name, sel, pool_index=pool_index, coil_mode=coil_mode)
        if self.volume:
            return np.asarray(self.model.scanner_volume(data)[0])
        extra = [d for d in data.dims if d not in self.dims]
        return np.asarray(data.transpose(*self.dims, *extra))

    @property
    def shape(self) -> Tuple[int, ...]:
        return self.array(self.image_name()).shape[: 3 if self.volume else 2]

    def image_name(self, pool=False):
        if self.kind == "csi":
            return self.model.spectrum_name(pool=pool)
        return self.model.image_name(pool=pool)

    def grid(self, phantom):
        from ..ui import reconstruction_phantom as rp

        if self.volume:
            grid = rp.volume_image_grid(self.model)
        else:
            grid = rp.planar_image_grid(self.model, self.dims, phantom, self.base)
        if grid is None:
            raise ValueError("the scanner position of this image is not known")
        return grid

    def coverage(self, grid, phantom, sampler) -> np.ndarray:
        """Fraction of each image voxel for which ``sampler(points)`` holds."""
        from ..ui import reconstruction_phantom as rp

        if phantom is None:
            up = (2, 2, 2) if self.volume else (4, 4, 1)
        elif self.volume:
            up = rp._volume_upsampling(phantom, grid)
        else:
            up = rp._planar_upsampling(phantom, grid)
        points = grid.sample_points(up)
        values = np.asarray(sampler(points.reshape(-1, 3)), float)
        n0, n1, n2 = (int(v) for v in grid.shape)
        values = values.reshape(n0, up[0], n1, up[1], n2, up[2]).mean(axis=(1, 3, 5))
        return values if self.volume else values[:, :, 0]


def _volume_sampler(phantom, volume):
    from ..ui import reconstruction_phantom as rp

    volume = rp._volume(np.asarray(volume, float))

    def sample(points):
        indices, valid = rp._phantom_indices(phantom, points)
        values = volume[indices[:, 0], indices[:, 1], indices[:, 2]]
        return np.where(valid, values, 0.0)

    return sample


def _box_sampler(box_mm: Mapping[str, Sequence[float]]):
    limits = []
    for axis in "xyz":
        bounds = box_mm.get(axis)
        if bounds is None:
            limits.append((-np.inf, np.inf))
            continue
        low, high = sorted(float(v) * 1e-3 for v in bounds)
        limits.append((low, high))
    unknown = set(box_mm) - set("xyz")
    if unknown:
        raise ValueError(f"box_mm takes x, y and z, not {sorted(unknown)}")

    def sample(points):
        inside = np.ones(points.shape[0], bool)
        for axis, (low, high) in enumerate(limits):
            inside &= (points[:, axis] >= low) & (points[:, axis] <= high)
        return inside.astype(float)

    return sample


def _roi_mask(layout: _Layout, phantom, roi: Optional[Mapping[str, Any]]):
    """Boolean ROI mask in display order and a description."""
    shape = layout.shape
    roi = dict(roi or {})
    min_coverage = float(roi.pop("min_coverage", DEFAULT_MIN_COVERAGE))
    if not 0.0 < min_coverage <= 1.0:
        raise ValueError("roi.min_coverage must lie in (0, 1]")
    keys = [key for key in ("region", "box_mm", "voxel") if key in roi]
    unknown = set(roi) - {"region", "box_mm", "voxel"}
    if unknown:
        raise ValueError(
            f"unknown roi keys {sorted(unknown)}; use region, box_mm or voxel"
        )
    if len(keys) > 1:
        raise ValueError("give one of roi.region, roi.box_mm or roi.voxel")
    info: Dict[str, Any] = {"image_shape": list(shape)}
    if layout.volume:
        info["image_axes"] = ["x", "y", "z"]
    else:
        info["image_axes"] = ["row: " + layout.dims[0], "column: " + layout.dims[1]]
    if not keys:
        info["kind"] = "whole image"
        mask = np.ones(shape, bool)
        info["voxels"] = int(mask.sum())
        return mask, info
    key = keys[0]
    info["kind"] = key
    if key == "voxel":
        index = tuple(int(v) for v in np.ravel(roi["voxel"]))
        if len(index) != len(shape) or any(
            not 0 <= i < n for i, n in zip(index, shape)
        ):
            raise ValueError(
                f"roi.voxel must be {len(shape)} indices within {list(shape)}"
            )
        mask = np.zeros(shape, bool)
        mask[index] = True
        info["voxel"] = list(index)
        info["voxels"] = 1
        return mask, info
    grid = layout.grid(phantom)
    if key == "region":
        regions = phantom_regions(phantom)
        membership, names = match_region(regions, roi["region"])
        coverage = layout.coverage(grid, phantom, _volume_sampler(phantom, membership))
        info["matched_regions"] = names
    else:
        if not isinstance(roi["box_mm"], Mapping):
            raise ValueError('roi.box_mm is {"x": [lo, hi], "y": [...], "z": [...]}')
        coverage = layout.coverage(grid, phantom, _box_sampler(roi["box_mm"]))
        info["box_mm"] = {k: list(v) for k, v in roi["box_mm"].items()}
    if coverage.shape != shape:
        raise ValueError("the image grid does not match the image")
    mask = coverage >= min_coverage
    if not mask.any():
        best = float(coverage.max()) if coverage.size else 0.0
        raise ValueError(
            f"no image voxel is covered to {min_coverage:.0%} by the ROI "
            f"(best {best:.0%}); lower roi.min_coverage, pick another slice "
            "or check the slice position"
        )
    info["min_coverage"] = min_coverage
    info["voxels"] = int(mask.sum())
    info["mean_coverage"] = _round(float(coverage[mask].mean()), 3)
    return mask, info


# --------------------------------------------------------------------------
# Analysis
# --------------------------------------------------------------------------


def _series_metrics(times, values, label) -> Dict[str, Any]:
    times = np.asarray(times, float)
    values = np.asarray(values, float)
    peak = int(np.argmax(values))
    item: Dict[str, Any] = {
        "name": label,
        "frames": int(values.size),
        "peak": _round(values[peak]),
        "mean": _round(values.mean()),
    }
    if np.all(np.isfinite(times)):
        item["peak_t_s"] = round(float(times[peak]), 3)
        if values.size > 1:
            item["auc"] = _round(float(np.trapezoid(values, times)))
    step = max(1, int(np.ceil(values.size / MAX_COURSE_POINTS)))
    item["course"] = [
        (
            {"t_s": round(float(t), 3), "value": _round(v)}
            if np.isfinite(t)
            else {"frame": i, "value": _round(v)}
        )
        for i, (t, v) in enumerate(zip(times[::step], values[::step]))
    ]
    return item


def _ratios(series: List[Dict[str, Any]]) -> None:
    if len(series) < 2:
        return
    first = series[0]
    key = "auc" if all("auc" in item for item in series) else "peak"
    if not first.get(key):
        return
    for item in series[1:]:
        item[f"{key}_ratio_to_{first['name']}"] = _round(item[key] / first[key])


def _noise_added(dataset) -> bool:
    try:
        metadata = json.loads(str(dataset.attrs.get("metadata_json") or "{}"))
    except ValueError:
        return False
    return bool(metadata.get("receiver_noise"))


def analyze_dataset(
    dataset,
    phantom=None,
    roi: Optional[Mapping[str, Any]] = None,
    slice_index: int = 0,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """ROI report and plot data of a reconstructed result."""
    from ..sequence.reconstruction import SequenceReconstructionModel

    model = SequenceReconstructionModel(dataset)
    ds = model.dataset
    base: Dict[str, Any] = {}
    outer = {item.name: item for item in model.outer_dimensions}
    if "slice" in outer:
        values = list(outer["slice"].values)
        if not 0 <= int(slice_index) < len(values):
            raise ValueError(f"slice_index must lie in [0, {len(values) - 1}]")
        base["slice"] = values[int(slice_index)]
    elif slice_index:
        raise ValueError("this result has one slice")
    if (
        model.kind == "csi"
        and ds.sizes.get("phase_x", 1) * ds.sizes.get("phase_y", 1) == 1
    ):
        if roi:
            raise ValueError(
                "this is a single-voxel acquisition (no spatial encoding); "
                "analyze it without roi"
            )
    layout = _Layout(model, base)
    mask, roi_info = _roi_mask(layout, phantom, roi)
    report: Dict[str, Any] = {"reconstruction": model.kind, "roi": roi_info}
    if "slice" in base:
        report["slice"] = base["slice"]
    pools = [str(name) for name in model.pool_names]
    pool_data = model.has_pool_data() and bool(pools)
    repetition = outer.get("repetition")
    frames = list(repetition.values) if repetition is not None else [None]
    times = (
        model.outer_dimension_times_s("repetition") if repetition is not None else None
    )
    times = (
        np.asarray(times, float) if times is not None else np.full(len(frames), np.nan)
    )
    labels = list(model.repetition_metabolites or ())

    def selection(frame):
        return {} if frame is None else {"repetition": frame}

    plot: Dict[str, Any] = {"mask": mask, "layout": layout}
    if model.kind == "csi":
        _analyze_csi(layout, mask, frames, times, pools, pool_data, report, plot)
        return report, plot

    totals = []
    pool_means = []
    reference = None
    for frame in frames:
        image = np.abs(layout.array(layout.image_name(), selection(frame)))
        reference = image if reference is None else reference + image
        totals.append(float(image[mask].mean()))
        if pool_data:
            pool_means.append(
                [
                    float(
                        np.abs(
                            layout.array(
                                layout.image_name(pool=True),
                                selection(frame),
                                pool_index=index,
                            )
                        )[mask].mean()
                    )
                    for index in range(len(pools))
                ]
            )
    totals = np.asarray(totals)
    pool_means = np.asarray(pool_means) if pool_data else None
    plot["reference"] = reference
    series: List[Dict[str, Any]] = []
    if labels and len(labels) == len(frames):
        order = list(dict.fromkeys(label for label in labels if label))
        short = [_short_pool(name) for name in pools]
        for name in order:
            chosen = np.asarray([label == name for label in labels])
            item = _series_metrics(times[chosen], totals[chosen], name)
            if pool_means is not None and name in short:
                own = pool_means[chosen, short.index(name)]
                every = pool_means[chosen].sum(axis=1)
                with np.errstate(invalid="ignore", divide="ignore"):
                    purity = np.where(every > 0, own / every, np.nan)
                if np.any(np.isfinite(purity)):
                    item["purity"] = _round(float(np.nanmean(purity)), 3)
            series.append(item)
        report["measure"] = (
            "ROI mean |image| of the frames that excite each metabolite; "
            "purity = that metabolite's share of the ROI signal "
            "(simulation only)"
        )
    elif len(frames) > 1:
        series.append(_series_metrics(times, totals, "total"))
        report["measure"] = "ROI mean |image| per repetition"
    else:
        values = np.abs(layout.array(layout.image_name()))[mask]
        report["image"] = {
            "mean": _round(values.mean()),
            "std": _round(values.std()),
            "max": _round(values.max()),
        }
        report["measure"] = "ROI statistics of |image|"
    if pool_means is not None and len(pools) > 1 and not labels:
        report["pool_contributions"] = [
            (
                _series_metrics(times, pool_means[:, index], _short_pool(name))
                if len(frames) > 1
                else {"name": _short_pool(name), "mean": _round(pool_means[0, index])}
            )
            for index, name in enumerate(pools)
        ]
        report["pool_contributions_note"] = (
            "|image| of each pool alone: known in a simulation, not measurable"
        )
    _ratios(series)
    if series:
        report["series"] = series
    plot["series"] = series
    if _noise_added(ds) and phantom is not None:
        report["snr"] = _snr_estimate(layout, phantom, mask, reference / len(frames))
        if series and isinstance(report["snr"].get("noise_sigma"), float):
            sigma = report["snr"]["noise_sigma"]
            for item in series:
                item["peak_snr"] = _round(item["peak"] / sigma, 3)
        elif "image" in report and isinstance(report["snr"].get("noise_sigma"), float):
            report["image"]["snr"] = _round(
                report["image"]["mean"] / report["snr"]["noise_sigma"], 3
            )
    _attach_diffusion_or_asl_metrics(ds, layout, frames, mask, phantom, report, plot)
    return report, plot


def _attach_diffusion_or_asl_metrics(
    ds, layout, frames, mask, phantom, report, plot
) -> None:
    """Attach quantitative ADC/DTI/IVIM or FAIR ASL analysis when applicable."""
    from ..sequence.reconstruction import _dataset_definitions

    defs = _dataset_definitions(ds)
    if not defs or len(frames) < 2:
        return
    if "diffusionbvalues" not in defs and "aslimagetypes" not in defs:
        return

    stack = np.asarray(
        [
            layout.array(
                layout.image_name(), {} if frame is None else {"repetition": frame}
            )
            for frame in frames
        ]
    )
    if stack.ndim != 3:
        return

    def _mean(arr, sel):
        vals = np.asarray(arr, float)[sel]
        vals = vals[np.isfinite(vals)]
        return _round(float(np.mean(vals)), 4) if vals.size else None

    if "diffusionbvalues" in defs:
        from ..sequence.diffusion_epi import (
            diffusion_schedule_from_definitions,
            fit_adc,
            fit_dti,
        )
        from ..ui.diffusion_perfusion_analysis import fit_ivim

        b_values, directions = diffusion_schedule_from_definitions(defs)
        if stack.shape[0] != b_values.size:
            return
        unique_b = np.unique(np.round(b_values, 3))
        if unique_b.size < 2:
            return
        zero_b = np.isclose(b_values, b_values.min())
        s0 = np.abs(stack[zero_b]).mean(axis=0)
        sig_mask = s0 > 0.1 * float(np.max(s0)) if s0.size else np.zeros_like(s0, bool)
        adc, _ = fit_adc(stack, b_values, mask=sig_mask)
        diff_report: Dict[str, Any] = {
            "b_values_s_per_mm2": [float(v) for v in unique_b],
            "roi_adc_e3_mm2_s": _mean(adc * 1e3, mask & sig_mask),
        }
        plot_maps: Dict[str, Tuple[np.ndarray, str]] = {
            "ADC (10⁻³ mm²/s)": (adc * 1e3, "viridis")
        }
        dw = b_values > b_values.min()
        unique_dirs = np.unique(np.round(directions[dw], 6), axis=0)
        if unique_dirs.shape[0] >= 6:
            dti = fit_dti(stack, b_values, directions, mask=sig_mask)
            diff_report["roi_md_e3_mm2_s"] = _mean(
                dti.mean_diffusivity_mm2_s * 1e3, mask & sig_mask
            )
            diff_report["roi_fa"] = _mean(dti.fractional_anisotropy, mask & sig_mask)
            diff_report["roi_eigenvalues_e3_mm2_s"] = [
                _mean(dti.eigenvalues_mm2_s[..., i] * 1e3, mask & sig_mask)
                for i in range(3)
            ]
            plot_maps["FA"] = (dti.fractional_anisotropy, "magma")
        low_b = unique_b[(unique_b > unique_b.min()) & (unique_b < 200.0)]
        high_b = unique_b[unique_b >= 200.0]
        if unique_b.size >= 4 and low_b.size >= 1 and high_b.size >= 2:
            d_ivim, f_ivim, dstar = fit_ivim(stack, b_values, mask=sig_mask)
            diff_report["roi_ivim_d_e3_mm2_s"] = _mean(d_ivim * 1e3, mask & sig_mask)
            diff_report["roi_ivim_f_percent"] = _mean(f_ivim * 100.0, mask & sig_mask)
            diff_report["roi_ivim_dstar_e3_mm2_s"] = _mean(dstar * 1e3, mask & sig_mask)
        report["diffusion"] = diff_report
        plot["parametric_maps"] = plot_maps
        return

    if "aslimagetypes" in defs:
        from ..sequence.asl import (
            asl_difference,
            asl_image_types_from_definitions,
            fair_perfusion_ml_100g_min,
        )

        types = asl_image_types_from_definitions(defs)
        if stack.shape[0] != len(types):
            return
        diff = asl_difference(stack, types)
        ti_s = float(defs.get("inversiontime", np.nan))
        asl_report: Dict[str, Any] = {
            "inversion_time_s": ti_s if np.isfinite(ti_s) else None,
            "roi_delta_m": _mean(diff.delta_m, mask),
        }
        plot_maps = {"ΔM": (diff.delta_m, "viridis")}
        if diff.relative is not None:
            m0 = np.abs(diff.m0)
            sig_mask = (
                m0 > 0.1 * float(np.max(m0)) if m0.size else np.zeros_like(m0, bool)
            )
            rel = np.where(sig_mask, diff.relative, np.nan)
            asl_report["roi_delta_m_over_m0_percent"] = _mean(
                rel * 100.0, mask & sig_mask
            )
            plot_maps = {"ΔM/M0 (%)": (rel * 100.0, "viridis")}
            if np.isfinite(ti_s):
                perf = np.where(
                    sig_mask,
                    fair_perfusion_ml_100g_min(rel, inversion_time_s=ti_s),
                    np.nan,
                )
                asl_report["roi_perfusion_ml_100g_min"] = _mean(perf, mask & sig_mask)
                plot_maps["Perfusion (ml/100g/min)"] = (perf, "magma")
        report["asl"] = asl_report
        plot["parametric_maps"] = plot_maps


def _snr_estimate(layout, phantom, mask, mean_image) -> Dict[str, Any]:
    support = _object_support(phantom, phantom_regions(phantom))
    if support is None:
        return {"note": "no object outline to find background voxels"}
    try:
        grid = layout.grid(phantom)
        coverage = layout.coverage(grid, phantom, _volume_sampler(phantom, support))
    except ValueError as error:
        return {"note": str(error)}
    background = (coverage == 0.0) & ~mask
    if int(background.sum()) < MIN_BACKGROUND_VOXELS:
        return {"note": "too few voxels outside the object to measure the noise"}
    sigma = float(np.asarray(mean_image)[background].mean()) / RAYLEIGH_MEAN_PER_SIGMA
    return {
        "noise_sigma": sigma,
        "background_voxels": int(background.sum()),
        "method": "Rayleigh mean of |image| outside the object",
    }


def _analyze_csi(layout, mask, frames, times, pools, pool_data, report, plot):
    model = layout.model
    axis = simulation._ppm_axis(model.dataset)
    spectra = []
    pool_spectra = []
    for frame in frames:
        sel = {} if frame is None else {"repetition": frame}
        data = layout.array(layout.image_name(), sel, coil_mode="sum")
        spectra.append(np.abs(data[mask].sum(axis=0)))
        if pool_data:
            pool_spectra.append(
                [
                    np.abs(
                        layout.array(
                            layout.image_name(pool=True),
                            sel,
                            pool_index=index,
                            coil_mode="sum",
                        )[mask].sum(axis=0)
                    )
                    for index in range(len(pools))
                ]
            )
    spectra = np.asarray(spectra)
    plot["reference"] = np.abs(
        np.asarray(
            layout.array(
                layout.image_name(),
                {} if frames[0] is None else {"repetition": frames[0]},
                coil_mode="sum",
            )
        )
    ).sum(axis=-1)
    plot["spectrum"] = (axis, spectra.sum(axis=0))
    report["measure"] = "|sum of the complex ROI spectra| at each pool's peak"
    if not pool_data:
        best = int(np.argmax(spectra.sum(axis=0)))
        report["peak"] = {
            "ppm": None if axis is None else round(float(axis[best]), 3),
            "height": _round(spectra.sum(axis=0)[best]),
        }
        return
    pool_spectra = np.asarray(pool_spectra)
    bins = pool_spectra.sum(axis=0).argmax(axis=-1)
    plot["pool_spectra"] = {
        _short_pool(name): pool_spectra[:, index].sum(axis=0)
        for index, name in enumerate(pools)
    }
    series = []
    for index, name in enumerate(pools):
        heights = spectra[:, bins[index]]
        if len(frames) > 1:
            item = _series_metrics(times, heights, _short_pool(name))
        else:
            item = {"name": _short_pool(name), "peak": _round(heights[0])}
        if axis is not None:
            item["ppm"] = round(float(axis[bins[index]]), 3)
        series.append(item)
    _ratios(series)
    report["series"] = series
    plot["series"] = series if len(frames) > 1 else []


# --------------------------------------------------------------------------
# Pictures
# --------------------------------------------------------------------------


def _pyplot():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    return plt


def _png(fig) -> bytes:
    buffer = io.BytesIO()
    fig.savefig(buffer, format="png", dpi=110, bbox_inches="tight")
    _pyplot().close(fig)
    return buffer.getvalue()


def render_analysis_png(report, plot, title: str = "") -> bytes:
    plt = _pyplot()
    reference = np.asarray(plot.get("reference"), float)
    mask = np.asarray(plot["mask"])
    parametric = plot.get("parametric_maps") or {}
    if parametric:
        names = list(parametric)
        fig, axes = plt.subplots(
            1, len(names), figsize=(4.8 * len(names), 4.2), squeeze=False
        )
        for ax, map_name in zip(axes[0], names):
            arr, cmap = parametric[map_name]
            im = ax.imshow(arr, cmap=cmap, origin="lower", interpolation="nearest")
            if mask.any() and not mask.all() and mask.shape == arr.shape:
                ax.contour(
                    mask.astype(float), levels=[0.5], colors=ROI_COLOUR, linewidths=1.2
                )
            ax.set_title(map_name, fontsize=9)
            ax.set_xticks([])
            ax.set_yticks([])
            fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        fig.suptitle(title, fontsize=10)
        fig.tight_layout()
        return _png(fig)
    if reference.size <= 1:
        fig, ax_plot = plt.subplots(1, 1, figsize=(6.5, 4.2))
        ax_image = None
    else:
        fig, (ax_image, ax_plot) = plt.subplots(1, 2, figsize=(11, 4.2))
    if ax_image is not None and reference.ndim == 3:
        # Scanner (x, y, z) volume: the z section with most ROI voxels.
        z = int(np.argmax(mask.sum(axis=(0, 1))))
        reference, mask = reference[:, :, z].T, mask[:, :, z].T
        ax_image.set_title(f"z section {z}, ROI in magenta", fontsize=9)
    elif ax_image is not None:
        ax_image.set_title("summed |image|, ROI in magenta", fontsize=9)
    if ax_image is not None:
        ax_image.imshow(reference, cmap="gray", origin="lower", interpolation="nearest")
        if mask.any() and not mask.all():
            ax_image.contour(
                mask.astype(float), levels=[0.5], colors=ROI_COLOUR, linewidths=1.2
            )
        ax_image.set_xticks([])
        ax_image.set_yticks([])
    series = plot.get("series") or []
    colours = simulation._COLOURS
    if series:
        for index, item in enumerate(series):
            points = item["course"]
            x = [p.get("t_s", p.get("frame")) for p in points]
            ax_plot.plot(
                x,
                [p["value"] for p in points],
                "o-",
                ms=3,
                color=colours[index % len(colours)],
                label=item["name"],
            )
        ax_plot.set_xlabel("time (s)")
        ax_plot.set_ylabel("ROI signal (a.u.)")
        ax_plot.legend(fontsize=7)
        ax_plot.set_title("ROI time course", fontsize=9)
    elif "spectrum" in plot:
        axis, total = plot["spectrum"]
        x = axis if axis is not None else np.arange(total.size)
        order = np.argsort(x)
        ax_plot.plot(x[order], total[order], color="black", lw=1.2, label="total")
        for index, (name, spectrum) in enumerate(
            (plot.get("pool_spectra") or {}).items()
        ):
            ax_plot.plot(
                x[order],
                spectrum[order],
                lw=0.9,
                color=colours[index % len(colours)],
                label=name,
            )
        if axis is not None:
            ax_plot.invert_xaxis()
            ax_plot.set_xlabel("chemical shift (ppm)")
        ax_plot.set_ylabel("|spectrum| (a.u.)")
        ax_plot.set_title("ROI spectrum", fontsize=9)
        ax_plot.legend(fontsize=7)
    else:
        values = [
            item.get("mean", 0.0) for item in report.get("pool_contributions") or []
        ]
        names = [item["name"] for item in report.get("pool_contributions") or []]
        if not values and "image" in report:
            values, names = [report["image"]["mean"]], ["image"]
        ax_plot.bar(names, values, color=colours[: len(values)])
        ax_plot.set_ylabel("ROI mean |image| (a.u.)")
        ax_plot.set_title("ROI signal", fontsize=9)
    fig.suptitle(title, fontsize=10)
    fig.tight_layout()
    return _png(fig)


# --------------------------------------------------------------------------
# Parameter sweeps
# --------------------------------------------------------------------------

_SEGMENT = re.compile(r"([^.\[\]]+)|\[(\d+)\]")


def _path_segments(path: str) -> List[Any]:
    segments: List[Any] = []
    position = 0
    text = str(path).strip()
    while position < len(text):
        if text[position] == ".":
            position += 1
            continue
        match = _SEGMENT.match(text, position)
        if match is None:
            raise ValueError(f"cannot read the parameter path {path!r}")
        name, index = match.groups()
        if index is not None:
            segments.append(int(index))
        elif name.isdigit():
            segments.append(int(name))
        else:
            segments.append(name)
        position = match.end()
    return segments


def set_design_value(design: Mapping[str, Any], path: Sequence[Any], value):
    """Copy of ``design`` with ``value`` at a key/index path."""
    if not path:
        raise ValueError("the parameter path names no field")
    result = copy.deepcopy(dict(design))
    node: Any = result
    for depth, key in enumerate(path[:-1]):
        if isinstance(key, int):
            if not isinstance(node, list) or not 0 <= key < len(node):
                raise ValueError(f"index {key} does not exist at {path[:depth]}")
            node = node[key]
        else:
            if not isinstance(node, dict):
                raise ValueError(f"{path[:depth]} is not an object")
            node = node.setdefault(key, {}) if key == "parameters" else node.get(key)
            if node is None:
                raise ValueError(f"{'.'.join(map(str, path[: depth + 1]))} is unset")
    last = path[-1]
    if isinstance(last, int):
        if not isinstance(node, list) or not 0 <= last < len(node):
            raise ValueError(f"index {last} does not exist")
        node[last] = value
    else:
        if not isinstance(node, dict):
            raise ValueError("the parameter's parent is not an object")
        node[last] = value
    return result


def sweep_designs(parameter: str, phantom_source, sequence_source, values):
    """The (phantom, sequence) sources of each sweep value."""
    segments = _path_segments(parameter)
    if not segments or segments[0] not in {"phantom", "sequence"}:
        raise ValueError(
            'parameter starts with "phantom." or "sequence.", e.g. '
            '"sequence.parameters.flip_angle_deg"'
        )
    target = segments[0]
    base = phantom_source if target == "phantom" else sequence_source
    if not isinstance(base, Mapping):
        raise ValueError(
            f"to sweep a {target} parameter give the {target} as a design "
            f"(load_{target} returns the design of a file)"
        )
    values = list(values)
    if not 1 <= len(values) <= MAX_SWEEP_VALUES:
        raise ValueError(f"give 1 to {MAX_SWEEP_VALUES} values")
    pairs = []
    for value in values:
        changed = set_design_value(base, segments[1:], value)
        pairs.append(
            (changed, sequence_source)
            if target == "phantom"
            else (phantom_source, changed)
        )
    return pairs


def _row_metrics(report: Mapping[str, Any]) -> Dict[str, Any]:
    metrics: Dict[str, Any] = {}
    for item in report.get("series") or []:
        for key, value in item.items():
            if key in {"name", "course", "frames"}:
                continue
            metrics[f"{item['name']}.{key}"] = value
    if "image" in report:
        metrics.update({f"image.{k}": v for k, v in report["image"].items()})
    for item in report.get("pool_contributions") or []:
        if "mean" in item:
            metrics[f"{item['name']}.pool_mean"] = item["mean"]
    return metrics


def render_sweep_png(summary: Mapping[str, Any]) -> Optional[bytes]:
    rows = [row for row in summary["rows"] if "metrics" in row]
    if not rows:
        return None
    numeric = all(isinstance(row["value"], (int, float)) for row in rows)
    keys = list(dict.fromkeys(k for row in rows for k in row["metrics"]))
    groups: Dict[str, List[str]] = {}
    used = set()
    for label, suffixes in (
        ("AUC", (".auc",)),
        ("peak", (".peak",)),
        ("mean |image|", ("image.mean", ".pool_mean")),
    ):
        chosen = [k for k in keys if k.endswith(suffixes) and k not in used]
        if chosen:
            groups[label] = chosen
            used.update(chosen)
    groups = dict(list(groups.items())[:2]) or {"metric": keys[:6]}
    plt = _pyplot()
    fig, axes = plt.subplots(1, len(groups), figsize=(5.5 * len(groups), 4))
    axes = np.atleast_1d(axes)
    x = [row["value"] if numeric else str(row["value"]) for row in rows]
    for ax, (label, chosen) in zip(axes, groups.items()):
        for index, key in enumerate(chosen):
            ax.plot(
                x,
                [row["metrics"].get(key, np.nan) for row in rows],
                "o-",
                color=simulation._COLOURS[index % len(simulation._COLOURS)],
                label=(
                    key.rsplit(".", 1)[0]
                    if key.endswith(".pool_mean") or not key.startswith("image.")
                    else "total"
                ),
            )
        ax.set_xlabel(summary["parameter"])
        ax.set_ylabel(f"ROI {label}")
        ax.legend(fontsize=7)
    roi = summary.get("roi") or {}
    where = (
        ", ".join(f"{k} {v}" for k, v in roi.items() if k != "min_coverage")
        or "whole image"
    )
    fig.suptitle(f"{summary['parameter']} sweep, ROI: {where}", fontsize=10)
    fig.tight_layout()
    return _png(fig)


def start_sweep(
    pairs,
    parameter: str,
    values,
    output_path: Path,
    *,
    roi=None,
    slice_index: int = 0,
    options: Mapping[str, Any],
    save_results: bool = False,
    first_study=None,
    estimate_s: Optional[float] = None,
):
    """Simulate every (phantom, sequence) pair in a background job."""
    count = len(pairs)

    def work(job) -> Dict[str, Any]:
        rows: List[Dict[str, Any]] = []
        warnings: Dict[str, List[Any]] = {}
        job.total = 1000 * count
        for index, (value, sources) in enumerate(zip(values, pairs)):
            if job.cancel.is_set():
                break
            job.done = 1000 * index
            job.message = f"{parameter} = {value} ({index + 1}/{count})"
            row: Dict[str, Any] = {"value": value}
            rows.append(row)
            try:
                study = (
                    first_study
                    if index == 0 and first_study is not None
                    else simulation.build_study(*sources)
                )
                check = simulation._check_built(study, options["simulation_timestep_s"])
                if not check["ok"]:
                    row["errors"] = check["errors"]
                    continue
                for warning in check["warnings"]:
                    warnings.setdefault(warning["message"], []).append(value)

                def progress(done, total, index=index):
                    if total:
                        job.done = int(1000 * (index + done / total))

                result, notes = simulation.simulate_built(
                    study, options, progress=progress, cancel=job.cancel.is_set
                )
                if job.cancel.is_set():
                    break
                if notes:
                    row["notes"] = notes
                dataset = result.to_xarray()
                report, _ = analyze_dataset(dataset, study.phantom, roi, slice_index)
                row["metrics"] = _row_metrics(report)
                if "matched_regions" in report["roi"]:
                    row["roi_voxels"] = report["roi"]["voxels"]
                if save_results:
                    path = output_path.with_name(
                        f"{output_path.name[: -len('.sweep.json')]}_{index:02d}.nc"
                    )
                    simulation.save_result(
                        result, study, path, options, {"sweep_value": value}
                    )
                    row["result_path"] = str(path)
            except simulation.StudyError as error:
                row["errors"] = error.errors
            except ValueError as error:
                row["errors"] = [{"path": parameter, "message": str(error)}]
        summary = {
            "parameter": parameter,
            "values": list(values),
            "roi": roi,
            "rows": rows,
        }
        if warnings:
            summary["warnings"] = [
                {"message": message, "values": "all" if len(at) == count else at}
                for message, at in warnings.items()
            ]
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(
            json.dumps(sequences._json_ready(summary), indent=1), encoding="utf-8"
        )
        png = render_sweep_png(summary)
        if png is not None:
            job.png_path = output_path.with_name(
                output_path.name[: -len(".sweep.json")] + ".sweep.png"
            )
            job.png_path.write_bytes(png)
        return summary

    return simulation.launch_job(output_path, work, kind="sweep", estimate_s=estimate_s)


# --------------------------------------------------------------------------
# Point-spread function and slice profile
# --------------------------------------------------------------------------


def _mm(value) -> Optional[float]:
    value = float(value)
    return round(value * 1e3, 4) if np.isfinite(value) else None


def psf_report(psf, profile=None, profile_message: str = "") -> Dict[str, Any]:
    report: Dict[str, Any] = {
        "layout": psf.kind,
        "frame": psf.frame,
        "frames": list(psf.frame_labels),
        "roles": list(psf.roles),
        "voxel_size_mm": [_mm(v) for v in psf.voxel_size_m],
        "peak_efficiency": _round(psf.peak_efficiency, 4),
        "voxel_energy_fraction": _round(psf.voxel_energy_fraction, 4),
        "ideal_voxel_energy_fraction": _round(psf.ideal_voxel_energy_fraction, 4),
        "axes": {
            role: {
                "fwhm_mm": _mm(m.fwhm_m),
                "fwhm_voxels": _round(m.fwhm_voxels, 3),
                "ideal_fwhm_mm": _mm(m.ideal_fwhm_m),
                "broadening": _round(m.broadening, 3),
                "peak_offset_mm": _mm(m.peak_offset_m),
                "peak_offset_voxels": _round(m.peak_offset_voxels, 3),
                "peak_sidelobe_ratio": _round(m.peak_sidelobe_ratio, 4),
                "ideal_peak_sidelobe_ratio": _round(m.ideal_peak_sidelobe_ratio, 4),
            }
            for role, m in psf.axis_metrics.items()
        },
        "notes": [
            "broadening = FWHM / FWHM of flat k-space weighting (1 = no "
            "blurring from T2/T2*/HP decay over k-space)",
            "peak_efficiency = PSF peak / ideal peak; voxel_energy_fraction = "
            "PSF energy inside the source voxel",
        ],
    }
    spectral = psf.spectral_metrics
    if spectral is not None:
        report["spectral"] = {
            "resolution_hz": _round(spectral.resolution_hz, 4),
            "fwhm_hz": _round(spectral.fwhm_hz, 4),
            "ideal_fwhm_hz": _round(spectral.ideal_fwhm_hz, 4),
            "broadening": _round(spectral.broadening, 3),
            "peak_offset_hz": _round(spectral.peak_offset_hz, 4),
        }
    if profile is not None:
        report["slice_profile"] = [
            {
                "frame": label,
                "slice": int(slice_index),
                "nominal_thickness_mm": (
                    None
                    if m.nominal_thickness_m is None
                    else _mm(m.nominal_thickness_m)
                ),
                "fwhm_mm": _mm(m.fwhm_m),
                "thickness_ratio": _round(m.thickness_ratio, 3),
                "centre_mm": _mm(m.centre_m),
                "nominal_centre_mm": _mm(m.nominal_centre_m),
                "out_of_slice_fraction": _round(m.out_of_slice_fraction, 4),
            }
            for label, slice_index, m in zip(
                profile.frame_labels, profile.slice_indices, profile.metrics
            )
        ]
        report["slice_normal_xyz"] = [round(float(v), 4) for v in profile.normal_xyz]
    elif profile_message:
        report["slice_profile_note"] = profile_message
    return report


def render_psf_png(psf, profile=None, title: str = "") -> bytes:
    plt = _pyplot()
    panels = len(psf.profiles) + (1 if profile is not None else 0)
    panels += 1 if psf.spectral_profile is not None else 0
    fig, axes = plt.subplots(1, panels, figsize=(4.2 * panels, 3.6))
    axes = list(np.atleast_1d(axes))
    for ax, (role, (line, values, ideal)) in zip(axes, psf.profiles.items()):
        scale = max(float(np.abs(ideal).max()), 1e-30)
        ax.plot(line * 1e3, np.abs(values) / scale, color="black", lw=1.2, label="PSF")
        ax.plot(
            line * 1e3,
            np.abs(ideal) / scale,
            "--",
            color="#888888",
            lw=1,
            label="ideal",
        )
        metric = psf.axis_metrics[role]
        ax.set_title(
            f"{role}: FWHM {metric.fwhm_m * 1e3:.2f} mm " f"(×{metric.broadening:.2f})",
            fontsize=9,
        )
        ax.set_xlabel("offset from source (mm)")
        ax.set_ylabel("|PSF| / ideal peak")
        ax.legend(fontsize=7)
    used = len(psf.profiles)
    if psf.spectral_profile is not None:
        ax = axes[used]
        offsets, line, ideal = psf.spectral_profile
        scale = max(float(np.abs(ideal).max()), 1e-30)
        ax.plot(offsets, np.abs(line) / scale, color="black", lw=1.2, label="line")
        ax.plot(offsets, np.abs(ideal) / scale, "--", color="#888888", label="ideal")
        ax.set_xlabel("frequency offset (Hz)")
        ax.set_title("spectral line", fontsize=9)
        ax.legend(fontsize=7)
        used += 1
    if profile is not None:
        ax = axes[used]
        for index, label in enumerate(profile.frame_labels):
            values = np.abs(profile.profiles[index])
            ax.plot(
                profile.positions_m * 1e3,
                values / max(float(np.abs(profile.profiles).max()), 1e-30),
                color=simulation._COLOURS[index % len(simulation._COLOURS)],
                label=str(label),
            )
        thickness = profile.metrics[0].nominal_thickness_m if profile.metrics else None
        if thickness:
            for metric in profile.metrics[:1]:
                centre = metric.nominal_centre_m * 1e3
                ax.axvspan(
                    centre - thickness * 5e2,
                    centre + thickness * 5e2,
                    color="#dddddd",
                    zorder=0,
                )
        ax.set_xlabel("position along slice normal (mm)")
        ax.set_title("slice profile", fontsize=9)
        if len(profile.frame_labels) <= 6:
            ax.legend(fontsize=7)
    fig.suptitle(title, fontsize=10)
    fig.tight_layout()
    return _png(fig)


def start_point_spread(
    program,
    source,
    output_path: Path,
    *,
    frame: int = 0,
    slice_profile: bool = True,
    simulation_timestep_s: float = simulation.DEFAULT_TIMESTEP_S,
    title: str = "",
):
    """Point-source PSF (and slice profile) of ``program`` as a job."""
    from ..sequence import psf as psf_module

    def work(job) -> Dict[str, Any]:
        options = dict(
            simulation_timestep_s=simulation_timestep_s,
            cancel_callback=job.cancel.is_set,
        )
        job.message = "simulating the point source"
        started = time.perf_counter()
        result = psf_module.simulate_point_sources(program, (source,), **options)
        psf = psf_module.psf_from_result(result, source, frame=frame)
        profile, message = None, ""
        if not slice_profile:
            message = "not requested"
        elif len(psf.roles) == 3:
            message = "3D acquisitions encode the partition direction (see axes)"
        elif job.cancel.is_set():
            return {}
        else:
            job.message = "sweeping the source through the slice"

            def progress(done, total):
                job.done, job.total = int(done), int(total)

            try:
                profile = psf_module.estimate_slice_profile(
                    program, source, progress_callback=progress, **options
                )
            except ValueError as error:
                message = str(error)
        report = psf_report(psf, profile, message)
        report["source"] = {
            "position_mm": [_mm(v) for v in source.position_m],
            "t1_s": source.t1_s,
            "t2_s": source.t2_s,
            "t2_star_s": source.t2_star_s,
            "off_resonance_hz": source.off_resonance_hz,
            "equilibrium_mz": source.equilibrium_mz,
        }
        report["runtime_s"] = round(time.perf_counter() - started, 2)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(
            json.dumps(sequences._json_ready(report), indent=1), encoding="utf-8"
        )
        job.png_path = output_path.with_name(
            output_path.name[: -len(".psf.json")] + ".psf.png"
        )
        job.png_path.write_bytes(render_psf_png(psf, profile, title))
        return report

    return simulation.launch_job(output_path, work, kind="point_spread")
