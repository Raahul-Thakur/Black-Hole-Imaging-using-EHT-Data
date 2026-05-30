"""
Black Hole Imaging (EHT-style) using eht-imaging (ehtim)

What this script does:
- Loads EHT uvfits data (Obsdata)
- Builds a Gaussian prior image (tighter, ring-appropriate)
- Runs a 3-stage RML pipeline with self-calibration between stages
- Stage 1 uses complex visibilities + gs-only (no TV) to bootstrap safely
- Stages 2-3 use amp + cphase + logcamp (calibration-robust)
- Avoids TV in all stages for ehtim 1.2.x because its TV gradient can still
  produce NaNs after bootstrapping on this dataset
- Saves output image to FITS + PNG with validation plots

Root cause of ABNORMAL/J:nan:
  The TV regularizer gradient is:
      (2*im - im_l1 - im_l2) / sqrt((im - im_l1)^2 + (im - im_l2)^2 + eps)
  When neighboring pixels are identical (smooth Gaussian prior), the numerator
  AND denominator are both ~0, causing 0/0 = NaN regardless of any pixel floor.
  Fix: use stable regularizers ('gs' and 'l1w') in this script. The TV
  regularizer is intentionally avoided because ehtim 1.2.x still produced
  RuntimeWarning/J:nan on the M87 2018 data in later stages.

  We also use the ehtim Imager class directly (with norm_reg=True) instead of
  imager_func, which provides better numerical conditioning.
"""

from __future__ import annotations

import argparse
import copy
import csv
import fnmatch
import importlib.metadata
import itertools
import json
import math
import platform
import shlex
import sys
import types
import tempfile
from contextlib import redirect_stderr, redirect_stdout
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Iterable, TextIO

VALID_REGULARIZERS = {
    "gs", "tv", "tvlog", "tv2", "tv2log",
    "l1w", "lA", "patch", "simple",
    "compact", "compact2", "rgauss",
}

CHISQ_DTYPES = ("amp", "cphase", "logcamp")

SWEEP_SUMMARY_COLUMNS = [
    "run_dir", "uvfits", "flux_jy", "prior_fwhm_uas", "fov_uas", "npix",
    "selfcal_mode", "reg_preset", "restart", "scientific_score",
    "orig_chi2_amp", "orig_chi2_cphase", "orig_chi2_logcamp",
    "final_chi2_amp", "final_chi2_cphase", "final_chi2_logcamp",
    "delta_chi2_amp_final_minus_orig", "delta_chi2_cphase_final_minus_orig",
    "delta_chi2_logcamp_final_minus_orig", "ring_diameter_uas",
    "ring_width_uas", "central_depression_ratio", "azimuthal_asymmetry",
    "centroid_offset_uas", "compact90_radius_uas", "clumpiness_score",
    "dynamic_range", "total_flux_jy", "peak_jy_per_pixel",
    "gain_amp_min", "gain_amp_median", "gain_amp_max", "gain_amp_p05",
    "gain_amp_p95", "n_extreme_gain_values", "gain_phase_std_deg",
    "amplitude_selfcal_used", "gaussian_orig_chi2_amp",
    "gaussian_orig_chi2_cphase", "gaussian_orig_chi2_logcamp",
    "ring_orig_chi2_amp", "ring_orig_chi2_cphase", "ring_orig_chi2_logcamp",
    "crescent_orig_chi2_amp", "crescent_orig_chi2_cphase",
    "crescent_orig_chi2_logcamp", "blurred_prior_orig_chi2_amp",
    "blurred_prior_orig_chi2_cphase", "blurred_prior_orig_chi2_logcamp",
    "beats_gaussian_closure", "beats_ring_closure", "beats_crescent_closure",
    "artifacts_ok", "required_plots_ok", "flags",
]

STABILITY_COLUMNS = [
    "group_type", "group_key", "flux_jy", "prior_fwhm_uas", "fov_uas",
    "npix", "selfcal_mode", "reg_preset", "n_runs", "n_uvfits",
    "n_restarts", "median_score", "median_orig_chi2_amp",
    "median_orig_chi2_cphase", "median_orig_chi2_logcamp",
    "median_ring_diameter_uas", "ring_diameter_std_uas",
    "median_central_depression_ratio", "median_azimuthal_asymmetry",
    "median_clumpiness_score", "centroid_scatter_uas",
    "morphology_stable", "closure_metrics_reasonable",
]


@dataclass
class StageConfig:
    name: str
    data_terms: dict[str, float]
    reg_terms: dict[str, float]
    maxit: int
    selfcal_after: bool = False


@dataclass
class StageResult:
    name: str
    success: bool
    objective: float | None = None
    data_terms: dict[str, float] = field(default_factory=dict)
    reg_terms: dict[str, float] = field(default_factory=dict)
    maxit: int = 0
    warnings: list[str] = field(default_factory=list)
    output_fits: str | None = None
    output_png: str | None = None


@dataclass
class SelfCalResult:
    label: str
    requested_mode: str
    applied_mode: str
    success: bool
    before: dict[str, float] = field(default_factory=dict)
    after: dict[str, float] = field(default_factory=dict)
    gain_summary: dict[str, float] = field(default_factory=dict)
    table_path: str | None = None
    warning: str | None = None


class Tee:
    def __init__(self, *streams: TextIO):
        self.streams = streams

    def write(self, text: str) -> int:
        for stream in self.streams:
            stream.write(text)
            stream.flush()
        return len(text)

    def flush(self) -> None:
        for stream in self.streams:
            stream.flush()


# ---------------------------------------------------------------------------
# Platform / import helpers
# ---------------------------------------------------------------------------

def json_safe(value: Any) -> Any:
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {str(k): json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(v) for v in value]
    try:
        import numpy as np
        if isinstance(value, np.generic):
            return value.item()
    except Exception:
        pass
    return value


def parse_weight_dict(text: str, *, label: str, allow_tv: bool = False) -> dict[str, float]:
    terms: dict[str, float] = {}
    if not text:
        return terms
    for item in text.split(","):
        item = item.strip()
        if not item:
            continue
        if "=" not in item:
            raise ValueError(f"{label} entry must look like name=value: {item}")
        name, value = item.split("=", 1)
        name = name.strip()
        if name in {"tv", "tvlog", "tv2", "tv2log"} and not allow_tv:
            raise ValueError(
                f"{label} contains {name}, but TV regularizers are disabled by default. "
                "Pass --allow_tv if you intentionally want to test them."
            )
        terms[name] = float(value)
    return terms


def parse_float_list(text: str) -> list[float]:
    return [float(item.strip()) for item in text.split(",") if item.strip()]


def parse_int_list(text: str) -> list[int]:
    return [int(item.strip()) for item in text.split(",") if item.strip()]


def apply_regularization_preset(args: argparse.Namespace) -> None:
    if args.reg_preset == "current":
        return
    if args.reg_preset == "smooth":
        args.stage2_reg = "gs=0.3,l1w=0.003"
        args.stage3_reg = "gs=0.1,l1w=0.001"
    elif args.reg_preset == "very_smooth":
        args.stage2_reg = "gs=0.5,l1w=0.001"
        args.stage3_reg = "gs=0.2"
    elif args.reg_preset == "no_sparse":
        args.stage2_reg = "gs=0.2"
        args.stage3_reg = "gs=0.08"
    else:
        raise ValueError(f"Unknown regularization preset: {args.reg_preset}")


def scientific_score(row: dict[str, Any]) -> float:
    """Lower is better; rough triage score, not a scientific statistic."""
    amp = safe_float(row.get("chi2_amp", row.get("orig_chi2_amp", float("nan"))))
    cphase = safe_float(row.get("chi2_cphase", row.get("orig_chi2_cphase", float("nan"))))
    logcamp = safe_float(row.get("chi2_logcamp", row.get("orig_chi2_logcamp", float("nan"))))
    diameter = safe_float(row.get("estimated_ring_diameter_uas", row.get("ring_diameter_uas", float("nan"))))
    ring_width = safe_float(row.get("ring_width_uas", float("nan")))
    depression = safe_float(row.get("central_depression_ratio", float("nan")))
    asymmetry = safe_float(row.get("azimuthal_asymmetry", float("nan")))
    clumpiness = safe_float(row.get("clumpiness_score", float("nan")))
    compact = safe_float(row.get("compact90_radius_uas", float("nan")))
    final_amp = safe_float(row.get("final_chi2_amp", amp))
    delta_amp = safe_float(row.get("delta_chi2_amp_final_minus_orig", 0.0))
    delta_cphase = safe_float(row.get("delta_chi2_cphase_final_minus_orig", 0.0))
    delta_logcamp = safe_float(row.get("delta_chi2_logcamp_final_minus_orig", 0.0))
    gain_max = safe_float(row.get("gain_amp_max", 1.0))
    gain_min = safe_float(row.get("gain_amp_min", 1.0))
    extreme_gains = safe_float(row.get("n_extreme_gain_values", 0.0))
    if not all(np_isfinite(v) for v in (amp, cphase, logcamp, diameter)):
        return float("inf")
    score = 0.0
    score += 1.50 * abs(cphase - 1.0)
    score += 1.50 * abs(logcamp - 1.0)
    score += 0.45 * max(0.0, amp - 2.0)
    score += 0.12 * abs(diameter - 40.0)
    score += 0.08 * max(0.0, final_amp - 2.0)
    if np_isfinite(delta_amp):
        score += 0.12 * max(0.0, -delta_amp)
    if np_isfinite(delta_cphase):
        score += 0.25 * abs(delta_cphase)
    if np_isfinite(delta_logcamp):
        score += 0.25 * abs(delta_logcamp)
    if np_isfinite(ring_width):
        score += 0.04 * max(0.0, ring_width - 24.0)
    if np_isfinite(depression):
        score += 0.75 * max(0.0, depression - 0.75)
    if np_isfinite(asymmetry):
        score += 0.30 * max(0.0, asymmetry - 1.8)
    if np_isfinite(clumpiness):
        score += 0.75 * max(0.0, clumpiness - 0.45)
    if np_isfinite(compact):
        score += 0.015 * max(0.0, compact - 45.0)
    if np_isfinite(gain_max):
        score += 0.65 * max(0.0, gain_max - 2.0)
    if np_isfinite(gain_min):
        score += 0.65 * max(0.0, 0.5 - gain_min)
    if np_isfinite(extreme_gains):
        score += 0.15 * extreme_gains
    return score


def morphology_flags(row: dict[str, Any]) -> list[str]:
    flags: list[str] = []
    diameter = safe_float(row.get("ring_diameter_uas", "nan"))
    compact = safe_float(row.get("compact90_radius_uas", "nan"))
    depression = safe_float(row.get("central_depression_ratio", "nan"))
    clumpiness = safe_float(row.get("clumpiness_score", "nan"))
    amp = safe_float(row.get("orig_chi2_amp", "nan"))
    cphase = safe_float(row.get("orig_chi2_cphase", "nan"))
    logcamp = safe_float(row.get("orig_chi2_logcamp", "nan"))
    gain_max = safe_float(row.get("gain_amp_max", "nan"))
    if np_isfinite(diameter) and not (30.0 <= diameter <= 55.0):
        flags.append("ring diameter outside broad M87-scale range")
    if np_isfinite(compact) and compact > 55.0:
        flags.append("flux is spatially spread/clumpy")
    if np_isfinite(depression) and depression > 0.75:
        flags.append("weak central depression")
    if np_isfinite(clumpiness) and clumpiness > 0.5:
        flags.append("image is clumpy")
    if np_isfinite(amp) and amp > 3.0:
        flags.append("poor original-data amplitude fit")
    if np_isfinite(cphase) and cphase > 2.0:
        flags.append("weak closure phase fit")
    if np_isfinite(logcamp) and logcamp > 2.0:
        flags.append("weak log closure amplitude fit")
    if np_isfinite(gain_max) and gain_max > 2.0:
        flags.append("large amplitude self-cal gain")
    if str(row.get("required_plots_ok", "")).lower() == "false":
        flags.append("required validation plots failed verification")
    if str(row.get("artifacts_ok", "")).lower() == "false":
        flags.append("core artifacts failed verification")
    return flags


def safe_float(value: Any) -> float:
    try:
        return float(value)
    except Exception:
        return float("nan")


def np_isfinite(value: float) -> bool:
    try:
        import numpy as np
        return bool(np.isfinite(value))
    except Exception:
        return value == value and value not in (float("inf"), float("-inf"))


def make_run_dir(base_outdir: Path, tag: str, args: argparse.Namespace) -> Path:
    if args.no_run_subdir:
        base_outdir.mkdir(parents=True, exist_ok=True)
        return base_outdir
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    # Keep run folder names short for Windows path-length reliability.
    safe_tag = "".join(c if c.isalnum() or c in "-_." else "_" for c in tag)[:24]
    run_name = (
        f"{stamp}_{safe_tag}_flux{args.flux_jy:g}_npix{args.npix}"
        f"_fov{args.fov_uas:g}_prior{args.prior_fwhm_uas:g}"
    )
    run_dir = base_outdir / run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    return run_dir


def short_tag(tag: str, limit: int = 28) -> str:
    return "".join(c if c.isalnum() or c in "-_." else "_" for c in tag)[:limit]


def save_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(json_safe(payload), indent=2), encoding="utf-8")


def chisq_summary(obs: Any, im: Any) -> dict[str, float]:
    out: dict[str, float] = {}
    for dtype in CHISQ_DTYPES:
        try:
            out[dtype] = float(obs.chisq(im, dtype=dtype, ttype="direct"))
        except Exception:
            out[dtype] = float("nan")
    return out


def format_chisq(metrics: dict[str, float]) -> str:
    return (
        f"amp={metrics.get('amp', float('nan')):.4g}, "
        f"cphase={metrics.get('cphase', float('nan')):.4g}, "
        f"logcamp={metrics.get('logcamp', float('nan')):.4g}"
    )

def install_resource_shim_for_windows() -> None:
    if platform.system() != "Windows" or "resource" in sys.modules:
        return
    resource_shim = types.ModuleType("resource")
    resource_shim.RUSAGE_SELF = 0

    def getrusage(_who: int) -> tuple[int, ...]:
        return (0,) * 16

    resource_shim.getrusage = getrusage  # type: ignore[attr-defined]
    sys.modules["resource"] = resource_shim


def local_venv_python() -> Path:
    if platform.system() == "Windows":
        return Path("venv") / "Scripts" / "python.exe"
    return Path("venv") / "bin" / "python"


def is_local_venv_active() -> bool:
    venv_python = local_venv_python()
    if not venv_python.exists():
        return False
    try:
        return venv_python.resolve() == Path(sys.executable).resolve()
    except Exception:
        return False


def environment_hint() -> str:
    venv_python = local_venv_python()
    hint = [f"Python executable: {sys.executable}"]
    if venv_python.exists():
        hint.append(f"Local venv Python: {venv_python}")
        if not is_local_venv_active():
            hint.append(
                "A local venv exists but is not the active interpreter. Try:\n"
                f"  .\\{venv_python} eht_m87_imaging.py --preflight"
            )
    return "\n".join(hint)


def import_ehtim(*, require_project_venv: bool = False):
    print(environment_hint())
    if require_project_venv and local_venv_python().exists() and not is_local_venv_active():
        raise RuntimeError(
            "Refusing to run because --require_project_venv was set and the local venv is not active.\n"
            f"{environment_hint()}"
        )
    install_resource_shim_for_windows()
    try:
        print("Importing ehtim/scipy dependencies; first import may take a moment ...")
        import ehtim as eh  # type: ignore
    except ImportError as e:
        if e.name and e.name != "ehtim":
            raise ImportError(f"Dependency import failed: {e.name}.") from e
        raise ImportError(
            "Missing: ehtim\n"
            f"{environment_hint()}\n"
            "Install in the active environment:\n"
            "  python -m pip install ehtim numpy scipy matplotlib\n"
        ) from e
    return eh


def verify_python_dependencies(require_project_venv: bool = False) -> dict[str, str]:
    versions: dict[str, str] = {}
    for module_name in ("numpy", "scipy", "matplotlib", "astropy"):
        module = __import__(module_name)
        versions[module_name] = getattr(module, "__version__", "unknown")
    eh = import_ehtim(require_project_venv=require_project_venv)
    versions["ehtim"] = getattr(eh, "__version__", importlib.metadata.version("ehtim"))
    return versions


# ---------------------------------------------------------------------------
# File selection
# ---------------------------------------------------------------------------

def uvfits_candidates(data_root: Path) -> list[Path]:
    if data_root.is_file():
        return [data_root]
    search_root = data_root / "uvfits" if (data_root / "uvfits").is_dir() else data_root
    return list(search_root.rglob("*.uvfits"))


def pick_uvfits(data_root: Path, pattern: str = "") -> Path:
    candidates = uvfits_candidates(data_root)
    if pattern:
        candidates = [p for p in candidates if fnmatch.fnmatch(p.name, pattern)]
    if not candidates:
        raise FileNotFoundError(
            f"No .uvfits files found under {data_root}.\n"
            "Pass a specific file with --uvfits <path>."
        )
    candidates_sorted = sorted(candidates)
    chosen = candidates_sorted[0]
    if len(candidates_sorted) > 1:
        print(f"Found {len(candidates_sorted)} uvfits files under {data_root}.")
        print(f"Using first match: {chosen.name}")
    return chosen


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------

def load_obs(eh: Any, uvfits_path: Path, rescale_noise: bool = True):
    print(f"\n[1/6] Loading uvfits: {uvfits_path.name}")
    obs = eh.obsdata.load_uvfits(str(uvfits_path))

    try:
        obs.add_scans()
    except Exception:
        pass

    if rescale_noise:
        try:
            obs = obs.rescale_noise()
            print("      Noise rescaling applied.")
        except Exception:
            print("      Warning: noise rescaling skipped.")

    try:
        obs = obs.flag_uvdist(uv_min=0)
    except Exception:
        pass

    import numpy as np
    try:
        uvdist = np.sqrt(obs.data["u"] ** 2 + obs.data["v"] ** 2)
        short_mask = uvdist < 2e9
        if short_mask.any():
            median_short_amp = np.median(np.abs(obs.data["vis"][short_mask]))
            print(f"      Median short-baseline amplitude : {median_short_amp:.3f} Jy")
            print(f"      (use this as a guide for --flux_jy)")
    except Exception as e:
        print(f"      (Could not compute short-baseline amplitude: {e})")

    print(f"      Total baselines: {len(obs.data)}, Source: {obs.source}")
    return obs


# ---------------------------------------------------------------------------
# Prior image
# ---------------------------------------------------------------------------

def make_gaussian_prior(
    eh: Any,
    obs: Any,
    npix: int,
    fov_uas: float,
    total_flux_jy: float,
    prior_fwhm_uas: float,
):
    import numpy as np

    fov_rad = fov_uas * eh.RADPERUAS
    prior_fwhm_rad = prior_fwhm_uas * eh.RADPERUAS

    base = eh.image.make_square(obs, npix, fov_rad)
    gauss_prior = base.add_gauss(
        total_flux_jy,
        (prior_fwhm_rad, prior_fwhm_rad, 0.0, 0.0, 0.0),
    )

    # Positive floor prevents 0/0 in any gradient that divides by pixel value
    imarr = np.array(gauss_prior.imarr())
    floor = max(1e-12, 1e-5 * imarr.max())
    gauss_prior.imvec = np.clip(imarr, floor, None).flatten()
    return gauss_prior


def make_ring_model(
    eh: Any,
    obs: Any,
    npix: int,
    fov_uas: float,
    total_flux_jy: float,
    diameter_uas: float = 40.0,
    width_uas: float = 10.0,
):
    import numpy as np

    fov_rad = fov_uas * eh.RADPERUAS
    base = eh.image.make_square(obs, npix, fov_rad)
    pixel_uas = fov_uas / npix
    coords = (np.arange(npix) - (npix - 1) / 2.0) * pixel_uas
    xx, yy = np.meshgrid(coords, coords)
    rr = np.sqrt(xx ** 2 + yy ** 2)
    radius = diameter_uas / 2.0
    sigma = max(width_uas / 2.355, pixel_uas)
    arr = np.exp(-0.5 * ((rr - radius) / sigma) ** 2)
    arr *= 1.0 + 0.35 * np.cos(np.arctan2(yy, xx) + 0.8)
    arr = np.clip(arr, 0.0, None)
    arr *= total_flux_jy / max(arr.sum(), 1e-30)
    base.imvec = arr.flatten()
    return base


def make_crescent_model(
    eh: Any,
    obs: Any,
    npix: int,
    fov_uas: float,
    total_flux_jy: float,
    diameter_uas: float = 40.0,
    width_uas: float = 10.0,
):
    import numpy as np

    ring = make_ring_model(eh, obs, npix, fov_uas, total_flux_jy, diameter_uas, width_uas)
    arr = np.asarray(ring.imarr(), dtype=float)
    coords = (np.arange(npix) - (npix - 1) / 2.0) * (fov_uas / npix)
    xx, yy = np.meshgrid(coords, coords)
    theta = np.arctan2(yy, xx)
    crescent_weight = 0.35 + 0.90 * (1.0 + np.cos(theta + 0.7)) / 2.0
    arr = np.clip(arr * crescent_weight, 0.0, None)
    arr *= total_flux_jy / max(arr.sum(), 1e-30)
    ring.imvec = arr.flatten()
    return ring


def apply_prior_jitter(im: Any, frac: float, seed: int | None = None) -> Any:
    if frac <= 0:
        return im
    import numpy as np

    rng = np.random.default_rng(seed)
    out = im.copy()
    arr = np.asarray(out.imarr(), dtype=float)
    jitter = rng.lognormal(mean=0.0, sigma=frac, size=arr.shape)
    arr = arr * jitter
    arr *= np.sum(np.asarray(im.imarr(), dtype=float)) / max(arr.sum(), 1e-30)
    out.imvec = arr.flatten()
    return apply_floor(out)


def apply_floor(im: Any, frac: float = 1e-5) -> Any:
    import numpy as np
    out = im.copy()
    arr = np.array(out.imarr())
    peak = arr.max()
    floor = frac * peak if peak > 0 else 1e-12
    out.imvec = np.clip(arr, floor, None).flatten()
    return out


def image_metrics(eh: Any, im: Any) -> dict[str, float]:
    import numpy as np

    arr = np.asarray(im.imarr(), dtype=float)
    n_y, n_x = arr.shape
    fov_x = im.fovx() / eh.RADPERUAS
    fov_y = im.fovy() / eh.RADPERUAS
    x = (np.arange(n_x) - (n_x - 1) / 2.0) * (fov_x / n_x)
    y = (np.arange(n_y) - (n_y - 1) / 2.0) * (fov_y / n_y)
    xx, yy = np.meshgrid(x, y)
    flux = float(np.sum(arr))
    peak = float(np.max(arr))
    if flux > 0:
        centroid_x = float(np.sum(arr * xx) / flux)
        centroid_y = float(np.sum(arr * yy) / flux)
    else:
        centroid_x = float("nan")
        centroid_y = float("nan")
    rr = np.sqrt((xx - centroid_x) ** 2 + (yy - centroid_y) ** 2)
    outside = arr[rr > 0.35 * max(fov_x, fov_y)]
    background_rms = float(np.sqrt(np.mean(outside ** 2))) if outside.size else float("nan")
    dynamic_range = float(peak / background_rms) if background_rms > 0 else float("inf")

    bins = np.arange(0.0, 0.5 * max(fov_x, fov_y) + 2.5, 2.5)
    radial_means: list[float] = []
    centers: list[float] = []
    for low, high in zip(bins[:-1], bins[1:]):
        mask = (rr >= low) & (rr < high)
        if np.any(mask):
            radial_means.append(float(np.mean(arr[mask])))
            centers.append(float((low + high) / 2.0))
    if radial_means:
        peak_index = int(np.argmax(radial_means))
        peak_radius = centers[peak_index]
        peak_radial_mean = radial_means[peak_index]
    else:
        peak_radius = float("nan")
        peak_radial_mean = float("nan")

    ring_width = float("nan")
    if radial_means and np_isfinite(peak_radial_mean) and peak_radial_mean > 0:
        half_peak = 0.5 * peak_radial_mean
        above = [centers[i] for i, value in enumerate(radial_means) if value >= half_peak]
        if above:
            ring_width = float(max(above) - min(above) + 2.5)

    central_mask = rr < 0.5 * max(peak_radius, fov_x / n_x)
    central_mean = float(np.mean(arr[central_mask])) if np.any(central_mask) else float("nan")
    central_depression = (
        float(central_mean / peak_radial_mean)
        if np_isfinite(central_mean) and np_isfinite(peak_radial_mean) and peak_radial_mean > 0
        else float("nan")
    )

    ring_mask = np.abs(rr - peak_radius) <= max(ring_width / 2.0 if np_isfinite(ring_width) else 5.0, fov_x / n_x)
    asymmetry = float("nan")
    if np.any(ring_mask):
        theta = np.arctan2(yy[ring_mask] - centroid_y, xx[ring_mask] - centroid_x)
        vals = arr[ring_mask]
        angle_bins = np.linspace(-np.pi, np.pi, 13)
        sector_means = []
        for low, high in zip(angle_bins[:-1], angle_bins[1:]):
            mask = (theta >= low) & (theta < high)
            if np.any(mask):
                sector_means.append(float(np.mean(vals[mask])))
        if sector_means and min(sector_means) > 0:
            asymmetry = float(max(sector_means) / min(sector_means))

    clumpiness = float("nan")
    if np.any(ring_mask):
        vals = arr[ring_mask]
        mean = float(np.mean(vals))
        if mean > 0:
            clumpiness = float(np.std(vals) / mean)

    r15_flux = float(np.sum(arr[rr < 15.0]))
    r50_flux = float(np.sum(arr[rr > 50.0]))
    compact90_radius = float("nan")
    if flux > 0:
        order = np.argsort(rr.ravel())
        cumulative = np.cumsum(arr.ravel()[order])
        idx = np.searchsorted(cumulative, 0.9 * flux)
        if idx < len(order):
            compact90_radius = float(rr.ravel()[order[idx]])

    return {
        "total_flux_jy": flux,
        "peak_jy_per_pixel": peak,
        "min_jy_per_pixel": float(np.min(arr)),
        "centroid_ra_uas": centroid_x,
        "centroid_dec_uas": centroid_y,
        "centroid_offset_uas": float(math.sqrt(centroid_x ** 2 + centroid_y ** 2)),
        "radial_peak_radius_uas": float(peak_radius),
        "estimated_ring_diameter_uas": float(2.0 * peak_radius),
        "ring_width_uas": ring_width,
        "central_depression_ratio": central_depression,
        "azimuthal_asymmetry": asymmetry,
        "clumpiness_score": clumpiness,
        "flux_fraction_r_lt_15uas": r15_flux / flux if flux > 0 else float("nan"),
        "flux_fraction_r_gt_50uas": r50_flux / flux if flux > 0 else float("nan"),
        "compact90_radius_uas": compact90_radius,
        "background_rms_jy_per_pixel": background_rms,
        "dynamic_range_peak_to_outer_rms": dynamic_range,
    }


def save_image_products(
    eh: Any,
    im: Any,
    outdir: Path,
    tag: str,
    title: str,
    blur_im: Any | None = None,
    save_fits: bool = True,
) -> dict[str, str]:
    import numpy as np
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    outdir.mkdir(parents=True, exist_ok=True)
    products: dict[str, str] = {}
    if save_fits:
        fits_path = outdir / f"{tag}.fits"
        im.save_fits(str(fits_path))
        products["fits"] = str(fits_path)

    display_im = blur_im if blur_im is not None else im
    arr = np.nan_to_num(np.asarray(display_im.imarr(), dtype=float))
    fov_x = display_im.fovx() / eh.RADPERUAS
    fov_y = display_im.fovy() / eh.RADPERUAS
    fig, ax = plt.subplots(figsize=(7, 6))
    im_plot = ax.imshow(
        arr,
        origin="lower",
        cmap="afmhot",
        extent=(-fov_x / 2, fov_x / 2, -fov_y / 2, fov_y / 2),
    )
    ax.set_title(title)
    ax.set_xlabel("Relative RA (uas)")
    ax.set_ylabel("Relative Dec (uas)")
    plt.colorbar(im_plot, ax=ax, label="Jy / pixel")
    png_path = outdir / f"{tag}.png"
    plt.savefig(png_path, dpi=200, bbox_inches="tight")
    plt.close("all")
    products["png"] = str(png_path)
    return products


def validate_png(path: Path, *, min_bytes: int = 5000, min_dim: int = 32) -> dict[str, Any]:
    result: dict[str, Any] = {"path": str(path), "ok": False}
    if not path.exists():
        result["error"] = "missing"
        return result
    result["bytes"] = path.stat().st_size
    if result["bytes"] < min_bytes:
        result["error"] = "too small"
        return result
    try:
        import numpy as np
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.image as mpimg

        arr = np.asarray(mpimg.imread(path), dtype=float)
        result["shape"] = list(arr.shape)
        if arr.ndim < 2 or arr.shape[0] < min_dim or arr.shape[1] < min_dim:
            result["error"] = "bad dimensions"
            return result
        finite = arr[np.isfinite(arr)]
        if finite.size == 0:
            result["error"] = "no finite pixels"
            return result
        result["pixel_std"] = float(np.std(finite))
        result["pixel_min"] = float(np.min(finite))
        result["pixel_max"] = float(np.max(finite))
        if result["pixel_std"] < 1e-4:
            result["error"] = "blank image"
            return result
        result["ok"] = True
        return result
    except Exception as e:
        result["error"] = str(e)
        return result


def verify_core_artifacts(outdir: Path, plot_paths: dict[str, str], fits_path: str) -> dict[str, Any]:
    required_plot_keys = [
        "display_png",
        "unblurred_png",
        "final_selfcal_amp_uvdist",
        "final_selfcal_cphase_residuals",
        "final_selfcal_logcamp_residuals",
        "original_amp_uvdist",
        "original_cphase_residuals",
        "original_logcamp_residuals",
    ]
    plot_checks = {
        key: validate_png(Path(path))
        for key, path in plot_paths.items()
        if key in required_plot_keys
    }
    missing_plot_keys = [key for key in required_plot_keys if key not in plot_paths]
    fits = Path(fits_path)
    table_candidates = list(outdir.glob("*_validation_table.csv"))
    metrics_candidates = list(outdir.glob("*_validation_metrics.json"))
    report = {
        "fits_exists": fits.exists() and fits.stat().st_size > 0,
        "validation_table_exists": bool(table_candidates),
        "validation_metrics_exists": bool(metrics_candidates),
        "required_plot_keys": required_plot_keys,
        "missing_required_plot_keys": missing_plot_keys,
        "plot_checks": plot_checks,
    }
    report["required_plots_ok"] = not missing_plot_keys and all(check.get("ok") for check in plot_checks.values())
    report["core_artifacts_ok"] = (
        report["fits_exists"]
        and report["validation_table_exists"]
        and report["validation_metrics_exists"]
        and bool(plot_checks.get("display_png", {}).get("ok"))
        and bool(plot_checks.get("unblurred_png", {}).get("ok"))
    )
    return report


# ---------------------------------------------------------------------------
# Core imaging: use ehtim Imager class directly
# ---------------------------------------------------------------------------

def run_imager(
    eh: Any,
    obs: Any,
    init_im: Any,
    prior_im: Any,
    total_flux_jy: float,
    data_terms: dict,
    reg_terms: dict,
    maxit: int,
    ttype: str = "direct",
    label: str = "",
) -> tuple[Any, StageResult]:
    import numpy as np
    import warnings

    # Valid data terms confirmed from ehtim Imager.check_params():
    #   vis, bs, amp, cphase, cphase_diag, camp, logcamp, logcamp_diag
    # These are the SAME short names as imager_func; no translation needed.

    stage_result = StageResult(
        name=label or "unnamed_stage",
        success=False,
        data_terms=dict(data_terms),
        reg_terms=dict(reg_terms),
        maxit=maxit,
    )

    if label:
        print(f"      data_terms : {data_terms}")
        print(f"      reg_terms  : {reg_terms}")
        print(f"      maxit={maxit}  ttype={ttype}  norm_reg=True")

    init_safe = apply_floor(init_im)

    # ehtim 1.2.x builds and caches data products during Imager.__init__.
    # Pass terms here so the cache matches the requested objective.
    imgr = eh.imager.Imager(
        obs,
        init_safe,
        prior_im,
        flux=total_flux_jy,
        data_term=data_terms,
        reg_term=reg_terms,
        maxit=maxit,
        norm_reg=True,
        ttype=ttype,
    )

    invalid_runtime_warning = False
    with warnings.catch_warnings(record=True) as caught_warnings:
        warnings.simplefilter("always", RuntimeWarning)
        imgr.make_image_I(show_updates=False)

    for warning in caught_warnings:
        warning_message = str(warning.message).lower()
        if "invalid value" in warning_message or "divide" in warning_message:
            invalid_runtime_warning = True
            msg = f"{label} emitted numerical warning: {warning.message}"
            stage_result.warnings.append(msg)
            print(f"      WARNING: {msg}")

    out = imgr.out_last()

    out_arr = np.array(out.imarr())
    if not np.isfinite(out_arr).all() or out_arr.max() <= 0:
        msg = f"{label} returned NaN/zero image - keeping init."
        stage_result.warnings.append(msg)
        print(f"      WARNING: {msg}")
        return init_safe, stage_result

    objective_ok = True
    try:
        final_objective = float(imgr.objfunc(np.array(imgr.tmpout)))
        stage_result.objective = final_objective
        objective_ok = np.isfinite(final_objective)
        if objective_ok:
            print(f"      Final objective check: J={final_objective:.6g}")
        else:
            msg = f"{label} final objective is non-finite - keeping init."
            stage_result.warnings.append(msg)
            print(f"      WARNING: {msg}")
    except Exception as e:
        objective_ok = False
        msg = f"{label} objective check failed ({e}) - keeping init."
        stage_result.warnings.append(msg)
        print(f"      WARNING: {msg}")

    if invalid_runtime_warning or not objective_ok:
        return init_safe, stage_result

    stage_result.success = True
    return out, stage_result


# ---------------------------------------------------------------------------
# Self-calibration helper
# ---------------------------------------------------------------------------

def summarize_caltable(caltable: Any) -> dict[str, float]:
    import numpy as np

    gains: list[float] = []
    phases_deg: list[float] = []
    for site, table in getattr(caltable, "data", {}).items():
        if table is None or len(table) == 0:
            continue
        for field_name in ("rscale", "lscale"):
            if field_name in table.dtype.names:
                values = np.asarray(table[field_name])
                gains.extend(np.abs(values).astype(float).tolist())
                phases_deg.extend(np.degrees(np.angle(values)).astype(float).tolist())
    if not gains:
        return {}
    arr = np.asarray(gains, dtype=float)
    phase_arr = np.asarray(phases_deg, dtype=float)
    finite = arr[np.isfinite(arr)]
    extreme_mask = (finite < 0.5) | (finite > 2.0)
    return {
        "gain_amp_min": float(np.nanmin(arr)),
        "gain_amp_median": float(np.nanmedian(arr)),
        "gain_amp_max": float(np.nanmax(arr)),
        "gain_amp_p05": float(np.nanpercentile(arr, 5)),
        "gain_amp_p95": float(np.nanpercentile(arr, 95)),
        "n_gain_values": int(np.isfinite(arr).sum()),
        "n_extreme_gain_values": int(np.sum(extreme_mask)),
        "gain_phase_std_deg": float(np.nanstd(phase_arr)) if phase_arr.size else float("nan"),
    }


def self_calibrate(
    eh: Any,
    obs: Any,
    im: Any,
    label: str = "",
    mode: str = "both",
    caldir: Path | None = None,
) -> tuple[Any, SelfCalResult]:
    mode = mode.lower()
    result = SelfCalResult(
        label=label,
        requested_mode=mode,
        applied_mode="none",
        success=False,
        before=chisq_summary(obs, im),
    )
    if mode == "none":
        print(f"      Self-calibration skipped after {label}.")
        result.after = result.before
        return obs, result

    if label:
        print(f"      Self-calibrating after {label} with mode={mode} ...")
    try:
        caltable = eh.selfcal(
            obs,
            im,
            method=mode,
            ttype="direct",
            solution_interval=0.0,
            caltable=True,
        )
        result.gain_summary = summarize_caltable(caltable)
        if caldir is not None:
            caldir.mkdir(parents=True, exist_ok=True)
            caltable.save_txt(obs, datadir=str(caldir))
            result.table_path = str(caldir)
        obs_sc = caltable.applycal(obs, copy_closure_tables=False)
        result.applied_mode = mode
        result.success = True
        result.after = chisq_summary(obs_sc, im)
        print(f"      Self-calibration applied: {mode}.")
        print(f"      chi^2 before selfcal: {format_chisq(result.before)}")
        print(f"      chi^2 after selfcal : {format_chisq(result.after)}")
        if result.gain_summary:
            print(
                "      gain amp range: "
                f"{result.gain_summary['gain_amp_min']:.3g} - "
                f"{result.gain_summary['gain_amp_max']:.3g}"
            )
            if (
                result.gain_summary["gain_amp_min"] < 0.2
                or result.gain_summary["gain_amp_max"] > 5.0
            ):
                result.warning = "Extreme self-calibration gain amplitudes detected."
                print(f"      WARNING: {result.warning}")
        return obs_sc, result
    except Exception as e:
        result.warning = str(e)
        result.after = result.before
        print(f"      Self-calibration failed ({e}); keeping previous observation.")
        return obs, result


# ---------------------------------------------------------------------------
# 3-stage imaging pipeline
# ---------------------------------------------------------------------------

def multistage_reconstruct(
    eh: Any,
    obs: Any,
    prior: Any,
    total_flux_jy: float,
    maxit_per_stage: tuple = (100, 200, 500),
    do_selfcal: bool = True,
) -> tuple:
    """
    3-stage RML pipeline with self-calibration between stages.

    Stage 1 - vis + gs ONLY (no TV)
        TV on a featureless Gaussian -> 0/0 NaN gradient -> ABNORMAL at i=0.
        gs (Gaussian smoothness) has gradient 2*(p - prior_p) which is always
        finite. This bootstraps a first nontrivial image without TV.

    Stage 2 - amp + cphase + logcamp, gs + l1w
        Uses only stable regularizers. TV is avoided because ehtim 1.2.x
        produced NaN gradients on this dataset even after Stage 1.

    Stage 3 - amp + cphase + logcamp, weaker gs + l1w
        Sharpening pass. l1w promotes sparsity in wavelet domain.
    """

    # ---- Stage 1 --------------------------------------------------------
    print("\n[3/6] Stage 1 - vis + gs only (no TV - avoids 0/0 on flat prior)")
    recon1, ok1 = run_imager(
        eh, obs,
        init_im=prior.copy(),
        prior_im=prior,
        total_flux_jy=total_flux_jy,
        data_terms={"vis": 100.0},
        reg_terms={"gs": 1.0},          # gs only: safe on featureless image
        maxit=maxit_per_stage[0],
        ttype="direct",
        label="Stage 1",
    )
    if not ok1:
        raise RuntimeError("Stage 1 failed numerical validation; stopping before self-calibration.")

    if do_selfcal:
        print("\n[4/6] Self-calibration (round 1)")
        obs_sc1 = self_calibrate(eh, obs, recon1, label="Stage 1")
    else:
        print("\n[4/6] Self-calibration skipped (--no_selfcal)")
        obs_sc1 = obs

    # ---- Stage 2 --------------------------------------------------------
    print("\n      Stage 2 - amp + cphase + logcamp, gs + l1w (TV disabled)")
    recon2, ok2 = run_imager(
        eh, obs_sc1,
        init_im=recon1,
        prior_im=prior,
        total_flux_jy=total_flux_jy,
        data_terms={"amp": 100.0, "cphase": 50.0, "logcamp": 50.0},
        reg_terms={"gs": 0.1, "l1w": 0.01},
        maxit=maxit_per_stage[1],
        ttype="direct",
        label="Stage 2",
    )
    if not ok2:
        print("      WARNING: Stage 2 failed numerical validation - keeping Stage 1 image.")
        recon2 = recon1

    if do_selfcal and ok2:
        print("\n      Self-calibration (round 2)")
        obs_sc2 = self_calibrate(eh, obs_sc1, recon2, label="Stage 2")
    else:
        if do_selfcal:
            print("\n      Self-calibration (round 2) skipped because Stage 2 failed.")
        obs_sc2 = obs_sc1

    # ---- Stage 3 --------------------------------------------------------
    print("\n      Stage 3 - amp + cphase + logcamp, weaker gs + l1w (TV disabled)")
    recon3, ok3 = run_imager(
        eh, obs_sc2,
        init_im=recon2,
        prior_im=prior,
        total_flux_jy=total_flux_jy,
        data_terms={"amp": 100.0, "cphase": 50.0, "logcamp": 50.0},
        reg_terms={"gs": 0.03, "l1w": 0.005},
        maxit=maxit_per_stage[2],
        ttype="direct",
        label="Stage 3",
    )
    if not ok3:
        print("      WARNING: Stage 3 failed numerical validation - keeping Stage 2 image.")
        recon3 = recon2

    return recon3, obs_sc2


def multistage_reconstruct_v2(
    eh: Any,
    obs: Any,
    prior: Any,
    total_flux_jy: float,
    stages: list[StageConfig],
    selfcal_mode: str,
    outdir: Path,
    save_intermediate: bool = True,
) -> tuple[Any, Any, list[StageResult], list[SelfCalResult]]:
    stage_results: list[StageResult] = []
    selfcal_results: list[SelfCalResult] = []
    current_im = prior.copy()
    current_obs = obs
    last_good_im = current_im

    for idx, stage in enumerate(stages, start=1):
        print(f"\n[{idx + 2}/6] {stage.name}")
        current_im, stage_result = run_imager(
            eh,
            current_obs,
            init_im=current_im,
            prior_im=prior,
            total_flux_jy=total_flux_jy,
            data_terms=stage.data_terms,
            reg_terms=stage.reg_terms,
            maxit=stage.maxit,
            ttype="direct",
            label=stage.name,
        )
        if not stage_result.success:
            if idx == 1:
                raise RuntimeError("Stage 1 failed numerical validation; stopping before self-calibration.")
            print(f"      WARNING: {stage.name} failed numerical validation - keeping previous good image.")
            current_im = last_good_im
        else:
            last_good_im = current_im

        if save_intermediate:
            products = save_image_products(
                eh,
                current_im,
                outdir / "intermediate",
                f"stage{idx}_{stage.name.lower().replace(' ', '_')}",
                f"{stage.name} reconstruction",
            )
            stage_result.output_fits = products["fits"]
            stage_result.output_png = products["png"]
        stage_results.append(stage_result)

        if stage.selfcal_after:
            if selfcal_mode == "none":
                print(f"\n      Self-calibration skipped after {stage.name} (mode=none).")
                metrics = chisq_summary(current_obs, current_im)
                selfcal_results.append(
                    SelfCalResult(
                        label=stage.name,
                        requested_mode="none",
                        applied_mode="none",
                        success=False,
                        before=metrics,
                        after=metrics,
                    )
                )
            elif stage_result.success:
                print(f"\n      Self-calibration after {stage.name}")
                current_obs, sc_result = self_calibrate(
                    eh,
                    current_obs,
                    current_im,
                    label=stage.name,
                    mode=selfcal_mode,
                    caldir=outdir / "selfcal_tables" / stage.name.lower().replace(" ", "_"),
                )
                selfcal_results.append(sc_result)
            else:
                print(f"\n      Self-calibration skipped because {stage.name} failed.")

    if not any(result.success for result in stage_results):
        raise RuntimeError("All imaging stages failed numerical validation.")

    return current_im, current_obs, stage_results, selfcal_results


# ---------------------------------------------------------------------------
# Validation & saving
# ---------------------------------------------------------------------------

def closure_table(obs: Any, kind: str):
    if kind == "cphase":
        return obs.c_phases(mode="all", count="max", ang_unit="deg")
    if kind == "logcamp":
        return obs.c_amplitudes(mode="all", count="max", ctype="logcamp")
    raise ValueError(f"Unknown closure table kind: {kind}")


def table_value_column(table: Any, candidates: tuple[str, ...]) -> str:
    for name in candidates:
        if name in table.dtype.names:
            return name
    raise ValueError(f"None of {candidates} found in table columns {table.dtype.names}")


def make_closure_compare_plot(
    obs: Any,
    im: Any,
    kind: str,
    outpath: Path,
    title: str,
    ttype: str = "direct",
) -> None:
    import numpy as np
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    model_obs = im.observe_same(obs, add_th_noise=False, ttype=ttype)
    obs_table = closure_table(obs, kind)
    model_table = closure_table(model_obs, kind)
    n = min(len(obs_table), len(model_table))
    if n == 0:
        raise ValueError(f"No {kind} samples available for plotting.")

    if kind == "cphase":
        value_col = table_value_column(obs_table, ("cphase",))
        sigma_col = table_value_column(obs_table, ("sigmacp", "sigma"))
        ylabel = "Closure phase residual (deg)"
        obs_vals = np.asarray(obs_table[value_col][:n], dtype=float)
        mod_vals = np.asarray(model_table[value_col][:n], dtype=float)
        residual = (obs_vals - mod_vals + 180.0) % 360.0 - 180.0
        sigma = np.asarray(obs_table[sigma_col][:n], dtype=float)
    else:
        value_col = table_value_column(obs_table, ("logcamp", "camp"))
        sigma_col = table_value_column(obs_table, ("sigmaca", "sigmalogcamp", "sigma"))
        ylabel = "Log closure amplitude residual"
        obs_vals = np.asarray(obs_table[value_col][:n], dtype=float)
        mod_vals = np.asarray(model_table[value_col][:n], dtype=float)
        residual = obs_vals - mod_vals
        sigma = np.asarray(obs_table[sigma_col][:n], dtype=float)

    x = np.arange(n)
    fig, ax = plt.subplots(figsize=(9, 4))
    ax.axhline(0.0, color="0.3", linewidth=1)
    ax.errorbar(x, residual, yerr=sigma, fmt=".", ms=3, ecolor="0.75", color="#1f77b4")
    ax.set_title(title)
    ax.set_xlabel("Closure sample index")
    ax.set_ylabel(ylabel)
    ax.grid(alpha=0.25)
    outpath.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(outpath, dpi=200, bbox_inches="tight")
    plt.close("all")


def save_validation_table(outpath: Path, rows: list[dict[str, Any]]) -> None:
    columns = [
        "label",
        "total_flux_jy",
        "peak_jy_per_pixel",
        "chi2_amp",
        "chi2_cphase",
        "chi2_logcamp",
        "estimated_ring_diameter_uas",
        "ring_width_uas",
        "central_depression_ratio",
        "azimuthal_asymmetry",
        "centroid_ra_uas",
        "centroid_dec_uas",
        "centroid_offset_uas",
        "compact90_radius_uas",
        "clumpiness_score",
        "dynamic_range_peak_to_outer_rms",
    ]
    lines = [",".join(columns)]
    for row in rows:
        values = []
        for col in columns:
            value = row.get(col, "")
            if isinstance(value, float):
                values.append(f"{value:.8g}")
            else:
                values.append(str(value))
        lines.append(",".join(values))
    outpath.write_text("\n".join(lines) + "\n", encoding="utf-8")

def validate_and_save(
    eh: Any,
    obs: Any,
    im: Any,
    outdir: Path,
    tag: str,
    blur_frac_beam: float = 0.5,
    reference_obs: Any | None = None,
):
    import numpy as np
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    print("\n[5/6] Saving outputs ...")
    outdir.mkdir(parents=True, exist_ok=True)
    plots_dir = outdir / "plots"
    plots_dir.mkdir(parents=True, exist_ok=True)

    imarr_check = np.array(im.imarr())
    if not np.isfinite(imarr_check).any() or imarr_check.max() <= 0:
        print("  ERROR: Final image is NaN/zero - cannot save outputs.")
        return

    fits_path = outdir / f"{tag}_recon.fits"
    im.save_fits(str(fits_path))
    print(f"      FITS : {fits_path}")

    fit_im = im

    try:
        beamparams = obs.cleanbeam(npix=im.xdim, fov=im.fovx()).fit_gauss()
        im_blur = im.blur_gauss(beamparams, frac=blur_frac_beam)
    except Exception:
        im_blur = im

    # ---- Reconstructed image PNG ----------------------------------------
    try:
        image_arr = np.nan_to_num(np.asarray(im_blur.imarr(), dtype=float))
        fov_x = im_blur.fovx() / eh.RADPERUAS
        fov_y = im_blur.fovy() / eh.RADPERUAS

        fig, ax = plt.subplots(figsize=(7, 6))
        im_plot = ax.imshow(
            image_arr, origin="lower", cmap="afmhot",
            extent=(-fov_x/2, fov_x/2, -fov_y/2, fov_y/2),
        )
        ax.set_title("M87* - Multi-stage RML reconstruction")
        ax.set_xlabel("Relative RA (uas)")
        ax.set_ylabel("Relative Dec (uas)")
        plt.colorbar(im_plot, ax=ax, label="Jy / pixel")
        png_path = plots_dir / f"{tag}_recon.png"
        plt.savefig(png_path, dpi=200, bbox_inches="tight")
        plt.close("all")
        print(f"      PNG  : {png_path}")
    except Exception as e:
        print(f"      Warning: could not save reconstruction PNG: {e}")

    # ---- Validation plots -----------------------------------------------
    print("\n[6/6] Generating validation plots ...")
    try:
        from ehtim.plotting import comp_plots

        # 1. Amplitude vs uv-distance
        comp_plots.plotall_obs_im_compare(
            obs, fit_im, "uvdist", "amp", ttype="direct", show=False
        )
        amp_path = plots_dir / f"{tag}_compare_amp_uvdist.png"
        plt.savefig(amp_path, dpi=200, bbox_inches="tight")
        plt.close("all")
        print(f"      Amplitude vs uv-dist  : {amp_path}")

        # 2. Phase vs uv-distance
        # Use "phase" (raw visibility phase) not "cphase" for plotall_obs_im_compare
        comp_plots.plotall_obs_im_compare(
            obs, fit_im, "uvdist", "phase", ttype="direct", show=False
        )
        phase_path = plots_dir / f"{tag}_compare_phase_uvdist.png"
        plt.savefig(phase_path, dpi=200, bbox_inches="tight")
        plt.close("all")
        print(f"      Phase vs uv-dist      : {phase_path}")

        # 3. Closure phase vs uv-distance
        # plotall_obs_im_compare uses "camp" and "cphase" for closure quantities
        # but the exact string depends on ehtim version - try both
        try:
            comp_plots.plotall_obs_im_compare(
                obs, fit_im, "uvdist", "camp", ttype="direct", show=False
            )
            camp_path = plots_dir / f"{tag}_compare_camp_uvdist.png"
            plt.savefig(camp_path, dpi=200, bbox_inches="tight")
            plt.close("all")
            print(f"      Closure amp vs uv-dist: {camp_path}")
        except Exception:
            # fall back: plot closure phase instead
            try:
                obs_cp = obs.c_phases(mode="all", count="min")
                im_cp  = obs.add_cphase(fit_im)
            except Exception:
                pass

    except Exception as e:
        print(f"      Warning: validation plots failed: {e}")

    # ---- Chi-squared summary --------------------------------------------
    def print_chisq_summary(summary_obs: Any, summary_im: Any, label: str) -> None:
        chisq_amp = summary_obs.chisq(summary_im, dtype="amp", ttype="direct")
        chisq_cph = summary_obs.chisq(summary_im, dtype="cphase", ttype="direct")
        chisq_lcamp = summary_obs.chisq(summary_im, dtype="logcamp", ttype="direct")
        print(f"\n--- Chi-squared summary ({label}) ---")
        print(f"  chi^2 amplitude       : {chisq_amp:.4f}   (ideal ~ 1.0)")
        print(f"  chi^2 closure phase   : {chisq_cph:.4f}   (ideal ~ 1.0)")
        print(f"  chi^2 log-closure amp : {chisq_lcamp:.4f}   (ideal ~ 1.0)")
        if chisq_amp > 3:
            print("  WARNING: chi^2_amp > 3 - model under-fitting or amplitude calibration mismatch.")
        elif chisq_amp < 0.5:
            print("  WARNING: chi^2_amp < 0.5 - possible over-fitting or over-calibration.")
        else:
            print("  chi^2_amp looks reasonable.")

    try:
        print_chisq_summary(obs, fit_im, "final observation, unblurred fit image")
        if reference_obs is not None and reference_obs is not obs:
            print_chisq_summary(reference_obs, fit_im, "original observation, unblurred fit image")
    except Exception as e:
        print(f"  Warning: chi-squared failed: {e}")

    print(f"\nDone. Outputs: {outdir.resolve()}")


def validate_and_save_v2(
    eh: Any,
    final_obs: Any,
    original_obs: Any,
    im: Any,
    outdir: Path,
    tag: str,
    blur_frac_beam: float = 0.5,
    compare_baselines: bool = True,
    baseline_ring_diameter_uas: float = 40.0,
    baseline_ring_width_uas: float = 10.0,
    generate_plots: bool = True,
) -> dict[str, Any]:
    import numpy as np
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    print("\n[5/6] Saving outputs ...")
    outdir.mkdir(parents=True, exist_ok=True)
    plots_dir = outdir / "plots"
    plots_dir.mkdir(parents=True, exist_ok=True)

    arr = np.asarray(im.imarr(), dtype=float)
    if not np.isfinite(arr).all() or arr.max() <= 0:
        raise RuntimeError("Final image is non-finite or zero; refusing to save validation products.")

    try:
        beamparams = final_obs.cleanbeam(npix=im.xdim, fov=im.fovx()).fit_gauss()
        display_im = im.blur_gauss(beamparams, frac=blur_frac_beam)
    except Exception:
        display_im = im

    final_products = save_image_products(
        eh,
        im,
        outdir,
        f"{tag}_recon",
        "M87* - Multi-stage RML reconstruction",
        blur_im=display_im,
    )
    unblurred_products = save_image_products(
        eh,
        im,
        plots_dir,
        "recon_unblurred_fit_image",
        "Unblurred fit image used for numerical validation",
        save_fits=False,
    )
    print(f"      FITS : {final_products['fits']}")
    print(f"      PNG  : {final_products['png']}")

    plot_paths: dict[str, str] = {
        "display_png": final_products["png"],
        "unblurred_png": unblurred_products["png"],
    }
    print("\n[6/6] Generating required validation plots ...")
    if not generate_plots:
        print("      --no-validation_plots now skips only optional plots; core academic plots are still generated.")
    try:
        from ehtim.plotting import comp_plots

        for obs_label, obs_obj in (("final_selfcal", final_obs), ("original", original_obs)):
            comp_plots.plotall_obs_im_compare(
                obs_obj, im, "uvdist", "amp", ttype="direct", show=False
            )
            amp_path = plots_dir / f"{obs_label}_amp_uvdist_unblurred.png"
            plt.savefig(amp_path, dpi=200, bbox_inches="tight")
            plt.close("all")
            plot_paths[f"{obs_label}_amp_uvdist"] = str(amp_path)
            print(f"      {obs_label} amplitude plot: {amp_path}")

            cphase_path = plots_dir / f"{obs_label}_closure_phase_residuals.png"
            make_closure_compare_plot(
                obs_obj,
                im,
                "cphase",
                cphase_path,
                f"{obs_label}: closure phase residuals",
            )
            plot_paths[f"{obs_label}_cphase_residuals"] = str(cphase_path)
            print(f"      {obs_label} closure phase residuals: {cphase_path}")

            logcamp_path = plots_dir / f"{obs_label}_logcamp_residuals.png"
            make_closure_compare_plot(
                obs_obj,
                im,
                "logcamp",
                logcamp_path,
                f"{obs_label}: log closure amplitude residuals",
            )
            plot_paths[f"{obs_label}_logcamp_residuals"] = str(logcamp_path)
            print(f"      {obs_label} log closure amp residuals: {logcamp_path}")
    except Exception as e:
        print(f"      Warning: required validation plots failed: {e}")

    img_metrics = image_metrics(eh, im)
    validation_rows: list[dict[str, Any]] = []
    validation_report: dict[str, Any] = {
        "image_metrics": img_metrics,
        "plots": plot_paths,
        "fits": final_products["fits"],
    }
    for label, obs_obj in (
        ("final_selfcal_obs_unblurred_image", final_obs),
        ("original_obs_unblurred_image", original_obs),
    ):
        chisq = chisq_summary(obs_obj, im)
        row = {
            "label": label,
            **img_metrics,
            "chi2_amp": chisq["amp"],
            "chi2_cphase": chisq["cphase"],
            "chi2_logcamp": chisq["logcamp"],
        }
        validation_rows.append(row)
        validation_report[label] = {"chisq": chisq, "table_row": row}

    if compare_baselines:
        try:
            flux = img_metrics["total_flux_jy"]
            fov_uas = im.fovx() / eh.RADPERUAS
            gaussian = make_gaussian_prior(
                eh,
                original_obs,
                im.xdim,
                fov_uas,
                flux,
                prior_fwhm_uas=40.0,
            )
            ring = make_ring_model(
                eh,
                original_obs,
                im.xdim,
                fov_uas,
                flux,
                diameter_uas=baseline_ring_diameter_uas,
                width_uas=baseline_ring_width_uas,
            )
            crescent = make_crescent_model(
                eh,
                original_obs,
                im.xdim,
                fov_uas,
                flux,
                diameter_uas=baseline_ring_diameter_uas,
                width_uas=baseline_ring_width_uas,
            )
            try:
                beamparams = original_obs.cleanbeam(npix=gaussian.xdim, fov=gaussian.fovx()).fit_gauss()
                blurred_prior = gaussian.blur_gauss(beamparams, frac=blur_frac_beam)
            except Exception:
                blurred_prior = gaussian
            baseline_dir = outdir / "baseline_models"
            save_image_products(eh, gaussian, baseline_dir, "baseline_gaussian", "Gaussian baseline")
            save_image_products(eh, ring, baseline_dir, "baseline_ring", "Ring baseline")
            save_image_products(eh, crescent, baseline_dir, "baseline_crescent", "Crescent baseline")
            save_image_products(eh, blurred_prior, baseline_dir, "baseline_blurred_prior", "Blurred prior baseline")
            baseline_report: dict[str, Any] = {}
            for model_name, model_im in (
                ("gaussian", gaussian),
                ("ring", ring),
                ("crescent", crescent),
                ("blurred_prior", blurred_prior),
            ):
                baseline_report[model_name] = {
                    "original_obs_chisq": chisq_summary(original_obs, model_im),
                    "final_obs_chisq": chisq_summary(final_obs, model_im),
                    "image_metrics": image_metrics(eh, model_im),
                }
            reconstruction_closure = (
                safe_float(validation_report["original_obs_unblurred_image"]["chisq"]["cphase"])
                + safe_float(validation_report["original_obs_unblurred_image"]["chisq"]["logcamp"])
            )
            for model_name, report in baseline_report.items():
                baseline_closure = (
                    safe_float(report["original_obs_chisq"].get("cphase"))
                    + safe_float(report["original_obs_chisq"].get("logcamp"))
                )
                report["reconstruction_beats_baseline_closure"] = (
                    np_isfinite(reconstruction_closure)
                    and np_isfinite(baseline_closure)
                    and reconstruction_closure < baseline_closure
                )
            validation_report["baseline_models"] = baseline_report
            print("\n--- Simple model baselines ---")
            for model_name, report in baseline_report.items():
                print(
                    f"  {model_name}: original chi2 "
                    f"{format_chisq(report['original_obs_chisq'])}; final chi2 "
                    f"{format_chisq(report['final_obs_chisq'])}"
                )
        except Exception as e:
            validation_report["baseline_models_error"] = str(e)
            print(f"      Warning: baseline model comparison failed: {e}")

    table_path = outdir / f"{tag}_validation_table.csv"
    save_validation_table(table_path, validation_rows)
    validation_report["validation_table_csv"] = str(table_path)
    metrics_path = outdir / f"{tag}_validation_metrics.json"
    validation_report["validation_metrics_json"] = str(metrics_path)
    save_json(metrics_path, validation_report)
    artifact_report = verify_core_artifacts(outdir, plot_paths, final_products["fits"])
    validation_report["artifact_verification"] = artifact_report
    save_json(metrics_path, validation_report)
    print(
        "      Artifact verification: "
        f"core={artifact_report['core_artifacts_ok']} "
        f"required_plots={artifact_report['required_plots_ok']}"
    )

    print("\n--- Validation table (unblurred fit image) ---")
    for row in validation_rows:
        print(
            f"  {row['label']}: "
            f"flux={row['total_flux_jy']:.4g} Jy, peak={row['peak_jy_per_pixel']:.4g}, "
            f"chi2_amp={row['chi2_amp']:.4g}, chi2_cphase={row['chi2_cphase']:.4g}, "
            f"chi2_logcamp={row['chi2_logcamp']:.4g}, "
            f"ring_diam~{row['estimated_ring_diameter_uas']:.3g} uas"
        )
    print(f"      Validation CSV : {table_path}")
    print(f"\nDone. Outputs: {outdir.resolve()}")
    return validation_report


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def build_stage_configs(args: argparse.Namespace) -> list[StageConfig]:
    maxit_stages = (
        max(1, max(50, args.maxit // 2) if not args.smoke_test else args.maxit),
        max(1, args.maxit),
        max(1, max(100, int(args.maxit * 2.5)) if not args.smoke_test else args.maxit),
    )
    stage1_reg = parse_weight_dict(args.stage1_reg, label="stage1_reg", allow_tv=args.allow_tv)
    stage2_reg = parse_weight_dict(args.stage2_reg, label="stage2_reg", allow_tv=args.allow_tv)
    stage3_reg = parse_weight_dict(args.stage3_reg, label="stage3_reg", allow_tv=args.allow_tv)
    if not stage1_reg:
        stage1_reg = {"gs": 1.0}
    if not stage2_reg:
        stage2_reg = {"gs": 0.1, "l1w": 0.01}
    if not stage3_reg:
        stage3_reg = {"gs": 0.03, "l1w": 0.005}

    return [
        StageConfig(
            name="Stage 1",
            data_terms={"vis": args.stage1_vis_weight},
            reg_terms=stage1_reg,
            maxit=maxit_stages[0],
            selfcal_after=args.selfcal_mode != "none",
        ),
        StageConfig(
            name="Stage 2",
            data_terms={
                "amp": args.stage_amp_weight,
                "cphase": args.stage_cphase_weight,
                "logcamp": args.stage_logcamp_weight,
            },
            reg_terms=stage2_reg,
            maxit=maxit_stages[1],
            selfcal_after=args.selfcal_mode != "none",
        ),
        StageConfig(
            name="Stage 3",
            data_terms={
                "amp": args.stage_amp_weight,
                "cphase": args.stage_cphase_weight,
                "logcamp": args.stage_logcamp_weight,
            },
            reg_terms=stage3_reg,
            maxit=maxit_stages[2],
            selfcal_after=False,
        ),
    ]


def sweep_grid_components(args: argparse.Namespace, data_root: Path) -> tuple[list[Path], list[float], list[float], list[float], list[str], list[str], list[int]]:
    uvfits_paths = selected_uvfits_for_run(args, data_root)
    fluxes = parse_float_list(args.sweep_flux_jy)
    priors = parse_float_list(args.sweep_prior_fwhm_uas)
    fovs = parse_float_list(args.sweep_fov_uas)
    selfcal_modes = [item.strip() for item in args.sweep_selfcal_modes.split(",") if item.strip()]
    reg_presets = [item.strip() for item in args.sweep_reg_presets.split(",") if item.strip()]
    npix_values = parse_int_list(args.sweep_npix)
    return uvfits_paths, fluxes, priors, fovs, selfcal_modes, reg_presets, npix_values


def build_sweep_configs(args: argparse.Namespace, data_root: Path) -> tuple[list[Path], list[tuple[Any, ...]], list[tuple[Any, ...]]]:
    uvfits_paths, fluxes, priors, fovs, selfcal_modes, reg_presets, npix_values = sweep_grid_components(args, data_root)
    all_configs = list(
        itertools.product(
            uvfits_paths,
            fluxes,
            priors,
            fovs,
            selfcal_modes,
            reg_presets,
            npix_values,
            range(args.n_restarts),
        )
    )
    configs = stratified_limit_configs(all_configs, args.max_sweep_runs)
    return uvfits_paths, all_configs, configs


def run_preflight(args: argparse.Namespace, data_root: Path) -> bool:
    print("=" * 60)
    print("  EHT M87* Pipeline Preflight")
    print("=" * 60)
    print(environment_hint())
    checks: list[tuple[str, bool, str]] = []

    try:
        versions = verify_python_dependencies(require_project_venv=args.require_project_venv)
        checks.append(("python dependencies", True, ", ".join(f"{k}={v}" for k, v in versions.items())))
    except Exception as e:
        checks.append(("python dependencies", False, str(e)))

    try:
        uvfits_paths = selected_uvfits_for_run(args, data_root)
        checks.append(("uvfits files", True, f"{len(uvfits_paths)} selected"))
    except Exception as e:
        checks.append(("uvfits files", False, str(e)))

    try:
        Path(args.outdir).mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(prefix="preflight_", suffix=".tmp", dir=Path(args.outdir), delete=True):
            pass
        checks.append(("output directory writable", True, str(Path(args.outdir).resolve())))
    except Exception as e:
        checks.append(("output directory writable", False, str(e)))

    try:
        if args.sweep or args.scientific_sweep:
            _uvfits, all_configs, configs = build_sweep_configs(args, data_root)
            ok = bool(all_configs) and bool(configs)
            detail = f"{len(configs)} selected from {len(all_configs)} possible configurations"
        else:
            ok = bool(args.uvfits or uvfits_candidates(data_root))
            detail = "single-run configuration available"
        checks.append(("configuration grid", ok, detail))
    except Exception as e:
        checks.append(("configuration grid", False, str(e)))

    if platform.system() == "Windows":
        install_resource_shim_for_windows()
        checks.append(("Windows resource shim", "resource" in sys.modules, "resource module shim installed"))

    for name, ok, detail in checks:
        print(f"[{'OK' if ok else 'FAIL'}] {name}: {detail}")

    passed = all(ok for _, ok, _ in checks)
    print("Preflight passed." if passed else "Preflight failed.")
    return passed


def apply_scientific_sweep_preset(args: argparse.Namespace) -> None:
    args.sweep = True
    args.max_uvfits = max(args.max_uvfits, 6)
    if args.max_sweep_runs == 0:
        args.max_sweep_runs = 72
    args.sweep_flux_jy = "1.0,1.1,1.2,1.3"
    args.sweep_prior_fwhm_uas = "30,40,50,60"
    args.sweep_fov_uas = "120,160,200"
    args.sweep_selfcal_modes = "phase,none,both"
    args.sweep_reg_presets = "smooth,no_sparse,very_smooth"
    args.sweep_npix = "128"
    args.validation_plots = True
    args.validate_original = True
    args.compare_baselines = True
    args.academic_report = True
    if args.n_restarts < 2:
        args.n_restarts = 2

def main():
    ap = argparse.ArgumentParser(
        description="Educational EHT-style RML black hole imaging with validation."
    )
    ap.add_argument("--data_root", type=str, default="data_eht_m87_2018")
    ap.add_argument("--uvfits", type=str, default="")
    ap.add_argument("--uvfits_pattern", type=str, default="")
    ap.add_argument("--outdir", type=str, default="outputs")
    ap.add_argument("--npix", type=int, default=128)
    ap.add_argument("--fov_uas", type=float, default=160.0)
    ap.add_argument("--flux_jy", type=float, default=0.5)
    ap.add_argument("--prior_fwhm_uas", type=float, default=40.0)
    ap.add_argument("--maxit", type=int, default=200)
    ap.add_argument("--selfcal_mode", choices=("phase", "both", "none"), default="phase")
    ap.add_argument("--no_selfcal", action="store_true", help="Deprecated alias for --selfcal_mode none.")
    ap.add_argument("--save_intermediate", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--validate_original", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--blur_frac_beam", type=float, default=0.5)
    ap.add_argument("--no_run_subdir", action="store_true")
    ap.add_argument("--allow_tv", action="store_true")
    ap.add_argument("--preflight", action="store_true", help="Validate environment, data, output directory, and grid without imaging.")
    ap.add_argument("--require_project_venv", action="store_true", help="Refuse to run when a local venv exists but is not the active interpreter.")
    ap.add_argument("--stage1_reg", type=str, default="gs=1.0")
    ap.add_argument("--stage2_reg", type=str, default="gs=0.1,l1w=0.01")
    ap.add_argument("--stage3_reg", type=str, default="gs=0.03,l1w=0.005")
    ap.add_argument("--stage1_vis_weight", type=float, default=100.0)
    ap.add_argument("--stage_amp_weight", type=float, default=100.0)
    ap.add_argument("--stage_cphase_weight", type=float, default=50.0)
    ap.add_argument("--stage_logcamp_weight", type=float, default=50.0)
    ap.add_argument("--smoke_test", action="store_true")
    ap.add_argument("--reg_preset", choices=("current", "smooth", "very_smooth", "no_sparse"), default="current")
    ap.add_argument("--compare_baselines", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--validation_plots", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--baseline_ring_diameter_uas", type=float, default=40.0)
    ap.add_argument("--baseline_ring_width_uas", type=float, default=10.0)
    ap.add_argument("--prior_jitter_frac", type=float, default=0.0)
    ap.add_argument("--random_seed", type=int, default=0)
    ap.add_argument("--sweep", action="store_true", help="Run a scientific parameter sweep.")
    ap.add_argument("--scientific_sweep", action="store_true", help="Use the recommended balanced scientific sweep preset.")
    ap.add_argument("--sweep_flux_jy", type=str, default="1.0,1.1,1.2,1.3")
    ap.add_argument("--sweep_prior_fwhm_uas", type=str, default="30,40,50,60")
    ap.add_argument("--sweep_fov_uas", type=str, default="120,160,200")
    ap.add_argument("--sweep_selfcal_modes", type=str, default="phase,both,none")
    ap.add_argument("--sweep_reg_presets", type=str, default="smooth,no_sparse,very_smooth")
    ap.add_argument("--sweep_npix", type=str, default="64,128,256")
    ap.add_argument("--max_sweep_runs", type=int, default=0, help="0 means no limit.")
    ap.add_argument("--max_uvfits", type=int, default=1, help="Number of uvfits files to process in sweep mode.")
    ap.add_argument("--n_restarts", type=int, default=1, help="Repeat each configuration with jittered priors.")
    ap.add_argument("--academic_report", action=argparse.BooleanOptionalAction, default=True)
    args = ap.parse_args()

    if args.scientific_sweep:
        apply_scientific_sweep_preset(args)
    if args.no_selfcal:
        args.selfcal_mode = "none"
    apply_regularization_preset(args)
    if args.smoke_test:
        args.npix = min(args.npix, 32)
        args.maxit = min(args.maxit, 3)

    data_root = Path(args.data_root)
    if args.preflight:
        if not run_preflight(args, data_root):
            raise SystemExit(2)
        return

    if args.sweep:
        run_sweep(args, data_root)
        return

    if not run_preflight(args, data_root):
        raise RuntimeError("Preflight failed; no imaging run folder was created.")

    if args.uvfits:
        uvfits_path = Path(args.uvfits)
    else:
        uvfits_path = pick_uvfits(data_root, pattern=args.uvfits_pattern)

    tag = uvfits_path.stem
    outdir = make_run_dir(Path(args.outdir), tag, args)
    log_path = outdir / "run.log"
    with log_path.open("w", encoding="utf-8") as log_file:
        tee_out = Tee(sys.stdout, log_file)
        tee_err = Tee(sys.stderr, log_file)
        with redirect_stdout(tee_out), redirect_stderr(tee_err):
            run_pipeline(args, data_root, uvfits_path, outdir, tag, log_path)


def run_pipeline(args: argparse.Namespace, data_root: Path, uvfits_path: Path, outdir: Path, tag: str, log_path: Path) -> dict[str, Any]:
    stages = build_stage_configs(args)

    print("=" * 60)
    print("  EHT M87* Multi-Stage RML Imaging Pipeline")
    print("=" * 60)
    print(f"  uvfits  : {uvfits_path}")
    print(f"  outdir  : {outdir}")
    print(f"  npix    : {args.npix}")
    print(f"  fov     : {args.fov_uas} uas")
    print(f"  flux    : {args.flux_jy} Jy")
    print(f"  prior   : {args.prior_fwhm_uas} uas FWHM")
    print(f"  selfcal : {args.selfcal_mode}")
    print(f"  log     : {log_path}")
    print("=" * 60)

    eh = import_ehtim(require_project_venv=args.require_project_venv)
    obs = load_obs(eh, uvfits_path, rescale_noise=True)

    print("\n[2/6] Building Gaussian prior image ...")
    prior = make_gaussian_prior(
        eh,
        obs,
        npix=args.npix,
        fov_uas=args.fov_uas,
        total_flux_jy=args.flux_jy,
        prior_fwhm_uas=args.prior_fwhm_uas,
    )
    print(f"      Prior FWHM: {args.prior_fwhm_uas} uas  |  Total flux: {args.flux_jy} Jy")
    if args.prior_jitter_frac > 0:
        prior = apply_prior_jitter(prior, args.prior_jitter_frac, seed=args.random_seed)
        print(f"      Applied prior jitter: frac={args.prior_jitter_frac}, seed={args.random_seed}")
    prior_products = save_image_products(eh, prior, outdir / "intermediate", "prior_gaussian", "Gaussian prior")
    print(f"      Prior saved: {prior_products['fits']}")

    recon, obs_final, stage_results, selfcal_results = multistage_reconstruct_v2(
        eh,
        obs,
        prior,
        total_flux_jy=args.flux_jy,
        stages=stages,
        selfcal_mode=args.selfcal_mode,
        outdir=outdir,
        save_intermediate=args.save_intermediate,
    )

    validation = validate_and_save_v2(
        eh,
        obs_final,
        obs if args.validate_original else obs_final,
        recon,
        outdir=outdir,
        tag=short_tag(tag),
        blur_frac_beam=args.blur_frac_beam,
        compare_baselines=args.compare_baselines,
        baseline_ring_diameter_uas=args.baseline_ring_diameter_uas,
        baseline_ring_width_uas=args.baseline_ring_width_uas,
        generate_plots=args.validation_plots,
    )

    metadata = {
        "notice": "Educational EHT-style reconstruction; not a publication-grade M87* result.",
        "uvfits_path": str(uvfits_path),
        "data_root": str(data_root),
        "outdir": str(outdir),
        "parameters": vars(args),
        "stages": [asdict(stage) for stage in stages],
        "stage_results": [asdict(result) for result in stage_results],
        "selfcal_results": [asdict(result) for result in selfcal_results],
        "validation": validation,
        "recommended_sweeps": {
            "flux_jy_values": [1.0, 1.1, 1.2, 1.3],
            "prior_fwhm_uas_values": [30, 40, 50, 60],
            "fov_uas_values": [120, 160, 200],
            "npix_values": [64, 128, 256],
            "selfcal_modes": ["none", "phase", "both"],
            "regularization_presets": ["smooth", "no_sparse", "very_smooth"],
        },
    }
    save_json(outdir / "run_metadata.json", metadata)
    print(f"      Metadata JSON : {outdir / 'run_metadata.json'}")
    return metadata


def selected_uvfits_for_run(args: argparse.Namespace, data_root: Path) -> list[Path]:
    if args.uvfits:
        path = Path(args.uvfits)
        if not path.exists():
            raise FileNotFoundError(f"UVFITS file does not exist: {path}")
        return [path]
    candidates = uvfits_candidates(data_root)
    if args.uvfits_pattern:
        candidates = [p for p in candidates if fnmatch.fnmatch(p.name, args.uvfits_pattern)]
    candidates = sorted(candidates)
    if not candidates:
        raise FileNotFoundError(f"No uvfits files found for data_root={data_root}")
    return candidates[: max(1, args.max_uvfits)]


def run_one_logged(args: argparse.Namespace, data_root: Path, uvfits_path: Path, outdir: Path) -> dict[str, Any]:
    tag = uvfits_path.stem
    log_path = outdir / "run.log"
    with log_path.open("w", encoding="utf-8") as log_file:
        tee_out = Tee(sys.stdout, log_file)
        tee_err = Tee(sys.stderr, log_file)
        with redirect_stdout(tee_out), redirect_stderr(tee_err):
            return run_pipeline(args, data_root, uvfits_path, outdir, tag, log_path)


def summarize_run_for_sweep(metadata: dict[str, Any], uvfits_path: Path, run_dir: Path) -> dict[str, Any]:
    validation = metadata.get("validation", {})
    original = validation.get("original_obs_unblurred_image", {}).get("table_row", {})
    final = validation.get("final_selfcal_obs_unblurred_image", {}).get("table_row", {})
    selfcal_results = metadata.get("selfcal_results", [])
    gain_max = 1.0
    gain_min = 1.0
    gain_median = 1.0
    gain_p05 = 1.0
    gain_p95 = 1.0
    extreme_gains = 0
    gain_phase_std = float("nan")
    amplitude_selfcal_used = False
    for result in selfcal_results:
        if result.get("applied_mode") == "both":
            amplitude_selfcal_used = True
        gain_summary = result.get("gain_summary", {})
        gain_max = max(gain_max, safe_float(gain_summary.get("gain_amp_max", 1.0)))
        gain_min = min(gain_min, safe_float(gain_summary.get("gain_amp_min", 1.0)))
        gain_median = safe_float(gain_summary.get("gain_amp_median", gain_median))
        gain_p05 = min(gain_p05, safe_float(gain_summary.get("gain_amp_p05", 1.0)))
        gain_p95 = max(gain_p95, safe_float(gain_summary.get("gain_amp_p95", 1.0)))
        extreme_gains += int(safe_float(gain_summary.get("n_extreme_gain_values", 0)))
        gain_phase_std = max(gain_phase_std if np_isfinite(gain_phase_std) else 0.0, safe_float(gain_summary.get("gain_phase_std_deg", float("nan"))))
    baseline_models = validation.get("baseline_models", {})
    gaussian = baseline_models.get("gaussian", {})
    ring = baseline_models.get("ring", {})
    crescent = baseline_models.get("crescent", {})
    blurred_prior = baseline_models.get("blurred_prior", {})
    gaussian_original = gaussian.get("original_obs_chisq", {})
    ring_original = ring.get("original_obs_chisq", {})
    crescent_original = crescent.get("original_obs_chisq", {})
    blurred_prior_original = blurred_prior.get("original_obs_chisq", {})
    artifacts = validation.get("artifact_verification", {})
    delta_amp = safe_float(final.get("chi2_amp")) - safe_float(original.get("chi2_amp"))
    delta_cphase = safe_float(final.get("chi2_cphase")) - safe_float(original.get("chi2_cphase"))
    delta_logcamp = safe_float(final.get("chi2_logcamp")) - safe_float(original.get("chi2_logcamp"))
    row = {
        "run_dir": str(run_dir),
        "uvfits": uvfits_path.name,
        "flux_jy": metadata["parameters"]["flux_jy"],
        "prior_fwhm_uas": metadata["parameters"]["prior_fwhm_uas"],
        "fov_uas": metadata["parameters"]["fov_uas"],
        "npix": metadata["parameters"]["npix"],
        "selfcal_mode": metadata["parameters"]["selfcal_mode"],
        "reg_preset": metadata["parameters"]["reg_preset"],
        "restart": metadata["parameters"].get("restart_index", 0),
        "orig_chi2_amp": original.get("chi2_amp", ""),
        "orig_chi2_cphase": original.get("chi2_cphase", ""),
        "orig_chi2_logcamp": original.get("chi2_logcamp", ""),
        "final_chi2_amp": final.get("chi2_amp", ""),
        "final_chi2_cphase": final.get("chi2_cphase", ""),
        "final_chi2_logcamp": final.get("chi2_logcamp", ""),
        "delta_chi2_amp_final_minus_orig": delta_amp,
        "delta_chi2_cphase_final_minus_orig": delta_cphase,
        "delta_chi2_logcamp_final_minus_orig": delta_logcamp,
        "ring_diameter_uas": original.get("estimated_ring_diameter_uas", ""),
        "ring_width_uas": original.get("ring_width_uas", ""),
        "central_depression_ratio": original.get("central_depression_ratio", ""),
        "azimuthal_asymmetry": original.get("azimuthal_asymmetry", ""),
        "centroid_ra_uas": original.get("centroid_ra_uas", ""),
        "centroid_dec_uas": original.get("centroid_dec_uas", ""),
        "centroid_offset_uas": original.get("centroid_offset_uas", ""),
        "compact90_radius_uas": original.get("compact90_radius_uas", ""),
        "clumpiness_score": original.get("clumpiness_score", ""),
        "dynamic_range": original.get("dynamic_range_peak_to_outer_rms", ""),
        "total_flux_jy": original.get("total_flux_jy", ""),
        "peak_jy_per_pixel": original.get("peak_jy_per_pixel", ""),
        "gain_amp_min": gain_min,
        "gain_amp_median": gain_median,
        "gain_amp_max": gain_max,
        "gain_amp_p05": gain_p05,
        "gain_amp_p95": gain_p95,
        "n_extreme_gain_values": extreme_gains,
        "gain_phase_std_deg": gain_phase_std,
        "amplitude_selfcal_used": amplitude_selfcal_used,
        "gaussian_orig_chi2_amp": gaussian_original.get("amp", ""),
        "gaussian_orig_chi2_cphase": gaussian_original.get("cphase", ""),
        "gaussian_orig_chi2_logcamp": gaussian_original.get("logcamp", ""),
        "ring_orig_chi2_amp": ring_original.get("amp", ""),
        "ring_orig_chi2_cphase": ring_original.get("cphase", ""),
        "ring_orig_chi2_logcamp": ring_original.get("logcamp", ""),
        "crescent_orig_chi2_amp": crescent_original.get("amp", ""),
        "crescent_orig_chi2_cphase": crescent_original.get("cphase", ""),
        "crescent_orig_chi2_logcamp": crescent_original.get("logcamp", ""),
        "blurred_prior_orig_chi2_amp": blurred_prior_original.get("amp", ""),
        "blurred_prior_orig_chi2_cphase": blurred_prior_original.get("cphase", ""),
        "blurred_prior_orig_chi2_logcamp": blurred_prior_original.get("logcamp", ""),
        "beats_gaussian_closure": gaussian.get("reconstruction_beats_baseline_closure", ""),
        "beats_ring_closure": ring.get("reconstruction_beats_baseline_closure", ""),
        "beats_crescent_closure": crescent.get("reconstruction_beats_baseline_closure", ""),
        "artifacts_ok": artifacts.get("core_artifacts_ok", False),
        "required_plots_ok": artifacts.get("required_plots_ok", False),
    }
    row["scientific_score"] = scientific_score(
        {
            "chi2_amp": row["orig_chi2_amp"],
            "chi2_cphase": row["orig_chi2_cphase"],
            "chi2_logcamp": row["orig_chi2_logcamp"],
            "estimated_ring_diameter_uas": row["ring_diameter_uas"],
            "compact90_radius_uas": row["compact90_radius_uas"],
            "ring_width_uas": row["ring_width_uas"],
            "central_depression_ratio": row["central_depression_ratio"],
            "azimuthal_asymmetry": row["azimuthal_asymmetry"],
            "clumpiness_score": row["clumpiness_score"],
            "final_chi2_amp": row["final_chi2_amp"],
            "delta_chi2_amp_final_minus_orig": row["delta_chi2_amp_final_minus_orig"],
            "delta_chi2_cphase_final_minus_orig": row["delta_chi2_cphase_final_minus_orig"],
            "delta_chi2_logcamp_final_minus_orig": row["delta_chi2_logcamp_final_minus_orig"],
            "gain_amp_max": row["gain_amp_max"],
            "gain_amp_min": row["gain_amp_min"],
            "n_extreme_gain_values": row["n_extreme_gain_values"],
        }
    )
    row["flags"] = "; ".join(morphology_flags(row))
    return row


def write_summary_csv(path: Path, rows: list[dict[str, Any]], columns: list[str] | None = None) -> None:
    if columns is None:
        columns = list(rows[0].keys()) if rows else []
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def median(values: Iterable[float]) -> float:
    vals = sorted(v for v in values if np_isfinite(v))
    if not vals:
        return float("nan")
    mid = len(vals) // 2
    if len(vals) % 2:
        return vals[mid]
    return 0.5 * (vals[mid - 1] + vals[mid])


def pstdev(values: Iterable[float]) -> float:
    vals = [v for v in values if np_isfinite(v)]
    if len(vals) < 2:
        return 0.0 if vals else float("nan")
    mu = sum(vals) / len(vals)
    return math.sqrt(sum((v - mu) ** 2 for v in vals) / len(vals))


def summarize_stability(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    groups: dict[tuple[Any, ...], tuple[str, list[dict[str, Any]]]] = {}
    group_specs = [
        ("same_config", ("flux_jy", "prior_fwhm_uas", "fov_uas", "npix", "selfcal_mode", "reg_preset")),
        ("same_data_no_selfcal", ("uvfits", "flux_jy", "prior_fwhm_uas", "fov_uas", "npix", "reg_preset")),
        ("same_data_no_reg", ("uvfits", "flux_jy", "prior_fwhm_uas", "fov_uas", "npix", "selfcal_mode")),
    ]
    for row in rows:
        for group_type, fields in group_specs:
            key = (group_type, tuple(row.get(field) for field in fields))
            groups.setdefault(key, (group_type, []) )[1].append(row)

    summaries: list[dict[str, Any]] = []
    for key, (group_type, group_rows) in groups.items():
        if len(group_rows) < 2:
            continue
        diameters = [safe_float(r.get("ring_diameter_uas")) for r in group_rows]
        cent_ra = [safe_float(r.get("centroid_ra_uas")) for r in group_rows]
        cent_dec = [safe_float(r.get("centroid_dec_uas")) for r in group_rows]
        scores = [safe_float(r.get("scientific_score")) for r in group_rows]
        amp = [safe_float(r.get("orig_chi2_amp")) for r in group_rows]
        cphase = [safe_float(r.get("orig_chi2_cphase")) for r in group_rows]
        logcamp = [safe_float(r.get("orig_chi2_logcamp")) for r in group_rows]
        depression = [safe_float(r.get("central_depression_ratio")) for r in group_rows]
        asymmetry = [safe_float(r.get("azimuthal_asymmetry")) for r in group_rows]
        clumpiness = [safe_float(r.get("clumpiness_score")) for r in group_rows]
        n_uvfits = len({r.get("uvfits") for r in group_rows})
        n_restarts = len({r.get("restart") for r in group_rows})
        centroid_scatter = math.sqrt(pstdev(cent_ra) ** 2 + pstdev(cent_dec) ** 2)
        diameter_std = pstdev(diameters)
        median_cphase = median(cphase)
        median_logcamp = median(logcamp)
        morphology_stable = (
            np_isfinite(diameter_std)
            and diameter_std <= 8.0
            and np_isfinite(centroid_scatter)
            and centroid_scatter <= 10.0
        )
        closure_ok = (
            np_isfinite(median_cphase)
            and np_isfinite(median_logcamp)
            and median_cphase <= 2.0
            and median_logcamp <= 2.0
        )
        first = group_rows[0]
        summaries.append(
            {
                "group_type": group_type,
                "group_key": "|".join(str(part) for part in key[1]),
                "flux_jy": first.get("flux_jy", ""),
                "prior_fwhm_uas": first.get("prior_fwhm_uas", ""),
                "fov_uas": first.get("fov_uas", ""),
                "npix": first.get("npix", ""),
                "selfcal_mode": first.get("selfcal_mode", "varies"),
                "reg_preset": first.get("reg_preset", "varies"),
                "n_runs": len(group_rows),
                "n_uvfits": n_uvfits,
                "n_restarts": n_restarts,
                "median_score": median(scores),
                "median_orig_chi2_amp": median(amp),
                "median_orig_chi2_cphase": median_cphase,
                "median_orig_chi2_logcamp": median_logcamp,
                "median_ring_diameter_uas": median(diameters),
                "ring_diameter_std_uas": diameter_std,
                "median_central_depression_ratio": median(depression),
                "median_azimuthal_asymmetry": median(asymmetry),
                "median_clumpiness_score": median(clumpiness),
                "centroid_scatter_uas": centroid_scatter,
                "morphology_stable": morphology_stable,
                "closure_metrics_reasonable": closure_ok,
            }
        )
    return sorted(summaries, key=lambda row: safe_float(row.get("median_score")))


def collect_software_versions() -> dict[str, str]:
    packages = ["ehtim", "numpy", "scipy", "matplotlib", "astropy"]
    versions = {
        "python": sys.version.replace("\n", " "),
        "platform": platform.platform(),
    }
    for package in packages:
        try:
            versions[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            versions[package] = "not installed"
    return versions


def command_line_for_report() -> str:
    return " ".join(shlex.quote(part) for part in sys.argv)


def markdown_table(rows: list[dict[str, Any]], columns: list[str], max_rows: int = 10) -> str:
    if not rows:
        return "No rows available.\n"
    out = ["|" + "|".join(columns) + "|", "|" + "|".join(["---"] * len(columns)) + "|"]
    for row in rows[:max_rows]:
        cells = []
        for col in columns:
            value = row.get(col, "")
            if isinstance(value, float):
                cells.append(f"{value:.4g}")
            else:
                cells.append(str(value).replace("|", "/"))
        out.append("|" + "|".join(cells) + "|")
    return "\n".join(out) + "\n"


def scientific_status(rows_sorted: list[dict[str, Any]], configs: list[tuple[Any, ...]]) -> str:
    if not rows_sorted:
        return "FAILED"
    success_fraction = len(rows_sorted) / max(len(configs), 1)
    top = rows_sorted[0]
    score = safe_float(top.get("scientific_score"))
    required_plots_ok = str(top.get("required_plots_ok", "")).lower() == "true"
    artifacts_ok = str(top.get("artifacts_ok", "")).lower() == "true"
    if success_fraction < 0.5 or not artifacts_ok or not required_plots_ok:
        return "INCOMPLETE"
    if np_isfinite(score) and score < 3.0:
        return "STRONG CANDIDATE"
    return "CANDIDATE"


def write_academic_report(
    sweep_dir: Path,
    args: argparse.Namespace,
    uvfits_paths: list[Path],
    configs: list[tuple[Any, ...]],
    rows_sorted: list[dict[str, Any]],
    stability_rows: list[dict[str, Any]],
    failures: list[dict[str, str]],
) -> Path:
    versions = collect_software_versions()
    report_path = sweep_dir / "academic_results_report.md"
    top = rows_sorted[0] if rows_sorted else {}
    status = scientific_status(rows_sorted, configs)
    plots_present = any(str(row.get("required_plots_ok", "")).lower() == "true" for row in rows_sorted)
    artifacts_present = any(str(row.get("artifacts_ok", "")).lower() == "true" for row in rows_sorted)
    lines = [
        "# Reproducible EHT-Style Imaging Results",
        "",
        "This report is generated by the educational imaging pipeline. It is intended to support academic-style validation, not to claim a publication-grade EHT result.",
        "",
        "## Scientific Status",
        "",
        f"- Scientific status: {status}",
        f"- Successful runs: {len(rows_sorted)} / {len(configs)}",
        f"- Validation plots: {'present' if plots_present else 'missing'}",
        f"- Reconstruction artifacts: {'present' if artifacts_present else 'missing'}",
        "",
    ]
    if not rows_sorted:
        lines.extend(
            [
                "No scientific validation can be performed because no imaging run completed.",
                "",
            ]
        )
    lines.extend([
        "## Exact Command",
        "",
        "```powershell",
        command_line_for_report(),
        "```",
        "",
        "## Software Versions",
        "",
    ])
    for key, value in versions.items():
        lines.append(f"- {key}: {value}")
    lines.extend(
        [
            "",
            "## Input UVFITS Files",
            "",
        ]
    )
    for path in uvfits_paths:
        lines.append(f"- {path}")
    lines.extend(
        [
            "",
            "## Parameter Grid",
            "",
            f"- flux_jy: {args.sweep_flux_jy}",
            f"- prior_fwhm_uas: {args.sweep_prior_fwhm_uas}",
            f"- fov_uas: {args.sweep_fov_uas}",
            f"- npix: {args.sweep_npix}",
            f"- selfcal_mode: {args.sweep_selfcal_modes}",
            f"- reg_preset: {args.sweep_reg_presets}",
            f"- max_uvfits: {args.max_uvfits}",
            f"- n_restarts: {args.n_restarts}",
            f"- attempted configurations: {len(configs)}",
            "",
            "## Best-Run Selection Criteria",
            "",
            "Runs are ranked by a heuristic scientific score that favors:",
            "",
            "- original-observation amplitude chi-square near 1",
            "- closure phase chi-square near 1",
            "- log closure amplitude chi-square near 1",
            "- ring diameter near a broad M87-scale target",
            "- compact morphology instead of diffuse/clumpy flux",
            "- modest amplitude self-calibration gains",
            "",
            "This score is only a triage tool. Final interpretation should compare images, validation plots, gain tables, and consistency across files/restarts.",
            "",
            "## Top Candidate Runs",
            "",
            markdown_table(
                rows_sorted,
                [
                    "scientific_score",
                    "uvfits",
                    "flux_jy",
                    "prior_fwhm_uas",
                    "fov_uas",
                    "npix",
                    "selfcal_mode",
                    "reg_preset",
                    "orig_chi2_amp",
                    "orig_chi2_cphase",
                    "orig_chi2_logcamp",
                    "ring_diameter_uas",
                    "ring_width_uas",
                    "central_depression_ratio",
                    "clumpiness_score",
                    "compact90_radius_uas",
                    "required_plots_ok",
                    "flags",
                ],
                max_rows=10,
            ),
            "",
            "## Stability Summary",
            "",
            "Rows with more than one run are the most useful here because they compare the same configuration across uvfits files and/or prior-jitter restarts.",
            "",
            markdown_table(
                stability_rows,
                [
                    "median_score",
                    "flux_jy",
                    "prior_fwhm_uas",
                    "fov_uas",
                    "npix",
                    "selfcal_mode",
                    "reg_preset",
                    "n_runs",
                    "n_uvfits",
                    "n_restarts",
                    "median_orig_chi2_amp",
                    "median_orig_chi2_cphase",
                    "median_ring_diameter_uas",
                    "ring_diameter_std_uas",
                    "median_central_depression_ratio",
                    "median_clumpiness_score",
                    "centroid_scatter_uas",
                    "morphology_stable",
                    "closure_metrics_reasonable",
                ],
                max_rows=12,
            ),
            "",
            "## Representative Outputs",
            "",
        ]
    )
    if top:
        top_dir = Path(str(top.get("run_dir", "")))
        lines.extend(
            [
                f"- Best run directory: `{top_dir}`",
                f"- Reconstruction PNG: `{top_dir / (short_tag(Path(str(top.get('uvfits', 'run'))).stem) + '_recon.png')}`",
                f"- Validation table: see `*_validation_table.csv` inside the best run directory",
                f"- Validation plots: see `{top_dir / 'plots'}`",
                f"- Metadata: `{top_dir / 'run_metadata.json'}`",
            ]
        )
    else:
        lines.append("- No successful runs were available.")

    lines.extend(
        [
            "",
            "## Failure Cases",
            "",
        ]
    )
    if failures:
        for failure in failures:
            lines.append(f"- {failure.get('uvfits', '')}: {failure.get('error', '')} ({failure.get('run_dir', '')})")
    else:
        lines.append("- No failed runs were recorded.")

    lines.extend(
        [
            "",
            "## Limitations",
            "",
            "- This is an educational single-pipeline reconstruction, not an official EHT analysis.",
            "- The script does not perform full uncertainty quantification or independent imaging cross-checks.",
            "- The ring diameter estimate is a rough image-domain diagnostic, not a formal measurement.",
            "- The ranking score is heuristic and should not replace expert inspection.",
            "- Amplitude self-calibration can improve self-calibrated fits while weakening agreement with original data.",
            "- A credible result should be stable across parameter choices, uvfits files, and restart perturbations.",
            "",
            "## Next Academic Steps",
            "",
            "- Inspect the top 5-10 run images and validation plots.",
            "- Prefer configurations that remain stable across multiple uvfits files and restarts.",
            "- Compare no self-cal, phase-only self-cal, and amplitude+phase self-cal.",
            "- Report both original-observation and self-calibrated chi-square values.",
            "- Include failure cases and rejected clumpy reconstructions in the final write-up.",
            "",
        ]
    )
    report_path.write_text("\n".join(lines), encoding="utf-8")
    return report_path


def stratified_limit_configs(configs: list[tuple[Any, ...]], limit: int) -> list[tuple[Any, ...]]:
    """Pick a broad spread through the grid when runtime limits prevent full coverage."""
    if limit <= 0 or len(configs) <= limit:
        return configs

    def key(config: tuple[Any, ...]) -> tuple[str, str, str, str, str, str, str]:
        uvfits_path, flux, prior, fov, selfcal_mode, reg_preset, npix, _restart = config
        return (
            Path(uvfits_path).name,
            str(flux),
            str(prior),
            str(fov),
            str(selfcal_mode),
            str(reg_preset),
            str(npix),
        )

    buckets: dict[tuple[str, str, str, str, str, str, str], list[tuple[Any, ...]]] = {}
    for config in configs:
        buckets.setdefault(key(config), []).append(config)

    selected: list[tuple[Any, ...]] = []
    seen: set[tuple[Any, ...]] = set()
    stride_positions = [
        round(i * (len(configs) - 1) / max(limit - 1, 1))
        for i in range(limit)
    ]
    for pos in stride_positions:
        config = configs[pos]
        if config not in seen:
            selected.append(config)
            seen.add(config)
        if len(selected) >= limit:
            return selected

    bucket_keys = sorted(buckets)
    while len(selected) < limit and bucket_keys:
        next_keys: list[tuple[str, str, str, str, str, str, str]] = []
        for bucket_key in bucket_keys:
            bucket = buckets[bucket_key]
            if bucket and len(selected) < limit:
                config = bucket.pop(0)
                selected.append(config)
                seen.add(config)
            if bucket:
                next_keys.append(bucket_key)
        bucket_keys = next_keys

    if len(selected) < limit:
        for config in configs:
            if config not in seen:
                selected.append(config)
                seen.add(config)
            if len(selected) >= limit:
                break
    return selected


def write_sweep_outputs(
    sweep_dir: Path,
    args: argparse.Namespace,
    uvfits_paths: list[Path],
    configs: list[tuple[Any, ...]],
    rows: list[dict[str, Any]],
    failures: list[dict[str, str]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], Path | None]:
    rows_sorted = sorted(rows, key=lambda row: float(row.get("scientific_score", float("inf"))))
    stability_rows = summarize_stability(rows_sorted)
    write_summary_csv(sweep_dir / "sweep_summary.csv", rows, SWEEP_SUMMARY_COLUMNS)
    write_summary_csv(sweep_dir / "sweep_summary_ranked.csv", rows_sorted, SWEEP_SUMMARY_COLUMNS)
    write_summary_csv(sweep_dir / "sweep_stability_summary.csv", stability_rows, STABILITY_COLUMNS)
    report_path = None
    if args.academic_report:
        report_path = write_academic_report(
            sweep_dir,
            args,
            uvfits_paths,
            configs,
            rows_sorted,
            stability_rows,
            failures,
        )
    save_json(
        sweep_dir / "sweep_metadata.json",
        {
            "n_runs_attempted": len(configs),
            "n_success": len(rows),
            "n_failures": len(failures),
            "scientific_status": scientific_status(rows_sorted, configs),
            "summary_csv": str(sweep_dir / "sweep_summary.csv"),
            "ranked_csv": str(sweep_dir / "sweep_summary_ranked.csv"),
            "stability_csv": str(sweep_dir / "sweep_stability_summary.csv"),
            "academic_report": str(report_path) if report_path else None,
            "failures": failures,
        },
    )
    save_json(sweep_dir / "sweep_failures.json", {"failures": failures})
    return rows_sorted, stability_rows, report_path


def run_sweep(args: argparse.Namespace, data_root: Path) -> None:
    print("Running sweep preflight before creating run folders ...")
    if not run_preflight(args, data_root):
        raise RuntimeError("Sweep preflight failed; no run folders were created.")
    uvfits_paths, all_configs, configs = build_sweep_configs(args, data_root)
    if not configs:
        raise RuntimeError("Sweep grid produced zero configurations; no run folders were created.")

    base_outdir = Path(args.outdir)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    sweep_dir = base_outdir / f"{stamp}_scientific_sweep"
    sweep_dir.mkdir(parents=True, exist_ok=True)

    print(f"Running sweep with {len(configs)} configuration(s) from {len(all_configs)} possible grid points. Output: {sweep_dir}")
    rows: list[dict[str, Any]] = []
    failures: list[dict[str, str]] = []
    for index, (uvfits_path, flux, prior_fwhm, fov, selfcal_mode, reg_preset, npix, restart) in enumerate(configs, start=1):
        run_args = copy.deepcopy(args)
        run_args.sweep = False
        run_args.no_run_subdir = True
        run_args.uvfits = str(uvfits_path)
        run_args.flux_jy = flux
        run_args.prior_fwhm_uas = prior_fwhm
        run_args.fov_uas = fov
        run_args.selfcal_mode = selfcal_mode
        run_args.reg_preset = reg_preset
        run_args.npix = npix
        run_args.restart_index = restart
        if restart > 0 and run_args.prior_jitter_frac <= 0:
            run_args.prior_jitter_frac = 0.25
        run_args.random_seed = args.random_seed + restart
        apply_regularization_preset(run_args)

        run_dir = sweep_dir / (
            f"{index:03d}_f{flux:g}_p{prior_fwhm:g}_v{fov:g}_"
            f"n{npix}_{selfcal_mode}_{reg_preset}_r{restart}"
        )
        run_dir.mkdir(parents=True, exist_ok=True)
        print(f"\n=== Sweep run {index}/{len(configs)}: {run_dir.name} ===")
        try:
            metadata = run_one_logged(run_args, data_root, uvfits_path, run_dir)
            rows.append(summarize_run_for_sweep(metadata, uvfits_path, run_dir))
        except KeyboardInterrupt:
            failures.append({"run_dir": str(run_dir), "uvfits": uvfits_path.name, "error": "Interrupted by user"})
            print("\nInterrupted by user. Writing partial sweep summaries before exiting.")
            break
        except Exception as e:
            failures.append({"run_dir": str(run_dir), "uvfits": uvfits_path.name, "error": str(e)})
            print(f"FAILED: {e}")

        rows_sorted, stability_rows, report_path = write_sweep_outputs(
            sweep_dir, args, uvfits_paths, configs, rows, failures
        )

    rows_sorted, stability_rows, report_path = write_sweep_outputs(
        sweep_dir, args, uvfits_paths, configs, rows, failures
    )
    if not rows:
        print(f"\nSWEEP FAILED: 0 successful reconstructions out of {len(configs)} attempted.")
    else:
        print(f"\nSweep complete: {len(rows)} successful reconstruction(s), {len(failures)} failure(s).")
    print(f"Ranked summary: {sweep_dir / 'sweep_summary_ranked.csv'}")
    print(f"Stability summary: {sweep_dir / 'sweep_stability_summary.csv'}")
    if report_path:
        print(f"Academic report: {report_path}")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\nInterrupted by user.")
