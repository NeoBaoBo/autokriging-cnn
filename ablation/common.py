"""common.py -- shared utilities for the IDW ablation study."""
import json
import sys
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

REPO = Path(__file__).resolve().parents[1] / "autokriging-cnn-main"
sys.path.insert(0, str(REPO))
from AutoKrigingNN import (  # noqa: E402
    N_DIR, fibonacci_sphere, fit_tensor_psd, tensor_to_axes_angles, angle_between,
)

INPUT_SIZE = (32, 32, 32)
DIRECTIONS = fibonacci_sphere(N_DIR)

# (label, k, p) -- the canonical setting of the released code is k=12, p=2
OPERATORS = [
    ("NN (k=1)", 1, 2.0),
    ("IDW k=4, p=2", 4, 2.0),
    ("IDW k=8, p=2", 8, 2.0),
    ("IDW k=12, p=2 (canonical)", 12, 2.0),
    ("IDW k=24, p=2", 24, 2.0),
    ("IDW k=48, p=2", 48, 2.0),
    ("IDW k=12, p=1", 12, 1.0),
    ("IDW k=12, p=3", 12, 3.0),
    ("IDW k=12, p=0.5", 12, 0.5),
]
CANONICAL_LABEL = "IDW k=12, p=2 (canonical)"
K_MAX = 48


# ------------------------------------------------------------------ io
def list_cases(data_dir):
    root = Path(data_dir)
    cases = sorted(root.glob("case_*"))
    out = {"train": [], "val": [], "test": []}
    for c in cases:
        with open(c / "parameters.json", encoding="utf-8") as f:
            p = json.load(f)
        out[p.get("split", "train")].append(c)
    return out


def load_tensor(case_dir, grid_name, mask_name="mask_grid.npy"):
    g = np.load(Path(case_dir) / grid_name).astype(np.float32)
    m = np.load(Path(case_dir) / mask_name).astype(np.float32)
    valid = m > 0.5
    if np.any(valid):
        mu, sd = g[valid].mean(), g[valid].std()
        g[valid] = (g[valid] - mu) / (sd if sd > 1e-6 else 1.0)
    g[~valid] = 0.0
    return np.stack([g, m], axis=0), valid


# ------------------------------------------------------------- voxelize
def voxel_grids(drill, target_shape=INPUT_SIZE, specs=None, k_max=K_MAX):
    """One k_max query -> {label: grid} plus the mask (mask is operator independent)."""
    specs = specs or OPERATORS
    coords = drill[:, :3].astype(np.float64)
    values = drill[:, 3].astype(np.float64)
    lo, hi = coords.min(axis=0), coords.max(axis=0)
    axes = [np.linspace(lo[i], hi[i], target_shape[i], dtype=np.float64) for i in range(3)]
    gx, gy, gz = np.meshgrid(*axes, indexing="ij")
    pts = np.stack([gx.ravel(), gy.ravel(), gz.ravel()], axis=1)

    tree = cKDTree(coords)
    kq = int(min(k_max, len(coords)))
    dists, idxs = tree.query(pts, k=kq)
    if kq == 1:
        dists, idxs = dists[:, None], idxs[:, None]
    dists = np.maximum(dists, 1e-6)
    nbr = values[idxs]

    nearest = dists[:, 0]
    mask = (nearest <= np.percentile(nearest, 70)).astype(np.float32).reshape(target_shape)

    grids = {}
    for label, k, p in specs:
        kk = int(min(k, kq))
        w = 1.0 / (dists[:, :kk] ** p)
        grids[label] = (np.sum(w * nbr[:, :kk], axis=1) / np.sum(w, axis=1)).reshape(target_shape)
    return grids, mask, axes


def normalise(grid, mask):
    g = np.asarray(grid, dtype=np.float32).copy()
    valid = mask > 0.5
    if np.any(valid):
        mu, sd = g[valid].mean(), g[valid].std()
        g[valid] = (g[valid] - mu) / (sd if sd > 1e-6 else 1.0)
    g[~valid] = 0.0
    return g


def sample_field(field, spacing, axes):
    """Sample the parent field at the voxel centres defined by `axes`."""
    idx = [np.clip(np.round(a / sp).astype(int), 0, n - 1)
           for a, sp, n in zip(axes, spacing, field.shape)]
    return field[np.ix_(idx[0], idx[1], idx[2])].astype(np.float64)


# ---------------------------------------------------------------- bias
def variogram_profile(vals, valid=None, max_lag=8):
    """Normalised omni-directional semivariogram along the three lattice axes.

    Returns {axis: gamma_norm} profiles of length max_lag (lag index 0 = 1 voxel).
    Normalised by the profile at the longest lag, so that the *shape* of the
    short-lag variogram is compared; the global variance has already been removed
    by the z-score normalisation used as network input.
    """
    v = np.asarray(vals, dtype=np.float64)
    if valid is not None:
        v = np.where(valid, v, np.nan)
    out = {}
    for ax, name in enumerate("xyz"):
        n = v.shape[ax]
        prof = []
        for lag in range(1, max_lag + 1):
            if lag >= n:
                prof.append(np.nan)
                continue
            a = np.take(v, np.arange(0, n - lag), axis=ax)
            b = np.take(v, np.arange(lag, n), axis=ax)
            d = a - b
            prof.append(0.5 * np.nanmean(d * d))
        out[name] = np.asarray(prof)
    return out


def normalised_profile(profile):
    out = {}
    for k, p in profile.items():
        p = np.asarray(p, dtype=np.float64)
        ref = np.nanmax(p) if np.isfinite(np.nanmax(p)) else np.nan
        out[k] = p / ref if ref and ref > 0 else p
    return out


def variogram_distortion(profile_recon, profile_true, n_use=5):
    """Mean relative distortion of the normalised short-lag variogram."""
    a = normalised_profile(profile_recon)
    b = normalised_profile(profile_true)
    diffs = []
    for k in "xyz":
        pa, pb = a[k][:n_use], b[k][:n_use]
        ok = np.isfinite(pa) & np.isfinite(pb) & (pb > 0.05)
        if np.any(ok):
            diffs.append(np.abs(pa[ok] - pb[ok]) / pb[ok])
    return float(np.mean(np.concatenate(diffs))) if diffs else float("nan")


# --------------------------------------------------------------- errors
def axis_errors(pred_ranges, true_ranges):
    """(major, semi-major, minor) relative axis errors, pooled over a batch."""
    errs = []
    angs = []
    for pr, tr in zip(np.atleast_2d(pred_ranges), np.atleast_2d(true_ranges)):
        a_p, v_p = tensor_to_axes_angles(fit_tensor_psd(DIRECTIONS, pr))
        a_t, v_t = tensor_to_axes_angles(fit_tensor_psd(DIRECTIONS, tr))
        errs.append(np.abs(a_p - a_t) / a_t)
        angs.append(angle_between(v_p[:, 0], v_t[:, 0]))
    errs = np.asarray(errs)
    return errs.mean(axis=0), np.asarray(angs)
