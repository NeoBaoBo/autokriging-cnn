"""common.py -- shared utilities for the spherical-only retraining experiment.

The model/tensor utilities live in model.py at the repository root; the retrained
model is architecturally identical to the v10 model.
"""
import json
import sys
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

CODE = Path(__file__).resolve().parent.parent
DATA = Path(__file__).resolve().parent / "synthetic_data_v10"
V10_MODEL = CODE / "weights" / "best_model.pth"
WORK = Path(__file__).resolve().parent

if str(CODE) not in sys.path:
    sys.path.insert(0, str(CODE))

from model import (  # noqa: E402
    N_DIR,
    RangeNet,
    angle_between,
    fibonacci_sphere,
    fit_anisotropy_tensor,
    fit_tensor_psd,
    tensor_to_axes_angles,
    tensor_to_axes_angles_psd,
)

__all__ = [
    "CODE", "DATA", "V10_MODEL", "WORK", "N_DIR", "RangeNet",
    "angle_between", "fibonacci_sphere", "fit_anisotropy_tensor", "fit_tensor_psd",
    "tensor_to_axes_angles", "tensor_to_axes_angles_psd",
    "SphericalDataset", "load_case", "zscore_case", "tensor_metrics", "baselines",
]


def load_case(case_dir: Path):
    """Load one case: (idw, mask, ranges, parameters) without any normalization."""
    case_dir = Path(case_dir)
    idw = np.load(case_dir / "idw_grid.npy").astype(np.float32)
    mask = np.load(case_dir / "mask_grid.npy").astype(np.float32)
    ranges = np.load(case_dir / "ranges.npy").astype(np.float32)
    with open(case_dir / "parameters.json", encoding="utf-8") as f:
        params = json.load(f)
    return idw, mask, ranges, params


def zscore_case(idw: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """z-score the valid voxels; identical to the v10 training / inference path."""
    idw = idw.astype(np.float32).copy()
    valid = mask > 0.5
    if np.any(valid):
        mu = float(idw[valid].mean())
        sd = float(idw[valid].std())
        if sd < 1e-6:
            sd = 1.0
        idw[valid] = (idw[valid] - mu) / sd
    idw[~valid] = 0.0
    return np.stack([idw, mask.astype(np.float32)], axis=0)


class SphericalDataset(Dataset):
    """Dataset over an explicit list of case directories (manifest-driven)."""

    def __init__(self, case_dirs):
        self.cases = [Path(p) for p in case_dirs]

    def __len__(self):
        return len(self.cases)

    def __getitem__(self, idx):
        idw, mask, ranges, params = load_case(self.cases[idx])
        x = zscore_case(idw, mask)
        return (
            torch.from_numpy(x),
            torch.from_numpy(ranges),
            (params["azimuth"], params["dip"], params["plunge"]),
            str(self.cases[idx]),
        )


def tensor_metrics(pred_ranges, true_ranges, directions, psd=True):
    """Axis-length relative errors and major-axis angle error for one field.

    psd=True uses the Cholesky/positive-definite fit described in the paper;
    psd=False reproduces the unconstrained least-squares fit used by the v10
    training script (reported in the published Table 1).
    """
    if psd:
        D_p = fit_tensor_psd(directions, pred_ranges)
        D_t = fit_tensor_psd(directions, true_ranges)
        a_p, v_p = tensor_to_axes_angles_psd(D_p)
        a_t, v_t = tensor_to_axes_angles_psd(D_t)
    else:
        D_p = fit_anisotropy_tensor(directions, pred_ranges)
        D_t = fit_anisotropy_tensor(directions, true_ranges)
        a_p, v_p = tensor_to_axes_angles(D_p)
        a_t, v_t = tensor_to_axes_angles(D_t)
    axis_err = np.abs(a_p - a_t) / a_t
    ang = angle_between(v_p[:, 0], v_t[:, 0])
    return axis_err, ang, a_p, a_t


def baselines(train_ranges: np.ndarray, test_ranges: np.ndarray, directions) -> dict:
    """Prior-only baselines evaluated on the same held-out fields (reviewer Q2).

    All baselines predict 64 directional ranges; the axis errors are computed with
    exactly the same tensor pipeline as the CNN, so the comparison is paired.
    """
    out = {}

    # 1) constant major-range prior: 75 m (midpoint of the 50-100 m training prior)
    out["const_75"] = _eval_constant(np.full(64, 75.0, dtype=np.float32), test_ranges, directions)

    # 2) training-set mean / median of the 64-direction labels
    out["train_mean_64"] = _eval_constant(train_ranges.mean(axis=0), test_ranges, directions)
    out["train_median_64"] = _eval_constant(np.median(train_ranges, axis=0).astype(np.float32),
                                            test_ranges, directions)

    # 3) scalar training mean / median of the major range (isotropic predictor)
    major = train_ranges.max(axis=1)
    for name, val in (("scalar_train_mean", float(major.mean())),
                      ("scalar_train_median", float(np.median(major)))):
        out[name] = _eval_constant(np.full(64, val, dtype=np.float32), test_ranges, directions)
    return out


def _eval_constant(pred_vec, test_ranges, directions):
    errs, angs = [], []
    for true_r in test_ranges:
        axis_err, ang, _, _ = tensor_metrics(pred_vec, true_r, directions, psd=True)
        errs.append(axis_err)
        angs.append(ang)
    errs = np.asarray(errs)
    return {
        "axis_err": errs.mean(axis=0).tolist(),
        "major_err": float(errs[:, 0].mean()),
        "angle_mean": float(np.mean(angs)),
    }
