"""run_inference.py -- minimal inference example for the released spherical-only checkpoint.

Runs the 3D CNN on one synthetic case (example/case_000000), recovers the anisotropy tensor
and axis lengths, and compares them with the generating parameters.

    python example/run_inference.py
"""
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from model import (  # noqa: E402
    N_DIR, RangeNet, angle_between, fibonacci_sphere,
    fit_tensor_psd, tensor_to_axes_angles_psd,
)


def load_and_normalize(case_dir: Path):
    idw = np.load(case_dir / "idw_grid.npy").astype(np.float32)
    mask = np.load(case_dir / "mask_grid.npy").astype(np.float32)
    valid = mask > 0.5
    mu = float(idw[valid].mean())
    sd = float(idw[valid].std()) or 1.0
    idw[valid] = (idw[valid] - mu) / sd
    idw[~valid] = 0.0
    return np.stack([idw, mask], axis=0), mask


def main():
    case = Path(__file__).resolve().parent / "case_000000"
    x, mask = load_and_normalize(case)
    params = json.loads((case / "parameters.json").read_text(encoding="utf-8"))

    model = RangeNet(out_dim=N_DIR)
    state = torch.load(ROOT / "weights" / "best_model.pth", map_location="cpu", weights_only=True)
    model.load_state_dict(state)
    model.eval()

    with torch.no_grad():
        pred = model(torch.from_numpy(x[None])).numpy()[0]

    directions = fibonacci_sphere(N_DIR)
    D = fit_tensor_psd(directions, pred)
    axes_pred, vecs_pred = tensor_to_axes_angles_psd(D)

    # true axes in descending order (major, intermediate, minor); parameters.json stores
    # major, minor (intermediate) and vertical (smallest)
    axes_true = np.array([params["major"], params["minor"], params["vertical"]], dtype=float)

    rel = np.abs(axes_pred - axes_true) / axes_true
    print("case:", case.name, "| model type:", params.get("model_type"))
    print("predicted 64 directional ranges: min %.1f  max %.1f  median %.1f m"
          % (pred.min(), pred.max(), np.median(pred)))
    print("predicted axes (major/intermediate/minor, model units): %.1f / %.1f / %.1f"
          % tuple(axes_pred))
    print("true axes      (major/intermediate/minor, model units): %.1f / %.1f / %.1f"
          % tuple(axes_true))
    print("relative axis errors: %.1f%% / %.1f%% / %.1f%%  (major / intermediate / minor)"
          % tuple(100 * rel))
    print("predicted major-axis range: %.1f m  (field scale, x3: %.1f m)"
          % (axes_pred[0], 3 * axes_pred[0]))
    print("note: field scale = model scale x 3 (training fields are the deposit geometry scaled by 1/3)")
    print("orientation of major axis (unit vector, model frame):",
          np.round(vecs_pred[:, 0], 3))


if __name__ == "__main__":
    main()
