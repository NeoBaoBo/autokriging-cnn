"""ablate.py -- inference-time ablation of the interpolation operator.

For every evaluation field the same drillhole samples are re-voxelized with nine
interpolation operators (nearest neighbour, IDW with five neighbourhood sizes
and three weighting exponents) and fed to one trained network.  Three things are
measured:

1. accuracy    -- axis-length errors of the recovered range against the true
                  ranges of the parent random field;
2. sensitivity -- change of the predicted major range with respect to the
                  canonical operator (IDW, k = 12, p = 2);
3. raw bias    -- how much the operator itself distorts the data, measured
                  without the network: variance attenuation, distortion of the
                  normalised short-lag variogram, and the apparent range that a
                  naive fit would return.

The same sweep is repeated on irregular drilling layouts (jittered hole
positions, missing holes, variable sampling intervals) to quantify the
distribution-shift risk.

Usage:
    python ablate.py --model models/canonical/best.pt --train_grid canonical --out results/canonical
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

import common
from common import OPERATORS, CANONICAL_LABEL, DIRECTIONS
from AutoKrigingNN import AutoKrigingNN, N_DIR, DEVICE, fit_tensor_psd, tensor_to_axes_angles

RAW_SPACING = (5.0, 5.0, 3.0)
MAX_LAG = 8


# ------------------------------------------------------------------ helpers
def crossing_lag(prof, spacing, level=0.8):
    """Lag (metres) at which the normalised semivariogram first reaches `level`."""
    x = np.arange(1, MAX_LAG + 1, dtype=float) * spacing
    y = np.asarray(prof, dtype=float)
    for i in range(len(y)):
        if not np.isfinite(y[i]) or y[i] < level:
            continue
        if i == 0:
            return float(x[0])
        y0, y1 = y[i - 1], y[i]
        if not np.isfinite(y0) or y1 <= y0:
            return float(x[i])
        return float(x[i - 1] + (level - y0) / (y1 - y0) * (x[i] - x[i - 1]))
    return float(x[-1])


def bias_metrics(grid, truth, mask, axes):
    """Operator-induced distortion, measured without the network."""
    valid = mask > 0.5
    vg = grid[valid].astype(np.float64)
    vt = truth[valid].astype(np.float64)
    var_ratio = float(vg.var() / vt.var()) if vt.var() > 0 else float("nan")

    pg = common.variogram_profile(grid, valid, MAX_LAG)
    pt = common.variogram_profile(truth, valid, MAX_LAG)
    ng = common.normalised_profile(pg)
    nt = common.normalised_profile(pt)

    spacings = [float(axes[i][1] - axes[i][0]) for i in range(3)]
    ratios = []
    for sp, name in zip(spacings, "xyz"):
        cg = crossing_lag(ng[name], sp)
        ct = crossing_lag(nt[name], sp)
        if ct > 0:
            ratios.append(cg / ct)
    return {"var_ratio": var_ratio,
            "vgm_distortion": common.variogram_distortion(pg, pt),
            "apparent_range_ratio": float(np.mean(ratios)) if ratios else float("nan")}


def predict(model, grid, mask):
    g = common.normalise(grid, mask)
    x = np.stack([g, mask], axis=0)[None].astype(np.float32)
    with torch.no_grad():
        return model(torch.from_numpy(x).to(DEVICE)).cpu().numpy()[0]


def axes_of(ranges):
    a, _ = tensor_to_axes_angles(fit_tensor_psd(DIRECTIONS, ranges))
    return a


def simulate_irregular(field, seed, hole_spacing=32.0, sample_interval_z=1.0,
                       missing_rate=0.05, depth_ratio=0.8, jitter=0.45):
    rng = np.random.default_rng(seed)
    dx, dy, dz = RAW_SPACING
    nx, ny, nz = field.shape
    lx, ly, lz = nx * dx, ny * dy, nz * dz
    rec = []
    for xh in np.arange(0, lx, hole_spacing):
        for yh in np.arange(0, ly, hole_spacing):
            if rng.random() < 0.10:                       # missing hole
                continue
            xj = float(np.clip(xh + rng.uniform(-jitter, jitter) * hole_spacing, 0, lx))
            yj = float(np.clip(yh + rng.uniform(-jitter, jitter) * hole_spacing, 0, ly))
            z_step = sample_interval_z * rng.uniform(0.8, 1.25)
            for zc in np.arange(0, lz * rng.uniform(0.70, depth_ratio), z_step):
                if rng.random() < missing_rate:
                    continue
                ix = min(int(xj / dx), nx - 1)
                iy = min(int(yj / dy), ny - 1)
                iz = min(int(zc / dz), nz - 1)
                rec.append([xj, yj, zc, float(field[ix, iy, iz])])
    return np.asarray(rec, dtype=np.float32)


def row(case, layout, label, pred, true_r, grid, truth, mask, axes, can_major):
    err, ang = common.axis_errors(pred, true_r)
    a = axes_of(pred)
    b = bias_metrics(grid, truth, mask, axes)
    return {
        "case": case, "layout": layout, "operator": label,
        "dir_rmse": float(np.sqrt(np.mean((pred - true_r) ** 2))),
        "err_major": float(err[0]), "err_semi": float(err[1]), "err_minor": float(err[2]),
        "angle_err": float(ang.mean()),
        "pred_major_m": float(a[0]),
        "delta_major": float((a[0] - can_major) / can_major) if can_major else float("nan"),
        **b,
    }


# --------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data_eval")
    ap.add_argument("--model", default="models/canonical/best.pt")
    ap.add_argument("--train_grid", default="canonical")
    ap.add_argument("--out", default="results/canonical")
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    model = AutoKrigingNN(out_dim=N_DIR).to(DEVICE)
    model.load_state_dict(torch.load(args.model, map_location=DEVICE, weights_only=True))
    model.eval()

    cases = sorted(Path(args.data).glob("case_*"))
    if args.limit:
        cases = cases[: args.limit]
    labels = [o[0] for o in OPERATORS]
    print(f"{len(cases)} evaluation fields | model trained on '{args.train_grid}' | "
          f"{len(labels)} operators", flush=True)

    rec = []
    for ci, c in enumerate(cases):
        drill = np.load(c / "drillholes.npy")
        field = np.load(c / "field_raw.npy")
        true_r = np.load(c / "ranges.npy")
        with open(c / "parameters.json", encoding="utf-8") as f:
            meta = json.load(f)
        axes = [np.asarray(a) for a in meta["axes"]]
        truth = common.sample_field(field, RAW_SPACING, axes)

        # ---------------- regular layout (canonical sampling)
        grids, mask, gaxes = common.voxel_grids(drill, specs=OPERATORS)
        can_major = axes_of(predict(model, grids[CANONICAL_LABEL], mask))[0]
        for label in labels:
            pred = predict(model, grids[label], mask)
            rec.append(row(c.name, "regular", label, pred, true_r,
                           grids[label], truth, mask, gaxes, can_major))

        # ---------------- irregular drilling layout
        drill_i = simulate_irregular(field, seed=abs(hash(c.name)) % 100003)
        grids_i, mask_i, gaxes_i = common.voxel_grids(drill_i, specs=OPERATORS)
        can_i = axes_of(predict(model, grids_i[CANONICAL_LABEL], mask_i))[0]
        for label in labels:
            pred = predict(model, grids_i[label], mask_i)
            rec.append(row(c.name, "irregular", label, pred, true_r,
                           grids_i[label], truth, mask_i, gaxes_i, can_i))

        if (ci + 1) % 25 == 0:
            print(f"  {ci + 1}/{len(cases)}", flush=True)

    df = pd.DataFrame(rec)
    df.to_csv(out / "per_case.csv", index=False)
    agg = (df.groupby(["layout", "operator"])
             .agg(n=("case", "count"),
                  dir_rmse=("dir_rmse", "mean"),
                  err_major=("err_major", "mean"),
                  err_semi=("err_semi", "mean"),
                  err_minor=("err_minor", "mean"),
                  angle_err=("angle_err", "mean"),
                  abs_delta_major=("delta_major", lambda s: s.abs().mean()),
                  var_ratio=("var_ratio", "mean"),
                  vgm_distortion=("vgm_distortion", "mean"),
                  apparent_range_ratio=("apparent_range_ratio", "mean"))
             .reset_index())
    # keep the canonical operator first inside each block
    order = {l: i for i, l in enumerate(labels)}
    agg["_o"] = agg.operator.map(order)
    agg = agg.sort_values(["layout", "_o"]).drop(columns="_o")
    agg.to_csv(out / "summary.csv", index=False)
    print(agg.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    with open(out / "summary.json", "w") as f:
        json.dump({"model": args.model, "train_grid": args.train_grid,
                   "n_cases": len(cases), "rows": agg.to_dict(orient="records")}, f, indent=2)


if __name__ == "__main__":
    main()
