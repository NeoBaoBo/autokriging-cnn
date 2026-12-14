"""aggregate_seeds.py -- held-out error across independent training seeds (reviewer Q1-Q11:
repeatability of retraining, not just of a fixed model's inference).

For every run (seed 42 plus the three extra seeds) report: major/minor-axis error, angle,
signed bias, test MSE at the selected checkpoint, and the best epoch. Then the mean and spread
across seeds.
"""
import json
from pathlib import Path

import numpy as np
import torch

from common import DATA, N_DIR, RangeNet, WORK, fibonacci_sphere, load_case, \
    tensor_metrics, zscore_case

DEVICE = "cuda"
OUT = WORK / "analysis"
RUNS = [("seed42", WORK / "runs" / "sph_full")] + \
       [(f"seed{s}", WORK / "runs" / f"sph_full_s{s}") for s in (43, 44, 45)]


def main():
    man = json.loads((WORK / "manifest.json").read_text(encoding="utf-8"))
    cases = [DATA / c for c in man["cases"]]
    te = man["spherical_only"]["test_common"]
    directions = fibonacci_sphere(N_DIR)

    xs, ys = [], []
    for i in te:
        idw, mask, ranges, _ = load_case(cases[i])
        xs.append(zscore_case(idw, mask))
        ys.append(ranges)
    x_te, y_te = np.stack(xs), np.stack(ys)
    xb = torch.from_numpy(x_te)

    rows = []
    for label, run in RUNS:
        ckpt = run / "best_model.pth"
        if not ckpt.exists():
            print(f"skip (missing): {label}")
            continue
        model = RangeNet(out_dim=N_DIR).to(DEVICE)
        model.load_state_dict(torch.load(ckpt, weights_only=True))
        model.eval()
        preds = []
        with torch.no_grad():
            for i in range(0, len(xb), 64):
                preds.append(model(xb[i:i + 64].to(DEVICE)).cpu().numpy())
        pred = np.concatenate(preds)
        mse = float(np.mean((pred - y_te) ** 2))
        errs, angs, bias = [], [], []
        for pf, tf in zip(pred, y_te):
            e, ang, ap, at = tensor_metrics(pf, tf, directions, psd=False)
            errs.append(e)
            angs.append(ang)
            bias.append((ap[0] - at[0]) / at[0])
        errs = np.asarray(errs)
        info = {}
        report = run / "eval_report.json"
        if report.exists():
            info = json.loads(report.read_text(encoding="utf-8"))
        rows.append({
            "run": label,
            "best_epoch": info.get("best_epoch"),
            "best_val": info.get("best_val"),
            "test_mse": mse,
            "major": float(errs[:, 0].mean()),
            "mid": float(errs[:, 1].mean()),
            "min": float(errs[:, 2].mean()),
            "major_median": float(np.median(errs[:, 0])),
            "angle_median": float(np.median(angs)),
            "bias": float(np.mean(bias)),
        })
        print(f"{label:8s} epoch={rows[-1]['best_epoch']:>4}  testMSE={mse:7.2f}  "
              f"major={rows[-1]['major']:6.1%} (med {rows[-1]['major_median']:5.1%})  "
              f"mid={rows[-1]['mid']:6.1%}  min={rows[-1]['min']:6.1%}  "
              f"angle={rows[-1]['angle_median']:5.1f}  bias={rows[-1]['bias']:+.1%}", flush=True)

    if len(rows) >= 2:
        print("\nacross-seed summary:")
        for k in ("major", "major_median", "mid", "min", "angle_median", "test_mse"):
            vals = [r[k] for r in rows]
            if k in ("angle_median", "test_mse"):
                print(f"  {k:14s} mean={np.mean(vals):7.2f}  sd={np.std(vals, ddof=1):6.2f}")
            else:
                print(f"  {k:14s} mean={np.mean(vals):7.2%}  sd={np.std(vals, ddof=1):6.2%}")

    (OUT / "seed_variability.json").write_text(json.dumps(rows, indent=1), encoding="utf-8")
    print(f"\nwritten -> {OUT / 'seed_variability.json'}")


if __name__ == "__main__":
    main()
