"""loss_at_checkpoint.py -- train / validation / test loss at the selected checkpoint for every
seed (reviewer Q11: the gap must be reported at one checkpoint, not across different epochs).
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from common import DATA, N_DIR, RangeNet, WORK, load_case, zscore_case

DEVICE = "cuda"
RUNS = [("seed42", WORK / "runs" / "sph_full")] + \
       [(f"seed{s}", WORK / "runs" / f"sph_full_s{s}") for s in (43, 44, 45)]
OUT = WORK / "analysis"


def main():
    man = json.loads((WORK / "manifest.json").read_text(encoding="utf-8"))
    cases = [DATA / c for c in man["cases"]]
    te = man["spherical_only"]["test_common"]
    xs, ys = [], []
    for i in te:
        idw, mask, ranges, _ = load_case(cases[i])
        xs.append(zscore_case(idw, mask))
        ys.append(ranges)
    x_te = torch.from_numpy(np.stack(xs))
    y_te = torch.from_numpy(np.stack(ys))

    rows = []
    for label, run in RUNS:
        rep = json.loads((run / "eval_report.json").read_text(encoding="utf-8"))
        best_epoch = rep["best_epoch"]
        hist = pd.read_csv(run / "history.csv")
        row = hist[hist["epoch"] == best_epoch]
        train_loss = float(row["train_loss"].iloc[0]) if len(row) else float("nan")
        val_loss = float(row["val_loss"].iloc[0]) if len(row) and "val_loss" in row else float("nan")
        model = RangeNet(out_dim=N_DIR).to(DEVICE)
        model.load_state_dict(torch.load(run / "best_model.pth", weights_only=True))
        model.eval()
        tot, n = 0.0, 0
        with torch.no_grad():
            for i in range(0, len(x_te), 64):
                xb, yb = x_te[i:i + 64].to(DEVICE), y_te[i:i + 64].to(DEVICE)
                tot += float(((model(xb) - yb) ** 2).mean()) * len(xb)
                n += len(xb)
        rows.append({"run": label, "best_epoch": best_epoch, "train_loss": train_loss,
                     "val_loss": val_loss, "test_loss": tot / n,
                     "val_over_train": val_loss / train_loss if train_loss else None,
                     "test_over_val": (tot / n) / val_loss if val_loss else None})
        print(f"{label:8s} epoch={best_epoch:4d}  train={train_loss:7.2f}  "
              f"val={val_loss:7.2f}  test={tot / n:7.2f}  "
              f"val/train={val_loss / train_loss:5.2f}  test/val={(tot / n) / val_loss:4.2f}",
              flush=True)

    df = pd.DataFrame(rows)
    df.to_csv(OUT / "loss_at_checkpoint.csv", index=False, encoding="utf-8-sig")
    print(f"\nwritten -> {OUT / 'loss_at_checkpoint.csv'}")


if __name__ == "__main__":
    main()
