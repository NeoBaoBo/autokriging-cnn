"""train_sph_full.py -- spherical-only training on the full spherical pool
(1000 v10 spherical + 2000 newly generated), evaluated on the common held-out set.
"""
import argparse
import csv
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

from common import (N_DIR, RangeNet, WORK, fibonacci_sphere, load_case,
                    tensor_metrics, zscore_case)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
LOG = None


def log(msg):
    line = f"[{time.strftime('%H:%M:%S')}] {msg}"
    print(line, flush=True)
    if LOG:
        with open(LOG, "a", encoding="utf-8") as f:
            f.write(line + "\n")


def preload(entries):
    xs, ys = [], []
    for d, c in entries:
        idw, mask, ranges, _ = load_case(Path(d) / c)
        xs.append(zscore_case(idw, mask))
        ys.append(ranges)
    return np.stack(xs), np.stack(ys).astype(np.float32)


def eval_loss(model, loader):
    model.eval()
    tot, n = 0.0, 0
    with torch.no_grad():
        for x, y in loader:
            tot += F.mse_loss(model(x.to(DEVICE)), y.to(DEVICE)).item() * x.size(0)
            n += x.size(0)
    return tot / n


def predict(model, x):
    model.eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(x), 64):
            out.append(model(torch.from_numpy(x[i:i + 64]).to(DEVICE)).cpu().numpy())
    return np.concatenate(out)


def robust(v):
    v = np.asarray(v, float)
    return {"mean": float(v.mean()), "median": float(np.median(v)),
            "p90": float(np.percentile(v, 90)), "outlier_gt50": float(np.mean(v > 0.5))}


def main():
    global LOG
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=300)
    ap.add_argument("--batch_size", type=int, default=32)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--tag", default="sph_full")
    ap.add_argument("--eval_every", type=int, default=5)
    args = ap.parse_args()

    run = WORK / "runs" / args.tag
    run.mkdir(parents=True, exist_ok=True)
    LOG = run / "train.log"
    LOG.write_text("", encoding="utf-8")
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    man = json.loads((WORK / "manifest_full.json").read_text(encoding="utf-8"))
    tr_e = [tuple(x) for x in man["train"]]
    va_e = [tuple(x) for x in man["val"]]
    te_e = [tuple(x) for x in man["test_common"]]
    log(f"device={DEVICE} train={len(tr_e)} val={len(va_e)} test={len(te_e)}")

    t0 = time.time()
    x_tr, y_tr = preload(tr_e)
    x_va, y_va = preload(va_e)
    x_te, y_te = preload(te_e)
    log(f"preloaded {time.time() - t0:.1f}s  train={x_tr.shape}")

    tr_loader = DataLoader(TensorDataset(torch.from_numpy(x_tr), torch.from_numpy(y_tr)),
                           batch_size=args.batch_size, shuffle=True)
    va_loader = DataLoader(TensorDataset(torch.from_numpy(x_va), torch.from_numpy(y_va)),
                           batch_size=64)
    model = RangeNet(out_dim=N_DIR).to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs, eta_min=1e-5)

    best_val, best_ep, hist = float("inf"), 0, []
    for ep in range(1, args.epochs + 1):
        model.train()
        tot = 0.0
        for x, y in tr_loader:
            x, y = x.to(DEVICE), y.to(DEVICE)
            opt.zero_grad()
            loss = F.mse_loss(model(x), y)
            loss.backward()
            opt.step()
            tot += loss.item()
        sched.step()
        tr = tot / len(tr_loader)
        rec = {"epoch": ep, "train_loss": tr, "lr": opt.param_groups[0]["lr"]}
        if ep % args.eval_every == 0 or ep == args.epochs:
            va = eval_loss(model, va_loader)
            rec["val_loss"] = va
            if va < best_val - 1e-4:
                best_val, best_ep = va, ep
                torch.save(model.state_dict(), run / "best_model.pth")
            if ep % 20 == 0 or ep == args.epochs:
                log(f"  epoch {ep:3d}: train={tr:.2f} val={va:.2f} (best {best_val:.2f} @ {best_ep})")
        hist.append(rec)
    with open(run / "history.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["epoch", "train_loss", "val_loss", "lr"])
        w.writeheader()
        for r in hist:
            w.writerow(r)
    log(f"best epoch {best_ep} val {best_val:.2f} train {(time.time() - t0) / 60:.1f} min")

    model.load_state_dict(torch.load(run / "best_model.pth", weights_only=True))
    directions = fibonacci_sphere(N_DIR)
    pred = predict(model, x_te)
    rows = []
    for k in range(len(te_e)):
        e, ang, ap, at = tensor_metrics(pred[k], y_te[k], directions, psd=False)
        rows.append({"case": te_e[k][1], "e_major": float(e[0]), "e_mid": float(e[1]),
                     "e_min": float(e[2]), "angle": float(ang),
                     "major_true": float(at[0]), "major_pred": float(ap[0]),
                     "signed_major": float((ap[0] - at[0]) / at[0]),
                     "aniso": float(max(at) / min(at))})
    s = robust([r["e_major"] for r in rows])
    report = {"tag": args.tag, "best_epoch": best_ep, "best_val": best_val,
              "n_train": len(tr_e), "n_test": len(te_e),
              "major": s, "mid": robust([r["e_mid"] for r in rows]),
              "min": robust([r["e_min"] for r in rows]),
              "angle_median": float(np.median([r["angle"] for r in rows])),
              "bias": float(np.mean([r["signed_major"] for r in rows]))}
    log(f"held-out 104 spherical: mean={s['mean']:.1%} median={s['median']:.1%} "
        f"p90={s['p90']:.1%} angle_med={report['angle_median']:.1f}deg bias={report['bias']:+.1%}")
    (run / "eval_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    with open(run / "per_field.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    log(f"artifacts -> {run}")


if __name__ == "__main__":
    main()
