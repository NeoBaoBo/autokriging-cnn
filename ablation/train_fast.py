"""train_fast.py -- train AutoKrigingNN on an in-memory copy of the ablation data.

Identical hyper-parameters to the released CNN_train.py (AdamW, lr 1e-3,
weight decay 1e-4, batch 32, 300 epochs, cosine annealing to 1e-5), but the
whole dataset is pre-loaded and kept on the GPU, which removes the per-sample
.npy I/O that dominates the original script.

The only parameter that changes between runs is the interpolation operator used
to build the input grid (canonical / nn / smooth), which is exactly the
train-time half of the ablation.

Usage:
    python train_fast.py --data data_train --grid canonical --out models/canonical
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

import common
from common import REPO
from AutoKrigingNN import AutoKrigingNN, N_DIR, DEVICE  # noqa: E402


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def load_all(data_dir, grid_name):
    cases = sorted(Path(data_dir).glob("case_*"))
    n = len(cases)
    X = np.zeros((n, 2, *common.INPUT_SIZE), dtype=np.float32)
    Y = np.zeros((n, N_DIR), dtype=np.float32)
    for i, c in enumerate(cases):
        g = np.load(c / f"{grid_name}.npy")
        m = np.load(c / "mask_grid.npy")
        X[i, 0] = common.normalise(g, m)
        X[i, 1] = m
        Y[i] = np.load(c / "ranges.npy")
    return X, Y


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data_train")
    ap.add_argument("--grid", default="canonical", choices=["canonical", "nn", "smooth"])
    ap.add_argument("--out", default=None)
    ap.add_argument("--epochs", type=int, default=300)
    ap.add_argument("--batch_size", type=int, default=32)
    ap.add_argument("--val_frac", type=float, default=0.15)
    ap.add_argument("--eval_every", type=int, default=5)
    args = ap.parse_args()

    out = Path(args.out or f"models/{args.grid}")
    out.mkdir(parents=True, exist_ok=True)
    log(f"loading {args.data} with input grid '{args.grid}' ...")
    X, Y = load_all(args.data, args.grid)
    n = len(X)
    n_tr = int(n * (1 - args.val_frac))
    log(f"{n} cases -> train {n_tr}, val {n - n_tr}")

    Xtr = torch.from_numpy(X[:n_tr]).to(DEVICE)
    Ytr = torch.from_numpy(Y[:n_tr]).to(DEVICE)
    Xva = torch.from_numpy(X[n_tr:]).to(DEVICE)
    Yva = torch.from_numpy(Y[n_tr:]).to(DEVICE)

    torch.backends.cudnn.benchmark = True
    model = AutoKrigingNN(out_dim=N_DIR).to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs, eta_min=1e-5)

    g = torch.Generator(device=DEVICE).manual_seed(42)
    hist = []
    best = {"val": float("inf"), "epoch": -1}
    t0 = time.time()
    for ep in range(1, args.epochs + 1):
        model.train()
        perm = torch.randperm(n_tr, device=DEVICE, generator=g)
        tot = 0.0
        for i in range(0, n_tr, args.batch_size):
            idx = perm[i:i + args.batch_size]
            opt.zero_grad()
            loss = F.mse_loss(model(Xtr[idx]), Ytr[idx])
            loss.backward()
            opt.step()
            tot += loss.detach() * len(idx)
        sched.step()
        tr_loss = (tot / n_tr).item()
        rec = {"epoch": ep, "train_loss": tr_loss, "lr": opt.param_groups[0]["lr"]}
        if ep % args.eval_every == 0 or ep == args.epochs:
            model.eval()
            with torch.no_grad():
                va = F.mse_loss(model(Xva), Yva).item()
            rec["val_loss"] = va
            if va < best["val"] - 1e-4:
                best = {"val": va, "epoch": ep}
                torch.save(model.state_dict(), out / "best.pt")
            if ep % 25 == 0 or ep == args.epochs:
                log(f"  epoch {ep:3d}: train={tr_loss:.3f} val={va:.3f} (best {best['val']:.3f} @ {best['epoch']})")
        hist.append(rec)

    pd.DataFrame(hist).to_csv(out / "history.csv", index=False)
    with open(out / "meta.json", "w") as f:
        json.dump({"grid": args.grid, "n_train": n_tr, "n_val": n - n_tr,
                   "epochs": args.epochs, "best_val": best["val"],
                   "best_epoch": best["epoch"], "minutes": (time.time() - t0) / 60}, f, indent=2)
    log(f"done: best val {best['val']:.3f} @ epoch {best['epoch']} "
        f"({(time.time() - t0) / 60:.1f} min)")


if __name__ == "__main__":
    main()
