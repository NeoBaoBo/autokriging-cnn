"""timing_bench.py -- wall-clock timing of every stage of the deployed pipeline.

Stages timed separately on the ten real orebodies (three repeats each, GPU warmed up):
  data load (.str parse) | IDW voxelization | z-score | CNN forward | PSD tensor fit |
  sill (sample variance) | nugget (vertical 2 m pairs + binning) | total
Run this while the GPU is otherwise idle so the numbers are meaningful.
"""
import json
import platform
import statistics
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from common import N_DIR, RangeNet, WORK, fibonacci_sphere
from diag_range_to_angle import fit_tensor_psd, tensor_to_axes_angles_psd
from random_field_generator import INPUT_SIZE, idw_interpolation_3d

import sys
sys.path.insert(0, r"C:\大论文\code\thesis_experiments")
from nugget_estimate import FILES, binned, load, vert_pairs  # noqa: E402

from infer_real_v2 import ORE_BODIES, load_str, zscore_valid  # noqa: E402

DEVICE = "cuda"
DATA_DIR = Path(r"C:\kriging-cnn-paper\钻孔数据")
NUGGET_DIR = Path(r"C:\kriging-cnn-paper\大修\克里格验证\钻孔数据")
OUT = WORK / "analysis"
OUT.mkdir(exist_ok=True)
REPEATS = 3


def timeit(fn, repeats=REPEATS):
    ts = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        fn()
        ts.append(time.perf_counter() - t0)
    return float(np.mean(ts)), float(np.std(ts))


def main():
    model = RangeNet(out_dim=N_DIR).to(DEVICE)
    model.load_state_dict(torch.load(WORK / "runs" / "sph_full" / "best_model.pth",
                                     weights_only=True))
    model.eval()
    directions = fibonacci_sphere(N_DIR)
    nug_files = {name: fn for name, fn, _ in FILES}

    # warm up CUDA
    dummy = torch.zeros(1, 2, 32, 32, 32, device=DEVICE)
    for _ in range(5):
        with torch.no_grad():
            model(dummy)
    torch.cuda.synchronize()

    rows = []
    for name, fname, elem in ORE_BODIES:
        drill = None

        def load_stage():
            nonlocal drill
            data = load_str(DATA_DIR / fname)
            drill = pd.DataFrame({"x": data[:, 0], "y": data[:, 1], "z": data[:, 2],
                                  "value": data[:, 3]})

        t_load, s_load = timeit(load_stage)

        state = {}

        def idw_stage():
            state["idw"], state["mask"] = idw_interpolation_3d(drill, INPUT_SIZE, k=12, power=2.0)

        t_idw, s_idw = timeit(idw_stage)

        def zs_stage():
            state["x"] = zscore_valid(state["idw"], state["mask"])

        t_zs, s_zs = timeit(zs_stage)

        xb = torch.from_numpy(np.stack([state["x"], state["mask"]])).unsqueeze(0).float().to(DEVICE)

        def cnn_stage():
            with torch.no_grad():
                state["pred"] = model(xb).cpu().numpy()[0] * 3.0
            torch.cuda.synchronize()

        t_cnn, s_cnn = timeit(cnn_stage)

        def fit_stage():
            D = fit_tensor_psd(directions, state["pred"])
            tensor_to_axes_angles_psd(D)

        t_fit, s_fit = timeit(fit_stage)

        def sill_stage():
            np.var(drill["value"].to_numpy())

        t_sill, s_sill = timeit(sill_stage)

        def nugget_stage():
            x, y, z, g, hole = load(NUGGET_DIR / nug_files[name])
            lag, sq = vert_pairs(z, g, hole, 160.0)
            binned(lag, sq, np.arange(2, 152, 2, dtype=float), half=1.0)

        t_nug, s_nug = timeit(nugget_stage)

        total = t_load + t_idw + t_zs + t_cnn + t_fit + t_sill + t_nug
        rows.append({
            "orebody": name, "n_samples": int(len(drill)),
            "load_s": t_load, "idw_s": t_idw, "zscore_s": t_zs, "cnn_s": t_cnn,
            "tensor_fit_s": t_fit, "sill_s": t_sill, "nugget_s": t_nug,
            "total_s": total,
        })
        print(f"{name:9s} n={len(drill):6d}  load={t_load:6.3f}  idw={t_idw:6.3f}  "
              f"cnn={t_cnn:6.3f}  fit={t_fit:6.3f}  nugget={t_nug:6.3f}  total={total:6.3f}",
              flush=True)

    df = pd.DataFrame(rows)
    df.to_csv(OUT / "timing_per_orebody.csv", index=False, encoding="utf-8-sig")

    summary = {
        "hardware": {
            "gpu": torch.cuda.get_device_name(0),
            "cpu": platform.processor(),
            "cpu_count": platform.os.cpu_count(),
            "python": platform.python_version(),
            "torch": torch.__version__,
        },
        "per_stage_mean_s": {c: float(df[c].mean()) for c in
                             ("load_s", "idw_s", "zscore_s", "cnn_s", "tensor_fit_s",
                              "sill_s", "nugget_s", "total_s")},
        "per_stage_max_s": {c: float(df[c].max()) for c in
                            ("load_s", "idw_s", "zscore_s", "cnn_s", "tensor_fit_s",
                             "sill_s", "nugget_s", "total_s")},
        "ten_orebodies_total_s": float(df["total_s"].sum()),
        "repeats": REPEATS,
    }
    (OUT / "timing_summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")

    print("\n=== mean per stage (s) ===")
    for k, v in summary["per_stage_mean_s"].items():
        print(f"  {k:14s} {v:8.3f}")
    print(f"\nten orebodies, end-to-end: {summary['ten_orebodies_total_s']:.1f} s "
          f"(mean {df['total_s'].mean():.1f} s each)")
    print(f"hardware: {summary['hardware']}")


if __name__ == "__main__":
    main()
