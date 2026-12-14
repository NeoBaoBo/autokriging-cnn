"""gen_ablation_data.py -- controlled dataset for the IDW ablation study.

Reproduces the released repository pipeline (random_field_generator.py) exactly
- 90x90x94 field at 5x5x3 m, 450x450x282 m extent, 32 m hole spacing, 1 m
vertical sampling, 5 % missing samples, 80 % maximum depth, the same parameter
prior, and 64-direction Fibonacci labels - but stores three input grids per
case, all built from ONE k=48 nearest-neighbour query so that the operator
comparison is exact:

    canonical : IDW, k = 12, p = 2      (the setting used by the released code)
    nn        : nearest neighbour (k=1) -- no smoothing
    smooth    : IDW, k = 48, p = 2      -- heavy smoothing

Two independent blocks are generated, so the evaluation block is available
before the (much larger) training block has finished:

    python gen_ablation_data.py --out data_train --n 900  --seed_base 4000
    python gen_ablation_data.py --out data_eval  --n 150  --seed_base 900000 --save_drill --save_field

`--save_drill` stores the drillhole samples and `--save_field` the parent random
field; both are needed by the evaluation block, neither by the training block.
"""
import argparse
import json
import os
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1] / "autokriging-cnn-main"
sys.path.insert(0, str(REPO))

from gstools.tools.geometric import matrix_rotate  # noqa: E402
import gstools as gs  # noqa: E402
from scipy.spatial import cKDTree  # noqa: E402

from AutoKrigingNN import fibonacci_sphere, N_DIR  # noqa: E402

INPUT_SIZE = (32, 32, 32)
RAW_GRID_SPACING = (5.0, 5.0, 3.0)
BIG_GRID_SHAPE = (90, 90, 94)
HOLE_SPACING = 32.0

MAJOR_MIN, MAJOR_MAX = 50.0, 100.0
MINOR_RATIO_MIN, MINOR_RATIO_MAX = 0.6, 1.0
VERTICAL_RATIO_MIN = 0.4
SILL_MIN, SILL_MAX = 0.3, 1.0
NUGGET_RATIO = 0.08

K_MAX = 48
# name -> (k, p);  the canonical entry must match the released code (k=12, p=2)
VARIANTS = {"canonical": (12, 2.0), "nn": (1, 2.0), "smooth": (48, 2.0)}


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def make_params(rng):
    major = float(rng.uniform(MAJOR_MIN, MAJOR_MAX))
    minor = float(major * rng.uniform(MINOR_RATIO_MIN, MINOR_RATIO_MAX))
    vertical = float(major * rng.uniform(VERTICAL_RATIO_MIN, minor / major))
    sill = float(rng.uniform(SILL_MIN, SILL_MAX))
    return {
        "model_type": str(rng.choice(["Gaussian", "Exponential", "Spherical"])),
        "sill": sill, "nugget": sill * NUGGET_RATIO,
        "major": major, "minor": minor, "vertical": vertical,
        "azimuth": float(rng.uniform(0, 360)),
        "dip": float(rng.uniform(-90, 90)),
        "plunge": float(rng.uniform(-30, 30)),
    }


def generate_field(p, seed):
    nx, ny, nz = BIG_GRID_SHAPE
    dx, dy, dz = RAW_GRID_SPACING
    axes = [np.arange(0, nx * dx, dx), np.arange(0, ny * dy, dy), np.arange(0, nz * dz, dz)]
    anis = [p["minor"] / p["major"], p["vertical"] / p["major"]]
    ang = np.radians([p["azimuth"], p["dip"], p["plunge"]])
    cls = {"Gaussian": gs.Gaussian, "Spherical": gs.Spherical, "Exponential": gs.Exponential}[p["model_type"]]
    model = cls(dim=3, var=p["sill"], len_scale=p["major"], anis=anis, angles=ang)
    field = gs.SRF(model, seed=seed).structured(axes).astype(np.float32)
    if p["nugget"] > 0:
        field = field + np.random.normal(0, np.sqrt(p["nugget"]), size=field.shape).astype(np.float32)
    return field


def simulate_drillholes(field, seed, hole_spacing=HOLE_SPACING, sample_interval_z=1.0,
                        missing_rate=0.05, depth_ratio=0.8, jitter=0.0):
    """Vertical drillholes; jitter=0 reproduces the released regular layout."""
    rng = np.random.default_rng(seed)
    dx, dy, dz = RAW_GRID_SPACING
    nx, ny, nz = field.shape
    lx, ly, lz = nx * dx, ny * dy, nz * dz

    rec = []
    for xh in np.arange(0, lx, hole_spacing):
        for yh in np.arange(0, ly, hole_spacing):
            if jitter > 0 and rng.random() < 0.10:
                continue                                    # missing hole
            if jitter > 0:
                xh_j = float(np.clip(xh + rng.uniform(-jitter, jitter) * hole_spacing, 0, lx))
                yh_j = float(np.clip(yh + rng.uniform(-jitter, jitter) * hole_spacing, 0, ly))
                z_step = sample_interval_z * rng.uniform(0.8, 1.25)
            else:
                xh_j, yh_j, z_step = float(xh), float(yh), sample_interval_z
            max_depth = lz * rng.uniform(0.70, depth_ratio)
            for zc in np.arange(0, max_depth, z_step):
                if rng.random() < missing_rate:
                    continue
                ix = min(int(xh_j / dx), nx - 1)
                iy = min(int(yh_j / dy), ny - 1)
                iz = min(int(zc / dz), nz - 1)
                rec.append([xh_j, yh_j, zc, float(field[ix, iy, iz])])
    return np.asarray(rec, dtype=np.float32)


def voxel_operators(drill, target_shape=INPUT_SIZE, k_max=K_MAX):
    coords = drill[:, :3].astype(np.float64)
    values = drill[:, 3].astype(np.float64)
    lo, hi = coords.min(axis=0), coords.max(axis=0)
    axes = [np.linspace(lo[i], hi[i], target_shape[i], dtype=np.float64) for i in range(3)]
    gx, gy, gz = np.meshgrid(*axes, indexing="ij")
    pts = np.stack([gx.ravel(), gy.ravel(), gz.ravel()], axis=1)

    tree = cKDTree(coords)
    kq = int(min(k_max, len(coords)))
    dists, idxs = tree.query(pts, k=kq)
    dists = np.maximum(dists, 1e-6)
    nbr = values[idxs]

    nearest = dists[:, 0]
    mask = (nearest <= np.percentile(nearest, 70)).astype(np.float32).reshape(target_shape)

    grids = {}
    for name, (k, p) in VARIANTS.items():
        kk = int(min(k, kq))
        w = 1.0 / (dists[:, :kk] ** p)
        grids[name] = (np.sum(w * nbr[:, :kk], axis=1) / np.sum(w, axis=1)).reshape(target_shape).astype(np.float32)
    return grids, mask, axes


def directional_ranges(p, directions):
    e = matrix_rotate(3, np.radians([p["azimuth"], p["dip"], p["plunge"]])).T
    a = np.array([p["major"], p["minor"], p["vertical"]], dtype=np.float64)
    return np.asarray([1.0 / np.sqrt(sum(((u @ e[k]) ** 2) / (a[k] ** 2) for k in range(3)))
                       for u in directions], dtype=np.float32)


def gen_case(args):
    root, cid, seed_base, save_drill, save_field = args
    seed = seed_base + cid
    np.random.seed(seed)
    rng = np.random.default_rng(seed)
    p = make_params(rng)
    field = generate_field(p, seed=seed_base + 10000 + cid)
    drill = simulate_drillholes(field, seed=seed_base + 20000 + cid)
    grids, mask, axes = voxel_operators(drill, INPUT_SIZE)

    d = Path(root) / f"case_{cid:07d}"
    d.mkdir(parents=True, exist_ok=True)
    for name in VARIANTS:
        np.save(d / f"{name}.npy", grids[name])
    np.save(d / "mask_grid.npy", mask)
    np.save(d / "ranges.npy", directional_ranges(p, fibonacci_sphere(N_DIR)))
    meta = {**p, "case_id": cid, "n_drill": int(len(drill)),
            "axes": [a.tolist() for a in axes]}
    with open(d / "parameters.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)
    if save_drill:
        np.save(d / "drillholes.npy", drill)
    if save_field:
        np.save(d / "field_raw.npy", field)
    return cid


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, default=900)
    ap.add_argument("--seed_base", type=int, default=4000)
    ap.add_argument("--workers", type=int, default=max(1, os.cpu_count() - 1))
    ap.add_argument("--save_drill", action="store_true")
    ap.add_argument("--save_field", action="store_true")
    args = ap.parse_args()

    out = Path(args.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    log(f"generating {args.n} cases -> {out}  seed_base={args.seed_base}  "
        f"workers={args.workers}  drill={args.save_drill} field={args.save_field}")
    tasks = [(str(out), i, args.seed_base, args.save_drill, args.save_field) for i in range(args.n)]
    t0 = time.time()
    with Pool(processes=args.workers) as pool:
        for i, _ in enumerate(pool.imap_unordered(gen_case, tasks), 1):
            if i % 100 == 0 or i == args.n:
                el = time.time() - t0
                log(f"  {i}/{args.n}  ({el:.0f}s, {i / el:.2f} case/s)")
    log(f"done in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
