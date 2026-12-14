"""ood_eval.py -- out-of-distribution behaviour of the spherical-only model (reviewer Q1:
"report results separately by generating family").

The spherical-only model has never seen exponential or gaussian fields. For those fields the
deployed estimand is the range of the spherical model that best reproduces the field's
variogram, so the targets are converted with the per-family factors of conversion.py.

Reported for the spherical-only model and, for comparison, the converted-label model and the
published mixed-family model, on identical held-out fields.
"""
import json
from pathlib import Path

import numpy as np
import torch

from common import DATA, N_DIR, RangeNet, V10_MODEL, WORK, fibonacci_sphere, load_case, \
    tensor_metrics, zscore_case
from conversion import table as conv_table

DEVICE = "cuda"
OUT = WORK / "analysis"
OUT.mkdir(exist_ok=True)
FACTORS = conv_table()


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
    man = json.loads((WORK / "manifest.json").read_text(encoding="utf-8"))
    cases = [DATA / c for c in man["cases"]]
    fam = man["model_type"]
    test = man["v10_split"]["test"]
    directions = fibonacci_sphere(N_DIR)

    # load the held-out fields of the three families
    groups = {}
    for f in ("Spherical", "Exponential", "Gaussian"):
        idx = [i for i in test if fam[i] == f]
        xs, ys = [], []
        for i in idx:
            idw, mask, ranges, _ = load_case(cases[i])
            xs.append(zscore_case(idw, mask))
            ys.append(ranges * FACTORS[f])       # spherical-equivalent target
        groups[f] = (np.stack(xs), np.stack(ys), idx)
        print(f"{f}: {len(idx)} fields, converted target mean "
              f"{groups[f][1].mean():.1f} m", flush=True)

    models = {
        "spherical-only (sph_full)": WORK / "runs" / "sph_full" / "best_model.pth",
        "converted-label (conv_v1)": WORK / "runs" / "conv_v1" / "best_model.pth",
        "published v10 (mixed labels)": V10_MODEL,
    }

    report = {"conversion_factors": FACTORS, "families": {}}
    for name, path in models.items():
        if not Path(path).exists():
            print(f"skip missing: {name}")
            continue
        m = RangeNet(out_dim=N_DIR).to(DEVICE)
        m.load_state_dict(torch.load(path, weights_only=True))
        print(f"\n=== {name} ===", flush=True)
        entry = {}
        for f in ("Spherical", "Exponential", "Gaussian"):
            x, y, _ = groups[f]
            pred = predict(m, x)
            errs, angs, bias = [], [], []
            for pf, tf in zip(pred, y):
                e, ang, ap, at = tensor_metrics(pf, tf, directions, psd=False)
                errs.append(e[0])
                angs.append(ang)
                bias.append((ap[0] - at[0]) / at[0])
            st = robust(errs)
            st["angle_median"] = float(np.median(angs))
            st["signed_bias"] = float(np.mean(bias))
            entry[f] = st
            print(f"  {f:12s} n={len(x):4d}  mean={st['mean']:6.1%} median={st['median']:6.1%} "
                  f"p90={st['p90']:6.1%} >50%={st['outlier_gt50']:5.1%} "
                  f"angle_med={st['angle_median']:5.1f} bias={st['signed_bias']:+.1%}",
                  flush=True)
        report["families"][name] = entry

    (OUT / "ood_by_family.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
    print(f"\nwritten -> {OUT / 'ood_by_family.json'}")


if __name__ == "__main__":
    main()
