"""analyze.py -- paired statistics for the IDW ablation and the numbers quoted in the paper."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

RES = Path("results")
CANON = "IDW k=12, p=2 (canonical)"
MATCHED = {"canonical": CANON, "nn": "NN (k=1)", "smooth": "IDW k=48, p=2"}
RES_DIR = {"canonical": RES / "canonical", "nn": RES / "nn_model", "smooth": RES / "smooth_model"}
ORDER = ["NN (k=1)", "IDW k=4, p=2", "IDW k=8, p=2", CANON,
         "IDW k=24, p=2", "IDW k=48, p=2", "IDW k=12, p=1", "IDW k=12, p=3", "IDW k=12, p=0.5"]


def load(model, layout):
    df = pd.read_csv(RES_DIR[model] / "per_case.csv")
    return df[df.layout == layout].pivot(index="case", columns="operator", values="err_major")


def paired(a, b):
    """a, b: aligned arrays. Returns mean difference and Wilcoxon p."""
    d = a - b
    try:
        p = wilcoxon(a, b).pvalue
    except ValueError:
        p = float("nan")
    return float(d.mean()), float(np.median(d)), float(p)


def main():
    out = {}
    err = {m: load(m, "regular") for m in ("canonical", "nn", "smooth")}
    irr = {m: load(m, "irregular") for m in ("canonical", "nn", "smooth")}

    # --- 1. operator sweep for the canonical model (regular layout)
    e = err["canonical"]
    rows = []
    for op in ORDER:
        if op not in e.columns:
            continue
        dmean, dmed, p = paired(e[op].values, e[CANON].values)
        rows.append({"operator": op, "err_major_pct": float(e[op].mean() * 100),
                     "median_pct": float(e[op].median() * 100),
                     "diff_vs_canonical_pp": dmean * 100, "wilcoxon_p": p})
    tbl = pd.DataFrame(rows)
    tbl.to_csv(RES / "table_operator_sweep.csv", index=False)
    print("=== canonical model, regular layout: major-axis error by operator ===")
    print(tbl.to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    out["operator_sweep"] = rows

    # --- 2. matched protocol: each model under its own operator
    rows = []
    for m in ("canonical", "nn", "smooth"):
        op = MATCHED[m]
        rows.append({"model": m, "operator": op,
                     "regular_err_pct": float(err[m][op].mean() * 100),
                     "irregular_err_pct": float(irr[m][op].mean() * 100)})
    mt = pd.DataFrame(rows)
    mt.to_csv(RES / "table_matched.csv", index=False)
    print("\n=== matched train/inference operator ===")
    print(mt.to_string(index=False, float_format=lambda v: f"{v:.2f}"))
    out["matched"] = rows

    # --- 3. regular vs irregular, same model and same operator
    rows = []
    for m in ("canonical", "nn", "smooth"):
        op = MATCHED[m]
        common_idx = err[m].index.intersection(irr[m].index)
        dmean, dmed, p = paired(irr[m].loc[common_idx, op].values,
                                err[m].loc[common_idx, op].values)
        rows.append({"model": m, "operator": op,
                     "regular_pct": float(err[m].loc[common_idx, op].mean() * 100),
                     "irregular_pct": float(irr[m].loc[common_idx, op].mean() * 100),
                     "diff_pp": dmean * 100, "wilcoxon_p": p})
    ri = pd.DataFrame(rows)
    ri.to_csv(RES / "table_regular_vs_irregular.csv", index=False)
    print("\n=== regular vs irregular drilling layout (matched operator) ===")
    print(ri.to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    out["layout"] = rows

    # --- 4. sparse operators (p variants) vs k variants: how much does the operator matter?
    e = err["canonical"]
    k_ops = [o for o in ORDER if o.startswith("IDW k") and "p=2" in o]
    p_ops = [o for o in ORDER if "p=" in o and "p=2" not in o]
    print("\n=== spread across operators (canonical model, regular layout) ===")
    for name, ops in (("neighbourhood size k", k_ops), ("weighting exponent p", p_ops)):
        v = [e[o].mean() * 100 for o in ops]
        print(f"{name:22s}: {min(v):.1f}% - {max(v):.1f}%  (spread {max(v) - min(v):.1f} pp)")
        out[f"spread_{name.split()[0]}"] = {"min": min(v), "max": max(v), "spread": max(v) - min(v)}

    with open(RES / "stats.json", "w") as f:
        json.dump(out, f, indent=2)


if __name__ == "__main__":
    main()
