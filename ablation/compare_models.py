"""compare_models.py -- train-time x inference-time operator matrix.

Each of the three networks (trained on canonical / nearest-neighbour / heavily
smoothed inputs) is evaluated under all nine inference-time operators.  If the
choice of operator mattered, the diagonal (matched) entries would be clearly
better than the off-diagonal ones.
"""
import argparse
import json
from pathlib import Path

import pandas as pd

MODELS = {
    "canonical": ("IDW k=12, p=2 (canonical)", "results/canonical"),
    "nn": ("NN (k=1)", "results/nn_model"),
    "smooth": ("IDW k=48, p=2", "results/smooth_model"),
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    frames = {}
    for key, (_, path) in MODELS.items():
        p = Path(path) / "summary.csv"
        if not p.exists():
            print(f"missing {p}")
            continue
        df = pd.read_csv(p)
        frames[key] = df[df.layout == "regular"].set_index("operator")

    if not frames:
        raise SystemExit("no results found")

    metrics = ["err_major", "err_semi", "err_minor", "dir_rmse"]
    rows = []
    for metric in metrics:
        tab = pd.DataFrame({f"model_{k}": v[metric] for k, v in frames.items()})
        tab.index.name = "operator"
        tab.to_csv(out / f"matrix_{metric}.csv")
        rows.append(tab)

    print("=== major-axis relative error (%), rows = inference operator, cols = training operator ===")
    show = (rows[0] * 100).round(2)
    print(show.to_string())

    # matched (diagonal) vs best off-diagonal
    print("\n=== matched vs mismatched, major-axis error (%) ===")
    lines = []
    for key, (op, _) in MODELS.items():
        if key not in frames or op not in frames[key].index:
            continue
        col = f"model_{key}"
        matched = show.loc[op, col]
        others = show.drop(index=op)[col]
        lines.append({"model": key, "matched_operator": op,
                      "matched_err_major_pct": float(matched),
                      "best_other_err_major_pct": float(others.min()),
                      "mean_other_err_major_pct": float(others.mean())})
        print(f"{key:10s} trained={op:28s} matched={matched:5.2f}%  "
              f"mean off-diagonal={others.mean():5.2f}%  range=[{others.min():.2f}, {others.max():.2f}]")
    pd.DataFrame(lines).to_csv(out / "matched_vs_mismatched.csv", index=False)
    with open(out / "compare_models.json", "w") as f:
        json.dump({"major_err_pct": show.to_dict(), "matched": lines}, f, indent=2)


if __name__ == "__main__":
    main()
