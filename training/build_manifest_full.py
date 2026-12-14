"""build_manifest_full.py -- manifest for spherical-only training on the full spherical set:
the 1000 spherical cases of v10 plus the 2000 newly generated spherical fields.

Common evaluation set (unseen by every model compared): the 104 spherical cases inside the
v10 test split, which are excluded from training.
"""
import json
from pathlib import Path

import torch

from common import DATA, WORK

NEW = WORK / "synthetic_data_sph"
OUT = WORK / "manifest_full.json"


def split(n, frac, seed=42):
    lengths = [int(n * f) for f in frac]
    lengths.append(n - sum(lengths))
    gen = torch.Generator().manual_seed(seed)
    parts = torch.utils.data.random_split(range(n), lengths, generator=gen)
    return [list(p.indices) for p in parts]


def main():
    man = json.loads((WORK / "manifest.json").read_text(encoding="utf-8"))
    cases = man["cases"]
    fam = man["model_type"]
    test_common = man["spherical_only"]["test_common"]          # indices into v10 cases

    entries = []   # (directory, case_name)
    for i, c in enumerate(cases):
        if fam[i] == "Spherical" and i not in set(test_common):
            entries.append((str(DATA), c))
    v10_sph_train = len(entries)

    new_cases = sorted(p.name for p in NEW.glob("case_*") if p.is_dir())
    entries += [(str(NEW), c) for c in new_cases]
    print(f"spherical training pool: {v10_sph_train} from v10 + {len(new_cases)} new "
          f"= {len(entries)}")

    tr, va, _ = split(len(entries), [0.9, 0.1])
    out = {
        "entries": entries,
        "train": [entries[j] for j in tr],
        "val": [entries[j] for j in va],
        "test_common": [(str(DATA), cases[i]) for i in test_common],
        "n_v10_sph": v10_sph_train,
        "n_new_sph": len(new_cases),
    }
    OUT.write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(f"train={len(tr)} val={len(va)} test={len(test_common)} -> {OUT}")


if __name__ == "__main__":
    main()
