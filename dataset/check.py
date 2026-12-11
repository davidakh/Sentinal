"""Checks Code"""

import glob, sys
from pathlib import Path
import numpy as np

WIN = Path(__file__).parent / "windows"
NAMES = ["success", "failure", "timed_out"]
 
 
def load(split):
    files = sorted(glob.glob(str(WIN / f"{split}-*.npz")))
    if not files:
        return None
    parts = [dict(np.load(f)) for f in files]
    return {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
 
 
def show(d, c, k, rng):
    idx = np.flatnonzero(d["outcome"] == c)
    for i in rng.choice(idx, min(k, len(idx)), replace=False):
        x = d["x"][i]
        text = bytes(x[x != 0]).decode("utf-8", "replace")[-300:]
        print(f"--- {NAMES[c]}  eta {d['eta'][i]:.0f}s  elapsed {d['elapsed'][i]:.0f}s  span {d['span'][i]:.0f}s  gap {d['gap'][i]:.0f}s")
        print(text)
        print()
 
 
def main():
    k = int(sys.argv[1]) if len(sys.argv) > 1 else 2
    rng = np.random.default_rng(0)
    for split in ("train", "val", "test"):
        d = load(split)
        if d is None:
            print(f"{split}: no shards")
            continue
        y = d["outcome"]
        print(f"\n===== {split}: {len(y):,} windows")
        bad = {key: int((~np.isfinite(d[key])).sum()) for key in ("eta", "elapsed", "span", "gap")}
        neg = {key: int((d[key] < 0).sum()) for key in ("eta", "elapsed", "span", "gap")}
        print("non-finite:", bad, " negative:", neg)
        for c in range(3):
            m = y == c
            if not m.any():
                print(f"{NAMES[c]:>9}: 0")
                continue
            g = d["gap"][m]
            print(f"{NAMES[c]:>9}: {m.sum():>9,}  gap median {np.median(g):7.1f}s  gap>=300s {100 * (g >= 300).mean():5.1f}%  "
                  f"eta median {np.median(d['eta'][m]):7.0f}s  empty windows {int((d['x'][m] != 0).sum(1).__eq__(0).sum())}")
    d = load("val")
    if d is not None:
        print("\n===== examples from val")
        for c in range(3):
            show(d, c, k, rng)
 
 
if __name__ == "__main__":
    main()
 