"""Export Model to HuggingFace"""

import argparse, json, sys
from pathlib import Path
import numpy as np
from safetensors.numpy import load_file, save_file
 
ROOT = Path(__file__).resolve().parents[1]
 
 
def convert(src, dst):
    out = {}
    for k, v in load_file(src).items():
        if k.startswith("mlm."):
            continue
        k = k.replace("health.layers.", "health.").replace("eta.layers.", "eta.")
        out[k] = np.ascontiguousarray(v.astype(np.float32))
    save_file(out, dst, metadata={"format": "pt"})
    return out
 
 
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--weights", default=str(ROOT / "results" / "finetune" / "final-40k.safetensors"))
    p.add_argument("--repo", required=True)
    a = p.parse_args()
 
    repo = Path(a.repo).expanduser()
    dst = repo / "model.safetensors"
    tensors = convert(a.weights, str(dst))
    n = sum(v.size for v in tensors.values())
    print(f"wrote {dst}: {len(tensors)} tensors, {n / 1e6:.2f}M parameters, {dst.stat().st_size / 1e6:.1f} MB")
 
    sys.path.insert(0, str(repo))
    from sentinal import Sentinal, check
    model = Sentinal.from_pretrained(repo)
    print(check(model, "Compiling app v0.1.0\nerror[E0425]: cannot find value `cfg` in this scope\n", 120, 30, 2))
 
 
if __name__ == "__main__":
    main()
 