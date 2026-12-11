"""Evaluates Fine-Tuned Tokens"""

import argparse, glob, json, re, sys
from pathlib import Path
import numpy as np
import mlx.core as mx
 
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from model.sentinal import Sentinal, Config
 
NAMES = ["healthy", "failing", "stuck"]
KEYS = ("x", "outcome", "eta", "elapsed", "span", "gap")
ERROR_WORDS = re.compile(rb"error|failed|failure|traceback|exception|fatal|panic", re.I)
 
 
def load(split, max_healthy, seed):
    files = sorted(glob.glob(str(ROOT / "dataset" / "windows" / f"{split}-*.npz")))
    parts = [{k: np.load(f)[k] for k in KEYS} for f in files]
    d = {k: np.concatenate([p[k] for p in parts]) for k in KEYS}
    y = d["outcome"]
    healthy = np.flatnonzero(y == 0)
    rng = np.random.default_rng(seed)
    keep = np.concatenate([rng.choice(healthy, min(max_healthy, len(healthy)), replace=False), np.flatnonzero(y != 0)])
    keep.sort()
    return {k: v[keep] for k, v in d.items()}
 
 
def predict(model, d, batch):
    probs, etas = [], []
    clean = lambda v: mx.array(np.maximum(np.nan_to_num(v), 0).astype(np.float32))
    for i in range(0, len(d["x"]), batch):
        x = mx.array(d["x"][i:i + batch].astype(np.int32))
        logits, eta = model(x, clean(d["elapsed"][i:i + batch]), clean(d["span"][i:i + batch]), clean(d["gap"][i:i + batch]))
        probs.append(np.array(mx.softmax(logits, -1)))
        etas.append(np.array(eta))
        print(f"\r  {min(i + batch, len(d['x'])):,}/{len(d['x']):,}", end="", flush=True)
    print()
    return np.concatenate(probs), np.maximum(np.expm1(np.concatenate(etas)), 0)
 
 
def auroc(score, positive):
    order = np.argsort(score, kind="mergesort")
    ranks = np.empty(len(score))
    ranks[order] = np.arange(1, len(score) + 1)
    n1, n0 = positive.sum(), (~positive).sum()
    if n1 == 0 or n0 == 0:
        return None
    return float((ranks[positive].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))
 
 
def rates(alert, y, c):
    return {"caught": float(alert[y == c].mean()), "false_alarms_on_healthy": float(alert[y == 0].mean())}
 
 
def regex_alert(x):
    return np.array([bool(ERROR_WORDS.search(bytes(row[row != 0]))) for row in x])
 
 
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--weights", default=str(ROOT / "results" / "finetune" / "best.safetensors"))
    p.add_argument("--max-healthy", type=int, default=30_000)
    p.add_argument("--false-alarm", type=float, default=0.01)
    p.add_argument("--batch", type=int, default=128)
    p.add_argument("--tiny", action="store_true")
    a = p.parse_args()
 
    model = Sentinal(Config(dims=64, heads=2, layers=2, mlp=128) if a.tiny else Config())
    model.load_weights(a.weights)
    model.eval()
    print(f"weights: {a.weights}")
 
    print("val:")
    val = load("val", a.max_healthy, 0)
    pv, _ = predict(model, val, a.batch)
    th = {c: float(np.quantile(pv[val["outcome"] == 0, c], 1 - a.false_alarm)) for c in (1, 2)}
 
    print("test:")
    test = load("test", a.max_healthy, 1)
    pt, eta = predict(model, test, a.batch)
    y = test["outcome"]
    counts = {NAMES[c]: int((y == c).sum()) for c in range(3)}
 
    res = {"weights": a.weights, "test_windows": counts, "target_false_alarm": a.false_alarm, "thresholds_from_val": th}
    res["auroc"] = {NAMES[c]: auroc(pt[:, c], y == c) for c in (1, 2)}
    top = pt.argmax(1)
    res["top_pick_recall"] = {NAMES[c]: float((top[y == c] == c).mean()) for c in range(3)}
    res["sentinal"] = {NAMES[c]: rates(pt[:, c] >= th[c], y, c) for c in (1, 2)}
    res["baseline_regex_error_words"] = rates(regex_alert(test["x"]), y, 1)
    res["baseline_silence_5min"] = rates(test["gap"] >= 300, y, 2)
 
    h = y == 0
    true_s = np.maximum(test["eta"][h], 0)
    ratio = np.exp(np.abs(np.log1p(eta[h]) - np.log1p(true_s)))
    long = true_s >= 60
    res["eta_healthy"] = {"median_off_by_x": float(np.median(ratio)), "within_2x": float((ratio <= 2).mean()),
                          "median_off_by_x_jobs_with_1min_plus_left": float(np.median(ratio[long])) if long.any() else None}
 
    out = Path(a.weights).parent / "eval.json"
    out.write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=2))
    print(f"saved {out}")
 
 
if __name__ == "__main__":
    main()