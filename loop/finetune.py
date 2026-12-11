"""Fine-tune Sentinal's Pretraining Data"""

import argparse, json, sys, time
from pathlib import Path
import numpy as np
import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
from mlx.utils import tree_map
 
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from model.sentinal import Sentinal, Config, count_params
import glob
from loop.data import ShardStream, balanced_n
 
KEYS = ("x", "outcome", "eta", "elapsed", "span", "gap")
NAMES = ["success", "failure", "timed_out"]
 
 
def class_weights(pattern, n=200_000):
    y = np.concatenate([np.load(f)["outcome"] for f in sorted(glob.glob(pattern))])
    counts = np.bincount(y, minlength=3).astype(np.float64) + 1
    w = np.sqrt(counts.sum() / (3 * counts))
    w = w / (w * counts / counts.sum()).sum()
    print("class counts (sample):", dict(zip(NAMES, counts.astype(int).tolist())), "weights:", np.round(w, 2).tolist())
    return mx.array(w.astype(np.float32))
 
 
def to_mx(b):
    return (mx.array(b["x"].astype(np.int32)), mx.array(b["outcome"].astype(np.int32)),
            mx.array(np.log1p(np.maximum(b["eta"], 0)).astype(np.float32)),
            mx.array(np.maximum(np.nan_to_num(b["elapsed"]), 0).astype(np.float32)),
            mx.array(np.maximum(np.nan_to_num(b["span"]), 0).astype(np.float32)),
            mx.array(np.maximum(np.nan_to_num(b["gap"]), 0).astype(np.float32)))
 
 
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--steps", type=int, default=20_000)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--accum", type=int, default=4)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--eta-weight", type=float, default=0.5)
    p.add_argument("--eval-every", type=int, default=1_000)
    p.add_argument("--save-every", type=int, default=2_000)
    p.add_argument("--eval-size", type=int, default=4096)
    p.add_argument("--from-scratch", action="store_true")
    p.add_argument("--tiny", action="store_true")
    a = p.parse_args()
    warm = min(500, max(1, a.steps // 10))
 
    out = ROOT / "results" / ("finetune-scratch" if a.from_scratch else "finetune")
    out.mkdir(parents=True, exist_ok=True)
    win = ROOT / "dataset" / "windows"
    cfg = Config(dims=64, heads=2, layers=2, mlp=128) if a.tiny else Config()
    model = Sentinal(cfg)
    print(f"Sentinal: {count_params(model) / 1e6:.2f}M parameters")
 
    state_file = out / "state.json"
    start = json.loads(state_file.read_text())["step"] if state_file.exists() else 0
    if start:
        model.load_weights(str(out / "latest.safetensors"))
        print(f"resuming from step {start}")
    elif not a.from_scratch:
        pre = ROOT / "results" / "pretrain" / "latest.safetensors"
        enc = [(k, v) for k, v in mx.load(str(pre)).items() if k.split(".")[0] in ("tok", "pos", "blocks", "ln")]
        model.load_weights(enc, strict=False)
        print(f"loaded pretrained encoder from {pre} ({len(enc)} tensors)")
 
    base = optim.join_schedules([optim.linear_schedule(1e-7, a.lr, warm),
                                 optim.cosine_decay(a.lr, max(1, a.steps - warm), a.lr * 0.05)], [warm])
    opt = optim.AdamW(learning_rate=lambda s: base(s + start), weight_decay=0.05)
 
    cw = class_weights(str(win / "train-*.npz"))
    val = balanced_n(str(win / "val-*.npz"), a.eval_size, keys=KEYS)
    print("eval set per class:", dict(zip(NAMES, np.bincount(val['outcome'], minlength=3).tolist())))
 
    def loss_fn(m, x, y, eta, el, sp, gp):
        logits, eta_hat = m(x, el, sp, gp)
        ce = nn.losses.cross_entropy(logits, y, reduction="none") * cw[y]
        has_eta = (y != 2).astype(mx.float32)
        reg = nn.losses.huber_loss(eta_hat, eta, delta=1.0, reduction="none") * has_eta
        return ce.mean() + a.eta_weight * reg.sum() / mx.maximum(has_eta.sum(), 1.0)
 
    step_fn = nn.value_and_grad(model, loss_fn)
 
    def evaluate():
        model.eval()
        preds, etas = [], []
        for i in range(0, len(val["x"]), a.batch):
            b = {k: v[i:i + a.batch] for k, v in val.items()}
            x, _, _, el, sp, gp = to_mx(b)
            logits, eta_hat = model(x, el, sp, gp)
            preds.append(np.array(mx.argmax(logits, -1)))
            etas.append(np.array(eta_hat))
        model.train()
        pred, eta_hat = np.concatenate(preds), np.concatenate(etas)
        y = val["outcome"]
        recall = {NAMES[c]: float((pred[y == c] == c).mean()) if (y == c).any() else None for c in range(3)}
        true_s, pred_s = np.maximum(val["eta"], 0), np.maximum(np.expm1(eta_hat), 0)
        ratio = np.exp(np.abs(np.log1p(pred_s) - np.log1p(true_s)))[y != 2]
        bal = float(np.mean([v for v in recall.values() if v is not None]))
        return {"acc": bal, "recall": recall, "eta_median_x": float(np.median(ratio))}
 
    stream = iter(ShardStream(str(win / "train-*.npz"), a.batch, seed=start, keys=KEYS))
    model.train()
    t0 = time.time()
    log = open(out / "log.jsonl", "a")
    for step in range(start + 1, a.steps + 1):
        gsum, lsum, good = None, 0.0, 0
        for _ in range(a.accum):
            loss, g = step_fn(model, *to_mx(next(stream)))
            mx.eval(g, loss)
            if not np.isfinite(loss.item()):
                print(f"  step {step}: skipped a batch with non-finite loss")
                continue
            gsum = g if gsum is None else tree_map(lambda u, v: u + v, gsum, g)
            lsum += loss.item(); good += 1
        if good == 0:
            continue
        grads, _ = optim.clip_grad_norm(tree_map(lambda u: u / good, gsum), 1.0)
        opt.update(model, grads)
        mx.eval(model.parameters(), opt.state)
        if step % 50 == 0 or step <= 3:
            print(f"step {step:,}  loss {lsum / max(good, 1):.3f}  {50 * a.batch * a.accum / (time.time() - t0):,.0f} windows/s" if step % 50 == 0 else f"step {step}  loss {lsum / max(good, 1):.3f}")
            t0 = time.time()
        if step % a.eval_every == 0 or step == a.steps:
            r = evaluate()
            print(f"  eval: balanced accuracy {r['acc']:.3f}  recall {r['recall']}  ETA off by {r['eta_median_x']:.2f}x (median)")
            log.write(json.dumps({"step": step, **r}) + "\n"); log.flush()
            best_file = out / "best.json"
            best = json.loads(best_file.read_text())["acc"] if best_file.exists() else -1.0
            if r["acc"] > best:
                model.save_weights(str(out / "best.safetensors"))
                best_file.write_text(json.dumps({"step": step, "acc": r["acc"]}))
                print(f"  new best {r['acc']:.3f}, saved best.safetensors")
        if step % a.save_every == 0 or step == a.steps:
            model.save_weights(str(out / "latest.safetensors"))
            state_file.write_text(json.dumps({"step": step}))
            print(f"  saved step {step}")
 
 
if __name__ == "__main__":
    main()