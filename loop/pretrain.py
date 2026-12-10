"""Pretain Loop"""

import argparse, json, math, sys, time
from pathlib import Path
import numpy as np
import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
from mlx.utils import tree_flatten, tree_map

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from model.sentinal import Sentinal, Config, MASK, PAD, count_params
from loop.data import ShardStream, first_n

OUT = ROOT / "results" / "pretrain"


def mask_batch(x, rate, rng):
    B, T = x.shape
    real = x != PAD
    starts = (rng.random((B, T)) < rate / 3) & real          # spans average 3 bytes
    picked = starts.copy()
    for s in (1, 2):
        picked[:, s:] |= starts[:, :-s]
    picked &= real
    inp = x.astype(np.int32).copy()
    r = rng.random((B, T))
    inp[picked & (r < 0.8)] = MASK
    rand_sel = picked & (r >= 0.8) & (r < 0.9)
    inp[rand_sel] = rng.integers(1, 256, rand_sel.sum())
    return inp, x.astype(np.int32), picked


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--steps", type=int, default=60_000)
    p.add_argument("--batch", type=int, default=16, help="windows per micro-batch (memory scales with this)")
    p.add_argument("--accum", type=int, default=4, help="micro-batches per optimizer step (effective batch = batch x accum)")
    p.add_argument("--lr", type=float, default=6e-4)
    p.add_argument("--warmup", type=int, default=1_000)
    p.add_argument("--mask-rate", type=float, default=0.15)
    p.add_argument("--save-every", type=int, default=2_000)
    p.add_argument("--eval-every", type=int, default=1_000)
    p.add_argument("--eval-size", type=int, default=2048)
    p.add_argument("--tiny", action="store_true", help="tiny model for a quick smoke test")
    # never pretrain on val/test text: those projects must stay unseen
    p.add_argument("--data", default=",".join(str(ROOT / "dataset" / "windows" / g) for g in ("pretrain-*.npz", "train-*.npz")))
    a = p.parse_args()
    a.warmup = min(a.warmup, max(1, a.steps // 10))  # short test runs

    OUT.mkdir(parents=True, exist_ok=True)
    cfg = Config(dims=64, heads=2, layers=2, mlp=128) if a.tiny else Config()
    model = Sentinal(cfg)
    print(f"Sentinal: {count_params(model) / 1e6:.2f}M parameters")

    start = 0
    state_file = OUT / "state.json"
    if state_file.exists():
        start = json.loads(state_file.read_text())["step"]
    base = optim.join_schedules(
        [optim.linear_schedule(1e-7, a.lr, a.warmup), optim.cosine_decay(a.lr, a.steps - a.warmup, a.lr * 0.05)],
        [a.warmup])
    # on resume the optimizer restarts its step count at 0, so shift the schedule
    opt = optim.AdamW(learning_rate=lambda s: base(s + start), weight_decay=0.05)
    if start:
        model.load_weights(str(OUT / "latest.safetensors"))
        print(f"resuming from step {start} (optimizer moments restart; fine after warmup)")

    val_pattern = str(ROOT / "dataset" / "windows" / "val-*.npz")
    try:
        val = first_n(val_pattern, a.eval_size)["x"]
    except Exception:
        import glob
        val = np.load(sorted(glob.glob(a.data.split(",")[0]))[-1])["x"][-a.eval_size:]
    rng_eval = np.random.default_rng(123)
    v_inp, v_tgt, v_pick = mask_batch(val, a.mask_rate, rng_eval)

    def loss_fn(m, inp, tgt, pick):
        logits = m.pretrain_logits(inp)
        ce = nn.losses.cross_entropy(logits, tgt, reduction="none")
        w = pick.astype(ce.dtype)
        return (ce * w).sum() / mx.maximum(w.sum(), 1.0)

    step_fn = nn.value_and_grad(model, loss_fn)

    def evaluate():
        model.eval()
        losses = []
        for i in range(0, len(v_inp), a.batch):
            sl = slice(i, i + a.batch)
            losses.append(loss_fn(model, mx.array(v_inp[sl]), mx.array(v_tgt[sl]), mx.array(v_pick[sl])).item())
        model.train()
        return float(np.mean(losses))

    stream = iter(ShardStream(a.data, a.batch, seed=start))
    rng = np.random.default_rng(start)
    model.train()
    t0, seen = time.time(), 0
    log = open(OUT / "log.csv", "a")
    for step in range(start + 1, a.steps + 1):
        grads_sum, loss_sum = None, 0.0
        for _ in range(a.accum):
            x = next(stream)["x"]
            inp, tgt, pick = mask_batch(x, a.mask_rate, rng)
            loss, grads = step_fn(model, mx.array(inp), mx.array(tgt), mx.array(pick))
            grads_sum = grads if grads_sum is None else tree_map(lambda g1, g2: g1 + g2, grads_sum, grads)
            mx.eval(grads_sum, loss)
            loss_sum += loss.item()
        grads = tree_map(lambda g: g / a.accum, grads_sum)
        loss = mx.array(loss_sum / a.accum)
        grads, _ = optim.clip_grad_norm(grads, 1.0)
        opt.update(model, grads)
        mx.eval(model.parameters(), opt.state)
        seen += len(x) * a.accum
        if step % 50 == 0 or step <= 3:
            dt = time.time() - t0
            print(f"step {step:,}  loss {loss.item():.3f}  ({math.log2(math.e) * loss.item():.2f} bits/byte)  {seen / dt:,.0f} windows/s")
            t0, seen = time.time(), 0
        if step % a.eval_every == 0:
            v = evaluate()
            print(f"  eval loss {v:.3f}")
            log.write(f"{step},{loss.item():.4f},{v:.4f}\n"); log.flush()
        if step % a.save_every == 0 or step == a.steps:
            model.save_weights(str(OUT / "latest.safetensors"))
            state_file.write_text(json.dumps({"step": step}))
            print(f"  saved step {step}")


if __name__ == "__main__":
    main()