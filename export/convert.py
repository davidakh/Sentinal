"""Converts Model to CoreAI"""

import argparse, asyncio, glob, sys, time
from pathlib import Path
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).parent))
from torch_converter import from_mlx


def sample_windows(n):
    files = sorted(glob.glob(str(ROOT / "dataset" / "windows" / "val-*.npz")))
    if not files:
        rng = np.random.default_rng(0)
        x = rng.integers(1, 256, (n, 1024)).astype(np.int32)
        return x, *(rng.uniform(0, 600, n).astype(np.float32) for _ in range(3))
    d = np.load(files[0])
    rng = np.random.default_rng(0)
    idx = np.concatenate([rng.choice(np.flatnonzero(d["outcome"] == c), min(n // 3, int((d["outcome"] == c).sum())), replace=False) for c in range(3)])
    clean = lambda v: np.maximum(np.nan_to_num(v[idx]), 0).astype(np.float32)
    return d["x"][idx].astype(np.int32), clean(d["elapsed"]), clean(d["span"]), clean(d["gap"])


def torch_run(model, x, el, sp, gp, dtype):
    with torch.no_grad():
        p, e = model(torch.from_numpy(x), torch.from_numpy(el).to(dtype), torch.from_numpy(sp).to(dtype), torch.from_numpy(gp).to(dtype))
    return p.float().numpy(), e.float().numpy()


def mlx_check(weights, x, el, sp, gp, p_ref):
    try:
        import mlx.core as mx
        from model.sentinal import Sentinal, Config
    except ImportError:
        print("mlx not installed here, skipping the MLX comparison")
        return
    m = Sentinal(Config())
    m.load_weights(weights)
    m.eval()
    logits, _ = m(mx.array(x), mx.array(el), mx.array(sp), mx.array(gp))
    p = np.array(mx.softmax(logits, -1))
    print(f"MLX vs PyTorch: max prob difference {np.abs(p - p_ref).max():.5f}, same top pick {100 * (p.argmax(1) == p_ref.argmax(1)).mean():.1f}%")


async def coreai_check(path, x, el, sp, gp, p_ref, dtype):
    import coreai.runtime as rt
    def value(name):
        v = getattr(rt.ComputeUnitKind, name)
        return v() if callable(v) else v

    try:
        print("available compute units:", [str(k) for k in value("available_kinds")])
    except Exception as e:
        print("couldn't list compute units:", e)

    def options(name):
        try:
            return rt.SpecializationOptions.from_preferred_compute_unit_kind(value(name))
        except Exception as e:
            print(f"  couldn't prefer {name}: {e}")
            return None

    opts = options("neural_engine")
    t = time.time()
    model = await rt.AIModel.load(path, specialization_options=opts)
    print(f"loaded and specialized in {time.time() - t:.1f}s")
    fn = model.load_function("main")
    if asyncio.iscoroutine(fn):
        fn = await fn
    np_dtype = np.float16 if dtype == torch.float16 else np.float32
    probs = []
    for i in range(len(x)):
        out = await fn({"text": rt.NDArray(x[i:i + 1]), "elapsed": rt.NDArray(el[i:i + 1].astype(np_dtype)),
                        "span": rt.NDArray(sp[i:i + 1].astype(np_dtype)), "gap": rt.NDArray(gp[i:i + 1].astype(np_dtype))})
        probs.append(np.asarray(out["probs"].numpy(), np.float32).reshape(-1))
    p = np.stack(probs)
    print(f"Core AI vs PyTorch: max prob difference {np.abs(p - p_ref).max():.5f}, same top pick {100 * (p.argmax(1) == p_ref.argmax(1)).mean():.1f}%")
    inp = {"text": rt.NDArray(x[:1]), "elapsed": rt.NDArray(el[:1].astype(np_dtype)),
           "span": rt.NDArray(sp[:1].astype(np_dtype)), "gap": rt.NDArray(gp[:1].astype(np_dtype))}
    for name in ("neural_engine", "gpu", "cpu"):
        o = options(name)
        if o is None:
            continue
        try:
            m = await rt.AIModel.load(path, specialization_options=o)
        except Exception as e:
            print(f"speed preferring {name:>13}: couldn't load ({str(e)[:80]})")
            continue
        f = m.load_function("main")
        if asyncio.iscoroutine(f):
            f = await f
        for _ in range(10):
            await f(inp)
        n = 50
        t = time.time()
        for _ in range(n):
            await f(inp)
        ms = (time.time() - t) / n * 1000
        print(f"speed preferring {name:>13}: {ms:8.2f} ms per check -> about {5000 / ms:,.0f} sessions every 5 seconds")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--weights", default=str(ROOT / "results" / "finetune" / "best.safetensors"))
    p.add_argument("--out", default=str(ROOT / "results" / "Sentinal.aimodel"))
    p.add_argument("--fp32", action="store_true")
    p.add_argument("--checks", type=int, default=60)
    a = p.parse_args()
    dtype = torch.float32 if a.fp32 else torch.float16

    model32 = from_mlx(a.weights)
    x, el, sp, gp = sample_windows(a.checks)
    p32, _ = torch_run(model32, x, el, sp, gp, torch.float32)
    mlx_check(a.weights, x, el, sp, gp, p32)

    model = from_mlx(a.weights).to(dtype)
    if dtype == torch.float16:
        p16, _ = torch_run(model, x, el, sp, gp, dtype)
        print(f"fp16 vs fp32 (PyTorch): max prob difference {np.abs(p16 - p32).max():.5f}, same top pick {100 * (p16.argmax(1) == p32.argmax(1)).mean():.1f}%")

    from coreai_torch import TorchConverter, get_decomp_table
    ex = (torch.from_numpy(x[:1]), torch.from_numpy(el[:1]).to(dtype), torch.from_numpy(sp[:1]).to(dtype), torch.from_numpy(gp[:1]).to(dtype))
    ep = torch.export.export(model, args=ex).run_decompositions(get_decomp_table())
    prog = TorchConverter(mode=TorchConverter.Mode.RELEASE).add_exported_program(
        ep, input_names=["text", "elapsed", "span", "gap"], output_names=["probs", "eta_seconds"]).to_coreai()
    out = Path(a.out)
    prog.save_asset(out)
    size = sum(f.stat().st_size for f in out.rglob("*") if f.is_file()) if out.is_dir() else out.stat().st_size
    print(f"saved {out} ({size / 1e6:.1f} MB, {'fp32' if a.fp32 else 'fp16'})")

    if sys.platform == "darwin":
        asyncio.run(coreai_check(out, x, el, sp, gp, p32, dtype))
    else:
        print("not on a Mac, skipping the Core AI run and speed test")


if __name__ == "__main__":
    main()