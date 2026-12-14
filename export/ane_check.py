"""Checks Sentinal use on the ANE"""

import argparse, asyncio, sys, time
from pathlib import Path
import numpy as np
 
ROOT = Path(__file__).resolve().parents[1]
 
 
async def run(path, unit, seconds):
    import coreai.runtime as rt
    v = getattr(rt.ComputeUnitKind, unit)
    kind = v() if callable(v) else v
    model = await rt.AIModel.load(path, specialization_options=rt.SpecializationOptions.from_preferred_compute_unit_kind(kind))
    fn = model.load_function("main")
    if asyncio.iscoroutine(fn):
        fn = await fn
    rng = np.random.default_rng(0)
    inp = {"text": rt.NDArray(rng.integers(1, 256, (1, 1024)).astype(np.int32)),
           "elapsed": rt.NDArray(np.array([120], np.float16)), "span": rt.NDArray(np.array([30], np.float16)),
           "gap": rt.NDArray(np.array([2], np.float16))}
    print(f"\n>>> preferring {unit} for {seconds}s: watch Stats / powermetrics now", flush=True)
    n, t0 = 0, time.time()
    while time.time() - t0 < seconds:
        await fn(inp)
        n += 1
    print(f"    {n} checks, {(time.time() - t0) / n * 1000:.2f} ms each", flush=True)
    await asyncio.sleep(5)
 
 
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default=str(ROOT / "results" / "Sentinal.aimodel"))
    p.add_argument("--seconds", type=int, default=20)
    p.add_argument("--units", default="neural_engine,gpu")
    a = p.parse_args()
    for u in a.units.split(","):
        asyncio.run(run(a.model, u.strip(), a.seconds))
 
 
if __name__ == "__main__":
    main()