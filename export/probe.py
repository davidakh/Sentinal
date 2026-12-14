"""Checks Stuck Processes Reconginition"""

import sys
from pathlib import Path
import numpy as np
import mlx.core as mx

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from model.sentinal import Sentinal, Config

STUCK = "".join(f"Pulling layer {i}/20\n" for i in range(1, 21)) + "Waiting for lock on /var/lib/apt/lists...\n"
FAIL = "".join(f"tests/test_api.py::test_case_{i} PASSED\n" for i in range(1, 31)) + (
    "Traceback (most recent call last):\n  File \"<string>\", line 1, in <module>\n"
    "ModuleNotFoundError: No module named 'openff_missing_module'\n")


def window(text):
    b = text.encode()[-1024:]
    x = np.zeros((1, 1024), np.int32)
    x[0, 1024 - len(b):] = np.frombuffer(b, np.uint8)
    return mx.array(x)


def main():
    weights = sys.argv[1] if len(sys.argv) > 1 else str(ROOT / "results" / "finetune" / "best.safetensors")
    m = Sentinal(Config())
    m.load_weights(weights)
    m.eval()
    for name, text, elapsed0 in (("stuck test", STUCK, 21), ("failing test", FAIL, 31)):
        print(f"\n{name}:")
        for gap in (0, 5, 60, 200, 300, 400, 600, 900):
            el = mx.array([float(elapsed0 + gap)])
            logits, _ = m(window(text), el, mx.array([20.0]), mx.array([float(gap)]))
            p = np.array(mx.softmax(logits, -1))[0]
            print(f"  gap {gap:>4}s  healthy {p[0]:.3f}  failing {p[1]:.3f}  stuck {p[2]:.3f}")


if __name__ == "__main__":
    main()