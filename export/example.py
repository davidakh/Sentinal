"""Example"""

import sys
from sentinal import Sentinal, check

model = Sentinal.from_pretrained(sys.argv[1] if len(sys.argv) > 1 else ".")

runs = {
    "healthy": ("Compiling serde v1.0.210\nCompiling tokio v1.40.0\nCompiling hyper v1.4.1\n", 95, 40, 1),
    "failing": ("Compiling app v0.1.0\nerror[E0425]: cannot find value `cfg` in this scope\n --> src/main.rs:12:5\n", 120, 30, 2),
    "stuck": ("Collecting torch\nDownloading torch-2.5.1-cp312-none-macosx_11_0_arm64.whl (64.3 MB)\n", 900, 20, 600),
}

for name, (text, elapsed, span, gap) in runs.items():
    print(name, check(model, text, elapsed, span, gap))
