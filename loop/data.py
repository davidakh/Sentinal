"""Streams Training Set Windows"""

import glob, random
import numpy as np


class ShardStream:
    def __init__(self, pattern, batch, seed=0, keys=("x",), shards_in_memory=2):
        # several patterns allowed, comma-separated
        self.files = sorted({f for pat in pattern.split(",") for f in glob.glob(pat.strip())})
        if not self.files:
            raise FileNotFoundError(f"no shards match {pattern}")
        self.batch, self.keys, self.k = batch, keys, shards_in_memory
        self.rng = random.Random(seed)

    def _load(self, f):
        d = np.load(f)
        return {k: d[k] for k in self.keys}

    def __iter__(self):
        while True:
            order = self.files[:]
            self.rng.shuffle(order)
            for i in range(0, len(order), self.k):
                parts = [self._load(f) for f in order[i:i + self.k]]
                data = {k: np.concatenate([p[k] for p in parts]) for k in self.keys}
                n = len(data[self.keys[0]])
                idx = np.random.default_rng(self.rng.randrange(2**32)).permutation(n)
                for j in range(0, n - self.batch + 1, self.batch):
                    sel = idx[j:j + self.batch]
                    yield {k: v[sel] for k, v in data.items()}


def first_n(pattern, n, keys=("x",)):
    out = {k: [] for k in keys}
    got = 0
    for f in sorted(glob.glob(pattern)):
        d = np.load(f)
        take = min(n - got, len(d[keys[0]]))
        for k in keys:
            out[k].append(d[k][:take])
        got += take
        if got >= n:
            break
    return {k: np.concatenate(v) for k, v in out.items()}