"""Streams Data to Not Overload RAM"""

import gzip, json
from pathlib import Path

RAW = Path(__file__).parent / "raw"
CACHE = RAW / "run_index.json"
ID_KEYS = ("id", "run_id", "workflow_run_id", "_id")


def iter_runs(limit=None):
    import ijson  # streaming JSON parser: pip install ijson
    with gzip.open(RAW / "runs.json.gz", "rb") as f:
        peek = f.read(1 << 16).lstrip()
        f.seek(0)
        if peek.startswith(b"["):
            items = ijson.items(f, "item", use_float=True)
        else:
            items = ijson.items(f, "", multiple_values=True, use_float=True)
        for k, r in enumerate(items):
            if limit is not None and k >= limit:
                return
            yield r


def _repo(obj, fallback):
    rep = obj.get("repository") or obj.get("repo") or obj.get("full_name")
    if isinstance(rep, dict):
        rep = rep.get("full_name") or rep.get("name")
    if rep:
        return str(rep)
    return str(fallback).split("_.github")[0]


def _walk(obj, repo, index):
    if isinstance(obj, dict):
        if "conclusion" in obj:
            entry = [obj.get("conclusion"), repo]
            for key in ID_KEYS:
                v = obj.get(key)
                if isinstance(v, (int, str)) and v != "":
                    index.setdefault(str(v), entry)
        for v in obj.values():
            if isinstance(v, (dict, list)):
                _walk(v, repo, index)
    elif isinstance(obj, list):
        for v in obj:
            _walk(v, repo, index)


def load_index():
    if CACHE.exists():
        return json.loads(CACHE.read_text())
    index = {}
    for k, top in enumerate(iter_runs()):
        if isinstance(top, dict):
            _walk(top, _repo(top, top.get("_id", "")), index)
        if k % 2000 == 0:
            print(f"\rindexing: {k:,} workflows, {len(index):,} ids", end="", flush=True)
    print()
    CACHE.write_text(json.dumps(index))
    return index