"""Streams Data to Not Overload RAM"""

import gzip, json, re
from pathlib import Path

RAW = Path(__file__).parent / "raw"
CACHE = RAW / "run_index_v2.json"
ID_KEYS = ("id", "run_id", "workflow_run_id", "_id")


def iter_runs(limit=None):
    import ijson  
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


def name_key(name):
    return re.sub(r"[^a-z0-9]+", "_", str(name).lower()).strip("_")


def key(repo, workflow, run_number, attempt):
    return f"{str(repo).lower()}|{workflow}|{run_number}|{attempt}"


def load_index():
    if CACHE.exists():
        return json.loads(CACHE.read_text())
    index = {}
    for k, r in enumerate(iter_runs()):
        if not isinstance(r, dict):
            continue
        meta = r.get("metadata") or {}
        repo = r.get("repository_name") or ""
        num, att = r.get("run_number"), r.get("run_attempt", 1)
        entry = [meta.get("conclusion"), repo]
        index[key(repo, name_key(meta.get("name", "")), num, att)] = entry
        loose = key(repo, "*", num, att)
        index[loose] = None if loose in index else entry
        if k % 5000 == 0:
            print(f"\rindexing: {k:,} runs", end="", flush=True)
    print()
    CACHE.write_text(json.dumps(index))
    return index
