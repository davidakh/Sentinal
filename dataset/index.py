"""Streams Data to Not Overload RAM"""

import gzip, json
from pathlib import Path

RAW = Path(__file__).parent / "raw"
CACHE = RAW / "run_index.json"
ID_KEYS = ("id", "run_id", "workflow_run_id")

def iter_runs(limit=None):
    with gzip.open(RAW / "runs.json.gz", "rb") as f:
        first_line = f.readline()
        f.seek(0)
        if first_line.lstrip().startswith(b"["):
            import ijson  # streaming JSON parser: pip install ijson
            items = ijson.items(f, "item")
        elif _is_one_record(first_line):
            items = (json.loads(l) for l in f if l.strip())  # JSON lines
        else:
            import ijson
            items = (v for _, v in ijson.kvitems(f, ""))  # one big {id: run} object
        for k, r in enumerate(items):
            if limit is not None and k >= limit:
                return
            yield r

def _is_one_record(line):
    try:
        d = json.loads(line)
        return isinstance(d, dict) and any(k in d for k in ("conclusion", "status", "id"))
    except ValueError:
        return False

def _repo(r):
    rep = r.get("repository")
    if isinstance(rep, dict):
        return rep.get("full_name") or rep.get("name") or ""
    return str(rep or r.get("repo") or "")

def load_index():
    if CACHE.exists():
        return json.loads(CACHE.read_text())
    index = {}
    for k, r in enumerate(iter_runs()):
        if not isinstance(r, dict):
            continue
        entry = [r.get("conclusion"), _repo(r)]
        for key in ID_KEYS:
            if r.get(key):
                index[str(r[key])] = entry
        if k % 50_000 == 0:
            print(f"\rindexing runs: {k:,}", end="", flush=True)
    print()
    CACHE.write_text(json.dumps(index))
    return index
