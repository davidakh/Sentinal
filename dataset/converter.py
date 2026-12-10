"""Converts Downloaded Dataset Information"""

import argparse, gzip, hashlib, io, json, os, random, re, tarfile, zipfile
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime
from pathlib import Path
import numpy as np

HERE = Path(__file__).parent
RAW = HERE / "raw"
OUT = HERE / "windows"
TS_BOM = re.compile(rb"^(?:\xef\xbb\xbf)?(\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d)(?:\.(\d+))?Z ?")
OUTCOME = {"success": 0, "failure": 1, "timed_out": 2}
BIG_INT = re.compile(r"\d{6,}")

def load_runs():
    with gzip.open(RAW / "runs.json.gz", "rt") as f:
        head = f.read(1); f.seek(0)
        if head == "[":
            runs = json.load(f)
        else:
            try:
                data = json.load(f)
                runs = data if isinstance(data, list) else list(data.values())
            except json.JSONDecodeError:
                f.seek(0); runs = [json.loads(l) for l in f if l.strip()]
    index = {}
    for r in runs:
        if not isinstance(r, dict):
            continue
        concl = r.get("conclusion")
        repo = (r.get("repository") or {}).get("full_name") if isinstance(r.get("repository"), dict) else r.get("repository") or r.get("repo")
        for key in ("id", "run_id", "workflow_run_id", "check_suite_id"):
            if r.get(key):
                index[str(r[key])] = (concl, str(repo or ""))
    return index

def run_info(path, index):
    for num in BIG_INT.findall(path):
        if num in index:
            return index[num]
    return None

def job_logs(blob, name):

    bio = io.BytesIO(blob)
    if zipfile.is_zipfile(bio):
        with zipfile.ZipFile(bio) as z:
            names = [n for n in z.namelist() if n.endswith(".txt")]
            top = [n for n in names if "/" not in n] or names 
            for n in top:
                yield n, z.read(n)
        return
    bio.seek(0)
    try:
        with tarfile.open(fileobj=bio) as t:
            files = [m for m in t.getmembers() if m.isfile() and m.name.endswith(".txt")]
            depth = min((m.name.count("/") for m in files), default=0)
            for m in files:
                if m.name.count("/") == depth:
                    yield m.name, t.extractfile(m).read()
        return
    except tarfile.TarError:
        pass
    yield name, blob

def parse(blob):
    out, t = [], None
    for raw in blob.split(b"\n"):
        m = TS_BOM.match(raw)
        if m:
            t = datetime.fromisoformat(m.group(1).decode()).timestamp() + float("0." + (m.group(2) or b"0").decode())
            raw = raw[m.end():]
        if t is not None:
            out.append((t, raw.rstrip(b"\r")))
    return out

def job_outcome(lines, run_concl):
    text_tail = b"\n".join(l for _, l in lines[-60:])
    errored = b"##[error]" in text_tail
    if run_concl == "timed_out":
        return 2 if (errored or b"timed out" in text_tail.lower() or b"cancel" in text_tail.lower()) else 0
    if run_concl == "failure":
        return 1 if errored else 0
    if run_concl == "success":
        return 0
    return None

def windows_for(lines, outcome, window, cuts, rng):
    t0, t1 = lines[0][0], lines[-1][0]
    if t1 - t0 < 10 or len(lines) < 20:
        return []
    picks = sorted(rng.sample(range(5, len(lines)), min(cuts, len(lines) - 5)))
    # always include one cut at the very end, so crashes with their error lines are seen
    picks.append(len(lines))
    res = []
    for i in picks:
        text = b"\n".join(l for _, l in lines[max(0, i - 400):i])[-window:]
        t = lines[i - 1][0]
        res.append((text, outcome, t1 - t, t - t0))
    return res

def split_of(repo):
    h = int(hashlib.md5(repo.encode()).hexdigest(), 16) % 100
    return "test" if h < 5 else "val" if h < 10 else "train"

_INDEX = None
def _init(index):
    global _INDEX
    _INDEX = index

def process(args):
    path, window, cuts, seed = args
    rng = random.Random(f"{seed}:{path}")
    info = run_info(str(path), _INDEX)
    if not info:
        return "unmatched", []
    concl, repo = info
    if concl not in OUTCOME:
        return "skipped", []
    repo = repo or Path(path).parent.name
    res = []
    for _, blob in job_logs(Path(path).read_bytes(), str(path)):
        lines = parse(blob)
        if not lines:
            continue
        o = job_outcome(lines, concl)
        if o is None:
            continue
        for w in windows_for(lines, o, window, cuts, rng):
            res.append((split_of(repo),) + w)
    return "ok", res

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--window", type=int, default=1024)
    p.add_argument("--cuts", type=int, default=8)
    p.add_argument("--workers", type=int, default=os.cpu_count())
    p.add_argument("--shard", type=int, default=50_000)
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args()

    files = [f for f in (RAW / "sample").rglob("*") if f.is_file()]
    print(f"{len(files):,} files; loading run metadata...")
    index = load_runs()
    print(f"{len(index):,} run ids indexed")

    OUT.mkdir(exist_ok=True)
    buf = {"train": [], "val": [], "test": []}
    n_shard = {k: 0 for k in buf}
    stats = {"ok": 0, "unmatched": 0, "skipped": 0}
    counts = np.zeros(3, int)

    def flush(split, force=False):
        rows = buf[split]
        if not rows or (len(rows) < a.shard and not force):
            return
        X = np.zeros((len(rows), a.window), np.uint8)  # left-padded with 0
        for i, (text, *_rest) in enumerate(rows):
            arr = np.frombuffer(text, np.uint8)
            X[i, a.window - len(arr):] = arr
        np.savez_compressed(OUT / f"{split}-{n_shard[split]:03d}.npz", x=X,
                            outcome=np.array([r[1] for r in rows], np.int8),
                            eta=np.array([r[2] for r in rows], np.float32),
                            elapsed=np.array([r[3] for r in rows], np.float32))
        n_shard[split] += 1
        buf[split] = []

    with ProcessPoolExecutor(a.workers, initializer=_init, initargs=(index,)) as ex:
        jobs = ((str(f), a.window, a.cuts, a.seed) for f in files)
        for k, (status, rows) in enumerate(ex.map(process, jobs, chunksize=16)):
            stats[status] += 1
            for split, text, o, eta, el in rows:
                buf[split].append((text, o, eta, el))
                counts[o] += 1
                flush(split)
            if k % 200 == 0:
                print(f"\r{k:,}/{len(files):,} files  {stats}", end="", flush=True)
    for s in buf:
        flush(s, force=True)
    print(f"\nDone. {stats}")
    print(f"windows: success {counts[0]:,}  failure {counts[1]:,}  timed_out {counts[2]:,}")
    if stats["unmatched"] > stats["ok"]:
        print("Most files didn't match a run id. Send Claude the output of inspect_data.py.")

if __name__ == "__main__":
    main()