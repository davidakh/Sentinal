"""Converts Downloaded Dataset Information"""

import argparse, hashlib, io, os, random, re, sys, tarfile, zipfile
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).parent))

HERE = Path(__file__).parent
RAW = HERE / "raw"
OUT = HERE / "windows"
TS_BOM = re.compile(rb"(?:\xef\xbb\xbf)?(\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d)(?:\.(\d+))?Z ?")
OUTCOME = {"success": 0, "failure": 1, "timed_out": 2, "cancelled": 2}


try:
    from index import load_index, key, name_key  # if you renamed runs_index.py to index.py
except ImportError:
    from runs_index import load_index, key, name_key


LOG_PATH = re.compile(r"logs/([^/]+)/([^/]+)/(.+)_[0-9a-f]{4}/(\d+)-(\d+)\.tar\.gz$")


def run_info(path, index):
    """GHALogs files look like logs/<owner>/<repo>/<Workflow_Name>_<hash>/<run>-<attempt>.tar.gz"""
    m = LOG_PATH.search(path.replace("\\", "/"))
    if not m:
        return None
    owner, repo, wf, num, att = m.groups()
    full = f"{owner}/{repo}"
    return index.get(key(full, name_key(wf), num, att)) or index.get(key(full, "*", num, att))


# ---------- reading logs ----------
def job_logs(blob, name):
    """Yield (inner_name, bytes) for each job log inside a run archive (or a plain file)."""
    bio = io.BytesIO(blob)
    if zipfile.is_zipfile(bio):
        with zipfile.ZipFile(bio) as z:
            names = [n for n in z.namelist() if n.endswith(".txt")]
            top = [n for n in names if "/" not in n] or names  # step folders duplicate the job logs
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


class Log:
    """A job log kept as ONE bytes object plus two small number arrays.

    The old version split the log into a Python list of (time, line) pairs,
    which costs ~10x the log's size in RAM. Here each line is just an offset
    into the original bytes and a timestamp in a numpy array.
    """
    def __init__(self, blob):
        self.blob = blob
        nl = np.flatnonzero(np.frombuffer(blob, np.uint8) == 10)
        starts = np.concatenate(([0], nl + 1))
        ends = np.concatenate((nl, [len(blob)]))
        times = np.full(len(starts), np.nan)
        skip = np.zeros(len(starts), np.int16)  # bytes of timestamp prefix to drop
        for j in range(len(starts)):
            m = TS_BOM.match(blob, starts[j], min(starts[j] + 40, ends[j]))
            if m:
                times[j] = datetime.fromisoformat(m.group(1).decode()).timestamp() + float("0." + (m.group(2) or b"0").decode())
                skip[j] = m.end() - starts[j]
        # lines before the first timestamp are dropped; later ones inherit the last time
        keep = np.flatnonzero(~np.isnan(times))
        if len(keep) == 0:
            self.n = 0
            return
        first = keep[0]
        starts, ends, times, skip = starts[first:], ends[first:], times[first:], skip[first:]
        idx = np.where(~np.isnan(times), np.arange(len(times)), 0)
        times = times[np.maximum.accumulate(idx)]
        self.starts, self.ends, self.times, self.skip = starts, ends, times, skip
        self.n = len(starts)

    def line(self, j):
        return self.blob[self.starts[j] + self.skip[j]:self.ends[j]].rstrip(b"\r")

    def text_before(self, i, nbytes, max_lines=400):
        """The last nbytes of output from lines [i - max_lines, i)."""
        parts, size, j = [], 0, i - 1
        while j >= max(0, i - max_lines) and size < nbytes:
            ln = self.line(j)
            parts.append(ln)
            size += len(ln) + 1
            j -= 1
        return b"\n".join(reversed(parts))[-nbytes:]

HARD_TIMEOUT = b"exceeded the maximum execution time"
SOFT_TIMEOUT = (b"has timed out", b"timed out after", b"the operation was canceled",
                b"timed out waiting")
STALL_GAP = 300 

def quiet_before_end(log, lines=60):
    t = log.times[max(0, log.n - lines):]
    return float(np.max(np.diff(t))) if len(t) > 1 else 0.0

def job_outcome(log, run_concl):
    text_tail = log.text_before(log.n, 1 << 14, max_lines=60)
    low = text_tail.lower()
    errored = b"##[error]" in text_tail
    hard = HARD_TIMEOUT in low
    soft = any(sig in low for sig in SOFT_TIMEOUT)
    stalled = hard or (soft and quiet_before_end(log) >= STALL_GAP)
    if run_concl in ("timed_out", "cancelled"):
        return 2 if stalled else None
    if run_concl == "failure":
        if not errored:
            return 0
        if stalled:
            return 2
        if soft:
            return None
        return 1
    if run_concl == "success":
        return 0
    return None


def windows_for(log, outcome, window, cuts, rng):
    n = log.n
    t0, t1 = log.times[0], log.times[-1]
    if t1 - t0 < 10 or n < 20:
        return []
    picks = sorted(rng.sample(range(5, n), min(cuts, n - 5)))
    picks.append(n)
    res = []
    for i in picks:
        text = log.text_before(i, window)
        t = float(log.times[i - 1])
        first = float(log.times[max(0, i - 400)])
        res.append((text, outcome, float(t1) - t, t - float(t0), t - first))
    return res

def split_of(repo):
    h = int(hashlib.md5(repo.encode()).hexdigest(), 16) % 100
    return "test" if h < 5 else "val" if h < 10 else "train"

_ZIP = None
def read_blob(path):
    global _ZIP
    if "::" in path:
        zpath, member = path.split("::", 1)
        if _ZIP is None:
            _ZIP = zipfile.ZipFile(zpath)
        return _ZIP.read(member)
    return Path(path).read_bytes()


def process(args):
    path, concl, repo, window, cuts, seed = args
    rng = random.Random(f"{seed}:{path}")
    res = []
    try:
        blob = read_blob(path)
        logs = list(job_logs(blob, path))
    except Exception as e:
        return None, f"{path.split('::')[-1]}: {type(e).__name__}: {e}"
    for _, blob in logs:
        log = Log(blob)
        if log.n == 0:
            continue
        o = job_outcome(log, concl)
        if o is None:
            continue
        for w in windows_for(log, o, window, cuts, rng):
            res.append((split_of(repo),) + w)
    return res, None


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--window", type=int, default=1024)
    p.add_argument("--cuts", type=int, default=8)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--shard", type=int, default=50_000)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--from-zip", action="store_true", help="read logs from raw/github_run_logs.zip (full dataset, no unzipping)")
    a = p.parse_args()

    if a.from_zip:
        zpath = RAW / "github_run_logs.zip"
        with zipfile.ZipFile(zpath) as z:
            files = [f"{zpath}::{n}" for n in z.namelist() if n.endswith(".tar.gz")]
    else:
        files = [str(f) for f in (RAW / "sample").rglob("*.tar.gz") if f.is_file()]
    print(f"{len(files):,} files; loading run metadata...")
    index = load_index()
    print(f"{len(index):,} run ids indexed")

    OUT.mkdir(exist_ok=True)
    buf = {"train": [], "val": [], "test": []}
    n_shard = {k: 0 for k in buf}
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
                            elapsed=np.array([r[3] for r in rows], np.float32),
                            span=np.array([r[4] for r in rows], np.float32))
        n_shard[split] += 1
        buf[split] = []

    jobs, stats = [], {"ok": 0, "unmatched": 0, "skipped": 0}
    for f in files:
        info = run_info(f, index)
        if not info:
            stats["unmatched"] += 1
        elif info[0] not in OUTCOME:
            stats["skipped"] += 1
        else:
            stats["ok"] += 1
            jobs.append((f, info[0], info[1], a.window, a.cuts, a.seed))
    del index
    print(f"matched: {stats}")

    try:
        ex_ctx = ProcessPoolExecutor(a.workers, max_tasks_per_child=100)
    except TypeError:  # Python < 3.11
        ex_ctx = ProcessPoolExecutor(a.workers)
    with ex_ctx as ex:
        errors = []
        for k, (rows, err) in enumerate(ex.map(process, jobs, chunksize=4)):
            if err:
                errors.append(err)
                if len(errors) <= 5:
                    print(f"\n  skipped damaged entry: {err}")
                continue
            for split, text, o, eta, el, span in rows:
                buf[split].append((text, o, eta, el, span))
                counts[o] += 1
                flush(split)
            if k % 200 == 0:
                print(f"\r{k:,}/{len(jobs):,} files  ({len(errors):,} damaged so far)", end="", flush=True)
    for s in buf:
        flush(s, force=True)
    print(f"\nDone. {stats}  damaged entries skipped: {len(errors):,}")
    if errors:
        (OUT / "damaged_entries.txt").write_text("\n".join(errors))
    print(f"windows: success {counts[0]:,}  failure {counts[1]:,}  timed_out {counts[2]:,}")
    if stats["unmatched"] > stats["ok"]:
        print("Most files didn't match a run id. Send Claude the output of inspect_data.py.")


if __name__ == "__main__":
    main()