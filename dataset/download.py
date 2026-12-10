"""Downloads Training Data"""

import argparse, os, random, sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import requests

RECORD = "https://zenodo.org/records/10154920/files"
META = ["runs.json.gz", "repositories.json.gz"]
LOGS = "github_run_logs.zip"
RAW = Path(__file__).parent / "raw"

def fetch(name, dest, tries=1000):
    import time
    for attempt in range(tries):
        try:
            return _fetch_once(name, dest)
        except (requests.exceptions.ConnectionError, requests.exceptions.ChunkedEncodingError,
                requests.exceptions.Timeout) as e:
            wait = min(300, 10 * 2 ** min(attempt, 5))
            print(f"\n{name}: connection dropped ({type(e).__name__}); retrying in {wait}s...")
            time.sleep(wait)
    raise SystemExit(f"{name}: gave up after {tries} tries")

def _fetch_once(name, dest):
    """Download with resume: continues where it stopped."""
    url = f"{RECORD}/{name}?download=1"
    have = dest.stat().st_size if dest.exists() else 0
    headers = {"Range": f"bytes={have}-"} if have else {}
    with requests.get(url, headers=headers, stream=True, timeout=60) as r:
        if r.status_code == 416:
            print(f"{name}: already complete"); return
        r.raise_for_status()
        mode = "ab" if r.status_code == 206 else "wb"
        if have and mode == "wb":
            print(f"{name}: server ignored resume, starting over")
        if mode == "wb":
            have = 0
        total = have + int(r.headers.get("Content-Length", 0))
        done = have
        with open(dest, mode) as f:
            for chunk in r.iter_content(1 << 20):
                f.write(chunk)
                done += len(chunk)
                print(f"\r{name}: {done/1e9:.2f} / {total/1e9:.2f} GB", end="", flush=True)
    print()

def sample(n, seed, workers):
    try:
        from remotezip import RemoteZip
    except ImportError:
        sys.exit("pip install remotezip")
    out = RAW / "sample"
    out.mkdir(parents=True, exist_ok=True)
    url = f"{RECORD}/{LOGS}?download=1"
    print("Reading the zip's table of contents over HTTP (no full download)...")
    with RemoteZip(url) as z:
        names = [i.filename for i in z.infolist() if not i.is_dir()]
        print(f"{len(names):,} files in the zip")
        (RAW / "zip_index.txt").write_text("\n".join(names))
        random.Random(seed).shuffle(names)
    todo = [n for n in names[:n] if not (out / n).exists()]

    def grab(chunk):
        with RemoteZip(url) as zz:
            for name in chunk:
                target = out / name
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(zz.read(name))
                done.append(name)
                print(f"\r{len(done)}/{len(todo)}", end="", flush=True)

    done = []
    with ThreadPoolExecutor(workers) as ex:
        list(ex.map(grab, [todo[i::workers] for i in range(workers)]))
    print(f"\nSaved to {out}")

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--sample", type=int, default=0)
    p.add_argument("--full", action="store_true")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--workers", type=int, default=16, help="parallel downloads for --sample")
    a = p.parse_args()
    RAW.mkdir(parents=True, exist_ok=True)
    for m in META:
        fetch(m, RAW / m)
    if a.full:
        fetch(LOGS, RAW / LOGS)
    elif a.sample:
        sample(a.sample, a.seed, a.workers)