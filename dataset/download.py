"""Downloads Training Data"""

import argparse, os, random, sys, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import requests

RECORD = "https://zenodo.org/records/10154920/files"
META = ["runs.json.gz", "repositories.json.gz"]
LOGS = "github_run_logs.zip"
RAW = Path(__file__).parent / "raw"


def fetch(name, dest, tries=1000):
    """Download with resume, retrying forever-ish on network hiccups."""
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
    import struct, zlib, threading
    try:
        from remotezip import RemoteZip
    except ImportError:
        sys.exit("pip install remotezip")
    out = RAW / "sample"
    out.mkdir(parents=True, exist_ok=True)
    url = f"{RECORD}/{LOGS}?download=1"
    print("Reading the zip's table of contents once...")
    with RemoteZip(url) as z:
        infos = [i for i in z.infolist() if i.filename.endswith(".tar.gz")]
    print(f"{len(infos):,} log files in the zip")
    random.Random(seed).shuffle(infos)
    todo = [i for i in infos[:n] if not (out / i.filename).exists()]
    print(f"{len(todo):,} to fetch ({n - len(todo):,} already here)")

    local = threading.local()
    done, failed, lock = [0], [0], threading.Lock()
    t0 = time.time()

    def get(info):
        if not hasattr(local, "s"):
            local.s = requests.Session()
            r = local.s.head(url, allow_redirects=True, timeout=60)
            local.url = r.url  # follow Zenodo's redirect once, reuse the final URL
        start = info.header_offset
        # local header (30 bytes + name + extra) then the data; 1 KB slack covers the extra field
        end = start + 30 + len(info.orig_filename.encode()) + 1024 + info.compress_size
        for attempt in range(5):
            try:
                r = local.s.get(local.url, headers={"Range": f"bytes={start}-{end}"}, timeout=120)
                r.raise_for_status()
                buf = r.content
                if buf[:4] != b"PK\x03\x04":
                    raise ValueError("bad local header")
                nlen, xlen = struct.unpack("<HH", buf[26:30])
                data = buf[30 + nlen + xlen: 30 + nlen + xlen + info.compress_size]
                if info.compress_type == 8:
                    data = zlib.decompress(data, -15)
                elif info.compress_type != 0:
                    raise ValueError(f"compression {info.compress_type}")
                target = out / info.filename
                target.parent.mkdir(parents=True, exist_ok=True)
                tmp = target.with_suffix(".part")
                tmp.write_bytes(data)
                tmp.rename(target)
                with lock:
                    done[0] += 1
                return
            except Exception:
                time.sleep(2 * (attempt + 1))
        with lock:
            failed[0] += 1

    with ThreadPoolExecutor(workers) as ex:
        for k, _ in enumerate(ex.map(get, todo)):
            if k % 100 == 0:
                rate = done[0] / max(1e-9, time.time() - t0) * 3600
                print(f"\r{done[0]:,}/{len(todo):,} fetched, {failed[0]} failed, {rate:,.0f} per hour", end="", flush=True)
    print(f"\nSaved to {out}. Failed: {failed[0]}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--sample", type=int, default=0)
    p.add_argument("--full", action="store_true")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--workers", type=int, default=48, help="parallel downloads for --sample")
    a = p.parse_args()
    RAW.mkdir(parents=True, exist_ok=True)
    for m in META:
        fetch(m, RAW / m)
    if a.full:
        fetch(LOGS, RAW / LOGS)
    elif a.sample:
        sample(a.sample, a.seed, a.workers)