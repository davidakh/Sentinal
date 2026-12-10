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


def _entries_from(buf, base, infos):
    import struct, zlib
    out = []
    for info in infos:
        o = info.header_offset - base
        if buf[o:o + 4] != b"PK\x03\x04":
            raise ValueError(f"bad local header for {info.filename}")
        nlen, xlen = struct.unpack("<HH", buf[o + 26:o + 30])
        start = o + 30 + nlen + xlen
        data = buf[start:start + info.compress_size]
        if len(data) != info.compress_size:
            raise ValueError("short read")
        if info.compress_type == 8:
            data = zlib.decompress(data, -15)
        elif info.compress_type != 0:
            raise ValueError(f"compression {info.compress_type}")
        out.append((info, data))
    return out


def sample(n, seed, workers, block=40):
    import threading
    try:
        from remotezip import RemoteZip
    except ImportError:
        sys.exit("pip install remotezip")
    out = RAW / "sample"
    out.mkdir(parents=True, exist_ok=True)
    url = f"{RECORD}/{LOGS}?download=1"
    print("Reading the zip's table of contents once...")
    with RemoteZip(url) as z:
        infos = sorted((i for i in z.infolist() if not i.is_dir()), key=lambda i: i.header_offset)
    print(f"{len(infos):,} entries in the zip")

    # random, non-overlapping blocks of neighbours
    starts = list(range(0, len(infos), block))
    random.Random(seed).shuffle(starts)
    have = sum(1 for _ in out.rglob("*.tar.gz"))
    need = max(0, n - have)
    blocks = []
    for s0 in starts:
        if sum(len(b) for b in blocks) >= need:
            break
        blk = [i for i in infos[s0:s0 + block]]
        if all((out / i.filename).exists() for i in blk if i.filename.endswith(".tar.gz")):
            continue
        blocks.append(blk)
    print(f"{have:,} logs already here; fetching {len(blocks):,} blocks of up to {block} files")

    local = threading.local()
    done, failed, errs, lock = [0], [0], {}, threading.Lock()
    t0 = time.time()

    def get(blk):
        if not hasattr(local, "s"):
            local.s = requests.Session()
            local.url = local.s.head(url, allow_redirects=True, timeout=60).url
        lo = blk[0].header_offset
        last = blk[-1]
        hi = last.header_offset + 30 + len(last.orig_filename.encode()) + 1024 + last.compress_size
        for attempt in range(8):
            try:
                r = local.s.get(local.url, headers={"Range": f"bytes={lo}-{hi}"}, timeout=600)
                if r.status_code == 429:
                    time.sleep(int(r.headers.get("Retry-After", 30)))
                    raise RuntimeError("429 rate limited")
                r.raise_for_status()
                if r.status_code != 206:
                    raise RuntimeError(f"server ignored range (HTTP {r.status_code})")
                for info, data in _entries_from(r.content, lo, blk):
                    if not info.filename.endswith(".tar.gz"):
                        continue
                    target = out / info.filename
                    target.parent.mkdir(parents=True, exist_ok=True)
                    tmp = target.with_suffix(".part")
                    tmp.write_bytes(data)
                    tmp.rename(target)
                    with lock:
                        done[0] += 1
                return
            except Exception as e:
                with lock:
                    key = str(e)[:80]
                    errs[key] = errs.get(key, 0) + 1
                time.sleep(5 * (attempt + 1))
        with lock:
            failed[0] += 1

    with ThreadPoolExecutor(workers) as ex:
        for k, _ in enumerate(ex.map(get, blocks)):
            rate = done[0] / max(1e-9, time.time() - t0) * 3600
            print(f"\r{done[0]:,} logs fetched ({k + 1}/{len(blocks)} blocks, {failed[0]} failed), {rate:,.0f} logs per hour", end="", flush=True)
    print(f"\nSaved to {out}. Blocks failed: {failed[0]}")
    if errs:
        print("errors seen (count):", errs)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--sample", type=int, default=0)
    p.add_argument("--full", action="store_true")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--block", type=int, default=40, help="neighbouring files per request for --sample")
    p.add_argument("--workers", type=int, default=8, help="parallel downloads for --sample")
    a = p.parse_args()
    RAW.mkdir(parents=True, exist_ok=True)
    for m in META:
        fetch(m, RAW / m)
    if a.full:
        fetch(LOGS, RAW / LOGS)
    elif a.sample:
        sample(a.sample, a.seed, a.workers, a.block)