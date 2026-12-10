"""Inspects Real-time Data Processing"""

import collections, sys, zipfile, tarfile
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
try:
    from index import iter_runs  # if you renamed runs_index.py to index.py
except ImportError:
    from index import iter_runs

RAW = Path(__file__).parent / "raw"


def show(obj, depth=0, max_depth=2):
    pad = "  " * depth
    if isinstance(obj, dict):
        for k, v in list(obj.items())[:40]:
            kind = type(v).__name__
            preview = "" if isinstance(v, (dict, list)) else f" = {str(v)[:70]!r}"
            print(f"{pad}{k}: {kind}{preview}")
            if isinstance(v, (dict, list)) and depth < max_depth:
                show(v, depth + 1, max_depth)
    elif isinstance(obj, list) and obj:
        print(f"{pad}[list of {len(obj)}] first item:")
        show(obj[0], depth + 1, max_depth)


runs = list(iter_runs(limit=5000))
print(f"== runs.json.gz: first {len(runs):,} records. First record's fields:")
show(runs[0])
for key in ("conclusion", "status", "event"):
    c = collections.Counter(str(r.get(key)) for r in runs if isinstance(r, dict))
    if len(c) > 1 or "None" not in c:
        print(f"\n== {key} counts: {c.most_common(8)}")

print("\n== Log files")
files = []
z = RAW / "github_run_logs.zip"
if z.exists():
    files = zipfile.ZipFile(z).namelist()
elif (RAW / "zip_index.txt").exists():
    files = (RAW / "zip_index.txt").read_text().splitlines()
print(f"{len(files):,} entries; first 15:")
for n in files[:15]:
    print("  ", n)

samples = sorted(p for p in (RAW / "sample").rglob("*") if p.is_file()) if (RAW / "sample").exists() else []
if samples:
    p = samples[0]
    print(f"\n== First sampled file: {p.relative_to(RAW)} ({p.stat().st_size:,} bytes)")
    if tarfile.is_tarfile(p):
        with tarfile.open(p) as t:
            members = [m for m in t.getmembers() if m.isfile()]
            print("tar members:", [m.name for m in members[:10]])
            text = t.extractfile(members[0]).read().decode("utf-8", "replace")
    elif zipfile.is_zipfile(p):
        with zipfile.ZipFile(p) as zz:
            print("zip members:", zz.namelist()[:10])
            text = zz.read(zz.namelist()[0]).decode("utf-8", "replace")
    else:
        text = p.read_bytes().decode("utf-8", "replace")
    print("-- first 25 lines --")
    print("\n".join(text.splitlines()[:25]))
