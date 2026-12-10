"""Converts Agent output into Usable Datasets"""

import argparse, json, re
from pathlib import Path
import numpy as np
import pyarrow.parquet as pq

HERE = Path(__file__).parent
RAW = HERE / "raw"
OUT = HERE / "windows"

BASH_BLOCK = re.compile(r"```(?:bash|sh)?\s*\n(.*?)```", re.S)
RETURNCODE = re.compile(r"<returncode>\s*-?\d+\s*</returncode>\s*")
TAG = re.compile(r"</?(?:returncode|output|output_head|output_tail|elided_chars|warning)[^>]*>")
NEMO_PREFIX = re.compile(r"^(?:Previous response had (?:warnings|parsing errors):.*?\n\n)?(?:New Terminal Output:\s*\n)?", re.S)


def commands_from(assistant_text):
    start = assistant_text.find("{")
    if start != -1 and '"commands"' in assistant_text:
        try:
            obj = json.loads(assistant_text[start:assistant_text.rfind("}") + 1])
            cmds = [c.get("keystrokes", "") for c in obj.get("commands", []) if isinstance(c, dict)]
            return [c.rstrip("\n") for c in cmds if c.strip()]
        except (ValueError, AttributeError):
            pass
    # mini-swe-agent (SWE-ZERO): exactly one ```bash block
    return [m.strip() for m in BASH_BLOCK.findall(assistant_text)]


def clean_output(text):
    text = NEMO_PREFIX.sub("", text, count=1)
    text = RETURNCODE.sub("", text)
    text = TAG.sub("", text)
    return text.strip("\n")


def transcript(messages):
    parts, seen_task, last_cmds = [], False, []
    for m in messages:
        role, content = m.get("role"), m.get("content") or ""
        if role == "system":
            continue
        if role == "assistant":
            last_cmds = commands_from(content)
            continue
        if role in ("user", "tool"):
            if not seen_task:
                seen_task = True
                continue
            out = clean_output(content)
            for c in (c for c in last_cmds if c.strip()):
                if c.strip().splitlines()[0] not in out:
                    parts.append(f"$ {c}")
            if out:
                parts.append(out)
            last_cmds = []
    return "\n".join(parts)


def chunks(text, window):
    b = text.encode("utf-8", "replace")
    for i in range(0, len(b), window):
        piece = b[i:i + window]
        if len(piece) >= 128:  # skip tiny tails
            yield piece


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--window", type=int, default=1024)
    p.add_argument("--max-rows", type=int, default=0, help="stop after this many trajectories (0 = all)")
    p.add_argument("--shard", type=int, default=100_000)
    a = p.parse_args()

    files = sorted((RAW / "nemotron").rglob("*.parquet")) + sorted((RAW / "swezero").rglob("*.parquet"))
    print(f"{len(files)} parquet files")
    OUT.mkdir(exist_ok=True)
    buf, n_shard, rows_done, total, skipped = [], 0, 0, 0, 0

    def flush(force=False):
        nonlocal buf, n_shard
        if not buf or (len(buf) < a.shard and not force):
            return
        X = np.zeros((len(buf), a.window), np.uint8)
        for i, piece in enumerate(buf):
            arr = np.frombuffer(piece, np.uint8)
            X[i, a.window - len(arr):] = arr
        np.savez_compressed(OUT / f"pretrain-agents-{n_shard:03d}.npz", x=X)
        n_shard += 1
        buf = []

    for f in files:
        pf = pq.ParquetFile(f)
        col = "conversations" if "conversations" in pf.schema_arrow.names else "messages"
        if col not in pf.schema_arrow.names:
            print(f"skip {f} (no conversations/messages column)")
            continue
        for batch in pf.iter_batches(batch_size=256, columns=[col]):
            for msgs in batch.column(0).to_pylist():
                try:
                    text = transcript(msgs or [])
                except Exception as e: 
                    skipped += 1
                    continue
                for piece in chunks(text, a.window):
                    buf.append(piece)
                    total += 1
                    flush()
                rows_done += 1
                if a.max_rows and rows_done >= a.max_rows:
                    break
            print(f"\r{rows_done:,} trajectories, {total:,} windows  ({f.parent.name})", end="", flush=True)
            if a.max_rows and rows_done >= a.max_rows:
                break
        if a.max_rows and rows_done >= a.max_rows:
            break
    flush(force=True)
    print(f"\nDone: {rows_done:,} trajectories -> {total:,} pretraining windows ({skipped:,} skipped as malformed)")

if __name__ == "__main__":
    main()