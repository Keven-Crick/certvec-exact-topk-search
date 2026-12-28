#!/usr/bin/env python3
# Copyright (c) 2026 Keven Crick
# SPDX-License-Identifier: Apache-2.0
"""Download the public embeddings used for certvec and check them against fixed SHA-256 values.

usage: fetch.py DIR [minilm384] [mxbai1024] [nomic768] [ada1536]      (without names: all four, 14.5 GB)

minilm384, mxbai1024, nomic768 are files of the VIBE benchmark, stored as they are.
ada1536 is built from KShivendu/dbpedia-entities-openai-1M: the column "openai" of all rows in file order, as FP32. Every
1,000th row (999, 1999, ...) is a query, the other 999,000 are the corpus; the queries stand at the end of the file. Needs
pyarrow and numpy; the source files are removed one by one.
The embeddings belong to their publishers and are not part of this package.
"""
import hashlib, json, os, sys, time, urllib.request
from pathlib import Path

from certvec_job import DATA

HUB = "https://huggingface.co/datasets/"
VIBE = HUB + "vector-index-bench/vibe/resolve/07b387891a221b7b073b83d2f752b76462e5fa03/"
ADA = "KShivendu/dbpedia-entities-openai-1M"


def download(url, path):
    h = hashlib.sha256()
    for attempt in range(5):
        try:
            with urllib.request.urlopen(url, timeout=60) as r, open(path, "wb") as f:
                h = hashlib.sha256()
                while b := r.read(1 << 22):
                    f.write(b)
                    h.update(b)
            return h.hexdigest()
        except OSError as e:
            print(f"{url}: {e}", file=sys.stderr)
            time.sleep(5 * (attempt + 1))
    raise SystemExit(f"cannot download {url}")


def ada(part):
    import numpy as np
    import pyarrow.parquet as pq
    info = json.load(urllib.request.urlopen(f"https://huggingface.co/api/datasets/{ADA}", timeout=60))
    tree = json.load(urllib.request.urlopen(f"https://huggingface.co/api/datasets/{ADA}/tree/{info['sha']}?recursive=true", timeout=60))
    files = sorted((x["path"], x["lfs"]["oid"]) for x in tree if x["path"].endswith(".parquet"))
    h, row, queries = hashlib.sha256(), 0, []
    with open(part, "wb") as out:
        for name, want in files:
            tmp = part.with_suffix(".parquet")
            if download(f"{HUB}{ADA}/resolve/{info['sha']}/{name}", tmp) != want:
                raise SystemExit(f"{name} has the wrong checksum")
            for batch in pq.ParquetFile(tmp).iter_batches(batch_size=4096, columns=["openai"], use_threads=False):
                x = batch.column(0).flatten().to_numpy(zero_copy_only=False).astype(np.float32).reshape(len(batch), -1)
                is_query = np.arange(row, row + len(x)) % 1000 == 999
                row += len(x)
                queries.append(x[is_query])
                b = x[~is_query].tobytes()
                out.write(b)
                h.update(b)
            tmp.unlink()
            print(name, flush=True)
        b = np.concatenate(queries).tobytes()
        out.write(b)
        h.update(b)
    return h.hexdigest()


def main():
    folder, names = Path(sys.argv[1]), sys.argv[2:] or list(DATA)
    folder.mkdir(parents=True, exist_ok=True)
    for name in names:
        file, want = DATA[name][:2]
        path, part = folder / file, folder / (file + ".part")
        if path.exists():
            with open(path, "rb") as f:
                have = hashlib.file_digest(f, "sha256").hexdigest()
        else:
            have = ada(part) if name == "ada1536" else download(VIBE + file, part)
            if have == want:
                os.replace(part, path)
        if have != want:
            raise SystemExit(f"{name}: SHA-256 is {have}, expected {want}")
        print(name, "ok", flush=True)


if __name__ == "__main__":
    main()
