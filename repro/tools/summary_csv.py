#!/usr/bin/env python3
# Copyright (c) 2026 Keven Crick
# SPDX-License-Identifier: Apache-2.0
"""Turns the recorded runs into CSV files, one row per measurement. usage: summary_csv.py FOLDER_WITH_RUNS OUT_FOLDER

paired_timing.csv      every comparison with another exact method. ratio_* is the time of the other method divided by the time of
                       certvec, taken within each round: median, second smallest and second largest of 11 rounds. It is not the
                       quotient of the two median times in the same row.
exactness.csv          corpora of 1,000 queries that were compared with the certified dense product
approximate.csv        recall and time of an inverted file and of HNSW next to certvec; only certvec is certified
index.csv              size and build time of every index
arm_unpaired.csv       the one Arm measurement; the methods did not take turns, so it names no winner
"""
import csv, io, json, re, sys
from pathlib import Path

from certvec_job import DATA

LABEL = {"minilm384": "MiniLM", "nomic768": "nomic", "mxbai1024": "mxbai", "ada1536": "ada-002", "gauss": "isotropic", "clustered": "64 clusters"}


def where(name):
    kind, _, dim = name.partition(":")
    return LABEL[kind], int(dim) if dim else DATA[kind][3]


def rows(runs):
    timing, exact, approximate, index, arm = [], [], [], [], []
    for run, r in runs.items():
        cpu = " + ".join(r["cpu"])
        for c in r.get("cells", []):
            lost = [a for a in c["against"] if a["winner"] == "baseline"]
            fastest = min(lost, key=lambda a: a["over_engine"][0])["method"] if lost else "certvec" if all(a["winner"] == "engine" for a in c["against"]) else "undecided"
            for a in c["against"]:
                timing.append([run, *where(c["corpus"]), c["N"], "many queries" if c["mode"] == "batch" else "one query", c["k"], c["queries"], c["threads"], c["rounds"], c["engine_ms"], a["method"], a["ms"],
                               *a["over_engine"], {"engine": "certvec", "baseline": a["method"]}.get(a["winner"], "undecided"), fastest, c["survivors_pct"], c["exact_scores"], c["wrong"]])
        if r.get("mode") == "large":
            queries = int(next(a for a in r["arguments"] if a.startswith("nq="))[3:])
            text = "\n".join(r["output"])
            for name, digest in sorted(r["digests"].items()):
                corpus, n = name.split(",")
                part = text[text.index(f"== {name}: exit 0"):]
                m = re.search(r"^info \S+ P (\d+), lists (\d+), survivors ([\d.]+) %, exact scores per query ([\d.]+), ambiguous (\d+)$", part, re.M)
                built = next(b for b in r["built"] if (b["corpus"], b["N"]) == (corpus, int(n)))
                exact.append([run, r["isa"], cpu, *where(corpus), int(n), queries, 10, digest, built["head"], int(m[1]), int(m[2]), float(m[3]), float(m[4]), int(m[5])])
        for b in r.get("built", []):
            if "codes_mb" in b:
                index.append([run, r["isa"], *where(b["corpus"]), b["N"], b["vectors_mb"], round(b["codes_mb"] + b["rows_mb"] + b["other_mb"], 1), b["codes_mb"], b["rows_mb"], b["other_mb"], b["head"], b["P"], b["nlist"], b["threads"], b["build_s"]])
        for p in r.get("points", []):
            approximate.append([run, *where(p["corpus"]), p["N"], p["k"], p["queries"], p["rounds"], p["method"], p["setting"], "yes" if p["certified"] else "no", p["recall"], p["complete_answers"], p["ms"], *p["over_engine"]])
        for x in r.get("runs", []):
            m = re.match(r"(\w+) N (\d+) D (\d+) P (\d+) .*chosen (\d+), .*FP32 product ([\d.]+) .*INT8 product ([\d.]+)", x["output"][0])
            if m:
                for h in re.finditer(r"head +(\d+): ([\d.]+) \(.*?survivors (\d+), exact ([\d.]+), wrong (\d+)", "\n".join(x["output"])):
                    arm.append([run, cpu, *where(m[1]), int(m[2]), int(h[1]), int(m[5]), float(h[2]), float(m[6]), float(m[7]), int(h[3]), float(h[4]), int(h[5])])
    return {
        "paired_timing.csv": (["run", "corpus", "dimensions", "vectors", "mode", "k", "queries", "threads", "rounds", "certvec_ms_per_query", "other_method", "other_ms_per_query", "ratio_median", "ratio_low", "ratio_high", "faster_of_the_two", "fastest_in_the_cell", "rows_left_after_first_part_percent", "fp32_vectors_scored_per_query", "wrong_answers"], timing),
        "exactness.csv": (["run", "isa", "cpu", "corpus", "dimensions", "vectors", "queries", "k", "digest", "first_part_coordinates", "kept_coordinates", "lists", "rows_left_after_first_part_percent", "fp32_vectors_scored_per_query", "overlapping_intervals"], exact),
        "approximate.csv": (["run", "corpus", "dimensions", "vectors", "k", "queries", "rounds", "method", "setting", "certified", "recall", "queries_answered_completely", "ms_per_query", "ratio_median", "ratio_low", "ratio_high"], approximate),
        "index.csv": (["run", "isa", "corpus", "dimensions", "vectors", "vectors_mb", "index_mb", "codes_mb", "rows_mb", "other_mb", "first_part_coordinates", "kept_coordinates", "lists", "build_threads", "build_s"], index),
        "arm_unpaired.csv": (["run", "cpu", "corpus", "dimensions", "vectors", "first_part_coordinates", "first_part_chosen_by_the_build", "certvec_ms_per_query", "fp32_product_ms_per_query", "int8_product_ms_per_query", "rows_left_after_first_part", "fp32_vectors_scored_per_query", "wrong_answers"], arm),
    }


def tables(folder):
    """Name -> text of every CSV file."""
    runs = {f.stem: json.loads(f.read_text(encoding="utf-8")) for f in sorted(Path(folder).glob("*.json"))}
    out = {}
    for name, (head, body) in rows(runs).items():
        text = io.StringIO()
        w = csv.writer(text, lineterminator="\n")
        w.writerow(head)
        w.writerows(body)
        out[name] = text.getvalue()
    return out


if __name__ == "__main__":
    if len(sys.argv) != 3:
        raise SystemExit(__doc__)
    made = tables(sys.argv[1])
    for name, text in made.items():
        (Path(sys.argv[2]) / name).write_text(text, encoding="utf-8")
    print(", ".join(f"{name}: {text.count(chr(10)) - 1} rows" for name, text in made.items()))
