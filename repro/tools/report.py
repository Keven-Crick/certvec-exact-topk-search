#!/usr/bin/env python3
# Copyright (c) 2026 Keven Crick
# SPDX-License-Identifier: Apache-2.0
"""Turns the recorded runs of certvec_job.py into the tables of tables.md. usage: report.py FOLDER_WITH_RUNS

A factor is the time of the other method divided by the time of certvec, taken round by round; the brackets hold the interval
of bench.cpp. A cell is won only if the interval excludes 1 for every other exact method.
"""
import json, re, sys
from pathlib import Path

from certvec_job import DATA

CORPUS = {"minilm384": "MiniLM, 384", "nomic768": "nomic, 768", "mxbai1024": "mxbai, 1024", "ada1536": "ada-002, 1536"}
SHORT = {"FP32 matrix product": "FP32 product", "FP32 matrix product, BLAS": "FP32 product, BLAS", "INT8 matrix product": "INT8 product", "inverted file, triangle inequality": "IVF, triangle inequality",
         "progressive Cauchy-Schwarz": "Cauchy-Schwarz"}


def corpus(c):
    if c["corpus"] in CORPUS:
        return CORPUS[c["corpus"]]
    kind, dim = c["corpus"].split(":")
    return {"gauss": "isotropic", "clustered": "64 clusters"}[kind] + ", " + dim


def machine(r):
    if r["isa"] == "x86_64":
        return r["cpu"][0] + ", AVX2"
    return " + ".join(r["cpu"]) + ", NEON" + (" with i8mm" if "i8mm" in r.get("march", "") else "")


def ms(x):
    return f"{x:.0f}" if x >= 100 else f"{x:.1f}" if x >= 10 else f"{x:.2f}" if x >= 0.1 else f"{x:.3f}"


def factor(a):
    mid, lo, hi = a["over_engine"]
    return f"{ms(a['ms'])} ({mid:.2f}x, {lo:.2f} to {hi:.2f})"


def verdict(cell):
    lost = [a for a in cell["against"] if a["winner"] == "baseline"]
    if lost:
        best = min(lost, key=lambda a: a["over_engine"][0])
        return SHORT.get(best["method"], best["method"])
    return "certvec" if all(a["winner"] == "engine" for a in cell["against"]) else "undecided"


def table(head, rows):
    print("| " + " | ".join(head) + " |")
    print("|" + "---|" * len(head))
    for r in rows:
        print("| " + " | ".join(str(x) for x in r) + " |")
    print()


def main():
    jobs = {f.stem: json.loads(f.read_text()) for f in sorted(Path(sys.argv[1]).glob("*.json"))}
    print("### Correctness\n")
    runs = {}   # what was checked -> architecture -> verdict, digest, job
    for name, r in jobs.items():
        if "mode" not in r:   # an experiment of dev_job.py
            continue
        arg = dict(a.split("=", 1) for a in r["arguments"])
        if r["mode"] == "check":
            runs.setdefault((0, 0, 0, "all small checks"), []).append((r["isa"], r["verdict"], r.get("cross_isa_digest"), name))
        if r["mode"] == "large":
            for run in arg["runs"].split("/"):
                c, n = run.split(",")
                digest = r["digests"].get(run)
                dim = int(c.split(":")[1]) if ":" in c else DATA[c][3]
                runs.setdefault((1 + (":" in c), dim, -int(n), f"{corpus({'corpus': c})}, {int(n):,} vectors, {arg['nq']} queries"), []).append((r["isa"], "PASS" if digest else r["verdict"], digest, name))
    rows = []
    for (*_, what), some in sorted(runs.items()):
        digests = {d for _, _, d, _ in some}
        same = "" if len({i for i, _, _, _ in some}) < 2 else "yes" if len(digests) == 1 and None not in digests else "NO"
        rows.append((what, "<br>".join(f"{i}: {v}, {j}" for i, v, _, j in sorted(some)), ", ".join(sorted(str(d) for d in digests)), same))
    table(("Run", "Verdict and job", "Digest of ids and exact scores", "Same on both"), rows)
    by = {}
    for name, r in jobs.items():
        for c in r.get("cells") or []:
            if "against" in c:
                by.setdefault(machine(r), []).append((c, name))
    tally = {}
    for m, cells in by.items():
        for mode, title in (("batch", "many queries at once"), ("single", "one query at a time, one thread")):
            some = sorted((c for c in cells if c[0]["mode"] == mode), key=lambda x: (":" in x[0]["corpus"], x[0]["D"], -x[0]["N"], x[0]["threads"], x[0]["k"]))
            if not some:
                continue
            names = list(dict.fromkeys(a["method"] for c, _ in some for a in c["against"]))
            print(f"### {m}: {title}\n\nMilliseconds per query.\n")
            rows = []
            for c, job in some:
                got = {a["method"]: factor(a) for a in c["against"]}
                win = verdict(c)
                tally.setdefault((m, mode), {}).setdefault("certvec" if win == "certvec" else "undecided" if win == "undecided" else "baseline", []).append(1)
                rows.append((corpus(c), f"{c['N']:,}", c["k"], *([c["threads"]] if mode == "batch" else []), ms(c["engine_ms"]), *(got.get(n, "") for n in names), win, job))
            table(("Data", "Vectors", "k", *(["Threads"] if mode == "batch" else []), "certvec", *(SHORT.get(n, n) for n in names), "Fastest", "Job"), rows)
    lost = [(m, c, a) for m, cells in by.items() for c, _ in cells for a in c["against"] if a["winner"] == "baseline"]
    if lost:
        print("### Every case in which another exact method is faster\n")
        table(("Machine", "Mode", "Threads", "Data", "Vectors", "k", "Faster method", "Time / certvec"),
              [(m, c["mode"], c["threads"], corpus(c), f"{c['N']:,}", c["k"], SHORT.get(a["method"], a["method"]), f"{a['over_engine'][0]:.2f}, {a['over_engine'][1]:.2f} to {a['over_engine'][2]:.2f}") for m, c, a in lost])
    if tally:
        print("### Cells won\n")
        table(("Machine", "Mode", "certvec", "other exact method", "undecided"), [(m, mode, *(len(t.get(k, [])) for k in ("certvec", "baseline", "undecided"))) for (m, mode), t in tally.items()])
    for name, r in jobs.items():
        if r.get("points"):
            p0 = r["points"][0]
            print(f"### {machine(r)}: approximate search on {corpus(p0)}, {p0['N']:,} vectors, k = {p0['k']}\n\nOne thread, {p0['queries']} queries, job {name}. Only certvec is certified. The other methods rank in FP32 and guarantee nothing, even where they found every result of these queries.\n")
            table(("Method", "Setting", "Recall", "Queries answered completely", "ms per query", "Time / certvec"),
                  [(p["method"], p["setting"], f"{100 * p['recall']:.2f} %", f"{100 * p['complete_answers']:.0f} %", ms(p["ms"]), f"{p['over_engine'][0]:.2f}") for p in r["points"]])
    single = []   # sweeps of dev_job.py: medians of runs one after the other, no paired rounds
    for name, r in jobs.items():
        for run in r.get("runs") or []:
            m = re.match(r"(\w+) N (\d+) D (\d+) .*chosen (\d+), .*FP32 product ([\d.]+) .*INT8 product ([\d.]+)", run["output"][0])
            if m:
                heads = {int(h): (float(t), float(e), int(w)) for h, t, e, w in re.findall(r"head +(\d+): ([\d.]+) .*?exact ([\d.]+), wrong (\d+)", "\n".join(run["output"]))}
                pick = min(heads, key=lambda h: (abs(h - int(m[4])), h))
                t, exact, wrong = heads[pick]
                single.append((machine(r), CORPUS[m[1]], f"{int(m[2]):,}", f"{pick} ({m[4]})", ms(t), f"{float(m[5]):.2f} ({float(m[5]) / t:.1f}x)", f"{float(m[6]):.2f} ({float(m[6]) / t:.2f}x)", f"{exact:.0f}", wrong, name))
    if single:
        print("### Arm: one measurement without paired rounds\n\nk = 10, 96 queries at once on one thread, median of several runs one after the other. No winner is named, because the methods did not take turns.\n")
        table(("Machine", "Data", "Vectors", "First part (automatic choice)", "certvec, ms", "FP32 product, ms", "INT8 product, ms", "Exact scores per query", "Wrong answers", "Job"), single)
    timed = [(name, r) for name, r in jobs.items() if r.get("cores_used_by_others")]
    if timed:
        print("### How undisturbed the timed jobs were\n\nCPU cores that all other processes of the machine kept busy meanwhile, sampled once a second, and the load average before the first and after the last program.\n")
        table(("Job", "Machine", "Mode", "Others, median", "Others, most", "Load average"),
              [(name, machine(r), r["mode"], ", ".join(f"{x['median']:.1f}" for x in r["cores_used_by_others"]), f"{max(x['most'] for x in r['cores_used_by_others']):.1f}", f"{r['loadavg'][0][0]} to {r['loadavg'][-1][0]}") for name, r in timed])
    built = [(name, b, r) for name, r in jobs.items() for b in r.get("built") or [] if "codes_mb" in b]
    if built:
        print("### Index size and build time\n")
        table(("Data", "Vectors", "Vectors, MB", "Index, MB", "First part of", "Build", "Machine", "Job"),
              [(corpus(b), f"{b['N']:,}", f"{b['vectors_mb']:,.0f}", f"{b['codes_mb'] + b['rows_mb'] + b['other_mb']:,.0f} ({100 * (b['codes_mb'] + b['rows_mb'] + b['other_mb']) / b['vectors_mb']:.0f} %)", f"{b['head']} of {b['D']}", f"{b['build_s']:.0f} s on {b['threads']} threads", r["isa"], name) for name, b, r in sorted(built, key=lambda x: (":" in x[1]["corpus"], x[1]["D"], -x[1]["N"], x[2]["isa"]))])


if __name__ == "__main__":
    main()
