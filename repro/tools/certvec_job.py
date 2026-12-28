#!/usr/bin/env python3
# Copyright (c) 2026 Keven Crick
# SPDX-License-Identifier: Apache-2.0
"""Job for certvec: certified exact top-k inner-product search.

mode=check     rebuilds from scratch and runs check.sh: the bound of every vector at every level, exactness on synthetic
               corpora against exact arithmetic, deliberate defects, refused input. Each with and without sanitizers.
mode=large     builds and stores indexes for the timed jobs (build.cpp). With each of them every exact method has to give the
               same answers (verify.cpp); digest of ids and exact scores. Also compiles the programs of the timed jobs, so
               that those don't spend their time with it.
mode=graph     builds and stores an HNSW graph for mode=frontier.
mode=tune      builds index configurations and times them against the dense matrix product, one thread.
mode=bench     the engine against the other exact methods (bench.cpp), with an interval and a winner for each. Uses the stored
               indexes.
               blas=FILE is a library with cblas_sgemm for the dense product; without it only our own kernels are used.
mode=frontier  recall and time of approximate search next to the engine (frontier.cpp), inverted file and HNSW one by one.

A corpus is a name from DATA below or a synthetic one: gauss:D (isotropic), clustered:D (64 clusters).
PASS says that every certified answer was right. It never says who is faster; the measurements are in the receipt.

Arguments: tar=src.tar tar_sha256=HEX isa_expect=x86_64|aarch64 mode=... out=result.json
           large:    data=DIR runs=CORPUS,N/CORPUS,N nq=N threads=T lists=0|1 tag=TAG
           tune:     data=DIR corpus=NAME n=N nq=N threads=T rounds=R configs=A;B;C
           graph:    data=DIR corpus=NAME n=N threads=T m=M ef=EF tag=TAG
           bench:    data=DIR runs=CORPUS,N,ROUNDS,CELL;CELL/... threads=T tag=TAG [blas=FILE]
           frontier: data=DIR corpus=NAME n=N threads=T rounds=R nq=N k=K tag=TAG
Exit 0 = PASS, 1 = FAIL (a wrong result), 2 = ERROR (host or input; no verdict).
"""
import hashlib, json, os, platform, re, resource, shutil, statistics, subprocess, sys, tarfile, tempfile, threading, time
from pathlib import Path

DATA = {
    # name: file, SHA-256, rows, dimensions, byte offsets of the corpus and of the queries (as in data.hpp)
    "minilm384": ("yahoo-minilm-384-normalized.hdf5", "8b0519850249d7ea4aea258eb43ae837dca1bb2f7a85ee0a5145afdb699c4136", 677305, 384, 6144, 1040346624),
    "nomic768": ("arxiv-nomic-768-normalized.hdf5", "8be0993b978b0d0ef023d21d878251a5ed09e058adb25994553c08388d37d414", 1344643, 768, 6144, 4130749440),
    "mxbai1024": ("agnews-mxbai-1024-euclidean.hdf5", "acb2712c1717e1309e316c20701e534bc4d3015917e6b7667baed2b3592218d0", 769382, 1024, 6144, 3151394816),
    "ada1536": ("ada002-dbpedia-999000x1536.f32", "4ea01bd18fd101377b574a57b71616a65e05f46892e6a964521b7449e160c19d", 999000, 1536, 0, 6137856000),
}


class Fail(Exception):
    """The package is wrong."""


class Host(Exception):
    """The host or an input is not what the job needs; no verdict."""


def sha(path):
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def host(ok, text):
    if not ok:
        raise Host(text)


def load():
    return Path("/proc/loadavg").read_text().split()[:3]


def march():
    """AVX2, or NEON with the INT8 matrix instructions where the CPU has them (as in check.sh)."""
    if platform.machine() == "x86_64":
        return "x86-64-v3"
    return "armv8.2-a+dotprod" + ("+i8mm" if re.search(r"\bi8mm\b", Path("/proc/cpuinfo").read_text()) else "")


def corpus_file(cfg, corpus, rep):
    """Checks the file of a real corpus. Synthetic ones have none."""
    if ":" in corpus:
        return
    host(corpus in DATA, "unknown corpus")
    path = Path(cfg["data"]) / DATA[corpus][0]
    host(path.is_file(), f"{path} is missing on this host")
    host(sha(path) == DATA[corpus][1], f"{path} has the wrong checksum")
    rep.setdefault("data_sha256", {})[corpus] = DATA[corpus][1]


def stored(cfg, corpus, n, end):
    return Path(cfg["data"]) / "index" / f"{corpus.replace(':', '-')}-{int(n)}-{cfg['tag']}.{end}"


def need_stored(path, rep):
    host(path.is_file(), f"{path} is missing; the job that builds it has to run first")
    rep.setdefault("stored", {})[path.name] = sha(path)
    return path


def program(cfg, src, rep, name):
    """One program of this source archive: compiled now, or taken from the data folder if an earlier job compiled it."""
    rep["march"] = march()
    kept = Path(cfg["data"]) / "bin" / f"{name}-{cfg['tar_sha256'][:16]}-{rep['march']}"
    compiled = not kept.is_file()
    if compiled:
        cmd = ["g++", "-std=c++20", "-O3", "-march=" + rep["march"], "-ffp-contract=off", "-Wall", "-Wextra", "-Werror", "-pthread", "-isystem", "third_party", name + ".cpp", "-o", name]
        b = subprocess.run(cmd, cwd=src, capture_output=True, text=True)
        if b.returncode:
            raise Fail("build failed: " + b.stderr[-1500:])
        kept.parent.mkdir(exist_ok=True)
        part = kept.with_name(f"{kept.name}.{os.getpid()}")
        shutil.copy2(src / name, part)
        part.rename(kept)
    rep.setdefault("programs", {})[name] = {"sha256": sha(kept), "compiled_by_this_job": compiled}
    return kept


def others(pid, stop, seen):
    """Once a second: how many CPU cores everything on this host except process `pid` keeps busy."""
    tick, last = os.sysconf("SC_CLK_TCK"), None
    while True:
        try:
            host_cpu = Path("/proc/stat").read_text().split("\n", 1)[0].split()[1:]
            own = Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()
        except OSError:
            return
        now = time.perf_counter(), sum(int(host_cpu[i]) for i in (0, 1, 2, 5, 6, 7)) / tick, (int(own[11]) + int(own[12])) / tick
        if last:
            seen.append(max(0.0, (now[1] - last[1] - now[2] + last[2]) / (now[0] - last[0])))
        last = now
        if stop.wait(1):
            return


def lines(rep, *cmd):
    """Runs a program and returns its JSON lines. Any exit code but 0 is a failure."""
    rep.setdefault("loadavg", []).append(load())
    env = os.environ | {"OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "1", "OPENBLAS_VERBOSE": "2"}   # our threads call it, not the other way round
    p = subprocess.Popen([str(c) for c in cmd], env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    stop, seen = threading.Event(), []
    watch = threading.Thread(target=others, args=(p.pid, stop, seen))
    watch.start()
    r = subprocess.CompletedProcess(cmd, None, *p.communicate())
    r.returncode = p.returncode
    stop.set()
    watch.join()
    if seen:
        rep.setdefault("cores_used_by_others", []).append({"median": round(statistics.median(seen), 2), "most": round(max(seen), 2), "seconds": len(seen)})
    rep["loadavg"].append(load())
    if core := re.search(r"^Core: (.+)$", r.stdout + r.stderr, re.M):
        rep["openblas_core"] = core.group(1)
    got = [json.loads(x) for x in r.stdout.splitlines() if x.startswith("{")]
    if r.returncode:
        rep["partial"] = got
        raise Fail(f"{Path(cmd[0]).name} exit {r.returncode}: " + r.stderr[-1500:])
    return got


def check(cfg, src, rep):
    r = subprocess.run(["bash", "check.sh"], cwd=src, capture_output=True, text=True)
    rep["output"] = (r.stdout + r.stderr).splitlines()
    m = re.search(rf"^CHECK PASS {platform.machine()} digest ([0-9a-f]{{16}})$", r.stdout, re.M)
    if r.returncode or not m:
        raise Fail("check.sh did not pass")
    rep["cross_isa_digest"] = m.group(1)


def large(cfg, src, rep):
    build, verify = program(cfg, src, rep, "build"), program(cfg, src, rep, "verify")
    for name in ("bench", "frontier"):   # for the timed jobs
        program(cfg, src, rep, name)
    rep["built"], rep["output"], rep["digests"] = [], [], {}
    for run in cfg["runs"].split("/"):
        corpus, n = run.split(",")
        corpus_file(cfg, corpus, rep)
        path = stored(cfg, corpus, n, "cvx")
        path.parent.mkdir(exist_ok=True)
        rep["built"] += lines(rep, build, cfg["data"], corpus, n, cfg["threads"], "default", path)
        need_stored(path, rep)
        r = subprocess.run([str(x) for x in (verify, "large", cfg["data"], corpus, n, cfg["nq"], cfg["threads"], cfg["lists"], path)], capture_output=True, text=True)
        out = (r.stdout + r.stderr).splitlines()
        rep["output"] += [f"== {run}: exit {r.returncode}"] + out
        m = re.search(r"^digest ([0-9a-f]{16})$", r.stdout, re.M)
        if r.returncode or not m or out[-1] != "PASS":
            raise Fail(f"verification did not pass on {run}")
        rep["digests"][run] = m.group(1)


def tune(cfg, src, rep):
    corpus_file(cfg, cfg["corpus"], rep)
    configs = cfg["configs"].split(";")
    rep["cells"] = lines(rep, program(cfg, src, rep, "tune"), cfg["data"], cfg["corpus"], cfg["n"], cfg["nq"], cfg["threads"], cfg["rounds"], *configs)
    if len(rep["cells"]) != len(configs) or any(c["wrong"] for c in rep["cells"]):
        raise Fail("a configuration is missing or wrong")


def graph(cfg, src, rep):
    corpus_file(cfg, cfg["corpus"], rep)
    path = stored(cfg, cfg["corpus"], cfg["n"], "hnsw")
    path.parent.mkdir(exist_ok=True)
    part = path.with_suffix(".part")
    rep["built"] = lines(rep, program(cfg, src, rep, "frontier"), "graph", cfg["data"], cfg["corpus"], cfg["n"], cfg["threads"], cfg["m"], cfg["ef"], part)
    part.rename(path)
    need_stored(path, rep)


def bench(cfg, src, rep):
    if "blas" in cfg:
        host(Path(cfg["blas"]).is_file(), cfg["blas"] + " is missing on this host")
        rep["blas"] = {"file": Path(cfg["blas"]).resolve().name, "sha256": sha(cfg["blas"])}
    rep["index"], rep["cells"] = [], []
    for run in cfg["runs"].split("/"):
        corpus, n, rounds, cells = run.split(",")
        corpus_file(cfg, corpus, rep)
        index = need_stored(stored(cfg, corpus, n, "cvx"), rep)
        got = lines(rep, program(cfg, src, rep, "bench"), cfg["data"], corpus, n, cfg["threads"], rounds, f"@{index}", cfg.get("blas", "-"), *cells.split(";"))
        done = [x["cell"] for x in got if "cell" in x]
        rep["index"] += [x["index"] for x in got if "index" in x]
        rep["cells"] += done
        if len(done) != len(cells.split(";")) or any(c["wrong"] for c in done):
            raise Fail(f"a cell of {run} is missing or wrong")


def frontier(cfg, src, rep):
    corpus_file(cfg, cfg["corpus"], rep)
    index, hnsw = (need_stored(stored(cfg, cfg["corpus"], cfg["n"], end), rep) for end in ("cvx", "hnsw"))
    rep["points"] = []
    for other in ("-", hnsw):
        got = lines(rep, program(cfg, src, rep, "frontier"), "time", cfg["data"], cfg["corpus"], cfg["n"], cfg["threads"], cfg["rounds"], cfg["nq"], cfg["k"], index, other)
        points = [x["point"] for x in got if "point" in x]
        if len(points) < 2 or not points[0]["certified"] or points[0]["recall"] != 1:
            raise Fail("the exact engine is missing or wrong")
        rep["points"] += points


MODES = {"check": check, "large": large, "tune": tune, "graph": graph, "bench": bench, "frontier": frontier}


def main():
    cfg = dict(a.split("=", 1) for a in sys.argv[1:])
    out = Path(cfg["out"]).resolve()
    start = time.perf_counter()
    cpu = subprocess.run(["lscpu"], capture_output=True, text=True).stdout
    rep = {"mode": cfg.get("mode"), "isa": platform.machine(), "node": platform.node(), "cpu": sorted(set(re.findall(r"^Model name:\s*(.+)$", cpu, re.M))),
           "verdict": "ERROR", "complete": False, "script_sha256": sha(__file__), "tar_sha256": cfg.get("tar_sha256"), "arguments": sys.argv[1:]}
    code = 2
    work = Path(tempfile.mkdtemp(prefix="certvec_work_", dir=str(out.parent)))
    try:
        host(platform.machine() == cfg["isa_expect"], "wrong architecture")
        host(cfg.get("mode") in MODES, "mode has to be one of " + ", ".join(MODES))
        host(shutil.which("g++"), "no g++ on this host")
        host(sha(cfg["tar"]) == cfg["tar_sha256"], "source archive has the wrong checksum")
        with tarfile.open(cfg["tar"]) as t:
            t.extractall(work, filter="data")
        rep["compiler"] = subprocess.run(["g++", "--version"], capture_output=True, text=True).stdout.splitlines()[0]
        MODES[cfg["mode"]](cfg, work / "src", rep)
        rep["verdict"], rep["complete"], code = "PASS", True, 0
    except Fail as e:
        rep["verdict"], rep["error"], code = "FAIL", str(e), 1
    except Exception as e:
        rep["error"] = type(e).__name__ + ": " + str(e)
    finally:
        shutil.rmtree(work, ignore_errors=True)
        rep["wall_s"] = round(time.perf_counter() - start, 1)
        rep["peak_gib"] = round(resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss / 2**20, 2)   # largest single program
        out.write_text(json.dumps(rep, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    print(rep["verdict"], rep.get("error", ""), "%.1f s" % rep["wall_s"])
    return code


if __name__ == "__main__":
    raise SystemExit(main())
