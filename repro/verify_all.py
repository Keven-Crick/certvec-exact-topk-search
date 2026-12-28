#!/usr/bin/env python3
# Copyright (c) 2026 Keven Crick
# SPDX-License-Identifier: Apache-2.0
"""Quick check of this folder. No network, no Lean, nothing is written here. Needs Linux on x86-64 with AVX2 or on AArch64,
Python 3.12 or later and GCC 13 or later (another compiler for C++20: set CXX).

    python3 -I -B verify_all.py

1. Files.     SHA256SUMS lists every file and nothing else is here. source_edits.json agrees with the files, and src/, packed
              again, is byte for byte the source archive of all recorded runs.
2. Engine.    src/verify.cpp is compiled in a temporary folder and runs its small checks there, side by side (through
              tools/small_parts.cpp): every exact method against 640-bit integer arithmetic on eight kinds of synthetic data, and
              the engine at both ends of the number range, the queries included on which an earlier revision lost results
              through NaN. The digest of all ids and exact scores has to be the one that was recorded on x86-64 and AArch64.
              Fifteen runs with one safeguard removed have to lose results, and damaged index files and input outside the
              contract have to be refused.
3. Records.   The tables and CSV files in recorded_results/ follow again from the recorded runs. No run has a wrong answer, both
              architectures have the same digests, and the counts of won and lost comparisons are those stated in README.md.
4. Lean.      Without running it: 366 theorems, each of them in Audit.lean, no forbidden word, no dependency, and
              lean_verification_receipt.json belongs to these files.
5. Controls.  Copies of this folder with one fault each have to be refused, each for the right reason.

verify.py does more: all checks with full optimisation and with sanitizers, and the Lean proofs themselves.
Exit code 0: everything passed. 1: a check failed. 2: the machine or a tool is not as needed."""
import hashlib
import importlib.util
import json
import os
import platform
import re
import shutil
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parent
DIGEST = "52dc959f4f18d7f2"  # ids and exact scores of all small checks, the same on x86-64 and AArch64
KINDS = ("gauss", "clustered", "ties", "copies", "permuted", "onehot", "wild", "axis")
TOOLCHAIN = "leanprover/lean4:v4.37.0"
THEOREMS = {"CertVec": 136, "shared": 230, "private": 31}
AXIOMS = {"propext", "Classical.choice", "Quot.sound"}
FORBIDDEN = r"\b(sorry|admit|axiom|native_decide|bv_decide|unsafe|partial|implemented_by|extern|opaque|set_option)\b"
STATEMENTS = ("rotation_identity gram_error_sq tail_normSq tail_normSq_le rotation_bound rotation_bound_stored block_cs edge_mono level_bound quad_upper quad_slack quad_split_upper quad_split_slack "
              "quads_upper quads_slack quads_upper8 quads_slack8 table_sound tables_sound clip_sound clip_entry_le no_wrap skip_sound query_rounding row_bound row_head_bound skip_not_in_topk tie_kept "
              "theta_mono scan_exact certvec_exact query8_rounding score_le_product score_le_mixed").split()
COUNTEREXAMPLES = ("averages_down tie_skipped tail_left_out gram_error_left_out clipped_at_top budget_ignored norm_rounded_down theta_from_upper_ends entry_rounded_down wrong_centre "
                   "int8_rounding_left_out").split()


class Failed(Exception):
    """A check does not pass."""


class Missing(Exception):
    """The machine or a tool is not as needed; says nothing about this folder."""


def need(ok, why, kind=Failed):
    if not ok:
        raise kind(why)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def load(root, name):
    return json.loads((root / name).read_text(encoding="utf-8"))


def module(root, name):
    """A module of tools/, also under python3 -I."""
    folder = str(root / "tools")
    sys.path.insert(0, folder)
    try:
        spec = importlib.util.spec_from_file_location(name, root / "tools" / (name + ".py"))
        m = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(m)
        return m
    finally:
        sys.path.remove(folder)


def writable_copy(source, target):
    """Copies a folder that may be read-only; only the owner can read and change the copy."""
    shutil.copytree(source, target, copy_function=shutil.copyfile, ignore=shutil.ignore_patterns(".lake", "__pycache__"))
    for p in [target, *target.rglob("*")]:
        p.chmod(0o700 if p.is_dir() else 0o600)
    return target


# 1. Files --------------------------------------------------------------------------------------------------------------

def files(root):
    """SHA256SUMS lists every file of the folder with the right digest, and no other file or link is there."""
    listed = {}
    for line in (root / "SHA256SUMS").read_text(encoding="utf-8").splitlines():
        m = re.fullmatch(r"([0-9a-f]{64})  (\S.*)", line)
        need(m and m[2] not in listed, "SHA256SUMS: bad line: " + line[:80])
        listed[m[2]] = m[1]
    here = set()
    for p in root.rglob("*"):
        need(not p.is_symlink(), "symbolic link: " + p.name)
        if p.is_file():
            here.add(p.relative_to(root).as_posix())
    need(here - {"SHA256SUMS"} == set(listed), "files and SHA256SUMS differ: " + ", ".join(sorted((here - {"SHA256SUMS"}) ^ set(listed))[:5]))
    for name, digest in listed.items():
        need(sha((root / name).read_bytes()) == digest, "changed file: " + name)
    return listed


def sources(root):
    """source_edits.json agrees with the files, and src/ is the archive of the recorded runs."""
    edits = load(root, "source_edits.json")
    for name, digest in edits["unchanged"].items():
        need(sha((root / name).read_bytes()) == digest, "source_edits.json: not the recorded source: " + name)
    for name, e in edits["edited"].items():
        text = (root / name).read_text(encoding="utf-8")
        need(sha(text.encode()) == e["sha256_after"], "source_edits.json: other edits than listed: " + name)
        lines = text.splitlines()
        for x in e["lines"]:
            need(lines[x["line"] - 1] == x["now"], f"source_edits.json: {name}, line {x['line']} is not as listed")
    pack = module(root, "pack_src")
    runs = [load(root, p.relative_to(root)) for p in sorted((root / "recorded_results/runs").glob("*.json"))]
    named = {r["tar_sha256"] for r in runs if "tar_sha256" in r}
    need({sha(pack.pack(root))} == named == {pack.RECORDED}, "src/ is not the archive of the recorded runs")
    return len(edits["unchanged"]), len(edits["edited"]), sum("tar_sha256" in r for r in runs)


# 2. Engine -------------------------------------------------------------------------------------------------------------

def machine():
    """The -march option of this machine and its INT8 kernel."""
    need(sys.platform == "linux" and platform.machine() in ("x86_64", "aarch64"), "needs Linux on x86-64 or AArch64", Missing)
    flags = set(Path("/proc/cpuinfo").read_text().split())
    if platform.machine() == "x86_64":
        need({"avx2", "fma", "f16c"} <= flags, "needs AVX2, FMA and F16C", Missing)
        return "x86-64-v3", "AVX2"
    need("asimddp" in flags, "needs the dot product instructions of Armv8.2", Missing)
    return ("armv8.2-a+dotprod+i8mm", "NEON with i8mm") if "i8mm" in flags else ("armv8.2-a+dotprod", "NEON")


def compiler():
    cxx = shutil.which(os.environ.get("CXX", "g++"))
    need(cxx, "no C++ compiler", Missing)
    return cxx, subprocess.run([cxx, "--version"], capture_output=True, text=True).stdout.splitlines()[0]


def judge_small(text, code, isa):
    """The output of `verify small` says that everything passed, and that every check and every control took part."""
    lines = text.splitlines()
    bad = [x for x in lines if x.startswith("FAIL ")]
    need(code == 0 and not bad and lines[-1:] == ["PASS"], f"engine: exit code {code}: {(bad or lines[-3:])[:3]}")
    ok = [x[5:] for x in lines if x.startswith("ok   ")]
    need(len(ok) == 81, f"engine: {len(ok)} checks instead of 81")
    exact = [x for x in ok if x.startswith("exact: ")]
    need({x.split()[1] for x in exact} == set(KINDS), "engine: a kind of synthetic data is missing")
    ends = [x for x in ok if x.startswith("extremes: ")]
    need(len(ends) == 5 and all(re.search(r": 0 wrong\b", x) for x in ends), "engine: the ends of the number range")
    nan = [m for x in ends if (m := re.search(r"axis, .*; control, unit without its lower limit: (\d+) of 6 answers wrong$", x))]
    removed = [m for x in ok if (m := re.fullmatch(r"control, (one query|many queries): (.+): (\d+) of (\d+) answers wrong, intact engine 0", x))]
    need(len(nan) == 1 and int(nan[0][1]) > 0 and len(removed) == 14 and all(int(m[3]) > 0 for m in removed), "engine: a removed safeguard was not noticed")
    if isa == "x86_64":
        need(any(re.fullmatch(r"control, 16-bit sums without the limit for the unit: [1-9]\d* of 15870 products wrong", x) for x in ok), "engine: the control of the 16-bit sums is missing")
    flips = [m for x in ok if (m := re.fullmatch(r"refuses an index file with one flipped bit: (\d+) tried, 0 accepted", x))]
    refused = sum(x.startswith("refuses ") for x in ok)
    need(len(flips) == 1 and refused == 17, "engine: refused input")
    m = re.search(r"^digest ([0-9a-f]{16})$", text, re.M)
    need(m and m[1] == DIGEST, f"engine: digest {m and m[1]} instead of {DIGEST}")
    return {"exact": len(exact), "nan": int(nan[0][1]), "removed": len(removed) + 1, "flips": int(flips[0][1]), "refused": refused}


def engine(work):
    """Compiles tools/small_parts.cpp, which includes src/verify.cpp, in the folder `work` and runs all small checks there, side by side.
    Every part starts with the recorded digest of the part before it and has to end with its own."""
    march, kernel = machine()
    cxx, version = compiler()
    start = time.monotonic()
    for parallel in (["-flto=auto"], []) if "g++" in version or "GCC" in version else ([],):  # GCC then optimises on all cores
        p = subprocess.run([cxx, "-std=c++20", "-O2", *parallel, "-ffp-contract=off", "-march=" + march, "-pthread", str(ROOT / "tools/small_parts.cpp"), "-o", str(work / "parts")], cwd=work, capture_output=True, text=True)
        if p.returncode == 0:
            break
    need(p.returncode == 0, "engine: tools/small_parts.cpp does not compile: " + p.stderr[-1500:])
    compiled = time.monotonic()
    chain = load(ROOT, "tools/small_parts.json")
    digests = [chain["start"], *chain["after"]]
    n = len(chain["after"])
    need(subprocess.run([str(work / "parts"), "list"], capture_output=True, text=True).stdout.split() == [str(i) for i in range(n)], "engine: other parts than recorded")

    def part(i):
        folder = work / str(i)
        folder.mkdir(mode=0o700)
        return subprocess.run([str(work / "parts"), str(i), digests[i]], cwd=folder, capture_output=True, text=True)
    with ThreadPoolExecutor(max(2, min(n, len(os.sched_getaffinity(0))))) as pool:
        slowest = [n - 3, n - 4, 18, 15, 3, 6, 38, 21, 9, 12, 14]  # started first
        jobs = {i: pool.submit(part, i) for i in dict.fromkeys([*slowest, *range(n)])}
    text, products = [], 0
    for i in range(n):
        p = jobs[i].result()
        *lines, used, digest, verdict = p.stdout.splitlines() or ["", "", ""]
        need(p.returncode == 0 and verdict == "PASS", f"engine: part {i}, exit code {p.returncode}: {[x for x in p.stdout.splitlines() if x.startswith('FAIL')][:2] or p.stderr[-300:]}")
        need(digest == "digest " + digests[i + 1], f"engine: part {i} ends with {digest} instead of {digests[i + 1]}")
        products += int(used.split()[1])
        text += lines
        if i == n - 4:  # the next line of small() in verify.cpp
            text.append(f"{'ok  ' if products > 100000 else 'FAIL'} the matrix product of the engine was used: {products} rows times queries")
    text = "\n".join([*text, "digest " + digests[n], "PASS"])
    ran = time.monotonic()
    k = judge_small(text, 0, platform.machine())
    return text, [
        f"engine: 81 checks passed ({platform.machine()}, {kernel}, {version}; compiled in {compiled - start:.0f} s, {n} parts ran in {ran - compiled:.0f} s)",
        f"digest {DIGEST} of all ids and exact scores, as recorded on x86-64 and AArch64",
        f"{k['exact']} corpora of {len(KINDS)} kinds and both ends of the number range agree with 640-bit integer arithmetic; {k['removed']} of 15 removed safeguards lose results, the limit against NaN {k['nan']} of 6 answers",
        f"refused: {k['flips']} of {k['flips']} index files with one flipped bit, truncated and extended files, input outside the contract"]


# 3. Records ------------------------------------------------------------------------------------------------------------

def records(root):
    """tables.md and the CSV files follow from the recorded runs; the runs are free of wrong answers and agree with each other."""
    out = root / "recorded_results"
    p = subprocess.run([sys.executable, "-B", str(root / "tools/report.py"), str(out / "runs")], capture_output=True, text=True, env=dict(os.environ, PYTHONDONTWRITEBYTECODE="1"))
    need(p.returncode == 0, "records: report.py: " + p.stderr[-500:])
    need(p.stdout == (out / "tables.md").read_text(encoding="utf-8"), "records: tables.md does not follow from the runs")
    for name, text in module(root, "summary_csv").tables(out / "runs").items():
        need(text == (out / name).read_text(encoding="utf-8"), f"records: {name} does not follow from the runs")
    runs = {f.stem: json.loads(f.read_text(encoding="utf-8")) for f in sorted((out / "runs").glob("*.json"))}
    need(len(runs) == 23 and all(r["verdict"] == "PASS" for r in runs.values()), "records: a run did not pass")
    checks = [r for r in runs.values() if r.get("mode") == "check"]
    need(len(checks) == 4 and {(r["isa"], r["cross_isa_digest"]) for r in checks} == {("x86_64", DIGEST), ("aarch64", DIGEST)}, "records: digests of the small checks differ")
    corpora = {}
    for r in runs.values():
        for name, digest in (r.get("digests") or {}).items():
            corpora.setdefault(name, {})[r["isa"]] = digest
    both = [d for d in corpora.values() if len(d) == 2]
    need(len(corpora) == 14 and len(both) == 11 and all(len(set(d.values())) == 1 for d in both), "records: digests of the corpora differ")
    cells = [c for r in runs.values() for c in r.get("cells", [])]
    real = [c for c in cells if ":" not in c["corpus"]]
    won = lambda some: sum(all(a["winner"] == "engine" for a in c["against"]) for c in some)
    lost = sum(any(a["winner"] == "baseline" for a in c["against"]) for c in cells)
    for c in cells:
        for a in c["against"]:
            mid, low, high = a["over_engine"]
            need(low <= mid <= high and a["winner"] == ("engine" if low > 1 else "baseline" if high < 1 else "undecided"), "records: a verdict does not follow from its interval")
    need(sum(c["wrong"] for c in cells) == 0, "records: a wrong answer")
    found = (len(cells), len(real), won(real), won(cells), lost)
    need(found == (53, 44, 44, 46, 6), f"records: other counts of won and lost comparisons: {found}")
    return [f"{len(runs)} recorded runs give tables.md and 5 CSV files again; no wrong answer; the {len(both)} corpora that were checked on both architectures have equal digests",
            f"timing on x86-64: certvec is the fastest exact method in {won(real)} of {len(real)} comparisons on real embeddings; over all {len(cells)}, another exact method is faster in {lost} and {len(cells) - won(cells) - lost} is undecided"]


# 4. Lean, without running it -------------------------------------------------------------------------------------------

def strip_comments(text):
    out, depth, i = [], 0, 0
    for m in re.finditer(r"/-|-/|--[^\n]*|\n", text):
        if not depth:
            out.append(text[i:m.start()])
        if m[0] == "/-":
            depth += 1
        elif m[0] == "-/" and depth:
            depth -= 1
        elif m[0] == "\n":
            out.append("\n")
        i = m.end()
    return "".join(out) + ("" if depth else text[i:])


def theorems(root):
    """Names of the public theorems; the package has no dependency and no forbidden word, and Audit.lean names each theorem once."""
    lean = root / "lean"
    need((lean / "lean-toolchain").read_text().strip() == TOOLCHAIN, "Lean: another version")
    need(json.loads((lean / "lake-manifest.json").read_text())["packages"] == [], "Lean: the package has dependencies")
    names, private = [], 0
    modules = {f.relative_to(lean).with_suffix("").as_posix().replace("/", "."): strip_comments(f.read_text(encoding="utf-8")) for f in sorted(lean.rglob("*.lean"))}
    for mod, code in modules.items():
        word = re.search(FORBIDDEN, code)
        need(not word, f"Lean: {word and word[0]} in {mod}")
        for name in re.findall(r"^\s*(?:public\s+|meta\s+)*import\s+(?:all\s+)?(\S+)", code, re.M):
            need(name == "Init" or name in modules, f"Lean: {mod} imports {name}")
        space = []
        for line in map(str.strip, code.splitlines()):
            if m := re.match(r"namespace\s+(\S+)", line):
                space.append(m[1])
            elif (m := re.match(r"end\s+(\S+)", line)) and space[-1:] == [m[1]]:
                space.pop()
            elif m := re.match(r"(?:@\[[^\]]*\]\s*)*(private\s+)?(?:protected\s+)?(?:theorem|lemma)\s+([^\s(:{\[]+)", line):
                if m[1]:
                    private += 1
                else:
                    names.append(".".join([*space, m[2]]))
    own = sum(n.startswith("CertVec.") for n in names)
    need({"CertVec": own, "shared": len(names) - own, "private": private} == THEOREMS and len(set(names)) == len(names), f"Lean: {own} and {len(names) - own} public theorems, {private} private")
    printed = re.findall(r"^#print axioms (\S+)$", modules["Audit"], re.M)
    need(sorted(printed) == sorted(names), "Lean: Audit.lean does not name every theorem once")
    wanted = {"CertVec." + n for n in STATEMENTS} | {f"CertVec.{n}_loses" for n in COUNTEREXAMPLES}
    need(wanted <= set(names), "Lean: a statement or a counterexample of CONTRACT.md has no theorem")
    return names


def receipt(root, names):
    """lean_verification_receipt.json says PASS for both architectures and is about exactly these files and theorems."""
    r = load(root, "lean_verification_receipt.json")
    need((r["disposition"], r["verdict"], r["exit_code"], r["complete"]) == ("VERIFIED", "PASS", 0, True), "receipt: no PASS")
    need((r["toolchain"], r["dependencies"], r["nonstandard_axioms"], r["forbidden_tokens_in_code"]) == (TOOLCHAIN, [], [], []), "receipt: Lean version, dependencies or axioms")
    here = {f.relative_to(root / "lean").as_posix(): sha(f.read_bytes()) for f in (root / "lean").rglob("*") if f.suffix in (".lean", ".toml", ".json") or f.name == "lean-toolchain"}
    need(r["files_sha256"] == here, "receipt: other Lean files")
    axioms = r["axioms_by_theorem"]
    need(sorted(axioms) == sorted(names) and r["total_theorems"] == r["audited_count"] == len(names) and set().union(*axioms.values()) <= AXIOMS, "receipt: theorems or axioms")
    runs = r["reference_runs"] + r["fresh_runs"]
    need(all((x["verdict"], x["exit_code"], x["theorems_audited"]) == ("PASS", 0, len(names)) for x in runs), "receipt: a run did not pass")
    need({x["isa"] for x in r["reference_runs"]} == {"x86_64", "aarch64"} and all(x["changed_statements_refused"] == "36 of 36" for x in r["reference_runs"]), "receipt: not both architectures")
    fresh = sorted({x["isa"] for x in r["fresh_runs"] if "--fresh Audit" in x["leanchecker"]})
    need(r["leanchecker_fresh_pass"] is True and fresh == sorted(r["leanchecker_fresh_isa"]) and "x86_64" in fresh, "receipt: no fresh replay")
    return fresh


def proofs(root):
    names = theorems(root)
    fresh = receipt(root, names)
    return [f"Lean, not run here: {len(names)} of 366 theorems are in Audit.lean, no forbidden word, no dependency; receipt for these files with standard axioms only, leanchecker --fresh on {' and '.join(fresh)}"]


# 5. Controls -----------------------------------------------------------------------------------------------------------

def damaged_copies(work):
    """Copies of this folder with one fault each. Every one has to be refused for its own reason. Returns their number."""
    def edit(file, old, new):
        def change(root):
            text = (root / file).read_text(encoding="utf-8")
            need(text.count(old) == 1, "control does not apply: " + file, RuntimeError)
            (root / file).write_text(text.replace(old, new), encoding="utf-8")
        return change

    def field(change):
        def f(root):
            r = load(root, "lean_verification_receipt.json")
            change(r)
            (root / "lean_verification_receipt.json").write_text(json.dumps(r), encoding="utf-8")
        return f

    faults = [
        ("a digit of SHA256SUMS", "changed file: LICENSE", lambda root: (root / "SHA256SUMS").write_text(re.sub(r"(?m)^(.)(?=.{63}  LICENSE$)", lambda m: "0" if m[1] != "0" else "1", (root / "SHA256SUMS").read_text())), files),
        ("a file more", "files and SHA256SUMS differ: src/more.hpp", lambda root: (root / "src/more.hpp").write_text(""), files),
        ("a file less", "files and SHA256SUMS differ: SOUNDNESS.md", lambda root: (root / "SOUNDNESS.md").unlink(), files),
        ("the engine without its limit against NaN", "not the recorded source: src/search.hpp", edit("src/search.hpp", "0.0 : 1e-36 * load", "0.0 : 0.0 * load"), sources),
        ("a comparison lost instead of won", "tables.md does not follow", edit("recorded_results/runs/timing-ada1536-many-queries.json", "10.254,", "0.254,"), records),
        ("a theorem proved by sorry", "sorry in CertVec.Scan", edit("lean/CertVec/Scan.lean", "\nend CertVec\n", "\ntheorem extra : False := by sorry\n\nend CertVec\n"), proofs),
        ("an added axiom", "axiom in CertVec.Main", edit("lean/CertVec/Main.lean", "\nend CertVec\n", "\naxiom trust : False\n\nend CertVec\n"), proofs),
        ("a theorem missing in Audit.lean", "Audit.lean does not name every theorem once", edit("lean/Audit.lean", "#print axioms CertVec.certvec_exact\n", ""), proofs),
        ("an import from another library", "CertVec.Arith imports Mathlib", edit("lean/CertVec/Arith.lean", "import Init\n", "import Init\nimport Mathlib\n"), proofs),
        ("a statement changed", "receipt: other Lean files", edit("lean/CertVec/TopK.lean", "{ub θ : α} (hub : s x ≤ ub) (hskip : ub < θ)", "{ub θ : α} (hub : s x ≤ ub) (hskip : ub ≤ θ)"), proofs),
        ("a receipt that says FAIL", "receipt: no PASS", field(lambda r: r.update(verdict="FAIL")), proofs),
        ("a receipt with another axiom", "receipt: theorems or axioms", field(lambda r: r["axioms_by_theorem"]["CertVec.certvec_exact"].append("sorryAx")), proofs),
        ("a receipt for one architecture", "receipt: not both architectures", field(lambda r: r.update(reference_runs=r["reference_runs"][:1])), proofs),
        ("a receipt without the fresh replay", "receipt: no fresh replay", field(lambda r: r.update(fresh_runs=[])), proofs)]
    copy = work / "copy"
    for name, reason, change, check in faults:
        writable_copy(ROOT, copy)
        change(copy)
        refuse(name, reason, lambda: check(copy))
        shutil.rmtree(copy)
    return len(faults)


def damaged_outputs(output):
    """The same for the output of the engine."""
    texts = [
        ("another digest", "instead of " + DIGEST, output.replace(DIGEST, DIGEST[::-1])),
        ("a wrong answer", "FAIL exact", output.replace("ok   exact", "FAIL exact", 1)),
        ("a removed safeguard that nobody noticed", "a removed safeguard was not noticed", re.sub(r"(lower limit: )\d+( of 6)", r"\g<1>0\2", output))]
    for name, reason, text in texts:
        need(text != output, "control does not apply: " + name, RuntimeError)
        refuse(name, reason, lambda: judge_small(text, 0, platform.machine()))
    return len(texts)


def refuse(name, reason, check):
    try:
        check()
    except Failed as e:
        need(reason in str(e), f"control, {name}: refused for another reason: {e}")
    else:
        raise Failed("control not refused: " + name)


# All -------------------------------------------------------------------------------------------------------------------

def everything():
    said = [f"{len(files(ROOT))} files as listed in SHA256SUMS"]
    unchanged, edited, runs = sources(ROOT)
    said.append(f"src/ is the source archive of {runs} recorded runs; {unchanged} source files are unchanged, {edited} have the listed edits")
    with tempfile.TemporaryDirectory(prefix="certvec-verify-") as a, tempfile.TemporaryDirectory(prefix="certvec-verify-") as b, ThreadPoolExecutor(3) as pool:
        tested, copies, rest = pool.submit(engine, Path(a)), pool.submit(damaged_copies, Path(b)), pool.submit(lambda: records(ROOT) + proofs(ROOT))
        said += rest.result()
        output, lines = tested.result()
        n = copies.result() + damaged_outputs(output)
    return said + lines + [f"controls: {n} of {n} faults refused, each for its own reason"]


def main():
    start = time.monotonic()
    if len(sys.argv) > 1:
        print(__doc__)
        return 0 if sys.argv[1] in ("-h", "--help") else 2
    try:
        said = everything()
    except Failed as e:
        print("FAIL", e)
        return 1
    except Missing as e:
        print("ERROR", e)
        return 2
    print(f"PASS verify_all ({time.monotonic() - start:.0f} s)", *said, sep="\n  ")
    return 0


if __name__ == "__main__":
    sys.exit(main())
