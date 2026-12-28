#!/usr/bin/env python3
# Copyright (c) 2026 Keven Crick
# SPDX-License-Identifier: Apache-2.0
"""Full check of this folder without a network. Needs what verify_all.py needs, and Lean 4.37.0 for the proofs.

    python3 -I -B verify.py                                      everything of verify_all.py, then src/check.sh and the example
    python3 -I -B verify.py --with-lean [--toolchain DIR]        the same and the Lean proofs
    python3 -I -B verify.py --with-lean --skip-cpp               verify_all.py and the proofs

C++    src/check.sh, unchanged, in a temporary copy of src/: the bound of every vector at every level (bounds.cpp) and all exact
       methods (verify.cpp), each with -O3 and with the address and undefined-behaviour sanitizers. This is what the recorded
       checks ran. About ten minutes on a free machine. Then example/example.cpp has to compile and give the same answer in both ways.
Lean   In a temporary copy of lean/:
       - lake --wfail build CertVec Audit; the axioms of all 366 public theorems have to be those of the receipt;
       - lake env leanchecker -v --fresh Audit replays every declaration in the kernel, those of Init included;
       - a false theorem that was added with the kernel switched off, and a damaged .olean file, have to be refused by leanchecker;
       - each of the 36 changes in lean_mutants.json has to make the build of the named module fail with an error there, and an
         unchanged copy and two copies with one more true theorem have to build.
       It needs about 2 GB of memory and takes a few minutes on a free machine. --toolchain names the folder of an unpacked Lean
       release (with bin/lean in it). Without it lean and lake are taken from PATH; an elan installation finds the version
       through lean/lean-toolchain, and it has to be installed already.

Nothing is written inside this folder, which may be read-only. Exit code 0: everything passed. 1: a check failed. 2: the machine or
a tool is not as needed."""
import argparse
import hashlib
import importlib.util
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
_spec = importlib.util.spec_from_file_location("verify_all", Path(__file__).resolve().with_name("verify_all.py"))
va = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(va)
ROOT, need, Failed, Missing = va.ROOT, va.need, va.Failed, va.Missing


def say(line):
    print("  " + line, flush=True)


# C++ -------------------------------------------------------------------------------------------------------------------

def cpp(work):
    march, _ = va.machine()
    need(shutil.which("g++"), "src/check.sh needs g++", Missing)
    src = va.writable_copy(ROOT / "src", work / "src")
    start = time.monotonic()
    p = subprocess.run(["bash", "check.sh"], cwd=src, capture_output=True, text=True)
    last = p.stdout.splitlines()[-1:] or [""]
    need(p.returncode == 0 and last[0] == f"CHECK PASS {platform.machine()} digest {va.DIGEST}", "src/check.sh: " + "\n".join((p.stdout + p.stderr).splitlines()[-12:]))
    ran = re.findall(r"^== (.+): exit 0, (\d+) ok, 0 failed$", p.stdout, re.M)
    say(f"src/check.sh: {', '.join(f'{n} {k} checks' for n, k in ran)}; digest {va.DIGEST} ({time.monotonic() - start:.0f} s)")
    build = subprocess.run(["g++", "-std=c++20", "-O3", "-march=" + march, "-ffp-contract=off", "-pthread", "-I", str(src), str(ROOT / "example/example.cpp"), "-o", str(work / "example")], cwd=work, capture_output=True, text=True)
    need(build.returncode == 0, "example.cpp does not compile: " + build.stderr[-1500:])
    p = subprocess.run([str(work / "example")], cwd=work, capture_output=True, text=True)
    need(p.returncode == 0 and p.stdout.endswith("both ways agree\n"), "example: " + (p.stdout + p.stderr)[-500:])
    say("example/example.cpp: one query and many queries give the same answer")


# Lean ------------------------------------------------------------------------------------------------------------------

PLANTED = """import Lean
open Lean Elab Command
run_cmd liftCoreM <| withOptions (debug.skipKernelTC.set · true) <|
  addDecl (.thmDecl { name := `planted, levelParams := [], type := mkConst ``False, value := mkConst ``True.intro })
"""


class Lean:
    def __init__(self, toolchain, work):
        self.env = dict(os.environ, NO_COLOR="1", LEAN_NUM_THREADS=os.environ.get("LEAN_NUM_THREADS", "2"))
        if toolchain:
            self.env["PATH"] = str(Path(toolchain).resolve() / "bin") + os.pathsep + self.env.get("PATH", "")
        self.work, self.pkg = work, work / "lean"
        # lean/ is the folder with lean-toolchain, from which elan takes the version
        try:
            version = self.run(["lean", "--version"], ROOT / "lean")
            prefix = self.run(["lean", "--print-prefix"], ROOT / "lean")
        except FileNotFoundError:
            raise Missing("no lean on PATH; unpack Lean 4.37.0 and pass --toolchain DIR")
        need(version.returncode == 0 and "version 4.37.0" in version.stdout, "needs Lean 4.37.0, found: " + (version.stdout or version.stderr).strip()[:200], Missing)
        self.version, self.prefix = version.stdout.strip(), Path(prefix.stdout.strip())

    def run(self, command, cwd):
        return subprocess.run(command, cwd=cwd, env=self.env, capture_output=True, text=True)

    def timed(self, name, command, cwd):
        start = time.monotonic()
        p = self.run(command, cwd)
        need(p.returncode == 0, f"{name}: exit code {p.returncode}: {(p.stdout + p.stderr)[-1500:]}")
        return p.stdout + p.stderr, time.monotonic() - start

    def init(self):
        """Digest of the Init of this Lean, as in the receipt."""
        h = hashlib.sha256()
        for p in sorted((self.prefix / "lib/lean").glob("Init*")) + sorted((self.prefix / "lib/lean/Init").rglob("*.olean*")):
            if p.is_file():
                h.update(p.relative_to(self.prefix).as_posix().encode() + b"\0" + hashlib.sha256(p.read_bytes()).digest())
        return h.hexdigest()

    def build(self, receipt):
        va.writable_copy(ROOT / "lean", self.pkg)
        text, wall = self.timed("lake build", ["lake", "--wfail", "build", "CertVec", "Audit"], self.pkg)
        need("warning:" not in text, "lake build: warnings")
        text, _ = self.timed("axioms", ["lake", "env", "lean", "-DwarningAsError=true", "Audit.lean"], self.pkg)
        found = {m[1]: sorted(a.strip() for a in (m[2] or "").split(",") if a.strip()) for m in re.finditer(r"'([^'\s]+)' (?:depends on axioms: \[([^\]]*)\]|does not depend on any axioms)", text)}
        need(found == {k: sorted(v) for k, v in receipt["axioms_by_theorem"].items()}, "axioms: not those of the receipt")
        say(f"lake --wfail build CertVec Audit without a warning ({wall:.0f} s); axioms of all {len(found)} public theorems as in the receipt")

    def replay(self):
        text, wall = self.timed("leanchecker", ["lake", "env", "leanchecker", "-v", "--fresh", "Audit"], self.pkg)
        need("replaying Audit with --fresh" in text, "leanchecker: no fresh replay")
        say(f"lake env leanchecker -v --fresh Audit: exit code 0 ({wall:.0f} s)")

    def refusals(self):
        """What leanchecker has to refuse: a false theorem that the kernel never saw, and a damaged file."""
        lib = self.pkg / ".lake/build/lib/lean"
        source = self.pkg / "Planted.lean"  # lean compiles only files inside the folder it runs in
        source.write_text(PLANTED, encoding="utf-8")
        self.timed("planted theorem", ["lake", "env", "lean", "-o", str(lib / "Planted.olean"), source.name], self.pkg)
        p = self.run(["lake", "env", "leanchecker", "Planted"], self.pkg)
        need(p.returncode != 0 and "planted" in p.stdout + p.stderr, "leanchecker accepts a false theorem: " + (p.stdout + p.stderr)[-500:])
        (lib / "Planted.olean").unlink()
        source.unlink()
        target = lib / "CertVec/Scan.olean"
        kept, times = target.read_bytes(), target.stat()
        target.unlink()
        target.write_bytes(b"\0" * 16 + kept[16:])
        p = self.run(["lake", "env", "leanchecker", "-v", "--fresh", "Audit"], self.pkg)
        need(p.returncode != 0 and "Scan.olean" in p.stdout + p.stderr, "leanchecker accepts a damaged file")
        target.write_bytes(kept)
        os.utime(target, ns=(times.st_atime_ns, times.st_mtime_ns))
        say("leanchecker refuses a proof of False that was added with the kernel switched off, and a damaged .olean file")

    def variant(self, name, mod, edit):
        copy = self.work / name
        shutil.copytree(self.pkg, copy)
        try:
            if edit:
                path = copy / (mod.replace(".", "/") + ".lean")
                text = path.read_text(encoding="utf-8")
                changed = edit(text)
                need(changed != text, "edit does not apply: " + name)
                path.write_text(changed, encoding="utf-8")
                target = "+" + mod
            else:
                for d in list((copy / ".lake/build").rglob("CertVec*")):
                    shutil.rmtree(d) if d.is_dir() else d.unlink(missing_ok=True)
                target = "CertVec"
            p = self.run(["lake", "--wfail", "build", target], copy)
        finally:
            shutil.rmtree(copy, ignore_errors=True)
        return p.returncode, p.stdout + "\n" + p.stderr

    def changes(self):
        data = va.load(ROOT, "lean_mutants.json")

        def refused(c):
            def edit(text):
                need(text.count(c["text"]) == 1, "change does not apply: " + c["name"])
                return text.replace(c["text"], c["changed_to"])
            code, text = self.variant(c["name"], c["module"], edit)
            found = re.findall(r"^error: (\S+\.lean):\d+:\d+: (.*)$", text, re.M)
            here = [m for f, m in found if f == c["module"].replace(".", "/") + ".lean"]
            need(code != 0 and here and len(here) == len(found) and not any(re.match("unexpected|expected", m) for m in here), f"changed statement not refused in {c['module']}: {c['name']}: {text[-800:]}")

        def accepted(c):
            end = "\nend CertVec\n"
            code, text = self.variant(c["name"], c["module"], lambda s: s[:s.rindex(end)] + "\n" + c["theorem"] + end)
            need(code == 0, f"true theorem refused: {c['name']}: {text[-800:]}")

        def unchanged():
            code, text = self.variant("unchanged", None, None)
            need(code == 0 and len(re.findall("Built CertVec", text)) >= 12, "the unchanged copy does not build: " + text[-800:])
        start = time.monotonic()
        with ThreadPoolExecutor(max(1, min(3, len(os.sched_getaffinity(0))))) as pool:
            jobs = [pool.submit(unchanged)] + [pool.submit(accepted, c) for c in data["true_additions"]] + [pool.submit(refused, c) for c in data["changes"]]
        for j in jobs:
            j.result()
        say(f"{len(data['changes'])} of {len(data['changes'])} changed statements refused in the named module; an unchanged copy and {len(data['true_additions'])} true additions accepted ({time.monotonic() - start:.0f} s)")


def lean(work, toolchain):
    receipt = va.load(ROOT, "lean_verification_receipt.json")
    x = Lean(toolchain, work)
    say(f"{x.version}; its Init is {'the one of' if x.init() == receipt['init_files_sha256'] else 'another build than that of'} the recorded runs")
    x.build(receipt)
    x.replay()
    x.refusals()
    x.changes()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--with-lean", action="store_true", help="also build and check the Lean proofs")
    ap.add_argument("--toolchain", metavar="DIR", help="folder of an unpacked Lean 4.37.0 release")
    ap.add_argument("--skip-cpp", action="store_true", help="leave out src/check.sh and the example")
    args = ap.parse_args()
    start = time.monotonic()
    try:
        for line in va.everything():
            say(line)
        with tempfile.TemporaryDirectory(prefix="certvec-verify-") as tmp:
            if not args.skip_cpp:
                cpp(Path(tmp))
            if args.with_lean or args.toolchain:
                lean(Path(tmp), args.toolchain)
    except Failed as e:
        print("FAIL", e)
        return 1
    except Missing as e:
        print("ERROR", e)
        return 2
    done = ["verify_all"] + ["C++"] * (not args.skip_cpp) + ["Lean"] * bool(args.with_lean or args.toolchain)
    print(f"PASS verify: {', '.join(done)} ({time.monotonic() - start:.0f} s)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
