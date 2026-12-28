#!/usr/bin/env python3
# Copyright (c) 2026 Keven Crick
# SPDX-License-Identifier: Apache-2.0
"""Packs ../src into the archive that certvec_job.py takes as tar=FILE. usage: pack_src.py OUT.tar

Owners, times and modes are fixed, so the archive is the same byte for byte wherever it is made. Its SHA-256 is the one that
all recorded runs of the engine name as tar_sha256.
"""
import hashlib, io, sys, tarfile
from pathlib import Path

RECORDED = "37b41dd1ebb37dadceaf4f6ccc95bd6c2f5d64152822f3899160cc3b5395dced"


def pack(root):
    """The archive of the folder root/src as bytes."""
    out = io.BytesIO()
    with tarfile.open(fileobj=out, mode="w", format=tarfile.USTAR_FORMAT) as t:
        for f in sorted(p for p in (Path(root) / "src").rglob("*") if p.is_file()):
            info, data = tarfile.TarInfo(f.relative_to(root).as_posix()), f.read_bytes()
            info.size, info.mode = len(data), 0o644
            t.addfile(info, io.BytesIO(data))
    return out.getvalue()


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit(__doc__)
    data = pack(Path(__file__).resolve().parent.parent)
    Path(sys.argv[1]).write_bytes(data)
    digest = hashlib.sha256(data).hexdigest()
    print(digest, "as in the recorded runs" if digest == RECORDED else "NOT the archive of the recorded runs")
