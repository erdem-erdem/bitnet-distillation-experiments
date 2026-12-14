"""Build the transfer bundle: code, tests, configs, docs, env files and progress notes; no models, no data, no results, no reviews' bulk.

    python -m scripts.remote.make_bundle [--out bundle.tar.gz]

Prints the file count, the size and the sha256 so the user can check the copy on the remote machine. The hygiene scan runs first and the bundle
is refused if it finds anything.
"""
from __future__ import annotations

import argparse
import hashlib
import subprocess
import sys
import tarfile
from pathlib import Path

from scripts.common.paths import ROOT

INCLUDE = ["scripts", "tests", "configs", "docs", "env", "progress", "pyproject.toml", "README.md", "CLAUDE.md", "third_party_patches"]
EXCLUDE_PARTS = {"__pycache__", ".pytest_cache", ".venv", ".git"}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "bundle.tar.gz"))
    args = ap.parse_args(argv)
    scan = subprocess.run([sys.executable, str(ROOT / "scripts" / "hygiene_scan.py")], capture_output=True, text=True, cwd=ROOT)
    print(scan.stdout.strip().splitlines()[-1] if scan.stdout.strip() else scan.stderr.strip()[-200:])
    if scan.returncode != 0:
        print("hygiene scan failed; bundle not built")
        return 1
    n = 0
    with tarfile.open(args.out, "w:gz") as tar:
        for item in INCLUDE:
            p = ROOT / item
            if not p.exists():
                continue
            for f in ([p] if p.is_file() else sorted(p.rglob("*"))):
                if f.is_dir() or EXCLUDE_PARTS & set(f.parts) or f.suffix in (".pyc", ".pt", ".bin", ".safetensors", ".npz"):
                    continue
                tar.add(f, arcname=str(f.relative_to(ROOT)))
                n += 1
    h = hashlib.sha256(Path(args.out).read_bytes()).hexdigest()
    print(f"{n} files, {Path(args.out).stat().st_size / 1e6:.2f} MB, sha256 {h}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
