#!/usr/bin/env python3
"""
RFUAV ~20GB subset downloader — aria2 multi-connection resume (fast path).
Classes: DJIMINI4PRO, DJIMAVIC3PRO, DJIMINI3 (~16.6GB).
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import time
import urllib.parse
from pathlib import Path

ROOT = Path(__file__).resolve().parent / "RFUAV"
ROOT.mkdir(parents=True, exist_ok=True)
LOCK = ROOT / ".download_rfuav_subset.lock"

PACKS = [
    ("DJI MINI4 PRO.rar", "DJIMINI4PRO", 4945879172),
    ("DJI MAVIC3 PRO.rar", "DJIMAVIC3PRO", 5159757084),
    ("DJI MINI3.rar", "DJIMINI3", 6484836469),
]

MIRRORS = [
    "https://hf-mirror.com/datasets/kitofrank/RFUAV/resolve/main/",
    "https://huggingface.co/datasets/kitofrank/RFUAV/resolve/main/",
]

ARIA2 = Path(
    r"C:\Users\admin\AppData\Local\Microsoft\WinGet\Packages"
    r"\aria2.aria2_Microsoft.Winget.Source_8wekyb3d8bbwe"
    r"\aria2-1.37.0-win-64bit-build1\aria2c.exe"
)
SEVEN = Path(r"C:\Program Files\7-Zip\7z.exe")


def find_aria2() -> Path:
    if ARIA2.is_file():
        return ARIA2
    w = shutil.which("aria2c")
    if w:
        return Path(w)
    raise FileNotFoundError("aria2c not found")


def download_one(fname: str, expected: int) -> Path:
    dest = ROOT / fname
    if dest.is_file() and dest.stat().st_size >= expected * 0.99:
        print(f"  SKIP complete {dest.name} ({dest.stat().st_size/1e9:.2f} GB)", flush=True)
        return dest

    aria = find_aria2()
    enc = urllib.parse.quote(fname)
    last_err: Exception | None = None
    for base in MIRRORS:
        url = base + enc
        print(f"  aria2 -x16 -s16 resume <- {base}", flush=True)
        cmd = [
            str(aria),
            "-c",
            "-x", "16",
            "-s", "16",
            "-j", "16",
            "-k", "1M",
            "--max-connection-per-server=16",
            "--min-split-size=1M",
            "--file-allocation=none",
            "--continue=true",
            "--timeout=60",
            "--connect-timeout=30",
            "--max-tries=0",
            "--retry-wait=2",
            "--allow-overwrite=true",
            "--auto-file-renaming=false",
            "--summary-interval=5",
            "--console-log-level=notice",
            "-d", str(ROOT),
            "-o", fname,
            url,
        ]
        try:
            r = subprocess.run(cmd)
            if r.returncode != 0:
                raise RuntimeError(f"aria2 exit {r.returncode}")
            got = dest.stat().st_size if dest.is_file() else 0
            if got < expected * 0.99:
                raise RuntimeError(f"incomplete {got} < {expected}")
            print(f"  OK {dest.name} {got/1e9:.2f} GB", flush=True)
            return dest
        except Exception as exc:
            last_err = exc
            print(f"  fail: {exc}", flush=True)
            time.sleep(2)
    raise RuntimeError(f"all mirrors failed: {last_err}")


def extract_one(fname: str, label: str) -> Path | None:
    if not SEVEN.is_file():
        print("  7-Zip missing, skip extract", flush=True)
        return None
    rar = ROOT / fname
    out = ROOT / label
    out.mkdir(parents=True, exist_ok=True)
    # skip if already has extracted payload > 100MB
    existing = [p for p in out.rglob("*") if p.is_file() and p.stat().st_size > 1e8]
    if existing:
        print(f"  SKIP extract (found {len(existing)} large files in {out.name})", flush=True)
        return out
    print(f"  Extract -> {out}", flush=True)
    r = subprocess.run([str(SEVEN), "x", "-y", f"-o{out}", str(rar)], capture_output=True, text=True)
    if r.returncode != 0:
        print(f"  extract fail: {r.stderr[:400]}", flush=True)
        return None
    print("  extract OK", flush=True)
    return out


def acquire_lock() -> int:
    """Exclusive lock so only one downloader runs (cross-agent safe)."""
    import msvcrt

    LOCK.touch(exist_ok=True)
    fd = os.open(str(LOCK), os.O_RDWR)
    try:
        msvcrt.locking(fd, msvcrt.LK_NBLCK, 1)
    except OSError:
        os.close(fd)
        print(f"LOCKED: another download_rfuav_subset.py holds {LOCK}", flush=True)
        print("Exit without starting a second downloader.", flush=True)
        raise SystemExit(2)
    os.write(fd, f"pid={os.getpid()}\n".encode())
    return fd


def main() -> int:
    lock_fd = acquire_lock()
    try:
        free = shutil.disk_usage(ROOT).free
        need = sum(x[2] for x in PACKS)
        print(f"target={ROOT}", flush=True)
        print(f"free_GB={free/1e9:.2f} need_GB={need/1e9:.2f}", flush=True)
        print(f"aria2={find_aria2()}", flush=True)

        catalog = {
            "source": "https://huggingface.co/datasets/kitofrank/RFUAV",
            "budget_gb": 20,
            "classes": {},
            "files": [],
        }

        for fname, label, expected in PACKS:
            print("=" * 60, flush=True)
            print(f"[{label}] {fname}", flush=True)
            path = download_one(fname, expected)
            ex = extract_one(fname, label)
            catalog["files"].append(
                {"path": str(path), "label": label, "bytes": path.stat().st_size, "source_file": fname}
            )
            catalog["classes"][label] = {
                "label": label,
                "archive": fname,
                "extract_dir": str(ex) if ex else None,
            }

        cat = ROOT / "catalog_rfuav_subset.json"
        cat.write_text(json.dumps(catalog, indent=2, ensure_ascii=False), encoding="utf-8")
        (ROOT / "README.md").write_text(
            "\n".join(
                [
                    "# RFUAV subset (~20GB)",
                    "",
                    "Classes: DJIMINI4PRO, DJIMAVIC3PRO, DJIMINI3",
                    "Source: https://huggingface.co/datasets/kitofrank/RFUAV",
                    "Skipped (over budget): DJIAVATA2, DJIFPVCOMBO",
                    "",
                ]
            ),
            encoding="utf-8",
        )
        print(f"Wrote {cat}", flush=True)
        print("DONE", flush=True)
        return 0
    finally:
        try:
            import msvcrt

            msvcrt.locking(lock_fd, msvcrt.LK_UNLCK, 1)
            os.close(lock_fd)
        except OSError:
            pass


if __name__ == "__main__":
    raise SystemExit(main())
