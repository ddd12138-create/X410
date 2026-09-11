#!/usr/bin/env python3
"""Download RFUAV HF weights into Spectrum/weights (retry + size check)."""

from __future__ import annotations

import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

SPECTRUM = Path(__file__).resolve().parents[1]
WEIGHT_ROOT = SPECTRUM / "weights" / "weight"

FILES = [
    {
        "repo_path": "weight/exp1/ResNet50.pth",
        "dest": WEIGHT_ROOT / "exp1" / "ResNet50.pth",
        "expected_size": 94_391_175,
    },
    {
        "repo_path": "weight/RFUAV_stage1.pt",
        "dest": WEIGHT_ROOT / "RFUAV_stage1.pt",
        "expected_size": 57_024_074,
    },
]

MIRRORS = [
    "https://hf-mirror.com/datasets/kitofrank/RFUAV/resolve/main/",
    "https://huggingface.co/datasets/kitofrank/RFUAV/resolve/main/",
]

def _ok(path: Path, expected: int) -> bool:
    return path.is_file() and path.stat().st_size == expected


def _download(url: str, dest: Path, expected: int, retries: int = 5) -> bool:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".partial")
    for attempt in range(1, retries + 1):
        try:
            print(f"  try {attempt}/{retries}: {url}", flush=True)
            req = urllib.request.Request(url, headers={"User-Agent": "Spectrum-RFUAV-weight/1.0"})
            with urllib.request.urlopen(req, timeout=120) as resp, open(tmp, "wb") as out:
                while True:
                    chunk = resp.read(1024 * 1024)
                    if not chunk:
                        break
                    out.write(chunk)
            size = tmp.stat().st_size
            if expected and size != expected:
                print(f"  size mismatch got={size} expected={expected}", flush=True)
                tmp.unlink(missing_ok=True)
                time.sleep(min(2 ** attempt, 30))
                continue
            tmp.replace(dest)
            print(f"  OK {dest.name} ({size})", flush=True)
            return True
        except (urllib.error.URLError, urllib.error.HTTPError, TimeoutError, OSError) as e:
            print(f"  fail: {type(e).__name__}: {e}", flush=True)
            time.sleep(min(2 ** attempt, 30))
    return False


def ensure_file(meta: dict) -> bool:
    dest: Path = meta["dest"]
    expected: int = meta["expected_size"]
    repo_path: str = meta["repo_path"]

    if _ok(dest, expected):
        print(f"SKIP complete {dest} ({expected})", flush=True)
        return True

    for base in MIRRORS:
        if _download(base + repo_path, dest, expected):
            return True

    print(f"ERROR: could not obtain {repo_path}", flush=True)
    return False


def main() -> int:
    ok = True
    for meta in FILES:
        print(f"== {meta['repo_path']}", flush=True)
        ok = ensure_file(meta) and ok
    if not ok:
        return 1
    print("All Spectrum weights ready.", flush=True)
    for meta in FILES:
        p = meta["dest"]
        print(f"  {p}  {p.stat().st_size}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
