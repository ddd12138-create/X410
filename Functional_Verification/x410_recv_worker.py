#!/usr/bin/env python3
"""
收数进程：调用 UHD C++ 示例 rx_samples_to_file.exe，写出 sc16 IQ 分片。

默认单通道、host type=short (sc16)、wire=sc16。
每个分片写完后创建同名 .ready 标记，供识别进程消费。

示例:
  python x410_recv_worker.py --spool ./iq_spool --rate 25e6 --chunk-sec 0.5 --chunks 10
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

DEFAULT_IMAGES_DIRS = [
    Path(r"C:\Program Files\UHD\share\uhd\images"),
    Path(r"C:\Users\admin\Desktop\X410\uhd_images"),
]

DEFAULT_RX_EXE = Path(r"C:\Program Files\UHD\lib\uhd\examples\rx_samples_to_file.exe")
DEFAULT_UHD_BIN = Path(r"C:\Program Files\UHD\bin")


def ensure_images_dir() -> Path | None:
    cur = os.environ.get("UHD_IMAGES_DIR")
    cands = ([Path(cur)] if cur else []) + DEFAULT_IMAGES_DIRS
    for d in cands:
        if (d / "usrp_x310_fpga_HG.lvbitx").is_file():
            os.environ["UHD_IMAGES_DIR"] = str(d)
            return d
    return None


def capture_chunk(
    exe: Path,
    out_file: Path,
    *,
    args: str,
    rate: float,
    freq: float,
    gain: float,
    duration: float,
    channel: str,
    ref: str,
    spb: int,
) -> int:
    cmd = [
        str(exe),
        f"--args={args}",
        f"--file={out_file}",
        "--type=short",  # sc16 on host
        f"--wirefmt=sc16",
        f"--rate={rate}",
        f"--freq={freq}",
        f"--gain={gain}",
        f"--duration={duration}",
        f"--channels={channel}",
        f"--ref={ref}",
        f"--spb={spb}",
        "--stats",
        "--continue",
        "--skip-lo",
    ]
    env = os.environ.copy()
    env["PATH"] = str(DEFAULT_UHD_BIN) + os.pathsep + env.get("PATH", "")
    proc = subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        env=env,
    )
    if proc.returncode != 0:
        sys.stderr.write(proc.stdout or "")
        sys.stderr.write(proc.stderr or "")
    return proc.returncode


def main() -> int:
    parser = argparse.ArgumentParser(description="X410 C++ recv worker (sc16 chunks)")
    parser.add_argument("--args", default="type=x300,resource=RIO0")
    parser.add_argument("--ref", default="external", choices=("external", "internal", "gpsdo"))
    parser.add_argument("--spool", type=Path, default=Path(r"C:\Users\admin\Desktop\X410\iq_spool"))
    parser.add_argument("--rate", type=float, default=25e6)
    parser.add_argument("--freq", type=float, default=2.4e9)
    parser.add_argument("--gain", type=float, default=30.0)
    parser.add_argument("--channel", default="0", help="单通道，默认 0")
    parser.add_argument("--chunk-sec", type=float, default=0.5, help="每个分片时长(秒)")
    parser.add_argument("--chunks", type=int, default=8, help="采集分片数；0=持续直到 Ctrl+C")
    parser.add_argument("--spb", type=int, default=20000)
    parser.add_argument("--exe", default=str(DEFAULT_RX_EXE))
    parser.add_argument(
        "--stop-file",
        type=Path,
        default=None,
        help="若该文件出现则停止（供 pipeline 协调）",
    )
    args_ns = parser.parse_args()

    if "," in args_ns.channel:
        print("收数进程只开单通道。请用 --channel 0")
        return 2

    ensure_images_dir()
    exe = Path(args_ns.exe)
    if not exe.is_file():
        print(f"找不到 rx_samples_to_file: {exe}")
        return 1

    spool = args_ns.spool
    spool.mkdir(parents=True, exist_ok=True)

    print("=" * 70)
    print("X410 收数进程 (C++ rx_samples_to_file / sc16 / 单通道)")
    print("=" * 70)
    print(f"exe      = {exe}")
    print(f"args     = {args_ns.args}")
    print(f"spool    = {spool}")
    print(f"rate     = {args_ns.rate:g} sps")
    print(f"freq     = {args_ns.freq:g} Hz")
    print(f"channel  = {args_ns.channel}")
    print(f"chunk    = {args_ns.chunk_sec} s")
    print(f"chunks   = {args_ns.chunks or 'infinite'}")

    idx = 0
    failures = 0
    try:
        while True:
            if args_ns.stop_file and args_ns.stop_file.exists():
                print("检测到 stop-file，收数结束。")
                break
            if args_ns.chunks > 0 and idx >= args_ns.chunks:
                break

            stem = f"iq_{idx:06d}"
            dat = spool / f"{stem}.sc16"
            ready = spool / f"{stem}.ready"
            meta = spool / f"{stem}.meta"
            if ready.exists():
                ready.unlink()
            if dat.exists():
                dat.unlink()

            t0 = time.perf_counter()
            code = capture_chunk(
                exe,
                dat,
                args=args_ns.args,
                rate=args_ns.rate,
                freq=args_ns.freq,
                gain=args_ns.gain,
                duration=args_ns.chunk_sec,
                channel=args_ns.channel,
                ref=args_ns.ref,
                spb=args_ns.spb,
            )
            elapsed = time.perf_counter() - t0
            size = dat.stat().st_size if dat.exists() else 0
            meta.write_text(
                "\n".join(
                    [
                        f"rate={args_ns.rate}",
                        f"freq={args_ns.freq}",
                        f"gain={args_ns.gain}",
                        f"channel={args_ns.channel}",
                        f"duration={args_ns.chunk_sec}",
                        f"type=short",
                        f"wirefmt=sc16",
                        f"bytes={size}",
                        f"exit={code}",
                        f"elapsed={elapsed:.3f}",
                    ]
                )
                + "\n",
                encoding="utf-8",
            )
            if code != 0 or size <= 0:
                failures += 1
                print(f"[{idx}] FAIL exit={code} bytes={size} elapsed={elapsed:.2f}s")
            else:
                # mark ready last so identify only sees complete files
                ready.write_text("ok\n", encoding="utf-8")
                print(f"[{idx}] OK  {dat.name}  {size} bytes  {elapsed:.2f}s")
            idx += 1
    except KeyboardInterrupt:
        print("\n收数进程中断")
        return 130

    print(f"收数结束: chunks={idx} failures={failures}")
    return 0 if failures == 0 else 3


if __name__ == "__main__":
    raise SystemExit(main())
