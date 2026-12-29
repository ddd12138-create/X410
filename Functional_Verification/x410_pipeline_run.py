#!/usr/bin/env python3
"""
多进程流水线：收数(C++ rx_samples_to_file) ∥ 识别(Python 读 sc16)

  [recv_worker] --sc16 chunks--> iq_spool/ --features--> results/*.json
  [identify_worker]

示例:
  python x410_pipeline_run.py
  python x410_pipeline_run.py --rate 25e6 --chunks 6 --chunk-sec 0.4
  python x410_pipeline_run.py --rate 50e6 --freq 2.45e9
"""

from __future__ import annotations

import argparse
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
DEFAULT_SPOOL = Path(r"C:\Users\admin\Desktop\X410\iq_spool")


def main() -> int:
    parser = argparse.ArgumentParser(description="Recv + Identify multiprocess pipeline")
    parser.add_argument("--args", default="type=x300,resource=RIO0")
    parser.add_argument("--ref", default="external")
    parser.add_argument("--spool", type=Path, default=DEFAULT_SPOOL)
    parser.add_argument("--rate", type=float, default=25e6)
    parser.add_argument("--freq", type=float, default=2.4e9)
    parser.add_argument("--gain", type=float, default=30.0)
    parser.add_argument("--channel", default="0")
    parser.add_argument("--chunk-sec", type=float, default=0.4)
    parser.add_argument("--chunks", type=int, default=6)
    parser.add_argument("--keep", action="store_true", help="识别后保留 IQ 分片")
    args = parser.parse_args()

    if "," in args.channel:
        print("流水线默认单通道。请用 --channel 0")
        return 2

    spool = args.spool
    spool.mkdir(parents=True, exist_ok=True)
    stop_file = spool / "STOP"
    if stop_file.exists():
        stop_file.unlink()

    py = sys.executable
    recv_script = HERE / "x410_recv_worker.py"
    id_script = HERE / "x410_identify_worker.py"

    recv_cmd = [
        py,
        str(recv_script),
        f"--args={args.args}",
        f"--ref={args.ref}",
        f"--spool={spool}",
        f"--rate={args.rate}",
        f"--freq={args.freq}",
        f"--gain={args.gain}",
        f"--channel={args.channel}",
        f"--chunk-sec={args.chunk_sec}",
        f"--chunks={args.chunks}",
        f"--stop-file={stop_file}",
    ]
    id_cmd = [
        py,
        str(id_script),
        f"--spool={spool}",
        f"--out={spool / 'results'}",
        f"--stop-file={stop_file}",
        "--poll=0.15",
        "--idle-exit-sec=2.0",
    ]
    if args.keep:
        id_cmd.append("--keep")

    print("=" * 70)
    print("X410 多进程流水线: C++收数  +  Python识别")
    print("=" * 70)
    print("recv:", " ".join(recv_cmd))
    print("id  :", " ".join(id_cmd))

    id_proc = subprocess.Popen(id_cmd)
    time.sleep(0.3)
    recv_proc = subprocess.Popen(recv_cmd)

    recv_code = recv_proc.wait()
    # signal identify to drain then exit
    stop_file.write_text("stop\n", encoding="utf-8")
    id_code = id_proc.wait(timeout=max(30.0, args.chunks * args.chunk_sec + 20.0))

    print(f"recv_exit={recv_code}  identify_exit={id_code}")
    print(f"结果目录: {spool / 'results'}")
    return 0 if recv_code == 0 and id_code == 0 else 1


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        print("\n用户中断")
        raise SystemExit(130)
    except subprocess.TimeoutExpired:
        print("识别进程等待超时")
        raise SystemExit(4)
