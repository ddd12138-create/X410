#!/usr/bin/env python3
"""
X410 采样率测试 — UHD C++ 原生路径（benchmark_rate.exe）

默认:
  - 单通道 RX (channel 0)
  - host/cpu = sc16, over-the-wire = sc16
  - 调用官方示例: C:\\Program Files\\UHD\\lib\\uhd\\examples\\benchmark_rate.exe

示例:
  python x410_cpp_samplerate_test.py
  python x410_cpp_samplerate_test.py --rates 25e6,50e6,66.666666e6,100e6
  python x410_cpp_samplerate_test.py --duration 3 --priority high
"""

from __future__ import annotations

import argparse
import os
import re
import subprocess
import sys
from pathlib import Path

DEFAULT_IMAGES_DIRS = [
    Path(r"C:\Program Files\UHD\share\uhd\images"),
    Path(r"C:\Users\admin\Desktop\X410\uhd_images"),
]

DEFAULT_BENCHMARK = Path(r"C:\Program Files\UHD\lib\uhd\examples\benchmark_rate.exe")
DEFAULT_UHD_BIN = Path(r"C:\Program Files\UHD\bin")

DEFAULT_RATES = [
    1e6,
    5e6,
    10e6,
    25e6,
    50e6,
    66.666666e6,
    100e6,
    200e6,
]


def ensure_images_dir() -> Path | None:
    cur = os.environ.get("UHD_IMAGES_DIR")
    cands = ([Path(cur)] if cur else []) + DEFAULT_IMAGES_DIRS
    for d in cands:
        if (d / "usrp_x310_fpga_HG.lvbitx").is_file():
            os.environ["UHD_IMAGES_DIR"] = str(d)
            return d
    return None


def parse_rates(text: str) -> list[float]:
    return [float(p.strip()) for p in text.split(",") if p.strip()]


def fmt_rate(hz: float) -> str:
    if hz >= 1e6:
        return f"{hz/1e6:.6g} Msps"
    if hz >= 1e3:
        return f"{hz/1e3:.6g} ksps"
    return f"{hz:.6g} sps"


def parse_benchmark_output(text: str) -> dict:
    """Extract overflow / drop / measured rate hints from benchmark_rate stdout."""
    out = {
        "overflows": None,
        "dropped": None,
        "seq_errors": None,
        "rx_rate_line": "",
        "ok": False,
        "raw_tail": "",
    }
    # Typical lines:
    #   Overs: 0 / ...
    #   Dropped packets: ...
    #   Benchmark rate summary:
    overs = re.findall(r"(?i)over(?:run|flow)s?(?:\s+detected)?\s*[:=]?\s*(\d+)", text)
    drops = re.findall(
        r"(?i)(?:dropped(?:\s+(?:packets|samples))?|drops)\s*[:=]?\s*(\d+)", text
    )
    seqs = re.findall(r"(?i)sequence\s+errors?(?:\s*\(Rx\))?\s*[:=]?\s*(\d+)", text)
    if overs:
        out["overflows"] = int(overs[-1])
    if drops:
        out["dropped"] = int(drops[-1])
    if seqs:
        out["seq_errors"] = int(seqs[-1])

    # UHD 4.x benchmark_rate summary style
    m = re.search(r"(?i)Num overruns detected:\s*(\d+)", text)
    if m:
        out["overflows"] = int(m.group(1))
    m = re.search(r"(?i)Num dropped samples:\s*(\d+)", text)
    if m:
        out["dropped"] = int(m.group(1))
    m = re.search(r"(?i)Num sequence errors \(Rx\):\s*(\d+)", text)
    if m:
        out["seq_errors"] = int(m.group(1))
    m = re.search(r"(?i)Num received samples:\s*(\d+)", text)
    if m:
        out["rx_rate_line"] = f"Num received samples: {m.group(1)}"

    # Success heuristic: process exited 0 handled by caller; here require no O/D if parsed
    ovf = out["overflows"]
    drp = out["dropped"]
    if ovf is None and drp is None:
        # some builds only print summary chars; look for "Overshots" style table
        if re.search(r"(?i)\bO\s*[:=]\s*0\b", text) or re.search(r"Overs:\s*0\b", text):
            ovf = 0
            out["overflows"] = 0
        if re.search(r"(?i)\bD\s*[:=]\s*0\b", text):
            drp = 0
            out["dropped"] = 0

    out["ok"] = (ovf == 0 or ovf is None) and (drp == 0 or drp is None)
    # If we saw non-zero overflows explicitly, fail
    if ovf is not None and ovf > 0:
        out["ok"] = False
    if drp is not None and drp > 0:
        out["ok"] = False

    lines = [ln for ln in text.splitlines() if ln.strip()]
    out["raw_tail"] = "\n".join(lines[-12:])
    return out


def run_one(
    exe: Path,
    args: str,
    rate: float,
    duration: float,
    ref: str,
    channel: str,
    cpu: str,
    otw: str,
    priority: str,
) -> tuple[int, str, dict]:
    cmd = [
        str(exe),
        f"--args={args}",
        f"--duration={duration}",
        f"--rx_rate={rate}",
        f"--rx_channels={channel}",
        f"--rx_cpu={cpu}",
        f"--rx_otw={otw}",
        f"--ref={ref}",
        f"--priority={priority}",
        "--overrun-threshold=0",
        "--drop-threshold=0",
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
    text = (proc.stdout or "") + "\n" + (proc.stderr or "")
    parsed = parse_benchmark_output(text)
    # benchmark_rate returns non-zero when thresholds exceeded
    if proc.returncode != 0:
        parsed["ok"] = False
    return proc.returncode, text, parsed


def main() -> int:
    parser = argparse.ArgumentParser(description="X410 C++ benchmark_rate sample-rate sweep")
    parser.add_argument("--args", default="type=x300,resource=RIO0")
    parser.add_argument("--ref", default="external", choices=("external", "internal", "gpsdo"))
    parser.add_argument("--rates", default="", help="逗号分隔 Hz；空=默认列表")
    parser.add_argument("--channel", default="0", help="单通道编号，默认 0")
    parser.add_argument("--duration", type=float, default=2.0, help="每档测试秒数")
    parser.add_argument("--cpu", default="sc16", help="host/cpu format，默认 sc16")
    parser.add_argument("--otw", default="sc16", help="wire format，默认 sc16")
    parser.add_argument("--priority", default="high", choices=("normal", "high"))
    parser.add_argument("--exe", default=str(DEFAULT_BENCHMARK))
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args()

    ensure_images_dir()
    exe = Path(args.exe)
    if not exe.is_file():
        print(f"找不到 benchmark_rate: {exe}")
        return 1

    if "," in args.channel:
        print("本脚本只测单通道。请用 --channel 0（不要传多个通道）。")
        return 2

    rates = parse_rates(args.rates) if args.rates.strip() else list(DEFAULT_RATES)

    print("=" * 78)
    print("X410 采样率测试 (UHD C++ benchmark_rate / 单通道 / sc16)")
    print("=" * 78)
    print(f"exe           = {exe}")
    print(f"args          = {args.args}")
    print(f"ref           = {args.ref}")
    print(f"channel       = {args.channel}")
    print(f"cpu/otw       = {args.cpu} / {args.otw}")
    print(f"duration      = {args.duration} s / rate")
    print(f"priority      = {args.priority}")
    print(f"UHD_IMAGES_DIR= {os.environ.get('UHD_IMAGES_DIR')}")

    header = f"{'requested':<12} {'ovf':>6} {'drop':>6} {'PASS':<5} note"
    print("\n" + header)
    print("-" * len(header))

    results = []
    for rate in rates:
        code, text, parsed = run_one(
            exe=exe,
            args=args.args,
            rate=rate,
            duration=args.duration,
            ref=args.ref,
            channel=args.channel,
            cpu=args.cpu,
            otw=args.otw,
            priority=args.priority,
        )
        results.append((rate, code, parsed))
        note = parsed.get("rx_rate_line") or f"exit={code}"
        if len(note) > 48:
            note = note[:45] + "..."
        print(
            f"{fmt_rate(rate):<12} "
            f"{str(parsed['overflows'] if parsed['overflows'] is not None else '?'):>6} "
            f"{str(parsed['dropped'] if parsed['dropped'] is not None else '?'):>6} "
            f"{'YES' if parsed['ok'] and code == 0 else 'NO':<5} {note}"
        )
        if args.verbose:
            print(parsed["raw_tail"])
            print("-" * len(header))

    print("-" * len(header))
    ok_rates = [r for r, code, p in results if p["ok"] and code == 0]
    n_ok = len(ok_rates)
    print(f"通过: {n_ok}/{len(results)}")
    if ok_rates:
        best = max(ok_rates)
        print(f"建议可用最高采样率(C++/sc16/单通道): {fmt_rate(best)}")
        return 0 if n_ok == len(results) else 2

    print("没有稳定通过的采样率。可加 --verbose 查看 benchmark_rate 原文。")
    return 1


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        print("\n用户中断")
        raise SystemExit(130)
