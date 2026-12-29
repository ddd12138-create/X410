#!/usr/bin/env python3
"""
识别进程：消费收数进程写出的 sc16 分片，做轻量特征提取（指纹占位）。

与收数解耦：只读 spool 中的 *.ready / *.sc16，不直接访问 USRP。

示例:
  python x410_identify_worker.py --spool ./iq_spool --once
  python x410_identify_worker.py --spool ./iq_spool --poll 0.2
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np


def load_meta(path: Path) -> dict:
    meta = {}
    if not path.is_file():
        return meta
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        if "=" in line:
            k, v = line.split("=", 1)
            meta[k.strip()] = v.strip()
    return meta


def sc16_to_complex(raw: np.ndarray) -> np.ndarray:
    """int16 interleaved I/Q → complex64 (normalized roughly to [-1,1])."""
    if raw.size % 2:
        raw = raw[:-1]
    iq = raw.reshape(-1, 2).astype(np.float32)
    return (iq[:, 0] + 1j * iq[:, 1]) / 32768.0


def extract_features(x: np.ndarray, rate: float, freq: float) -> dict:
    """Lightweight placeholder 'fingerprint' — replace with real classifier later."""
    n = x.size
    if n == 0:
        return {"ok": False, "error": "empty"}

    power = float(np.mean(np.abs(x) ** 2))
    peak = float(np.max(np.abs(x)))
    # coarse spectrum peak
    nfft = int(min(8192, 1 << int(np.floor(np.log2(max(n, 2))))))
    spec = np.fft.fftshift(np.fft.fft(x[:nfft] * np.hanning(nfft)))
    psd = np.abs(spec) ** 2
    k = int(np.argmax(psd))
    freqs = np.fft.fftshift(np.fft.fftfreq(nfft, d=1.0 / max(rate, 1.0)))
    peak_offset_hz = float(freqs[k])
    bw_est = float(np.sum(psd > (0.1 * psd.max())) * (rate / nfft)) if psd.max() > 0 else 0.0

    # crude activity score
    noise_floor = float(np.median(psd)) + 1e-20
    snr_like = float(10 * np.log10((psd.max() + 1e-20) / noise_floor))

    label = "noise"
    if snr_like > 12 and bw_est > 0.2e6:
        label = "wideband_burst_candidate"
    elif snr_like > 8:
        label = "narrow_or_cw_candidate"

    return {
        "ok": True,
        "nsamples": n,
        "rate_hz": rate,
        "tune_hz": freq,
        "power": power,
        "peak_amp": peak,
        "snr_like_db": snr_like,
        "peak_offset_hz": peak_offset_hz,
        "bw_est_hz": bw_est,
        "label": label,
    }


def process_one(dat: Path, ready: Path, meta_path: Path, out_dir: Path, delete: bool) -> dict:
    meta = load_meta(meta_path)
    rate = float(meta.get("rate", "0") or 0)
    freq = float(meta.get("freq", "0") or 0)
    raw = np.fromfile(dat, dtype=np.int16)
    x = sc16_to_complex(raw)
    feat = extract_features(x, rate=rate, freq=freq)
    feat["file"] = dat.name
    feat["bytes"] = int(dat.stat().st_size)

    out_dir.mkdir(parents=True, exist_ok=True)
    result_path = out_dir / (dat.stem + ".json")
    result_path.write_text(json.dumps(feat, indent=2), encoding="utf-8")

    print(
        f"{dat.name}: label={feat.get('label')} "
        f"snr~{feat.get('snr_like_db', 0):.1f}dB "
        f"bw~{feat.get('bw_est_hz', 0)/1e6:.2f}MHz "
        f"N={feat.get('nsamples')}"
    )

    if delete:
        for p in (ready, dat, meta_path):
            try:
                p.unlink(missing_ok=True)
            except OSError:
                pass
    else:
        ready.unlink(missing_ok=True)  # prevent reprocess; keep data
    return feat


def main() -> int:
    parser = argparse.ArgumentParser(description="Identify worker for sc16 IQ spool")
    parser.add_argument("--spool", type=Path, default=Path(r"C:\Users\admin\Desktop\X410\iq_spool"))
    parser.add_argument(
        "--out",
        type=Path,
        default=Path(r"C:\Users\admin\Desktop\X410\iq_spool\results"),
    )
    parser.add_argument("--poll", type=float, default=0.2, help="轮询间隔秒")
    parser.add_argument("--once", action="store_true", help="处理完当前已有分片后退出")
    parser.add_argument("--keep", action="store_true", help="保留 .sc16（默认处理后删除）")
    parser.add_argument(
        "--stop-file",
        type=Path,
        default=None,
        help="若该文件出现且 spool 已空，则退出",
    )
    parser.add_argument("--idle-exit-sec", type=float, default=3.0, help="stop 后空闲退出秒数")
    args = parser.parse_args()

    spool = args.spool
    spool.mkdir(parents=True, exist_ok=True)
    print("=" * 70)
    print("X410 识别进程 (读 sc16 分片 / 与收数分离)")
    print("=" * 70)
    print(f"spool = {spool}")
    print(f"out   = {args.out}")

    idle_since = None
    processed = 0
    try:
        while True:
            ready_files = sorted(spool.glob("iq_*.ready"))
            if ready_files:
                idle_since = None
                for ready in ready_files:
                    dat = ready.with_suffix(".sc16")
                    meta = ready.with_suffix(".meta")
                    # wait until data file exists and size stable
                    if not dat.is_file():
                        continue
                    process_one(dat, ready, meta, args.out, delete=not args.keep)
                    processed += 1
            else:
                if args.once:
                    break
                if args.stop_file and args.stop_file.exists():
                    if idle_since is None:
                        idle_since = time.time()
                    elif time.time() - idle_since >= args.idle_exit_sec:
                        print("stop-file 已置位且 spool 空闲，识别结束。")
                        break
                time.sleep(args.poll)
    except KeyboardInterrupt:
        print("\n识别进程中断")
        return 130

    print(f"识别结束: processed={processed}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
