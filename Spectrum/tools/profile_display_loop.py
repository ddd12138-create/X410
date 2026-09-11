#!/usr/bin/env python3
"""Micro-profiler for the waterfall display-loop stages (no detection models).

Reports per-stage wall time so hitches can be attributed to STFT, colormap,
percentile refresh, log_spec/energy recomputes or JPEG encode.

Usage:
  python tools/profile_display_loop.py --iq <file.iq> [--frames 60]
"""

from __future__ import annotations

import argparse
import os
import statistics
import sys
import time

SPECTRUM_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
RFUAV_ROOT = os.environ.get("RFUAV_ROOT") or os.path.join(SPECTRUM_ROOT, "RFUAV")
for entry in (RFUAV_ROOT, os.path.join(RFUAV_ROOT, "utils")):
    if entry not in sys.path:
        sys.path.insert(0, entry)

import cv2  # noqa: E402
import numpy as np  # noqa: E402

from graphic.RawDataProcessor import (  # noqa: E402
    configure_compute_threads,
    rf_energy_db,
    spectrogram_log_spec,
    spectrogram_to_bgr,
)
from graphic.StreamingWaterfall import StreamingWaterfall  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--iq", required=True)
    ap.add_argument("--frames", type=int, default=60)
    ap.add_argument("--width", type=int, default=960)
    ap.add_argument("--height", type=int, default=480)
    ap.add_argument("--time-scale", type=int, default=384)
    ap.add_argument("--frame-gap", type=int, default=48)
    ap.add_argument("--jpeg-quality", type=int, default=38)
    ap.add_argument("--workers", type=int, default=2)
    args = ap.parse_args()

    configure_compute_threads(args.workers)
    stream = StreamingWaterfall(
        args.iq,
        fft_size=256,
        fs=100e6,
        time_scale=args.time_scale,
        frame_gap=args.frame_gap,
        width=args.width,
        height=args.height,
        display_mode="rolling",
    )

    stages = {k: [] for k in ("next_frame", "log_spec", "energy", "jpeg_full", "jpeg_strip", "total")}
    scroll_px = max(1, int(round(args.width * args.frame_gap / float(args.time_scale))))

    for _ in range(args.frames):
        t_all = time.perf_counter()

        t0 = time.perf_counter()
        res = stream.next_frame(copy_spec=True)
        stages["next_frame"].append((time.perf_counter() - t0) * 1e3)
        if res is None:
            break
        bgr, spec = res

        t0 = time.perf_counter()
        log_spec = spectrogram_log_spec(spec)
        stages["log_spec"].append((time.perf_counter() - t0) * 1e3)

        t0 = time.perf_counter()
        rf_energy_db(spec)
        stages["energy"].append((time.perf_counter() - t0) * 1e3)

        t0 = time.perf_counter()
        cv2.imencode(".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), args.jpeg_quality])
        stages["jpeg_full"].append((time.perf_counter() - t0) * 1e3)

        t0 = time.perf_counter()
        strip = np.ascontiguousarray(bgr[:, -scroll_px:, :])
        cv2.imencode(".jpg", strip, [int(cv2.IMWRITE_JPEG_QUALITY), args.jpeg_quality])
        stages["jpeg_strip"].append((time.perf_counter() - t0) * 1e3)

        stages["total"].append((time.perf_counter() - t_all) * 1e3)

    print("frames=%d  scroll_px=%d  spec=%s" % (len(stages["total"]), scroll_px, spec.shape))
    print("%-12s %8s %8s %8s %8s" % ("stage", "mean", "p50", "p95", "max"))
    for name, vals in stages.items():
        if not vals:
            continue
        s = sorted(vals)
        p95 = s[min(len(s) - 1, int(0.95 * len(s)))]
        print(
            "%-12s %8.1f %8.1f %8.1f %8.1f"
            % (name, statistics.fmean(vals), statistics.median(vals), p95, max(vals))
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
