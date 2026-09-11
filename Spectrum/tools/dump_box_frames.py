#!/usr/bin/env python3
"""Render annotated Box-track frames to disk for visual box-quality review.

Runs the same display loop + overlay_box_track the bridge uses (energy source, no
models) so box placement, count and lifetime can be inspected frame by frame.

Usage:
  python tools/dump_box_frames.py --iq <file.iq> --out results/boxdump [--frames 120]
"""

from __future__ import annotations

import argparse
import os
import sys

SPECTRUM_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
RFUAV_ROOT = os.environ.get("RFUAV_ROOT") or os.path.join(SPECTRUM_ROOT, "RFUAV")
for entry in (SPECTRUM_ROOT, RFUAV_ROOT, os.path.join(RFUAV_ROOT, "utils"),
              os.path.join(SPECTRUM_ROOT, "bridge")):
    if entry not in sys.path:
        sys.path.insert(0, entry)

import cv2  # noqa: E402

from graphic.RawDataProcessor import (  # noqa: E402
    configure_compute_threads,
    rf_energy_db,
    spectrogram_log_spec,
)
from graphic.StreamingWaterfall import StreamingWaterfall  # noqa: E402
from utils.TwoStagesDetector import MultiBboxTracker  # noqa: E402

from waterfall_live_bridge import overlay_box_track  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--iq", required=True)
    ap.add_argument("--out", default=os.path.join(SPECTRUM_ROOT, "results", "boxdump"))
    ap.add_argument("--frames", type=int, default=120)
    ap.add_argument("--every", type=int, default=10, help="save every Nth frame")
    ap.add_argument("--width", type=int, default=960)
    ap.add_argument("--height", type=int, default=480)
    ap.add_argument("--frame-gap", type=int, default=48)
    ap.add_argument("--time-scale", type=int, default=384)
    ap.add_argument("--box-every", type=int, default=2)
    ap.add_argument("--bbox-percentile", type=int, default=65)
    ap.add_argument("--snr-min-db", type=float, default=3.5)
    ap.add_argument("--energy-min-db", type=float, default=2.5)
    ap.add_argument("--coast-snr", type=float, default=6.5)
    ap.add_argument("--box-min-snr-db", type=float, default=8.0)
    ap.add_argument("--verbose", action="store_true", help="log per-frame track state")
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    configure_compute_threads(2)
    stream = StreamingWaterfall(
        args.iq, fft_size=256, fs=100e6, time_scale=args.time_scale,
        frame_gap=args.frame_gap, width=args.width, height=args.height,
        display_mode="rolling",
    )
    scroll_px = max(1.0, args.width * args.frame_gap / float(args.time_scale))
    tracker = MultiBboxTracker(
        scroll_cols=args.frame_gap, blend=0.05, blend_x=0.05, blend_y=0.02,
        max_tracks=6,
        max_miss=int(args.width / scroll_px) + 3,
        snapshot=False, hop_mode=True,
    )
    identity_by_id = {}
    n_saved = 0
    counts = []
    for fi in range(args.frames):
        res = stream.next_frame(copy_spec=True)
        if res is None:
            break
        bgr, spec = res
        log_spec = spectrogram_log_spec(spec)
        energy_db = rf_energy_db(spec, log_spec=log_spec, log_spec_freq_time=True)
        display, detections, tracked, energy, backend = overlay_box_track(
            bgr, spec,
            scroll_cols=args.frame_gap,
            multi_tracker=tracker,
            frame_idx=fi,
            box_every=args.box_every,
            energy_min_db=args.energy_min_db,
            bbox_percentile=args.bbox_percentile,
            snr_min_db=args.snr_min_db,
            identity_by_id=identity_by_id,
            classifier=None,
            conf_threshold=30.0,
            tail_fraction=0.55,
            max_width_frac=0.85,
            roi_right_frac=0.75,
            coast_snr=args.coast_snr,
            box_min_snr=args.box_min_snr_db,
            box_source="energy",
            log_spec=log_spec,
            energy_db=energy_db,
        )
        counts.append(len(tracked))
        if args.verbose:
            from graphic.RawDataProcessor import bbox_snr_db
            parts = []
            for t in getattr(tracker, "_tracks", []):
                b = tuple(int(round(v)) for v in t["bbox"])
                s = bbox_snr_db(None, b, bgr.shape, log_spec=log_spec,
                                log_spec_freq_time=True)
                parts.append("#%d%s snr=%.1f miss=%d" % (t["id"], b, s, t["miss"]))
            print("f%03d E=%.1f drawn=%d | %s" % (
                fi, energy_db, len(tracked), "  ".join(parts) or "-"))
        if fi % max(1, args.every) == 0:
            path = os.path.join(args.out, "f%03d_n%d_E%.0f.jpg" % (fi, len(tracked), energy))
            cv2.imwrite(path, display, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
            n_saved += 1
    print("saved %d frames to %s" % (n_saved, args.out))
    if counts:
        print("boxes/frame: mean=%.2f max=%d zero_frames=%d/%d" % (
            sum(counts) / len(counts), max(counts),
            sum(1 for c in counts if c == 0), len(counts)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
