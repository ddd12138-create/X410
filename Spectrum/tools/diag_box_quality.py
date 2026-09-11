#!/usr/bin/env python3
"""Compare bbox gating metrics on real proposals vs deliberate noise boxes.

Shows why max-pixel SNR lets noise boxes through: it is an extreme-value
statistic that grows with box area. Prints per-box snr_db (current metric),
robust snr (high percentile) and hot_frac (occupancy) so gates can be tuned
against measured numbers instead of guesses.

Usage:
  python tools/diag_box_quality.py --iq <file.iq> [--frames 40]
"""

from __future__ import annotations

import argparse
import os
import sys

SPECTRUM_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
RFUAV_ROOT = os.environ.get("RFUAV_ROOT") or os.path.join(SPECTRUM_ROOT, "RFUAV")
for entry in (RFUAV_ROOT, os.path.join(RFUAV_ROOT, "utils")):
    if entry not in sys.path:
        sys.path.insert(0, entry)

import numpy as np  # noqa: E402

from graphic.RawDataProcessor import (  # noqa: E402
    bbox_snr_db,
    configure_compute_threads,
    rf_energy_db,
    spectrogram_log_spec,
)
from graphic.StreamingWaterfall import StreamingWaterfall  # noqa: E402
from utils.TwoStagesDetector import detect_official_tracked_bboxes  # noqa: E402


def robust_metrics(log_spec, bbox, img_shape):
    """Percentile-peak SNR + hot-pixel occupancy for a pixel bbox."""
    freq_bins, time_bins = log_spec.shape
    h, w = img_shape[:2]
    x1, y1, x2, y2 = [int(v) for v in bbox]
    t_lo = max(0, min(time_bins - 1, int(x1 / max(w, 1) * time_bins)))
    t_hi = max(0, min(time_bins - 1, int((max(x2, x1 + 1) - 1) / max(w, 1) * time_bins)))
    f_hi = max(0, min(freq_bins - 1, int((h - y1) / max(h, 1) * freq_bins)))
    f_lo = max(0, min(freq_bins - 1, int((h - y2) / max(h, 1) * freq_bins)))
    if f_lo > f_hi:
        f_lo, f_hi = f_hi, f_lo
    if t_lo > t_hi:
        t_lo, t_hi = t_hi, t_lo
    patch = log_spec[f_lo : f_hi + 1, t_lo : t_hi + 1]
    if patch.size == 0:
        return 0.0, (0.0, 0.0, 0.0), 0
    noise = float(np.percentile(log_spec, 30))
    spread = float(np.percentile(log_spec, 90)) - noise
    p99 = float(np.percentile(patch, 99))
    fracs = tuple(
        float(np.mean(patch >= noise + k * spread)) for k in (0.55, 0.75, 1.00)
    )
    return (p99 - noise) * 10.0, fracs, patch.size


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--iq", required=True)
    ap.add_argument("--frames", type=int, default=40)
    ap.add_argument("--width", type=int, default=960)
    ap.add_argument("--height", type=int, default=480)
    ap.add_argument("--percentile", type=int, default=65)
    ap.add_argument("--snr-min-db", type=float, default=3.5)
    args = ap.parse_args()

    configure_compute_threads(2)
    stream = StreamingWaterfall(
        args.iq, fft_size=256, fs=100e6, time_scale=384, frame_gap=48,
        width=args.width, height=args.height, display_mode="rolling",
    )
    shape = (args.height, args.width, 3)
    print("%-5s %-22s %7s %7s %6s %6s %6s %s" % (
        "frame", "bbox", "snrMAX", "snrP99", "f.55", "f.75", "f1.0", "kind"))
    for fi in range(args.frames):
        res = stream.next_frame(copy_spec=True)
        if res is None:
            break
        _bgr, spec = res
        log_spec = spectrogram_log_spec(spec)
        e = rf_energy_db(spec, log_spec=log_spec, log_spec_freq_time=True)
        raw = detect_official_tracked_bboxes(
            spec, shape, scroll_cols=120, min_snr_db=args.snr_min_db,
            percentile=args.percentile, log_spec=log_spec,
            tail_fraction=0.55, max_width_frac=0.45, max_area_frac=0.40,
        )
        if fi % 4:
            continue
        rows = [(b, "proposal") for b in raw]
        # Deliberate noise probes: same size as proposals but placed in the
        # upper band, which the screenshot shows as pure speckle.
        for b in raw[:1]:
            bw, bh = b[2] - b[0], b[3] - b[1]
            rows.append(((60, 30, 60 + bw, 30 + bh), "NOISEprobe"))
        rows.append(((300, 120, 480, 260), "NOISEbig"))
        for b, kind in rows:
            s_max = bbox_snr_db(None, b, shape, log_spec=log_spec, log_spec_freq_time=True)
            s_p99, fr, _npx = robust_metrics(log_spec, b, shape)
            print("%-5d %-22s %7.1f %7.1f %6.3f %6.3f %6.3f %s (E=%.1f)" % (
                fi, str(tuple(int(v) for v in b)), s_max, s_p99,
                fr[0], fr[1], fr[2], kind, e))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
