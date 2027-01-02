#!/usr/bin/env python3
"""Bridge RFUAV streaming waterfall to Spectrum / Qt console via stdout protocol.

Three-track architecture (IQ file only, no Live SDR / UHD):
- Display: rolling -> COL_BIN (JPEG strip) + periodic FRAME_BIN keyframe; legacy full FRAME_BIN/Base64
- Box: energy and/or YOLO stage1 proposals + MultiBboxTracker scroll
  (--box-source energy|yolo|hybrid; default hybrid). Domain YOLO/energy
  proposals run on a dedicated async worker; the display loop only consumes
  the latest cache + predict_scroll (never blocks FRAME on IQ render/YOLO).
- Identity: ~0.1s IQ snapshot -> optional YOLO refine -> ResNet50 (async)
- SIGIMG: full waterfall panorama by default (live_full); optional live crop
- defaults to Spectrum HF weights (not YunZhuo stage2)
"""

from __future__ import annotations

import argparse
import base64
import glob
import io
import json
import math
import os
import queue
import struct
import sys
import threading
import time

os.environ.setdefault("PYTHONNOUSERSITE", "1")
os.environ.setdefault("PYTHONUNBUFFERED", "1")

SPECTRUM_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
DEFAULT_RFUAV = os.path.join(SPECTRUM_ROOT, "RFUAV")
DEFAULT_CLA_WEIGHT = os.path.join(
    SPECTRUM_ROOT, "weights", "weight", "exp1", "ResNet50.pth"
)
DEFAULT_CFG = os.path.join(SPECTRUM_ROOT, "configs", "inference_rfuav5.yaml")
DEFAULT_DET_WEIGHT = os.path.join(
    SPECTRUM_ROOT, "weights", "weight", "RFUAV_stage1.pt"
)
DEFAULT_IQ_ROOT = os.path.abspath(
    os.path.join(SPECTRUM_ROOT, "..", "IQ_dataset", "RFUAV")
)


def resolve_device(device_arg="auto"):
    """Pick inference device without forcing CUDA off."""
    import torch

    choice = (device_arg or "auto").strip().lower()
    if choice == "cpu":
        return "cpu"
    if choice == "cuda":
        return "cuda" if torch.cuda.is_available() else "cpu"
    return "cuda" if torch.cuda.is_available() else "cpu"


def apply_thread_limits(workers=2):
    from graphic.RawDataProcessor import configure_compute_threads

    configure_compute_threads(max(1, min(int(workers), os.cpu_count() or 2)))


def emit(tag, msg=""):
    sys.stdout.write("%s:%s\n" % (tag, msg))
    sys.stdout.flush()


def emit_frame_bin(jpeg_bytes):
    """Raw JPEG over stdout: line FRAME_BIN: then 4-byte LE length + bytes (no Base64)."""
    if not jpeg_bytes:
        return
    sys.stdout.write("FRAME_BIN:\n")
    sys.stdout.flush()
    sys.stdout.buffer.write(struct.pack("<I", len(jpeg_bytes)))
    sys.stdout.buffer.write(jpeg_bytes)
    sys.stdout.buffer.flush()


def emit_col_bin(bgr_strip_bytes):
    """Rolling increment: COL_BIN: + 4-byte LE length + raw BGR column strip (contiguous)."""
    if not bgr_strip_bytes:
        return
    sys.stdout.write("COL_BIN:\n")
    sys.stdout.flush()
    sys.stdout.buffer.write(struct.pack("<I", len(bgr_strip_bytes)))
    sys.stdout.buffer.write(bgr_strip_bytes)
    sys.stdout.buffer.flush()


def find_rfuav_root():
    env = os.environ.get("RFUAV_ROOT", "").strip()
    if env and os.path.isdir(env):
        return os.path.abspath(env)
    candidates = [
        DEFAULT_RFUAV,
        os.path.join(SPECTRUM_ROOT, "RFUAV"),
    ]
    for path in candidates:
        marker = os.path.join(path, "run_waterfall_live.py")
        graphic = os.path.join(path, "graphic", "StreamingWaterfall.py")
        if os.path.isfile(marker) or os.path.isfile(graphic):
            return os.path.abspath(path)
    return None


def setup_rfuav(proj):
    for entry in (proj, os.path.join(proj, "utils")):
        if entry not in sys.path:
            sys.path.insert(0, entry)


def start_stdin_thread(paused_flag, stop_flag, snapshot_flag):
    """Cross-platform stdin command pump (Windows-safe; no select())."""

    def _reader():
        while not stop_flag[0]:
            try:
                line = sys.stdin.readline()
            except Exception:
                break
            if not line:
                time.sleep(0.05)
                continue
            cmd = line.strip().lower()
            if cmd == "pause":
                paused_flag[0] = True
                emit("LOG", "paused")
            elif cmd == "resume":
                paused_flag[0] = False
                emit("LOG", "resumed")
            elif cmd == "stop":
                stop_flag[0] = True
                emit("LOG", "stop requested")
            elif cmd == "snapshot":
                snapshot_flag[0] = True

    threading.Thread(target=_reader, daemon=True).start()


def read_commands(paused_flag, stop_flag, snapshot_flag):
    # Commands are consumed by start_stdin_thread; keep for API compatibility.
    return


def load_inference_cfg(proj, cfg_override=None):
    if cfg_override and os.path.isfile(cfg_override):
        return cfg_override
    spectrum_cfg = os.environ.get("SPECTRUM_CFG", "").strip() or DEFAULT_CFG
    if os.path.isfile(spectrum_cfg):
        return spectrum_cfg
    rfuav5 = os.path.join(proj, "example", "classify", "inference_rfuav5.yaml")
    if os.path.isfile(rfuav5):
        return rfuav5
    multiclass = os.path.join(proj, "example", "classify", "inference_rfuav.yaml")
    if os.path.isfile(multiclass):
        return multiclass
    return os.path.join(proj, "example", "classify", "inference_yunzhuo_h16.yaml")


def resolve_cla_weight(proj, override=None):
    for cand in (
        override,
        os.environ.get("SPECTRUM_CLA_WEIGHT", "").strip(),
        DEFAULT_CLA_WEIGHT,
        os.path.join(proj, "example", "classify", "ckpt", "ResNet50.pth"),
    ):
        if cand and os.path.isfile(cand):
            return os.path.abspath(cand)
    return None


def resolve_det_weight(override=None):
    for cand in (
        override,
        os.environ.get("SPECTRUM_DET_WEIGHT", "").strip(),
        DEFAULT_DET_WEIGHT,
    ):
        if cand and os.path.isfile(cand):
            return os.path.abspath(cand)
    return None


def update_configs(proj, device="cpu", cla_weight=None, det_weight=None, infer_yaml=None):
    cla_weight = resolve_cla_weight(proj, cla_weight)
    det_weight = resolve_det_weight(det_weight) or os.path.join(
        proj, "example", "detect", "RFUAV_stage1.pt"
    )
    infer_yaml = load_inference_cfg(proj, infer_yaml)
    train_dir = os.path.join(proj, "dataset", "_placeholder", "train")
    valid_dir = os.path.join(proj, "dataset", "_placeholder", "valid")
    os.makedirs(train_dir, exist_ok=True)
    os.makedirs(valid_dir, exist_ok=True)
    save_dir = os.path.join(SPECTRUM_ROOT, "results")
    os.makedirs(save_dir, exist_ok=True)

    # Keep a Windows absolute-path multiclass yaml in place for Classify_Model.
    if infer_yaml and os.path.isfile(infer_yaml):
        with open(infer_yaml, "r", encoding="utf-8") as f:
            lines = f.readlines()
        out = []
        for line in lines:
            if line.startswith("train:"):
                out.append("train: %s\n" % train_dir.replace("\\", "/"))
            elif line.startswith("val:"):
                out.append("val: %s\n" % valid_dir.replace("\\", "/"))
            elif line.startswith("save_path:"):
                out.append("save_path: %s\n" % save_dir.replace("\\", "/"))
            elif line.startswith("weights:") and cla_weight:
                out.append("weights: %s\n" % cla_weight.replace("\\", "/"))
            elif line.startswith("device:"):
                out.append("device: %s\n" % device)
            else:
                out.append(line)
        with open(infer_yaml, "w", encoding="utf-8") as f:
            f.writelines(out)

    sample = {
        "detector": {"model_name": "yolov5", "weight_path": det_weight},
        "classifier": {"weight_path": cla_weight, "cfg": infer_yaml, "model": "resnet50"},
        "target_dir": DEFAULT_IQ_ROOT,
        "save_dir": save_dir,
    }
    os.makedirs(os.path.join(SPECTRUM_ROOT), exist_ok=True)
    with open(os.path.join(SPECTRUM_ROOT, "two_stage.json"), "w", encoding="utf-8") as f:
        json.dump(sample, f, indent=2)
    return cla_weight, det_weight, infer_yaml


def pick_iq(proj, iq_arg):
    if iq_arg and os.path.isfile(iq_arg):
        return iq_arg
    candidates = []
    for pattern in (
        os.path.join(DEFAULT_IQ_ROOT, "**", "pack*_0-1s.iq"),
        os.path.join(DEFAULT_IQ_ROOT, "**", "*.iq"),
        os.path.join(proj, "example", "source", "**", "*.iq"),
    ):
        candidates.extend(glob.glob(pattern, recursive=True))
    if candidates:
        # Prefer DJI pack*_0-1s.iq
        preferred = [c for c in candidates if "pack" in os.path.basename(c).lower() and "0-1s" in c]
        return sorted(preferred or candidates)[0]
    raise FileNotFoundError(
        "No IQ file found. Pass --iq or place pack*_0-1s.iq under %s" % DEFAULT_IQ_ROOT
    )


def extract_crop_bgr(frame, bbox):
    """Return a small BGR crop for classifier input (minimal memory copy)."""
    import numpy as np

    crop = frame
    if bbox is not None:
        x1, y1, x2, y2 = [int(v) for v in bbox]
        h, w = frame.shape[:2]
        x1 = max(0, min(w - 1, x1))
        x2 = max(x1 + 1, min(w, x2))
        y1 = max(0, min(h - 1, y1))
        y2 = max(y1 + 1, min(h, y2))
        if (x2 - x1) >= 20 and (y2 - y1) >= 10:
            crop = np.ascontiguousarray(frame[y1:y2, x1:x2])
    return crop


def preprocess_bgr_ndarray(classifier, bgr):
    """Direct tensor preprocess without JPEG round-trip."""
    import cv2
    import torch
    from PIL import Image
    from torchvision import transforms

    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    image = Image.fromarray(rgb)
    transform = transforms.Compose([
        transforms.Resize((classifier.cfg["image_size"], classifier.cfg["image_size"])),
        transforms.ToTensor(),
    ])
    tensor = transform(image).unsqueeze(0).to(classifier.device)
    return tensor


def classify_crop(classifier, crop_bgr):
    import torch

    with torch.no_grad():
        prob, label = classifier.forward(preprocess_bgr_ndarray(classifier, crop_bgr))
    return prob, label


class AsyncClassifier:
    """Background ResNet inference so the waterfall loop stays smooth."""

    def __init__(self, classifier):
        self.classifier = classifier
        self._queue = queue.Queue(maxsize=4)
        self._results = {}
        self._lock = threading.Lock()
        self._worker = threading.Thread(target=self._run, daemon=True)
        self._worker.start()

    def submit(self, track_id, crop_bgr, frame_idx, energy_ok=True):
        if not energy_ok:
            with self._lock:
                self._results[int(track_id)] = {
                    "prob": 0.0,
                    "label": "",
                    "track_id": int(track_id),
                    "frame_idx": frame_idx,
                }
            return
        item = (int(track_id), crop_bgr, int(frame_idx))
        try:
            self._queue.put_nowait(item)
        except queue.Full:
            try:
                self._queue.get_nowait()
            except queue.Empty:
                pass
            try:
                self._queue.put_nowait(item)
            except queue.Full:
                pass

    def snapshot(self):
        with self._lock:
            return {k: dict(v) for k, v in self._results.items()}

    def stop(self):
        try:
            self._queue.put_nowait(None)
        except queue.Full:
            pass
        self._worker.join(timeout=2.0)

    def _run(self):
        while True:
            item = self._queue.get()
            if item is None:
                break
            track_id, crop_bgr, frame_idx = item
            try:
                prob, label = classify_crop(self.classifier, crop_bgr)
            except Exception:
                prob, label = 0.0, ""
            with self._lock:
                self._results[track_id] = {
                    "prob": prob,
                    "label": label,
                    "track_id": track_id,
                    "frame_idx": frame_idx,
                }


SCROLL_PROFILES = {
    # px/frame ?? width * frame_gap / time_scale (960w): smooth??120, demo??100, legacy??240
    "smooth": {"frame_gap": 48, "fps": 11.0, "time_scale": 384},
    "demo": {"frame_gap": 40, "fps": 12.0, "time_scale": 320},
    "legacy": {"frame_gap": 128, "fps": 8.0, "time_scale": 512},
}


def apply_scroll_profile(args):
    """Apply --scroll-profile defaults unless user explicitly set scroll knobs."""
    profile = getattr(args, "scroll_profile", None) or "smooth"
    cfg = SCROLL_PROFILES.get(profile) or SCROLL_PROFILES["smooth"]
    if not getattr(args, "_scroll_gap_set", False):
        args.frame_gap = int(cfg["frame_gap"])
    if not getattr(args, "_scroll_fps_set", False):
        args.fps = float(cfg["fps"])
    if not getattr(args, "_scroll_ts_set", False):
        args.time_scale = int(cfg["time_scale"])
    args.scroll_profile = profile
    return args


def scroll_px_per_frame(width, frame_gap, time_bins):
    return float(width) * float(frame_gap) / max(float(time_bins), 1.0)


def _track_bboxes(
    spectrogram,
    log_spec,
    shape,
    scroll_cols,
    multi_tracker,
    min_snr_db,
    full_span=False,
    hint_bbox=None,
    percentile=88,
    tail_fraction=0.55,
    max_width_frac=0.55,
    max_area_frac=0.40,
    allow_full_span_fallback=False,
):
    from utils.TwoStagesDetector import detect_official_tracked_bboxes

    time_bins = spectrogram.shape[0]
    h, w = shape[:2]
    raw = detect_official_tracked_bboxes(
        spectrogram,
        shape,
        scroll_cols=scroll_cols,
        min_snr_db=min_snr_db,
        full_span=full_span,
        hint_bbox=hint_bbox,
        percentile=percentile,
        log_spec=log_spec,
        tail_fraction=tail_fraction,
        max_width_frac=max_width_frac,
        max_area_frac=max_area_frac,
        allow_full_span_fallback=allow_full_span_fallback,
    )
    if getattr(multi_tracker, "snapshot", False):
        return [(box, idx + 1) for idx, box in enumerate(raw)], raw
    tracked = multi_tracker.update(raw, time_bins, w, h, snapshot=getattr(multi_tracker, "snapshot", False))
    return tracked, raw


def _yolo_raw_boxes(detector, frame):
    """Stage1Detector ?? list of (x1,y1,x2,y2) for MultiBboxTracker.update."""
    if detector is None:
        return []
    try:
        boxes = detector.detect(frame)
    except Exception as exc:
        emit("LOG", "YOLO box detect failed: %s" % exc)
        return []
    raw = []
    for b in boxes or []:
        xyxy = getattr(b, "xyxy", None)
        if xyxy is None:
            continue
        raw.append(tuple(map(float, xyxy)))
    return raw


def _project_snapshot_boxes_to_live(
    snap_boxes,
    recog_w,
    recog_h,
    live_w,
    live_h,
    live_t0,
    live_t1,
    iq_t0,
    iq_t1,
):
    """Map training-domain snapshot boxes onto live waterfall pixels.

    RF-Vision style: YOLO sees a dwell spectrogram; live display may only show
    a few ms. When live time span << snapshot span, map frequency (Y) fully and
    park the box on the right (newest) side of the live frame.
    """
    if not snap_boxes or recog_w < 2 or recog_h < 2 or live_w < 2 or live_h < 2:
        return []
    live_span = max(0.0, float(live_t1) - float(live_t0))
    iq_span = max(1e-12, float(iq_t1) - float(iq_t0))
    use_freq_only = live_span < 0.35 * iq_span

    out = []
    for box in snap_boxes:
        x1, y1, x2, y2 = [float(v) for v in box]
        # Frequency axis: both images cover full band, same vertical orientation.
        ly1 = (y1 / recog_h) * live_h
        ly2 = (y2 / recog_h) * live_h
        if ly2 < ly1:
            ly1, ly2 = ly2, ly1
        # Keep a usable vertical extent (live-readable, not needle)
        if ly2 - ly1 < max(24.0, 0.10 * live_h):
            mid = 0.5 * (ly1 + ly2)
            half = max(18.0, 0.06 * live_h)
            ly1 = max(0.0, mid - half)
            ly2 = min(float(live_h), mid + half)

        if use_freq_only:
            # Newest energy is on the right of the rolling waterfall.
            # Prefer a readable live width (export/live pads are generous).
            bw_frac = max(0.16, min(0.36, (x2 - x1) / max(float(recog_w), 1.0) * 1.4))
            bw = max(0.14 * live_w, bw_frac * live_w, 48.0)
            lx2 = float(live_w) - 4.0
            lx1 = max(0.0, lx2 - bw)
        else:
            t_a = float(iq_t0) + (x1 / recog_w) * iq_span
            t_b = float(iq_t0) + (x2 / recog_w) * iq_span
            lx1 = (t_a - live_t0) / live_span * live_w
            lx2 = (t_b - live_t0) / live_span * live_w
            if lx2 < lx1:
                lx1, lx2 = lx2, lx1
            # If projection collapses, fall back to right-edge park
            if lx2 - lx1 < max(24.0, 0.10 * live_w):
                bw = max(48.0, 0.20 * live_w)
                lx2 = float(live_w) - 4.0
                lx1 = max(0.0, lx2 - bw)

        lx1 = max(0.0, min(float(live_w - 2), lx1))
        lx2 = max(lx1 + 16.0, min(float(live_w), lx2))
        ly1 = max(0.0, min(float(live_h - 2), ly1))
        ly2 = max(ly1 + 16.0, min(float(live_h), ly2))
        if lx2 - lx1 < 12 or ly2 - ly1 < 12:
            continue
        # Final live-size floor before tracker
        grown = _ensure_min_display_bbox(
            (lx1, ly1, lx2, ly2),
            (int(live_h), int(live_w), 3),
            min_w_frac=0.14,
            min_h_frac=0.10,
        )
        out.append(grown)
    return out


def dwell_window_samples(cursor, fft_size, fs, duration_s, n_total):
    """IQ sample window a dwell-based worker will read for the current cursor.

    Shared by the domain proposal worker and its submit-side dedupe so identical
    windows are not re-rendered / re-inferred.
    """
    fft_sz = max(1, int(fft_size or 256))
    want = max(int(float(fs) * float(duration_s)), fft_sz * 8)
    if int(n_total) < max(1024, want // 4):
        return None
    cursor_samples = max(0, int(cursor or 0) * fft_sz)
    if cursor_samples >= want:
        sample_end = min(int(n_total), cursor_samples)
        sample_start = max(0, sample_end - want)
    else:
        sample_start = 0
        sample_end = min(int(n_total), want)
    if sample_end - sample_start < max(1024, want // 4):
        return None
    return (sample_start, sample_end)


def _domain_matched_yolo_proposals(
    detector,
    iq_path,
    fs,
    duration_s,
    live_shape,
    live_t0,
    live_t1,
    *,
    cursor=0,
    nfft=1024,
    out_w=640,
    out_h=480,
    fft_size=256,
    max_time_rows=768,
    run_yolo=True,
    allow_energy_fallback=True,
    stream=None,
):
    """RF-Vision-like: IQ dwell ?? training-domain spectrogram ?? YOLO (or snapshot energy) ?? live.

    Returns (boxes_in_live_coords, source_tag, ran_yolo) where source_tag is
    'yolo_track' or 'domain_energy' or '' if empty.
    Intended to run on DomainProposalWorker ?? never on the FRAME thread.
    """
    if not iq_path:
        return [], "", False

    from rfuav_snapshot_recog import (
        iq_file_num_samples,
        read_iq_window,
        render_rfuav_spectrogram_ex,
        _propose_snapshot_energy_bboxes,
    )

    fft_sz = int(fft_size or 256)
    if stream is not None and int(cursor or 0) == 0:
        cursor = int(getattr(stream, "_small_cursor", 0))
        fft_sz = int(getattr(stream, "fft_size", fft_sz) or fft_sz)
    cursor = int(cursor or 0)

    want = max(int(float(fs) * float(duration_s)), int(fft_sz) * 8)
    n_total = iq_file_num_samples(iq_path)
    if n_total < max(1024, want // 4):
        return [], "", False

    cursor_samples = max(0, cursor * fft_sz)

    if cursor_samples >= want:
        sample_end = min(n_total, cursor_samples)
        sample_start = max(0, sample_end - want)
    else:
        sample_start = 0
        sample_end = min(n_total, want)
    if sample_end - sample_start < max(1024, want // 4):
        return [], "", False

    iq = read_iq_window(iq_path, sample_start, sample_end - sample_start)
    if iq is None or len(iq) < max(64, fft_sz // 4):
        return [], "", False

    try:
        recog_bgr, spec_tf = render_rfuav_spectrogram_ex(
            iq,
            fs=float(fs),
            nfft=int(nfft),
            duration_time=float(duration_s),
            out_size=(int(out_w), int(out_h)),
            fft_size=int(fft_sz),
            max_time_rows=int(max_time_rows or 768),
        )
    except Exception as exc:
        emit("LOG", "domain proposal render failed: %s" % exc)
        return [], "", False

    rh, rw = recog_bgr.shape[:2]
    iq_t0 = sample_start / float(fs)
    iq_t1 = sample_end / float(fs)
    h, w = live_shape[:2]

    snap_boxes = []
    source_tag = ""
    ran_yolo = False
    backend = getattr(detector, "backend", "") if detector is not None else ""
    if (
        bool(run_yolo)
        and detector is not None
        and backend not in ("", "energy")
    ):
        ran_yolo = True
        snap_boxes = _yolo_raw_boxes(detector, recog_bgr)
        if snap_boxes:
            source_tag = "yolo_track"

    if not snap_boxes and allow_energy_fallback:
        try:
            snap_boxes = _propose_snapshot_energy_bboxes(
                spec_tf, (rh, rw), percentile=90, max_boxes=3
            ) or []
        except Exception as exc:
            emit("LOG", "domain energy propose failed: %s" % exc)
            snap_boxes = []
        if snap_boxes:
            source_tag = "domain_energy"

    if not snap_boxes:
        return [], "", ran_yolo

    live_boxes = _project_snapshot_boxes_to_live(
        snap_boxes,
        rw,
        rh,
        w,
        h,
        float(live_t0),
        float(live_t1),
        iq_t0,
        iq_t1,
    )
    return live_boxes, source_tag, ran_yolo


class DomainProposalWorker:
    """Async domain IQ??spectrogram??YOLO/energy proposals for live box track.

    Drop-old keep-new. Display loop must only poll/submit ?? never wait.
    """

    def __init__(
        self,
        detector,
        fs=100e6,
        duration_s=0.1,
        nfft=1024,
        out_w=640,
        out_h=480,
        max_time_rows=768,
        log_fn=None,
    ):
        self.detector = detector
        self.fs = float(fs)
        self.duration_s = float(duration_s)
        self.nfft = int(nfft)
        self.out_w = int(out_w)
        self.out_h = int(out_h)
        self.max_time_rows = int(max_time_rows or 768)
        self._log = log_fn or (lambda _m: None)

        self._in_q = queue.Queue(maxsize=1)
        self._out_q = queue.Queue(maxsize=2)
        self._stop = threading.Event()
        self._drop_count = 0
        self._inflight = False
        self._yolo_miss_streak = 0
        self._energy_only_streak = 0
        self._lock = threading.Lock()
        self._latest = {
            "raw": [],
            "tag": "",
            "frame_idx": -1,
            "ts": 0.0,
            "infer_ms": 0.0,
            "ran_yolo": False,
            "seq": 0,
        }
        self._seq = 0
        self._worker = threading.Thread(
            target=self._run, daemon=True, name="domain-box-proposal"
        )
        self._worker.start()

    def submit(
        self,
        *,
        iq_path,
        cursor,
        fft_size,
        live_shape,
        live_t0,
        live_t1,
        frame_idx,
        run_yolo=True,
        allow_energy_fallback=True,
    ):
        """Queue a domain proposal job. Returns False if dropped (busy)."""
        if not iq_path:
            return False
        self._seq += 1
        item = {
            "seq": self._seq,
            "iq_path": iq_path,
            "cursor": int(cursor),
            "fft_size": int(fft_size or 256),
            "live_shape": tuple(live_shape[:2]),
            "live_t0": float(live_t0),
            "live_t1": float(live_t1),
            "frame_idx": int(frame_idx),
            "run_yolo": bool(run_yolo),
            "allow_energy_fallback": bool(allow_energy_fallback),
        }
        try:
            self._in_q.put_nowait(item)
            return True
        except queue.Full:
            try:
                self._in_q.get_nowait()
                self._drop_count += 1
            except queue.Empty:
                pass
            try:
                self._in_q.put_nowait(item)
                return True
            except queue.Full:
                self._drop_count += 1
                return False

    def poll(self):
        """Non-blocking: return newest completed result dict or None."""
        newest = None
        while True:
            try:
                newest = self._out_q.get_nowait()
            except queue.Empty:
                break
        if newest is not None:
            with self._lock:
                self._latest = dict(newest)
            # Update YOLO skip streak for hybrid light path
            if newest.get("ran_yolo"):
                if newest.get("tag") == "yolo_track":
                    self._yolo_miss_streak = 0
                    self._energy_only_streak = 0
                else:
                    self._yolo_miss_streak += 1
            else:
                self._energy_only_streak += 1
        return newest

    def latest(self):
        with self._lock:
            return dict(self._latest)

    def prefer_yolo(self, miss_before_skip=3, energy_only_retry=5):
        """Hybrid: after consecutive YOLO empties, temporarily skip YOLO (energy only).

        Periodically re-enable YOLO after energy_only_retry domain-energy runs.
        """
        if self._yolo_miss_streak < int(miss_before_skip):
            return True
        if self._energy_only_streak >= int(energy_only_retry):
            self._energy_only_streak = 0
            return True
        return False

    @property
    def drop_count(self):
        return int(self._drop_count)

    def busy(self):
        return (not self._in_q.empty()) or bool(self._inflight)

    def stop(self, timeout=2.0):
        self._stop.set()
        try:
            self._in_q.put_nowait(None)
        except queue.Full:
            try:
                self._in_q.get_nowait()
            except queue.Empty:
                pass
            try:
                self._in_q.put_nowait(None)
            except queue.Full:
                pass
        self._worker.join(timeout=timeout)

    def _run(self):
        while not self._stop.is_set():
            try:
                item = self._in_q.get(timeout=0.2)
            except queue.Empty:
                continue
            if item is None:
                break
            self._inflight = True
            t0 = time.time()
            try:
                raw, tag, ran_yolo = _domain_matched_yolo_proposals(
                    self.detector,
                    item["iq_path"],
                    self.fs,
                    self.duration_s,
                    item["live_shape"],
                    item["live_t0"],
                    item["live_t1"],
                    cursor=item["cursor"],
                    nfft=self.nfft,
                    out_w=self.out_w,
                    out_h=self.out_h,
                    fft_size=item["fft_size"],
                    max_time_rows=self.max_time_rows,
                    run_yolo=item.get("run_yolo", True),
                    allow_energy_fallback=item.get("allow_energy_fallback", True),
                )
                result = {
                    "raw": list(raw),
                    "tag": str(tag or ""),
                    "frame_idx": int(item["frame_idx"]),
                    "ts": time.time(),
                    "infer_ms": (time.time() - t0) * 1000.0,
                    "ran_yolo": bool(ran_yolo),
                    "seq": int(item["seq"]),
                    "run_yolo": bool(item.get("run_yolo", True)),
                }
            except Exception as exc:
                self._log("domain proposal failed: %s" % exc)
                self._inflight = False
                continue
            self._inflight = False
            try:
                self._out_q.put_nowait(result)
            except queue.Full:
                try:
                    self._out_q.get_nowait()
                except queue.Empty:
                    pass
                try:
                    self._out_q.put_nowait(result)
                except queue.Full:
                    pass
            self._log(
                "domain bg: seq=%d frame=%d boxes=%d tag=%s yolo=%s %.0fms"
                % (
                    result["seq"],
                    result["frame_idx"],
                    len(result["raw"]),
                    result["tag"] or "empty",
                    "on" if result["ran_yolo"] else "skip",
                    result["infer_ms"],
                )
            )


def _apply_tracker_raw(multi_tracker, raw, spectrogram, shape):
    """Feed proposal boxes into tracker; snapshot mode returns 1-based ids."""
    time_bins = spectrogram.shape[0]
    h, w = shape[:2]
    if getattr(multi_tracker, "snapshot", False):
        return [(box, idx + 1) for idx, box in enumerate(raw)], raw
    tracked = multi_tracker.update(
        raw, time_bins, w, h, snapshot=getattr(multi_tracker, "snapshot", False)
    )
    return tracked, raw


def _predict_tracked(multi_tracker, spectrogram, shape):
    time_bins = spectrogram.shape[0]
    h, w = shape[:2]
    return multi_tracker.predict_scroll(time_bins, w, h)


def _expand_display_bbox(bbox, shape, pad_x_frac=0.06, pad_y_frac=0.10):
    """Pad tracked core so live fringe stays inside the drawn rectangle.

    Kept small: the tracker already encloses the proposal with a 12% margin, and
    the old 0.35/0.55 + 4%-of-frame padding drew rectangles visibly larger than
    the signal they were tracking.
    """
    h, w = shape[:2]
    x1, y1, x2, y2 = [float(v) for v in bbox]
    bw = max(1.0, x2 - x1)
    bh = max(1.0, y2 - y1)
    px = max(3.0, bw * float(pad_x_frac))
    py = max(4.0, bh * float(pad_y_frac))
    return (
        int(max(0, min(w - 2, round(x1 - px)))),
        int(max(0, min(h - 2, round(y1 - py)))),
        int(max(0, min(w, round(x2 + px)))),
        int(max(0, min(h, round(y2 + py)))),
    )


def _ensure_min_display_bbox(bbox, shape, min_w_frac=0.12, min_h_frac=0.10):
    """Grow needle-thin boxes to a readable live size (centered)."""
    h, w = shape[:2]
    x1, y1, x2, y2 = [float(v) for v in bbox]
    cx = 0.5 * (x1 + x2)
    cy = 0.5 * (y1 + y2)
    bw = max(x2 - x1, float(min_w_frac) * w, 28.0)
    bh = max(y2 - y1, float(min_h_frac) * h, 24.0)
    # Cap so we don't paint near-full-frame ghosts
    bw = min(bw, 0.45 * w)
    bh = min(bh, 0.55 * h)
    nx1 = max(0.0, cx - 0.5 * bw)
    nx2 = min(float(w), nx1 + bw)
    if nx2 - nx1 < bw:
        nx1 = max(0.0, nx2 - bw)
    ny1 = max(0.0, cy - 0.5 * bh)
    ny2 = min(float(h), ny1 + bh)
    if ny2 - ny1 < bh:
        ny1 = max(0.0, ny2 - bh)
    return (nx1, ny1, nx2, ny2)


def _display_track_bbox(bbox, shape):
    """Map a raw Box-track rectangle onto the same live overlay size."""
    if bbox is None or len(bbox) < 4 or shape is None:
        return [int(v) for v in (bbox or [])]
    grown = _ensure_min_display_bbox(
        _expand_display_bbox(bbox, shape),
        shape,
        min_w_frac=0.10,
        min_h_frac=0.08,
    )
    return [int(v) for v in grown]


def _live_visible_boxes(raw_boxes, shape):
    """Expand domain/energy proposals to live-readable pixel size before tracking."""
    if not raw_boxes:
        return []
    out = []
    for box in raw_boxes:
        grown = _ensure_min_display_bbox(box, shape, min_w_frac=0.14, min_h_frac=0.10)
        out.append(grown)
    return out


def _merge_freq_overlapping(boxes, shape, min_iou_y=0.55):
    """Collapse proposals that describe the same frequency band.

    Domain YOLO on a 0.1s dwell routinely returns several near-identical boxes for
    one emitter; without this they became separate tracks and swapped ids.
    """
    if not boxes:
        return []
    h = float(shape[0])
    kept = []
    for box in sorted(boxes, key=lambda b: -(float(b[3]) - float(b[1]))):
        y1, y2 = float(box[1]), float(box[3])
        merged = False
        for i, keep in enumerate(kept):
            ky1, ky2 = float(keep[1]), float(keep[3])
            inter = max(0.0, min(y2, ky2) - max(y1, ky1))
            union = max(y2 - y1, 1.0) + max(ky2 - ky1, 1.0) - inter
            if union > 0 and (inter / union) >= min_iou_y:
                kept[i] = (
                    min(float(keep[0]), float(box[0])),
                    min(ky1, y1),
                    max(float(keep[2]), float(box[2])),
                    max(ky2, y2),
                )
                merged = True
                break
        if not merged:
            kept.append(tuple(float(v) for v in box))
        if len(kept) >= 6:
            break
    _ = h
    return kept


def _time_extent_from_band(log_spec, f_lo, f_hi, time_bins, max_cols, seed_cols=None,
                           floor=None, allow_weak_bridge=True, thr_frac=0.45):
    """Contiguous column range of the energy in one frequency band.

    Grows outward from a peak column while it stays above threshold, so the result
    is the actual on-screen extent of that signal rather than a fixed window.
    seed_cols restricts the peak search to a column range, which keeps an existing
    track on its own burst instead of jumping to the strongest one in the band.
    Returns (lo, hi) inclusive column indices.
    """
    import numpy as np

    col = log_spec[f_lo : f_hi + 1, :].max(axis=0)
    if seed_cols is not None:
        s_lo, s_hi = seed_cols
        s_lo = max(0, min(time_bins - 1, int(s_lo)))
        s_hi = max(s_lo, min(time_bins - 1, int(s_hi)))
        peak = s_lo + int(np.argmax(col[s_lo : s_hi + 1]))
    else:
        peak = int(np.argmax(col))
    if floor is None:
        floor = float(np.percentile(log_spec, 40))
    # Half-power style contour between the noise floor and the peak. A fixed offset
    # from the peak stopped at every 1-2 dB dip inside a continuous band, because the
    # peak column is itself an outlier, so boxes covered a fraction of their signal.
    thr = floor + float(thr_frac) * (float(col[peak]) - floor)
    gap_tol = 2
    # Thin CW/hop lines often continue through a weaker stretch that sits below
    # the half-power contour but still above the noise floor. Fat hop boxes keep
    # the short gap so two bursts are not glued into one rectangle.
    # Skirt grow can lift a long hop line from ~10 bins to the high teens.
    # Keep the Round 5 weak-gap bridge for those still-thin bands.
    thin_band = bool(allow_weak_bridge) and (int(f_hi) - int(f_lo) + 1) <= 22
    weak_tol = 36
    weak_thr = float(floor) + 0.25

    def _next_hit(start, step):
        # Original fit looked gap_tol+1 columns ahead. Keep that for fat hops.
        limit = weak_tol if thin_band else (gap_tol + 1)
        for k in range(1, limit + 1):
            j = start + step * k
            if j < 0 or j >= time_bins:
                return None
            if col[j] >= thr:
                if k - 1 <= gap_tol:
                    return j
                gap = col[min(start, j) + 1 : max(start, j)]
                if gap.size and float(np.median(gap)) >= weak_thr:
                    return j
                return None
        return None

    lo = hi = peak
    while True:
        nxt = _next_hit(lo, -1)
        if nxt is None:
            break
        lo = int(nxt)
        while lo > 0 and col[lo - 1] >= thr:
            lo -= 1
    while True:
        nxt = _next_hit(hi, 1)
        if nxt is None:
            break
        hi = int(nxt)
        while hi < time_bins - 1 and col[hi + 1] >= thr:
            hi += 1
    # Max-over-frequency can keep the valley between two Live hops above the
    # half-power contour, so one track grows across both. On a tall band, split
    # only when the median profile shows a deep gap, and keep the run under the
    # current track. Thin long lines stay intact.
    seed_w = 0
    if seed_cols is not None:
        seed_w = abs(int(seed_cols[1]) - int(seed_cols[0]))
    if (
        seed_cols is not None
        and seed_w >= 36
        and (int(f_hi) - int(f_lo) + 1) > 22
        and int(hi) - int(lo) + 1 >= 48
    ):
        med = np.median(log_spec[f_lo : f_hi + 1, lo : hi + 1], axis=0)
        peak_m = float(np.max(med)) if med.size else 0.0
        split_thr = float(floor) + 0.45 * (peak_m - float(floor))
        runs = []
        j = 0
        n_med = int(med.size)
        while j < n_med:
            if float(med[j]) >= split_thr:
                a = j
                while j < n_med and float(med[j]) >= split_thr:
                    j += 1
                if j - a >= 6:
                    runs.append((a, j - 1))
            else:
                j += 1
        if len(runs) >= 2:
            deep = False
            for i in range(len(runs) - 1):
                gap = med[runs[i][1] + 1 : runs[i + 1][0]]
                if gap.size >= 6 and float(np.median(gap)) < weak_thr:
                    deep = True
                    break
            if deep:
                sc = 0.5 * (float(seed_cols[0]) + float(seed_cols[1])) - float(lo)
                pick = min(runs, key=lambda r: abs(0.5 * (r[0] + r[1]) - sc))
                old_lo = int(lo)
                lo = old_lo + int(pick[0])
                hi = old_lo + int(pick[1])
    if hi - lo + 1 > max_cols:
        half = max_cols // 2
        lo = max(0, peak - half)
        hi = min(time_bins - 1, lo + max_cols - 1)
        lo = max(0, hi - max_cols + 1)
    return lo, hi


def _freq_extent_from_time(log_spec, t_lo, t_hi, freq_bins, seed_rows=None, floor=None):
    """Contiguous frequency-row range of the energy inside a time span.

    Time fitting alone left the original proposal height in place, so a hop that
    later occupied only part of that band stayed inside a tall rectangle.
    """
    import numpy as np

    t_lo = max(0, min(log_spec.shape[1] - 1, int(t_lo)))
    t_hi = max(t_lo, min(log_spec.shape[1] - 1, int(t_hi)))
    sub = log_spec[:, t_lo : t_hi + 1]
    # Score frequency on a short window around the hottest column in this track.
    # Median over a still-wide track pulls hop rows down to the noise floor, so
    # the band never shrinks and the later time fit keeps a near-full-width box.
    # A short window also stops one hot pixel from holding a row after the hop left.
    if seed_rows is not None:
        s_lo, s_hi = seed_rows
        s_lo = max(0, min(freq_bins - 1, int(s_lo)))
        s_hi = max(s_lo, min(freq_bins - 1, int(s_hi)))
        peak_t = int(np.argmax(sub[s_lo : s_hi + 1, :].max(axis=0)))
    else:
        s_lo, s_hi = 0, freq_bins - 1
        peak_t = int(np.argmax(sub.max(axis=0)))
    half = max(1, min(6, sub.shape[1] // 8))
    a = max(0, peak_t - half)
    b = min(sub.shape[1], peak_t + half + 1)
    row = np.median(sub[:, a:b], axis=1)
    if seed_rows is not None:
        peak = s_lo + int(np.argmax(row[s_lo : s_hi + 1]))
    else:
        peak = int(np.argmax(row))
    if floor is None:
        floor = float(np.percentile(log_spec, 40))
    thr = floor + 0.45 * (float(row[peak]) - floor)
    lo = hi = peak
    while lo > 0 and row[lo - 1] >= thr:
        lo -= 1
    while hi < freq_bins - 1 and row[hi + 1] >= thr:
        hi += 1
    # Half-power stops at the hop core. Live snaps showed the dark skirt
    # continuing past the box edge, so keep growing while the neighboring
    # row is still above a lower skirt contour, without letting the box
    # grow back into a tall leftover band.
    skirt_thr = floor + 0.28 * (float(row[peak]) - floor)
    max_rows = max(8, int(0.32 * freq_bins))
    while lo > 0 and (hi - lo + 1) < max_rows and row[lo - 1] >= skirt_thr:
        lo -= 1
    while hi < freq_bins - 1 and (hi - lo + 1) < max_rows and row[hi + 1] >= skirt_thr:
        hi += 1
    return lo, hi


def _band_rows_for_bbox(bbox, shape, freq_bins):
    """Waterfall y-range ? log_spec frequency row range (y grows down, freq grows up)."""
    import numpy as np

    h = shape[0]
    y1, y2 = float(bbox[1]), float(bbox[3])
    if y2 < y1:
        y1, y2 = y2, y1
    f_hi = int(np.clip((h - y1) / max(h, 1) * freq_bins, 0, freq_bins - 1))
    f_lo = int(np.clip((h - y2) / max(h, 1) * freq_bins, 0, freq_bins - 1))
    if f_lo > f_hi:
        f_lo, f_hi = f_hi, f_lo
    return f_lo, max(f_lo + 1, f_hi)


def _fit_tracks_to_live_energy(multi_tracker, log_spec, shape, max_width_frac=0.45):
    """Snap each track's time extent onto the energy currently under it.

    Proposals only see the newest slice, so a continuously transmitting signal was
    tracked by a needle-thin box while its trace spanned much of the screen. Fitting
    per frame makes the box enclose the whole visible signal and shrink again when
    the burst ends, without letting history accumulate into a bloated rectangle.
    """
    import numpy as np

    tracks = getattr(multi_tracker, "_tracks", None)
    if not tracks or log_spec is None:
        return 0
    log_spec = np.asarray(log_spec)
    freq_bins, time_bins = log_spec.shape
    if freq_bins < 4 or time_bins < 4:
        return 0
    h, w = shape[:2]
    max_cols = max(4, int(time_bins * float(max_width_frac)))
    pad = max(4.0, 0.008 * w)
    # One subsampled percentile for the whole frame: recomputing it per track cost
    # ~1ms each and dominated the box stage once several tracks were alive.
    floor = float(np.percentile(log_spec[::3, ::3], 40))
    n = 0
    for track in tracks:
        bbox = track["bbox"]
        # Only fit boxes still fully on screen; a trace leaving the left edge must
        # keep scrolling out instead of being re-fitted to what remains visible.
        if float(bbox[0]) < 0.0 or float(bbox[2]) > float(w):
            continue
        f_lo, f_hi = _band_rows_for_bbox(bbox, shape, freq_bins)
        # Seed the peak search inside the track's own box so the fit extends the
        # burst being followed rather than teleporting to the loudest one in the band.
        s_lo = int(float(bbox[0]) / max(w, 1) * time_bins)
        s_hi = int(float(bbox[2]) / max(w, 1) * time_bins)
        lo, hi = _time_extent_from_band(
            log_spec, f_lo, f_hi, time_bins, max_cols, seed_cols=(s_lo, s_hi), floor=floor
        )
        x1 = max(0.0, lo / float(time_bins) * w - pad)
        x2 = min(float(w), (hi + 1) / float(time_bins) * w + pad)
        if x2 - x1 < 2.0:
            continue
        # Require the fit to still cover the tracked box; otherwise it found a
        # different burst and following it would drop the current signal.
        if min(x2, float(bbox[2])) - max(x1, float(bbox[0])) <= 0.0:
            continue
        bbox[0] = x1
        bbox[2] = x2
        # Frequency was never refit, so a box kept the first proposal height even
        # after the visible hop shrank to a thinner band.
        t_lo = int(max(0, min(time_bins - 1, round(float(bbox[0]) / max(w, 1) * time_bins))))
        t_hi = int(max(t_lo, min(time_bins - 1, round(float(bbox[2]) / max(w, 1) * time_bins))))
        sf_lo, sf_hi = _band_rows_for_bbox(bbox, shape, freq_bins)
        rf_lo, rf_hi = _freq_extent_from_time(
            log_spec, t_lo, t_hi, freq_bins, seed_rows=(sf_lo, sf_hi), floor=floor
        )
        pad_y = max(4.0, 0.012 * h)
        y1 = max(0.0, h - (rf_hi + 1) / float(freq_bins) * h - pad_y)
        y2 = min(float(h), h - rf_lo / float(freq_bins) * h + pad_y)
        if y2 - y1 >= 2.0 and min(y2, float(bbox[3])) - max(y1, float(bbox[1])) > 0.0:
            bbox[1] = y1
            bbox[3] = y2
            f_lo, f_hi = _band_rows_for_bbox(bbox, shape, freq_bins)
            s_lo = int(float(bbox[0]) / max(w, 1) * time_bins)
            s_hi = int(float(bbox[2]) / max(w, 1) * time_bins)
            lo, hi = _time_extent_from_band(
                log_spec, f_lo, f_hi, time_bins, max_cols, seed_cols=(s_lo, s_hi), floor=floor
            )
            x1 = max(0.0, lo / float(time_bins) * w - pad)
            x2 = min(float(w), (hi + 1) / float(time_bins) * w + pad)
            if x2 - x1 >= 2.0 and min(x2, float(bbox[2])) - max(x1, float(bbox[0])) > 0.0:
                bbox[0] = x1
                bbox[2] = x2
        # Leftover Live wide tracks were thin bands around 6.7 dB. Keep strong
        # long lines intact, but refit a wide low-SNR box without the weak-gap
        # bridge so noise columns cannot hold it near the 0.85 cap.
        wfrac = (float(bbox[2]) - float(bbox[0])) / max(float(w), 1.0)
        if wfrac > 0.40:
            from graphic.RawDataProcessor import bbox_snr_db

            try:
                snr = float(
                    bbox_snr_db(
                        None,
                        tuple(int(round(v)) for v in bbox),
                        shape,
                        log_spec=log_spec,
                        log_spec_freq_time=True,
                    )
                )
            except Exception:
                snr = 99.0
            f_lo, f_hi = _band_rows_for_bbox(bbox, shape, freq_bins)
            thin_wide = (int(f_hi) - int(f_lo) + 1) <= 22
            # Offline long lines sit near 16 dB and still need the weak-gap
            # bridge. Live 0.45-wide thin boxes in this set measured 8-12 dB.
            if snr < 8.0 or (thin_wide and snr < 12.0):
                s_lo = int(float(bbox[0]) / max(w, 1) * time_bins)
                s_hi = int(float(bbox[2]) / max(w, 1) * time_bins)
                lo, hi = _time_extent_from_band(
                    log_spec,
                    f_lo,
                    f_hi,
                    time_bins,
                    max_cols,
                    seed_cols=(s_lo, s_hi),
                    floor=floor,
                    allow_weak_bridge=False,
                    thr_frac=0.65,
                )
                x1 = max(0.0, lo / float(time_bins) * w - pad)
                x2 = min(float(w), (hi + 1) / float(time_bins) * w + pad)
                if x2 - x1 >= 2.0 and min(x2, float(bbox[2])) - max(x1, float(bbox[0])) > 0.0:
                    bbox[0] = x1
                    bbox[2] = x2
        n += 1
    return n


def _refine_domain_boxes_to_live(
    raw_boxes,
    log_spec,
    shape,
    min_snr_db=4.0,
    max_width_frac=0.45,
):
    """Keep the domain proposal's frequency band; take the time extent from live energy.

    The rolling waterfall shows ~1ms of IQ while the training-domain snapshot covers
    ~100ms, so a domain box's x-range cannot be projected onto the live frame. The
    old behaviour parked a fixed-width box on the right edge, which floated off the
    signal and coasted over noise. Here the band is re-measured against the live
    spectrogram so the box hugs whatever is actually on screen, and bands with no
    live energy are dropped instead of becoming ghost tracks.
    """
    import numpy as np

    if not raw_boxes or log_spec is None:
        return [], 0

    from graphic.RawDataProcessor import bbox_snr_db

    log_spec = np.asarray(log_spec)
    freq_bins, time_bins = log_spec.shape
    if freq_bins < 4 or time_bins < 4:
        return [], 0

    h, w = shape[:2]
    out = []
    dropped = 0
    max_cols = max(4, int(time_bins * float(max_width_frac)))

    for box in _merge_freq_overlapping(raw_boxes, shape):
        y1, y2 = float(box[1]), float(box[3])
        if y2 < y1:
            y1, y2 = y2, y1
        f_lo, f_hi = _band_rows_for_bbox(box, shape, freq_bins)
        lo, hi = _time_extent_from_band(log_spec, f_lo, f_hi, time_bins, max_cols)

        x1 = lo / float(time_bins) * w
        x2 = (hi + 1) / float(time_bins) * w
        pad = max(6.0, 0.012 * w)
        x1 = max(0.0, x1 - pad)
        x2 = min(float(w), x2 + pad)
        cand = _ensure_min_display_bbox(
            (x1, y1, x2, y2), shape, min_w_frac=0.06, min_h_frac=0.08
        )
        try:
            snr = float(
                bbox_snr_db(
                    None,
                    tuple(int(round(v)) for v in cand),
                    shape,
                    log_spec=log_spec,
                    log_spec_freq_time=True,
                )
            )
        except Exception:
            snr = 0.0
        if snr < float(min_snr_db):
            dropped += 1
            continue
        out.append(cand)
    return out, dropped


def render_detection_spectrogram_snap(bgr_frame, label, prob, track_id):
    """Full-width spectrogram snapshot with title bar (entire time axis preserved)."""
    import cv2
    import numpy as np

    h, w = bgr_frame.shape[:2]
    bar_h = 28
    canvas = np.zeros((h + bar_h, w, 3), dtype=np.uint8)
    canvas[:] = (17, 17, 23)
    canvas[bar_h:, :] = bgr_frame
    title = "%s  %.0f%%  #%d" % (label or "?", prob, track_id)
    cv2.putText(
        canvas, title, (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (126, 231, 135), 1, cv2.LINE_AA,
    )
    return canvas


def emit_detection_sigimg(display, detections, jpeg_quality=70):
    """Emit SIGIMG JSON with best-confidence full-width spectrogram."""
    if not detections:
        return
    best = max(detections, key=lambda d: (d.get("prob", 0.0), d.get("track_id", 0)))
    label = best.get("label", "")
    prob = float(best.get("prob", 0.0))
    if not label or prob <= 0.0:
        return
    import cv2

    snap = render_detection_spectrogram_snap(
        display,
        label,
        prob,
        int(best.get("track_id", 0)),
    )
    ok, enc = cv2.imencode(".jpg", snap, [int(cv2.IMWRITE_JPEG_QUALITY), int(jpeg_quality)])
    if not ok:
        return
    payload = {
        "label": label,
        "prob": prob,
        "track_id": int(best.get("track_id", 0)),
        "ts": int(time.time()),
        "jpeg": base64.b64encode(enc.tobytes()).decode("ascii"),
    }
    emit("SIGIMG", json.dumps(payload, separators=(",", ":")))


def _class_id_for_label(classifier, label):
    names = getattr(classifier, "cfg", {}).get("class_names", {})
    if isinstance(names, dict):
        for name, idx in names.items():
            if name == label or name.replace("-", " ") == label.replace("-", " "):
                return int(idx)
    return 0


def _draw_tracked_boxes(
    out,
    classifier,
    tracked,
    conf_threshold,
    identity_by_id,
    log_spec=None,
    min_bbox_snr=5.0,
    energy_db=0.0,
    snr_min_db=3.5,
    coast_snr=3.0,
    draw_ghost=True,
    box_backend="energy_track",
):
    """Draw Box-track overlays; labels from Identity; unlabeled coast boxes when alive.

    Visibility follows X410 official style (amber + opaque chip), but never paint
    boxes over noise: SNR below coast gate skips draw entirely (no ghost FP).
    """
    import cv2
    from utils.TwoStagesDetector import annotate_signal_bbox
    from graphic.RawDataProcessor import bbox_signal_db as bbox_snr_db

    detections = []
    img_shape = out.shape
    img_h, img_w = img_shape[:2]
    edge = 6
    snr_kw = dict(log_spec=log_spec, log_spec_freq_time=log_spec is not None)
    # Label needs stronger SNR than mere presence.
    label_snr = max(5.5, float(snr_min_db), float(min_bbox_snr) * 0.85)
    if energy_db > 8.0:
        label_snr = max(label_snr, energy_db * 0.30)
    # Hard draw gate: below this = no box (fixes coast-over-noise false positives).
    # Must stay above the ~4-6 dB a pure-noise box measures on this pipeline.
    draw_snr = max(5.5, float(coast_snr))
    backend_tag = str(box_backend or "energy_track")
    amber = (0, 220, 255)
    line_width = max(2, img_w // 480)

    for core_bbox, track_id in tracked:
        # SNR on core (unpadded) so display expand does not dilute the gate.
        core = tuple(map(int, core_bbox))
        x1c, y1c, x2c, y2c = core
        if x2c <= edge or x1c >= img_w - edge:
            continue
        snr = (
            bbox_snr_db(None, core, img_shape, **snr_kw)
            if log_spec is not None
            else 999.0
        )
        # No energy under the box ?? do not draw (and do not leak sticky Identity).
        if snr < draw_snr:
            continue

        bbox = _ensure_min_display_bbox(
            _expand_display_bbox(core, img_shape),
            img_shape,
            min_w_frac=0.10,
            min_h_frac=0.08,
        )
        x1, y1, x2, y2 = map(int, bbox)
        info = identity_by_id.get(int(track_id), {}) if identity_by_id else {}
        prob = float(info.get("prob", 0.0) or 0.0)
        label = str(info.get("label", "") or "")
        bbox_list = list(map(int, bbox))
        base = {
            "track_id": int(track_id),
            "bbox": bbox_list,
            "bbox_track": bbox_list,
            "stage1": backend_tag,
            "backend": backend_tag,
            "live_snr_db": round(float(snr), 1),
        }
        if info.get("bbox_recog"):
            base["bbox_recog"] = list(map(int, info["bbox_recog"]))
        if info.get("identity_source"):
            base["identity_source"] = info["identity_source"]

        if prob >= conf_threshold and label and snr >= label_snr:
            cid = _class_id_for_label(classifier, label) if classifier is not None else 0
            out = annotate_signal_bbox(
                out,
                bbox,
                label,
                class_id=cid,
                probability=prob,
                style="official",
                label_slot=track_id % 4,
            )
            base.update(
                {
                    "label": label,
                    "prob": round(prob, 1),
                    "source": "identity",
                    "stage1": info.get("stage1") or backend_tag,
                    "backend": info.get("backend") or backend_tag,
                }
            )
            detections.append(base)
        elif draw_ghost:
            # Coast only while energy is still under the box; never show stale Identity %.
            cv2.rectangle(out, (x1, y1), (x2, y2), amber, line_width, cv2.LINE_AA)
            chip = "track #%d" % track_id
            font = cv2.FONT_HERSHEY_SIMPLEX
            font_scale = max(0.48, min(0.70, img_w / 1500.0))
            t_thick = max(1, int(round(font_scale * 1.5)))
            (tw, th), bl = cv2.getTextSize(chip, font, font_scale, t_thick)
            pad_x, pad_y = max(5, th // 3), max(3, th // 5)
            chip_w = tw + 2 * pad_x
            chip_h = th + bl + 2 * pad_y
            chip_x1 = max(0, min(x1, img_w - chip_w - 1))
            chip_y2 = y1 - 3
            chip_y1 = chip_y2 - chip_h
            if chip_y1 < 0:
                chip_y1 = max(0, min(y1 + 2, img_h - chip_h - 1))
                chip_y2 = chip_y1 + chip_h
            cv2.rectangle(out, (chip_x1, chip_y1), (chip_x1 + chip_w, chip_y2), (0, 0, 0), -1)
            cv2.rectangle(
                out, (chip_x1, chip_y1), (chip_x1 + chip_w, chip_y2), amber, 1, cv2.LINE_AA
            )
            cv2.putText(
                out,
                chip,
                (chip_x1 + pad_x, chip_y2 - pad_y - bl),
                font,
                font_scale,
                (255, 255, 255),
                t_thick,
                cv2.LINE_AA,
            )
            base.update(
                {
                    "label": "",
                    "prob": 0.0,
                    "source": "coast",
                }
            )
            detections.append(base)
    return out, detections


def _apply_roi_mask_with_track_guard(
    log_spec,
    roi_right_frac,
    img_w,
    hint_bboxes,
):
    """Floor left columns for new-burst detect, but keep columns under active tracks."""
    import numpy as np

    det_log = np.array(log_spec, copy=True)
    t_bins = det_log.shape[1]
    cut = max(0, t_bins - max(8, int(t_bins * float(roi_right_frac))))
    if cut <= 0:
        return det_log, float(roi_right_frac)

    floor = float(np.percentile(det_log[:, cut:], 20)) if cut < t_bins else float(det_log.min())
    protect = np.zeros(t_bins, dtype=bool)
    # Protect time bins covered by existing track bboxes (plus small pad).
    for hb in (hint_bboxes or {}).values():
        x1, _, x2, _ = hb
        t0 = int(max(0, min(t_bins - 1, (float(x1) / max(float(img_w), 1.0)) * t_bins - 2)))
        t1 = int(max(0, min(t_bins, (float(x2) / max(float(img_w), 1.0)) * t_bins + 3)))
        if t1 > t0:
            protect[t0:t1] = True
    for t in range(cut):
        if not protect[t]:
            det_log[:, t] = floor
    return det_log, max(float(roi_right_frac), 0.55)


def _snr_prune_tracks(multi_tracker, log_spec, frame_shape, min_snr_db, coast_snr):
    """Aggressive noise prune: weak SNR burns miss budget quickly; dead SNR kills track."""
    if not hasattr(multi_tracker, "prune_by_snr") or log_spec is None:
        return 0
    from graphic.RawDataProcessor import bbox_signal_db as bbox_snr_db

    # Noise boxes measure ~4-6 dB, so the old 1.5 dB kill floor never fired and
    # ghosts survived on pure noise until they scrolled off screen.
    kill_snr = max(5.0, float(coast_snr) - 1.0)
    gate = max(float(min_snr_db), float(coast_snr))
    # Soft coast prune first
    dropped = multi_tracker.prune_by_snr(
        log_spec,
        frame_shape,
        min_snr_db=gate,
        miss_penalty=2,
        weak_before_extra=1,
    )
    # Hard kill: tracks sitting on noise (SNR << coast) die immediately
    if getattr(multi_tracker, "_tracks", None):
        snr_kw = dict(log_spec=log_spec, log_spec_freq_time=True)
        kept = []
        for track in multi_tracker._tracks:
            bbox = tuple(int(round(v)) for v in track["bbox"])
            try:
                snr = float(bbox_snr_db(None, bbox, frame_shape, **snr_kw))
            except Exception:
                snr = 0.0
            if snr < kill_snr:
                dropped += 1
                continue
            kept.append(track)
        multi_tracker._tracks = kept
    return dropped


def _drop_guard_edge_tracks(multi_tracker, log_spec, shape):
    """Kill tracks whose centre sits in the DC/Nyquist guard band."""
    import numpy as np

    tracks = getattr(multi_tracker, "_tracks", None)
    if not tracks or log_spec is None:
        return 0
    from graphic.RawDataProcessor import spectrum_guard_bins

    freq_bins = int(np.asarray(log_spec).shape[0])
    h = int(shape[0])
    guard = int(spectrum_guard_bins(freq_bins))
    edge_px = max(4.0, float(h) * float(guard) / max(float(freq_bins), 1.0))
    kept = []
    dropped = 0
    for track in tracks:
        bbox = track.get("bbox") or (0, 0, 0, 0)
        y1 = float(bbox[1])
        y2 = float(bbox[3])
        cy = 0.5 * (y1 + y2)
        if cy <= edge_px or cy >= float(h) - edge_px:
            dropped += 1
            continue
        kept.append(track)
    multi_tracker._tracks = kept
    return dropped


def _finalize_tracks(multi_tracker, log_spec, shape, snr_min_db, keep_snr, max_width_frac):
    """Fit boxes to live energy, collapse duplicates, then prune by SNR.

    Order matters: fitting can make two tracks land on the same signal, so the merge
    runs after it, and the SNR gate runs last so it judges the box that will be drawn.
    """
    if getattr(multi_tracker, "snapshot", False):
        return
    _fit_tracks_to_live_energy(multi_tracker, log_spec, shape, max_width_frac)
    if hasattr(multi_tracker, "merge_overlapping"):
        if multi_tracker.merge_overlapping(shape[1], shape[0]):
            # A merged box is the union of its parts, so re-fit to trim it back to
            # the energy that is actually there.
            _fit_tracks_to_live_energy(multi_tracker, log_spec, shape, max_width_frac)
    _drop_guard_edge_tracks(multi_tracker, log_spec, shape)
    _snr_prune_tracks(multi_tracker, log_spec, shape, snr_min_db, keep_snr)


def overlay_box_track(
    frame,
    spectrogram,
    scroll_cols,
    multi_tracker,
    frame_idx,
    box_every,
    energy_min_db,
    bbox_percentile,
    snr_min_db,
    identity_by_id,
    classifier,
    conf_threshold,
    detect_full_span=False,
    tail_fraction=0.55,
    max_width_frac=0.55,
    max_area_frac=0.40,
    roi_right_frac=0.75,
    full_span_every=0,
    hard_drop_unmatched=False,
    coast_snr=3.5,
    detector=None,
    box_source="energy",
    yolo_box_every=0,
    domain_raw=None,
    domain_tag="",
    domain_fresh=False,
    smooth_display=False,
    iq_path=None,
    stream=None,
    fs=100e6,
    recog_duration=0.1,
    recog_nfft=1024,
    recog_out_w=640,
    recog_out_h=480,
    live_t0=0.0,
    live_t1=0.0,
    log_spec=None,
    energy_db=None,
    box_min_snr=8.0,
):
    """Box track with coast/expire dual policy.

    box_source:
      energy ?? classic energy proposals (default)
      yolo   ?? RF-Vision-style: training-domain IQ snapshot + Stage1 YOLO ?? live
      hybrid ?? domain YOLO first; fall back to energy if no YOLO boxes

    Domain YOLO/energy proposals must arrive via domain_raw (from DomainProposalWorker).
    This function never runs IQ render / YOLO on the display thread.
    smooth_display forces the energy path (no domain apply).

    Coast: unmatched tracks scroll-predict up to max_miss; draw gray/cyan coast boxes.
    Expire: left-edge prune, low global energy reset, miss>max_miss, sustained weak SNR.
    """
    import cv2
    import numpy as np
    from graphic.RawDataProcessor import rf_energy_db, display_snr_threshold, spectrogram_log_spec

    source = (box_source or "energy").strip().lower()
    if source not in ("energy", "yolo", "hybrid"):
        source = "energy"
    if smooth_display:
        source = "energy"
    # Energy proposal interval (domain is async / independent)
    prop_every = max(int(box_every), 1)
    # Keep yolo_box_every only for logging / caller cadence (display never sync-domain)
    _ = yolo_box_every

    out = frame.copy()
    run_detect = frame_idx % prop_every == 0
    # log_spec / energy are computed once per frame by the caller; recomputing them
    # here (log10 + percentile over the whole spectrogram) used to cost ~3ms/frame.
    if log_spec is None:
        log_spec = spectrogram_log_spec(spectrogram)
    if energy_db is None:
        energy_db = rf_energy_db(spectrogram, log_spec=log_spec, log_spec_freq_time=True)
    energy = float(energy_db)
    min_bbox_snr = max(display_snr_threshold(energy, energy_min_db), snr_min_db)
    # Birth gate for proposals/new tracks. Measured noise-box SNR is ~4-6 dB here, so
    # the old 3.5 dB proposal gate admitted pure noise and the tracker then kept it
    # alive by re-matching it every frame. Survival uses the lower coast_snr.
    birth_snr = max(float(box_min_snr), float(snr_min_db))
    keep_snr = min(birth_snr, max(float(coast_snr), 2.5))
    box_backend = "energy_track"

    if not hasattr(overlay_box_track, "_hint_bboxes"):
        overlay_box_track._hint_bboxes = {}

    use_full = bool(detect_full_span)
    if (
        not use_full
        and full_span_every
        and int(full_span_every) > 0
        and frame_idx > 0
        and (frame_idx % int(full_span_every) == 0)
    ):
        use_full = True

    has_tracks = bool(getattr(multi_tracker, "_tracks", None))
    use_domain = source in ("yolo", "hybrid")
    cached_domain = list(domain_raw or [])
    cached_tag = str(domain_tag or "")
    apply_domain_now = bool(domain_fresh) and bool(cached_domain) and use_domain

    def _energy_detect_path(hint, allow_fb):
        """Existing energy proposal + optional unmasked retry."""
        det_log = log_spec
        det_tail = float(tail_fraction)
        if (
            not use_full
            and log_spec is not None
            and roi_right_frac
            and float(roi_right_frac) < 0.99
        ):
            det_log, det_tail = _apply_roi_mask_with_track_guard(
                log_spec,
                float(roi_right_frac),
                frame.shape[1],
                overlay_box_track._hint_bboxes,
            )
            det_tail = max(float(tail_fraction), float(det_tail))

        tracked_e, raw_e = _track_bboxes(
            spectrogram,
            det_log,
            frame.shape,
            scroll_cols,
            multi_tracker,
            min_snr_db=birth_snr,
            full_span=use_full,
            hint_bbox=hint,
            percentile=bbox_percentile,
            tail_fraction=det_tail,
            max_width_frac=max_width_frac,
            max_area_frac=max_area_frac,
            allow_full_span_fallback=allow_fb,
        )
        if not raw_e and allow_fb and log_spec is not None:
            from utils.TwoStagesDetector import detect_official_tracked_bboxes

            retry = detect_official_tracked_bboxes(
                spectrogram,
                frame.shape,
                scroll_cols=scroll_cols,
                min_snr_db=birth_snr,
                full_span=False,
                hint_bbox=hint,
                percentile=bbox_percentile,
                log_spec=log_spec,
                tail_fraction=max(float(tail_fraction), 0.65),
                max_width_frac=max_width_frac,
                max_area_frac=max_area_frac,
                allow_full_span_fallback=True,
            )
            if retry:
                time_bins = spectrogram.shape[0]
                h, w = frame.shape[:2]
                if not getattr(multi_tracker, "snapshot", False):
                    prev_scroll = multi_tracker.scroll_cols
                    multi_tracker.scroll_cols = 0
                    tracked_e = multi_tracker.update(retry, time_bins, w, h)
                    multi_tracker.scroll_cols = prev_scroll
                    raw_e = retry
                else:
                    tracked_e = [(box, idx + 1) for idx, box in enumerate(retry)]
                    raw_e = retry
        return tracked_e, raw_e

    if energy < energy_min_db:
        # Quiet waterfall: kill all coasting ghosts (was 0.5*min ?? FP boxes lingered).
        multi_tracker.reset()
        tracked = []
        overlay_box_track._hint_bboxes = {}
        if identity_by_id:
            identity_by_id.clear()
        box_backend = "yolo_track" if source == "yolo" else (
            "hybrid_track" if source == "hybrid" else "energy_track"
        )
    elif apply_domain_now and energy >= energy_min_db:
        # Fresh async domain result: trust its frequency band, re-measure the time
        # extent against the live spectrogram, drop bands with no live energy.
        grown, n_dropped = _refine_domain_boxes_to_live(
            cached_domain,
            log_spec,
            frame.shape,
            min_snr_db=birth_snr,
            max_width_frac=float(max_width_frac),
        )
        overlay_box_track._domain_dropped = int(n_dropped)
        if not grown:
            # Every domain band was noise on screen: fall back to live energy.
            tracked, raw_boxes = _energy_detect_path(None, bool(has_tracks))
            box_backend = "energy_track"
        else:
            tracked, raw_boxes = _apply_tracker_raw(
                multi_tracker, grown, spectrogram, frame.shape
            )
            box_backend = cached_tag or "domain_energy"
        if (
            hard_drop_unmatched
            and not raw_boxes
            and hasattr(multi_tracker, "drop_unmatched")
        ):
            multi_tracker.drop_unmatched()
        _finalize_tracks(
            multi_tracker,
            log_spec,
            frame.shape,
            snr_min_db,
            keep_snr,
            max_width_frac,
        )
        if hasattr(multi_tracker, "_output") and not getattr(multi_tracker, "snapshot", False):
            tracked = multi_tracker._output(frame.shape[1], frame.shape[0])
        overlay_box_track._hint_bboxes = {track_id: bbox for bbox, track_id in tracked}
    elif run_detect:
        hint = None
        prev_hints = overlay_box_track._hint_bboxes
        if prev_hints:
            shift = -scroll_cols / max(spectrogram.shape[0], 1) * frame.shape[1]
            shifted = {}
            for tid, hb in prev_hints.items():
                shifted[tid] = (hb[0] + shift, hb[1], hb[2] + shift, hb[3])
            overlay_box_track._hint_bboxes = shifted
            if shifted:
                hint = shifted[min(shifted.keys())]

        allow_fb = bool(has_tracks or overlay_box_track._hint_bboxes)
        tracked = []
        raw_boxes = []

        if use_domain and source == "yolo" and energy >= energy_min_db and cached_domain:
            # YOLO-only: keep feeding last domain bands, re-measured against live energy
            grown, n_dropped = _refine_domain_boxes_to_live(
                cached_domain,
                log_spec,
                frame.shape,
                min_snr_db=birth_snr,
                max_width_frac=float(max_width_frac),
            )
            overlay_box_track._domain_dropped = int(n_dropped)
            tracked, raw_boxes = _apply_tracker_raw(
                multi_tracker, grown, spectrogram, frame.shape
            )
            box_backend = cached_tag or "domain_energy"
        elif use_domain and source == "hybrid":
            # Hybrid geometry: energy between domain hits (stale domain is thin /
            # right-parked and was hiding live bursts ?? match X410 live path).
            tracked, raw_boxes = _energy_detect_path(hint, allow_fb)
            box_backend = "energy_track"
        elif use_domain:
            # yolo-only: no cache yet ?? coast via empty update / predict
            tracked, raw_boxes = _apply_tracker_raw(
                multi_tracker, [], spectrogram, frame.shape
            )
            box_backend = "yolo_track"
        else:
            tracked, raw_boxes = _energy_detect_path(hint, allow_fb)
            box_backend = "energy_track"

        if (
            hard_drop_unmatched
            and not raw_boxes
            and hasattr(multi_tracker, "drop_unmatched")
        ):
            multi_tracker.drop_unmatched()
        _finalize_tracks(
            multi_tracker,
            log_spec,
            frame.shape,
            snr_min_db,
            keep_snr,
            max_width_frac,
        )
        if hasattr(multi_tracker, "_output") and not getattr(multi_tracker, "snapshot", False):
            tracked = multi_tracker._output(frame.shape[1], frame.shape[0])
        overlay_box_track._hint_bboxes = {track_id: bbox for bbox, track_id in tracked}
    else:
        tracked = _predict_tracked(multi_tracker, spectrogram, frame.shape)
        if source == "yolo":
            box_backend = "yolo_track"
        elif source == "hybrid":
            box_backend = "hybrid_track"
        else:
            box_backend = "energy_track"
        _finalize_tracks(
            multi_tracker,
            log_spec,
            frame.shape,
            snr_min_db,
            keep_snr,
            max_width_frac,
        )
        if hasattr(multi_tracker, "_output"):
            tracked = multi_tracker._output(frame.shape[1], frame.shape[0])
        overlay_box_track._hint_bboxes = {track_id: bbox for bbox, track_id in tracked}

    out, detections = _draw_tracked_boxes(
        out,
        classifier,
        tracked,
        conf_threshold,
        identity_by_id,
        log_spec=log_spec,
        min_bbox_snr=min_bbox_snr,
        energy_db=energy,
        snr_min_db=snr_min_db,
        coast_snr=keep_snr,
        draw_ghost=True,
        box_backend=box_backend,
    )

    if not detections:
        if energy >= energy_min_db * 0.5:
            cv2.putText(
                out,
                "scanning (%d region(s)) E=%.1fdB [%s]" % (len(tracked), energy, source),
                (10, 28),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (190, 190, 190),
                2,
                cv2.LINE_AA,
            )
        else:
            cv2.putText(
                out,
                "scanning (E=%.1fdB)" % energy,
                (10, 28),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (190, 190, 190),
                2,
                cv2.LINE_AA,
            )
    return out, detections, tracked, energy, box_backend


# Legacy name kept for imports; Box track is now overlay_box_track.
def annotate_official(*args, **kwargs):
    """DEPRECATED alias ?? prefer overlay_box_track (no rolling-crop Identity)."""
    # Best-effort shim if old callers pass the old signature.
    frame = kwargs.get("frame", args[0] if args else None)
    if frame is None:
        return None, []
    return frame.copy(), []


def annotate_yolo_resnet(*_args, **_kwargs):
    """DEPRECATED: rolling-frame YOLO is not the primary detect path.

    Three-track uses energy+scroll Box track + snapshot Identity. This stub
    remains so older imports do not break.
    """
    emit(
        "LOG",
        "WARNING: annotate_yolo_resnet (rolling YOLO) is demoted; use three_track",
    )
    frame = _kwargs.get("frame")
    if frame is None and _args:
        frame = _args[0]
    if frame is None:
        return None, []
    return frame.copy(), []


# Back-compat alias used by older call sites / docs (demoted).
annotate_two_stage_official = annotate_yolo_resnet


def _load_stage1_detector(det_weight, conf_thres=0.35, iou_thres=0.45, device="cpu"):
    """Load YOLO using Spectrum RFUAV_stage1.pt via Spectrum Stage1Detector."""
    import sys

    spectrum_py = SPECTRUM_ROOT
    if spectrum_py not in sys.path:
        sys.path.insert(0, spectrum_py)
    from rfuav_two_stage import Stage1Detector

    det = Stage1Detector(
        weight_path=det_weight,
        conf_thres=float(conf_thres),
        iou_thres=float(iou_thres),
        device=device,
    )
    emit("LOG", "stage1 backend: %s" % det.backend)
    emit("LOG", "detector weight: %s" % det_weight)
    if det.backend == "energy":
        emit(
            "LOG",
            "WARNING: YOLO failed to load; falling back to energy bbox + ResNet "
            "(not the intended primary path)",
        )
    return det


def _yolo_boxes_from_detector(detector, frame):
    """Return [(bbox, track_id), ...] from Stage1Detector; empty if none."""
    boxes = detector.detect(frame)
    return [(tuple(map(float, b.xyxy)), i + 1) for i, b in enumerate(boxes)]


def _live_time_window(stream, fs):
    """Visible IQ time span [t0, t1] for current rolling/snapshot waterfall."""
    cursor = int(getattr(stream, "_small_cursor", 0))
    filled = int(getattr(stream, "_filled", 0)) or int(getattr(stream, "history", 1))
    fft_size = int(getattr(stream, "fft_size", 256))
    t1 = (cursor * fft_size) / float(fs)
    t0 = max(0.0, ((cursor - filled) * fft_size) / float(fs))
    return t0, t1


def _submit_recog_from_stream(
    recog_worker,
    iq_path,
    stream,
    fs,
    duration_s,
    snap_id,
    last_key=None,
    track_hints=None,
    live_t0=0.0,
    live_t1=0.0,
    live_w=0,
    live_h=0,
):
    """Slice ~duration_s IQ for Identity snapshot (+ optional Box-track hints).

    Prefer an IQ window centered on the best track's absolute time (or the live
    mid-point) so map_live_bbox_to_recog overlaps the snapshot. Fall back to a
    cursor-ended window, and only then to file-start look-ahead.

    Returns (submitted: bool, window_key: tuple|None).
    """
    from rfuav_snapshot_recog import read_iq_window, iq_file_num_samples

    cursor = int(getattr(stream, "_small_cursor", 0))
    fft_size = int(getattr(stream, "fft_size", 256))
    want = max(int(fs * float(duration_s)), 1024)
    n_total = iq_file_num_samples(iq_path)
    if n_total < 1024:
        return False, last_key

    cursor_samples = max(0, cursor * fft_size)
    duration_s = max(1e-3, float(duration_s))
    live_t0 = float(live_t0 or 0.0)
    live_t1 = float(live_t1 or 0.0)
    live_w = int(live_w or 0)
    live_span = max(0.0, live_t1 - live_t0)

    # When the rolling display only covers a few ms but Identity needs ~0.1s,
    # prefer a trailing IQ window ending at the playback cursor (RF-Vision dwell).
    # Fall back to look-ahead from t=0 until enough IQ has been consumed.
    hints = list(track_hints or [])
    if cursor_samples >= want:
        sample_end = min(n_total, cursor_samples)
        sample_start = max(0, sample_end - want)
        sample_end = min(n_total, sample_start + want)
        key = (sample_start, sample_end)
        # Same IQ window == same ResNet answer. Re-binding cached labels to the
        # current tracks is free; re-inferring costs seconds of CPU.
        if last_key is not None and key == last_key:
            return False, last_key
        iq = read_iq_window(iq_path, sample_start, sample_end - sample_start)
        ok = recog_worker.submit_iq(
            iq,
            sample_start,
            sample_end,
            snap_id=snap_id,
            track_hints=hints,
            live_t0=live_t0,
            live_t1=live_t1,
            live_w=live_w,
            live_h=int(live_h or 0),
        )
        return ok, (key if ok else last_key)

    target_t = None
    if hints and live_t1 > live_t0 and live_w > 1:
        # Best track: prefer non-full-span, then largest height (freq extent / SNR proxy)
        def _hint_score(h):
            bbox = h.get("bbox") or [0, 0, 0, 0]
            x1, y1, x2, y2 = [float(v) for v in bbox]
            width = max(1.0, x2 - x1)
            height = max(1.0, y2 - y1)
            full_pen = 10.0 if width / live_w > 0.85 else 0.0
            return (full_pen, -height, width)

        best = min(hints, key=_hint_score)
        bx = best.get("bbox") or [0, 0, live_w, 0]
        x1, _, x2, _ = [float(v) for v in bx]
        target_t = live_t0 + ((0.5 * (x1 + x2)) / live_w) * (live_t1 - live_t0)
    elif live_t1 > live_t0 and live_span >= 0.5 * duration_s:
        target_t = 0.5 * (live_t0 + live_t1)

    if target_t is not None:
        # Center ~duration_s on target; nudge to keep overlap with live window.
        half = 0.5 * duration_s
        t0 = target_t - half
        t1 = target_t + half
        if live_t1 > live_t0:
            # Ensure at least 50% of live span (or full live if shorter) overlaps IQ.
            overlap = min(t1, live_t1) - max(t0, live_t0)
            need = min(live_t1 - live_t0, duration_s) * 0.5
            if overlap < need:
                # Shift window toward live center
                live_mid = 0.5 * (live_t0 + live_t1)
                t0 = live_mid - half
                t1 = live_mid + half
        sample_start = int(max(0.0, t0) * fs)
        sample_end = sample_start + want
        if sample_end > n_total:
            sample_end = n_total
            sample_start = max(0, sample_end - want)
        sample_start = max(0, min(sample_start, max(0, n_total - want)))
        sample_end = min(n_total, sample_start + want)
    else:
        # Look-ahead: first full RFUAV window from start of file
        sample_start = 0
        sample_end = min(n_total, want)

    if sample_end - sample_start < max(1024, want // 4):
        return False, last_key

    key = (sample_start, sample_end)
    if last_key is not None and key == last_key:
        return False, last_key
    iq = read_iq_window(iq_path, sample_start, sample_end - sample_start)
    ok = recog_worker.submit_iq(
        iq,
        sample_start,
        sample_end,
        snap_id=snap_id,
        track_hints=hints,
        live_t0=live_t0,
        live_t1=live_t1,
        live_w=live_w,
        live_h=int(live_h or 0),
    )
    return ok, (key if ok else last_key)


def _emit_detect_payload(detections, energy, mode, extra=None):
    """Emit DETECT JSON with three-track fields."""
    if not detections:
        return
    payload = {
        "count": len(detections),
        "detections": detections,
        "energy_db": round(float(energy), 1),
        "mode": mode,
    }
    # Promote stage1/source/backend from first det if uniform
    stages = {d.get("stage1") for d in detections if d.get("stage1")}
    sources = {d.get("source") for d in detections if d.get("source")}
    backends = {d.get("backend") for d in detections if d.get("backend")}
    if len(stages) == 1:
        payload["stage1"] = next(iter(stages))
    if len(sources) == 1:
        payload["source"] = next(iter(sources))
    elif any(s == "identity" for s in sources):
        payload["source"] = "identity"
    elif sources:
        payload["source"] = "track"
    if len(backends) == 1:
        payload["backend"] = next(iter(backends))
    if extra:
        payload.update(extra)
    emit("DETECT", json.dumps(payload, separators=(",", ":")))


def _apply_identity_result(
    identity_by_id,
    recog,
    conf_threshold,
    tracked=None,
    *,
    live_log_spec=None,
    live_shape=None,
    live_snr_min: float = 6.0,
    allow_order_remap: bool = False,
):
    """Merge Identity worker result into per-track label cache.

    Never silently remaps by list order (allow_order_remap=False by default).
    Requires track_id present in current Box tracks, and live SNR gate when available.
    """
    from graphic.RawDataProcessor import bbox_snr_db

    track_ids = [int(tid) for _, tid in (tracked or [])]
    track_by_id = {int(tid): bbox for bbox, tid in (tracked or [])}
    labeled = [
        d for d in recog.detections
        if d.label and float(d.cls_conf) >= float(conf_threshold) and not getattr(d, "reject_reason", "")
    ]
    updated = []
    bind_logs = []

    for d in labeled:
        tid = int(d.track_id)
        bind = getattr(d, "track_bind", None) or "none"
        if tid > 0 and track_ids and tid in track_ids:
            bind = bind if bind != "none" else "exact"
        elif track_ids:
            # Track id churned since snap ?? re-bind by strict frequency to CURRENT tracks
            live_h = int(live_shape[0]) if live_shape is not None else 0
            recog_h = int(getattr(recog, "recog_h", 0) or 0)
            if live_h > 1 and recog_h > 1:
                try:
                    from rfuav_snapshot_recog import _match_track_id_by_freq
                except ImportError:
                    _match_track_id_by_freq = None
                if _match_track_id_by_freq is not None:
                    hints = [{"track_id": int(t), "bbox": list(b)} for b, t in tracked]
                    new_tid, new_bind = _match_track_id_by_freq(d.xyxy, hints, live_h, recog_h)
                    if new_tid > 0:
                        tid = int(new_tid)
                        bind = new_bind or "freq"
                    elif allow_order_remap:
                        tid = track_ids[0]
                        bind = "remap"
                    else:
                        bind_logs.append(
                            "skip:tid%d:not_in_tracks:bind=%s"
                            % (int(d.track_id), getattr(d, "track_bind", "none"))
                        )
                        continue
                elif allow_order_remap:
                    tid = track_ids[0]
                    bind = "remap"
                else:
                    bind_logs.append("skip:tid%d:not_in_tracks:bind=%s" % (tid, bind))
                    continue
            elif allow_order_remap:
                tid = track_ids[0]
                bind = "remap"
            else:
                bind_logs.append("skip:tid%d:not_in_tracks:bind=%s" % (tid, bind))
                continue
        elif tid <= 0:
            bind_logs.append("skip:tid0:bind=%s" % bind)
            continue

        live_snr = -1.0
        bbox = track_by_id.get(tid)
        if bbox is not None and live_log_spec is not None and live_shape is not None:
            try:
                live_snr = float(
                    bbox_snr_db(
                        None,
                        bbox,
                        live_shape,
                        log_spec=live_log_spec,
                        log_spec_freq_time=True,
                    )
                )
            except Exception:
                live_snr = -1.0
            if live_snr < float(live_snr_min):
                bind_logs.append(
                    "skip:tid%d:live_snr=%.1f<%.1f" % (tid, live_snr, live_snr_min)
                )
                continue
        elif float(live_snr_min) > 0:
            # No live spectrogram (e.g. drain) ?? fall back to infer crop SNR
            crop_snr = float(getattr(d, "crop_snr_db", -1.0))
            if crop_snr < float(live_snr_min):
                bind_logs.append(
                    "skip:tid%d:no_live:crop_snr=%.1f<%.1f" % (tid, crop_snr, live_snr_min)
                )
                continue
            live_snr = crop_snr

        entry = {
            "label": d.label,
            "prob": float(d.cls_conf),
            "track_id": tid,
            "bbox_recog": list(map(int, d.xyxy)),
            "identity_source": getattr(d, "identity_source", None) or recog.identity_source,
            "stage1": recog.stage1 or "energy_track",
            "backend": recog.backend or "",
            "snap_id": recog.snap_id,
            "crop_snr_db": float(getattr(d, "crop_snr_db", -1.0)),
            "live_snr_db": float(live_snr),
            "track_bind": bind,
            "fail_streak": 0,
        }
        identity_by_id[tid] = entry
        updated.append(entry)
        bind_logs.append("ok:tid%d:bind=%s:live_snr=%.1f" % (tid, bind, live_snr))
    return updated, bind_logs


def _expire_identity_labels(
    identity_by_id,
    tracked,
    live_log_spec,
    live_shape,
    live_snr_min: float,
    ttl_frames: int,
):
    """Clear sticky labels when live SNR stays weak / track gone.

    Immediate clear when track missing or SNR is dead (noise); short TTL otherwise.
    """
    if ttl_frames <= 0:
        ttl_frames = 1
    from graphic.RawDataProcessor import bbox_snr_db

    track_by_id = {int(tid): bbox for bbox, tid in (tracked or [])}
    expired = []
    dead_snr = max(1.5, float(live_snr_min) - 3.0)
    for tid in list(identity_by_id.keys()):
        entry = identity_by_id.get(tid) or {}
        bbox = track_by_id.get(int(tid))
        snr = 999.0
        weak = False
        dead = False
        if bbox is None:
            weak = True
            dead = True
        elif live_log_spec is not None and live_shape is not None:
            try:
                snr = float(
                    bbox_snr_db(
                        None,
                        bbox,
                        live_shape,
                        log_spec=live_log_spec,
                        log_spec_freq_time=True,
                    )
                )
            except Exception:
                snr = 0.0
            weak = snr < float(live_snr_min)
            dead = snr < dead_snr
        streak = int(entry.get("fail_streak") or 0)
        if weak:
            streak += 1
        else:
            streak = 0
        entry["fail_streak"] = streak
        identity_by_id[tid] = entry
        # Dead SNR / missing track: drop Identity immediately (no sticky FP label).
        if dead or streak >= int(ttl_frames):
            expired.append(int(tid))
            del identity_by_id[tid]
    return expired


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--iq", default=None)
    parser.add_argument("--source", choices=("file", "live"), default="file")
    parser.add_argument(
        "--dev-args",
        default=(
            "type=x4xx,mgmt_addr=192.168.50.2,"
            "addr=192.168.10.2,second_addr=192.168.11.2,"
            "third_addr=192.168.12.2,fourth_addr=192.168.13.2"
        ),
    )
    parser.add_argument("--fc", type=float, default=2.44e9, help="Live SDR center frequency Hz")
    parser.add_argument("--gain", type=float, default=30.0, help="Live SDR RX gain dB")
    parser.add_argument("--fs", type=float, default=24.576e6, help="Live SDR sample rate Hz")
    parser.add_argument("--ref", default="", help="Live SDR clock source: internal|external|gpsdo")
    parser.add_argument("--require-uhd", action="store_true", help="kept for C++ console compatibility")
    parser.add_argument("--mode", choices=("single", "two_stage"), default="single")
    parser.add_argument("--detect", action="store_true",
                        help="enable Stage-1 YOLO + Stage-2 ResNet classification")
    parser.add_argument("--fps", type=float, default=None,
                        help="display FPS (default from --scroll-profile)")
    parser.add_argument("--loop", action="store_true")
    parser.add_argument("--conf-threshold", type=float, default=30.0)
    parser.add_argument("--class-id", type=int, default=0)
    parser.add_argument("--frame-gap", type=int, default=None,
                        help="FFT frames advanced per display frame (default from --scroll-profile)")
    parser.add_argument("--time-scale", type=int, default=None, help="spectrogram window depth")
    parser.add_argument(
        "--scroll-profile",
        choices=("smooth", "demo", "legacy"),
        default="smooth",
        help="scroll defaults: smooth(gap=48,fps=11,ts=384) demo(40/12/320) legacy(128/8/512)",
    )
    parser.add_argument("--display-mode", choices=("snapshot", "rolling"), default="rolling",
                        help="rolling=column-scroll live waterfall; snapshot=README sliding window")
    parser.add_argument("--workers", type=int, default=4, help="BLAS/OpenCV/PyTorch thread budget")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto",
                        help="classifier device; auto uses GPU when available")
    parser.add_argument("--infer-every", type=int, default=8,
                        help="deprecated (kept for CLI compat); Identity uses --detect-every-sec")
    parser.add_argument("--detect-every", type=int, default=1,
                        help="legacy; if >1 and no --detect-every-sec set, treat as snapshot-every-frames")
    parser.add_argument("--yolo-every", type=int, default=32,
                        help="deprecated: rolling-frame YOLO interval (ignored; use Identity snapshot)")
    parser.add_argument("--box-every", type=int, default=2,
                        help="run Box-track proposal every N display frames (scroll predict otherwise)")
    parser.add_argument(
        "--box-source",
        choices=("energy", "yolo", "hybrid"),
        default="hybrid",
        help="Box proposals: hybrid (async domain YOLO then energy, default), "
             "yolo (async training-domain IQ snapshot YOLO only), energy (classic; "
             "also use --smooth-display to force energy-only display path)",
    )
    parser.add_argument(
        "--yolo-box-every",
        type=int,
        default=10,
        help="domain-proposal interval in display frames (0=wall-clock only; default 10)",
    )
    parser.add_argument(
        "--yolo-box-interval-sec",
        type=float,
        default=1.0,
        help="min seconds between domain proposal submits (default 1.0; with --yolo-box-every)",
    )
    parser.add_argument(
        "--domain-max-rows",
        type=int,
        default=768,
        help="cap domain spectrogram FFT rows (default 768; avoids ~39k-row hitch)",
    )
    parser.add_argument(
        "--smooth-display",
        action="store_true",
        default=False,
        help="fluency-first: never run/submit domain proposals; display uses energy+scroll only",
    )
    parser.add_argument(
        "--box-blend-x",
        type=float,
        default=0.05,
        help="MultiBboxTracker X blend (low=follow new detection)",
    )
    parser.add_argument(
        "--box-blend-y",
        type=float,
        default=0.02,
        help="MultiBboxTracker Y blend (low/snap for FHSS hops)",
    )
    parser.add_argument(
        "--box-hop-mode",
        choices=("on", "off"),
        default="on",
        help="enable Y snap + freq secondary matching for FHSS",
    )
    parser.add_argument("--box-max-miss", type=int, default=5, help="frames to coast track without hit (~0.45s@11fps)")
    parser.add_argument("--box-max-tracks", type=int, default=6, help="max concurrent Box tracks")
    parser.add_argument(
        "--detect-full-span",
        dest="detect_full_span",
        action="store_true",
        default=False,
        help="use full-history band proposals (legacy; default is tight/tail)",
    )
    parser.add_argument(
        "--no-detect-full-span",
        dest="detect_full_span",
        action="store_false",
        help="tight/latest-energy proposals (default)",
    )
    parser.add_argument(
        "--tail-fraction",
        type=float,
        default=0.55,
        help="right-time fraction for latest-energy Box proposals",
    )
    parser.add_argument(
        "--roi-right-frac",
        type=float,
        default=0.75,
        help="per-frame light detect ROI on right time axis (active tracks are not masked)",
    )
    parser.add_argument(
        "--box-max-width-frac",
        type=float,
        default=0.85,
        help=(
            "hard cap on Box width as fraction of waterfall width. Was 0.45 to limit "
            "runaway ghost boxes; now that boxes require real energy the cap only "
            "needs to stop degenerate full-frame rectangles, and 0.45 clipped genuinely "
            "wide bursts so they never fitted their signal"
        ),
    )
    parser.add_argument(
        "--full-span-every",
        type=int,
        default=0,
        help="optional full-window detect every N frames (0=never; right-ROI only)",
    )
    parser.add_argument(
        "--box-hard-drop-unmatched",
        action="store_true",
        default=False,
        help="if set, drop all unmatched tracks when a frame has zero proposals (legacy overkill)",
    )
    parser.add_argument(
        "--coast-snr",
        type=float,
        default=6.5,
        help="min core-bbox SNR (dB) to keep drawing/coasting; below = drop (anti ghost-FP)",
    )
    parser.add_argument(
        "--box-min-snr-db",
        type=float,
        default=8.0,
        help=(
            "min core-bbox SNR (dB) to create/draw a box. A pure-noise box on this "
            "pipeline measures ~4-6 dB regardless of global energy (see "
            "tools/diag_box_quality.py), so gates below ~7 dB paint noise. Birth uses "
            "this value, survival uses the lower --coast-snr (hysteresis)."
        ),
    )
    parser.add_argument("--jpeg-quality", type=int, default=38, help="JPEG compression quality for FRAME (lower = faster transfer)")
    parser.add_argument(
        "--frame-base64",
        action="store_true",
        help="legacy FRAME tag with Base64 JPEG (default: FRAME_BIN binary)",
    )
    parser.add_argument(
        "--frame-incremental",
        dest="frame_incremental",
        action="store_true",
        help="rolling: COL_BIN strips (requires Qt build with COL support; console passes this)",
    )
    parser.add_argument(
        "--no-frame-incremental",
        dest="frame_incremental",
        action="store_false",
        help="send full FRAME_BIN every tick (default; safe with older console builds)",
    )
    parser.set_defaults(frame_incremental=False)
    parser.add_argument(
        "--frame-keyframe-every",
        type=int,
        default=90,
        help="full JPEG keyframe every N frames (incremental mode; 0=only frame 0)",
    )
    parser.add_argument(
        "--frame-inner-only",
        dest="frame_inner_only",
        action="store_true",
        default=True,
        help="JPEG only inner waterfall; axes drawn in Qt (default on)",
    )
    parser.add_argument(
        "--no-frame-inner-only",
        dest="frame_inner_only",
        action="store_false",
        help="legacy: embed MHz/Frame axes in Python JPEG",
    )
    parser.add_argument("--energy-min-db", type=float, default=2.5, help="min peak-noise dB for Box track / Identity gate")
    parser.add_argument("--bbox-percentile", type=int, default=65, help="energy percentile for bbox detection (lower = larger boxes)")
    parser.add_argument("--snr-min-db", type=float, default=3.5, help="min region SNR dB for valid detection")
    parser.add_argument("--width", type=int, default=960)
    parser.add_argument("--height", type=int, default=480)
    parser.add_argument("--cla-weight", default=None, help="ResNet weight path (default: Spectrum HF ResNet50)")
    parser.add_argument("--cfg", default=None, help="classifier yaml (default: Spectrum inference_rfuav5.yaml)")
    parser.add_argument("--det-weight", default=None,
                        help="YOLO stage1 weight (live box when --box-source yolo/hybrid; also Identity refine)")
    parser.add_argument("--max-frames", type=int, default=0, help="stop after N frames (0=unlimited; useful for smoke test)")
    # Three-track Identity (snapshot) ?? keep dual-track CLI names for compat
    parser.add_argument(
        "--recog-mode",
        choices=("off", "snapshot_dual", "three_track", "aligned_two_stage", "drone_capture"),
        default="three_track",
        help="drone_capture=hero CAPTURE panel (official spectrogram, waterfall clean); "
             "aligned_two_stage=plan B sidebar SIGIMG; "
             "three_track=legacy energy Box + snapshot Identity; snapshot_dual=alias; off=waterfall only",
    )
    parser.add_argument("--recog-duration", type=float, default=0.1,
                        help="IQ window length in seconds for Identity snapshot (~training 0.1s)")
    parser.add_argument("--recog-nfft", type=int, default=1024, help="STFT nfft fallback for Identity render")
    parser.add_argument(
        "--recog-fft-size",
        type=int,
        default=256,
        help="waterfall FFT size for snapshot render (matches RawdataProcess default)",
    )
    parser.add_argument(
        "--recog-interval-s",
        type=float,
        default=None,
        help="alias of --detect-every-sec (seconds between Identity inferences)",
    )
    parser.add_argument(
        "--detect-every-sec",
        type=float,
        default=None,
        help="seconds between Identity snapshot inferences (default 0.50)",
    )
    parser.add_argument(
        "--snapshot-every",
        type=float,
        default=None,
        help="alias of --detect-every-sec",
    )
    parser.add_argument(
        "--snapshot-every-frames",
        type=int,
        default=0,
        help="also trigger Identity every N display frames (0=time-only; typical 8-16)",
    )
    parser.add_argument(
        "--energy-gate-db",
        type=float,
        default=0.0,
        help="optional: only run Identity when display rf_energy_db >= threshold (0=disabled)",
    )
    parser.add_argument("--recog-out-w", type=int, default=640)
    parser.add_argument("--recog-out-h", type=int, default=480)
    parser.add_argument(
        "--capture-jpeg-quality",
        type=int,
        default=85,
        help="JPEG quality for CAPTURE hero panel (separate from waterfall jpeg_quality)",
    )
    parser.add_argument(
        "--capture-layout",
        default="hero_stack",
        help="CAPTURE demo layout (default hero_stack = H2 stack)",
    )
    parser.add_argument(
        "--gallery-only-if-boxed",
        dest="gallery_only_if_boxed",
        action="store_true",
        default=True,
        help="only publish CAPTURE when YOLO has boxes above det-min (default on)",
    )
    parser.add_argument(
        "--no-gallery-only-if-boxed",
        dest="gallery_only_if_boxed",
        action="store_false",
        help="publish CAPTURE even without boxes (not recommended for demo)",
    )
    parser.add_argument(
        "--det-min",
        type=float,
        default=0.25,
        help="min YOLO det_conf to publish CAPTURE when gallery_only_if_boxed",
    )
    parser.add_argument(
        "--yolo-refine",
        dest="yolo_refine",
        action="store_true",
        default=True,
        help="run Stage1 YOLO on Identity snapshot for crop refine (default on)",
    )
    parser.add_argument(
        "--no-yolo-refine",
        dest="yolo_refine",
        action="store_false",
        help="skip YOLO refine; Identity uses track_crop / full snapshot only",
    )
    parser.add_argument("--project-boxes", dest="project_boxes", action="store_true", default=False,
                        help="deprecated: Box track is primary overlay; projection is optional viz")
    parser.add_argument("--no-project-boxes", dest="project_boxes", action="store_false",
                        help="disable optional Identity projection overlays")
    parser.add_argument(
        "--sigimg-layout",
        choices=("live_full", "panorama", "live", "snapshot", "demo"),
        default="live_full",
        help="Identity SIGIMG display: live_full/panorama=full waterfall + box (default); "
             "live=track close-up crop; snapshot=training-domain tight crop; demo=stack. "
             "ResNet inference always uses training-domain snapshot.",
    )
    parser.add_argument(
        "--identity-snr-min",
        type=float,
        default=6.0,
        help="min crop SNR (dB) to accept yolo_crop/track_crop Identity labels",
    )
    parser.add_argument(
        "--identity-energy-snr-min",
        type=float,
        default=8.0,
        help="min crop SNR (dB) for snapshot_energy/snapshot_full (stricter)",
    )
    parser.add_argument(
        "--identity-energy-conf",
        type=float,
        default=70.0,
        help="min ResNet %% for snapshot_energy/snapshot_full (softmax alone is not enough)",
    )
    parser.add_argument(
        "--live-label-snr-min",
        type=float,
        default=6.0,
        help="min live-track SNR (dB) before attaching Identity label / emitting SIGIMG",
    )
    parser.add_argument(
        "--identity-label-ttl",
        type=int,
        default=3,
        help="clear sticky Identity label after N consecutive weak-SNR frames (0=never)",
    )
    parser.add_argument(
        "--identity-hot-frac-min",
        type=float,
        default=0.02,
        help="min fraction of hot spectrogram bins inside infer crop (empty_crop gate)",
    )
    parser.add_argument(
        "--identity-max-crops",
        type=int,
        default=3,
        help="max ResNet crops per Identity snapshot (top SNR first; default 3). "
             "YOLO often returns ~10 needle boxes and classifying all of them "
             "cost seconds of CPU per snapshot",
    )
    parser.add_argument(
        "--identity-max-rows",
        type=int,
        default=8192,
        help="cap Identity snapshot FFT rows (default 8192; 0.1s@100Msps is ~39k rows)",
    )
    parser.add_argument(
        "--profile-stages",
        action="store_true",
        default=False,
        help="log per-stage display-loop timing (stft/box/encode) to locate hitches",
    )
    args = parser.parse_args()

    # Resolve Identity trigger interval (time-based primary).
    interval_candidates = [args.detect_every_sec, args.snapshot_every, args.recog_interval_s]
    args.detect_every_sec = next((v for v in interval_candidates if v is not None), 0.50)
    args.recog_interval_s = args.detect_every_sec
    if args.snapshot_every_frames <= 0 and int(args.detect_every) > 1:
        # Reuse C++ --detect-every>1 as frame-period trigger when no explicit frame interval.
        args.snapshot_every_frames = int(args.detect_every)
    if args.recog_mode == "snapshot_dual":
        args.recog_mode = "three_track"
    use_drone_capture = args.recog_mode == "drone_capture"
    use_aligned = args.recog_mode == "aligned_two_stage"
    use_sidebar_detect = use_aligned or use_drone_capture
    if use_sidebar_detect and args.detect_every_sec == 0.50:
        # Default three_track interval; sidebar/capture modes keep the same cadence.
        args.recog_interval_s = args.detect_every_sec
    if use_drone_capture and int(args.recog_out_w) == 640 and int(args.recog_out_h) == 480:
        args.recog_out_w = 960
        args.recog_out_h = 720

    # Normalize SIGIMG panorama aliases to live_full.
    if str(getattr(args, "sigimg_layout", "") or "").lower() in ("panorama", "full"):
        args.sigimg_layout = "live_full"

    # Scroll profile fills gap/fps/time_scale when not explicitly set on CLI.
    args._scroll_gap_set = args.frame_gap is not None
    args._scroll_fps_set = args.fps is not None
    args._scroll_ts_set = args.time_scale is not None
    apply_scroll_profile(args)
    args.frame_gap = int(args.frame_gap)
    args.fps = float(args.fps)
    args.time_scale = int(args.time_scale)

    proj = find_rfuav_root()
    if not proj:
        emit("ERROR", "RFUAV root not found (set RFUAV_ROOT)")
        emit("EXIT", "1")
        return 1

    setup_rfuav(proj)
    apply_thread_limits(args.workers)
    infer_device = resolve_device(args.device)
    use_gpu_render = infer_device == "cuda"
    emit("STATUS", "RFUAV root: %s" % proj)
    emit("STATUS", "Spectrum root: %s" % SPECTRUM_ROOT)

    import cv2
    from graphic.StreamingWaterfall import StreamingWaterfall
    from graphic.RawDataProcessor import draw_waterfall_axes

    opencl_on = hasattr(cv2, "ocl") and cv2.ocl.haveOpenCL()
    emit("LOG", "compute device: %s (cuda_render=%s opencl=%s threads=%d)" % (
        infer_device, use_gpu_render, opencl_on, args.workers))

    classifier = None
    detector = None
    recog_worker = None
    domain_worker = None
    live_cap = None
    multi_tracker = None
    aligned_worker = None
    drone_capture_state = None
    two_stage_detector = None
    emit_recog_sigimg = None
    use_three = False
    identity_by_id = {}
    cla_weight = None
    det_weight = None

    if args.detect:
        # Detection draws thin boxes and small labels; q38 smeared them into mush.
        # Encoding one 960x480 frame costs ~1-2ms either way, so keep them legible.
        args.jpeg_quality = min(args.jpeg_quality, 55)
        # Allow smooth/demo FPS up to 12; legacy path was capped at 8.
        args.fps = min(args.fps, 12.0)
        use_three = args.recog_mode in ("three_track", "snapshot_dual") and not use_sidebar_detect
        if use_sidebar_detect:
            mode_name = "drone_capture" if use_drone_capture else "aligned_two_stage"
            emit(
                "LOG",
                "detect mode: %s (detection on demo panel only; waterfall has no projected boxes) "
                "interval=%.3fs duration=%.3fs out=%dx%d capture_q=%d"
                % (
                    mode_name,
                    args.detect_every_sec,
                    args.recog_duration,
                    int(args.recog_out_w),
                    int(args.recog_out_h),
                    int(args.capture_jpeg_quality),
                ),
            )
            if SPECTRUM_ROOT not in sys.path:
                sys.path.insert(0, SPECTRUM_ROOT)
            bridge_dir = os.path.dirname(os.path.abspath(__file__))
            if bridge_dir not in sys.path:
                sys.path.insert(0, bridge_dir)
            from pathlib import Path
            from rfuav_two_stage import TwoStagesDetector

            emit("STATUS", "loading aligned two-stage models")
            if not args.cla_weight:
                args.cla_weight = DEFAULT_CLA_WEIGHT
            if not args.det_weight:
                args.det_weight = DEFAULT_DET_WEIGHT
            if not args.cfg:
                args.cfg = DEFAULT_CFG
            cla_weight = resolve_cla_weight(proj, args.cla_weight)
            det_weight = resolve_det_weight(args.det_weight)
            if not cla_weight or not os.path.isfile(cla_weight):
                emit("ERROR", "classifier weights missing (expected Spectrum ResNet50.pth)")
                emit("EXIT", "1")
                return 1
            if not det_weight or not os.path.isfile(det_weight):
                emit("ERROR", "detector weights missing (expected Spectrum RFUAV_stage1.pt)")
                emit("EXIT", "1")
                return 1
            two_stage_detector = TwoStagesDetector(
                detector_weight=Path(det_weight),
                classifier_weight=Path(cla_weight),
                classifier_cfg=Path(args.cfg),
                device=infer_device,
                conf_thres=max(0.15, float(args.conf_threshold) / 100.0),
            )
            out_tag = "CAPTURE/DETECT" if use_drone_capture else "SIGIMG/DETECT"
            emit(
                "LOG",
                "sidebar path: IQ dwell ?? official spectrogram ?? YOLO+ResNet ?? %s "
                "(cla=%s det=%s)" % (out_tag, cla_weight, det_weight),
            )
            if use_drone_capture:
                from drone_capture_demo import DroneCaptureState

                drone_capture_state = DroneCaptureState()
        elif not use_sidebar_detect:
            if args.yolo_every != 32:
                emit("LOG", "deprecated --yolo-every ignored (rolling YOLO demoted; Identity is snapshot)")
            emit(
                "LOG",
                "detect mode: three_track interval=%.3fs frames=%d box_every=%d "
                "box_source=%s yolo_box_every=%d domain_interval=%.2fs domain_rows=%d "
                "smooth=%s duration=%.3fs energy_gate=%.1f jpeg=%d mode=%s yolo_refine=%s"
                % (
                    args.detect_every_sec,
                    args.snapshot_every_frames,
                    args.box_every,
                    args.box_source,
                    args.yolo_box_every,
                    args.yolo_box_interval_sec,
                    args.domain_max_rows,
                    "on" if args.smooth_display else "off",
                    args.recog_duration,
                    args.energy_gate_db,
                    args.jpeg_quality,
                    args.mode,
                    args.yolo_refine,
                ),
            )
            from utils.benchmark import Classify_Model
            from utils.TwoStagesDetector import MultiBboxTracker

            def patch_pretrained():
                import utils.benchmark as benchmark
                import utils.model_factory as model_factory
                orig = model_factory.model_init_
                def no_pretrain(model_name, num_class, pretrained=True):
                    return orig(model_name, num_class, pretrained=False)
                model_factory.model_init_ = no_pretrain
                benchmark.model_init_ = no_pretrain

            emit("STATUS", "loading models")
            # Always prefer Spectrum downloaded HF weights (never YunZhuo stage2 by default).
            if not args.cla_weight:
                args.cla_weight = DEFAULT_CLA_WEIGHT
            if not args.det_weight:
                args.det_weight = DEFAULT_DET_WEIGHT
            if not args.cfg:
                args.cfg = DEFAULT_CFG
            cla_weight, det_weight, cfg_yaml = update_configs(
                proj,
                device=infer_device,
                cla_weight=args.cla_weight,
                det_weight=args.det_weight,
                infer_yaml=args.cfg,
            )
            patch_pretrained()
            emit("LOG", "classifier config: %s" % cfg_yaml)
            emit("LOG", "classifier weight: %s" % cla_weight)
            if not cla_weight or not os.path.exists(cla_weight):
                emit("ERROR", "classifier weights missing (expected Spectrum ResNet50.pth)")
                emit("EXIT", "1")
                return 1
            if "stage2.pth" in os.path.basename(cla_weight).lower() or "yunzhuo" in cla_weight.lower():
                emit("ERROR", "refusing YunZhuo/stage2 weights; use Spectrum ResNet50.pth")
                emit("EXIT", "1")
                return 1

            classifier = Classify_Model(cfg=cfg_yaml, weight_path=cla_weight, save=False)

            if not det_weight or not os.path.isfile(det_weight):
                emit("ERROR", "detector weights missing (expected Spectrum RFUAV_stage1.pt)")
                emit("EXIT", "1")
                return 1
            detector = _load_stage1_detector(
                det_weight,
                conf_thres=max(0.15, float(args.conf_threshold) / 100.0),
                device=infer_device,
            )

            emit("LOG", "detect path: three_track")
            box_src = str(args.box_source or "energy").strip().lower()
            if args.smooth_display:
                emit("LOG", "box path: energy_track (--smooth-display; domain proposals disabled)")
            elif box_src == "yolo":
                emit("LOG", "box path: yolo_track (async domain IQ snapshot ?? Stage1 ?? live)")
            elif box_src == "hybrid":
                emit("LOG", "box path: hybrid_track (async domain YOLO/energy; live energy coast)")
            else:
                emit("LOG", "box path: energy_track")
            if (
                not args.smooth_display
                and box_src in ("yolo", "hybrid")
                and getattr(detector, "backend", "") == "energy"
            ):
                emit(
                    "LOG",
                    "WARNING: --box-source=%s but Stage1 backend=energy; "
                    "YOLO boxes unavailable until RFUAV_stage1.pt loads" % box_src,
                )
            emit(
                "LOG",
                "identity path: snapshot_resnet (yolo_refine=%s)" % ("on" if args.yolo_refine else "off"),
            )

            is_snapshot = args.display_mode == "snapshot"
            # A burst stays visible until its trace scrolls off, so the track must be
            # able to escort it across the full width. With a fixed max_miss=5 and
            # ~120px/frame the box died mid-screen while the signal was still drawn.
            # Lifetime is now bounded by geometry; the SNR prune is what actually
            # kills tracks that sit on noise.
            _scroll_px = max(
                1.0, scroll_px_per_frame(args.width, args.frame_gap, args.time_scale)
            )
            track_max_miss = int(args.box_max_miss)
            if not is_snapshot:
                cross_frames = int(math.ceil(float(args.width) / _scroll_px)) + 3
                track_max_miss = max(track_max_miss, cross_frames)
            multi_tracker = MultiBboxTracker(
                scroll_cols=args.frame_gap,
                blend=float(args.box_blend_x),
                blend_x=float(args.box_blend_x),
                blend_y=float(args.box_blend_y),
                max_tracks=int(args.box_max_tracks),
                max_miss=track_max_miss,
                snapshot=is_snapshot,
                hop_mode=(str(args.box_hop_mode).lower() != "off"),
            )
            emit(
                "LOG",
                "scroll profile=%s gap=%d fps=%.1f time_scale=%d scroll_px~%.1f "
                "(target ~20-120px/frame; legacy was ~240)"
                % (
                    args.scroll_profile,
                    args.frame_gap,
                    args.fps,
                    args.time_scale,
                    scroll_px_per_frame(args.width, args.frame_gap, args.time_scale),
                ),
            )
            if (
                args.frame_incremental
                and not args.frame_base64
                and args.display_mode == "rolling"
                and args.frame_inner_only
            ):
                emit(
                    "LOG",
                    "frame transport: incremental COL_BIN + FRAME_BIN keyframe every %d"
                    % max(0, int(args.frame_keyframe_every)),
                )
            emit(
                "LOG",
                "box tracker: hop=%s blend_x=%.3f blend_y=%.3f max_miss=%d max_tracks=%d "
                "full_span=%s tail=%.2f roi_right=%.2f max_w=%.2f"
                % (
                    args.box_hop_mode,
                    args.box_blend_x,
                    args.box_blend_y,
                    track_max_miss,
                    args.box_max_tracks,
                    args.detect_full_span,
                    args.tail_fraction,
                    args.roi_right_frac,
                    args.box_max_width_frac,
                ),
            )

            if use_three:
                bridge_dir = os.path.dirname(os.path.abspath(__file__))
                if bridge_dir not in sys.path:
                    sys.path.insert(0, bridge_dir)
                from rfuav_snapshot_recog import RecognitionWorker, emit_recog_sigimg as _emit_sig

                emit_recog_sigimg = _emit_sig
                recog_worker = RecognitionWorker(
                    detector=detector,
                    classifier=classifier,
                    fs=100e6,
                    duration_time=args.recog_duration,
                    nfft=args.recog_nfft,
                    fft_size=args.recog_fft_size,
                    out_w=args.recog_out_w,
                    out_h=args.recog_out_h,
                    conf_threshold=args.conf_threshold,
                    yolo_refine=args.yolo_refine,
                    log_fn=lambda m: emit("LOG", m),
                    identity_snr_min=args.identity_snr_min,
                    identity_energy_snr_min=args.identity_energy_snr_min,
                    identity_energy_conf=args.identity_energy_conf,
                    identity_hot_frac_min=args.identity_hot_frac_min,
                    require_track_bind=True,
                    max_crops=int(args.identity_max_crops),
                    max_time_rows=int(args.identity_max_rows),
                )
                emit(
                    "LOG",
                    "identity gates: snr>=%.1f energy_snr>=%.1f energy_conf>=%.0f "
                    "live_snr>=%.1f ttl=%d hot_frac>=%.3f max_crops=%d max_rows=%d"
                    % (
                        args.identity_snr_min,
                        args.identity_energy_snr_min,
                        args.identity_energy_conf,
                        args.live_label_snr_min,
                        args.identity_label_ttl,
                        args.identity_hot_frac_min,
                        args.identity_max_crops,
                        args.identity_max_rows,
                    ),
                )
                emit(
                    "LOG",
                    "sigimg layout=%s (live_full=panorama; live=crop close-up)"
                    % args.sigimg_layout,
                )
                emit(
                    "LOG",
                    "three_track: display=rolling; box=%s+scroll(async_domain=%s); identity=snapshot ResNet50 "
                    "det=%s cla=%s backend=%s fft=%d duration=%.3fs every=%.3fs"
                    % (
                        str(args.box_source),
                        "off" if args.smooth_display else "on",
                        det_weight,
                        cla_weight,
                        getattr(detector, "backend", "?"),
                        args.recog_fft_size,
                        args.recog_duration,
                        args.detect_every_sec,
                    ),
                )
            else:
                emit("LOG", "recog-mode=off: Box track only (Identity idle)")

            # Async domain proposals for hybrid/yolo (never on FRAME thread)
            box_src_now = str(args.box_source or "energy").strip().lower()
            if (
                not args.smooth_display
                and box_src_now in ("yolo", "hybrid")
                and detector is not None
            ):
                domain_worker = DomainProposalWorker(
                    detector=detector,
                    fs=100e6,
                    duration_s=float(args.recog_duration),
                    nfft=int(args.recog_nfft),
                    out_w=int(args.recog_out_w),
                    out_h=int(args.recog_out_h),
                    max_time_rows=int(args.domain_max_rows),
                    log_fn=lambda m: emit("LOG", m),
                )
                emit(
                    "LOG",
                    "domain worker: async every=%df / %.2fs max_rows=%d (FRAME never blocks)"
                    % (
                        int(args.yolo_box_every),
                        float(args.yolo_box_interval_sec),
                        int(args.domain_max_rows),
                    ),
                )
    else:
        emit("STATUS", "waterfall-only (no detection / no classifier)")

    if args.source == "live":
        from graphic.uhd_stream import open_live_stream

        emit(
            "STATUS",
            "opening live X410 capture fc=%.3f MHz fs=%.3f Msps gain=%.1f dB"
            % (float(args.fc) / 1e6, float(args.fs) / 1e6, float(args.gain)),
        )
        try:
            live_cap = open_live_stream(
                dev_args=str(args.dev_args or ""),
                center_freq=float(args.fc),
                sample_rate=float(args.fs),
                gain=float(args.gain),
                clock_ref=str(args.ref or ""),
            )
        except Exception as exc:
            emit("ERROR", str(exc))
            emit("EXIT", "1")
            return 1
        iq_path = live_cap.ring
        fs = float(live_cap.actual_sample_rate or args.fs)
        emit(
            "LOG",
            "live capture backend=%s fs=%.3f Msps fc=%.3f MHz"
            % (
                getattr(live_cap, "backend", "?"),
                fs / 1e6,
                float(getattr(live_cap, "actual_center_freq", args.fc) or args.fc) / 1e6,
            ),
        )
        stream = StreamingWaterfall(
            live_cap.ring,
            fft_size=256,
            fs=fs,
            time_scale=args.time_scale,
            frame_gap=args.frame_gap,
            width=args.width,
            height=args.height,
            display_mode=args.display_mode,
            use_gpu=use_gpu_render,
        )
    else:
        iq_path = pick_iq(proj, args.iq)
        emit("LOG", "IQ file: %s" % iq_path)
        fs = 100e6
        stream = StreamingWaterfall(
            iq_path,
            fft_size=256,
            fs=fs,
            time_scale=args.time_scale,
            frame_gap=args.frame_gap,
            width=args.width,
            height=args.height,
            display_mode=args.display_mode,
            use_gpu=use_gpu_render,
        )

    if recog_worker is not None:
        recog_worker.fs = float(fs)
    if domain_worker is not None:
        domain_worker.fs = float(fs)

    if args.detect and use_sidebar_detect and two_stage_detector is not None:
        from aligned_two_stage import AlignedDetectWorker

        aligned_worker = AlignedDetectWorker(
            two_stage=two_stage_detector,
            iq_path=iq_path,
            fs=fs,
            duration_s=float(args.recog_duration),
            recog_out_w=int(args.recog_out_w),
            recog_out_h=int(args.recog_out_h),
            recog_nfft=int(args.recog_nfft),
            recog_fft_size=int(args.recog_fft_size),
            max_time_rows=min(2048, int(args.domain_max_rows or 2048)),
            align_waterfall_visible=use_drone_capture,
            log_fn=lambda m: emit("LOG", m),
        )
        if use_drone_capture:
            emit(
                "LOG",
                "drone_capture: IQ slice locked to rolling waterfall visible window "
                "(same segment as left display, official render for YOLO)",
            )
        tag = "CAPTURE hero" if use_drone_capture else "sidebar SIGIMG"
        emit(
            "LOG",
            "async infer worker ready: every %.3fs (%s; waterfall clean)"
            % (float(args.detect_every_sec), tag),
        )

    emit("STATUS", "ready")
    paused = [False]
    stop = [False]
    snapshot = [False]
    start_stdin_thread(paused, stop, snapshot)
    delay = 1.0 / max(args.fps, 0.1)
    next_deadline = 0.0
    save_dir = os.path.join(SPECTRUM_ROOT, "results")
    os.makedirs(save_dir, exist_ok=True)
    last_display = None
    frame_idx = 0
    last_recog_submit = 0.0
    last_sig_snap = 0.0
    sig_snap_interval = 0.8
    last_drop_logged = 0
    last_domain_drop_logged = 0
    snap_counter = 0
    last_recog_key = None
    last_track_log = 0.0
    last_track_emit = 0.0
    last_recog_result = None
    last_identity_rebind = 0.0
    last_domain_submit = 0.0
    last_domain_submit_frame = -10**9
    last_domain_key = None
    domain_cache_raw = []
    domain_cache_tag = ""
    domain_cache_seq = 0
    last_frame_log = 0.0
    frame_dt_sum = 0.0
    frame_dt_sq_sum = 0.0
    frame_dt_max = 0.0
    frame_dt_n = 0
    prev_frame_wall = 0.0
    # Per-track live frame cache for SIGIMG when the box has scrolled out of view
    live_sigimg_cache = {}  # track_id -> {"bgr", "bbox", "ts"}
    last_sig_live_bgr = None
    last_sig_tracks = {}
    last_aligned_submit = 0.0
    last_aligned_drop_logged = 0
    aligned_snap_counter = 0

    stage_ms = {}
    stage_worst = {}

    def stage_mark(name, t_start):
        """Accumulate per-stage cost for --profile-stages (no-op otherwise)."""
        if not args.profile_stages:
            return
        dt = (time.time() - t_start) * 1000.0
        stage_ms[name] = stage_ms.get(name, 0.0) + dt
        if dt > stage_worst.get(name, 0.0):
            stage_worst[name] = dt

    try:
        while not stop[0]:
            loop_start = time.time()
            if args.max_frames and frame_idx >= args.max_frames:
                emit("LOG", "max-frames reached (%d)" % args.max_frames)
                break
            if frame_idx == 0:
                total = stream.total_frames()
                emit("LOG", "streaming up to %d frames" % total)

            # Need spectrogram for detection energy gate / legacy box track
            need_spec = bool(
                args.detect
                and (multi_tracker is not None or aligned_worker is not None)
            )
            t_stage = time.time()
            result = stream.next_frame(copy_spec=need_spec)
            stage_mark("stft_render", t_stage)
            if result is None:
                if args.source == "live":
                    if live_cap is not None and not live_cap.alive():
                        emit("ERROR", getattr(live_cap, "last_error", "") or "live capture stopped")
                        break
                    time.sleep(0.02)
                    continue
                if args.loop:
                    stream.reset()
                    frame_idx = 0
                    last_recog_key = None
                    if multi_tracker is not None:
                        multi_tracker.reset()
                    overlay_box_track._hint_bboxes = {}
                    identity_by_id.clear()
                    domain_cache_raw = []
                    domain_cache_tag = ""
                    domain_cache_seq = 0
                    last_domain_submit_frame = -10**9
                    last_domain_key = None
                    last_aligned_submit = 0.0
                    aligned_snap_counter = 0
                    emit("LOG", "looping IQ playback")
                    continue
                break

            if stop[0]:
                break
            while paused[0] and not stop[0]:
                time.sleep(0.05)

            bgr, _spectrogram = result
            display = bgr
            detections = []
            tracked = []
            energy = 0.0
            live_log_spec = None
            live_energy_db = 0.0

            # --- Sidebar / drone_capture: async two-stage (waterfall stays clean) ---
            if aligned_worker is not None and _spectrogram is not None:
                from graphic.RawDataProcessor import rf_energy_db

                energy = float(rf_energy_db(_spectrogram))
                display = bgr.copy()
                status_line = (
                    "drone capture demo  E=%.1fdB" % energy
                    if use_drone_capture
                    else "aligned detect -> sidebar  E=%.1fdB" % energy
                )
                cv2.putText(
                    display,
                    status_line,
                    (10, 28),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.55,
                    (190, 190, 190),
                    2,
                    cv2.LINE_AA,
                )

                pkt = aligned_worker.poll()
                while pkt is not None:
                    res = pkt.get("result")
                    if use_drone_capture:
                        from drone_capture_demo import emit_drone_capture_outputs

                        emit_drone_capture_outputs(
                            emit,
                            pkt,
                            mode=args.mode,
                            conf_threshold=float(args.conf_threshold),
                            capture_jpeg_quality=int(args.capture_jpeg_quality),
                            capture_layout=str(args.capture_layout),
                            gallery_only_if_boxed=bool(args.gallery_only_if_boxed),
                            det_min=float(args.det_min),
                            state=drone_capture_state,
                        )
                        if pkt.get("ok") and res is not None:
                            emit(
                                "LOG",
                                "CAPTURE snap#%s boxes=%d %s %.0f%% %.0fms"
                                % (
                                    pkt.get("snap_id", 0),
                                    len(res.boxes or []),
                                    res.primary_label,
                                    float(res.primary_conf),
                                    float(pkt.get("infer_ms", res.infer_ms)),
                                ),
                            )
                        else:
                            emit(
                                "LOG",
                                "CAPTURE snap#%s empty/short IQ %.0fms"
                                % (pkt.get("snap_id", 0), float(pkt.get("infer_ms", 0))),
                            )
                    else:
                        from aligned_two_stage import emit_aligned_outputs

                        emit_aligned_outputs(
                            emit,
                            pkt,
                            mode=args.mode,
                            conf_threshold=float(args.conf_threshold),
                            jpeg_quality=max(55, int(args.jpeg_quality)),
                        )
                        if pkt.get("ok") and res is not None:
                            emit(
                                "LOG",
                                "aligned ready: snap#%s boxes=%d %s %.0f%% %.0fms"
                                % (
                                    pkt.get("snap_id", 0),
                                    len(res.boxes or []),
                                    res.primary_label,
                                    float(res.primary_conf),
                                    float(pkt.get("infer_ms", res.infer_ms)),
                                ),
                            )
                        else:
                            emit(
                                "LOG",
                                "aligned ready: snap#%s empty/short IQ %.0fms"
                                % (pkt.get("snap_id", 0), float(pkt.get("infer_ms", 0))),
                            )
                    pkt = aligned_worker.poll()

                if aligned_worker.drop_count > last_aligned_drop_logged:
                    emit(
                        "LOG",
                        "aligned queue drop=%d (FRAME continues)"
                        % aligned_worker.drop_count,
                    )
                    last_aligned_drop_logged = aligned_worker.drop_count

                now_al = time.time()
                due_al = (now_al - last_aligned_submit) >= max(
                    0.05, float(args.detect_every_sec)
                )
                energy_ok = energy >= float(args.energy_min_db) * 0.5
                if float(args.energy_gate_db) > 0.0:
                    energy_ok = energy >= float(args.energy_gate_db)
                live_t0_a, live_t1_a = _live_time_window(stream, fs)
                if due_al and energy_ok and not aligned_worker.busy():
                    aligned_snap_counter += 1
                    if aligned_worker.submit(
                        stream=stream,
                        live_t0=live_t0_a,
                        live_t1=live_t1_a,
                        frame_idx=frame_idx,
                        snap_id=aligned_snap_counter,
                        energy_db=energy,
                    ):
                        last_aligned_submit = now_al

            # --- Box track: energy / async domain cache + scroll follow ---
            box_backend = "energy_track"
            domain_fresh = False
            if domain_worker is not None:
                dom = domain_worker.poll()
                if dom is not None:
                    domain_cache_raw = list(dom.get("raw") or [])
                    domain_cache_tag = str(dom.get("tag") or "")
                    domain_cache_seq = int(dom.get("seq") or 0)
                    domain_fresh = bool(domain_cache_raw)
                    emit(
                        "LOG",
                        "domain ready: seq=%d boxes=%d tag=%s %.0fms (apply+coast)"
                        % (
                            domain_cache_seq,
                            len(domain_cache_raw),
                            domain_cache_tag or "empty",
                            float(dom.get("infer_ms") or 0.0),
                        ),
                    )
                if domain_worker.drop_count > last_domain_drop_logged:
                    emit(
                        "LOG",
                        "domain queue drop=%d (FRAME continues)" % domain_worker.drop_count,
                    )
                    last_domain_drop_logged = domain_worker.drop_count

            if args.detect and multi_tracker is not None and _spectrogram is not None:
                from graphic.RawDataProcessor import rf_energy_db, spectrogram_log_spec

                # Single log10 + single energy estimate per frame, shared by the
                # box track, the domain gate, the identity gate and SIGIMG.
                t_stage = time.time()
                live_log_spec = spectrogram_log_spec(_spectrogram)
                live_energy_db = float(
                    rf_energy_db(None, log_spec=live_log_spec, log_spec_freq_time=True)
                )
                stage_mark("log_spec", t_stage)
                live_t0_box, live_t1_box = _live_time_window(stream, fs)

                # Submit domain job when due (never wait for completion)
                if domain_worker is not None:
                    now_sub = time.time()
                    every_f = int(args.yolo_box_every or 0)
                    due_frames = (
                        every_f > 0
                        and (frame_idx - last_domain_submit_frame) >= every_f
                    )
                    due_wall = (now_sub - last_domain_submit) >= max(
                        0.15, float(args.yolo_box_interval_sec)
                    )
                    # Gate: need either frame OR wall clock (both when every>0)
                    if every_f > 0:
                        domain_due = due_frames and due_wall
                    else:
                        domain_due = due_wall
                    e_gate = float(live_energy_db)
                    # Same dwell window == same YOLO answer; the live-energy refine
                    # below keeps the cached bands glued to the moving waterfall.
                    from rfuav_snapshot_recog import iq_file_num_samples

                    dom_key = dwell_window_samples(
                        int(getattr(stream, "_small_cursor", 0)),
                        int(getattr(stream, "fft_size", 256)),
                        fs,
                        float(args.recog_duration),
                        iq_file_num_samples(iq_path),
                    )
                    if dom_key is not None and dom_key == last_domain_key:
                        domain_due = False
                    if (
                        domain_due
                        and e_gate >= float(args.energy_min_db) * 0.5
                        and not domain_worker.busy()
                    ):
                        run_yolo = True
                        if str(args.box_source).lower() == "hybrid":
                            run_yolo = domain_worker.prefer_yolo()
                        ok_dom = domain_worker.submit(
                            iq_path=iq_path,
                            cursor=int(getattr(stream, "_small_cursor", 0)),
                            fft_size=int(getattr(stream, "fft_size", 256)),
                            live_shape=bgr.shape,
                            live_t0=live_t0_box,
                            live_t1=live_t1_box,
                            frame_idx=frame_idx,
                            run_yolo=run_yolo,
                            allow_energy_fallback=True,
                        )
                        if ok_dom:
                            last_domain_submit = now_sub
                            last_domain_submit_frame = frame_idx
                            last_domain_key = dom_key
                            emit(
                                "LOG",
                                "domain submit: frame=%d yolo=%s (bg)"
                                % (frame_idx, "on" if run_yolo else "energy_only"),
                            )

                t_stage = time.time()
                display, detections, tracked, energy, box_backend = overlay_box_track(
                    bgr,
                    _spectrogram,
                    scroll_cols=args.frame_gap,
                    multi_tracker=multi_tracker,
                    frame_idx=frame_idx,
                    box_every=args.box_every,
                    energy_min_db=args.energy_min_db,
                    bbox_percentile=args.bbox_percentile,
                    snr_min_db=args.snr_min_db,
                    identity_by_id=identity_by_id,
                    classifier=classifier,
                    conf_threshold=args.conf_threshold,
                    detect_full_span=bool(args.detect_full_span),
                    tail_fraction=float(args.tail_fraction),
                    max_width_frac=float(args.box_max_width_frac),
                    max_area_frac=0.40,
                    roi_right_frac=float(args.roi_right_frac),
                    full_span_every=int(args.full_span_every),
                    hard_drop_unmatched=bool(args.box_hard_drop_unmatched),
                    coast_snr=float(args.coast_snr),
                    box_min_snr=float(args.box_min_snr_db),
                    detector=detector,
                    box_source=str(args.box_source),
                    yolo_box_every=int(args.yolo_box_every),
                    domain_raw=domain_cache_raw,
                    domain_tag=domain_cache_tag,
                    domain_fresh=domain_fresh,
                    smooth_display=bool(args.smooth_display),
                    iq_path=iq_path,
                    stream=stream,
                    fs=fs,
                    recog_duration=float(args.recog_duration),
                    recog_nfft=int(args.recog_nfft),
                    recog_out_w=int(args.recog_out_w),
                    recog_out_h=int(args.recog_out_h),
                    live_t0=live_t0_box,
                    live_t1=live_t1_box,
                    log_spec=live_log_spec,
                    energy_db=live_energy_db,
                )
                stage_mark("box_track", t_stage)
                expired = _expire_identity_labels(
                    identity_by_id,
                    tracked,
                    live_log_spec,
                    display.shape,
                    args.live_label_snr_min,
                    args.identity_label_ttl,
                )
                if expired:
                    emit("LOG", "identity TTL expire track_ids=%s" % expired)
                now = time.time()
                # Box track ids churn faster than Identity runs, so re-bind the last
                # accepted result by frequency instead of losing the label.
                if (
                    last_recog_result is not None
                    and tracked
                    and (now - last_identity_rebind) >= 0.35
                ):
                    last_identity_rebind = now
                    unlabeled = [
                        tid for _, tid in tracked if int(tid) not in identity_by_id
                    ]
                    if unlabeled:
                        _rebound, _ = _apply_identity_result(
                            identity_by_id,
                            last_recog_result,
                            args.conf_threshold,
                            tracked=tracked,
                            live_log_spec=live_log_spec,
                            live_shape=display.shape,
                            live_snr_min=args.live_label_snr_min,
                            allow_order_remap=False,
                        )
                        if _rebound:
                            emit(
                                "LOG",
                                "identity rebind: snap#%d -> track_ids=%s (cached, no infer)"
                                % (
                                    last_recog_result.snap_id,
                                    [int(e["track_id"]) for e in _rebound],
                                ),
                            )
                if tracked and (now - last_track_log) >= 1.0:
                    stats = getattr(multi_tracker, "last_stats", {}) or {}
                    match_s = ",".join(stats.get("match") or []) or "-"
                    widths = []
                    for bbox, tid in tracked:
                        x1, _, x2, _ = bbox
                        widths.append((x2 - x1) / max(1.0, float(display.shape[1])))
                    max_wfrac = max(widths) if widths else 0.0
                    emit(
                        "LOG",
                        "box track: n_tracks=%d E=%.1fdB scroll_px=%.1f match=%s miss=%s "
                        "max_wfrac=%.2f path=%s"
                        % (
                            len(tracked),
                            energy,
                            scroll_px_per_frame(
                                display.shape[1], args.frame_gap, _spectrogram.shape[0]
                            ),
                            match_s,
                            stats.get("n_miss", "-"),
                            max_wfrac,
                            box_backend,
                        ),
                    )
                    last_track_log = now
                # Overlay builds DETECT before Identity rebind, so copy any label
                # that landed on this track later in the same frame.
                if detections and identity_by_id:
                    for d in detections:
                        info = identity_by_id.get(int(d.get("track_id") or -1)) or {}
                        label = str(info.get("label") or "")
                        prob = float(info.get("prob") or 0.0)
                        if label and prob >= float(args.conf_threshold):
                            d["label"] = label
                            d["prob"] = round(prob, 1)
                            d["source"] = "identity"
                # Emit track-only DETECT periodically so sidebar can show scanning boxes
                if detections and (now - last_track_emit) >= 0.5:
                    for d in detections:
                        d.setdefault("mode", args.mode)
                    _emit_detect_payload(detections, energy, args.mode)
                    last_track_emit = now
                # Refresh SIGIMG live context from raw waterfall (annotate once in crop)
                last_sig_live_bgr = bgr
                last_sig_tracks = {int(tid): list(map(int, bbox)) for bbox, tid in tracked}
                if identity_by_id and tracked:
                    for bbox, tid in tracked:
                        tid_i = int(tid)
                        info = identity_by_id.get(tid_i) or {}
                        if info.get("label") and float(info.get("prob") or 0) >= args.conf_threshold:
                            # Sparse cache update (~identity cadence is enough; throttle copies)
                            prev = live_sigimg_cache.get(tid_i)
                            if prev is None or (now - float(prev.get("ts") or 0)) >= 0.45:
                                live_sigimg_cache[tid_i] = {
                                    "bgr": bgr.copy(),
                                    "bbox": list(map(int, bbox)),
                                    "ts": now,
                                }

            # --- Identity track: async snapshot ResNet (+ optional YOLO refine) ---
            if use_three and recog_worker is not None:
                now = time.time()
                due_time = (now - last_recog_submit) >= max(0.05, float(args.detect_every_sec))
                due_frames = (
                    args.snapshot_every_frames > 0
                    and frame_idx > 0
                    and (frame_idx % int(args.snapshot_every_frames) == 0)
                )
                energy_ok = True
                if args.energy_gate_db > 0.0:
                    energy_ok = float(energy) >= float(args.energy_gate_db)
                elif args.energy_min_db > 0:
                    # Soft gate: still allow early look-ahead snaps; skip only if very quiet
                    if tracked and energy < args.energy_min_db * 0.35:
                        energy_ok = False
                # CPU busy with domain: drop Identity this tick (never block FRAME)
                domain_busy = domain_worker is not None and domain_worker.busy()
                if (due_time or due_frames) and energy_ok and not domain_busy:
                    live_t0, live_t1 = _live_time_window(stream, fs)
                    # Prefer compact Box tracks as Identity hints (skip near-full-span giants)
                    track_hints = []
                    live_w = float(display.shape[1])
                    for bbox, tid in tracked:
                        x1, y1, x2, y2 = [float(v) for v in bbox]
                        wfrac = (x2 - x1) / max(1.0, live_w)
                        if wfrac > float(args.box_max_width_frac) * 1.05:
                            continue
                        track_hints.append(
                            {
                                "track_id": int(tid),
                                "bbox": [x1, y1, x2, y2],
                                "det_conf": float(max(0.05, 1.0 - wfrac)),
                            }
                        )
                    snap_counter += 1
                    ok, last_recog_key = _submit_recog_from_stream(
                        recog_worker,
                        iq_path,
                        stream,
                        fs,
                        args.recog_duration,
                        snap_counter,
                        last_key=last_recog_key,
                        track_hints=track_hints,
                        live_t0=live_t0,
                        live_t1=live_t1,
                        live_w=display.shape[1],
                        live_h=display.shape[0],
                    )
                    if ok:
                        last_recog_submit = now
                    if recog_worker.drop_count > last_drop_logged:
                        emit(
                            "LOG",
                            "identity queue drop=%d (FRAME continues)" % recog_worker.drop_count,
                        )
                        last_drop_logged = recog_worker.drop_count

                # Drain Identity results
                while True:
                    recog = recog_worker.poll()
                    if recog is None:
                        break
                    labeled = [
                        d for d in recog.detections
                        if d.label
                        and d.cls_conf >= args.conf_threshold
                        and not getattr(d, "reject_reason", "")
                    ]
                    if labeled:
                        last_recog_result = recog
                    else:
                        # Nothing usable in this window: release the dedupe lock so
                        # the next due tick can try again (cheap now, ~0.4s).
                        last_recog_key = None
                    _updated, bind_logs = _apply_identity_result(
                        identity_by_id,
                        recog,
                        args.conf_threshold,
                        tracked=tracked,
                        live_log_spec=live_log_spec,
                        live_shape=display.shape if display is not None else None,
                        live_snr_min=args.live_label_snr_min,
                        allow_order_remap=False,
                    )
                    backend = recog.backend or (
                        getattr(detector, "backend", "") if detector is not None else ""
                    )
                    emit(
                        "LOG",
                        "identity: snap#%d IQ[%.3f-%.3f]s labeled=%d accepted=%d reject=%d %.0fms "
                        "identity_source=%s stage1=%s backend=%s path=snapshot_resnet"
                        % (
                            recog.snap_id,
                            recog.iq_t0,
                            recog.iq_t1,
                            len(labeled),
                            len(_updated),
                            int(getattr(recog, "reject_count", 0) or 0),
                            recog.infer_ms,
                            recog.identity_source or "snapshot",
                            recog.stage1 or "energy_track",
                            backend,
                        ),
                    )
                    if bind_logs:
                        emit("LOG", "track_bind: %s" % ";".join(bind_logs[:8]))
                    # Build DETECT only for accepted, exactly-bound tracks
                    det_payload = []
                    track_by_id = {int(tid): bbox for bbox, tid in tracked}
                    for entry in _updated:
                        tid = int(entry["track_id"])
                        bbox_recog = list(map(int, entry.get("bbox_recog") or []))
                        bbox_track = list(map(int, track_by_id[tid])) if tid in track_by_id else bbox_recog
                        if display is not None:
                            bbox_track = _display_track_bbox(bbox_track, display.shape)
                        det_payload.append(
                            {
                                "track_id": tid,
                                "label": entry["label"],
                                "prob": round(float(entry["prob"]), 1),
                                "bbox": bbox_track,
                                "bbox_track": bbox_track,
                                "bbox_recog": bbox_recog,
                                "source": "identity",
                                "stage1": recog.stage1 or "energy_track",
                                "backend": backend or "energy_track",
                                "identity_source": entry.get("identity_source") or "snapshot",
                                "crop_snr_db": round(float(entry.get("crop_snr_db", -1)), 1),
                                "live_snr_db": round(float(entry.get("live_snr_db", -1)), 1),
                                "track_bind": entry.get("track_bind") or "none",
                                "mode": args.mode,
                            }
                        )
                    if det_payload:
                        _emit_detect_payload(
                            det_payload,
                            energy,
                            args.mode,
                            extra={
                                "snap_id": recog.snap_id,
                                "iq_t0": round(recog.iq_t0, 6),
                                "iq_t1": round(recog.iq_t1, 6),
                                "infer_ms": round(recog.infer_ms, 1),
                                "identity_source": recog.identity_source or "snapshot",
                                "reject_count": int(getattr(recog, "reject_count", 0) or 0),
                            },
                        )
                        last_track_emit = time.time()
                    now = time.time()
                    if _updated and (now - last_sig_snap) >= sig_snap_interval and emit_recog_sigimg:
                        best_e = max(_updated, key=lambda e: (float(e["prob"]), int(e["track_id"])))
                        best_tid = int(best_e["track_id"])
                        bbox_tr = (
                            list(map(int, track_by_id[best_tid]))
                            if best_tid in track_by_id
                            else last_sig_tracks.get(best_tid)
                        )
                        # Display consistency: require live SNR again at SIGIMG time
                        live_ok = True
                        live_snr_sig = float(best_e.get("live_snr_db", -1))
                        if live_log_spec is not None and bbox_tr is not None:
                            try:
                                from graphic.RawDataProcessor import bbox_snr_db

                                live_snr_sig = float(
                                    bbox_snr_db(
                                        None,
                                        bbox_tr,
                                        display.shape,
                                        log_spec=live_log_spec,
                                        log_spec_freq_time=True,
                                    )
                                )
                                if live_snr_sig < float(args.live_label_snr_min):
                                    live_ok = False
                            except Exception:
                                pass
                        if not live_ok:
                            emit(
                                "LOG",
                                "sigimg skip: live_snr=%.1f < %.1f reject=live_weak"
                                % (live_snr_sig, args.live_label_snr_min),
                            )
                        else:
                            cache_entry = live_sigimg_cache.get(best_tid) or {}
                            # Find matching RecogDetection for emit
                            best_d = None
                            for d in labeled:
                                if int(d.track_id) == best_tid:
                                    best_d = d
                                    break
                            if best_d is None and labeled:
                                best_d = max(labeled, key=lambda d: (d.cls_conf, d.track_id))
                            emit_recog_sigimg(
                                recog,
                                jpeg_quality=max(55, args.jpeg_quality),
                                emit_fn=emit,
                                live_bgr=last_sig_live_bgr if last_sig_live_bgr is not None else bgr,
                                bbox_track=bbox_tr,
                                display_layout=args.sigimg_layout,
                                classifier=classifier,
                                live_cache_bgr=cache_entry.get("bgr"),
                                live_cache_bbox=cache_entry.get("bbox"),
                                override_track_id=best_tid,
                                live_snr_db=live_snr_sig,
                                min_live_snr_db=args.live_label_snr_min,
                                live_log_spec=live_log_spec,
                            )
                            emit(
                                "LOG",
                                "sigimg: layout=%s track=#%d bbox_track=%s infer=%s "
                                "crop_snr=%.1f live_snr=%.1f bind=%s"
                                % (
                                    args.sigimg_layout,
                                    best_tid,
                                    bbox_tr if bbox_tr else "-",
                                    best_e.get("identity_source") or recog.identity_source or "snapshot",
                                    float(best_e.get("crop_snr_db", -1)),
                                    live_snr_sig,
                                    best_e.get("track_bind") or "none",
                                ),
                            )
                            last_sig_snap = now

            total = stream.total_frames()
            center_freq_hz = float(args.fc) if args.source == "live" else 2400e6
            inner_bgr = display
            if args.frame_inner_only:
                import json

                ih, iw = inner_bgr.shape[:2]
                meta = {
                    "inner": True,
                    "fs_hz": float(fs),
                    "center_freq_hz": float(center_freq_hz),
                    "frame_idx": int(frame_idx),
                    "total_frames": int(total),
                    "time_scale": int(args.time_scale),
                    "frame_gap": int(args.frame_gap),
                    "display_mode": str(args.display_mode),
                    "inner_w": int(iw),
                    "inner_h": int(ih),
                }
                emit("FRAME_META", json.dumps(meta, separators=(",", ":")))
                encode_bgr = inner_bgr
                last_display = inner_bgr
            else:
                encode_bgr = draw_waterfall_axes(
                    inner_bgr,
                    fs=fs,
                    fft_size=256,
                    center_freq=center_freq_hz,
                    frame_idx=frame_idx,
                    total_frames=total,
                    time_scale=args.time_scale,
                    frame_gap=args.frame_gap,
                    display_mode=args.display_mode,
                )
                last_display = encode_bgr

            frame_jpeg_q = int(max(30, min(int(args.jpeg_quality), 60)))
            use_incremental = (
                bool(args.frame_incremental)
                and not args.frame_base64
                and str(args.display_mode) == "rolling"
                and args.frame_inner_only
            )
            keyframe_every = max(0, int(args.frame_keyframe_every))
            need_keyframe = True
            if use_incremental:
                need_keyframe = frame_idx == 0 or (
                    keyframe_every > 0 and frame_idx > 0 and (frame_idx % keyframe_every) == 0
                )

            spec_h = int(_spectrogram.shape[0]) if _spectrogram is not None else int(args.time_scale)
            ih, iw = encode_bgr.shape[:2]
            t_stage = time.time()

            if use_incremental and not need_keyframe:
                scroll_px = max(1, int(round(scroll_px_per_frame(iw, args.frame_gap, spec_h))))
                col_w = min(scroll_px, iw)
                strip = inner_bgr[:, -col_w:, :]
                if not strip.flags["C_CONTIGUOUS"]:
                    strip = strip.copy()
                col_meta = {
                    "scroll_px": int(scroll_px),
                    "col_w": int(col_w),
                    "inner_w": int(iw),
                    "inner_h": int(ih),
                    "fmt": "jpeg",
                }
                ok_strip, enc_strip = cv2.imencode(
                    ".jpg", strip, [int(cv2.IMWRITE_JPEG_QUALITY), frame_jpeg_q]
                )
                if ok_strip:
                    emit("COL_META", json.dumps(col_meta, separators=(",", ":")))
                    emit_col_bin(enc_strip.tobytes())
                else:
                    col_meta["fmt"] = "bgr"
                    emit("COL_META", json.dumps(col_meta, separators=(",", ":")))
                    emit_col_bin(strip.tobytes())
            else:
                ok, enc = cv2.imencode(".jpg", encode_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), frame_jpeg_q])
                if ok:
                    jpeg_bytes = enc.tobytes()
                    if args.frame_base64:
                        emit("FRAME", base64.b64encode(jpeg_bytes).decode("ascii"))
                    else:
                        emit_frame_bin(jpeg_bytes)
            stage_mark("encode_emit", t_stage)

            # Frame-interval stability log (detect periodic hitch)
            wall_now = time.time()
            loop_ms = (wall_now - loop_start) * 1000.0
            if prev_frame_wall > 0:
                dt = wall_now - prev_frame_wall
                frame_dt_sum += dt
                frame_dt_sq_sum += dt * dt
                frame_dt_max = max(frame_dt_max, dt)
                frame_dt_n += 1
            prev_frame_wall = wall_now
            if (wall_now - last_frame_log) >= 2.0 and frame_dt_n > 0:
                avg_fps = frame_dt_n / max(frame_dt_sum, 1e-6)
                jitter_ms = 0.0
                if frame_dt_n > 1:
                    mean_dt = frame_dt_sum / frame_dt_n
                    var = max(0.0, frame_dt_sq_sum / frame_dt_n - mean_dt * mean_dt)
                    jitter_ms = (var ** 0.5) * 1000.0
                emit(
                    "LOG",
                    "FRAME pace: idx=%d loop=%.0fms avg_fps=%.1f jitter=%.0fms "
                    "worst_dt=%.0fms domain_busy=%s path=%s"
                    % (
                        frame_idx,
                        loop_ms,
                        avg_fps,
                        jitter_ms,
                        frame_dt_max * 1000.0,
                        "yes" if (domain_worker is not None and domain_worker.busy()) else "no",
                        box_backend,
                    ),
                )
                if args.profile_stages and stage_ms:
                    emit(
                        "LOG",
                        "stage avg/worst ms: %s"
                        % " ".join(
                            "%s=%.1f/%.0f" % (k, v / max(frame_dt_n, 1), stage_worst.get(k, 0.0))
                            for k, v in sorted(stage_ms.items())
                        ),
                    )
                    stage_ms.clear()
                    stage_worst.clear()
                last_frame_log = wall_now
                frame_dt_sum = 0.0
                frame_dt_sq_sum = 0.0
                frame_dt_max = 0.0
                frame_dt_n = 0

            if snapshot[0] and last_display is not None:
                snap = os.path.join(save_dir, "waterfall_snap_%d.jpg" % int(time.time()))
                snap_bgr = last_display
                if args.frame_inner_only:
                    snap_bgr = draw_waterfall_axes(
                        last_display,
                        fs=fs,
                        fft_size=256,
                        center_freq=center_freq_hz,
                        frame_idx=frame_idx,
                        total_frames=total,
                        time_scale=args.time_scale,
                        frame_gap=args.frame_gap,
                        display_mode=args.display_mode,
                    )
                cv2.imwrite(snap, snap_bgr)
                emit("SNAP", snap)
                snapshot[0] = False

            frame_idx += 1
            # Absolute deadline instead of "delay minus work": per-frame sleep
            # rounding on Windows (~1-15ms) otherwise drifts the effective FPS
            # permanently below target and shows up as uneven scroll.
            next_deadline = (next_deadline + delay) if next_deadline else (loop_start + delay)
            sleep_t = next_deadline - time.time()
            if sleep_t > 0:
                time.sleep(sleep_t)
            elif sleep_t < -2.0 * delay:
                next_deadline = time.time()  # resync after a stall / pause
    finally:
        if live_cap is not None:
            try:
                live_cap.stop()
            except Exception:
                pass
        if aligned_worker is not None:
            aligned_worker.stop()
            try:
                from aligned_two_stage import emit_aligned_outputs

                pkt = aligned_worker.poll()
                while pkt is not None:
                    if use_drone_capture:
                        from drone_capture_demo import emit_drone_capture_outputs

                        emit_drone_capture_outputs(
                            emit,
                            pkt,
                            mode=args.mode,
                            conf_threshold=float(args.conf_threshold),
                            capture_jpeg_quality=int(args.capture_jpeg_quality),
                            capture_layout=str(args.capture_layout),
                            gallery_only_if_boxed=bool(args.gallery_only_if_boxed),
                            det_min=float(args.det_min),
                            state=drone_capture_state,
                        )
                    else:
                        from aligned_two_stage import emit_aligned_outputs

                        emit_aligned_outputs(
                            emit,
                            pkt,
                            mode=args.mode,
                            conf_threshold=float(args.conf_threshold),
                            jpeg_quality=max(55, int(args.jpeg_quality)),
                        )
                    pkt = aligned_worker.poll()
            except Exception:
                pass
        # Drain in-flight Identity results so --max-frames smoke tests still see DETECT
        if recog_worker is not None:
            drain_deadline = time.time() + 12.0
            idle_polls = 0
            while time.time() < drain_deadline:
                recog = recog_worker.poll()
                if recog is None:
                    if recog_worker.busy():
                        idle_polls = 0
                        time.sleep(0.1)
                        continue
                    idle_polls += 1
                    if idle_polls >= 3:
                        break
                    time.sleep(0.25)
                    continue
                idle_polls = 0
                backend = recog.backend or (
                    getattr(detector, "backend", "") if detector is not None else ""
                )
                labeled = [
                    d for d in recog.detections
                    if d.label
                    and d.cls_conf >= args.conf_threshold
                    and not getattr(d, "reject_reason", "")
                ]
                _updated, bind_logs = _apply_identity_result(
                    identity_by_id,
                    recog,
                    args.conf_threshold,
                    tracked=[(bb, tid) for tid, bb in last_sig_tracks.items()],
                    live_log_spec=None,
                    live_shape=None,
                    live_snr_min=args.live_label_snr_min,  # use crop_snr fallback in apply
                    allow_order_remap=False,
                )
                emit(
                    "LOG",
                    "identity: snap#%d IQ[%.3f-%.3f]s labeled=%d accepted=%d reject=%d %.0fms "
                    "identity_source=%s stage1=%s backend=%s path=snapshot_resnet"
                    % (
                        recog.snap_id,
                        recog.iq_t0,
                        recog.iq_t1,
                        len(labeled),
                        len(_updated),
                        int(getattr(recog, "reject_count", 0) or 0),
                        recog.infer_ms,
                        recog.identity_source or "snapshot",
                        recog.stage1 or "energy_track",
                        backend,
                    ),
                )
                if bind_logs:
                    emit("LOG", "track_bind: %s" % ";".join(bind_logs[:8]))
                det_payload = []
                for entry in _updated:
                    tid = int(entry["track_id"])
                    if tid <= 0:
                        continue
                    bbox_recog = list(map(int, entry.get("bbox_recog") or []))
                    if tid in last_sig_tracks:
                        bbox_track = list(last_sig_tracks[tid])
                    else:
                        cache_e = live_sigimg_cache.get(tid) or {}
                        bbox_track = list(cache_e["bbox"]) if cache_e.get("bbox") else bbox_recog
                    drain_shape = None
                    if last_sig_live_bgr is not None:
                        drain_shape = last_sig_live_bgr.shape
                    elif display is not None:
                        drain_shape = display.shape
                    if drain_shape is not None:
                        bbox_track = _display_track_bbox(bbox_track, drain_shape)
                    det_payload.append(
                        {
                            "track_id": tid,
                            "label": entry["label"],
                            "prob": round(float(entry["prob"]), 1),
                            "bbox": bbox_track,
                            "bbox_track": bbox_track,
                            "bbox_recog": bbox_recog,
                            "source": "identity",
                            "stage1": recog.stage1 or "energy_track",
                            "backend": backend or "energy_track",
                            "identity_source": entry.get("identity_source") or "snapshot",
                            "crop_snr_db": round(float(entry.get("crop_snr_db", -1)), 1),
                            "track_bind": entry.get("track_bind") or "none",
                            "mode": args.mode,
                        }
                    )
                if det_payload:
                    _emit_detect_payload(
                        det_payload,
                        0.0,
                        args.mode,
                        extra={
                            "snap_id": recog.snap_id,
                            "iq_t0": round(recog.iq_t0, 6),
                            "iq_t1": round(recog.iq_t1, 6),
                            "infer_ms": round(recog.infer_ms, 1),
                            "identity_source": recog.identity_source or "snapshot",
                            "reject_count": int(getattr(recog, "reject_count", 0) or 0),
                        },
                    )
                if _updated and emit_recog_sigimg and (time.time() - last_sig_snap) >= 0.2:
                    best_e = max(_updated, key=lambda e: (float(e["prob"]), int(e["track_id"])))
                    best_tid = int(best_e["track_id"])
                    bbox_tr = last_sig_tracks.get(best_tid)
                    cache_entry = live_sigimg_cache.get(best_tid) or {}
                    if bbox_tr is None:
                        bbox_tr = cache_entry.get("bbox")
                    emit_recog_sigimg(
                        recog,
                        jpeg_quality=max(55, args.jpeg_quality),
                        emit_fn=emit,
                        live_bgr=last_sig_live_bgr,
                        bbox_track=bbox_tr,
                        display_layout=args.sigimg_layout,
                        classifier=classifier,
                        live_cache_bgr=cache_entry.get("bgr"),
                        live_cache_bbox=cache_entry.get("bbox"),
                        override_track_id=best_tid,
                        live_snr_db=float(best_e.get("live_snr_db", -1)),
                        min_live_snr_db=args.live_label_snr_min,
                        live_log_spec=None,
                    )
                    last_sig_snap = time.time()
            recog_worker.stop()
        if domain_worker is not None:
            domain_worker.stop()

    emit("EXIT", "0")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        emit("ERROR", str(exc))
        emit("EXIT", "1")
        raise SystemExit(1)
