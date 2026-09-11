#!/usr/bin/env python3
"""Export high-quality RFUAV demo MP4 from IQ (aligned with abstract/example.gif).

Default classifier weights: Spectrum HF ResNet50 (5-class), not YunZhuo stage2.pth.
Override via --cla-weight / --cfg / --det-weight or SPECTRUM_* env vars.
"""

from __future__ import annotations

import argparse
import glob
import io
import json
import os
import sys
import types

os.environ.setdefault("PYTHONNOUSERSITE", "1")
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

# Spectrum/tools/export_demo_video.py → Spectrum root
SPECTRUM_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RFUAV_DIR = os.environ.get("RFUAV_ROOT", "").strip() or os.path.join(SPECTRUM_DIR, "RFUAV")
PROJ = RFUAV_DIR if os.path.isdir(RFUAV_DIR) else SPECTRUM_DIR
sys.path.insert(0, SPECTRUM_DIR)
sys.path.insert(0, PROJ)
sys.path.insert(0, os.path.join(PROJ, "utils"))

_DEFAULT_SPECTRUM = SPECTRUM_DIR


def _first_file(*paths):
    for p in paths:
        if p and os.path.isfile(p):
            return os.path.abspath(p)
    return None


def spectrum_root():
    env = os.environ.get("SPECTRUM_ROOT", "").strip()
    if env and os.path.isdir(env):
        return os.path.abspath(env)
    if os.path.isdir(_DEFAULT_SPECTRUM):
        return os.path.abspath(_DEFAULT_SPECTRUM)
    return None


def resolve_cla_weight(cli=None):
    """Prefer Spectrum HF ResNet50; never default to YunZhuo stage2.pth."""
    sp = spectrum_root()
    hit = _first_file(
        cli,
        os.environ.get("SPECTRUM_CLA_WEIGHT", "").strip(),
        os.path.join(sp, "weights", "weight", "exp1", "ResNet50.pth") if sp else None,
    )
    if hit:
        return hit
    raise FileNotFoundError(
        "Missing Spectrum HF ResNet50 classifier weights. "
        "Expected Spectrum/weights/weight/exp1/ResNet50.pth "
        "(run: python tools/download_rfuav_weights.py)."
    )


def resolve_cfg(cli=None):
    sp = spectrum_root()
    hit = _first_file(
        cli,
        os.environ.get("SPECTRUM_CFG", "").strip(),
        os.path.join(sp, "configs", "inference_rfuav5.yaml") if sp else None,
        os.path.join(sp, "inference_rfuav5.yaml") if sp else None,
    )
    if hit:
        return hit
    raise FileNotFoundError("Missing 5-class inference yaml (configs/inference_rfuav5.yaml).")


def resolve_det_weight(cli=None):
    sp = spectrum_root()
    hit = _first_file(
        cli,
        os.environ.get("SPECTRUM_DET_WEIGHT", "").strip(),
        os.path.join(sp, "weights", "weight", "RFUAV_stage1.pt") if sp else None,
    )
    return hit


def patch_pretrained():
    import utils.benchmark as benchmark
    import utils.model_factory as model_factory

    orig = model_factory.model_init_

    def no_pretrain(model_name, num_class, pretrained=True):
        return orig(model_name, num_class, pretrained=False)

    model_factory.model_init_ = no_pretrain
    benchmark.model_init_ = no_pretrain


def patch_yolo():
    from utils.DetModels import yolo

    models = types.ModuleType("models")
    models.yolo = yolo.model
    models.common = yolo.common
    sys.modules["models"] = models
    sys.modules["models.yolo"] = yolo.model
    sys.modules["models.common"] = yolo.common


def _desktop_dir():
    home = os.path.expanduser("~")
    for cand in (
        os.path.join(home, "Desktop"),
        os.path.join(home, "OneDrive", "Desktop"),
        os.path.join(os.environ.get("USERPROFILE", home), "Desktop"),
    ):
        if os.path.isdir(cand):
            return cand
    return home


def pick_iq(iq_arg):
    if iq_arg and os.path.isfile(iq_arg):
        return iq_arg
    # Prefer Spectrum HF 5-class DJI packs (match ResNet50), not YunZhuo.
    sp = spectrum_root()
    iq_root = os.path.join(os.path.dirname(sp), "IQ_dataset", "RFUAV") if sp else None
    preferred = []
    if iq_root and os.path.isdir(iq_root):
        preferred.extend(
            [
                os.path.join(
                    iq_root,
                    "DJIMINI4PRO",
                    "DJI MINI4 PRO",
                    "VTSBW=10",
                    "pack1_0-1s.iq",
                ),
                os.path.join(
                    iq_root,
                    "DJIMAVIC3PRO",
                    "DJI MAVIC3 PRO",
                    "VTSBW=10",
                    "pack1_0-1s.iq",
                ),
                os.path.join(
                    iq_root, "DJIMINI3", "DJI MINI3", "VTSBW=10", "pack2_0-1s.iq"
                ),
            ]
        )
        preferred.extend(
            sorted(
                glob.glob(
                    os.path.join(iq_root, "**", "VTSBW=10", "pack*_0-1s.iq"),
                    recursive=True,
                )
            )
        )
    for path in preferred:
        if path and os.path.isfile(path):
            return os.path.abspath(path)
    for pattern in (
        os.path.join(PROJ, "example", "source", "*.iq"),
        os.path.join(PROJ, "example", "source", "YUNZHUO H16", "*.iq"),
    ):
        hits = sorted(glob.glob(pattern))
        if hits:
            return hits[0]
    raise FileNotFoundError("No IQ file found; pass --iq")


def update_sample_json(cla_weight, det_weight, infer_yaml):
    sample = {
        "detector": {"model_name": "yolov5", "weight_path": det_weight or ""},
        "classifier": {"weight_path": cla_weight, "cfg": infer_yaml},
        "target_dir": os.path.join(PROJ, "example", "source", "YUNZHUO H16"),
        "save_dir": os.path.join(PROJ, "res"),
    }
    path = os.path.join(PROJ, "example", "two_stage", "sample.json")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(sample, f, indent=4)


def preprocess_bgr(classifier, bgr):
    from PIL import Image
    import cv2

    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    buf = io.BytesIO()
    Image.fromarray(rgb).save(buf, format="JPEG", quality=95)
    buf.seek(0)
    return classifier.preprocess(buf)


def classify_crop(classifier, frame, bbox):
    import cv2
    import torch

    crop = frame
    if bbox is not None:
        x1, y1, x2, y2 = map(int, bbox)
        if (x2 - x1) >= 20 and (y2 - y1) >= 10:
            patch = frame[y1:y2, x1:x2]
            if patch.size:
                crop = patch
    with torch.no_grad():
        prob, label = classifier.forward(preprocess_bgr(classifier, crop))
    return prob, label


def class_id_for_label(classifier, label):
    names = getattr(classifier, "cfg", {}).get("class_names", {})
    if isinstance(names, dict):
        for name, idx in names.items():
            if name == label or name.replace("-", " ") == label.replace("-", " "):
                return int(idx)
    return 0


def decode_frame(img_buffer):
    import cv2
    import numpy as np

    if isinstance(img_buffer, io.BytesIO):
        img_buffer.seek(0)
        data = img_buffer.read()
    else:
        data = img_buffer
    arr = np.frombuffer(data, dtype=np.uint8)
    bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if bgr is None:
        raise RuntimeError("Failed to decode spectrogram frame")
    return bgr


class ExportAnnotator:
    """Boxes = desktop RFUAV_demo_export.mp4; labels stick and follow.

    Detection matches the Jul-29 export that wrote RFUAV_demo_export.mp4:
      detect_official_tracked_bboxes(..., max_boxes=24, burst_mode=True)
    Geometry is always the current-frame energy box (no coasted empty boxes).
    Tracking only carries class chips across frames so labels translate with the
    scrolled signal instead of re-indexing / flickering every frame.
    """

    def __init__(
        self,
        classifier,
        frame_gap,
        bbox_percentile=68,
        snr_min_db=1.2,
        conf_threshold=8.0,
        classify_every=3,
        confirm_frames=1,
        max_tracks=24,
    ):
        self.classifier = classifier
        self.frame_gap = int(frame_gap)
        self.bbox_percentile = int(bbox_percentile)
        self.snr_min_db = float(snr_min_db)
        self.conf_threshold = float(conf_threshold)
        self.classify_every = max(1, int(classify_every))
        self.confirm_frames = max(1, int(confirm_frames))
        self.max_tracks = max(4, int(max_tracks))
        self.frame_idx = 0
        self._next_id = 1
        self.tracks = {}

    @staticmethod
    def _iou(a, b):
        ax1, ay1, ax2, ay2 = [float(v) for v in a]
        bx1, by1, bx2, by2 = [float(v) for v in b]
        ix1, iy1 = max(ax1, bx1), max(ay1, by1)
        ix2, iy2 = min(ax2, bx2), min(ay2, by2)
        iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
        inter = iw * ih
        if inter <= 0:
            return 0.0
        area_a = max(1.0, (ax2 - ax1) * (ay2 - ay1))
        area_b = max(1.0, (bx2 - bx1) * (by2 - by1))
        return inter / (area_a + area_b - inter)

    def _update_identity(self, track, label, prob, cid):
        """Sticky chip: latch fast, hard to switch (anti-flicker)."""
        prob = float(prob)
        if not track.get("label"):
            if label == track.get("pending_label"):
                track["pending_count"] = int(track.get("pending_count", 0)) + 1
                track["pending_prob"] = 0.5 * float(track.get("pending_prob", prob)) + 0.5 * prob
                track["pending_cid"] = int(cid)
            else:
                track["pending_label"] = label
                track["pending_count"] = 1
                track["pending_prob"] = prob
                track["pending_cid"] = int(cid)
            if int(track["pending_count"]) >= self.confirm_frames:
                track["label"] = track["pending_label"]
                track["prob"] = float(track["pending_prob"])
                track["display_prob"] = round(track["prob"] / 5.0) * 5.0
                track["cid"] = int(track.get("pending_cid", cid))
                track["pending_label"] = ""
                track["pending_count"] = 0
            return
        if label == track.get("label"):
            track["prob"] = 0.90 * float(track.get("prob", 0.0)) + 0.10 * prob
            track["cid"] = int(cid)
            shown = float(track.get("display_prob", track["prob"]))
            if abs(track["prob"] - shown) >= 5.0:
                track["display_prob"] = round(track["prob"] / 5.0) * 5.0
            track["pending_label"] = ""
            track["pending_count"] = 0
            return
        if label == track.get("pending_label"):
            track["pending_count"] = int(track.get("pending_count", 0)) + 1
            track["pending_prob"] = prob
            track["pending_cid"] = int(cid)
        else:
            track["pending_label"] = label
            track["pending_count"] = 1
            track["pending_prob"] = prob
            track["pending_cid"] = int(cid)
        # Need several agrees to change class — stops FPV/Mini4 flicker.
        if int(track["pending_count"]) >= max(3, self.confirm_frames + 2):
            track["label"] = label
            track["prob"] = prob
            track["display_prob"] = round(prob / 5.0) * 5.0
            track["cid"] = int(cid)
            track["pending_label"] = ""
            track["pending_count"] = 0

    def _associate(self, raw, time_bins, img_w):
        """Bind sticky identities to current raw boxes via scrolled IoU."""
        shift = -float(self.frame_gap) / max(float(time_bins), 1.0) * float(img_w)
        preds = {}
        for tid, tr in self.tracks.items():
            b = tr["bbox"]
            preds[tid] = (b[0] + shift, b[1], b[2] + shift, b[3])

        pairs = []
        for di, box in enumerate(raw):
            for tid, pb in preds.items():
                iou = self._iou(pb, box)
                if iou < 0.12:
                    continue
                dy = abs(0.5 * (pb[1] + pb[3]) - 0.5 * (float(box[1]) + float(box[3])))
                dx = abs(0.5 * (pb[0] + pb[2]) - 0.5 * (float(box[0]) + float(box[2])))
                # Reject large rightward jumps (new burst stealing old identity).
                if 0.5 * (float(box[0]) + float(box[2])) > 0.5 * (pb[0] + pb[2]) + 0.12 * float(img_w):
                    continue
                pairs.append((iou, -dy, -dx, tid, di))
        pairs.sort(key=lambda x: (-x[0], -x[1], -x[2]))

        used_t, used_d = set(), set()
        assigned = {}
        for _iou, _dy, _dx, tid, di in pairs:
            if tid in used_t or di in used_d:
                continue
            used_t.add(tid)
            used_d.add(di)
            assigned[di] = tid

        new_tracks = {}
        for di, box in enumerate(raw):
            bb = [float(v) for v in box]
            if di in assigned:
                tid = assigned[di]
                tr = self.tracks[tid]
                tr["bbox"] = bb
                new_tracks[tid] = tr
            else:
                tid = self._next_id
                self._next_id += 1
                new_tracks[tid] = {
                    "bbox": bb,
                    "label": "",
                    "prob": 0.0,
                    "display_prob": 0.0,
                    "cid": 0,
                    "pending_label": "",
                    "pending_count": 0,
                    "pending_prob": 0.0,
                    "pending_cid": 0,
                }
        self.tracks = new_tracks
        return [(tuple(int(v) for v in tr["bbox"]), tid) for tid, tr in self.tracks.items()]

    def annotate(self, bgr, spectrogram):
        import cv2
        import numpy as np
        from graphic.RawDataProcessor import bbox_snr_db
        from utils.TwoStagesDetector import (
            annotate_signal_bbox,
            detect_rfuav_demo_export_bboxes,
        )

        out = bgr.copy()
        _h, w = out.shape[:2]
        time_bins = int(np.asarray(spectrogram).shape[0])
        # Same gates as Desktop RFUAV_demo_export.mp4.
        label_snr = max(float(self.snr_min_db), 1.0)
        conf_gate = float(self.conf_threshold)
        do_classify = (self.frame_idx % self.classify_every) == 0

        # Frozen Jul-29 box pipeline (identical to RFUAV_demo_export.mp4).
        raw = detect_rfuav_demo_export_bboxes(
            spectrogram,
            out.shape,
            scroll_cols=self.frame_gap,
            min_snr_db=self.snr_min_db,
            percentile=self.bbox_percentile,
            max_boxes=24,
        )

        drawn = self._associate(raw, time_bins, w)

        for bbox, tid in drawn:
            snr = bbox_snr_db(spectrogram, bbox, out.shape)
            if snr < self.snr_min_db:
                self.tracks.pop(int(tid), None)
                continue
            tr = self.tracks.get(int(tid))
            if tr is None:
                continue

            if do_classify:
                prob, label = classify_crop(self.classifier, out, bbox)
                # Match reference: show chips when SNR ok; soft conf for first latch.
                if label and snr >= label_snr and float(prob) >= conf_gate:
                    cid = class_id_for_label(self.classifier, label)
                    self._update_identity(tr, label, prob, cid)

            if tr.get("label"):
                # tight_attach: chip glued to box top — follows as box scrolls.
                annotate_signal_bbox(
                    out,
                    bbox,
                    tr["label"],
                    class_id=int(tr.get("cid", 0)),
                    probability=float(tr.get("display_prob", tr.get("prob", 0.0))),
                    style="official",
                    label_slot=0,
                    tight_attach=True,
                )
            else:
                x1, y1, x2, y2 = map(int, bbox)
                cv2.rectangle(
                    out,
                    (x1, y1),
                    (x2, y2),
                    (0, 220, 255),
                    max(2, out.shape[1] // 480),
                    cv2.LINE_AA,
                )

        self.frame_idx += 1
        return out


def annotate_frame(
    bgr,
    spectrogram,
    classifier,
    detector,
    mode,
    conf_threshold,
    frame_gap,
    bbox_percentile,
    snr_min_db,
    annotator=None,
):
    """Backward-compatible wrapper; prefer ExportAnnotator for sticky labels."""
    _ = (detector, mode)
    if annotator is None:
        annotator = ExportAnnotator(
            classifier,
            frame_gap=frame_gap,
            bbox_percentile=bbox_percentile,
            snr_min_db=snr_min_db,
            conf_threshold=conf_threshold,
        )
    return annotator.annotate(bgr, spectrogram)


def open_video_writer(path, width, height, fps):
    import cv2

    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    for codec in ("mp4v", "avc1", "XVID"):
        fourcc = cv2.VideoWriter_fourcc(*codec)
        writer = cv2.VideoWriter(path, fourcc, fps, (width, height))
        if writer.isOpened():
            return writer
    raise RuntimeError("Failed to open VideoWriter for %s" % path)


def main():
    parser = argparse.ArgumentParser(description="Export RFUAV demo MP4 from IQ")
    parser.add_argument("--iq", default=None, help="IQ file path")
    parser.add_argument("--out", default=None, help="Output MP4 path (default: Desktop)")
    parser.add_argument(
        "--mode",
        choices=("single", "two_stage"),
        default="single",
        help="export overlay is always energy+ResNet (YOLO boxes never drawn)",
    )
    parser.add_argument("--fps", type=float, default=5.0)
    parser.add_argument(
        "--time-scale",
        type=int,
        default=8192,
        help="spectrogram depth (8192 denser; 39062 = official)",
    )
    parser.add_argument("--frame-gap", type=int, default=128)
    parser.add_argument("--width", type=int, default=1280)
    parser.add_argument("--height", type=int, default=720)
    parser.add_argument("--conf-threshold", type=float, default=8.0)
    parser.add_argument("--bbox-percentile", type=int, default=68)
    parser.add_argument("--snr-min-db", type=float, default=1.2)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument(
        "--duration-sec",
        type=float,
        default=30.0,
        help="target output length in seconds (used when --max-frames is 0)",
    )
    parser.add_argument(
        "--max-frames",
        type=int,
        default=0,
        help="0 = derive from --duration-sec * --fps (default ~30s)",
    )
    parser.add_argument(
        "--cla-weight",
        default=None,
        help="Classifier weights (default: Spectrum HF ResNet50.pth)",
    )
    parser.add_argument(
        "--cfg",
        default=None,
        help="Classifier yaml (default: Spectrum inference_rfuav5.yaml)",
    )
    parser.add_argument(
        "--det-weight",
        default=None,
        help="YOLO stage-1 weights (default: Spectrum RFUAV_stage1.pt)",
    )
    args = parser.parse_args()

    import cv2
    import torch
    from graphic.RawDataProcessor import draw_waterfall_axes, waterfall_spectrogram_optimized
    from utils.TwoStagesDetector import load_model_from_json
    from utils.benchmark import Classify_Model, Detection_Model

    torch.set_num_threads(min(4, os.cpu_count() or 4))

    iq_path = pick_iq(args.iq)
    stem = os.path.splitext(os.path.basename(iq_path))[0]
    out_path = args.out or os.path.join(_desktop_dir(), "RFUAV_demo_%s.mp4" % stem)

    cla_weight = resolve_cla_weight(args.cla_weight)
    cfg_yaml = resolve_cfg(args.cfg)
    det_weight = resolve_det_weight(args.det_weight)

    if "stage2.pth" in os.path.basename(cla_weight).lower():
        raise RuntimeError(
            "Refusing YunZhuo stage2.pth; use Spectrum HF ResNet50.pth "
            "(Spectrum/weights/weight/exp1/ResNet50.pth)."
        )

    print("IQ:", iq_path)
    print("Output:", out_path)
    print("Mode:", args.mode)
    print("Classifier:", cla_weight)
    print("CFG:", cfg_yaml)
    print("Detector:", det_weight or "(none)")

    if int(args.max_frames) <= 0:
        if float(args.duration_sec) > 0:
            args.max_frames = max(1, int(round(float(args.duration_sec) * float(args.fps))))
            print(
                "Target duration: ~%.1fs (%d frames @ %.1f fps)"
                % (float(args.duration_sec), int(args.max_frames), float(args.fps))
            )
        else:
            args.max_frames = 0
            print("Target duration: full IQ (all frames)")

    patch_pretrained()
    update_sample_json(cla_weight, det_weight, cfg_yaml)

    classifier = Classify_Model(cfg=cfg_yaml, weight_path=cla_weight, save=False)
    detector = None
    if args.mode == "two_stage":
        if not det_weight or not os.path.isfile(det_weight):
            raise FileNotFoundError(
                "two_stage mode needs detector weights (Spectrum RFUAV_stage1.pt)."
            )
        patch_yolo()
        det_cfg, _, _, _ = load_model_from_json(
            os.path.join(PROJ, "example", "two_stage", "sample.json")
        )
        if os.path.isfile(det_cfg["weight_path"]):
            detector = Detection_Model(cfg=det_cfg)

    print("Generating spectrogram frames (parallel FFT)...")
    frame_pairs = waterfall_spectrogram_optimized(
        iq_path,
        fft_size=256,
        fs=100e6,
        location="buffer",
        time_scale=args.time_scale,
        target_frame_gap=args.frame_gap,
        num_workers=args.workers,
        return_spectrograms=True,
        render_backend="cv2",
        render_width=args.width,
        render_height=args.height,
        max_frames=args.max_frames,
    )
    if not frame_pairs:
        raise RuntimeError("No frames generated from IQ data")

    total = len(frame_pairs)
    print(
        "Annotating %d frames (~%.1fs @ %.1f fps, RFUAV_demo_export boxes + sticky labels)..."
        % (total, total / max(float(args.fps), 1e-6), float(args.fps))
    )

    annotator = ExportAnnotator(
        classifier,
        frame_gap=args.frame_gap,
        bbox_percentile=args.bbox_percentile,
        snr_min_db=args.snr_min_db,
        conf_threshold=args.conf_threshold,
        classify_every=3,
        confirm_frames=1,
        max_tracks=24,
    )

    writer = None
    try:
        for frame_idx, (img_buffer, spectrogram) in enumerate(frame_pairs):
            bgr = decode_frame(img_buffer)
            display = annotate_frame(
                bgr,
                spectrogram,
                classifier,
                detector,
                args.mode,
                args.conf_threshold,
                args.frame_gap,
                args.bbox_percentile,
                args.snr_min_db,
                annotator=annotator,
            )
            display = draw_waterfall_axes(
                display,
                fs=100e6,
                fft_size=256,
                center_freq=2400e6,
                frame_idx=frame_idx,
                total_frames=total,
                time_scale=args.time_scale,
                frame_gap=args.frame_gap,
                display_mode="snapshot",
            )
            if writer is None:
                h, w = display.shape[:2]
                writer = open_video_writer(out_path, w, h, args.fps)
                print("Video writer: %dx%d @ %.1f fps" % (w, h, args.fps))
            writer.write(display)
            if (frame_idx + 1) % 10 == 0 or frame_idx + 1 == total:
                print("  wrote %d / %d" % (frame_idx + 1, total))
    finally:
        if writer is not None:
            writer.release()

    print("Saved:", out_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
