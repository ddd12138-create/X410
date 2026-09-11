#!/usr/bin/env python3
"""Demo hero panel for drone_capture mode (official spectrogram + YOLO/ResNet, hero_stack layout)."""

from __future__ import annotations

import base64
import json
from dataclasses import dataclass, field
from typing import Any, Callable, Optional

try:
    import cv2
    import numpy as np
except ImportError:
    cv2 = None  # type: ignore
    np = None  # type: ignore

LogFn = Callable[[str], None]


def _box_iou(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> float:
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0:
        return 0.0
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0


def _pad_xyxy(
    x1: float, y1: float, x2: float, y2: float, pad_frac: float, w: int, h: int
) -> tuple[int, int, int, int]:
    bw, bh = x2 - x1, y2 - y1
    px, py = bw * pad_frac, bh * pad_frac
    return (
        max(0, int(x1 - px)),
        max(0, int(y1 - py)),
        min(w, int(x2 + px)),
        min(h, int(y2 + py)),
    )


def build_hero_panel(
    annotated_bgr: "np.ndarray",
    boxes: list,
    label: str,
    prob: float,
    iq_t0: float,
    iq_t1: float,
    infer_ms: float,
    layout: str = "hero_stack",
    *,
    snap_id: Optional[int] = None,
) -> "np.ndarray":
    """Stack annotated full spectrogram (top) + zoomed best-det box crop (bottom) with top bar."""
    if cv2 is None or np is None:
        raise ImportError("opencv-python and numpy required")
    if layout != "hero_stack":
        return annotated_bgr.copy()

    h, w = annotated_bgr.shape[:2]
    top_h = max(1, h // 2)
    bottom_h = h - top_h
    panel_w = w

    top = cv2.resize(annotated_bgr, (panel_w, top_h), interpolation=cv2.INTER_AREA)

    bottom = np.zeros((bottom_h, panel_w, 3), dtype=np.uint8)
    bottom[:] = (14, 14, 18)

    best = None
    if boxes:
        best = max(boxes, key=lambda b: float(getattr(b, "det_conf", 0) or 0))
    if best is not None:
        x1, y1, x2, y2 = best.xyxy
        cx1, cy1, cx2, cy2 = _pad_xyxy(x1, y1, x2, y2, 0.15, w, h)
        crop = annotated_bgr[cy1:cy2, cx1:cx2]
        if crop.size > 0:
            ch, cw = crop.shape[:2]
            scale = panel_w / max(1, cw)
            zh = max(1, min(bottom_h, int(ch * scale)))
            zoom = cv2.resize(crop, (panel_w, zh), interpolation=cv2.INTER_LINEAR)
            y0 = (bottom_h - zh) // 2
            bottom[y0 : y0 + zh, :] = zoom
            bar_y = y0 + zh - 36
            if bar_y >= 0:
                cv2.rectangle(bottom, (0, bar_y), (panel_w, bar_y + 32), (30, 30, 30), -1)
                cls = str(getattr(best, "class_name", "") or getattr(best, "label", "") or label)
                conf = float(getattr(best, "cls_conf", 0) or prob)
                if conf <= 1.0:
                    conf *= 100.0
                cv2.putText(
                    bottom,
                    f"{cls}  {conf:.0f}%",
                    (12, bar_y + 22),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.65,
                    (0, 220, 255),
                    2,
                    cv2.LINE_AA,
                )

    out = np.vstack([top, bottom])

    bar_h = 34
    overlay = out.copy()
    cv2.rectangle(overlay, (0, 0), (panel_w, bar_h), (0, 0, 0), -1)
    cv2.addWeighted(overlay, 0.55, out, 0.45, 0, out)
    title = f"{label} {prob:.0f}%  ·  IQ [{iq_t0:.3f},{iq_t1:.3f}]s  ·  {infer_ms:.0f}ms"
    if snap_id is not None:
        title += f"  ·  #{snap_id}"
    cv2.putText(
        out,
        title,
        (10, 24),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.52,
        (230, 230, 230),
        1,
        cv2.LINE_AA,
    )
    return out


def encode_jpeg_b64(bgr: "np.ndarray", quality: int = 85) -> str:
    if cv2 is None:
        return ""
    q = max(50, min(int(quality), 95))
    ok, enc = cv2.imencode(".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), q])
    if not ok:
        return ""
    return base64.b64encode(enc.tobytes()).decode("ascii")


def encode_thumb_b64(bgr: "np.ndarray", thumb_w: int = 160, quality: int = 80) -> str:
    if cv2 is None or np is None:
        return ""
    h, w = bgr.shape[:2]
    if w <= 0 or h <= 0:
        return ""
    tw = max(32, int(thumb_w))
    th = max(1, int(h * tw / w))
    small = cv2.resize(bgr, (tw, th), interpolation=cv2.INTER_AREA)
    return encode_jpeg_b64(small, quality=quality)


@dataclass
class DroneCaptureState:
    """Dedup / gallery gating for CAPTURE publish."""

    last_published_iq_t0: float = -1e9
    last_hero_iq_t0: float = -1e9
    last_label: str = ""
    last_bbox: tuple[float, float, float, float] = (0.0, 0.0, 0.0, 0.0)
    iq_t0_eps: float = 0.05
    iou_same_thresh: float = 0.92

    def should_skip_iq_window(self, iq_t0: float) -> bool:
        return abs(float(iq_t0) - self.last_published_iq_t0) < self.iq_t0_eps

    def is_same_as_last_hero(
        self, label: str, bbox: Optional[tuple[float, float, float, float]]
    ) -> bool:
        if label != self.last_label:
            return False
        if bbox is None or self.last_bbox == (0.0, 0.0, 0.0, 0.0):
            return label == self.last_label and bbox is None
        return _box_iou(bbox, self.last_bbox) >= self.iou_same_thresh

    def note_published(self, iq_t0: float, label: str, bbox: Optional[tuple[float, float, float, float]]) -> None:
        self.last_published_iq_t0 = float(iq_t0)
        self.last_hero_iq_t0 = float(iq_t0)
        self.last_label = str(label)
        if bbox is not None:
            self.last_bbox = bbox

    def note_hero_refresh(self, iq_t0: float) -> None:
        self.last_hero_iq_t0 = float(iq_t0)


def _detections_from_result(result, conf_threshold: float, source: str) -> list[dict]:
    dets = []
    for i, b in enumerate(result.boxes or []):
        label = str(b.class_name or b.label or "")
        prob = float(b.cls_conf if b.cls_conf > 0 else b.det_conf * 100.0)
        dets.append(
            {
                "track_id": int(i + 1),
                "bbox": [int(v) for v in b.xyxy],
                "label": label,
                "prob": round(prob, 1),
                "source": source,
                "stage1": "yolo",
                "backend": source,
                "project_ok": False,
            }
        )
    if not dets and result.primary_label and result.primary_label != "noise":
        if float(result.primary_conf) >= conf_threshold:
            dets.append(
                {
                    "track_id": 1,
                    "bbox": [],
                    "label": str(result.primary_label),
                    "prob": round(float(result.primary_conf), 1),
                    "source": source,
                    "backend": source,
                    "project_ok": False,
                }
            )
    return dets


def _best_det_box(result) -> Optional[tuple[float, float, float, float]]:
    if not result or not result.boxes:
        return None
    best = max(result.boxes, key=lambda b: float(b.det_conf or 0))
    return tuple(float(v) for v in best.xyxy)


def emit_drone_capture_outputs(
    emit_fn: Callable[[str, str], None],
    packet: dict,
    *,
    mode: str,
    conf_threshold: float,
    capture_jpeg_quality: int = 85,
    capture_layout: str = "hero_stack",
    gallery_only_if_boxed: bool = True,
    det_min: float = 0.25,
    state: Optional[DroneCaptureState] = None,
) -> None:
    """Emit DETECT + CAPTURE (no SIGIMG)."""
    source = "drone_capture"
    st = state or DroneCaptureState()

    if not packet.get("ok"):
        detect_payload = {
            "count": 0,
            "detections": [],
            "energy_db": round(float(packet.get("energy_db", 0)), 1),
            "mode": mode,
            "source": source,
            "project_ok": False,
            "primary_label": "noise",
            "primary_conf": 0.0,
            "infer_ms": round(float(packet.get("infer_ms", 0)), 1),
            "snap_id": packet.get("snap_id"),
            "iq_t0": None,
            "iq_t1": None,
            "live_t0": round(float(packet.get("live_t0", 0)), 6),
            "live_t1": round(float(packet.get("live_t1", 0)), 6),
            "publish": False,
        }
        emit_fn("DETECT", json.dumps(detect_payload, separators=(",", ":")))
        return

    result = packet["result"]
    iq_t0 = float(packet["iq_t0"])
    iq_t1 = float(packet["iq_t1"])
    infer_ms = float(packet.get("infer_ms", result.infer_ms))
    n_boxes = len(result.boxes or [])
    max_det = 0.0
    if result.boxes:
        max_det = max(float(b.det_conf or 0) for b in result.boxes)

    dets = _detections_from_result(result, conf_threshold, source)
    primary_label = str(result.primary_label)
    primary_conf = float(result.primary_conf)

    publish = True
    if gallery_only_if_boxed:
        publish = n_boxes >= 1 and max_det >= float(det_min) and primary_label != "noise"
    if publish and st.should_skip_iq_window(iq_t0):
        publish = False

    best_bbox = _best_det_box(result)
    hero_only_refresh = False
    if publish and st.is_same_as_last_hero(primary_label, best_bbox):
        hero_only_refresh = True

    detect_payload: dict[str, Any] = {
        "count": len(dets),
        "detections": dets,
        "energy_db": round(float(packet.get("energy_db", 0)), 1),
        "mode": mode,
        "source": source,
        "project_ok": False,
        "primary_label": primary_label,
        "primary_conf": round(primary_conf, 1),
        "infer_ms": round(infer_ms, 1),
        "snap_id": packet.get("snap_id"),
        "iq_t0": round(iq_t0, 6),
        "iq_t1": round(iq_t1, 6),
        "live_t0": round(float(packet.get("live_t0", 0)), 6),
        "live_t1": round(float(packet.get("live_t1", 0)), 6),
        "n_boxes": n_boxes,
        "publish": publish and not hero_only_refresh,
        "hero_refresh": hero_only_refresh,
    }
    emit_fn("DETECT", json.dumps(detect_payload, separators=(",", ":")))

    jpeg_b64 = ""
    thumb_b64 = ""
    if publish and cv2 is not None and result.annotated_bgr is not None:
        hero = build_hero_panel(
            result.annotated_bgr,
            result.boxes or [],
            primary_label,
            primary_conf,
            iq_t0,
            iq_t1,
            infer_ms,
            layout=capture_layout,
            snap_id=packet.get("snap_id"),
        )
        jpeg_b64 = encode_jpeg_b64(hero, capture_jpeg_quality)
        thumb_b64 = encode_thumb_b64(hero)

    cap_payload = {
        **detect_payload,
        "jpeg": jpeg_b64,
        "thumb_jpeg": thumb_b64,
        "layout": capture_layout,
        "label": primary_label,
        "prob": round(primary_conf, 1),
    }
    if publish:
        if hero_only_refresh:
            st.note_hero_refresh(iq_t0)
            cap_payload["publish"] = False
            cap_payload["hero_refresh"] = True
        else:
            st.note_published(iq_t0, primary_label, best_bbox)
            cap_payload["publish"] = True
    else:
        cap_payload["publish"] = False

    if jpeg_b64 or cap_payload.get("publish") or cap_payload.get("hero_refresh"):
        emit_fn("CAPTURE", json.dumps(cap_payload, separators=(",", ":")))


def smoke_test_hero(out_path: str) -> int:
    """Optional CLI smoke: solid panel + fake box geometry."""
    if cv2 is None or np is None:
        print("opencv/numpy missing")
        return 1
    from pathlib import Path

    from rfuav_two_stage import DetBox

    bgr = np.zeros((720, 960, 3), dtype=np.uint8)
    bgr[:] = (40, 50, 60)
    cv2.rectangle(bgr, (200, 180), (760, 520), (0, 200, 255), 2)
    boxes = [DetBox(xyxy=(200.0, 180.0, 760.0, 520.0), det_conf=0.88, class_name="DJIMINI4PRO", cls_conf=92.0)]
    hero = build_hero_panel(bgr, boxes, "DJIMINI4PRO", 92.0, 1.234, 1.334, 45.0)
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(out_path, hero)
    print("wrote", out_path)
    return 0


if __name__ == "__main__":
    import os
    import sys

    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    if root not in sys.path:
        sys.path.insert(0, root)
    out = os.path.join(root, "results", "_hero_test.jpg")
    if len(sys.argv) > 1:
        out = sys.argv[1]
    raise SystemExit(smoke_test_hero(out))
