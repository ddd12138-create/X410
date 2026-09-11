#!/usr/bin/env python3
"""Plan B: aligned RFUAV two-stage on training-domain spectrogram; waterfall stays clean.

Detection runs async on ~0.1s IQ dwell (official render). Results go to SIGIMG + DETECT only
(no boxes projected onto the rolling waterfall).
"""

from __future__ import annotations

import base64
import json
import queue
import threading
import time
from typing import Any, Callable, Optional

try:
    import cv2
except ImportError:
    cv2 = None  # type: ignore

LogFn = Callable[[str], None]


def _live_iq_sample_range(stream, fs: float, n_total: int) -> tuple[int, int, float, float]:
    """IQ sample range [start, end) matching the rolling waterfall buffer on screen."""
    cursor = int(getattr(stream, "_small_cursor", 0))
    filled = int(getattr(stream, "_filled", 0)) or int(getattr(stream, "history", 384))
    fft_size = int(getattr(stream, "fft_size", 256))
    sample_end = min(n_total, max(0, cursor * fft_size))
    sample_start = max(0, min(sample_end, (cursor - filled) * fft_size))
    if sample_end <= sample_start:
        sample_start = max(0, sample_end - fft_size * max(16, filled))
    iq_t0 = float(sample_start) / float(fs)
    iq_t1 = float(sample_end) / float(fs)
    return sample_start, sample_end, iq_t0, iq_t1


def slice_iq_dwell(
    iq_path: str,
    stream,
    fs: float,
    duration_s: float,
    *,
    align_waterfall_visible: bool = False,
):
    """IQ window for recognition.

    align_waterfall_visible: same time span as left rolling waterfall (not fixed 0.1s).
    Otherwise: trailing duration_s ending at playback head (plan B sidebar).
    """
    from rfuav_snapshot_recog import iq_file_num_samples, read_iq_window

    fft_size = int(getattr(stream, "fft_size", 256))
    n_total = iq_file_num_samples(iq_path)
    min_samples = max(1024, fft_size * 16)

    if align_waterfall_visible:
        sample_start, sample_end, iq_t0, iq_t1 = _live_iq_sample_range(stream, fs, n_total)
    else:
        cursor = int(getattr(stream, "_small_cursor", 0))
        want = max(int(float(fs) * float(duration_s)), int(fft_size) * 8)
        if n_total < max(1024, want // 4):
            return None, 0, 0, 0.0, 0.0
        max_sf = max(1, n_total // fft_size)
        play_end = min(n_total, max(1, int((cursor / float(max_sf)) * n_total)))
        if play_end < want:
            sample_start = 0
            sample_end = min(n_total, want)
        else:
            sample_end = play_end
            sample_start = max(0, sample_end - want)
        iq_t0 = float(sample_start) / float(fs)
        iq_t1 = float(sample_end) / float(fs)

    if n_total < min_samples or sample_end - sample_start < min_samples // 4:
        return None, 0, 0, 0.0, 0.0

    iq = read_iq_window(iq_path, sample_start, sample_end - sample_start)
    return iq, sample_start, sample_end, iq_t0, iq_t1


def run_aligned_infer(
    two_stage,
    iq_path: str,
    stream,
    fs: float,
    duration_s: float,
    recog_out_w: int,
    recog_out_h: int,
    recog_nfft: int,
    recog_fft_size: int,
    max_time_rows: int,
    *,
    align_waterfall_visible: bool = False,
):
    from rfuav_snapshot_recog import render_rfuav_spectrogram_ex

    iq, sample_start, sample_end, iq_t0, iq_t1 = slice_iq_dwell(
        iq_path,
        stream,
        fs,
        duration_s,
        align_waterfall_visible=align_waterfall_visible,
    )
    if iq is None or len(iq) < 64:
        return None
    dwell_s = max(1e-6, (sample_end - sample_start) / float(fs))
    recog_bgr, _spec = render_rfuav_spectrogram_ex(
        iq,
        fs=float(fs),
        nfft=int(recog_nfft),
        duration_time=float(dwell_s),
        out_size=(int(recog_out_w), int(recog_out_h)),
        fft_size=int(recog_fft_size),
        max_time_rows=int(max_time_rows or 2048),
    )
    result = two_stage.infer_image(recog_bgr)
    return {
        "result": result,
        "iq_t0": iq_t0,
        "iq_t1": iq_t1,
        "sample_start": sample_start,
        "sample_end": sample_end,
        "key": (int(sample_start), int(sample_end)),
    }


class AlignedDetectWorker:
    """Async aligned two-stage; drop-old keep-new (never block waterfall encode)."""

    def __init__(
        self,
        two_stage,
        iq_path: str,
        fs: float = 100e6,
        duration_s: float = 0.1,
        recog_out_w: int = 640,
        recog_out_h: int = 480,
        recog_nfft: int = 1024,
        recog_fft_size: int = 256,
        max_time_rows: int = 2048,
        align_waterfall_visible: bool = False,
        log_fn: Optional[LogFn] = None,
    ):
        self._two_stage = two_stage
        self.iq_path = iq_path
        self.fs = float(fs)
        self.duration_s = float(duration_s)
        self.recog_out_w = int(recog_out_w)
        self.recog_out_h = int(recog_out_h)
        self.recog_nfft = int(recog_nfft)
        self.recog_fft_size = int(recog_fft_size)
        self.max_time_rows = int(max_time_rows)
        self.align_waterfall_visible = bool(align_waterfall_visible)
        self._log = log_fn or (lambda _m: None)
        self._in_q: queue.Queue = queue.Queue(maxsize=1)
        self._out_q: queue.Queue = queue.Queue(maxsize=2)
        self._stop = threading.Event()
        self.drop_count = 0
        self._inflight = False
        self._worker = threading.Thread(
            target=self._run, daemon=True, name="aligned-two-stage"
        )
        self._worker.start()

    def busy(self) -> bool:
        return bool(self._inflight)

    def submit(
        self,
        *,
        stream,
        live_t0: float,
        live_t1: float,
        frame_idx: int,
        snap_id: int,
        energy_db: float = 0.0,
    ) -> bool:
        item = {
            "stream": stream,
            "live_t0": float(live_t0),
            "live_t1": float(live_t1),
            "frame_idx": int(frame_idx),
            "snap_id": int(snap_id),
            "energy_db": float(energy_db),
        }
        try:
            self._in_q.put_nowait(item)
            return True
        except queue.Full:
            try:
                self._in_q.get_nowait()
                self.drop_count += 1
            except queue.Empty:
                pass
            try:
                self._in_q.put_nowait(item)
                return True
            except queue.Full:
                self.drop_count += 1
                return False

    def poll(self) -> Optional[dict]:
        newest = None
        while True:
            try:
                newest = self._out_q.get_nowait()
            except queue.Empty:
                break
        return newest

    def stop(self) -> None:
        self._stop.set()
        try:
            self._in_q.put_nowait(None)
        except queue.Full:
            pass

    def _run(self) -> None:
        while not self._stop.is_set():
            try:
                item = self._in_q.get(timeout=0.25)
            except queue.Empty:
                continue
            if item is None:
                break
            self._inflight = True
            t0 = time.perf_counter()
            try:
                out = run_aligned_infer(
                    self._two_stage,
                    self.iq_path,
                    item["stream"],
                    self.fs,
                    self.duration_s,
                    self.recog_out_w,
                    self.recog_out_h,
                    self.recog_nfft,
                    self.recog_fft_size,
                    self.max_time_rows,
                    align_waterfall_visible=self.align_waterfall_visible,
                )
                infer_ms = (time.perf_counter() - t0) * 1000.0
                if out is None:
                    payload = {
                        "ok": False,
                        "snap_id": item["snap_id"],
                        "frame_idx": item["frame_idx"],
                        "live_t0": item["live_t0"],
                        "live_t1": item["live_t1"],
                        "energy_db": item["energy_db"],
                        "infer_ms": infer_ms,
                    }
                else:
                    payload = {
                        "ok": True,
                        "snap_id": item["snap_id"],
                        "frame_idx": item["frame_idx"],
                        "live_t0": item["live_t0"],
                        "live_t1": item["live_t1"],
                        "energy_db": item["energy_db"],
                        "infer_ms": infer_ms,
                        **out,
                    }
                try:
                    self._out_q.put_nowait(payload)
                except queue.Full:
                    try:
                        self._out_q.get_nowait()
                    except queue.Empty:
                        pass
                    try:
                        self._out_q.put_nowait(payload)
                    except queue.Full:
                        pass
            except Exception as exc:
                self._log("aligned infer failed: %s" % exc)
            finally:
                self._inflight = False


def _detections_from_result(result, conf_threshold: float) -> list[dict]:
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
                "source": "aligned_two_stage",
                "stage1": "yolo",
                "backend": "aligned_two_stage",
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
                    "source": "aligned_two_stage",
                    "backend": "aligned_two_stage",
                    "project_ok": False,
                }
            )
    return dets


def emit_aligned_outputs(
    emit_fn: Callable[[str, str], None],
    packet: dict,
    *,
    mode: str,
    conf_threshold: float,
    jpeg_quality: int = 55,
) -> None:
    """Emit SIGIMG (detection panel JPEG) + DETECT JSON for plan B."""
    if not packet.get("ok"):
        emit_fn(
            "DETECT",
            json.dumps(
                {
                    "count": 0,
                    "detections": [],
                    "energy_db": round(float(packet.get("energy_db", 0)), 1),
                    "mode": mode,
                    "source": "aligned_two_stage",
                    "project_ok": False,
                    "primary_label": "noise",
                    "primary_conf": 0.0,
                    "infer_ms": round(float(packet.get("infer_ms", 0)), 1),
                    "snap_id": packet.get("snap_id"),
                    "iq_t0": None,
                    "iq_t1": None,
                    "live_t0": round(float(packet.get("live_t0", 0)), 6),
                    "live_t1": round(float(packet.get("live_t1", 0)), 6),
                },
                separators=(",", ":"),
            ),
        )
        return

    result = packet["result"]
    iq_t0 = float(packet["iq_t0"])
    iq_t1 = float(packet["iq_t1"])
    live_t0 = float(packet["live_t0"])
    live_t1 = float(packet["live_t1"])
    energy_db = float(packet.get("energy_db", 0))
    infer_ms = float(packet.get("infer_ms", result.infer_ms))

    dets = _detections_from_result(result, conf_threshold)
    detect_payload: dict[str, Any] = {
        "count": len(dets),
        "detections": dets,
        "energy_db": round(energy_db, 1),
        "mode": mode,
        "source": "aligned_two_stage",
        "project_ok": False,
        "primary_label": str(result.primary_label),
        "primary_conf": round(float(result.primary_conf), 1),
        "infer_ms": round(infer_ms, 1),
        "snap_id": packet.get("snap_id"),
        "iq_t0": round(iq_t0, 6),
        "iq_t1": round(iq_t1, 6),
        "live_t0": round(live_t0, 6),
        "live_t1": round(live_t1, 6),
        "n_boxes": len(result.boxes or []),
    }
    emit_fn("DETECT", json.dumps(detect_payload, separators=(",", ":")))

    bgr = result.annotated_bgr
    if bgr is None or cv2 is None:
        return
    q = max(40, min(int(jpeg_quality), 85))
    ok, enc = cv2.imencode(".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), q])
    if not ok:
        return
    sig_payload = {
        "jpeg": base64.b64encode(enc.tobytes()).decode("ascii"),
        "label": str(result.primary_label),
        "prob": round(float(result.primary_conf), 1),
        "track_id": 0,
        "layout": "detection_panel",
        "project_ok": False,
        "source": "aligned_two_stage",
        "iq_t0": round(iq_t0, 6),
        "iq_t1": round(iq_t1, 6),
        "live_t0": round(live_t0, 6),
        "live_t1": round(live_t1, 6),
        "infer_ms": round(infer_ms, 1),
        "n_boxes": len(result.boxes or []),
        "energy_db": round(energy_db, 1),
        "snap_id": packet.get("snap_id"),
    }
    emit_fn("SIGIMG", json.dumps(sig_payload, separators=(",", ":")))
