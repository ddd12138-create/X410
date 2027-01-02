#!/usr/bin/env python3
"""RFUAV Identity track: training-domain IQ snapshot -> optional YOLO refine -> ResNet.

Inference vs display (decoupled for demos):
  - Infer: ~0.1s IQ window rendered like training (RawDataProcessor + spectrogram_to_bgr),
    then YOLO / mapped track_crop / snapshot_energy / snapshot_full -> ResNet.
  - Display (SIGIMG): default live_full = full waterfall panorama with track box
    overlay (no local zoom). Optional live=track close-up, snapshot=tight crop,
    demo=stack. Layout: live_full|live|snapshot|demo.

Box track remains energy+scroll on the rolling waterfall elsewhere.
"""

from __future__ import annotations

import base64
import queue
import threading
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Optional

import numpy as np

try:
    import cv2
except ImportError:
    cv2 = None  # type: ignore


LogFn = Callable[[str], None]

# Crop geometry caps: forbid SIGIMG / DETECT display of center ~70%x60% windows.
MAX_CROP_AREA_FRAC = 0.25
MAX_CROP_WIDTH_FRAC = 0.45
MIN_CROP_WIDTH_FRAC = 0.08  # avoid needle-thin crops that hurt ResNet / SIGIMG
# Never use the historical center-band fallback as a classify/display box.
_FORBIDDEN_CENTER_FALLBACK = (0.15, 0.2, 0.85, 0.8)


@dataclass
class RecogDetection:
    xyxy: tuple[float, float, float, float]
    det_conf: float
    label: str
    cls_conf: float
    track_id: int
    identity_source: str = "snapshot"  # yolo_crop | track_crop | snapshot_energy | snapshot_full
    draw_box: bool = True  # False for snapshot_full (no giant SIGIMG box)
    crop_snr_db: float = -1.0
    reject_reason: str = ""
    track_bind: str = "none"  # exact | freq | none
    hot_frac: float = -1.0  # cached physical metric (avoids recompute in gate)


@dataclass
class RecogResult:
    snap_id: int
    iq_t0: float
    iq_t1: float
    sample_start: int
    sample_end: int
    recog_w: int
    recog_h: int
    detections: list[RecogDetection] = field(default_factory=list)
    recog_bgr: Optional[np.ndarray] = None
    infer_ms: float = 0.0
    drop_count: int = 0
    source: str = "identity"
    backend: str = ""
    stage1: str = "yolo"
    identity_source: str = "snapshot"  # primary crop path for this snap
    reject_count: int = 0


def _is_live_iq_source(iq_src) -> bool:
    return hasattr(iq_src, "contiguous_block") and hasattr(iq_src, "num_samples")


def read_iq_window(iq_path, sample_start: int, sample_count: int) -> np.ndarray:
    """Read complex64 IQ from a file path or a live RingBufferSource."""
    if sample_count <= 0:
        return np.array([], dtype=np.complex64)
    if _is_live_iq_source(iq_path):
        block = iq_path.contiguous_block(int(sample_start), int(sample_count))
        return np.asarray(block, dtype=np.complex64).ravel()
    raw = np.memmap(iq_path, dtype=np.float32, mode="r")
    n_complex = len(raw) // 2
    s0 = max(0, int(sample_start))
    s1 = min(n_complex, s0 + int(sample_count))
    if s1 <= s0:
        return np.array([], dtype=np.complex64)
    i0 = s0 * 2
    chunk = np.asarray(raw[i0 : s1 * 2], dtype=np.float32)
    return (chunk[::2] + 1j * chunk[1::2]).astype(np.complex64)


def iq_file_num_samples(iq_path) -> int:
    if _is_live_iq_source(iq_path):
        return int(iq_path.num_samples)
    raw = np.memmap(iq_path, dtype=np.float32, mode="r")
    return len(raw) // 2


def render_rfuav_spectrogram_ex(
    iq: np.ndarray,
    fs: float,
    nfft: int = 1024,
    duration_time: float = 0.1,
    out_size: tuple[int, int] = (640, 480),
    fft_size: int = 256,
    max_time_rows: int = 40000,
) -> tuple[np.ndarray, Optional[np.ndarray]]:
    """IQ -> (BGR snapshot, optional magnitude spectrogram (T, F) for energy bbox).

    max_time_rows caps FFT row count (default 40k). Domain live-box proposals
    should pass ~512-1024 to avoid multi-10k-row FFT hitch on CPU.
    """
    want = max(int(fs * float(duration_time)), int(fft_size) * 8)
    seg = np.asarray(iq, dtype=np.complex64).ravel()
    if seg.size > want:
        seg = seg[:want]

    # --- Primary: official waterfall-style static snapshot ---
    try:
        from graphic.RawDataProcessor import spectrogram_to_bgr, _fft_magnitude_rows

        fs_i = max(1, int(fft_size))
        n_frames = int(len(seg) // fs_i)
        if n_frames >= 16:
            usable = n_frames * fs_i
            frames = seg[:usable].reshape(n_frames, fs_i)
            window = np.hanning(fs_i).astype(np.float32)
            max_cols = max(64, int(max_time_rows or 40000))
            if n_frames > max_cols:
                idx = np.linspace(0, n_frames - 1, max_cols).astype(np.int32)
                frames = frames[idx]
            spec = _fft_magnitude_rows(frames, window)  # (T, F)
            bgr = spectrogram_to_bgr(
                spec,
                width=int(out_size[0]),
                height=int(out_size[1]),
                style="official",
                use_gpu=False,
            )
            return bgr, spec
    except Exception:
        pass

    # --- Fallback: STFT jet (generate_images style) ---
    try:
        import sys
        import os

        spectrum_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
        if spectrum_root not in sys.path:
            sys.path.insert(0, spectrum_root)
        from rfuav_two_stage import spectrogram_bgr_from_iq

        bgr = spectrogram_bgr_from_iq(
            seg, fs=fs, nfft=nfft, duration_time=duration_time, out_size=out_size
        )
        return bgr, None
    except Exception:
        pass

    from scipy.signal import stft, windows

    n = min(len(seg), max(int(fs * duration_time), nfft))
    chunk = seg[:n]
    if chunk.size < nfft:
        pad = np.zeros(nfft, dtype=np.complex64)
        pad[: chunk.size] = chunk
        chunk = pad
    _, _, Zxx = stft(
        chunk,
        fs=fs,
        window=windows.hamming(nfft),
        nperseg=nfft,
        return_onesided=False,
    )
    Zxx = np.fft.fftshift(Zxx, axes=0)
    mag = np.abs(Zxx).T.astype(np.float32)  # (T, F) approx
    aug = 10.0 * np.log10(np.abs(Zxx) + 1e-12)
    lo = np.percentile(aug, 5)
    hi = np.percentile(aug, 99)
    a = np.clip((aug - lo) / (hi - lo + 1e-12), 0, 1)
    r = np.clip(1.5 * a - 0.5, 0, 1)
    g = np.clip(1.5 - np.abs(2 * a - 1) * 1.5, 0, 1)
    b = np.clip(1.5 * (1 - a) - 0.5, 0, 1)
    rgb = (np.stack([r, g, b], axis=-1) * 255).astype(np.uint8)
    if cv2 is None:
        return rgb[..., ::-1], mag
    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    return cv2.resize(bgr, out_size, interpolation=cv2.INTER_LINEAR), mag


def render_rfuav_spectrogram(
    iq: np.ndarray,
    fs: float,
    nfft: int = 1024,
    duration_time: float = 0.1,
    out_size: tuple[int, int] = (640, 480),
    fft_size: int = 256,
) -> np.ndarray:
    """IQ -> static BGR spectrogram aligned with RFUAV YOLO training domain."""
    bgr, _spec = render_rfuav_spectrogram_ex(
        iq, fs=fs, nfft=nfft, duration_time=duration_time,
        out_size=out_size, fft_size=fft_size,
    )
    return bgr


def _extract_crop(frame: np.ndarray, bbox) -> np.ndarray:
    x1, y1, x2, y2 = [int(v) for v in bbox]
    h, w = frame.shape[:2]
    x1 = max(0, min(w - 1, x1))
    x2 = max(x1 + 1, min(w, x2))
    y1 = max(0, min(h - 1, y1))
    y2 = max(y1 + 1, min(h, y2))
    return np.ascontiguousarray(frame[y1:y2, x1:x2])


def _classify_crop(classifier, crop_bgr: np.ndarray):
    """Classify with RFUAV Classify_Model (returns prob%, label)."""
    import torch
    from PIL import Image
    from torchvision import transforms

    if cv2 is None:
        return 0.0, ""
    rgb = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB)
    image = Image.fromarray(rgb)
    transform = transforms.Compose(
        [
            transforms.Resize((classifier.cfg["image_size"], classifier.cfg["image_size"])),
            transforms.ToTensor(),
        ]
    )
    tensor = transform(image).unsqueeze(0).to(classifier.device)
    with torch.no_grad():
        prob, label = classifier.forward(tensor)
    return float(prob), str(label or "")


def _label_for_index(class_names, index: int) -> str:
    if isinstance(class_names, dict):
        for name, idx in class_names.items():
            if int(idx) == int(index):
                return str(name)
    return ""


def _classify_crops_batched(classifier, crops: list) -> list:
    """One ResNet forward for N crops -> [(prob%, label), ...] aligned with crops.

    Classify_Model.forward only handles batch=1, so drive classifier.model directly.
    """
    out = [(0.0, "")] * len(crops)
    if classifier is None or cv2 is None or not crops:
        return out

    import torch
    from PIL import Image
    from torchvision import transforms

    size = int(classifier.cfg["image_size"])
    transform = transforms.Compose(
        [transforms.Resize((size, size)), transforms.ToTensor()]
    )
    tensors = []
    slots = []
    for i, crop in enumerate(crops):
        if crop is None or crop.size <= 0 or crop.shape[0] < 8 or crop.shape[1] < 8:
            continue
        rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
        tensors.append(transform(Image.fromarray(rgb)))
        slots.append(i)
    if not tensors:
        return out

    batch = torch.stack(tensors).to(classifier.device)
    classifier.model.eval()
    with torch.no_grad():
        probs = torch.softmax(classifier.model(batch), dim=1)
        conf, idx = probs.max(dim=1)
    names = getattr(classifier, "cfg", {}).get("class_names", {})
    for slot, i in enumerate(slots):
        out[i] = (float(conf[slot].item()) * 100.0, _label_for_index(names, int(idx[slot].item())))
    return out


def _class_id_for_label(classifier, label: str) -> int:
    names = getattr(classifier, "cfg", {}).get("class_names", {})
    if isinstance(names, dict):
        for name, idx in names.items():
            if name == label or name.replace("-", " ") == label.replace("-", " "):
                return int(idx)
    return 0


def annotate_recog_frame(
    recog_bgr: np.ndarray,
    detections: list[RecogDetection],
    classifier=None,
) -> np.ndarray:
    """Draw boxes on recognition snapshot (official style when available)."""
    out = recog_bgr.copy()
    if cv2 is None:
        return out
    try:
        from utils.TwoStagesDetector import annotate_signal_bbox
    except Exception:
        annotate_signal_bbox = None

    for d in detections:
        if not getattr(d, "draw_box", True):
            continue
        # Never paint forbidden center-window geometry.
        if _is_forbidden_center_box(d.xyxy, out.shape[1], out.shape[0]):
            continue
        if _box_area_frac(d.xyxy, out.shape[1], out.shape[0]) > MAX_CROP_AREA_FRAC * 1.35:
            continue
        bbox = d.xyxy
        if annotate_signal_bbox is not None and d.label and d.cls_conf > 0:
            cid = _class_id_for_label(classifier, d.label) if classifier is not None else 0
            out = annotate_signal_bbox(
                out,
                bbox,
                d.label,
                class_id=cid,
                probability=d.cls_conf,
                style="official",
                label_slot=d.track_id % 4,
            )
        else:
            x1, y1, x2, y2 = map(int, bbox)
            cv2.rectangle(out, (x1, y1), (x2, y2), (0, 180, 255), 2, cv2.LINE_AA)
            text = d.label or "drone"
            if d.cls_conf > 0:
                text = "%s %.0f%%" % (text, d.cls_conf)
            cv2.putText(
                out, text, (x1, max(18, y1 - 6)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 220, 255), 1, cv2.LINE_AA,
            )
    return out


def map_live_bbox_to_recog(
    bbox,
    live_t0: float,
    live_t1: float,
    live_w: int,
    live_h: int,
    iq_t0: float,
    iq_t1: float,
    recog_w: int,
    recog_h: int,
) -> Optional[tuple[float, float, float, float]]:
    """Map a display-coordinate track box onto recognition snapshot pixels.

    Returns None when time windows do not overlap meaningfully. When the
    rolling live window is only a few milliseconds, a real hop projects to a
    needle on the ~0.1 s Identity snapshot; keep the mapped frequency band and
    widen time to a usable crop instead of dropping the track.
    """
    if live_t1 <= live_t0 or iq_t1 <= iq_t0 or live_w <= 1 or live_h <= 1:
        return None
    if recog_w <= 1 or recog_h <= 1:
        return None
    x1, y1, x2, y2 = [float(v) for v in bbox]
    live_span = max(1e-12, live_t1 - live_t0)
    iq_span = max(1e-12, iq_t1 - iq_t0)
    t_a = live_t0 + (x1 / live_w) * live_span
    t_b = live_t0 + (x2 / live_w) * live_span
    rx1 = (t_a - iq_t0) / iq_span * recog_w
    rx2 = (t_b - iq_t0) / iq_span * recog_w
    ry1 = (y1 / live_h) * recog_h
    ry2 = (y2 / live_h) * recog_h
    # Require meaningful time overlap between live window and snapshot window
    if t_b < iq_t0 or t_a > iq_t1:
        return None
    overlap = min(t_b, iq_t1) - max(t_a, iq_t0)
    if overlap < 0.15 * max(1e-12, t_b - t_a):
        return None
    rx1 = max(0.0, min(float(recog_w - 1), rx1))
    rx2 = max(rx1 + 2.0, min(float(recog_w), rx2))
    ry1 = max(0.0, min(float(recog_h - 1), ry1))
    ry2 = max(ry1 + 2.0, min(float(recog_h), ry2))
    # Live rolling span is history*fft/fs (~4 ms at 24.576 Msps / 384), while
    # Identity snapshots ~0.1 s. Time projection is then a few pixels, even for
    # a full-width live box (25.6 px vs min 25.6, and float undershoot). Keep
    # the live frequency band and widen time so the track can bind.
    min_w = max(12.0, MIN_CROP_WIDTH_FRAC * float(recog_w))
    if (rx2 - rx1) + 1e-6 < min_w:
        cx = 0.5 * (rx1 + rx2)
        half = 0.5 * min_w
        rx1 = max(0.0, cx - half)
        rx2 = min(float(recog_w), rx1 + min_w)
        rx1 = max(0.0, rx2 - min_w)
    if (ry2 - ry1) < 10:
        return None
    return (rx1, ry1, rx2, ry2)


def project_boxes_to_live(
    result: RecogResult,
    live_t0: float,
    live_t1: float,
    live_w: int,
    live_h: int,
    min_cls_conf: float = 0.0,
) -> list[dict]:
    """Map recognition-image boxes onto live waterfall geometry (visualization only)."""
    if live_t1 <= live_t0 or result.recog_w <= 0 or result.recog_h <= 0:
        return []
    iq_span = max(1e-12, result.iq_t1 - result.iq_t0)
    live_span = max(1e-12, live_t1 - live_t0)
    projected = []
    for d in result.detections:
        if not d.label or float(d.cls_conf) < float(min_cls_conf):
            continue
        x1, y1, x2, y2 = d.xyxy
        # Time: recog x -> absolute time -> live x
        t_a = result.iq_t0 + (float(x1) / result.recog_w) * iq_span
        t_b = result.iq_t0 + (float(x2) / result.recog_w) * iq_span
        lx1 = (t_a - live_t0) / live_span * live_w
        lx2 = (t_b - live_t0) / live_span * live_w
        # Frequency: assume both cover full band with same vertical orientation
        ly1 = float(y1) / result.recog_h * live_h
        ly2 = float(y2) / result.recog_h * live_h
        # Clip / skip if completely outside
        if lx2 < 0 or lx1 > live_w:
            continue
        lx1 = max(0.0, min(float(live_w - 1), lx1))
        lx2 = max(0.0, min(float(live_w), lx2))
        ly1 = max(0.0, min(float(live_h - 1), ly1))
        ly2 = max(0.0, min(float(live_h), ly2))
        if lx2 - lx1 < 2 or ly2 - ly1 < 2:
            continue
        projected.append(
            {
                "track_id": d.track_id,
                "label": d.label,
                "prob": round(d.cls_conf, 1),
                "bbox": [int(lx1), int(ly1), int(lx2), int(ly2)],
                "bbox_track": [int(lx1), int(ly1), int(lx2), int(ly2)],
                "bbox_recog": [int(x1), int(y1), int(x2), int(y2)],
                "projected": True,
                "identity_source": getattr(d, "identity_source", result.identity_source) or "",
            }
        )
    return projected


def draw_projected_boxes(live_bgr: np.ndarray, projected: list[dict], classifier=None) -> np.ndarray:
    """Overlay projected recognition boxes on live rolling frame."""
    out = live_bgr
    if not projected or cv2 is None:
        return out
    out = live_bgr.copy()
    try:
        from utils.TwoStagesDetector import annotate_signal_bbox
    except Exception:
        annotate_signal_bbox = None

    for d in projected:
        bbox = d["bbox"]
        label = d.get("label") or ""
        prob = float(d.get("prob") or 0.0)
        tid = int(d.get("track_id") or 0)
        if annotate_signal_bbox is not None and label and prob > 0:
            cid = _class_id_for_label(classifier, label) if classifier is not None else 0
            out = annotate_signal_bbox(
                out, bbox, label, class_id=cid, probability=prob,
                style="official", label_slot=tid % 4,
            )
        else:
            x1, y1, x2, y2 = map(int, bbox)
            cv2.rectangle(out, (x1, y1), (x2, y2), (0, 200, 255), 2, cv2.LINE_AA)
            if label:
                cv2.putText(
                    out, "%s %.0f%%" % (label, prob), (x1, max(18, y1 - 6)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 220, 255), 1, cv2.LINE_AA,
                )
    # Small badge so users know boxes are projected, not live-inferred
    cv2.putText(
        out, "projected", (8, out.shape[0] - 10),
        cv2.FONT_HERSHEY_SIMPLEX, 0.45, (160, 160, 160), 1, cv2.LINE_AA,
    )
    return out


class RecognitionWorker:
    """Async Identity: snapshot render -> optional YOLO refine -> ResNet.

    Drop-old keep-new. YOLO=0 falls back to mapped Box-track crops (tightened),
    then snapshot energy proposals, then full-snapshot classify without a giant
    display box. Never uses the (0.15,0.2)-(0.85,0.8) center-window fallback.
    """

    def __init__(
        self,
        detector,
        classifier,
        fs: float = 100e6,
        duration_time: float = 0.1,
        nfft: int = 1024,
        fft_size: int = 256,
        out_w: int = 640,
        out_h: int = 480,
        conf_threshold: float = 30.0,
        yolo_refine: bool = True,
        log_fn: Optional[LogFn] = None,
        identity_snr_min: float = 6.0,
        identity_energy_snr_min: float = 8.0,
        identity_energy_conf: float = 75.0,
        identity_hot_frac_min: float = 0.02,
        require_track_bind: bool = True,
        max_crops: int = 3,
        max_time_rows: int = 40000,
    ):
        self.detector = detector
        self.classifier = classifier
        self.fs = float(fs)
        self.duration_time = float(duration_time)
        self.nfft = int(nfft)
        self.fft_size = int(fft_size)
        self.out_w = int(out_w)
        self.out_h = int(out_h)
        self.conf_threshold = float(conf_threshold)
        self.yolo_refine = bool(yolo_refine)
        self._log = log_fn or (lambda _m: None)
        # Physical / closed-set anti-FP gates (softmax % alone is not enough)
        self.identity_snr_min = float(identity_snr_min)
        self.identity_energy_snr_min = float(identity_energy_snr_min)
        self.identity_energy_conf = float(identity_energy_conf)
        self.identity_hot_frac_min = float(identity_hot_frac_min)
        self.require_track_bind = bool(require_track_bind)
        # Cap ResNet forwards per snapshot; YOLO often returns ~10 needle boxes.
        self.max_crops = max(1, int(max_crops))
        self.max_time_rows = max(256, int(max_time_rows))

        self._in_q: queue.Queue = queue.Queue(maxsize=1)
        self._out_q: queue.Queue = queue.Queue(maxsize=2)
        self._stop = threading.Event()
        self._drop_count = 0
        self._snap_seq = 0
        self._inflight = False
        self._worker = threading.Thread(target=self._run, daemon=True, name="rfuav-identity")
        self._worker.start()

    def submit_iq(
        self,
        iq: np.ndarray,
        sample_start: int,
        sample_end: int,
        snap_id: Optional[int] = None,
        track_hints: Optional[list[dict]] = None,
        live_t0: float = 0.0,
        live_t1: float = 0.0,
        live_w: int = 0,
        live_h: int = 0,
    ) -> bool:
        """Submit IQ window (+ optional Box-track hints). Returns False if dropped."""
        if iq is None or len(iq) < max(64, self.nfft // 4):
            return False
        if snap_id is None:
            self._snap_seq += 1
            snap_id = self._snap_seq
        item = {
            "snap_id": int(snap_id),
            "iq": np.ascontiguousarray(iq),
            "sample_start": int(sample_start),
            "sample_end": int(sample_end),
            "track_hints": list(track_hints or []),
            "live_t0": float(live_t0),
            "live_t1": float(live_t1),
            "live_w": int(live_w),
            "live_h": int(live_h),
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

    def poll(self) -> Optional[RecogResult]:
        try:
            return self._out_q.get_nowait()
        except queue.Empty:
            return None

    @property
    def drop_count(self) -> int:
        return int(self._drop_count)

    def busy(self) -> bool:
        """True if input queue has work or an inference is in flight."""
        return (not self._in_q.empty()) or bool(self._inflight)

    def stop(self, timeout: float = 2.0):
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
                result = self._infer_one(item)
                result.drop_count = self._drop_count
                result.infer_ms = (time.time() - t0) * 1000.0
            except Exception as exc:
                self._log("identity infer failed: %s" % exc)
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

    def _classify(self, recog_bgr: np.ndarray, xyxy) -> tuple[float, str]:
        if self.classifier is None:
            return 0.0, ""
        crop = _extract_crop(recog_bgr, xyxy)
        if crop.size <= 0 or crop.shape[0] < 8 or crop.shape[1] < 8:
            return 0.0, ""
        try:
            return _classify_crop(self.classifier, crop)
        except Exception as exc:
            self._log("identity ResNet failed: %s" % exc)
            return 0.0, ""

    def _measure_detection(
        self,
        det: RecogDetection,
        spec_tf: Optional[np.ndarray],
        img_shape,
        log_spec=None,
        hot_thr: Optional[float] = None,
    ) -> RecogDetection:
        """Attach physical metrics (SNR / hot_frac) using the shared snapshot log_spec."""
        h, w = img_shape[:2]
        snr, hot_frac = _crop_signal_metrics(
            spec_tf, det.xyxy, (h, w), log_spec=log_spec, hot_thr=hot_thr
        )
        det.crop_snr_db = float(snr)
        det.hot_frac = float(hot_frac)
        return det

    def _physical_reject(self, det: RecogDetection) -> str:
        """Physical-evidence gate; independent of the classifier (run BEFORE ResNet)."""
        src = (det.identity_source or "").lower()
        is_energy = src in ("snapshot_energy", "snapshot_full")
        snr_need = self.identity_energy_snr_min if is_energy else self.identity_snr_min
        if float(det.crop_snr_db) < float(snr_need):
            return "low_snr"
        if float(det.hot_frac) < float(self.identity_hot_frac_min):
            return "empty_crop"
        if self.require_track_bind and is_energy and (
            (det.track_bind or "none") == "none" or int(det.track_id) <= 0
        ):
            return "track_unbound"
        return ""

    def _conf_reject(self, det: RecogDetection) -> str:
        """Confidence gate. Softmax % alone never proves a signal exists."""
        src = (det.identity_source or "").lower()
        is_energy = src in ("snapshot_energy", "snapshot_full")
        conf_need = self.identity_energy_conf if is_energy else self.conf_threshold
        # Strong physical evidence can slightly relax energy conf (still not softmax-only)
        if is_energy and det.crop_snr_db >= 18.0 and det.hot_frac >= 0.04:
            conf_need = min(conf_need, max(float(self.conf_threshold), 55.0))
        if not det.label:
            return "empty_label"
        if float(det.cls_conf) < float(conf_need):
            return "low_conf"
        return ""

    @staticmethod
    def _apply_reject(det: RecogDetection, reason: str) -> RecogDetection:
        det.reject_reason = reason
        det.label = ""
        det.cls_conf = 0.0
        det.draw_box = False
        return det

    def _gate_detection(
        self,
        det: RecogDetection,
        spec_tf: Optional[np.ndarray],
        img_shape,
        log_spec=None,
        hot_thr: Optional[float] = None,
    ) -> RecogDetection:
        """Hard physical + conf gates (kept for callers that classify eagerly)."""
        if det.hot_frac < 0.0:
            self._measure_detection(det, spec_tf, img_shape, log_spec=log_spec, hot_thr=hot_thr)
        reason = self._conf_reject(det) or self._physical_reject(det)
        if reason:
            return self._apply_reject(det, reason)
        return det

    def _classify_pending(
        self,
        recog_bgr: np.ndarray,
        detections: list[RecogDetection],
        spec_tf: Optional[np.ndarray],
        log_spec=None,
        hot_thr: Optional[float] = None,
    ) -> list[str]:
        """Measure -> physical pre-gate -> top-K -> ONE batched ResNet forward.

        Classifying every YOLO proposal (often 10) cost ~200ms each on CPU and
        starved the display loop; almost all of them fail the physical gate
        anyway, so gate first and only classify the best few.
        """
        h, w = recog_bgr.shape[:2]
        reject_logs: list[str] = []
        survivors: list[RecogDetection] = []

        for det in detections:
            self._measure_detection(
                det, spec_tf, (h, w), log_spec=log_spec, hot_thr=hot_thr
            )
            reason = self._physical_reject(det)
            if reason:
                self._apply_reject(det, reason)
                reject_logs.append(
                    "%s:%s:snr=%.1f:hot=%.3f" % (det.identity_source, reason, det.crop_snr_db, det.hot_frac)
                )
                continue
            survivors.append(det)

        # Rank by physical evidence, then detector confidence; classify only top-K.
        survivors.sort(key=lambda d: (-float(d.crop_snr_db), -float(d.det_conf)))
        keep = survivors[: max(1, int(self.max_crops))]
        for det in survivors[len(keep):]:
            self._apply_reject(det, "rank_capped")
            reject_logs.append(
                "%s:rank_capped:snr=%.1f" % (det.identity_source, det.crop_snr_db)
            )

        if keep:
            crops = [_extract_crop(recog_bgr, det.xyxy) for det in keep]
            results = _classify_crops_batched(self.classifier, crops)
            for det, (conf, label) in zip(keep, results):
                det.cls_conf = float(conf)
                det.label = str(label or "")

        for det in keep:
            reason = self._conf_reject(det)
            if reason:
                pre_conf = float(det.cls_conf)
                self._apply_reject(det, reason)
                reject_logs.append(
                    "%s:%s:snr=%.1f:conf=%.0f:bind=%s"
                    % (
                        det.identity_source,
                        reason,
                        det.crop_snr_db,
                        pre_conf,
                        det.track_bind or "none",
                    )
                )
        return reject_logs

    def _infer_one(self, item: dict) -> RecogResult:
        iq = item["iq"]
        sample_start = int(item["sample_start"])
        sample_end = int(item["sample_end"])
        snap_id = int(item["snap_id"])
        iq_t0 = sample_start / self.fs
        iq_t1 = sample_end / self.fs
        track_hints = item.get("track_hints") or []
        live_t0 = float(item.get("live_t0") or 0.0)
        live_t1 = float(item.get("live_t1") or 0.0)
        live_w = int(item.get("live_w") or 0)
        live_h = int(item.get("live_h") or 0)

        recog_bgr, spec_tf = render_rfuav_spectrogram_ex(
            iq,
            fs=self.fs,
            nfft=self.nfft,
            duration_time=self.duration_time,
            out_size=(self.out_w, self.out_h),
            fft_size=self.fft_size,
            max_time_rows=self.max_time_rows,
        )
        h, w = recog_bgr.shape[:2]
        # One log10 + one percentile per snapshot, shared by every gate below.
        log_spec = snapshot_log_spec(spec_tf)
        hot_thr = snapshot_hot_threshold(log_spec)
        energy_boxes = _propose_snapshot_energy_bboxes(spec_tf, (h, w), log_spec=log_spec)

        backend = getattr(self.detector, "backend", "") if self.detector is not None else ""
        yolo_backend = bool(backend) and backend != "energy"

        # --- Optional YOLO refine on training-domain snapshot ---
        yolo_boxes: list[Any] = []
        if self.yolo_refine and self.detector is not None and yolo_backend:
            try:
                yolo_boxes = self.detector.detect(recog_bgr) or []
            except Exception as exc:
                self._log("identity YOLO failed: %s" % exc)
                yolo_boxes = []

        detections: list[RecogDetection] = []
        identity_source = "snapshot_full"
        stage1 = "yolo" if yolo_boxes else "energy_track"
        map_fail = 0
        map_ok = 0
        crop_logs: list[str] = []

        if yolo_boxes:
            identity_source = "yolo_crop"
            stage1 = "yolo"
            for i, box in enumerate(yolo_boxes):
                xyxy = tuple(map(float, box.xyxy))
                xyxy, tightened = _tighten_crop_bbox(xyxy, w, h, energy_boxes)
                det_conf = float(getattr(box, "det_conf", 0.0) or 0.0)
                tid = 0
                bind = "none"
                for hint in track_hints:
                    mapped = map_live_bbox_to_recog(
                        hint.get("bbox"),
                        live_t0, live_t1, live_w, live_h,
                        iq_t0, iq_t1, w, h,
                    )
                    if mapped is None:
                        continue
                    if _box_iou(xyxy, mapped) >= 0.15:
                        tid = int(hint.get("track_id") or 0)
                        bind = "exact"
                        break
                if tid <= 0:
                    tid, bind = _match_track_id_by_freq(xyxy, track_hints, live_h, h)
                crop_logs.append(_crop_log_token(xyxy, w, h, "yolo_crop", tightened))
                detections.append(
                    RecogDetection(
                        xyxy=xyxy,
                        det_conf=det_conf,
                        label="",
                        cls_conf=0.0,
                        track_id=int(tid or 0),
                        identity_source="yolo_crop",
                        draw_box=True,
                        track_bind=bind,
                    )
                )
        else:
            # YOLO=0: map track hints → tighten; else snapshot energy; else full classify.
            stage1 = "energy_track"
            used_track = False
            used_energy = False

            ordered_hints = _order_track_hints_for_identity(track_hints, live_w, live_h)
            used_energy_idx: set[int] = set()

            for hint in ordered_hints:
                bbox = hint.get("bbox")
                if not bbox:
                    continue
                mapped = map_live_bbox_to_recog(
                    bbox, live_t0, live_t1, live_w, live_h, iq_t0, iq_t1, w, h,
                )
                if mapped is None:
                    map_fail += 1
                    continue
                map_ok += 1
                xyxy, tightened = _tighten_crop_bbox(mapped, w, h, energy_boxes)
                xyxy, snapped = _prefer_energy_for_track_crop(
                    xyxy, energy_boxes, used_energy_idx, w, h
                )
                tightened = bool(tightened or snapped)
                if _is_forbidden_center_box(xyxy, w, h):
                    map_fail += 1
                    continue
                src = "track_crop"
                crop_logs.append(_crop_log_token(xyxy, w, h, src, tightened))
                detections.append(
                    RecogDetection(
                        xyxy=tuple(map(float, xyxy)),
                        det_conf=float(hint.get("det_conf") or 0.5),
                        label="",
                        cls_conf=0.0,
                        track_id=int(hint.get("track_id") or 0),
                        identity_source=src,
                        draw_box=True,
                        track_bind="exact",
                    )
                )
                used_track = True

            if not used_track and energy_boxes:
                for i, ebox in enumerate(energy_boxes[: max(1, min(3, len(ordered_hints) or 1))]):
                    xyxy, tightened = _tighten_crop_bbox(ebox, w, h, energy_boxes)
                    if _is_forbidden_center_box(xyxy, w, h):
                        continue
                    if _box_area_frac(xyxy, w, h) > MAX_CROP_AREA_FRAC * 1.2:
                        continue
                    tid, bind = _match_track_id_by_freq(xyxy, ordered_hints, live_h, h)
                    crop_logs.append(_crop_log_token(xyxy, w, h, "snapshot_energy", tightened))
                    detections.append(
                        RecogDetection(
                            xyxy=tuple(map(float, xyxy)),
                            det_conf=0.4,
                            label="",
                            cls_conf=0.0,
                            track_id=int(tid or 0),
                            identity_source="snapshot_energy",
                            draw_box=True,
                            track_bind=bind,
                        )
                    )
                    used_energy = True

            if used_track:
                identity_source = "track_crop"
            elif used_energy:
                identity_source = "snapshot_energy"
            else:
                # Last resort: classify full snapshot — almost always rejected by energy gates.
                full = (2.0, 2.0, float(w - 2), float(h - 2))
                display_box = energy_boxes[0] if energy_boxes else full
                draw = bool(energy_boxes) and not _is_forbidden_center_box(display_box, w, h)
                if draw and _box_area_frac(display_box, w, h) > MAX_CROP_AREA_FRAC:
                    draw = False
                    display_box = full
                tid, bind = (0, "none")
                if ordered_hints:
                    tid = int(ordered_hints[0].get("track_id") or 0)
                    bind = "exact" if tid > 0 else "none"
                crop_logs.append(_crop_log_token(full, w, h, "snapshot_full", False))
                detections.append(
                    RecogDetection(
                        xyxy=tuple(map(float, display_box if draw else full)),
                        det_conf=0.0,
                        label="",
                        cls_conf=0.0,
                        track_id=int(tid or 0),
                        identity_source="snapshot_full",
                        draw_box=draw,
                        track_bind=bind,
                    )
                )
                identity_source = "snapshot_full"

        # Physical pre-gate, top-K, then ONE batched ResNet forward + conf gate.
        reject_logs = self._classify_pending(
            recog_bgr, detections, spec_tf, log_spec=log_spec, hot_thr=hot_thr
        )
        reject_count = sum(1 for d in detections if d.reject_reason)

        labeled_n = sum(1 for d in detections if d.label and d.cls_conf > 0)
        self._log(
            "identity_source=%s yolo=%d tracks=%d labeled=%d map_ok=%d map_fail=%d "
            "energy_boxes=%d reject=%d crop=[%s]%s"
            % (
                identity_source,
                len(yolo_boxes),
                len(track_hints),
                labeled_n,
                map_ok,
                map_fail,
                len(energy_boxes),
                reject_count,
                ";".join(crop_logs[:6]) if crop_logs else "-",
                (" reject=[%s]" % ";".join(reject_logs[:6])) if reject_logs else "",
            )
        )

        # Annotate only accepted labeled boxes
        annotated = annotate_recog_frame(
            recog_bgr,
            [d for d in detections if d.label and d.cls_conf > 0 and d.draw_box],
            self.classifier,
        )
        return RecogResult(
            snap_id=snap_id,
            iq_t0=iq_t0,
            iq_t1=iq_t1,
            sample_start=sample_start,
            sample_end=sample_end,
            recog_w=w,
            recog_h=h,
            detections=detections,
            recog_bgr=annotated,
            source="identity",
            backend=str(backend or ""),
            stage1=stage1,
            identity_source=identity_source,
            reject_count=reject_count,
        )


def _as_xyxy(box) -> Optional[tuple[float, float, float, float]]:
    """Normalize detector outputs to a flat (x1,y1,x2,y2) float tuple."""
    if box is None:
        return None
    # Unwrap (bbox, score) pairs from some RFUAV helpers
    if isinstance(box, (tuple, list)) and len(box) == 2 and isinstance(box[0], (tuple, list)):
        box = box[0]
    try:
        vals = [float(v) for v in box]
    except (TypeError, ValueError):
        return None
    if len(vals) != 4:
        return None
    x1, y1, x2, y2 = vals
    if x2 < x1:
        x1, x2 = x2, x1
    if y2 < y1:
        y1, y2 = y2, y1
    return (x1, y1, x2, y2)


def _box_area_frac(xyxy, w: int, h: int) -> float:
    box = _as_xyxy(xyxy)
    if box is None:
        return 1.0
    x1, y1, x2, y2 = box
    return max(0.0, x2 - x1) * max(0.0, y2 - y1) / max(1.0, float(w) * float(h))


def _box_width_frac(xyxy, w: int) -> float:
    box = _as_xyxy(xyxy)
    if box is None:
        return 1.0
    x1, _, x2, _ = box
    return max(0.0, x2 - x1) / max(1.0, float(w))


def _is_forbidden_center_box(xyxy, w: int, h: int, tol: float = 0.04) -> bool:
    """True if box matches the deleted (0.15,0.2)-(0.85,0.8) center fallback."""
    box = _as_xyxy(xyxy)
    if box is None or w <= 0 or h <= 0:
        return True
    fx1, fy1, fx2, fy2 = _FORBIDDEN_CENTER_FALLBACK
    x1, y1, x2, y2 = box
    nx1, ny1, nx2, ny2 = x1 / w, y1 / h, x2 / w, y2 / h
    return (
        abs(nx1 - fx1) <= tol
        and abs(ny1 - fy1) <= tol
        and abs(nx2 - fx2) <= tol
        and abs(ny2 - fy2) <= tol
    )


def _crop_log_token(xyxy, w: int, h: int, src: str, tightened: bool) -> str:
    x1, y1, x2, y2 = [float(v) for v in xyxy]
    bw = max(1.0, x2 - x1)
    bh = max(1.0, y2 - y1)
    return "%s:%.0fx%.0f:ar=%.2f:area=%.0f%%%s" % (
        src,
        bw,
        bh,
        bw / bh,
        100.0 * _box_area_frac(xyxy, w, h),
        ":tight" if tightened else "",
    )


def _propose_snapshot_energy_bboxes(
    spec_tf: Optional[np.ndarray],
    img_shape,
    percentile: int = 92,
    max_boxes: int = 3,
    log_spec=None,
) -> list[tuple[float, float, float, float]]:
    """Tight energy boxes on training-domain static spectrogram (Identity fallback)."""
    if spec_tf is None:
        return []
    try:
        from utils.TwoStagesDetector import (
            detect_official_tracked_bboxes,
            detect_live_signal_bbox,
        )
    except Exception:
        return []

    h, w = img_shape[:2]
    if log_spec is None:
        log_spec = snapshot_log_spec(spec_tf)

    boxes: list[tuple[float, float, float, float]] = []

    # Prefer compact live/burst detector first (not full-packet span).
    try:
        one = detect_live_signal_bbox(
            spec_tf,
            (h, w, 3),
            percentile=int(percentile),
            full_packet=False,
            tail_fraction=0.55,
            log_spec=log_spec,
        )
        if one is not None:
            fb = _as_xyxy(one)
            if fb is not None:
                boxes.append(fb)
    except Exception:
        pass

    try:
        raw = detect_official_tracked_bboxes(
            spec_tf,
            (h, w, 3),
            scroll_cols=max(32, int(spec_tf.shape[0] * 0.08)),
            percentile=int(percentile),
            max_boxes=max_boxes,
            min_snr_db=4.0,
            full_span=False,
            log_spec=log_spec,
        ) or []
        for b in raw:
            fb = _as_xyxy(b)
            if fb is None:
                continue
            if all(_box_iou(fb, kept) < 0.35 for kept in boxes):
                boxes.append(fb)
    except Exception:
        pass

    refined: list[tuple[float, float, float, float]] = []
    for b in boxes:
        rb = _refine_wide_box_by_energy(spec_tf, log_spec, b, w, h)
        nb = _as_xyxy(rb) if rb is not None else b
        refined.append(nb if nb is not None else b)
    boxes = refined

    boxes = [b for b in boxes if b is not None and not _is_forbidden_center_box(b, w, h)]
    boxes = [_enforce_crop_caps(b, w, h) for b in boxes]
    boxes.sort(key=lambda b: (_box_area_frac(b, w, h), _box_width_frac(b, w)))
    return boxes[:max_boxes]


def _refine_wide_box_by_energy(
    spec_tf,
    log_spec,
    xyxy,
    w: int,
    h: int,
    max_width_frac: float = MAX_CROP_WIDTH_FRAC,
) -> Optional[tuple[float, float, float, float]]:
    """If box is too wide, keep freq band and shrink to peak energy time cluster."""
    x1, y1, x2, y2 = [float(v) for v in xyxy]
    if _box_width_frac(xyxy, w) <= max_width_frac:
        return tuple(map(float, xyxy))
    if log_spec is None:
        try:
            from graphic.RawDataProcessor import spectrogram_log_spec
            log_spec = spectrogram_log_spec(spec_tf)
        except Exception:
            return None
    log_spec = np.asarray(log_spec)
    freq_bins, time_bins = log_spec.shape
    if time_bins < 8:
        return None
    f0 = int(np.clip(y1 / max(h, 1) * freq_bins, 0, freq_bins - 1))
    f1 = int(np.clip(y2 / max(h, 1) * freq_bins, 0, freq_bins - 1))
    if f1 < f0:
        f0, f1 = f1, f0
    f1 = max(f0 + 1, f1)
    band = log_spec[f0 : f1 + 1, :]
    col = band.max(axis=0)
    peak = int(np.argmax(col))
    thr = max(float(np.percentile(col, 75)), float(col[peak]) - 0.35)
    lo = hi = peak
    while lo > 0 and col[lo - 1] >= thr:
        lo -= 1
    while hi < time_bins - 1 and col[hi + 1] >= thr:
        hi += 1
    max_cols = max(4, int(time_bins * max_width_frac))
    if hi - lo + 1 > max_cols:
        half = max_cols // 2
        lo = max(0, peak - half)
        hi = min(time_bins - 1, lo + max_cols - 1)
        lo = max(0, hi - max_cols + 1)
    nx1 = lo / time_bins * w
    nx2 = (hi + 1) / time_bins * w
    pad = max(2.0, 0.01 * w)
    nx1 = max(0.0, nx1 - pad)
    nx2 = min(float(w), nx2 + pad)
    if nx2 - nx1 < 12:
        return None
    return (nx1, y1, nx2, y2)


def _freq_iou_1d(a, b) -> float:
    ay1, ay2 = float(a[1]), float(a[3])
    by1, by2 = float(b[1]), float(b[3])
    inter = max(0.0, min(ay2, by2) - max(ay1, by1))
    union = max(ay2 - ay1, 1e-6) + max(by2 - by1, 1e-6) - inter
    return inter / union if union > 0.0 else 0.0


def _prefer_energy_for_track_crop(track_xyxy, energy_boxes, used_idx, w: int, h: int):
    """Snap a mapped live-track crop onto the snapshot energy hop at the same frequency.

    Live track boxes are often taller than the hop on the 0.1 s snapshot, so the
    mapped crop measures ~5 dB and fails the identity SNR gate even when a tight
    energy proposal is sitting on the same band.
    """
    best = None
    best_score = 0.0
    best_i = -1
    tcy = 0.5 * (float(track_xyxy[1]) + float(track_xyxy[3]))
    for i, raw in enumerate(energy_boxes or []):
        if i in used_idx:
            continue
        eb = _as_xyxy(raw)
        if eb is None:
            continue
        iou = _freq_iou_1d(track_xyxy, eb)
        ecy = 0.5 * (eb[1] + eb[3])
        inside = (float(track_xyxy[1]) <= ecy <= float(track_xyxy[3])) or (
            eb[1] <= tcy <= eb[3]
        )
        score = iou + (0.25 if inside else 0.0)
        if score > best_score:
            best_score = score
            best = eb
            best_i = i
    if best is None or best_score < 0.20:
        return track_xyxy, False
    used_idx.add(best_i)
    return _enforce_crop_caps(best, w, h), True


def _tighten_crop_bbox(
    xyxy,
    w: int,
    h: int,
    energy_boxes: list,
    max_area_frac: float = MAX_CROP_AREA_FRAC,
    max_width_frac: float = MAX_CROP_WIDTH_FRAC,
) -> tuple[tuple[float, float, float, float], bool]:
    """Cap crop area/width; if oversized, prefer overlapping energy box or shrink time span."""
    box = _as_xyxy(xyxy)
    if box is None:
        if energy_boxes:
            eb0 = _as_xyxy(energy_boxes[0])
            if eb0 is not None:
                return _enforce_crop_caps(eb0, w, h, max_area_frac, max_width_frac), True
        return _enforce_crop_caps((w * 0.42, h * 0.35, w * 0.58, h * 0.65), w, h), True
    if _is_forbidden_center_box(box, w, h):
        if energy_boxes:
            eb0 = _as_xyxy(energy_boxes[0])
            box = eb0 if eb0 is not None else (w * 0.42, h * 0.35, w * 0.58, h * 0.65)
        else:
            box = (w * 0.42, h * 0.35, w * 0.58, h * 0.65)
        return _enforce_crop_caps(box, w, h, max_area_frac, max_width_frac), True

    area_ok = _box_area_frac(box, w, h) <= max_area_frac
    bw = max(0.0, box[2] - box[0])
    width_ok = (max(16.0, MIN_CROP_WIDTH_FRAC * w) <= bw <= max_width_frac * w)
    if area_ok and width_ok:
        return box, False

    best = None
    best_score = 0.0
    for eb in energy_boxes:
        eb = _as_xyxy(eb)
        if eb is None:
            continue
        if _box_width_frac(eb, w) > max_width_frac * 1.05:
            continue
        if _box_area_frac(eb, w, h) > max_area_frac * 1.15:
            continue
        iou = _box_iou(box, eb)
        ex1, ey1, ex2, ey2 = eb
        cx = 0.5 * (box[0] + box[2])
        cy = 0.5 * (box[1] + box[3])
        contained = 1.0 if (ex1 <= cx <= ex2 and ey1 <= cy <= ey2) else 0.0
        score = iou + 0.35 * contained
        if score > best_score:
            best_score = score
            best = eb
    if best is not None and best_score >= 0.05:
        return _enforce_crop_caps(best, w, h, max_area_frac, max_width_frac), True

    return _enforce_crop_caps(box, w, h, max_area_frac, max_width_frac), True


def _enforce_crop_caps(
    xyxy,
    w: int,
    h: int,
    max_area_frac: float = MAX_CROP_AREA_FRAC,
    max_width_frac: float = MAX_CROP_WIDTH_FRAC,
    min_width_frac: float = MIN_CROP_WIDTH_FRAC,
) -> tuple[float, float, float, float]:
    """Geometrically enforce max/min width and max area (keep freq band, adjust time)."""
    x1, y1, x2, y2 = [float(v) for v in xyxy]
    cx = 0.5 * (x1 + x2)
    max_w = max_width_frac * w
    min_w = max(16.0, min_width_frac * w)
    cur_w = max(2.0, x2 - x1)
    if cur_w > max_w:
        x1 = max(0.0, cx - 0.5 * max_w)
        x2 = min(float(w), x1 + max_w)
        if x2 - x1 < max_w:
            x1 = max(0.0, x2 - max_w)
    elif cur_w < min_w:
        x1 = max(0.0, cx - 0.5 * min_w)
        x2 = min(float(w), x1 + min_w)
        if x2 - x1 < min_w:
            x1 = max(0.0, x2 - min_w)
    if _box_area_frac((x1, y1, x2, y2), w, h) > max_area_frac:
        cy = 0.5 * (y1 + y2)
        max_h = max(12.0, (max_area_frac * w * h) / max(2.0, x2 - x1))
        cur_h = max(2.0, y2 - y1)
        if cur_h > max_h:
            y1 = max(0.0, cy - 0.5 * max_h)
            y2 = min(float(h), y1 + max_h)
    return (x1, y1, x2, y2)


def _order_track_hints_for_identity(track_hints: list, live_w: int, live_h: int) -> list:
    """Prefer compact high-SNR-looking tracks (smaller area) for Identity classify."""
    scored = []
    for h in track_hints:
        bbox = h.get("bbox")
        if not bbox:
            continue
        x1, y1, x2, y2 = [float(v) for v in bbox]
        area = max(1.0, (x2 - x1) * (y2 - y1))
        width = max(1.0, x2 - x1)
        # Prefer mid-sized boxes over full-span giants and tiny noise
        span_pen = 0.0
        if live_w > 1 and width / live_w > 0.85:
            span_pen = 1e9
        scored.append((span_pen + area, h))
    scored.sort(key=lambda t: t[0])
    return [h for _, h in scored]


def _match_track_id_by_freq(
    xyxy,
    hints: list,
    live_h: int,
    recog_h: int,
    max_center_dist: float = 0.10,
    min_height_iou: float = 0.30,
) -> tuple[int, str]:
    """Strict frequency bind. Returns (track_id, bind) with bind=freq|none.

    Never silently picks the nearest track when overlap is weak.
    """
    if not hints or live_h <= 1 or recog_h <= 1:
        return 0, "none"
    _, y1, _, y2 = [float(v) for v in xyxy]
    cy = 0.5 * (y1 + y2) / max(1.0, float(recog_h))
    ry1 = y1 / max(1.0, float(recog_h))
    ry2 = y2 / max(1.0, float(recog_h))
    best_tid = 0
    best_dist = 1e9
    best_iou = 0.0
    best_inside = False
    for hint in hints:
        bbox = hint.get("bbox")
        if not bbox:
            continue
        hy1, hy2 = float(bbox[1]), float(bbox[3])
        hcy = 0.5 * (hy1 + hy2) / max(1.0, float(live_h))
        ny1 = hy1 / max(1.0, float(live_h))
        ny2 = hy2 / max(1.0, float(live_h))
        dist = abs(cy - hcy)
        # 1D IoU on normalized frequency axis
        iy1, iy2 = max(ry1, ny1), min(ry2, ny2)
        inter = max(0.0, iy2 - iy1)
        union = max(ry2 - ry1, 1e-6) + max(ny2 - ny1, 1e-6) - inter
        y_iou = inter / union if union > 0 else 0.0
        # YOLO crops on the dwell spectrogram are often needle-thin (~10px of 480)
        # while live track boxes are grown to a readable size, so their IoU stays
        # below any useful threshold. Containment is the meaningful test.
        inside = (ny1 - 0.02) <= cy <= (ny2 + 0.02)
        better = dist < best_dist or (abs(dist - best_dist) < 1e-6 and y_iou > best_iou)
        if better:
            best_dist = dist
            best_iou = y_iou
            best_inside = inside
            best_tid = int(hint.get("track_id") or 0)
    if best_tid > 0 and best_dist <= max_center_dist and (
        best_iou >= min_height_iou or best_inside
    ):
        return best_tid, "freq"
    return 0, "none"


def snapshot_log_spec(spec_tf: Optional[np.ndarray]):
    """log10 spectrogram (freq, time) for a snapshot; compute ONCE per snapshot.

    The identity snapshot is ~39k x 256 bins, so recomputing this per detection
    costs ~100ms each and used to dominate identity latency.
    """
    if spec_tf is None:
        return None
    try:
        from graphic.RawDataProcessor import spectrogram_log_spec

        return spectrogram_log_spec(spec_tf)
    except Exception:
        return None


def _crop_signal_metrics(
    spec_tf: Optional[np.ndarray],
    xyxy,
    img_shape,
    log_spec=None,
    hot_thr: Optional[float] = None,
) -> tuple[float, float]:
    """Return (crop_snr_db, hot_frac) on training-domain spectrogram."""
    if spec_tf is None and log_spec is None:
        return 0.0, 0.0
    h, w = img_shape[:2]
    try:
        from graphic.RawDataProcessor import bbox_snr_db

        if log_spec is None:
            log_spec = snapshot_log_spec(spec_tf)
        snr = float(
            bbox_snr_db(
                None,
                xyxy,
                (h, w, 3),
                log_spec=log_spec,
                log_spec_freq_time=True,
            )
        )
    except Exception:
        snr = 0.0
        log_spec = None

    hot_frac = 0.0
    try:
        if log_spec is None:
            log_spec = snapshot_log_spec(spec_tf)
        log_spec = np.asarray(log_spec)
        freq_bins, time_bins = log_spec.shape
        x1, y1, x2, y2 = [int(v) for v in xyxy]
        t_lo = max(0, min(time_bins - 1, int(x1 / max(w, 1) * time_bins)))
        t_hi = max(0, min(time_bins - 1, int((max(x2, x1 + 1) - 1) / max(w, 1) * time_bins)))
        f_hi = max(0, min(freq_bins - 1, int((h - y1) / max(h, 1) * freq_bins)))
        f_lo = max(0, min(freq_bins - 1, int((h - y2) / max(h, 1) * freq_bins)))
        if f_lo > f_hi:
            f_lo, f_hi = f_hi, f_lo
        if t_lo > t_hi:
            t_lo, t_hi = t_hi, t_lo
        patch = log_spec[f_lo : f_hi + 1, t_lo : t_hi + 1]
        if patch.size > 0:
            thr = float(hot_thr) if hot_thr is not None else float(np.percentile(log_spec, 90))
            hot_frac = float(np.mean(patch >= thr))
    except Exception:
        hot_frac = 0.0
    return max(0.0, snr), max(0.0, hot_frac)


def snapshot_hot_threshold(log_spec) -> Optional[float]:
    """90th-percentile level used by the hot_frac gate; compute ONCE per snapshot."""
    if log_spec is None:
        return None
    try:
        arr = np.asarray(log_spec)
        # Subsample: a 10M-bin percentile is ~40ms and the level is stable.
        flat = arr.reshape(-1)
        if flat.size > 400_000:
            flat = flat[:: max(1, flat.size // 400_000)]
        return float(np.percentile(flat, 90))
    except Exception:
        return None


def _box_iou(a, b) -> float:
    ax1, ay1, ax2, ay2 = [float(v) for v in a]
    bx1, by1, bx2, by2 = [float(v) for v in b]
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0:
        return 0.0
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    denom = area_a + area_b - inter
    return float(inter / denom) if denom > 0 else 0.0


# SIGIMG display panel size (sidebar JPEG). Inference still uses recog_bgr as-is.
_SIGIMG_PANEL_W = 480
_SIGIMG_PANEL_H = 270
_SIGIMG_PAD_FRAC = 0.15
_SIGIMG_MIN_AR = 1.15  # pad time axis more when crop is needle-thin
_SIGIMG_MAX_W_FRAC = 0.40  # forbid near-full-span live crops in the sidebar
_SIGIMG_MIN_H_FRAC = 0.22  # expand thin freq strips so sidebar is not a hairline


def _pad_bbox(xyxy, w: int, h: int, pad_frac: float = _SIGIMG_PAD_FRAC):
    x1, y1, x2, y2 = [float(v) for v in xyxy]
    bw = max(2.0, x2 - x1)
    bh = max(2.0, y2 - y1)
    px = bw * float(pad_frac)
    py = bh * float(pad_frac)
    nx1 = max(0.0, x1 - px)
    ny1 = max(0.0, y1 - py)
    nx2 = min(float(w), x2 + px)
    ny2 = min(float(h), y2 + py)
    return (nx1, ny1, nx2, ny2)


def _enforce_min_aspect(xyxy, w: int, h: int, min_ar: float = _SIGIMG_MIN_AR):
    """Widen time axis (x) when crop is too tall/narrow for a readable panel."""
    x1, y1, x2, y2 = [float(v) for v in xyxy]
    bw = max(2.0, x2 - x1)
    bh = max(2.0, y2 - y1)
    ar = bw / bh
    if ar >= min_ar:
        return (x1, y1, x2, y2)
    need_w = min(float(w), bh * min_ar)
    cx = 0.5 * (x1 + x2)
    x1 = max(0.0, cx - 0.5 * need_w)
    x2 = min(float(w), x1 + need_w)
    if x2 - x1 < need_w:
        x1 = max(0.0, x2 - need_w)
    return (x1, y1, x2, y2)


def _enforce_max_aspect(xyxy, w: int, h: int, max_ar: float = 2.8):
    """Grow frequency axis (y) when crop is a hairline strip (common Box-track span)."""
    x1, y1, x2, y2 = [float(v) for v in xyxy]
    bw = max(2.0, x2 - x1)
    bh = max(2.0, y2 - y1)
    if bw / bh <= max_ar:
        return (x1, y1, x2, y2)
    need_h = min(float(h), bw / max_ar)
    # Also honor absolute min height fraction of the waterfall
    need_h = max(need_h, float(h) * _SIGIMG_MIN_H_FRAC)
    cy = 0.5 * (y1 + y2)
    y1 = max(0.0, cy - 0.5 * need_h)
    y2 = min(float(h), y1 + need_h)
    if y2 - y1 < need_h:
        y1 = max(0.0, y2 - need_h)
    return (x1, y1, x2, y2)


def _energy_centroid_px(log_spec, bbox, img_shape):
    """Return (cx, cy) energy centroid in pixel coords, or None."""
    if log_spec is None or bbox is None:
        return None
    try:
        import numpy as np

        h, w = img_shape[:2]
        freq_bins, time_bins = log_spec.shape
        x1, y1, x2, y2 = [float(v) for v in bbox]
        t_lo = int(max(0, min(time_bins - 1, round(x1 / max(w, 1) * time_bins))))
        t_hi = int(max(t_lo, min(time_bins - 1, round(x2 / max(w, 1) * time_bins) - 1)))
        # Image y=0 is high frequency.
        f_hi = int(max(0, min(freq_bins - 1, round((1.0 - y1 / max(h, 1)) * freq_bins) - 1)))
        f_lo = int(max(0, min(f_hi, round((1.0 - y2 / max(h, 1)) * freq_bins))))
        # Expand search slightly around the padded crop
        pad_t = max(2, int(0.15 * (t_hi - t_lo + 1)))
        pad_f = max(2, int(0.15 * (f_hi - f_lo + 1)))
        t0 = max(0, t_lo - pad_t)
        t1 = min(time_bins - 1, t_hi + pad_t)
        f0 = max(0, f_lo - pad_f)
        f1 = min(freq_bins - 1, f_hi + pad_f)
        patch = np.asarray(log_spec[f0 : f1 + 1, t0 : t1 + 1], dtype=np.float64)
        if patch.size < 4:
            return None
        patch = np.maximum(patch - float(np.percentile(patch, 40)), 0.0)
        mass = float(patch.sum())
        if mass <= 1e-12:
            return None
        # Weighted centroid in patch indices
        yy, xx = np.indices(patch.shape)
        cf = f0 + float((yy * patch).sum() / mass)
        ct = t0 + float((xx * patch).sum() / mass)
        cx = (ct + 0.5) / float(time_bins) * w
        cy = (1.0 - (cf + 0.5) / float(freq_bins)) * h
        return cx, cy
    except Exception:
        return None


def _recenter_bbox_to_centroid(bbox, cx, cy, w, h, keep_size=True):
    """Move bbox so it contains (cx,cy); optionally keep width/height."""
    x1, y1, x2, y2 = [float(v) for v in bbox]
    bw = max(8.0, x2 - x1)
    bh = max(6.0, y2 - y1)
    if keep_size:
        x1 = cx - 0.5 * bw
        x2 = x1 + bw
        y1 = cy - 0.5 * bh
        y2 = y1 + bh
    else:
        # Shrink toward centroid
        x1 = max(x1, cx - 0.35 * bw)
        x2 = min(x2, cx + 0.35 * bw)
        y1 = max(y1, cy - 0.35 * bh)
        y2 = min(y2, cy + 0.35 * bh)
    x1 = max(0.0, min(float(w) - 2.0, x1))
    y1 = max(0.0, min(float(h) - 2.0, y1))
    x2 = max(x1 + 2.0, min(float(w), x2))
    y2 = max(y1 + 2.0, min(float(h), y2))
    return (x1, y1, x2, y2)


def _centroid_outside_bbox(cx, cy, bbox, margin_frac=0.05):
    x1, y1, x2, y2 = [float(v) for v in bbox]
    mx = margin_frac * max(2.0, x2 - x1)
    my = margin_frac * max(2.0, y2 - y1)
    return cx < x1 + mx or cx > x2 - mx or cy < y1 + my or cy > y2 - my


def _tighten_live_display_bbox(xyxy, w: int, h: int):
    """Keep freq band; cap time span so sidebar is a burst close-up, not a full-width strip."""
    x1, y1, x2, y2 = [float(v) for v in xyxy]
    bw = max(2.0, x2 - x1)
    max_w = max(64.0, float(w) * _SIGIMG_MAX_W_FRAC)
    if bw > max_w:
        # Rolling waterfall: newest columns are on the right.
        x2 = min(float(w), x2)
        x1 = max(0.0, x2 - max_w)
        if x2 - x1 < max_w * 0.5:
            x1 = max(0.0, min(float(w) - max_w, 0.5 * (float(w) - max_w)))
            x2 = min(float(w), x1 + max_w)
    box = _enforce_max_aspect((x1, y1, x2, y2), w, h)
    x1, y1, x2, y2 = box
    # Cap area similarly to inference crops
    if _box_area_frac((x1, y1, x2, y2), w, h) > MAX_CROP_AREA_FRAC:
        cx = 0.5 * (x1 + x2)
        cy = 0.5 * (y1 + y2)
        # Prefer shrinking time span first so freq context stays readable
        max_area = MAX_CROP_AREA_FRAC * w * h
        cur_h = max(2.0, y2 - y1)
        max_w2 = max(48.0, max_area / cur_h)
        if (x2 - x1) > max_w2:
            x1 = max(0.0, cx - 0.5 * max_w2)
            x2 = min(float(w), x1 + max_w2)
            if x2 - x1 < max_w2:
                x1 = max(0.0, x2 - max_w2)
    return (x1, y1, x2, y2)


def _clip_bbox_int(xyxy, w: int, h: int):
    x1, y1, x2, y2 = [int(round(float(v))) for v in xyxy]
    x1 = max(0, min(w - 1, x1))
    x2 = max(x1 + 1, min(w, x2))
    y1 = max(0, min(h - 1, y1))
    y2 = max(y1 + 1, min(h, y2))
    return [x1, y1, x2, y2]


def _letterbox_bgr(bgr: np.ndarray, out_w: int, out_h: int) -> np.ndarray:
    """Fit crop into fixed panel with dark letterbox (keeps aspect)."""
    if cv2 is None or bgr is None or bgr.size == 0:
        return np.zeros((out_h, out_w, 3), dtype=np.uint8)
    h, w = bgr.shape[:2]
    if h < 1 or w < 1:
        return np.zeros((out_h, out_w, 3), dtype=np.uint8)
    scale = min(out_w / float(w), out_h / float(h))
    nw = max(1, int(round(w * scale)))
    nh = max(1, int(round(h * scale)))
    resized = cv2.resize(bgr, (nw, nh), interpolation=cv2.INTER_AREA)
    canvas = np.zeros((out_h, out_w, 3), dtype=np.uint8)
    canvas[:] = (17, 17, 23)
    x0 = (out_w - nw) // 2
    y0 = (out_h - nh) // 2
    canvas[y0 : y0 + nh, x0 : x0 + nw] = resized
    return canvas


def _annotate_crop_local(
    crop_bgr: np.ndarray,
    local_xyxy,
    label: str,
    prob: float,
    track_id: int,
    classifier=None,
) -> np.ndarray:
    out = crop_bgr.copy()
    if cv2 is None:
        return out
    try:
        from utils.TwoStagesDetector import annotate_signal_bbox
    except Exception:
        annotate_signal_bbox = None
    x1, y1, x2, y2 = _clip_bbox_int(local_xyxy, out.shape[1], out.shape[0])
    if annotate_signal_bbox is not None and label:
        cid = _class_id_for_label(classifier, label) if classifier is not None else 0
        out = annotate_signal_bbox(
            out,
            (x1, y1, x2, y2),
            label,
            class_id=cid,
            probability=prob,
            style="official",
            label_slot=int(track_id) % 4,
        )
    else:
        cv2.rectangle(out, (x1, y1), (x2, y2), (0, 220, 255), 2, cv2.LINE_AA)
        text = "%s %.0f%%" % (label or "?", prob)
        cv2.putText(
            out, text, (x1, max(18, y1 - 6)),
            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 220, 255), 1, cv2.LINE_AA,
        )
    return out


def _full_panel_from_frame(
    frame_bgr: np.ndarray,
    bbox,
    label: str,
    prob: float,
    track_id: int,
    classifier=None,
    *,
    out_w: int = _SIGIMG_PANEL_W,
    out_h: int = _SIGIMG_PANEL_H,
) -> Optional[tuple[np.ndarray, Optional[list]]]:
    """Full waterfall panorama with optional bbox overlay (no local crop zoom)."""
    if frame_bgr is None or cv2 is None:
        return None
    h, w = frame_bgr.shape[:2]
    if h < 8 or w < 8:
        return None
    annotated = np.ascontiguousarray(frame_bgr.copy())
    used_bbox = None
    if bbox:
        box = _clip_bbox_int(bbox, w, h)
        if (box[2] - box[0]) >= 4 and (box[3] - box[1]) >= 4:
            annotated = _annotate_crop_local(
                annotated, box, label, prob, track_id, classifier
            )
            used_bbox = box
    panel = _letterbox_bgr(annotated, out_w, out_h)
    return panel, used_bbox


def _crop_panel_from_frame(
    frame_bgr: np.ndarray,
    bbox,
    label: str,
    prob: float,
    track_id: int,
    classifier=None,
    *,
    tighten_live: bool = False,
    out_w: int = _SIGIMG_PANEL_W,
    out_h: int = _SIGIMG_PANEL_H,
    log_spec=None,
    drop_if_centroid_miss: bool = False,
) -> Optional[tuple[np.ndarray, list]]:
    """Pad+crop around bbox, annotate in crop coords, letterbox to panel size."""
    if frame_bgr is None or cv2 is None or not bbox:
        return None
    h, w = frame_bgr.shape[:2]
    if h < 8 or w < 8:
        return None
    box = tuple(float(v) for v in bbox)
    if tighten_live:
        box = _tighten_live_display_bbox(box, w, h)
    # After expand/tighten: if energy centroid leaves the box, snap or skip label.
    if log_spec is not None and tighten_live:
        cen = _energy_centroid_px(log_spec, box, (h, w))
        if cen is not None:
            cx, cy = cen
            if _centroid_outside_bbox(cx, cy, box, margin_frac=0.08):
                if drop_if_centroid_miss:
                    return None
                box = _recenter_bbox_to_centroid(box, cx, cy, w, h, keep_size=True)
                box = _tighten_live_display_bbox(box, w, h)
    box = _pad_bbox(box, w, h, _SIGIMG_PAD_FRAC)
    box = _enforce_min_aspect(box, w, h, _SIGIMG_MIN_AR)
    # Reject forbidden giant center windows for display
    if _is_forbidden_center_box(box, w, h):
        return None
    if _box_area_frac(box, w, h) > MAX_CROP_AREA_FRAC * 1.5:
        box = _tighten_live_display_bbox(box, w, h)
        box = _pad_bbox(box, w, h, 0.08)
    x1, y1, x2, y2 = _clip_bbox_int(box, w, h)
    if (x2 - x1) < 12 or (y2 - y1) < 10:
        return None
    # Local box coords before letterbox (relative to crop)
    # Recompute unpadded box inside crop for a tight annotate rect
    raw = tuple(float(v) for v in bbox)
    if tighten_live:
        raw = _tighten_live_display_bbox(raw, w, h)
    rx1, ry1, rx2, ry2 = raw
    local = (rx1 - x1, ry1 - y1, rx2 - x1, ry2 - y1)
    crop = np.ascontiguousarray(frame_bgr[y1:y2, x1:x2])
    crop = _annotate_crop_local(crop, local, label, prob, track_id, classifier)
    panel = _letterbox_bgr(crop, out_w, out_h)
    return panel, [x1, y1, x2, y2]


def _title_bar_canvas(panel: np.ndarray, title: str, bar_h: int = 28) -> np.ndarray:
    h, w = panel.shape[:2]
    canvas = np.zeros((h + bar_h, w, 3), dtype=np.uint8)
    canvas[:] = (17, 17, 23)
    canvas[bar_h:, :] = panel
    if cv2 is not None:
        cv2.putText(
            canvas, title, (8, 20),
            cv2.FONT_HERSHEY_SIMPLEX, 0.46, (126, 231, 135), 1, cv2.LINE_AA,
        )
    return canvas


def _stack_panels_v(top: np.ndarray, bottom: np.ndarray) -> np.ndarray:
    w = max(top.shape[1], bottom.shape[1])
    if top.shape[1] != w:
        top = _letterbox_bgr(top, w, top.shape[0])
    if bottom.shape[1] != w:
        bottom = _letterbox_bgr(bottom, w, bottom.shape[0])
    # Small separator
    sep = np.zeros((4, w, 3), dtype=np.uint8)
    sep[:] = (40, 40, 48)
    return np.vstack([top, sep, bottom])


def _resolve_live_frame_and_bbox(
    track_id: int,
    bbox_track: Optional[list],
    live_bgr: Optional[np.ndarray],
    live_cache_bgr: Optional[np.ndarray],
    live_cache_bbox: Optional[list],
) -> tuple[Optional[np.ndarray], Optional[list], str]:
    """Pick current live frame or cached frame for SIGIMG display."""
    if live_bgr is not None and bbox_track:
        return live_bgr, list(map(int, bbox_track)), "live"
    if live_cache_bgr is not None and live_cache_bbox:
        return live_cache_bgr, list(map(int, live_cache_bbox)), "live_cache"
    if live_bgr is not None and live_cache_bbox:
        return live_bgr, list(map(int, live_cache_bbox)), "live"
    if live_bgr is not None:
        # Panorama can show the full frame even without a box.
        return live_bgr, list(map(int, bbox_track)) if bbox_track else None, "live"
    _ = track_id
    return None, None, ""


def emit_recog_sigimg(
    result: RecogResult,
    jpeg_quality: int = 70,
    emit_fn=None,
    *,
    live_bgr: Optional[np.ndarray] = None,
    bbox_track: Optional[list] = None,
    display_layout: str = "live_full",
    classifier=None,
    live_cache_bgr: Optional[np.ndarray] = None,
    live_cache_bbox: Optional[list] = None,
    override_track_id: Optional[int] = None,
    live_snr_db: float = -1.0,
    min_live_snr_db: float = 0.0,
    live_log_spec=None,
):
    """Build SIGIMG JPEG for the Identity sidebar.

    Inference image (result.recog_bgr / identity_source) stays training-domain.
    Display defaults to live_full = full waterfall panorama with track box
    (no local zoom). live=close-up crop; snapshot=tight infer crop; demo=stack.
    """
    if emit_fn is None or cv2 is None:
        return
    if result.recog_bgr is None and live_bgr is None and live_cache_bgr is None:
        return
    labeled = [
        d for d in result.detections
        if d.label and d.cls_conf > 0 and not getattr(d, "reject_reason", "")
    ]
    if not labeled:
        return
    if min_live_snr_db > 0 and live_snr_db >= 0 and live_snr_db < float(min_live_snr_db):
        return
    drawable = [d for d in labeled if getattr(d, "draw_box", True)]
    best = max(drawable or labeled, key=lambda d: (d.cls_conf, d.track_id))
    infer_src = getattr(best, "identity_source", None) or result.identity_source or "snapshot"
    tid = int(override_track_id) if override_track_id is not None else int(best.track_id)
    infer_bbox = list(map(int, best.xyxy))
    rw = int(result.recog_w or (result.recog_bgr.shape[1] if result.recog_bgr is not None else 0))
    rh = int(result.recog_h or (result.recog_bgr.shape[0] if result.recog_bgr is not None else 0))
    if infer_bbox and rw > 0 and rh > 0 and _is_forbidden_center_box(best.xyxy, rw, rh):
        infer_bbox = []
        infer_src = "snapshot_full"

    layout = (display_layout or "live_full").strip().lower()
    if layout in ("live_full", "panorama", "full"):
        layout = "live_full"
    elif layout in ("live_crop", "live"):
        layout = "live"
    elif layout in ("snapshot_annot", "snapshot_crop", "snapshot"):
        layout = "snapshot"
    elif layout not in ("demo",):
        layout = "live_full"

    live_frame, live_box, live_kind = _resolve_live_frame_and_bbox(
        tid, bbox_track, live_bgr, live_cache_bgr, live_cache_bbox,
    )

    live_full_panel = None
    live_full_bbox = None
    if live_frame is not None:
        built = _full_panel_from_frame(
            live_frame,
            live_box,
            best.label,
            best.cls_conf,
            tid,
            classifier,
        )
        if built is not None:
            live_full_panel, live_full_bbox = built

    live_panel = None
    live_used_bbox = None
    if live_frame is not None and live_box and layout in ("live", "demo"):
        built = _crop_panel_from_frame(
            live_frame,
            live_box,
            best.label,
            best.cls_conf,
            tid,
            classifier,
            tighten_live=True,
            log_spec=live_log_spec,
            drop_if_centroid_miss=False,
        )
        if built is not None:
            live_panel, live_used_bbox = built

    snap_panel = None
    snap_used_bbox = None
    if result.recog_bgr is not None and infer_bbox and getattr(best, "draw_box", True):
        built = _crop_panel_from_frame(
            result.recog_bgr,
            infer_bbox,
            best.label,
            best.cls_conf,
            tid,
            classifier,
            tighten_live=False,
        )
        if built is not None:
            snap_panel, snap_used_bbox = built
    elif result.recog_bgr is not None and layout in ("snapshot", "demo") and snap_panel is None:
        h, w = result.recog_bgr.shape[:2]
        strip = (w * 0.35, h * 0.25, w * 0.65, h * 0.75)
        built = _crop_panel_from_frame(
            result.recog_bgr, strip, best.label, best.cls_conf, tid, classifier, tighten_live=True,
        )
        if built is not None:
            snap_panel, snap_used_bbox = built

    snap_full_panel = None
    if result.recog_bgr is not None:
        built = _full_panel_from_frame(
            result.recog_bgr,
            infer_bbox if infer_bbox else None,
            best.label,
            best.cls_conf,
            tid,
            classifier,
        )
        if built is not None:
            snap_full_panel, _ = built

    display_source = "live_full"
    panel = None
    if layout == "live_full":
        if live_full_panel is not None:
            panel = live_full_panel
            display_source = "live_full" if live_kind != "live_cache" else "live_full_cache"
            live_used_bbox = live_full_bbox
        elif snap_full_panel is not None:
            panel = snap_full_panel
            display_source = "snapshot_full"
        elif snap_panel is not None:
            panel = snap_panel
            display_source = "snapshot_annot"
    elif layout == "live":
        if live_panel is not None:
            panel = live_panel
            display_source = "live_crop" if live_kind != "live_cache" else "live_crop_cache"
        elif live_full_panel is not None:
            panel = live_full_panel
            display_source = "live_full"
            live_used_bbox = live_full_bbox
        elif snap_panel is not None:
            panel = snap_panel
            display_source = "snapshot_annot"
        elif snap_full_panel is not None:
            panel = snap_full_panel
            display_source = "snapshot_full"
    elif layout == "snapshot":
        if snap_panel is not None:
            panel = snap_panel
            display_source = "snapshot_annot"
        elif live_panel is not None:
            panel = live_panel
            display_source = "live_crop"
        elif live_full_panel is not None:
            panel = live_full_panel
            display_source = "live_full"
            live_used_bbox = live_full_bbox
        elif snap_full_panel is not None:
            panel = snap_full_panel
            display_source = "snapshot_full"
    else:  # demo: panorama + optional crop stack
        top = live_full_panel if live_full_panel is not None else live_panel
        bottom = snap_panel if snap_panel is not None else snap_full_panel
        if top is not None and bottom is not None:
            panel = _stack_panels_v(top, bottom)
            display_source = "demo"
            if live_full_bbox is not None:
                live_used_bbox = live_full_bbox
        elif top is not None:
            panel = top
            display_source = "live_full" if live_full_panel is not None else "live_crop"
            if live_full_bbox is not None:
                live_used_bbox = live_full_bbox
        elif bottom is not None:
            panel = bottom
            display_source = "snapshot_annot" if snap_panel is not None else "snapshot_full"

    if panel is None:
        return

    title = "snap#%d  %s  %.0f%%  #%d  [disp=%s infer=%s]" % (
        result.snap_id,
        best.label,
        best.cls_conf,
        tid,
        display_source,
        infer_src,
    )
    crop_snr = float(getattr(best, "crop_snr_db", -1.0))
    if crop_snr >= 0 or live_snr_db >= 0:
        title = "%s snr=%.0f/%.0f" % (title, crop_snr, live_snr_db)
    canvas = _title_bar_canvas(panel, title)
    ok, enc = cv2.imencode(".jpg", canvas, [int(cv2.IMWRITE_JPEG_QUALITY), int(jpeg_quality)])
    if not ok:
        return

    payload = {
        "label": best.label,
        "prob": round(best.cls_conf, 1),
        "track_id": tid,
        "ts": int(time.time()),
        "snap_id": result.snap_id,
        "iq_t0": round(result.iq_t0, 6),
        "iq_t1": round(result.iq_t1, 6),
        "source": "identity",
        "stage1": result.stage1 or "energy_track",
        "identity_source": infer_src,
        "display_source": display_source,
        "infer_source": infer_src,
        "backend": result.backend or "",
        "bbox_recog": infer_bbox,
        "infer_bbox_recog": infer_bbox,
        "crop_snr_db": round(crop_snr, 1),
        "live_snr_db": round(float(live_snr_db), 1),
        "track_bind": getattr(best, "track_bind", "") or "none",
        "reject_reason": "",
        "jpeg": base64.b64encode(enc.tobytes()).decode("ascii"),
    }
    if live_used_bbox is not None:
        payload["bbox_track"] = list(map(int, live_box)) if live_box else list(live_used_bbox)
        payload["bbox_display"] = list(live_used_bbox)
    elif bbox_track:
        payload["bbox_track"] = list(map(int, bbox_track))
    if snap_used_bbox is not None:
        payload["bbox_snap_crop"] = list(snap_used_bbox)

    import json

    emit_fn("SIGIMG", json.dumps(payload, separators=(",", ":")))

