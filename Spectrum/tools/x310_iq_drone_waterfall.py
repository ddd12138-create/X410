#!/usr/bin/env python3
"""
X310 频谱检测：按 RFUAV 两阶段流水线识别无人机，并实时显示带框/机型标注的瀑布图。

参考工程: https://github.com/kitoweeknd/RFUAV
  Stage-1  YOLOv5   : 频谱图上框选无人机信号
  Stage-2  ResNet   : 对框内裁剪图分类机型
  显示              : 目标框 + 型号标注叠到瀑布/频谱图

默认读取 Spectrum/two_stage.json（权重来自 HuggingFace kitofrank/RFUAV）。

示例:
  python x310_iq_drone_waterfall.py --iq ..\\IQ_dataset\\DJI_Phantom_4\\DJI_phantom_4_2G_t0.25s.sc16
  python x310_iq_drone_waterfall.py --iq drone.sc16 --two-stage-cfg two_stage.json
  python x310_iq_drone_waterfall.py --iq drone.sc16 --no-two-stage
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Deque, Optional

import numpy as np

# ---------------------------------------------------------------------------
# Optional heavy deps (RFUAV-style DL inference)
# ---------------------------------------------------------------------------
_TORCH_OK = False
_TORCHVISION_OK = False
try:
    import torch
    import torch.nn as nn
    from torchvision import models, transforms

    _TORCH_OK = True
    _TORCHVISION_OK = True
except ImportError:
    torch = None  # type: ignore
    nn = None  # type: ignore
    models = None  # type: ignore
    transforms = None  # type: ignore

try:
    import yaml
except ImportError:
    yaml = None  # type: ignore

import matplotlib

# Prefer interactive backend; fall back for headless / missing Tk
for _backend in ("TkAgg", "Qt5Agg", "QtAgg", "Agg"):
    try:
        matplotlib.use(_backend)
        break
    except Exception:
        continue
import matplotlib.pyplot as plt
from matplotlib import animation
from matplotlib.patches import FancyBboxPatch
from scipy.signal import stft, windows


# RFUAV exp1 默认 5 类（与 HuggingFace weight/config-template.yaml 一致）
DEFAULT_CLASS_NAMES = {
    "DJIAVATA2": 0,
    "DJIFPVCOMBO": 1,
    "DJIMAVIC3PRO": 2,
    "DJIMINI3": 3,
    "DJIMINI4PRO": 4,
}

# 启发式指纹库：近似 RFUAV 论文中常见机型的跳频/视频带宽特征（粗略量级）
# 单位: FHSBW(Hz), FHSDT(s), VSBW(Hz), FHSDC(0~1), FHSPP(s)
HEURISTIC_PROFILES = {
    "DJIFPVCOMBO": {"fhsbw": 10e6, "fhsdt": 1.5e-3, "vsbw": 20e6, "fhsdc": 0.35, "fhspp": 0.05},
    "DJIAVATA2": {"fhsbw": 9e6, "fhsdt": 1.2e-3, "vsbw": 18e6, "fhsdc": 0.30, "fhspp": 0.04},
    "DJIMAVIC3PRO": {"fhsbw": 8e6, "fhsdt": 1.0e-3, "vsbw": 15e6, "fhsdc": 0.25, "fhspp": 0.06},
    "DJIMINI3": {"fhsbw": 7e6, "fhsdt": 0.9e-3, "vsbw": 12e6, "fhsdc": 0.22, "fhspp": 0.07},
    "DJIMINI4PRO": {"fhsbw": 8.5e6, "fhsdt": 1.1e-3, "vsbw": 16e6, "fhsdc": 0.28, "fhspp": 0.055},
    "noise": {"fhsbw": 0.5e6, "fhsdt": 0.0, "vsbw": 0.5e6, "fhsdc": 0.05, "fhspp": 1.0},
}


# =============================================================================
# IQ I/O
# =============================================================================


def load_meta(path: Path) -> dict:
    meta: dict[str, str] = {}
    if not path.is_file():
        return meta
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        if "=" in line:
            k, v = line.split("=", 1)
            meta[k.strip()] = v.strip()
    return meta


def sc16_to_complex(raw: np.ndarray) -> np.ndarray:
    if raw.size % 2:
        raw = raw[:-1]
    iq = raw.reshape(-1, 2).astype(np.float32)
    return (iq[:, 0] + 1j * iq[:, 1]) / 32768.0


def float32_iq_to_complex(raw: np.ndarray) -> np.ndarray:
    """RFUAV RawDataProcessor: data[::2] + 1j * data[1::2]."""
    if raw.size % 2:
        raw = raw[:-1]
    return raw[::2].astype(np.float32) + 1j * raw[1::2].astype(np.float32)


def load_iq(
    path: Path,
    dtype: str = "auto",
    max_samples: int = 0,
) -> tuple[np.ndarray, dict]:
    """
    Load complex IQ and optional sidecar meta.

    Returns:
        x: complex64 ndarray
        info: dict with rate_hz / tune_hz / dtype / path
    """
    path = Path(path)
    meta_path = path.with_suffix(".meta")
    meta = load_meta(meta_path)
    info: dict[str, Any] = {
        "path": str(path),
        "rate_hz": float(meta.get("rate", 0) or 0),
        "tune_hz": float(meta.get("freq", 0) or 0),
        "meta": meta,
    }

    suffix = path.suffix.lower()
    if dtype == "auto":
        if suffix == ".npy":
            dtype = "npy"
        elif suffix == ".sc16" or meta.get("wirefmt") == "sc16" or meta.get("type") == "short":
            dtype = "sc16"
        else:
            dtype = "float32"  # RFUAV default

    if dtype == "npy":
        x = np.load(path)
        if not np.iscomplexobj(x):
            raise ValueError(f".npy 应为复数 IQ，实际 dtype={x.dtype}")
        x = x.astype(np.complex64).ravel()
    elif dtype == "sc16":
        raw = np.fromfile(path, dtype=np.int16)
        x = sc16_to_complex(raw)
    elif dtype in ("float32", "fc32"):
        raw = np.fromfile(path, dtype=np.float32)
        x = float32_iq_to_complex(raw)
    elif dtype == "float64":
        raw = np.fromfile(path, dtype=np.float64)
        x = float32_iq_to_complex(raw.astype(np.float32))
    else:
        raise ValueError(f"不支持的 dtype: {dtype}")

    info["dtype"] = dtype
    info["nsamples"] = int(x.size)

    if max_samples > 0 and x.size > max_samples:
        x = x[:max_samples]
        info["nsamples"] = int(x.size)
        info["truncated"] = True

    return x.astype(np.complex64, copy=False), info


# =============================================================================
# STFT / Waterfall (RFUAV-style)
# =============================================================================


def stft_slice(
    data: np.ndarray,
    fs: float,
    nfft: int = 1024,
    duration_time: float = 0.1,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """One STFT spectrogram segment, two-sided, fftshifted. Power in dB."""
    n = min(len(data), int(fs * duration_time))
    if n < nfft:
        pad = np.zeros(nfft, dtype=np.complex64)
        pad[:n] = data[:n]
        seg = pad
    else:
        seg = data[:n]

    f, t, Zxx = stft(
        seg,
        fs=fs,
        window=windows.hamming(nfft),
        nperseg=nfft,
        return_onesided=False,
    )
    f = np.fft.fftshift(f)
    Zxx = np.fft.fftshift(Zxx, axes=0)
    aug = 10.0 * np.log10(np.abs(Zxx) + 1e-12)
    return f, t, aug


def fft_frame(seg: np.ndarray, nfft: int, win: np.ndarray) -> np.ndarray:
    if seg.size < nfft:
        buf = np.zeros(nfft, dtype=np.complex64)
        buf[: seg.size] = seg
        seg = buf
    else:
        seg = seg[:nfft]
    return np.abs(np.fft.fftshift(np.fft.fft(seg * win)))


def build_waterfall_column(
    iq: np.ndarray,
    cursor: int,
    nfft: int,
    win: np.ndarray,
) -> tuple[np.ndarray, int]:
    """Return one waterfall column (magnitude) and advanced cursor."""
    if cursor + nfft > iq.size:
        return np.zeros(nfft, dtype=np.float64), cursor
    col = fft_frame(iq[cursor : cursor + nfft], nfft, win)
    return col, cursor + nfft


# =============================================================================
# RF fingerprint + heuristic classifier
# =============================================================================


@dataclass
class RfFingerprint:
    snr_db: float = 0.0
    fhsbw_hz: float = 0.0
    fhsdt_s: float = 0.0
    vsbw_hz: float = 0.0
    fhsdc: float = 0.0
    fhspp_s: float = 0.0
    peak_offset_hz: float = 0.0
    active: bool = False


def estimate_fingerprint(x: np.ndarray, fs: float, nfft: int = 2048) -> RfFingerprint:
    """Rough RFUAV-style RF property estimation from a short IQ snippet."""
    fp = RfFingerprint()
    if x.size < nfft:
        return fp

    win = np.hanning(nfft)
    hop = nfft // 2
    n_frames = max(1, (x.size - nfft) // hop + 1)
    n_frames = min(n_frames, 256)
    S = np.empty((n_frames, nfft), dtype=np.float64)
    for i in range(n_frames):
        s0 = i * hop
        S[i] = fft_frame(x[s0 : s0 + nfft], nfft, win)

    psd = np.mean(S, axis=0)
    noise = float(np.median(psd) + 1e-20)
    peak = float(psd.max())
    fp.snr_db = float(10 * np.log10((peak + 1e-20) / noise))
    freqs = np.fft.fftshift(np.fft.fftfreq(nfft, d=1.0 / fs))
    k = int(np.argmax(psd))
    fp.peak_offset_hz = float(freqs[k])

    thr = noise * (10 ** (6.0 / 10.0))  # ~6 dB above noise
    mask = psd > thr
    if mask.any():
        bw_bins = int(np.sum(mask))
        fp.vsbw_hz = bw_bins * (fs / nfft)
        # treat contiguous active bins around peak as FH / video bandwidth proxy
        active = np.where(mask)[0]
        fp.fhsbw_hz = float((active[-1] - active[0] + 1) * (fs / nfft))
    else:
        fp.vsbw_hz = 0.0
        fp.fhsbw_hz = 0.0

    # time-domain activity: frame energy above threshold → duty / duration / period
    e = np.sum(S, axis=1)
    e_thr = np.median(e) * 1.5
    active_frames = e > e_thr
    fp.fhsdc = float(np.mean(active_frames))
    dt = hop / fs
    if active_frames.any():
        # run lengths
        padded = np.concatenate([[False], active_frames, [False]])
        edges = np.diff(padded.astype(np.int8))
        starts = np.where(edges == 1)[0]
        ends = np.where(edges == -1)[0]
        if len(starts) and len(ends):
            lengths = ends - starts
            fp.fhsdt_s = float(np.median(lengths) * dt)
            if len(starts) > 1:
                fp.fhspp_s = float(np.median(np.diff(starts)) * dt)
            else:
                fp.fhspp_s = float(n_frames * dt)
    fp.active = fp.snr_db > 8.0 and fp.vsbw_hz > 0.2e6
    return fp


def _profile_distance(fp: RfFingerprint, profile: dict) -> float:
    """Weighted relative error vs a heuristic profile."""
    if not fp.active and profile.get("fhsbw", 0) > 1e6:
        return 1e6

    def rel(a: float, b: float, w: float) -> float:
        denom = max(abs(b), 1e-12)
        return w * abs(a - b) / denom

    return (
        rel(fp.fhsbw_hz, profile["fhsbw"], 1.0)
        + rel(fp.fhsdt_s, profile["fhsdt"], 0.8)
        + rel(fp.vsbw_hz, profile["vsbw"], 1.0)
        + rel(fp.fhsdc, profile["fhsdc"], 0.6)
        + rel(fp.fhspp_s, profile["fhspp"], 0.5)
    )


@dataclass
class ClassifyResult:
    label: str
    confidence: float
    method: str
    fingerprint: RfFingerprint = field(default_factory=RfFingerprint)
    extras: dict = field(default_factory=dict)


class HeuristicDroneClassifier:
    """No-weight fallback: match RF fingerprints to known drone profiles."""

    def __init__(self, class_names: Optional[dict] = None):
        self.class_names = class_names or DEFAULT_CLASS_NAMES
        self.profiles = {
            k: v for k, v in HEURISTIC_PROFILES.items() if k in self.class_names or k == "noise"
        }

    def classify(self, x: np.ndarray, fs: float) -> ClassifyResult:
        fp = estimate_fingerprint(x, fs)
        if not fp.active:
            return ClassifyResult("noise", 0.0, "heuristic", fp)

        scores = {name: _profile_distance(fp, prof) for name, prof in self.profiles.items()}
        best = min(scores, key=scores.get)
        # convert distance → soft confidence
        dist = scores[best]
        conf = float(max(0.0, min(99.0, 100.0 * np.exp(-dist / 3.0))))
        if best == "noise":
            conf = min(conf, 40.0)
        return ClassifyResult(best, conf, "heuristic", fp, {"distances": scores})


# =============================================================================
# Optional Torch / RFUAV classifier
# =============================================================================


def _build_torch_model(model_name: str, num_classes: int):
    name = model_name.lower().replace("-", "_")
    builders = {
        "resnet18": models.resnet18,
        "resnet34": models.resnet34,
        "resnet50": models.resnet50,
        "resnet101": models.resnet101,
        "resnet152": models.resnet152,
        "mobilenet_v3_large": models.mobilenet_v3_large,
        "mobilenet_v3_small": models.mobilenet_v3_small,
        "vit_b_16": models.vit_b_16,
        "vit_b_32": models.vit_b_32,
        "vit_l_16": models.vit_l_16,
        "vit_l_32": models.vit_l_32,
    }
    if name not in builders:
        raise ValueError(f"不支持的模型: {model_name}，可选: {list(builders)}")

    try:
        m = builders[name](weights=None)
    except TypeError:
        m = builders[name](pretrained=False)

    if name.startswith("resnet"):
        m.fc = nn.Linear(m.fc.in_features, num_classes)
    elif name.startswith("mobilenet"):
        in_f = m.classifier[-1].in_features
        m.classifier[-1] = nn.Linear(in_f, num_classes)
    elif name.startswith("vit"):
        in_f = m.heads.head.in_features
        m.heads.head = nn.Linear(in_f, num_classes)
    return m


def _load_cfg(cfg_path: Path) -> dict:
    text = cfg_path.read_text(encoding="utf-8")
    if cfg_path.suffix.lower() in (".yaml", ".yml"):
        if yaml is None:
            raise ImportError("读取 yaml 需要 PyYAML: pip install pyyaml")
        return yaml.safe_load(text)
    return json.loads(text)


def spectrogram_rgb(
    x: np.ndarray,
    fs: float,
    nfft: int = 1024,
    duration_time: float = 0.1,
    image_size: int = 224,
) -> np.ndarray:
    """STFT → jet-like RGB uint8 HxWx3 for DL classifier (RFUAV ImgProcessor style)."""
    _, _, aug = stft_slice(x, fs, nfft=nfft, duration_time=duration_time)
    # normalize to 0..1 then apply simple jet colormap without matplotlib Figure
    a = aug - np.percentile(aug, 5)
    a = a / (np.percentile(aug, 99) - np.percentile(aug, 5) + 1e-12)
    a = np.clip(a, 0, 1)
    # approximate jet: blue→cyan→yellow→red
    r = np.clip(1.5 * a - 0.5, 0, 1)
    g = np.clip(1.5 - np.abs(2 * a - 1) * 1.5, 0, 1)
    b = np.clip(1.5 * (1 - a) - 0.5, 0, 1)
    rgb = np.stack([r, g, b], axis=-1)
    # nearest resize
    from PIL import Image

    img = Image.fromarray((rgb * 255).astype(np.uint8), mode="RGB")
    img = img.resize((image_size, image_size), Image.BILINEAR)
    return np.asarray(img)


class TorchSpectrogramClassifier:
    """RFUAV Classify_Model 的轻量自包含版：频谱图 → torchvision 分类头。"""

    def __init__(
        self,
        weight_path: Path,
        cfg_path: Optional[Path] = None,
        model_name: str = "resnet50",
        device: str = "auto",
        image_size: int = 224,
        class_names: Optional[dict] = None,
    ):
        if not _TORCH_OK or not _TORCHVISION_OK:
            raise ImportError("需要 torch + torchvision 才能加载 RFUAV 权重")

        self.cfg: dict = {}
        if cfg_path and cfg_path.is_file():
            self.cfg = _load_cfg(cfg_path)

        self.class_names = (
            self.cfg.get("class_names")
            or class_names
            or DEFAULT_CLASS_NAMES
        )
        self.idx_to_name = {int(v): str(k) for k, v in self.class_names.items()}
        self.num_classes = int(self.cfg.get("num_classes", len(self.class_names)))
        self.image_size = int(self.cfg.get("image_size", image_size))

        cfg_model = str(self.cfg.get("model", "") or "")
        if cfg_model and cfg_model not in ("None", "Your model name"):
            resolved = cfg_model
        else:
            stem = weight_path.stem.lower()
            resolved = model_name or "resnet50"
            for cand in (
                "resnet152",
                "resnet101",
                "resnet50",
                "resnet34",
                "resnet18",
                "mobilenet_v3_large",
                "mobilenet_v3_small",
                "vit_l_32",
                "vit_l_16",
                "vit_b_32",
                "vit_b_16",
            ):
                if cand in stem:
                    resolved = cand
                    break
        model_name = resolved

        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = device

        self.model = _build_torch_model(model_name, self.num_classes)
        state = torch.load(str(weight_path), map_location=self.device, weights_only=False)
        if isinstance(state, dict) and "state_dict" in state:
            state = state["state_dict"]
        # strip possible 'module.' prefix
        if isinstance(state, dict):
            state = {k.replace("module.", ""): v for k, v in state.items()}
        self.model.load_state_dict(state, strict=False)
        self.model.to(self.device)
        self.model.eval()

        self.transform = transforms.Compose(
            [
                transforms.ToTensor(),
                transforms.Resize((self.image_size, self.image_size)),
            ]
        )
        self.model_name = model_name
        self._fallback = HeuristicDroneClassifier(self.class_names)

    def classify(self, x: np.ndarray, fs: float) -> ClassifyResult:
        with torch.no_grad():
            rgb = spectrogram_rgb(x, fs, image_size=self.image_size)
            from PIL import Image

            ten = self.transform(Image.fromarray(rgb)).unsqueeze(0).to(self.device)
            logits = self.model(ten)
            prob = torch.softmax(logits, dim=1)[0]
            idx = int(torch.argmax(prob).item())
            label = self.idx_to_name.get(idx, f"class_{idx}")
            conf = float(prob[idx].item() * 100.0)
            fp = estimate_fingerprint(x, fs)
            return ClassifyResult(label, conf, f"torch:{self.model_name}", fp)


class DroneClassifier:
    """统一入口：有权重用 DL，否则启发式。"""

    def __init__(
        self,
        weight_path: Optional[Path] = None,
        cfg_path: Optional[Path] = None,
        model_name: str = "resnet50",
        device: str = "auto",
        class_names: Optional[dict] = None,
    ):
        self.impl: Any
        if weight_path and Path(weight_path).is_file():
            try:
                self.impl = TorchSpectrogramClassifier(
                    weight_path=Path(weight_path),
                    cfg_path=Path(cfg_path) if cfg_path else None,
                    model_name=model_name,
                    device=device,
                    class_names=class_names,
                )
                print(f"[classifier] RFUAV/torch 权重已加载: {weight_path}")
            except Exception as exc:
                print(f"[classifier] 权重加载失败 ({exc})，改用启发式识别")
                self.impl = HeuristicDroneClassifier(class_names)
        else:
            self.impl = HeuristicDroneClassifier(class_names)
            print("[classifier] 未提供权重，使用 RF 指纹启发式识别")

    def classify(self, x: np.ndarray, fs: float) -> ClassifyResult:
        return self.impl.classify(x, fs)


# =============================================================================
# Real-time waterfall UI (RFUAV two-stage)
# =============================================================================


class AnnotatedWaterfallPlayer:
    """IQ -> waterfall; Stage-1 YOLO boxes + Stage-2 ResNet labels."""

    def __init__(
        self,
        iq: np.ndarray,
        fs: float,
        center_hz: float,
        *,
        two_stage: Any = None,
        classifier: Optional[DroneClassifier] = None,
        nfft: int = 512,
        history: int = 200,
        classify_every: int = 20,
        classify_seconds: float = 0.1,
        interval_ms: int = 40,
        cmap: str = "jet",
        loop: bool = True,
        title: str = "X310 / RFUAV Two-Stage Waterfall",
        det_size: tuple[int, int] = (640, 480),
    ):
        self.iq = iq
        self.fs = float(fs)
        self.center_hz = float(center_hz)
        self.two_stage = two_stage
        self.classifier = classifier
        self.nfft = int(nfft)
        self.history = int(history)
        self.classify_every = max(1, int(classify_every))
        self.classify_seconds = float(classify_seconds)
        self.interval_ms = int(interval_ms)
        self.loop = loop
        self.title = title
        self.det_size = det_size

        self.win = np.hanning(self.nfft).astype(np.float64)
        self.cursor = 0
        self.frame_i = 0
        self.buf = np.full((self.history, self.nfft), np.nan, dtype=np.float64)
        self.last_result = ClassifyResult("—", 0.0, "init")
        self.last_boxes: list = []
        self.annotated_rgb: Optional[np.ndarray] = None
        self.history_labels: Deque[str] = deque(maxlen=8)

        freqs = np.fft.fftshift(np.fft.fftfreq(self.nfft, d=1.0 / self.fs))
        self.freq_mhz = (freqs + self.center_hz) / 1e6

        self.fig, (self.ax_wf, self.ax_det) = plt.subplots(
            1, 2, figsize=(14, 5.5), gridspec_kw={"width_ratios": [1.15, 1.0]}
        )
        try:
            self.fig.canvas.manager.set_window_title(self.title)
        except Exception:
            pass
        extent = [0, self.history, self.freq_mhz[0], self.freq_mhz[-1]]
        self.im = self.ax_wf.imshow(
            self.buf.T,
            aspect="auto",
            origin="lower",
            cmap=cmap,
            extent=extent,
            interpolation="nearest",
        )
        self.ax_wf.set_xlabel("Time frame")
        self.ax_wf.set_ylabel("Frequency (MHz)")
        self.ax_wf.set_title("Waterfall + boxes")
        self.fig.colorbar(self.im, ax=self.ax_wf, fraction=0.046, pad=0.04)

        blank = np.zeros((self.det_size[1], self.det_size[0], 3), dtype=np.uint8)
        self.im_det = self.ax_det.imshow(blank)
        self.ax_det.set_title("Stage1 YOLO + Stage2 class")
        self.ax_det.axis("off")

        self.annot_box = FancyBboxPatch(
            (0.015, 0.70),
            0.46,
            0.27,
            transform=self.ax_wf.transAxes,
            boxstyle="round,pad=0.02,rounding_size=0.02",
            facecolor="black",
            edgecolor="#ffcc00",
            alpha=0.55,
            linewidth=1.5,
            zorder=10,
        )
        self.ax_wf.add_patch(self.annot_box)
        self.annot_text = self.ax_wf.text(
            0.03,
            0.94,
            "",
            transform=self.ax_wf.transAxes,
            va="top",
            ha="left",
            color="#ffee88",
            fontsize=10,
            fontfamily="DejaVu Sans",
            zorder=11,
            linespacing=1.35,
        )
        self._box_patches: list = []
        self._anim: Optional[animation.FuncAnimation] = None

    def _advance_column(self) -> bool:
        if self.cursor + self.nfft > self.iq.size:
            if not self.loop:
                return False
            self.cursor = 0
        col, self.cursor = build_waterfall_column(self.iq, self.cursor, self.nfft, self.win)
        self.buf = np.roll(self.buf, -1, axis=0)
        self.buf[-1, :] = col
        return True

    def _clear_box_patches(self) -> None:
        for p in self._box_patches:
            try:
                p.remove()
            except Exception:
                pass
        self._box_patches.clear()

    def _draw_boxes_on_waterfall(self) -> None:
        self._clear_box_patches()
        if not self.last_boxes:
            return
        w_img, h_img = self.det_size
        f_low = self.freq_mhz[0]
        f_high = self.freq_mhz[-1]
        for b in self.last_boxes:
            x1, y1, x2, y2 = b.xyxy
            t1 = x1 / w_img * self.history
            t2 = x2 / w_img * self.history
            fy1 = f_high - (y2 / h_img) * (f_high - f_low)
            fy2 = f_high - (y1 / h_img) * (f_high - f_low)
            y_lo, y_hi = min(fy1, fy2), max(fy1, fy2)
            rect = plt.Rectangle(
                (t1, y_lo),
                max(t2 - t1, 1e-3),
                max(y_hi - y_lo, 1e-6),
                fill=False,
                edgecolor="#ffee00",
                linewidth=1.8,
                zorder=20,
            )
            self.ax_wf.add_patch(rect)
            self._box_patches.append(rect)
            label = b.class_name or b.label
            if b.cls_conf > 0:
                label = f"{label} {b.cls_conf:.0f}%"
            txt = self.ax_wf.text(
                t1,
                y_hi,
                label,
                color="#ffee00",
                fontsize=8,
                va="bottom",
                ha="left",
                zorder=21,
                bbox={"facecolor": "black", "alpha": 0.45, "pad": 1.5, "edgecolor": "none"},
            )
            self._box_patches.append(txt)

    def _maybe_classify(self) -> None:
        if self.frame_i % self.classify_every != 0:
            return
        from rfuav_two_stage import spectrogram_bgr_from_waterfall

        vis = np.nan_to_num(self.buf, nan=0.0)
        vis_db = 20.0 * np.log10(vis + 1e-12)

        if self.two_stage is not None:
            bgr = spectrogram_bgr_from_waterfall(vis_db, out_size=self.det_size)
            ts = self.two_stage.infer_image(bgr)
            self.last_boxes = ts.boxes
            self.annotated_rgb = (
                ts.annotated_bgr[..., ::-1] if ts.annotated_bgr is not None else None
            )
            n_need = max(int(self.fs * self.classify_seconds), self.nfft * 4)
            snip = self.iq[max(0, self.cursor - n_need) : self.cursor]
            self.last_result = ClassifyResult(
                ts.primary_label,
                ts.primary_conf,
                ts.method,
                estimate_fingerprint(snip, self.fs) if snip.size else RfFingerprint(),
                extras={"infer_ms": ts.infer_ms, "n_boxes": len(ts.boxes), **ts.extras},
            )
        else:
            n_need = max(int(self.fs * self.classify_seconds), self.nfft * 4)
            start = max(0, self.cursor - n_need)
            snippet = self.iq[start : self.cursor]
            if snippet.size < self.nfft:
                snippet = self.iq[: min(n_need, self.iq.size)]
            assert self.classifier is not None
            t0 = time.perf_counter()
            res = self.classifier.classify(snippet, self.fs)
            res.extras["infer_ms"] = (time.perf_counter() - t0) * 1000.0
            self.last_result = res
            self.last_boxes = []
            self.annotated_rgb = None

        self.history_labels.appendleft(
            f"{self.last_result.label} {self.last_result.confidence:.1f}%"
        )

    def _update_annot(self) -> None:
        r = self.last_result
        fp = r.fingerprint
        mode = "two-stage" if self.two_stage else "single"
        lines = [
            f"Mode  : {mode}",
            f"Drone : {r.label}",
            f"Conf  : {r.confidence:.1f}%",
            f"Boxes : {len(self.last_boxes)}",
            f"Method: {r.method}",
            f"SNR~  : {fp.snr_db:.1f} dB",
        ]
        if "infer_ms" in r.extras:
            lines.append(f"Infer : {r.extras['infer_ms']:.1f} ms")
        self.annot_text.set_text("\n".join(lines))

    def _on_frame(self, _frame_num: int):
        if not self._advance_column():
            return (self.im, self.annot_text)
        self.frame_i += 1
        self._maybe_classify()
        self._update_annot()
        self._draw_boxes_on_waterfall()

        vis = np.nan_to_num(self.buf, nan=0.0)
        vis_db = 20.0 * np.log10(vis + 1e-12)
        self.im.set_data(vis_db.T)
        vmin = np.percentile(vis_db, 5)
        vmax = np.percentile(vis_db, 99)
        if vmax > vmin:
            self.im.set_clim(vmin, vmax)

        if self.annotated_rgb is not None:
            self.im_det.set_data(self.annotated_rgb)
        t_sec = self.cursor / self.fs
        self.fig.suptitle(
            f"{self.title}  |  t={t_sec:.3f}s  |  {self.last_result.label} "
            f"({self.last_result.confidence:.0f}%)  boxes={len(self.last_boxes)}",
            fontsize=11,
        )
        return (self.im, self.annot_text)

    def run(self) -> None:
        self._anim = animation.FuncAnimation(
            self.fig,
            self._on_frame,
            interval=self.interval_ms,
            blit=False,
            cache_frame_data=False,
        )
        plt.tight_layout()
        plt.show()


# =============================================================================
# CLI
# =============================================================================

HERE = Path(__file__).resolve().parents[1]
DEFAULT_TWO_STAGE_CFG = HERE / "configs" / "two_stage.json"
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))


def parse_args(argv: Optional[list[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="RFUAV two-stage (YOLO+ResNet) drone ID + annotated waterfall",
    )
    p.add_argument("--iq", type=Path, required=True, help="IQ file (.iq/.dat/.sc16/.npy)")
    p.add_argument(
        "--dtype",
        choices=("auto", "sc16", "float32", "float64", "npy"),
        default="auto",
    )
    p.add_argument("--rate", type=float, default=0.0)
    p.add_argument("--freq", type=float, default=0.0)
    p.add_argument("--max-samples", type=int, default=0)
    p.add_argument("--nfft", type=int, default=512)
    p.add_argument("--history", type=int, default=220)
    p.add_argument("--interval-ms", type=int, default=40)
    p.add_argument("--classify-every", type=int, default=25)
    p.add_argument("--classify-sec", type=float, default=0.1)
    p.add_argument("--no-loop", action="store_true")
    p.add_argument("--cmap", default="jet")
    p.add_argument(
        "--two-stage-cfg",
        type=Path,
        default=DEFAULT_TWO_STAGE_CFG,
        help="RFUAV-style two_stage.json (detector+classifier)",
    )
    p.add_argument(
        "--no-two-stage",
        action="store_true",
        help="Disable YOLO+ResNet; use heuristic/single classifier",
    )
    p.add_argument("--det-weight", type=Path, default=None, help="Override Stage-1 YOLO weight")
    p.add_argument("--weight", type=Path, default=None, help="Override Stage-2 / single-stage weight")
    p.add_argument("--cfg", type=Path, default=None, help="Stage-2 class yaml")
    p.add_argument("--model", default="resnet50")
    p.add_argument("--device", default="auto")
    p.add_argument("--conf-thres", type=float, default=0.35)
    p.add_argument("--iou-thres", type=float, default=0.45)
    p.add_argument("--save-json", type=Path, default=None)
    p.add_argument("--save-frame", type=Path, default=None, help="Save one annotated spectrogram PNG")
    return p.parse_args(argv)


def build_two_stage(args: argparse.Namespace):
    from rfuav_two_stage import TwoStagesDetector, load_two_stage_json

    det_w = args.det_weight
    cls_w = args.weight
    cls_cfg = args.cfg
    conf = args.conf_thres
    iou = args.iou_thres
    model_name = args.model

    if args.two_stage_cfg and Path(args.two_stage_cfg).is_file():
        j = load_two_stage_json(Path(args.two_stage_cfg))
        det = j.get("detector") or {}
        cla = j.get("classifier") or {}
        if det_w is None and det.get("weight_path"):
            det_w = Path(det["weight_path"])
        if cls_w is None and cla.get("weight_path"):
            cls_w = Path(cla["weight_path"])
        if cls_cfg is None and cla.get("cfg"):
            cls_cfg = Path(cla["cfg"])
        if cla.get("model"):
            model_name = str(cla["model"])
        conf = float(det.get("conf_thres", conf))
        iou = float(det.get("iou_thres", iou))

    return TwoStagesDetector(
        detector_weight=det_w,
        classifier_weight=cls_w,
        classifier_cfg=cls_cfg,
        model_name=model_name,
        device=args.device,
        conf_thres=conf,
        iou_thres=iou,
    )


def main(argv: Optional[list[str]] = None) -> int:
    args = parse_args(argv)

    if not args.iq.is_file():
        print(f"IQ not found: {args.iq}", file=sys.stderr)
        return 2

    iq, info = load_iq(args.iq, dtype=args.dtype, max_samples=args.max_samples)
    fs = float(args.rate or info["rate_hz"] or 0.0)
    freq = float(args.freq or info["tune_hz"] or 0.0)
    if fs <= 0:
        print("Need --rate or .meta rate", file=sys.stderr)
        return 2

    print("=" * 70)
    print("X310 IQ -> RFUAV Two-Stage (YOLO + ResNet) + Waterfall")
    print("=" * 70)
    print(f"file   = {info['path']}")
    print(f"dtype  = {info['dtype']}")
    print(f"N      = {info['nsamples']}  ({info['nsamples']/fs:.3f} s)")
    print(f"rate   = {fs/1e6:.3f} MHz")
    print(f"freq   = {freq/1e6:.3f} MHz")

    two_stage = None
    classifier = None
    if not args.no_two_stage:
        try:
            two_stage = build_two_stage(args)
            warm = two_stage.infer_iq(
                iq[: max(int(fs * args.classify_sec), args.nfft * 8)],
                fs,
                nfft=max(256, args.nfft),
                duration_time=args.classify_sec,
            )
            print(
                f"warmup = {warm.primary_label} conf={warm.primary_conf:.1f}% "
                f"boxes={len(warm.boxes)} method={warm.method} "
                f"infer={warm.infer_ms:.1f}ms"
            )
            if args.save_frame and warm.annotated_bgr is not None:
                args.save_frame.parent.mkdir(parents=True, exist_ok=True)
                try:
                    import cv2

                    cv2.imwrite(str(args.save_frame), warm.annotated_bgr)
                except Exception:
                    from PIL import Image as PILImage

                    PILImage.fromarray(warm.annotated_bgr[..., ::-1]).save(args.save_frame)
                print(f"saved frame -> {args.save_frame}")
        except Exception as exc:
            print(f"[warn] two-stage init failed ({exc}); fallback heuristic")
            two_stage = None

    if two_stage is None:
        classifier = DroneClassifier(
            weight_path=args.weight,
            cfg_path=args.cfg,
            model_name=args.model,
            device=args.device,
        )
        warm = classifier.classify(iq[: max(int(fs * args.classify_sec), args.nfft * 4)], fs)
        print(f"warmup = {warm.label} conf={warm.confidence:.1f}% method={warm.method}")

    player = AnnotatedWaterfallPlayer(
        iq=iq,
        fs=fs,
        center_hz=freq,
        two_stage=two_stage,
        classifier=classifier,
        nfft=args.nfft,
        history=args.history,
        classify_every=args.classify_every,
        classify_seconds=args.classify_sec,
        interval_ms=args.interval_ms,
        cmap=args.cmap,
        loop=not args.no_loop,
        title=f"X310 Two-Stage | {Path(args.iq).name}",
    )
    try:
        player.run()
    except KeyboardInterrupt:
        print("\ninterrupted")

    if args.save_json:
        r = player.last_result
        payload = {
            "file": str(args.iq),
            "label": r.label,
            "confidence": r.confidence,
            "method": r.method,
            "n_boxes": len(player.last_boxes),
            "boxes": [
                {
                    "xyxy": list(b.xyxy),
                    "det_conf": b.det_conf,
                    "class_name": b.class_name,
                    "cls_conf": b.cls_conf,
                }
                for b in player.last_boxes
            ],
            "rate_hz": fs,
            "tune_hz": freq,
        }
        args.save_json.parent.mkdir(parents=True, exist_ok=True)
        args.save_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        print(f"wrote {args.save_json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
