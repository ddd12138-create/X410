#!/usr/bin/env python3
"""
RFUAV 风格两阶段检测/分类流水线（自包含，不依赖完整 RFUAV 仓库）。

Stage-1: YOLOv5 在频谱图上框选无人机信号区域
Stage-2: ResNet 对框内裁剪图分类无人机型号

参考:
  https://github.com/kitoweeknd/RFUAV/blob/main/utils/TwoStagesDetector.py
  https://github.com/kitoweeknd/RFUAV/blob/main/utils/benchmark.py
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

import numpy as np

try:
    import yaml
except ImportError:
    yaml = None  # type: ignore

try:
    import cv2
except ImportError:
    cv2 = None  # type: ignore

try:
    import torch
    import torch.nn as nn
    from torchvision import models, transforms
    from PIL import Image
except ImportError:
    torch = None  # type: ignore
    nn = None  # type: ignore
    models = None  # type: ignore
    transforms = None  # type: ignore
    Image = None  # type: ignore

DEFAULT_CLASS_NAMES = {
    "DJIAVATA2": 0,
    "DJIFPVCOMBO": 1,
    "DJIMAVIC3PRO": 2,
    "DJIMINI3": 3,
    "DJIMINI4PRO": 4,
}


@dataclass
class DetBox:
    xyxy: tuple[float, float, float, float]  # x1,y1,x2,y2 in image pixels
    det_conf: float
    label: str = "drone"
    cls_conf: float = 0.0
    class_name: str = ""


@dataclass
class TwoStageResult:
    boxes: list[DetBox] = field(default_factory=list)
    primary_label: str = "noise"
    primary_conf: float = 0.0
    method: str = "two_stage"
    annotated_bgr: Optional[np.ndarray] = None
    infer_ms: float = 0.0
    extras: dict = field(default_factory=dict)


def load_cfg(path: Path) -> dict:
    text = path.read_text(encoding="utf-8")
    if path.suffix.lower() in (".yaml", ".yml"):
        if yaml is None:
            raise ImportError("需要 PyYAML: pip install pyyaml")
        return yaml.safe_load(text) or {}
    return json.loads(text)


def load_two_stage_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _resolve_model_name(weight_path: Path, cfg: dict, fallback: str = "resnet50") -> str:
    cfg_model = str(cfg.get("model", "") or "")
    if cfg_model and cfg_model not in ("None", "Your model name"):
        return cfg_model
    stem = weight_path.stem.lower()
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
            return cand
    return fallback


def build_torch_backbone(model_name: str, num_classes: int):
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
        raise ValueError(f"不支持的分类模型: {model_name}")
    try:
        m = builders[name](weights=None)
    except TypeError:
        m = builders[name](pretrained=False)
    if name.startswith("resnet"):
        m.fc = nn.Linear(m.fc.in_features, num_classes)
    elif name.startswith("mobilenet"):
        m.classifier[-1] = nn.Linear(m.classifier[-1].in_features, num_classes)
    elif name.startswith("vit"):
        m.heads.head = nn.Linear(m.heads.head.in_features, num_classes)
    return m


class Stage2Classifier:
    """RFUAV Classify_Model 轻量版：频谱裁剪图 → 机型。"""

    def __init__(
        self,
        weight_path: Path,
        cfg_path: Optional[Path] = None,
        model_name: str = "resnet50",
        device: str = "auto",
        class_names: Optional[dict] = None,
    ):
        if torch is None:
            raise ImportError("Stage-2 需要 torch + torchvision")
        cfg: dict = {}
        if cfg_path and Path(cfg_path).is_file():
            cfg = load_cfg(Path(cfg_path))
        self.class_names = cfg.get("class_names") or class_names or DEFAULT_CLASS_NAMES
        self.idx_to_name = {int(v): str(k) for k, v in self.class_names.items()}
        self.num_classes = int(cfg.get("num_classes", len(self.class_names)))
        self.image_size = int(cfg.get("image_size", 224))
        model_name = _resolve_model_name(Path(weight_path), cfg, model_name)
        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = device
        self.model_name = model_name
        self.model = build_torch_backbone(model_name, self.num_classes)
        state = torch.load(str(weight_path), map_location=self.device, weights_only=False)
        if isinstance(state, dict) and "state_dict" in state:
            state = state["state_dict"]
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

    def classify_bgr(self, crop_bgr: np.ndarray) -> tuple[str, float]:
        if crop_bgr is None or crop_bgr.size == 0:
            return "unknown", 0.0
        rgb = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB) if cv2 is not None else crop_bgr[..., ::-1]
        img = Image.fromarray(rgb)
        ten = self.transform(img).unsqueeze(0).to(self.device)
        with torch.no_grad():
            logits = self.model(ten)
            prob = torch.softmax(logits, dim=1)[0]
            idx = int(torch.argmax(prob).item())
            conf = float(prob[idx].item() * 100.0)
        return self.idx_to_name.get(idx, f"class_{idx}"), conf


class Stage1Detector:
    """
    Stage-1 检测器。
    优先 ultralytics YOLO 加载 RFUAV_stage1.pt；失败则回退能量连通域伪检测框
    （保证无权重/不兼容权重时流水线仍可演示两阶段结构）。
    """

    def __init__(
        self,
        weight_path: Optional[Path] = None,
        conf_thres: float = 0.35,
        iou_thres: float = 0.45,
        device: str = "auto",
    ):
        self.conf_thres = conf_thres
        self.iou_thres = iou_thres
        self.backend = "energy"
        self.model: Any = None
        if device == "auto":
            device = "cuda" if (torch is not None and torch.cuda.is_available()) else "cpu"
        if torch is not None and not isinstance(device, torch.device):
            device = torch.device(device)
        self.device = device

        if weight_path and Path(weight_path).is_file():
            self._try_load_yolo(Path(weight_path))

    def _try_load_yolo(self, weight_path: Path) -> None:
        # Ensure RFUAV repo (utils.DetModels) is importable for pickled YOLOv5 weights
        rfuav_root = Path(__file__).resolve().parent / "RFUAV"
        if rfuav_root.is_dir():
            import sys

            root_s = str(rfuav_root)
            if root_s not in sys.path:
                sys.path.insert(0, root_s)
            # DetModels imports relative yolo package expecting cwd-ish paths
            yolo_s = str(rfuav_root / "utils" / "DetModels")
            if yolo_s not in sys.path:
                sys.path.insert(0, yolo_s)

        # 1) RFUAV-native YOLOV5S (preferred for RFUAV_stage1.pt)
        try:
            from utils.DetModels import YOLOV5S  # type: ignore

            model = YOLOV5S(weights=str(weight_path), device=self.device)
            model.eval()
            self.model = model
            self.backend = "rfuav_yolov5"
            print(f"[stage1] RFUAV YOLOV5S loaded: {weight_path}")
            return
        except Exception as exc:
            print(f"[stage1] RFUAV YOLOV5S 加载失败: {exc}")
            try:
                from DetModels import YOLOV5S as YOLOV5S2  # type: ignore

                model = YOLOV5S2(weights=str(weight_path), device=self.device)
                model.eval()
                self.model = model
                self.backend = "rfuav_yolov5"
                print(f"[stage1] RFUAV YOLOV5S loaded via DetModels: {weight_path}")
                return
            except Exception as exc2:
                print(f"[stage1] DetModels fallback also failed: {exc2}")

        # 2) torch.hub yolov5 custom
        try:
            if torch is None:
                raise ImportError("no torch")
            self.model = torch.hub.load(
                "ultralytics/yolov5",
                "custom",
                path=str(weight_path),
                force_reload=False,
                trust_repo=True,
            )
            self.model.conf = self.conf_thres
            self.model.iou = self.iou_thres
            self.model.to(self.device)
            self.backend = "yolov5_hub"
            print(f"[stage1] torch.hub yolov5 loaded: {weight_path}")
            return
        except Exception as exc:
            print(f"[stage1] torch.hub 加载失败: {exc}")

        # NOTE: skip ultralytics for classic YOLOv5 RFUAV checkpoints (API mismatch)

        print("[stage1] 改用能量连通域伪检测（流水线结构仍为两阶段）")
        self.backend = "energy"
        self.model = None

    def detect(self, bgr: np.ndarray) -> list[DetBox]:
        if self.backend == "rfuav_yolov5" and self.model is not None:
            return self._detect_rfuav(bgr)
        if self.backend == "ultralytics" and self.model is not None:
            return self._detect_ultralytics(bgr)
        if self.backend == "yolov5_hub" and self.model is not None:
            return self._detect_hub(bgr)
        return self._detect_energy(bgr)

    def _detect_rfuav(self, bgr: np.ndarray) -> list[DetBox]:
        """Run RFUAV YOLOV5S forward + NMS, return boxes in original image coords."""
        boxes: list[DetBox] = []
        try:
            import sys
            from pathlib import Path as _P

            yolo_dir = str(_P(__file__).resolve().parent / "RFUAV" / "utils" / "DetModels")
            if yolo_dir not in sys.path:
                sys.path.insert(0, yolo_dir)
            from utils.DetModels.yolo.basic import letterbox, non_max_suppression, scale_boxes  # type: ignore
            import torch as _torch

            detmodel = self.model
            stride = int(detmodel.stride) if not isinstance(detmodel.stride, _torch.Tensor) else int(detmodel.stride.max())
            names = detmodel.names
            im0 = bgr
            im = letterbox(im0, (640, 640), stride=stride, auto=True)[0]
            im = im.transpose((2, 0, 1))[::-1]  # HWC BGR -> CHW RGB
            im = np.ascontiguousarray(im)
            im = _torch.from_numpy(im).to(detmodel.device).float() / 255.0
            if im.ndimension() == 3:
                im = im.unsqueeze(0)
            with _torch.no_grad():
                pred = detmodel(im)
            pred = non_max_suppression(pred, self.conf_thres, self.iou_thres, agnostic=False, max_det=1000)
            for det in pred:
                if det is None or len(det) == 0:
                    continue
                det = det.clone()
                det[:, :4] = scale_boxes(im.shape[2:], det[:, :4], im0.shape).round()
                h0, w0 = im0.shape[:2]
                # Spectrogram drones are often thin stripes; 2%% min-side rejected valid YOLO boxes.
                min_area = 0.00008 * h0 * w0
                for *xyxy, conf, cls in det.tolist():
                    x1, y1, x2, y2 = map(float, xyxy)
                    bw, bh = x2 - x1, y2 - y1
                    if bw < 2.0 or bh < 2.0:
                        continue
                    if bw * bh < min_area:
                        continue
                    c = int(cls)
                    if isinstance(names, dict):
                        lab = str(names.get(c, "drone"))
                    else:
                        lab = str(names[c]) if c < len(names) else "drone"
                    boxes.append(
                        DetBox(
                            (x1, y1, x2, y2),
                            float(conf),
                            label=lab,
                        )
                    )
        except Exception as exc:
            # Do not inject energy boxes into a YOLO backend session — caller may hold
            # previous YOLO boxes or show scanning instead.
            print(f"[stage1] RFUAV detect failed ({exc}); returning no boxes this frame")
            return []
        return boxes

    def _detect_ultralytics(self, bgr: np.ndarray) -> list[DetBox]:
        res = self.model.predict(
            source=bgr,
            conf=self.conf_thres,
            iou=self.iou_thres,
            verbose=False,
            device=self.device if self.device != "auto" else None,
        )
        boxes: list[DetBox] = []
        if not res:
            return boxes
        r0 = res[0]
        if r0.boxes is None or len(r0.boxes) == 0:
            return boxes
        xyxy = r0.boxes.xyxy.cpu().numpy()
        confs = r0.boxes.conf.cpu().numpy()
        for box, conf in zip(xyxy, confs):
            x1, y1, x2, y2 = map(float, box)
            boxes.append(DetBox((x1, y1, x2, y2), float(conf), label="drone"))
        return boxes

    def _detect_hub(self, bgr: np.ndarray) -> list[DetBox]:
        out = self.model(bgr[..., ::-1] if bgr.ndim == 3 else bgr)  # hub expects RGB often
        # yolov5 hub can take BGR numpy; use pandas
        boxes: list[DetBox] = []
        try:
            df = out.pandas().xyxy[0]
        except Exception:
            return boxes
        for _, row in df.iterrows():
            if float(row["confidence"]) < self.conf_thres:
                continue
            boxes.append(
                DetBox(
                    (float(row["xmin"]), float(row["ymin"]), float(row["xmax"]), float(row["ymax"])),
                    float(row["confidence"]),
                    label=str(row.get("name", "drone")),
                )
            )
        return boxes

    def _detect_energy(self, bgr: np.ndarray) -> list[DetBox]:
        """无 YOLO 权重时的结构占位：在频谱图上找高能量连通区域作伪框。"""
        if cv2 is None:
            h, w = bgr.shape[:2]
            return [DetBox((w * 0.2, h * 0.2, w * 0.8, h * 0.8), 0.5, label="drone")]
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY) if bgr.ndim == 3 else bgr
        # jet 暖色区域偏亮
        blur = cv2.GaussianBlur(gray, (5, 5), 0)
        thr = max(40, int(np.percentile(blur, 85)))
        _, bw = cv2.threshold(blur, thr, 255, cv2.THRESH_BINARY)
        bw = cv2.morphologyEx(bw, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8), iterations=2)
        cnts, _ = cv2.findContours(bw, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        h, w = gray.shape[:2]
        min_area = 0.01 * h * w
        boxes: list[DetBox] = []
        for c in cnts:
            x, y, bw_, bh_ = cv2.boundingRect(c)
            if bw_ * bh_ < min_area:
                continue
            # pad a little
            pad = 4
            x1 = max(0, x - pad)
            y1 = max(0, y - pad)
            x2 = min(w - 1, x + bw_ + pad)
            y2 = min(h - 1, y + bh_ + pad)
            score = float(np.mean(blur[y1:y2, x1:x2]) / 255.0)
            if score < 0.25:
                continue
            boxes.append(DetBox((float(x1), float(y1), float(x2), float(y2)), score, label="drone"))
        boxes.sort(key=lambda b: b.det_conf, reverse=True)
        return boxes[:8]


def spectrogram_bgr_from_iq(
    x: np.ndarray,
    fs: float,
    nfft: int = 1024,
    duration_time: float = 0.1,
    out_size: tuple[int, int] = (640, 480),
) -> np.ndarray:
    """IQ 片段 → jet BGR 频谱图（对齐 RFUAV generate_images / 推理输入）。"""
    from scipy.signal import stft, windows

    n = min(len(x), max(int(fs * duration_time), nfft))
    seg = x[:n]
    if seg.size < nfft:
        pad = np.zeros(nfft, dtype=np.complex64)
        pad[: seg.size] = seg
        seg = pad
    f, t, Zxx = stft(
        seg,
        fs=fs,
        window=windows.hamming(nfft),
        nperseg=nfft,
        return_onesided=False,
    )
    Zxx = np.fft.fftshift(Zxx, axes=0)
    aug = 10.0 * np.log10(np.abs(Zxx) + 1e-12)
    a = aug - np.percentile(aug, 5)
    a = a / (np.percentile(aug, 99) - np.percentile(aug, 5) + 1e-12)
    a = np.clip(a, 0, 1)
    r = np.clip(1.5 * a - 0.5, 0, 1)
    g = np.clip(1.5 - np.abs(2 * a - 1) * 1.5, 0, 1)
    b = np.clip(1.5 * (1 - a) - 0.5, 0, 1)
    rgb = (np.stack([r, g, b], axis=-1) * 255).astype(np.uint8)  # F x T x 3
    # RFUAV 风格：时间横轴、频率纵轴 → H=F, W=T
    img = rgb  # F x T x 3
    if cv2 is not None:
        bgr = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
        return cv2.resize(bgr, out_size, interpolation=cv2.INTER_LINEAR)
    from PIL import Image as PILImage

    pil = PILImage.fromarray(img).resize(out_size)
    return np.asarray(pil)[..., ::-1].copy()


def spectrogram_bgr_from_waterfall(
    buf_db: np.ndarray,
    out_size: tuple[int, int] = (640, 480),
) -> np.ndarray:
    """瀑布图缓冲 (T,F) dB → BGR 伪彩图，供 YOLO 检测。"""
    a = buf_db - np.nanpercentile(buf_db, 5)
    denom = np.nanpercentile(buf_db, 99) - np.nanpercentile(buf_db, 5) + 1e-12
    a = np.clip(a / denom, 0, 1)
    a = np.nan_to_num(a, nan=0.0)
    r = np.clip(1.5 * a - 0.5, 0, 1)
    g = np.clip(1.5 - np.abs(2 * a - 1) * 1.5, 0, 1)
    b = np.clip(1.5 * (1 - a) - 0.5, 0, 1)
    rgb = (np.stack([r, g, b], axis=-1) * 255).astype(np.uint8)  # T x F x 3
    # imshow uses F on y: transpose to F x T for image? YOLO trained on RFUAV images
    # RFUAV images: time horizontal, freq vertical → width=T, height=F
    img = np.transpose(rgb, (1, 0, 2))  # F x T x 3
    if cv2 is not None:
        bgr = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
        return cv2.resize(bgr, out_size, interpolation=cv2.INTER_LINEAR)
    return img[..., ::-1]


def annotate_bgr(bgr: np.ndarray, boxes: list[DetBox]) -> np.ndarray:
    out = bgr.copy()
    if cv2 is None:
        return out
    for b in boxes:
        x1, y1, x2, y2 = map(int, b.xyxy)
        color = (0, 220, 255)
        cv2.rectangle(out, (x1, y1), (x2, y2), color, 2)
        text = b.class_name or b.label
        if b.cls_conf > 0:
            text = f"{text} {b.cls_conf:.1f}%"
        elif b.det_conf > 0:
            text = f"{text} det={b.det_conf:.2f}"
        cv2.putText(
            out,
            text,
            (x1, max(20, y1 - 8)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (0, 0, 0),
            3,
            cv2.LINE_AA,
        )
        cv2.putText(
            out,
            text,
            (x1, max(20, y1 - 8)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            color,
            1,
            cv2.LINE_AA,
        )
    # summary banner
    if boxes:
        best = max(boxes, key=lambda z: z.cls_conf if z.cls_conf > 0 else z.det_conf)
        banner = f"{best.class_name or best.label}"
        if best.cls_conf > 0:
            banner += f" {best.cls_conf:.1f}%"
        cv2.putText(out, banner, (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(out, banner, (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2, cv2.LINE_AA)
    else:
        cv2.putText(out, "no drone", (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (180, 180, 180), 2, cv2.LINE_AA)
    return out


class TwoStagesDetector:
    """
    对齐 RFUAV utils.TwoStagesDetector 数据流:
      频谱图 → Stage1 检测框 → Stage2 分类 → 标注图
    """

    def __init__(
        self,
        detector_weight: Optional[Path] = None,
        classifier_weight: Optional[Path] = None,
        classifier_cfg: Optional[Path] = None,
        model_name: str = "resnet50",
        device: str = "auto",
        conf_thres: float = 0.35,
        iou_thres: float = 0.45,
        class_names: Optional[dict] = None,
    ):
        self.stage1 = Stage1Detector(
            weight_path=detector_weight,
            conf_thres=conf_thres,
            iou_thres=iou_thres,
            device=device,
        )
        self.stage2: Optional[Stage2Classifier] = None
        if classifier_weight and Path(classifier_weight).is_file():
            try:
                self.stage2 = Stage2Classifier(
                    weight_path=Path(classifier_weight),
                    cfg_path=Path(classifier_cfg) if classifier_cfg else None,
                    model_name=model_name,
                    device=device,
                    class_names=class_names,
                )
                print(f"[stage2] classifier loaded: {classifier_weight} ({self.stage2.model_name})")
            except Exception as exc:
                print(f"[stage2] 分类器加载失败: {exc}")
                self.stage2 = None
        else:
            print("[stage2] 未提供分类权重，仅输出检测框")

    @classmethod
    def from_json(cls, cfg_path: Path, device: str = "auto") -> "TwoStagesDetector":
        cfg = load_two_stage_json(cfg_path)
        det = cfg.get("detector") or {}
        cla = cfg.get("classifier") or {}
        return cls(
            detector_weight=Path(det["weight_path"]) if det.get("weight_path") else None,
            classifier_weight=Path(cla["weight_path"]) if cla.get("weight_path") else None,
            classifier_cfg=Path(cla["cfg"]) if cla.get("cfg") else None,
            model_name=str(cla.get("model", "resnet50")),
            device=device,
            conf_thres=float(det.get("conf_thres", 0.35)),
            iou_thres=float(det.get("iou_thres", 0.45)),
        )

    def infer_image(self, bgr: np.ndarray) -> TwoStageResult:
        import time

        t0 = time.perf_counter()
        boxes = self.stage1.detect(bgr)
        h, w = bgr.shape[:2]
        for b in boxes:
            x1, y1, x2, y2 = b.xyxy
            x1i, y1i = max(0, int(x1)), max(0, int(y1))
            x2i, y2i = min(w, int(x2)), min(h, int(y2))
            crop = bgr[y1i:y2i, x1i:x2i]
            if self.stage2 is not None and crop.size > 0:
                name, conf = self.stage2.classify_bgr(crop)
                b.class_name = name
                b.cls_conf = conf
            else:
                b.class_name = b.label
                b.cls_conf = b.det_conf * 100.0
        annotated = annotate_bgr(bgr, boxes)
        if boxes:
            best = max(boxes, key=lambda z: z.cls_conf if z.cls_conf > 0 else z.det_conf * 100)
            primary_label = best.class_name or best.label
            primary_conf = best.cls_conf if best.cls_conf > 0 else best.det_conf * 100
        else:
            primary_label, primary_conf = "noise", 0.0
        return TwoStageResult(
            boxes=boxes,
            primary_label=primary_label,
            primary_conf=float(primary_conf),
            method=f"two_stage[{self.stage1.backend}+{'resnet' if self.stage2 else 'det-only'}]",
            annotated_bgr=annotated,
            infer_ms=(time.perf_counter() - t0) * 1000.0,
            extras={"n_boxes": len(boxes), "stage1": self.stage1.backend},
        )

    def infer_iq(
        self,
        x: np.ndarray,
        fs: float,
        nfft: int = 1024,
        duration_time: float = 0.1,
        out_size: tuple[int, int] = (640, 480),
    ) -> TwoStageResult:
        bgr = spectrogram_bgr_from_iq(x, fs, nfft=nfft, duration_time=duration_time, out_size=out_size)
        return self.infer_image(bgr)
