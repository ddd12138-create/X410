#!/usr/bin/env python3
"""Verify Spectrum ResNet50 5-class weights load + one-image inference (no USRP)."""

from __future__ import annotations

import sys
from pathlib import Path

import torch
from PIL import Image

SPECTRUM = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SPECTRUM))

from rfuav_two_stage import Stage2Classifier, build_torch_backbone  # noqa: E402

CFG = SPECTRUM / "configs" / "inference_rfuav5.yaml"
WEIGHT = SPECTRUM / "weights" / "weight" / "exp1" / "ResNet50.pth"
DET_WEIGHT = SPECTRUM / "weights" / "weight" / "RFUAV_stage1.pt"
IMAGE = SPECTRUM / "results" / "phantom4_twostage.png"

EXPECTED_CLS = 94_391_175
EXPECTED_DET = 57_024_074


def count_compatible(weight_path: Path, model_name: str, num_classes: int) -> tuple[int, int, list[str]]:
    state = torch.load(str(weight_path), map_location="cpu", weights_only=True)
    if isinstance(state, dict) and "state_dict" in state:
        state = state["state_dict"]
    state = {k.replace("module.", ""): v for k, v in state.items()}
    model = build_torch_backbone(model_name, num_classes)
    model_dict = model.state_dict()
    filtered = {
        k: v for k, v in state.items()
        if k in model_dict and hasattr(v, "shape") and v.shape == model_dict[k].shape
    }
    fc_keys = sorted(k for k in filtered if k.startswith("fc."))
    return len(filtered), len(model_dict), fc_keys


def main() -> int:
    if not WEIGHT.is_file() or WEIGHT.stat().st_size != EXPECTED_CLS:
        print(f"FAIL classify weight: {WEIGHT} "
              f"({WEIGHT.stat().st_size if WEIGHT.is_file() else 'N/A'} vs {EXPECTED_CLS})")
        print("Run: python tools/download_rfuav_weights.py")
        return 1
    if not DET_WEIGHT.is_file() or DET_WEIGHT.stat().st_size != EXPECTED_DET:
        print(f"WARN detect weight: {DET_WEIGHT} "
              f"({DET_WEIGHT.stat().st_size if DET_WEIGHT.is_file() else 'N/A'} vs {EXPECTED_DET})")
    else:
        print(f"OK detect: {DET_WEIGHT} ({DET_WEIGHT.stat().st_size})")

    n_loaded, n_total, fc_keys = count_compatible(WEIGHT, "resnet50", 5)
    print(f"Compatible tensors: {n_loaded}/{n_total}")
    print(f"FC keys loaded: {fc_keys}")
    if "fc.weight" not in fc_keys or "fc.bias" not in fc_keys:
        print("FAIL: fc head not loaded — model/num_classes mismatch")
        return 1
    if n_loaded < 300:
        print(f"FAIL: too few tensors ({n_loaded})")
        return 1

    if not IMAGE.is_file():
        IMAGE.parent.mkdir(parents=True, exist_ok=True)
        Image.new("RGB", (224, 224), (32, 64, 128)).save(IMAGE)
        print(f"created placeholder {IMAGE}")

    clf = Stage2Classifier(
        weight_path=WEIGHT,
        cfg_path=CFG,
        model_name="resnet50",
        device="cpu",
    )
    import numpy as np
    import cv2

    bgr = cv2.imread(str(IMAGE))
    if bgr is None:
        # PIL fallback
        rgb = np.array(Image.open(IMAGE).convert("RGB"))
        bgr = rgb[:, :, ::-1].copy()
    name, conf = clf.classify_bgr(bgr)
    print(f"Prediction: {name}  confidence: {conf:.2f}%")
    print(f"Weights root: {SPECTRUM / 'weights' / 'weight'}")
    print("VERIFY_OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
