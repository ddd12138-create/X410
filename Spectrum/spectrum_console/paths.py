"""Windows path defaults for Spectrum offline console."""

from __future__ import annotations

import os
from pathlib import Path

SPECTRUM_ROOT = Path(__file__).resolve().parents[1]
X410_ROOT = SPECTRUM_ROOT.parent
RFUAV_ROOT = SPECTRUM_ROOT / "RFUAV"
IQ_ROOT = X410_ROOT / "IQ_dataset" / "RFUAV"
WEIGHT_ROOT = SPECTRUM_ROOT / "weights" / "weight"
CLA_WEIGHT = WEIGHT_ROOT / "exp1" / "ResNet50.pth"
DET_WEIGHT = WEIGHT_ROOT / "RFUAV_stage1.pt"
CFG_YAML = SPECTRUM_ROOT / "configs" / "inference_rfuav5.yaml"
BRIDGE_PY = SPECTRUM_ROOT / "bridge" / "waterfall_live_bridge.py"
RESULTS_DIR = SPECTRUM_ROOT / "results"

DEFAULT_IQ_CANDIDATES = [
    IQ_ROOT / "DJIMINI4PRO" / "DJI MINI4 PRO" / "VTSBW=10" / "pack1_0-1s.iq",
    IQ_ROOT / "DJIMAVIC3PRO" / "DJI MAVIC3 PRO" / "VTSBW=10" / "pack1_0-1s.iq",
    IQ_ROOT / "DJIMINI3" / "DJI MINI3" / "VTSBW=10" / "pack2_0-1s.iq",
]


def default_iq() -> Path | None:
    for p in DEFAULT_IQ_CANDIDATES:
        if p.is_file():
            return p
    if IQ_ROOT.is_dir():
        hits = sorted(IQ_ROOT.rglob("pack*_0-1s.iq"))
        if hits:
            return hits[0]
    return None


def ensure_env() -> dict:
    env = os.environ.copy()
    env["RFUAV_ROOT"] = str(RFUAV_ROOT)
    env["SPECTRUM_CFG"] = str(CFG_YAML)
    env["SPECTRUM_CLA_WEIGHT"] = str(CLA_WEIGHT)
    env["SPECTRUM_DET_WEIGHT"] = str(DET_WEIGHT)
    env["PYTHONUNBUFFERED"] = "1"
    env["PYTHONNOUSERSITE"] = "1"
    env.setdefault("OMP_NUM_THREADS", "2")
    env.setdefault("MKL_NUM_THREADS", "2")
    env.setdefault("OPENBLAS_NUM_THREADS", "2")
    return env
