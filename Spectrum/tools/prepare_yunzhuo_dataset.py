"""Convert YUNZHUO H16 raw IQ files into classification and YOLO detection datasets."""
import glob
import os
import random
import shutil
import sys

PROJ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJ)

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

SOURCE_DIR = os.path.join(PROJ, "example", "source", "YUNZHUO H16")
CLASS_NAME = "YunZhuo-H16"
FS = 100e6
STFT_POINT = 1024
DURATION = 0.1


def _stft_image(data_segment, fs=FS, stft_point=STFT_POINT, duration_time=DURATION):
    from graphic.RawDataProcessor import STFT
    from io import BytesIO

    f, t, zxx = STFT(
        data_segment,
        stft_point=stft_point,
        fs=fs,
        duration_time=duration_time,
        onside=False,
    )
    f = np.fft.fftshift(f)
    zxx = np.fft.fftshift(zxx, axes=0)
    aug = 10 * np.log10(np.abs(zxx) + 1e-12)
    extent = [t.min(), t.max(), f.min(), f.max()]
    fig = plt.figure(figsize=(6, 4))
    plt.imshow(aug, extent=extent, aspect="auto", origin="lower", cmap="jet")
    plt.axis("off")
    plt.subplots_adjust(left=0, right=1, bottom=0, top=1)
    buffer = BytesIO()
    plt.savefig(buffer, format="png", dpi=150)
    plt.close(fig)
    buffer.seek(0)
    return Image.open(buffer).convert("RGB")


def iq_to_images(iq_path, max_segments=32):
    data = np.fromfile(iq_path, dtype=np.float32)
    data = data[::2] + data[1::2] * 1j
    slice_point = int(FS * DURATION)
    images = []
    i = 0
    while (i + 1) * slice_point <= len(data) and len(images) < max_segments:
        segment = data[int(i * slice_point): int((i + 1) * slice_point)]
        images.append(_stft_image(segment))
        i += 1
    return images


def write_yolo_label(label_path):
    os.makedirs(os.path.dirname(label_path), exist_ok=True)
    with open(label_path, "w", encoding="utf-8") as f:
        f.write("0 0.5 0.5 0.95 0.95\n")


def build_datasets():
    cls_root = os.path.join(PROJ, "dataset", "yunzhuo_h16")
    yolo_root = os.path.join(PROJ, "dataset", "yolo_yunzhuo")
    for p in [
        os.path.join(cls_root, "train", CLASS_NAME),
        os.path.join(cls_root, "valid", CLASS_NAME),
        os.path.join(yolo_root, "images", "train"),
        os.path.join(yolo_root, "images", "val"),
        os.path.join(yolo_root, "labels", "train"),
        os.path.join(yolo_root, "labels", "val"),
    ]:
        if os.path.exists(p):
            shutil.rmtree(p, ignore_errors=True)
        os.makedirs(p, exist_ok=True)

    iq_files = sorted(glob.glob(os.path.join(SOURCE_DIR, "*.iq")))
    if not iq_files:
        raise FileNotFoundError(f"No .iq files found in {SOURCE_DIR}")

    all_items = []
    for iq_path in iq_files:
        base = os.path.splitext(os.path.basename(iq_path))[0]
        for idx, img in enumerate(iq_to_images(iq_path, max_segments=8)):
            name = f"{base}_{idx:02d}.jpg"
            all_items.append((name, img))

    random.seed(42)
    random.shuffle(all_items)
    split = max(1, int(len(all_items) * 0.75))
    train_items, val_items = all_items[:split], all_items[split:]

    def _save_split(items, cls_split, yolo_img_split, yolo_lbl_split):
        for name, img in items:
            img.save(os.path.join(cls_root, cls_split, CLASS_NAME, name), quality=95)
            yolo_img = os.path.join(yolo_root, "images", yolo_img_split, name)
            yolo_lbl = os.path.join(
                yolo_root, "labels", yolo_lbl_split, os.path.splitext(name)[0] + ".txt"
            )
            img.save(yolo_img, quality=95)
            write_yolo_label(yolo_lbl)

    _save_split(train_items, "train", "train", "train")
    _save_split(val_items, "valid", "val", "val")

    yolo_yaml = os.path.join(yolo_root, "data.yaml")
    with open(yolo_yaml, "w", encoding="utf-8") as f:
        f.write(
            f"path: {yolo_root.replace(chr(92), '/')}\n"
            f"train: images/train\n"
            f"val: images/val\n"
            f"nc: 1\n"
            f"names: ['drone_signal']\n"
        )

    print(f"classification train: {len(train_items)}, val: {len(val_items)}")
    print(f"YOLO config: {yolo_yaml}")
    return cls_root, yolo_yaml


if __name__ == "__main__":
    build_datasets()
