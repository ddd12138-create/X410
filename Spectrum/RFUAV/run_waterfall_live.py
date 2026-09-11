#!/usr/bin/env python3
"""Real-time RFUAV waterfall viewer with detection annotations."""

from __future__ import annotations

import argparse
import glob
import io
import json
import os
import sys
import time
import types

os.environ.setdefault("PYTHONNOUSERSITE", "1")

PROJ = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, PROJ)
sys.path.insert(0, os.path.join(PROJ, "utils"))

import cv2
import torch
from graphic.RawDataProcessor import rf_energy_db
from graphic.StreamingWaterfall import StreamingWaterfall
from utils.TwoStagesDetector import (
    annotate_signal_bbox,
    detect_signal_bbox,
    load_model_from_json,
    put_res_on_img,
)
from utils.benchmark import Classify_Model, Detection_Model


def load_inference_cfg():
    yunzhuo = os.path.join(PROJ, "example", "classify", "inference_yunzhuo_h16.yaml")
    multiclass = os.path.join(PROJ, "example", "classify", "inference_rfuav.yaml")
    if os.path.isfile(yunzhuo):
        return yunzhuo
    return multiclass


def update_configs():
    cla_weight = os.path.join(PROJ, "example", "classify", "ckpt", "stage2.pth")
    det_weight = os.path.join(PROJ, "example", "detect", "RFUAV_stage1_trained.pt")
    if not os.path.isfile(det_weight):
        det_weight = os.path.join(PROJ, "example", "detect", "RFUAV_stage1.pt")
    infer_yaml = load_inference_cfg()
    train_dir = os.path.join(PROJ, "dataset", "waterfall_yunzhuo", "train")
    if not os.path.isdir(train_dir):
        train_dir = os.path.join(PROJ, "dataset", "yunzhuo_h16", "train")
    valid_dir = os.path.join(PROJ, "dataset", "waterfall_yunzhuo", "valid")
    if not os.path.isdir(valid_dir):
        valid_dir = os.path.join(PROJ, "dataset", "yunzhuo_h16", "valid")
    save_dir = os.path.join(PROJ, "res")
    yunzhuo_yaml = os.path.join(PROJ, "example", "classify", "inference_yunzhuo_h16.yaml")
    os.makedirs(os.path.dirname(yunzhuo_yaml), exist_ok=True)
    with open(yunzhuo_yaml, "w", encoding="utf-8") as f:
        f.write(
            f"train: {train_dir}\nval: {valid_dir}\nsave_path: {save_dir}\n"
            f"model: resnet18\nweights: {cla_weight}\nbatch_size: 4\nimage_size: 224\n"
            f"num_classes: 1\nclass_names:\n  YunZhuo-H16: 0\ndevice: cpu\n"
            f"num_epochs: 1\nshuffle: false\nlr: 0.0001\noptimizer: None\n"
        )
    sample = {
        "detector": {"model_name": "yolov5", "weight_path": det_weight},
        "classifier": {"weight_path": cla_weight, "cfg": infer_yaml},
        "target_dir": os.path.join(PROJ, "example", "source", "YUNZHUO H16"),
        "save_dir": save_dir,
    }
    os.makedirs(os.path.join(PROJ, "example", "two_stage"), exist_ok=True)
    with open(os.path.join(PROJ, "example", "two_stage", "sample.json"), "w", encoding="utf-8") as f:
        json.dump(sample, f, indent=4)


def preprocess_bgr(classifier, bgr):
    from PIL import Image
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    buf = io.BytesIO()
    Image.fromarray(rgb).save(buf, format="JPEG", quality=95)
    buf.seek(0)
    return classifier.preprocess(buf)


def classify_frame(classifier, frame, spectrogram, energy_min_db):
    energy = rf_energy_db(spectrogram)
    if energy < energy_min_db:
        return 0.0, "", None, energy
    crop = frame
    bbox = detect_signal_bbox(spectrogram, frame.shape, percentile=88)
    if bbox is not None:
        x1, y1, x2, y2 = bbox
        if (x2 - x1) >= 24 and (y2 - y1) >= 12:
            patch = frame[y1:y2, x1:x2]
            if patch.size:
                crop = patch
    with torch.no_grad():
        prob, label = classifier.forward(preprocess_bgr(classifier, crop))
    return prob, label, bbox, energy


def annotate(frame, spectrogram, classifier, conf_threshold, class_id, infer_every, frame_idx, energy_min_db):
    out = frame.copy()
    if frame_idx % max(infer_every, 1) == 0:
        prob, label, bbox, energy = classify_frame(classifier, frame, spectrogram, energy_min_db)
        annotate._last = (prob, label, bbox, energy)
    else:
        prob, label, bbox, energy = getattr(annotate, "_last", (0.0, "", None, 0.0))
    if prob >= conf_threshold and label:
        use_bbox = bbox or detect_signal_bbox(spectrogram, out.shape, percentile=88)
        if use_bbox is not None:
            out = annotate_signal_bbox(out, use_bbox, label, class_id=class_id, probability=prob)
        else:
            out = put_res_on_img(out, label, probability=prob)
    else:
        cv2.putText(out, f"scanning (E={energy:.1f}dB p={prob:.0f}%)", (10, 28),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.65, (190, 190, 190), 2, cv2.LINE_AA)
    return out


def pick_iq_file(iq_arg):
    if iq_arg and os.path.isfile(iq_arg):
        return iq_arg
    for pattern in (
        os.path.join(PROJ, "example", "source", "YUNZHUO H16", "*.iq"),
        os.path.join(PROJ, "example", "source", "*.iq"),
    ):
        hits = sorted(glob.glob(pattern))
        if hits:
            return hits[0]
    from tools.download_assets import create_demo_iq
    demo = os.path.join(PROJ, "example", "source", "demo_drone.iq")
    create_demo_iq(demo)
    return demo


def run_live(args):
    update_configs()
    import utils.benchmark as _benchmark
    import utils.model_factory as _model_factory
    orig = _model_factory.model_init_
    def no_pretrain(model_name, num_class, pretrained=True):
        return orig(model_name, num_class, pretrained=False)
    _model_factory.model_init_ = no_pretrain
    _benchmark.model_init_ = no_pretrain

    uhd_stream = None
    if args.source == "live":
        from graphic.uhd_stream import UHDStream
        uhd_stream = UHDStream(dev_args=args.dev_args)
        uhd_stream.start()
        time.sleep(1.0)
        stream = StreamingWaterfall(uhd_stream.ring, fft_size=args.fft_size, fs=args.fs,
                                    time_scale=args.time_scale, frame_gap=args.frame_gap,
                                    width=args.width, height=args.height,
                                    display_mode="snapshot")
    else:
        stream = StreamingWaterfall(pick_iq_file(args.iq), fft_size=args.fft_size, fs=args.fs,
                                    time_scale=args.time_scale, frame_gap=args.frame_gap,
                                    width=args.width, height=args.height,
                                    display_mode="snapshot")

    classifier = Classify_Model(cfg=load_inference_cfg(),
                                  weight_path=os.path.join(PROJ, "example", "classify", "ckpt", "stage2.pth"),
                                  save=False)
    window = args.window
    delay = max(1, int(1000 / max(args.fps, 1)))
    frame_idx = 0
    display = None
    cv2.namedWindow(window, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(window, args.width, args.height)
    try:
        while True:
            result = stream.next_frame()
            if result is None:
                if args.loop and args.source == "file":
                    stream.reset()
                    frame_idx = 0
                    continue
                if args.source == "live":
                    time.sleep(0.05)
                    continue
                break
            bgr, spec = result
            display = annotate(bgr, spec, classifier, args.conf_threshold, args.class_id,
                               args.infer_every, frame_idx, args.energy_min_db)
            cv2.imshow(window, display)
            frame_idx += 1
            if cv2.waitKey(delay) in (ord("q"), 27):
                break
    finally:
        if uhd_stream:
            uhd_stream.stop()
        cv2.destroyAllWindows()


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--iq", default=None)
    p.add_argument("--source", choices=("file", "live"), default="file")
    p.add_argument("--dev-args", default="type=x4xx,mgmt_addr=192.168.50.2,addr=192.168.10.2")
    p.add_argument("--fps", type=float, default=12.0)
    p.add_argument("--conf-threshold", type=float, default=35.0)
    p.add_argument("--class-id", type=int, default=0)
    p.add_argument("--infer-every", type=int, default=1)
    p.add_argument("--energy-min-db", type=float, default=4.0)
    p.add_argument("--fft-size", type=int, default=256)
    p.add_argument("--fs", type=float, default=100e6)
    p.add_argument("--time-scale", type=int, default=512)
    p.add_argument("--frame-gap", type=int, default=150)
    p.add_argument("--window", default="RFUAV Waterfall")
    p.add_argument("--width", type=int, default=1280)
    p.add_argument("--height", type=int, default=720)
    p.add_argument("--loop", action="store_true")
    return p.parse_args()


if __name__ == "__main__":
    run_live(parse_args())
