import glob
import os
import shutil
import sys

os.environ.setdefault("PYTHONNOUSERSITE", "1")
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
PROJ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJ)
sys.path.insert(0, os.path.join(PROJ, "utils"))

from utils.trainer import CustomTrainer

cfg = os.path.join(PROJ, "configs", "train_yunzhuo_h16.yaml")
os.makedirs(os.path.join(PROJ, "example", "classify", "ckpt", "trained"), exist_ok=True)
trainer = CustomTrainer(cfg=cfg)
_ = trainer.train
best = os.path.join(PROJ, "example", "classify", "ckpt", "trained", "best_model.pth")
if not os.path.isfile(best):
    epochs = sorted(glob.glob(os.path.join(PROJ, "example", "classify", "ckpt", "trained", "ResNet_epoch_*.pth")))
    best = epochs[-1] if epochs else best
dest = os.path.join(PROJ, "example", "classify", "ckpt", "stage2.pth")
if os.path.isfile(best):
    shutil.copy2(best, dest)
    print("saved", dest, os.path.getsize(dest))
else:
    print("warn: no checkpoint found")
