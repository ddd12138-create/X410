# Spectrum RFUAV — YUNZHUO H16 微调说明

## 环境

```bash
cd Spectrum/RFUAV
set PYTHONNOUSERSITE=1
```

## 三步流程

```bash
# 1. IQ → 分类数据集（dataset/yunzhuo_h16/）
python ../tools/prepare_yunzhuo_dataset.py

# 2. 训练分类器
python ../tools/train_classifier.py

# 3. 在 Spectrum 控制台 Spectrum 标签启动瀑布图
```

当前 Windows 控制台默认使用 `Spectrum/weights` 下的 5 类 HF ResNet50，而不是 YunZhuo `stage2.pth`。
