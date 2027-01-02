# X410 无人机频谱检测

基于 USRP X410 / RFUAV 的 **频谱检测与无人机图传机型识别** 工程。Windows 上运行离线 IQ 控制台：能量检测 + SNR 门控框选，再由 ResNet50 做五类分类。

测向（AOA/DOA）在独立仓库：[ddd12138-create/AOA](https://github.com/ddd12138-create/AOA)。

## 本仓库不包含 IQ 数据

`IQ_dataset/` 下的 RFUAV 录音体积约 **36 GB**，因此 **没有上传到 GitHub**。

克隆后请自行下载：

```bat
cd IQ_dataset
python download_rfuav_subset.py
```

- 来源：[Hugging Face datasets/kitofrank/RFUAV](https://huggingface.co/datasets/kitofrank/RFUAV)
- 当前子集：`DJIMINI4PRO`、`DJIMAVIC3PRO`、`DJIMINI3`
- 控制台读取形如 `IQ_dataset/RFUAV/<机型>/.../pack*_0-1s.iq` 的文件

模型权重（ResNet50 + YOLOv5 stage1，约 150 MB）同样不进仓库，在 `Spectrum/` 下执行：

```bat
python tools\download_rfuav_weights.py
python tools\verify_rfuav5_classify.py
```

## 目录

| 路径 | 说明 |
|------|------|
| `Spectrum/` | 主工程：Qt 控制台 + Python 检测桥 + RFUAV 运行库 |
| `IQ_dataset/` | IQ 下载脚本（数据需另下，见上） |
| `Functional_Verification/` | X410 收发 / 识别功能验证脚本 |
| `uhd_images/` | USRP X300/X310 FPGA 镜像 |
| `X410硬件实物/` | 主机、TwinRX、同步时钟照片 |

## Spectrum 控制台

检测流程：**IQ → STFT 瀑布图 → 能量检测 + SNR 门控 → ResNet50 五类识别**  
（`DJIAVATA2` / `DJIFPVCOMBO` / `DJIMAVIC3PRO` / `DJIMINI3` / `DJIMINI4PRO`）。YOLOv5 只做异步辅助，不扛每一帧框选。

### 环境

- Windows x64，Visual Studio 2019/2022，Qt 5.15 MSVC 64-bit，CMake ≥ 3.16
- Python 3.10+（`Spectrum/requirements.txt`）

### 编译与运行

```bat
cd Spectrum
python -m pip install -r requirements.txt
python tools\download_rfuav_weights.py
set CMAKE_PREFIX_PATH=C:\Qt\5.15.2\msvc2019_64
build_x410_console_win.bat
start_spectrum_console.bat
```

实时识别：

```bat
cd Spectrum
python tools\download_rfuav_weights.py
python -m spectrum_console
```

控制台默认 **Live SDR (X410)**。设好 Fc / Gain / Fs 后勾选 Enable detection，再点 Start waterfall。离线回放可改选 **IQ file**。

更细的说明见 [`Spectrum/README.md`](Spectrum/README.md)。

## 许可与上游

频谱检测运行库精简自 [RFUAV](https://github.com/kitoweeknd/RFUAV)（[arXiv:2503.09033](https://arxiv.org/abs/2503.09033)）。数据集与权重来自同一项目的 Hugging Face 发布。
