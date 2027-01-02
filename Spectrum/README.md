# Spectrum Console — Windows offline (MSVC + Qt5)

Self-contained Spectrum / RFUAV IQ-file console. No Live SDR / UHD on Windows.

## Layout

| Path | Role |
|------|------|
| `console/` | C++ Qt5 UI sources + `CMakeLists.txt` |
| `bridge/` | Waterfall + detect stdout protocol (`waterfall_live_bridge.py`) |
| `RFUAV/` | Runtime Python lib (`graphic/`, `utils/`) |
| `spectrum_console/` | Optional PyQt5 UI fallback |
| `configs/` | `inference_rfuav5.yaml`, `two_stage.json`, class names |
| `tools/` | Weights download, verify, export demo, training helpers |
| `scripts/` | Build / launch / smoke-test `.bat` files |
| `weights/` | HF ResNet50 + YOLO stage1 |
| `results/` | Optional smoke / debug outputs |

IQ files stay under `../IQ_dataset/RFUAV/`.

## Prerequisites

1. Visual Studio 2019/2022 (MSVC x64)
2. Qt 5.15.x MSVC 64-bit (e.g. `C:\Qt\5.15.2\msvc2019_64`)
3. CMake ≥ 3.16
4. Python 3.10+ (`requirements.txt`)
5. Weights (`python tools\download_rfuav_weights.py`)

```bat
cd /d c:\Users\admin\Desktop\X410\Spectrum
python -m pip install -r requirements.txt
python tools\download_rfuav_weights.py
python tools\verify_rfuav5_classify.py
```

## Build

Open **x64 Native Tools Command Prompt for VS**, then:

```bat
cd /d c:\Users\admin\Desktop\X410\Spectrum
set CMAKE_PREFIX_PATH=C:\Qt\5.15.2\msvc2019_64
build_x410_console_win.bat
```

CMake uses `console/` with `X410_OFFLINE_SPECTRUM=1` (no UHD).

## Run

PyQt console (no MSVC/Qt build required):

```bat
cd /d C:\Users\5201314\X410\Spectrum
python -m spectrum_console
```

C++ console, after building:

```bat
start_spectrum_console.bat
```

### Spectrum tab

1. Source: **Live SDR (X410)** for real-time capture, or **IQ file** for offline playback
2. Live: set Fc / Gain / Fs, keep default X410 `dev-args`
3. Enable detection → **Start waterfall**

Expected 5-class labels: `DJIAVATA2`, `DJIFPVCOMBO`, `DJIMAVIC3PRO`, `DJIMINI3`, `DJIMINI4PRO`.

Expected 5-class labels: `DJIAVATA2`, `DJIFPVCOMBO`, `DJIMAVIC3PRO`, `DJIMINI3`, `DJIMINI4PRO`.

## Headless smoke (no Qt)

```bat
cd /d c:\Users\admin\Desktop\X410\Spectrum
scripts\run_yolo_box_demo.bat
```

Or:

```bat
set RFUAV_ROOT=%CD%\RFUAV
python -u bridge\waterfall_live_bridge.py ^
  --iq "..\IQ_dataset\RFUAV\DJIMINI4PRO\DJI MINI4 PRO\VTSBW=10\pack1_0-1s.iq" ^
  --source file --detect --box-source hybrid --mode single --device cpu ^
  --fps 4 --box-every 2 --yolo-box-every 4 --max-frames 40 ^
  --cla-weight weights\weight\exp1\ResNet50.pth ^
  --det-weight weights\weight\RFUAV_stage1.pt ^
  --cfg configs\inference_rfuav5.yaml
```

## Protocol

Stdout: `LOG:` `STATUS:` `ERROR:` `FRAME:` / `FRAME_BIN:` `COL_BIN:` `DETECT:` `SIGIMG:` `SNAP:` `EXIT:`  
Stdin: `pause` / `resume` / `stop` / `snapshot`

## Optional PyQt5 UI

```bat
python -m spectrum_console
```

## Env vars

| Variable | Default |
|----------|---------|
| `RFUAV_ROOT` | `Spectrum/RFUAV` |
| `SPECTRUM_ROOT` | `Spectrum/` |
| `SPECTRUM_BRIDGE_PY` | `Spectrum/bridge/waterfall_live_bridge.py` |
| `SPECTRUM_CLA_WEIGHT` | `weights/weight/exp1/ResNet50.pth` |
| `SPECTRUM_DET_WEIGHT` | `weights/weight/RFUAV_stage1.pt` |
| `SPECTRUM_CFG` | `configs/inference_rfuav5.yaml` |
