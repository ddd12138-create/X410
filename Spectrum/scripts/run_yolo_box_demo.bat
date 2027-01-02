@echo off
REM Headless hybrid live-box smoke test (CPU-friendly, async domain).
setlocal
cd /d "%~dp0.."
set "RFUAV_ROOT=%CD%\RFUAV"
set "PYTHONNOUSERSITE=1"
set "PYTHONUNBUFFERED=1"

set "IQ=%CD%\..\IQ_dataset\RFUAV\DJIMINI4PRO\DJI MINI4 PRO\VTSBW=10\pack1_0-1s.iq"
if not exist "%IQ%" (
  echo ERROR: demo IQ not found: %IQ%
  exit /b 1
)

python -u bridge\waterfall_live_bridge.py ^
  --iq "%IQ%" ^
  --source file --detect --box-source hybrid --mode single --device cpu ^
  --scroll-profile smooth --fps 11 --box-every 2 ^
  --yolo-box-every 10 --yolo-box-interval-sec 1.0 --domain-max-rows 768 ^
  --detect-every-sec 0.50 --max-frames 40 ^
  --cla-weight weights\weight\exp1\ResNet50.pth ^
  --det-weight weights\weight\RFUAV_stage1.pt ^
  --cfg configs\inference_rfuav5.yaml

exit /b %ERRORLEVEL%
