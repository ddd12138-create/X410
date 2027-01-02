@echo off
REM Recommended Spectrum live hybrid launch (async domain, ~11fps).
setlocal
cd /d "%~dp0.."
set "RFUAV_ROOT=%CD%\RFUAV"
set "PYTHONNOUSERSITE=1"
set "PYTHONUNBUFFERED=1"

if "%~1"=="" (
  set "IQ=%CD%\..\IQ_dataset\RFUAV\DJIMINI4PRO\DJI MINI4 PRO\VTSBW=10\pack1_0-1s.iq"
) else (
  set "IQ=%~1"
)

python -u bridge\waterfall_live_bridge.py ^
  --iq "%IQ%" ^
  --source file --detect --loop --box-source hybrid --mode single --device cpu ^
  --scroll-profile smooth --fps 11 --box-every 2 --box-max-miss 5 ^
  --yolo-box-every 10 --yolo-box-interval-sec 1.0 --domain-max-rows 768 ^
  --bbox-percentile 65 --snr-min-db 3.5 --coast-snr 3.0 --energy-min-db 2.5 ^
  --identity-label-ttl 3 --detect-every-sec 0.50 ^
  --cla-weight weights\weight\exp1\ResNet50.pth ^
  --det-weight weights\weight\RFUAV_stage1.pt ^
  --cfg configs\inference_rfuav5.yaml

exit /b %ERRORLEVEL%
