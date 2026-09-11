@echo off
REM Real X410 C++ Qt Console — Spectrum offline. Forces downloaded HF weights.
setlocal
cd /d "%~dp0.."

set "EXE=%CD%\build_x410_console\Release\x410_console.exe"
if not exist "%EXE%" set "EXE=%CD%\build_x410_console\x410_console.exe"

if not exist "%EXE%" (
  echo [ERROR] Missing: build_x410_console\Release\x410_console.exe
  echo Run scripts\build_x410_console_win.bat first.
  pause
  exit /b 1
)

set "RFUAV_ROOT=%CD%\RFUAV"
set "SPECTRUM_ROOT=%CD%"
set "SPECTRUM_BRIDGE_PY=%CD%\bridge\waterfall_live_bridge.py"
set "SPECTRUM_CLA_WEIGHT=%CD%\weights\weight\exp1\ResNet50.pth"
set "SPECTRUM_DET_WEIGHT=%CD%\weights\weight\RFUAV_stage1.pt"
set "SPECTRUM_CFG=%CD%\configs\inference_rfuav5.yaml"
set "PATH=C:\Qt\5.15.2\msvc2019_64\bin;%PATH%"

if not exist "%SPECTRUM_CLA_WEIGHT%" (
  echo [ERROR] Missing classifier weight: %SPECTRUM_CLA_WEIGHT%
  echo Run: python tools\download_rfuav_weights.py
  pause
  exit /b 1
)
if not exist "%SPECTRUM_DET_WEIGHT%" (
  echo [ERROR] Missing detector weight: %SPECTRUM_DET_WEIGHT%
  echo Run: python tools\download_rfuav_weights.py
  pause
  exit /b 1
)

echo Starting Spectrum console with HF weights:
echo   CLA: %SPECTRUM_CLA_WEIGHT%
echo   DET: %SPECTRUM_DET_WEIGHT%
echo   EXE: %EXE%
start "" "%EXE%"
exit /b 0
