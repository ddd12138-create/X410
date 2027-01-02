@echo off
REM Prefer C++ console when built; otherwise open the white Fusion console.
setlocal
cd /d "%~dp0.."

set "EXE=%CD%\build_x410_console\Release\x410_console.exe"
if not exist "%EXE%" set "EXE=%CD%\build_x410_console\x410_console.exe"

if exist "%EXE%" (
  call "%~dp0start_x410_console.bat"
  exit /b %ERRORLEVEL%
)

echo C++ x410_console.exe not found. Starting white Fusion console...
python -m spectrum_console
exit /b %ERRORLEVEL%
