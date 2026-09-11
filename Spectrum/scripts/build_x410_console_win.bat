@echo off
REM Build x410_console for Windows (MSVC + Qt5), offline Spectrum (no UHD).
setlocal EnableExtensions
cd /d "%~dp0.."

set "ROOT=%CD%\"
set "SRC=%ROOT%console"
set "BUILD=%ROOT%build_x410_console"
set "QT_PREFIX=%CMAKE_PREFIX_PATH%"

if "%QT_PREFIX%"=="" (
  if exist "C:\Qt\5.15.2\msvc2019_64" set "QT_PREFIX=C:\Qt\5.15.2\msvc2019_64"
  if exist "C:\Qt\5.15.2\msvc2017_64" set "QT_PREFIX=C:\Qt\5.15.2\msvc2017_64"
  if exist "D:\Qt\5.15.2\msvc2019_64" set "QT_PREFIX=D:\Qt\5.15.2\msvc2019_64"
)

if "%QT_PREFIX%"=="" (
  echo.
  echo [ERROR] Qt5 not found. Install Qt 5.15.x MSVC 64-bit and set:
  echo   set CMAKE_PREFIX_PATH=C:\Qt\5.15.2\msvc2019_64
  echo Then re-run from an "x64 Native Tools Command Prompt for VS".
  echo.
  exit /b 1
)

where cmake >nul 2>&1
if errorlevel 1 (
  echo [ERROR] cmake not in PATH.
  exit /b 1
)

where cl >nul 2>&1
if errorlevel 1 (
  echo [ERROR] MSVC cl.exe not in PATH.
  echo Open "x64 Native Tools Command Prompt for VS 2019/2022" and re-run.
  exit /b 1
)

echo Using Qt: %QT_PREFIX%
echo Source:   %SRC%
echo Build:    %BUILD%

if not exist "%BUILD%" mkdir "%BUILD%"
cd /d "%BUILD%"

cmake "%SRC%" -G "Ninja" -DCMAKE_PREFIX_PATH="%QT_PREFIX%" -DCMAKE_BUILD_TYPE=Release -DX410_OFFLINE_SPECTRUM=ON
if errorlevel 1 (
  echo Ninja generator failed — trying Visual Studio 17 2022...
  cmake "%SRC%" -G "Visual Studio 17 2022" -A x64 -DCMAKE_PREFIX_PATH="%QT_PREFIX%" -DX410_OFFLINE_SPECTRUM=ON
  if errorlevel 1 (
    echo Trying Visual Studio 16 2019...
    cmake "%SRC%" -G "Visual Studio 16 2019" -A x64 -DCMAKE_PREFIX_PATH="%QT_PREFIX%" -DX410_OFFLINE_SPECTRUM=ON
    if errorlevel 1 exit /b 1
  )
  cmake --build . --config Release
) else (
  cmake --build . --config Release
)

if errorlevel 1 exit /b 1

echo.
echo Build OK. Run:
echo   scripts\start_spectrum_console.bat
echo.
exit /b 0
