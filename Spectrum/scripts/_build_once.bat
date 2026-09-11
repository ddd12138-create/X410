@echo off
call "C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat"
set PATH=C:\Program Files\CMake\bin;%PATH%
set CMAKE_PREFIX_PATH=C:\Qt\5.15.2\msvc2019_64
cd /d "c:\Users\admin\Desktop\X310\Spectrum\build_x410_console"
cmake "c:\Users\admin\Desktop\X310\Spectrum\console" -G "Visual Studio 17 2022" -A x64 -DCMAKE_PREFIX_PATH=C:/Qt/5.15.2/msvc2019_64 -DX410_OFFLINE_SPECTRUM=ON
if errorlevel 1 exit /b 1
cmake --build . --config Release
exit /b %ERRORLEVEL%
