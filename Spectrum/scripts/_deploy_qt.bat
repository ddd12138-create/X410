@echo off
call "C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat"
cd /d "c:\Users\admin\Desktop\X310\Spectrum\build_x410_console\Release"
"C:\Qt\5.15.2\msvc2019_64\bin\windeployqt.exe" --release --no-translations x410_console.exe
exit /b %ERRORLEVEL%
