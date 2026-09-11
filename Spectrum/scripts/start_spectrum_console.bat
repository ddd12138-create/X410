@echo off
REM Prefer C++ console; do not open PyQt mock.
call "%~dp0start_x410_console.bat"
exit /b %ERRORLEVEL%
