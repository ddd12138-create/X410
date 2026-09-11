@echo off
REM Same as start_spectrum_console.bat but asks the bridge for timing lines:
REM   LOG:FRAME pace: idx=.. avg_fps=.. jitter=..ms worst_dt=..ms path=..
REM   LOG:stage avg/worst ms: box_track=.. encode_emit=.. log_spec=.. stft_render=..
set "SPECTRUM_PROFILE_STAGES=1"
call "%~dp0start_x410_console.bat"
exit /b %ERRORLEVEL%
