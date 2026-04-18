@echo off
setlocal

if "%~1"=="" (
  echo Usage: scripts\run_custom_clip_gpu.cmd "D:\path\to\clip.mp4" [nframes]
  echo.
  echo You can also pass a YouTube URL instead of a local path.
  exit /b 2
)

set TRACKLAB_VIDEO_PATH=%~1
set TRACKLAB_NFRAMES=%~2
if "%TRACKLAB_NFRAMES%"=="" set TRACKLAB_NFRAMES=750

set TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1
set PYTHONPATH=%~dp0..\plugins\calibration;%PYTHONPATH%

call .\.venv-modern\Scripts\python.exe .\scripts\patch_tracklab_eval.py
if errorlevel 1 exit /b %errorlevel%

.\.venv-modern\Scripts\tracklab.exe -cn soccernet ^
 dataset=youtube ^
 dataset.eval_set=val ^
 dataset.nframes=%TRACKLAB_NFRAMES% ^
 eval_tracking=False ^
 test_tracking=True ^
 num_cores=1 ^
 modules/jersey_number_detect=easyocr ^
 modules.bbox_detector.batch_size=8 ^
 modules.jersey_number_detect.batch_size=8 ^
 modules.reid.batch_size=8 ^
 modules.track.batch_size=8

endlocal
