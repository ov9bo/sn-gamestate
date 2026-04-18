@echo off
setlocal

set TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1
set PYTHONPATH=%~dp0..\plugins\calibration;%PYTHONPATH%

call .\.venv-modern\Scripts\python.exe .\scripts\patch_tracklab_eval.py
if errorlevel 1 exit /b %errorlevel%

echo y|.\.venv-modern\Scripts\tracklab.exe -cn soccernet ^
 dataset.nframes=750 ^
 eval_tracking=True ^
 test_tracking=True ^
 modules/jersey_number_detect=easyocr ^
 num_cores=1 ^
 modules.jersey_number_detect.batch_size=8 ^
 modules.reid.batch_size=8 ^
 modules.track.batch_size=8

endlocal
