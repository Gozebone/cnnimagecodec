@echo off
setlocal EnableExtensions EnableDelayedExpansion
cd /d "%~dp0"

rem   run.bat                 - setup (if needed) + final evaluation (default)
rem   run.bat all             - same
rem   run.bat eval            - final evaluation only
rem   run.bat baseline        - original baseline codec demo
rem   run.bat setup           - install inference requirements
rem   run.bat train           - setup training deps + run L1 training/export/import
rem   run.bat train-setup     - only check/install training requirements
rem   run.bat check           - check dependencies
rem
rem   Presentation is not rendered by these scripts; use the committed PDF.

set "MODE=%~1"
if "%MODE%"=="" set "MODE=all"
if /I "%MODE%"=="-h" goto usage
if /I "%MODE%"=="--help" goto usage
if /I "%MODE%"=="help" goto usage

set "PY=python"
if exist ".venv\Scripts\python.exe" set "PY=.venv\Scripts\python.exe"
where python >nul 2>nul
if errorlevel 1 (
    where py >nul 2>nul
    if not errorlevel 1 set "PY=py -3.11"
)

if /I "%MODE%"=="check" (
    %PY% --version
    %PY% -c "import tensorflow, numpy, PIL, skimage, numba, matplotlib, h5py" >nul 2>nul
    if errorlevel 1 ( echo Inference dependencies: MISSING ^(run run.bat setup^) ) else ( echo Inference dependencies: OK )
    %PY% -c "import torch, tensorflow, numpy, PIL, skimage, numba, matplotlib, h5py" >nul 2>nul
    if errorlevel 1 ( echo Training dependencies: MISSING ^(run run.bat train^) ) else ( echo Training dependencies: OK )
    goto end
)

rem If only Python 3.10 or older is available, obtain Python 3.11 via uv.
%PY% -c "import sys; raise SystemExit(0 if (3,10) <= sys.version_info[:2] < (3,12) else 1)" >nul 2>nul
if errorlevel 1 (
    where uv >nul 2>nul
    if errorlevel 1 (
        echo Warning: uv not found; continuing with the current Python.
        echo Training may fail if PyTorch has no wheel for this Python version.
        goto :python_ready
    )
    echo Python 3.10/3.11 not found; downloading 3.11 with uv ...
    uv python install 3.11
    if errorlevel 1 (
        echo Warning: uv could not install Python 3.11; continuing with the current Python.
        goto :python_ready
    )
    set "PY311="
    for /f "delims=" %%p in ('uv python find --managed-python 3.11') do set "PY311=%%p"
    if not defined PY311 (
        echo Warning: could not locate uv-managed Python 3.11; continuing with the current Python.
        goto :python_ready
    )
    if exist ".venv" (
        echo Recreating .venv with Python 3.11 ...
        rmdir /s /q .venv
    )
    "!PY311!" -m venv .venv
    set "PY=.venv\Scripts\python.exe"
)

:python_ready

if /I "%MODE%"=="train" goto :train_block
if /I "%MODE%"=="train-setup" goto :train_block

%PY% -c "import tensorflow, numpy, PIL, skimage, numba, matplotlib, h5py" >nul 2>nul
if errorlevel 1 (
    echo Installing inference requirements ...
    if not exist ".venv\Scripts\python.exe" %PY% -m venv .venv
    set "PY=.venv\Scripts\python.exe"
    ".venv\Scripts\python.exe" -m pip --version >nul 2>nul
    if errorlevel 1 ".venv\Scripts\python.exe" -m ensurepip --upgrade
    ".venv\Scripts\python.exe" -m pip install --upgrade pip
    ".venv\Scripts\python.exe" -m pip install -r requirements.txt
    if errorlevel 1 (
        echo.
        echo Installation failed. If the error mentions long paths, move the project
        echo to a short ASCII path such as C:\cnnimagecodec, delete .venv, and rerun.
        goto end
    )
)

if /I "%MODE%"=="setup" ( echo Inference setup complete. & goto end )
if /I "%MODE%"=="eval"     ( %PY% evaluate_final.py & goto end )
if /I "%MODE%"=="all"      ( %PY% evaluate_final.py & goto end )
if /I "%MODE%"=="codec"    ( %PY% evaluate_final.py & goto end )
if /I "%MODE%"=="final"    ( %PY% evaluate_final.py & goto end )
if /I "%MODE%"=="baseline" ( %PY% CNNImageCodec.py & goto end )
echo Unknown mode: %MODE%
goto usage
:train_block
if not exist ".venv\Scripts\python.exe" %PY% -m venv .venv
set "PY=.venv\Scripts\python.exe"
".venv\Scripts\python.exe" experiments\install_torch.py
if errorlevel 1 echo Warning: automatic PyTorch install failed; trying requirements-train.txt.
".venv\Scripts\python.exe" -c "import torch, tensorflow, numpy, PIL, skimage, numba, matplotlib, h5py" >nul 2>nul
if errorlevel 1 (
    echo Installing training requirements ...
    ".venv\Scripts\python.exe" -m pip --version >nul 2>nul
    if errorlevel 1 ".venv\Scripts\python.exe" -m ensurepip --upgrade
    ".venv\Scripts\python.exe" -m pip install --upgrade pip
    ".venv\Scripts\python.exe" -m pip install -r requirements-train.txt
    if errorlevel 1 (
        echo.
        echo Training requirements installation failed. If the error mentions long paths,
        echo move the project to a short ASCII path such as C:\cnnimagecodec, delete .venv, and rerun.
        goto train_failed
    )
)
".venv\Scripts\python.exe" -c "import torch; print('torch', torch.__version__, '| cuda available:', torch.cuda.is_available())"
if /I "%MODE%"=="train-setup" (
    echo Training requirements are installed.
    goto end
)
echo Running training pipeline ...
".venv\Scripts\python.exe" experiments\convert_keras_weights.py
if errorlevel 1 goto train_failed
if not exist "models\torch_weights_b1.npz" ( echo Conversion failed: models\torch_weights_b1.npz is missing. & goto train_failed )
for %%b in (1 2 3 4) do (
    echo --- L1 fine-tuning b=%%b ---
    ".venv\Scripts\python.exe" experiments\finetune_l1.py --b %%b --epochs 40
    if errorlevel 1 goto train_failed
    if not exist "models\l1_b%%b.pt" ( echo Training failed: models\l1_b%%b.pt is missing. & goto train_failed )
)
echo --- export to Keras ---
".venv\Scripts\python.exe" experiments\export_final_weights.py
if errorlevel 1 goto train_failed
if not exist "models\final_export_b1.npz" ( echo Export failed: models\final_export_b1.npz is missing. & goto train_failed )
".venv\Scripts\python.exe" experiments\import_final_keras.py
if errorlevel 1 goto train_failed
if not exist "models\encoder_l1_1_1.h5" ( echo Keras import failed: models\encoder_l1_1_1.h5 is missing. & goto train_failed )
echo Training finished. Run run.bat eval to regenerate results.
goto end
:train_failed
echo Training failed.
goto end

:usage
echo Usage: run.bat [all^|eval^|baseline^|setup^|train^|train-setup^|check]
:end
if "%~1"=="" pause
endlocal
