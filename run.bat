@echo off
setlocal EnableExtensions
cd /d "%~dp0"

rem   run.bat                 - final evaluation
rem   run.bat eval            - same
rem   run.bat baseline        - original baseline codec demo
rem   run.bat presentation    - compile the Typst presentation
rem   run.bat all             - evaluation + presentation
rem   run.bat setup           - create .venv and install requirements
rem   run.bat check           - check dependencies

set "MODE=%~1"
if "%MODE%"=="" set "MODE=eval"
if /I "%MODE%"=="-h" goto usage
if /I "%MODE%"=="--help" goto usage
if /I "%MODE%"=="help" goto usage

if /I "%MODE%"=="presentation" (
    where typst >nul 2>nul
    if errorlevel 1 ( echo typst not found; goto end )
    typst compile --root . presentation\presentation.typ presentation\presentation.pdf
    echo Wrote presentation\presentation.pdf
    goto end
)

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
    if errorlevel 1 ( echo Dependencies: MISSING ^(run run.bat setup^) ) else ( echo Dependencies: OK )
    goto end
)

%PY% -c "import tensorflow, numpy, PIL, skimage, numba, matplotlib, h5py" >nul 2>nul
if errorlevel 1 (
    echo Installing requirements ...
    if not exist ".venv\Scripts\python.exe" %PY% -m venv .venv
    set "PY=.venv\Scripts\python.exe"
    ".venv\Scripts\python.exe" -m pip install --upgrade pip
    ".venv\Scripts\python.exe" -m pip install -r requirements.txt
)

if /I "%MODE%"=="setup" ( echo Setup complete. & goto end )
if /I "%MODE%"=="eval"   ( %PY% evaluate_final.py & goto end )
if /I "%MODE%"=="codec"  ( %PY% evaluate_final.py & goto end )
if /I "%MODE%"=="final"  ( %PY% evaluate_final.py & goto end )
if /I "%MODE%"=="baseline" ( %PY% CNNImageCodec.py & goto end )
if /I "%MODE%"=="all" (
    %PY% evaluate_final.py
    where typst >nul 2>nul
    if not errorlevel 1 (
        typst compile --root . presentation\presentation.typ presentation\presentation.pdf
        echo Wrote presentation\presentation.pdf
    )
    goto end
)
echo Unknown mode: %MODE%
:usage
echo Usage: run.bat [eval^|baseline^|presentation^|all^|setup^|check]
:end
if "%~1"=="" pause
endlocal
