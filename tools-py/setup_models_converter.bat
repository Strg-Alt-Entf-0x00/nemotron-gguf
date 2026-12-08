@echo off
setlocal

set "PROJECT_ROOT=%~dp0.."
for %%I in ("%PROJECT_ROOT%") do set "PROJECT_ROOT=%%~fI"
set "CONVERTER_DIR=%PROJECT_ROOT%\tools-py\models_converter"
set "UPSTREAM_DIR=%CONVERTER_DIR%\upstream"
set "VENV_DIR=%CONVERTER_DIR%\.venv-py312"
set "UPSTREAM_URL=https://github.com/NVIDIA/NeMo-Speech.cpp.git"
set /p UPSTREAM_COMMIT=<"%CONVERTER_DIR%\UPSTREAM_COMMIT.txt"

where git >nul 2>nul
if errorlevel 1 (
    echo ERROR: Git is required to fetch the pinned NVIDIA converter.
    exit /b 1
)

if not exist "%UPSTREAM_DIR%\.git" (
    if exist "%UPSTREAM_DIR%" (
        echo ERROR: "%UPSTREAM_DIR%" exists but is not a Git checkout.
        echo Move that directory aside and rerun this script.
        exit /b 1
    )
    git clone --filter=blob:none --no-checkout --no-recurse-submodules "%UPSTREAM_URL%" "%UPSTREAM_DIR%"
    if errorlevel 1 exit /b %errorlevel%
)

git -C "%UPSTREAM_DIR%" fetch --depth 1 origin %UPSTREAM_COMMIT%
if errorlevel 1 exit /b %errorlevel%
git -C "%UPSTREAM_DIR%" checkout --detach %UPSTREAM_COMMIT%
if errorlevel 1 exit /b %errorlevel%

if not exist "%VENV_DIR%\Scripts\python.exe" (
    py -3.12 -m venv "%VENV_DIR%"
    if errorlevel 1 (
        echo ERROR: Python 3.12 is required. Install it with the Python launcher and retry.
        exit /b 1
    )
)

"%VENV_DIR%\Scripts\python.exe" -m pip install --upgrade pip
if errorlevel 1 exit /b %errorlevel%
"%VENV_DIR%\Scripts\python.exe" -m pip install -r "%UPSTREAM_DIR%\requirements.txt"
if errorlevel 1 exit /b %errorlevel%
"%VENV_DIR%\Scripts\python.exe" -m pip check
if errorlevel 1 exit /b %errorlevel%

echo NVIDIA converter is ready at the pinned commit.
echo Run tools-py\convert_model_gguf.bat to convert the local checkpoint.
