@echo off
setlocal

set "PROJECT_ROOT=%~dp0.."
for %%I in ("%PROJECT_ROOT%") do set "PROJECT_ROOT=%%~fI"
set "CONVERTER_DIR=%PROJECT_ROOT%\tools-py\nemotron_models_converter"
set "UPSTREAM_DIR=%CONVERTER_DIR%\.upstream"
set "LEGACY_UPSTREAM_DIR=%CONVERTER_DIR%\upstream"
set "VENV_DIR=%CONVERTER_DIR%\.venv"
set "PYTHON=%VENV_DIR%\Scripts\python.exe"
set "CONVERTER_SCRIPT=%CONVERTER_DIR%\nemotron_convert_model.py"
set "UPSTREAM_URL=https://github.com/NVIDIA/NeMo-Speech.cpp.git"
set /p UPSTREAM_COMMIT=<"%CONVERTER_DIR%\UPSTREAM_COMMIT.txt"

where git >nul 2>nul
if errorlevel 1 (
    echo ERROR: Git is required to fetch the pinned NVIDIA converter.
    exit /b 1
)
if not exist "%UPSTREAM_DIR%" (
    if exist "%LEGACY_UPSTREAM_DIR%" (
        if not exist "%LEGACY_UPSTREAM_DIR%\.git" (
            echo ERROR: "%LEGACY_UPSTREAM_DIR%" exists but is not a Git checkout.
            exit /b 1
        )
        move "%LEGACY_UPSTREAM_DIR%" "%UPSTREAM_DIR%" >nul
        if errorlevel 1 (
            echo ERROR: Could not move the existing NVIDIA converter checkout.
            exit /b 1
        )
    )
)
if not exist "%UPSTREAM_DIR%\.git" (
    if exist "%UPSTREAM_DIR%" (
        echo ERROR: "%UPSTREAM_DIR%" exists but is not a Git checkout.
        exit /b 1
    )
    git clone --filter=blob:none --no-checkout --no-recurse-submodules "%UPSTREAM_URL%" "%UPSTREAM_DIR%"
    if errorlevel 1 exit /b 1
)
set "CURRENT_COMMIT="
for /f "delims=" %%C in ('git -C "%UPSTREAM_DIR%" rev-parse HEAD 2^>nul') do set "CURRENT_COMMIT=%%C"
if "%CURRENT_COMMIT%"=="%UPSTREAM_COMMIT%" goto source_ready
git -C "%UPSTREAM_DIR%" fetch --depth 1 origin %UPSTREAM_COMMIT%
if errorlevel 1 exit /b 1
git -C "%UPSTREAM_DIR%" checkout --detach %UPSTREAM_COMMIT%
if errorlevel 1 exit /b 1

:source_ready
if not exist "%PYTHON%" (
    py -3.12 -m venv "%VENV_DIR%"
    if errorlevel 1 (
        echo ERROR: Python 3.12 is required. Install it with the Python launcher and retry.
        exit /b 1
    )
)
"%PYTHON%" -c "import sys; sys.exit(0 if sys.version_info[:2] == (3, 12) else 1)"
if errorlevel 1 (
    echo ERROR: The converter environment must use Python 3.12.
    exit /b 1
)

set "REQUIREMENTS_HASH_FILE=%VENV_DIR%\requirements.%RANDOM%.sha256.tmp"
"%PYTHON%" -c "import hashlib,pathlib,sys; print(hashlib.sha256(pathlib.Path(sys.argv[1]).read_bytes()).hexdigest())" "%UPSTREAM_DIR%\requirements.txt" > "%REQUIREMENTS_HASH_FILE%"
if errorlevel 1 (
    del /q "%REQUIREMENTS_HASH_FILE%" >nul 2>nul
    echo ERROR: Could not calculate the converter requirements hash.
    exit /b 1
)
set "REQUIREMENTS_HASH="
set /p REQUIREMENTS_HASH=<"%REQUIREMENTS_HASH_FILE%"
del /q "%REQUIREMENTS_HASH_FILE%" >nul 2>nul
if not defined REQUIREMENTS_HASH (
    echo ERROR: Could not calculate the converter requirements hash.
    exit /b 1
)
set "REQUIREMENTS_MARKER=%VENV_DIR%\requirements.sha256"
set "INSTALLED_HASH="
if exist "%REQUIREMENTS_MARKER%" set /p INSTALLED_HASH=<"%REQUIREMENTS_MARKER%"
if "%REQUIREMENTS_HASH%"=="%INSTALLED_HASH%" goto run_converter
if defined INSTALLED_HASH goto install_requirements
"%PYTHON%" -c "import torch,gguf,transformers,huggingface_hub" >nul 2>&1
if errorlevel 1 goto install_requirements
"%PYTHON%" -m pip check >nul 2>&1
if errorlevel 1 goto install_requirements
>"%REQUIREMENTS_MARKER%" echo %REQUIREMENTS_HASH%
goto run_converter

:install_requirements
"%PYTHON%" -m pip install --upgrade pip
if errorlevel 1 exit /b 1
"%PYTHON%" -m pip install --upgrade -r "%UPSTREAM_DIR%\requirements.txt"
if errorlevel 1 exit /b 1
"%PYTHON%" -m pip check
if errorlevel 1 exit /b 1
>"%REQUIREMENTS_MARKER%" echo %REQUIREMENTS_HASH%

:run_converter
"%PYTHON%" "%CONVERTER_SCRIPT%" %*
exit /b %errorlevel%
