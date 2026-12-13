@echo off
setlocal
set "PROJECT_ROOT=%~dp0.."
for %%I in ("%PROJECT_ROOT%") do set "PROJECT_ROOT=%%~fI"
set "DOWNLOADER_DIR=%PROJECT_ROOT%\tools-py\nemotron_models_downloader"
set "VENV_DIR=%DOWNLOADER_DIR%\.venv"
set "PYTHON=%VENV_DIR%\Scripts\python.exe"

if not exist "%PYTHON%" (
    py -3.12 -m venv "%VENV_DIR%"
    if errorlevel 1 (
        echo ERROR: Python 3.12 is required to create the downloader environment.
        exit /b 1
    )
)
"%PYTHON%" -c "import sys; sys.exit(0 if sys.version_info[:2] == (3, 12) else 1)"
if errorlevel 1 (
    echo ERROR: The downloader environment must use Python 3.12.
    exit /b 1
)
"%PYTHON%" -c "import huggingface_hub" >nul 2>&1
if errorlevel 1 (
    "%PYTHON%" -m pip install --upgrade -r "%DOWNLOADER_DIR%\requirements.txt"
    if errorlevel 1 exit /b 1
)
set "PATH=%VENV_DIR%\Scripts;%PATH%"
"%PYTHON%" "%DOWNLOADER_DIR%\nemotron_download_models.py" --format py %*
exit /b %errorlevel%
