@echo off
setlocal
set "SCRIPT_DIR=%~dp0"

python --version >nul 2>&1
if errorlevel 1 (
    echo [ERROR] Python is not installed or not in PATH.
    exit /b 1
)

python "%SCRIPT_DIR%models_downloader\download_models.py" --format gguf %*
exit /b %ERRORLEVEL%
