@echo off
setlocal

set "PROJECT_ROOT=%~dp0.."
for %%I in ("%PROJECT_ROOT%") do set "PROJECT_ROOT=%%~fI"
set "PYTHON=%PROJECT_ROOT%\tools-py\models_converter\.venv-py312\Scripts\python.exe"

if not exist "%PYTHON%" (
    echo ERROR: Converter environment not found. Run tools-py\setup_models_converter.bat first.
    exit /b 1
)

"%PYTHON%" "%PROJECT_ROOT%\tools-py\models_converter\convert_model.py" %*
exit /b %errorlevel%
