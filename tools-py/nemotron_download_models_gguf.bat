@echo off
setlocal
call "%~dp0nemotron_download_models_py.bat" --format gguf %*
exit /b %errorlevel%
