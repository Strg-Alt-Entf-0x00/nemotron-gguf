@echo off
setlocal

set "ROOT=%~dp0"
set "BUILD_DIR=%ROOT%build"
set "INSTALL_DIR=%ROOT%install"
set "BUILD_TYPE=Release"

if /I "%~1"=="clean" goto clean
if /I "%~1"=="debug" set "BUILD_TYPE=Debug"
if /I "%~1"=="release" set "BUILD_TYPE=Release"
if not "%~1"=="" if /I not "%~1"=="debug" if /I not "%~1"=="release" (
    echo Usage: build.bat [debug^|release^|clean]
    exit /b 2
)

cmake -S "%ROOT%" -B "%BUILD_DIR%" -DCMAKE_BUILD_TYPE=%BUILD_TYPE% -DCMAKE_INSTALL_PREFIX="%INSTALL_DIR%"
if errorlevel 1 exit /b %errorlevel%

cmake --build "%BUILD_DIR%" --config "%BUILD_TYPE%" --parallel
if errorlevel 1 exit /b %errorlevel%

ctest --test-dir "%BUILD_DIR%" -C "%BUILD_TYPE%" --output-on-failure
if errorlevel 1 exit /b %errorlevel%

cmake --install "%BUILD_DIR%" --config "%BUILD_TYPE%"
if errorlevel 1 exit /b %errorlevel%

echo Nemotron ASR library installed to "%INSTALL_DIR%"
exit /b 0

:clean
if exist "%BUILD_DIR%" rmdir /s /q "%BUILD_DIR%"
if exist "%INSTALL_DIR%" rmdir /s /q "%INSTALL_DIR%"
exit /b 0
