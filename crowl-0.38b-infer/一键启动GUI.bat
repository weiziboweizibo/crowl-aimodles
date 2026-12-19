@echo off
chcp 65001 >nul
setlocal
cd /d "%~dp0"
title CF Model GUI

echo ==================================================
echo    CF (CrowL-Fusion) 0.38B Model  -  GUI Launcher
echo ==================================================
echo.

rem ---- 1. locate a python that actually WORKS ----
rem Note: a `py` launcher can exist yet point at a python that has been moved or
rem uninstalled (e.g. "Unable to create process using 'E:\...\python.exe'").
rem So never trust `where`; always run --version and fall through on failure.
set "PY="
call :probe "py -3"
if defined PY goto :gotpy
call :probe "python"
if defined PY goto :gotpy
call :probe "python3"
if defined PY goto :gotpy
goto :nopy

:probe
%~1 --version >nul 2>nul
if %errorlevel%==0 set "PY=%~1"
goto :eof

:gotpy
echo [1/3] Python found:
%PY% --version
echo.

rem ---- 2. dependencies ----
echo [2/3] Checking dependencies (torch / tokenizers) ...
set "KMP_DUPLICATE_LIB_OK=TRUE"
%PY% -c "import torch, tokenizers" >nul 2>nul
if %errorlevel%==0 goto :depsok

echo       Not installed. Installing now, this may take several minutes ...
%PY% -m pip install -r requirements.txt
if not %errorlevel%==0 goto :pipfail
echo       Installed.
goto :depsdone

:depsok
echo       OK.
:depsdone
echo.

rem ---- 3. run ----
echo [3/3] Starting GUI server ...
echo.
%PY% gui_server.py %*
set "RC=%errorlevel%"
if not "%RC%"=="0" goto :runfail

echo.
echo Server stopped.
timeout /t 3 >nul
exit /b 0

:nopy
echo [ERROR] Python not found.
echo         Please install Python 3.9+ and tick "Add python.exe to PATH".
echo         https://www.python.org/downloads/
echo.
pause
exit /b 1

:pipfail
echo.
echo [ERROR] Dependency installation failed. Check your network / pip mirror.
echo         You may retry manually:  %PY% -m pip install -r requirements.txt
echo.
pause
exit /b 1

:runfail
echo.
echo [ERROR] Exited with code %RC%.
echo         See logs\gui.log for details.
echo.
pause
exit /b 1
