@echo off
rem Double-click to open the whole interface in the browser. Needs Python 3.12 and the organizer files in data\ps1.
rem The first start installs requirements.txt into its own environment, so it needs the internet once.
cd /d "%~dp0"
title Fireline - keep this window open
if not exist "data\ps1\" (
  echo Put the organizer files in data\ps1 first.
  pause
  exit /b 1
)
set "ENVDIR=%LOCALAPPDATA%\fireline-venv"
if exist ".venv\Scripts\python.exe" set "ENVDIR=%~dp0.venv"
set "PY=%ENVDIR%\Scripts\python.exe"
if not exist "%PY%" py -3.12 -m venv "%ENVDIR%" || python -m venv "%ENVDIR%"
fc /b requirements.txt "%ENVDIR%\installed.txt" >nul 2>nul
if errorlevel 1 (
  echo Installing the packages. This happens once.
  "%PY%" -m pip install -r requirements.txt || goto failed
  copy /y requirements.txt "%ENVDIR%\installed.txt" >nul
)
echo Running the models. The browser opens by itself in about a minute.
"%PY%" run_demo.py --data data/ps1 --require-trained %* || goto failed
exit /b 0
:failed
echo Something went wrong, see the message above.
pause
exit /b 1
