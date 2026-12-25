@echo off
setlocal
cd /d "%~dp0"
set "PYTHONDONTWRITEBYTECODE=1"
if not defined SUNS_SUPPORT set "SUNS_SUPPORT=%~dp0.."
if exist ".venv\Scripts\python.exe" (
  ".venv\Scripts\python.exe" src\suns_viewer.py %*
) else if exist "%USERPROFILE%\anaconda3\python.exe" (
  set "PATH=%USERPROFILE%\anaconda3;%USERPROFILE%\anaconda3\Library\bin;%USERPROFILE%\anaconda3\Scripts;%PATH%"
  "%USERPROFILE%\anaconda3\python.exe" src\suns_viewer.py %*
) else (
  python src\suns_viewer.py %*
)
if errorlevel 1 (
  echo See README.md for viewer setup instructions.
  pause
)
