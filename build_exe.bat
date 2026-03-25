@echo off
setlocal

cd /d "%~dp0"

set VENV_DIR=.venv_build
set TS=%DATE:~-4%%DATE:~3,2%%DATE:~0,2%_%TIME:~0,2%%TIME:~3,2%%TIME:~6,2%_%RANDOM%
set TS=%TS: =0%
set WHISPER_EXE_NAME=WhisperTranscriber_GPU_%TS%

if not exist "%VENV_DIR%\\Scripts\\python.exe" (
  python -m venv "%VENV_DIR%"
  if errorlevel 1 (
    echo Failed to create venv.
    exit /b 1
  )
)

"%VENV_DIR%\\Scripts\\python.exe" -m pip install -r requirements.txt
if errorlevel 1 (
  echo Dependency install failed.
  exit /b 1
)

"%VENV_DIR%\\Scripts\\pyinstaller.exe" --noconfirm whisper.spec
if errorlevel 1 (
  echo Build failed.
  exit /b 1
)

echo Build OK. Output: dist\%WHISPER_EXE_NAME%.exe
