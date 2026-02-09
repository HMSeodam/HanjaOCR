@echo off
chcp 65001 >nul 2>&1
cd /d "%~dp0"
title HanjaOCR - Windows EXE Build

echo ======================================================
echo   HanjaOCR - Windows EXE Build
echo ======================================================
echo.

REM Python check
python --version >nul 2>&1
if errorlevel 1 (
    echo [ERROR] Python not found.
    echo         https://www.python.org/downloads/
    echo         "Add Python to PATH" must be checked!
    echo.
    pause
    exit /b 1
)

echo [1/3] Installing packages...
pip install -r requirements.txt --quiet
if errorlevel 1 (
    echo [ERROR] Package install failed
    pause
    exit /b 1
)
echo       Done!
echo.

echo [2/3] Downloading NDL OCR models (~77MB, first time only)...
python -m app.model_downloader
if errorlevel 1 (
    echo [ERROR] Model download failed. Check internet connection.
    pause
    exit /b 1
)
echo.

echo [3/3] Building EXE... (may take a few minutes)
python build_exe.py
if errorlevel 1 (
    echo [ERROR] Build failed
    pause
    exit /b 1
)

echo.
echo ======================================================
echo   Build complete!
echo   Run: dist\HanjaOCR\HanjaOCR.exe
echo ======================================================
echo.

explorer dist\HanjaOCR

pause
