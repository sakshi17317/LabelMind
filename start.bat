
@echo off
title LabelMind Launcher

cd /d "%~dp0"

echo Starting LabelMind Backend...
start "LabelMind Backend" /D "%~dp0" cmd /k ""%~dp0venv\Scripts\python.exe" -m uvicorn backend.app.main:app --host 127.0.0.1 --port 8001"

echo Starting LabelMind Frontend...
start "LabelMind Frontend" /D "%~dp0frontend" cmd /k "npm run dev -- --host 127.0.0.1"

timeout /t 8 /nobreak >nul

start "" "http://localhost:5173"

echo LabelMind startup completed.
