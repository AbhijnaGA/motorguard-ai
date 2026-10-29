@echo off
setlocal
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
  echo Please run setup_windows.bat first.
  pause
  exit /b 1
)
if not exist "frontend\node_modules\vite\bin\vite.js" (
  echo Frontend dependencies missing. Please run setup_windows.bat first.
  pause
  exit /b 1
)
start "MOTORGUARD AI Backend" cmd /k ""%~dp0start_backend.bat""
start "MOTORGUARD AI Website" cmd /k ""%~dp0start_frontend.bat""
timeout /t 5 /nobreak >nul
start "" http://localhost:5173
