@echo off
cd /d "%~dp0frontend"
if not exist "node_modules\vite\bin\vite.js" (
  echo Run setup_windows.bat first.
  pause
  exit /b 1
)
npm run dev -- --host 0.0.0.0
pause
