@echo off
setlocal
cd /d "%~dp0"
echo ===============================================
echo MOTORGUARD AI - FIRST-TIME SETUP
echo ===============================================
where py >nul 2>&1
if errorlevel 1 (
  echo Python launcher not found. Install Python 3.12+ from python.org and enable Add to PATH.
  pause
  exit /b 1
)
where node >nul 2>&1
if errorlevel 1 (
  echo Node.js not found. Install Node.js 20+ from nodejs.org, then rerun this file.
  pause
  exit /b 1
)
if not exist ".venv\Scripts\python.exe" py -3 -m venv .venv
call .venv\Scripts\activate.bat
python -m pip install --upgrade pip
if errorlevel 1 goto fail
pip install -r requirements.txt
if errorlevel 1 goto fail
python -m ml.generate_dataset
if errorlevel 1 goto fail
python -m ml.train_model
if errorlevel 1 goto fail
cd frontend
call npm install --no-audit --no-fund
if errorlevel 1 goto fail
cd ..
echo.
echo Setup complete. Double-click start_motorguard.bat to launch the app.
pause
exit /b 0
:fail
echo.
echo Setup failed. Copy the error above and share it for debugging.
pause
exit /b 1
