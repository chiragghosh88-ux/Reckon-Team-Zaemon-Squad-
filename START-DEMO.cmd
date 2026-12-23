@echo off
setlocal
cd /d "%~dp0"
set "MODE=--demo"
if /i "%~1"=="--live" set "MODE=--live"
if exist ".venv\Scripts\python.exe" goto ready
where py >nul 2>&1
if errorlevel 1 (
    python -m venv .venv
) else (
    py -3 -m venv .venv
)
if errorlevel 1 goto problem
:ready
".venv\Scripts\python.exe" -c "import fastapi,uvicorn,google.genai,numpy,httpx,pypdf,dotenv" >nul 2>&1
if not errorlevel 1 goto run
echo Installing RECKON dependencies into this folder for first use...
".venv\Scripts\python.exe" -m pip install -r requirements.txt
if errorlevel 1 goto problem
:run
".venv\Scripts\python.exe" -u launch.py %MODE%
if errorlevel 1 goto problem
exit /b 0
:problem
echo Cannot start RECKON. Check the message above. Extract All first and use Python 3.11 or 3.12.
pause
exit /b 1
