@echo off
setlocal
chcp 65001 >nul
cd /d "%~dp0"
if exist ".venv\Scripts\python.exe" goto install
where py >nul 2>nul
if errorlevel 1 goto usepython
py -3 -m venv .venv
if not errorlevel 1 goto install
:usepython
python -m venv .venv
if errorlevel 1 goto pythonerror
:install
".venv\Scripts\python.exe" -c "import torch, fastapi, uvicorn, rapidfuzz, pandas, sklearn, scipy, tqdm, openai, yaml; assert sklearn.__version__ == '1.6.1'" >nul 2>nul
if not errorlevel 1 goto run
".venv\Scripts\python.exe" -m pip install "torch>=2.5.1,<3" --index-url https://download.pytorch.org/whl/cpu
if errorlevel 1 goto installerror
".venv\Scripts\python.exe" -m pip install -r requirements.txt
if errorlevel 1 goto installerror
:run
echo Opening Matchrip at http://127.0.0.1:7860
start "" /b powershell -NoProfile -Command "for ($i=0;$i -lt 90;$i++){try{Invoke-WebRequest -UseBasicParsing -TimeoutSec 2 http://127.0.0.1:7860 | Out-Null;Start-Process 'http://127.0.0.1:7860';break}catch{Start-Sleep -Seconds 2}}"
".venv\Scripts\python.exe" matchrip_agent_demo/run_web.py
exit /b %errorlevel%
:pythonerror
echo Please install Python 3.11 or 3.12 and enable Add python.exe to PATH.
pause
exit /b 1
:installerror
echo Dependency installation failed. Check your network and run this file again.
pause
exit /b 1
