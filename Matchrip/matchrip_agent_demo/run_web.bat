@echo off
cd /d "%~dp0.."
python -m uvicorn matchrip_agent_demo.api_server:app --host 0.0.0.0 --port 7860
pause
