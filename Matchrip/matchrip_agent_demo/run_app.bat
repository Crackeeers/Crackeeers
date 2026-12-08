@echo off
chcp 65001 >nul 2>nul
echo ========================================
echo  MATCHRIP Route Recommendation System
echo ========================================
echo.

cd /d "%~dp0\.."

echo Starting Streamlit...
echo Open http://localhost:8501 in browser
echo Press Ctrl+C to stop
echo.
d:\app\python3.9_64\python.exe -m streamlit run matchrip_agent_demo\app.py --server.port 8501 --server.headless false
pause
