@echo off
echo ======================================================================
echo SentioBot - Starting Server
echo ======================================================================
echo.

REM Set your Groq API key (replace your_api_key_here with your key from https://console.groq.com)
set GROQ_API_KEY=your_api_key_here

echo Starting server...
echo.
echo Access at: http://localhost:8000
echo.

python run_server_groq.py

pause
