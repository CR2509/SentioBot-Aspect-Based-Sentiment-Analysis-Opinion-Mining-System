@echo off
echo ======================================================================
echo SentioBot - Starting Server
echo ======================================================================
echo.

REM Set Groq API key (replace with your actual key)
REM set GROQ_API_KEY=your_api_key_here

echo Starting server...
echo.
echo Access at: http://localhost:8000
echo.

python run_server_groq.py

pause
