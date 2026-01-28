@echo off
echo ======================================================================
echo SentioBot - FAST Training (5-10 minutes)
echo ======================================================================
echo.
echo This will train a working model quickly using minimal data.
echo Perfect for testing and getting started fast!
echo.
pause

python train_model_fast.py

echo.
echo ======================================================================
echo Training complete!
echo You can now start the server with: start.bat
echo ======================================================================
pause
