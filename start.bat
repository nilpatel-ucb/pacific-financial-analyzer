@echo off
echo 🌊 Pacific Financial Analyzer
echo ==============================
pip install -r requirements.txt
echo Starting server at http://localhost:8000
echo Press Ctrl+C to stop
echo.
python server.py
pause
