@echo off
echo Starting NLP2SQL Backend...
echo.

cd /d %~dp0

echo Starting backend server on http://localhost:8000
echo API docs available at http://localhost:8000/docs
echo.

start "" http://localhost:8000/docs
python -m uvicorn app.main:app --reload --port 8000
