@echo off
echo Starting frontend...
echo.

cd /d %~dp0\frontend
start "" http://localhost:3000
python -m http.server 3000
