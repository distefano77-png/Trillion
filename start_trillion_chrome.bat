@echo off
cd /d C:\jarvis
call venv\Scripts\activate
start "" chrome --app=http://localhost:8760/ --window-size=320,340
python jarvis.py
