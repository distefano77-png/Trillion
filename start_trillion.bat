@echo off
cd /d C:\jarvis
call venv\Scripts\activate
start "" pythonw orb_window.py
python jarvis.py
