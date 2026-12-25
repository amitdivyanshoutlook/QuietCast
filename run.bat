@echo off
title QuietCast Live Server
if exist venv\Scripts\activate.bat (
    call venv\Scripts\activate.bat
)
python quietcast_server.py
pause
