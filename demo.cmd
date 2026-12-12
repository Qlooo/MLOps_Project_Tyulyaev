@echo off
rem MLOps project demo: menu for setup, start, traffic, checks (see scripts\demo.ps1).
rem Without arguments opens the menu; with arguments runs one action, e.g. "demo.cmd setup".
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0scripts\demo.ps1" %*
if errorlevel 1 pause
