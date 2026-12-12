@echo off
rem MLOps project demo: menu for setup, start, traffic, checks (see scripts\demo.ps1).
rem Without arguments opens the menu; with arguments runs one action, e.g. "demo.cmd setup".
rem Files downloaded from the internet are marked as blocked by Windows, and on some
rem computers PowerShell policy (MachinePolicy) forbids running them. Clear the mark.
powershell -NoProfile -Command "Get-ChildItem -Path '%~dp0scripts\*.ps1' -ErrorAction SilentlyContinue | Unblock-File" >nul 2>&1
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0scripts\demo.ps1" %*
if errorlevel 1 pause
