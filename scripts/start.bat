@echo off
REM Double-click launcher: starts Vision Vault on http://127.0.0.1:8765 and opens the browser.
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0start.ps1" -Open %*
