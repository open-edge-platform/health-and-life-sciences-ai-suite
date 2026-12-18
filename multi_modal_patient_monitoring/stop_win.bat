@echo off
powershell.exe -NoProfile -ExecutionPolicy RemoteSigned -File "%~dp0scripts\windows\mmpm.ps1" down %*
exit /b %ERRORLEVEL%