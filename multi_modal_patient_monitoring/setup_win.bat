@echo off
powershell.exe -NoProfile -ExecutionPolicy RemoteSigned -File "%~dp0scripts\windows\mmpm.ps1" setup %*
exit /b %ERRORLEVEL%