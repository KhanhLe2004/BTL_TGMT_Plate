@echo off
cd /d "%~dp0"
set LOCK=dataset\data_add_processed\.watch_labels.lock
if not exist "%LOCK%" (
  echo Watcher khong chay.
  exit /b 0
)
for /f %%p in (%LOCK%) do taskkill /PID %%p /F
del "%LOCK%" 2>nul
echo Da dung watcher.
