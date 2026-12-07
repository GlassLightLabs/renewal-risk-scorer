@echo off
rem Start the renewal risk app on this computer (Windows). It opens in your browser at http://localhost:8501
rem and only this computer can reach it. The first run sets up a private Python environment in .venv,
rem which takes about a minute. Close this window to stop the app.
cd /d "%~dp0"
if exist .venv\Scripts\renewal-risk.exe goto run

echo Setting up a private Python environment in .venv, about a minute the first time...
py -3 -m venv .venv 2>nul
if not exist .venv\Scripts\python.exe python -m venv .venv
if not exist .venv\Scripts\python.exe goto nopython
.venv\Scripts\python -m pip install --quiet --upgrade pip
.venv\Scripts\python -m pip install --quiet -e ".[app]"
if errorlevel 1 goto failed

:run
.venv\Scripts\renewal-risk app %*
goto end

:nopython
echo This needs Python 3.10 or newer. Get it from https://www.python.org/downloads/ and tick "Add python.exe to PATH".
pause
exit /b 1

:failed
echo The install did not finish. Check the messages above, or see docs/run-locally.md.
pause
exit /b 1

:end
