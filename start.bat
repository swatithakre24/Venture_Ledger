@echo off
setlocal
set "ROOT=%~dp0"
set "BACKEND=%ROOT%backend"
set "FRONTEND=%ROOT%frontend"

where node >nul 2>nul
if errorlevel 1 (
  echo Node.js is required. Install Node.js 20.9 or later, then run start.bat again.
  goto :failed
)
where npm >nul 2>nul
if errorlevel 1 (
  echo npm was not found. Reinstall Node.js with npm enabled, then run start.bat again.
  goto :failed
)

if not exist "%BACKEND%\.env" (
  copy "%BACKEND%\.env.example" "%BACKEND%\.env" >nul
  if errorlevel 1 (
    echo Could not create backend\.env from backend\.env.example.
    goto :failed
  )
  echo Created backend\.env. Add Anthropic API or gateway credentials and a Tavily API key to enable analysis.
)

if not exist "%BACKEND%\venv\Scripts\python.exe" (
  where py >nul 2>nul
  if not errorlevel 1 (
    py -3 -m venv "%BACKEND%\venv"
  ) else (
    where python >nul 2>nul
    if errorlevel 1 (
      echo Python 3.11 or later was not found.
      goto :failed
    )
    python -m venv "%BACKEND%\venv"
  )
  if errorlevel 1 (
    echo Could not create the backend virtual environment.
    goto :failed
  )
)

set "PYTHON=%BACKEND%\venv\Scripts\python.exe"
"%PYTHON%" -m pip install -r "%BACKEND%\requirements.txt"
if errorlevel 1 (
  echo Backend dependency installation failed.
  goto :failed
)

if not exist "%FRONTEND%\node_modules" (
  echo Installing frontend dependencies. This may take a few minutes on first run.
  pushd "%FRONTEND%"
  if exist package-lock.json (
    call npm ci
  ) else (
    call npm install
  )
  if errorlevel 1 (
    popd
    echo Frontend dependency installation failed.
    goto :failed
  )
  popd
)

echo Starting the Venture Ledger API and web app...
start "Venture Ledger API" cmd /k "cd /d ""%BACKEND%"" && ""%PYTHON%"" -m uvicorn app.main:app --host 127.0.0.1 --port 8000"
start "Venture Ledger Web" cmd /k "cd /d ""%FRONTEND%"" && npm run dev"
timeout /t 6 /nobreak >nul
start "" "http://localhost:3000"
echo.
echo Web app: http://localhost:3000
echo API docs: http://localhost:8000/docs
echo Close the API and Web command windows to stop the app.
exit /b 0

:failed
echo.
echo Startup did not finish. Resolve the message above and run start.bat again.
pause
exit /b 1
