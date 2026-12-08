@echo off
rem One-command launcher: installs uv if missing, then runs the game.
setlocal
cd /d "%~dp0"

where uv >nul 2>nul
if errorlevel 1 (
    echo uv not found, installing it ^(https://docs.astral.sh/uv/^)...
    powershell -NoProfile -ExecutionPolicy ByPass -Command "irm https://astral.sh/uv/install.ps1 | iex"
    rem The installer puts uv in %%USERPROFILE%%\.local\bin by default.
    set "PATH=%USERPROFILE%\.local\bin;%PATH%"
)

uv run game %*
exit /b %errorlevel%
