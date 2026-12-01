@echo off
chcp 65001 >nul
if not "%~1"=="--utf8" (cmd /d /c ""%~f0" --utf8" & exit /b)
rem 上一行：cmd 中途切换到 UTF-8 后会读错行，所以用 UTF-8 重新启动自己一次
cd /d "%~dp0"
title 哈基米工坊
if not exist ".venv\Scripts\python.exe" (
  echo.
  echo   还没有安装运行环境，请先双击「安装环境.bat」。
  echo.
  pause
  exit /b 1
)
echo.
echo   正在启动哈基米工坊，稍等十几秒，浏览器会自动打开。
echo   用完之后直接关掉这个黑窗口即可。
echo.
".venv\Scripts\python.exe" app.py
if errorlevel 1 (
  echo.
  echo   启动失败了。把上面的报错截图发到项目的 Issues 里。
  pause
)
