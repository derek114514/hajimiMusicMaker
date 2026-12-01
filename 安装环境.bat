@echo off
chcp 65001 >nul
if not "%~1"=="--utf8" (cmd /d /c ""%~f0" --utf8" & exit /b)
rem 上一行：cmd 中途切换到 UTF-8 后会读错行，所以用 UTF-8 重新启动自己一次
cd /d "%~dp0"
title 哈基米工坊 - 安装环境
echo.
echo   第一次使用前运行一次即可。需要联网，大约下载 3GB，请耐心等待。
echo.

where uv >nul 2>nul
if errorlevel 1 (
  if not exist "%USERPROFILE%\.local\bin\uv.exe" (
    echo   [1/4] 安装 uv（Python 环境管理工具）...
    powershell -NoProfile -ExecutionPolicy Bypass -Command "irm https://astral.sh/uv/install.ps1 | iex"
    if errorlevel 1 goto :fail
  )
  set "PATH=%USERPROFILE%\.local\bin;%PATH%"
)
echo   [1/4] uv 已就绪

where ffmpeg >nul 2>nul
if errorlevel 1 (
  echo   [2/4] 安装 ffmpeg（读写音频用）...
  winget install -e --id Gyan.FFmpeg
  if errorlevel 1 goto :fail
) else (
  echo   [2/4] ffmpeg 已就绪
)

if not exist ".venv\Scripts\python.exe" (
  echo   [3/4] 创建 Python 3.12 环境...
  uv venv .venv --python 3.12
  if errorlevel 1 goto :fail
) else (
  echo   [3/4] Python 环境已存在
)

echo   [4/4] 安装依赖（PyTorch 约 2.5GB，最慢的一步）...
uv pip install --python .venv\Scripts\python.exe torch==2.8.0 torchaudio==2.8.0 --index-url https://download.pytorch.org/whl/cu128
if errorlevel 1 goto :fail
uv pip install --python .venv\Scripts\python.exe -r requirements.txt
if errorlevel 1 goto :fail
uv pip install --python .venv\Scripts\python.exe basic-pitch==0.4.0 --no-deps
if errorlevel 1 goto :fail

echo.
echo   安装完成！以后双击「启动哈基米.bat」就能用。
echo   如果启动时提示找不到 ffmpeg，重启一次电脑再试。
echo.
pause
exit /b 0

:fail
echo.
echo   安装失败了。把上面的报错截图发到项目的 Issues 里。
echo.
pause
exit /b 1
