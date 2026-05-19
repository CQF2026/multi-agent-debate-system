@echo off
chcp 65001 > nul
title 多Agent协同辩论系统

echo.
echo   ============================================
echo     🧠 多Agent协同辩论与共识生成系统 MVP
echo   ============================================
echo.
echo   [1] 交互式 CLI 辩论
echo   [2] Web 可视化界面 (http://localhost:8000)
echo   [3] 快速辩论 (直接输入议题)
echo   [4] 安装依赖
echo   [0] 退出
echo.

set /p choice="  请选择 (0-4): "

if "%choice%"=="1" goto interactive
if "%choice%"=="2" goto web
if "%choice%"=="3" goto quick
if "%choice%"=="4" goto install
if "%choice%"=="0" goto end

:interactive
echo.
python app.py
goto end

:web
echo.
echo   启动Web界面...
start "" http://localhost:8000
python app.py --web
goto end

:quick
echo.
set /p topic="  请输入辩论议题: "
echo.
python app.py --key %DEEPSEEK_API_KEY% --topic "%topic%"
goto end

:install
echo.
echo   安装依赖...
python -m pip install openai fastapi uvicorn jinja2 scikit-learn numpy -q
echo   完成！
goto end

:end
echo.
pause
