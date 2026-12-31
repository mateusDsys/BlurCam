@echo off
setlocal EnableExtensions
cd /d "%~dp0"
title BlurCam

set "PYW=.venv\Scripts\pythonw.exe"
set "PY=.venv\Scripts\python.exe"
set "READY=.venv\.blurcam-ready"
set "MODEL1=models\rvm_resnet50_fp16.onnx"
set "MODEL2=models\rvm_mobilenetv3_fp16.onnx"
set "PF86=%ProgramFiles(x86)%"

rem Caminho rapido: tudo ja instalado, abre direto sem janela de console
if exist "%PYW%" if exist "%READY%" if exist "%MODEL1%" if exist "%MODEL2%" (
    start "" "%PYW%" run.py
    exit /b 0
)

echo ============================================
echo  BlurCam - configuracao da primeira vez
echo ============================================
echo.

rem --- 1) Ambiente virtual ---
if exist "%PY%" goto :venv_ok
echo [1/3] Criando ambiente virtual ^(.venv^)...
call :find_python
if errorlevel 1 goto :no_python
%PYLAUNCHER% -m venv .venv
if errorlevel 1 goto :fail
goto :venv_done
:venv_ok
echo [1/3] Ambiente virtual ja existe.
:venv_done

rem --- 2) Dependencias ---
if exist "%READY%" (
    echo [2/3] Dependencias ja instaladas.
) else (
    "%PY%" -c "import PySide6, cv2, numpy, onnx, onnxruntime, pyvirtualcam" >nul 2>&1
    if not errorlevel 1 (
        echo [2/3] Dependencias ja instaladas.
        > "%READY%" echo ok
    ) else (
        echo [2/3] Instalando dependencias ^(pode demorar alguns minutos^)...
        "%PY%" -m pip install --disable-pip-version-check -r requirements.txt
        if errorlevel 1 goto :fail
        > "%READY%" echo ok
    )
)

rem --- 3) Modelos de IA ---
if not exist "models" mkdir "models"
echo [3/3] Verificando modelos de IA...
call :download_model "rvm_resnet50_fp16.onnx"
if errorlevel 1 goto :fail
call :download_model "rvm_mobilenetv3_fp16.onnx"
if errorlevel 1 goto :fail

rem --- Aviso: driver da camera virtual do OBS ---
if not exist "%ProgramFiles%\obs-studio\bin\64bit\obs64.exe" if not exist "%PF86%\obs-studio\bin\64bit\obs64.exe" (
    echo.
    echo AVISO: OBS Studio nao encontrado neste PC.
    echo O BlurCam precisa do driver da camera virtual do OBS para funcionar.
    echo Instale em https://obsproject.com ^(o OBS nao precisa ficar aberto^).
    echo.
    pause
)

echo.
echo Tudo pronto! Abrindo o BlurCam...
start "" "%PYW%" run.py
exit /b 0

rem ============================================================
:find_python
py -3.12 --version >nul 2>&1
if not errorlevel 1 (set "PYLAUNCHER=py -3.12" & exit /b 0)
py -3.11 --version >nul 2>&1
if not errorlevel 1 (set "PYLAUNCHER=py -3.11" & exit /b 0)
py -3.13 --version >nul 2>&1
if not errorlevel 1 (set "PYLAUNCHER=py -3.13" & exit /b 0)
exit /b 1

:no_python
echo.
echo ERRO: Python 3.12 nao encontrado neste PC.
echo Instale em https://www.python.org/downloads/ e depois
echo clique no iniciar.bat de novo.
pause
exit /b 1

:download_model
set "FILE=%~1"
if exist "models\%FILE%" (
    for %%F in ("models\%FILE%") do if %%~zF GTR 500000 (echo   %FILE% ja existe. & exit /b 0)
    echo   %FILE% esta incompleto, baixando de novo...
    del "models\%FILE%"
)
echo   Baixando %FILE%...
set "URL=https://github.com/PeterL1n/RobustVideoMatting/releases/download/v1.0.0/%FILE%"
where curl.exe >nul 2>&1
if not errorlevel 1 (
    curl.exe -L --fail --retry 3 -o "models\%FILE%.tmp" "%URL%"
) else (
    powershell -NoProfile -Command "Invoke-WebRequest -Uri '%URL%' -OutFile 'models\%FILE%.tmp'"
)
if errorlevel 1 (
    del "models\%FILE%.tmp" 2>nul
    exit /b 1
)
move /y "models\%FILE%.tmp" "models\%FILE%" >nul
exit /b 0

:fail
echo.
echo Algo deu errado na configuracao.
echo Verifique sua conexao com a internet e clique no iniciar.bat de novo -
echo ele continua de onde parou, sem recomecar do zero.
pause
exit /b 1
