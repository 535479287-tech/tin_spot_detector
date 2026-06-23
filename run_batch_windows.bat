@echo off
setlocal

set BASE=%~dp0
set EXE=%BASE%tin_spot_detector.exe
if not exist "%EXE%" set EXE=%BASE%dist\tin_spot_detector.exe

set INPUT=%BASE%input_images
set OUT=%BASE%outputs
set OKDIR=%BASE%ok_images

if not exist "%EXE%" (
  echo Cannot find tin_spot_detector.exe
  echo Put tin_spot_detector.exe next to this BAT file, or run build_windows.bat first.
  pause
  exit /b 1
)

if exist "%OKDIR%" (
  "%EXE%" --input-dir "%INPUT%" --ok-dir "%OKDIR%" --out "%OUT%" --top-k 10
) else (
  "%EXE%" --input-dir "%INPUT%" --out "%OUT%" --top-k 10
)

echo.
echo Done. Please check %OUT%\batch_summary.csv
pause
