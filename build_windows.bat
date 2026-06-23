@echo off
setlocal

python -m venv .venv
call .venv\Scripts\activate
python -m pip install --upgrade pip
pip install -r requirements.txt

pyinstaller --onefile --name tin_spot_detector detect_tin_spot.py

echo.
echo Build finished. EXE path:
echo dist\tin_spot_detector.exe
pause
