@echo off
cd /d "%~dp0"
start "Label watcher" /min python scripts\watch_labels.py
echo.
echo Chon split de label:
echo   1. train (942 anh)
echo   2. val   (114 anh)
echo   3. test  (118 anh)
echo.
choice /C 123 /N /M "Chon [1/2/3]: "
if errorlevel 3 goto test
if errorlevel 2 goto val
goto train
:train
labelImg "dataset\data_add_processed\detection\images\train" "dataset\data_add_processed\detection\labels\classes.txt" "dataset\data_add_processed\detection\labels\train"
goto end
:val
labelImg "dataset\data_add_processed\detection\images\val" "dataset\data_add_processed\detection\labels\classes.txt" "dataset\data_add_processed\detection\labels\val"
goto end
:test
labelImg "dataset\data_add_processed\detection\images\test" "dataset\data_add_processed\detection\labels\classes.txt" "dataset\data_add_processed\detection\labels\test"
:end
