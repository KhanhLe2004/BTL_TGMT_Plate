@echo off
cd /d "%~dp0"
echo === LABEL TEST (118 anh) ===
labelImg "dataset\data_add_processed\detection\images\test" "dataset\data_add_processed\detection\labels\classes.txt" "dataset\data_add_processed\detection\labels\test"
echo === LABEL VAL (114 anh) ===
labelImg "dataset\data_add_processed\detection\images\val" "dataset\data_add_processed\detection\labels\classes.txt" "dataset\data_add_processed\detection\labels\val"
echo Done test + val.
pause
