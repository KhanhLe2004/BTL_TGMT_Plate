@echo off
cd /d "%~dp0"
start "Label watcher" /min python scripts\watch_labels.py
labelImg "dataset\data_add_processed\detection\images\train" "dataset\data_add_processed\detection\labels\classes.txt" "dataset\data_add_processed\detection\labels\train"
