@echo off
echo ========================================
echo K-Means Project - VS Code Terminal
echo ========================================
echo.

REM Check if Python is installed
python --version >nul 2>&1
if errorlevel 1 (
    echo Error: Python is not installed or not in PATH!
    echo Please install Python 3.8 or higher.
    pause
    exit /b 1
)

REM Install required packages
echo Installing required packages...
pip install -r requirements.txt

REM Run the project
echo.
echo Running K-Means Clustering Project...
echo ========================================
python kmeans_main.py

echo.
echo Project execution completed!
echo Files generated:
echo - kmeans_results.png (visualizations)
echo - kmeans_project_report.txt (report)
echo - kmeans_model.pkl (saved model)
echo.
pause