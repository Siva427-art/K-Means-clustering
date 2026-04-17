# Save as run_project.ps1
Clear-Host

Write-Host "==========================================" -ForegroundColor Cyan
Write-Host "K-MEANS PROJECT SETUP - VS CODE POWERSHELL" -ForegroundColor Cyan
Write-Host "==========================================" -ForegroundColor Cyan

# Create directories
$directories = @("models", "data", "results", "reports", "logs", "visualizations")
foreach ($dir in $directories) {
    if (-not (Test-Path $dir)) {
        New-Item -ItemType Directory -Path $dir -Force
        Write-Host "Created directory: $dir" -ForegroundColor Green
    }
}

# Install requirements
Write-Host "`nInstalling required packages..." -ForegroundColor Yellow
pip install -r requirements.txt

# Check installation
Write-Host "`nChecking package versions..." -ForegroundColor Yellow
python -c "
import numpy as np
import pandas as pd
import sklearn
print(f'NumPy: {np.__version__}')
print(f'Pandas: {pd.__version__}')
print(f'Scikit-learn: {sklearn.__version__}')
"

# Run the project
Write-Host "`nStarting K-Means Project..." -ForegroundColor Green
python kmeans_complete.py

# Show created files
Write-Host "`nFiles created:" -ForegroundColor Cyan
Get-ChildItem -Recurse -File | Select-Object Name, Directory | Format-Table -AutoSize