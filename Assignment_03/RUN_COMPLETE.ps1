$ErrorActionPreference = 'Stop'
# Avoid optional hub-hosted kernel requests (previously rate-limited with HTTP 429).
$env:USE_HUB_KERNELS = '0'
$envRoot = Join-Path $HOME 'DL_Assignment03'
$python = Join-Path $envRoot '.venv\Scripts\python.exe'
if (-not (Test-Path $python)) { throw "Cannot find existing Python virtual environment: $python" }
$here = $PSScriptRoot
Write-Host 'Verifying existing local CUDA installation...' -ForegroundColor Cyan
& $python -c "import torch; print('PyTorch:',torch.__version__,'CUDA:',torch.cuda.is_available(),'GPU:',torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'NOT DETECTED')"
if ($LASTEXITCODE -ne 0) { throw 'Torch or GPU verification failed.' }
Write-Host 'Running 4 domains x 5 seeds, including same-model validation calibration. Resumes previous folds.' -ForegroundColor Cyan
& $python (Join-Path $here 'run_full_a3.py') --amp
if ($LASTEXITCODE -ne 0) { throw 'Training/calibration failed. Fix error, then run same command to resume; completed folds are kept.' }
Write-Host 'Generating final results report...' -ForegroundColor Cyan
& $python -c 'import reportlab'
if ($LASTEXITCODE -ne 0) {
  Write-Host 'Installing only lightweight PDF authoring dependency reportlab (NOT PyTorch)...' -ForegroundColor Yellow
  & $python -m pip install reportlab
  if ($LASTEXITCODE -ne 0) { throw 'ReportLab installation failed, but training results remain saved. See README.' }
}
& $python (Join-Path $here 'make_report.py')
if ($LASTEXITCODE -ne 0) { throw 'Report generation incomplete; inspect results_complete/summary_status.json.' }
& $python (Join-Path $here 'make_submission_zip.py')
if ($LASTEXITCODE -ne 0) { throw 'ZIP packaging failed, but model training and report are saved.' }
Write-Host 'ALL COMPLETE: Final PDF and GitHub-ready package are in' $here -ForegroundColor Green
