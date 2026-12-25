# Paper 2 (IQ-OTH/NCCD CT): run the experiments with your PyTorch environment (Windows PowerShell).
# From the repository root, with your Python environment active (see requirements.txt):
#     .\run_all.ps1              # everything, about 3 hours on an RTX 4050 laptop GPU
#     .\run_all.ps1 -Stage A     # one part only: prep, A, B, C, D, E, F
# E (extra checks: class weights, gentler fine-tuning) and F (ANFIS comparison) are not part of "all"; run them with -Stage E / -Stage F.
# Every stage resumes where it stopped if you run it again. A log goes to results\logs.
param([ValidateSet("all", "prep", "A", "B", "C", "D", "E", "F")][string]$Stage = "all")
$ErrorActionPreference = "Stop"
$root = $PSScriptRoot
New-Item -ItemType Directory -Force (Join-Path $root "results\logs") | Out-Null
$log = Join-Path $root ("results\logs\run_" + (Get-Date -Format "yyyyMMdd_HHmmss") + ".log")
Push-Location (Join-Path $root "src")
function Run($script, $arg = "") {
    Write-Host "`n=== $script $arg ===  $(Get-Date -Format HH:mm:ss)" -ForegroundColor Cyan
    $prev = $ErrorActionPreference; $ErrorActionPreference = "Continue"   # Python warnings on stderr are not errors
    if ($arg) { python $script $arg 2>&1 | ForEach-Object { "$_" } | Tee-Object -FilePath $log -Append }
    else { python $script 2>&1 | ForEach-Object { "$_" } | Tee-Object -FilePath $log -Append }
    $ErrorActionPreference = $prev
    if ($LASTEXITCODE -ne 0) { throw "$script failed (exit $LASTEXITCODE). See $log" }
}
try {
    if ($Stage -in "all", "prep") { Run check_env.py; Run data_audit.py; Run features.py; Run groups.py }
    if ($Stage -in "all", "A") { Run run_frozen.py }
    if ($Stage -in "all", "B") { Run run_deep.py densenet_ft }
    if ($Stage -in "all", "C") { Run run_deep.py densenet_tsk }
    if ($Stage -in "all", "D") { Run ablations.py; Run explain.py }
    if ($Stage -eq "E") { Run run_extra.py }
    if ($Stage -eq "F") { Run run_anfis.py }
}
finally { Pop-Location }
Write-Host "`nDone ($Stage). Results in $root\results   Log: $log" -ForegroundColor Green
