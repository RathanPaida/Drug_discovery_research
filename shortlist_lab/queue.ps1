$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath (Split-Path -Parent $PSScriptRoot)
$folder = Join-Path (Get-Location) 'runs/shortlist_lab/rl_full'
New-Item -ItemType Directory -Path $folder -Force | Out-Null
$python = (Get-Command python.exe).Source
foreach ($attempt in 1..3) {
    $stamp = Get-Date -Format 'yyyyMMdd_HHmmss'
    $proc = Start-Process -FilePath $python -ArgumentList @('-u','shortlist_lab/full_rl.py') -WorkingDirectory (Get-Location).Path -WindowStyle Hidden -RedirectStandardOutput "$folder/$stamp.log" -RedirectStandardError "$folder/$stamp.err" -PassThru -Wait
    if ($proc.ExitCode -eq 0) {exit 0}
    if (Select-String -Path "$folder/$stamp.err" -Pattern 'msvcrt.locking') {exit 1}
    Start-Sleep -Seconds 30
}
exit 1
