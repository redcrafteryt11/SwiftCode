$base = "SwiftCode.Console\bin\Debug\net10.0"
Write-Host "`n=== SwiftCode Status ===" -ForegroundColor Cyan
if (Test-Path "$base\data.txt") {
    $d = Get-Item "$base\data.txt"
    $mb = [math]::Round($d.Length / 1MB, 2)
    $chars = (Get-Content "$base\data.txt" -Raw).Length
    Write-Host "Trainingsdaten : $mb MB  ($('{0:N0}' -f $chars) Zeichen)"
} else { Write-Host "Trainingsdaten : keine data.txt" }
if (Test-Path "$base\model.dat") {
    $m = Get-Item "$base\model.dat"
    $mmb = [math]::Round($m.Length / 1MB, 2)
    Write-Host "Modell         : $mmb MB  (zuletzt $($m.LastWriteTime))"
} else { Write-Host "Modell         : noch nicht trainiert" }
if (Test-Path "$base\train.log") {
    $log = Get-Content "$base\train.log"
    $steps = ($log | Select-String "step ").Count
    $best = ($log | Select-String "Beste val-Loss: ([\d,\.]+)" | ForEach-Object { $_.Matches.Groups[1].Value } | Select-Object -Last 1)
    $runs = ($log | Select-String "Training gestartet").Count
    Write-Host "Trainings-Laeufe: $runs"
    Write-Host "Eval-Punkte    : $steps"
    if ($best) { Write-Host "Beste val-Loss : $best" }
    Write-Host "`nLetzte 5 Log-Zeilen:" -ForegroundColor DarkGray
    $log | Select-Object -Last 5 | ForEach-Object { Write-Host "  $_" -ForegroundColor DarkGray }
} else { Write-Host "Trainingslog   : keins" }
Write-Host ""
