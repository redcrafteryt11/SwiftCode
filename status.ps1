$base = "SwiftCode.Console\bin\Debug\net10.0"
$proj = "SwiftCode.Console"
Write-Host "`n=== SwiftCode Status ===" -ForegroundColor Cyan
$dataFile = if (Test-Path "$proj\data.txt") { Get-Item "$proj\data.txt" } else { $null }
if ($dataFile) {
    $mb = [math]::Round($dataFile.Length / 1MB, 2)
    Write-Host "Trainingsdaten : $mb MB  (geaendert $($dataFile.LastWriteTime))"
} else { Write-Host "Trainingsdaten : keine data.txt" }
if (Test-Path "$base\model.dat") {
    $m = Get-Item "$base\model.dat"
    $mmb = [math]::Round($m.Length / 1MB, 2)
    Write-Host "Modell         : $mmb MB  (zuletzt $($m.LastWriteTime))"
} else { Write-Host "Modell         : noch nicht trainiert" }
if (Test-Path "$base\train.log") {
    $log = Get-Content "$base\train.log"
    $best = ($log | Select-String "Beste val-Loss: ([\d,\.]+)" | ForEach-Object { $_.Matches.Groups[1].Value } | Select-Object -Last 1)
    $runs = ($log | Select-String "Training gestartet").Count
    Write-Host "Trainings-Laeufe: $runs"
    if ($best) { Write-Host "Beste val-Loss : $best" }
    Write-Host "`nLetzte 5 Log-Zeilen:" -ForegroundColor DarkGray
    $log | Select-Object -Last 5 | ForEach-Object { Write-Host "  $_" -ForegroundColor DarkGray }
}
Write-Host ""
