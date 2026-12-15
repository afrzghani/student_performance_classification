param([ValidateSet("Snapshot", "Rebuild")][string]$Source = "Snapshot")

$hdfs = "/user/bigdata/oulad"
if ($Source -eq "Rebuild") {
    $hdfs = "/user/bigdata/oulad_rebuild"
}

Write-Host "[1/3] Membuat folder ekspor $Source..." -ForegroundColor Cyan

$tujuan = "results/evaluasi/$($Source.ToLowerInvariant())_$(Get-Date -Format 'yyyyMMdd_HHmmss_fff')"
New-Item -ItemType Directory -Path "$PSScriptRoot/$tujuan" -ErrorAction Stop | Out-Null

Write-Host "[2/3] Menyalin data dan hasil dari HDFS ke $tujuan..." -ForegroundColor Cyan
docker exec oulad-complete-namenode hdfs dfs -get `
    "$hdfs/integrated" "$hdfs/features" "$hdfs/splits" `
    "$hdfs/analysis" "$hdfs/evaluation" "/$tujuan/"
$kodeEkspor = $LASTEXITCODE

Write-Host "[3/3] Menyalin log training..." -ForegroundColor Cyan
if (Test-Path -LiteralPath "$PSScriptRoot/logs") {
    Copy-Item -LiteralPath "$PSScriptRoot/logs" -Destination "$PSScriptRoot/$tujuan/logs" -Recurse
}
Write-Host "Lokasi ekspor: $PSScriptRoot/$tujuan" -ForegroundColor Green
exit $kodeEkspor
