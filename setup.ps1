# Menyiapkan dataset terintegrasi OULAD untuk analisis.

Write-Host "[1/4] Menyalakan Hadoop dan Spark..." -ForegroundColor Cyan
docker compose --project-directory "$PSScriptRoot" up -d --wait --wait-timeout 180

Write-Host "[2/4] Menyiapkan folder integrated di HDFS..." -ForegroundColor Cyan
docker exec oulad-complete-namenode hdfs dfsadmin -safemode wait
docker exec oulad-complete-namenode hdfs dfs -mkdir -p /user/bigdata/oulad/integrated

Write-Host "[3/4] Menyiapkan oulad_clean.parquet..." -ForegroundColor Cyan
docker exec oulad-complete-namenode hdfs dfs -test -e /user/bigdata/oulad/integrated/oulad_clean.parquet/_SUCCESS
if ($LASTEXITCODE -eq 0) {
    Write-Host "Dataset terintegrasi sudah tersedia di HDFS."
} elseif ((Test-Path "$PSScriptRoot/dataset/integrated/oulad_clean.parquet/_SUCCESS") -and
          (Test-Path "$PSScriptRoot/dataset/integrated/oulad_clean.parquet/part-*.parquet")) {
    Write-Host "Mengunggah oulad_clean.parquet dari dataset/integrated/..."
    docker exec oulad-complete-namenode hdfs dfs -put -f /dataset/integrated/oulad_clean.parquet /user/bigdata/oulad/integrated/
} else {
    Write-Host "Membuat ulang oulad_clean.parquet dari enam CSV di dataset/cleaned/..." -ForegroundColor Yellow
    docker exec oulad-complete-namenode hdfs dfs -mkdir -p /user/bigdata/oulad/cleaned
    docker exec oulad-complete-namenode hdfs dfs -put -f `
        /dataset/cleaned/studentInfo.csv /dataset/cleaned/courses.csv `
        /dataset/cleaned/studentRegistration.csv /dataset/cleaned/assessments.csv `
        /dataset/cleaned/studentAssessment.csv /dataset/cleaned/studentVle.csv `
        /user/bigdata/oulad/cleaned/
    docker exec oulad-complete-spark-master /spark/bin/spark-submit --master spark://spark-master:7077 /opt/scripts/integration/integrasi_oulad.py
}

Write-Host "[4/4] Menampilkan hasil integrasi di HDFS..." -ForegroundColor Green
docker exec oulad-complete-namenode hdfs dfs -ls /user/bigdata/oulad/integrated/oulad_clean.parquet
