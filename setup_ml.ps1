# Menyiapkan fitur dan split untuk Random Forest Anggota 4.

Write-Host "[1/4] Menyalakan Hadoop dan Spark..." -ForegroundColor Cyan
docker compose --project-directory "$PSScriptRoot" up -d --wait --wait-timeout 180
docker exec oulad-complete-namenode hdfs dfsadmin -safemode wait

Write-Host "[2/4] Menyiapkan NumPy pada Spark master dan worker..." -ForegroundColor Cyan
docker exec -u root oulad-complete-spark-master sh -c "apk info -e py3-numpy || apk add --no-cache py3-numpy"
docker exec -u root oulad-complete-spark-worker-1 sh -c "apk info -e py3-numpy || apk add --no-cache py3-numpy"

Write-Host "[3/4] Mengunggah fitur 60 hari dan split per mahasiswa..." -ForegroundColor Cyan
docker exec oulad-complete-namenode hdfs dfs -mkdir -p /user/bigdata/oulad/features /user/bigdata/oulad/splits /user/bigdata/oulad/evaluation
docker exec oulad-complete-namenode hdfs dfs -put -f /dataset/features/oulad_features_60d_biner.parquet /user/bigdata/oulad/features/
docker exec oulad-complete-namenode hdfs dfs -put -f /dataset/features/oulad_features_60d.parquet /user/bigdata/oulad/features/
docker exec oulad-complete-namenode hdfs dfs -put -f /dataset/features/oulad_features_60d_biner_v2.parquet /user/bigdata/oulad/features/
docker exec oulad-complete-namenode hdfs dfs -put -f /dataset/features/oulad_features_60d_v2.parquet /user/bigdata/oulad/features/
docker exec oulad-complete-namenode hdfs dfs -put -f /dataset/splits/split_60d_biner_mhs.parquet /user/bigdata/oulad/splits/

Write-Host "[4/4] Menampilkan fitur dan split di HDFS..." -ForegroundColor Green
docker exec oulad-complete-namenode hdfs dfs -ls /user/bigdata/oulad/features/oulad_features_60d_biner.parquet
docker exec oulad-complete-namenode hdfs dfs -ls /user/bigdata/oulad/splits/split_60d_biner_mhs.parquet
