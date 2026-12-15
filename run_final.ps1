New-Item -ItemType Directory -Force -Path "$PSScriptRoot/logs" | Out-Null
docker exec -e PYTHONUNBUFFERED=1 oulad-complete-spark-master /spark/bin/spark-submit `
    --master spark://spark-master:7077 `
    --executor-memory 4g --driver-memory 2g `
    /opt/scripts/modeling/train_rf.py *>&1 |
    ForEach-Object { $_.ToString() } |
    Tee-Object -FilePath "$PSScriptRoot/logs/final$(Get-Date -Format 'yyyyMMdd_HHmmss').txt"
