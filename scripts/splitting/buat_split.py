"""
Membuat file split train/test TETAP dari dataset v1, supaya v1 dan v2 dievaluasi
di baris yang sama persis.

Alasan: sampleBy() mengacak per partisi file. File v2 punya urutan partisi lain,
sehingga sampleBy(seed=42) di v2 memilih baris berbeda (terbukti di 60d: 4.080
kunci berbeda). Split di sini dibuat persis seperti split_dataset() di
train_rf.py (stratified 0.8, seed 42, left_anti), jadi sama dengan semua run v1.

Pemakaian: spark-submit buat_split.py
Keluaran : hdfs:///user/bigdata/oulad/features/split_{30d,60d,30d_biner,60d_biner}.parquet
           kolom: code_module, code_presentation, id_student, split ("train"/"test")
"""
import os
from pyspark.sql import SparkSession, functions as F
spark = SparkSession.builder.appName("buat_split").getOrCreate(); spark.sparkContext.setLogLevel("ERROR")
HDFS = os.environ.get("OULAD_HDFS_ROOT", "hdfs://namenode:8020/user/bigdata/oulad").rstrip("/")
B = HDFS + "/features/"
S = HDFS + "/splits/"
KEY = ["code_module", "code_presentation", "id_student"]
for nama in ["30d", "60d", "30d_biner", "60d_biner"]:
    v1 = spark.read.parquet(B + "oulad_features_" + nama + ".parquet")
    # Persis seperti split_dataset() di train_rf.py: stratified 0.8, seed 42, left_anti.
    fr = dict((float(r[0]), 0.8) for r in v1.select("label").distinct().collect())
    train = v1.stat.sampleBy("label", fr, seed=42).select(*KEY)
    test = v1.join(train, KEY, "left_anti").select(*KEY)
    split = (train.withColumn("split", F.lit("train"))
             .unionByName(test.withColumn("split", F.lit("test"))))
    split.coalesce(1).write.mode("overwrite").parquet(S + "split_" + nama + ".parquet")
    s = spark.read.parquet(S + "split_" + nama + ".parquet")
    v2 = spark.read.parquet(B + "oulad_features_" + nama + "_v2.parquet")
    print("{:<10} train={} test={} unik={} | cocok ke v2: {}".format(
        nama, s.filter("split='train'").count(), s.filter("split='test'").count(),
        s.select(*KEY).distinct().count(), v2.join(s, KEY, "inner").count()))
spark.stop()
