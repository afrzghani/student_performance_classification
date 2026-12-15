import os
from pyspark.sql import SparkSession
from pyspark.sql.functions import col, avg, count, sum as _sum, countDistinct

spark = SparkSession.builder \
    .appName("Integrasi_OULAD_HDFS") \
    .getOrCreate()
spark.sparkContext.setLogLevel("WARN")

HDFS = os.environ.get("OULAD_HDFS_ROOT", "hdfs://namenode:8020/user/bigdata/oulad").rstrip("/")
hdfs_dir = HDFS + "/cleaned"

# 1. Baca dataset hasil preprocessing dari HDFS
df_mhs = spark.read.option("header", True).option("inferSchema", True) \
    .csv(f"{hdfs_dir}/studentInfo.csv")

df_kursus = spark.read.option("header", True).option("inferSchema", True) \
    .csv(f"{hdfs_dir}/courses.csv")

df_reg = spark.read.option("header", True).option("inferSchema", True) \
    .csv(f"{hdfs_dir}/studentRegistration.csv")

df_tugas = spark.read.option("header", True).option("inferSchema", True) \
    .csv(f"{hdfs_dir}/assessments.csv")

df_nilai = spark.read.option("header", True).option("inferSchema", True) \
    .csv(f"{hdfs_dir}/studentAssessment.csv")

df_vle = spark.read.option("header", True).option("inferSchema", True) \
    .csv(f"{hdfs_dir}/studentVle.csv")

# 2. Agregasi nilai tugas & interaksi VLE supaya tidak duplikat saat di-join
nilai_lengkap = df_nilai.join(df_tugas, on="id_assessment", how="inner")

rekap_nilai = nilai_lengkap.groupBy("code_module", "code_presentation", "id_student").agg(
    avg("score").alias("rata_rata_skor"),
    count("id_assessment").alias("jumlah_tugas")
)

rekap_vle = df_vle.groupBy("code_module", "code_presentation", "id_student").agg(
    _sum("sum_click").alias("total_klik_vle"),
    countDistinct("id_site").alias("materi_diakses")
)

# 3. Gabungkan semua tabel ke studentInfo
df_final = df_mhs \
    .join(df_kursus, on=["code_module", "code_presentation"], how="left") \
    .join(df_reg, on=["code_module", "code_presentation", "id_student"], how="left") \
    .join(rekap_nilai, on=["code_module", "code_presentation", "id_student"], how="left") \
    .join(rekap_vle, on=["code_module", "code_presentation", "id_student"], how="left")

df_final = df_final.fillna({
    "rata_rata_skor": 0.0,
    "jumlah_tugas": 0,
    "total_klik_vle": 0,
    "materi_diakses": 0
})

# 4. Cek schema, jumlah baris, dan sampel data
print("\n--- SCHEMA HASIL INTEGRASI ---")
df_final.printSchema()

print("Total baris:", df_final.count())
df_final.show(10, truncate=False)

# 5. Simpan hasil integrasi ke HDFS untuk dipakai tahap berikutnya
df_final.write.mode("overwrite") \
    .parquet(HDFS + "/integrated/oulad_clean.parquet")

print("Selesai simpan ke HDFS.")
spark.stop()