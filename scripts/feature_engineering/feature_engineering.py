"""
Feature engineering dataset Random Forest (OULAD) dengan jendela waktu N hari.

Sumber: CSV mentah di HDFS (/user/bigdata/oulad/raw), bukan oulad_clean.parquet,
karena parquet itu berisi agregat 1 semester penuh (data leakage).

Pemakaian:
  spark-submit feature_engineering.py --n 30 --label multi
  spark-submit feature_engineering.py --n 60 --label biner
  spark-submit feature_engineering.py --n 30 --label multi --versi v2

Keluaran: hdfs:///user/bigdata/oulad/features/oulad_features_{N}d.parquet
          (akhiran _biner bila --label biner, akhiran _v2 bila --versi v2)

v2 = v1 + 4 fitur tren klik (lihat langkah 4b). 29 fitur v1 tetap di indeks
0-28 dengan nilai yang sama; fitur baru ditaruh di indeks 29-32.
"""
import os
import argparse
import time

from pyspark.ml import Pipeline
from pyspark.ml.feature import StringIndexer, VectorAssembler
from pyspark.sql import SparkSession
from pyspark.sql import Window
from pyspark.sql import functions as F
from pyspark.sql import types as T

# ---------------------------------------------------------------------------
# 0. Parameter
# ---------------------------------------------------------------------------
parser = argparse.ArgumentParser()
parser.add_argument("--n", type=int, default=30, help="batas jendela hari")
parser.add_argument("--label", choices=["multi", "biner"], default="multi",
                    help="multi = 4 kelas final_result, biner = Lulus vs Tidak Lulus")
parser.add_argument("--partitions", type=int, default=8,
                    help="spark.sql.shuffle.partitions")
parser.add_argument("--versi", choices=["v1", "v2"], default="v1",
                    help="v1 = 29 fitur asli, v2 = v1 + 4 fitur tren klik")
args = parser.parse_args()
N = args.n
V2 = args.versi == "v2"

HDFS = os.environ.get("OULAD_HDFS_ROOT", "hdfs://namenode:8020/user/bigdata/oulad").rstrip("/")
RAW = HDFS + "/raw"
suffix = ("" if args.label == "multi" else "_biner") + ("_v2" if V2 else "")
OUT = "{}/features/oulad_features_{}d{}.parquet".format(HDFS, N, suffix)
KEY = ["code_module", "code_presentation", "id_student"]

spark = (SparkSession.builder
         .appName("FeatureEngineering_OULAD_{}d_{}".format(N, args.label))
         .config("spark.sql.shuffle.partitions", args.partitions)
         .getOrCreate())
spark.sparkContext.setLogLevel("WARN")
t0 = time.time()


def judul(teks):
    print("\n" + "=" * 70 + "\n" + teks + "\n" + "=" * 70)


# ---------------------------------------------------------------------------
# 1. Baca CSV mentah dari HDFS
#    - Schema ditulis eksplisit: lebih cepat daripada inferSchema (tidak perlu
#      membaca 454 MB studentVle dua kali) dan tipe datanya pasti.
#    - nullValue="?": di data mentah OULAD, nilai kosong ditulis "?".
# ---------------------------------------------------------------------------
S, I = T.StringType(), T.IntegerType()


def schema(*kolom):
    return T.StructType([T.StructField(n, t, True) for n, t in kolom])


def baca(nama, sch):
    return spark.read.csv("{}/{}.csv".format(RAW, nama), header=True,
                          schema=sch, nullValue="?")


info = baca("studentInfo", schema(
    ("code_module", S), ("code_presentation", S), ("id_student", I),
    ("gender", S), ("region", S), ("highest_education", S), ("imd_band", S),
    ("age_band", S), ("num_of_prev_attempts", I), ("studied_credits", I),
    ("disability", S), ("final_result", S)))
reg = baca("studentRegistration", schema(
    ("code_module", S), ("code_presentation", S), ("id_student", I),
    ("date_registration", I), ("date_unregistration", I)))
assessments = baca("assessments", schema(
    ("code_module", S), ("code_presentation", S), ("id_assessment", I),
    ("assessment_type", S), ("date", I), ("weight", T.DoubleType())))
stud_assess = baca("studentAssessment", schema(
    ("id_assessment", I), ("id_student", I), ("date_submitted", I),
    ("is_banked", I), ("score", T.DoubleType())))
vle = baca("vle", schema(
    ("id_site", I), ("code_module", S), ("code_presentation", S),
    ("activity_type", S), ("week_from", I), ("week_to", I)))
student_vle = baca("studentVle", schema(
    ("code_module", S), ("code_presentation", S), ("id_student", I),
    ("id_site", I), ("date", I), ("sum_click", I)))

# ---------------------------------------------------------------------------
# 2. Cleaning studentInfo
#    - Cek duplikat kunci (module, presentation, student) -> harus 0.
#    - imd_band: "10-20" (tanpa %) dinormalisasi jadi "10-20%";
#      null ("?" di CSV) jadi kategori "Unknown" agar tidak dibuang.
# ---------------------------------------------------------------------------
judul("CLEANING studentInfo")
n_info = info.count()
n_kunci = info.select(KEY).distinct().count()
print("Baris studentInfo: {:,} | kunci unik: {:,} | duplikat: {:,}".format(
    n_info, n_kunci, n_info - n_kunci))
print("imd_band null sebelum cleaning:",
      info.filter(F.col("imd_band").isNull()).count())
print("imd_band = '10-20' sebelum cleaning:",
      info.filter(F.col("imd_band") == "10-20").count())

info = (info.dropDuplicates(KEY)
        .withColumn("imd_band",
                    F.when(F.col("imd_band") == "10-20", "10-20%")
                     .otherwise(F.col("imd_band")))
        .fillna({"imd_band": "Unknown"}))

# ---------------------------------------------------------------------------
# 3. Filter populasi: buang mahasiswa yang sudah keluar pada hari <= N.
#    Mereka sudah pasti Withdrawn saat hari ke-N, jadi tidak perlu diprediksi.
#    date_unregistration HANYA dipakai di sini, lalu dibuang (bukan fitur).
# ---------------------------------------------------------------------------
judul("FILTER POPULASI (N = {} hari)".format(N))
base = info.join(reg, KEY, "left")
keluar_awal = base.filter(F.col("date_unregistration") <= N)
print("Dibuang (date_unregistration <= {}): {:,}".format(N, keluar_awal.count()))
base = (base.filter(F.col("date_unregistration").isNull() |
                    (F.col("date_unregistration") > N))
        .drop("date_unregistration"))

# ---------------------------------------------------------------------------
# 4. Fitur klik VLE, hanya aktivitas dengan date <= N.
#    date negatif = klik sebelum kuliah dimulai, tetap sudah diketahui di hari N.
#    vle.csv kecil (6 ribu baris) -> broadcast join agar tidak terjadi shuffle.
# ---------------------------------------------------------------------------
TIPE_UTAMA = ["homepage", "oucontent", "forumng", "quiz", "resource",
              "subpage", "url"]

klik_n = (student_vle.filter(F.col("date") <= N)
          .join(F.broadcast(vle.select("id_site", "activity_type")),
                "id_site", "left"))

fitur_klik = klik_n.groupBy(KEY).agg(
    F.sum("sum_click").alias("total_klik"),
    F.countDistinct("date").alias("hari_aktif"),
    F.countDistinct("id_site").alias("materi_unik"),
    F.sum(F.when(F.col("date") < 0, F.col("sum_click")).otherwise(0))
     .alias("klik_pra_kuliah"))

# Klik per jenis aktivitas: 7 jenis terbesar + sisanya digabung "lainnya".
# pivot() dengan daftar nilai tetap -> kolom selalu sama untuk setiap N.
fitur_tipe = (klik_n
              .withColumn("tipe", F.when(F.col("activity_type").isin(TIPE_UTAMA),
                                         F.col("activity_type"))
                                   .otherwise("lainnya"))
              .groupBy(KEY).pivot("tipe", TIPE_UTAMA + ["lainnya"])
              .agg(F.sum("sum_click")))
for t in TIPE_UTAMA + ["lainnya"]:
    fitur_tipe = fitur_tipe.withColumnRenamed(t, "klik_" + t)

# ---------------------------------------------------------------------------
# 4b. (Hanya v2) Fitur tren klik: bukan "berapa banyak", tapi "kapan & apakah
#     menurun". Tujuannya mengenali mahasiswa yang totalnya masih terlihat
#     aktif tetapi keaktifannya mulai turun menjelang hari N.
#     Semua dari klik_n (date <= N) -> tidak ada informasi setelah hari N.
# ---------------------------------------------------------------------------
TREN = ["hari_sejak_klik_terakhir", "klik_7_hari_terakhir", "rasio_tren",
        "jeda_terpanjang"]
if V2:
    tengah = N / 2.0
    fitur_tren = klik_n.groupBy(KEY).agg(
        # Klik terakhir (boleh sebelum kuliah mulai): N - hari klik terakhir.
        (F.lit(N) - F.max("date")).alias("hari_sejak_klik_terakhir"),
        # Klik pada 7 hari terakhir jendela (hari N-6 s.d. N).
        F.sum(F.when(F.col("date") >= N - 6, F.col("sum_click")).otherwise(0))
         .alias("klik_7_hari_terakhir"),
        # Paruh pertama = hari 0 .. N/2 (tidak termasuk), paruh kedua = N/2 .. N.
        # Klik pra-kuliah tidak ikut, karena bukan bagian dari tren selama kuliah.
        F.sum(F.when((F.col("date") >= 0) & (F.col("date") < tengah), F.col("sum_click"))
              .otherwise(0)).alias("klik_paruh1"),
        F.sum(F.when(F.col("date") >= tengah, F.col("sum_click")).otherwise(0))
         .alias("klik_paruh2"))
    # rasio_tren > 1: makin aktif; < 1: makin pasif. "+1" mencegah bagi nol.
    fitur_tren = (fitur_tren
                  .withColumn("rasio_tren", F.col("klik_paruh2") / (F.col("klik_paruh1") + 1.0))
                  .drop("klik_paruh1", "klik_paruh2"))

    # Jeda terpanjang = hari berturut-turut tanpa klik terpanjang di hari 0..N.
    # lag() mengambil hari aktif sebelumnya per mahasiswa (window per KEY).
    #   jeda awal  : hari 0 .. hari aktif pertama - 1  -> = hari aktif pertama
    #   jeda tengah: antar dua hari aktif              -> = hari - hari_sebelumnya - 1
    #   jeda akhir : setelah hari aktif terakhir .. N  -> = N - hari aktif terakhir
    w = Window.partitionBy(*KEY).orderBy("date")
    hari_kuliah = (klik_n.filter(F.col("date") >= 0).select(*(KEY + ["date"])).distinct()
                   .withColumn("sebelumnya", F.lag("date").over(w)))
    fitur_jeda = (hari_kuliah.groupBy(KEY).agg(
        F.max(F.when(F.col("sebelumnya").isNull(), F.col("date"))
               .otherwise(F.col("date") - F.col("sebelumnya") - 1)).alias("jeda_dalam"),
        F.max("date").alias("aktif_terakhir"))
        .withColumn("jeda_terpanjang",
                    F.greatest(F.col("jeda_dalam"), F.lit(N) - F.col("aktif_terakhir")))
        .select(*(KEY + ["jeda_terpanjang"])))

# ---------------------------------------------------------------------------
# 5. Fitur tugas: hanya tugas dengan tenggat (assessments.date) <= N
#    DAN dikumpulkan pada hari <= N (kiriman setelah hari N belum diketahui).
#    - Exam tanpa tanggal (null) otomatis tidak ikut.
#    - is_banked = 1 (nilai bawaan presentasi sebelumnya) tidak dihitung ke
#      skor/jumlah kumpul karena bukan aktivitas semester ini; jumlahnya
#      disimpan sebagai fitur terpisah 'jumlah_banked'.
#    - score null (dikumpulkan tapi tanpa nilai): tetap dihitung dikumpulkan,
#      tidak ikut rata-rata (avg() Spark mengabaikan null).
# ---------------------------------------------------------------------------
tugas_n = (assessments.filter(F.col("date").isNotNull() & (F.col("date") <= N))
           .select("id_assessment", "code_module", "code_presentation",
                   F.col("date").alias("tenggat")))

judul("CEK: JUMLAH TUGAS DENGAN TENGGAT <= {} HARI PER MODUL".format(N))
(assessments.groupBy("code_module", "code_presentation")
 .agg(F.count("*").alias("total_tugas"),
      F.sum(F.when(F.col("date") <= N, 1).otherwise(0)).alias("tenggat_le_N"),
      F.min("date").alias("tenggat_pertama"))
 .orderBy("code_module", "code_presentation")
 .show(30, truncate=False))

jumlah_tenggat = (tugas_n.groupBy("code_module", "code_presentation")
                  .agg(F.count("*").alias("jumlah_tugas_tenggat")))

kiriman = (stud_assess.join(tugas_n, "id_assessment")
           .filter(F.col("date_submitted") <= N))
bukan_banked = F.col("is_banked") == 0

fitur_tugas = kiriman.groupBy(KEY).agg(
    F.sum(F.when(bukan_banked, 1).otherwise(0)).alias("jumlah_dikumpulkan"),
    F.sum(F.when(bukan_banked & (F.col("date_submitted") > F.col("tenggat")), 1)
          .otherwise(0)).alias("jumlah_terlambat"),
    F.avg(F.when(bukan_banked, F.col("score"))).alias("rata_rata_skor"),
    F.sum(F.when(F.col("is_banked") == 1, 1).otherwise(0)).alias("jumlah_banked"))

# ---------------------------------------------------------------------------
# 6. Gabungkan semua fitur ke populasi (left join: mahasiswa tanpa klik /
#    tanpa kiriman tetap ada).
# ---------------------------------------------------------------------------
df = (base.join(fitur_klik, KEY, "left")
      .join(fitur_tipe, KEY, "left")
      .join(jumlah_tenggat, ["code_module", "code_presentation"], "left")
      .join(fitur_tugas, KEY, "left"))
if V2:
    df = df.join(fitur_tren, KEY, "left").join(fitur_jeda, KEY, "left")
    # Tidak pernah klik sampai hari N -> -1 (sentinel, sama seperti rata_rata_skor).
    # Tidak ada hari aktif di hari 0..N -> seluruh jendela kosong = N + 1 hari.
    df = (df.fillna({"hari_sejak_klik_terakhir": -1, "klik_7_hari_terakhir": 0,
                     "rasio_tren": 0.0})
            .fillna({"jeda_terpanjang": N + 1}))

# Hitungan (klik, jumlah tugas) yang null artinya memang 0 kejadian -> isi 0.
kolom_hitung = (["total_klik", "hari_aktif", "materi_unik", "klik_pra_kuliah"] +
                ["klik_" + t for t in TIPE_UTAMA + ["lainnya"]] +
                ["jumlah_tugas_tenggat", "jumlah_dikumpulkan",
                 "jumlah_terlambat", "jumlah_banked"])
df = df.fillna(0, subset=kolom_hitung)

# Skor yang belum ada BUKAN skor 0. Diberi flag belum_ada_nilai = 1, dan
# nilainya diisi -1 (di bawah semua skor asli 0-100) karena Random Forest
# Spark tidak menerima null. Pohon bisa memisahkan -1 dari skor asli.
df = (df.withColumn("belum_ada_nilai",
                    F.when(F.col("rata_rata_skor").isNull(), 1).otherwise(0))
        .fillna({"rata_rata_skor": -1.0}))

# Rasio tugas dikumpulkan; -1 bila belum ada tugas yang jatuh tempo.
df = df.withColumn("rasio_dikumpulkan",
                   F.when(F.col("jumlah_tugas_tenggat") > 0,
                          F.col("jumlah_dikumpulkan") / F.col("jumlah_tugas_tenggat"))
                    .otherwise(F.lit(-1.0)))

# date_registration kosong (45 baris di seluruh data) -> isi median.
n_reg_null = df.filter(F.col("date_registration").isNull()).count()
median_reg = df.approxQuantile("date_registration", [0.5], 0.0)[0]
df = df.fillna({"date_registration": int(median_reg)})

# ---------------------------------------------------------------------------
# 7. Label
#    multi: indeks tetap (bukan StringIndexer) agar arti 0/1/2/3 sama di setiap N.
#    biner: Pass/Distinction = 1 (Lulus), Fail/Withdrawn = 0 (Tidak Lulus).
# ---------------------------------------------------------------------------
if args.label == "multi":
    LABEL_MAP = {"Distinction": 0, "Pass": 1, "Fail": 2, "Withdrawn": 3}
else:
    LABEL_MAP = {"Distinction": 1, "Pass": 1, "Fail": 0, "Withdrawn": 0}
ekspr_label = F.create_map([F.lit(x) for kv in LABEL_MAP.items() for x in kv])
df = df.withColumn("label", ekspr_label[F.col("final_result")].cast("double"))

# ---------------------------------------------------------------------------
# 8. Encoding + VectorAssembler
#    - StringIndexer mengubah kategori jadi indeks. Metadata "nominal" ikut
#      terbawa ke vektor, sehingga Random Forest memperlakukannya sebagai
#      kategori (bukan angka berurutan). Karena itu OneHotEncoder TIDAK
#      dipakai: RF Spark menangani kategori secara native, dan one-hot malah
#      memecah satu fitur jadi banyak kolom biner.
#    - Kategori terbanyak (region, 13) < maxBins default RF (32) -> aman.
#    - handleInvalid="keep": kategori baru di data uji tidak bikin error.
#    - Tanpa scaling: RF berbasis pohon, tidak sensitif skala.
# ---------------------------------------------------------------------------
KATEGORIK = ["code_module", "gender", "region", "highest_education",
             "imd_band", "age_band", "disability"]
NUMERIK = (["num_of_prev_attempts", "studied_credits", "date_registration"] +
           ["total_klik", "hari_aktif", "materi_unik", "klik_pra_kuliah"] +
           ["klik_" + t for t in TIPE_UTAMA + ["lainnya"]] +
           ["jumlah_tugas_tenggat", "jumlah_dikumpulkan", "jumlah_terlambat",
            "jumlah_banked", "rata_rata_skor", "belum_ada_nilai",
            "rasio_dikumpulkan"])
if V2:
    # Ditaruh di AKHIR agar indeks 29 fitur v1 tidak bergeser (0-28 tetap sama).
    NUMERIK = NUMERIK + TREN

indexer = StringIndexer(inputCols=KATEGORIK,
                        outputCols=[c + "_idx" for c in KATEGORIK],
                        handleInvalid="keep")
assembler = VectorAssembler(inputCols=[c + "_idx" for c in KATEGORIK] + NUMERIK,
                            outputCol="features")
df_final = Pipeline(stages=[indexer, assembler]).fit(df).transform(df)

kolom_output = (KEY + KATEGORIK[1:] + NUMERIK +
                ["final_result", "label", "features"])
df_final = df_final.select(*kolom_output).cache()

# ---------------------------------------------------------------------------
# 9. Laporan & simpan
# ---------------------------------------------------------------------------
judul("HASIL (N = {} hari, label = {})".format(N, args.label))
total = df_final.count()
print("Jumlah baris setelah filter: {:,}".format(total))
print("Jumlah fitur dalam vektor  : {}".format(len(KATEGORIK) + len(NUMERIK)))
print("date_registration kosong diisi median ({}): {}".format(int(median_reg), n_reg_null))
print("Label map:", LABEL_MAP)

print("\nDistribusi label:")
(df_final.groupBy("final_result", "label").count()
 .withColumn("persen", F.round(F.col("count") / total * 100, 2))
 .orderBy("label", "final_result").show(truncate=False))

print("Mahasiswa yang belum punya nilai (belum_ada_nilai = 1) per kelas:")
(df_final.groupBy("final_result")
 .agg(F.count("*").alias("n"), F.sum("belum_ada_nilai").alias("belum_ada_nilai"))
 .withColumn("persen", F.round(F.col("belum_ada_nilai") / F.col("n") * 100, 2))
 .orderBy("final_result").show(truncate=False))

if V2:
    print("Fitur tren v2 per kelas (median; hanya mahasiswa yang pernah klik):")
    (df_final.filter(F.col("total_klik") > 0).groupBy("final_result")
     .agg(F.count("*").alias("n"),
          *[F.expr("percentile_approx({}, 0.5)".format(c)).alias(c) for c in TREN])
     .orderBy("final_result").show(truncate=False))

print("Schema:")
df_final.printSchema()
df_final.select(KEY + ["total_klik", "hari_aktif", "rata_rata_skor",
                       "belum_ada_nilai", "final_result", "label"]).show(5)

df_final.write.mode("overwrite").parquet(OUT)
print("Disimpan ke: {}".format(OUT))
print("Waktu proses: {:.1f} detik".format(time.time() - t0))
spark.stop()
