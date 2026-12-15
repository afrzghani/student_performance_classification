"""
Tiga analisis deskriptif OULAD dengan Spark SQL, sumber: oulad_clean.parquet di HDFS.

  1. Karakteristik mahasiswa vs hasil akademik
  2. Aktivitas belajar (klik VLE) vs hasil akademik
  3. Distribusi hasil akademik (keseluruhan, per modul, skor)

Pemakaian:
  spark-submit analisis_oulad.py
Keluaran: tabel hasil (CSV) di hdfs:///user/bigdata/oulad/analysis/<nama>/
"""
import os
import time

from pyspark.sql import SparkSession

HDFS = os.environ.get("OULAD_HDFS_ROOT", "hdfs://namenode:8020/user/bigdata/oulad").rstrip("/")
spark = (SparkSession.builder.appName("Analisis_OULAD_SparkSQL")
         .config("spark.sql.shuffle.partitions", 8).getOrCreate())
spark.sparkContext.setLogLevel("WARN")
t0 = time.time()


def tampil(nama, judul, sql, n=30):
    """Jalankan SQL, tampilkan, dan simpan hasilnya ke HDFS sebagai CSV."""
    print("\n" + "=" * 78 + "\n" + judul + "\n" + "=" * 78)
    hasil = spark.sql(sql)
    hasil.show(n, truncate=False)
    (hasil.coalesce(1).write.mode("overwrite").option("header", True)
     .csv("{}/analysis/{}".format(HDFS, nama)))
    return hasil


# ---------------------------------------------------------------------------
# Persiapan: daftarkan parquet sebagai view SQL "mhs" + kolom bantu.
#  - imd_band '10-20' dinormalisasi jadi '10-20%' (hanya di view, parquet asli
#    tidak diubah).
#  - lulus = 1 bila Pass/Distinction.
#  - skor_valid: rata_rata_skor HANYA untuk mahasiswa yang punya tugas.
#    Di parquet, mahasiswa tanpa tugas diisi 0 (fillna), padahal 0 di sini
#    artinya "tidak ada data", bukan "nilainya nol". Jadi dijadikan NULL agar
#    tidak menurunkan rata-rata (AVG di SQL mengabaikan NULL).
# ---------------------------------------------------------------------------
spark.read.parquet(HDFS + "/integrated/oulad_clean.parquet") \
    .createOrReplaceTempView("mhs_raw")

spark.sql("""
    CREATE OR REPLACE TEMP VIEW mhs AS
    SELECT *,
           CASE WHEN imd_band = '10-20' THEN '10-20%' ELSE imd_band END AS imd,
           CASE WHEN final_result IN ('Pass', 'Distinction') THEN 1 ELSE 0 END AS lulus,
           CASE WHEN jumlah_tugas > 0 THEN rata_rata_skor END AS skor_valid
    FROM mhs_raw
""")
print("Jumlah baris view mhs:", spark.sql("SELECT COUNT(*) FROM mhs").first()[0])


def persen(kondisi):
    """Persentase baris dalam grup yang memenuhi kondisi (conditional aggregation)."""
    return "ROUND(100 * AVG(CASE WHEN {} THEN 1 ELSE 0 END), 1)".format(kondisi)


KOLOM_HASIL = """
           COUNT(*)                                    AS n,
           {lulus}                                     AS pct_lulus,
           {dist}                                      AS pct_distinction,
           {fail}                                      AS pct_fail,
           {wd}                                        AS pct_withdrawn
""".format(lulus=persen("lulus = 1"),
           dist=persen("final_result = 'Distinction'"),
           fail=persen("final_result = 'Fail'"),
           wd=persen("final_result = 'Withdrawn'"))

# ===========================================================================
# ANALISIS 1 — Karakteristik mahasiswa vs hasil akademik
# GROUP BY tiap atribut demografi, lalu hitung persentase tiap hasil.
# ===========================================================================
tampil("a1_pendidikan", "ANALISIS 1a: Pendidikan terakhir vs hasil", """
    SELECT highest_education, {k}
    FROM mhs GROUP BY highest_education ORDER BY pct_lulus DESC
""".format(k=KOLOM_HASIL))

tampil("a1_imd", "ANALISIS 1b: IMD band (indeks kemiskinan wilayah; 0-10% = paling miskin)", """
    SELECT imd, {k}
    FROM mhs GROUP BY imd ORDER BY imd
""".format(k=KOLOM_HASIL))

tampil("a1_usia", "ANALISIS 1c: Kelompok usia vs hasil", """
    SELECT age_band, {k}
    FROM mhs GROUP BY age_band ORDER BY age_band
""".format(k=KOLOM_HASIL))

tampil("a1_percobaan", "ANALISIS 1d: Jumlah percobaan sebelumnya vs hasil", """
    SELECT CASE WHEN num_of_prev_attempts >= 2 THEN '2+'
                ELSE CAST(num_of_prev_attempts AS STRING) END AS percobaan_sebelumnya,
           {k}
    FROM mhs GROUP BY 1 ORDER BY 1
""".format(k=KOLOM_HASIL))

tampil("a1_disabilitas", "ANALISIS 1e: Disabilitas & gender vs hasil", """
    SELECT 'disability' AS atribut, disability AS nilai, {k} FROM mhs GROUP BY disability
    UNION ALL
    SELECT 'gender', gender, {k} FROM mhs GROUP BY gender
    ORDER BY atribut, nilai
""".format(k=KOLOM_HASIL))

# 1f. IMD 'Unknown' terkonsentrasi di North Region & Ireland. Bandingkan
#     Unknown vs diketahui DI DALAM region yang sama, untuk melihat apakah
#     tingginya kelulusan kelompok Unknown hanya efek region atau tidak.
tampil("a1_imd_unknown", "ANALISIS 1f: IMD Unknown vs diketahui, per region (North & Ireland)", """
    SELECT region,
           CASE WHEN imd = 'Unknown' THEN 'Unknown' ELSE 'Diketahui' END AS status_imd,
           {k}
    FROM mhs
    WHERE region IN ('North Region', 'Ireland')
    GROUP BY 1, 2 ORDER BY 1, 2
""".format(k=KOLOM_HASIL))

# ===========================================================================
# ANALISIS 2 — Aktivitas belajar (klik VLE) vs hasil akademik
# ===========================================================================
# 2a. Statistik klik per kelas. Median (percentile_approx) dipakai selain
#     rata-rata karena distribusi klik sangat miring (ada yang > 20 ribu klik).
tampil("a2_klik_per_hasil", "ANALISIS 2a: Statistik klik VLE per hasil akademik", """
    SELECT final_result,
           COUNT(*)                                        AS n,
           ROUND(AVG(total_klik_vle), 0)                   AS rata_klik,
           percentile_approx(total_klik_vle, 0.5)          AS median_klik,
           percentile_approx(materi_diakses, 0.5)          AS median_materi,
           {nol}                                           AS pct_tanpa_klik
    FROM mhs GROUP BY final_result ORDER BY median_klik DESC
""".format(nol=persen("total_klik_vle = 0")))

# 2b. Kuartil klik. Withdrawn DIKECUALIKAN: klik di parquet dihitung 1 semester,
#     jadi yang keluar lebih awal otomatis kliknya sedikit (bias). Di sini hanya
#     mahasiswa yang menyelesaikan kuliah, sehingga pertanyaannya bersih:
#     "di antara yang bertahan, apakah yang lebih aktif lebih sering lulus?"
#     NTILE(4) dihitung PER modul-presentasi (window PARTITION BY), karena
#     volume klik wajar berbeda antar modul.
tampil("a2_kuartil_klik", "ANALISIS 2b: Kuartil klik (per modul) vs kelulusan, tanpa Withdrawn", """
    WITH berkuartil AS (
        SELECT *, NTILE(4) OVER (PARTITION BY code_module, code_presentation
                                 ORDER BY total_klik_vle) AS kuartil_klik
        FROM mhs WHERE final_result <> 'Withdrawn'
    )
    SELECT kuartil_klik,
           COUNT(*)                                  AS n,
           MIN(total_klik_vle)                       AS klik_min,
           MAX(total_klik_vle)                       AS klik_max,
           {lulus}                                   AS pct_lulus,
           {dist}                                    AS pct_distinction,
           ROUND(AVG(skor_valid), 1)                 AS rata_skor
    FROM berkuartil GROUP BY kuartil_klik ORDER BY kuartil_klik
""".format(lulus=persen("lulus = 1"), dist=persen("final_result = 'Distinction'")))

# ===========================================================================
# ANALISIS 3 — Distribusi hasil akademik
# ===========================================================================
# 3a. Distribusi keseluruhan. SUM(COUNT(*)) OVER () = total semua baris
#     (window tanpa partisi), dipakai untuk menghitung persentase.
tampil("a3_distribusi", "ANALISIS 3a: Distribusi final_result keseluruhan", """
    SELECT final_result, COUNT(*) AS n,
           ROUND(100 * COUNT(*) / SUM(COUNT(*)) OVER (), 2) AS persen
    FROM mhs GROUP BY final_result ORDER BY n DESC
""")

# 3b. Per modul + peringkat modul berdasarkan tingkat withdrawn (RANK()).
tampil("a3_per_modul", "ANALISIS 3b: Hasil per modul, diurutkan dari withdrawn tertinggi", """
    SELECT code_module, {k},
           RANK() OVER (ORDER BY {wd} DESC) AS rank_withdrawn
    FROM mhs GROUP BY code_module ORDER BY rank_withdrawn
""".format(k=KOLOM_HASIL, wd=persen("final_result = 'Withdrawn'")))

# 3c. Skor & jumlah tugas per hasil, hanya mahasiswa yang punya tugas.
tampil("a3_skor", "ANALISIS 3c: Skor rata-rata & jumlah tugas per hasil (hanya yang punya tugas)", """
    SELECT final_result,
           COUNT(*)                                     AS n_punya_tugas,
           ROUND(AVG(skor_valid), 1)                    AS rata_skor,
           percentile_approx(skor_valid, 0.5)           AS median_skor,
           ROUND(AVG(jumlah_tugas), 1)                  AS rata_jumlah_tugas
    FROM mhs WHERE jumlah_tugas > 0
    GROUP BY final_result ORDER BY rata_skor DESC
""")

print("\nHasil tersimpan di {}/analysis/".format(HDFS))
print("Waktu proses: {:.1f} detik".format(time.time() - t0))
spark.stop()
