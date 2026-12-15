import time

from pyspark.ml.classification import RandomForestClassifier
from pyspark.ml.evaluation import BinaryClassificationEvaluator
from pyspark.ml.functions import vector_to_array
from pyspark.sql import SparkSession, functions as F

from rf_utils import (
    HDFS, KEY, LABEL_NAMES_BINER, LABEL_NAMES_MULTI, load_fixed_split, add_class_weights,
    compute_metrics, print_confusion_matrix, extract_feature_names,
    save_results_to_hdfs,
)

skema = "biner"
mode = "final"
versi = "v2" 
hari = 60
jumlah_pohon = 200
kedalaman = 16
minimal_sampel = 5
bobot_kelas = "balanced"
seed = 42
proporsi_validation = 0.2

if versi not in ("v1", "v2"):
    raise ValueError("Versi harus v1 atau v2.")
if skema not in ("biner", "multi") or mode not in ("validation", "final"):
    raise ValueError("Skema atau mode tidak dikenal.")
if bobot_kelas not in ("none", "smooth", "balanced") or not 0 < proporsi_validation < 1:
    raise ValueError("Bobot kelas atau proporsi validation tidak sesuai.")
nama_kelas = LABEL_NAMES_BINER if skema == "biner" else LABEL_NAMES_MULTI
label_ids = sorted(nama_kelas)
akhiran = "_biner" if skema == "biner" else ""
akhiran_versi = "_v2" if versi == "v2" else ""
path_fitur = HDFS + "/features/oulad_features_{}d{}{}.parquet".format(
    hari, akhiran, akhiran_versi)
# Split mahasiswa dapat dipakai kedua skema jika seluruh kunci populasinya cocok.
path_split = HDFS + "/splits/split_{}d_biner_mhs.parquet".format(hari)


spark = (SparkSession.builder.appName("RandomForest_Final")
         .config("spark.sql.shuffle.partitions", 8).getOrCreate())
spark.sparkContext.setLogLevel("WARN")
mulai = time.time()
hasil = HDFS + "/evaluation/rf_{}d_{}_{}_{}_{}".format(
    hari, skema, versi, mode, time.time_ns())

print("[1/4] Membaca fitur dan split per mahasiswa")
data = spark.read.parquet(path_fitur)
print("Dataset:", path_fitur)
print("Versi / jumlah fitur:", versi, len(extract_feature_names(data)))

train, test = load_fixed_split(
    spark, data, path_split)
    
train, test = train.cache(), test.cache()
jumlah_train, jumlah_test = train.count(), test.count()

if not jumlah_train or not jumlah_test:
    raise ValueError("Train dan test harus berisi data.")
if train.select("id_student").join(test.select("id_student"), "id_student").limit(1).count():
    raise ValueError("Mahasiswa yang sama ditemukan pada train dan test.")
if {r.label for r in train.select("label").distinct().collect()} != set(label_ids):
    raise ValueError("Train harus mencakup seluruh kelas.")
print("Baris train / test:", jumlah_train, "/", jumlah_test)

jumlah_awal = jumlah_train
train_awal = train
evaluasi = test
if mode == "validation":
    bagian = F.expr("pmod(xxhash64(id_student, {}), 10000)".format(int(seed)))
    validation = train.filter(bagian < proporsi_validation * 10000)
    train = train.filter(bagian >= proporsi_validation * 10000).cache()
    evaluasi = validation.cache()
    jumlah_train = train.count()
jumlah_evaluasi = evaluasi.count()
if not jumlah_train or not jumlah_evaluasi:
    raise ValueError("Train dan evaluasi harus berisi data.")
if {r.label for r in train.select("label").distinct().collect()} != set(label_ids):
    raise ValueError("Train setelah pembagian validation harus mencakup seluruh kelas.")
print("Mode / train / evaluasi:", mode, jumlah_train, jumlah_evaluasi)
print("Skema: {} | Hari: {} | Pohon: {} | Kedalaman: {} | Minimal sampel: {}".format(
    skema, hari, jumlah_pohon, kedalaman, minimal_sampel))

print("[2/4] Menghitung bobot kelas dan melatih Random Forest")

parameter = dict(
    featuresCol="features", labelCol="label", numTrees=jumlah_pohon,
    maxDepth=kedalaman, minInstancesPerNode=minimal_sampel, maxBins=32,
    featureSubsetStrategy="auto", seed=seed, cacheNodeIds=True)
train_fit = train
if bobot_kelas != "none":
    train_fit, bobot = add_class_weights(train, mode=bobot_kelas)
    parameter["weightCol"] = "class_weight"
    print("Bobot kelas:", bobot)
model = RandomForestClassifier(**parameter).fit(train_fit)

print("[3/4] Menghasilkan prediksi dan mengevaluasi " + mode)
prediksi = model.transform(evaluasi).cache()

ringkasan, per_kelas, matriks = compute_metrics(prediksi, label_ids)

metrik_train, _, _ = compute_metrics(model.transform(train), label_ids)

kelas_mayoritas = int(train.groupBy("label").count().orderBy(F.desc("count")).first().label)

baseline = sum(matriks[int(kelas_mayoritas)].values()) / jumlah_evaluasi

if skema == "biner":
    skor = prediksi.select(
        (1.0 - F.col("label")).alias("label_risiko"),
        vector_to_array("probability")[0].alias("prob_tidak_lulus"))
    for nama, metrik in (("auc_roc", "areaUnderROC"), ("auc_pr", "areaUnderPR")):
        ringkasan[nama] = BinaryClassificationEvaluator(
            labelCol="label_risiko", rawPredictionCol="prob_tidak_lulus",
            metricName=metrik).evaluate(skor)
for nama, nilai in ringkasan.items():
    print("{} = {:.6f}".format(nama, nilai))
print("Akurasi baseline / train:", baseline, "/", metrik_train["accuracy"])
print("\n{:<15} {:>8} {:>10} {:>10} {:>10}".format(
    "Kelas", "Jumlah", "Precision", "Recall", "F1"))
for kelas in per_kelas:
    print("{:<15} {:>8} {:>10.4f} {:>10.4f} {:>10.4f}".format(
        nama_kelas[kelas["label"]], kelas["support"],
        kelas["precision"], kelas["recall"], kelas["f1"]))
print_confusion_matrix(matriks, label_ids, nama_kelas)

print("[4/4] Menyimpan evaluasi, confusion matrix, dan prediksi")
ringkasan.update(
    n_train=jumlah_train, n_test=jumlah_test, n_days=hari, label_scheme=skema, n_development=jumlah_awal,
    n_evaluation=jumlah_evaluasi, validation_ratio=proporsi_validation, feature_version=versi,
    num_trees=jumlah_pohon, max_depth=kedalaman, min_instances=minimal_sampel, max_bins=32, seed=seed,
    feature_subset="auto", weight_mode=bobot_kelas, evaluation_set="test" if mode == "final" else "validation",
    split_from=path_split,
    train_accuracy=metrik_train["accuracy"], majority_accuracy=baseline,
    duration_sec=time.time() - mulai)

fitur = extract_feature_names(data)

peringkat = sorted(
    [(i, nama, float(model.featureImportances[i])) for i, nama in fitur],
    key=lambda baris: baris[2], reverse=True)
save_results_to_hdfs(
    spark, hasil, ringkasan, per_kelas, nama_kelas, peringkat)
spark.createDataFrame([
    (aktual, tebakan, matriks[aktual][tebakan])
    for aktual in label_ids for tebakan in label_ids
], ["label", "prediction", "jumlah"]).coalesce(1).write.option(
    "header", True).csv(hasil + "/confusion_matrix")
kolom = KEY + ["label", "prediction"]
if skema == "biner":
    kolom.append(vector_to_array("probability")[0].alias("prob_tidak_lulus"))
prediksi.select(*kolom).coalesce(1).write.option(
    "header", True).csv(hasil + "/predictions")
print("Hasil tersimpan:", hasil)

prediksi.unpersist()
train.unpersist()
train_awal.unpersist()
evaluasi.unpersist()
test.unpersist()
spark.stop()



