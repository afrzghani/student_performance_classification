import os
import math

from pyspark.sql import functions as F

HDFS = os.environ.get("OULAD_HDFS_ROOT", "hdfs://namenode:8020/user/bigdata/oulad").rstrip("/")

KEY = ["code_module", "code_presentation", "id_student"]

LABEL_NAMES_MULTI = {
    0: "Distinction",
    1: "Pass",
    2: "Fail",
    3: "Withdrawn",
}

LABEL_NAMES_BINER = {
    0: "Tidak Lulus",
    1: "Lulus",
}

def extract_feature_names(df):
    attrs = df.schema["features"].metadata["ml_attr"]["attrs"]
    items = []
    for attr_group in attrs.values():
        for a in attr_group:
            items.append((a["idx"], a["name"]))
    return sorted(items, key=lambda x: x[0])

def load_fixed_split(spark, df, path):
    """Tolak split yang duplikat, tidak lengkap, atau berasal dari populasi lain."""
    split = spark.read.parquet(path).select(*(KEY + ["split"]))
    for frame, name in [(df, "dataset"), (split, "split")]:
        missing_key = F.col(KEY[0]).isNull()
        for key in KEY[1:]:
            missing_key = missing_key | F.col(key).isNull()
        if frame.filter(missing_key).limit(1).count():
            raise ValueError("Kunci null pada {}.".format(name))
        if frame.groupBy(KEY).count().filter(F.col("count") > 1).limit(1).count():
            raise ValueError("Kunci duplikat pada {}.".format(name))
    if split.filter(F.col("split").isNull() | ~F.col("split").isin("train", "test")).limit(1).count():
        raise ValueError("Kolom split hanya boleh berisi train atau test.")
    for left, right in [(df, split), (split, df)]:
        if left.select(KEY).join(right.select(KEY), KEY, "left_anti").limit(1).count():
            raise ValueError("Populasi split tidak sama dengan dataset fitur.")
    joined = df.join(split, KEY, "inner")
    return (joined.filter(F.col("split") == "train").drop("split"),
            joined.filter(F.col("split") == "test").drop("split"))

def add_class_weights(train_df, mode="balanced"):
    """
    - balanced: total / (K * count_c), penalti penuh berbanding terbalik frekuensi.
    - smooth  : akar kuadrat inverse frequency, dinormalisasi agar total bobot == total baris.
    """
    rows = train_df.groupBy("label").count().collect()
    counts = dict((float(r["label"]), int(r["count"])) for r in rows)
    total = sum(counts.values())
    n_classes = len(counts)
    raw = dict((lbl, float(total) / (n_classes * cnt)) for lbl, cnt in counts.items())

    if mode == "smooth":
        sqrt_w = dict((lbl, math.sqrt(w)) for lbl, w in raw.items())
        weight_sum = sum(sqrt_w[lbl] * counts[lbl] for lbl in counts)
        scale = float(total) / weight_sum
        weights = dict((lbl, w * scale) for lbl, w in sqrt_w.items())
    else:
        weights = raw

    expr = F.create_map([F.lit(x) for kv in weights.items() for x in kv])
    weighted_df = train_df.withColumn("class_weight", expr[F.col("label")])
    return weighted_df, weights

def compute_metrics(predictions, label_ids):
    rows = predictions.groupBy("label", "prediction").count().collect()
    cm = dict((lbl, dict((pred, 0) for pred in label_ids)) for lbl in label_ids)
    for r in rows:
        actual = int(r["label"])
        pred = int(r["prediction"])
        if r["label"] != actual or r["prediction"] != pred or actual not in cm or pred not in cm[actual]:
            raise ValueError("Label/prediksi di luar skema: {} / {}".format(r["label"], r["prediction"]))
        cm[actual][pred] = int(r["count"])

    total = sum(cm[a][p] for a in label_ids for p in label_ids)
    correct = sum(cm[c][c] for c in label_ids)
    accuracy = float(correct) / total if total > 0 else 0.0

    per_class = []
    for c in label_ids:
        tp = cm[c][c]
        fp = sum(cm[a][c] for a in label_ids if a != c)
        fn = sum(cm[c][p] for p in label_ids if p != c)
        support = tp + fn
        precision = float(tp) / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = float(tp) / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (2.0 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
        per_class.append({
            "label": c,
            "support": support,
            "tp": tp,
            "fp": fp,
            "fn": fn,
            "precision": precision,
            "recall": recall,
            "f1": f1,
        })

    n_cls = len(label_ids)
    macro_p = sum(x["precision"] for x in per_class) / n_cls
    macro_r = sum(x["recall"] for x in per_class) / n_cls
    macro_f1 = sum(x["f1"] for x in per_class) / n_cls

    weighted_p = sum(x["precision"] * x["support"] for x in per_class) / total if total > 0 else 0.0
    weighted_r = sum(x["recall"] * x["support"] for x in per_class) / total if total > 0 else 0.0
    weighted_f1 = sum(x["f1"] * x["support"] for x in per_class) / total if total > 0 else 0.0

    summary = {
        "total_test": total,
        "accuracy": accuracy,
        "macro_precision": macro_p,
        "macro_recall": macro_r,
        "macro_f1": macro_f1,
        "weighted_precision": weighted_p,
        "weighted_recall": weighted_r,
        "weighted_f1": weighted_f1,
    }
    return summary, per_class, cm

def print_confusion_matrix(cm, label_ids, label_names):
    headers = ["{} ({})".format(label_names[c][:6], c) for c in label_ids]
    col_w = 13
    header_line = "{:<18}".format("Aktual \\ Prediksi") + "".join("{:>{w}}".format(h, w=col_w) for h in headers)
    print(header_line)
    print("-" * len(header_line))
    for actual in label_ids:
        row_label = "{} ({})".format(label_names[actual], actual)
        vals = "".join("{:>{w},}".format(cm[actual][pred], w=col_w) for pred in label_ids)
        print("{:<18}{}".format(row_label, vals))

def save_results_to_hdfs(spark, out_dir, summary_row, per_class, label_names, fi_sorted):
    summary_df = spark.createDataFrame([summary_row])
    class_rows = [
        {
            "label": r["label"],
            "kelas": label_names[r["label"]],
            "support": r["support"],
            "precision": round(r["precision"], 6),
            "recall": round(r["recall"], 6),
            "f1_score": round(r["f1"], 6),
        }
        for r in per_class
    ]
    class_df = spark.createDataFrame(class_rows)
    fi_rows = [
        {"rank": rank, "feature_idx": idx, "feature_name": name, "importance": round(float(imp), 6)}
        for rank, (idx, name, imp) in enumerate(fi_sorted, start=1)
    ]
    fi_df = spark.createDataFrame(fi_rows)

    summary_df.coalesce(1).write.mode("overwrite").option("header", True).csv(out_dir + "/summary")
    class_df.coalesce(1).write.mode("overwrite").option("header", True).csv(out_dir + "/per_class")
    fi_df.coalesce(1).write.mode("overwrite").option("header", True).csv(out_dir + "/feature_importance")

