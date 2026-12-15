"""Skrip visualisasi hasil analisis deskriptif dan evaluasi model Random Forest OULAD.

Membaca file CSV hasil ekspor dari HDFS (`results/analysis/` dan
`results/evaluasi/snapshot_*/evaluation/*/`) lalu menghasilkan grafik PNG
beresolusi tinggi ke `results/visualisasi/`.

Pemakaian:
    python scripts/visualization/plot_results.py
    python scripts/visualization/plot_results.py --run rf_final_ringkas_60d_20261215_093839
"""
import argparse
import glob
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

sns.set_theme(style="whitegrid", context="notebook")
plt.rcParams["figure.dpi"] = 150
plt.rcParams["savefig.dpi"] = 300
plt.rcParams["axes.titlesize"] = 12
plt.rcParams["axes.titleweight"] = "bold"

LABEL_NAMES = {0: "Tidak Lulus", 1: "Lulus"}
RESULT_ORDER = ["Distinction", "Pass", "Fail", "Withdrawn"]
RESULT_COLORS = {
    "Distinction": "#1b9e77",
    "Pass": "#386cb0",
    "Fail": "#f0027f",
    "Withdrawn": "#bf5b17",
}


def read_spark_csv(folder_path):
    """Baca file part-*.csv di dalam folder hasil Spark menjadi satu DataFrame."""
    files = sorted(glob.glob(os.path.join(folder_path, "part-*.csv")))
    if not files:
        raise FileNotFoundError(f"Tidak ada file part-*.csv di {folder_path}")
    return pd.concat((pd.read_csv(f) for f in files), ignore_index=True)


def find_latest_snapshot(evaluasi_root):
    """Temukan folder snapshot terbaru di bawah results/evaluasi."""
    snapshots = sorted(
        d for d in glob.glob(os.path.join(evaluasi_root, "snapshot_*"))
        if os.path.isdir(d)
    )
    if not snapshots:
        raise FileNotFoundError(f"Tidak ada folder snapshot_* di {evaluasi_root}")
    return snapshots[-1]


def find_target_run(eval_root, preferred_run=None):
    """Pilih folder run evaluasi target (prioritas: argumen, final ringkas, atau terbaru)."""
    if preferred_run:
        candidate = os.path.join(eval_root, preferred_run)
        if os.path.isdir(candidate):
            return candidate
        raise FileNotFoundError(f"Run evaluasi tidak ditemukan: {candidate}")

    ringkas = sorted(glob.glob(os.path.join(eval_root, "rf_final_ringkas_*")))
    if ringkas:
        return ringkas[-1]

    finals = sorted(glob.glob(os.path.join(eval_root, "*_final_*")))
    if finals:
        return finals[-1]

    runs = sorted(d for d in glob.glob(os.path.join(eval_root, "*")) if os.path.isdir(d))
    if not runs:
        raise FileNotFoundError(f"Tidak ada folder run evaluasi di {eval_root}")
    return runs[-1]


def save_fig(fig, out_path):
    """Simpan figure dengan layout rapi lalu tutup agar hemat memori."""
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    print(f"Tersimpan: {out_path}")


def compute_roc_pr(y_true, y_score):
    """Hitung titik kurva ROC dan Precision-Recall serta nilai AUC tanpa sklearn."""
    order = np.argsort(-y_score, kind="mergesort")
    y_sorted = y_true[order]
    n_pos = int(np.sum(y_true == 1))
    n_neg = int(np.sum(y_true == 0))

    tp = np.cumsum(y_sorted == 1)
    fp = np.cumsum(y_sorted == 0)

    tpr = np.concatenate(([0.0], tp / max(n_pos, 1)))
    fpr = np.concatenate(([0.0], fp / max(n_neg, 1)))
    auc_roc = float(np.trapz(tpr, fpr))

    precision = tp / np.maximum(tp + fp, 1)
    recall = tp / max(n_pos, 1)
    precision = np.concatenate(([1.0], precision))
    recall = np.concatenate(([0.0], recall))
    auc_pr = float(np.trapz(precision, recall))
    return fpr, tpr, auc_roc, recall, precision, auc_pr


def plot_confusion_matrix(run_dir, out_dir):
    """Buat heatmap Confusion Matrix (jumlah absolut dan persentase per baris)."""
    cm_df = read_spark_csv(os.path.join(run_dir, "confusion_matrix"))
    labels = sorted(set(cm_df["label"]).union(set(cm_df["prediction"])))
    matrix = np.zeros((len(labels), len(labels)), dtype=int)
    idx_map = {lbl: i for i, lbl in enumerate(labels)}
    for _, row in cm_df.iterrows():
        matrix[idx_map[int(row["label"])], idx_map[int(row["prediction"])]] = int(row["jumlah"])

    row_sums = matrix.sum(axis=1, keepdims=True)
    pct = np.divide(matrix, row_sums, out=np.zeros_like(matrix, dtype=float), where=row_sums != 0) * 100
    annot = np.array([
        [f"{matrix[i, j]:,}\n({pct[i, j]:.1f}%)" for j in range(len(labels))]
        for i in range(len(labels))
    ])
    tick_names = [LABEL_NAMES.get(int(l), str(l)) for l in labels]

    fig, ax = plt.subplots(figsize=(6.5, 5.2))
    sns.heatmap(
        matrix, annot=annot, fmt="", cmap="Blues", cbar=True,
        xticklabels=tick_names, yticklabels=tick_names, ax=ax,
    )
    ax.set_xlabel("Prediksi Model")
    ax.set_ylabel("Label Aktual")
    ax.set_title(f"Confusion Matrix — {os.path.basename(run_dir)}")
    save_fig(fig, os.path.join(out_dir, "01_confusion_matrix.png"))


def plot_per_class_metrics(run_dir, out_dir):
    """Buat grouped bar chart Precision, Recall, dan F1-Score per kelas."""
    df = read_spark_csv(os.path.join(run_dir, "per_class"))
    melted = df.melt(
        id_vars=["kelas", "support"],
        value_vars=["precision", "recall", "f1_score"],
        var_name="Metrik",
        value_name="Skor",
    )
    melted["Metrik"] = melted["Metrik"].replace({
        "precision": "Precision", "recall": "Recall", "f1_score": "F1-Score"
    })
    df["label_axis"] = df.apply(lambda r: f"{r['kelas']}\n(n={int(r['support']):,})", axis=1)
    axis_map = dict(zip(df["kelas"], df["label_axis"]))
    melted["Kelas"] = melted["kelas"].map(axis_map)

    fig, ax = plt.subplots(figsize=(7.5, 4.8))
    sns.barplot(data=melted, x="Kelas", y="Skor", hue="Metrik", palette="Set2", ax=ax)
    for container in ax.containers:
        ax.bar_label(container, fmt="%.3f", padding=3, fontsize=9)
    ax.set_ylim(0, 1.08)
    ax.set_ylabel("Skor")
    ax.set_xlabel("")
    ax.set_title("Metrik Evaluasi per Kelas")
    ax.legend(title="Metrik", loc="lower right")
    save_fig(fig, os.path.join(out_dir, "02_per_class_metrics.png"))


def plot_feature_importance(run_dir, out_dir, top_n=15):
    """Buat horizontal bar chart Top-N fitur terpenting Random Forest."""
    df = read_spark_csv(os.path.join(run_dir, "feature_importance"))
    top = df.sort_values("importance", ascending=False).head(top_n).iloc[::-1]

    fig, ax = plt.subplots(figsize=(8.5, max(5.0, top_n * 0.36)))
    bars = ax.barh(top["feature_name"], top["importance"], color="#2b8cbe")
    ax.bar_label(bars, fmt="%.4f", padding=4, fontsize=8.5)
    ax.set_xlim(0, top["importance"].max() * 1.18)
    ax.set_xlabel("Importance")
    ax.set_ylabel("Fitur")
    ax.set_title(f"Top {len(top)} Feature Importance — Random Forest")
    save_fig(fig, os.path.join(out_dir, "03_feature_importance_top15.png"))


def plot_roc_pr_curves(run_dir, out_dir):
    """Buat kurva ROC dan Precision-Recall dari file predictions/part-*.csv."""
    pred_dir = os.path.join(run_dir, "predictions")
    if not os.path.isdir(pred_dir):
        return
    df = read_spark_csv(pred_dir)
    if "prob_tidak_lulus" not in df.columns or "label" not in df.columns:
        return

    # Di train_rf.py: label 0 = Tidak Lulus (kelas risiko positif untuk AUC).
    y_true = (1.0 - df["label"].astype(float)).to_numpy()
    y_score = df["prob_tidak_lulus"].astype(float).to_numpy()
    fpr, tpr, auc_roc, rec, prec, auc_pr = compute_roc_pr(y_true, y_score)

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.8))
    axes[0].plot(fpr, tpr, color="#1f78b4", lw=2, label=f"ROC (AUC = {auc_roc:.4f})")
    axes[0].plot([0, 1], [0, 1], color="gray", linestyle="--", lw=1, label="Acak (0.50)")
    axes[0].set_xlabel("False Positive Rate")
    axes[0].set_ylabel("True Positive Rate")
    axes[0].set_title("Kurva ROC (Kelas Risiko: Tidak Lulus)")
    axes[0].legend(loc="lower right")

    pos_rate = float(np.mean(y_true))
    axes[1].plot(rec, prec, color="#e31a1c", lw=2, label=f"PR (AUC = {auc_pr:.4f})")
    axes[1].axhline(pos_rate, color="gray", linestyle="--", lw=1, label=f"Baseline ({pos_rate:.2f})")
    axes[1].set_xlabel("Recall")
    axes[1].set_ylabel("Precision")
    axes[1].set_title("Kurva Precision-Recall")
    axes[1].legend(loc="lower left")

    save_fig(fig, os.path.join(out_dir, "04_roc_pr_curves.png"))


def plot_run_comparison(eval_root, out_dir):
    """Bandingkan metrik utama antar run evaluasi dalam snapshot yang sama."""
    rows = []
    for run_path in sorted(glob.glob(os.path.join(eval_root, "*"))):
        summary_dir = os.path.join(run_path, "summary")
        if not os.path.isdir(summary_dir):
            continue
        try:
            s = read_spark_csv(summary_dir).iloc[0]
        except FileNotFoundError:
            continue
        rows.append({
            "run": os.path.basename(run_path),
            "version": str(s.get("feature_version", "-")),
            "eval_set": str(s.get("evaluation_set", "-")),
            "accuracy": float(s["accuracy"]),
            "macro_f1": float(s["macro_f1"]),
            "auc_roc": float(s.get("auc_roc", np.nan)),
            "auc_pr": float(s.get("auc_pr", np.nan)),
        })

    if len(rows) < 2:
        return

    comp = pd.DataFrame(rows).drop_duplicates(subset=["accuracy", "macro_f1", "auc_roc"])
    comp["label"] = comp.apply(
        lambda r: f"{r['run'][:28]} ({r['version']}/{r['eval_set']})", axis=1
    )
    melted = comp.melt(
        id_vars=["label"],
        value_vars=["accuracy", "macro_f1", "auc_roc", "auc_pr"],
        var_name="Metrik",
        value_name="Skor",
    ).dropna(subset=["Skor"])

    fig, ax = plt.subplots(figsize=(11, max(5.0, len(comp) * 0.55)))
    sns.barplot(data=melted, y="label", x="Skor", hue="Metrik", palette="viridis", ax=ax)
    ax.set_xlim(0.5, 1.0)
    ax.set_xlabel("Nilai Metrik")
    ax.set_ylabel("")
    ax.set_title("Perbandingan Metrik Antar Eksperimen Random Forest")
    ax.legend(title="Metrik", bbox_to_anchor=(1.02, 1), loc="upper left")
    save_fig(fig, os.path.join(out_dir, "05_perbandingan_eksperimen.png"))


def plot_descriptive_analysis(analysis_root, out_dir):
    """Buat visualisasi hasil analisis deskriptif Spark SQL dari results/analysis/."""
    if not os.path.isdir(analysis_root):
        print(f"Folder analisis tidak ditemukan, dilewati: {analysis_root}")
        return

    # 1. Distribusi keseluruhan dan per modul
    dist = read_spark_csv(os.path.join(analysis_root, "a3_distribusi"))
    dist["final_result"] = pd.Categorical(dist["final_result"], categories=RESULT_ORDER, ordered=True)
    dist = dist.sort_values("final_result")

    modul = read_spark_csv(os.path.join(analysis_root, "a3_per_modul")).sort_values("pct_lulus", ascending=False)

    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.8))
    colors = [RESULT_COLORS[r] for r in dist["final_result"]]
    bars = axes[0].bar(dist["final_result"], dist["persen"], color=colors)
    for bar, (_, row) in zip(bars, dist.iterrows()):
        axes[0].text(
            bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.8,
            f"{row['persen']:.1f}%\n({int(row['n']):,})", ha="center", va="bottom", fontsize=9,
        )
    axes[0].set_ylim(0, dist["persen"].max() * 1.22)
    axes[0].set_ylabel("Persentase (%)")
    axes[0].set_title("Distribusi Hasil Akademik Keseluruhan")

    x = np.arange(len(modul))
    axes[1].bar(x, modul["pct_lulus"], label="Lulus (Pass+Distinction)", color="#386cb0")
    axes[1].bar(x, modul["pct_fail"], bottom=modul["pct_lulus"], label="Fail", color="#f0027f")
    axes[1].bar(
        x, modul["pct_withdrawn"],
        bottom=modul["pct_lulus"] + modul["pct_fail"],
        label="Withdrawn", color="#bf5b17",
    )
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(modul["code_module"])
    axes[1].set_ylim(0, 108)
    axes[1].set_ylabel("Persentase (%)")
    axes[1].set_title("Komposisi Hasil Akademik per Modul")
    axes[1].legend(loc="upper right", fontsize=8.5)
    save_fig(fig, os.path.join(out_dir, "01_distribusi_hasil.png"))

    # 2. Aktivitas VLE & skor tugas
    klik = read_spark_csv(os.path.join(analysis_root, "a2_klik_per_hasil"))
    klik["final_result"] = pd.Categorical(klik["final_result"], categories=RESULT_ORDER, ordered=True)
    klik = klik.sort_values("final_result")

    kuartil = read_spark_csv(os.path.join(analysis_root, "a2_kuartil_klik")).sort_values("kuartil_klik")
    skor = read_spark_csv(os.path.join(analysis_root, "a3_skor"))
    skor["final_result"] = pd.Categorical(skor["final_result"], categories=RESULT_ORDER, ordered=True)
    skor = skor.sort_values("final_result")

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.6))
    klik_melt = klik.melt(
        id_vars=["final_result"], value_vars=["rata_klik", "median_klik"],
        var_name="Statistik", value_name="Jumlah Klik",
    )
    klik_melt["Statistik"] = klik_melt["Statistik"].replace({"rata_klik": "Rata-rata", "median_klik": "Median"})
    sns.barplot(data=klik_melt, x="final_result", y="Jumlah Klik", hue="Statistik", ax=axes[0], palette="Paired")
    axes[0].set_title("Aktivitas Klik VLE per Hasil")
    axes[0].set_xlabel("")
    axes[0].tick_params(axis="x", rotation=15)

    axes[1].plot(kuartil["kuartil_klik"], kuartil["pct_lulus"], marker="o", lw=2, label="Lulus (%)")
    axes[1].plot(kuartil["kuartil_klik"], kuartil["pct_distinction"], marker="s", lw=2, label="Distinction (%)")
    for _, r in kuartil.iterrows():
        axes[1].annotate(f"{r['pct_lulus']:.1f}%", (r["kuartil_klik"], r["pct_lulus"]),
                         textcoords="offset points", xytext=(0, 7), ha="center", fontsize=8.5)
    axes[1].set_xticks(kuartil["kuartil_klik"])
    axes[1].set_xticklabels([f"Q{int(q)}" for q in kuartil["kuartil_klik"]])
    axes[1].set_ylim(0, 105)
    axes[1].set_ylabel("Persentase (%)")
    axes[1].set_title("Kelulusan per Kuartil Klik VLE")
    axes[1].legend(loc="upper left")

    skor_melt = skor.melt(
        id_vars=["final_result"], value_vars=["rata_skor", "median_skor"],
        var_name="Statistik", value_name="Skor",
    )
    skor_melt["Statistik"] = skor_melt["Statistik"].replace({"rata_skor": "Rata-rata", "median_skor": "Median"})
    sns.barplot(data=skor_melt, x="final_result", y="Skor", hue="Statistik", ax=axes[2], palette="Set2")
    axes[2].set_ylim(0, 105)
    axes[2].set_title("Skor Tugas per Hasil Akademik")
    axes[2].set_xlabel("")
    axes[2].tick_params(axis="x", rotation=15)
    save_fig(fig, os.path.join(out_dir, "02_aktivitas_vle_dan_skor.png"))

    # 3. Faktor demografi vs tingkat kelulusan
    panels = [
        ("a1_pendidikan", "highest_education", "Pendidikan Terakhir", True),
        ("a1_imd", "imd", "IMD Band (Indeks Kemiskinan)", False),
        ("a1_usia", "age_band", "Kelompok Usia", False),
        ("a1_percobaan", "percobaan_sebelumnya", "Jumlah Percobaan Sebelumnya", False),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 9))
    for ax, (folder, col, title, horizontal) in zip(axes.flat, panels):
        df_panel = read_spark_csv(os.path.join(analysis_root, folder))
        if horizontal:
            df_panel = df_panel.sort_values("pct_lulus", ascending=True)
            bars = ax.barh(df_panel[col].astype(str), df_panel["pct_lulus"], color="#4c72b0")
            ax.bar_label(bars, fmt="%.1f%%", padding=3, fontsize=8.5)
            ax.set_xlim(0, 85)
            ax.set_xlabel("Persentase Lulus (%)")
        else:
            bars = ax.bar(df_panel[col].astype(str), df_panel["pct_lulus"], color="#4c72b0")
            ax.bar_label(bars, fmt="%.1f%%", padding=3, fontsize=8.5)
            ax.set_ylim(0, 80)
            ax.set_ylabel("Persentase Lulus (%)")
            ax.tick_params(axis="x", rotation=25)
        ax.set_title(title)

    fig.suptitle("Tingkat Kelulusan Berdasarkan Karakteristik Demografi", fontsize=14, fontweight="bold")
    save_fig(fig, os.path.join(out_dir, "03_demografi_vs_kelulusan.png"))


def parse_args():
    """Parse argumen CLI."""
    parser = argparse.ArgumentParser(description="Buat grafik hasil evaluasi dan analisis OULAD.")
    parser.add_argument("--snapshot", default=None, help="Path folder snapshot evaluasi.")
    parser.add_argument("--run", default=None, help="Nama folder run evaluasi di dalam snapshot.")
    parser.add_argument("--analysis-dir", default="results/analysis", help="Folder hasil analisis Spark SQL.")
    parser.add_argument("--out-dir", default="results/visualisasi", help="Folder output gambar PNG.")
    return parser.parse_args()


def main():
    args = parse_args()
    snapshot_dir = args.snapshot or find_latest_snapshot("results/evaluasi")
    eval_root = os.path.join(snapshot_dir, "evaluation")
    run_dir = find_target_run(eval_root, args.run)

    eval_out = os.path.join(args.out_dir, "evaluasi")
    analysis_out = os.path.join(args.out_dir, "analisis")

    print(f"Snapshot : {snapshot_dir}")
    print(f"Run      : {os.path.basename(run_dir)}")

    plot_confusion_matrix(run_dir, eval_out)
    plot_per_class_metrics(run_dir, eval_out)
    plot_feature_importance(run_dir, eval_out, top_n=15)
    plot_roc_pr_curves(run_dir, eval_out)
    plot_run_comparison(eval_root, eval_out)
    plot_descriptive_analysis(args.analysis_dir, analysis_out)


if __name__ == "__main__":
    main()
