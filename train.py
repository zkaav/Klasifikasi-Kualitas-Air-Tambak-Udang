"""Latih SVM & KNN, simpan model + metadata untuk aplikasi Streamlit.
Jalankan:  python train.py
Hasil: model_svm.joblib, model_knn.joblib, meta.json, data/data_relabel.csv
"""
import json
import re
import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

import cf_rules as cf

FILE = "data/data.xlsx"
TEKNOLOGI = "semi_intensif"   # sederhana | semi_intensif | intensif | super_intensif

POLA = {
    "suhu": r"temp|suhu", "salinitas": r"salin", "ph": r"(^|[^a-z])ph([^a-z]|$)",
    "do": r"dissolved|oxygen|(^|[^a-z])do([^a-z]|$)", "alkalinitas": r"alkal",
    "bahan_organik": r"(^|[^a-z])tom([^a-z]|$)|organic", "amonia": r"ammon|amon|nh3|nh4",
    "nitrit": r"nitrit|no2", "nitrat": r"nitrat|no3", "fosfat": r"phosph|fosfat|po4",
    "kecerahan": r"secchi|kecerahan|transparen",   # turbidity BUKAN kecerahan
}

df = pd.read_excel(FILE)
print("Kolom:", list(df.columns))
COLUMN_MAP = {}
for std, pat in POLA.items():
    for c in df.columns:
        if re.search(pat, str(c).lower()) and pd.api.types.is_numeric_dtype(df[c]):
            COLUMN_MAP[std] = c
            break
# Kalau tebakan salah, timpa manual, misalnya: COLUMN_MAP["do"] = "Dissolved Oxygen (mg/L)"
print("Pemetaan:", COLUMN_MAP)

X = pd.DataFrame({std: df[col] for std, col in COLUMN_MAP.items()}).dropna().reset_index(drop=True)
print("Baris terpakai:", len(X), "dari", len(df))

gagal = cf.gagal_matrix(X, TEKNOLOGI)
y = cf.label_aturan(gagal)
print("Distribusi label:\n", y.value_counts().to_string())
print("Parameter bernilai baku mutu:", list(gagal.columns))

k = int(min(5, y.value_counts().min()))
if k < 2:
    raise SystemExit("Ada kelas dengan <2 data. Ganti tingkat teknologi atau tinjau aturan label.")
cv = StratifiedKFold(n_splits=k, shuffle=True, random_state=42)

modelmod = {
    "SVM (RBF)": ("model_svm.joblib", make_pipeline(StandardScaler(), SVC(kernel="rbf", C=1.0, class_weight="balanced"))),
    "KNN (k=5)": ("model_knn.joblib", make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=5))),
}
metrik = {}
for nama, (berkas, m) in modelmod.items():
    pred = cross_val_predict(m, X, y, cv=cv)
    metrik[nama] = {
        "akurasi": float(accuracy_score(y, pred)),
        "f1_makro": float(f1_score(y, pred, average="macro")),
        "laporan": classification_report(y, pred, output_dict=True, zero_division=0),
        "confusion": confusion_matrix(y, pred, labels=cf.KELAS).tolist(),
    }
    print(f"{nama}: akurasi {metrik[nama]['akurasi']:.4f}, F1 makro {metrik[nama]['f1_makro']:.4f}")
    m.fit(X, y)
    joblib.dump(m, berkas)

skor = cf.cf_skor(gagal)
meta = {
    "teknologi": TEKNOLOGI,
    "fitur": list(X.columns),
    "statistik": {c: {"min": float(X[c].min()), "max": float(X[c].max()), "median": float(X[c].median())} for c in X.columns},
    "distribusi_label": y.value_counts().to_dict(),
    "kesesuaian_cf_vs_aturan": float((cf.label_cf(skor) == y).mean()),
    "n_data": int(len(X)), "k_fold": k, "kelas": cf.KELAS, "metrik": metrik,
}
json.dump(meta, open("meta.json", "w"), indent=2, ensure_ascii=False)
out = X.copy(); out["label_aturan"] = y; out["cf_buruk"] = skor
out.to_csv("data/data_relabel.csv", index=False)
print("Selesai: model_svm.joblib, model_knn.joblib, meta.json, data/data_relabel.csv")
