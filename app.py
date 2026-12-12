import json
import os

import joblib
import pandas as pd
import streamlit as st

import cf_rules as cf

st.set_page_config(page_title="Kualitas Air Tambak Udang", page_icon="🦐", layout="wide")

BASE = os.path.dirname(os.path.abspath(__file__))
WARNA = {"Baik": "🟢", "Sedang": "🟡", "Buruk": "🔴"}


@st.cache_resource
def muat():
    with open(os.path.join(BASE, "meta.json"), encoding="utf-8") as f:
        meta = json.load(f)
    svm = joblib.load(os.path.join(BASE, "model_svm.joblib"))
    knn = joblib.load(os.path.join(BASE, "model_knn.joblib"))
    return meta, svm, knn


try:
    meta, svm, knn = muat()
except FileNotFoundError:
    st.error("Berkas model belum ada. Jalankan `python train.py` dulu, lalu muat ulang halaman ini.")
    st.stop()

TEK = meta["teknologi"]
BM = cf.BAKU_MUTU[TEK]
FITUR = meta["fitur"]

st.title("🦐 Klasifikasi Status Kualitas Air Tambak Udang")
st.caption(
    "Support Vector Machine, K-Nearest Neighbors, dan Certainty Factor · "
    f"Baku mutu: Permen KP No. 75/PERMEN-KP/2016 Tabel 2, tingkat teknologi **{TEK.replace('_', ' ')}**"
)

tab1, tab2, tab3, tab4 = st.tabs(["Klasifikasi", "Baku mutu & aturan CF", "Evaluasi model", "Catatan & keterbatasan"])

# ---------------------------------------------------------------- TAB 1
with tab1:
    st.subheader("Masukkan hasil pengukuran")
    kolom = st.columns(3)
    nilai = {}
    for i, p in enumerate(FITUR):
        st_p = meta["statistik"][p]
        satuan = cf.SATUAN.get(p, "")
        lo = min(st_p["min"], 0.0)
        hi = max(st_p["max"] * 1.5, st_p["max"] + 1)
        langkah = 0.01 if st_p["max"] <= 5 else 0.1
        nilai[p] = kolom[i % 3].number_input(
            f"{cf.NAMA.get(p, p)} ({satuan})" if satuan else cf.NAMA.get(p, p),
            min_value=float(lo), max_value=float(hi), value=float(round(st_p["median"], 3)),
            step=langkah, format="%.3f", key=f"in_{p}",
        )

    if st.button("Klasifikasikan", type="primary"):
        x = pd.DataFrame([nilai])[FITUR]
        gagal = cf.gagal_matrix(x, TEK)
        lab_aturan = cf.label_aturan(gagal).iloc[0]
        skor = float(cf.cf_skor(gagal).iloc[0])
        lab_cf = cf.label_cf(pd.Series([skor])).iloc[0]
        lab_svm = svm.predict(x)[0]
        lab_knn = knn.predict(x)[0]

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Aturan baku mutu", f"{WARNA[lab_aturan]} {lab_aturan}")
        c2.metric("SVM", f"{WARNA[lab_svm]} {lab_svm}")
        c3.metric("KNN", f"{WARNA[lab_knn]} {lab_knn}")
        c4.metric("Certainty Factor", f"{WARNA[lab_cf]} {lab_cf}", f"CF = {skor:.2f}", delta_color="off")

        if len({lab_aturan, lab_svm, lab_knn, lab_cf}) > 1:
            st.info("Metode memberi hasil berbeda. Itu wajar: SVM dan KNN mengaproksimasi aturan dari data, "
                    "sedangkan CF memakai bobot pakar yang berbeda dari aturan hitung pelanggaran.")

        st.markdown("#### Pemeriksaan per parameter")
        baris = []
        for p in gagal.columns:
            lo, hi = BM[p]
            baris.append({
                "Parameter": cf.NAMA.get(p, p), "Nilai": nilai[p], "Satuan": cf.SATUAN.get(p, ""),
                "Baku mutu": cf.teks_batas(lo, hi),
                "Status": "❌ Melanggar" if gagal[p].iloc[0] else "✅ Memenuhi",
                "CF pakar": cf.CF_PAKAR[p],
            })
        st.dataframe(pd.DataFrame(baris), hide_index=True)

        terpicu = [p for p in gagal.columns if gagal[p].iloc[0]]
        st.markdown("#### Aturan CF yang terpicu")
        if not terpicu:
            st.success("Tidak ada aturan yang terpicu: semua parameter yang dinilai memenuhi baku mutu.")
        else:
            c = 0.0
            for p in terpicu:
                lo, hi = BM[p]
                baru = c + cf.CF_PAKAR[p] * (1 - c)
                st.write(f"- **IF** {cf.NAMA.get(p, p)} tidak memenuhi baku mutu ({cf.teks_batas(lo, hi)}) **THEN** kualitas buruk "
                         f"(CF pakar {cf.CF_PAKAR[p]}) → CF gabungan {c:.2f} → **{baru:.2f}**")
                c = baru

        tdk = [p for p in FITUR if p not in BM]
        if tdk:
            st.caption("Parameter berikut dipakai model tetapi tidak punya baku mutu pada tingkat teknologi ini: "
                       + ", ".join(cf.NAMA.get(p, p) for p in tdk))

# ---------------------------------------------------------------- TAB 2
with tab2:
    st.subheader("Baku mutu yang dipakai")
    st.write(f"Permen KP No. 75/PERMEN-KP/2016, Lampiran Tabel 2 (Parameter Kualitas Air Pemeliharaan), "
             f"kolom teknologi **{TEK.replace('_', ' ')}**.")
    st.dataframe(pd.DataFrame([{
        "Parameter": cf.NAMA.get(p, p), "Satuan": cf.SATUAN.get(p, ""),
        "Baku mutu": cf.teks_batas(*BM[p]), "CF pakar": cf.CF_PAKAR[p],
        "Parameter kritis": "Ya" if p in cf.KRITIS else "",
    } for p in BM]), hide_index=True)
    st.markdown(
        "**Aturan label (metodologi peneliti, bukan bunyi regulasi):** Baik bila semua parameter memenuhi; "
        "Buruk bila ≥ 3 parameter melanggar, atau parameter kritis (DO, amonia, nitrit) melanggar bersama "
        "sedikitnya satu parameter lain; Sedang untuk sisanya.\n\n"
        "**Certainty Factor:** CF gabungan = CF1 + CF2 × (1 − CF1). Baik bila CF < 0,3; Sedang bila 0,3 ≤ CF < 0,7; "
        "Buruk bila CF ≥ 0,7."
    )

# ---------------------------------------------------------------- TAB 3
with tab3:
    st.subheader("Evaluasi model")
    st.write(f"Validasi silang {meta['k_fold']}-fold pada {meta['n_data']} data. Distribusi label: "
             + ", ".join(f"{k} = {v}" for k, v in meta["distribusi_label"].items()))
    ringkas = pd.DataFrame([{"Model": n, "Akurasi": m["akurasi"], "F1 makro": m["f1_makro"]}
                            for n, m in meta["metrik"].items()])
    st.dataframe(ringkas.style.format({"Akurasi": "{:.3f}", "F1 makro": "{:.3f}"}),
                 hide_index=True)
    st.write(f"Kesesuaian label CF dengan label aturan: **{meta['kesesuaian_cf_vs_aturan'] * 100:.1f}%**")
    for n, m in meta["metrik"].items():
        st.markdown(f"**Confusion matrix {n}** (baris = label aturan, kolom = prediksi)")
        st.dataframe(pd.DataFrame(m["confusion"], index=[f"Aktual {k}" for k in meta["kelas"]],
                                  columns=[f"Pred {k}" for k in meta["kelas"]]))

# ---------------------------------------------------------------- TAB 4
with tab4:
    st.subheader("Catatan & keterbatasan")
    st.markdown(
        "- **Label diturunkan dari aturan baku mutu.** SVM dan KNN dilatih meniru aturan itu, jadi akurasi tinggi "
        "menunjukkan model mampu mereproduksi klasifikasi berbasis regulasi, bukan membuktikan kondisi lapangan.\n"
        "- **Tiga kelas (Baik/Sedang/Buruk) adalah rancangan peneliti.** Regulasi hanya mengenal memenuhi atau tidak.\n"
        "- **Nilai CF pakar adalah penilaian peneliti** berdasarkan urutan bahaya dari literatur, bukan angka dari regulasi.\n"
        "- **Baku mutu bersifat pencegahan.** Melanggar baku mutu belum tentu berarti udang mati.\n"
        "- Hasil aplikasi ini adalah alat bantu belajar, bukan pengganti uji laboratorium atau keputusan teknisi tambak."
    )
