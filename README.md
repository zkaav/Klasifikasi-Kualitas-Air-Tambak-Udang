# Klasifikasi Status Kualitas Air Tambak Udang

Klasifikasi status kualitas air (Baik / Sedang / Buruk) menggunakan **SVM**, **KNN**, dan **Certainty Factor**.
Baku mutu: Permen KP No. 75/PERMEN-KP/2016, Lampiran Tabel 2 (Parameter Kualitas Air Pemeliharaan).

## Struktur
| Berkas | Fungsi |
|---|---|
| `cf_rules.py` | Baku mutu, aturan label, dan perhitungan Certainty Factor |
| `train.py` | Relabel data, validasi silang, latih dan simpan model |
| `app.py` | Antarmuka Streamlit |
| `requirements.txt` | Dependensi |

## Cara menjalankan
1. Taruh dataset di `data/data.xlsx`.
2. `pip install -r requirements.txt`
3. Atur `TEKNOLOGI` di `train.py`, cek hasil pemetaan kolom yang dicetak, lalu `python train.py`.
   Ini menghasilkan `model_svm.joblib`, `model_knn.joblib`, `meta.json`, dan `data/data_relabel.csv`.
4. `streamlit run app.py`

## Deploy (Streamlit Community Cloud)
Push seluruh berkas, termasuk `*.joblib` dan `meta.json`, ke GitHub, lalu deploy `app.py` dari repositori.
Aplikasi tidak membaca dataset saat berjalan, jadi `data/` tidak wajib ikut di-push.
**Samakan versi scikit-learn** di `requirements.txt` dengan versi yang dipakai melatih model
(`pip show scikit-learn`), misalnya `scikit-learn==1.x.y`, supaya model bisa dimuat.

## Catatan metodologi
- Label diturunkan dari aturan baku mutu; model meniru aturan itu. Akurasi menunjukkan kemampuan mereproduksi
  klasifikasi berbasis regulasi, bukan kondisi lapangan.
- Aturan tiga kelas dan nilai CF pakar adalah rancangan peneliti, bukan bunyi regulasi.
- Dataset: cantumkan sumber dan lisensinya. Periksa lisensi sebelum menyertakan data di repositori publik.

## Pernyataan penggunaan AI
Cantumkan bagian ini sesuai panduan tugas (alat, tujuan, dan bagian yang Anda verifikasi sendiri).
