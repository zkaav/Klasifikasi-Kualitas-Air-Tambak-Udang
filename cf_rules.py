"""Baku mutu, aturan relabel, dan Certainty Factor.
Sumber baku mutu: Permen KP No. 75/PERMEN-KP/2016, Lampiran Tabel 2 (Parameter Kualitas Air Pemeliharaan).
Dipakai bersama oleh train.py dan app.py supaya aturan di demo = aturan di laporan.
"""
import numpy as np
import pandas as pd

# (min, max); None = tidak dibatasi. Tanda < dan > pada regulasi dibaca sebagai batas (<=, >=).
BAKU_MUTU = {
    "sederhana": {"suhu": (28, 32), "salinitas": (5, 40), "ph": (7.5, 8.5), "do": (3.0, None),
                  "alkalinitas": (100, 250), "bahan_organik": (None, 55), "amonia": (None, 0.01),
                  "nitrit": (None, 0.01), "nitrat": (None, 0.5), "fosfat": (0.1, None), "kecerahan": (30, 45)},
    "semi_intensif": {"suhu": (28, 31.5), "salinitas": (10, 35), "ph": (7.5, 8.5), "do": (3.0, None),
                      "alkalinitas": (100, 150), "bahan_organik": (None, 90), "amonia": (None, 0.1),
                      "nitrit": (None, 1), "fosfat": (0.1, None), "kecerahan": (20, 45)},
    "intensif": {"suhu": (27, None), "salinitas": (26, 32), "ph": (7.5, 8.5), "do": (4.0, None),
                 "alkalinitas": (100, 150), "bahan_organik": (None, 90), "amonia": (None, 0.1),
                 "nitrit": (None, 1), "fosfat": (0.1, 5), "kecerahan": (30, 50)},
    "super_intensif": {"suhu": (29, 32), "salinitas": (26, 32), "ph": (7.5, 8.5), "do": (4.0, None),
                       "alkalinitas": (100, 150), "bahan_organik": (None, 90), "amonia": (None, 0.05),
                       "nitrit": (None, 1), "nitrat": (None, 0.5), "fosfat": (None, 0.01), "kecerahan": (30, 50)},
}

# Penilaian peneliti berdasarkan urutan bahaya terhadap udang (bukan angka dari regulasi).
CF_PAKAR = {"do": 0.8, "amonia": 0.8, "nitrit": 0.6, "ph": 0.5, "suhu": 0.5, "salinitas": 0.4,
            "bahan_organik": 0.4, "alkalinitas": 0.3, "kecerahan": 0.3, "nitrat": 0.3, "fosfat": 0.3}
KRITIS = {"do", "amonia", "nitrit"}

NAMA = {"suhu": "Suhu", "salinitas": "Salinitas", "ph": "pH", "do": "Oksigen terlarut (DO)",
        "alkalinitas": "Alkalinitas", "bahan_organik": "Bahan organik", "amonia": "Amonia",
        "nitrit": "Nitrit", "nitrat": "Nitrat", "fosfat": "Fosfat", "kecerahan": "Kecerahan"}
SATUAN = {"suhu": "°C", "salinitas": "g/L", "ph": "", "do": "mg/L", "alkalinitas": "mg/L",
          "bahan_organik": "mg/L", "amonia": "mg/L", "nitrit": "mg/L", "nitrat": "mg/L",
          "fosfat": "mg/L", "kecerahan": "cm"}
KELAS = ["Baik", "Sedang", "Buruk"]


def teks_batas(lo, hi):
    if lo is not None and hi is not None:
        return f"{lo} – {hi}"
    if lo is not None:
        return f"≥ {lo}"
    return f"≤ {hi}"


def gagal_matrix(df_std, teknologi):
    """DataFrame bool: True = parameter MELANGGAR baku mutu. Kolom df_std memakai nama standar."""
    bm = BAKU_MUTU[teknologi]
    out = {}
    for p in bm:
        if p not in df_std.columns:
            continue
        lo, hi = bm[p]
        x = df_std[p]
        ok = pd.Series(True, index=x.index)
        if lo is not None:
            ok &= x >= lo
        if hi is not None:
            ok &= x <= hi
        out[p] = ~ok
    return pd.DataFrame(out, index=df_std.index)


def label_aturan(gagal):
    """Baik: 0 pelanggaran | Buruk: >=3 pelanggaran, atau parameter kritis melanggar bersama >=1 lainnya | Sedang: sisanya."""
    n = gagal.sum(axis=1)
    kol = [p for p in gagal.columns if p in KRITIS]
    kritis = gagal[kol].any(axis=1) if kol else pd.Series(False, index=gagal.index)
    return pd.Series(np.where((n >= 3) | (kritis & (n >= 2)), "Buruk", np.where(n == 0, "Baik", "Sedang")),
                     index=gagal.index)


def cf_skor(gagal, cf_pakar=None):
    """CF gabungan: CFc = CF1 + CF2 * (1 - CF1). CF pengguna = 1 (pengukuran langsung)."""
    cf_pakar = cf_pakar or CF_PAKAR
    skor = np.zeros(len(gagal))
    for p in gagal.columns:
        g = gagal[p].to_numpy()
        skor = np.where(g, skor + cf_pakar[p] * (1 - skor), skor)
    return pd.Series(skor, index=gagal.index)


def label_cf(skor):
    return pd.Series(np.where(skor >= 0.7, "Buruk", np.where(skor >= 0.3, "Sedang", "Baik")), index=skor.index)
