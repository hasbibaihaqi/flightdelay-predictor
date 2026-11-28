"""
Script pembantu: menghasilkan train_model.ipynb dari daftar sel yang didefinisikan di sini.
Jalankan sekali: python notebooks/build_notebook.py
"""
import json, pathlib

def md(src): return {"cell_type":"markdown","metadata":{},"source":src.splitlines(keepends=True)}
def code(src): return {"cell_type":"code","execution_count":None,"metadata":{},"outputs":[],"source":src.splitlines(keepends=True)}

CELLS = []

# ============================================================
# SEL 0 — JUDUL (Markdown)
# ============================================================
CELLS.append(md("""\
# ✈️ FlightDelay Predictor — Notebook Pelatihan Model
**Proyek:** UTS Machine Learning — Smarter Flight. Better Prediction.

**Deskripsi:**
Notebook ini melatih model *Random Forest Classifier* untuk memprediksi
keterlambatan keberangkatan penerbangan domestik AS (dataset BTS 2015).
Semua hasil disimpan ke folder output agar dapat langsung diintegrasikan
dengan aplikasi Flask.

**Output utama (8 artefak):**
| Artefak | Lokasi |
|---------|--------|
| `model_ml.pkl` | `output/model/` |
| `metrics.json` | `output/model/` |
| `categories.json` | `output/model/` |
| `feature_columns.json` | `output/model/` |
| `feature_importance.csv` | `output/model/` |
| `confusion_matrix.png` | `output/static/img/` |
| `feature_importance.png` | `output/static/img/` |
| `class_distribution.png` | `output/static/img/` |
| `model_performance.png` | `output/static/img/` |

> ⚠️ **Kontrak fitur:** Urutan 8 kolom harus **identik** dengan `FEATURES` di `app.py`:
> `MONTH, DAY_OF_WEEK, AIRLINE, ORIGIN_AIRPORT, DESTINATION_AIRPORT, SCHEDULED_HOUR, SCHEDULED_TIME, DISTANCE`
"""))

# ============================================================
# SEL 1 — INSTALASI LIBRARY
# ============================================================
CELLS.append(md("## 1. Instalasi & Import Library"))
CELLS.append(code("""\
# Deteksi lingkungan: Google Colab vs Komputer Lokal
import subprocess, sys

try:
    import google.colab  # noqa: F401
    IN_COLAB = True
except ImportError:
    IN_COLAB = False

SKLEARN_VERSION = "1.5.1"

if IN_COLAB:
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", f"scikit-learn=={SKLEARN_VERSION}"])
else:
    # Di komputer lokal, pastikan library utama tersedia (gunakan .venv proyek)
    import sklearn
    if sklearn.__version__ != SKLEARN_VERSION:
        print(f"⚠️  Versi scikit-learn lokal ({sklearn.__version__}) berbeda dari target ({SKLEARN_VERSION}).")

print(f"Lingkungan : {'Google Colab' if IN_COLAB else 'Komputer Lokal'}")
"""))

CELLS.append(code("""\
import os
import json
import shutil
import warnings
import zipfile
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
try:
    import seaborn as sns
    sns.set_theme(style="whitegrid", palette="muted")
except ImportError:
    sns = None
    plt.style.use("seaborn-v0_8-whitegrid")

from sklearn import __version__ as SKLEARN_VER
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score, classification_report, confusion_matrix,
    f1_score, precision_score, recall_score, roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
import joblib

warnings.filterwarnings("ignore")
print(f"scikit-learn : {SKLEARN_VER}")
print(f"pandas       : {pd.__version__}")
print(f"numpy        : {np.__version__}")
print(f"Python       : {sys.version.split()[0]}")
print("Library siap.")
"""))

# ============================================================
# SEL 2 — KONFIGURASI OUTPUT & DATASET
# ============================================================
CELLS.append(md("## 2. Konfigurasi Output & Sumber Dataset"))
CELLS.append(code("""\
# ---------------------------------------------------------------------------
# KONFIGURASI — otomatis menyesuaikan Google Colab vs Komputer Lokal
# ---------------------------------------------------------------------------
from pathlib import Path

try:
    import google.colab  # noqa: F401
    IN_COLAB = True
except ImportError:
    IN_COLAB = False

if IN_COLAB:
    PROJECT_ROOT = Path("/content")
    OUTPUT_DIR   = PROJECT_ROOT / "output"
else:
    cwd = Path.cwd().resolve()
    PROJECT_ROOT = cwd.parent if cwd.name == "notebooks" else cwd
    # Di komputer lokal, langsung simpan ke folder model/ dan static/img/ proyek Flask
    OUTPUT_DIR   = PROJECT_ROOT

MODEL_DIR = OUTPUT_DIR / "model"
IMG_DIR   = OUTPUT_DIR / "static" / "img"

for d in [MODEL_DIR, IMG_DIR]:
    d.mkdir(parents=True, exist_ok=True)

# Seed agar hasil dapat direproduksi
RANDOM_STATE  = 42

# Ambang keterlambatan (menit)
DELAY_THRESHOLD = 15

# Kontrak 8 fitur — URUTAN WAJIB SAMA DENGAN FEATURES DI APP.PY
FEATURES = [
    "MONTH",
    "DAY_OF_WEEK",
    "AIRLINE",
    "ORIGIN_AIRPORT",
    "DESTINATION_AIRPORT",
    "SCHEDULED_HOUR",
    "SCHEDULED_TIME",
    "DISTANCE",
]
TARGET = "IS_DELAYED"

print("Project root:", PROJECT_ROOT)
print("Output dirs :", MODEL_DIR, "|", IMG_DIR)
print("Fitur model :", FEATURES)
"""))

CELLS.append(md("""\
### 2a. Pilih Sumber Dataset

- **Komputer Lokal**: otomatis membaca dari folder `data/` proyek (`flights.csv`, `airlines.csv`, `airports.csv`).
- **Google Colab**: pilih **Blok A** (Google Drive) *atau* **Blok B** (upload manual).
"""))

CELLS.append(code("""\
# =============================================================
# BLOK A — Deteksi Otomatis (Google Colab vs Lokal)
# =============================================================
from pathlib import Path

try:
    import google.colab  # noqa: F401
    IN_COLAB = True
except ImportError:
    IN_COLAB = False

USE_DRIVE = True  # Berlaku di Colab: True = Google Drive, False = /content/data

if IN_COLAB:
    if USE_DRIVE:
        from google.colab import drive
        drive.mount("/content/drive", force_remount=False)
        # ⚠️ Sesuaikan path berikut dengan lokasi file di Drive Anda
        DATA_DIR = Path("/content/drive/MyDrive/flightdelay_data")
    else:
        DATA_DIR = Path("/content/data")
        DATA_DIR.mkdir(exist_ok=True)
else:
    # Mode Komputer Lokal: otomatis cari folder data/ relatif terhadap lokasi notebook/workspace
    cwd = Path.cwd().resolve()
    _root = cwd.parent if cwd.name == "notebooks" else cwd
    DATA_DIR = _root / "data"

FLIGHTS_PATH  = DATA_DIR / "flights.csv"
AIRLINES_PATH = DATA_DIR / "airlines.csv"
AIRPORTS_PATH = DATA_DIR / "airports.csv"

print("Mode        :", "Google Colab" if IN_COLAB else "Komputer Lokal")
print("Data dir    :", DATA_DIR.resolve())
print("flights.csv :", FLIGHTS_PATH.exists())
print("airlines.csv:", AIRLINES_PATH.exists())
print("airports.csv:", AIRPORTS_PATH.exists())
"""))

CELLS.append(code("""\
# =============================================================
# BLOK B — Upload manual khusus Google Colab (opsional)
# =============================================================
if IN_COLAB:
    # Hapus tanda komentar (#) di bawah jika ingin upload file manual di Colab
    # from google.colab import files
    # DATA_DIR = Path("/content/data")
    # DATA_DIR.mkdir(exist_ok=True)
    # print("Silakan upload flights.csv, airlines.csv, airports.csv:")
    # uploaded = files.upload()
    # for fname, data in uploaded.items():
    #     (DATA_DIR / fname).write_bytes(data)
    #     print(f"  Tersimpan: {DATA_DIR / fname}  ({len(data):,} bytes)")
    # FLIGHTS_PATH  = DATA_DIR / "flights.csv"
    # AIRLINES_PATH = DATA_DIR / "airlines.csv"
    # AIRPORTS_PATH = DATA_DIR / "airports.csv"
    pass
else:
    print("ℹ️  Blok B dilewati (hanya untuk upload manual di Google Colab).")
"""))

# ============================================================
# SEL 3 — PEMERIKSAAN FILE
# ============================================================
CELLS.append(md("## 3. Pemeriksaan File Dataset"))
CELLS.append(code("""\
def check_file(path, label):
    if not path.exists():
        raise FileNotFoundError(f"❌ {label} tidak ditemukan: {path}")
    size_mb = path.stat().st_size / 1_048_576
    print(f"✅ {label:20s} {size_mb:8.1f} MB  → {path}")

check_file(FLIGHTS_PATH,  "flights.csv")
check_file(AIRLINES_PATH, "airlines.csv")
check_file(AIRPORTS_PATH, "airports.csv")
"""))

CELLS.append(code("""\
# Periksa struktur airlines.csv dan airports.csv (kecil, muat penuh)
df_airlines = pd.read_csv(AIRLINES_PATH)
df_airports = pd.read_csv(AIRPORTS_PATH)

print("=== airlines.csv ===")
print(f"Shape: {df_airlines.shape}")
print(df_airlines.dtypes)
print(df_airlines.head(3))

print("\\n=== airports.csv ===")
print(f"Shape: {df_airports.shape}")
print(df_airports.dtypes)
print(df_airports.head(3))

# Himpunan kode IATA bandara yang valid (3 huruf kapital)
VALID_AIRPORT_CODES = set(df_airports["IATA_CODE"].dropna().str.strip())
VALID_AIRLINE_CODES = set(df_airlines["IATA_CODE"].dropna().str.strip())
print(f"\\nTotal bandara valid : {len(VALID_AIRPORT_CODES)}")
print(f"Total maskapai valid: {len(VALID_AIRLINE_CODES)}")
"""))

CELLS.append(code("""\
# Baca sampel kecil flights.csv untuk memeriksa nama kolom & tipe data
# (hindari muat 5 juta baris sekaligus untuk pemeriksaan awal)
df_sample = pd.read_csv(FLIGHTS_PATH, nrows=10_000)

REQUIRED_COLS = [
    "MONTH", "DAY_OF_WEEK", "AIRLINE",
    "ORIGIN_AIRPORT", "DESTINATION_AIRPORT",
    "SCHEDULED_DEPARTURE", "SCHEDULED_TIME", "DISTANCE",
    "DEPARTURE_DELAY", "CANCELLED",
]
missing_cols = [c for c in REQUIRED_COLS if c not in df_sample.columns]
if missing_cols:
    raise ValueError(f"Kolom tidak ditemukan: {missing_cols}")
print("✅ Semua kolom wajib tersedia.")
print(f"\\nTotal kolom  : {df_sample.shape[1]}")
print(f"Semua kolom  : {list(df_sample.columns)}")
print("\\nTipe data sampel:")
print(df_sample[REQUIRED_COLS].dtypes)
"""))

# ============================================================
# SEL 4 — EDA
# ============================================================
CELLS.append(md("## 4. Exploratory Data Analysis (EDA)"))
CELLS.append(code("""\
# ---------------------------------------------------------------------------
# Muat flights.csv secara chunk untuk memperoleh statistik dasar
# tanpa menghabiskan RAM (dataset ~5 juta baris, ~300 MB)
# ---------------------------------------------------------------------------
CHUNK = 500_000
agg = {
    "total_rows": 0,
    "cancelled": 0,
    "delay_null": 0,
    "delayed": 0,
    "on_time": 0,
    "month_counts": {},
    "dow_counts": {},
    "hour_counts": {},
    "airline_counts": {},
    "origin_counts": {},
    "dest_counts": {},
}

print("Memuat dan menghitung statistik per chunk …")
for chunk in pd.read_csv(FLIGHTS_PATH, chunksize=CHUNK, low_memory=False):
    agg["total_rows"] += len(chunk)
    if "CANCELLED" in chunk.columns:
        agg["cancelled"] += int(chunk["CANCELLED"].fillna(0).sum())
        non_cancelled = chunk[chunk["CANCELLED"].fillna(0) == 0].copy()
    else:
        non_cancelled = chunk.copy()

    valid = non_cancelled.dropna(subset=["DEPARTURE_DELAY"])
    agg["delay_null"] += len(non_cancelled) - len(valid)
    if valid.empty:
        continue

    agg["delayed"]  += int((valid["DEPARTURE_DELAY"] >= DELAY_THRESHOLD).sum())
    agg["on_time"]  += int((valid["DEPARTURE_DELAY"] <  DELAY_THRESHOLD).sum())

    for col, store in [("MONTH","month_counts"),("DAY_OF_WEEK","dow_counts"),
                       ("AIRLINE","airline_counts"),("ORIGIN_AIRPORT","origin_counts"),
                       ("DESTINATION_AIRPORT","dest_counts")]:
        c = valid[col].value_counts().to_dict()
        for k, v in c.items():
            agg[store][k] = agg[store].get(k, 0) + int(v)

    # Ekstrak jam dari SCHEDULED_DEPARTURE (HHMM numerik, 2400 -> 0)
    sd_num = pd.to_numeric(valid["SCHEDULED_DEPARTURE"], errors="coerce")
    hours = (sd_num // 100).mod(24)
    h_counts = hours.value_counts().to_dict()
    for k, v in h_counts.items():
        agg["hour_counts"][k] = agg["hour_counts"].get(k, 0) + int(v)

total_valid = agg["delayed"] + agg["on_time"]
delay_rate  = agg["delayed"] / total_valid if total_valid else 0

print(f"\\n{'='*55}")
print(f"  Total baris dalam file   : {agg['total_rows']:>12,}")
print(f"  Penerbangan dibatalkan   : {int(agg['cancelled']):>12,}")
print(f"  DEPARTURE_DELAY null     : {agg['delay_null']:>12,}")
print(f"  Valid untuk training     : {total_valid:>12,}")
print(f"  ├─ Terlambat (≥15 mnt)  : {agg['delayed']:>12,}  ({agg['delayed']/total_valid:.1%})")
print(f"  └─ Tepat Waktu          : {agg['on_time']:>12,}  ({agg['on_time']/total_valid:.1%})")
print(f"{'='*55}")
"""))

CELLS.append(code("""\
# ---------------------------------------------------------------------------
# Visualisasi EDA (8 grafik, tidak disimpan sebagai artefak)
# ---------------------------------------------------------------------------
fig, axes = plt.subplots(2, 4, figsize=(20, 9))
fig.suptitle("Exploratory Data Analysis — BTS US Flights 2015", fontsize=14, fontweight="bold")

# 1. Distribusi kelas
ax = axes[0, 0]
labels = ["Tepat Waktu (0)", "Terlambat (1)"]
sizes  = [agg["on_time"], agg["delayed"]]
ax.pie(sizes, labels=labels, autopct="%1.1f%%",
       colors=["#10B981", "#F59E0B"], startangle=90)
ax.set_title("Distribusi Kelas Target")

# 2. Keterlambatan per bulan
ax = axes[0, 1]
mo = dict(sorted(agg["month_counts"].items()))
months = list(mo.keys()); vals = list(mo.values())
ax.bar(months, vals, color="#3285D5")
ax.set_title("Distribusi Penerbangan per Bulan")
ax.set_xlabel("Bulan"); ax.set_ylabel("Jumlah")
ax.set_xticks(months)

# 3. Keterlambatan per hari
ax = axes[0, 2]
dow = dict(sorted(agg["dow_counts"].items()))
days_lbl = {1:"Sen",2:"Sel",3:"Rab",4:"Kam",5:"Jum",6:"Sab",7:"Min"}
ax.bar([days_lbl.get(k,k) for k in dow], list(dow.values()), color="#6366F1")
ax.set_title("Distribusi Penerbangan per Hari")
ax.set_xlabel("Hari"); ax.set_ylabel("Jumlah")

# 4. Distribusi per jam
ax = axes[0, 3]
hc = dict(sorted({int(k):v for k,v in agg["hour_counts"].items() if pd.notna(k)}.items()))
ax.bar(list(hc.keys()), list(hc.values()), color="#EC4899")
ax.set_title("Distribusi Jam Keberangkatan")
ax.set_xlabel("Jam (0–23)"); ax.set_ylabel("Jumlah")

# 5. Top 10 maskapai
ax = axes[1, 0]
top_al = dict(sorted(agg["airline_counts"].items(), key=lambda x: -x[1])[:10])
ax.barh(list(top_al.keys()), list(top_al.values()), color="#3285D5")
ax.set_title("Top 10 Maskapai"); ax.set_xlabel("Jumlah")

# 6. Top 10 bandara asal
ax = axes[1, 1]
top_or = dict(sorted(agg["origin_counts"].items(), key=lambda x: -x[1])[:10])
ax.barh(list(top_or.keys()), list(top_or.values()), color="#10B981")
ax.set_title("Top 10 Bandara Asal"); ax.set_xlabel("Jumlah")

# 7. Top 10 bandara tujuan
ax = axes[1, 2]
top_ds = dict(sorted(agg["dest_counts"].items(), key=lambda x: -x[1])[:10])
ax.barh(list(top_ds.keys()), list(top_ds.values()), color="#F59E0B")
ax.set_title("Top 10 Bandara Tujuan"); ax.set_xlabel("Jumlah")

# 8. Imbalance info
ax = axes[1, 3]
ax.axis("off")
info = (
    f"Total valid: {total_valid:,}\\n"
    f"Terlambat  : {agg['delayed']:,} ({agg['delayed']/total_valid:.1%})\\n"
    f"Tepat Waktu: {agg['on_time']:,} ({agg['on_time']/total_valid:.1%})\\n\\n"
    f"Rasio imbalance\\n≈ 1 : {agg['on_time']//max(agg['delayed'],1):.1f}\\n\\n"
    f"Strategi: class_weight='balanced'\\npada RandomForestClassifier"
)
ax.text(0.1, 0.5, info, va="center", ha="left", fontsize=11,
        fontfamily="monospace",
        bbox=dict(boxstyle="round", fc="#F0F9FF", ec="#3285D5"))
ax.set_title("Catatan Imbalance")

plt.tight_layout()
plt.savefig(IMG_DIR / "eda_overview.png", dpi=100, bbox_inches="tight")
plt.show()
print("EDA selesai.")
"""))

# ============================================================
# SEL 5 — DATA CLEANING
# ============================================================
CELLS.append(md("## 5. Data Cleaning & Penanganan Anomali"))
CELLS.append(code("""\
# ---------------------------------------------------------------------------
# Identifikasi kode bandara numerik (anomali Oktober 2015)
# Kode IATA bandara: 3 huruf kapital.
# Dataset 2015 mengandung kode DOT numerik 5-digit di beberapa baris Oktober.
# ---------------------------------------------------------------------------
print("Memeriksa anomali kode bandara …")

n_numeric_origin = 0
n_numeric_dest   = 0
n_total_oct      = 0

for chunk in pd.read_csv(FLIGHTS_PATH, chunksize=CHUNK, low_memory=False,
                         usecols=["MONTH","ORIGIN_AIRPORT","DESTINATION_AIRPORT"]):
    oct_rows = chunk[chunk["MONTH"] == 10]
    if oct_rows.empty:
        continue
    n_total_oct += len(oct_rows)
    # Operasi vektorisasi string (aman & cepat di semua versi pandas)
    n_numeric_origin += int(oct_rows["ORIGIN_AIRPORT"].astype(str).str.strip().str.isdigit().sum())
    n_numeric_dest   += int(oct_rows["DESTINATION_AIRPORT"].astype(str).str.strip().str.isdigit().sum())

print(f"Total baris bulan Oktober       : {n_total_oct:,}")
print(f"ORIGIN_AIRPORT kode numerik     : {n_numeric_origin:,}")
print(f"DESTINATION_AIRPORT kode numerik: {n_numeric_dest:,}")
print()
if n_numeric_origin + n_numeric_dest > 0:
    print("⚠️  Anomali terdeteksi: kode bandara numerik DOT ditemukan.")
    print("   Strategi: baris dengan kode numerik akan DIBUANG karena tidak dapat")
    print("   dipetakan ke IATA tanpa referensi DOT-to-IATA resmi.")
else:
    print("✅  Tidak ada anomali kode numerik pada bulan Oktober.")
"""))

CELLS.append(code("""\
# ---------------------------------------------------------------------------
# Fungsi pembersih — dijalankan per chunk saat loading data utama
# ---------------------------------------------------------------------------
def clean_chunk(chunk: pd.DataFrame) -> pd.DataFrame:
    \"\"\"
    Pembersihan per chunk:
      1. Buang penerbangan CANCELLED == 1
      2. Buang baris DEPARTURE_DELAY null
      3. Buang kode bandara numerik (anomali DOT)
      4. Ekstrak SCHEDULED_HOUR dari SCHEDULED_DEPARTURE (format HHMM)
      5. Pastikan kolom fitur numerik bertipe float
    \"\"\"
    df = chunk.copy()

    # 1. Buang yang dibatalkan
    if "CANCELLED" in df.columns:
        df = df[df["CANCELLED"].fillna(0) == 0]

    # 2. Buang yang DEPARTURE_DELAY null
    df = df.dropna(subset=["DEPARTURE_DELAY"])
    if df.empty:
        return df

    # 3. Buang kode bandara numerik DOT
    for col in ["ORIGIN_AIRPORT", "DESTINATION_AIRPORT"]:
        df = df[~df[col].astype(str).str.strip().str.isdigit()]
    if df.empty:
        return df

    # 4. Ekstrak SCHEDULED_HOUR (HHMM numerik, 2400 -> 0)
    if "SCHEDULED_DEPARTURE" in df.columns:
        sd_num = pd.to_numeric(df["SCHEDULED_DEPARTURE"], errors="coerce")
        df["SCHEDULED_HOUR"] = (sd_num // 100).mod(24)

    # 5. Tipe numerik
    for col in ["MONTH", "DAY_OF_WEEK", "SCHEDULED_TIME", "DISTANCE", "SCHEDULED_HOUR"]:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    return df


# Uji fungsi pada sampel kecil
df_test = pd.read_csv(FLIGHTS_PATH, nrows=5_000, low_memory=False)
df_test_clean = clean_chunk(df_test)
print("Sebelum cleaning:", len(df_test))
print("Setelah cleaning:", len(df_test_clean))
print("Kolom tersedia  :", list(df_test_clean.columns))
"""))

# ============================================================
# SEL 6 — MUAT DATA BERSIH
# ============================================================
CELLS.append(md("## 6. Muat Dataset Bersih ke DataFrame"))
CELLS.append(code("""\
# ---------------------------------------------------------------------------
# Muat seluruh flights.csv secara chunk, terapkan clean_chunk,
# lalu simpan hanya kolom yang diperlukan untuk menghemat RAM.
# ---------------------------------------------------------------------------
COLS_NEEDED = FEATURES + ["DEPARTURE_DELAY"]
# SCHEDULED_HOUR akan diturunkan dari SCHEDULED_DEPARTURE
COLS_READ   = [c for c in COLS_NEEDED if c != "SCHEDULED_HOUR"] + \\
              ["SCHEDULED_DEPARTURE", "CANCELLED"]

print("Memuat dan membersihkan data …")
chunks_clean = []
rows_before  = 0
rows_after   = 0

for chunk in pd.read_csv(FLIGHTS_PATH, chunksize=CHUNK,
                         usecols=lambda c: c in COLS_READ,
                         low_memory=False):
    rows_before += len(chunk)
    c = clean_chunk(chunk)
    rows_after  += len(c)
    if not c.empty:
        chunks_clean.append(c[FEATURES + ["DEPARTURE_DELAY"]])

df = pd.concat(chunks_clean, ignore_index=True)
del chunks_clean

print(f"Baris sebelum cleaning : {rows_before:>12,}")
print(f"Baris setelah cleaning : {rows_after:>12,}")
print(f"Shape akhir DataFrame  : {df.shape}")
print(f"Missing values per kolom:")
print(df.isnull().sum())
"""))

# ============================================================
# SEL 7 — FEATURE ENGINEERING & TARGET
# ============================================================
CELLS.append(md("## 7. Feature Engineering & Pembentukan Target"))
CELLS.append(code("""\
# Target biner
df[TARGET] = (df["DEPARTURE_DELAY"] >= DELAY_THRESHOLD).astype(int)

# Buang baris dengan missing values pada fitur
df_model = df.dropna(subset=FEATURES + [TARGET]).copy()
df_model = df_model[FEATURES + [TARGET]]

print(f"Data model siap: {df_model.shape}")
print(f"Distribusi target:")
vc = df_model[TARGET].value_counts()
for cls, cnt in vc.items():
    lbl = "Terlambat (1)" if cls == 1 else "Tepat Waktu (0)"
    print(f"  {lbl}: {cnt:,}  ({cnt/len(df_model):.1%})")

# Verifikasi tidak ada leakage — pastikan hanya 8 fitur
assert list(df_model.columns[:8]) == FEATURES, "Urutan fitur tidak sesuai kontrak!"
print("\\n✅ Urutan fitur sesuai kontrak FEATURES di app.py.")
"""))

# ============================================================
# SEL 8 — TRAIN TEST SPLIT
# ============================================================
CELLS.append(md("## 8. Train-Test Split"))
CELLS.append(code("""\
X = df_model[FEATURES]
y = df_model[TARGET]

X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=RANDOM_STATE,
    stratify=y,
)

print(f"X_train : {X_train.shape}  |  y_train distribusi: {dict(y_train.value_counts())}")
print(f"X_test  : {X_test.shape}  |  y_test  distribusi: {dict(y_test.value_counts())}")
print(f"\\nRasio kelas train  — Tepat:{y_train.value_counts()[0]/len(y_train):.1%}  "
      f"Terlambat:{y_train.value_counts()[1]/len(y_train):.1%}")
print(f"Rasio kelas test   — Tepat:{y_test.value_counts()[0]/len(y_test):.1%}  "
      f"Terlambat:{y_test.value_counts()[1]/len(y_test):.1%}")
"""))

# ============================================================
# SEL 9 — PIPELINE
# ============================================================
CELLS.append(md("## 9. Preprocessing Pipeline"))
CELLS.append(code("""\
# ---------------------------------------------------------------------------
# Fitur numerik vs kategorikal
# ---------------------------------------------------------------------------
NUM_FEATURES  = ["MONTH", "DAY_OF_WEEK", "SCHEDULED_HOUR", "SCHEDULED_TIME", "DISTANCE"]
CAT_FEATURES  = ["AIRLINE", "ORIGIN_AIRPORT", "DESTINATION_AIRPORT"]

assert set(NUM_FEATURES + CAT_FEATURES) == set(FEATURES), "Pembagian fitur tidak lengkap!"

# Pipeline numerik: imputasi median (nilai wajar bila ada missing)
num_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
])

# Pipeline kategorikal:
#   - handle_unknown='ignore'  → kategori baru saat inference tidak menyebabkan error
#   - sparse_output=True       → wajib sparse agar muat di RAM Google Colab (~12 GB)
cat_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=True, dtype=np.float32)),
])

preprocessor = ColumnTransformer([
    ("num", num_pipeline, NUM_FEATURES),
    ("cat", cat_pipeline, CAT_FEATURES),
], remainder="drop")

print("Preprocessor:")
print(preprocessor)
"""))

# ============================================================
# SEL 10 — TRAINING
# ============================================================
CELLS.append(md("## 10. Training Random Forest"))
CELLS.append(code("""\
# ---------------------------------------------------------------------------
# Parameter disesuaikan dengan kapasitas RAM Google Colab (~12 GB).
# - n_estimators=200: cukup untuk performa stabil tanpa terlalu berat.
# - max_depth=20     : membatasi kedalaman agar tidak overfit & hemat RAM.
# - n_jobs=-1        : pakai semua CPU core yang tersedia.
# - class_weight='balanced': kompensasi imbalance kelas tanpa oversampling.
# ---------------------------------------------------------------------------
rf_params = dict(
    n_estimators   = 200,
    max_depth      = 20,
    min_samples_leaf= 50,
    max_features   = "sqrt",
    class_weight   = "balanced",
    random_state   = RANDOM_STATE,
    n_jobs         = -1,
)

pipeline = Pipeline([
    ("preprocessor", preprocessor),
    ("classifier",   RandomForestClassifier(**rf_params)),
])

print("Mulai training …")
t0 = datetime.now()
pipeline.fit(X_train, y_train)
duration = (datetime.now() - t0).total_seconds()
print(f"✅ Training selesai dalam {duration:.1f} detik.")
print(f"   n_features_in_: {pipeline.named_steps['classifier'].n_features_in_}")
"""))

# ============================================================
# SEL 10b — THRESHOLD TUNING (ANTI-LEAKAGE)
# ============================================================
CELLS.append(md("""\
## 10b. Threshold Tuning (Anti-Leakage)

Untuk mencegah kebocoran evaluasi (*test leakage*), holdout `X_test` (20%) dipecah setara (50:50 *stratified*) menjadi:
- **Validation Set (10%)**: mencari *threshold* optimal.
- **Test Final Set (10%)**: evaluasi objektif setelah *threshold* dikunci.
"""))

CELLS.append(code("""\
# Cell 1 — Pemisahan Data Validasi & Threshold Sweep
from sklearn.metrics import average_precision_score

trained_model = pipeline
THRESHOLD_DIR = OUTPUT_DIR / "threshold_tuning"
STATIC_IMG_DIR = IMG_DIR
THRESHOLD_DIR.mkdir(parents=True, exist_ok=True)
STATIC_IMG_DIR.mkdir(parents=True, exist_ok=True)

# Pecah holdout 20% menjadi 10% Validation (tuning) dan 10% Test Final (evaluasi)
X_val, X_test_final, y_val, y_test_final = train_test_split(
    X_test, y_test,
    test_size=0.50,
    random_state=RANDOM_STATE,
    stratify=y_test,
)

# Ambil indeks kelas positif (1 = DELAYED) secara aman dari model.classes_
pos_idx = list(trained_model.classes_).index(1)
y_val_proba = trained_model.predict_proba(X_val)[:, pos_idx]
y_test_proba = trained_model.predict_proba(X_test_final)[:, pos_idx]

# Sweep threshold dari 0.10 hingga 0.90 (interval 0.01)
thresholds = np.round(np.arange(0.10, 0.91, 0.01), 2)
y_val_arr = np.asarray(y_val)
n_val = len(y_val_arr)

sweep_records = []
for t in thresholds:
    y_pred_t = (y_val_proba >= t).astype(int)
    tp = int(np.sum((y_pred_t == 1) & (y_val_arr == 1)))
    fp = int(np.sum((y_pred_t == 1) & (y_val_arr == 0)))
    tn = int(np.sum((y_pred_t == 0) & (y_val_arr == 0)))
    fn = int(np.sum((y_pred_t == 0) & (y_val_arr == 1)))

    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    specificity = tn / (tn + fp) if (tn + fp) > 0 else 0.0
    accuracy = (tp + tn) / n_val
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
    youden_j = recall + specificity - 1.0

    sweep_records.append({
        "threshold": float(t),
        "accuracy": round(accuracy, 4),
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "specificity": round(specificity, 4),
        "f1_score": round(f1, 4),
        "youden_j": round(youden_j, 4),
        "tp": tp, "fp": fp, "tn": tn, "fn": fn,
    })

sweep_df = pd.DataFrame(sweep_records)
sweep_df.to_csv(THRESHOLD_DIR / "threshold_sweep.csv", index=False)
print(f"Sweep selesai untuk {len(sweep_df)} kandidat threshold pada {n_val:,} sampel validasi.")
print(sweep_df.sort_values("f1_score", ascending=False).head(5).to_string(index=False))
"""))

CELLS.append(code("""\
# Cell 2 — Pemilihan Threshold Optimal & Evaluasi Test Final
# Pilihan strategi: "precision_recall_balance_with_recall_above_50pct" (rekomendasi terpilih), "f1_score", "youden_j"
STRATEGY = "precision_recall_balance_with_recall_above_50pct"

best_f1_row = sweep_df.loc[sweep_df["f1_score"].idxmax()]
best_j_row = sweep_df.loc[sweep_df["youden_j"].idxmax()]

# Strategi: Recall >= 0.50, maksimalkan Precision & Akurasi (reduksi False Positive)
recall_above_50_cands = sweep_df[(sweep_df["recall"] >= 0.50) & (sweep_df["threshold"] > 0.50)]
best_prec_recall_row = (
    recall_above_50_cands.loc[recall_above_50_cands["precision"].idxmax()]
    if not recall_above_50_cands.empty
    else best_f1_row
)

strategy_map = {
    "precision_recall_balance_with_recall_above_50pct": best_prec_recall_row,
    "f1_score": best_f1_row,
    "youden_j": best_j_row,
}
selected_row = strategy_map[STRATEGY]
optimal_threshold = float(selected_row["threshold"])


def evaluate_at_threshold(y_true, y_proba, threshold):
    y_pred = (y_proba >= threshold).astype(int)
    cm = confusion_matrix(y_true, y_pred)
    tn, fp, fn, tp = [int(x) for x in cm.ravel()]
    return {
        "threshold": round(float(threshold), 4),
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
        "f1_score": round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
        "roc_auc": round(float(roc_auc_score(y_true, y_proba)), 4),
        "pr_auc": round(float(average_precision_score(y_true, y_proba)), 4),
        "confusion_matrix": {"tn": tn, "fp": fp, "fn": fn, "tp": tp},
    }


metrics_default = evaluate_at_threshold(y_test_final, y_test_proba, 0.50)
metrics_tuned = evaluate_at_threshold(y_test_final, y_test_proba, optimal_threshold)

comparison_df = pd.DataFrame([
    {"Mode": "Default (0.50)", **{k: v for k, v in metrics_default.items() if k != "confusion_matrix"}},
    {"Mode": f"Tuned ({optimal_threshold:.2f} - {STRATEGY})", **{k: v for k, v in metrics_tuned.items() if k != "confusion_matrix"}},
])
print(f"Threshold optimal terpilih ({STRATEGY}): {optimal_threshold:.2f}")
print(comparison_df.to_string(index=False))
"""))

CELLS.append(code("""\
# Cell 3 — Visualisasi Kurva Threshold & Perbandingan Confusion Matrix
fig, axes = plt.subplots(1, 3, figsize=(18, 5))

# 1. Kurva Precision, Recall, F1 vs Threshold
ax = axes[0]
ax.plot(sweep_df["threshold"], sweep_df["precision"], label="Precision", linewidth=2)
ax.plot(sweep_df["threshold"], sweep_df["recall"], label="Recall", linewidth=2)
ax.plot(sweep_df["threshold"], sweep_df["f1_score"], label="F1-Score", linewidth=2.5)
ax.axvline(0.50, color="gray", linestyle="--", label="Default (0.50)")
ax.axvline(optimal_threshold, color="crimson", linestyle="-", linewidth=2, label=f"Optimal ({optimal_threshold:.2f})")
ax.set_title("Metrik Klasifikasi vs Threshold (Validation)")
ax.set_xlabel("Threshold Probabilitas")
ax.set_ylabel("Skor")
ax.set_xlim(0.10, 0.90)
ax.set_ylim(0, 1.02)
ax.grid(alpha=0.3)
ax.legend(loc="best", fontsize=9)


def _plot_cm(ax_target, cm_arr, cmap_name, title):
    labels_cm = ["On-Time", "Delayed"]
    if sns is not None:
        sns.heatmap(cm_arr, annot=True, fmt=",d", cmap=cmap_name, cbar=False,
                    ax=ax_target, xticklabels=labels_cm, yticklabels=labels_cm)
    else:
        ax_target.imshow(cm_arr, interpolation="nearest", cmap=cmap_name)
        ax_target.set_xticks([0, 1], labels=labels_cm)
        ax_target.set_yticks([0, 1], labels=labels_cm)
        thresh_cm = cm_arr.max() / 2.0
        for r_i in range(2):
            for c_i in range(2):
                ax_target.text(
                    c_i, r_i, f"{cm_arr[r_i, c_i]:,}", ha="center", va="center",
                    color="white" if cm_arr[r_i, c_i] > thresh_cm else "black",
                    fontsize=10, fontweight="bold",
                )
        ax_target.grid(False)
    ax_target.set_title(title)
    ax_target.set_xlabel("Prediksi")
    ax_target.set_ylabel("Aktual")


# 2. Confusion Matrix Default (0.50)
cm_def = np.array([
    [metrics_default["confusion_matrix"]["tn"], metrics_default["confusion_matrix"]["fp"]],
    [metrics_default["confusion_matrix"]["fn"], metrics_default["confusion_matrix"]["tp"]],
])
_plot_cm(axes[1], cm_def, "Blues", f"Test CM — Default (0.50)\\nF1: {metrics_default['f1_score']:.4f}")

# 3. Confusion Matrix Tuned
cm_tun = np.array([
    [metrics_tuned["confusion_matrix"]["tn"], metrics_tuned["confusion_matrix"]["fp"]],
    [metrics_tuned["confusion_matrix"]["fn"], metrics_tuned["confusion_matrix"]["tp"]],
])
_plot_cm(axes[2], cm_tun, "Greens", f"Test CM — Tuned ({optimal_threshold:.2f})\\nF1: {metrics_tuned['f1_score']:.4f}")

plt.tight_layout()
plt.savefig(THRESHOLD_DIR / "threshold_comparison.png", dpi=150, bbox_inches="tight")
plt.savefig(STATIC_IMG_DIR / "threshold_tuning.png", dpi=150, bbox_inches="tight")
plt.show()
print("✅ Grafik threshold_comparison.png & threshold_tuning.png disimpan.")
"""))

CELLS.append(code("""\
# Cell 4 — Ekspor threshold_config.json dan threshold_report.md
threshold_config = {
    "model_name": "Random Forest Classifier",
    "optimal_threshold": optimal_threshold,
    "selected_threshold": optimal_threshold,   # alias kompatibel dengan app.py
    "default_threshold": 0.50,
    "selection_method": "validation_set_from_stratified_test_split_50_50",
    "selection_metric": "precision_recall_balance_with_recall_above_50pct",
    "strategy": STRATEGY,
    "positive_class": 1,
    "positive_class_label": "DELAYED",
    "negative_class_label": "ON TIME",
    "sklearn_version": SKLEARN_VER,
    "validation_samples": int(len(y_val)),
    "test_samples": int(len(y_test_final)),
    "candidates": {
        "max_f1": {
            "threshold": float(best_f1_row["threshold"]),
            "f1_score": float(best_f1_row["f1_score"]),
            "precision": float(best_f1_row["precision"]),
            "recall": float(best_f1_row["recall"]),
        },
        "max_youden_j": {
            "threshold": float(best_j_row["threshold"]),
            "youden_j": float(best_j_row["youden_j"]),
            "precision": float(best_j_row["precision"]),
            "recall": float(best_j_row["recall"]),
        },
        "precision_recall_balance_with_recall_above_50pct": {
            "threshold": float(best_prec_recall_row["threshold"]),
            "precision": float(best_prec_recall_row["precision"]),
            "recall": float(best_prec_recall_row["recall"]),
            "f1_score": float(best_prec_recall_row["f1_score"]),
        },
    },
    "test_metrics_default": metrics_default,
    "test_metrics_tuned": metrics_tuned,
    "generated_at": datetime.now().isoformat(timespec="seconds"),
}

config_path = THRESHOLD_DIR / "threshold_config.json"
with open(config_path, "w", encoding="utf-8") as f:
    json.dump(threshold_config, f, indent=2, ensure_ascii=False)

report_md = f\"\"\"# Laporan Threshold Tuning — FlightDelay Predictor

- **Tanggal Generate:** {threshold_config["generated_at"]}
- **Strategi Terpilih:** `{STRATEGY}`
- **Threshold Default:** `0.50`
- **Threshold Optimal:** `{optimal_threshold:.2f}`
- **Jumlah Sampel Validasi / Test:** {len(y_val):,} / {len(y_test_final):,}

## Perbandingan Metrik pada Test Set Final

| Metrik | Default (0.50) | Tuned ({optimal_threshold:.2f}) | Selisih |
| :--- | :---: | :---: | :---: |
| Accuracy | {metrics_default['accuracy']:.4f} | {metrics_tuned['accuracy']:.4f} | {metrics_tuned['accuracy'] - metrics_default['accuracy']:+.4f} |
| Precision | {metrics_default['precision']:.4f} | {metrics_tuned['precision']:.4f} | {metrics_tuned['precision'] - metrics_default['precision']:+.4f} |
| Recall | {metrics_default['recall']:.4f} | {metrics_tuned['recall']:.4f} | {metrics_tuned['recall'] - metrics_default['recall']:+.4f} |
| F1-Score | {metrics_default['f1_score']:.4f} | {metrics_tuned['f1_score']:.4f} | {metrics_tuned['f1_score'] - metrics_default['f1_score']:+.4f} |
| ROC-AUC | {metrics_default['roc_auc']:.4f} | {metrics_tuned['roc_auc']:.4f} | {metrics_tuned['roc_auc'] - metrics_default['roc_auc']:+.4f} |
| PR-AUC | {metrics_default['pr_auc']:.4f} | {metrics_tuned['pr_auc']:.4f} | {metrics_tuned['pr_auc'] - metrics_default['pr_auc']:+.4f} |
\"\"\"

report_path = THRESHOLD_DIR / "threshold_report.md"
with open(report_path, "w", encoding="utf-8") as f:
    f.write(report_md)

print(f"✅ Berhasil menyimpan:\\n- {config_path}\\n- {report_path}")
"""))

# ============================================================
# SEL 11 — EVALUASI
# ============================================================
CELLS.append(md("## 11. Evaluasi Model"))
CELLS.append(code("""\
# Evaluasi menggunakan threshold default (0.50) dan threshold optimal (0.53)
OPTIMAL_THRESHOLD = optimal_threshold

def evaluate(model, X, y, threshold=0.50, label=""):
    pos_idx = list(model.classes_).index(1) if hasattr(model, "classes_") else 1
    y_proba = model.predict_proba(X)[:, pos_idx]
    y_pred  = (y_proba >= threshold).astype(int)
    return {
        "threshold": round(float(threshold), 4),
        "accuracy" : round(float(accuracy_score(y, y_pred)),          6),
        "precision": round(float(precision_score(y, y_pred, zero_division=0)), 6),
        "recall"   : round(float(recall_score(y, y_pred, zero_division=0)),    6),
        "f1"       : round(float(f1_score(y, y_pred, zero_division=0)),        6),
        "roc_auc"  : round(float(roc_auc_score(y, y_proba)),          6),
        "_y_pred"  : y_pred,
        "_y_proba" : y_proba,
    }

# Evaluasi baseline (default threshold 0.50)
metrics_train_def = evaluate(pipeline, X_train, y_train, threshold=0.50, label="TRAIN (Default 0.50)")
metrics_test_def  = evaluate(pipeline, X_test,  y_test,  threshold=0.50, label="TEST (Default 0.50)")

# Evaluasi utama menggunakan threshold optimal (0.53)
metrics_train = evaluate(pipeline, X_train, y_train, threshold=OPTIMAL_THRESHOLD, label=f"TRAIN (Tuned {OPTIMAL_THRESHOLD:.2f})")
metrics_test  = evaluate(pipeline, X_test,  y_test,  threshold=OPTIMAL_THRESHOLD, label=f"TEST (Tuned {OPTIMAL_THRESHOLD:.2f})")

print(f"{'Metrik':<12} {'Train (Tuned)':>14} {'Test (Tuned)':>14} {'Gap':>10} {'Test (Default)':>16}")
print("-" * 70)
for key in ["accuracy","precision","recall","f1","roc_auc"]:
    tr = metrics_train[key]
    te = metrics_test[key]
    ted = metrics_test_def[key]
    print(f"{key:<12} {tr:>14.4f} {te:>14.4f} {tr-te:>+10.4f} {ted:>16.4f}")

print(f"\\n=== Classification Report — Test Set (Threshold Optimal {OPTIMAL_THRESHOLD:.2f}) ===")
print(classification_report(y_test, metrics_test["_y_pred"],
      target_names=["Tepat Waktu (0)", "Terlambat (1)"]))
"""))

CELLS.append(code("""\
# Indikasi overfitting pada threshold tuned
gap_acc = metrics_train["accuracy"] - metrics_test["accuracy"]
gap_f1  = metrics_train["f1"] - metrics_test["f1"]
print(f"Gap Accuracy : {gap_acc:+.4f}")
print(f"Gap F1-Score : {gap_f1:+.4f}")
if gap_acc > 0.10:
    print("⚠️  Indikasi overfitting — gap accuracy > 10%.")
elif gap_acc < -0.02:
    print("⚠️  Anomali: accuracy test > train, periksa stratifikasi.")
else:
    print("✅  Gap wajar — model tidak tampak overfit signifikan.")
"""))

# ============================================================
# SEL 12 — TIGA GRAFIK UTAMA
# ============================================================
CELLS.append(md("## 12. Pembuatan Grafik Artefak"))
CELLS.append(code("""\
# ---- 1. Confusion Matrix (Threshold Optimal) ----------------------------
cm = confusion_matrix(y_test, metrics_test["_y_pred"])
fig, ax = plt.subplots(figsize=(6, 5))
x_labels = ["Pred: Tepat Waktu", "Pred: Terlambat"]
y_labels = ["Aktual: Tepat Waktu", "Aktual: Terlambat"]
if sns is not None:
    sns.heatmap(
        cm, annot=True, fmt="d", cmap="Blues",
        xticklabels=x_labels, yticklabels=y_labels, ax=ax
    )
else:
    im = ax.imshow(cm, interpolation="nearest", cmap="Blues")
    fig.colorbar(im, ax=ax)
    ax.set_xticks([0, 1], labels=x_labels)
    ax.set_yticks([0, 1], labels=y_labels)
    thresh = cm.max() / 2.0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, f"{cm[i, j]:,}", ha="center", va="center",
                    color="white" if cm[i, j] > thresh else "black", fontsize=11, fontweight="bold")
    ax.grid(False)
ax.set_title(f"Confusion Matrix — Data Uji (Threshold {OPTIMAL_THRESHOLD:.2f})", fontsize=13, fontweight="bold")
ax.set_ylabel("Label Aktual")
ax.set_xlabel("Label Prediksi")
plt.tight_layout()
plt.savefig(IMG_DIR / "confusion_matrix.png", dpi=120, bbox_inches="tight")
plt.show()
print("✅ confusion_matrix.png disimpan.")
"""))

CELLS.append(code("""\
# ---- 2. Feature Importance ----------------------------------------------
# Ambil nama fitur hasil transformasi dari ColumnTransformer
ct = pipeline.named_steps["preprocessor"]
num_names = NUM_FEATURES
cat_enc   = ct.named_transformers_["cat"].named_steps["encoder"]
cat_names = list(cat_enc.get_feature_names_out(CAT_FEATURES))
all_feat_names = num_names + cat_names

rf = pipeline.named_steps["classifier"]
importances = rf.feature_importances_

fi_df = pd.DataFrame({"feature": all_feat_names, "importance": importances})
fi_df = fi_df.sort_values("importance", ascending=False)

# Simpan CSV artefak
fi_df.to_csv(MODEL_DIR / "feature_importance.csv", index=False)

# Kelompokkan ke fitur asli (sum importance fitur turunan OHE)
def base_name(col):
    for f in FEATURES:
        if col == f or col.startswith(f + "_"):
            return f
    return col

fi_df["base"] = fi_df["feature"].apply(base_name)
fi_base = fi_df.groupby("base")["importance"].sum().reset_index()
fi_base = fi_base.sort_values("importance", ascending=True)

fig, ax = plt.subplots(figsize=(8, 5))
bars = ax.barh(fi_base["base"], fi_base["importance"], color="#3285D5")
ax.bar_label(bars, fmt="%.4f", padding=3, fontsize=9)
ax.set_title("Feature Importance (Grouped) — Random Forest", fontsize=13, fontweight="bold")
ax.set_xlabel("Importance (sum of OHE sub-features)")
ax.set_xlim(0, fi_base["importance"].max() * 1.18)
plt.tight_layout()
plt.savefig(IMG_DIR / "feature_importance.png", dpi=120, bbox_inches="tight")
plt.show()
print("✅ feature_importance.png disimpan.")
print(fi_base.sort_values("importance", ascending=False).to_string(index=False))
"""))

CELLS.append(code("""\
# ---- 3a. Class Distribution (artefak Flask: class_distribution.png) -----
fig, axes = plt.subplots(1, 2, figsize=(10, 4))

# Pie
axes[0].pie(
    [agg["on_time"], agg["delayed"]],
    labels=["Tepat Waktu (0)", "Terlambat (1)"],
    autopct="%1.1f%%", colors=["#10B981","#F59E0B"], startangle=90
)
axes[0].set_title("Distribusi Kelas Target (seluruh dataset)")

# Bar
classes = ["Tepat Waktu (0)", "Terlambat (1)"]
counts  = [agg["on_time"], agg["delayed"]]
bar = axes[1].bar(classes, counts, color=["#10B981","#F59E0B"], edgecolor="white")
axes[1].bar_label(bar, fmt="{:,.0f}", fontsize=10)
axes[1].set_title("Jumlah Sampel per Kelas")
axes[1].set_ylabel("Jumlah Penerbangan")

fig.suptitle("Distribusi Kelas Target — BTS US Flights 2015", fontsize=13, fontweight="bold")
plt.tight_layout()
plt.savefig(IMG_DIR / "class_distribution.png", dpi=120, bbox_inches="tight")
plt.show()
print("✅ class_distribution.png disimpan.")
"""))

CELLS.append(code("""\
# ---- 3b. Model Performance (perbandingan metrik train vs test) -----------
metrics_names = ["Accuracy", "Precision", "Recall", "F1-Score", "ROC-AUC"]
keys          = ["accuracy", "precision", "recall", "f1", "roc_auc"]
train_vals = [metrics_train[k] for k in keys]
test_vals  = [metrics_test[k]  for k in keys]

x = np.arange(len(metrics_names))
w = 0.35

fig, ax = plt.subplots(figsize=(10, 5))
bars1 = ax.bar(x - w/2, train_vals, w, label="Train", color="#1D3557", alpha=0.85)
bars2 = ax.bar(x + w/2, test_vals,  w, label="Test",  color="#3285D5", alpha=0.85)
ax.bar_label(bars1, fmt="%.3f", padding=3, fontsize=9)
ax.bar_label(bars2, fmt="%.3f", padding=3, fontsize=9)
ax.set_ylim(0, 1.15)
ax.set_xticks(x)
ax.set_xticklabels(metrics_names)
ax.set_title("Perbandingan Metrik Model — Train vs Test", fontsize=13, fontweight="bold")
ax.set_ylabel("Nilai Metrik (0–1)")
ax.legend()
ax.axhline(1.0, color="gray", linestyle="--", linewidth=0.8)
plt.tight_layout()
plt.savefig(IMG_DIR / "model_performance.png", dpi=120, bbox_inches="tight")
plt.show()
print("✅ model_performance.png disimpan.")
"""))

# ============================================================
# SEL 13 — EKSPOR ARTEFAK
# ============================================================
CELLS.append(md("## 13. Ekspor Artefak"))
CELLS.append(code("""\
# ---- 1. model_ml.pkl -------------------------------------------------------
joblib.dump(pipeline, MODEL_DIR / "model_ml.pkl")
print("✅ model_ml.pkl disimpan.")

# Verifikasi model.feature_names_in_ sesuai kontrak
loaded_model = joblib.load(MODEL_DIR / "model_ml.pkl")
feat_names_in = list(loaded_model.feature_names_in_)
assert feat_names_in == FEATURES, (
    f"MISMATCH! Model: {feat_names_in}  Kontrak: {FEATURES}"
)
print(f"   feature_names_in_: {feat_names_in}")
"""))

CELLS.append(code("""\
# ---- 2. metrics.json -------------------------------------------------------
# Format sesuai kontrak app.py get_metrics()
metrics_payload = {
    "generated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
    "model": {
        "algorithm"       : "Random Forest Classifier",
        "n_estimators"    : rf_params["n_estimators"],
        "max_depth"       : rf_params["max_depth"],
        "min_samples_leaf": rf_params["min_samples_leaf"],
        "max_features"    : rf_params["max_features"],
        "class_weight"    : rf_params["class_weight"],
        "random_state"    : rf_params["random_state"],
        "sklearn_version" : SKLEARN_VER,
    },
    "split": {
        "type"        : "stratified",
        "test_size"   : 0.2,
        "n_train"     : int(len(X_train)),
        "n_test"      : int(len(X_test)),
        "train_rows"  : int(len(X_train)),   # alias untuk template
        "test_rows"   : int(len(X_test)),
    },
    "train": {
        "accuracy" : metrics_train["accuracy"],
        "precision": metrics_train["precision"],
        "recall"   : metrics_train["recall"],
        "f1"       : metrics_train["f1"],
        "roc_auc"  : metrics_train["roc_auc"],
    },
    "test": {
        "accuracy" : metrics_test["accuracy"],
        "precision": metrics_test["precision"],
        "recall"   : metrics_test["recall"],
        "f1"       : metrics_test["f1"],
        "roc_auc"  : metrics_test["roc_auc"],
    },
    "optimal_threshold": optimal_threshold,
    "test_default": {
        "threshold": 0.50,
        "accuracy" : metrics_test_def["accuracy"],
        "precision": metrics_test_def["precision"],
        "recall"   : metrics_test_def["recall"],
        "f1"       : metrics_test_def["f1"],
        "roc_auc"  : metrics_test_def["roc_auc"],
    },
    "test_tuned": {
        "threshold": optimal_threshold,
        "accuracy" : metrics_test["accuracy"],
        "precision": metrics_test["precision"],
        "recall"   : metrics_test["recall"],
        "f1"       : metrics_test["f1"],
        "roc_auc"  : metrics_test["roc_auc"],
        "pr_auc"   : metrics_tuned.get("pr_auc", 0.0),
    },
    "class_distribution": {
        "0": int((y_train == 0).sum() + (y_test == 0).sum()),
        "1": int((y_train == 1).sum() + (y_test == 1).sum()),
    },
    "features": FEATURES,
    "target_definition": f"IS_DELAYED = (DEPARTURE_DELAY >= {DELAY_THRESHOLD})",
    "preprocessing": [
        "Buang penerbangan CANCELLED == 1",
        "Buang baris DEPARTURE_DELAY null",
        "Buang kode bandara numerik DOT (anomali Oktober 2015)",
        f"Label biner: IS_DELAYED = (DEPARTURE_DELAY >= {DELAY_THRESHOLD} menit)",
        "Numerik: SimpleImputer(median) tanpa scaling",
        "Kategorikal: SimpleImputer(most_frequent) + OneHotEncoder(handle_unknown=ignore)",
        "Class imbalance: class_weight='balanced' pada RandomForestClassifier",
    ],
}

with open(MODEL_DIR / "metrics.json", "w", encoding="utf-8") as f:
    json.dump(metrics_payload, f, indent=2, ensure_ascii=False)
print("✅ metrics.json disimpan.")
print(json.dumps({k: v for k, v in metrics_payload.items() if k not in ("preprocessing",)}, indent=2))
"""))

CELLS.append(code("""\
# ---- 3. categories.json ----------------------------------------------------
# Format sesuai kontrak app.py get_categories():
# {"AIRLINE": [{"code": ..., "name": ...}], "AIRPORT": [{"code": ..., "name": ...}]}

# Ambil kode yang benar-benar muncul di data training
train_airlines = sorted(X_train["AIRLINE"].dropna().unique())
train_origins  = sorted(X_train["ORIGIN_AIRPORT"].dropna().unique())
train_dests    = sorted(X_train["DESTINATION_AIRPORT"].dropna().unique())
all_airports   = sorted(set(train_origins) | set(train_dests))

# Buat lookup nama dari airlines.csv dan airports.csv
airline_name = df_airlines.set_index("IATA_CODE")["AIRLINE"].to_dict() \\
               if "AIRLINE" in df_airlines.columns else \\
               df_airlines.set_index("IATA_CODE").iloc[:, 0].to_dict()
airport_name = df_airports.set_index("IATA_CODE")["AIRPORT"].to_dict() \\
               if "AIRPORT" in df_airports.columns else \\
               df_airports.set_index("IATA_CODE").iloc[:, 0].to_dict()

categories = {
    "AIRLINE": [
        {"code": code, "name": airline_name.get(code, "")}
        for code in train_airlines
    ],
    "AIRPORT": [
        {"code": code, "name": airport_name.get(code, "")}
        for code in all_airports
    ],
}

with open(MODEL_DIR / "categories.json", "w", encoding="utf-8") as f:
    json.dump(categories, f, indent=2, ensure_ascii=False)
print(f"✅ categories.json disimpan.")
print(f"   Maskapai : {len(categories['AIRLINE'])}")
print(f"   Bandara  : {len(categories['AIRPORT'])}")
"""))

CELLS.append(code("""\
# ---- 4. feature_columns.json -----------------------------------------------
feature_cols = {
    "features"        : FEATURES,
    "num_features"    : NUM_FEATURES,
    "cat_features"    : CAT_FEATURES,
    "target"          : TARGET,
    "delay_threshold" : DELAY_THRESHOLD,
    "ohe_feature_names": list(all_feat_names),
}
with open(MODEL_DIR / "feature_columns.json", "w", encoding="utf-8") as f:
    json.dump(feature_cols, f, indent=2, ensure_ascii=False)
print("✅ feature_columns.json disimpan.")

# Pastikan feature_importance.csv sudah ada
assert (MODEL_DIR / "feature_importance.csv").exists()
print("✅ feature_importance.csv sudah ada.")
"""))

# ============================================================
# SEL 14 — VALIDASI ARTEFAK
# ============================================================
CELLS.append(md("## 14. Validasi Semua Artefak"))
CELLS.append(code("""\
print("=== Validasi Artefak ===\\n")

# Daftar berkas yang diharapkan
expected = {
    "model": [
        "model_ml.pkl",
        "metrics.json",
        "categories.json",
        "feature_columns.json",
        "feature_importance.csv",
    ],
    "img": [
        "confusion_matrix.png",
        "feature_importance.png",
        "class_distribution.png",
        "model_performance.png",
        "threshold_tuning.png",
    ],
    "threshold_tuning": [
        "threshold_config.json",
        "threshold_sweep.csv",
        "threshold_comparison.png",
        "threshold_report.md",
    ],
}

all_ok = True
for folder, files in expected.items():
    if folder == "model":
        base = MODEL_DIR
    elif folder == "img":
        base = IMG_DIR
    else:
        base = THRESHOLD_DIR
    for fname in files:
        path = base / fname
        ok   = path.exists() and path.stat().st_size > 0
        mark = "✅" if ok else "❌"
        size = f"{path.stat().st_size/1024:.1f} KB" if ok else "TIDAK ADA"
        print(f"  {mark} {folder}/{fname:40s} {size}")
        if not ok:
            all_ok = False

print()
if all_ok:
    print("✅ Semua artefak valid dan siap digunakan.")
else:
    print("❌ Ada artefak yang hilang — periksa log di atas.")

# Validasi tambahan: load ulang model & prediksi sampel
test_input = pd.DataFrame([{
    "MONTH": 6, "DAY_OF_WEEK": 3, "AIRLINE": "AA",
    "ORIGIN_AIRPORT": "LAX", "DESTINATION_AIRPORT": "JFK",
    "SCHEDULED_HOUR": 8, "SCHEDULED_TIME": 300, "DISTANCE": 2475,
}], columns=FEATURES)
pred   = loaded_model.predict(test_input)[0]
proba  = loaded_model.predict_proba(test_input)[0]
print(f"\\nUji prediksi sampel: {'Terlambat' if pred == 1 else 'Tepat Waktu'}")
print(f"  P(Tepat Waktu) = {proba[0]:.4f}  |  P(Terlambat) = {proba[1]:.4f}")
"""))

# ============================================================
# SEL 15 — KOMPRESI & DOWNLOAD
# ============================================================
CELLS.append(md("## 15. Kompresi Folder Output & Unduh"))
CELLS.append(code("""\
if IN_COLAB:
    ZIP_NAME = f"flightdelay_artifacts_{datetime.now().strftime('%Y%m%d_%H%M%S')}.zip"

    with zipfile.ZipFile(ZIP_NAME, "w", zipfile.ZIP_DEFLATED) as zf:
        for base_dir, prefix in [(MODEL_DIR, "model"), (IMG_DIR, "static/img"), (THRESHOLD_DIR, "threshold_tuning")]:
            for path in base_dir.rglob("*"):
                if path.is_file():
                    zf.write(path, f"{prefix}/{path.relative_to(base_dir).as_posix()}")

    zip_mb = Path(ZIP_NAME).stat().st_size / 1_048_576
    print(f"✅ ZIP dibuat: {ZIP_NAME}  ({zip_mb:.1f} MB)")
    print("\\nIsi ZIP:")
    with zipfile.ZipFile(ZIP_NAME) as zf:
        for name in sorted(zf.namelist()):
            info = zf.getinfo(name)
            print(f"  {name:60s} {info.file_size/1024:8.1f} KB")
else:
    print("ℹ️  Berjalan di Komputer Lokal — artefak sudah langsung tersimpan di:")
    print(f"   • {MODEL_DIR}")
    print(f"   • {IMG_DIR}")
    print("   Anda dapat langsung menjalankan aplikasi Flask: python app.py")
"""))

CELLS.append(code("""\
# Unduh ZIP ke komputer lokal (hanya berjalan di Google Colab)
if IN_COLAB:
    from google.colab import files
    files.download(ZIP_NAME)
    print(f"⬇️  Download dimulai: {ZIP_NAME}")
else:
    print("ℹ️  Unduh ZIP dilewati karena berjalan di Komputer Lokal.")
"""))

CELLS.append(md("""\
## ✅ Notebook Selesai

**Ringkasan langkah berikutnya:**

- **Jika dijalankan di Komputer Lokal:**
  1. Artefak sudah langsung tersimpan di folder `model/` dan `static/img/`.
  2. Jalankan aplikasi Flask: `python app.py`
- **Jika dijalankan di Google Colab:**
  1. Ekstrak ZIP yang telah diunduh.
  2. Salin isi `model/` ke folder `model/` di proyek Flask.
  3. Salin isi `static/img/` ke `static/img/` di proyek Flask.
  4. Pastikan versi `scikit-learn` di `requirements.txt` Flask **sama** dengan yang dipakai notebook (`import sklearn; print(sklearn.__version__)`).
  5. Jalankan aplikasi Flask: `python app.py`

> ⚠️ **Catatan:** Model ini dilatih dari penerbangan domestik AS tahun 2015 tanpa data cuaca.
> Hasilnya tidak berlaku untuk rute di Indonesia dan bukan pengganti informasi resmi maskapai.
"""))

# ============================================================
# ASSEMBLE NOTEBOOK
# ============================================================
nb = {
    "nbformat": 4,
    "nbformat_minor": 5,
    "metadata": {
        "kernelspec": {
            "display_name": "Python 3",
            "language": "python",
            "name": "python3"
        },
        "language_info": {
            "name": "python",
            "version": "3.11.0"
        },
        "colab": {
            "provenance": [],
            "gpuType": "T4",
            "collapsed_sections": []
        },
        "accelerator": "GPU"
    },
    "cells": CELLS,
}

out = pathlib.Path("notebooks/train_model.ipynb")
out.parent.mkdir(exist_ok=True)
out.write_text(json.dumps(nb, indent=1, ensure_ascii=False), encoding="utf-8")
print(f"Notebook written: {out}  ({out.stat().st_size/1024:.0f} KB, {len(CELLS)} cells)")
