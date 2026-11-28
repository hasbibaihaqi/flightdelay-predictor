# ✈️ FlightDelay Predictor — Smarter Flight. Better Prediction.

Aplikasi web berbasis **Flask** dan **Machine Learning (Random Forest Classifier)** untuk memprediksi risiko keterlambatan keberangkatan penerbangan domestik AS (`DEPARTURE_DELAY >= 15` menit) menggunakan fitur **pra-keberangkatan** dari dataset *US DOT Bureau of Transportation Statistics (BTS) 2015*.

Seluruh metrik, grafik, kategori maskapai/bandara, dan hasil prediksi pada aplikasi ini dibaca langsung dari berkas artefak hasil pelatihan dan optimasi (`model/`, `static/img/`, dan `threshold_tuning/`), tanpa data simulasi.

---

## 👤 Informasi Akademik & Pengembang

| Keterangan | Detail |
|---|---|
| **Nama** | Hasbi Baihaqi |
| **NIM** | 301240029 |
| **Program Studi** | Teknik Informatika |
| **Perguruan Tinggi** | Universitas Bale Bandung |
| **Mata Kuliah** | Pembelajaran Mesin (UTS) |
| **Dosen Pengampu** | Mohammad Bayu Anggara |
| **Tahun Akademik** | 2026 |

---

## 📁 Struktur Proyek

```text
flightdelay-predictor/
├── app.py                              # Aplikasi Flask utama, validasi form, inferensi & integrasi threshold
├── config.py                           # Konfigurasi identitas aplikasi & profil akademik pengembang
├── requirements.txt                    # Dependensi Python (scikit-learn==1.5.1, Flask, pandas, joblib, dll.)
├── .gitignore                          # Aturan ignore untuk .venv, data CSV besar, model .pkl, dan cache
├── README.md                           # Dokumentasi lengkap proyek
│
├── data/                               # Dataset mentah Kaggle / BTS US Flights 2015 (tidak di-commit ke Git)
│   ├── airlines.csv                    # Referensi 14 maskapai (IATA_CODE, AIRLINE)
│   ├── airports.csv                    # Referensi 322 bandara (IATA_CODE, AIRPORT, koordinat)
│   └── flights.csv                     # Data historis penerbangan AS tahun 2015 (~5,8 juta baris)
│
├── model/                              # Artefak model hasil pelatihan
│   ├── model_ml.pkl                    # Pipeline scikit-learn (ColumnTransformer + RandomForestClassifier)
│   ├── categories.json                 # Daftar maskapai & bandara untuk dropdown form /predict
│   ├── feature_columns.json            # Urutan 8 fitur, tipe fitur, definisi target & nama kolom OHE
│   ├── feature_importance.csv          # Skor feature importance dari Random Forest
│   ├── metrics.json                    # Metrik aktual Train/Test, konfigurasi model, & distribusi kelas
│   ├── categories.example.json         # Contoh format categories.json
│   └── metrics.example.json            # Contoh format metrics.json
│
├── threshold_tuning/                   # Artefak hasil eksperimen Threshold Tuning (Opsi 1)
│   ├── threshold_config.json           # Konfigurasi threshold terpilih (0.53) yang dibaca app.py
│   ├── threshold_metrics.csv           # Tabel metrik seluruh threshold uji pada Validation Set
│   ├── threshold_comparison.png        # Grafik Accuracy, Precision, Recall, F1, Specificity vs Threshold
│   ├── precision_recall_curve.png      # Kurva Precision-Recall beserta posisi threshold uji & PR-AUC
│   └── threshold_report.md             # Laporan lengkap eksperimen & evaluasi Hold-Out Test Set
│
├── notebooks/                          # Notebook pelatihan model (kompatibel Lokal & Google Colab)
│   ├── train_model.ipynb               # Notebook lengkap EDA, cleaning, training, evaluasi & ekspor artefak
│   ├── build_notebook.py               # Skrip generator untuk menyusun train_model.ipynb secara terstruktur
│   └── output/                         # Folder kerja sementara saat eksekusi notebook
│       ├── model/
│       └── static/img/
│
├── static/                             # Aset statis frontend & gambar evaluasi
│   ├── css/
│   │   └── style.css                   # Stylesheet tema Modern Aviation Hybrid
│   ├── js/
│   │   └── main.js                     # Interaksi sidebar mobile, validasi klien & renderer Chart.js
│   └── img/
│       ├── class_distribution.png      # Distribusi kelas target (On Time vs Delayed)
│       ├── confusion_matrix.png        # Confusion matrix baseline pada data uji
│       ├── eda_overview.png            # Ringkasan visualisasi Exploratory Data Analysis
│       ├── feature_importance.png      # Grafik feature importance teragregasi per fitur asli
│       └── model_performance.png       # Perbandingan metrik Train vs Test
│
└── templates/                          # Template HTML Jinja2 (Bootstrap 5 + Bootstrap Icons)
    ├── base.html                       # Layout utama (sidebar navigasi, topbar, status model, footer)
    ├── _notice.html                    # Banner peringatan jika model/artefak belum tersedia
    ├── index.html                      # Halaman Beranda & ringkasan metrik model
    ├── predict.html                    # Formulir prediksi 8 fitur & kartu hasil inferensi + threshold
    ├── model_performance.html          # Halaman /model & /model-performance
    ├── evaluation.html                 # Halaman /evaluation (tabel, bar feature importance, grafik PNG)
    ├── dataset.html                    # Halaman /dataset (informasi dataset & anti data leakage)
    ├── guide.html                      # Halaman /guide (panduan pelatihan & penggunaan aplikasi)
    ├── analytics.html                  # Halaman /analytics (visualisasi pola keterlambatan historis)
    ├── history.html                    # Halaman /history (arsip riwayat prediksi)
    ├── history_detail.html             # Template detail riwayat prediksi
    ├── about.html                      # Halaman /about (latar belakang, metodologi, info pengembang)
    └── stage_placeholder.html          # Placeholder tahap pengembangan
```

---

## 📊 Dataset, Pembersihan Data & Kontrak Fitur

### Sumber & Pembersihan Data
- **Dataset**: Kaggle *2015 Flight Delays and Cancellations* (US DOT BTS), terdiri dari `flights.csv`, `airlines.csv` (14 maskapai), dan `airports.csv` (322 bandara).
- **Target Klasifikasi Biner**:
  - `1` (**Terlambat / DELAYED**): `DEPARTURE_DELAY >= 15` menit.
  - `0` (**Tepat Waktu / ON TIME**): `DEPARTURE_DELAY < 15` menit.
- **Data Cleaning**:
  1. Membuang penerbangan berstatus dibatalkan (`CANCELLED == 1`) dan baris dengan `DEPARTURE_DELAY` kosong.
  2. Menangani **anomali Oktober 2015** (`486,165` baris): kode bandara pada bulan Oktober di `flights.csv` berbentuk kode numerik DOT alih-alih kode IATA 3 huruf, sehingga dibuang secara eksplisit tanpa mengarang *mapping*.
  3. Menormalkan `SCHEDULED_DEPARTURE` format `HHMM` (termasuk `2400` → jam `0`) menjadi `SCHEDULED_HOUR` (`0–23`).
- **Total Data Bersih**: **`5,245,483` baris**
  - Kelas `0` (On Time): `4,250,279` (`81.03%`)
  - Kelas `1` (Delayed): `995,204` (`18.97%`)

### Kontrak 8 Fitur Pra-Keberangkatan (Bebas *Data Leakage*)
Urutan kolom pada input `DataFrame` aplikasi (`FEATURES` di `app.py`) **harus identik** dengan `model.feature_names_in_`:

| No | Nama Fitur | Tipe | Sumber Input di Form `/predict` |
|---:|---|---|---|
| 1 | `MONTH` | Numerik | Diturunkan dari tanggal berangkat (`1–12`) |
| 2 | `DAY_OF_WEEK` | Numerik | Diturunkan dari tanggal berangkat (`isoweekday()`: Senin `1` – Minggu `7`) |
| 3 | `AIRLINE` | Kategorikal | Dropdown kode maskapai IATA |
| 4 | `ORIGIN_AIRPORT` | Kategorikal | Dropdown kode bandara asal IATA |
| 5 | `DESTINATION_AIRPORT` | Kategorikal | Dropdown kode bandara tujuan IATA (harus berbeda dari asal) |
| 6 | `SCHEDULED_HOUR` | Numerik | Diturunkan dari jam berangkat terjadwal (`0–23`) |
| 7 | `SCHEDULED_TIME` | Numerik | Durasi terbang terjadwal dalam menit (`10–720`) |
| 8 | `DISTANCE` | Numerik | Jarak rute dalam mil (`1–6000`) |

Kolom pasca-keberangkatan seperti `TAXI_OUT`, `WHEELS_OFF`, `AIR_TIME`, `WHEELS_ON`, `TAXI_IN`, dan `ARRIVAL_DELAY` sengaja tidak digunakan agar prediksi valid sebelum pesawat lepas landas.

---

## ⚙️ Arsitektur Pipeline & Model

Dibangun menggunakan `scikit-learn==1.5.1` dalam satu `Pipeline(['preprocessor', 'classifier'])`:

- **Preprocessing (`ColumnTransformer`)**:
  - **Numerik** (`MONTH`, `DAY_OF_WEEK`, `SCHEDULED_HOUR`, `SCHEDULED_TIME`, `DISTANCE`): `SimpleImputer(strategy='median')`
  - **Kategorikal** (`AIRLINE`, `ORIGIN_AIRPORT`, `DESTINATION_AIRPORT`): `SimpleImputer(strategy='most_frequent')` + `OneHotEncoder(handle_unknown='ignore', sparse_output=True, dtype=np.float32)`
- **Classifier (`RandomForestClassifier`)**:
  - `n_estimators=200`, `max_depth=20`, `min_samples_leaf=50`, `max_features='sqrt'`, `class_weight='balanced'`, `random_state=42`, `n_jobs=-1`
- **Pembagian Data Pelatihan**:
  - Stratified Train-Test Split (`80%` Train = `4,196,386` baris; `20%` Test = `1,049,097` baris).

---

## 📈 Hasil Evaluasi & Optimasi Threshold Tuning

### 1. Evaluasi Model Baseline (Threshold Default `0.50`, dari `model/metrics.json`)

| Metrik | Data Latih (`4,196,386` baris) | Data Uji (`1,049,097` baris) |
|---|---:|---:|
| **Accuracy** | 60.04% | 59.96% |
| **Precision** | 27.52% | 27.39% |
| **Recall** | 67.71% | 67.27% |
| **F1-Score** | 39.13% | 38.93% |
| **ROC-AUC** | 68.10% | 67.77% |

### 2. Threshold Tuning Tanpa Training Ulang (`threshold_tuning/`)
Untuk mengurangi tingginya *False Positive* pada threshold default `0.50` tanpa melatih ulang `model_ml.pkl`, `X_test` (`1,049,097` baris) direkonstruksi secara deterministik dan dibagi *stratified* 50:50 (`random_state=42`):
- **Validation Set** (`524,548` baris): digunakan untuk memilih threshold terbaik (`ROC-AUC = 0.6780`, `PR-AUC = 0.3213`).
- **Final Hold-Out Test Set** (`524,549` baris): dikunci dan dievaluasi satu kali setelah threshold **`0.53`** dipilih.

| Metrik (Hold-Out Test, `n = 524,549`) | Default (`0.50`) | Terpilih (`0.53`) | Perubahan |
|---|---:|---:|---:|
| **Accuracy** | 59.91% | 68.15% | +8.24% |
| **Precision** | 27.36% | 30.34% | +2.98% |
| **Recall** | 67.25% | 52.35% | -14.90% |
| **F1-Score** | 38.89% | 38.41% | -0.48% |
| **Specificity** | 58.19% | 71.85% | +13.66% |
| **False Positive (FP)** | 177,695 | 119,628 | **-58,067 (-32.68%)** |
| **False Negative (FN)** | 32,596 | 47,424 | +14,828 (+45.49%) |

Pada integrasi Flask (`app.py`), nilai probabilitas asli (`predict_proba`) tetap ditampilkan apa adanya, sedangkan label keputusan (`Terlambat` / `Tepat Waktu`) ditentukan menggunakan threshold `0.53` dari `threshold_tuning/threshold_config.json` (dengan *fallback* otomatis ke `0.50` jika file tidak tersedia atau tidak valid).

---

## 🚀 Cara Menjalankan Aplikasi Secara Lokal

### Prasyarat
- **Python 3.11** (direkomendasikan agar kompatibel dengan environment pelatihan)
- Versi **`scikit-learn==1.5.1`** harus sama dengan versi saat `model/model_ml.pkl` dibuat.

### Langkah Instalasi & Menjalankan Server

1. **Masuk ke direktori proyek**
   ```powershell
   cd flightdelay-predictor
   ```

2. **Buat dan aktifkan virtual environment**
   - Windows (PowerShell):
     ```powershell
     python -m venv .venv
     .\.venv\Scripts\Activate.ps1
     ```
   - macOS / Linux:
     ```bash
     python3 -m venv .venv
     source .venv/bin/activate
     ```

3. **Instal dependensi**
   ```bash
   pip install -r requirements.txt
   ```

4. **Jalankan aplikasi Flask**
   ```bash
   python app.py
   ```
   Untuk mode produksi (Linux/Mac atau server deployment):
   ```bash
   gunicorn app:app --bind 0.0.0.0:5000
   ```

5. **Buka di browser**
   Akses `http://localhost:5000` (atau `http://127.0.0.1:5000`).

---

## 🌐 Daftar Rute & Halaman Web

| Rute | Keterangan |
|---|---|
| `/` | Beranda: status kesiapan model, KPI metrik, dan perbandingan Train vs Test |
| `/predict` | Formulir prediksi 8 fitur pra-keberangkatan, hasil klasifikasi, probabilitas, dan threshold aktif (`0.53`) |
| `/model` / `/model-performance` | Spesifikasi Random Forest, metrik evaluasi, dan *feature importance* |
| `/evaluation` | Tabel perbandingan metrik (termasuk *gap*), bar *feature importance*, distribusi kelas, dan grafik PNG Colab |
| `/dataset` | Informasi dataset BTS US Flights 2015, definisi target, dan daftar kolom anti *data leakage* |
| `/guide` | Panduan penggunaan notebook, kontrak fitur, dan catatan keterbatasan model |
| `/analytics` | Visualisasi analitik historis dataset (aktif bila `model/analytics.json` tersedia) |
| `/history` | Arsip riwayat prediksi |
| `/about` | Latar belakang proyek, metodologi, *tech stack*, dan informasi pengembang |
| `/health` | Endpoint JSON pemeriksaan status aplikasi dan kesiapan model (`{"app": "ok", "model_ready": true}`) |

---

## 🧪 Pelatihan Ulang Model (Lokal atau Google Colab)

Notebook [`notebooks/train_model.ipynb`](notebooks/train_model.ipynb) mendukung eksekusi otomatis di **Komputer Lokal** maupun **Google Colab**:
- **Komputer Lokal**: otomatis membaca dataset dari folder `data/` dan menyimpan artefak ke `model/` serta `static/img/`.
- **Google Colab**: mendukung pembacaan dataset dari Google Drive (`USE_DRIVE = True`) atau upload manual, lalu mengemas artefak hasil pelatihan ke file `.zip` untuk diunduh.

> Catatan: Jika mengubah susunan fitur di notebook, perbarui juga daftar `FEATURES` di `app.py` dan formulir pada `templates/predict.html`.

---

## ⚠️ Keterbatasan Model & Catatan Deployment

- **Keterbatasan Domain**: Model dilatih menggunakan data penerbangan **domestik Amerika Serikat tahun 2015** tanpa variabel cuaca maupun kondisi operasional *real-time*. Hasil prediksi **tidak berlaku untuk rute penerbangan di Indonesia** dan bukan pengganti informasi resmi maskapai.
- **Deployment**: Karena aplikasi ini dibangun menggunakan **Flask**, deployment dapat dilakukan di platform yang mendukung WSGI Python seperti **Render** atau **PythonAnywhere** (bukan Streamlit Community Cloud). Pastikan seluruh berkas artefak di `model/`, `static/img/`, dan `threshold_tuning/threshold_config.json` ikut tersedia di server target (perhatikan aturan `.gitignore` bila men-deploy lewat Git).
