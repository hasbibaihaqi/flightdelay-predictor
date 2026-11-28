# Laporan Eksperimen Threshold Tuning — FlightDelay Predictor

**Model Baseline:** `model/model_ml.pkl` (`RandomForestClassifier`, 200 trees, tanpa retrain)  
**Versi Scikit-learn:** `1.5.1`  
**Dataset:** BTS US DOT Flight Delays 2015 (`5,245,483` baris bersih)  
**Strategi Pemilihan:** `precision_recall_balance_with_recall_above_50pct`  
**Threshold Terpilih:** **`0.53`** (Default: `0.50`)

---

## 1. Kondisi Model Awal & Rekonstruksi Data

Model Random Forest Classifier telah dilatih sebelumnya dengan konfigurasi:
- `n_estimators`: 200
- `max_depth`: 20
- `min_samples_leaf`: 50
- `max_features`: 'sqrt'
- `class_weight`: 'balanced'
- `random_state`: 42

Distribusi kelas pada dataset bersih:
- Kelas `0` (ON TIME): `4,250,279` baris (81.03%)
- Kelas `1` (DELAYED): `995,204` baris (18.97%)

### Baseline Evaluasi (Test Set Awal `1,049,097` baris, threshold 0.50):
| Metrik | Training | Testing |
|---|---:|---:|
| Accuracy | 60.04% | 59.96% |
| Precision | 27.52% | 27.39% |
| Recall | 67.71% | 67.27% |
| F1-Score | 39.13% | 38.93% |
| ROC-AUC | 68.10% | 67.77% |

---

## 2. Metodologi Anti-Leakage (Opsi 1 — Stratified Split 50:50)

Untuk mencegah kebocoran pengujian (*test leakage*), threshold optimal **tidak pernah dicari langsung pada data evaluasi akhir**. Seluruh `X_test` (`1,049,097` baris) dibagi dua bagian setara secara *stratified* (`random_state=42`):

1. **Validation Set (`524,548` baris):**
   - On Time: `425,028` sampel | Delayed: `99,520` sampel
   - Digunakan secara eksklusif untuk menjalankan *sweep* probabilitas (81 threshold, rentang 0.10 s.d. 0.90) dan memilih threshold optimal.
2. **Final Hold-Out Test Set (`524,549` baris):**
   - On Time: `425,028` sampel | Delayed: `99,521` sampel
   - Disimpan dan dikunci (*locked*), hanya dievaluasi satu kali setelah threshold `0.53` diputuskan.

**Hasil Verifikasi Anti-Leakage:**
- Evaluasi probabilitas model pada data rekonstruksi menghasilkan nilai metrik baseline yang identik (`diff = 0.000000`).
- Model Random Forest sama sekali tidak dilatih ulang, memastikan validitas statistik evaluasi.

---

## 3. Strategi Pemilihan Threshold

Karakteristik model klasifikasi delay dengan data jadwal penerbangan memiliki *imbalance* (18.97% delayed) dan *overlap* distribusi probabilitas (ROC-AUC 67.8%, PR-AUC 32.1%).

Pada threshold default `0.50`, model menghasilkan **banyak alarm palsu (False Positive)**:
- Dari 244,188 penerbangan yang diprediksi *Terlambat*, hanya 66,961 yang benar-benar terlambat, sementara **177,227 adalah alarm palsu (FP)** (Precision hanya 27.42%).

### Kriteria Strategi: `precision_recall_balance_with_recall_above_50pct`
1. **Syarat Batas:** Recall harus tetap **>= 50%** (artinya lebih dari separuh keterlambatan aktual harus berhasil tertangkap oleh sistem peringatan dini).
2. **Fungsi Objektif:** Di antara kandidat threshold dengan Recall >= 50%, pilih threshold yang memaksimalkan Precision dan Accuracy guna menekan angka False Positive secara signifikan tanpa merusak F1-Score secara drastis.

---

## 4. Tabel Perbandingan Threshold pada Validation Set (`524,548` baris)

ROC-AUC Validation: `0.6780` | PR-AUC Validation: `0.3213`

| Threshold | Accuracy | Precision | Recall | F1-Score | Specificity | False Positive (FP) | True Positive (TP) |
|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| 0.40 | 32.20% | 21.21% | 94.78% | 34.66% | 17.55% | 350,450 | 94,322 |
| 0.45 | 47.68% | 24.32% | 83.20% | 37.63% | 39.37% | 257,706 | 82,800 |
| 0.48 | 54.86% | 25.99% | 74.68% | 38.56% | 50.22% | 211,598 | 74,318 |
| 0.49 | 57.32% | 26.64% | 71.26% | 38.78% | 54.05% | 195,287 | 70,917 |
| **0.50 (Def)** | **60.01%** | **27.42%** | **67.28%** | **38.96%** | **58.30%** | **177,227** | **66,961** |
| 0.51 (F1-Max) | 62.88% | 28.34% | 62.58% | 39.02% | 62.95% | 157,461 | 62,281 |
| 0.52 | 65.72% | 29.38% | 57.49% | 38.89% | 67.64% | 137,527 | 57,216 |
| **0.53 (Selected)** | **68.26%** | **30.44%** | **52.37%** | **38.50%** | **71.98%** | **119,109** | **52,117** |
| 0.54 | 70.60% | 31.52% | 46.87% | 37.69% | 76.15% | 101,362 | 46,648 |
| 0.55 | 72.92% | 32.83% | 40.86% | 36.41% | 80.43% | 83,188 | 40,663 |
| 0.56 | 74.92% | 34.21% | 34.86% | 34.53% | 84.30% | 66,710 | 34,689 |
| 0.60 | 80.47% | 43.67% | 10.11% | 16.42% | 96.95% | 12,979 | 10,061 |

---

## 5. Analisis Perbandingan Tiga Kandidat Utama

1. **Kandidat A — Threshold `0.51` (Max F1-Score):**
   - F1-Score mencapai puncak `39.02%`.
   - Namun, kenaikan Precision sangat tipis (`+0.92%`, dari 27.42% ke 28.34%).
   - False Positive masih sangat tinggi (`157,461`), sehingga masalah alarm palsu belum terselesaikan secara optimal.

2. **Kandidat B — Threshold `0.55` (High Precision):**
   - Precision naik signifikan ke `32.83%` dan False Positive turun drastis ke `83,188`.
   - Namun, Recall anjlok menjadi `40.86%` (< 50%). Artinya hampir 60% keterlambatan aktual gagal dideteksi (`58,857` False Negative), sehingga model kehilangan fungsi proteksi utamanya.

3. **Kandidat C — Threshold `0.53` (Pilihan Optimal & Terpilih):**
   - **Precision melampaui 30%:** Naik dari `27.42%` menjadi `30.44%` (+3.02 poin persentase).
   - **Akurasi melonjak:** Naik dari `60.01%` menjadi `68.26%` (+8.25 poin persentase).
   - **Specificity meningkat tajam:** Naik dari `58.30%` menjadi `71.98%` (+13.68 poin persentase).
   - **Reduksi Alarm Palsu Signifikan:** False Positive berkurang sebesar **`58,118` kasus (-32.79%)** pada set validasi.
   - **Recall Terjaga:** Berada di angka `52.37%` (tetap di atas 50%), dengan penurunan F1 yang sangat kecil (`-0.46%`, dari 38.96% ke 38.50%).

---

## 6. Evaluasi Akhir pada Final Hold-Out Test Set (`524,549` baris)

Threshold terpilih **`0.53`** diterapkan satu kali pada *Final Hold-Out Test Set*:

### Perbandingan Metrik:
| Metrik | Default (`0.50`) | Terpilih (`0.53`) | Delta Absolut | Delta Relatif |
|:---|---:|---:|---:|---:|
| **Accuracy** | 59.91% | **68.15%** | +8.24% | +13.75% |
| **Precision** | 27.36% | **30.34%** | +2.98% | +10.89% |
| **Recall** | 67.25% | **52.35%** | -14.90% | -22.16% |
| **F1-Score** | 38.89% | **38.41%** | -0.48% | -1.23% |
| **Specificity** | 58.19% | **71.85%** | +13.66% | +23.47% |
| **ROC-AUC** | 67.73% | **67.73%** | 0.00% | 0.00% |
| **PR-AUC** | 32.03% | **32.03%** | 0.00% | 0.00% |

### Perbandingan Confusion Matrix (Hold-Out Test):
| Kategori Confusion Matrix | Default (`0.50`) | Terpilih (`0.53`) | Selisih Kasus | Keterangan |
|:---|---:|---:|---:|:---|
| **True Negative (TN)** | 247,333 | 305,400 | +58,067 | Penerbangan tepat waktu yang benar ditebak tepat waktu |
| **False Positive (FP)** | 177,695 | **119,628** | **-58,067** | **Alarm palsu berkurang 32.68%** |
| **False Negative (FN)** | 32,596 | 47,424 | +14,828 | Keterlambatan yang terlewat |
| **True Positive (TP)** | 66,925 | 52,097 | -14,828 | Keterlambatan aktual yang berhasil diprediksi |

---

## 7. Analisis Bisnis & Trade-Off Operasional

1. **Reduksi Biaya Operasional dan Kredibilitas Sistem:**
   - Pada threshold default `0.50`, rasio alarm palsu mencapai ~72.6% dari total peringatan keterlambatan yang dikeluarkan. Hal ini menyebabkan penumpang dan tim darat bandara kehilangan kepercayaan pada sistem (*alert fatigue*).
   - Dengan threshold `0.53`, sebanyak **58,067 alarm palsu berhasil dieliminasi** pada 524,549 penerbangan uji. Penumpang tidak lagi dicemaskan oleh prediksi keterlambatan yang ternyata berangkat tepat waktu.
2. **Kompensasi Risiko False Negative:**
   - Penambahan `14,828` False Negative merupakan kompensasi yang terkontrol karena Recall tetap berada di atas 50% (`52.35%`). Lebih dari separuh penerbangan yang terlambat parah (>= 15 menit) tetap berhasil dideteksi sebelumnya.

---

## 8. Validasi Anti-Overfitting

Kesesuaian metrik antara Validation Set dan Final Hold-Out Test Set pada threshold `0.53`:
- Accuracy Validation: `68.26%` vs Holdout: `68.15%` (Gap: `0.11%`)
- Precision Validation: `30.44%` vs Holdout: `30.34%` (Gap: `0.10%`)
- Recall Validation: `52.37%` vs Holdout: `52.35%` (Gap: `0.02%`)
- F1-Score Validation: `38.50%` vs Holdout: `38.41%` (Gap: `0.09%`)

Gap metrik yang mendekati nol (< 0.15%) membuktikan secara empiris bahwa pemilihan threshold **tidak mengalami overfitting** terhadap data validasi dan memiliki generalisasi prima pada data holdout independen.

---

## 9. Panduan Integrasi ke Aplikasi Flask

Aplikasi Flask (`app.py`) telah diintegrasikan secara mulus dengan spesifikasi berikut:
1. **Konfigurasi Terpusat:** `app.py` membaca `threshold_tuning/threshold_config.json` melalui fungsi `get_threshold_config()`.
2. **Fallback Otomatis:** Apabila berkas konfigurasi tidak ditemukan, aplikasi secara otomatis menggunakan `0.50` sebagai fallback aman.
3. **Pemberian Keputusan Klasifikasi:**
   ```python
   # Nilai probabilitas murni tidak dimanipulasi
   p_late = float(model.predict_proba(X)[0][classes.index(1)])
   # Klasifikasi diputuskan oleh threshold terpilih 0.53
   is_late = bool(p_late >= threshold)
   ```
4. **Transparansi UI:** Halaman prediksi (`predict.html`) dan evaluasi (`evaluation.html`) menampilkan badge threshold `0.53` (Tuned) beserta perbandingan metrik kinerja secara jelas.
