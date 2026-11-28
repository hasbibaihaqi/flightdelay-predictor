"""
FlightDelay Predictor
Aplikasi web Flask untuk memprediksi keterlambatan keberangkatan penerbangan
menggunakan model Random Forest yang dilatih di Google Colab.

Prinsip aplikasi ini:
  - Tidak ada angka, grafik, atau prediksi bawaan. Semua nilai berasal dari
    berkas hasil pelatihan di folder model/ dan static/img/.
  - Jika berkas belum ada, aplikasi menampilkan pesan "Model belum tersedia".
"""
import json
import os
from datetime import datetime
from pathlib import Path

import joblib
import pandas as pd
from flask import Flask, flash, jsonify, redirect, render_template, request, url_for

app = Flask(__name__)
app.secret_key = os.environ.get("SECRET_KEY", "dev-flightdelay-change-in-prod")

# ---------------------------------------------------------------------------
# Lokasi berkas hasil pelatihan (dihasilkan oleh notebook Google Colab)
# ---------------------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent
MODEL_DIR = BASE_DIR / "model"
IMG_DIR = BASE_DIR / "static" / "img"

MODEL_PATH            = MODEL_DIR / "model_ml.pkl"
METRICS_PATH          = MODEL_DIR / "metrics.json"
CATEGORIES_PATH       = MODEL_DIR / "categories.json"
IMPORTANCE_PATH       = MODEL_DIR / "feature_importance.csv"
THRESHOLD_CONFIG_PATH = BASE_DIR / "threshold_tuning" / "threshold_config.json"

DEFAULT_THRESHOLD = 0.50

# ---------------------------------------------------------------------------
# Kontrak fitur. Urutan dan nama kolom HARUS sama dengan data latih di Colab.
# Daftar ini bersifat rancangan awal dan dikunci setelah notebook selesai.
# Aplikasi memeriksa kecocokannya dengan model.feature_names_in_.
# ---------------------------------------------------------------------------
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

FEATURE_LABELS = {
    "MONTH":               "Bulan",
    "DAY_OF_WEEK":         "Hari dalam seminggu",
    "AIRLINE":             "Maskapai",
    "ORIGIN_AIRPORT":      "Bandara asal",
    "DESTINATION_AIRPORT": "Bandara tujuan",
    "SCHEDULED_HOUR":      "Jam berangkat terjadwal",
    "SCHEDULED_TIME":      "Durasi terjadwal",
    "DISTANCE":            "Jarak",
}

LIMITS = {"distance": (1, 6000), "scheduled_time": (10, 720)}

EVAL_IMAGES = [
    ("confusion_matrix.png",   "Confusion matrix pada data uji"),
    ("feature_importance.png", "Feature importance"),
    ("class_distribution.png", "Distribusi kelas target"),
    ("threshold_tuning.png",   "Threshold tuning dan perbandingan confusion matrix"),
]

METRIC_ROWS = [
    ("Accuracy",  "accuracy"),
    ("Precision", "precision"),
    ("Recall",    "recall"),
    ("F1-score",  "f1"),
    ("ROC-AUC",   "roc_auc"),
]

APP_NAME    = "FlightDelay Predictor"
APP_TAGLINE = "Smarter Flight. Better Prediction."

# ---------------------------------------------------------------------------
# Pembaca berkas
# ---------------------------------------------------------------------------
def _read_json(path: Path):
    if not path.exists():
        return None
    try:
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    except (OSError, json.JSONDecodeError):
        app.logger.exception("Gagal membaca %s", path.name)
        return None


_MODEL_CACHE: dict = {"mtime": None, "obj": None, "error": None}


def get_model():
    """Memuat model dari disk. Dimuat ulang otomatis jika berkas berubah."""
    if not MODEL_PATH.exists():
        _MODEL_CACHE.update(mtime=None, obj=None)
        return None, "Berkas model/model_ml.pkl belum ada."
    mtime = MODEL_PATH.stat().st_mtime
    if _MODEL_CACHE["mtime"] != mtime:
        try:
            obj = joblib.load(MODEL_PATH)
            _MODEL_CACHE.update(mtime=mtime, obj=obj, error=None)
        except Exception as exc:  # noqa: BLE001
            app.logger.exception("Gagal memuat model")
            _MODEL_CACHE.update(
                mtime=mtime,
                obj=None,
                error=(
                    f"Model gagal dimuat ({type(exc).__name__}). "
                    "Pastikan versi scikit-learn sama dengan yang dipakai di Colab."
                ),
            )
    return _MODEL_CACHE["obj"], _MODEL_CACHE["error"]


def get_categories():
    """Daftar maskapai dan bandara dari data latih untuk pilihan dropdown."""
    raw = _read_json(CATEGORIES_PATH)
    if not isinstance(raw, dict):
        return None
    out = {}
    for key in ("AIRLINE", "AIRPORT"):
        items = raw.get(key)
        if not isinstance(items, list):
            return None
        norm = []
        for item in items:
            if isinstance(item, str):
                code, name = item, ""
            elif isinstance(item, dict) and item.get("code"):
                code = str(item["code"])
                name = str(item.get("name") or "")
            else:
                continue
            norm.append({"code": code, "label": f"{code} — {name}" if name else code})
        if not norm:
            return None
        out[key] = norm
    return out


def get_metrics():
    """Hasil evaluasi dari Colab. Nilai yang tidak ada tetap kosong."""
    data = {
        "available": False,
        "generated_at": None,
        "train": {},
        "test": {},
        "model": {},
        "split": {},
        "class_distribution": {},
        "features": [],
        "gap": {},
    }
    raw = _read_json(METRICS_PATH)
    if isinstance(raw, dict):
        data["available"] = True
        data["generated_at"] = raw.get("generated_at")
        for key in ("train", "test", "model", "split", "class_distribution"):
            if isinstance(raw.get(key), dict):
                data[key] = raw[key]
        if isinstance(raw.get("features"), list):
            data["features"] = raw["features"]
        for _, key in METRIC_ROWS:
            tr = data["train"].get(key)
            te = data["test"].get(key)
            if isinstance(tr, (int, float)) and isinstance(te, (int, float)):
                data["gap"][key] = tr - te
    return data


def get_importance(limit: int = 10):
    if not IMPORTANCE_PATH.exists():
        return []
    try:
        df = pd.read_csv(IMPORTANCE_PATH)
    except Exception:  # noqa: BLE001
        app.logger.exception("Gagal membaca feature_importance.csv")
        return []
    if not {"feature", "importance"}.issubset(df.columns) or df.empty:
        return []
    df = df.sort_values("importance", ascending=False).head(limit)
    top = float(df["importance"].max()) or 1.0
    return [
        {
            "label": FEATURE_LABELS.get(str(r.feature), str(r.feature)),
            "value": float(r.importance),
            "width": round(float(r.importance) / top * 100, 1),
        }
        for r in df.itertuples()
    ]


def available_images():
    return [
        {"file": f, "title": t}
        for f, t in EVAL_IMAGES
        if (IMG_DIR / f).exists()
    ]


def check_schema(model):
    names = getattr(model, "feature_names_in_", None)
    if names is not None and list(names) != FEATURES:
        return (
            "Kolom fitur model tidak sama dengan form. "
            f"Model: {', '.join(map(str, names))}. "
            f"Aplikasi: {', '.join(FEATURES)}."
        )
    return None


def get_status():
    model, model_error = get_model()
    cats = get_categories()
    message = None
    if model is None:
        message = model_error
    elif cats is None:
        message = "Berkas model/categories.json belum ada atau formatnya tidak valid."
    else:
        message = check_schema(model)
    return {"ready": message is None, "message": message}


def get_threshold_config():
    """Membaca threshold klasifikasi dari threshold_config.json dengan fallback 0.50."""
    raw = _read_json(THRESHOLD_CONFIG_PATH)
    if isinstance(raw, dict):
        val = raw.get("selected_threshold")
        if val is None:
            val = raw.get("optimal_threshold")
        if isinstance(val, (int, float)) and not isinstance(val, bool) and 0.0 < float(val) < 1.0:
            return {
                "threshold": float(val),
                "source": "threshold_config.json",
                "is_tuned": True,
            }
        app.logger.warning(
            "Nilai threshold di %s tidak valid; menggunakan fallback %.2f",
            THRESHOLD_CONFIG_PATH.name,
            DEFAULT_THRESHOLD,
        )
    return {
        "threshold": DEFAULT_THRESHOLD,
        "source": "default_fallback",
        "is_tuned": False,
    }


# ---------------------------------------------------------------------------
# Template helper
# ---------------------------------------------------------------------------
@app.template_filter("pct")
def pct(value, digits: int = 2):
    """Pecahan 0-1 menjadi persen. Nilai kosong ditampilkan sebagai tanda strip."""
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return f"{value * 100:.{digits}f}%"
    return "—"


@app.template_filter("num")
def num(value):
    """Bilangan bulat dengan pemisah ribuan."""
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return f"{int(value):,}".replace(",", ".")
    return "—"


@app.template_filter("show")
def show(value):
    if value is None or value == "" or getattr(value, "__class__", None) and value.__class__.__name__ == "Undefined":
        return "—"
    return value


@app.context_processor
def inject_globals():
    return {
        "app_name":    APP_NAME,
        "app_tagline": APP_TAGLINE,
        "status":      get_status(),
        "model_status": get_status(),   # alias agar template lama tetap bekerja
    }


# ---------------------------------------------------------------------------
# Validasi form prediksi
# ---------------------------------------------------------------------------
def parse_form(form, cats):
    errors = {}
    airlines = {c["code"] for c in cats["AIRLINE"]}
    airports  = {c["code"] for c in cats["AIRPORT"]}

    airline = form.get("airline", "").strip().upper()
    origin  = form.get("origin", "").strip().upper()
    dest    = form.get("destination", "").strip().upper()

    if airline not in airlines:
        errors["airline"] = "Pilih maskapai dari daftar."
    if origin not in airports:
        errors["origin"] = "Pilih bandara asal dari daftar."
    if dest not in airports:
        errors["destination"] = "Pilih bandara tujuan dari daftar."
    if origin and dest and origin == dest and "destination" not in errors:
        errors["destination"] = "Bandara tujuan harus berbeda dari bandara asal."

    flight_date = None
    try:
        flight_date = datetime.strptime(form.get("date", ""), "%Y-%m-%d")
    except ValueError:
        errors["date"] = "Isi tanggal dengan format yang valid."

    hour = None
    try:
        hour = datetime.strptime(form.get("time", ""), "%H:%M").hour
    except ValueError:
        errors["time"] = "Isi jam berangkat dengan format jam:menit."

    numbers = {}
    for field, label in (("distance", "Jarak"), ("scheduled_time", "Durasi terjadwal")):
        low, high = LIMITS[field]
        try:
            value = int(form.get(field, ""))
            if not low <= value <= high:
                raise ValueError
            numbers[field] = value
        except ValueError:
            errors[field] = f"{label} harus berupa bilangan bulat {low} sampai {high}."

    row = None
    if not errors:
        row = {
            "MONTH":               flight_date.month,
            "DAY_OF_WEEK":         flight_date.isoweekday(),   # Senin=1 … Minggu=7
            "AIRLINE":             airline,
            "ORIGIN_AIRPORT":      origin,
            "DESTINATION_AIRPORT": dest,
            "SCHEDULED_HOUR":      hour,
            "SCHEDULED_TIME":      numbers["scheduled_time"],
            "DISTANCE":            numbers["distance"],
        }
    return row, errors


# ---------------------------------------------------------------------------
# Halaman
# ---------------------------------------------------------------------------
@app.route("/")
def index():
    return render_template(
        "index.html",
        page_title="Beranda",
        page_subtitle="Ringkasan model dan prediksi keterlambatan keberangkatan",
        metrics=get_metrics(),
        metric_rows=METRIC_ROWS,
        feature_count=len(FEATURES),
    )


@app.route("/predict", methods=["GET", "POST"])
def predict():
    cats = get_categories()
    ctx = {
        "cats":   cats,
        "form":   request.form if request.method == "POST" else {},
        "errors": {},
        "result": None,
        "limits": LIMITS,
        "page_title":    "Prediksi",
        "page_subtitle": "Masukkan parameter pra-keberangkatan untuk memprediksi potensi keterlambatan",
    }
    code = 200

    if request.method == "POST":
        model, _ = get_model()
        if cats is None or model is None or not get_status()["ready"]:
            ctx["errors"]["_global"] = (
                "Prediksi belum bisa dijalankan karena model belum tersedia."
            )
            code = 503
        else:
            row, errors = parse_form(request.form, cats)
            if errors:
                ctx["errors"] = errors
                code = 400
            else:
                try:
                    if not hasattr(model, "predict_proba"):
                        raise ValueError("Model tidak mendukung predict_proba().")
                    X = pd.DataFrame([row], columns=FEATURES)
                    classes = list(getattr(model, "classes_", []))
                    if 1 not in classes:
                        raise ValueError("Kelas positif (1 = DELAYED) tidak ditemukan pada model.classes_.")
                    pos_idx = classes.index(1)
                    p_late = float(model.predict_proba(X)[0][pos_idx])

                    thr_cfg = get_threshold_config()
                    threshold = thr_cfg["threshold"]
                    is_late = p_late >= threshold

                    ctx["result"] = {
                        "is_late":  is_late,
                        "is_delayed": is_late,       # alias
                        "label":    "Terlambat" if is_late else "Tepat Waktu",
                        "p_late":   p_late,
                        "delay_probability":  p_late,
                        "ontime_probability": 1.0 - p_late,
                        "threshold": threshold,
                        "threshold_source": thr_cfg["source"],
                        "threshold_is_tuned": thr_cfg["is_tuned"],
                        "airline":     row["AIRLINE"],
                        "origin":      row["ORIGIN_AIRPORT"],
                        "destination": row["DESTINATION_AIRPORT"],
                        "scheduled_time": row["SCHEDULED_TIME"],
                        "distance":    row["DISTANCE"],
                    }
                except Exception:  # noqa: BLE001
                    app.logger.exception("Prediksi gagal")
                    ctx["errors"]["_global"] = (
                        "Prediksi gagal diproses. Periksa kecocokan model dan fitur."
                    )
                    code = 500

    return render_template("predict.html", **ctx), code


@app.route("/model-performance", endpoint="model_performance")
@app.route("/model")
def model_page():
    metrics = get_metrics()
    importance = get_importance()
    fi_payload = {"available": len(importance) > 0, "items": importance}
    return render_template(
        "model_performance.html",
        page_title="Model Performance",
        page_subtitle="Evaluasi riil Random Forest Classifier pada data latih dan data uji",
        metrics=metrics,
        metric_rows=METRIC_ROWS,
        feature_importance=importance,
        fi_payload=fi_payload,
        feature_count=len(FEATURES),
        feature_labels=FEATURE_LABELS,
    )


@app.route("/evaluation")
def evaluation():
    return render_template(
        "evaluation.html",
        page_title="Evaluasi",
        page_subtitle="Visualisasi hasil evaluasi model dari Google Colab",
        metrics=get_metrics(),
        metric_rows=METRIC_ROWS,
        importance=get_importance(),
        images=available_images(),
    )


@app.route("/dataset")
def dataset():
    return render_template(
        "dataset.html",
        page_title="Dataset",
        page_subtitle="Informasi dataset penerbangan domestik AS 2015",
        metrics=get_metrics(),
    )


@app.route("/guide")
def guide():
    return render_template(
        "guide.html",
        page_title="Panduan",
        page_subtitle="Cara menggunakan aplikasi dan menjalankan notebook Colab",
    )


@app.route("/about")
def about():
    from config import Config
    return render_template(
        "about.html",
        page_title="About Application",
        page_subtitle="Latar belakang penelitian, metodologi, dan informasi pengembang",
        developer=Config.DEVELOPER_INFO,
        features=FEATURES,
        feature_labels=FEATURE_LABELS,
    )


@app.route("/analytics")
def analytics_page():
    from config import Config
    analytics_data = _read_json(Config.ANALYTICS_PATH) if hasattr(Config, "ANALYTICS_PATH") else None
    analytics = {
        "available": isinstance(analytics_data, dict),
        "summary": {},
        "by_month": [],
        "by_day": [],
        "by_hour": [],
        "by_airline": [],
        "top_origins": [],
        "top_destinations": [],
    }
    if isinstance(analytics_data, dict):
        for k in analytics:
            if k != "available" and k in analytics_data:
                analytics[k] = analytics_data[k]
    return render_template(
        "analytics.html",
        page_title="Flight Analytics",
        page_subtitle="Analisis pola keterlambatan historis dataset penerbangan domestik AS 2015",
        analytics=analytics,
        chart_payload=analytics,
    )


@app.route("/history")
def history():
    return render_template(
        "history.html",
        page_title="Prediction History",
        page_subtitle="Arsip riwayat prediksi (fitur SQLite aktif pada tahap berikutnya)",
        records=[],
        total_records=0,
        filters={},
        airlines=[],
        db_ready=False,
    )


@app.route("/history/<int:record_id>")
def history_detail(record_id: int):
    flash("Penyimpanan riwayat SQLite belum diaktifkan.", "info")
    return redirect(url_for("history"))


@app.route("/history/<int:record_id>/delete", methods=["POST"])
def history_delete(record_id: int):
    flash("Penyimpanan riwayat SQLite belum diaktifkan.", "info")
    return redirect(url_for("history"))


@app.route("/history/export")
def history_export():
    flash("Fitur ekspor CSV belum diaktifkan.", "info")
    return redirect(url_for("history"))


@app.route("/health")
def health():
    """Dipakai hosting untuk memeriksa aplikasi hidup."""
    return jsonify({"app": "ok", "model_ready": get_status()["ready"]})


if __name__ == "__main__":
    app.run(
        host="0.0.0.0",
        port=int(os.environ.get("PORT", 5000)),
        debug=os.environ.get("FLASK_DEBUG") == "1",
    )
