"""Konfigurasi terpusat aplikasi FlightDelay Predictor."""
import os
from pathlib import Path


class Config:
    """Konfigurasi default untuk lingkungan pengembangan dan produksi."""

    BASE_DIR = Path(__file__).resolve().parent
    DATA_DIR = BASE_DIR / "data"
    MODEL_DIR = BASE_DIR / "model"
    DATABASE_DIR = BASE_DIR / "database"
    IMG_DIR = BASE_DIR / "static" / "img"

    # Lokasi artefak Machine Learning & Analitik Historis
    MODEL_PATH = MODEL_DIR / "model_ml.pkl"
    METRICS_PATH = MODEL_DIR / "metrics.json"
    CATEGORIES_PATH = MODEL_DIR / "categories.json"
    IMPORTANCE_PATH = MODEL_DIR / "feature_importance.csv"
    ANALYTICS_PATH = MODEL_DIR / "analytics.json"

    # Lokasi Database SQLite
    DATABASE_PATH = DATABASE_DIR / "predictions.db"

    # Keamanan sesi Flask (untuk flash messages)
    SECRET_KEY = os.environ.get("SECRET_KEY", "dev-flightdelay-change-in-production")

    # Identitas aplikasi
    APP_NAME = "FlightDelay Predictor"
    APP_TAGLINE = "Smarter Flight. Better Prediction."

    # Kontrak 8 fitur pra-keberangkatan (urutan wajib identik dengan pipeline training)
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
        "MONTH": "Bulan Keberangkatan",
        "DAY_OF_WEEK": "Hari dalam Seminggu",
        "AIRLINE": "Maskapai",
        "ORIGIN_AIRPORT": "Bandara Asal",
        "DESTINATION_AIRPORT": "Bandara Tujuan",
        "SCHEDULED_HOUR": "Jam Berangkat Terjadwal",
        "SCHEDULED_TIME": "Durasi Terjadwal (menit)",
        "DISTANCE": "Jarak Penerbangan (mil)",
    }

    DAY_NAMES = {
        1: "Senin",
        2: "Selasa",
        3: "Rabu",
        4: "Kamis",
        5: "Jumat",
        6: "Sabtu",
        7: "Minggu",
    }

    MONTH_NAMES = {
        1: "Januari",
        2: "Februari",
        3: "Maret",
        4: "April",
        5: "Mei",
        6: "Juni",
        7: "Juli",
        8: "Agustus",
        9: "September",
        10: "Oktober",
        11: "November",
        12: "Desember",
    }

    # Batas validasi numerik yang wajar untuk penerbangan domestik AS
    INPUT_LIMITS = {
        "distance": (1, 6000),
        "scheduled_time": (10, 750),
    }

    METRIC_ROWS = [
        ("Accuracy", "accuracy"),
        ("Precision", "precision"),
        ("Recall", "recall"),
        ("F1-Score", "f1"),
        ("ROC-AUC", "roc_auc"),
    ]

    # Informasi Akademik & Pengembang (sesuaikan dengan data pribadi Anda)
    DEVELOPER_INFO = {
        "name": "HASBI BAIHAQI",
        "nim": "301240029",
        "program": "TEKNIK INFORMATIKA",
        "university": "UNIVERSITAS BALE BANDUNG",
        "course": "Pembelajaran Mesin (UTS)",
        "lecturer": "MOHAMMAD BAYU ANGGARA",
        "academic_year": "2026",
    }