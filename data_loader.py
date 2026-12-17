"""Modul pemuatan dataset dengan dukungan file lokal, upload CSV, dan fallback contoh."""

from pathlib import Path
from typing import BinaryIO

import numpy as np
import pandas as pd

# Root proyek berbasis pathlib agar path relatif aman di Windows maupun Linux (Streamlit Cloud)
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"


def list_local_csv_files(data_dir: Path = DATA_DIR) -> list[Path]:
    """Mengembalikan daftar file CSV yang ada di folder data/ secara terurut."""
    if not data_dir.exists() or not data_dir.is_dir():
        return []
    files = sorted(data_dir.glob("*.csv"), key=lambda p: (p.name != "dataset.csv", p.name.lower()))
    return files


def load_csv_from_path(file_path: Path) -> pd.DataFrame:
    """Membaca file CSV lokal menggunakan encoding yang umum dipakai."""
    try:
        return pd.read_csv(file_path)
    except UnicodeDecodeError:
        return pd.read_csv(file_path, encoding="latin-1")


def load_csv_from_upload(uploaded_file: BinaryIO) -> pd.DataFrame:
    """Membaca file CSV yang diunggah melalui st.file_uploader."""
    try:
        uploaded_file.seek(0)
        return pd.read_csv(uploaded_file)
    except UnicodeDecodeError:
        uploaded_file.seek(0)
        return pd.read_csv(uploaded_file, encoding="latin-1")


def generate_sample_dataset(n_rows: int = 180, seed: int = 42) -> pd.DataFrame:
    """Membuat dataset contoh (fitur numerik, kategorikal, dan beberapa missing values)."""
    rng = np.random.default_rng(seed)

    jurusan = rng.choice(["Informatika", "Sistem Informasi", "Teknik Elektro", "Bisnis Digital"], size=n_rows)
    metode = rng.choice(["Tatap Muka", "Hybrid", "Daring"], size=n_rows, p=[0.45, 0.35, 0.20])
    beasiswa = rng.choice(["Ya", "Tidak"], size=n_rows, p=[0.30, 0.70])

    usia = rng.integers(18, 25, size=n_rows).astype(float)
    jam_belajar = np.round(rng.normal(12.0, 4.0, size=n_rows).clip(2.0, 28.0), 1)
    kehadiran = np.round(rng.normal(82.0, 11.0, size=n_rows).clip(45.0, 100.0), 1)
    nilai_tugas = np.round((50 + 1.4 * jam_belajar + 0.22 * kehadiran + rng.normal(0, 6, size=n_rows)).clip(30, 100), 1)
    nilai_uts = np.round((42 + 1.3 * jam_belajar + 0.25 * kehadiran + rng.normal(0, 7, size=n_rows)).clip(25, 100), 1)

    skor_akhir = 0.35 * nilai_tugas + 0.45 * nilai_uts + 0.20 * kehadiran + np.where(beasiswa == "Ya", 3.0, 0.0)
    status_kelulusan = np.where(skor_akhir >= 72.0, "Lulus", "Tidak Lulus")

    df = pd.DataFrame(
        {
            "usia": usia,
            "jurusan": jurusan,
            "metode_belajar": metode,
            "status_beasiswa": beasiswa,
            "jam_belajar_per_minggu": jam_belajar,
            "kehadiran_persen": kehadiran,
            "nilai_tugas": nilai_tugas,
            "nilai_uts": nilai_uts,
            "status_kelulusan": status_kelulusan,
        }
    )

    # Sisipkan beberapa missing values secara acak agar tahap EDA & imputasi terlihat nyata
    for col, count in [("jam_belajar_per_minggu", 5), ("kehadiran_persen", 4), ("metode_belajar", 4)]:
        idx = rng.choice(n_rows, size=count, replace=False)
        df.loc[idx, col] = np.nan

    return df


def ensure_sample_dataset_file() -> Path:
    """Memastikan tersedia file contoh di data/sample_dataset.csv bila folder data masih kosong."""
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    sample_path = DATA_DIR / "sample_dataset.csv"
    if not list_local_csv_files(DATA_DIR):
        df_sample = generate_sample_dataset()
        df_sample.to_csv(sample_path, index=False)
    return sample_path
