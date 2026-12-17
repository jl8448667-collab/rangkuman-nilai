# Aplikasi Web Streamlit — Tugas UAS Machine Learning

Aplikasi web interaktif berbasis **Streamlit** untuk menjalankan alur lengkap proyek Machine Learning pada data tabular: mulai dari **Preview & EDA Standar**, **Preprocessing & Modeling**, hingga **Evaluasi Metrik** dan **Prediksi Data Baru**.

## Fitur Utama

1. **Header & Info Topik**: Menampilkan judul topik kelompok, deskripsi dataset, dan ringkasan alur proyek.
2. **Preview & EDA Standar**:
   - Cuplikan dataset (`df.head()`), ukuran baris/kolom, jumlah *missing values*, dan duplikat.
   - Tabel ringkasan tipe data, jumlah & persentase *missing values*, serta *unique values*.
   - Statistik deskriptif fitur numerik dan kategorikal.
   - Visualisasi interaktif histogram/distribusi fitur dan heatmap korelasi fitur numerik.
3. **Preprocessing & Modeling**:
   - Imputasi *missing values* otomatis (median untuk numerik, modus untuk kategorikal).
   - Standarisasi numerik (`StandardScaler`) dan encoding kategorikal (`OneHotEncoder(handle_unknown="ignore")`) yang aman terhadap kategori baru pada data uji.
   - Penanganan aman kolom target bertipe string dan *stratified split* otomatis.
   - Mendukung **Klasifikasi** (`Random Forest`, `Logistic Regression`) maupun **Regresi** (`Random Forest`, `Linear Regression`).
4. **Evaluasi Metrik & Prediksi Baru**:
   - **Klasifikasi**: Accuracy, Precision, Recall, F1-Score, Confusion Matrix, dan Classification Report.
   - **Regresi**: MAE, RMSE, R² Score, dan grafik Nilai Aktual vs Prediksi.
   - Form simulasi prediksi interaktif untuk data sampel baru.

## Struktur Direktori

```text
.
├── app.py                  # Aplikasi utama Streamlit
├── requirements.txt        # Dependensi Python
├── README.md               # Dokumentasi proyek
├── .gitignore              # Aturan ignore Git
├── data/
│   └── sample_dataset.csv  # Dataset contoh bawaan (letakkan dataset kelompok Anda di sini)
└── src/
    ├── __init__.py
    ├── data_loader.py      # Loader dataset lokal (path relatif aman Linux/Windows) & upload CSV
    ├── eda.py              # Ringkasan EDA dan visualisasi Matplotlib
    └── modeling.py         # Pipeline preprocessing, training, evaluasi, dan prediksi
```

## Cara Menyesuaikan Dataset & Topik Kelompok

1. Salin file dataset kelompok Anda ke folder `data/` (misalnya `data/dataset.csv`). Jangan hapus dataset asli jika sudah ada; aplikasi akan otomatis mendeteksi semua file `.csv` di folder `data/`.
2. Sesuaikan konstanta `APP_TITLE`, `GROUP_TOPIC`, dan `DATASET_DESC` di bagian atas `app.py` sesuai judul topik kelompok dan referensi Bab 3–7.

## Cara Menjalankan Secara Lokal

1. Pastikan Python 3.10+ sudah terpasang, lalu pasang dependensi:
   ```bash
   pip install -r requirements.txt
   ```
2. Jalankan aplikasi Streamlit:
   ```bash
   streamlit run app.py
   ```
3. Buka URL lokal yang muncul di terminal (biasanya `http://localhost:8501`).

## Deployment ke GitHub & Streamlit Community Cloud

1. Inisialisasi atau dorong seluruh kode (`app.py`, `src/`, `data/`, `requirements.txt`, `README.md`) ke repositori GitHub.
2. Buka [share.streamlit.io](https://share.streamlit.io/) dan pilih **New app**.
3. Pilih repositori GitHub Anda, tentukan branch (misalnya `main`), dan isi **Main file path** dengan `app.py`.
4. Klik **Deploy**. Path relatif `data/...` dibangun menggunakan `pathlib.Path` sehingga berjalan aman di lingkungan Linux Streamlit Cloud.
