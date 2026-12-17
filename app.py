"""Aplikasi Web Streamlit untuk Tugas UAS Machine Learning (EDA hingga Evaluasi Model)."""

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))
    
from src.data_loader import (
    ensure_sample_dataset_file,
    generate_sample_dataset,
    list_local_csv_files,
    load_csv_from_path,
    load_csv_from_upload,
)
from src.eda import (
    build_column_summary,
    get_categorical_summary,
    get_numeric_summary,
    plot_correlation_heatmap,
    plot_feature_distribution,
)
from src.modeling import (
    ModelConfig,
    infer_task_type,
    plot_confusion_matrix,
    plot_regression_predictions,
    predict_single_sample,
    train_and_evaluate,
)

# ---------------------------------------------------------------------------
# Konfigurasi Halaman & Topik Kelompok (mudah disesuaikan dengan judul UAS)
# ---------------------------------------------------------------------------
APP_TITLE = "Aplikasi Machine Learning — Prediksi & Analisis Data"
GROUP_TOPIC = "Klasifikasi / Regresi Data Tabular (Contoh: Prediksi Kelulusan Mahasiswa)"
DATASET_DESC = (
    "Dataset default merupakan data simulasi performa akademik mahasiswa (fitur numerik, "
    "kategorikal, dan beberapa missing values). Anda dapat mengganti file lokal di folder "
    "`data/dataset.csv` atau mengunggah file CSV milik kelompok melalui sidebar."
)

st.set_page_config(
    page_title="UAS Machine Learning - Streamlit App",
    page_icon="📊",
    layout="wide",
)


@st.cache_data(show_spinner=False)
def cached_load_local_csv(file_path_str: str) -> pd.DataFrame:
    """Membaca CSV lokal dengan cache Streamlit agar interaksi UI cepat."""
    from pathlib import Path

    return load_csv_from_path(Path(file_path_str))


@st.cache_data(show_spinner=False)
def cached_sample_dataframe() -> pd.DataFrame:
    """Menyediakan dataset contoh bawaan di memori."""
    return generate_sample_dataset()


def render_header() -> None:
    """Bagian 1: Header aplikasi, informasi topik, deskripsi dataset, dan alur proyek."""
    st.title(f"📊 {APP_TITLE}")
    st.markdown(f"**Topik Kelompok:** {GROUP_TOPIC}")
    st.info(DATASET_DESC)

    with st.expander("Ringkasan Alur Proyek (Referensi Bab 3–7)", expanded=False):
        st.markdown(
            """
            1. **Preview & EDA Standar**: Meninjau ukuran data, tipe data, *missing values*,
               nilai unik, statistik deskriptif, distribusi fitur, serta korelasi numerik.
            2. **Preprocessing**: Menangani *missing values* (imputasi median/modus),
               standarisasi fitur numerik, dan *one-hot encoding* fitur kategorikal
               (`handle_unknown='ignore'` agar aman terhadap kategori baru pada data uji).
            3. **Modeling**: Membagi data menjadi *train-test split* dan melatih model
               Klasifikasi (`Random Forest` / `Logistic Regression`) atau Regresi
               (`Random Forest` / `Linear Regression`).
            4. **Evaluasi & Prediksi**: Menampilkan metrik evaluasi lengkap dan form
               simulasi prediksi untuk sampel data baru.
            """
        )


def load_active_dataset() -> tuple[pd.DataFrame, str]:
    """Memuat dataset aktif dari sidebar (lokal folder data/, upload CSV, atau contoh)."""
    ensure_sample_dataset_file()
    local_files = list_local_csv_files()

    st.sidebar.header("1. Sumber Dataset")
    source_options = ["Dataset Lokal (folder data/)", "Upload File CSV", "Dataset Contoh Bawaan"]
    source_choice = st.sidebar.radio("Pilih sumber data:", source_options, index=0)

    if source_choice == "Dataset Lokal (folder data/)":
        if local_files:
            file_labels = [f.name for f in local_files]
            selected_name = st.sidebar.selectbox("Pilih file CSV di `data/`:", file_labels)
            selected_path = next(f for f in local_files if f.name == selected_name)
            df = cached_load_local_csv(str(selected_path))
            return df, f"lokal:{selected_name}"
        st.sidebar.warning("Folder `data/` kosong. Beralih ke dataset contoh bawaan.")

    if source_choice == "Upload File CSV":
        uploaded_file = st.sidebar.file_uploader("Unggah file CSV", type=["csv"])
        if uploaded_file is not None:
            df = load_csv_from_upload(uploaded_file)
            return df, f"upload:{uploaded_file.name}"
        st.sidebar.info("Belum ada file diunggah. Menampilkan dataset contoh bawaan.")

    return cached_sample_dataframe(), "contoh:bawaan"


def render_eda_section(df: pd.DataFrame) -> None:
    """Bagian 2: Preview dataset, kualitas data, statistik deskriptif, dan visualisasi."""
    st.header("2. Preview Dataset & Exploratory Data Analysis (EDA)")

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Jumlah Baris", f"{df.shape[0]:,}")
    col2.metric("Jumlah Kolom", f"{df.shape[1]:,}")
    col3.metric("Total Missing Values", f"{int(df.isna().sum().sum()):,}")
    col4.metric("Baris Duplikat", f"{int(df.duplicated().sum()):,}")

    preview_rows = st.slider(
        "Jumlah baris pada cuplikan `df.head()`:",
        min_value=5,
        max_value=min(50, max(len(df), 5)),
        value=min(10, len(df)),
    )
    st.subheader("Cuplikan Dataset")
    st.dataframe(df.head(preview_rows), width="stretch")

    st.subheader("Tipe Data, Missing Values, dan Unique Values")
    summary_df = build_column_summary(df)
    st.dataframe(summary_df, width="stretch", hide_index=True)

    st.subheader("Statistik Deskriptif")
    num_summary = get_numeric_summary(df)
    cat_summary = get_categorical_summary(df)

    tab_num, tab_cat = st.tabs(["Fitur Numerik", "Fitur Kategorikal"])
    with tab_num:
        if num_summary.empty:
            st.warning("Tidak ditemukan kolom numerik pada dataset ini.")
        else:
            st.dataframe(num_summary, width="stretch")
    with tab_cat:
        if cat_summary.empty:
            st.info("Tidak ditemukan kolom kategorikal pada dataset ini.")
        else:
            st.dataframe(cat_summary, width="stretch")

    st.subheader("Visualisasi Interaktif")
    vis_col1, vis_col2 = st.columns(2)

    with vis_col1:
        selected_col = st.selectbox("Pilih fitur untuk melihat distribusi:", df.columns.tolist())
        bins = st.slider("Jumlah bin histogram (untuk fitur numerik):", min_value=5, max_value=50, value=20)
        dist_fig = plot_feature_distribution(df, selected_col, bins=bins)
        st.pyplot(dist_fig)
        plt.close(dist_fig)

    with vis_col2:
        st.markdown("**Heatmap Korelasi Fitur Numerik**")
        corr_fig = plot_correlation_heatmap(df)
        if corr_fig is None:
            st.info("Minimal diperlukan 2 kolom numerik untuk menampilkan heatmap korelasi.")
        else:
            st.pyplot(corr_fig)
            plt.close(corr_fig)


def render_modeling_and_evaluation(df: pd.DataFrame, dataset_key: str) -> None:
    """Bagian 3 & 4: Preprocessing, training model, evaluasi metrik, dan prediksi data baru."""
    st.header("3. Preprocessing & Modeling")

    if len(df.columns) < 2:
        st.error("Dataset harus memiliki minimal 2 kolom (1 fitur dan 1 target).")
        return

    with st.container(border=True):
        cfg_col1, cfg_col2 = st.columns(2)

        with cfg_col1:
            target_col = st.selectbox(
                "Pilih Kolom Target (y):",
                options=df.columns.tolist(),
                index=len(df.columns) - 1,
            )
            inferred_task = infer_task_type(df[target_col])
            task_label = st.radio(
                "Jenis Tugas Machine Learning:",
                options=["Klasifikasi", "Regresi"],
                index=0 if inferred_task == "classification" else 1,
                horizontal=True,
                help="Dideteksi otomatis berdasarkan tipe dan jumlah nilai unik kolom target.",
            )
            task_type = "classification" if task_label == "Klasifikasi" else "regression"

        with cfg_col2:
            available_features = [c for c in df.columns if c != target_col]
            feature_cols = st.multiselect(
                "Pilih Kolom Fitur (X):",
                options=available_features,
                default=available_features,
            )
            model_options = (
                ["Random Forest", "Logistic Regression"]
                if task_type == "classification"
                else ["Random Forest", "Linear Regression"]
            )
            model_name = st.selectbox("Pilih Algoritma Model:", options=model_options)

        hp_col1, hp_col2, hp_col3 = st.columns(3)
        with hp_col1:
            test_size_pct = st.slider("Persentase Data Uji (%):", min_value=10, max_value=40, value=20, step=5)
        with hp_col2:
            random_state = int(st.number_input("Random State:", min_value=0, max_value=9999, value=42, step=1))
        with hp_col3:
            n_estimators = 100
            max_depth = None
            c_value = 1.0
            if model_name == "Random Forest":
                n_estimators = st.slider("n_estimators (jumlah pohon):", min_value=20, max_value=300, value=100, step=20)
                depth_opt = st.slider("max_depth (0 = tanpa batas):", min_value=0, max_value=30, value=0, step=2)
                max_depth = None if depth_opt == 0 else depth_opt
            elif model_name == "Logistic Regression":
                c_value = st.select_slider("Regularisasi (C):", options=[0.01, 0.1, 1.0, 5.0, 10.0], value=1.0)
            else:
                st.caption("Linear Regression menggunakan parameter standar scikit-learn.")

        train_clicked = st.button("🚀 Jalankan Preprocessing & Latih Model", type="primary", width="stretch")

    if st.session_state.get("trained_dataset_key") != dataset_key:
        st.session_state.pop("training_result", None)
        st.session_state["trained_dataset_key"] = dataset_key

    if train_clicked:
        config = ModelConfig(
            target_col=target_col,
            feature_cols=feature_cols,
            task_type=task_type,
            model_name=model_name,
            test_size=test_size_pct / 100.0,
            random_state=random_state,
            n_estimators=n_estimators,
            max_depth=max_depth,
            c_value=c_value,
        )
        try:
            with st.spinner("Melatih pipeline preprocessing dan model..."):
                st.session_state["training_result"] = train_and_evaluate(df, config)
                st.session_state["trained_target_col"] = target_col
        except ValueError as exc:
            st.error(f"Gagal melatih model: {exc}")
            return
        except Exception as exc:
            st.error(f"Terjadi kesalahan tak terduga saat pelatihan: {exc}")
            return

    result = st.session_state.get("training_result")
    if result is None:
        st.info("Klik tombol **Jalankan Preprocessing & Latih Model** di atas untuk melihat hasil evaluasi.")
        return

    st.header("4. Evaluasi Metrik & Prediksi Sampel Baru")

    for warn in result.warnings:
        st.warning(warn)

    st.caption(
        f"Model: **{result.model_name}** | Target: **{st.session_state.get('trained_target_col', target_col)}** | "
        f"Data Latih: **{result.train_rows}** baris | Data Uji: **{result.test_rows}** baris"
    )

    metric_cols = st.columns(len(result.metrics))
    for idx, (metric_name, metric_val) in enumerate(result.metrics.items()):
        if result.task_type == "classification":
            metric_cols[idx].metric(metric_name, f"{metric_val * 100:.2f}%")
        else:
            metric_cols[idx].metric(metric_name, f"{metric_val:.4f}")

    if result.task_type == "classification" and result.confusion_mat is not None and result.class_names is not None:
        eval_col1, eval_col2 = st.columns([1, 1.2])
        with eval_col1:
            st.subheader("Confusion Matrix")
            cm_fig = plot_confusion_matrix(result.confusion_mat, result.class_names)
            st.pyplot(cm_fig)
            plt.close(cm_fig)
        with eval_col2:
            st.subheader("Classification Report")
            if result.classification_report_df is not None:
                st.dataframe(result.classification_report_df, width="stretch")
            if result.classification_report_text:
                with st.expander("Lihat format teks Classification Report"):
                    st.code(result.classification_report_text, language="text")
    else:
        st.subheader("Grafik Nilai Aktual vs Prediksi")
        reg_fig = plot_regression_predictions(result.y_test, result.y_pred)
        st.pyplot(reg_fig)
        plt.close(reg_fig)

    st.subheader("Simulasi Prediksi Data Baru")
    with st.form("prediction_form"):
        input_data: dict[str, object] = {}
        form_cols = st.columns(min(3, max(1, len(result.feature_cols))))

        for idx, col in enumerate(result.feature_cols):
            target_ui_col = form_cols[idx % len(form_cols)]
            with target_ui_col:
                if col in result.numeric_cols:
                    numeric_series = pd.to_numeric(df[col], errors="coerce").dropna()
                    default_num = float(numeric_series.median()) if not numeric_series.empty else 0.0
                    input_data[col] = st.number_input(f"{col}", value=default_num)
                else:
                    unique_vals = sorted(df[col].dropna().astype(str).unique().tolist())
                    if not unique_vals:
                        input_data[col] = st.text_input(f"{col}", value="")
                    else:
                        input_data[col] = st.selectbox(f"{col}", options=unique_vals)

        predict_submitted = st.form_submit_button("🔮 Prediksi Data Baru")

    if predict_submitted:
        pred_output = predict_single_sample(result, input_data)
        if result.task_type == "classification":
            st.success(f"Hasil Prediksi Kelas: **{pred_output['prediction']}**")
            if pred_output["probabilities"]:
                prob_df = pd.DataFrame(
                    [
                        {"Kelas": k, "Probabilitas (%)": round(v * 100.0, 2)}
                        for k, v in pred_output["probabilities"].items()
                    ]
                ).sort_values("Probabilitas (%)", ascending=False)
                st.dataframe(prob_df, width="stretch", hide_index=True)
        else:
            st.success(f"Hasil Prediksi Nilai: **{pred_output['prediction']:.4f}**")


def main() -> None:
    """Entry point utama aplikasi Streamlit."""
    render_header()
    try:
        df, dataset_key = load_active_dataset()
    except Exception as exc:
        st.error(f"Gagal membaca dataset: {exc}")
        return

    if df.empty:
        st.warning("Dataset yang dimuat tidak memiliki baris data.")
        return

    render_eda_section(df)
    render_modeling_and_evaluation(df, dataset_key)


if __name__ == "__main__":
    main()
