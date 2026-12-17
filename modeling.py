"""Modul preprocessing, pelatihan model ML, evaluasi metrik, dan prediksi data baru."""

import inspect
from dataclasses import dataclass, field
from typing import Any, Optional

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    r2_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder, OneHotEncoder, StandardScaler

from src.eda import split_feature_types


@dataclass
class ModelConfig:
    """Konfigurasi pelatihan model dari kontrol UI."""

    target_col: str
    feature_cols: list[str]
    task_type: str  # "classification" atau "regression"
    model_name: str
    test_size: float = 0.2
    random_state: int = 42
    n_estimators: int = 100
    max_depth: Optional[int] = None
    c_value: float = 1.0


@dataclass
class TrainingResult:
    """Kumpulan hasil pelatihan, metrik evaluasi, dan metadata untuk prediksi baru."""

    pipeline: Pipeline
    task_type: str
    model_name: str
    feature_cols: list[str]
    numeric_cols: list[str]
    categorical_cols: list[str]
    metrics: dict[str, float]
    y_test: np.ndarray
    y_pred: np.ndarray
    train_rows: int
    test_rows: int
    dropped_target_na: int
    warnings: list[str] = field(default_factory=list)
    class_names: Optional[list[str]] = None
    label_encoder: Optional[LabelEncoder] = None
    confusion_mat: Optional[np.ndarray] = None
    classification_report_text: Optional[str] = None
    classification_report_df: Optional[pd.DataFrame] = None


def infer_task_type(series: pd.Series) -> str:
    """Menentukan otomatis apakah kolom target cocok untuk klasifikasi atau regresi."""
    if not pd.api.types.is_numeric_dtype(series) or pd.api.types.is_bool_dtype(series):
        return "classification"

    clean = series.dropna()
    if clean.empty:
        return "classification"

    unique_count = clean.nunique()
    is_integer_like = bool(np.all(np.isclose(clean.to_numpy(dtype=float) % 1.0, 0.0)))
    if unique_count <= 10 and (is_integer_like or unique_count <= 5):
        return "classification"
    return "regression"


def _sanitize_feature_frame(
    df: pd.DataFrame, numeric_cols: list[str], categorical_cols: list[str]
) -> pd.DataFrame:
    """Menyeragamkan tipe fitur dan nilai NaN agar aman bagi scikit-learn di pandas 2.x/3.x."""
    clean_df = df.copy()
    for col in numeric_cols:
        clean_df[col] = pd.to_numeric(clean_df[col], errors="coerce")
    for col in categorical_cols:
        series_obj = clean_df[col].astype("object")
        clean_df[col] = series_obj.where(pd.notna(series_obj), np.nan)
    return clean_df


def _build_preprocessor(numeric_cols: list[str], categorical_cols: list[str]) -> ColumnTransformer:
    """Membangun ColumnTransformer dengan imputasi & encoding aman terhadap kategori baru."""
    transformers = []

    if numeric_cols:
        numeric_pipeline = Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
            ]
        )
        transformers.append(("num", numeric_pipeline, numeric_cols))

    if categorical_cols:
        categorical_pipeline = Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="most_frequent")),
                ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
            ]
        )
        transformers.append(("cat", categorical_pipeline, categorical_cols))

    return ColumnTransformer(transformers=transformers, remainder="drop")


def _build_estimator(config: ModelConfig) -> Any:
    """Membuat instance estimator sesuai jenis tugas dan pilihan model."""
    if config.task_type == "classification":
        if config.model_name == "Logistic Regression":
            # Gunakan parameter alpha pada scikit-learn >= 1.10 agar bebas FutureWarning, fallback ke C untuk versi lama
            lr_params = inspect.signature(LogisticRegression.__init__).parameters
            if "alpha" in lr_params:
                return LogisticRegression(
                    alpha=1.0 / max(config.c_value, 1e-9),
                    max_iter=1000,
                    random_state=config.random_state,
                )
            return LogisticRegression(C=config.c_value, max_iter=1000, random_state=config.random_state)
        return RandomForestClassifier(
            n_estimators=config.n_estimators,
            max_depth=config.max_depth,
            random_state=config.random_state,
        )

    if config.model_name == "Linear Regression":
        return LinearRegression()
    return RandomForestRegressor(
        n_estimators=config.n_estimators,
        max_depth=config.max_depth,
        random_state=config.random_state,
    )


def train_and_evaluate(df: pd.DataFrame, config: ModelConfig) -> TrainingResult:
    """Menjalankan preprocessing, train-test split, training model, dan evaluasi metrik."""
    if not config.feature_cols:
        raise ValueError("Pilih minimal satu kolom fitur sebelum melatih model.")
    if config.target_col in config.feature_cols:
        raise ValueError("Kolom target tidak boleh dimasukkan sebagai fitur.")

    warnings: list[str] = []
    selected_cols = [*config.feature_cols, config.target_col]
    work_df = df[selected_cols].copy()

    initial_rows = len(work_df)
    work_df = work_df.dropna(subset=[config.target_col]).reset_index(drop=True)
    dropped_target_na = initial_rows - len(work_df)
    if dropped_target_na > 0:
        warnings.append(f"{dropped_target_na} baris dihapus karena kolom target bernilai kosong (NaN).")

    if len(work_df) < 10:
        raise ValueError("Jumlah baris valid terlalu sedikit (< 10) untuk dilakukan train-test split.")

    x_raw = work_df[config.feature_cols].copy()
    numeric_cols, categorical_cols = split_feature_types(x_raw)
    if not numeric_cols and not categorical_cols:
        raise ValueError("Tidak ada fitur valid yang dapat diproses.")

    x_clean = _sanitize_feature_frame(x_raw, numeric_cols, categorical_cols)
    y_raw = work_df[config.target_col]

    label_encoder: Optional[LabelEncoder] = None
    class_names: Optional[list[str]] = None
    stratify_target: Optional[np.ndarray] = None

    if config.task_type == "classification":
        y_str = y_raw.astype(str).str.strip()
        if y_str.nunique() < 2:
            raise ValueError("Kolom target klasifikasi harus memiliki minimal 2 kelas unik.")

        label_encoder = LabelEncoder()
        y_encoded = label_encoder.fit_transform(y_str)
        class_names = [str(cls) for cls in label_encoder.classes_]

        class_counts = pd.Series(y_encoded).value_counts()
        min_class_count = int(class_counts.min())
        expected_test_rows = max(1, int(round(len(work_df) * config.test_size)))

        if min_class_count >= 2 and expected_test_rows >= len(class_names):
            stratify_target = y_encoded
        else:
            warnings.append(
                "Stratified split dinonaktifkan otomatis karena ada kelas dengan jumlah sampel < 2 "
                "atau ukuran data uji lebih kecil dari jumlah kelas."
            )
    else:
        y_numeric = pd.to_numeric(y_raw, errors="coerce")
        valid_mask = y_numeric.notna()
        if not bool(valid_mask.all()):
            non_num_dropped = int((~valid_mask).sum())
            warnings.append(f"{non_num_dropped} baris target non-numerik dihapus untuk mode regresi.")
            x_clean = x_clean.loc[valid_mask].reset_index(drop=True)
            y_numeric = y_numeric.loc[valid_mask].reset_index(drop=True)
        if len(y_numeric) < 10:
            raise ValueError("Jumlah data numerik valid (< 10) tidak cukup untuk pelatihan regresi.")
        y_encoded = y_numeric.to_numpy(dtype=float)

    x_train, x_test, y_train, y_test = train_test_split(
        x_clean,
        y_encoded,
        test_size=config.test_size,
        random_state=config.random_state,
        stratify=stratify_target,
    )

    preprocessor = _build_preprocessor(numeric_cols, categorical_cols)
    estimator = _build_estimator(config)
    pipeline = Pipeline(steps=[("preprocessor", preprocessor), ("model", estimator)])
    pipeline.fit(x_train, y_train)
    y_pred = pipeline.predict(x_test)

    if config.task_type == "classification":
        assert class_names is not None
        label_indices = np.arange(len(class_names))
        metrics = {
            "Accuracy": float(accuracy_score(y_test, y_pred)),
            "Precision (Weighted)": float(precision_score(y_test, y_pred, average="weighted", zero_division=0)),
            "Recall (Weighted)": float(recall_score(y_test, y_pred, average="weighted", zero_division=0)),
            "F1-Score (Weighted)": float(f1_score(y_test, y_pred, average="weighted", zero_division=0)),
        }
        cm = confusion_matrix(y_test, y_pred, labels=label_indices)
        report_text = classification_report(
            y_test,
            y_pred,
            labels=label_indices,
            target_names=class_names,
            zero_division=0,
        )
        report_dict = classification_report(
            y_test,
            y_pred,
            labels=label_indices,
            target_names=class_names,
            zero_division=0,
            output_dict=True,
        )
        report_df = pd.DataFrame(report_dict).T.round(3)

        return TrainingResult(
            pipeline=pipeline,
            task_type=config.task_type,
            model_name=config.model_name,
            feature_cols=config.feature_cols,
            numeric_cols=numeric_cols,
            categorical_cols=categorical_cols,
            metrics=metrics,
            y_test=y_test,
            y_pred=y_pred,
            train_rows=len(x_train),
            test_rows=len(x_test),
            dropped_target_na=dropped_target_na,
            warnings=warnings,
            class_names=class_names,
            label_encoder=label_encoder,
            confusion_mat=cm,
            classification_report_text=report_text,
            classification_report_df=report_df,
        )

    rmse_val = float(np.sqrt(mean_squared_error(y_test, y_pred)))
    metrics = {
        "MAE": float(mean_absolute_error(y_test, y_pred)),
        "RMSE": rmse_val,
        "R2 Score": float(r2_score(y_test, y_pred)),
    }
    return TrainingResult(
        pipeline=pipeline,
        task_type=config.task_type,
        model_name=config.model_name,
        feature_cols=config.feature_cols,
        numeric_cols=numeric_cols,
        categorical_cols=categorical_cols,
        metrics=metrics,
        y_test=y_test,
        y_pred=y_pred,
        train_rows=len(x_train),
        test_rows=len(x_test),
        dropped_target_na=dropped_target_na,
        warnings=warnings,
    )


def plot_confusion_matrix(cm: np.ndarray, class_names: list[str]) -> plt.Figure:
    """Memvisualisasikan Confusion Matrix dengan anotasi angka pada setiap sel."""
    n_classes = len(class_names)
    fig_size = max(4.8, min(8.5, n_classes * 1.15 + 1.5))
    fig, ax = plt.subplots(figsize=(fig_size, fig_size * 0.85))

    im = ax.imshow(cm, cmap="Blues", aspect="auto")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    ax.set_xticks(np.arange(n_classes))
    ax.set_yticks(np.arange(n_classes))
    ax.set_xticklabels(class_names, rotation=25, ha="right", fontsize=9)
    ax.set_yticklabels(class_names, fontsize=9)

    threshold = cm.max() / 2.0 if cm.size > 0 else 0
    for i in range(n_classes):
        for j in range(n_classes):
            val = int(cm[i, j])
            color = "white" if val > threshold else "#0F172A"
            ax.text(j, i, str(val), ha="center", va="center", color=color, fontweight="bold")

    ax.set_xlabel("Label Prediksi", fontsize=10)
    ax.set_ylabel("Label Aktual", fontsize=10)
    ax.set_title("Confusion Matrix", fontsize=11, fontweight="bold")
    fig.tight_layout()
    return fig


def plot_regression_predictions(y_true: np.ndarray, y_pred: np.ndarray) -> plt.Figure:
    """Membuat scatter plot nilai aktual vs prediksi untuk evaluasi regresi."""
    fig, ax = plt.subplots(figsize=(6.2, 4.5))
    ax.scatter(y_true, y_pred, color="#2563EB", alpha=0.75, edgecolor="white", s=45)

    min_val = float(min(np.min(y_true), np.min(y_pred)))
    max_val = float(max(np.max(y_true), np.max(y_pred)))
    ax.plot([min_val, max_val], [min_val, max_val], color="#DC2626", linestyle="--", linewidth=1.4, label="Prediksi Ideal (y = x)")

    ax.set_xlabel("Nilai Aktual")
    ax.set_ylabel("Nilai Prediksi")
    ax.set_title("Nilai Aktual vs Prediksi", fontsize=11, fontweight="bold")
    ax.legend(frameon=False)
    ax.grid(True, linestyle="--", alpha=0.25)
    fig.tight_layout()
    return fig


def predict_single_sample(result: TrainingResult, input_data: dict[str, Any]) -> dict[str, Any]:
    """Melakukan prediksi untuk satu sampel input baru dari UI Streamlit."""
    row_df = pd.DataFrame([input_data], columns=result.feature_cols)
    row_clean = _sanitize_feature_frame(row_df, result.numeric_cols, result.categorical_cols)
    raw_pred = result.pipeline.predict(row_clean)[0]

    if result.task_type == "classification" and result.label_encoder is not None:
        pred_label = str(result.label_encoder.inverse_transform([int(raw_pred)])[0])
        probabilities: Optional[dict[str, float]] = None
        if hasattr(result.pipeline, "predict_proba"):
            proba_vals = result.pipeline.predict_proba(row_clean)[0]
            model_classes = result.pipeline.named_steps["model"].classes_
            probabilities = {
                str(result.label_encoder.inverse_transform([int(cls_idx)])[0]): float(prob)
                for cls_idx, prob in zip(model_classes, proba_vals)
            }
        return {"prediction": pred_label, "probabilities": probabilities}

    return {"prediction": float(raw_pred), "probabilities": None}
