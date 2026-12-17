"""Modul Exploratory Data Analysis (EDA) dan visualisasi standar berbasis Matplotlib."""

from typing import Optional

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def split_feature_types(df: pd.DataFrame) -> tuple[list[str], list[str]]:
    """Memisahkan kolom numerik dan kategorikal secara aman untuk pandas 2.x/3.x."""
    numeric_cols: list[str] = []
    categorical_cols: list[str] = []

    for col in df.columns:
        if pd.api.types.is_numeric_dtype(df[col]) and not pd.api.types.is_bool_dtype(df[col]):
            numeric_cols.append(col)
        else:
            categorical_cols.append(col)

    return numeric_cols, categorical_cols


def build_column_summary(df: pd.DataFrame) -> pd.DataFrame:
    """Menyusun tabel ringkasan tipe data, jumlah missing values, dan unique values."""
    total_rows = max(len(df), 1)
    missing_counts = df.isna().sum()

    summary = pd.DataFrame(
        {
            "Kolom": df.columns,
            "Tipe Data": [str(dtype) for dtype in df.dtypes],
            "Missing Values": [int(missing_counts[col]) for col in df.columns],
            "Missing (%)": [round(float(missing_counts[col]) / total_rows * 100.0, 2) for col in df.columns],
            "Unique Values": [int(df[col].nunique(dropna=True)) for col in df.columns],
        }
    )
    return summary


def get_numeric_summary(df: pd.DataFrame) -> pd.DataFrame:
    """Mengembalikan statistik deskriptif untuk kolom numerik."""
    numeric_cols, _ = split_feature_types(df)
    if not numeric_cols:
        return pd.DataFrame()
    return df[numeric_cols].describe().T.round(3)


def get_categorical_summary(df: pd.DataFrame) -> pd.DataFrame:
    """Mengembalikan statistik deskriptif untuk kolom kategorikal/non-numerik."""
    _, categorical_cols = split_feature_types(df)
    if not categorical_cols:
        return pd.DataFrame()
    return df[categorical_cols].astype("object").describe().T


def plot_feature_distribution(df: pd.DataFrame, column: str, bins: int = 20) -> plt.Figure:
    """Membuat histogram untuk fitur numerik atau bar chart untuk fitur kategorikal."""
    fig, ax = plt.subplots(figsize=(7, 4))
    series = df[column]

    if pd.api.types.is_numeric_dtype(series) and not pd.api.types.is_bool_dtype(series):
        clean_vals = series.dropna()
        if clean_vals.empty:
            ax.text(0.5, 0.5, "Semua nilai kosong (NaN)", ha="center", va="center")
        else:
            ax.hist(clean_vals, bins=bins, color="#2563EB", edgecolor="white", alpha=0.85)
            mean_val = float(clean_vals.mean())
            median_val = float(clean_vals.median())
            ax.axvline(mean_val, color="#DC2626", linestyle="--", linewidth=1.4, label=f"Mean: {mean_val:.2f}")
            ax.axvline(median_val, color="#059669", linestyle=":", linewidth=1.6, label=f"Median: {median_val:.2f}")
            ax.legend(frameon=False, fontsize=9)
        ax.set_ylabel("Frekuensi")
    else:
        counts = series.fillna("Missing").astype(str).value_counts().head(15)
        labels = counts.index.tolist()[::-1]
        values = counts.values.tolist()[::-1]
        ax.barh(labels, values, color="#0EA5E9", alpha=0.88)
        ax.set_xlabel("Jumlah")
        for idx, val in enumerate(values):
            ax.text(val, idx, f" {val}", va="center", fontsize=8.5)

    ax.set_title(f"Distribusi Fitur: {column}", fontsize=11, fontweight="bold")
    ax.grid(axis="both", linestyle="--", alpha=0.25)
    fig.tight_layout()
    return fig


def plot_correlation_heatmap(df: pd.DataFrame) -> Optional[plt.Figure]:
    """Membuat heatmap korelasi fitur numerik (mengembalikan None jika kolom numerik < 2)."""
    numeric_cols, _ = split_feature_types(df)
    if len(numeric_cols) < 2:
        return None

    corr = df[numeric_cols].corr(numeric_only=True)
    if corr.empty:
        return None

    n_cols = len(corr.columns)
    fig_size = max(5.5, min(10.0, n_cols * 0.95))
    fig, ax = plt.subplots(figsize=(fig_size, fig_size * 0.85))

    im = ax.imshow(corr.values, cmap="coolwarm", vmin=-1.0, vmax=1.0, aspect="auto")
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.ax.tick_params(labelsize=8.5)

    ax.set_xticks(np.arange(n_cols))
    ax.set_yticks(np.arange(n_cols))
    ax.set_xticklabels(corr.columns, rotation=35, ha="right", fontsize=8.5)
    ax.set_yticklabels(corr.columns, fontsize=8.5)

    for i in range(n_cols):
        for j in range(n_cols):
            val = corr.values[i, j]
            text = "-" if np.isnan(val) else f"{val:.2f}"
            text_color = "white" if not np.isnan(val) and abs(val) > 0.55 else "#1E293B"
            ax.text(j, i, text, ha="center", va="center", color=text_color, fontsize=8)

    ax.set_title("Heatmap Korelasi Fitur Numerik", fontsize=11, fontweight="bold", pad=10)
    fig.tight_layout()
    return fig
