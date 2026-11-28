import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from src import config, preprocess

sns.set_theme(style="whitegrid")
PALETTE = {"Cammeo": "#4C78A8", "Osmancik": "#F58518"}


def _save(fig, name: str) -> None:
    config.FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(config.FIGURES_DIR / name, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_class_distribution(df: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=(5, 4))
    order = config.CLASSES
    sns.countplot(data=df, x=config.TARGET, order=order, hue=config.TARGET,
                  palette=PALETTE, legend=False, ax=ax)
    for container in ax.containers:
        ax.bar_label(container, padding=2)
    ax.set_xlabel("")
    ax.set_ylabel("Jumlah sampel")
    ax.set_title("Distribusi kelas")
    _save(fig, "eda_class_distribution.png")


def plot_distributions(df: pd.DataFrame) -> None:
    fig, axes = plt.subplots(2, 4, figsize=(16, 7))
    axes = axes.ravel()
    for ax, feature in zip(axes, config.FEATURES):
        sns.histplot(data=df, x=feature, hue=config.TARGET, palette=PALETTE,
                     kde=True, stat="density", common_norm=False,
                     element="step", ax=ax)
        ax.set_ylabel("")
        if ax.get_legend() is not None and feature != config.FEATURES[0]:
            ax.get_legend().remove()
    axes[-1].axis("off")
    _save(fig, "eda_feature_distributions.png")


def plot_boxplots(df: pd.DataFrame) -> None:
    fig, axes = plt.subplots(2, 4, figsize=(16, 7))
    axes = axes.ravel()
    for ax, feature in zip(axes, config.FEATURES):
        sns.boxplot(data=df, x=config.TARGET, y=feature, order=config.CLASSES,
                    hue=config.TARGET, palette=PALETTE, legend=False, ax=ax)
        ax.set_xlabel("")
    axes[-1].axis("off")
    _save(fig, "eda_feature_boxplots.png")


def plot_correlation(df: pd.DataFrame) -> pd.DataFrame:
    corr = df[config.FEATURES].corr()
    fig, ax = plt.subplots(figsize=(8, 6.5))
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", vmin=-1, vmax=1,
                square=True, ax=ax)
    ax.set_title("Korelasi antarfitur")
    _save(fig, "eda_correlation_heatmap.png")
    return corr


def top_correlated_pairs(corr: pd.DataFrame, n: int = 5) -> pd.DataFrame:
    mask = np.triu(np.ones(corr.shape, dtype=bool), k=1)
    pairs = corr.where(mask).stack().rename("correlation").reset_index()
    pairs.columns = ["Feature_1", "Feature_2", "Correlation"]
    order = pairs["Correlation"].abs().sort_values(ascending=False).index
    return pairs.loc[order].head(n).round(4)


def run() -> None:
    raw = preprocess.load_raw()
    df, _ = preprocess.clean_dataset(raw)

    print(f"Ukuran data: {df.shape}")
    print("\nDistribusi kelas:")
    print(df[config.TARGET].value_counts().to_string())

    print("\nStatistik deskriptif:")
    print(df[config.FEATURES].describe().T.round(3).to_string())

    by_class = df.groupby(config.TARGET)[config.FEATURES].mean().T.round(3)
    config.REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    by_class.to_csv(config.REPORTS_DIR / "eda_mean_by_class.csv")
    print("\nRata-rata fitur per kelas:")
    print(by_class.to_string())

    plot_class_distribution(df)
    plot_distributions(df)
    plot_boxplots(df)
    corr = plot_correlation(df)

    print("\nPasangan fitur dengan korelasi tertinggi:")
    print(top_correlated_pairs(corr).to_string(index=False))
    print(f"\nGrafik disimpan di {config.FIGURES_DIR.relative_to(config.ROOT)}")


if __name__ == "__main__":
    run()
