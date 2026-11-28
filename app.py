import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import streamlit as st

from src import config, inference

st.set_page_config(page_title="Rice Classifier", page_icon="🌾", layout="wide")
sns.set_theme(style="whitegrid")

PALETTE = {"Cammeo": "#4C78A8", "Osmancik": "#F58518"}

INPUT_SPEC = {
    "Area": ("Area (piksel)", "%.0f", 1.0),
    "Perimeter": ("Perimeter (piksel)", "%.4f", 1.0),
    "Major_Axis_Length": ("Major Axis Length (piksel)", "%.4f", 1.0),
    "Minor_Axis_Length": ("Minor Axis Length (piksel)", "%.4f", 1.0),
    "Eccentricity": ("Eccentricity (rasio 0-1)", "%.6f", 0.01),
    "Convex_Area": ("Convex Area (piksel)", "%.0f", 1.0),
    "Extent": ("Extent (rasio 0-1)", "%.6f", 0.01),
}

FIGURES = [
    ("Perbandingan metrik", "model_comparison.png"),
    ("Confusion matrix", "confusion_matrices.png"),
    ("Kurva ROC", "roc_curves.png"),
    ("Feature importance", "feature_importance.png"),
]


@st.cache_resource
def get_model():
    return inference.load_model()


@st.cache_data
def get_metadata() -> dict:
    return inference.load_metadata()


@st.cache_data
def get_csv(path: str) -> pd.DataFrame:
    return pd.read_csv(path)


@st.cache_data
def get_confusions() -> dict:
    return json.loads(config.CONFUSION_PATH.read_text())


def load_sample(label: str) -> None:
    test = get_csv(str(config.TEST_CSV))
    row = test[test[config.TARGET] == label].sample(1).iloc[0]
    for feature in config.FEATURES:
        st.session_state[f"in_{feature}"] = float(row[feature])
    st.session_state["sample_ref"] = (
        row[config.TARGET],
        [float(row[f]) for f in config.FEATURES],
    )


def render_inputs(stats: dict) -> dict:
    for feature in config.FEATURES:
        key = f"in_{feature}"
        if key not in st.session_state:
            st.session_state[key] = float(stats[feature]["median"])

    values = {}
    columns = st.columns(2)
    for i, feature in enumerate(config.FEATURES):
        label, fmt, step = INPUT_SPEC[feature]
        bounded = feature in ("Eccentricity", "Extent")
        with columns[i % 2]:
            values[feature] = st.number_input(
                label,
                min_value=0.0,
                max_value=1.0 if bounded else None,
                step=step,
                format=fmt,
                key=f"in_{feature}",
            )
    return values


def single_sample_tab(model, stats: dict) -> None:
    left, right = st.columns([3, 2], gap="large")

    with left:
        st.markdown("**Muat contoh dari data uji**")
        buttons = st.columns(len(config.CLASSES))
        for col, label in zip(buttons, config.CLASSES):
            col.button(f"Sampel {label}", on_click=load_sample, args=(label,))
        values = render_inputs(stats)
        submitted = st.button("Klasifikasikan", type="primary")

    with right:
        st.subheader("Hasil")
        if not submitted:
            st.info("Isi nilai pada form, lalu klik Klasifikasikan.")
            return

        row = pd.DataFrame([values])
        problems, warnings = inference.check_features(row, stats)
        if problems:
            for message in problems:
                st.error(message)
            return
        for message in warnings:
            st.warning(message)

        result = inference.predict(model, row).iloc[0]
        st.metric("Varietas terprediksi", result["Predicted_Class"])
        for label in model.classes_:
            p = float(result[f"Prob_{label}"])
            st.progress(p, text=f"{label}: {p:.1%}")
        st.caption(
            "Probabilitas merupakan estimasi model yang belum dikalibrasi, bukan jaminan "
            "kebenaran. Pada KNN, nilai ini pada dasarnya proporsi tetangga terdekat per kelas."
        )

        ref = st.session_state.get("sample_ref")
        current = [values[f] for f in config.FEATURES]
        if ref and np.allclose(ref[1], current, rtol=1e-4, atol=1e-4):
            st.caption(f"Label aktual sampel ini pada data uji: {ref[0]}")


def batch_tab(model, stats: dict) -> None:
    st.write("Unggah file CSV atau Excel (.xlsx, sheet pertama) dengan kolom: "
             + ", ".join(f"`{f}`" for f in config.FEATURES))

    template = get_csv(str(config.TEST_CSV))[config.FEATURES].head(10)
    st.download_button(
        "Unduh contoh CSV", template.to_csv(index=False), "contoh_input.csv", "text/csv"
    )

    uploaded = st.file_uploader("File CSV atau Excel", type=["csv", "xlsx"])
    if uploaded is None:
        return

    try:
        if uploaded.name.lower().endswith(".xlsx"):
            df = pd.read_excel(uploaded)
        else:
            df = pd.read_csv(uploaded, sep=None, engine="python")
    except Exception:
        st.error("File tidak dapat dibaca. Pastikan formatnya CSV atau Excel (.xlsx).")
        return

    problems, warnings = inference.check_features(df, stats)
    if problems:
        for message in problems:
            st.error(message)
        return
    for message in warnings:
        st.warning(message)

    result = inference.predict(model, df)
    counts = result["Predicted_Class"].value_counts()

    metrics = st.columns(len(model.classes_) + 1)
    metrics[0].metric("Jumlah baris", len(result))
    for col, label in zip(metrics[1:], model.classes_):
        col.metric(f"Prediksi {label}", int(counts.get(label, 0)))

    if config.TARGET in result.columns:
        match = (result[config.TARGET] == result["Predicted_Class"]).mean()
        st.metric("Kesesuaian dengan kolom Class pada file", f"{match:.2%}")

    st.dataframe(result)
    st.download_button(
        "Unduh hasil prediksi", result.to_csv(index=False), "hasil_prediksi.csv", "text/csv"
    )


def page_prediction(model, meta: dict) -> None:
    st.title("Prediksi Varietas Beras")
    st.caption(
        "Input berupa tujuh fitur morfologi hasil ekstraksi citra, bukan foto beras. "
        "Fitur ukuran (Area, Perimeter, panjang sumbu, Convex Area) berbasis piksel, "
        "sedangkan Eccentricity dan Extent merupakan rasio tanpa satuan."
    )
    tab_single, tab_batch = st.tabs(["Satu sampel", "Unggah CSV"])
    with tab_single:
        single_sample_tab(model, meta["feature_stats"])
    with tab_batch:
        batch_tab(model, meta["feature_stats"])


def page_evaluation(meta: dict) -> None:
    st.title("Evaluasi Model")
    results = get_csv(str(config.RESULTS_PATH))
    metrics = meta["metrics"]

    st.subheader(f"Model terpilih: {meta['best_model']}")
    columns = st.columns(6)
    columns[0].metric("CV F1 macro", f"{metrics['CV_F1_Macro_Tuned']:.4f}")
    columns[1].metric("Std CV F1", f"{metrics['CV_F1_Std']:.4f}")
    columns[2].metric("Accuracy (uji)", f"{metrics['Test_Accuracy']:.4f}")
    columns[3].metric("Precision macro (uji)", f"{metrics['Test_Precision_Macro']:.4f}")
    columns[4].metric("Recall macro (uji)", f"{metrics['Test_Recall_Macro']:.4f}")
    columns[5].metric("F1 macro (uji)", f"{metrics['Test_F1_Macro']:.4f}")
    st.caption(
        "Model dipilih berdasarkan CV F1 macro pada data latih. "
        "Data uji hanya digunakan untuk evaluasi akhir."
    )
    if "Within_1_Std_Of_Best" in results.columns:
        close = results.loc[
            results["Within_1_Std_Of_Best"] & ~results["Selected"], "Algorithm"
        ].tolist()
        if close:
            st.info(
                f"Selisih CV F1 antara {meta['best_model']} dan {', '.join(close)} berada dalam "
                f"satu standar deviasi antar-fold ({metrics['CV_F1_Std']:.4f}). Perbedaan "
                "tersebut kecil, sehingga model-model ini sebaiknya dibaca setara pada data "
                "latih; urutan hasil pada data uji dapat berbeda."
            )

    st.subheader("Perbandingan algoritma")
    st.dataframe(results.drop(columns=["Best_Params"]), hide_index=True)
    with st.expander("Parameter terbaik hasil tuning"):
        st.dataframe(results[["Algorithm", "Best_Params"]], hide_index=True)

    available = [(t, n) for t, n in FIGURES if (config.FIGURES_DIR / n).exists()]
    if available:
        tabs = st.tabs([title for title, _ in available])
        for tab, (_, name) in zip(tabs, available):
            with tab:
                st.image(str(config.FIGURES_DIR / name))

    st.subheader("Detail per algoritma")
    name = st.selectbox("Algoritma", results["Algorithm"].tolist(), index=int(results["Selected"].idxmax()))
    reports = get_csv(str(config.CLASS_REPORT_PATH))
    st.dataframe(
        reports[reports["Algorithm"] == name].drop(columns=["Algorithm"]),
        hide_index=True,
    )
    matrix = pd.DataFrame(
        get_confusions()[name],
        index=[f"Aktual {c}" for c in config.CLASSES],
        columns=[f"Prediksi {c}" for c in config.CLASSES],
    )
    st.dataframe(matrix)


def page_dataset(meta: dict) -> None:
    st.title("Dataset")
    df = get_csv(str(config.CLEAN_CSV))
    quality = meta["data_quality"]

    columns = st.columns(5)
    columns[0].metric("Total sampel", f"{len(df):,}")
    columns[1].metric("Fitur", len(config.FEATURES))
    columns[2].metric("Kelas", len(config.CLASSES))
    columns[3].metric("Missing value", quality["missing_total"])
    columns[4].metric("Baris duplikat", quality["duplicate_rows"])

    counts = df[config.TARGET].value_counts().reindex(config.CLASSES)
    left, right = st.columns([2, 1])
    with left:
        st.subheader("Distribusi kelas")
        st.bar_chart(counts)
    with right:
        st.subheader("Proporsi")
        share = (counts / counts.sum()).rename("Proporsi").to_frame()
        share["Jumlah"] = counts
        share["Proporsi"] = share["Proporsi"].map("{:.2%}".format)
        st.dataframe(share)

    st.subheader("Distribusi fitur per kelas")
    feature = st.selectbox("Fitur", config.FEATURES)
    fig, ax = plt.subplots(figsize=(8, 3.5))
    sns.histplot(
        data=df, x=feature, hue=config.TARGET, palette=PALETTE, kde=True,
        stat="density", common_norm=False, element="step", ax=ax,
    )
    st.pyplot(fig)
    plt.close(fig)

    st.subheader("Rata-rata fitur per kelas")
    st.dataframe(
        df.groupby(config.TARGET)[config.FEATURES].mean().T.round(3),
    )

    st.subheader("Korelasi antarfitur")
    fig, ax = plt.subplots(figsize=(7, 5.5))
    sns.heatmap(df[config.FEATURES].corr(), annot=True, fmt=".2f", cmap="coolwarm",
                vmin=-1, vmax=1, square=True, ax=ax)
    st.pyplot(fig)
    plt.close(fig)

    st.subheader("Contoh data")
    st.dataframe(df.head(10), hide_index=True)

    st.subheader("Sumber dan batasan")
    st.markdown(
        "Dataset *Rice (Cammeo and Osmancik)*, UCI Machine Learning Repository "
        "(Cinar & Koklu, 2019). Fitur diekstrak dari citra biji beras yang diambil dalam kondisi "
        "terkontrol; fitur ukuran berbasis piksel, sedangkan Eccentricity dan Extent adalah rasio "
        "tanpa satuan. Model hanya dilatih untuk dua "
        "varietas ini dan tidak dapat mengenali varietas lain."
    )


def main() -> None:
    missing = inference.missing_artifacts()
    if missing:
        st.error("File hasil training belum tersedia: " + ", ".join(missing))
        st.code("python -m src.train", language="bash")
        st.stop()

    model = get_model()
    meta = get_metadata()

    st.sidebar.title("Rice Classifier")
    st.sidebar.caption("Klasifikasi varietas Cammeo dan Osmancik")
    page = st.sidebar.radio("Menu", ["Prediksi", "Evaluasi Model", "Dataset"])
    st.sidebar.divider()
    st.sidebar.caption(f"Model aktif: {meta['best_model']}")

    if page == "Prediksi":
        page_prediction(model, meta)
    elif page == "Evaluasi Model":
        page_evaluation(meta)
    else:
        page_dataset(meta)


main()
