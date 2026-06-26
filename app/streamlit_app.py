from __future__ import annotations

import json
from io import BytesIO
from pathlib import Path
from typing import Any

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

from src.config import settings
from src.explainability.explainer import ModelExplainer
from src.prediction.predictor import PredictionService
from src.preprocessing.preprocessor import BiosignalPreprocessor
from src.training.trainer import ModelTrainer
from src.utils.validation import load_tabular_file

APP_TITLE = "Stress Detection System"
DEFAULT_FIELDS = ["hr", "eda", "eeg", "emg"]

preprocessor = BiosignalPreprocessor()
trainer = ModelTrainer()
predictor = PredictionService()
explainer = ModelExplainer()


def run_app() -> None:
    st.sidebar.title(APP_TITLE)
    st.sidebar.caption("Biosignal-based stress analytics")
    dark_mode = st.sidebar.toggle("Dark mode", value=True)
    _apply_theme(dark_mode)

    st.title(APP_TITLE)
    st.caption("Streamlit front end for biosignal preprocessing, machine learning, prediction, and explainability")

    pages = [
        "Home",
        "Dataset Upload",
        "Visualization",
        "Model Training",
        "Prediction",
        "Explainability",
        "Reports",
    ]
    page = st.sidebar.radio("Navigation", pages)

    if page == "Home":
        _render_home()
    elif page == "Dataset Upload":
        _render_dataset_upload()
    elif page == "Visualization":
        _render_visualization()
    elif page == "Model Training":
        _render_training()
    elif page == "Prediction":
        _render_prediction()
    elif page == "Explainability":
        _render_explainability()
    elif page == "Reports":
        _render_reports()


def _apply_theme(dark_mode: bool) -> None:
    bg = "#0b1220" if dark_mode else "#f8fafc"
    panel = "#111827" if dark_mode else "#ffffff"
    text = "#e5e7eb" if dark_mode else "#0f172a"
    muted = "#94a3b8" if dark_mode else "#475569"
    border = "#1f2937" if dark_mode else "#e2e8f0"
    accent = "#38bdf8"
    st.markdown(
        f"""
        <style>
          .stApp {{
            background: linear-gradient(180deg, {bg} 0%, {panel} 100%);
            color: {text};
          }}
          .block-container {{
            padding-top: 1.25rem;
            padding-bottom: 2rem;
          }}
          [data-testid="stSidebar"] {{
            background: {panel};
            border-right: 1px solid {border};
          }}
          .sd-card {{
            background: {panel};
            border: 1px solid {border};
            border-radius: 18px;
            padding: 1rem 1.2rem;
            box-shadow: 0 10px 30px rgba(0,0,0,0.08);
          }}
          .sd-muted {{ color: {muted}; }}
          .sd-pill {{
            display: inline-block;
            padding: 0.2rem 0.65rem;
            border-radius: 999px;
            background: rgba(56, 189, 248, 0.14);
            color: {accent};
            font-size: 0.82rem;
            font-weight: 600;
          }}
        </style>
        """,
        unsafe_allow_html=True,
    )


def _demo_dataset() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "hr": [71, 75, 80, 88, 68, 77, 84, 95, 73, 90, 66, 82],
            "eda": [0.11, 0.13, 0.16, 0.28, 0.10, 0.14, 0.19, 0.31, 0.12, 0.27, 0.09, 0.21],
            "eeg": [1.00, 1.04, 1.10, 1.42, 0.92, 1.06, 1.18, 1.53, 0.98, 1.46, 0.90, 1.23],
            "emg": [0.20, 0.21, 0.24, 0.34, 0.17, 0.20, 0.28, 0.39, 0.19, 0.33, 0.16, 0.26],
            "label": [
                "Low Stress",
                "Low Stress",
                "Moderate Stress",
                "High Stress",
                "Low Stress",
                "Moderate Stress",
                "High Stress",
                "High Stress",
                "Low Stress",
                "High Stress",
                "Low Stress",
                "Moderate Stress",
            ],
        }
    )


def _available_models() -> list[str]:
    if not settings.model_dir.exists():
        return []
    return sorted([item.name for item in settings.model_dir.iterdir() if item.is_dir()])


def _load_uploaded_data(uploaded_file) -> pd.DataFrame:
    content = uploaded_file.getvalue()
    return load_tabular_file(uploaded_file.name, content)


def _describe_dataset(df: pd.DataFrame) -> None:
    left, right, center = st.columns(3)
    left.metric("Rows", f"{len(df):,}")
    right.metric("Columns", f"{df.shape[1]:,}")
    center.metric("Missing values", f"{int(df.isna().sum().sum()):,}")


def _render_home() -> None:
    df = st.session_state.get("dataset_df", _demo_dataset())
    st.markdown('<div class="sd-pill">Overview</div>', unsafe_allow_html=True)
    st.subheader("Web-based stress detection with a clean research workflow")
    st.write(
        "This dashboard supports dataset upload, preprocessing, feature inspection, model training, prediction, explainability, and downloadable reporting."
    )

    c1, c2, c3 = st.columns(3)
    c1.metric("Active models", f"{len(_available_models())}")
    c2.metric("Dataset rows", f"{len(df):,}")
    c3.metric("Signals", "HR / EDA / EEG / EMG")

    st.markdown("### System workflow")
    st.markdown(
        "Upload biosignal data -> Clean and validate -> Extract features -> Train model -> Predict stress level -> View explanations and reports"
    )
    st.info("Use the sidebar to move through the end-to-end pipeline.")

    if "label" in df.columns:
        st.markdown("### Dataset snapshot")
        st.dataframe(df.head(10), use_container_width=True)
    else:
        st.markdown("### Demo signal preview")
        st.dataframe(df.head(10), use_container_width=True)


def _render_dataset_upload() -> None:
    st.subheader("Dataset Upload")
    uploaded = st.file_uploader("Upload CSV, Excel, or JSON", type=["csv", "xlsx", "xls", "json"])
    if uploaded is not None:
        try:
            df = _load_uploaded_data(uploaded)
            st.session_state["dataset_df"] = df.copy()
            st.success(f"Loaded {uploaded.name}")
            _describe_dataset(df)
            st.dataframe(df.head(20), use_container_width=True)

            missing = df.isna().sum().reset_index()
            missing.columns = ["column", "missing_count"]
            st.markdown("### Missing values")
            st.dataframe(missing, use_container_width=True)

            cleaned = preprocessor.clean_dataframe(df)
            st.markdown("### Cleaned preview")
            st.dataframe(cleaned.head(20), use_container_width=True)
            st.download_button(
                "Download cleaned CSV",
                cleaned.to_csv(index=False).encode("utf-8"),
                file_name="cleaned_dataset.csv",
                mime="text/csv",
            )
        except Exception as exc:
            st.error(f"Could not load the dataset: {exc}")
    else:
        df = st.session_state.get("dataset_df", _demo_dataset())
        st.info("No dataset uploaded yet. A demo dataset is shown below.")
        _describe_dataset(df)
        st.dataframe(df.head(20), use_container_width=True)


def _render_visualization() -> None:
    st.subheader("Signal Visualization")
    df = st.session_state.get("dataset_df", _demo_dataset())
    numeric_cols = df.select_dtypes(include="number").columns.tolist()
    if not numeric_cols:
        st.warning("No numeric columns available for visualization.")
        return

    selected = st.multiselect("Select signals to plot", numeric_cols, default=numeric_cols[: min(4, len(numeric_cols))])
    if not selected:
        st.info("Choose one or more numeric columns to visualize.")
        return

    for column in selected:
        fig = px.line(df.reset_index(), x="index", y=column, title=f"{column.upper()} trend")
        st.plotly_chart(fig, use_container_width=True)

    if "label" in df.columns:
        fig = px.histogram(df, x="label", color="label", title="Class distribution")
        st.plotly_chart(fig, use_container_width=True)


def _render_training() -> None:
    st.subheader("Model Training")
    df = st.session_state.get("dataset_df", _demo_dataset())
    if df.empty:
        st.warning("Upload a dataset first.")
        return

    cols = df.columns.tolist()
    default_target = "label" if "label" in cols else cols[-1]
    target_column = st.selectbox("Target column", cols, index=cols.index(default_target))
    algorithm = st.selectbox(
        "Algorithm",
        ["random_forest", "xgboost", "svc", "gradient_boosting", "knn", "lightgbm", "ann", "cnn", "lstm"],
        index=0,
    )
    test_size = st.selectbox("Test split", [0.2, 0.3], index=0)

    if st.button("Train model", type="primary"):
        with st.spinner("Training model..."):
            result = trainer.train(df, target_column=target_column, algorithm=algorithm, test_size=float(test_size))
        st.session_state["last_training_result"] = result.as_dict()
        st.success(f"Training complete: {result.model_name}")
        _show_metric_grid(result.metrics)
        st.plotly_chart(_confusion_matrix_figure(result.metrics.get("confusion_matrix", [])), use_container_width=True)
        st.json(result.as_dict())


def _render_prediction() -> None:
    st.subheader("Prediction")
    models = _available_models()
    if not models:
        st.warning("Train at least one model before predicting.")
        return

    selected_model = st.selectbox("Select trained model", models)
    model_features = _prediction_features(selected_model)
    feature_frame = st.container()

    st.markdown("### Single sample input")
    with feature_frame:
        single_values: dict[str, float] = {}
        cols = st.columns(2)
        for index, feature in enumerate(model_features):
            target_col = cols[index % 2]
            single_values[feature] = target_col.number_input(
                feature.upper(),
                value=float(_default_feature_value(feature)),
                step=0.01,
                format="%.4f",
            )

    uploaded = st.file_uploader("Optional batch file for prediction", type=["csv", "xlsx", "xls", "json"])
    predict_mode = st.radio("Prediction mode", ["Single sample", "Batch upload"], horizontal=True)

    if predict_mode == "Single sample":
        if st.button("Predict stress level", type="primary"):
            with st.spinner("Generating prediction..."):
                result = predictor.predict_records(selected_model, [single_values])
                local = _build_local_explanation(selected_model, single_values)
                comparison = _build_model_comparison(single_values)
            st.session_state["last_single_prediction"] = result
            _show_single_prediction_result(result, local, comparison)

    else:
        if uploaded is not None and st.button("Predict batch", type="primary"):
            with st.spinner("Predicting batch records..."):
                frame = _load_uploaded_data(uploaded)
                results = predictor.predict_batch(selected_model, frame.to_dict(orient="records"))
            st.session_state["last_batch_results"] = results
            _show_batch_prediction_result(results)


def _render_explainability() -> None:
    st.subheader("Explainability")
    models = _available_models()
    if not models:
        st.warning("Train a model first.")
        return

    selected_model = st.selectbox("Select model", models, key="explain_model")
    sample = st.session_state.get("dataset_df", _demo_dataset()).iloc[0].to_dict()
    feature_importance = explainer.feature_importance(selected_model).get("feature_importance", [])
    if feature_importance:
        importance_df = pd.DataFrame(feature_importance).head(20)
        fig = px.bar(importance_df, x="importance", y="feature", orientation="h", title="Global feature importance")
        st.plotly_chart(fig, use_container_width=True)
        st.dataframe(importance_df, use_container_width=True)
    else:
        st.info("Feature importance is not available for this model.")

    local = _build_local_explanation(selected_model, sample)
    if local["available"]:
        st.markdown("### SHAP-style local explanation")
        st.components.v1.html(local["chart_html"], height=500, scrolling=True)
        st.markdown(local["table_html"], unsafe_allow_html=True)
        st.caption(local["note"])


def _render_reports() -> None:
    st.subheader("Reports")
    models = _available_models()
    if not models:
        st.warning("Train a model first.")
        return

    selected_model = st.selectbox("Select model for reporting", models, key="report_model")
    metrics_path = settings.model_dir / selected_model / "metrics.json"
    metrics = json.loads(metrics_path.read_text(encoding="utf-8")) if metrics_path.exists() else {}
    st.json(metrics)

    pdf_bytes = _build_pdf_report(selected_model, metrics)
    st.download_button(
        "Download PDF report",
        pdf_bytes,
        file_name=f"{selected_model}_report.pdf",
        mime="application/pdf",
    )

    if "last_batch_results" in st.session_state:
        batch_df = pd.DataFrame(st.session_state["last_batch_results"])
        st.download_button(
            "Download batch CSV",
            batch_df.to_csv(index=False).encode("utf-8"),
            file_name="batch_predictions.csv",
            mime="text/csv",
        )
        excel_buffer = BytesIO()
        with pd.ExcelWriter(excel_buffer, engine="openpyxl") as writer:
            batch_df.to_excel(writer, index=False, sheet_name="Predictions")
        st.download_button(
            "Download batch Excel",
            excel_buffer.getvalue(),
            file_name="batch_predictions.xlsx",
            mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        )


def _show_metric_grid(metrics: dict[str, Any]) -> None:
    cols = st.columns(4)
    values = [
        ("Accuracy", metrics.get("accuracy", 0.0)),
        ("Precision", metrics.get("precision", 0.0)),
        ("Recall", metrics.get("recall", 0.0)),
        ("F1 Score", metrics.get("f1_score", 0.0)),
    ]
    for col, (label, value) in zip(cols, values):
        col.metric(label, f"{float(value):.4f}")


def _show_single_prediction_result(result: dict[str, Any], local: dict[str, Any], comparison: dict[str, Any]) -> None:
    st.markdown("### Prediction result")
    c1, c2, c3 = st.columns(3)
    c1.metric("Predicted stress level", result.get("predicted_class", "Unknown"))
    confidence = float(result.get("confidence") or 0.0)
    c2.metric("Confidence", f"{confidence * 100:.2f}%")
    c3.metric("Input records", result.get("input_records", 1))

    probs = result.get("probabilities", {})
    if probs:
        prob_df = pd.DataFrame(
            [{"class": label, "probability": float(prob)} for label, prob in probs.items()]
        ).sort_values("probability", ascending=False)
        st.plotly_chart(px.bar(prob_df, x="class", y="probability", color="class", title="Prediction probabilities"), use_container_width=True)
        st.plotly_chart(_confidence_gauge(confidence), use_container_width=True)
        st.dataframe(prob_df.assign(probability_pct=(prob_df["probability"] * 100).round(2)), use_container_width=True)

    if local["available"]:
        st.markdown("### SHAP-style local explanation")
        st.components.v1.html(local["chart_html"], height=480, scrolling=True)
        st.markdown(local["table_html"], unsafe_allow_html=True)
        st.caption(local["note"])

    if comparison["available"]:
        st.markdown("### ANN vs Random Forest comparison")
        st.components.v1.html(comparison["chart_html"], height=420, scrolling=True)
        st.markdown(comparison["table_html"], unsafe_allow_html=True)
        st.caption(comparison["note"])


def _show_batch_prediction_result(results: list[dict[str, Any]]) -> None:
    st.markdown("### Batch prediction result")
    if not results:
        st.warning("No batch predictions were produced.")
        return

    batch_df = pd.DataFrame(results)
    st.dataframe(
        batch_df.assign(confidence_pct=(batch_df["confidence"] * 100).round(2)),
        use_container_width=True,
    )

    summary_cols = st.columns(4)
    summary_cols[0].metric("Rows", f"{len(batch_df):,}")
    summary_cols[1].metric("Avg confidence", f"{batch_df['confidence'].mean() * 100:.2f}%")
    summary_cols[2].metric("Max confidence", f"{batch_df['confidence'].max() * 100:.2f}%")
    summary_cols[3].metric("Min confidence", f"{batch_df['confidence'].min() * 100:.2f}%")

    st.plotly_chart(px.histogram(batch_df, x="predicted_class", color="predicted_class", title="Predicted class distribution"), use_container_width=True)
    st.plotly_chart(px.line(batch_df.reset_index(), x="index", y="confidence", title="Confidence trend"), use_container_width=True)

    confidence_bars = batch_df.copy()
    confidence_bars["confidence_bar"] = (confidence_bars["confidence"] * 100).round(1)
    st.markdown("### Per-row confidence bars")
    for _, row in confidence_bars.iterrows():
        st.write(f"Row {int(row['record_index'])}: {row['predicted_class']} - {row['confidence_bar']:.1f}%")
        st.progress(float(row["confidence"]))

    csv_bytes = batch_df.to_csv(index=False).encode("utf-8")
    excel_buffer = BytesIO()
    with pd.ExcelWriter(excel_buffer, engine="openpyxl") as writer:
        batch_df.to_excel(writer, index=False, sheet_name="Predictions")

    st.download_button("Download CSV export", csv_bytes, file_name="batch_predictions.csv", mime="text/csv")
    st.download_button(
        "Download Excel export",
        excel_buffer.getvalue(),
        file_name="batch_predictions.xlsx",
        mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
    )


def _build_local_explanation(model_name: str, record: dict[str, Any]) -> dict[str, Any]:
    model_dir = settings.model_dir / model_name
    features_path = model_dir / "features.json"
    explanation_model = model_name
    note = ""
    if not features_path.exists() and (settings.model_dir / "random_forest" / "features.json").exists():
        explanation_model = "random_forest"
        features_path = settings.model_dir / explanation_model / "features.json"
        note = "Using Random Forest as a surrogate explanation model."

    if not features_path.exists():
        return {"available": False, "chart_html": "", "table_html": "", "note": "No trained features available."}

    feature_names = json.loads(features_path.read_text(encoding="utf-8"))
    feature_frame = pd.DataFrame([record])
    feature_frame = preprocessor.clean_dataframe(feature_frame)
    transformed, _ = predictor.extractor.transform(feature_frame)
    aligned = transformed.reindex(columns=feature_names, fill_value=0.0)

    importance_items = explainer.feature_importance(explanation_model).get("feature_importance", [])
    importance_map = {item["feature"]: float(item["importance"]) for item in importance_items}

    explanation = pd.DataFrame(
        {
            "feature": feature_names,
            "value": aligned.iloc[0].astype(float).values,
            "importance": [importance_map.get(feature, 0.0) for feature in feature_names],
        }
    )
    value_mean = float(explanation["value"].mean())
    value_std = float(explanation["value"].std(ddof=0) or 1.0)
    explanation["local_score"] = ((explanation["value"] - value_mean) / value_std) * explanation["importance"].replace(0, 1e-6)
    top = explanation.nlargest(min(10, len(explanation)), "local_score").copy()
    top["direction"] = ["positive" if value >= 0 else "negative" for value in top["local_score"]]
    chart = px.bar(
        top.sort_values("local_score"),
        x="local_score",
        y="feature",
        orientation="h",
        color="direction",
        color_discrete_map={"positive": "#22c55e", "negative": "#ef4444"},
        title="SHAP-style local explanation",
    ).to_html(full_html=False, include_plotlyjs="cdn")
    table = top[["feature", "value", "importance", "local_score"]].round(6)
    return {
        "available": True,
        "chart_html": chart,
        "table_html": table.to_html(index=False, border=0, classes="table"),
        "note": note or "Local scores are a SHAP-style approximation built from feature importance and sample deviation.",
    }


def _build_model_comparison(record: dict[str, Any]) -> dict[str, Any]:
    if not ((settings.model_dir / "ann").exists() and (settings.model_dir / "random_forest").exists()):
        return {"available": False, "chart_html": "", "table_html": "", "note": "Train ANN and Random Forest to see comparison."}

    rows: list[dict[str, Any]] = []
    cards: list[dict[str, Any]] = []
    for model_name in ["ann", "random_forest"]:
        result = predictor.predict_records(model_name, [record])
        rows.append(
            {
                "model": model_name,
                "predicted_class": result.get("predicted_class"),
                "confidence_pct": round(float(result.get("confidence") or 0.0) * 100.0, 2),
            }
        )
        cards.append(result)

    frame = pd.DataFrame(rows)
    chart = px.bar(frame, x="model", y="confidence_pct", color="model", text="predicted_class", title="ANN vs Random Forest confidence").to_html(full_html=False, include_plotlyjs="cdn")
    return {
        "available": True,
        "chart_html": chart,
        "table_html": frame.to_html(index=False, border=0, classes="table"),
        "note": "Both models were evaluated on the same input sample.",
    }


def _build_pdf_report(model_name: str, metrics: dict[str, Any]) -> bytes:
    buffer = BytesIO()
    doc = SimpleDocTemplate(buffer, pagesize=A4)
    styles = getSampleStyleSheet()
    story: list[Any] = [
        Paragraph(f"<b>{APP_TITLE}</b>", styles["Title"]),
        Spacer(1, 12),
        Paragraph(f"Model report for <b>{model_name}</b>", styles["Heading2"]),
        Spacer(1, 12),
    ]

    table_data = [["Metric", "Value"]]
    for key in ["accuracy", "precision", "recall", "f1_score", "specificity", "sensitivity", "roc_auc"]:
        value = metrics.get(key, "-")
        if isinstance(value, float):
            value = f"{value:.4f}"
        table_data.append([key.replace("_", " ").title(), str(value)])

    table = Table(table_data, hAlign="LEFT")
    table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1d4ed8")),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
                ("BACKGROUND", (0, 1), (-1, -1), colors.whitesmoke),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("BOTTOMPADDING", (0, 0), (-1, 0), 10),
            ]
        )
    )
    story.append(table)
    story.append(Spacer(1, 18))
    story.append(Paragraph("This report summarizes the latest trained model metrics available in the Streamlit dashboard.", styles["BodyText"]))
    doc.build(story)
    buffer.seek(0)
    return buffer.read()


def _default_feature_value(feature: str) -> float:
    defaults = {
        "hr": 75.0,
        "eda": 0.15,
        "eeg": 1.05,
        "emg": 0.20,
    }
    return defaults.get(feature.lower(), 0.0)


def _prediction_features(model_name: str) -> list[str]:
    model_dir = settings.model_dir / model_name
    features_path = model_dir / "features.json"
    if features_path.exists():
        try:
            features = json.loads(features_path.read_text(encoding="utf-8"))
            raw_candidates = [feature.replace("_value", "") for feature in features if feature.endswith("_value")]
            if raw_candidates:
                return sorted(set(raw_candidates))
        except Exception:
            pass
    return DEFAULT_FIELDS


def _confidence_gauge(confidence: float) -> go.Figure:
    fig = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=confidence * 100.0,
            number={"suffix": "%"},
            title={"text": "Confidence Gauge"},
            gauge={
                "axis": {"range": [0, 100]},
                "bar": {"color": "#38bdf8"},
                "steps": [
                    {"range": [0, 40], "color": "#ef4444"},
                    {"range": [40, 70], "color": "#f59e0b"},
                    {"range": [70, 100], "color": "#22c55e"},
                ],
            },
        )
    )
    fig.update_layout(height=320, margin={"l": 20, "r": 20, "t": 40, "b": 20}, template="plotly_dark")
    return fig


def _confusion_matrix_figure(matrix: list[list[Any]]) -> go.Figure:
    if not matrix:
        return go.Figure()
    return px.imshow(matrix, text_auto=True, color_continuous_scale="Blues", title="Confusion matrix")

