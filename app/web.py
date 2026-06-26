from __future__ import annotations

import json
import uuid
from pathlib import Path
from typing import Any

import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from fastapi import APIRouter, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, HTMLResponse
from fastapi.templating import Jinja2Templates

from src.config import settings
from src.explainability.explainer import ModelExplainer
from src.prediction.predictor import PredictionService
from src.preprocessing.preprocessor import BiosignalPreprocessor
from src.training.trainer import ModelTrainer
from src.utils.validation import allowed_extension, ensure_file_size, load_tabular_file

router = APIRouter(prefix="/ui", tags=["frontend"])
templates = Jinja2Templates(directory=str(Path(__file__).resolve().parent / "templates"))
exports_dir = settings.processed_dir / "exports"
exports_dir.mkdir(parents=True, exist_ok=True)

preprocessor = BiosignalPreprocessor()
trainer = ModelTrainer()
predictor = PredictionService()
explainer = ModelExplainer()


def _available_models() -> list[str]:
    if not settings.model_dir.exists():
        return []
    return sorted([path.name for path in settings.model_dir.iterdir() if path.is_dir()])


def _base_context(request: Request, **extra: Any) -> dict[str, Any]:
    return {
        "request": request,
        "models": _available_models(),
        "project_name": "Stress Detection System",
        **extra,
    }


def _ensure_dataset(file: UploadFile) -> bytes:
    if not allowed_extension(file.filename, {"csv", "xlsx", "xls", "json"}):
        raise HTTPException(status_code=400, detail="Unsupported file type")
    content = file.file.read()
    ensure_file_size(content, settings.max_upload_mb)
    return content


def _build_confidence_rows(results: list[dict[str, Any]]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for result in results:
        confidence = float(result.get("confidence") or 0.0)
        rows.append(
            {
                "record_index": result.get("record_index"),
                "predicted_class": result.get("predicted_class"),
                "confidence": confidence,
                "confidence_pct": round(confidence * 100, 2),
                "confidence_bar": min(max(confidence * 100, 0.0), 100.0),
                "probabilities": result.get("probabilities", {}),
            }
        )
    return rows


def _save_batch_export(results: list[dict[str, Any]]) -> Path:
    export_id = uuid.uuid4().hex
    path = exports_dir / f"{export_id}.csv"
    df = pd.DataFrame(results)
    df.to_csv(path, index=False)
    return path


def _save_batch_export_excel(results: list[dict[str, Any]]) -> Path:
    export_id = uuid.uuid4().hex
    path = exports_dir / f"{export_id}.xlsx"
    df = pd.DataFrame(results)
    summary = _build_batch_insights(results)["summary"]
    with pd.ExcelWriter(path, engine="openpyxl") as writer:
        df.to_excel(writer, index=False, sheet_name="Predictions")
        pd.DataFrame([summary]).to_excel(writer, index=False, sheet_name="Summary")
    return path


def _build_probability_frames(probabilities: dict[str, Any]) -> tuple[str, str, pd.DataFrame]:
    if not probabilities:
        empty = pd.DataFrame(columns=["class", "probability"])
        return "", "", empty

    frame = pd.DataFrame(
        [{"class": label, "probability": float(value)} for label, value in probabilities.items()]
    ).sort_values("probability", ascending=False)
    donut = px.pie(
        frame,
        names="class",
        values="probability",
        hole=0.55,
        title="Prediction Probability Share",
    ).update_traces(textinfo="label+percent").to_html(full_html=False, include_plotlyjs="cdn")
    bar = px.bar(
        frame,
        x="class",
        y="probability",
        color="class",
        title="Class Probability Breakdown",
    ).to_html(full_html=False, include_plotlyjs="cdn")
    return donut, bar, frame


def _build_confidence_gauge(confidence: float | None, title: str = "Confidence Gauge") -> str:
    value = float(confidence or 0.0) * 100.0
    fig = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=value,
            number={"suffix": "%"},
            title={"text": title},
            gauge={
                "axis": {"range": [0, 100]},
                "bar": {"color": "#38bdf8"},
                "steps": [
                    {"range": [0, 40], "color": "#f87171"},
                    {"range": [40, 70], "color": "#f59e0b"},
                    {"range": [70, 100], "color": "#22c55e"},
                ],
            },
        )
    )
    fig.update_layout(height=320, margin={"l": 24, "r": 24, "t": 48, "b": 24}, template="plotly_dark")
    return fig.to_html(full_html=False, include_plotlyjs="cdn")


def _prepare_single_feature_frame(record: dict[str, Any]) -> tuple[pd.DataFrame, list[str]]:
    frame = pd.DataFrame([record])
    frame = preprocessor.clean_dataframe(frame)
    transformed, _ = predictor.extractor.transform(frame)
    features = transformed.columns.tolist()
    return transformed, features


def _build_local_explanation(model_name: str, record: dict[str, Any]) -> dict[str, Any]:
    model_dir = settings.model_dir / model_name
    features_path = model_dir / "features.json"
    explanation_model = model_name
    fallback_note = ""
    if not features_path.exists() and (settings.model_dir / "random_forest" / "features.json").exists():
        explanation_model = "random_forest"
        features_path = settings.model_dir / explanation_model / "features.json"
        fallback_note = f"Using {explanation_model.replace('_', ' ').title()} as a surrogate explanation model for {model_name}."
    if not features_path.exists():
        return {"available": False, "chart_html": "", "table_html": "", "note": "Model features not found."}

    feature_names = json.loads(features_path.read_text(encoding="utf-8"))
    feature_frame, _ = _prepare_single_feature_frame(record)
    aligned = feature_frame.reindex(columns=feature_names, fill_value=0.0)
    row = aligned.iloc[0].astype(float)

    importance_items = explainer.feature_importance(explanation_model).get("feature_importance", [])
    if not importance_items and explanation_model != "random_forest" and (settings.model_dir / "random_forest" / "features.json").exists():
        explanation_model = "random_forest"
        importance_items = explainer.feature_importance(explanation_model).get("feature_importance", [])
        fallback_note = "Using Random Forest as a surrogate explanation model because the selected model does not expose feature importance."

    importance_map = {
        item["feature"]: float(item["importance"])
        for item in importance_items
    }
    explanation = pd.DataFrame(
        {
            "feature": feature_names,
            "value": row.values,
            "importance": [importance_map.get(feature, 0.0) for feature in feature_names],
        }
    )
    value_mean = float(explanation["value"].mean())
    value_std = float(explanation["value"].std(ddof=0) or 1.0)
    explanation["local_score"] = ((explanation["value"] - value_mean) / value_std) * explanation["importance"].replace(0, 1e-6)
    explanation["abs_score"] = explanation["local_score"].abs()
    top = explanation.nlargest(min(10, len(explanation)), "abs_score").copy()
    top["direction"] = np.where(top["local_score"] >= 0, "positive", "negative")
    chart = px.bar(
        top.sort_values("local_score"),
        x="local_score",
        y="feature",
        orientation="h",
        color="direction",
        color_discrete_map={"positive": "#22c55e", "negative": "#ef4444"},
        title="SHAP-style Local Explanation",
        labels={"local_score": "Contribution Score"},
    ).to_html(full_html=False, include_plotlyjs="cdn")
    table = top[["feature", "value", "importance", "local_score"]].copy()
    table["value"] = table["value"].round(4)
    table["importance"] = table["importance"].round(6)
    table["local_score"] = table["local_score"].round(6)
    return {
        "available": True,
        "chart_html": chart,
        "table_html": table.to_html(classes="table", index=False, border=0),
        "note": fallback_note or "Local contribution scores are an SHAP-style approximation derived from feature importance and the sample's feature profile.",
    }


def _build_model_comparison(record: dict[str, Any]) -> dict[str, Any]:
    compare_models = [model for model in ["ann", "random_forest"] if (settings.model_dir / model).exists()]
    if len(compare_models) < 2:
        return {"available": False, "cards": [], "chart_html": "", "table_html": "", "note": "Train ANN and Random Forest to enable comparison."}

    cards: list[dict[str, Any]] = []
    for model_name in compare_models:
        result = predictor.predict_records(model_name, [record])
        probs = result.get("probabilities", {})
        top_label = result.get("predicted_class")
        top_prob = max(probs.values()) if probs else 0.0
        cards.append(
            {
                "model_name": model_name,
                "predicted_class": top_label,
                "confidence_pct": round(float(result.get("confidence") or 0.0) * 100.0, 2),
                "top_probability_pct": round(float(top_prob) * 100.0, 2),
                "probabilities": [
                    {"class": label, "probability_pct": round(float(value) * 100.0, 2)}
                    for label, value in sorted(probs.items(), key=lambda item: item[1], reverse=True)
                ],
            }
        )

    compare_frame = pd.DataFrame(
        [
            {
                "model": item["model_name"],
                "confidence_pct": item["confidence_pct"],
                "predicted_class": item["predicted_class"],
            }
            for item in cards
        ]
    )
    chart = px.bar(
        compare_frame,
        x="model",
        y="confidence_pct",
        color="model",
        text="predicted_class",
        title="ANN vs Random Forest Confidence Comparison",
        labels={"confidence_pct": "Confidence (%)"},
    ).to_html(full_html=False, include_plotlyjs="cdn")
    table = compare_frame.to_html(classes="table", index=False, border=0)
    return {
        "available": True,
        "cards": cards,
        "chart_html": chart,
        "table_html": table,
        "note": "Side-by-side comparison uses the same input sample across ANN and Random Forest.",
    }


def _build_batch_insights(results: list[dict[str, Any]]) -> dict[str, Any]:
    frame = pd.DataFrame(results)
    if frame.empty:
        return {
            "summary": {},
            "class_distribution": "",
            "confidence_trend": "",
            "confidence_summary": "",
            "uncertain_table": "",
        }

    frame["confidence"] = pd.to_numeric(frame.get("confidence"), errors="coerce").fillna(0.0)
    frame["confidence_pct"] = frame["confidence"] * 100.0
    class_counts = frame["predicted_class"].value_counts().reset_index()
    class_counts.columns = ["predicted_class", "count"]
    class_chart = px.bar(
        class_counts,
        x="predicted_class",
        y="count",
        color="predicted_class",
        title="Batch Prediction Distribution",
    ).to_html(full_html=False, include_plotlyjs="cdn")

    trend = px.line(
        frame.reset_index(),
        x="index",
        y="confidence_pct",
        markers=True,
        title="Confidence by Record",
        labels={"index": "Record", "confidence_pct": "Confidence (%)"},
    ).to_html(full_html=False, include_plotlyjs="cdn")

    confidence_summary = px.histogram(
        frame,
        x="confidence_pct",
        nbins=12,
        title="Confidence Distribution",
        labels={"confidence_pct": "Confidence (%)"},
    ).to_html(full_html=False, include_plotlyjs="cdn")

    uncertain = frame.nsmallest(min(10, len(frame)), "confidence")[
        ["record_index", "predicted_class", "confidence_pct"]
    ].copy()
    uncertain["confidence_pct"] = uncertain["confidence_pct"].round(2)
    uncertain_table = uncertain.to_html(classes="table", index=False, border=0)

    summary = {
        "records": int(len(frame)),
        "avg_confidence": round(float(frame["confidence_pct"].mean()), 2),
        "max_confidence": round(float(frame["confidence_pct"].max()), 2),
        "min_confidence": round(float(frame["confidence_pct"].min()), 2),
        "most_common_class": str(class_counts.iloc[0]["predicted_class"]),
        "low_confidence_count": int((frame["confidence_pct"] < 60).sum()),
    }
    return {
        "summary": summary,
        "class_distribution": class_chart,
        "confidence_trend": trend,
        "confidence_summary": confidence_summary,
        "uncertain_table": uncertain_table,
    }


def _build_pdf_report(model_name: str) -> Path:
    try:
        from reportlab.lib import colors
        from reportlab.lib.pagesizes import letter
        from reportlab.lib.styles import getSampleStyleSheet
        from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle
    except Exception as exc:  # pragma: no cover - optional dependency guard
        raise HTTPException(status_code=500, detail="PDF support is unavailable") from exc

    metrics_path = settings.model_dir / model_name / "metrics.json"
    if not metrics_path.exists():
        raise HTTPException(status_code=404, detail="Model metrics not found")
    metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    feature_importance = explainer.feature_importance(model_name).get("feature_importance", [])[:15]

    pdf_path = exports_dir / f"{model_name}_report.pdf"
    doc = SimpleDocTemplate(str(pdf_path), pagesize=letter)
    styles = getSampleStyleSheet()
    story: list[Any] = [
        Paragraph(f"Stress Detection Report: {model_name}", styles["Title"]),
        Spacer(1, 12),
        Paragraph("Model Metrics", styles["Heading2"]),
    ]
    metric_rows = [["Metric", "Value"]]
    for key in ["accuracy", "precision", "recall", "f1_score", "specificity", "sensitivity", "roc_auc"]:
        metric_rows.append([key, str(metrics.get(key, "N/A"))])
    metric_table = Table(metric_rows, hAlign="LEFT")
    metric_table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1d4ed8")),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
                ("BACKGROUND", (0, 1), (-1, -1), colors.whitesmoke),
            ]
        )
    )
    story.extend([metric_table, Spacer(1, 12), Paragraph("Top Feature Importance", styles["Heading2"])])
    if feature_importance:
        feature_rows = [["Feature", "Importance"]] + [[item["feature"], f'{item["importance"]:.6f}'] for item in feature_importance]
        feature_table = Table(feature_rows, hAlign="LEFT")
        feature_table.setStyle(
            TableStyle(
                [
                    ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#0f766e")),
                    ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                    ("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
                    ("BACKGROUND", (0, 1), (-1, -1), colors.whitesmoke),
                ]
            )
        )
        story.append(feature_table)
    else:
        story.append(Paragraph("No feature importance available for this model.", styles["BodyText"]))

    doc.build(story)
    return pdf_path


@router.get("", response_class=HTMLResponse)
@router.get("/", response_class=HTMLResponse)
def home(request: Request) -> HTMLResponse:
    return templates.TemplateResponse("index.html", _base_context(request))


@router.get("/dataset", response_class=HTMLResponse)
def dataset_page(request: Request) -> HTMLResponse:
    return templates.TemplateResponse("dataset.html", _base_context(request))


@router.post("/dataset", response_class=HTMLResponse)
def upload_dataset(request: Request, file: UploadFile = File(...)) -> HTMLResponse:
    content = _ensure_dataset(file)
    df = load_tabular_file(file.filename, content)
    cleaned = preprocessor.clean_dataframe(df)
    preview = cleaned.head(15).to_html(classes="table", index=False, border=0)
    missing = cleaned.isna().sum().to_frame("missing_values").reset_index().rename(columns={"index": "column"})
    missing_table = missing.to_html(classes="table", index=False, border=0)
    summary_chart = px.bar(
        x=cleaned.columns,
        y=cleaned.isna().sum().values,
        labels={"x": "Column", "y": "Missing values"},
        title="Missing Values Summary",
    ).to_html(full_html=False, include_plotlyjs="cdn")
    return templates.TemplateResponse(
        "dataset_result.html",
        _base_context(
            request,
            filename=file.filename,
            rows=int(cleaned.shape[0]),
            columns=int(cleaned.shape[1]),
            preview_table=preview,
            missing_table=missing_table,
            chart_html=summary_chart,
        ),
    )


@router.get("/training", response_class=HTMLResponse)
def training_page(request: Request) -> HTMLResponse:
    return templates.TemplateResponse("training.html", _base_context(request))


@router.post("/training", response_class=HTMLResponse)
def train_model(
    request: Request,
    file: UploadFile = File(...),
    target_column: str = Form("label"),
    algorithm: str = Form("random_forest"),
    test_size: float = Form(0.2),
    random_state: int = Form(42),
) -> HTMLResponse:
    content = _ensure_dataset(file)
    df = load_tabular_file(file.filename, content)
    result = trainer.train(
        df=df,
        target_column=target_column,
        algorithm=algorithm,  # type: ignore[arg-type]
        test_size=test_size,
        random_state=random_state,
    )
    metrics = result.metrics
    chart = px.imshow(
        metrics.get("confusion_matrix", []),
        text_auto=True,
        title="Confusion Matrix",
        labels=dict(x="Predicted", y="Actual", color="Count"),
        x=result.label_classes,
        y=result.label_classes,
    ).to_html(full_html=False, include_plotlyjs="cdn")
    return templates.TemplateResponse(
        "training_result.html",
        _base_context(request, result=result, metrics=metrics, chart_html=chart),
    )


@router.get("/prediction", response_class=HTMLResponse)
def prediction_page(request: Request) -> HTMLResponse:
    return templates.TemplateResponse("prediction.html", _base_context(request))


@router.post("/prediction", response_class=HTMLResponse)
def predict(
    request: Request,
    model_name: str = Form("random_forest"),
    subject_id: float = Form(1.0),
    heart_rate: float = Form(...),
    eda: float = Form(...),
    eeg_alpha: float = Form(...),
    eeg_beta: float = Form(...),
    eeg_theta: float = Form(...),
    eeg_delta: float = Form(...),
    emg: float = Form(...),
    skin_conductance: float = Form(...),
    hrv: float = Form(...),
    ) -> HTMLResponse:
    record = {
        "subject_id": subject_id,
        "heart_rate": heart_rate,
        "eda": eda,
        "eeg_alpha": eeg_alpha,
        "eeg_beta": eeg_beta,
        "eeg_theta": eeg_theta,
        "eeg_delta": eeg_delta,
        "emg": emg,
        "skin_conductance": skin_conductance,
        "hrv": hrv,
    }
    result = predictor.predict_records(model_name, [record])
    probabilities = result.get("probabilities", {})
    donut_html, bar_html, probability_frame = _build_probability_frames(probabilities)
    gauge_html = _build_confidence_gauge(result.get("confidence"))
    sorted_probs = probability_frame.to_dict(orient="records") if not probability_frame.empty else []
    top_class = sorted_probs[0]["class"] if sorted_probs else result.get("predicted_class")
    top_probability = sorted_probs[0]["probability"] if sorted_probs else result.get("confidence", 0.0)
    probability_rows = [
        {
            "class": row["class"],
            "probability": row["probability"],
            "probability_pct": round(float(row["probability"]) * 100.0, 2),
        }
        for row in sorted_probs
    ]
    local_explanation = _build_local_explanation(model_name, record)
    comparison = _build_model_comparison(record)
    return templates.TemplateResponse(
        "prediction_result.html",
        _base_context(
            request,
            result=result,
            chart_html=bar_html,
            donut_html=donut_html,
            gauge_html=gauge_html,
            probability_rows=probability_rows,
            top_class=top_class,
            top_probability=top_probability,
            top_probability_pct=round(float(top_probability or 0.0) * 100.0, 2),
            confidence_pct=round(float(result.get("confidence") or 0.0) * 100.0, 2),
            local_explanation=local_explanation,
            comparison=comparison,
        ),
    )


@router.post("/prediction/batch", response_class=HTMLResponse)
def predict_batch(
    request: Request,
    model_name: str = Form("random_forest"),
    file: UploadFile = File(...),
) -> HTMLResponse:
    content = _ensure_dataset(file)
    df = load_tabular_file(file.filename, content)
    if df.empty:
        raise HTTPException(status_code=400, detail="Uploaded file is empty")
    records = df.to_dict(orient="records")
    results = predictor.predict_batch(model_name, records)
    results_df = pd.DataFrame(results)
    export_path = _save_batch_export(results)
    export_xlsx_path = _save_batch_export_excel(results)
    confidence_rows = _build_confidence_rows(results)
    insights = _build_batch_insights(results)
    return templates.TemplateResponse(
        "prediction_result.html",
        _base_context(
            request,
            result={
                "predicted_class": "Batch Prediction",
                "probabilities": {},
                "confidence": None,
                "input_records": len(results),
            },
            chart_html=insights["class_distribution"],
            trend_html=insights["confidence_trend"],
            histogram_html=insights["confidence_summary"],
            batch_rows=confidence_rows[:25],
            batch_mode=True,
            batch_count=len(results),
            batch_export_name=export_path.name,
            batch_export_url=f"/ui/prediction/batch/export/{export_path.name}",
            batch_summary=insights["summary"],
            uncertain_table=insights["uncertain_table"],
            batch_export_xlsx_name=export_xlsx_path.name,
            batch_export_xlsx_url=f"/ui/prediction/batch/export/{export_xlsx_path.name}",
        ),
    )


@router.get("/prediction/batch/export/{export_name}")
def download_batch_export(export_name: str) -> FileResponse:
    path = exports_dir / export_name
    if not path.exists() or path.suffix.lower() not in {".csv", ".xlsx"}:
        raise HTTPException(status_code=404, detail="Export not found")
    media_type = "text/csv" if path.suffix.lower() == ".csv" else "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
    return FileResponse(path, filename=path.name, media_type=media_type)


@router.get("/explainability", response_class=HTMLResponse)
def explainability_page(request: Request) -> HTMLResponse:
    return templates.TemplateResponse("explainability.html", _base_context(request))


@router.post("/explainability", response_class=HTMLResponse)
def explainability(request: Request, model_name: str = Form("random_forest")) -> HTMLResponse:
    importance = explainer.feature_importance(model_name).get("feature_importance", [])
    chart_html = ""
    table_html = ""
    if importance:
        frame = pd.DataFrame(importance[:20])
        table_html = frame.to_html(classes="table", index=False, border=0)
        chart_html = px.bar(frame, x="importance", y="feature", orientation="h", title="Top Feature Importance").to_html(
            full_html=False, include_plotlyjs="cdn"
        )
    return templates.TemplateResponse(
        "explainability_result.html",
        _base_context(request, importance=importance, chart_html=chart_html, table_html=table_html, model_name=model_name),
    )


@router.get("/reports", response_class=HTMLResponse)
def reports_page(request: Request) -> HTMLResponse:
    return templates.TemplateResponse("reports.html", _base_context(request))


@router.get("/reports/pdf")
def download_pdf_report(model_name: str = "random_forest") -> FileResponse:
    path = _build_pdf_report(model_name)
    return FileResponse(path, filename=path.name, media_type="application/pdf")


@router.get("/api-preview", response_class=HTMLResponse)
def api_preview(request: Request) -> HTMLResponse:
    return templates.TemplateResponse("api_preview.html", _base_context(request))
