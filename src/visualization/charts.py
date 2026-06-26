from __future__ import annotations

import plotly.express as px
import plotly.graph_objects as go
import pandas as pd


def create_line_chart(df: pd.DataFrame, column: str, title: str) -> go.Figure:
    fig = px.line(df, y=column, title=title)
    fig.update_layout(template="plotly_dark")
    return fig


def create_confusion_matrix(cm: list[list[int]], labels: list[str]) -> go.Figure:
    fig = px.imshow(cm, text_auto=True, x=labels, y=labels, color_continuous_scale="Blues", title="Confusion Matrix")
    fig.update_layout(template="plotly_white")
    return fig


def create_metric_cards(metrics: dict[str, float]) -> pd.DataFrame:
    return pd.DataFrame([metrics])
