import re
from decimal import Decimal
from math import isfinite

import plotly.graph_objects as go

from app.contracts.analysis import AnalysisResult
from app.contracts.chat import QueryResult


_NUMERIC_DTYPES = {"int", "float", "decimal", "integer", "numeric"}
_TEMPORAL_DTYPES = {"date", "datetime", "time", "timestamp"}


def _is_identifier(name: str) -> bool:
    separated = re.sub(r"(?<=[a-zа-я0-9])(?=[A-ZА-Я])", " ", name)
    words = set(re.findall(r"[^\W_]+", separated.casefold()))
    return bool(words & {"id", "uuid", "identifier", "ид", "идентификатор"})


def _category_label(value: object, dtype: str) -> str | None:
    if not isinstance(value, str) or not value.strip() or dtype in _TEMPORAL_DTYPES:
        return None
    label = value.strip()
    if dtype in _NUMERIC_DTYPES and re.fullmatch(r"[+-]?[0-9]+(?:\.[0-9]+)?", label):
        return None
    return label


def _plot_number(value: object) -> int | float | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value
    if isinstance(value, (float, Decimal)) and isfinite(value):
        return float(value)
    return None


def _bar_chart(result: QueryResult, warnings: list[str]) -> AnalysisResult | None:
    if len(result.columns) != 2 or len({name.strip().casefold() for name in result.columns}) != 2:
        return None

    candidates = []
    for category_index, metric_index in ((0, 1), (1, 0)):
        if _is_identifier(result.columns[metric_index]):
            continue
        dtype = ""
        if category_index < len(result.dtypes):
            dtype = result.dtypes[category_index].strip().casefold()
        labels = [_category_label(row[category_index], dtype) for row in result.rows]
        points = []
        for label, row in zip(labels, result.rows):
            number = _plot_number(row[metric_index])
            if label is not None and number is not None:
                points.append((label, number))
        if points:
            categories = [label for label in labels if label is not None]
            candidates.append((category_index, points, categories))

    if len(candidates) != 1:
        return None
    category_index, points, categories = candidates[0]
    if len(categories) != len(set(categories)):
        return None

    category_name = result.columns[category_index]
    metric_name = result.columns[1 - category_index]
    x, y = zip(*points)
    fig = go.Figure(go.Bar(x=x, y=y))
    fig.update_layout(
        title=f"{metric_name} по категориям «{category_name}»",
        xaxis_title=category_name,
        xaxis_type="category",
        yaxis_title=metric_name,
    )
    excluded = len(result.rows) - len(points)
    if excluded:
        warnings.append(f"Из графика исключено строк из-за NULL или некорректных значений — {excluded}.")
    return AnalysisResult(
        summary=f"На графике показано категорий — {len(points)}.",
        chart_type="bar",
        plotly_json=fig.to_json(),
        warnings=warnings,
    )


def analyze(question: str, result: QueryResult) -> AnalysisResult:
    warnings = []
    if result.truncated:
        warnings.append("Результат усечён из-за ограничения числа строк.")

    if not result.rows:
        return AnalysisResult(summary="Запрос не вернул строк.", warnings=warnings)

    if len(result.rows) == 1 and len(result.columns) == 1:
        value = result.rows[0][0]
        if isinstance(value, (int, float, Decimal)) and not isinstance(value, bool):
            return AnalysisResult(
                summary=f"Запрос вернул числовое значение {value}.",
                warnings=warnings,
            )

    chart = _bar_chart(result, warnings)
    if chart is not None:
        return chart

    return AnalysisResult(
        summary=f"Результат представлен в таблице. Возвращено строк — {len(result.rows)}.",
        chart_type="table",
        warnings=warnings,
    )
