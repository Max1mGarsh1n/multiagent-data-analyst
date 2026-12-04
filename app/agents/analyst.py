import re
from datetime import date, datetime, time, timezone
from decimal import Decimal
from math import isfinite

import plotly.graph_objects as go

from app.contracts.analysis import AnalysisResult
from app.contracts.chat import QueryResult


_NUMERIC_DTYPES = {"int", "float", "decimal", "integer", "numeric"}
_TEMPORAL_DTYPES = {"date", "datetime", "time", "timestamp"}
_TEMPORAL_NAME_WORDS = _TEMPORAL_DTYPES | {
    "day", "timestamptz", "дата", "день", "время",
}
_ISO_DATE = re.compile(r"[0-9]{4}-[0-9]{2}-[0-9]{2}")
_ISO_TIME = re.compile(r"[0-9]{2}:[0-9]{2}")


def _name_words(name: str) -> set[str]:
    separated = re.sub(r"(?<=[a-zа-я0-9])(?=[A-ZА-Я])", " ", name)
    return set(re.findall(r"[^\W_]+", separated.casefold()))


def _is_identifier(name: str) -> bool:
    return bool(_name_words(name) & {"id", "uuid", "identifier", "ид", "идентификатор"})


def _is_temporal_name(name: str) -> bool:
    return bool(_name_words(name) & _TEMPORAL_NAME_WORDS) and not _is_identifier(name)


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
    if isinstance(value, Decimal) and value.is_finite():
        value = float(value)
    if isinstance(value, float) and isfinite(value):
        return value
    return None


def _parse_temporal(value: object) -> tuple[datetime, str, bool] | None:
    try:
        if isinstance(value, str):
            value = value.strip()
            if _ISO_DATE.fullmatch(value):
                value = date.fromisoformat(value)
            elif _ISO_DATE.match(value) and value[10:11] in ("T", " "):
                if not _ISO_TIME.match(value[11:]):
                    return None
                value = datetime.fromisoformat(value.replace("Z", "+00:00"))
            elif _ISO_TIME.match(value):
                value = time.fromisoformat(value.replace("Z", "+00:00"))

        clock_only = isinstance(value, time)
        if clock_only:
            # Plotly needs a date component for a continuous time-of-day axis.
            value = datetime.combine(date(2000, 1, 2), value)
        if isinstance(value, datetime):
            if value.utcoffset() is not None:
                value = value.astimezone(timezone.utc)
            return value, value.isoformat(), clock_only
        if isinstance(value, date):
            return datetime.combine(value, time.min), value.isoformat(), False
    except (ValueError, OverflowError):
        return None
    return None


def _warn_excluded_rows(result: QueryResult, point_count: int, warnings: list[str]) -> None:
    excluded = len(result.rows) - point_count
    if excluded:
        warnings.append(f"Из графика исключено строк из-за NULL или некорректных значений — {excluded}.")


def _line_chart(
    result: QueryResult,
    time_index: int,
    temporal_values: list[tuple[datetime, str, bool] | None],
    warnings: list[str],
) -> AnalysisResult | None:
    metric_index = 1 - time_index
    if _is_identifier(result.columns[metric_index]):
        return None

    parsed_values = [value for value in temporal_values if value is not None]
    axis_kinds = {(clock_only, instant.tzinfo is not None) for instant, _, clock_only in parsed_values}
    if len(axis_kinds) != 1:
        return None
    if len({instant for instant, _, _ in parsed_values}) != len(parsed_values):
        return None

    points = []
    for temporal, row in zip(temporal_values, result.rows):
        number = _plot_number(row[metric_index])
        if temporal is not None and number is not None:
            instant, label, _ = temporal
            points.append((instant, label, number))
    if not points:
        return None

    points.sort(key=lambda point: point[0])
    _, x, y = zip(*points)
    time_name = result.columns[time_index]
    metric_name = result.columns[metric_index]
    clock_only, _ = axis_kinds.pop()
    fig = go.Figure(go.Scatter(x=x, y=y, mode="lines+markers"))
    fig.update_layout(
        title=f"{metric_name} по времени «{time_name}»",
        xaxis_title=time_name,
        xaxis_type="date",
        yaxis_title=metric_name,
    )
    if clock_only:
        fig.update_xaxes(tickformat="%H:%M:%S", hoverformat="%H:%M:%S.%f")
    _warn_excluded_rows(result, len(points), warnings)
    return AnalysisResult(
        summary=f"На временном графике показано точек — {len(points)}.",
        chart_type="line",
        plotly_json=fig.to_json(),
        warnings=warnings,
    )


def _bar_chart(result: QueryResult, warnings: list[str]) -> AnalysisResult | None:

    candidates = []
    for category_index, metric_index in ((0, 1), (1, 0)):
        if _is_identifier(result.columns[metric_index]) or _is_temporal_name(result.columns[category_index]):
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
    _warn_excluded_rows(result, len(points), warnings)
    return AnalysisResult(
        summary=f"На графике показано категорий — {len(points)}.",
        chart_type="bar",
        plotly_json=fig.to_json(),
        warnings=warnings,
    )


def _analyze_two_columns(result: QueryResult, warnings: list[str]) -> AnalysisResult | None:
    if len({name.strip().casefold() for name in result.columns}) != 2:
        return None
    temporal_columns = []
    for index, name in enumerate(result.columns):
        if _is_temporal_name(name):
            values = [_parse_temporal(row[index]) for row in result.rows]
            if any(value is not None for value in values):
                temporal_columns.append((index, values))

    if len(temporal_columns) == 1:
        index, values = temporal_columns[0]
        return _line_chart(result, index, values, warnings)
    if temporal_columns:
        return None
    return _bar_chart(result, warnings)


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

    if len(result.columns) == 2:
        chart = _analyze_two_columns(result, warnings)
        if chart is not None:
            return chart

    return AnalysisResult(
        summary=f"Результат представлен в таблице. Возвращено строк — {len(result.rows)}.",
        chart_type="table",
        warnings=warnings,
    )
