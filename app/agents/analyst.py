import re
from datetime import date, datetime, time, timezone
from decimal import Decimal
from math import isfinite
from typing import Literal, TypeGuard

import plotly.graph_objects as go

from app.contracts.analysis import AnalysisResult
from app.contracts.chat import QueryResult


TemporalKind = Literal["date", "datetime", "time", "month", "year"]
TemporalValue = tuple[datetime, str | int, TemporalKind]
ChartRequest = Literal["auto", "bar", "line", "time", "time_bar", "conflict"]

_TEMPORAL_DTYPES = {"date", "datetime", "time", "timestamp"}
_DATE_WORDS = {"date", "day", "дата", "день"}
_DATETIME_WORDS = {"datetime", "timestamp", "timestamptz"}
_TIME_WORDS = {"time", "время"}
_ISO_DATE = re.compile(r"[0-9]{4}-[0-9]{2}-[0-9]{2}")
_ISO_TIME = re.compile(r"[0-9]{2}:[0-9]{2}")
_BAR_REQUEST = re.compile(
    r"\b(?:столбчат\w*\s+(?:диаграмм\w*|график\w*)|"
    r"(?:диаграмм\w*|график\w*)\s+(?:столбцами|в\s+виде\s+столбцов))\b",
    re.IGNORECASE,
)
_LINE_REQUEST = re.compile(r"\bлинейн\w*\s+(?:диаграмм\w*|график\w*)\b", re.IGNORECASE)
_TIME_REQUEST = re.compile(
    r"\b(?:динамик\w*|тренд\w*|тенденц\w*|временн\w*\s+ряд\w*|во\s+времени)\b", re.IGNORECASE
)


def _name_words(name: str) -> set[str]:
    separated = re.sub(r"(?<=[a-zа-я0-9])(?=[A-ZА-Я])", " ", name)
    return set(re.findall(r"[^\W_]+", separated.casefold()))


def _is_identifier(name: str) -> bool:
    return bool(_name_words(name) & {"id", "uuid", "identifier", "code", "ид", "идентификатор", "код"})


def _temporal_kind(name: str) -> TemporalKind | None:
    if _is_identifier(name):
        return None
    words = _name_words(name)
    if words & {"month", "месяц"}:
        return "month"
    if words & {"year", "год"}:
        return "year"
    if words & _DATETIME_WORDS or (words & _DATE_WORDS and words & _TIME_WORDS):
        return "datetime"
    if words & _DATE_WORDS:
        return "date"
    if words & _TIME_WORDS:
        return "time"
    return None


def _chart_request(question: str) -> ChartRequest:
    wants_time = _TIME_REQUEST.search(question) is not None
    if _BAR_REQUEST.search(question):
        if _LINE_REQUEST.search(question):
            return "conflict"
        return "time_bar" if wants_time else "bar"
    if _LINE_REQUEST.search(question):
        return "line"
    return "time" if wants_time else "auto"


def _category_label(value: object) -> str | None:
    return value if isinstance(value, str) and value.strip() else None


def _is_finite_number(value: object) -> TypeGuard[int | float | Decimal]:
    if isinstance(value, bool):
        return False
    if isinstance(value, Decimal):
        return value.is_finite()
    return isinstance(value, int) or (isinstance(value, float) and isfinite(value))


def _plot_number(value: object) -> int | float | None:
    if not _is_finite_number(value):
        return None
    if isinstance(value, Decimal):
        number = float(value)
        return number if isfinite(number) else None
    return value


def _parse_temporal(value: object, *, normalize_timezone: bool = True) -> TemporalValue | None:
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

        kind: TemporalKind = "datetime"
        if isinstance(value, time):
            # Plotly needs a date component for a continuous time-of-day axis.
            kind = "time"
            value = datetime.combine(date(2000, 1, 2), value)
        if isinstance(value, datetime):
            if normalize_timezone and value.utcoffset() is not None:
                value = value.astimezone(timezone.utc)
            return value, value.isoformat(), kind
        if isinstance(value, date):
            return datetime.combine(value, time.min), value.isoformat(), "date"
    except (ValueError, OverflowError):
        return None
    return None


def _parse_month(value: object) -> TemporalValue | None:
    parsed = _parse_temporal(value, normalize_timezone=False)
    if parsed is None:
        return None
    instant, _, kind = parsed
    if kind == "time" or instant.day != 1 or instant.time() != time.min:
        return None
    # A month denotes a calendar period in the input, even when its timestamp has an offset.
    start = datetime(instant.year, instant.month, 1)
    return start, start.date().isoformat(), "month"


def _warn_excluded_rows(result: QueryResult, point_count: int, warnings: list[str]) -> None:
    excluded = len(result.rows) - point_count
    if excluded:
        warnings.append(f"Из графика исключено строк из-за NULL или некорректных значений — {excluded}.")


def _table_result(result: QueryResult, warnings: list[str], reason: str) -> AnalysisResult:
    return AnalysisResult(
        summary=f"Результат представлен в таблице. Возвращено строк — {len(result.rows)}. {reason}",
        chart_type="table",
        warnings=warnings,
    )


def _maximum_insight(
    labels: tuple[str | int, ...], values: tuple[int | float, ...], metric_name: str, scope: str
) -> str:
    maximum = max(values)
    winners = [label for label, value in zip(labels, values, strict=True) if value == maximum]
    prefix = f"Среди показанных {scope} максимум «{metric_name}» — {maximum}"
    if len(winners) == 1:
        return f"{prefix} («{winners[0]}»)."
    return f"{prefix} — совпадает у {len(winners)} {scope}."


def _parse_axis_value(value: object, kind: TemporalKind) -> TemporalValue | None:
    if kind == "year":
        if isinstance(value, float) and value.is_integer():
            value = int(value)
        if isinstance(value, int) and 1000 <= value <= 9999:
            return datetime(value, 1, 1), value, "year"
        return None
    if kind == "month":
        return _parse_month(value)
    return _parse_temporal(value)


def _temporal_chart(
    result: QueryResult,
    time_index: int,
    expected_kind: TemporalKind,
    request: ChartRequest,
    warnings: list[str],
) -> AnalysisResult:
    metric_index = 1 - time_index
    metric_name = result.columns[metric_index]
    if _is_identifier(metric_name):
        return _table_result(result, warnings, f"Колонка «{metric_name}» содержит код или идентификатор.")

    time_name = result.columns[time_index]
    temporal_values = [_parse_axis_value(row[time_index], expected_kind) for row in result.rows]
    parsed_values = [value for value in temporal_values if value is not None]
    actual_kinds = {kind for _, _, kind in parsed_values}
    # PostgreSQL date_trunc('day', ...) returns timestamps at midnight.
    day_buckets = expected_kind == "date" and actual_kinds == {"datetime"} and all(
        instant.time() == time.min for instant, _, _ in parsed_values
    )
    if actual_kinds and actual_kinds != {expected_kind} and not day_buckets:
        return _table_result(result, warnings, f"Временные значения не соответствуют названию колонки «{time_name}».")
    if len({instant.tzinfo is not None for instant, _, _ in parsed_values}) > 1:
        return _table_result(result, warnings, "Временные значения смешивают записи со смещением и без него.")
    if len({instant for instant, _, _ in parsed_values}) != len(parsed_values):
        return _table_result(result, warnings, "Для повторяющихся временных отметок нужна агрегация.")

    points = []
    for temporal, row in zip(temporal_values, result.rows, strict=True):
        number = _plot_number(row[metric_index])
        if temporal is not None and number is not None:
            instant, label, _ = temporal
            points.append((instant, label, number))
    if not points:
        return _table_result(result, warnings, "Нет строк с корректной временной отметкой и числовым показателем.")

    bar = request in {"bar", "time_bar"}
    needs_multiple_points = request in {"line", "time"} or expected_kind in {"month", "year"}
    if not bar and needs_multiple_points and len(points) < 2:
        excluded = len(result.rows) - len(points)
        if excluded:
            warnings.append(f"Для графика не подошло строк из-за NULL или некорректных значений — {excluded}.")
        return _table_result(result, warnings, "Для графика динамики нужны как минимум две корректные точки.")

    points.sort(key=lambda point: point[0])
    _, x, y = zip(*points)
    if bar:
        fig = go.Figure(go.Bar(x=x, y=y))
    else:
        fig = go.Figure(go.Scatter(x=x, y=y, mode="lines+markers"))
    fig.update_layout(
        title=f"{metric_name} по времени «{time_name}»",
        xaxis_title=time_name,
        xaxis_type="linear" if expected_kind == "year" else "date",
        yaxis_title=metric_name,
    )
    if expected_kind == "year":
        fig.update_xaxes(tickmode="array", tickvals=x, tickformat="d")
        fig.update_traces(hovertemplate="%{x:d}: %{y}<extra></extra>")
    insight_labels = x
    if expected_kind == "time":
        fig.update_xaxes(tickformat="%H:%M:%S", hoverformat="%H:%M:%S.%f")
        insight_labels = tuple(instant.timetz().isoformat() for instant, _, _ in points)
    _warn_excluded_rows(result, len(points), warnings)
    return AnalysisResult(
        summary=f"На временном графике показано точек — {len(points)}.",
        insights=[_maximum_insight(insight_labels, y, metric_name, "точек")],
        chart_type="bar" if bar else "line",
        plotly_json=fig.to_json(),
        warnings=warnings,
    )


def _bar_chart(result: QueryResult, warnings: list[str]) -> AnalysisResult:
    candidates = []
    for category_index, metric_index in ((0, 1), (1, 0)):
        dtype = ""
        if category_index < len(result.dtypes):
            dtype = result.dtypes[category_index].strip().casefold()
        labels = [_category_label(row[category_index]) for row in result.rows]
        categories = [label for label in labels if label is not None]
        if dtype in _TEMPORAL_DTYPES and categories and all(_parse_temporal(label) for label in categories):
            continue
        points = []
        for label, row in zip(labels, result.rows):
            number = _plot_number(row[metric_index])
            if label is not None and number is not None:
                points.append((label, number))
        if points:
            candidates.append((category_index, points, categories))

    if not candidates:
        return _table_result(result, warnings, "Нет строк с текстовой категорией и конечным числовым значением.")
    if len(candidates) > 1:
        return _table_result(result, warnings, "Роли категории и числового показателя неоднозначны.")
    category_index, points, categories = candidates[0]
    metric_name = result.columns[1 - category_index]
    if _is_identifier(metric_name):
        return _table_result(result, warnings, f"Колонка «{metric_name}» содержит код или идентификатор.")
    if len(categories) != len(set(categories)):
        return _table_result(result, warnings, "Для повторяющихся категорий нужна агрегация.")

    category_name = result.columns[category_index]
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
        insights=[_maximum_insight(x, y, metric_name, "категорий")],
        chart_type="bar",
        plotly_json=fig.to_json(),
        warnings=warnings,
    )


def _analyze_two_columns(result: QueryResult, request: ChartRequest, warnings: list[str]) -> AnalysisResult:
    if len({name.strip().casefold() for name in result.columns}) != 2:
        return _table_result(result, warnings, "У колонок совпадают имена.")
    temporal_columns = []
    for index, name in enumerate(result.columns):
        kind = _temporal_kind(name)
        if kind == "month":
            values = [row[index] for row in result.rows if row[index] is not None]
            if values and all(isinstance(value, str) and value.strip().isalpha() for value in values):
                # Text labels such as «Январь» have no year and can only be categories.
                continue
        if kind is not None:
            temporal_columns.append((index, kind))

    if len(temporal_columns) == 1:
        index, kind = temporal_columns[0]
        return _temporal_chart(result, index, kind, request, warnings)
    if temporal_columns:
        return _table_result(result, warnings, "Названия обеих колонок указывают на временную ось.")
    if request in {"line", "time", "time_bar"}:
        return _table_result(result, warnings, "Для графика динамики в результате нет временной оси.")
    return _bar_chart(result, warnings)


def analyze(question: str, result: QueryResult) -> AnalysisResult:
    warnings = []
    if result.truncated:
        warnings.append("Результат усечён из-за ограничения числа строк.")

    if not result.rows:
        return AnalysisResult(summary="Запрос не вернул строк.", warnings=warnings)

    if len(result.rows) == 1 and len(result.columns) == 1:
        value = result.rows[0][0]
        if _is_finite_number(value):
            return AnalysisResult(
                summary=f"Запрос вернул числовое значение {value}.",
                warnings=warnings,
            )
        return _table_result(result, warnings, "Возвращённая ячейка не содержит конечного числового значения.")

    request = _chart_request(question)
    if request == "conflict":
        return _table_result(result, warnings, "В вопросе запрошены сразу два вида графика.")
    if len(result.columns) == 2:
        return _analyze_two_columns(result, request, warnings)
    if request in {"line", "time", "time_bar"}:
        return _table_result(result, warnings, "Для графика динамики нужны однозначные колонки времени и показателя.")

    return _table_result(result, warnings, "Для графика нужна пара колонок с осью и числовым показателем.")
