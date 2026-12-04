import unittest
from datetime import date, time
from decimal import Decimal

from plotly.io import from_json

from app.agents.analyst import analyze
from app.contracts.analysis import AnalysisResult
from app.contracts.chat import ChatResponse, QueryResult


class AnalystTests(unittest.TestCase):
    def analyze_result(self, result: QueryResult, question: str = "Что вернул запрос?") -> AnalysisResult:
        original = result.model_copy(deep=True)
        analysis = analyze(question, result)
        self.assertEqual(result, original)

        restored = AnalysisResult.model_validate_json(analysis.model_dump_json())
        self.assertEqual(restored, analysis)
        if restored.chart_type in ("bar", "line"):
            self.assertIsNotNone(restored.plotly_json)
            trace, = from_json(restored.plotly_json).data
            if restored.chart_type == "line":
                self.assertEqual(trace.type, "scatter")
                self.assertIn("lines", trace.mode.split("+"))
            else:
                self.assertEqual(trace.type, "bar")
        else:
            self.assertIsNone(restored.plotly_json)
        return restored

    def test_line_sorts_dates_and_preserves_pairs_with_reversed_columns(self) -> None:
        result = QueryResult(
            columns=["flight_count", "flightDate"],
            rows=[[4, "2024-10-01"], [0, date(2024, 2, 29)], [-2, "2024-03-02"]],
            dtypes=["int", "str"],
            row_count=3,
        )

        analysis = self.analyze_result(result)

        self.assertEqual(analysis.chart_type, "line")
        figure = from_json(analysis.plotly_json)
        self.assertEqual(list(figure.data[0].x), ["2024-02-29", "2024-03-02", "2024-10-01"])
        self.assertEqual(list(figure.data[0].y), [0, -2, 4])
        self.assertEqual(figure.layout.xaxis.type, "date")
        self.assertEqual(figure.layout.xaxis.title.text, "flightDate")
        self.assertEqual(figure.layout.yaxis.title.text, "flight_count")
        self.assertIn("flight_count", figure.layout.title.text)
        self.assertEqual(analysis.insights, ["Среди показанных точек максимум «flight_count» — 4 («2024-10-01»)."])
        self.assertEqual(analysis.warnings, [])

    def test_line_accepts_daily_buckets_returned_as_midnight_timestamps(self) -> None:
        result = QueryResult(
            columns=["flight_day", "flight_count"],
            rows=[["2024-05-05T00:00:00+00:00", 4], ["2024-05-04T00:00:00+00:00", 2]],
            row_count=2,
        )

        analysis = self.analyze_result(result)

        self.assertEqual(analysis.chart_type, "line")
        self.assertEqual(list(from_json(analysis.plotly_json).data[0].y), [2, 4])

    def test_month_charts_sort_sql_dates_and_timestamps_preserving_the_calendar_month(self) -> None:
        rows = [["2024-03-01T00:00:00+00:00", 30], ["2024-01-01", 10], ["2024-02-01T00:00:00+03:00", 25]]
        for column, question, expected in (
            ("month", "Покажи динамику продаж по месяцам", "line"),
            ("месяц", "Построй столбчатый график динамики продаж по месяцам", "bar"),
        ):
            with self.subTest(column=column, question=question):
                result = QueryResult(columns=[column, "sales"], rows=rows, dtypes=["str", "int"], row_count=3)

                analysis = self.analyze_result(result, question)

                self.assertEqual(analysis.chart_type, expected)
                figure = from_json(analysis.plotly_json)
                self.assertEqual(list(figure.data[0].x), ["2024-01-01", "2024-02-01", "2024-03-01"])
                self.assertEqual(list(figure.data[0].y), [10, 25, 30])
                self.assertEqual(figure.layout.xaxis.type, "date")
                self.assertIn("2024-03-01", analysis.insights[0])

    def test_year_charts_keep_numeric_years_and_honor_explicit_chart_choice(self) -> None:
        for column, question, expected in (
            ("year", "Сравни продажи за 2023 и 2024 годы", "line"),
            ("год", "Построй столбчатую диаграмму продаж за 2023 и 2024 годы", "bar"),
            ("year", "Построй диаграмму столбцами по годам", "bar"),
            ("year", "Покажи график в виде столбцов", "bar"),
            ("year", "Построй линейный график продаж", "line"),
        ):
            with self.subTest(column=column, question=question):
                result = QueryResult(
                    columns=["sales", column], rows=[[15, 2024], [10, 2023]], dtypes=["int", "int"], row_count=2
                )

                analysis = self.analyze_result(result, question)

                self.assertEqual(analysis.chart_type, expected)
                figure = from_json(analysis.plotly_json)
                self.assertEqual(list(figure.data[0].x), [2023, 2024])
                self.assertEqual(list(figure.data[0].y), [10, 15])
                self.assertEqual(list(figure.layout.xaxis.tickvals), [2023, 2024])
                self.assertIn("15 («2024»)", analysis.insights[0])

    def test_year_axis_rejects_fractional_nonfinite_and_out_of_range_floats(self) -> None:
        invalid = (2024.5, float("nan"), float("inf"), float("-inf"), 999.0, 10000.0)
        rows = [[9999.0, 20], [1000.0, 10]] + [[value, 50] for value in invalid]
        result = QueryResult(columns=["year", "sales"], rows=rows, row_count=len(rows))

        analysis = self.analyze_result(result)

        self.assertEqual(analysis.chart_type, "line")
        trace = from_json(analysis.plotly_json).data[0]
        self.assertEqual(list(trace.x), [1000, 9999])
        self.assertEqual(list(trace.y), [10, 20])
        self.assertIn("NULL или некорректных значений — 6", analysis.warnings[0])

    def test_text_months_are_categories_only(self) -> None:
        result = QueryResult(
            columns=["месяц", "sales"], rows=[["Январь", 10], ["Февраль", 15]], row_count=2
        )

        categorical = self.analyze_result(result, "Сравни продажи по месяцам")
        self.assertEqual(categorical.chart_type, "bar")
        self.assertEqual(list(from_json(categorical.plotly_json).data[0].x), ["Январь", "Февраль"])

        temporal = self.analyze_result(result, "Покажи динамику по месяцам")
        self.assertEqual(temporal.chart_type, "table")
        self.assertIn("нет временной оси", temporal.summary)

    def test_time_requests_require_a_supported_axis(self) -> None:
        for column, rows in (
            ("department", [["A", 10], ["B", 15]]),
            ("year_code", [[2023, 10], [2024, 15]]),
            ("label", [["2024-01-01", 10], ["2024-02-01", 15]]),
        ):
            for question in (
                "Покажи динамику продаж",
                "Построй линейную диаграмму",
                "Построй столбчатую диаграмму динамики продаж",
            ):
                with self.subTest(column=column, question=question):
                    result = QueryResult(columns=[column, "sales"], rows=rows, row_count=2)

                    analysis = self.analyze_result(result, question)

                    self.assertEqual(analysis.chart_type, "table")
                    self.assertIn("нет временной оси", analysis.summary)

    def test_duplicate_periods_require_aggregation_even_if_one_metric_is_null(self) -> None:
        for column, rows in (
            ("month", [["2024-02-01", 10], ["2024-02-01T00:00:00+03:00", None], ["2024-03-01", 15]]),
            ("year", [[2023, 10], [2023, None], [2024, 15]]),
        ):
            with self.subTest(column=column):
                result = QueryResult(columns=[column, "sales"], rows=rows, row_count=3)

                analysis = self.analyze_result(result, "Построй столбчатую диаграмму")

                self.assertEqual(analysis.chart_type, "table")
                self.assertIn("нужна агрегация", analysis.summary)

    def test_invalid_period_rows_are_excluded_and_reported(self) -> None:
        for column, rows in (
            ("month", [["2024-01-01", 10], ["2024-02-01", 15], ["2024-03-15", 2], [None, 3], ["2024-04-01", None]]),
            ("year", [[2023, 10], [2024, 15], [12, 2], ["2025", 3], [2026, None]]),
        ):
            with self.subTest(column=column):
                result = QueryResult(columns=[column, "sales"], rows=rows, row_count=5, truncated=True)

                analysis = self.analyze_result(result, "Покажи динамику продаж")

                self.assertEqual(analysis.chart_type, "line")
                self.assertEqual(list(from_json(analysis.plotly_json).data[0].y), [10, 15])
                self.assertEqual(len(analysis.warnings), 2)
                self.assertIn("усечён", analysis.warnings[0])
                self.assertIn("NULL или некорректных значений — 3", analysis.warnings[1])

    def test_period_line_requires_two_valid_points(self) -> None:
        result = QueryResult(columns=["year", "sales"], rows=[[2024, 15], [2025, None]], row_count=2)

        analysis = self.analyze_result(result, "Покажи динамику продаж")

        self.assertEqual(analysis.chart_type, "table")
        self.assertIn("две корректные точки", analysis.summary)
        self.assertIn("NULL или некорректных значений — 1", analysis.warnings[0])

    def test_conflicting_explicit_chart_requests_use_table(self) -> None:
        result = QueryResult(columns=["year", "sales"], rows=[[2023, 10], [2024, 15]], row_count=2)

        analysis = self.analyze_result(result, "Построй линейный график и столбчатую диаграмму")

        self.assertEqual(analysis.chart_type, "table")
        self.assertIn("два вида графика", analysis.summary)

    def test_line_sorts_timestamps_by_instant_and_clock_values_by_time(self) -> None:
        cases = (
            ("event_timestamp", [["2024-05-05T09:00:00+02:00", 1], ["2024-05-05T08:30:00Z", 2]], [1, 2]),
            ("время", [["12:00:30", 3], [time(6, 0), 4]], [4, 3]),
        )
        for name, rows, expected in cases:
            with self.subTest(name=name):
                result = QueryResult(columns=[name, "value"], rows=rows, row_count=len(rows))
                analysis = self.analyze_result(result)
                self.assertEqual(analysis.chart_type, "line")
                self.assertEqual(list(from_json(analysis.plotly_json).data[0].y), expected)

    def test_line_reports_invalid_rows_and_truncation(self) -> None:
        rows = [
            [None, 12], ["2024-02-30", 7], ["2024-03-03", None],
            ["2024-03-04", "3"], ["2024-03-05", True], ["2024-03-06", float("inf")],
            ["2024-03-07", Decimal("sNaN")], ["2024-03-08", 0],
        ]
        result = QueryResult(columns=["flight_date", "count"], rows=rows, row_count=len(rows), truncated=True)

        analysis = self.analyze_result(result)

        self.assertEqual(analysis.chart_type, "line")
        trace = from_json(analysis.plotly_json).data[0]
        self.assertEqual(list(trace.x), ["2024-03-08"])
        self.assertEqual(list(trace.y), [0])
        self.assertEqual(len(analysis.warnings), 2)
        self.assertIn("усечён", analysis.warnings[0])
        self.assertIn("NULL или некорректных значений — 7", analysis.warnings[1])

    def test_temporal_roles_and_values_must_be_unambiguous(self) -> None:
        cases = (
            (["flight_date", "value"], [["Monday", 1]], [], "table"),
            (["flight_date", "value"], [[20240505, 1]], [], "table"),
            (["label", "value"], [["2024-05-05", 1]], ["date", "int"], "table"),
            (["candidate", "value"], [["2024-05-05", 1]], [], "bar"),
            (["flight_date", "flight_id"], [["2024-05-05", 1]], [], "table"),
            (["date", "DATE"], [["2024-05-05", 1]], [], "table"),
            (["date", "value"], [["2024-05-05", None]], [], "table"),
            (["date", "value"], [["2024-05-05", 1], ["2024-05-05", 2]], [], "table"),
            (["date", "value"], [["2024-05-05", 1], ["2024-05-05T00:00", None]], [], "table"),
            (["time", "value"], [["09:00:00", 1], ["2024-05-05", 2]], [], "table"),
            (["timestamp", "value"], [["2024-05-05T07:00Z", 1], ["2024-05-05T09:00+02:00", 2]], [], "table"),
            (["timestamp", "value"], [["2024-05-05T07:00Z", 1], ["2024-05-05T09:00", 2]], [], "table"),
        )
        for columns, rows, dtypes, expected in cases:
            with self.subTest(columns=columns, rows=rows):
                result = QueryResult(columns=columns, rows=rows, dtypes=dtypes, row_count=len(rows))
                self.assertEqual(self.analyze_result(result).chart_type, expected)

    def test_legacy_chat_response_without_analysis(self) -> None:
        response = ChatResponse.model_validate_json(
            '{"answer":"Итого 0","sql":"SELECT 0","result":{"columns":["total"],"rows":[[0]],"row_count":1}}'
        )

        self.assertIsNone(response.analysis)
        self.assertEqual(response.answer, "Итого 0")
        self.assertEqual(response.sql, "SELECT 0")
        self.assertEqual(response.result.rows, [[0]])

    def test_bar_for_flight_statuses_and_inventory_changes(self) -> None:
        cases = (
            (
                ["status", "flight_count"], [["Выполнен", 12], ["Отменён", 0]],
                [], ("status", "flight_count"), ["Выполнен", "Отменён"], [12, 0],
            ),
            (
                ["stock_change", "warehouse"], [[-5, "Север"], [Decimal("2.5"), "Юг"]],
                ["Decimal", "str"], ("warehouse", "stock_change"), ["Север", "Юг"], [-5, 2.5],
            ),
        )
        for columns, rows, dtypes, axes, categories, values in cases:
            with self.subTest(columns=columns):
                result = QueryResult(columns=columns, rows=rows, dtypes=dtypes, row_count=len(rows))

                analysis = self.analyze_result(result)

                self.assertEqual(analysis.chart_type, "bar")
                figure = from_json(analysis.plotly_json)
                self.assertEqual(figure.data[0].type, "bar")
                self.assertEqual(list(figure.data[0].x), categories)
                self.assertEqual(list(figure.data[0].y), values)
                self.assertEqual(figure.layout.xaxis.title.text, axes[0])
                self.assertEqual(figure.layout.yaxis.title.text, axes[1])
                self.assertIn(axes[1], figure.layout.title.text)
                self.assertEqual(analysis.warnings, [])

    def test_bar_reports_excluded_rows_and_truncation(self) -> None:
        rows = [
            ["Первый", None], ["Второй", -2], [None, 4], ["Третий", "ошибка"],
            ["Четвёртый", True], ["Пятый", float("inf")], [" ", 3],
        ]
        result = QueryResult(
            columns=["category", "value"], rows=rows, dtypes=["str", "int"],
            row_count=len(rows), truncated=True,
        )

        analysis = self.analyze_result(result)

        self.assertEqual(analysis.chart_type, "bar")
        trace = from_json(analysis.plotly_json).data[0]
        self.assertEqual(list(trace.x), ["Второй"])
        self.assertEqual(list(trace.y), [-2])
        self.assertEqual(len(analysis.warnings), 2)
        self.assertIn("усечён", analysis.warnings[0])
        self.assertIn("NULL или некорректных значений — 6", analysis.warnings[1])

    def test_bar_insight_reports_the_maximum_in_the_displayed_data(self) -> None:
        result = QueryResult(
            columns=["status", "flight_count"],
            rows=[["Выполнен", 12], ["Отменён", 0], ["Задержан", 12]],
            row_count=3,
            truncated=True,
        )

        analysis = self.analyze_result(result)
        self.assertEqual(
            analysis.insights, ["Среди показанных категорий максимум «flight_count» — 12 — совпадает у 2 категорий."]
        )
        self.assertIn("усечён", analysis.warnings[0])

        unique_maximum = self.analyze_result(result.model_copy(update={"rows": result.rows[:2], "row_count": 2}))
        self.assertEqual(
            unique_maximum.insights, ["Среди показанных категорий максимум «flight_count» — 12 («Выполнен»)."]
        )

    def test_misleading_dtype_does_not_override_text_categories(self) -> None:
        for labels in (["001", "002"], ["2024-05-05", "Прочие"]):
            with self.subTest(labels=labels):
                result = QueryResult(
                    columns=["category", "value"],
                    rows=[[labels[0], 2], [labels[1], 3]],
                    dtypes=["date", "int"],
                    row_count=2,
                )

                analysis = self.analyze_result(result)

                self.assertEqual(analysis.chart_type, "bar")
                self.assertEqual(list(from_json(analysis.plotly_json).data[0].x), labels)
                self.assertEqual(analysis.warnings, [])

    def test_table_explains_why_a_chart_cannot_be_built(self) -> None:
        cases = (
            (["city", "postal_code"], [["A", 75001], ["B", 69001]], "код или идентификатор"),
            (["date", "zoneCode"], [["2024-05-05", 4]], "код или идентификатор"),
            (["date", "value"], [["09:00:00", 2], ["10:00:00", 3]], "не соответствуют названию"),
            (["category", "value"], [["A", 2], ["A", 3]], "повторяющихся категорий"),
            (["date", "value"], [["2024-05-05", 2], ["2024-05-05", 3]], "повторяющихся временных отметок"),
            (["first", "second"], [["A", 2], [3, "B"]], "неоднозначны"),
            (["category", "value"], [["A", None]], "Нет строк"),
        )
        for columns, rows, reason in cases:
            with self.subTest(columns=columns, rows=rows):
                result = QueryResult(columns=columns, rows=rows, row_count=len(rows))

                analysis = self.analyze_result(result)

                self.assertEqual(analysis.chart_type, "table")
                self.assertIn(reason, analysis.summary)

    def test_non_finite_scalar_uses_table(self) -> None:
        for value in (float("nan"), float("inf"), float("-inf"), Decimal("sNaN")):
            with self.subTest(value=value):
                result = QueryResult(columns=["total"], rows=[[value]], row_count=1)

                analysis = self.analyze_result(result)

                self.assertEqual(analysis.chart_type, "table")
                self.assertIn("конечного числового значения", analysis.summary)

    def test_two_columns_use_table_when_bar_roles_or_categories_are_unclear(self) -> None:
        cases = (
            (["value", "value"], [["A", 2]]),
            (["status", "flight_id"], [["A", 2]]),
            (["warehouse", "warehouseId"], [["A", 2]]),
            (["category", "value"], [["A", 2], ["A", 3]]),
            (["category", "value"], [["A", 2], ["A", None]]),
            (["first", "second"], [["A", 2], [3, "B"]]),
            (["first", "second"], [[1, 2], [3, 4]]),
            (["first", "second"], [["A", "B"]]),
            (["category", "value"], [["A", None], ["B", float("nan")]]),
        )
        for columns, rows in cases:
            with self.subTest(columns=columns, rows=rows):
                result = QueryResult(columns=columns, rows=rows, row_count=len(rows))

                analysis = self.analyze_result(result)

                self.assertEqual(analysis.chart_type, "table")
                self.assertIsNone(analysis.plotly_json)

    def test_empty_result(self) -> None:
        result = QueryResult(columns=["total"], rows=[], row_count=0)

        analysis = self.analyze_result(result)

        self.assertEqual(analysis.summary, "Запрос не вернул строк.")
        self.assertEqual(analysis.chart_type, "none")
        self.assertIsNone(analysis.plotly_json)
        self.assertEqual(analysis.warnings, [])

    def test_numeric_cell_including_zero(self) -> None:
        for value in (0, -3, 1.5, Decimal("2.75")):
            with self.subTest(value=value):
                result = QueryResult(columns=["total"], rows=[[value]], row_count=1)

                analysis = self.analyze_result(result)

                self.assertEqual(analysis.summary, f"Запрос вернул числовое значение {value}.")
                self.assertEqual(analysis.chart_type, "none")
                self.assertIsNone(analysis.plotly_json)

    def test_other_shapes_and_values_use_table(self) -> None:
        cases = (
            (["value"], [[None]]),
            (["value"], [[False]]),
            (["value"], [["0"]]),
            (["value"], [[1], [2]]),
            (["value", "value"], [[1, 2]]),
        )
        for columns, rows in cases:
            with self.subTest(columns=columns, rows=rows):
                result = QueryResult(columns=columns, rows=rows, row_count=len(rows))

                analysis = self.analyze_result(result)

                self.assertEqual(analysis.chart_type, "table")
                self.assertIn(f"Возвращено строк — {len(rows)}.", analysis.summary)
                self.assertIsNone(analysis.plotly_json)

    def test_truncation_warning_for_every_result_shape(self) -> None:
        for rows in ([], [[0]], [[{"items": [1, 2]}], [None]]):
            with self.subTest(rows=rows):
                result = QueryResult(
                    columns=["value"], rows=rows, row_count=len(rows), truncated=True
                )

                analysis = self.analyze_result(result)

                self.assertEqual(
                    analysis.warnings, ["Результат усечён из-за ограничения числа строк."]
                )
