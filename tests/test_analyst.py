import unittest
from decimal import Decimal

from plotly.io import from_json

from app.agents.analyst import analyze
from app.contracts.chat import QueryResult


class AnalystTests(unittest.TestCase):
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
                original = result.model_copy(deep=True)

                analysis = analyze("Как распределены значения?", result)

                self.assertEqual(analysis.chart_type, "bar")
                figure = from_json(analysis.plotly_json)
                self.assertEqual(figure.data[0].type, "bar")
                self.assertEqual(list(figure.data[0].x), categories)
                self.assertEqual(list(figure.data[0].y), values)
                self.assertEqual(figure.layout.xaxis.title.text, axes[0])
                self.assertEqual(figure.layout.yaxis.title.text, axes[1])
                self.assertIn(axes[1], figure.layout.title.text)
                self.assertEqual(analysis.warnings, [])
                self.assertEqual(result, original)

    def test_bar_reports_excluded_rows_and_truncation(self) -> None:
        rows = [
            ["Первый", None], ["Второй", -2], [None, 4], ["Третий", "ошибка"],
            ["Четвёртый", True], ["Пятый", float("inf")], [" ", 3],
        ]
        result = QueryResult(
            columns=["category", "value"], rows=rows, dtypes=["str", "int"],
            row_count=len(rows), truncated=True,
        )

        analysis = analyze("Как распределены значения?", result)

        self.assertEqual(analysis.chart_type, "bar")
        trace = from_json(analysis.plotly_json).data[0]
        self.assertEqual(list(trace.x), ["Второй"])
        self.assertEqual(list(trace.y), [-2])
        self.assertEqual(len(analysis.warnings), 2)
        self.assertIn("усечён", analysis.warnings[0])
        self.assertIn("NULL или некорректных значений — 6", analysis.warnings[1])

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

                analysis = analyze("Что вернул запрос?", result)

                self.assertEqual(analysis.chart_type, "table")
                self.assertIsNone(analysis.plotly_json)

    def test_empty_result(self) -> None:
        result = QueryResult(columns=["total"], rows=[], row_count=0)

        analysis = analyze("Каков итог?", result)

        self.assertEqual(analysis.summary, "Запрос не вернул строк.")
        self.assertEqual(analysis.chart_type, "none")
        self.assertIsNone(analysis.plotly_json)
        self.assertEqual(analysis.warnings, [])

    def test_numeric_cell_including_zero(self) -> None:
        for value in (0, -3, 1.5, Decimal("2.75")):
            with self.subTest(value=value):
                result = QueryResult(columns=["total"], rows=[[value]], row_count=1)

                analysis = analyze("Каков итог?", result)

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

                analysis = analyze("Что вернул запрос?", result)

                self.assertEqual(analysis.chart_type, "table")
                self.assertIn(f"Возвращено строк — {len(rows)}.", analysis.summary)
                self.assertIsNone(analysis.plotly_json)

    def test_truncation_warning_for_every_result_shape(self) -> None:
        for rows in ([], [[0]], [[{"items": [1, 2]}], [None]]):
            with self.subTest(rows=rows):
                result = QueryResult(
                    columns=["value"], rows=rows, row_count=len(rows), truncated=True
                )
                original = result.model_copy(deep=True)

                analysis = analyze("Что вернул запрос?", result)

                self.assertEqual(
                    analysis.warnings, ["Результат усечён из-за ограничения числа строк."]
                )
                self.assertEqual(result, original)
