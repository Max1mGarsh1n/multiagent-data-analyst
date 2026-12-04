import unittest
from decimal import Decimal

from app.agents.analyst import analyze
from app.contracts.chat import QueryResult


class AnalystTests(unittest.TestCase):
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
