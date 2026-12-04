from decimal import Decimal

from app.contracts.analysis import AnalysisResult
from app.contracts.chat import QueryResult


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

    return AnalysisResult(
        summary=f"Результат представлен в таблице. Возвращено строк — {len(result.rows)}.",
        chart_type="table",
        warnings=warnings,
    )
