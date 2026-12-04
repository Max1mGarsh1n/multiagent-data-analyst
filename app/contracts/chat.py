# Описывает источник данных, результат SQL и ответ чата.

from typing import Any

from pydantic import BaseModel, Field, model_validator

from app.contracts.analysis import AnalysisResult


# Описывает источник для интерфейса и результат его индексации.
class SourceInfo(BaseModel):
    id: str = Field(min_length=1)
    title: str
    index_count: int | None = None
    index_error: str | None = None


# Хранит SQL, колонки и строки результата запроса.
class QueryResult(BaseModel):
    sql: str = ""
    columns: list[str]
    rows: list[list[Any]]
    dtypes: list[str] = Field(default_factory=list)
    row_count: int = Field(ge=0)
    elapsed_ms: float = Field(default=0, ge=0)
    truncated: bool = False

    # Проверяет согласованность формы строк и колонок результата.
    @model_validator(mode="after")
    def validate_rows(self) -> "QueryResult":
        if any(len(row) != len(self.columns) for row in self.rows):
            raise ValueError("Число значений строки должно совпадать с числом колонок.")
        return self


# Объединяет текст ответа, SQL, результат и необязательный анализ.
class ChatResponse(BaseModel):
    answer: str
    sql: str | None = None
    result: QueryResult | None = None
    analysis: AnalysisResult | None = None
