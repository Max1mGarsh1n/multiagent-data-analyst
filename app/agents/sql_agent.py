# Организует поиск схемы, генерацию и выполнение SQL и подготовку ответа.

import json
import re
from typing import Callable, Sequence

from pydantic import BaseModel, Field

from app.connectors.sql_guard import UnsafeSQLError
from app.connectors.sql_runner import SQLExecutionError, execute_readonly_sql
from app.contracts.analysis import AnalysisResult
from app.contracts.chat import ChatResponse, QueryResult
from app.llm.client import LLMError, LocalLLMClient
from app.rag.retriever import resolve_top_k, retrieve_schema, source_schema_name, source_url
from app.config import Settings

AnalyzerFn = Callable[[str, QueryResult], AnalysisResult]



# Описывает решение модели о возможности ответа и сгенерированный SQL.
class SQLPlan(BaseModel):
    can_answer: bool = True
    sql: str = Field(default="")
    reason: str = Field(default="")


SQL_SYSTEM_PROMPT = """Ты — эксперт по PostgreSQL и Text-to-SQL.
Твоя задача: по схеме базы данных и вопросу пользователя сформировать ОДИН корректный read-only SQL-запрос.

Отвечай СТРОГО в JSON формате без лишнего текста:
{
  "can_answer": true,
  "sql": "SELECT ...",
  "reason": "краткое пояснение выбора таблиц"
}

Жёсткие правила:
1. Используй ТОЛЬКО таблицы, колонки, значения примеров и JOIN-пути из переданной схемы.
2. Всегда указывай квалифицированные имена таблиц и имена колонок в двойных кавычках точно в том же регистре, что и в схеме (например, "public"."Customers", "FullName" — без кавычек PostgreSQL переводит имена в нижний регистр).
3. Разрешены только SELECT или WITH ... SELECT. Никаких INSERT/UPDATE/DELETE/DROP/ALTER/CREATE.
4. Для строковых категориальных значений используй точные значения из примеров схемы.
5. Если таблицы или колонки для ответа в схеме нет, верни {"can_answer": false, "sql": "", "reason": "объяснение на русском"}.
6. Для вопросов о динамике, тренде или линейном графике возвращай РОВНО 2 колонки с GROUP BY и ORDER BY по времени:
   - временной интервал с алиасом из допустимых имён оси: "date" или "day" для DATE_TRUNC('day', ...)::date, "month" для DATE_TRUNC('month', ...)::date (не используй TO_CHAR), "year" для EXTRACT(YEAR FROM ...)::int;
   - агрегированный числовой показатель с понятным алиасом без слов id, uuid, code, код.
7. Для вопросов о сравнении категорий или столбчатой диаграмме возвращай РОВНО 2 колонки с GROUP BY и ORDER BY:
   - уникальную текстовую категорию (без повторяющихся значений);
   - агрегированный числовой показатель с понятным алиасом без слов id, uuid, code, код.
8. Прогнозирование и предсказание будущих значений не реализованы. На запрос о прогнозе не выдавай прошлые значения за прогноз: верни {"can_answer": false, "sql": "", "reason": "Функция прогнозирования не реализована: сервис работает только с фактическими данными из базы."}."""


_FORECAST_REQUEST_RE = re.compile(
    r"\b(?:прогноз\w*|спрогнозир\w*|предска\w*|forecast\w*|predict\w*)\b",
    re.IGNORECASE,
)
_FACTUAL_DATA_RE = re.compile(
    r"\b(?:истор\w*|фактич\w*|прошл\w*|динамик\w*|тренд\w*)\b",
    re.IGNORECASE,
)
_FORECAST_REFUSAL = (
    "Функция прогнозирования не реализована: сервис формирует SQL-запросы, описания и графики "
    "только по фактическим данным из базы и не предсказывает будущие значения."
)
_FORECAST_WARNING = (
    "Прогнозирование не реализовано: показаны только фактические данные из базы без расчёта прогноза."
)


ANSWER_SYSTEM_PROMPT = """Ты — аналитик данных. Отвечай на русском языке чётко, кратко и по делу.
Правила:
1. Опирайся ТОЛЬКО на вопрос пользователя, выполненный SQL и полученные строки результата.
2. Не выдумывай числа, категории и выводы, которых нет в данных.
3. Если вернулось 0 строк — прямо напиши, что по заданным условиям данных не найдено.
4. Если передано предупреждение context_warning (или preview_row_count < row_count, или truncated=true), явно укажи, сколько строк показано в превью и что итоги ограничены доступной выборкой."""


# Ограничивает историю диалога перед передачей модели.
def _format_history(history: Sequence[dict[str, str]] | None) -> list[dict[str, str]]:
    if not history:
        return []
    # Keep only recent turns to protect the 8K context budget on 4GB VRAM
    return [dict(item) for item in history[-Settings.integer("CHAT_HISTORY_CONTEXT_MESSAGES"):]]


# Формирует простой ответ при недоступности анализа.
def _fallback_answer(result: QueryResult) -> str:
    if result.row_count == 0:
        return "Запрос выполнен. Строк по выбранным условиям не найдено."
    suffix = " (результат ограничен лимитом сервера)" if result.truncated else ""
    return f"Запрос выполнен, получено строк: {result.row_count}{suffix}."


# Временно формирует текстовый ответ по предварительному просмотру результата.
def _summarize_temporarily(question: str, result: QueryResult, client: LocalLLMClient) -> str:
    """Temporary LLM summary fallback until the dedicated analytics module is plugged in."""
    preview_rows = result.rows[:Settings.integer("SQL_SUMMARY_PREVIEW_ROWS")]
    preview_row_count = len(preview_rows)
    warnings: list[str] = []
    if result.row_count > preview_row_count:
        warnings.append(
            f"В контекст модели переданы только первые {preview_row_count} из {result.row_count} полученных строк; "
            "ограничь вывод только видимой частью."
        )
    if result.truncated:
        warnings.append("Выборка SQL обрезана лимитом строк сервера (truncated=true).")

    summary_payload = {
        "question": question,
        "sql": result.sql,
        "columns": result.columns,
        "rows_preview": preview_rows,
        "preview_row_count": preview_row_count,
        "row_count": result.row_count,
        "truncated": result.truncated,
        "context_warning": " ".join(warnings) if warnings else None,
        "elapsed_ms": result.elapsed_ms,
    }
    try:
        answer_text = client.chat_text(
            [
                {"role": "system", "content": ANSWER_SYSTEM_PROMPT},
                {"role": "user", "content": json.dumps(summary_payload, ensure_ascii=False)},
            ],
            temperature=0.1,
        )
    except LLMError:
        return _fallback_answer(result)
    return answer_text or _fallback_answer(result)


# Формирует ответ о выполнении SQL при сбое автоматического анализа.
def _analysis_failure_answer(result: QueryResult) -> str:
    return (
        f"{_fallback_answer(result)} "
        "Выполнить автоматический анализ результата не удалось — ниже показаны SQL и полученные данные."
    )


# Помечает ответ при смешанном запросе, содержащем просьбу о прогнозе.
def _apply_forecast_disclaimer(response: ChatResponse, question: str) -> ChatResponse:
    if not _FORECAST_REQUEST_RE.search(question):
        return response
    summary = response.answer if _FORECAST_WARNING in response.answer else f"{_FORECAST_WARNING} {response.answer}"
    analysis = response.analysis
    if analysis is not None:
        warnings = analysis.warnings if _FORECAST_WARNING in analysis.warnings else [*analysis.warnings, _FORECAST_WARNING]
        updated_summary = summary if analysis.summary == response.answer else analysis.summary
        analysis = analysis.model_copy(update={"summary": updated_summary, "warnings": warnings})
    return response.model_copy(update={"answer": summary, "analysis": analysis})


# Вызывает поиск схемы, генерацию и выполнение SQL и подготовку ответа.
def answer_question(
    question: str,
    source_id: str,
    *,
    history: Sequence[dict[str, str]] | None = None,
    llm_client: LocalLLMClient | None = None,
    analyzer: AnalyzerFn | None = None,
    top_k: int | None = None,
    max_retries: int | None = None,
) -> ChatResponse:
    """Run Schema-RAG -> SQL generation -> read-only execution (with self-correction) -> analysis."""
    effective_top_k = resolve_top_k(top_k)
    retries = max_retries if max_retries is not None else Settings.integer("SQL_MAX_RETRIES", minimum=0)

    db_url = source_url(source_id)
    schema_name = source_schema_name(source_id)

    if _FORECAST_REQUEST_RE.search(question) and not _FACTUAL_DATA_RE.search(question):
        return ChatResponse(answer=_FORECAST_REFUSAL)

    schema_ctx = retrieve_schema(question, source_id, top_k=effective_top_k)
    schema_prompt = schema_ctx.to_prompt()

    client = llm_client or LocalLLMClient()

    messages: list[dict[str, str]] = [
        {"role": "system", "content": SQL_SYSTEM_PROMPT},
        {"role": "user", "content": f"Схема PostgreSQL:\n{schema_prompt}"},
        *_format_history(history),
        {"role": "user", "content": f"Вопрос пользователя: {question}"},
    ]

    last_error = ""
    candidate_sql: str | None = None
    result: QueryResult | None = None

    for _ in range(retries + 1):
        try:
            plan, raw_response = client.chat_json(messages, SQLPlan, temperature=0.0)
        except ValueError as err:
            last_error = str(err)
            messages.append({
                "role": "user",
                "content": f"Предыдущий ответ не удалось разобрать как JSON ({last_error}). Верни строго JSON: {{\"can_answer\": true, \"sql\": \"...\", \"reason\": \"...\"}}.",
            })
            continue
        except LLMError as err:
            return ChatResponse(answer=str(err))

        if not plan.can_answer or not plan.sql.strip():
            return ChatResponse(
                answer=plan.reason or "По доступной схеме базы данных недостаточно сведений для ответа на этот вопрос.",
            )

        candidate_sql = plan.sql.strip()
        try:
            result = execute_readonly_sql(
                candidate_sql,
                db_url,
                schema_name=schema_name,
            )
            break
        except (UnsafeSQLError, SQLExecutionError) as err:
            last_error = str(err)
            messages.append({"role": "assistant", "content": raw_response})
            messages.append({
                "role": "user",
                "content": (
                    f"SQL не прошёл проверку или завершился ошибкой PostgreSQL:\n{last_error}\n"
                    "Исправь SQL по схеме и верни новый JSON. "
                    "Обрати внимание на двойные кавычки для имён таблиц и колонок с заглавными буквами (например, \"public\".\"Customers\".\"FullName\")."
                ),
            })

    if result is None:
        return ChatResponse(
            answer=(
                f"Не удалось выполнить корректный SQL-запрос после {retries + 1} попыток.\n"
                f"Последняя ошибка: {last_error}"
            ),
            sql=candidate_sql,
        )

    if analyzer is not None:
        try:
            analysis = analyzer(question, result)
            return _apply_forecast_disclaimer(
                ChatResponse(
                    answer=analysis.summary,
                    sql=result.sql,
                    result=result,
                    analysis=analysis,
                ),
                question,
            )
        except Exception:
            return _apply_forecast_disclaimer(
                ChatResponse(
                    answer=_analysis_failure_answer(result),
                    sql=result.sql,
                    result=result,
                    analysis=None,
                ),
                question,
            )

    answer_text = _summarize_temporarily(question, result, client)
    return _apply_forecast_disclaimer(
        ChatResponse(
            answer=answer_text,
            sql=result.sql,
            result=result,
            analysis=None,
        ),
        question,
    )
