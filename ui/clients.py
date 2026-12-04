# Содержит тестовый клиент и HTTP-клиент для интерфейса.

import json
import math
import plotly.graph_objects as go
from http.client import HTTPException
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.parse import quote, urlsplit
from urllib.request import Request, urlopen

from pydantic import TypeAdapter, ValidationError

from app.connectors.postgres import CatalogError
from app.config import Settings
from app.contracts.chat import ChatResponse, QueryResult, SourceInfo
from app.contracts.analysis import AnalysisResult
from app.contracts.schema import TableDoc
from app.rag.retriever import get_catalog
from ui.backend import BackendError


# Возвращает подготовленные ответы для проверки интерфейса.
class TestBackend:
    """Explicit UI fixtures. Catalog metadata comes from the configured database."""

    # Выбирает тестовый сценарий ответа.
    def __init__(self, scenario: str = "Таблица") -> None:
        self.scenario = scenario

    # Возвращает доступные источники данных.
    def list_sources(self) -> list[SourceInfo]:
        return [SourceInfo(id="demo", title="PostgreSQL · demo")]

    # Читает реальный каталог для выбранного тестового источника.
    def get_catalog(self, source_id: str) -> list[TableDoc]:
        try:
            return get_catalog(source_id)
        except (CatalogError, ValueError) as error:
            raise BackendError(str(error)) from None

    # Проверяет доступность каталога тестового источника.
    def check_source(self, source_id: str) -> None:
        try:
            get_catalog(source_id, include_profiles=False)
        except (CatalogError, ValueError) as error:
            raise BackendError(str(error)) from None

    # Возвращает заранее подготовленный тестовый ответ.
    def chat(self, question: str, source_id: str, session_id: str) -> ChatResponse:
        if source_id != "demo":
            raise BackendError("Неизвестный источник.")
        if self.scenario == "Ошибка":
            raise BackendError("Тестовая ошибка сервиса. Можно повторить отправку или выбрать другой сценарий.")
        if self.scenario in {"Столбчатый график", "Линейный график", "Одно число"}:
            if self.scenario == "Линейный график":
                columns = ["flight_date", "flights_count"]
                rows = [["2017-08-01", 100], ["2017-08-02", 120], ["2017-08-03", 110]]
                sql = "SELECT flight_date, flights_count FROM example_daily_flights;"
                figure = go.Figure(go.Scatter(x=[row[0] for row in rows], y=[row[1] for row in rows], mode="lines+markers"))
                figure.update_layout(title="Пример числа рейсов по дням", xaxis_title="Дата", yaxis_title="Рейсы")
                analysis = AnalysisResult(summary="Пример динамики числа рейсов.", insights=["Наибольшее значение в примере — 120 рейсов."], chart_type="line", plotly_json=figure.to_json())
            elif self.scenario == "Столбчатый график":
                columns = ["status", "flights_count"]
                rows = [["Scheduled", 120], ["Cancelled", 4]]
                sql = "SELECT status, count(*) AS flights_count FROM bookings.flights GROUP BY status;"
                figure = go.Figure(go.Bar(x=[row[0] for row in rows], y=[row[1] for row in rows]))
                figure.update_layout(title="Пример числа рейсов по статусам", xaxis_title="Статус", yaxis_title="Рейсы")
                analysis = AnalysisResult(summary="Пример распределения рейсов по статусам.", insights=["В примере больше всего рейсов со статусом Scheduled."], chart_type="bar", plotly_json=figure.to_json(), warnings=["Числа в этом примере вымышлены."])
            else:
                columns = ["cancelled_count"]
                rows = [[4]]
                sql = "SELECT count(*) AS cancelled_count FROM bookings.flights WHERE status = 'Cancelled';"
                analysis = AnalysisResult(summary="В примере показаны 4 отменённых рейса.", chart_type="none")
            return ChatResponse(answer="Тестовый ответ: данные и SQL подготовлены заранее.", sql=sql, result=QueryResult(sql=sql, columns=columns, rows=rows, row_count=len(rows)), analysis=analysis)
        rows = [] if self.scenario == "Пустой результат" else [["Scheduled", 120], ["Cancelled", 4]]
        sql = "SELECT status, count(*) AS flights_count\nFROM bookings.flights\nGROUP BY status\nORDER BY flights_count DESC;"
        return ChatResponse(
            answer="Пример ответа для проверки интерфейса. Показаны заранее подготовленные тестовые данные.",
            sql=sql,
            result=QueryResult(sql=sql, columns=["status", "flights_count"], rows=rows, row_count=len(rows)),
        )


# Обращается к серверной части по HTTP.
class HttpBackend:
    # Проверяет адрес API и таймаут HTTP-клиента.
    def __init__(self, base_url: str, timeout: float | None = None) -> None:
        timeout = timeout if timeout is not None else Settings.decimal("API_TIMEOUT_SECONDS")
        try:
            parsed = urlsplit(base_url)
            if parsed.scheme not in {"http", "https"} or not parsed.hostname or parsed.username or parsed.password:
                raise ValueError
            if parsed.query or parsed.fragment or not math.isfinite(timeout) or timeout <= 0:
                raise ValueError
            parsed.port
        except ValueError:
            raise BackendError("Проверь адрес HTTP API и положительный таймаут подключения.") from None
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout

    # Отправляет HTTP-запрос и обрабатывает ошибки ответа.
    def _request(self, path: str, payload: dict[str, Any] | None = None, *, method: str | None = None) -> Any:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8") if payload is not None else None
        request = Request(self.base_url + path, data=body, headers={"Accept": "application/json", "Content-Type": "application/json"}, method=method)
        try:
            with urlopen(request, timeout=self.timeout) as response:
                return json.load(response)
        except HTTPError as error:
            try:
                detail = json.load(error).get("detail")
            except (ValueError, OSError, AttributeError):
                detail = None
            if isinstance(detail, str):
                raise BackendError(detail) from None
            raise BackendError(f"API вернул HTTP {error.code}. Проверь состояние сервиса и выбранный источник.") from None
        except (URLError, OSError, ValueError, HTTPException):
            raise BackendError("API недоступен или вернул некорректный JSON. Проверь адрес и состояние сервиса.") from None

    # Возвращает доступные источники данных.
    def list_sources(self) -> list[SourceInfo]:
        try:
            sources = TypeAdapter(list[SourceInfo]).validate_python(self._request("/sources"))
            if len({source.id for source in sources}) != len(sources):
                raise BackendError("API вернул повторяющиеся идентификаторы источников.")
            return sources
        except ValidationError:
            raise BackendError("Формат списка источников API не соответствует контракту.") from None

    # Отправляет параметры нового подключения в API.
    def add_source(self, values: dict[str, Any]) -> SourceInfo:
        try:
            return SourceInfo.model_validate(self._request("/sources", values))
        except ValidationError:
            raise BackendError("Формат нового источника API не соответствует контракту.") from None

    # Получает параметры выбранного подключения из API.
    def source_details(self, source_id: str) -> dict[str, Any]:
        result = self._request(f"/sources/{quote(source_id, safe='')}")
        if not isinstance(result, dict):
            raise BackendError("API вернул некорректные настройки источника.")
        return result

    # Передаёт изменённые параметры подключения в API.
    def update_source(self, source_id: str, values: dict[str, Any]) -> SourceInfo:
        try:
            return SourceInfo.model_validate(self._request(f"/sources/{quote(source_id, safe='')}", values, method="PUT"))
        except ValidationError:
            raise BackendError("API вернул некорректный результат обновления источника.") from None

    # Запрашивает удаление подключения через API.
    def delete_source(self, source_id: str) -> None:
        self._request(f"/sources/{quote(source_id, safe='')}", method="DELETE")

    # Запускает индексацию источника через API.
    def index_source(self, source_id: str) -> int:
        result = self._request(f"/sources/{quote(source_id, safe='')}/index", {})
        if not isinstance(result, dict) or type(result.get("count")) is not int:
            raise BackendError("API вернул некорректный результат индексации.")
        return result["count"]

    # Получает и проверяет каталог источника из API.
    def get_catalog(self, source_id: str) -> list[TableDoc]:
        try:
            return TypeAdapter(list[TableDoc]).validate_python(self._request(f"/sources/{quote(source_id, safe='')}/catalog"))
        except ValidationError:
            raise BackendError("Формат каталога API не соответствует контракту.") from None

    # Отправляет вопрос в API и проверяет структуру ответа.
    def chat(self, question: str, source_id: str, session_id: str) -> ChatResponse:
        payload = {"question": question, "source_id": source_id, "session_id": session_id}
        try:
            return ChatResponse.model_validate(self._request("/chat", payload))
        except ValidationError:
            raise BackendError("Формат ответа API не соответствует контракту.") from None
