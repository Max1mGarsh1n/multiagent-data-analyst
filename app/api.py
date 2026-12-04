# Предоставляет HTTP API для чата, источников данных, каталога и индексации.

from collections import defaultdict, deque
from threading import Lock

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from sqlalchemy import URL
from sqlalchemy.exc import SQLAlchemyError

from app.agents.analyst import analyze
from app.agents.sql_agent import answer_question
from app.config import Settings
from app.connectors.postgres import CatalogError, read_schema
from app.connectors.sources import create_source, delete_source, get_source, list_sources as configured_sources, update_source
from app.contracts.chat import ChatResponse, SourceInfo
from app.contracts.schema import TableDoc
from app.llm.client import LLMSettings
from app.rag.indexer import IndexError as RagIndexError, delete_index, index_catalog, source_fingerprint
from app.rag.retriever import get_catalog, source_schema_name, source_url


# Описывает вопрос пользователя, источник и сессию чата.
class ChatRequest(BaseModel):
    question: str = Field(min_length=1, max_length=Settings.integer("CHAT_QUESTION_MAX_LENGTH"))
    source_id: str = Field(min_length=1)
    session_id: str = Field(min_length=1)


# Проверяет параметры подключения к источнику PostgreSQL.
class SourceRequest(BaseModel):
    title: str = Field(min_length=1, max_length=200)
    host: str = Field(min_length=1, max_length=253)
    port: int = Field(default_factory=lambda: Settings.integer("SOURCE_FORM_PORT"), ge=1, le=65535)
    database: str = Field(min_length=1, max_length=200)
    username: str = Field(min_length=1, max_length=200)
    password: str = Field(default="", max_length=1000, repr=False)
    schema_name: str = Field(default_factory=lambda: Settings.text("SOURCE_FORM_SCHEMA"), alias="schema", min_length=1, max_length=200)


# Допускает сохранение прежнего пароля при изменении подключения.
class SourceUpdateRequest(SourceRequest):
    password: str | None = Field(default=None, max_length=1000, repr=False)


app = FastAPI(title="Multiagent Data Analyst API", version="0.1.0")

_SESSIONS: dict[tuple[str, str], deque[dict[str, str]]] = defaultdict(lambda: deque(maxlen=Settings.integer("CHAT_HISTORY_MAX_MESSAGES")))
_SESSION_LOCK = Lock()


# Возвращает состояние API и выбранные настройки языковой модели.
@app.get("/health")
def health() -> dict[str, str]:
    settings = LLMSettings.from_env()
    return {
        "status": "ok",
        "llm_model": settings.model,
        "llm_base_url": settings.base_url,
    }


# Возвращает доступные источники данных.
@app.get("/sources", response_model=list[SourceInfo])
def list_sources() -> list[SourceInfo]:
    return configured_sources()


# Проверяет и сохраняет подключение, затем запускает индексацию.
@app.post("/sources", response_model=SourceInfo)
def add_source(request: SourceRequest) -> SourceInfo:
    try:
        values = request.model_dump(by_alias=True)
        url = URL.create("postgresql+psycopg", username=request.username.strip(), password=request.password, host=request.host.strip(), port=request.port, database=request.database.strip())
        read_schema(url, request.schema_name.strip(), include_profiles=False)
        source = create_source(**values)
    except (ValueError, CatalogError) as error:
        raise HTTPException(status_code=400, detail=str(error)) from None
    return _index_after_save(source)


# Запускает индексацию и сохраняет сообщение об ошибке в результате.
def _index_after_save(source: SourceInfo) -> SourceInfo:
    try:
        source.index_count = index_source(source.id)["count"]
    except HTTPException as error:
        source.index_error = str(error.detail)
    return source


# Возвращает параметры подключения без пароля.
@app.get("/sources/{source_id}")
def source_details(source_id: str) -> dict[str, str | int]:
    try:
        source = get_source(source_id)
        return {key: value for key, value in source.items() if key != "password"}
    except ValueError as error:
        raise HTTPException(status_code=404, detail=str(error)) from None


# Обновляет подключение, очищает историю и перестраивает индекс.
@app.put("/sources/{source_id}", response_model=SourceInfo)
def edit_source(source_id: str, request: SourceUpdateRequest) -> SourceInfo:
    try:
        old = get_source(source_id)
        values = request.model_dump(by_alias=True)
        values["password"] = old["password"] if request.password is None else request.password
        url = URL.create("postgresql+psycopg", username=request.username.strip(), password=values["password"], host=request.host.strip(), port=request.port, database=request.database.strip())
        read_schema(url, request.schema_name.strip(), include_profiles=False)
        source = update_source(source_id, **values)
    except (ValueError, CatalogError) as error:
        raise HTTPException(status_code=400, detail=str(error)) from None
    with _SESSION_LOCK:
        for key in [key for key in _SESSIONS if key[1] == source_id]:
            del _SESSIONS[key]
    return _index_after_save(source)


# Удаляет подключение, его индекс и связанные сессии.
@app.delete("/sources/{source_id}")
def remove_source(source_id: str) -> dict[str, str]:
    try:
        get_source(source_id)
        delete_index(source_id)
        delete_source(source_id)
    except ValueError as error:
        raise HTTPException(status_code=400, detail=str(error)) from None
    except SQLAlchemyError:
        raise HTTPException(status_code=503, detail="Не удалось удалить индекс: служебная база недоступна.") from None
    with _SESSION_LOCK:
        for key in [key for key in _SESSIONS if key[1] == source_id]:
            del _SESSIONS[key]
    return {"status": "deleted"}


# Читает каталог источника и строит его векторный индекс.
@app.post("/sources/{source_id}/index")
def index_source(source_id: str) -> dict[str, int]:
    try:
        tables = get_catalog(source_id, include_profiles=False)
        count = index_catalog(source_id, tables, source_fingerprint(source_url(source_id), source_schema_name(source_id)))
        return {"count": count}
    except (ValueError, CatalogError) as error:
        raise HTTPException(status_code=400, detail=str(error)) from None
    except RagIndexError as error:
        raise HTTPException(status_code=503, detail=str(error)) from None
    except SQLAlchemyError:
        raise HTTPException(status_code=503, detail="Служебная база индекса недоступна. Проверь PostgreSQL с pgvector.") from None


# Возвращает каталог таблиц выбранного источника.
@app.get("/sources/{source_id}/catalog", response_model=list[TableDoc])
def catalog(source_id: str) -> list[TableDoc]:
    try:
        return get_catalog(source_id)
    except (ValueError, CatalogError) as error:
        raise HTTPException(status_code=400, detail=str(error)) from None


# Обрабатывает вопрос и возвращает результат чата.
@app.post("/chat", response_model=ChatResponse)
def chat(request: ChatRequest) -> ChatResponse:
    question = request.question.strip()
    if not question:
        raise HTTPException(status_code=400, detail="Вопрос должен быть непустой строкой.")

    with _SESSION_LOCK:
        history = list(_SESSIONS[(request.session_id, request.source_id)])

    try:
        response = answer_question(question, request.source_id, history=history, analyzer=analyze)
    except (ValueError, CatalogError) as error:
        raise HTTPException(status_code=400, detail=str(error)) from None
    except RagIndexError as error:
        raise HTTPException(status_code=503, detail=str(error)) from None

    with _SESSION_LOCK:
        session_history = _SESSIONS[(request.session_id, request.source_id)]
        session_history.append({"role": "user", "content": f"Предыдущий вопрос: {question}"})
        if response.sql:
            session_history.append({"role": "assistant", "content": f"Использованный SQL:\n{response.sql}"})

    return response
