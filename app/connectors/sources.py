# Хранит настройки источников PostgreSQL и управляет ими.

import json
import os
from pathlib import Path
from threading import RLock
from typing import TypedDict
from uuid import uuid4

from sqlalchemy import URL

from app.contracts.chat import SourceInfo
from app.config import Settings


_LOCK = RLock()
_PATH = Path(__file__).resolve().parents[2] / Settings.text("SOURCE_CONFIG_PATH")


# Описывает локально сохраняемые параметры источника.
class SourceRecord(TypedDict):
    id: str
    title: str
    host: str
    port: int
    database: str
    username: str
    password: str
    schema: str


# Читает сохранённые подключения из локального файла.
def _load() -> list[SourceRecord]:
    if not _PATH.exists():
        return []
    try:
        data = json.loads(_PATH.read_text(encoding="utf-8"))
        if not isinstance(data, list):
            raise ValueError
        return data
    except (OSError, ValueError):
        raise ValueError("Не удалось прочитать локальные настройки источников.") from None


# Возвращает доступные источники данных.
def list_sources() -> list[SourceInfo]:
    with _LOCK:
        configured = [SourceInfo(id="demo", title="PostgreSQL · Настройки окружения")] if Settings.text("SOURCE_DATABASE_URL", allow_empty=True) else []
        return [*configured, *[SourceInfo(id=item["id"], title=item["title"]) for item in _load()]]


# Находит параметры подключения по его идентификатору.
def get_source(source_id: str) -> SourceRecord:
    with _LOCK:
        for item in _load():
            if item["id"] == source_id:
                return item
    raise ValueError("Источник не найден.")


# Сохраняет список подключений в локальный файл.
def _save(items: list[SourceRecord]) -> None:
    temp_path = _PATH.with_name(_PATH.name + ".tmp")
    try:
        temp_path.write_text(json.dumps(items, ensure_ascii=False, indent=2), encoding="utf-8")
        os.replace(temp_path, _PATH)
    except OSError:
        temp_path.unlink(missing_ok=True)
        raise ValueError("Не удалось сохранить настройки источника.") from None


# Добавляет подключение и возвращает его публичное описание.
def create_source(*, title: str, host: str, port: int, database: str, username: str, password: str, schema: str) -> SourceInfo:
    if not all(value.strip() for value in (title, host, database, username, schema)) or not 1 <= port <= 65535:
        raise ValueError("Заполни название, адрес, порт, базу, пользователя и схему PostgreSQL.")
    item: SourceRecord = {"id": uuid4().hex, "title": title.strip(), "host": host.strip(), "port": port, "database": database.strip(), "username": username.strip(), "password": password, "schema": schema.strip()}
    with _LOCK:
        items = _load()
        items.append(item)
        _save(items)
    return SourceInfo(id=item["id"], title=item["title"])


# Изменяет параметры существующего подключения.
def update_source(source_id: str, *, title: str, host: str, port: int, database: str, username: str, password: str, schema: str) -> SourceInfo:
    if not all(value.strip() for value in (title, host, database, username, schema)) or not 1 <= port <= 65535:
        raise ValueError("Заполни название, адрес, порт, базу, пользователя и схему PostgreSQL.")
    with _LOCK:
        items = _load()
        for item in items:
            if item["id"] == source_id:
                item.update(title=title.strip(), host=host.strip(), port=port, database=database.strip(), username=username.strip(), password=password, schema=schema.strip())
                _save(items)
                return SourceInfo(id=source_id, title=item["title"])
    raise ValueError("Источник не найден.")


# Удаляет параметры выбранного подключения.
def delete_source(source_id: str) -> None:
    with _LOCK:
        items = _load()
        remaining = [item for item in items if item["id"] != source_id]
        if len(items) == len(remaining):
            raise ValueError("Источник не найден.")
        _save(remaining)


# Формирует адрес подключения к выбранному источнику.
def source_url(item: SourceRecord) -> URL:
    return URL.create("postgresql+psycopg", username=item["username"], password=item["password"], host=item["host"], port=item["port"], database=item["database"])
