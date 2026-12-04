# Задаёт общий интерфейс клиента сервера и ошибку обращения к нему.

from typing import Protocol

from app.contracts.chat import ChatResponse, SourceInfo
from app.contracts.schema import TableDoc


# Сообщает интерфейсу об ошибке обращения к серверной части.
class BackendError(RuntimeError):
    """A backend request could not be completed."""


# Описывает операции, необходимые интерфейсу для работы с сервером.
class BackendClient(Protocol):
    # Описывает получение списка источников.
    def list_sources(self) -> list[SourceInfo]: ...

    # Описывает получение каталога источника.
    def get_catalog(self, source_id: str) -> list[TableDoc]: ...

    # Описывает отправку вопроса и получение ответа.
    def chat(self, question: str, source_id: str, session_id: str) -> ChatResponse: ...
