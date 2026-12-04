# Читает и проверяет настройки приложения из окружения и файлов конфигурации.

import os
import math
from pathlib import Path

from dotenv import dotenv_values, load_dotenv


_PROJECT_ROOT = Path(__file__).resolve().parents[1]
_DEFAULTS = dotenv_values(_PROJECT_ROOT / ".env.example")
load_dotenv(_PROJECT_ROOT / ".env", override=False)


# Предоставляет проверенный доступ к настройкам приложения.
class Settings:
    # Возвращает текстовую настройку с учётом значений по умолчанию.
    @staticmethod
    def text(name: str, *, allow_empty: bool = False) -> str:
        value = os.environ.get(name)
        if value is None or (not allow_empty and not value.strip()):
            value = _DEFAULTS.get(name)
        if value is None:
            raise ValueError(f"Отсутствует настройка {name} в .env.example.")
        return value

    # Читает целочисленную настройку и проверяет её нижнюю границу.
    @staticmethod
    def integer(name: str, *, minimum: int = 1) -> int:
        try:
            value = int(Settings.text(name))
        except ValueError:
            raise ValueError(f"Настройка {name} должна быть целым числом.") from None
        if value < minimum:
            raise ValueError(f"Настройка {name} должна быть не меньше {minimum}.")
        return value

    # Читает положительную числовую настройку.
    @staticmethod
    def decimal(name: str) -> float:
        try:
            value = float(Settings.text(name))
        except ValueError:
            raise ValueError(f"Настройка {name} должна быть числом.") from None
        if not math.isfinite(value) or value <= 0:
            raise ValueError(f"Настройка {name} должна быть положительной.")
        return value
