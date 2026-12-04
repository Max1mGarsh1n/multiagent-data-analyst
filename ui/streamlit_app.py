# Строит интерфейс чата, подключений, каталога и результатов анализа.

import sys
from pathlib import Path
from uuid import uuid4

import streamlit as st
import plotly.io as pio

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.contracts.chat import ChatResponse
from app.config import Settings
from app.contracts.schema import TableDoc, qualified_name
from ui.backend import BackendClient, BackendError
from ui.clients import HttpBackend, TestBackend


# Показывает текст, график, SQL и строки результата.
def render_response(response: ChatResponse, chart_key: str) -> None:
    st.write(response.answer)
    analysis = response.analysis
    if analysis is not None:
        if analysis.summary and analysis.summary != response.answer:
            st.write(analysis.summary)
        if analysis.insights:
            st.subheader("Наблюдения")
            for insight in analysis.insights:
                st.markdown(f"- {insight}")
        for warning in analysis.warnings:
            st.warning(warning)
        if analysis.chart_type in {"bar", "line"}:
            try:
                if not analysis.plotly_json:
                    raise ValueError("Нет данных графика")
                figure = pio.from_json(analysis.plotly_json)
                st.plotly_chart(figure, width="stretch", key=chart_key)
            except (ValueError, TypeError, KeyError):
                st.warning("Не удалось отобразить график: данные графика некорректны или отсутствуют.")
    sql = response.sql or (response.result.sql if response.result else None)
    if sql:
        with st.expander("SQL-запрос"):
            st.code(sql, language="sql")
    result = response.result
    if result is not None:
        if result.rows:
            st.dataframe(result.rows, column_config=dict(enumerate(result.columns)), hide_index=True, width="stretch")
            st.caption(f"Получено строк — {result.row_count}")
        else:
            st.info("Запрос выполнен. Строк по выбранным условиям нет.")
        if result.truncated:
            st.warning("Показана часть результата. Ответ сервера ограничен по числу строк.")


# Отображает историю чата и отправляет новый вопрос.
def render_chat(client: BackendClient, session: dict) -> None:
    if st.button("Очистить диалог"):
        session["messages"].clear()
        session["id"] = str(uuid4())
    for index, message in enumerate(session["messages"]):
        with st.chat_message(message["role"]):
            if "error" in message:
                st.error(message["error"])
            elif message["role"] == "user":
                st.write(message["text"])
            else:
                render_response(message["response"], f"chart-{session['id']}-{index}")
    question = st.chat_input("Задай вопрос о данных", max_chars=Settings.integer("CHAT_QUESTION_MAX_LENGTH"))
    if question and question.strip():
        question = question.strip()
        session["messages"].append({"role": "user", "text": question})
        with st.chat_message("user"):
            st.write(question)
        with st.chat_message("assistant"):
            try:
                with st.spinner("Получаю ответ…"):
                    response = client.chat(question, session["source_id"], session["id"])
                session["messages"].append({"role": "assistant", "response": response})
                render_response(response, f"chart-{session['id']}-{len(session['messages']) - 1}")
            except BackendError as error:
                session["messages"].append({"role": "assistant", "error": str(error)})
                st.error(str(error))


# Показывает схему и выборочный профиль выбранной таблицы.
def render_catalog(client: BackendClient, session: dict) -> None:
    if st.button("Обновить каталог"):
        session.pop("catalog", None)
    if "catalog" not in session:
        try:
            with st.spinner("Читаю схему БД…"):
                session["catalog"] = client.get_catalog(session["source_id"])
        except BackendError as error:
            st.error(str(error))
            return
    tables: list[TableDoc] = session["catalog"]
    if not tables:
        st.info("В выбранной схеме нет доступных объектов.")
        return
    st.caption(f"Объектов — {len(tables)}")
    table = st.selectbox("Таблица или представление", tables, format_func=lambda item: qualified_name(item.schema_name, item.name))
    st.text(table.description)
    rows = []
    for column in table.columns:
        keys = []
        if column.is_pk:
            keys.append("PK")
        if any(column.name in key.columns for key in table.foreign_keys):
            keys.append("FK")
        rows.append({"Колонка": column.name, "Тип": column.type, "Ключ": ", ".join(keys), "NULL": column.nullable, "Описание": column.description})
    st.dataframe(rows, hide_index=True, width="stretch")
    if table.primary_key:
        st.caption("Первичный ключ — " + ", ".join(table.primary_key))
    for key in [*table.foreign_keys, *table.unique_constraints]:
        st.code(key.definition, language="sql")
    with st.expander("Профиль данных и примеры значений"):
        profile = table.profile
        if profile is None:
            st.info("Профилирование для этой таблицы не получено.")
        elif profile.status in {"error", "skipped"}:
            st.warning(profile.message or "Профилирование недоступно.")
        else:
            st.subheader("Профиль данных")
            st.caption(f"Прочитано строк — {profile.sample_rows}, лимит — {profile.row_limit}. Выборка без случайного отбора. Значения, частоты, доля NULL и диапазоны относятся только к выборке; в таблице могут быть другие значения.")
            if profile.status == "empty":
                st.info("В выборке нет строк.")
            statistics = []
            for column in table.columns:
                stats = column.profile
                if stats is None:
                    continue
                statistics.append({"Колонка": column.name, "NULL в выборке": stats.null_count, "Доля NULL, %": round(100 * stats.null_count / stats.sample_rows, 2) if stats.sample_rows else None, "Уникальных в выборке": stats.distinct_count, "Минимум в выборке": stats.minimum, "Максимум в выборке": stats.maximum})
            if statistics:
                st.dataframe(statistics, hide_index=True, width="stretch")
            column = st.selectbox("Примеры значений колонки", table.columns, format_func=lambda item: item.name)
            if column.profile:
                if column.profile.values_truncated:
                    st.warning("Длинные значения сокращены. Частоты объединяют совпадающие начала значений; число уникальных значений не определено.")
                if column.profile.top_values:
                    st.dataframe([{"Значение": item.value, "Частота в выборке": item.count} for item in column.profile.top_values], hide_index=True, width="stretch")
                else:
                    st.info("В выборке нет значений, отличных от NULL.")


# Запускает основной сценарий этого модуля.
def main() -> None:
    st.set_option("client.toolbarMode", "viewer")
    st.set_page_config(page_title="Анализ данных", page_icon="💬", layout="wide")
    st.title("Анализ данных")
    with st.sidebar:
        mode = st.selectbox("Подключение", ["Тестовый режим", "HTTP API"], help="Тестовый режим показывает примеры ответов. HTTP API подключает интерфейс к серверу приложения.")
        if mode == "HTTP API":
            endpoint = st.text_input("Адрес API", value=Settings.text("API_BASE_URL"), help="Адрес сервера приложения, а не базы данных. localhost означает этот компьютер.")
            try:
                client: BackendClient = HttpBackend(endpoint, timeout=Settings.decimal("API_TIMEOUT_SECONDS"))
            except (BackendError, ValueError):
                st.error("Проверь адрес API и API_TIMEOUT_SECONDS.")
                st.stop()
            with st.expander("Добавить PostgreSQL"):
                with st.form("add_source"):
                    title = st.text_input("Название подключения")
                    host = st.text_input("Адрес сервера", value=Settings.text("SOURCE_FORM_HOST"))
                    port = st.number_input("Порт PostgreSQL", min_value=1, max_value=65535, value=Settings.integer("SOURCE_FORM_PORT"))
                    database = st.text_input("База данных")
                    username = st.text_input("Пользователь")
                    password = st.text_input("Пароль", type="password")
                    schema = st.text_input("Схема", value=Settings.text("SOURCE_FORM_SCHEMA"))
                    st.caption("Пароль сохраняется в локальном файле настроек API без шифрования.")
                    submitted = st.form_submit_button("Добавить подключение")
                if submitted:
                    try:
                        added = client.add_source({"title": title, "host": host, "port": port, "database": database, "username": username, "password": password, "schema": schema})
                        st.session_state["selected_source_id"] = added.id
                        if added.index_error:
                            st.warning(f"Подключение сохранено, но индекс не построен: {added.index_error}")
                        else:
                            st.success(f"Подключение сохранено. Проиндексировано объектов: {added.index_count}.")
                    except BackendError as error:
                        st.error(str(error))
        else:
            endpoint = "test"
            scenario = st.selectbox("Тестовый сценарий чата", ["Таблица", "Столбчатый график", "Линейный график", "Одно число", "Пустой результат", "Ошибка"], help="Выбирает заранее подготовленный ответ для проверки интерфейса.")
            client = TestBackend(scenario)
        check = st.button("Проверить подключение", help="В тестовом режиме проверяет доступ к каталогу базы, в режиме HTTP — ответ API со списком источников.")
        try:
            sources = client.list_sources()
        except BackendError as error:
            st.error(str(error))
            st.stop()
        if not sources:
            st.info("Сервис пока не вернул источники данных.")
            st.stop()
        selected_id = st.session_state.pop("selected_source_id", None)
        selected_index = next((i for i, item in enumerate(sources) if item.id == selected_id), 0)
        source = st.selectbox("Источник", sources, index=selected_index, format_func=lambda item: item.title, help="Источник данных для вопросов. В HTTP-режиме список предоставляет сервер.")
        notice = st.session_state.pop("source_notice", None)
        if notice:
            st.info(notice)
        if mode == "HTTP API" and source.id != "demo":
            with st.expander("Управление подключением"):
                try:
                    details = client.source_details(source.id)
                    with st.form(f"edit-{source.id}"):
                        edit_title = st.text_input("Название", value=details["title"])
                        edit_host = st.text_input("Сервер", value=details["host"])
                        edit_port = st.number_input("Порт", min_value=1, max_value=65535, value=details["port"])
                        edit_database = st.text_input("База", value=details["database"])
                        edit_username = st.text_input("Имя пользователя", value=details["username"])
                        edit_schema = st.text_input("Имя схемы", value=details["schema"])
                        change_password = st.checkbox("Изменить пароль")
                        edit_password = st.text_input("Новый пароль", type="password")
                        save = st.form_submit_button("Сохранить изменения")
                    if save:
                        values = {"title": edit_title, "host": edit_host, "port": edit_port, "database": edit_database, "username": edit_username, "schema": edit_schema, "password": edit_password if change_password else None}
                        updated = client.update_source(source.id, values)
                        st.session_state.get("sessions", {}).pop((mode, endpoint, source.id), None)
                        st.session_state["selected_source_id"] = source.id
                        st.session_state["source_notice"] = f"Подключение сохранено, но индекс не построен: {updated.index_error}" if updated.index_error else f"Подключение сохранено. Проиндексировано объектов: {updated.index_count}."
                        st.rerun()
                    confirm_delete = st.checkbox("Подтверждаю удаление подключения и его индекса", key=f"confirm-delete-{source.id}")
                    if st.button("Удалить подключение", disabled=not confirm_delete, key=f"delete-{source.id}"):
                        client.delete_source(source.id)
                        st.session_state.get("sessions", {}).pop((mode, endpoint, source.id), None)
                        st.session_state["source_notice"] = "Подключение и его индекс удалены."
                        st.rerun()
                except BackendError as error:
                    st.error(str(error))
        if mode == "HTTP API" and st.button("Построить индекс схемы"):
            try:
                with st.spinner("Индексирую схему…"):
                    count = client.index_source(source.id)
                st.success(f"Проиндексировано объектов: {count}.")
            except BackendError as error:
                st.error(str(error))
        if check:
            try:
                if mode == "Тестовый режим":
                    client.check_source(source.id)
                    st.success("Каталог источника доступен: подключение к базе работает.")
                else:
                    st.success("API доступен и вернул список источников. Подключение к базе отдельно не проверялось.")
            except BackendError as error:
                st.error(str(error))
    if mode == "Тестовый режим":
        st.info("Тестовый режим. Чат показывает подготовленные примеры ответов и SQL. Каталог читает настроенную PostgreSQL.")
    session_key = (mode, endpoint, source.id)
    sessions = st.session_state.setdefault("sessions", {})
    session = sessions.setdefault(session_key, {"id": str(uuid4()), "source_id": source.id, "messages": []})
    section = st.radio("Раздел", ["Чат", "Каталог схемы"], horizontal=True, label_visibility="collapsed")
    if section == "Чат":
        render_chat(client, session)
    else:
        render_catalog(client, session)


if __name__ == "__main__":
    main()
