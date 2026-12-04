# Проверяет работу парсинга, защиты SQL, конфигурации и переключения источников.

import json
import os
import unittest
from decimal import Decimal
from unittest.mock import MagicMock, patch

from fastapi.testclient import TestClient
from plotly.io import from_json

from app.agents.analyst import analyze
from app.agents.sql_agent import answer_question
from app.api import ChatRequest, app, chat
from app.connectors import sql_guard
from app.connectors.sql_guard import UnsafeSQLError, validate_readonly_sql
from app.connectors.sql_runner import execute_readonly_sql
from app.contracts.analysis import AnalysisResult
from app.contracts.chat import QueryResult
from app.contracts.schema import ColumnDoc, SchemaContext, TableDoc
from app.llm.json_utils import extract_json_object, strip_thinking
from app.rag.indexer import IndexError as RagIndexError
from app.rag.retriever import resolve_top_k, source_schema_name


# Проверяет извлечение JSON из ответов языковой модели.
class TestJsonUtils(unittest.TestCase):
    # Проверяет извлечение JSON из ответа в разметке и блоке размышлений.
    def test_extracts_from_fenced_and_thinking_output(self) -> None:
        raw = '<think>Рассуждаю о схеме...</think>\n```json\n{"can_answer": true, "sql": "SELECT 1", "reason": "ok"}\n```'
        extracted = extract_json_object(raw)
        self.assertEqual(extracted, '{"can_answer": true, "sql": "SELECT 1", "reason": "ok"}')

    # Проверяет извлечение JSON, встроенного в произвольный текст.
    def test_extracts_embedded_json_object(self) -> None:
        raw = 'Вот результат:\n{"can_answer": false, "sql": "", "reason": "нет таблицы"}\nУдачи!'
        self.assertEqual(extract_json_object(raw), '{"can_answer": false, "sql": "", "reason": "нет таблицы"}')

    # Проверяет удаление блока размышлений с сохранением ответа.
    def test_strip_thinking_preserves_plain_answer(self) -> None:
        self.assertEqual(strip_thinking("<think>abc</think>Всего 42 рейса."), "Всего 42 рейса.")
        self.assertEqual(strip_thinking("<thought>abc</thought>Всего 42 рейса."), "Всего 42 рейса.")


# Проверяет валидацию и защиту read-only SQL.
class TestSqlGuard(unittest.TestCase):
    # Проверяет наличие и активацию sqlglot.
    def test_sqlglot_is_installed_and_active(self) -> None:
        self.assertIsNotNone(sql_guard.sqlglot)

    # Проверяет разрешение SELECT, CTE и строковых литералов с двоеточиями и процентами.
    def test_allows_select_cte_and_literals_with_colons_and_percent(self) -> None:
        sql = "WITH agg AS (SELECT status, count(*) AS cnt FROM bookings.flights WHERE status LIKE '%Canc%' GROUP BY status) SELECT ':category' AS label, 123::text AS val, * FROM agg;"
        validated = validate_readonly_sql(sql)
        self.assertIn("SELECT", validated.upper())
        self.assertIn("':category'", validated)
        self.assertIn("'%Canc%'", validated)

    # Проверяет разрешение слова DELETE внутри строкового литерала.
    def test_allows_delete_word_inside_string_literal(self) -> None:
        sql = "SELECT * FROM bookings.flights WHERE status = 'delete';"
        validated = validate_readonly_sql(sql)
        self.assertIn("'delete'", validated)

    # Проверяет блокировку мутаций схемы/данных и множественных запросов.
    def test_blocks_mutations_and_multi_statements(self) -> None:
        for bad_sql in [
            "DELETE FROM bookings.flights",
            "UPDATE bookings.flights SET status = 'Cancelled'",
            "DROP TABLE bookings.flights",
            "SELECT 1; DROP TABLE bookings.flights",
            "SELECT pg_sleep(30)",
            "SELECT * INTO tmp_tbl FROM bookings.flights",
            "",
        ]:
            with self.assertRaises(UnsafeSQLError, msg=f"Should reject: {bad_sql}"):
                validate_readonly_sql(bad_sql)


# Проверяет выполнение read-only SQL через SQLRunner.
class TestSqlRunner(unittest.TestCase):
    # Проверяет выполнение SQL через exec_driver_sql без конфликта параметров.
    def test_executes_driver_sql_without_bind_param_conflict(self) -> None:
        fake_result = MagicMock()
        fake_result.keys.return_value = ["label", "val", "pct"]
        fake_result.fetchmany.return_value = [(":category", "123", "50%"), (":category", "456", "100%")]

        fake_conn = MagicMock()
        fake_conn.exec_driver_sql.return_value = fake_result
        fake_conn.__enter__.return_value = fake_conn
        fake_conn.execution_options.return_value = fake_conn

        fake_engine = MagicMock()
        fake_engine.connect.return_value = fake_conn

        with patch("app.connectors.sql_runner.create_engine", return_value=fake_engine):
            query_result = execute_readonly_sql(
                "SELECT ':category' AS label, 123::text AS val, '50%' AS pct",
                "postgresql+psycopg://postgres:postgres@127.0.0.1:5433/demo",
                schema_name="bookings",
                max_rows=1,
            )

        fake_conn.execution_options.assert_any_call(no_parameters=True)
        fake_conn.exec_driver_sql.assert_called_once()
        executed_sql = fake_conn.exec_driver_sql.call_args.args[0]
        self.assertIn("':category'", executed_sql)
        self.assertTrue(executed_sql.endswith("LIMIT 2"))
        self.assertTrue(query_result.truncated)
        self.assertEqual(query_result.row_count, 1)
        self.assertEqual(query_result.rows, [[":category", "123", "50%"]])

    def test_analyzer_charts_decimal_years_serialized_by_sql_runner(self) -> None:
        driver_result = MagicMock()
        driver_result.keys.return_value = ["year", "sales"]
        driver_result.fetchmany.return_value = [(Decimal("2024"), 15), (Decimal("2023"), 10)]
        connection = MagicMock()
        connection.__enter__.return_value = connection
        connection.execution_options.return_value = connection
        connection.exec_driver_sql.return_value = driver_result

        with patch("app.connectors.sql_runner.create_engine") as create_engine:
            create_engine.return_value.connect.return_value = connection
            result = execute_readonly_sql(
                "SELECT CAST(2024 AS numeric) AS year, 15 AS sales "
                "UNION ALL SELECT CAST(2023 AS numeric), 10",
                "postgresql+psycopg://localhost/demo",
                max_rows=2,
            )

        self.assertEqual(result.dtypes, ["float", "int"])
        analysis = analyze("Покажи динамику продаж по годам", result)
        self.assertEqual(analysis.chart_type, "line")
        figure = from_json(analysis.plotly_json)
        self.assertEqual(list(figure.data[0].x), [2023, 2024])
        self.assertTrue(all(type(year) is int for year in figure.data[0].x))
        self.assertEqual(list(figure.data[0].y), [10, 15])
        self.assertIn("15 («2024»)", analysis.insights[0])


# Проверяет интеграцию SQL-агента с поиском схемы и аналитиком.
class TestSqlAgentIntegration(unittest.TestCase):
    # Создаёт тестовый контекст схемы для проверок.
    def _sample_schema_context(self) -> SchemaContext:
        return SchemaContext(
            source_id="demo",
            retrieval_mode="semantic",
            top_k_applied=True,
            tables=[
                TableDoc(
                    schema_name="bookings",
                    name="flights",
                    description="Рейсы",
                    columns=[
                        ColumnDoc(name="flight_id", type="integer", nullable=False, is_pk=True),
                        ColumnDoc(name="status", type="character varying(20)", nullable=False, sample_values=["Scheduled", "Cancelled"]),
                    ],
                    primary_key=["flight_id"],
                )
            ],
            join_paths=[],
        )

    # Проверяет определение имени схемы источника по умолчанию и из окружения.
    def test_source_schema_name_helper(self) -> None:
        with patch.dict(os.environ, {"SOURCE_SCHEMA": "custom_schema"}):
            self.assertEqual(source_schema_name(), "custom_schema")
        with patch.dict(os.environ, {}, clear=True):
            self.assertEqual(source_schema_name(), "bookings")

    # Проверяет интеграцию SQL-агента с семантическим поиском и аналитиком.
    def test_integrates_with_semantic_retriever_and_analyzer(self) -> None:
        schema_ctx = self._sample_schema_context()
        fake_llm = MagicMock()
        fake_plan = MagicMock(can_answer=True, sql='SELECT status, count(*) FROM "bookings"."flights" GROUP BY status', reason="ok")
        fake_llm.chat_json.return_value = (fake_plan, '{"can_answer": true}')

        fake_result = QueryResult(
            sql='SELECT status, COUNT(*) FROM "bookings"."flights" GROUP BY status',
            columns=["status", "count"],
            rows=[["Cancelled", 414], ["Scheduled", 15383]],
            dtypes=["str", "int"],
            row_count=2,
            elapsed_ms=5.0,
            truncated=False,
        )
        expected_analysis = AnalysisResult(
            summary="Отменено 414 рейсов, запланировано 15 383.",
            insights=["Большинство рейсов запланировано."],
            chart_type="bar",
            plotly_json='{"data": [], "layout": {}}',
            warnings=[],
        )
        analyzer = MagicMock(return_value=expected_analysis)

        with (
            patch("app.agents.sql_agent.retrieve_schema", return_value=schema_ctx) as mock_retrieve,
            patch("app.agents.sql_agent.execute_readonly_sql", return_value=fake_result),
        ):
            response = answer_question("Сколько рейсов каждого статуса?", "demo", llm_client=fake_llm, analyzer=analyzer, top_k=3)

        mock_retrieve.assert_called_once_with("Сколько рейсов каждого статуса?", "demo", top_k=3)
        analyzer.assert_called_once_with("Сколько рейсов каждого статуса?", fake_result)
        fake_llm.chat_text.assert_not_called()
        self.assertEqual(response.answer, expected_analysis.summary)
        self.assertEqual(response.sql, fake_result.sql)
        self.assertEqual(response.result, fake_result)
        self.assertEqual(response.analysis, expected_analysis)

    # Проверяет сохранение SQL и результата при сбое аналитика.
    def test_analyzer_failure_keeps_sql_and_result(self) -> None:
        schema_ctx = self._sample_schema_context()
        fake_llm = MagicMock()
        fake_plan = MagicMock(can_answer=True, sql='SELECT count(*) FROM "bookings"."flights"', reason="ok")
        fake_llm.chat_json.return_value = (fake_plan, '{"can_answer": true}')
        fake_result = QueryResult(
            sql='SELECT COUNT(*) FROM "bookings"."flights"',
            columns=["count"],
            rows=[[33121]],
            dtypes=["int"],
            row_count=1,
            elapsed_ms=2.0,
            truncated=False,
        )
        broken_analyzer = MagicMock(side_effect=RuntimeError("plotly failed"))

        with (
            patch("app.agents.sql_agent.retrieve_schema", return_value=schema_ctx),
            patch("app.agents.sql_agent.execute_readonly_sql", return_value=fake_result),
        ):
            response = answer_question("Сколько рейсов?", "demo", llm_client=fake_llm, analyzer=broken_analyzer)

        self.assertIsNone(response.analysis)
        self.assertEqual(response.sql, fake_result.sql)
        self.assertEqual(response.result, fake_result)
        self.assertIn("1", response.answer)

    # Проверяет передачу предупреждения о превью при превышении 50 строк.
    def test_temporary_summary_passes_preview_warning_when_rows_exceed_50(self) -> None:
        schema_ctx = self._sample_schema_context()
        fake_llm = MagicMock()
        fake_plan = MagicMock(can_answer=True, sql='SELECT flight_id FROM "bookings"."flights"', reason="ok")
        fake_llm.chat_json.return_value = (fake_plan, '{"can_answer": true}')
        fake_llm.chat_text.return_value = "Показаны первые 50 из 150 строк."

        many_rows = [[idx] for idx in range(150)]
        fake_result = QueryResult(
            sql='SELECT flight_id FROM "bookings"."flights"',
            columns=["flight_id"],
            rows=many_rows,
            dtypes=["int"],
            row_count=150,
            elapsed_ms=4.0,
            truncated=False,
        )

        with (
            patch("app.agents.sql_agent.retrieve_schema", return_value=schema_ctx),
            patch("app.agents.sql_agent.execute_readonly_sql", return_value=fake_result),
        ):
            response = answer_question("Покажи рейсы", "demo", llm_client=fake_llm)

        payload_arg = json.loads(fake_llm.chat_text.call_args.args[0][1]["content"])
        self.assertEqual(payload_arg["preview_row_count"], 50)
        self.assertEqual(payload_arg["row_count"], 150)
        self.assertIn("50 из 150", payload_arg["context_warning"])
        self.assertIsNone(response.analysis)

    # Проверяет возврат HTTP 503 при ошибке индекса RAG.
    def test_api_handles_rag_index_error_with_clean_http_error(self) -> None:
        client = TestClient(app)
        with patch("app.api.answer_question", side_effect=RagIndexError("Индекс не найден. Выполни --index.")):
            resp = client.post("/chat", json={"question": "Сколько рейсов?", "source_id": "demo", "session_id": "s1"})
        self.assertEqual(resp.status_code, 503)
        self.assertIn("Индекс не найден", resp.json()["detail"])

    # Проверяет приоритет выбора параметра top_k.
    def test_resolve_top_k_precedence(self) -> None:
        with patch.dict(os.environ, {"RAG_TOP_K": "3"}):
            self.assertEqual(resolve_top_k(5), 5)
            self.assertEqual(resolve_top_k(None), 3)
        with patch.dict(os.environ, {"RAG_TOP_K": "  "}):
            self.assertEqual(resolve_top_k(None), 3)
        with patch.dict(os.environ, {"RAG_TOP_K": "abc"}):
            with self.assertRaises(ValueError):
                resolve_top_k(None)
        with patch.dict(os.environ, {}, clear=True):
            self.assertEqual(resolve_top_k(None), 3)
            self.assertEqual(resolve_top_k(4), 4)

    # Проверяет одинаковый приоритет top_k в режимах CLI с --ask и без него.
    def test_cli_uses_same_top_k_precedence_with_and_without_ask(self) -> None:
        from app.__main__ import main
        from app.contracts.chat import ChatResponse

        schema_ctx = self._sample_schema_context()
        chat_resp = ChatResponse(answer="ok", sql="SELECT 1")

        # 1. Explicit --top-k overrides RAG_TOP_K in both modes
        with (
            patch.dict(os.environ, {"RAG_TOP_K": "3"}),
            patch("app.__main__.retrieve_schema", return_value=schema_ctx) as mock_retrieve,
            patch("sys.argv", ["app", "Сколько рейсов?", "--top-k", "5", "--no-profiles"]),
            patch("builtins.print"),
        ):
            self.assertEqual(main(), 0)
            self.assertEqual(mock_retrieve.call_args.args[2], 5)

        with (
            patch.dict(os.environ, {"RAG_TOP_K": "3"}),
            patch("app.agents.sql_agent.answer_question", return_value=chat_resp) as mock_ask,
            patch("sys.argv", ["app", "Сколько рейсов?", "--top-k", "5", "--ask"]),
            patch("builtins.print"),
        ):
            self.assertEqual(main(), 0)
            self.assertEqual(mock_ask.call_args.kwargs["top_k"], 5)

        # 2. RAG_TOP_K applies when --top-k is omitted in both modes
        with (
            patch.dict(os.environ, {"RAG_TOP_K": "3"}),
            patch("app.__main__.retrieve_schema", return_value=schema_ctx) as mock_retrieve,
            patch("sys.argv", ["app", "Сколько рейсов?", "--no-profiles"]),
            patch("builtins.print"),
        ):
            self.assertEqual(main(), 0)
            self.assertEqual(mock_retrieve.call_args.args[2], 3)

        with (
            patch.dict(os.environ, {"RAG_TOP_K": "3"}),
            patch("app.agents.sql_agent.answer_question", return_value=chat_resp) as mock_ask,
            patch("sys.argv", ["app", "Сколько рейсов?", "--ask"]),
            patch("builtins.print"),
        ):
            self.assertEqual(main(), 0)
            self.assertEqual(mock_ask.call_args.kwargs["top_k"], 3)

        # 3. The example configuration applies when both --top-k and RAG_TOP_K are unset
        with (
            patch.dict(os.environ, {}, clear=True),
            patch("app.__main__.retrieve_schema", return_value=schema_ctx) as mock_retrieve,
            patch("sys.argv", ["app", "Сколько рейсов?", "--no-profiles"]),
            patch("builtins.print"),
        ):
            self.assertEqual(main(), 0)
            self.assertEqual(mock_retrieve.call_args.args[2], 3)

        with (
            patch.dict(os.environ, {}, clear=True),
            patch("app.agents.sql_agent.answer_question", return_value=chat_resp) as mock_ask,
            patch("sys.argv", ["app", "Сколько рейсов?", "--ask"]),
            patch("builtins.print"),
        ):
            self.assertEqual(main(), 0)
            self.assertEqual(mock_ask.call_args.kwargs["top_k"], 3)


# Проверяет чтение и валидацию настроек конфигурации.
class TestConfiguration(unittest.TestCase):
    # Проверяет значения по умолчанию, переопределение и проверку ограничений.
    def test_defaults_overrides_and_validation(self) -> None:
        from app.config import Settings
        from app.rag.indexer import analyst_url

        with patch.dict(os.environ, {"POSTGRES_HOST": "db.example", "POSTGRES_PORT": "6543", "PROFILE_ROW_LIMIT": "25"}):
            self.assertEqual(analyst_url().host, "db.example")
            self.assertEqual(analyst_url().port, 6543)
            self.assertEqual(Settings.integer("PROFILE_ROW_LIMIT"), 25)
        with patch.dict(os.environ, {"PROFILE_ROW_LIMIT": "0"}):
            with self.assertRaises(ValueError):
                Settings.integer("PROFILE_ROW_LIMIT")
        with patch.dict(os.environ, {"PROFILE_ROW_LIMIT": ""}):
            self.assertEqual(Settings.integer("PROFILE_ROW_LIMIT"), 1000)


# Проверяет переключение источников данных и настройки модели.
class TestSourceSwitching(unittest.TestCase):
    # Проверяет использование пути модели по умолчанию при пустом RAG_MODEL_PATH.
    def test_blank_model_path_uses_default(self) -> None:
        import sys
        from types import SimpleNamespace
        from app.rag import indexer

        fake_model = object()
        fake_module = SimpleNamespace(SentenceTransformer=lambda *args, **kwargs: fake_model)
        with patch.dict(os.environ, {"RAG_MODEL_PATH": ""}), patch.dict(sys.modules, {"sentence_transformers": fake_module}), patch("app.rag.indexer.Path") as path, patch("app.rag.indexer.hashlib.file_digest") as digest:
            digest.return_value.hexdigest.return_value = indexer.MODEL_SHA256
            indexer.embedding_model.cache_clear()
            self.assertIs(indexer.embedding_model(), fake_model)
            path.assert_called_once_with("C:/Temp/codex_iis_database/e5-base")
        indexer.embedding_model.cache_clear()

    # Проверяет изоляцию двух источников и скрытие пароля в ответах API.
    def test_two_sources_stay_separate_and_password_is_not_returned(self) -> None:
        import tempfile
        from pathlib import Path
        from app.connectors import sources
        from app.rag.retriever import source_schema_name, source_url

        with tempfile.TemporaryDirectory() as directory, patch.object(sources, "_PATH", Path(directory) / "sources.json"), patch("app.api.read_schema"), patch("app.api.index_source", return_value={"count": 1}) as index_source:
            client = TestClient(app)
            payload = {"title": "First", "host": "localhost", "port": 5432, "database": "first", "username": "reader", "password": "secret", "schema": "first_schema"}
            first = client.post("/sources", json=payload)
            self.assertEqual(first.status_code, 200)
            self.assertNotIn("secret", first.text)
            payload.update(title="Second", database="second", schema="second_schema")
            second = client.post("/sources", json=payload)
            self.assertEqual(second.status_code, 200)
            first_id, second_id = first.json()["id"], second.json()["id"]
            self.assertNotEqual(first_id, second_id)
            self.assertEqual(source_url(first_id).database, "first")
            self.assertEqual(source_url(second_id).database, "second")
            self.assertEqual(source_schema_name(first_id), "first_schema")
            self.assertEqual(source_schema_name(second_id), "second_schema")
            self.assertNotIn("secret", client.get("/sources").text)
            self.assertEqual(index_source.call_count, 2)

    # Проверяет обновление и удаление источника данных.
    def test_edit_and_delete_source(self) -> None:
        import tempfile
        from pathlib import Path
        from app.connectors import sources

        with tempfile.TemporaryDirectory() as directory, patch.object(sources, "_PATH", Path(directory) / "sources.json"), patch("app.api.read_schema"), patch("app.api.index_source", return_value={"count": 1}), patch("app.api.delete_index") as delete_index:
            client = TestClient(app)
            payload = {"title": "First", "host": "localhost", "port": 5432, "database": "db", "username": "reader", "password": "secret", "schema": "public"}
            source_id = client.post("/sources", json=payload).json()["id"]
            details = client.get(f"/sources/{source_id}")
            self.assertNotIn("secret", details.text)
            payload.update(title="Edited", password=None)
            response = client.put(f"/sources/{source_id}", json=payload)
            self.assertEqual(response.status_code, 200)
            self.assertEqual(sources.get_source(source_id)["password"], "secret")
            self.assertEqual(sources.get_source(source_id)["title"], "Edited")
            self.assertEqual(client.delete(f"/sources/{source_id}").status_code, 200)
            delete_index.assert_called_once_with(source_id)
            self.assertEqual(client.get(f"/sources/{source_id}").status_code, 404)

    # Проверяет сохранение источника при ошибке индексации.
    def test_source_remains_saved_when_index_fails(self) -> None:
        import tempfile
        from pathlib import Path
        from fastapi import HTTPException
        from app.connectors import sources

        with tempfile.TemporaryDirectory() as directory, patch.object(sources, "_PATH", Path(directory) / "sources.json"), patch("app.api.read_schema"), patch("app.api.index_source", side_effect=HTTPException(status_code=503, detail="Index unavailable")):
            client = TestClient(app)
            payload = {"title": "First", "host": "localhost", "port": 5432, "database": "db", "username": "reader", "password": "secret", "schema": "public"}
            response = client.post("/sources", json=payload)
            self.assertEqual(response.status_code, 200)
            self.assertEqual(response.json()["index_error"], "Index unavailable")
            self.assertEqual(sources.get_source(response.json()["id"])["database"], "db")

    # Проверяет изоляцию истории чата по источникам.
    def test_chat_history_is_scoped_to_source(self) -> None:
        from app.api import _SESSIONS
        from app.contracts.chat import ChatResponse

        _SESSIONS.clear()
        with patch("app.api.answer_question", return_value=ChatResponse(answer="ok", sql="SELECT 1")) as answer:
            client = TestClient(app)
            client.post("/chat", json={"question": "First", "source_id": "one", "session_id": "same"})
            client.post("/chat", json={"question": "Second", "source_id": "two", "session_id": "same"})
            self.assertEqual(answer.call_args.kwargs["history"], [])
            client.post("/chat", json={"question": "Third", "source_id": "one", "session_id": "same"})
            self.assertEqual(len(answer.call_args.kwargs["history"]), 2)
        _SESSIONS.clear()

    def test_retrieve_schema_ignores_table_sort_order_differences(self) -> None:
        from sqlalchemy import make_url
        from app.rag.retriever import retrieve_schema

        t_alpha = TableDoc(schema_name="public", name="UserProfiles", columns=[ColumnDoc(name="Id", type="uuid")])
        t_beta = TableDoc(schema_name="public", name="UserTokens", columns=[ColumnDoc(name="UserId", type="uuid")])
        t_under = TableDoc(schema_name="public", name="_MigrationLog", columns=[ColumnDoc(name="MigrationId", type="text")])

        analyst_order = [t_alpha, t_beta, t_under]
        target_order = [t_beta, t_alpha, t_under]

        with (
            patch("app.rag.retriever.source_url", return_value=make_url("postgresql+psycopg://postgres:pass@localhost:5432/sample_db")),
            patch("app.rag.retriever.source_schema_name", return_value="public"),
            patch("app.rag.indexer.search_catalog", return_value=([t_alpha], analyst_order)),
            patch("app.rag.retriever.get_catalog", return_value=target_order),
        ):
            ctx = retrieve_schema("Покажи пользователей", "custom_id", top_k=1)
        self.assertEqual([t.name for t in ctx.tables], ["UserProfiles"])


class TestChatEndToEndIntegration(unittest.TestCase):
    def _sample_schema(self, source_id: str = "demo") -> SchemaContext:
        return SchemaContext(
            source_id=source_id,
            retrieval_mode="semantic",
            top_k_applied=True,
            tables=[
                TableDoc(
                    schema_name="bookings",
                    name="flights",
                    description="Рейсы",
                    columns=[
                        ColumnDoc(name="flight_id", type="integer", nullable=False, is_pk=True),
                        ColumnDoc(name="status", type="character varying(20)", nullable=False, sample_values=["Scheduled", "Cancelled"]),
                        ColumnDoc(name="scheduled_departure", type="timestamp with time zone", nullable=False),
                    ],
                    primary_key=["flight_id"],
                )
            ],
            join_paths=[],
        )

    def test_api_chat_passes_analyze_and_full_query_result(self) -> None:
        from app.api import _SESSIONS
        from app.contracts.chat import ChatResponse

        _SESSIONS.clear()
        schema_ctx = self._sample_schema()
        fake_llm = MagicMock()
        fake_llm.chat_json.return_value = (
            MagicMock(can_answer=True, sql='SELECT status, count(*) AS flights_count FROM "bookings"."flights" GROUP BY status', reason="ok"),
            '{"can_answer": true}',
        )
        many_rows = [[f"Status_{i}", i + 1] for i in range(60)]
        fake_result = QueryResult(
            sql='SELECT status, COUNT(*) AS flights_count FROM "bookings"."flights" GROUP BY status',
            columns=["status", "flights_count"],
            rows=many_rows,
            dtypes=["str", "int"],
            row_count=60,
            elapsed_ms=8.5,
            truncated=True,
        )

        captured: list[tuple[str, QueryResult]] = []

        def spy_analyze(question: str, result: QueryResult) -> AnalysisResult:
            captured.append((question, result))
            return analyze(question, result)

        with (
            patch("app.api.analyze", side_effect=spy_analyze),
            patch("app.agents.sql_agent.retrieve_schema", return_value=schema_ctx),
            patch("app.agents.sql_agent.LocalLLMClient", return_value=fake_llm),
            patch("app.agents.sql_agent.execute_readonly_sql", return_value=fake_result),
        ):
            client = TestClient(app)
            resp = client.post(
                "/chat",
                json={"question": "Сравни количество рейсов по статусам и построй столбчатую диаграмму", "source_id": "demo", "session_id": "s-full"},
            )

        _SESSIONS.clear()
        self.assertEqual(resp.status_code, 200)
        self.assertEqual(len(captured), 1)
        passed_question, passed_result = captured[0]
        self.assertEqual(passed_question, "Сравни количество рейсов по статусам и построй столбчатую диаграмму")
        self.assertEqual(len(passed_result.rows), 60)
        self.assertEqual(passed_result.row_count, 60)
        self.assertEqual(passed_result.dtypes, ["str", "int"])
        self.assertTrue(passed_result.truncated)

        chat_response = ChatResponse.model_validate(resp.json())
        self.assertIsNotNone(chat_response.analysis)
        self.assertEqual(chat_response.analysis.chart_type, "bar")
        self.assertTrue(any("усечён" in w.lower() for w in chat_response.analysis.warnings))

    def test_api_chat_charts_serialize_cleanly_for_ui(self) -> None:
        from app.api import _SESSIONS
        from app.contracts.chat import ChatResponse
        from ui.clients import HttpBackend

        _SESSIONS.clear()
        schema_ctx = self._sample_schema()
        fake_llm = MagicMock()
        fake_llm.chat_json.return_value = (
            MagicMock(
                can_answer=True,
                sql='SELECT DATE_TRUNC(\'month\', "scheduled_departure")::date AS "month", COUNT(*) AS "flights_count" FROM "bookings"."flights" GROUP BY 1 ORDER BY 1',
                reason="ok",
            ),
            '{"can_answer": true}',
        )
        fake_result = QueryResult(
            sql='SELECT CAST(DATE_TRUNC(\'MONTH\', "scheduled_departure") AS DATE) AS "month", COUNT(*) AS "flights_count" FROM "bookings"."flights" GROUP BY 1 ORDER BY 1',
            columns=["month", "flights_count"],
            rows=[["2017-07-01", 9000], ["2017-08-01", 15000], ["2017-09-01", 9121]],
            dtypes=["str", "int"],
            row_count=3,
            elapsed_ms=6.0,
            truncated=False,
        )

        with (
            patch("app.agents.sql_agent.retrieve_schema", return_value=schema_ctx),
            patch("app.agents.sql_agent.LocalLLMClient", return_value=fake_llm),
            patch("app.agents.sql_agent.execute_readonly_sql", return_value=fake_result),
        ):
            client = TestClient(app)
            resp = client.post(
                "/chat",
                json={"question": "Покажи динамику рейсов по месяцам, построй линейный график", "source_id": "demo", "session_id": "s-line"},
            )

        _SESSIONS.clear()
        self.assertEqual(resp.status_code, 200)
        payload = resp.json()
        parsed = ChatResponse.model_validate(payload)
        self.assertIsNotNone(parsed.analysis)
        self.assertEqual(parsed.analysis.chart_type, "line")
        figure = from_json(parsed.analysis.plotly_json)
        self.assertEqual(figure.data[0].type, "scatter")
        self.assertEqual(list(figure.data[0].y), [9000, 15000, 9121])

        backend = HttpBackend("http://127.0.0.1:8000")
        with patch.object(backend, "_request", return_value=payload):
            ui_response = backend.chat("Покажи динамику рейсов по месяцам, построй линейный график", "demo", "s-line")
        self.assertEqual(ui_response.analysis.chart_type, "line")

    def test_api_chat_handles_empty_and_single_number_results(self) -> None:
        from app.api import _SESSIONS
        from app.contracts.chat import ChatResponse

        _SESSIONS.clear()
        schema_ctx = self._sample_schema()
        fake_llm = MagicMock()
        fake_llm.chat_json.return_value = (
            MagicMock(can_answer=True, sql='SELECT COUNT(*) AS "flights_count" FROM "bookings"."flights"', reason="ok"),
            '{"can_answer": true}',
        )

        empty_result = QueryResult(
            sql='SELECT "flight_id" FROM "bookings"."flights" WHERE 1 = 0',
            columns=["flight_id"],
            rows=[],
            dtypes=["null"],
            row_count=0,
            elapsed_ms=1.0,
            truncated=False,
        )
        single_result = QueryResult(
            sql='SELECT COUNT(*) AS "flights_count" FROM "bookings"."flights"',
            columns=["flights_count"],
            rows=[[33121]],
            dtypes=["int"],
            row_count=1,
            elapsed_ms=1.5,
            truncated=False,
        )

        client = TestClient(app)
        with (
            patch("app.agents.sql_agent.retrieve_schema", return_value=schema_ctx),
            patch("app.agents.sql_agent.LocalLLMClient", return_value=fake_llm),
            patch("app.agents.sql_agent.execute_readonly_sql", side_effect=[empty_result, single_result]),
        ):
            empty_resp = client.post("/chat", json={"question": "Покажи отменённые рейсы за 2099 год", "source_id": "demo", "session_id": "s-empty"})
            single_resp = client.post("/chat", json={"question": "Сколько всего рейсов?", "source_id": "demo", "session_id": "s-one"})

        _SESSIONS.clear()
        empty_chat = ChatResponse.model_validate(empty_resp.json())
        self.assertEqual(empty_chat.result.rows, [])
        self.assertIsNotNone(empty_chat.analysis)
        self.assertEqual(empty_chat.analysis.chart_type, "none")

        single_chat = ChatResponse.model_validate(single_resp.json())
        self.assertEqual(single_chat.result.rows, [[33121]])
        self.assertIsNotNone(single_chat.analysis)
        self.assertEqual(single_chat.analysis.chart_type, "none")
        self.assertIn("33121", single_chat.answer)

    def test_api_chat_analyzer_failure_keeps_sql_rows_and_hides_internals(self) -> None:
        from app.api import _SESSIONS
        from app.contracts.chat import ChatResponse

        _SESSIONS.clear()
        schema_ctx = self._sample_schema()
        fake_llm = MagicMock()
        fake_llm.chat_json.return_value = (
            MagicMock(can_answer=True, sql='SELECT COUNT(*) FROM "bookings"."flights"', reason="ok"),
            '{"can_answer": true}',
        )
        fake_result = QueryResult(
            sql='SELECT COUNT(*) FROM "bookings"."flights"',
            columns=["count"],
            rows=[[33121]],
            dtypes=["int"],
            row_count=1,
            elapsed_ms=2.0,
            truncated=False,
        )

        with (
            patch("app.api.analyze", side_effect=RuntimeError("postgresql://user:TopSecretPass@10.0.0.5:5432/prod Traceback detail")),
            patch("app.agents.sql_agent.retrieve_schema", return_value=schema_ctx),
            patch("app.agents.sql_agent.LocalLLMClient", return_value=fake_llm),
            patch("app.agents.sql_agent.execute_readonly_sql", return_value=fake_result),
        ):
            resp = TestClient(app).post("/chat", json={"question": "Сколько рейсов?", "source_id": "demo", "session_id": "s-err"})

        _SESSIONS.clear()
        self.assertEqual(resp.status_code, 200)
        parsed = ChatResponse.model_validate(resp.json())
        self.assertIsNone(parsed.analysis)
        self.assertEqual(parsed.sql, fake_result.sql)
        self.assertEqual(parsed.result, fake_result)
        self.assertIn("не удалось", parsed.answer.lower())
        self.assertNotIn("TopSecretPass", resp.text)
        self.assertNotIn("10.0.0.5", resp.text)
        self.assertNotIn("traceback", resp.text.lower())

    def test_api_chat_sql_failure_and_cannot_answer_skip_analyzer(self) -> None:
        from app.api import _SESSIONS
        from app.connectors.sql_runner import SQLExecutionError
        from app.contracts.chat import ChatResponse

        _SESSIONS.clear()
        schema_ctx = self._sample_schema()
        fake_llm_no_answer = MagicMock()
        fake_llm_no_answer.chat_json.return_value = (
            MagicMock(can_answer=False, sql="", reason="В схеме нет данных о зарплатах."),
            '{"can_answer": false}',
        )
        fake_llm_bad_sql = MagicMock()
        fake_llm_bad_sql.chat_json.return_value = (
            MagicMock(can_answer=True, sql='SELECT missing_col FROM "bookings"."flights"', reason="ok"),
            '{"can_answer": true}',
        )

        analyzer_spy = MagicMock(side_effect=analyze)
        client = TestClient(app)
        with (
            patch("app.api.analyze", analyzer_spy),
            patch("app.agents.sql_agent.retrieve_schema", return_value=schema_ctx),
            patch("app.agents.sql_agent.LocalLLMClient", return_value=fake_llm_no_answer),
        ):
            no_answer_resp = client.post("/chat", json={"question": "Какая средняя зарплата?", "source_id": "demo", "session_id": "s-no"})

        with (
            patch("app.api.analyze", analyzer_spy),
            patch("app.agents.sql_agent.retrieve_schema", return_value=schema_ctx),
            patch("app.agents.sql_agent.LocalLLMClient", return_value=fake_llm_bad_sql),
            patch("app.agents.sql_agent.execute_readonly_sql", side_effect=SQLExecutionError('column "missing_col" does not exist')),
        ):
            sql_err_resp = client.post("/chat", json={"question": "Сколько рейсов?", "source_id": "demo", "session_id": "s-sql-err"})

        _SESSIONS.clear()
        analyzer_spy.assert_not_called()
        no_answer_chat = ChatResponse.model_validate(no_answer_resp.json())
        self.assertIsNone(no_answer_chat.sql)
        self.assertIsNone(no_answer_chat.result)
        self.assertIsNone(no_answer_chat.analysis)

        sql_err_chat = ChatResponse.model_validate(sql_err_resp.json())
        self.assertIsNone(sql_err_chat.result)
        self.assertIsNone(sql_err_chat.analysis)

    def test_api_chat_forecast_is_explicitly_unsupported(self) -> None:
        from app.api import _SESSIONS
        from app.contracts.chat import ChatResponse

        _SESSIONS.clear()
        analyzer_spy = MagicMock(side_effect=analyze)
        with (
            patch("app.api.analyze", analyzer_spy),
            patch("app.agents.sql_agent.retrieve_schema") as mock_retrieve,
        ):
            resp = TestClient(app).post(
                "/chat",
                json={"question": "Сделай прогноз количества рейсов на следующий месяц", "source_id": "demo", "session_id": "s-forecast"},
            )

        _SESSIONS.clear()
        self.assertEqual(resp.status_code, 200)
        analyzer_spy.assert_not_called()
        mock_retrieve.assert_not_called()
        parsed = ChatResponse.model_validate(resp.json())
        self.assertIsNone(parsed.sql)
        self.assertIsNone(parsed.result)
        self.assertIsNone(parsed.analysis)
        self.assertIn("прогнозир", parsed.answer.lower())
        self.assertIn("не реализован", parsed.answer.lower())

    def test_api_chat_mixed_history_and_forecast_warns_user(self) -> None:
        from app.api import _SESSIONS
        from app.contracts.chat import ChatResponse

        _SESSIONS.clear()
        schema_ctx = self._sample_schema()
        fake_llm = MagicMock()
        fake_llm.chat_json.return_value = (
            MagicMock(
                can_answer=True,
                sql='SELECT DATE_TRUNC(\'month\', "scheduled_departure")::date AS "month", COUNT(*) AS "flights_count" FROM "bookings"."flights" GROUP BY 1 ORDER BY 1',
                reason="ok",
            ),
            '{"can_answer": true}',
        )
        fake_result = QueryResult(
            sql='SELECT CAST(DATE_TRUNC(\'MONTH\', "scheduled_departure") AS DATE) AS "month", COUNT(*) AS "flights_count" FROM "bookings"."flights" GROUP BY 1 ORDER BY 1',
            columns=["month", "flights_count"],
            rows=[["2017-07-01", 9000], ["2017-08-01", 15000]],
            dtypes=["str", "int"],
            row_count=2,
            elapsed_ms=3.0,
            truncated=False,
        )

        with (
            patch("app.agents.sql_agent.retrieve_schema", return_value=schema_ctx),
            patch("app.agents.sql_agent.LocalLLMClient", return_value=fake_llm),
            patch("app.agents.sql_agent.execute_readonly_sql", return_value=fake_result),
        ):
            resp = TestClient(app).post(
                "/chat",
                json={"question": "Покажи динамику рейсов по месяцам и сделай прогноз на следующий месяц", "source_id": "demo", "session_id": "s-mixed"},
            )

        _SESSIONS.clear()
        self.assertEqual(resp.status_code, 200)
        parsed = ChatResponse.model_validate(resp.json())
        self.assertIn("прогнозирование не реализовано", parsed.answer.lower())
        self.assertIsNotNone(parsed.analysis)
        self.assertEqual(parsed.analysis.chart_type, "line")
        self.assertTrue(any("прогнозирование не реализовано" in w.lower() for w in parsed.analysis.warnings))

    def test_api_chat_source_id_and_history_isolation_with_analyzer(self) -> None:
        from sqlalchemy import make_url
        from app.api import _SESSIONS
        from app.contracts.chat import ChatResponse

        _SESSIONS.clear()
        fake_llm = MagicMock()
        fake_llm.chat_json.return_value = (
            MagicMock(can_answer=True, sql='SELECT COUNT(*) FROM "bookings"."flights"', reason="ok"),
            '{"can_answer": true}',
        )
        fake_result = QueryResult(
            sql='SELECT COUNT(*) FROM "bookings"."flights"',
            columns=["count"],
            rows=[[10]],
            dtypes=["int"],
            row_count=1,
            elapsed_ms=1.0,
            truncated=False,
        )

        seen_histories: list[list[dict[str, str]]] = []
        plan = MagicMock(can_answer=True, sql='SELECT COUNT(*) FROM "bookings"."flights"', reason="ok")

        def capture_chat_json(messages, schema, **kwargs):
            seen_histories.append([m["content"] for m in messages if m["content"].startswith("Предыдущий вопрос:") or m["content"].startswith("Использованный SQL:")])
            return plan, '{"can_answer": true}'

        fake_llm.chat_json.side_effect = capture_chat_json

        with (
            patch("app.agents.sql_agent.source_url", side_effect=lambda sid: make_url(f"postgresql+psycopg://postgres:pass@localhost:5432/{sid}")) as mock_url,
            patch("app.agents.sql_agent.source_schema_name", return_value="public"),
            patch("app.agents.sql_agent.retrieve_schema", side_effect=lambda q, sid, top_k=3: self._sample_schema(sid)) as mock_retrieve,
            patch("app.agents.sql_agent.LocalLLMClient", return_value=fake_llm),
            patch("app.agents.sql_agent.execute_readonly_sql", return_value=fake_result),
        ):
            client = TestClient(app)
            r1 = client.post("/chat", json={"question": "Сколько рейсов?", "source_id": "source_one", "session_id": "same"})
            r2 = client.post("/chat", json={"question": "Сколько объектов?", "source_id": "source_two", "session_id": "same"})
            r3 = client.post("/chat", json={"question": "А сколько из них вчера?", "source_id": "source_one", "session_id": "same"})

        _SESSIONS.clear()
        self.assertEqual([c.args[0] for c in mock_url.call_args_list], ["source_one", "source_two", "source_one"])
        self.assertEqual([c.args[1] for c in mock_retrieve.call_args_list], ["source_one", "source_two", "source_one"])
        self.assertEqual(seen_histories[0], [])
        self.assertEqual(seen_histories[1], [])
        self.assertEqual(len(seen_histories[2]), 2)
        self.assertIsNotNone(ChatResponse.model_validate(r1.json()).analysis)
        self.assertIsNotNone(ChatResponse.model_validate(r2.json()).analysis)
        self.assertIsNotNone(ChatResponse.model_validate(r3.json()).analysis)


if __name__ == "__main__":
    unittest.main()
