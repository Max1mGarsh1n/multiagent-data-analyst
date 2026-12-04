# ????????? ???????? ??????????, ????????? ? ?????????? ???????????.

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


# ????????? ?????????? JSON ?? ??????? ??????.
class TestJsonUtils(unittest.TestCase):
    # ????????? ?????????? JSON ?? ?????? ? ????????? ? ????????? ???????.
    def test_extracts_from_fenced_and_thinking_output(self) -> None:
        raw = '<think>Рассуждаю о схеме...</think>\n```json\n{"can_answer": true, "sql": "SELECT 1", "reason": "ok"}\n```'
        extracted = extract_json_object(raw)
        self.assertEqual(extracted, '{"can_answer": true, "sql": "SELECT 1", "reason": "ok"}')

    # ????????? ?????????? JSON ?? ??????????? ??????.
    def test_extracts_embedded_json_object(self) -> None:
        raw = 'Вот результат:\n{"can_answer": false, "sql": "", "reason": "нет таблицы"}\nУдачи!'
        self.assertEqual(extract_json_object(raw), '{"can_answer": false, "sql": "", "reason": "нет таблицы"}')

    # ????????? ?????????? ???????? ?????? ??? ???????.
    def test_strip_thinking_preserves_plain_answer(self) -> None:
        self.assertEqual(strip_thinking("<think>abc</think>Всего 42 рейса."), "Всего 42 рейса.")
        self.assertEqual(strip_thinking("<thought>abc</thought>Всего 42 рейса."), "Всего 42 рейса.")


# ????????? ??????????? ?? SQL-???????.
class TestSqlGuard(unittest.TestCase):
    # ????????? ??????? ? ????????????? sqlglot.
    def test_sqlglot_is_installed_and_active(self) -> None:
        self.assertIsNotNone(sql_guard.sqlglot)

    # ????????? ?????????? SELECT, CTE ? ????????? ????????.
    def test_allows_select_cte_and_literals_with_colons_and_percent(self) -> None:
        sql = "WITH agg AS (SELECT status, count(*) AS cnt FROM bookings.flights WHERE status LIKE '%Canc%' GROUP BY status) SELECT ':category' AS label, 123::text AS val, * FROM agg;"
        validated = validate_readonly_sql(sql)
        self.assertIn("SELECT", validated.upper())
        self.assertIn("':category'", validated)
        self.assertIn("'%Canc%'", validated)

    # ????????? ???????????? ????? DELETE ?????? ??????.
    def test_allows_delete_word_inside_string_literal(self) -> None:
        sql = "SELECT * FROM bookings.flights WHERE status = 'delete';"
        validated = validate_readonly_sql(sql)
        self.assertIn("'delete'", validated)

    # ????????? ?????? ????????? ?????? ? ?????????? ????????.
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


# ????????? ?????????? SQL ????? ???????.
class TestSqlRunner(unittest.TestCase):
    # ????????? ?????????? SQL ??? ????????? ?????????? ????????.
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


# ????????? ?????????????? SQL-?????? ? ??????? ????????????.
class TestSqlAgentIntegration(unittest.TestCase):
    # ??????? ?????? ????????? ????? ??? ????????.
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

    # ????????? ????????? ????? ????? ?????????.
    def test_source_schema_name_helper(self) -> None:
        with patch.dict(os.environ, {"SOURCE_SCHEMA": "custom_schema"}):
            self.assertEqual(source_schema_name(), "custom_schema")
        with patch.dict(os.environ, {}, clear=True):
            self.assertEqual(source_schema_name(), "bookings")

    # ????????? ?????????????? SQL-?????? ? ??????? ? ??????????.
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

    # ????????? ?????????? SQL ? ?????????? ??? ?????? ?????????.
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

    # ????????? ?????????????? ?? ???????????? ????????? ??????????.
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

    # ????????? HTTP-????? ??? ?????? ??????? RAG.
    def test_api_handles_rag_index_error_with_clean_http_error(self) -> None:
        client = TestClient(app)
        with patch("app.api.answer_question", side_effect=RagIndexError("Индекс не найден. Выполни --index.")):
            resp = client.post("/chat", json={"question": "Сколько рейсов?", "source_id": "demo", "session_id": "s1"})
        self.assertEqual(resp.status_code, 503)
        self.assertIn("Индекс не найден", resp.json()["detail"])

    # ????????? ?????????? ?????? ???????? top_k.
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

    # ????????? ????????? top_k ? ??????? ????????? ??????.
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


# ????????? ?????? ? ???????? ????????.
class TestConfiguration(unittest.TestCase):
    # ????????? ????????? ?? ?????????, ??????????????? ? ???????? ????????.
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


# ????????? ?????????? ??????????? ? ?????????? ??????.
class TestSourceSwitching(unittest.TestCase):
    # ????????? ???? ?????? ?? ????????? ??? ?????? ?????????.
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

    # ????????? ?????????? ?????????? ? ?????????? ?????? ? ??????.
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

    # ????????? ????????? ? ???????? ?????????.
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

    # ????????? ?????????? ????????? ??? ?????? ??????????.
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

    # ????????? ?????????? ??????? ???? ?? ??????????.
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


if __name__ == "__main__":
    unittest.main()
