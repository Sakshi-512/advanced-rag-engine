import json
import logging

import pytest
import structlog

from rag_engine.core.config import Settings
from rag_engine.core.logging import configure_logging


@pytest.fixture(autouse=True)
def restore_root_logger() -> object:
    root = logging.getLogger()
    handlers, level = list(root.handlers), root.level
    yield
    root.handlers[:] = handlers
    root.setLevel(level)


def test_production_logs_are_json_with_context(capsys: pytest.CaptureFixture[str]) -> None:
    configure_logging(Settings(_env_file=None, environment="production", log_level="INFO"))

    with structlog.contextvars.bound_contextvars(request_id="abc123"):
        logging.getLogger("rag_engine.test").info("request completed", extra={"status_code": 200})

    record = json.loads(capsys.readouterr().err.strip().splitlines()[-1])

    assert record["event"] == "request completed"
    assert record["request_id"] == "abc123"
    assert record["status_code"] == 200
    assert record["level"] == "info"


def test_log_level_setting_is_applied(capsys: pytest.CaptureFixture[str]) -> None:
    configure_logging(Settings(_env_file=None, log_level="WARNING"))

    logging.getLogger("rag_engine.test").info("hidden")
    logging.getLogger("rag_engine.test").warning("shown")

    output = capsys.readouterr().err
    assert "shown" in output
    assert "hidden" not in output


def test_configuring_twice_does_not_duplicate_output(capsys: pytest.CaptureFixture[str]) -> None:
    settings = Settings(_env_file=None)
    configure_logging(settings)
    configure_logging(settings)

    logging.getLogger("rag_engine.test").warning("once")

    assert len(capsys.readouterr().err.strip().splitlines()) == 1


def test_message_is_not_repeated_as_a_field(capsys: pytest.CaptureFixture[str]) -> None:
    configure_logging(Settings(_env_file=None, environment="production"))

    logging.getLogger("rag_engine.test").warning("once")

    assert "message" not in json.loads(capsys.readouterr().err.strip())
