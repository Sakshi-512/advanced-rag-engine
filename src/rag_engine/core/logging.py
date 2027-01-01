import logging
import sys

import structlog

from rag_engine.core.config import Settings

_HANDLER_NAME = "rag_engine"


def _drop_duplicate_message(
    logger: object, method_name: str, event_dict: structlog.typing.EventDict
) -> structlog.typing.EventDict:
    """Remove the copy of the message that standard logging adds to every record."""
    event_dict.pop("message", None)
    return event_dict


def configure_logging(settings: Settings) -> None:
    """Send standard library logs through structlog.

    Production writes one JSON object per line; other environments write readable lines.
    Values bound with structlog.contextvars, such as a request ID, are added to every log.
    """
    renderer: structlog.typing.Processor = (
        structlog.processors.JSONRenderer()
        if settings.environment == "production"
        else structlog.dev.ConsoleRenderer(colors=False)
    )

    handler = logging.StreamHandler(sys.stderr)
    handler.set_name(_HANDLER_NAME)
    handler.setFormatter(
        structlog.stdlib.ProcessorFormatter(
            foreign_pre_chain=[
                structlog.contextvars.merge_contextvars,
                structlog.stdlib.add_log_level,
                structlog.stdlib.add_logger_name,
                structlog.stdlib.ExtraAdder(),
                _drop_duplicate_message,
                structlog.processors.TimeStamper(fmt="iso", utc=True),
            ],
            processors=[
                structlog.stdlib.ProcessorFormatter.remove_processors_meta,
                structlog.processors.format_exc_info,
                renderer,
            ],
        )
    )

    root = logging.getLogger()
    # Replace only this module's handler, so calling this again does not duplicate logs.
    for existing in list(root.handlers):
        if existing.get_name() == _HANDLER_NAME:
            root.removeHandler(existing)

    root.addHandler(handler)
    root.setLevel(settings.log_level)
