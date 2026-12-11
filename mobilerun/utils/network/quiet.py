"""Suppress private HTTP and SDK diagnostics within the current task."""

import logging
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar

_quiet = ContextVar("mobilerun_quiet_transport", default=False)


def _allow_transport_log(record: logging.LogRecord) -> bool:
    return not _quiet.get()


@contextmanager
def quiet_transport_logs(*extra_loggers: str) -> Iterator[None]:
    """Silence this task, including redirect URLs and httpcore header traces."""
    for name in (
        "httpx",
        "httpcore.http11",
        "httpcore.http2",
        "httpcore.connection",
        "httpcore.proxy",
        "httpcore.socks",
        *extra_loggers,
    ):
        # Leave the idempotent filter installed for concurrent transfers.
        logging.getLogger(name).addFilter(_allow_transport_log)
    token = _quiet.set(True)
    try:
        yield
    finally:
        _quiet.reset(token)
