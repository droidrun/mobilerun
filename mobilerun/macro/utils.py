"""Fingerprint matching, replay argument checks, and CLI logging."""

import logging

from mobilerun.macro.settings import get_macro_settings
from mobilerun.models import Fingerprint
from mobilerun.utils.screen.fingerprint import fingerprint_matches


def compare_states(
    expected: Fingerprint, observed: Fingerprint | None, threshold: float | None = None
) -> bool:
    """Check a macro guard against normalized, nonempty screen evidence."""
    if threshold is None:
        threshold = get_macro_settings().MOBILERUN_MACRO_STATE_THRESHOLD
    return fingerprint_matches(expected, observed, threshold)


def configure_macro_logging(debug: bool = False) -> logging.Logger:
    """Configure logging for the macro CLI."""
    logger = logging.getLogger("mobilerun-macro")
    logger.handlers = []
    level = logging.DEBUG if debug else logging.INFO
    handler = logging.StreamHandler()
    handler.setFormatter(
        logging.Formatter(
            "%(levelname)s %(name)s %(message)s" if debug else "%(message)s"
        )
    )
    logger.addHandler(handler)
    logger.setLevel(level)
    logger.propagate = False
    return logger
