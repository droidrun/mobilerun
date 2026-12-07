"""Run-local masking for text, JSON values and log records."""

import json
import logging
import re
import traceback
from collections.abc import Callable, Iterable, Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from typing import Any, cast
from urllib.parse import quote, quote_plus, urlsplit, urlunsplit

from pydantic import JsonValue

# A period immediately following a digit only joins another digit, not a new
# sentence. Possessive runs consume each span of spaces/digits without backtracking.
_NUMERIC_RUN = re.compile(r"\d++(?:(?:[ \t]++(?:[./-][ \t]*+)?|[/-][ \t]*+|\.)\d++)*")


@dataclass(frozen=True, repr=False)
class _Variants:
    literals: frozenset[str]
    digits: frozenset[str]


def _variants(values: tuple[str, ...], parent: _Variants | None) -> _Variants | None:
    literals = set(parent.literals) if parent else set()
    numbers = set(parent.digits) if parent else set()
    for value in filter(None, values):
        forms = {
            value,
            repr(value)[1:-1],
            json.dumps(value)[1:-1],
            json.dumps(value, ensure_ascii=False)[1:-1],
        }
        try:
            forms.update((quote(value, safe=""), quote_plus(value, safe="")))
        except UnicodeEncodeError:
            pass  # Lone surrogates have no UTF-8 URL encoding.
        digits = "".join(c for c in value if c.isdecimal())
        if len(digits) >= 4 and all(c.isdecimal() or c in " \t./-" for c in value):
            numbers.add(digits)
            if _NUMERIC_RUN.fullmatch(value):
                # Numeric literals use group boundaries too, e.g. 12/27 in a date.
                forms.discard(value)
        literals.update(forms)
    return (
        _Variants(frozenset(literals), frozenset(numbers))
        if literals or numbers
        else None
    )


def _numeric_spans(text: str, numbers: frozenset[str]) -> Iterator[tuple[int, int]]:
    lengths = sorted({len(value) for value in numbers})
    for match in _NUMERIC_RUN.finditer(text):
        run = match.group()
        if len(run) < lengths[0]:
            continue
        if run.isdecimal():
            if run in numbers:
                yield match.span()
            continue
        # Only whitespace between groups is a boundary. Spaces surrounding
        # punctuation belong to the separator and do not delimit a match.
        digits: list[str] = []
        starts = [(0, match.start())]
        ends = {}
        last_digit = -1
        for index, char in enumerate(run):
            if char.isdecimal():
                if run[last_digit + 1 : index].isspace():
                    ends[len(digits)] = match.start() + last_digit + 1
                    starts.append((len(digits), match.start() + index))
                digits.append(char)
                last_digit = index
        ends[len(digits)] = match.end()
        compact = "".join(digits)
        for offset, start in starts:
            for length in lengths:
                stop = offset + length
                if stop > len(compact):
                    break
                if stop in ends and compact[offset:stop] in numbers:
                    yield start, ends[stop]


def _redact_variants(text: str, variants: _Variants | None) -> str:
    if not variants:
        return text
    spans = list(_numeric_spans(text, variants.digits)) if variants.digits else []
    for literal in variants.literals:
        offset = 0
        while (start := text.find(literal, offset)) >= 0:
            spans.append((start, start + len(literal)))
            offset = start + 1
    if not spans:
        return text
    parts: list[str] = []
    end = 0
    for start, stop in sorted(spans):
        if start >= end:
            parts.extend((text[end:start], "***"))
        end = max(end, stop)
    return "".join([*parts, text[end:]])


class Redactor:
    """Remember sensitive values and UI taint for one run or device.

    Use a fresh instance for an independent run. Values come from trusted
    ingress, not from opaque secret holders. Activate it with ``secret_scope``
    to apply the same redaction to module-level ``redact`` and logging.
    """

    def __init__(self) -> None:
        self._variants: _Variants | None = None
        self._sensitive_ui = False

    def __bool__(self) -> bool:
        """Whether this redactor has any values registered for masking."""
        return self._variants is not None

    @property
    def sensitive_ui(self) -> bool:
        """Whether this run or device has touched sensitive UI."""
        return self._sensitive_ui

    def mark_sensitive(self) -> None:
        """Mark the UI as sensitive for the rest of this redactor's lifetime."""
        self._sensitive_ui = True

    def remember_codes(self, *codes: str) -> None:
        """Remember runtime verification codes, including grouped digit forms."""
        self.remember_sensitive(codes)

    def remember_sensitive(self, values: Iterable[str] | str) -> None:
        """Remember plain text received at a trusted secret boundary."""
        values = (values,) if isinstance(values, str) else tuple(values)
        if not all(isinstance(value, str) for value in values):
            raise TypeError("Redaction values must be strings")
        self._variants = _variants(values, self._variants)

    def redact(self, text: str) -> str:
        """Replace matching spans with ``***`` in text, including error messages."""
        return _redact_variants(text, self._variants)

    def redact_json(self, value: JsonValue, *, whole_value: bool = False) -> JsonValue:
        """Copy a JSON tree with masked values, leaving dictionary keys intact.

        Set ``whole_value`` to replace an entire matching scalar with ``***``
        (e.g. recorded action arguments). Matching non-string scalars always
        become ``***``. Do not use sensitive text as a dictionary key.
        """
        return _mask_json(value, self.redact, whole_value=whole_value)


def _mask_json(
    value: JsonValue,
    redact_text: Callable[[str], str],
    *,
    whole_value: bool,
    mask_keys: bool = False,
    contains_code: Callable[[str], bool] | None = None,
) -> JsonValue:
    def mask_key(key: str) -> str:
        if not mask_keys:
            return key
        if contains_code is not None and contains_code(key):
            return "***"
        return redact_text(key)

    def mask(value: JsonValue) -> JsonValue:
        if isinstance(value, dict):
            return {mask_key(key): mask(item) for key, item in value.items()}
        if isinstance(value, list):
            return [mask(item) for item in value]
        if value is not None:
            text = str(value)
            masked = redact_text(text)
            if masked != text or (contains_code is not None and contains_code(text)):
                return "***" if whole_value or not isinstance(value, str) else masked
        return value

    return mask(value)


@dataclass(repr=False)
class _SecretScope:
    redactor: Redactor
    parent: "_SecretScope | None"
    recording: bool
    inherits_masks: bool
    active: bool = True


_active_secrets: ContextVar[_SecretScope | None] = ContextVar(
    "mobilerun_input_secrets", default=None
)


def _scoped_redactors(*, recording_ingress: bool = False) -> Iterator[Redactor]:
    scope = _active_secrets.get()
    seen: set[Redactor] = set()
    while scope is not None:
        if scope.active:
            if (
                not recording_ingress or not seen or scope.recording
            ) and scope.redactor not in seen:
                seen.add(scope.redactor)
                yield scope.redactor
            if not recording_ingress and not scope.inherits_masks:
                break
        scope = scope.parent


def redact(text: str) -> str:
    """Mask text using the current redaction scope, or return it unchanged."""
    variants: _Variants | None = None
    for redactor in _scoped_redactors():
        if (other := redactor._variants) is not None:
            variants = (
                other
                if variants is None
                else _Variants(
                    variants.literals | other.literals, variants.digits | other.digits
                )
            )
    return _redact_variants(text, variants)


def remember_scoped_secrets(*values: str, include_enclosing: bool = False) -> None:
    """Register trusted secrets in the current scope and enclosing recorders.

    With ``include_enclosing``, also register in scopes visible to ``redact``
    within the current run's isolation boundary.
    """
    if values:
        redactors = set(_scoped_redactors(recording_ingress=True))
        if include_enclosing:
            redactors.update(_scoped_redactors())
        for redactor in redactors:
            redactor.remember_sensitive(values)


def mask_step_args(
    args: dict[str, JsonValue], *, contains_code: Callable[[str], bool] | None = None
) -> dict[str, JsonValue]:
    """Mask scoped secrets and caller-supplied matches in a JSON argument tree."""
    safe = _mask_json(
        args, redact, whole_value=True, mask_keys=True, contains_code=contains_code
    )
    return cast(dict[str, JsonValue], safe)  # A dict remains a dict.


def is_secure_ui_node(node: dict[str, JsonValue]) -> bool:
    """Recognize Android, iOS, and generic secure input markers."""
    for key, value in node.items():
        name = key.lower().replace("_", "").replace("-", "")
        text = str(value).lower() if isinstance(value, (str, int)) else ""
        if name in {
            "ispassword",
            "password",
            "secure",
            "issecure",
            "securetextentry",
            "issecuretextentry",
        } and text in {"true", "1", "yes"}:
            return True
        if name in {"type", "inputtype", "classname", "class"}:
            if "password" in text or "securetextfield" in text:
                return True
            if name == "inputtype":
                try:
                    if int(text, 0) & 0xFF in {0x12, 0x81, 0x91, 0xE1}:
                        return True
                except ValueError:
                    pass
    details = node.get("details")
    return isinstance(details, dict) and is_secure_ui_node(details)


def mask_secure_ui(
    ui: dict[str, JsonValue],
    *,
    retain_targeting: bool = False,
    raw_state: JsonValue = None,
) -> dict[str, JsonValue]:
    """Mask secure values and copies; inspect raw state without returning it."""
    protected = False
    values: set[str] = set()
    targeting = (
        {"index", "bounds", "displayBounds", "className", "resourceId", "tapBlockers"}
        if retain_targeting
        else set()
    )

    def remove(value: JsonValue) -> JsonValue:
        nonlocal protected
        if isinstance(value, dict):
            if is_secure_ui_node(value):
                protected = True
                for name, item in value.items():
                    if name not in targeting:
                        collect(item)
                return {
                    **{name: item for name, item in value.items() if name in targeting},
                    "isPassword": True,
                    "text": "***",
                }
            return {key: remove(item) for key, item in value.items()}
        if isinstance(value, list):
            return [remove(item) for item in value]
        return value

    def collect(value: JsonValue) -> None:
        if isinstance(value, dict):
            for item in value.values():
                collect(item)
        elif isinstance(value, list):
            for item in value:
                collect(item)
        elif isinstance(value, str) and value:
            values.add(value)

    elements = remove(ui.get("elements"))
    remove(ui.get("phone_state"))
    remove(raw_state)
    if not protected:
        return ui
    # Both summaries are independently rendered and may repeat a password.
    # Phone state can also carry a separately formatted focused-element copy.
    return {
        **ui,
        "elements": mask_step_args(
            {"elements": elements},
            contains_code=lambda text: any(value in text for value in values),
        ).get("elements", []),
        "phone_state": {},
        "formatted_text": "***",
        "focused_text": "***",
    }


def _install_secret_factory() -> None:
    previous = logging.getLogRecordFactory()
    if getattr(previous, "_mobilerun_secret_redaction", False):
        return

    def factory(*args: Any, **kwargs: Any) -> logging.LogRecord:
        record = previous(*args, **kwargs)
        if any(_scoped_redactors()):
            record.msg = redact(record.getMessage())
            record.args = ()
            if record.exc_info:
                record.exc_text = redact(
                    "".join(traceback.format_exception(*record.exc_info))
                )
                record.exc_info = None
            elif record.exc_text:
                record.exc_text = redact(record.exc_text)
            if record.stack_info:
                record.stack_info = redact(record.stack_info)
        return record

    setattr(factory, "_mobilerun_secret_redaction", True)  # noqa: B010
    logging.setLogRecordFactory(factory)


def _install_extra_redaction() -> None:
    previous = logging.Logger.makeRecord
    if getattr(previous, "_mobilerun_extra_redaction", False):
        return

    def make_record(
        self: logging.Logger,
        name: Any,
        level: Any,
        fn: Any,
        lno: Any,
        msg: Any,
        args: Any,
        exc_info: Any,
        func: Any = None,
        extra: Any = None,
        sinfo: Any = None,
    ) -> logging.LogRecord:
        record = previous(
            self, name, level, fn, lno, msg, args, exc_info, func, extra, sinfo
        )
        if extra and any(_scoped_redactors()):
            for key in extra:
                value = record.__dict__[key]
                rendered = str(value)
                redacted = redact(rendered)
                if rendered != redacted:
                    record.__dict__[key] = redacted
                elif not isinstance(value, str):
                    representation = repr(value)
                    redacted_repr = redact(representation)
                    if representation != redacted_repr:
                        record.__dict__[key] = redacted_repr
        return record

    setattr(make_record, "_mobilerun_extra_redaction", True)  # noqa: B010
    logging.Logger.makeRecord = make_record  # type: ignore[method-assign]


@contextmanager
def secret_scope(
    *values: str, redactor: Redactor | None = None, recording: bool = False
) -> Iterator[Redactor]:
    """Activate a redactor for this context and restore the prior scope on exit.

    Pass a fresh redactor to start an independent run, even inside another
    scope. Without one, a new redactor inherits the active scope's masks and
    taint. Positional values are temporary: when supplied alongside an
    explicit redactor they are added to a copy, not to that redactor.

    A recording scope keeps enclosing masks visible and receives secrets from
    ``remember_scoped_secrets`` even inside a nested scope.

    ``asyncio.to_thread`` propagates this context; bare ``run_in_executor``
    does not. Do not share an instance across independent runs.
    """
    _install_secret_factory()
    _install_extra_redaction()
    active = redactor
    if active is None or values:
        parent = active if active is not None else next(_scoped_redactors(), None)
        active = Redactor()
        if parent is not None:
            active._variants = parent._variants
            active._sensitive_ui = parent.sensitive_ui
        if values:
            active.remember_sensitive(values)
    scope = _SecretScope(
        active, _active_secrets.get(), recording, recording or redactor is None
    )
    token = _active_secrets.set(scope)
    try:
        yield active
    finally:
        if recording:
            scope.active = False
        _active_secrets.reset(token)


def mask_url(url: str) -> str:
    """Show an HTTP(S) destination without userinfo, query values or fragment.

    The path is shown on purpose: users want to recognise their own URLs in
    `mobilerun webhook list`. Services that put the secret in the path
    (webhook.site, Slack, Discord) are therefore shown in full; only use this
    for output the user explicitly asked to see, never for logs or errors.
    """
    try:
        parts = urlsplit(url)
        if parts.scheme not in ("http", "https") or not parts.hostname:
            return "[redacted]"
    except ValueError:
        return "[redacted]"
    query = "&".join(
        item.partition("=")[0] + "=•••" if "=" in item else "•••"
        for item in parts.query.split("&")
        if item
    )
    return urlunsplit(
        (parts.scheme, parts.netloc.rsplit("@", 1)[-1], parts.path, query, "")
    )
