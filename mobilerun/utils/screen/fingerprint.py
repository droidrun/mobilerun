"""Build, validate, and compare structural screen fingerprints."""

from collections.abc import Callable
from typing import cast

from mobilerun_core import Observation
from pydantic import JsonValue

from mobilerun.models.recording import Fingerprint
from mobilerun.utils.redaction import Redactor, mask_secure_ui, redact
from mobilerun.utils.screen.observation import observation_ui


def fingerprint_matches(
    expected: Fingerprint, observed: Fingerprint | None, threshold: float
) -> bool:
    """Require the same app and activity and enough shared structural keys."""
    if observed is None or not (observed.app or observed.activity or observed.elements):
        return False
    if (expected.app, expected.activity) != (observed.app, observed.activity):
        return False
    left, right = set(expected.elements), set(observed.elements)
    union = left | right
    score = len(left & right) / len(union) if union else 1.0
    return score >= threshold


def observation_fingerprint(
    observation: Observation,
    *,
    redactor: Redactor | None = None,
    include_scope: bool = True,
) -> Fingerprint | None:
    """Build a native structural guard; by default also mask task-scoped secrets."""
    if not observation.tree_present or (redactor is not None and redactor.sensitive_ui):
        return None
    ui = observation_ui(observation)
    if mask_secure_ui(ui, raw_state=cast(JsonValue, observation.raw_state)) is not ui:
        return None

    app = activity = None
    if phone := observation.phone_state:
        app = (phone.package_name or "").strip() or None
        activity = (phone.activity_name or "").strip() or None
    keys: set[str] = set()
    for node in observation.elements or ():
        if resource := (node.resource_id or "").strip():
            keys.add(f"id:{resource}")
        elif klass := (node.class_name or "").strip():
            keys.add(f"class:{klass.rsplit('.', 1)[-1]}")
    return unmasked_fingerprint(
        Fingerprint(app=app, activity=activity, elements=tuple(sorted(keys))),
        lambda value: (include_scope and redact(value) != value)
        or (redactor is not None and redactor.redact(value) != value),
    )


def unmasked_fingerprint(
    fingerprint: Fingerprint, is_masked: Callable[[str], bool]
) -> Fingerprint | None:
    """Keep only nonempty fingerprints whose identifiers pass the masking check."""
    identifiers = (fingerprint.app, fingerprint.activity, *fingerprint.elements)
    if not any(identifiers) or any(value and is_masked(value) for value in identifiers):
        return None
    return fingerprint
