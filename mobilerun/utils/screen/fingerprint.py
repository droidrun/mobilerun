"""Build, validate, and compare structural screen fingerprints."""

from dataclasses import replace

from mobilerun_core import Observation, Secret

from mobilerun.models.recording import Fingerprint
from mobilerun.utils.screen.masking import mask_observation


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
    observation: Observation, *, secrets: tuple[Secret, ...] = ()
) -> Fingerprint | None:
    """Build a structural guard without exposing recognized secrets in its metadata."""
    if not observation.tree_present:
        return None

    # Guards can be persisted even when raw screen evidence was requested.
    observation = mask_observation(replace(observation, screenshot=None), secrets)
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
    if not (app or activity or keys):
        return None
    return Fingerprint(app=app, activity=activity, elements=tuple(sorted(keys)))
