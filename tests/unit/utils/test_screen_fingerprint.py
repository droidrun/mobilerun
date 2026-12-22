import pytest

from tests.support.devices import FakeDriver, fake_device


@pytest.mark.anyio
async def test_fingerprint_retains_literal_marker_in_structural_keys():
    from mobilerun.models import Fingerprint
    from mobilerun.utils.screen.fingerprint import observation_fingerprint

    driver = FakeDriver(
        ui_tree={"phone_state": {"packageName": "example.***"}, "a11y_tree": []}
    )
    async with fake_device(driver=driver) as device:
        observation = await device.observe(screenshot=False)
    assert observation_fingerprint(observation) == Fingerprint(
        app="example.***", activity=None, elements=()
    )


@pytest.mark.anyio
async def test_fingerprint_uses_only_distinct_structural_keys():
    from mobilerun.models import Fingerprint
    from mobilerun.utils.screen.fingerprint import observation_fingerprint

    driver = FakeDriver(
        ui_tree={
            "phone_state": {"packageName": " example ", "activityName": " main "},
            "a11y_tree": [
                {
                    "resourceId": " example:id/edit ",
                    "className": "android.widget.EditText",
                    "text": "secret",
                    "isEditable": True,
                },
                {"className": " android.widget.Button ", "text": "Save"},
                {"className": "Button", "resourceId": "   ", "text": "Discard"},
                {"text": "not a structural key"},
            ],
        }
    )
    async with fake_device(driver=driver) as device:
        observation = await device.observe(screenshot=False)
    assert observation_fingerprint(observation) == Fingerprint(
        app="example", activity="main", elements=("class:Button", "id:example:id/edit")
    )


@pytest.mark.anyio
@pytest.mark.parametrize("app", ["example", "  "])
async def test_fingerprint_keeps_app_with_empty_tree_but_drops_empty_guard(app):
    from mobilerun.models import Fingerprint
    from mobilerun.utils.screen.fingerprint import observation_fingerprint

    driver = FakeDriver(ui_tree={"phone_state": {"packageName": app}, "a11y_tree": []})
    async with fake_device(driver=driver) as device:
        observation = await device.observe(screenshot=False)
    expected = Fingerprint(app="example", activity=None, elements=())
    assert observation_fingerprint(observation) == (
        expected if app == "example" else None
    )


@pytest.mark.parametrize(
    "app,activity,elements,threshold,matched",
    [
        ("app", "main", ("a", "b", "c"), 2 / 3, True),
        ("app", "main", ("a", "b", "c"), 0.7, False),
        ("app", "other", ("a", "b"), 0.85, False),
        ("other", "main", ("a", "b"), 0.85, False),
    ],
)
def test_fingerprint_match_requires_same_app_and_activity(
    app, activity, elements, threshold, matched
):
    from mobilerun.models import Fingerprint
    from mobilerun.utils.screen.fingerprint import fingerprint_matches

    expected = Fingerprint(app="app", activity="main", elements=("a", "b"))
    observed = Fingerprint(app=app, activity=activity, elements=elements)
    assert fingerprint_matches(expected, observed, threshold) is matched


def test_fingerprint_match_rejects_missing_observation_and_matches_app_only():
    from mobilerun.models import Fingerprint
    from mobilerun.utils.screen.fingerprint import fingerprint_matches

    empty = Fingerprint(app=None, activity=None, elements=())
    app_only = Fingerprint(app="example", activity=None, elements=())
    assert not fingerprint_matches(empty, empty, 0.85)
    assert not fingerprint_matches(app_only, None, 0.85)
    assert fingerprint_matches(app_only, app_only, 0.85)


def test_fingerprint_screen_model_is_immutable_and_validated():
    import pytest
    from pydantic import ValidationError

    from mobilerun.models.screen import Fingerprint

    fingerprint = Fingerprint(app="example", activity=None, elements=("button",))
    assert fingerprint.model_dump() == {
        "app": "example",
        "activity": None,
        "elements": ("button",),
    }
    with pytest.raises(ValidationError):
        fingerprint.app = "other"
    with pytest.raises(ValidationError):
        Fingerprint(app="example", activity=None, elements=(), unknown=True)
