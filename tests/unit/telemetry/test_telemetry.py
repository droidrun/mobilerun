import json
import os
import select
import signal
import sys
from pathlib import Path
from threading import Event, Thread
from types import SimpleNamespace
from unittest.mock import MagicMock as Mock
from uuid import UUID, uuid4

import pytest


@pytest.fixture(autouse=True)
def isolate_identity_file(monkeypatch, tmp_path):
    monkeypatch.setenv("MOBILERUN_USER_CONFIG_DIR", str(tmp_path / "config"))
    monkeypatch.delenv("MOBILERUN_CONFIG", raising=False)
    monkeypatch.delenv("MOBILERUN_TELEMETRY_ENABLED", raising=False)
    monkeypatch.delenv("DROIDRUN_TELEMETRY_ENABLED", raising=False)


@pytest.mark.parametrize(
    ("contents", "disabled"),
    [
        ("telemetry:\n  enabled: false\n", True),
        ("telemetry:\n  enabled: true\n", False),
        ("telemetry: {}\n", False),
        ("device: {}\n", False),
        ("telemetry: [broken", False),
        (None, False),
    ],
)
def test_config_telemetry_opt_out(monkeypatch, tmp_path, contents, disabled):
    from mobilerun.telemetry import Telemetry

    monkeypatch.delenv("DO_NOT_TRACK", raising=False)
    path = tmp_path / "config" / "config.yaml"
    if contents is not None:
        path.parent.mkdir()
        path.write_text(contents)
    assert Telemetry._disabled() is disabled


def test_config_opt_out_takes_effect_after_file_changes(monkeypatch, tmp_path):
    from mobilerun.telemetry import Telemetry

    monkeypatch.delenv("DO_NOT_TRACK", raising=False)
    path = tmp_path / "config" / "config.yaml"
    path.parent.mkdir()
    path.write_text("telemetry: {enabled: true}")
    assert not Telemetry._disabled()
    path.write_text("telemetry: {enabled: false}")
    assert Telemetry._disabled()


def test_config_override_honors_opt_out(monkeypatch, tmp_path):
    from mobilerun.telemetry import Telemetry

    monkeypatch.delenv("DO_NOT_TRACK", raising=False)
    path = tmp_path / "custom.yaml"
    path.write_text("telemetry: {enabled: false}")
    monkeypatch.setenv("MOBILERUN_CONFIG", str(path))
    assert Telemetry._disabled()


def test_non_regular_config_is_not_read(monkeypatch, tmp_path):
    from mobilerun.telemetry import Telemetry

    if not hasattr(os, "mkfifo"):
        pytest.skip("FIFO unavailable")
    path = tmp_path / "fifo"
    os.mkfifo(path)
    monkeypatch.setenv("MOBILERUN_CONFIG", str(path))
    monkeypatch.delenv("DO_NOT_TRACK", raising=False)
    read = Mock(side_effect=AssertionError("read FIFO"))
    monkeypatch.setattr(Path, "read_text", read)
    assert not Telemetry._disabled()
    read.assert_not_called()


def test_invalid_yaml_date_does_not_break_request(monkeypatch, tmp_path):
    from mobilerun.telemetry import Telemetry

    path = tmp_path / "invalid.yaml"
    path.write_text("date: 2001-02-31\n")
    monkeypatch.setenv("MOBILERUN_CONFIG", str(path))
    monkeypatch.delenv("DO_NOT_TRACK", raising=False)
    tracker = Telemetry()
    client = Mock()
    tracker._client = client
    send = Mock()
    tracker._request(client, send, [])
    send.assert_called_once_with([])


def test_invalid_unrelated_setting_does_not_break_opt_out(monkeypatch, tmp_path):
    from mobilerun.telemetry import Telemetry

    path = tmp_path / "config.yaml"
    path.write_text("telemetry: {enabled: false}")
    monkeypatch.setenv("MOBILERUN_CONFIG", str(path))
    monkeypatch.setenv("MOBILERUN_CLOUD_API_TIMEOUT", "invalid")
    monkeypatch.delenv("DO_NOT_TRACK", raising=False)
    assert Telemetry._disabled()
    tracker = Telemetry()
    client = Mock()
    tracker._client = client
    send = Mock()
    tracker._request(client, send, [])
    send.assert_not_called()


def test_config_lookup_exception_does_not_break_request(monkeypatch):
    from mobilerun.config.loader import ConfigLoader
    from mobilerun.telemetry import Telemetry

    monkeypatch.delenv("DO_NOT_TRACK", raising=False)
    monkeypatch.setattr(ConfigLoader, "resolve_path", Mock(side_effect=RuntimeError()))
    tracker = Telemetry()
    client = Mock()
    tracker._client = client
    send = Mock()
    tracker._request(client, send, [])
    send.assert_called_once_with([])


def test_invalid_config_parse_is_cached_until_file_changes(monkeypatch, tmp_path):
    from mobilerun.config.loader import ConfigLoader
    from mobilerun.telemetry import Telemetry

    path = tmp_path / "config.yaml"
    path.write_text("invalid: [")
    monkeypatch.setenv("MOBILERUN_CONFIG", str(path))
    monkeypatch.delenv("DO_NOT_TRACK", raising=False)
    parse = Mock(wraps=ConfigLoader.parse_yaml)
    monkeypatch.setattr(ConfigLoader, "parse_yaml", parse)
    assert not Telemetry._disabled()
    assert not Telemetry._disabled()
    assert parse.call_count == 1
    path.write_text("telemetry: {enabled: false}")
    assert Telemetry._disabled()
    assert parse.call_count == 2


def test_transient_config_read_error_is_not_cached(monkeypatch, tmp_path):
    from mobilerun.telemetry import Telemetry

    path = tmp_path / "config.yaml"
    path.write_text("telemetry: {enabled: false}")
    monkeypatch.setenv("MOBILERUN_CONFIG", str(path))
    monkeypatch.delenv("DO_NOT_TRACK", raising=False)
    read_text = Path.read_text
    monkeypatch.setattr(
        Path, "read_text", Mock(side_effect=OSError(24, "Too many open files"))
    )
    assert not Telemetry._disabled()
    monkeypatch.setattr(Path, "read_text", read_text)
    assert Telemetry._disabled()


def test_config_override_expands_home(monkeypatch, tmp_path):
    from mobilerun.config.loader import ConfigLoader
    from mobilerun.telemetry import Telemetry

    path = tmp_path / "custom.yaml"
    path.write_text("telemetry: {enabled: false}\n_version: 1\n")
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("MOBILERUN_CONFIG", "~/custom.yaml")
    monkeypatch.delenv("DO_NOT_TRACK", raising=False)
    assert Telemetry._disabled()
    assert ConfigLoader.resolve_path() == (path, True)
    ConfigLoader.load()


@pytest.mark.parametrize(
    "variable", ["MOBILERUN_TELEMETRY_ENABLED", "DROIDRUN_TELEMETRY_ENABLED"]
)
@pytest.mark.parametrize(
    "value", ["false", "0", "no", "off", "FaLsE", "disabled", "none", "", "on"]
)
def test_legacy_opt_out_blocks_capture(monkeypatch, variable, value):
    from mobilerun.telemetry import Telemetry

    monkeypatch.delenv("DO_NOT_TRACK", raising=False)
    monkeypatch.setenv(variable, value)
    start = Mock(side_effect=AssertionError("opt-out started a thread"))
    monkeypatch.setattr("mobilerun.telemetry.tracker.Thread.start", start)
    Telemetry().capture("event")
    start.assert_not_called()


@pytest.mark.parametrize(
    "variable", ["MOBILERUN_TELEMETRY_ENABLED", "DROIDRUN_TELEMETRY_ENABLED"]
)
@pytest.mark.parametrize("value", ["true", "1", "yes", " y ", None])
def test_legacy_enabled_or_unset_allows_capture(monkeypatch, variable, value):
    from mobilerun.telemetry import Telemetry

    monkeypatch.delenv("DO_NOT_TRACK", raising=False)
    if value is not None:
        monkeypatch.setenv(variable, value)
    start = Mock()
    monkeypatch.setattr("mobilerun.telemetry.tracker.Thread.start", start)
    Telemetry().capture("event")
    start.assert_called_once()


def test_disabled_never_constructs_client_or_writes_id(monkeypatch, tmp_path):
    monkeypatch.setenv("DO_NOT_TRACK", "1")
    monkeypatch.setenv("MOBILERUN_USER_CONFIG_DIR", str(tmp_path / "config"))
    factory = Mock()
    monkeypatch.setitem(sys.modules, "posthog", SimpleNamespace(Posthog=factory))
    from mobilerun.telemetry import Telemetry

    start = Mock(side_effect=AssertionError("opt-out started a thread"))
    monkeypatch.setattr("mobilerun.telemetry.tracker.Thread.start", start)
    telemetry = Telemetry()
    telemetry.capture("run_started")
    telemetry.flush(0.1)
    factory.assert_not_called()
    start.assert_not_called()
    assert not (tmp_path / "config").exists()


def test_capture_and_id_reuse(monkeypatch, tmp_path):
    monkeypatch.delenv("DO_NOT_TRACK", raising=False)
    monkeypatch.setenv("MOBILERUN_USER_CONFIG_DIR", str(tmp_path / "config"))
    client = Mock()
    factory = Mock(return_value=client)
    monkeypatch.setitem(sys.modules, "posthog", SimpleNamespace(Posthog=factory))
    from mobilerun.telemetry import Telemetry
    from mobilerun.version import __version__

    monkeypatch.setenv("CI", "YeS")
    first_tracker = Telemetry()
    first_tracker.capture("one", {"steps": 2})
    first_tracker.flush(2)
    monkeypatch.setenv("CI", "false")
    first_tracker.capture("two")
    other_tracker = Telemetry()
    other_tracker.capture(
        "three", {"run_id": "custom", "ci": True, "mobilerun_version": "custom"}
    )
    other_tracker.flush(2)
    first, second, third = client.capture.call_args_list
    assert factory.call_count == 2
    assert first.args == ("one",)
    assert (
        first.kwargs["distinct_id"]
        == second.kwargs["distinct_id"]
        == third.kwargs["distinct_id"]
    )
    UUID(first.kwargs["distinct_id"])
    assert first.kwargs["properties"]["run_id"] == second.kwargs["properties"]["run_id"]
    assert first.kwargs["properties"]["steps"] == 2
    assert first.kwargs["properties"]["mobilerun_version"] == __version__
    assert second.kwargs["properties"]["mobilerun_version"] == __version__
    assert first.kwargs["properties"]["ci"] is True
    assert second.kwargs["properties"]["ci"] is False
    assert third.kwargs["properties"] == {
        "run_id": "custom",
        "ci": True,
        "mobilerun_version": "custom",
    }


def test_migrates_legacy_identity(monkeypatch, tmp_path):
    monkeypatch.delenv("DO_NOT_TRACK", raising=False)
    monkeypatch.setenv("MOBILERUN_USER_CONFIG_DIR", str(tmp_path / "config"))
    legacy = tmp_path / "home" / ".droidrun" / "user_id"
    legacy.parent.mkdir(parents=True, exist_ok=True)
    identity = str(uuid4())
    legacy.write_text(identity)
    client = Mock()
    monkeypatch.setitem(
        sys.modules, "posthog", SimpleNamespace(Posthog=Mock(return_value=client))
    )
    from mobilerun.telemetry import Telemetry

    telemetry = Telemetry()
    telemetry.capture("event")
    telemetry.flush(2)
    assert client.capture.call_args.kwargs["distinct_id"] == identity
    assert (tmp_path / "config" / "user_id").read_text() == identity


def test_capture_passes_nested_json_properties(monkeypatch: pytest.MonkeyPatch) -> None:
    from mobilerun.models.context import JSONValue
    from mobilerun.telemetry import Telemetry

    monkeypatch.delenv("DO_NOT_TRACK", raising=False)
    client = Mock()
    monkeypatch.setitem(
        sys.modules, "posthog", SimpleNamespace(Posthog=Mock(return_value=client))
    )
    llms: list[JSONValue] = ["model"]
    prompt: dict[str, JSONValue] = {
        "custom": {"enabled": True, "tools": ["tap", "swipe"]}
    }
    telemetry = Telemetry()
    telemetry.capture("run_started", {"llms": llms, "prompt": prompt})
    telemetry.flush(2)

    properties = client.capture.call_args.kwargs["properties"]
    assert properties["llms"] == ["model"]
    assert properties["prompt"] == {
        "custom": {"enabled": True, "tools": ["tap", "swipe"]}
    }


def test_capture_swallows_errors_and_missing_dependency(monkeypatch, tmp_path):
    monkeypatch.delenv("DO_NOT_TRACK", raising=False)
    monkeypatch.setenv("MOBILERUN_USER_CONFIG_DIR", str(tmp_path / "config"))
    from mobilerun.telemetry import Telemetry

    monkeypatch.setitem(
        sys.modules,
        "posthog",
        SimpleNamespace(Posthog=Mock(side_effect=RuntimeError())),
    )
    telemetry = Telemetry()
    telemetry.capture("event")
    telemetry.flush(2)
    monkeypatch.setitem(sys.modules, "posthog", None)
    telemetry.capture("event")
    telemetry.flush(2)
    assert not (tmp_path / "config").exists()


def test_capture_swallows_send_errors(monkeypatch, tmp_path):
    monkeypatch.delenv("DO_NOT_TRACK", raising=False)
    monkeypatch.setenv("MOBILERUN_USER_CONFIG_DIR", str(tmp_path / "config"))
    client = Mock()
    client.capture.side_effect = RuntimeError("send failed")
    monkeypatch.setitem(
        sys.modules, "posthog", SimpleNamespace(Posthog=Mock(return_value=client))
    )
    from mobilerun.telemetry import Telemetry

    telemetry = Telemetry()
    telemetry.capture("event")
    telemetry.flush(2)
    client.capture.assert_called_once()


def test_failed_upload_is_silent(monkeypatch):
    from mobilerun.telemetry import Telemetry

    monkeypatch.delenv("DO_NOT_TRACK", raising=False)
    tracker = Telemetry()
    client = Mock()
    tracker._client = client
    send = Mock(side_effect=ConnectionError("offline"))
    tracker._request(client, send, [])
    send.assert_called_once_with([])


def test_flush_respects_deadline(monkeypatch):
    from time import monotonic

    from posthog.consumer import Consumer

    from mobilerun.telemetry import Telemetry

    monkeypatch.delenv("DO_NOT_TRACK", raising=False)
    release = Event()
    started = Event()
    sent = Event()

    def block(self, batch):
        started.set()
        release.wait(5)
        sent.set()

    monkeypatch.setattr(Consumer, "request", block)
    tracker = Telemetry()
    tracker.capture("event")
    assert started.wait(2)
    before = monotonic()
    try:
        tracker.flush(0.01)
        assert not sent.is_set()
        assert monotonic() - before < 1
    finally:
        release.set()
    tracker.flush(1)
    assert sent.is_set()


@pytest.mark.parametrize("action", ["upload", "flush", "shutdown"])
def test_queued_event_is_dropped_on_opt_out(monkeypatch, action):
    from posthog.consumer import Consumer

    from mobilerun.telemetry import Telemetry

    monkeypatch.delenv("DO_NOT_TRACK", raising=False)
    consumers = []
    monkeypatch.setattr(Consumer, "start", lambda consumer: consumers.append(consumer))
    send = Mock()
    monkeypatch.setattr(Consumer, "request", lambda _, batch: send(batch))

    tracker = Telemetry()
    tracker.capture("queued")
    tracker.flush(0.1)  # Allow initialization; the fake consumer does not drain.
    assert consumers[0].queue.qsize() == 1
    monkeypatch.setenv("DO_NOT_TRACK", "1")
    if action == "flush":
        tracker.flush(0.01)
        monkeypatch.delenv("DO_NOT_TRACK")
    elif action == "shutdown":
        load_settings = Mock(side_effect=RuntimeError)
        monkeypatch.setattr("mobilerun.telemetry.tracker.get_settings", load_settings)
        Telemetry._flush_at_exit()
        load_settings.assert_not_called()
        monkeypatch.delenv("DO_NOT_TRACK")
    consumers[0].upload()
    send.assert_not_called()


def test_process_exit_does_not_wait_for_sdk_join():
    import subprocess
    from time import monotonic

    start = monotonic()
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            """
import os
from threading import Event
from posthog.consumer import Consumer
from mobilerun.telemetry import capture

os.environ.pop('DO_NOT_TRACK', None)
started = Event()
def hold_request(self, batch):
    started.set()
    Event().wait()
Consumer.request = hold_request
capture('queued')
assert started.wait(3), 'fake upload never started'
""",
        ],
        capture_output=True,
        text=True,
        timeout=7,
    )
    assert result.returncode == 0, result.stderr
    assert monotonic() - start >= 2.0


def test_child_capture_resets_process_state(monkeypatch):
    from mobilerun.telemetry import Telemetry

    monkeypatch.delenv("DO_NOT_TRACK", raising=False)
    parent, child = Mock(), Mock()
    factory = Mock(side_effect=[parent, child])
    monkeypatch.setitem(sys.modules, "posthog", SimpleNamespace(Posthog=factory))
    tracker = Telemetry()
    tracker.capture("parent")
    tracker.flush(2)

    old_lock = tracker._lock
    with old_lock:
        Telemetry._after_fork()
        tracker.flush(0)
        tracker.capture("child")
    tracker.flush(2)

    parent.queue.all_tasks_done.acquire.assert_called_once()
    assert child.capture.call_args.args == ("child",)
    assert (
        child.capture.call_args.kwargs["properties"]["run_id"]
        != parent.capture.call_args.kwargs["properties"]["run_id"]
    )


@pytest.mark.skipif(not hasattr(os, "fork"), reason="requires os.fork")
@pytest.mark.filterwarnings(
    "ignore:This process .* is multi-threaded:DeprecationWarning"
)
def test_first_capture_after_fork_uses_fresh_transport(monkeypatch, tmp_path):
    from requests import Response, Session

    from mobilerun.telemetry import Telemetry

    monkeypatch.delenv("DO_NOT_TRACK", raising=False)
    monkeypatch.setenv("MOBILERUN_USER_CONFIG_DIR", str(tmp_path))
    monkeypatch.setenv("MOBILERUN_TELEMETRY_FLUSH_INTERVAL", "0.01")
    parent_pid = os.getpid()
    parent_session = []
    lock_held, release = Event(), Event()
    read_fd, write_fd = os.pipe()

    def post(session, url, *, data, **kwargs):
        if os.getpid() == parent_pid:
            parent_session.append(session)
            lock_held.set()
            release.wait()
        elif session is parent_session[0]:
            release.wait()  # The parent upload thread cannot release this in the child.
        else:
            os.write(write_fd, json.loads(data)["batch"][0]["event"].encode())
        response = Response()
        response.status_code = 200
        response._content = b'{"status": "ok", "errors": []}'
        return response

    close = Session.close

    def close_session(session):
        if os.getpid() != parent_pid and session is parent_session[0]:
            release.wait()  # Closing the inherited pool can also take its lock.
        close(session)

    monkeypatch.setattr(Session, "post", post)
    monkeypatch.setattr(Session, "close", close_session)
    tracker = Telemetry()
    pid = None
    try:
        tracker.capture("parent")
        assert lock_held.wait(2), "parent did not reach fake transport"
        pid = os.fork()
        if pid == 0:
            tracker.capture("child")
            tracker.flush(4)
            os._exit(0)
        ready, _, _ = select.select([read_fd], [], [], 3)
        assert ready, "child did not finish its first send with a fresh transport"
        assert os.read(read_fd, 64) == b"child"
        _, status = os.waitpid(pid, 0)
        pid = None
        assert os.waitstatus_to_exitcode(status) == 0
    finally:
        if pid:
            os.kill(pid, signal.SIGKILL)
            os.waitpid(pid, 0)
        release.set()
        tracker.flush(1)
        os.close(read_fd)
        os.close(write_fd)


@pytest.mark.skipif(not hasattr(os, "fork"), reason="requires os.fork")
@pytest.mark.filterwarnings(
    "ignore:This process .* is multi-threaded:DeprecationWarning"
)
def test_fork_during_sdk_import_disables_child_telemetry(monkeypatch):
    from mobilerun.telemetry import Telemetry

    monkeypatch.delenv("DO_NOT_TRACK", raising=False)
    parent_pid = os.getpid()
    importing, release = Event(), Event()
    read_fd, write_fd = os.pipe()
    client = Mock()

    def slow_import(name):
        assert name == "posthog"
        if os.getpid() != parent_pid:
            os.write(write_fd, b"retried SDK import")
        importing.set()
        release.wait()  # The parent can release its import; the child cannot.
        return SimpleNamespace(Posthog=Mock(return_value=client))

    monkeypatch.setattr("mobilerun.telemetry.tracker.import_module", slow_import)
    tracker = Telemetry()
    pid = None
    try:
        tracker.capture("parent")
        assert importing.wait(2), "parent did not reach fake SDK import"
        tracker.capture("pending")
        pid = os.fork()
        if pid == 0:
            if tracker._pending:
                os._exit(1)
            tracker.capture("inherited")
            tracker.flush(1)
            new_tracker = Telemetry()
            new_tracker.capture("new")
            new_tracker.flush(1)
            os.write(write_fd, b"done")
            os._exit(0)
        ready, _, _ = select.select([read_fd], [], [], 3)
        assert ready, "child did not finish its telemetry calls"
        assert os.read(read_fd, 64) == b"done"
        _, status = os.waitpid(pid, 0)
        pid = None
        assert os.waitstatus_to_exitcode(status) == 0
    finally:
        if pid:
            os.kill(pid, signal.SIGKILL)
            os.waitpid(pid, 0)
        release.set()
        tracker.flush(2)
        os.close(read_fd)
        os.close(write_fd)
    assert [call.args for call in client.capture.call_args_list] == [
        ("parent",),
        ("pending",),
    ]


def test_capture_buffers_while_another_thread_initializes(monkeypatch):
    from mobilerun.telemetry import Telemetry

    monkeypatch.delenv("DO_NOT_TRACK", raising=False)
    started, release, returned = Event(), Event(), Event()
    client = Mock()

    def initialize(*args, **kwargs):
        started.set()
        release.wait(5)
        return client

    monkeypatch.setitem(sys.modules, "posthog", SimpleNamespace(Posthog=initialize))
    tracker = Telemetry()
    first = Thread(target=tracker.capture, args=("first",), daemon=True)

    def burst():
        for number in range(1, 17):
            tracker.capture(str(number))
        returned.set()

    second = Thread(target=burst, daemon=True)
    first.start()
    try:
        assert started.wait(1)
        second.start()
        assert returned.wait(0.5)
    finally:
        release.set()
        first.join(1)
        if second.ident is not None:
            second.join(1)
        tracker.flush(2)

    assert [call.args[0] for call in client.capture.call_args_list] == [
        "first",
        *map(str, range(1, 16)),
    ]


def test_capture_during_handoff_preserves_order_and_snapshot(monkeypatch):
    from mobilerun.telemetry import Telemetry

    monkeypatch.delenv("DO_NOT_TRACK", raising=False)
    client = Mock()
    factory = Mock(return_value=client)
    monkeypatch.setitem(sys.modules, "posthog", SimpleNamespace(Posthog=factory))
    started, release = Event(), Event()

    def hold(*args, **kwargs):
        started.set()
        release.wait(3)

    client.capture.side_effect = hold
    tracker = Telemetry()
    tracker.capture("first")
    try:
        assert started.wait(2)
        tools = ["tap"]
        tracker.capture("second", {"tools": tools})
        tools.append("later")
        tracker.flush(0)
        assert client.capture.call_count == 1
    finally:
        release.set()
        tracker.flush(2)
    factory.assert_called_once()
    first, second = client.capture.call_args_list
    assert first.args == ("first",)
    assert second.args == ("second",)
    assert second.kwargs["properties"]["tools"] == ["tap"]


def test_opt_out_during_handoff_discards_pending_events(monkeypatch):
    from mobilerun.telemetry import Telemetry

    monkeypatch.delenv("DO_NOT_TRACK", raising=False)
    client = Mock()
    monkeypatch.setitem(
        sys.modules, "posthog", SimpleNamespace(Posthog=Mock(return_value=client))
    )
    tracker = Telemetry()

    def opt_out(event, **kwargs):
        if event == "first":
            tracker.capture("pending")
            monkeypatch.setenv("DO_NOT_TRACK", "1")

    client.capture.side_effect = opt_out
    tracker.capture("first")
    assert tracker._ready.wait(2)
    assert [call.args for call in client.capture.call_args_list] == [("first",)]


@pytest.mark.parametrize("failure", ["opt_out", "init_error"])
def test_failed_startup_discards_pending_events(monkeypatch, failure):
    from mobilerun.telemetry import Telemetry

    monkeypatch.delenv("DO_NOT_TRACK", raising=False)
    client = Mock()
    started, release = Event(), Event()

    def initialize(*args, **kwargs):
        started.set()
        release.wait(3)
        if failure == "init_error":
            raise RuntimeError
        return client

    sdk = SimpleNamespace(Posthog=initialize)
    monkeypatch.setitem(sys.modules, "posthog", sdk)
    tracker = Telemetry()
    tracker.capture("first")
    try:
        assert started.wait(2)
        tracker.capture("pending")
        if failure == "opt_out":
            monkeypatch.setenv("DO_NOT_TRACK", "1")
            tracker.flush(0)
            monkeypatch.delenv("DO_NOT_TRACK")
    finally:
        release.set()
        tracker.flush(2)
    sdk.Posthog = Mock(return_value=client)
    tracker.capture("retry")
    tracker.flush(2)
    assert [call.args for call in client.capture.call_args_list] == [("retry",)]


def test_exit_bounds_blocked_initialization():
    import subprocess

    result = subprocess.run(
        [
            sys.executable,
            "-c",
            """
import os
from threading import Event
from mobilerun.telemetry import tracker

os.environ.pop("DO_NOT_TRACK", None)
os.environ["MOBILERUN_TELEMETRY_EXIT_TIMEOUT"] = "0.1"
started = Event()
def block(name):
    started.set()
    Event().wait()
tracker.import_module = block
tracker.capture("first")
assert started.wait(2)
tracker.capture("pending")
""",
        ],
        capture_output=True,
        text=True,
        timeout=5,
    )
    assert result.returncode == 0, result.stderr


def test_first_capture_returns_while_identity_file_is_blocked(monkeypatch, tmp_path):
    from mobilerun.telemetry import Telemetry

    monkeypatch.delenv("DO_NOT_TRACK", raising=False)
    monkeypatch.setenv("MOBILERUN_USER_CONFIG_DIR", str(tmp_path))
    client = Mock()
    monkeypatch.setitem(
        sys.modules, "posthog", SimpleNamespace(Posthog=Mock(return_value=client))
    )
    reading, release, returned = Event(), Event(), Event()
    original = Path.read_text

    def read_text(path, *args, **kwargs):
        if path == tmp_path / "user_id":
            reading.set()
            release.wait(5)
        return original(path, *args, **kwargs)

    monkeypatch.setattr(Path, "read_text", read_text)
    tracker = Telemetry()
    caller = Thread(target=lambda: (tracker.capture("first"), returned.set()))
    caller.start()
    try:
        assert reading.wait(2)
        assert returned.wait(0.5), "first capture blocked on the identity file"
    finally:
        release.set()
        caller.join(2)
        tracker.flush(2)
    assert client.capture.call_args.args == ("first",)


def test_telemetry_destination_uses_shared_settings(monkeypatch, tmp_path):
    from mobilerun.telemetry import Telemetry

    monkeypatch.delenv("DO_NOT_TRACK", raising=False)
    monkeypatch.setenv("MOBILERUN_POSTHOG_HOST", "https://example.invalid")
    monkeypatch.setenv("MOBILERUN_POSTHOG_PROJECT_API_KEY", "custom-key")
    monkeypatch.setenv("MOBILERUN_USER_CONFIG_DIR", str(tmp_path))
    factory = Mock()
    monkeypatch.setitem(sys.modules, "posthog", SimpleNamespace(Posthog=factory))
    telemetry = Telemetry()
    telemetry.capture("event")
    telemetry.flush(2)

    assert factory.call_args.kwargs["host"] == "https://example.invalid"
    assert factory.call_args.args[0] == "custom-key"
