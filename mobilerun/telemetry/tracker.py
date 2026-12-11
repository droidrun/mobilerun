"""Best-effort, lazy PostHog event capture."""

from __future__ import annotations

import atexit
import os
import stat
import sys
from collections.abc import Callable, Mapping
from functools import lru_cache, partial
from importlib import import_module
from pathlib import Path
from threading import Event, Lock, Thread
from time import monotonic
from typing import TYPE_CHECKING, Any, ClassVar
from uuid import UUID, uuid4
from weakref import WeakSet

from filelock import FileLock

from mobilerun.config.loader import ConfigLoader
from mobilerun.config.settings import Settings, get_settings
from mobilerun.models.context import JSONValue

if TYPE_CHECKING:
    from posthog import Posthog


class Telemetry:
    """Queue anonymous events without affecting the caller on failure."""

    _run_id: ClassVar[str] = str(uuid4())
    _trackers: ClassVar[WeakSet[Telemetry]] = WeakSet()
    _disabled_after_fork: ClassVar[bool] = False

    def __init__(self) -> None:
        self._client: Posthog | None = None
        self._identity = ""
        self._lock = Lock()
        self._ready = Event()
        self._ready.set()
        self._cancel_initialization = False
        self._trackers.add(self)

    @classmethod
    def _disabled(cls) -> bool:
        return (
            cls._disabled_after_fork
            or Settings.parse_do_not_track(os.environ.get("DO_NOT_TRACK", ""))
            or any(
                (value := os.environ.get(name)) is not None
                and value.strip().lower() not in {"true", "1", "yes", "y"}
                for name in (
                    "MOBILERUN_TELEMETRY_ENABLED",
                    "DROIDRUN_TELEMETRY_ENABLED",
                )
            )
            or cls._config_disabled()
        )

    @classmethod
    def _config_disabled(cls) -> bool:
        try:
            path, _ = ConfigLoader.resolve_path()
            metadata = path.stat()
            if not stat.S_ISREG(metadata.st_mode):
                return False
            return cls._read_config_disabled(
                path,
                metadata.st_mtime_ns,
                metadata.st_ctime_ns,
                metadata.st_size,
                metadata.st_ino,
            )
        except Exception:
            return False

    @staticmethod
    @lru_cache(maxsize=16)
    def _read_config_disabled(
        path: Path, mtime: int, ctime: int, size: int, inode: int
    ) -> bool:
        # Read errors may be transient: let them reach the uncached caller.
        text = path.read_text(encoding="utf-8")
        try:
            data = ConfigLoader.parse_yaml(text)
            telemetry = data.get("telemetry") if isinstance(data, dict) else None
            return isinstance(telemetry, dict) and telemetry.get("enabled") is False
        except Exception:
            return False

    def capture(
        self,
        event: str,
        properties: Mapping[str, JSONValue] | None = None,
    ) -> None:
        """Queue an event with JSON-serializable properties, unless disabled."""
        try:
            if self._disabled():
                self._discard()
                return
            if not self._lock.acquire(blocking=False):
                return
            try:
                if not self._ready.is_set():
                    return
                payload = {"run_id": self._run_id, **(properties or {})}
                client = self._client
                identity = self._identity
                if client is None:
                    self._cancel_initialization = False
                    self._ready.clear()
            finally:
                self._lock.release()
            if client is None:
                try:
                    Thread(
                        target=self._initialize, args=(event, payload), daemon=True
                    ).start()
                except Exception:
                    self._ready.set()
            elif not self._disabled():
                client.capture(event, distinct_id=identity, properties=payload)
        except Exception:
            return

    def _initialize(self, event: str, payload: dict[str, JSONValue]) -> None:
        try:
            if self._disabled():
                return
            posthog = import_module("posthog")
            if self._disabled():
                return
            settings = get_settings()
            client = posthog.Posthog(
                settings.MOBILERUN_POSTHOG_PROJECT_API_KEY,
                host=settings.MOBILERUN_POSTHOG_HOST,
                send=False,
                flush_interval=settings.MOBILERUN_TELEMETRY_FLUSH_INTERVAL,
                timeout=settings.MOBILERUN_TELEMETRY_REQUEST_TIMEOUT,
                max_retries=0,
            )
            path = settings.MOBILERUN_USER_CONFIG_DIR / "user_id"
            path.parent.mkdir(parents=True, exist_ok=True)
            with FileLock(str(path) + ".lock", timeout=0):
                try:
                    identity = str(UUID(path.read_text().strip()))
                except (FileNotFoundError, ValueError):
                    try:
                        legacy_path = Path.home() / ".droidrun" / "user_id"
                        identity = str(UUID(legacy_path.read_text().strip()))
                    except (OSError, ValueError):
                        identity = str(uuid4())
                    path.write_text(identity)

            with self._lock:
                if self._cancel_initialization or self._disabled():
                    return
                self._identity = identity
                self._client = client
            # With send=False the SDK builds its daemon consumer without starting it
            # or registering an unbounded atexit join. Guard uploads before starting it.
            client.send = True
            for consumer in client.consumers:
                consumer.request = partial(self._request, client, consumer.request)
                consumer.start()
            if not self._disabled():
                client.capture(event, distinct_id=identity, properties=payload)
        except Exception:
            pass
        finally:
            self._ready.set()

    def _request(
        self, client: Posthog, send: Callable[[list[Any]], None], batch: list[Any]
    ) -> None:
        if self._client is client and not self._disabled():
            send(batch)

    def _discard(self) -> None:
        if not self._lock.acquire(blocking=False):
            return
        try:
            client = self._client
            self._client = None
            self._cancel_initialization = True
        finally:
            self._lock.release()
        if client is not None:
            for consumer in client.consumers or ():
                consumer.pause()

    def flush(self, timeout: float) -> None:
        """Wait at most timeout seconds for queued events to flush."""
        try:
            if self._disabled():
                self._discard()
                return
            deadline = monotonic() + max(0.0, timeout)
            if not self._ready.wait(max(0.0, deadline - monotonic())):
                return
            client = self._client
            if client is not None:
                # The SDK's flush uses Queue.join(), which has no timeout.
                queue = client.queue
                done = queue.all_tasks_done
                if done.acquire(timeout=max(0.0, deadline - monotonic())):
                    try:
                        done.wait_for(
                            lambda: not queue.unfinished_tasks,
                            timeout=max(0.0, deadline - monotonic()),
                        )
                    finally:
                        done.release()
        except Exception:
            pass

    @classmethod
    def _after_fork(cls) -> None:
        cls._run_id = str(uuid4())
        for tracker in list(cls._trackers):
            if not tracker._ready.is_set():
                # The vanished worker may hold a Python import lock. Even a
                # newly constructed tracker in the child must not import PostHog.
                cls._disabled_after_fork = True
            tracker._client = None
            tracker._lock = Lock()
            tracker._ready = Event()
            tracker._ready.set()
            tracker._cancel_initialization = False

        # PostHog shares HTTP pools across clients. Replace the sessions without
        # closing them: close() could acquire a lock held by a vanished thread.
        # Do not import the SDK here if the parent never used it.
        request = sys.modules.get("posthog.request")
        if request is not None and hasattr(request, "_session"):
            state = vars(request)
            options = state.get("_socket_options")
            state["_session"] = state["_build_session"](options)
            if "_capture_session" in state:
                state["_flags_session"] = state["_build_no_retry_session"](options)
                state["_capture_session"] = state["_build_no_retry_session"](options)
            else:  # Older SDKs use the general pool for capture.
                state["_flags_session"] = state["_build_flags_session"](options)

    @classmethod
    def _flush_at_exit(cls) -> None:
        try:
            if cls._disabled():
                for tracker in list(cls._trackers):
                    tracker._discard()
                return
            deadline = monotonic() + get_settings().MOBILERUN_TELEMETRY_EXIT_TIMEOUT
            for tracker in list(cls._trackers):
                tracker.flush(max(0.0, deadline - monotonic()))
        except Exception:
            pass


_default = Telemetry()
capture = _default.capture
flush = _default.flush
atexit.register(Telemetry._flush_at_exit)
if hasattr(os, "register_at_fork"):
    os.register_at_fork(after_in_child=Telemetry._after_fork)
