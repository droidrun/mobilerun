import importlib.util
import subprocess
import sys

import httpx


def test_github_release_client_has_own_module():
    assert importlib.util.find_spec("mobilerun.clients.github") is not None


def test_github_release_client_does_not_import_http_transport_until_called():
    subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys; import mobilerun.clients.github; "
            "assert not {'httpx', 'requests'}.intersection(sys.modules)",
        ],
        check=True,
    )


def test_release_version_strips_prefix(monkeypatch):
    from mobilerun.clients.github import get_latest_sdk_version

    def get(url, **kwargs):
        return httpx.Response(
            200, json={"tag_name": "v1.2.3"}, request=httpx.Request("GET", url)
        )

    monkeypatch.setattr(httpx, "get", get)
    assert get_latest_sdk_version() == "1.2.3"


def test_release_version_handles_request_errors(monkeypatch):
    from mobilerun.clients.github import get_latest_sdk_version

    def fail(*args, **kwargs):
        raise httpx.ConnectError("offline")

    monkeypatch.setattr(httpx, "get", fail)
    assert get_latest_sdk_version() is None
