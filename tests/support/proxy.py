"""Fake ADB shell for framework proxy tests (no device or sockets)."""

import shlex


class FakeProxyShell:
    serial = "fake-adb"

    def __init__(self) -> None:
        self.setting = ":0"
        self.writes: list[str] = []

    async def get_state(self) -> str:
        return "device"

    async def shell(self, command: str) -> str:
        args = shlex.split(command)
        if args == ["settings", "get", "global", "http_proxy"]:
            return self.setting
        if args[:4] == ["settings", "put", "global", "http_proxy"] and len(args) == 5:
            self.setting = args[4]
            self.writes.append(self.setting)
            return ""
        raise AssertionError("Unexpected ADB command")
