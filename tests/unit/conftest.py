"""Offline safety for unit tests."""

import socket

import pytest


@pytest.fixture(autouse=True)
def block_unit_network(monkeypatch, request):
    """Prevent accidental network access unless smoke tests are enabled."""
    if request.config.getoption("--smoke"):
        return

    original_connect = socket.socket.connect
    original_connect_ex = socket.socket.connect_ex
    original_sendto = socket.socket.sendto
    original_sendmsg = getattr(socket.socket, "sendmsg", None)

    def connect(sock, address):
        if sock.family in (socket.AF_INET, socket.AF_INET6):
            raise RuntimeError("unit test network access is blocked")
        return original_connect(sock, address)

    def connect_ex(sock, address):
        if sock.family in (socket.AF_INET, socket.AF_INET6):
            raise RuntimeError("unit test network access is blocked")
        return original_connect_ex(sock, address)

    def blocked_dns(*args, **kwargs):
        raise RuntimeError("unit test network access is blocked")

    def sendto(sock, *args):
        if sock.family in (socket.AF_INET, socket.AF_INET6):
            raise RuntimeError("unit test network access is blocked")
        return original_sendto(sock, *args)

    def sendmsg(sock, *args):
        if sock.family in (socket.AF_INET, socket.AF_INET6):
            raise RuntimeError("unit test network access is blocked")
        assert original_sendmsg is not None
        return original_sendmsg(sock, *args)

    monkeypatch.setattr(socket.socket, "connect", connect)
    monkeypatch.setattr(socket.socket, "connect_ex", connect_ex)
    monkeypatch.setattr(socket.socket, "sendto", sendto)
    if original_sendmsg is not None:
        monkeypatch.setattr(socket.socket, "sendmsg", sendmsg)
    for name in ("getaddrinfo", "gethostbyname", "gethostbyname_ex", "gethostbyaddr"):
        monkeypatch.setattr(socket, name, blocked_dns)
