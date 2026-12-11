"""Atomic owner-only writes for local credential files."""

import os
import sys
import tempfile
import uuid
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import TextIO


@contextmanager
def private_credential_writer(destination: Path) -> Iterator[TextIO]:
    """Replace a credential file only after its private temporary file is complete."""
    missing = []
    parent = destination.parent
    while not parent.exists():
        missing.append(parent)
        parent = parent.parent
    for directory in reversed(missing):
        directory.mkdir(mode=0o700, exist_ok=True)
    if os.name == "nt":
        fd, path = _windows_private_temp(destination.parent)
    else:
        fd, path = tempfile.mkstemp(prefix=".credentials-", dir=destination.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as stream:
            if sys.platform != "win32" and os.name != "nt":
                if hasattr(os, "fchmod"):
                    os.fchmod(stream.fileno(), 0o600)
                else:
                    os.chmod(path, 0o600)
            yield stream
        os.replace(path, destination)
    finally:
        if os.path.exists(path):
            os.unlink(path)


def _windows_private_temp(parent: Path) -> tuple[int, str]:
    """Create a new file with a protected owner-only DACL, never an inherited ACL."""
    if sys.platform != "win32":
        raise NotImplementedError("Private DACLs require Windows")

    import ctypes as c
    import msvcrt
    from ctypes import wintypes as w

    class SecurityAttributes(c.Structure):
        _fields_ = [("length", w.DWORD), ("descriptor", w.LPVOID), ("inherit", w.BOOL)]

    kernel = c.WinDLL("kernel32", use_last_error=True)
    security = c.WinDLL("advapi32", use_last_error=True)
    convert = security.ConvertStringSecurityDescriptorToSecurityDescriptorW
    convert.argtypes = [w.LPCWSTR, w.DWORD, c.POINTER(w.LPVOID), c.POINTER(w.DWORD)]
    convert.restype = w.BOOL
    create = kernel.CreateFileW
    create.argtypes = [
        w.LPCWSTR,
        w.DWORD,
        w.DWORD,
        c.POINTER(SecurityAttributes),
        w.DWORD,
        w.DWORD,
        w.HANDLE,
    ]
    create.restype = w.HANDLE
    volume = kernel.GetVolumeInformationByHandleW
    volume.argtypes = [
        w.HANDLE,
        w.LPWSTR,
        w.DWORD,
        c.POINTER(w.DWORD),
        c.POINTER(w.DWORD),
        c.POINTER(w.DWORD),
        w.LPWSTR,
        w.DWORD,
    ]
    volume.restype = w.BOOL
    descriptor = w.LPVOID()
    path = str(parent / f".credentials-{uuid.uuid4().hex}")
    # P = protected (no inherited ACEs); FA = full access; OW = owner rights.
    if not convert("D:P(A;;FA;;;OW)", 1, c.byref(descriptor), None):
        raise c.WinError(c.get_last_error())
    try:
        attributes = SecurityAttributes(c.sizeof(SecurityAttributes), descriptor, False)
        # GENERIC_READ | GENERIC_WRITE, no sharing, CREATE_NEW, FILE_ATTRIBUTE_NORMAL.
        handle = create(path, 0xC0000000, 0, c.byref(attributes), 1, 0x80, None)
        if handle == w.HANDLE(-1).value:
            raise c.WinError(c.get_last_error())
    finally:
        kernel.LocalFree(descriptor)
    try:
        flags = w.DWORD()
        if not volume(handle, None, 0, None, None, c.byref(flags), None, 0):
            raise c.WinError(c.get_last_error())
        if not flags.value & 0x8:  # FILE_PERSISTENT_ACLS (e.g. not FAT/exFAT)
            raise PermissionError(
                "Credentials require a volume supporting private DACLs"
            )
        return msvcrt.open_osfhandle(handle, os.O_WRONLY | os.O_BINARY), path
    except BaseException:
        kernel.CloseHandle(w.HANDLE(handle))
        os.unlink(path)
        raise
