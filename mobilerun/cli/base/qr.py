"""Shared terminal QR rendering."""

from __future__ import annotations

import os
import sys
from io import StringIO

import click


def print_qr(data: str) -> bool:
    """Print a compact QR with its quiet zone to terminal stderr."""
    try:
        if not sys.stderr.isatty():
            return False
        import segno

        output = StringIO()
        segno.make_qr(data).terminal(out=output, compact=True)
        lines = output.getvalue().splitlines()
        if max(map(len, lines)) > os.get_terminal_size(sys.stderr.fileno()).columns:
            return False
        # Pin both colours so light blocks and dark spaces work on either theme.
        text = "\n".join(f"\x1b[97;40m{line}\x1b[0m" for line in lines)
        text.encode(sys.stderr.encoding)
        click.echo(text, err=True, color=True)
    except Exception:
        return False
    return True
