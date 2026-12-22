"""Shared terminal QR rendering."""

from __future__ import annotations

import shutil
import sys
from io import StringIO


def print_qr(data: str) -> bool:
    """Print a compact QR with its quiet zone to terminal stderr."""
    try:
        if not sys.stderr.isatty():
            return False
        import segno

        output = StringIO()
        segno.make_qr(data).terminal(out=output, compact=True)
        lines = output.getvalue().splitlines()
        if max(map(len, lines)) > shutil.get_terminal_size().columns:
            return False
        for line in lines:
            # Compact output uses full blocks for light modules and spaces
            # for dark ones. Pin both colours independently of the theme.
            sys.stderr.write(f"\x1b[97;40m{line}\x1b[0m\n")
    except Exception:
        return False
    return True
