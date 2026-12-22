"""Validate country codes supplied at the command line."""

import re

import click


def country_code(value: str) -> str:
    """Normalize a two-letter ASCII country code for cloud APIs."""
    code = value.strip()
    if not re.fullmatch(r"[A-Za-z]{2}", code):
        raise click.BadParameter("Expected a two-letter country code, such as DE.")
    return code.upper()
