"""Credential-free account phone number details."""

from dataclasses import dataclass


@dataclass(frozen=True)
class NumberProduct:
    id: str
    phone_number: str | None
    country_code: str | None
    state: str
    label: str | None
    device_id: str | None
