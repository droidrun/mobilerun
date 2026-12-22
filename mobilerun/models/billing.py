"""Billing metadata for CLI commands."""

from dataclasses import dataclass
from typing import Literal, TypeAlias

PhonePlan: TypeAlias = Literal["auto", "subscription", "minute"]


@dataclass(frozen=True)
class Billing:
    charges: str
    plans: tuple[str, ...] = ()
    checkout: bool = False
