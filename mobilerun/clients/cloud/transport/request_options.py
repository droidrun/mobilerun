"""Shared keyword options for cloud SDK requests."""

from collections.abc import Mapping
from typing import TypedDict

import httpx
from mobilerun_core.domains.cloud import NotGiven, Omit

RequestOptions = TypedDict(
    "RequestOptions",
    {
        "extra_headers": Mapping[str, str | Omit] | None,
        "extra_query": Mapping[str, object] | None,
        "extra_body": object,
        "timeout": float | httpx.Timeout | None | NotGiven,
    },
    total=False,
)
