"""Identify credential resources without reading their values."""

import inspect
from typing import Any, cast

from mobilerun_core import Credentials
from mobilerun_core.domains import (
    Credential,
    DictCredentials,
    FileCredentials,
    interface_of,
)


def resource_owner(resource: object) -> object:
    """Resolve Functions bindings and bound methods to their resource."""
    item = inspect.unwrap(cast(Any, resource))
    if inspect.ismethod(item):
        return inspect.unwrap(cast(Any, item.__self__))
    return item


def is_credential(resource: object) -> bool:
    """Recognize Core credential handles, collections and their bound methods without I/O."""
    item = resource_owner(resource)
    if isinstance(item, (Credentials, DictCredentials, FileCredentials)):
        return True
    try:
        return interface_of(item).cls is Credential
    except TypeError:
        return False
