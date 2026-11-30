"""Register local cloud scripts and look up named deployments."""

import inspect
from collections.abc import Callable
from typing import Any, TypeVar, get_type_hints

from pydantic import BaseModel

from ..errors import SandboxDeclarationError
from ..models import FILES_RETURN_ERROR, CloudDeclaration
from .remote import Remote

F = TypeVar("F", bound=Callable[..., Any])


class Cloud:
    """Register local scripts or look up an untyped remote by deployment name."""

    def __call__(
        self,
        name: str,
        schedule: str | None = None,
        device: str | None = None,
        endpoint: bool | None = None,
        webhook: str | None = None,
        *,
        files: dict[str, str] | None = None,
        files_folder: str | None = None,
    ) -> Callable[[F], F]:
        CloudDeclaration(
            name,
            schedule=schedule,
            device=device,
            endpoint=endpoint,
            webhook=webhook,
            files=files,
            files_folder=files_folder,
        ).validate()
        has_files = bool(files)

        def decorate(func: F) -> F:
            from .._runtime import EntryPointError, script

            hints = get_type_hints(func) if has_files else None
            if hints is not None:
                output = hints.get("return")
                if not isinstance(output, type) or not issubclass(output, BaseModel):
                    raise SandboxDeclarationError(FILES_RETURN_ERROR)
            try:
                script(func)
            except EntryPointError as exc:
                raise SandboxDeclarationError(str(exc)) from exc
            if hints is None:
                hints = get_type_hints(func)
            first = next(iter(inspect.signature(func).parameters))
            func.remote = Remote(name, hints[first], hints.get("return"))  # type: ignore[attr-defined]
            return func

        return decorate

    def __getitem__(self, name: str) -> Remote:
        return Remote(name)


cloud = Cloud()
