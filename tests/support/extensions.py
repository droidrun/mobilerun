"""Assertions for tools and public metadata of a standalone extension."""

import json
from dataclasses import asdict

from mobilerun_core.domains import interface_of, ref

from mobilerun.core.extensions import Extension, compile_tools
from mobilerun.models.context import ContextItem


async def check_extension_contract(extension: Extension) -> None:
    """Check published schemas and context without invoking tools or closing resources."""
    for tool in compile_tools([extension], expand_atomics=False):
        assert tool.name.startswith(f"{extension.name}.")
        json.dumps(tool.input_schema, allow_nan=False)
        json.dumps(tool.output_schema, allow_nan=False)
    for item in await extension.context():
        assert isinstance(item, ContextItem)
        assert item.source == extension.name
        json.dumps(dict(item.data), allow_nan=False)
    for resource in await extension.cloud_task_resources():
        reference = ref(resource)
        assert (reference.kind, set(vars(reference))) == (
            interface_of(resource).kind,
            {"kind", "id"},
        ), "G: a cloud task resource contributes only its kind and id"
        json.dumps(asdict(reference), allow_nan=False)
