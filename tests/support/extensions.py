"""Assertions for tools and public metadata of a standalone extension."""

import json
from dataclasses import asdict

from mobilerun.core.extensions import Extension, compile_tools
from mobilerun.models.cloud_task import CloudTaskInputs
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
    task_inputs = await extension.cloud_task_inputs()
    assert isinstance(task_inputs, CloudTaskInputs)
    reference_data = asdict(task_inputs)
    assert set(reference_data) == {
        "credential_references"
    }, "G: cloud task inputs must contain references only"
    assert all(
        set(reference) == {"package", "name"}
        for reference in reference_data["credential_references"]
    ), "G: cloud credential references must not contain values"
    json.dumps(reference_data, allow_nan=False)
