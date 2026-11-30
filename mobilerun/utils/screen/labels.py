"""Label selection shared by XCTest pruning and prompt projection."""

from mobilerun_core import Element


def element_label(node: Element, *, legacy_ios: bool) -> str:
    """Choose a prompt label using the presentation rules for the native tree."""
    if legacy_ios:
        return (
            node.label
            or node.content_description
            or node.resource_id
            or node.placeholder
            or ""
        )
    return (
        node.text
        or node.content_description
        or node.label
        or node.resource_id
        or node.placeholder
        or node.class_name
        or ""
    )
