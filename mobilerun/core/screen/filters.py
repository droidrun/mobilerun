"""Concise and detailed presentation pruning, independent of tap safety."""

from collections.abc import Sequence

from mobilerun_core import Element

from mobilerun.config.settings import get_settings
from mobilerun.utils.screen.labels import element_label

_IOS_LAYOUT = {
    "Window",
    "Window (Main)",
    "ScrollView",
    "CollectionView",
    "Table",
    "Toolbar",
    "TabBar",
    "StatusBar",
    "PageIndicator",
}
_IOS_ACTIONABLE = {
    "Icon",
    "Button",
    "SearchField",
    "TextField",
    "SecureTextField",
    "TextView",
    "Cell",
    "StaticText",
    "Image",
    "Switch",
}


def legacy_elements(elements: Sequence[Element]) -> list[Element]:
    """Skip layout noise and duplicates, then prioritize labeled controls."""
    seen: set[tuple[str | None, str, tuple[int, ...]]] = set()
    kept: list[Element] = []
    for node in elements:
        if node.bounds is None or node.class_name in _IOS_LAYOUT:
            continue
        left, top, right, bottom = node.bounds
        if right <= left or bottom <= top:
            continue
        label = element_label(node, legacy_ios=True)
        if node.class_name == "Other" and not (label or node.value):
            continue
        signature = (node.class_name, label, tuple(map(int, node.bounds)))
        if signature not in seen:
            seen.add(signature)
            kept.append(node)
    return sorted(
        kept,
        key=lambda node: not (
            node.class_name in _IOS_ACTIONABLE and element_label(node, legacy_ios=True)
        ),
    )


def filter_elements(
    elements: Sequence[Element],
    input_size: tuple[int, int] | None,
    *,
    concise: bool,
) -> list[Element]:
    """Retain the original preorder and native identity after prompt pruning."""
    kept: set[tuple[int, ...]] = set()
    if concise:
        minimum = get_settings().MOBILERUN_SCREEN_CONCISE_MIN_ELEMENT_SIZE
        # ConciseFilter pruned an entire branch when its parent failed.
        for element in elements:
            if element.parent_id is not None and element.parent_id not in kept:
                continue
            if element.bounds is not None:
                left, top, right, bottom = element.bounds
                intersects = (
                    right > 0
                    and bottom > 0
                    and (
                        input_size is None
                        or (left < input_size[0] and top < input_size[1])
                    )
                )
                if intersects and right - left > minimum and bottom - top > minimum:
                    kept.add(element.node_id)
    else:
        minimum_visibility = get_settings().MOBILERUN_SCREEN_DETAILED_MIN_VISIBILITY
        # DetailedFilter kept parents of retained children, except Gboard branches.
        keyboard: set[tuple[int, ...]] = set()
        for element in elements:
            if element.parent_id in keyboard or (element.resource_id or "").startswith(
                "com.google.android.inputmethod.latin:id/"
            ):
                keyboard.add(element.node_id)
        for element in reversed(elements):
            if element.node_id in keyboard:
                continue
            if any(child in kept for child in element.child_ids) or _visible(
                element, input_size, minimum_visibility
            ):
                kept.add(element.node_id)
    return [element for element in elements if element.node_id in kept]


def _visible(
    element: Element, input_size: tuple[int, int] | None, minimum_visibility: float
) -> bool:
    """Port DetailedFilter's 10% visibility rule without guessing a viewport."""
    if element.bounds is None:
        return False
    left, top, right, bottom = element.bounds
    if right <= left or bottom <= top:
        return False
    if input_size is None:
        return True
    width, height = input_size
    if left <= 0 and top <= 0 and right >= width and bottom >= height:
        return True
    area = (right - left) * (bottom - top)
    visible = max(0, min(right, width) - max(left, 0)) * max(
        0, min(bottom, height) - max(top, 0)
    )
    return visible / area >= minimum_visibility
