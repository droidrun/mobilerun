"""Focus the native Android Settings search field for demos."""

from mobilerun_core import AsyncDevice, Element


def search_input(elements: tuple[Element, ...]) -> Element | None:
    """Find the native Settings search input when it is already open."""
    return next(
        (
            item
            for item in elements
            if (item.class_name or "").split(".")[-1] == "EditText"
        ),
        None,
    )


async def focus_settings_search(device: AsyncDevice) -> None:
    """Open Settings search if needed, then clear it and focus its input."""
    elements = (await device.observe()).elements or ()
    edit = search_input(elements)
    if edit is None:
        search = next(
            (
                item
                for item in elements
                if any(
                    "search" in (value or "").lower()
                    for value in (item.text, item.content_description, item.resource_id)
                )
            ),
            None,
        )
        if search is None:
            raise RuntimeError("Settings search entry not found")
        await device.tap_element(search)
        await device.wait(1)
        elements = (await device.observe()).elements or ()
        edit = search_input(elements)
    if edit is None:
        raise RuntimeError("Settings search input not found")
    clear = next(
        (item for item in elements if "clear" in (item.resource_id or "").lower()),
        None,
    )
    if clear is not None:
        await device.tap_element(clear)
        edit = search_input((await device.observe()).elements or ())
    if edit is None:
        raise RuntimeError("Settings search input not found")
    await device.tap_element(edit)
