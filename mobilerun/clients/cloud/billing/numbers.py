"""Informational phone-number country and capacity reads."""

from mobilerun_core import AsyncMobilerun
from mobilerun_sdk.types.number_countries_response import DataItem

from mobilerun.errors import InvalidParameter


async def list_countries(run: AsyncMobilerun) -> list[DataItem]:
    """List available countries for number purchases."""
    return (await run.client.numbers.countries()).data.items


async def included_available(run: AsyncMobilerun, country: str) -> int | None:
    """Read remaining included capacity using the run's borrowed SDK."""
    if not isinstance(country, str):
        raise InvalidParameter("country", "use a string")
    data = (await run.client.numbers.capacity(country=country.strip().upper())).data
    return 0 if data.status == "not_included" else data.remaining
