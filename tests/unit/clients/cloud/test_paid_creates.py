"""Paid creates must send exactly one request and preserve SDK errors."""

import asyncio
import json

import httpx
import pytest
from mobilerun_core import AsyncMobilerun as CoreRun
from mobilerun_sdk import APIStatusError
from mobilerun_sdk import AsyncMobilerun as SDK


@pytest.mark.parametrize("family", ["mailbox", "number", "proxy", "phone"])
@pytest.mark.parametrize("status", [422, 503])
def test_core_create_sends_one_request_and_preserves_sdk_error(family, status):
    requests = []

    def respond(request):
        requests.append(request)
        return httpx.Response(status, json={"message": "server rejected create"})

    async def scenario():
        async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as http:
            sdk = SDK(api_key="fake", base_url="https://paid.test", http_client=http)
            async with CoreRun(client=sdk) as run:
                with pytest.raises(APIStatusError) as caught:
                    if family == "mailbox":
                        await run.mailboxes.create(billing_preference="included_only")
                    elif family == "number":
                        await run.phone_numbers.create(
                            country="US", billing_preference="included_only"
                        )
                    elif family == "proxy":
                        await run.proxies.create(
                            country="US", type="dedicated_residential"
                        )
                    else:
                        await run.devices.create_cloud(
                            billing="minute", proxy={"connect": {"id": "px"}}
                        )
                assert caught.value.status_code == status

    asyncio.run(scenario())
    assert len(requests) == 1
    assert requests[0].method == "POST"
    if family in {"number", "mailbox"}:
        assert json.loads(requests[0].content)["billingPreference"] == "included_only"
