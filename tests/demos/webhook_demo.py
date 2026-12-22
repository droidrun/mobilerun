"""Create, inspect, ping and delete a webhook endpoint.

Run: python -m tests.demos.webhook_demo
Needs: Mobilerun login and a webhook.site URL created by you.
Cost: webhook operations are free. Creates and deletes a Mobilerun endpoint;
the webhook.site receiver is yours and is not deleted by this script.
"""

from mobilerun_core import Mobilerun

# --- Change these ---
WEBHOOK_URL = "https://webhook.site/replace-with-your-receiver-id"
EVENT_TYPES = []  # Empty means all events; use service event names to filter.
CONFIRM_CREATE_AND_DELETE = False

# 1. Confirm this script may create and delete its own endpoint.
if not CONFIRM_CREATE_AND_DELETE:
    print("Set CONFIRM_CREATE_AND_DELETE = True to register and delete the endpoint.")
else:
    with Mobilerun() as run:
        # 2. Register a webhook. The one-time signing secret is never printed.
        registration = run.webhooks.create(url=WEBHOOK_URL, event_types=EVENT_TYPES)
        endpoint_id = registration.endpoint.id
        try:
            # 3. List and retrieve the endpoint by ID.
            endpoints = run.webhooks.list()
            print(f"Webhooks: {len(endpoints)}")
            endpoint = run.webhooks.connect(endpoint_id)
            print(f"Endpoint state: {endpoint.state}; events: {endpoint.event_types}")

            # 4. Send a signed test event to the receiver.
            delivered, status = run.webhooks.ping(endpoint_id)
            print(f"Ping delivered: {delivered}; HTTP status: {status}")
        finally:
            # 5. Delete only the endpoint this script created.
            run.webhooks.delete(endpoint_id)
            print("Deleted created endpoint")
