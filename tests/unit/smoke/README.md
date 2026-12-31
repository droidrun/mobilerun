# Real-world smoke tests

Opt in with `pytest --smoke tests/unit/smoke`; normal `pytest` skips this directory.
Start with `pytest --smoke tests/unit/smoke/test_00_requirements.py -s` for a value-free requirements table.
Use `-m smoke_device` for a local emulator (no service cost) or `-m smoke_cloud` for cloud operations. Running the whole directory can create billable resources and run paid cloud tasks. This directory has no `smoke_llm` cases and does not call a local model. Select individual tests only after reviewing their source and prerequisites.

Install `.[dev]` in `.venv`. Set
`MOBILERUN_SMOKE_SERIAL` (default `emulator-5554`),
`MOBILERUN_SMOKE_CLOUD_DEVICE_ID` (defaults to the harness's fixed test phone ID)
as needed. Source
`~/.agent-env` for `MOBILERUN_API_KEY`. Set `MOBILERUN_CLOUD_BASE_URL` when
targeting a non-default cloud environment. The emulator must be online with
Mobilerun Portal installed for Portal-dependent cases; the borrowed cloud
phone must be ready. For the cloud-device creation cases that request it, set
`MOBILERUN_SMOKE_CONNECT_PROXY_ID` to an existing active Connect proxy.

The test harness redirects HOME and the config directory before importing application code. The `real_env` fixture restores saved environment values in memory for individual smoke tests. Tests can change device UI and end on the home screen.

The requirements table also checks `MOBILERUN_SMOKE_LLM_PROVIDER`, which defaults
to the legacy `openai_oauth`. For `_oauth` providers it checks a slot in a
private temporary copy of `credentials/auth-profiles.json`; it never writes the
original. For other providers it checks `<PROVIDER>_API_KEY` in the environment.
This is a presence check, not a model call or a check of the add-on's credential
store. `mobilerun-agents` 0.2.2 does not support `openai_oauth`; its OpenRouter
browser sign-in saves an API key in a different store. The requirements test
can fail on missing LLM credentials even when the add-on is configured.

Device tests use `LocalDevices`, `CloudDevices` and `Device`. The CLI
tests use explicit commands such as `mobilerun device cloud status` and
`mobilerun device screen screenshot`; the generic device action catalogue is gone.

`test_cloud_devices.py::test_cloud_info_and_wait_ready` and
`test_cloud_devices.py::test_cloud_rejects_local_secrets` do not create a phone or run a task; check your account pricing before running cloud operations.
`test_cloud_devices.py::test_paid_cloud_create_lifecycle` creates a billable
phone and resets it; `test_auto_create_and_terminate` also creates a billable
minute phone. Collect only until explicitly approved. The typed-output
task smoke uses `CloudAgentOperator(client=..., on_task_started=...)` and checks
trajectory and screenshot reads by task ID after `do`. The `do`/`expect`
pair submits two paid tasks. The timeout and cancellation cases each submit
one paid task and check that it stopped. All use the borrowed phone, return
its UI to Home, and close the connection without terminating it.

## Cloud resources and vaults

- `test_paid_resources.py` has no-cost client and CLI validation checks and a
  read-only unsupported-country capacity check. The latter skips if the server
  accepts `ZZ`. These checks need `MOBILERUN_API_KEY` but create nothing.
- The four `test_paid_*` cases each create at most one resource: a default-plan
  mailbox (may rent), an included-only phone number (skips if included capacity
  is unavailable; never falls back to rent), a German residential proxy (may
  charge), and a default-plan CLI mailbox (may rent). No SMS or device is created.
  Deselect these paid cases with `-k 'not test_paid_'`; other smoke files
  may still contain paid cases, so select this file explicitly for free checks.
- The purchase tests capture and print each returned resource ID before checkout
  or readiness handling, also storing it as a pytest property. Fixture teardown
  releases each captured ID, including pending checkout, and tolerates a 404.
  CLI checkout does not open a browser; it times out after 30 seconds if payment
  is needed. A lost create response or interrupted process can still leave an
  unconfirmed resource: inspect the account and do not release borrowed IDs.
  Cancellation may take effect at period end and charges are not exposed here.
- Read-only inventory, capacity, and borrowed-resource tests do not purchase
  resources. Mailbox message reads need no phone. Cloud vault CRUD manages a
  uniquely named test credential and deletes it in `finally`. The shared
  `ai.mobilerun.smoke.test` vault package is retained (created if missing).
- The minute-phone, number readiness with proxy switch, and create-with-proxy cases
  create disposable minute phones. They pass a borrowed Connect proxy value to
  the SDK. The fixture terminates the created ID even if readiness fails. No case purchases or
  releases a Connect proxy in these three cases. The optional German-proxy
  switch requires a different active residential proxy; the create-with-proxy case
  skips when no active German residential proxy is available.
- Number rental (and SMS when enabled) and mailbox rental are paid. The number
  readiness case releases the rented number after polling for activation.
  Provider cancellation can take effect at period end.
- The local proxy case skips an already configured emulator and clears only
  its own test setting. Local credential tests type a test value on the borrowed
  emulator using dictionary, file and environment providers and check that the
  value is absent from logs.

## Webhook CLI

`test_webhook_cli_lifecycle` needs a valid `MOBILERUN_API_KEY` and access to
`webhook.site`. It creates a temporary receiver, registers and lists a new
endpoint, and checks that the receiver captured the test POST sent by `ping`.
Cleanup deletes both resources created by
the test. Endpoint registration does not purchase resources. Review the cloud
operation before running:

```sh
source ~/.agent-env; .venv/bin/pytest --smoke tests/unit/smoke/test_webhook_cli.py -v -s
```

## Cleanup

Review each test’s cleanup before running. After an interruption or cleanup
failure, inspect recorded resource IDs and the create request key if
reported. Verify ownership in the target account
before releasing anything. A lost create response can leave ownership
unconfirmed; never delete based on a name alone. Resources supplied by ID are
borrowed, not released. Never assume an interrupted run cleaned up.
