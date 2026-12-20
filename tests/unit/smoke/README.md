# Real-world smoke tests

Opt in with `pytest --smoke tests/unit/smoke`; normal `pytest` skips this directory.
Start with `pytest --smoke tests/unit/smoke/test_00_requirements.py -s` for a value-free requirements table.
Use `-m smoke_device` for a local emulator (no service cost), `-m smoke_cloud` for cloud operations, or `-m smoke_llm` for local LLM calls. Cloud operations and tasks may incur charges; local LLM calls may consume provider tokens. Running all smoke tests invokes both. Select individual tests only after reviewing their source and prerequisites.

Install `.[dev]` in `.venv`. Set
`MOBILERUN_SMOKE_SERIAL` (default `emulator-5554`),
`MOBILERUN_SMOKE_CLOUD_DEVICE_ID` (default Tester 1), and
`MOBILERUN_SMOKE_LLM_PROVIDER` (default `openai_oauth`) as needed. Source
`~/.agent-env` for `MOBILERUN_API_KEY`. Set `MOBILERUN_CLOUD_BASE_URL` when
targeting a non-default cloud environment. The emulator must be online with
Mobilerun Portal installed for Portal-dependent cases; the borrowed cloud
phone must be ready. For the cloud-device creation cases that request it, set
`MOBILERUN_SMOKE_CONNECT_PROXY_ID` to an existing active Connect proxy.

The test harness redirects HOME and the config directory before importing application code. Secrets are restored in memory only for individual smoke tests. OAuth profiles, when needed, are copied read-only from the real config into a temporary directory; the original is never opened for writing. Tests can change device UI and end on the home screen.

Device tests use `LocalDevices`, `CloudDevices` and `Device`. The CLI
tests use explicit commands such as `mobilerun device cloud status` and
`mobilerun device screen screenshot`; the generic device action catalogue is gone.

`test_cloud_devices.py::test_cloud_info_and_wait_ready` and
`test_cloud_devices.py::test_cloud_rejects_local_secrets` do not create a phone or run a task; check your account pricing before running cloud operations.
`test_cloud_devices.py::test_paid_cloud_create_lifecycle` creates a billable
phone and resets it; `test_auto_create_and_terminate` also creates a billable
minute phone. Collect only until explicitly approved. The typed-output
task smoke uses `CloudAgentOperator(client=..., extensions=...)` and checks
trajectory and screenshot reads by task ID after `do`. The `do`/`expect`
pair submits two paid tasks. The timeout and cancellation cases each submit
one paid task and check that it stopped. All use the borrowed phone, return
its UI to Home, and close the connection without terminating it.

## Cloud resources and vaults

- `test_paid_resources.py` has no-cost client and CLI validation checks and a
  read-only unsupported-country capacity check. The latter skips if the server
  accepts `ZZ`. These checks need `MOBILERUN_API_KEY` but create nothing.
- The four `test_paid_*` cases each create at most one resource: an auto-plan
  mailbox (may rent), an included-only phone number (skips if included capacity
  is unavailable; never falls back to rent), a German residential proxy (may
  charge), and an auto-plan CLI mailbox (may rent). No SMS or device is created.
  Deselect these new paid cases with `-k 'not test_paid_'`; other smoke files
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
- The minute-phone, phone-number attachment, and create-with-proxy cases
  create disposable minute phones. They pass a borrowed Connect proxy value to
  the SDK. The fixture terminates the created ID even if readiness fails. No case purchases or
  releases a Connect proxy. The optional German-proxy switch requires a
  different active residential proxy; the dedicated create-with-proxy case
  skips when no active German residential proxy is available.
- Number rental (and SMS when enabled) and mailbox rental are paid. A freshly
  rented number is explicitly attached and detached on the disposable phone;
  the number is closed before the phone. Rented mailboxes are closed without
  using a phone. Provider cancellation can take effect at period end.
- The local proxy case skips an already configured emulator and clears only
  its own test setting. Local vault tests type a test value on the borrowed
  emulator; only a named reference goes into the recording/macro.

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
failure, inspect recorded resource IDs, the core create request key if
reported. Verify ownership in the target account
before releasing anything. A lost create response can leave ownership
unconfirmed; never delete based on a name alone. Resources supplied by ID are
borrowed, not released. Never assume an interrupted run cleaned up.
