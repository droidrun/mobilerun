# Real-world smoke tests

Opt in with `pytest --smoke tests/unit/smoke`; normal `pytest` skips this directory.
Start with `pytest --smoke tests/unit/smoke/test_00_requirements.py -s` for a value-free requirements table.
Use `-m smoke_device` for a local emulator (no service cost), `-m smoke_cloud` for cloud operations, or `-m smoke_llm` for local LLM calls. Cloud operations and tasks may incur charges; local LLM calls may consume provider tokens. Running all smoke tests invokes both. Select individual tests only after reviewing their source and prerequisites.

Install `.[dev]` in `.venv` (add `sandbox` for the function checks). Set
`MOBILERUN_SMOKE_SERIAL` (default `emulator-5554`),
`MOBILERUN_SMOKE_CLOUD_DEVICE_ID` (default Tester 1), and
`MOBILERUN_SMOKE_LLM_PROVIDER` (default `openai_oauth`) as needed. Source
`~/.agent-env` for `MOBILERUN_API_KEY`. Set `MOBILERUN_CLOUD_BASE_URL` when
targeting a non-default cloud environment. The emulator must be online with
Mobilerun Portal installed for Portal-dependent cases; the borrowed cloud
phone must be ready. For the cloud-device creation cases that request it, set
`MOBILERUN_SMOKE_CONNECT_PROXY_ID` to an existing active Connect proxy.

The test harness redirects HOME and the config directory before importing application code. Secrets are restored in memory only for individual smoke tests. OAuth profiles, when needed, are copied read-only from the real config into a temporary directory; the original is never opened for writing. Tests can change device UI and end on the home screen.

Device tests use `mobilerun_core.AsyncMobilerun` and `AsyncDevice`. The CLI
tests use explicit commands such as `mobilerun device cloud status` and
`mobilerun device screen screenshot`; the generic device action catalogue is gone.

`test_cloud_devices.py::test_cloud_info_and_wait_ready` and
`test_cloud_devices.py::test_cloud_rejects_local_secrets` do not create a phone or run a task; check your account pricing before running cloud operations.
`test_cloud_devices.py::test_paid_cloud_create_lifecycle` creates a billable
phone and resets it; `test_auto_create_and_terminate` also creates a billable
minute phone. Collect only until explicitly approved. The typed-output
task smoke uses `CloudTaskOperator(client=..., extensions=...)` and checks
trajectory and screenshot reads by task ID after `do`. The `do`/`expect`
pair submits two paid tasks. The timeout and cancellation cases each submit
one paid task and check that it stopped. All use the borrowed phone, return
its UI to Home, and close the connection without terminating it.

## Cloud resources and vaults

- Read-only inventory, capacity, and borrowed-resource tests do not purchase
  resources. Mailbox message reads need no phone. Cloud vault CRUD manages a
  uniquely named test credential and deletes it in `finally`. The shared
  `ai.mobilerun.smoke.test` vault package is retained (created if missing).
- The minute-phone, phone-number attachment, and create-with-proxy cases
  create disposable minute phones. They pass a borrowed Connect proxy value to
  `create_cloud`; closing the owned phone terminates it. No case purchases or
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

## Sandbox cloud functions

The sandbox endpoint smoke requires the `sandbox` and `dev` extras, a valid
`MOBILERUN_API_KEY`, an explicit `MOBILERUN_CLOUD_BASE_URL`, and an account
authorized for paid functions and workflows.
It needs no phone, emulator, or LLM credentials. **Device-free is not free:**
deployment and the function execution may be billed. After explicit approval,
run only this lifecycle check with:

```sh
source ~/.agent-env; .venv/bin/pytest --smoke tests/unit/smoke/test_sandbox_functions.py::test_device_free_sandbox_endpoint -v -s
```

`test_device_free_sandbox_webhook` is a separate paid check; it also needs
`MOBILERUN_SMOKE_WEBHOOK_URL` set to a dedicated, unused
`https://webhook.site/<uuid>` receiver you control. It registers a fresh
endpoint, passes its ID to `@cloud`, and verifies the workflow result POST at the
receiver. It deletes the endpoint in `finally` and verifies it is gone; you own
the receiver and are responsible for its cleanup.

`test_device_free_sandbox_files` is another paid check. Use a saved-routine-files
capable environment (staging or develop). It verifies a PNG saved to a unique
folder, checks that redeploying without `files` removes delivery, and deletes
the owned deployment and saved files in that folder. Running the whole file
selects all three checks.

To check discovery without calling the cloud:

```sh
source ~/.agent-env; .venv/bin/pytest tests/unit/smoke/test_sandbox_functions.py --collect-only -q
```

The test creates one UUID-named function, a ready version, and an endpoint flow
with a trigger and function action. It fires once, polls for a typed pong, and
prints resource and run IDs, available timing, and cleanup outcome (not keys,
payloads, or URLs). Check account billing for actual usage and cost.

The test prints the temporary receipt path before deploying. Its `finally`
block uses [`mobilerun.sandbox.receipts`](../../../mobilerun/sandbox/receipts.py)
and [`mobilerun.sandbox.cleanup`](../../../mobilerun/sandbox/cleanup.py)
to load that receipt even after a partial deployment, disable/remove the
owned flow, and delete the unshared owned trigger, action, and function in
`no_commerce` mode. It then reads the cloud state to verify removal. If the run
is interrupted or cleanup fails, preserve the printed receipt and test source
before pytest prunes its temporary files. Inspect the UUID name and recorded
IDs in the account used for the test. If a create response was lost, cleanup
can refuse because not all IDs are known; review the journal with an operator
before authorizing recovery. Never delete a resource solely because its name
matches, and do not assume re-running pytest will clean up a prior UUID.

## Cleanup

Review each test’s cleanup before running. After an interruption or cleanup
failure, inspect recorded resource IDs, the core create request key if
reported, and any sandbox receipt. Verify ownership in the target account
before releasing anything. A lost create response can leave ownership
unconfirmed; never delete based on a name alone. Resources supplied by ID are
borrowed, not released. Never assume an interrupted run cleaned up.
