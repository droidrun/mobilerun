# Demos

Examples for exploring Mobilerun from a source checkout. Run commands from the repository root.

## Start here

From the repository root, no device required:

```bash
python -m tests.demos.macro_demo --fake
```

The demo records a short Settings sequence, builds a versioned `settings-demo` macro, and replays it. Use `--device ID` for a connected Android device, or omit both flags to use `ANDROID_SERIAL`, the saved device, or the interactive picker. Without a configured target in a noninteractive terminal, it runs offline. It makes no LLM calls.

For a cloud vault credential on a local device, use `vault_demo --live` (cloud account required). To provision a temporary cloud phone and run tasks, use `task_demo --live`; **phone, proxy and tasks can cost money**.

## Demos

Run from a source checkout with `python -m tests.demos.NAME`. Use `--fake` for the offline path and `--help` for options. Except for macro target selection, running without flags stays offline. Real-device or service demos require `--live`; sandbox deployment requires `--yes`. Cloud demos require authentication and may change resources.

| Module | What it does | Cost |
| --- | --- | --- |
| [intro_demo](intro_demo.py) | Introduction to device APIs | Cloud and LLM use can cost money |
| [task_demo](task_demo.py) | Temporary cloud phone, tasks and typed output | Phone, proxy and tasks cost money |
| [app_demo](app_demo.py) | Installs an APK on local and cloud devices and runs tasks | Cloud and LLM use can cost money |
| [macro_demo](macro_demo.py) | Records Android actions, builds a versioned macro, and replays it | `--fake` is offline; a running cloud phone can cost money |
| [easy_macro_demo](easy_macro_demo.py) | Smallest macro example: records a Settings macro, resets the phone, and replays it. Needs a device: `python tests/demos/easy_macro_demo.py [DEVICE]` | No LLM; a running cloud phone can cost money |
| [vault_demo](vault_demo.py) | Saves, uses and deletes a demo vault credential | Cloud account required; local device has no service cost |
| [phone_demo](phone_demo.py) | Rents or reuses a number, optionally attaches it to a temporary cloud phone, and waits for an SMS code | Number and optional cloud phone can cost money |
| [mailbox_demo](mailbox_demo.py) | Creates a mailbox and waits for an email code without a phone | Mailbox can cost money |
| [proxy_demo](proxy_demo.py) | Switches the proxy on a borrowed cloud phone | Buying proxy capacity with `--country` can cost money |
| [webhook_static_demo](webhook_static_demo.py) | Deploys a device-free sandbox endpoint that returns a static webhook result | Deploying and firing can cost money |
| [atc_demo](atc_demo.py) | Packages a routine that captures recent ATC events; `--fake` only validates the package | Deploying and running can cost money |
| [demo_billing](demo_billing.py) | Shared billing arguments and confirmation helper | Helper only; not a standalone demo |

`app_demo` and `intro_demo` accept `--serial` and `--cloud-device`; otherwise they use normal local Android selection and the saved cloud target or interactive picker. `app_demo` needs a local APK at `MOBILERUN_SMOKE_APK`. Temporary resources are released unless retained with `--keep` or borrowed. Confirm cleanup after an interrupted run.

### Resource demos

- `mailbox_demo`: send an email with a code to the displayed address. Close releases the mailbox unless `--keep` is set.
- `phone_demo --live --number-id ID`: read SMS on a borrowed number. `--bind` creates a temporary core cloud phone, attaches the number, and detaches it before the phone closes. This requires paid minute billing and an active residential Connect proxy in `MOBILERUN_CLOUD_PROXY_COUNTRY`. Without `--bind`, no phone is needed and included-only billing is available.
- `proxy_demo --live --name PHONE --proxy-id ID`: apply an active Connect proxy to a borrowed phone. `--country CC` requires paid billing and confirmation (or `--yes`). If it buys a proxy, it restores the original before releasing the purchase. If restoration cannot be confirmed, check the phone's routing before releasing the purchased proxy yourself.
- `webhook_static_demo --yes`: review the webhook ID in the declaration before explicitly approving deployment. Without `--yes`, the example only prints the sample result.
- `atc_demo --yes --device CLOUD_IPHONE_ID`: explicitly approve deployment to an existing cloud iPhone. Add scheduling and webhook delivery only after validating a live run.
