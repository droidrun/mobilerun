# Demos

Each demo is a plain Python script. Run commands from the repository root.

## How to run

1. Install Mobilerun and its dependencies from the repository setup instructions.
2. For cloud demos, log in with `MOBILERUN_API_KEY` or run `mobilerun account login`.
3. Edit the CAPS constants at the top of the script for your device, resource, or options.
4. Run `python -m tests.demos.<name>` from the repository root. This module form resolves imports for all ten demos.

These demos act on real devices and accounts. Review each script before running it. Demos that can incur charges stop unless you set `CONFIRM_CHARGES = True`; do so only after accepting the possible cost.

| File | What it shows | Needs | Cost |
| --- | --- | --- | --- |
| [intro_demo.py](intro_demo.py) | List devices, connect, observe, and tap a local or cloud phone | Local phone or existing cloud phone; login for cloud | Free to connect; existing cloud phone may cost |
| [screen_demo.py](screen_demo.py) | Prompt screen view with credential masking | Connected local phone | Free |
| [cli_demo.py](cli_demo.py) | Read-only CLI tour | Mobilerun installed; login for cloud commands | Free |
| [paid_demo.py](paid_demo.py) | Declare a paid plugin command and run a mailbox checkout flow | Cloud login and mailbox billing; `CONFIRM_CHARGES = True` | Mailbox rental |
| [local_credentials_demo.py](local_credentials_demo.py) | Env/File/Dict credential providers, masking, and secret input | Local Android phone and focused editable field | Free |
| [vault_demo.py](vault_demo.py) | Create, list, connect, use, update, and delete a cloud vault credential | Login | Free |
| [mailbox_demo.py](mailbox_demo.py) | Create or borrow a mailbox, use it, and clean it up | Login; email sent to the displayed address; confirmation to create | Rental may cost |
| [phone_demo.py](phone_demo.py) | Create or borrow a phone number, use it, and clean it up | Login; BIND also needs an active Connect proxy; confirmation to rent/create | Number or phone rental may cost |
| [proxy_demo.py](proxy_demo.py) | Borrow a cloud phone, apply a proxy, and restore/clean up | Login, existing cloud phone, and device-change confirmation | Rent plan may cost |
| [webhook_demo.py](webhook_demo.py) | Register, list, get, ping, and delete a webhook | Login and your webhook.site URL | Free |

Agent demos live in `mobilerun-agents`. Core demos live in `mobilerun-core/tests/demos/`.
