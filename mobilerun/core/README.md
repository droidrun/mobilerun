# Framework core

This package holds interfaces that use devices, not device implementations. Native actions, observation, lifecycle and capability errors belong to [mobilerun-core](https://github.com/droidrun/mobilerun-core). Framework code receives a `mobilerun_core.AsyncDevice` when it needs a phone.

## Topic map

| Topic | Public API | Framework code |
| --- | --- | --- |
| Operators | `operator.do(device, instruction)`, `operator.expect(device, condition)` | [operator/](operator/) |
| Extensions | `Extension`, `@function(name=…, description=…, to_atomic=…)` | [extensions/](extensions/) |
| Credentials | `CloudCredentials`, `EnvCredentials`, `FileCredentials`, `DictCredentials`; pass `device=` to the provider, then `await credentials.type_secret(name, field="password")` | [credentials/](credentials/) |
| Mailboxes | `CloudMailbox`; no device required | [mailbox/](mailbox/) |
| Phone numbers | `CloudPhoneNumber`; explicit `await number.attach(device)` and `await number.detach()` | [phone_number/](phone_number/) |
| Proxy products | `CloudRotatingProxy`, `CloudFixedProxy`, `CloudSocks5Proxy`; pass core `ConnectProxyRef` or `HttpProxy` directly to `device.set_proxy(...)` for borrowed proxies | [proxy/](proxy/) |
| Prompt screens | `ScreenProvider(device).observe()`; formats native UI and maps model coordinates | [screen/](screen/) |
| Recording | `ActionRecording(device)`, `ScreenRecording(device)` | [runs/](runs/) |
| Workspace | `Workspace` manages the account app and file libraries and transfers artifacts to or from a device | [workspace.py](workspace.py), [Workspace guide](WORKSPACE.md) |
| Webhooks | `CloudWebhooks`; organization-scoped | [webhooks/](webhooks/) |

Use `Workspace.delete_app()` to delete a library entry and `device.uninstall_app()` to remove the app from one phone. Give `Workspace.push_file(file, device, device_path)` a full destination filename, not just a directory.

`Operator.do(device, instruction, ...)` runs a task. `CredentialProvider.type_secret(name, *, package=None, field=None)` uses the device already bound to the provider. `mobilerun.models.CredentialMetadata` includes optional provider provenance (`source`).

## Operators and tools

Choose a concrete operator and give it its extensions explicitly. The operator borrows them; the caller owns their cleanup. Only methods declared with `@function` become tools. Optional `to_atomic` receives the bound method and replaces it with named, zero-argument async tools.

```python
from mobilerun.core.extensions import Extension, function
from mobilerun.core.operator import Operator

class Fixture(Extension):
    @function(name="label", description="Return the QA fixture label.")
    async def label(self) -> str:
        return "signup"

tools = Operator(extensions=[Fixture(name="fixture")]).tools()
```

The base `Operator` can compile tools but does not execute tasks. Use `CloudTaskOperator` for hosted tasks, `MacroOperator` for deterministic replay, or the separate `mobilerun-agents` add-on for local LLM execution. Hosted tasks can cost credits; local LLM calls can cost tokens.

## Recording

Recorders install scoped core action hooks without replacing or closing the device. `ActionRecording` writes actions, timestamps and outcomes. `ScreenRecording` also captures before/after screenshots and UI state. Screenshots are stored as taken. Run metadata goes to `run.json`; action rows go to `steps.jsonl`. Use `rec.extension_call(name, arguments)` around an extension tool dispatch if you want a single extension row instead of its nested device actions.
