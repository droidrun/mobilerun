# Framework core

This package holds framework service contracts and account resources, not device implementations. Import each contract from its topic package below. Native actions, observation, lifecycle and capability errors belong to [mobilerun-core](https://pypi.org/project/mobilerun-core/). Framework code receives a `mobilerun_core.Device` when it needs a phone.

## Topic map

| Topic | Public API | Framework code |
| --- | --- | --- |
| Operators | `Operator`; call `operator.do(device, instruction)` or `operator.expect(device, condition)` | [operator/](operator/) |
| Extensions | `Extension`, `@tool(name=…, description=…, to_atomic=…)` | [extensions/](extensions/) |
| Credentials | Core credentials as `extensions=`; local `EnvCredentials`, `FileCredentials`, `DictCredentials` | [credentials/](credentials/) |
| Resources | Caller-selected mailboxes, credentials, phone numbers and Connect proxies as `extensions=` | [extensions/](extensions/README.md#resources) |
| Phone numbers | Core `PhoneNumber` and `PhoneNumbers`, inbound SMS and verification codes | [phone_number/](phone_number/) |
| Proxy products | Core `Proxy` and `Proxies`, account status and device application | [proxy/](proxy/) |
| Prompt screens | `ScreenProvider(device).observe()`; formats native UI and maps model coordinates | [screen/](screen/) |
| Recording | `ActionRecording(device)`, `ScreenRecording(device)` | [runs/](runs/) |
| Workspace | `Workspace` manages the account app and file libraries and transfers artifacts to or from a device | [workspace.py](workspace.py), [Workspace guide](WORKSPACE.md) |
| Webhooks | `Webhooks`, `CloudWebhooks`; organization-scoped | [webhooks/](webhooks/) |

Use `Workspace.delete_app()` to delete a library entry and `device.uninstall_app()` to remove the app from one phone. Give `Workspace.push_file(file, device, device_path)` a full destination filename, not just a directory.

`Operator.do(device, instruction, ...)` runs a task. For local operators, pass individual
Core credentials via `extensions=` to expose `credential_type_field`.
`mobilerun.models.CredentialMetadata` includes optional provider provenance (`source`).

## Extension classes and Core handles

For 1.0 plugins, subclass `CredentialProvider` from `mobilerun.core.credentials`,
`Mailbox` from `mobilerun.core.mailbox`, `PhoneNumber` from `mobilerun.core.phone_number`
or `Proxy` from `mobilerun.core.proxy`. The names `Credential`, `Mailbox`, `PhoneNumber`
and `Proxy` directly under `mobilerun.core` describe Core domain objects.
The framework credential value type remains in `mobilerun.core.credentials`.

`CloudFixedProxy`, `CloudRotatingProxy` and `CloudSocks5Proxy` are available from
`mobilerun`, `mobilerun.core` and `mobilerun.core.proxy`. Selecting a proxy handle
for status leaves routing unchanged. See [proxy grants](proxy/) for explicit application.

## Operators and tools

Choose a concrete operator and give it its extensions explicitly. The operator borrows them; the caller owns their cleanup. Only methods declared with `@tool` become tools. Optional `to_atomic` receives the bound method and replaces it with named, zero-argument async tools.

```python
from mobilerun.core.extensions import Extension, tool
from mobilerun.core.operator import Operator

class Fixture(Extension):
    @tool(name="label", description="Return the QA fixture label.")
    async def label(self) -> str:
        return "signup"

tools = Operator(extensions=[Fixture(name="fixture")]).tools()
```

The base `Operator` can compile tools but does not execute tasks. Use `CloudAgentOperator` for hosted tasks, `MacroOperator` for deterministic replay, or the separate `mobilerun-agents` add-on for local LLM execution. Hosted tasks can cost credits; local LLM calls can cost tokens.

## Recording

Recorders install scoped core action hooks without replacing or closing the device. `ActionRecording` writes actions, timestamps and outcomes. `ScreenRecording` also captures before/after screenshots and UI state. Run metadata goes to `run.json`; action rows go to `steps.jsonl`. Pass `extensions=[...]` to the recorder to automatically record each `@tool` call as one extension row instead of its nested device actions.
