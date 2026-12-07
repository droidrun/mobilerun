# utils/

Shared framework utilities. Feature packages keep their own utilities inside their folder.

Standalone helpers for images, verification codes, timestamps and terminal checks.

**What belongs here / what doesn't:** Helpers do not depend on framework core, settings, or CLI behavior. A few boundaries use shared value types or errors rather than creating parallel interfaces.

## Contents

| Path | Purpose |
| --- | --- |
| `__init__.py` | Package marker |
| `images.py` | Image helpers |
| `codes.py` | Verification code extraction and polling |
| [`credentials/`](credentials/README.md) | Replay masking and private atomic credential file writes |
| `timestamps.py` | API timestamp formatting |
| `terminal.py` | `can_prompt(output)`: the one check for whether a prompt drawn on a stream can be answered from stdin |
| `redaction.py` | `Redactor`, `redact`, and `secret_scope` mask sensitive text, JSON values, and logs. `mask_url` sanitizes HTTP(S) URLs for display. |
| `json/redaction.py` | Project safe JSON, masking sensitive keys and opaque values |
| [`recording/`](recording/README.md) | Task-local recording vetoes and attribution |
| `screen/` | Typed observation projection and safe fingerprint generation and matching |
| `checkout/`, `network/` | Checkout presentation and scoped transport log controls |
| `tools/` | Task-local dispatch authorization and tool input masking |
| `webhooks/urls.py` | Validate and canonicalize HTTPS webhook destinations |
| `paths.py`, `prompts.py` | Resolve package paths and load prompts. Legacy `config/prompts` paths can read `mobilerun_agents/assets/prompts` without importing the add-on. |

Phone operations and native observations live in `mobilerun_core`. The
framework's [screen helpers](../core/screen/) format observations for display.

Cloud helpers live in [clients/cloud](../clients/cloud/README.md).

## Redacting run data

Create a `Redactor` per run. Register plain strings only at trusted
ingress with `remember_sensitive(values)` or `remember_codes(*codes)`. Do not
extract values from opaque `Secret` objects. Activate the instance with
`secret_scope(redactor=...)` to redact log records and use `redact(text)` for
text such as error messages. Outside a scope, `redact(text)` has no generic
text patterns and returns the text unchanged.

```python
from mobilerun.utils.redaction import Redactor, redact, secret_scope

redactor = Redactor()
with secret_scope(redactor=redactor):
    redactor.remember_codes("482913")  # Example runtime code
    safe_error = redact("Could not enter 482 913")  # "Could not enter ***"
    safe_args = redactor.redact_json({"text": "code: 482913"}, whole_value=True)
    # {"text": "***"}
```

`redact_json` copies JSON and leaves keys intact; never put secrets in keys.
Use `whole_value=True` for action arguments that should not retain even the
nonsecret part of a matching value. Call `mark_sensitive()` when touching a
sensitive screen and check `sensitive_ui` before serializing UI evidence.
Registration alone does not mark the screen. `ScreenRecording` masks sensitive
UI data but stores screenshots as taken. Use `ActionRecording` to omit screenshots.

`secret_scope(*values)` adds temporary masks without changing the surrounding
scope. Pass a fresh explicit redactor to start an independent run inside another
scope. Nested temporary scopes inherit existing masks and taint but don't change
their parent. Trusted readers and credential providers use
`remember_scoped_secrets(*values)` to register values in the current redactor and
all enclosing recording redactors without affecting later independent runs.
Successful SMS sends use `include_enclosing=True` to keep returned secrets
masked after temporary tool scopes exit, without crossing an independent run's
redaction boundary.

Recorders open a scope that keeps surrounding masks visible. Framework mailbox
and phone-number readers register returned verification codes in the current
scope and all active recording scopes in that task context, including across
temporary scopes. History registers every contiguous 4–8-digit match and every
window of adjacent 2–4-digit groups totaling 4–8 digits, separated by spaces,
tabs, or hyphens. Recordings mask both compact and as-written forms. This can
also mask unrelated numbers. SMS polling still returns only the first
contiguous match; it does not return grouped-only codes. Mailbox polling
still returns the code supplied by the service. Unrelated tasks do not
learn those codes.

**Depends on / used by:** Uses standard and third-party libraries; used across the framework.
