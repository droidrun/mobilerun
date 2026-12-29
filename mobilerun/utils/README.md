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
| [`credentials/`](credentials/README.md) | Private atomic credential file writes |
| `timestamps.py` | API timestamp formatting |
| `terminal.py` | `can_prompt(output)`: the one check for whether a prompt drawn on a stream can be answered from stdin |
| [`recording/`](recording/README.md) | Task-local recording vetoes and attribution |
| `screen/` | Typed observation projection and safe fingerprint generation and matching |
| `checkout/`, `network/` | Checkout presentation and scoped transport log controls |
| [`cloud/`](cloud/README.md) | Cloud resource error recovery and safe product projections |
| `tools/` | Task-local dispatch authorization |
| [`validation/`](validation/README.md) | Shared resource input validation |
| `webhooks/urls.py` | Validate and canonicalize HTTPS webhook destinations |
| `paths.py`, `prompts.py` | Resolve package paths and load prompts. Legacy `config/prompts` paths can read `mobilerun_agents/assets/prompts` without importing the add-on. |

Phone operations and native observations live in `mobilerun_core`. The
framework's [screen helpers](../core/screen/) format observations for display.

Cloud request adapters live in [clients/cloud](../clients/cloud/README.md).

**Depends on / used by:** Uses standard and third-party libraries; used across the framework.
