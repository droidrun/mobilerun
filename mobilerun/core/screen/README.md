# Screen

`ScreenProvider` turns a core phone's native observation into a model prompt,
optional resized screenshot, and observation-relative action targets. Keep one
view per run. It leaves `device.state_provider` installed as-is; core still
selects the provider, validates targets, and asks for approval. Reads never
perform Portal recovery.

```python
from mobilerun.core.screen import ScreenOptions, ScreenProvider

async def step(phone, choose):
    screen = ScreenProvider(phone, options=ScreenOptions(normalized=True))
    state = await screen.observe(screenshot=True)
    choice = await choose(state.ui.formatted_text, state.screenshot)
    if isinstance(choice, int):
        await phone.tap_element(state.element(choice))
    else:
        await phone.tap(*state.ui.geometry.to_device(*choice))
```

Pass the snapshot the model actually saw, not `screen.current` after another
read. `observe()` returns a `ScreenSnapshot`, also available from
`mobilerun.core.screen` for type annotations. The snapshot and options are
defined in [screen models](../../models/screen/README.md).
Indices start at 1 for Portal-style trees and 0 for legacy XCTest, as
before. `state.element(index)` returns a native target for core;
`state.ui.element(index)` returns only a [prompt row](../../models/screen/README.md).
Screen views are raw by default. Set `mask=True` on `ScreenProvider` to replace password and held credential values in UI tree text, descriptions and hints with `***` and black out those regions in screenshots. Pass credential providers to `ScreenProvider` in `resources=`. Providers with `entries` metadata have every listed field masked. For providers without field metadata, only default fields of known credential names are masked, and a warning is logged; other fields may remain visible.
When masking is enabled, screenshots are withheld if the tree is unavailable or a sensitive region has unusable bounds. The tree and screenshot are separate device reads, so other sensitive content can still appear. Raw tap targets (for example `snapshot.element(i).text`) are not masked.
Direct core `observe()` and `screenshot_bytes()` calls are not masked.
See [credential masking limits](../credentials/README.md#limits).
The structural fingerprint always redacts detected secrets from its metadata,
and `has_password_fields` detects native password markers regardless of `mask`.

Anything your code reads from the screen yourself — screenshots, UI trees, element text — can contain secrets. That’s a known limit and sometimes what you need. Before you store, log, send or otherwise pass on screen content, make sure it contains no secrets. See [Limits](../credentials/README.md#limits).
A tree and screenshot are
successive reads, not one atomic frame. CLI code can use `ScreenOptions(detail="concise")`
and `observe(screenshot=False)`; recording captures its own evidence.

The projected iOS phone state displays `Home Screen` instead of a clock label
when the observation identifies SpringBoard. This does not change the native
observation.

| File | Role |
| --- | --- |
| `provider.py` | Read, project, and cache the latest successful view |
| `masker.py` | Resolve credential fields and mask native observations |
| `filters.py` | Concise/detailed Portal pruning and legacy XCTest prioritization |
| `formatter.py` | Indexed and screenshot-only prompts |
