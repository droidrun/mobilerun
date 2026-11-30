# Screen

`ScreenProvider` turns a core phone's native observation into a model prompt,
optional resized screenshot, and observation-relative action targets. Keep one
view per run. It leaves `device.state_provider` installed as-is; core still
selects the provider, validates targets, and asks for approval. Reads never
perform Portal recovery.

```python
from mobilerun.core.screen import ScreenOptions, ScreenProvider

async def step(phone, choose, redactor):
    screen = ScreenProvider(phone, options=ScreenOptions(normalized=True), redactor=redactor)
    state = await screen.observe(screenshot=True)
    choice = await choose(state.ui.formatted_text, state.screenshot)
    if isinstance(choice, int):
        await phone.tap_element(state.element(choice))
    else:
        await phone.tap(*state.ui.geometry.to_device(*choice))
```

Pass the snapshot the model actually saw, not `screen.current` after another
read. Indices start at 1 for Portal-style trees and 0 for legacy XCTest, as
before. `state.element(index)` returns a native target for core;
`state.ui.element(index)` returns only a [prompt row](../../models/screen/README.md).
The screenshot is resized, not privacy-redacted. A tree and screenshot are
successive reads, not one atomic frame. Reuse the run's `Redactor` for known
codes and persistence taint. CLI code can use `ScreenOptions(detail="concise")`
and `observe(screenshot=False)`; recording should use native observations and
unmodified screenshot bytes, not this view.

The projected iOS phone state displays `Home Screen` instead of a clock label
when the observation identifies SpringBoard. This does not change the native
observation.

| File | Role |
| --- | --- |
| `provider.py` | Read, project, and cache the latest successful view |
| `options.py` | Prompt, coordinate and model resize options |
| `filters.py` | Concise/detailed Portal pruning and legacy XCTest prioritization |
| `formatter.py` | Indexed and screenshot-only prompts |
| `snapshot.py` | Live targets, safe JSON, and native structural fingerprint |
