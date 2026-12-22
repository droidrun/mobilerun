# Screen models

`ScreenView` is the prompt projection shared by live observations and agent
history. Its `ProjectedElement` rows carry input-unit bounds and reported UI
flags. `ModelGeometry` translates model coordinates back to native input.

```python
from mobilerun.models.screen import ModelGeometry

geometry = ModelGeometry(input_size=(1080, 2400), normalized=True)
assert geometry.to_device(500, 500) == (540, 1200)
```

| File | Role |
| --- | --- |
| `view.py` | Prompt text, projected rows, focus and privacy-aware serialization |
| `element.py` | A typed prompt row, not a native action target |
| `geometry.py` | Model-to-input geometry and rounding |
| `fingerprint.py` | Stable screen identity without bounds or visible text |
| `options.py` | Prompt detail, coordinate normalization and vision resize policy |
| `snapshot.py` | Live targets, optional screenshot pixels and JSON projection |

See [the screen provider](../../core/screen/README.md) for live target dispatch.
