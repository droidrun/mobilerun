# Shared path resolution

`PathResolver` resolves local paths against the working directory and bundled
package assets. It lives here because storage and asset lookup are shared
behavior, not declarative configuration or a device-specific core feature.

```python
from mobilerun.storage.path_resolver import PathResolver

path = PathResolver.resolve("config.yaml")
```

| File | Purpose |
| --- | --- |
| `path_resolver.py` | Resolve local and bundled paths. |
| `prompts.py` | Load bundled screen guidance with working-directory overrides. |

See [shared utilities](../utils/README.md) for path display helpers.
