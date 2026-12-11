# Recording policy

Task-local recording vetoes and actor attribution. Use the public
[recording API](../../core/runs/README.md) to suppress recording for a block:

```python
from mobilerun.core.runs import recording_scope

with recording_scope(enabled=False):
    await phone.key("home")
```

| File | Purpose |
| --- | --- |
| `policy.py` | Tracks whether to record and which actor to attribute within a task. |
