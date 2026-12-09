# Country names

English display names for ISO 3166-1 alpha-2 codes, independent of API names.
Unknown codes are displayed in uppercase.

```python
from mobilerun.utils.countries import country_name

assert country_name("nl") == "Netherlands"
```

| File | Purpose |
| --- | --- |
| `__init__.py` | Public export |
| `lookup.py` | Country name lookup |
| `names.py` | Static ISO codes and English names |

See [shared utilities](../README.md).
