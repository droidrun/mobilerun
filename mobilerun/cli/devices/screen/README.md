# Device screen

`mobilerun device screen screenshot` saves a PNG and prints its path.
`ui` prints a formatted accessibility tree; `ui --raw` skips the extra indentation.
Both use a connected core device and release its connection afterward. For a
visual remote, `ui` reports that only screenshots are available.

```sh
mobilerun device screen screenshot emulator-5554
mobilerun device screen ui emulator-5554 --raw
```

| File | Purpose |
| --- | --- |
| `screenshot.py` | Save core screenshot bytes to a temporary PNG |
| `ui.py` | Format a core observation as an indexed tree with native input bounds |
