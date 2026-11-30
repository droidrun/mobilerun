# CLI helpers

Shared support for [sandbox commands](../README.md). For example,
`DeploymentArgument` prompts for a deployed function when a name is omitted.

| File | Role |
| --- | --- |
| `deployment_argument.py` | Prompt for known deployments. |
| `stderr_argument.py` | Keep text prompts off the JSON output stream. |
| `options.py` | Shared Click options. |
