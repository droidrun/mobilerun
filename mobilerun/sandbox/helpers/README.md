# Sandbox helpers

Shared implementation code for the [sandbox feature](../README.md). For example,
packaging reads a declaration with `source_declaration()` and checks the
generated script with `inspect_source()` before deployment.

| File | Role |
| --- | --- |
| `declaration.py`, `source.py`, `global_reads.py`, `local_imports.py` | Parse and extract source without importing the original script. |
| `declaration_values.py`, `routine.py` | Shared declaration checks and lazy worker registration. |
| `inspection.py` | Inspect the generated artifact and project serialized outputs. |
| `deployment.py`, `flow_yaml.py` | Version readiness, receipt results, and authored YAML encoding. |
| `run_result.py` | Safe execution snapshots and result validation. |
| `sync.py`, `validation.py` | Sync API bridge and safe Pydantic validation. |
