# Sandbox transport

The [sandbox](../README.md) SDK boundary enforces billing, owns client lifetime,
and translates transport errors. An injected SDK client stays caller-owned.
Operations keep SDK models during paging and staging, and encode JSON records
for the deployment, workflow document, and execution boundaries that need them.

For example, `await clients.list_functions(billing=Billing.NO_COMMERCE, client=sdk)`
lists functions using an existing SDK client.

| File | Role |
| --- | --- |
| `functions.py`, `run_logs.py` | Compute function versions, source, and signed logs. |
| `flows.py`, `actions.py`, `triggers.py`, `executions.py` | Workflow resources. |
| `staging.py` | Resolve catalog entries and stage an inactive workflow. |
| `helpers/` | SDK lease, paging, and serialization. |
| `__init__.py` | Internal operations import surface. |
