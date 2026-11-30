# Sandbox deployments

`deploy_file()` in [`../deployment.py`](../deployment.py) selects initial
staging or an owned-flow cutover. For example, changing only the selected
device updates an existing workflow without publishing an identical function
version. No stage is assumed complete until its journal is checkpointed.

| File | Role |
| --- | --- |
| `initial.py` | First deploy and replay of incomplete initial staging. |
| `planner.py` | Prove ownership and prepare the cutover. |
| `journal.py` | Persist pending and completed cutover stages. |
| `executor.py` | Apply, verify, activate, and retire actions. |
| `recovery.py` | On failure, restore a proven prior flow or leave an incomplete one stopped. |

Deployments can incur charges. See the [sandbox guide](../README.md).
