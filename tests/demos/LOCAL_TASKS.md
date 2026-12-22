# Run local tasks with your own agent loop

Use `Tasks` to start work on an open phone. The operator decides how to do it.
The [demo](local_tasks_demo.py) asks the same question three ways.

| Example | Device | Operator | Needs a model? |
| --- | --- | --- | --- |
| [Read the foreground app](#1-run-offline) | In memory | `ForegroundOperator` | No |
| [Connect a phone](#2-use-a-connected-android-phone) | Local Android | `ForegroundOperator` | No |
| [Swap in an agent](#3-use-an-installed-agent) | Local Android | `agent` plugin | Yes |

Run the commands from the Framework repository root with its Python 3.11–3.13
environment activated. For a fresh checkout, initialize the skills submodule
with `git submodule update --init` and follow the [development setup](../../CONTRIBUTING.md#development-setup).

## 1. Run offline

```sh
python -m tests.demos.local_tasks_demo
```

Expected output is `completed: com.example.fake`. No account, phone or agents
add-on is required. The demo reads the in-memory phone's actual observation.
The operator has one job, so it always reads the foreground app.

Try changing the app between two runs. Save this as a Python file in the
repository root and run it in the same environment.

```python
import asyncio

from mobilerun import Tasks
from mobilerun_core.testing import FakeDevice
from tests.demos.local_tasks_demo import ForegroundOperator


async def main():
    async with FakeDevice.build() as phone:
        tasks = Tasks(device=phone, agent=ForegroundOperator(extensions=[]))
        first = await tasks.run(task="Which app is open?")
        print((await first.wait()).message)

        await phone.start_app("com.example.reader")
        second = await tasks.run(task="Which app is open?")
        print((await second.wait()).message)

        saved = await tasks.get(first.id)
        print((await saved.wait()).message)
        print([run.id async for run in tasks.list()])


asyncio.run(main())
```

You should see `com.example.fake`, `com.example.reader`, then `com.example.fake`
again, followed by two IDs. Waiting on the first handle again reads its saved
result. Local IDs and results live only in that `Tasks` instance.

Code that accepts either a local or an SDK task manager can call
`await tasks.run(device_id=phone.id, task=goal, max_steps=3)`. Locally, you
can omit `device_id` because the manager already holds the phone. Local runs
also accept `output_schema` and `execution_timeout`. Passing an SDK-only
keyword such as `vision` raises `TypeError` before the operator starts.

## 2. Use a connected Android phone

[Connect an Android phone](../../README.md#connect-a-phone), unlock it and open
an app. Replace the example serial with one from `adb devices`.

```sh
python -m tests.demos.local_tasks_demo --live --serial emulator-5554
```

The same operator reads the foreground app without taking a screenshot.
If it reports no foreground app, check that the phone is unlocked and Portal
can read its screen.

## 3. Use an installed agent

Install the compatible `mobilerun-agents` add-on in the same environment and
configure its default provider and agent setup. Check `mobilerun agent configure --help`
for options. **The agent may send screen contents to a model and incur charges.**
Use a non-sensitive test screen.

```sh
python -m tests.demos.local_tasks_demo --live --serial emulator-5554 --operator agent
```

The demo loads the registered class with `load_operator("agent")`. When your
application already imports the add-on, you can pass the instance directly.
Inside an async function with an open `phone`:

```python
from mobilerun_agents import MobilerunAgent
from mobilerun_core.domains import wait_or_stop

agent = MobilerunAgent(tools=[])
started = await agent.run(
    device=phone, task="Which app is in the foreground?", max_steps=3
)
status = await wait_or_stop(started, timeout=60)
print(status.status, status.message)
```

`tools=[]` disables the agent's default device actions. It can still observe
the screen and finish. For a task that needs taps, select `tools=[phone.tap]`
on the agent. Always use the same open phone handle for the action and the task.

## Plug in your own loop

1. Start with [ForegroundOperator](local_tasks_demo.py). Inherit `Operator` and
   implement `_execute`. Replace its single observation with your decision loop.
   Honor the requested limits and return an `ExecutionResult` with the device ID,
   success flag, answer and step count. Keep the public `do` method inherited so
   the Framework checks device bindings.
2. Call `agent.run(device=phone, task=goal)` on your instance or pass it to
   `Tasks(device=phone, agent=agent)`. For a model-driven loop, expose only
   the [selected actions and tools](../../mobilerun/core/operator/README.md).
   A plugin runs Python with access to the device, so install only trusted code.
3. For discovery by name, put the class in your own package, for example
   `my_loop/operator.py`. Declare `PLUGIN_API_VERSION = 1` in that module and
   register the class in your package's `pyproject.toml`.

```toml
[project.entry-points."mobilerun.operators"]
foreground = "my_loop.operator:ForegroundOperator"
```

Install the package in the same environment, then replace `--operator agent`
with `--operator foreground`. The loader accepts classes constructible with
`extensions=` alone. See the [operator contract](../../mobilerun/core/operator/README.md#installed-operators).

## Waiting and stopping

| Call | What happens |
| --- | --- |
| `await started.wait(timeout=10)` | Returns success. A failed or cancelled run raises `WaitFailureError` with the status in `.response` and the message `Local task failed: <status.message>` or `Local task was cancelled`. A `WaitTimeoutError` leaves the run active. |
| `await wait_or_stop(started, timeout=10)` | Returns any terminal status. If the wait times out or is cancelled, it asks the run to stop and re-raises. |
| `await started.stop()` | Requests cancellation and waits for cleanup. |
| `await tasks.run(task=goal, execution_timeout=30)` | Limits execution itself. Expiry produces a failed status with `failure_code="execution_timeout"`. |

On failure, `status.message` holds the operator's unsuccessful answer, the
text of a Framework `MobilerunError`, or the class name of any other exception.
An execution deadline sets it to `Execution deadline expired`.

Finish or stop runs before leaving the phone's context. For an operator that
supports structured output, pass a Pydantic model class as `output_schema` and
read the dictionary in `status.output`. For server-side IDs and cloud failure
codes, use the SDK's cloud task handle.
