"""Minimal cloud function that sends a static result to a webhook.

Deploy (may charge; no phone is created or connected):
    .venv/bin/python tests/demos/webhook_static_demo.py --yes
Fire it:
    mobilerun sandbox fire webhook-static-demo
The result arrives at the webhook as `workflow.step.emit` with the return value in `data.result`.
"""

import argparse

from pydantic import BaseModel

from mobilerun.sandbox import cloud, deploy


class Input(BaseModel):
    pass


class Output(BaseModel):
    message: str
    source: str
    ok: bool


@cloud("webhook-static-demo", webhook="0ab5e848-f7aa-4119-80a0-57ffcd0c2dea")
def main(input: Input) -> Output:
    return Output(message="hello from mobilerun", source="webhook-static-demo", ok=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--yes", action="store_true", help="Approve cloud deployment (may charge)"
    )
    mode.add_argument(
        "--fake", action="store_true", help="Print the local result (default)"
    )
    if parser.parse_args().yes:
        deploy(__file__, device_free=True, yes=True)
    else:
        print(main(Input()).model_dump_json())
