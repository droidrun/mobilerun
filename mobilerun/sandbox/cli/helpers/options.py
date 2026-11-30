"""Click options shared by sandbox commands."""

from pathlib import Path

import click

from mobilerun.models.billing import Billing

billing_option = click.option(
    "--billing",
    type=click.Choice([mode.value for mode in Billing]),
    help="Billing mode.",
)
json_option = click.option("--json", "as_json", is_flag=True, help="Output JSON.")
yes_option = click.option(
    "--yes", is_flag=True, help="Confirm the action without prompting."
)
source_file = click.Path(exists=True, dir_okay=False, readable=True, path_type=Path)
