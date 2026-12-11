import click

from mobilerun.cli.base.menu import MenuGroup

from .create import create
from .reboot import reboot
from .rename import rename
from .resume import resume
from .status import status
from .stop import stop
from .terminate import terminate


@click.group(cls=MenuGroup)
def cloud() -> None:
    """Manage cloud phone lifecycle without connecting to the phone."""


for command in (create, status, resume, stop, reboot, terminate, rename):
    cloud.add_command(command)
