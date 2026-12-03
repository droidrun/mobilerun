"""Public structural service contracts."""

from .ai import AI
from .credentials import Credentials
from .mailbox import Mailbox
from .phone_number import PhoneNumber
from .proxy import Proxy
from .tasks import Tasks
from .webhooks import Webhooks

__all__ = ["AI", "Credentials", "Mailbox", "PhoneNumber", "Proxy", "Tasks", "Webhooks"]
