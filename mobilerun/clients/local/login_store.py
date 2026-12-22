"""Private cloud credential persistence on this machine."""

import json
import os
from collections.abc import Mapping
from pathlib import Path
from typing import Self, cast

from pydantic import SecretStr

from mobilerun.config.settings import get_settings
from mobilerun.errors.credentials import CredentialFormatError, CredentialReadError
from mobilerun.models.credentials import SavedLogin
from mobilerun.utils.credentials.private import private_credential_writer


class LoginStore:
    """Read, replace or clear the login file at one path."""

    def __init__(self, path: Path) -> None:
        self.path = path

    @classmethod
    def from_settings(cls) -> Self:
        """Use the currently configured cloud login path."""
        return cls(get_settings().mobilerun_cloud_credential_path)

    def save(self, credentials: Mapping[str, str]) -> Path:
        """Atomically replace saved cloud credentials with a private file."""
        path = self.path
        path.parent.mkdir(parents=True, exist_ok=True)
        if os.name != "nt":
            os.chmod(path.parent, 0o700)
        with private_credential_writer(path) as handle:
            json.dump(dict(credentials), handle)
        return path

    def load(self) -> SavedLogin | None:
        """Load the saved login or return None if it has not been created."""
        try:
            text = self.path.read_text(encoding="utf-8")
        except FileNotFoundError:
            return None
        except UnicodeError:
            raise CredentialFormatError(
                "Cloud credentials must be UTF-8 JSON; run `mobilerun account login` again."
            ) from None
        except OSError:
            raise CredentialReadError(
                "Cannot read cloud credentials; check file permissions."
            ) from None
        try:
            data = json.loads(text)
            if isinstance(data, dict) and all(
                key not in data or isinstance(data[key], str)
                for key in (
                    "api_key",
                    "access_token",
                    "auth_url",
                    "auth_type",
                    "saved_at",
                    "expires_at",
                    "scope",
                )
            ):
                for key in ("api_key", "access_token"):
                    if key in data:
                        data[key] = SecretStr(data[key])
                return cast(SavedLogin, data)
        except ValueError:
            pass
        raise CredentialFormatError(
            "Invalid cloud credentials; run `mobilerun account login` again."
        )

    def clear(self) -> bool:
        """Remove the saved login and report whether it existed."""
        try:
            self.path.unlink()
        except FileNotFoundError:
            return False
        return True

    def resolve_api_key(self) -> SecretStr | None:
        """Prefer the environment API key over a saved key or session token."""
        env_key = get_settings().MOBILERUN_API_KEY
        if env_key:
            return env_key
        data = self.load()
        return (
            (data.get("api_key") or data.get("access_token") or None) if data else None
        )
