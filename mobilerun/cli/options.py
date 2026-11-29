"""Shared Click options and command IO policy."""

from __future__ import annotations

import asyncio
import difflib
import errno
import json
import logging
import os
import sys
import tempfile
import traceback
import unicodedata
from contextlib import contextmanager, redirect_stdout
from datetime import datetime
from functools import wraps
from pathlib import Path

import click

DEFAULT_API_URL = "https://api.mobilerun.ai/v1"
DEFAULT_AUTH_URL = "https://cloud.mobilerun.ai/api/auth"
CONTEXT_SETTINGS = {"help_option_names": ["-h", "--help"], "show_default": True}
SECRETS_KEY = "cli_secrets"
INPUT_CLOSED = "Input closed; run the command again in a terminal."
# Short secrets would also redact ordinary words in diagnostics.
MIN_REDACTABLE_SECRET = 8
# Exit code when a validator rejects a script or routine document (as in mobilerun_routines inspect).
INVALID_EXIT_CODE = 3
# POSIX `timeout` exit code for a wait or execution that ran out of time.
TIMEOUT_EXIT_CODE = 124
MAX_DETAIL_LINES = 10
MAX_DETAIL_CHARS = 200
NO_LOCAL_DEVICES_HINT = (
    "Connect a device over USB or run `mobilerun device pair`; "
    "use `-t cloud` for cloud devices."
)

NO_CLOUD_DEVICES_HINT = (
    "Create or start a device in Mobilerun Cloud and check your sign-in."
)


ADB_HINT = (
    "adb was not found or is not running. Install Android SDK Platform-Tools "
    "(https://developer.android.com/studio/releases/platform-tools) "
    "and check `mobilerun doctor`."
)


def config_debug(path):
    """Read logging policy without creating or migrating configuration."""
    import yaml

    try:
        with path.open(encoding="utf-8") as stream:
            data = yaml.safe_load(stream)
        logging_config = data.get("logging") if isinstance(data, dict) else None
        return isinstance(logging_config, dict) and logging_config.get("debug") is True
    except (OSError, ValueError, yaml.YAMLError):
        return False


def local_device_hint(message, target="local"):
    """Add the recovery step for known local discovery errors."""
    lowered = message.lower()
    if any(
        text in lowered
        for text in (
            "no connected android devices",
            "no devices",
            "no device connected",
        )
    ):
        return (
            message
            + "\n"
            + (NO_CLOUD_DEVICES_HINT if target == "cloud" else NO_LOCAL_DEVICES_HINT)
        )
    if "unknown device" in lowered or ("device" in lowered and "not found" in lowered):
        command = (
            "mobilerun device list -t cloud"
            if target == "cloud"
            else "mobilerun device list"
        )
        return message + f"\nFind connected devices with `{command}`."
    return message


def _caused_by_interrupt(exc):
    return isinstance(exc, KeyboardInterrupt) or isinstance(
        exc.__cause__ or exc.__context__,
        KeyboardInterrupt,
    )


def read_secret(ctx, param, value):
    """Accept one secret line from stdin, without echoing it."""
    if ctx.resilient_parsing:
        return value
    if value == "-":
        stream = click.get_text_stream("stdin")
        try:
            value = (
                click.prompt(
                    param.human_readable_name,
                    hide_input=True,
                    err=True,
                    default="",
                    show_default=False,
                )
                if stream.isatty()
                else stream.readline()
            ).rstrip("\r\n")
        except (KeyboardInterrupt, click.Abort) as exc:
            if _caused_by_interrupt(exc):
                raise click.exceptions.Exit(130) from None
            raise click.ClickException(INPUT_CLOSED) from None
        if not value.strip():
            raise click.BadParameter(
                "stdin is empty; provide one secret line.", ctx=ctx, param=param
            )
    if value:
        ctx.meta.setdefault(SECRETS_KEY, []).append(value)
    return value


def redact(text, secrets):
    for secret in sorted(
        {value for value in secrets if value and len(value) >= MIN_REDACTABLE_SECRET},
        key=len,
        reverse=True,
    ):
        text = text.replace(secret, "[redacted]")
    return text


def redact_secrets(text, ctx):
    return redact(text, ctx.meta.get(SECRETS_KEY, ()))


class SecretFormatter(logging.Formatter):
    def __init__(self, ctx):
        super().__init__()
        self.ctx = ctx

    def format(self, record):
        return redact_secrets(super().format(record), self.ctx)


def input_allowed(no_input=False):
    return not no_input and sys.stdin.isatty()


def _sdk_error(exc):
    from mobilerun_sdk import APIConnectionError, APIStatusError

    while exc is not None:
        if isinstance(exc, (APIStatusError, APIConnectionError)):
            return exc
        exc = exc.__cause__
    return None


def _detail_lines(entries):
    """Render structured error details as bounded single-line JSON entries."""
    if isinstance(entries, dict):
        entries = [{key: value} for key, value in entries.items()]
    elif not isinstance(entries, list):
        entries = [entries]
    lines = [
        json.dumps(entry, ensure_ascii=False) for entry in entries[:MAX_DETAIL_LINES]
    ]
    lines = [
        line if len(line) <= MAX_DETAIL_CHARS else line[: MAX_DETAIL_CHARS - 1] + "…"
        for line in lines
    ]
    if len(entries) > MAX_DETAIL_LINES:
        lines.append(f"… {len(entries) - MAX_DETAIL_LINES} more")
    return lines


# Hints for statuses that need no credential or request lookup.
_STATUS_HINTS = {
    404: "Check the resource id with the corresponding list command.",
    409: "Check the resource state and resolve the conflict before retrying.",
    422: "Check the input fields and validation details.",
    429: "Wait before retrying; follow Retry-After when provided.",
}


def convert_api_error(exc):
    """Return safe text, JSON and method/path diagnostics for an SDK error."""
    from mobilerun_sdk import APIStatusError, APITimeoutError

    exc = _sdk_error(exc)
    if exc is None:
        return None
    request = exc.request
    from mobilerun_core.connection.cloud import BEARER_ENV_VAR, LEGACY_BEARER_ENV_VAR

    sensitive = [
        os.environ.get(name, "") for name in (BEARER_ENV_VAR, LEGACY_BEARER_ENV_VAR)
    ]
    ctx = click.get_current_context(silent=True)
    if ctx:
        sensitive.extend(ctx.meta.get(SECRETS_KEY, ()))
    authorization = request.headers.get("authorization", "")
    if authorization.lower().startswith("bearer "):
        sensitive.append(authorization[7:])

    def clean(value):
        return redact(" ".join(str(value).split()), sensitive)

    status = exc.status_code if isinstance(exc, APIStatusError) else None
    body = exc.body if isinstance(exc.body, dict) else {}
    first = (
        (body.get("errors") or [None])[0]
        if isinstance(body.get("errors"), list)
        else None
    )
    fields = tuple(
        entry for entry in (body, body.get("error"), first) if isinstance(entry, dict)
    )
    message = next(
        (
            entry[key]
            for entry in fields
            for key in ("detail", "title", "message")
            if isinstance(entry.get(key), str) and entry[key].strip()
        ),
        None,
    )
    code = next(
        (
            entry["code"]
            for entry in fields
            if isinstance(entry.get("code"), (str, int))
        ),
        None,
    )
    if message is None:
        if status is not None:
            message = exc.response.reason_phrase
        elif isinstance(exc, APITimeoutError):
            message = "Request timed out"
        else:
            message = "Could not connect to the API"
    message = clean(message or "API request failed")
    document = {
        "error": message,
        "status": status,
        "code": clean(code) if code is not None else None,
    }
    text = f"{message} (HTTP {status})" if status is not None else message
    details = next((entry["details"] for entry in fields if "details" in entry), None)
    if details is not None:
        # Keep structured details usable in JSON while applying the same secret
        # redaction as the top-level message to every nested string.
        def clean_details(value):
            if isinstance(value, dict):
                return {
                    redact(str(key), sensitive): clean_details(item)
                    for key, item in value.items()
                }
            if isinstance(value, list):
                return [clean_details(item) for item in value]
            return clean(value) if isinstance(value, str) else value

        document["details"] = clean_details(details)
        text += "\nDetails:\n" + "\n".join(_detail_lines(document["details"]))
    if status is not None and exc.response.headers.get("retry-after"):
        document["retryAfter"] = clean(exc.response.headers["retry-after"])
        text += f"\nRetry-After: {document['retryAfter']}"
    hint = None
    if status in {401, 403}:
        from mobilerun.cli.selection import (
            CLOUD_CREDENTIAL_LABELS,
            resolve_cloud_credential,
        )

        credential = resolve_cloud_credential()
        document["credential"] = credential.source
        if credential.source is None:
            hint = "Run `mobilerun auth login` or set MOBILERUN_API_KEY."
        elif status == 403:
            label = CLOUD_CREDENTIAL_LABELS[credential.source]
            hint = (
                f"The {label} is valid but not allowed to do this; "
                "check its scopes or the device owner."
            )
        elif credential.source == "env":
            hint = f"The key in {credential.env_var} was rejected. "
            if credential.saved_sign_in:
                hint += "A saved sign-in exists; unset the variable to use it."
            else:
                hint += "Check the key, or unset the variable and run `mobilerun auth login`."
        else:
            hint = "The saved sign-in was rejected or has expired. Run `mobilerun auth login`."
    elif status == 404 and "devices" in request.url.path.split("/"):
        hint = "Find device ids with `mobilerun device list -t cloud`."
    elif status is None:
        host = request.url.host
        if ":" in host:
            host = f"[{host}]"
        origin = f"{request.url.scheme}://{host}"
        if request.url.port is not None:
            origin += f":{request.url.port}"
        hint = (
            "Check the API URL from --api-url, MOBILERUN_BASE_URL or "
            f"MOBILERUN_API_BASE_URL: {clean(origin)}."
        )
    else:
        hint = _STATUS_HINTS.get(status)
    if hint:
        text += f"\n{hint}"
    diagnostic = f"{request.method} {clean(request.url.path)}"
    return text, document, diagnostic


_REMOVED_FLAGS = {
    "--base_url": "-u/--llm-url",
    "--api_base": "-u/--llm-url",
    "--cloud": "-t cloud",
    "--ios": "-P ios",
    "--debug": "-v",
    "--device-id": "-d",
    "--steps": "-s/--max-steps",
    "-pv": "--portal-version",
    "--control-backend": "--backend",
}


class HelpLayout:
    """Keep shared flags and complete command summaries consistent."""

    removed_flags = _REMOVED_FLAGS
    dash_hint = False

    def __init__(self, *args, dash_hint=False, removed_flags=None, **kwargs):
        self.dash_hint = dash_hint
        if removed_flags is not None:
            self.removed_flags = removed_flags
        kwargs.setdefault("context_settings", CONTEXT_SETTINGS)
        super().__init__(*args, **kwargs)

    def parse_args(self, ctx, args):
        legacy_cluster = "-pv" in args
        try:
            return super().parse_args(ctx, args)
        except click.NoSuchOption as exc:
            flag = (
                "-pv"
                if exc.option_name in {"p", "-p"} and legacy_cluster
                else exc.option_name
            )
            replacement = self.removed_flags.get(flag)
            if replacement:
                raise click.UsageError(
                    f"Removed option: {flag}. Use {replacement} instead.",
                    ctx,
                ) from None
            if self.dash_hint:
                exc.message += "\nPut `--` before arguments that start with a dash."
            raise

    def get_params(self, ctx):
        def rank(param):
            order = (
                "device",
                "target",
                "platform",
                "config_path",
                None,
                "api_url",
                "json_output",
                "verbose",
                "help",
            )
            return order.index(param.name if param.name in order else None)

        return sorted(super().get_params(ctx), key=rank)

    def get_short_help_str(self, limit=45):
        return self.short_help or " ".join(
            (self.help or "").split("\n\n", 1)[0].split()
        )


def _config_path(ctx):
    from mobilerun.config_manager import ConfigLoader

    try:
        return ConfigLoader.resolve_path(ctx.params.get("config_path"))
    except (OSError, ValueError):
        if ctx.command.name != "doctor":
            raise
        return ConfigLoader.get_user_config_path()


class Command(HelpLayout, click.Command):
    def invoke(self, ctx):
        ctx.ensure_object(dict)
        ctx.obj["stdout"] = sys.stdout
        ctx.obj["emitted"] = False
        if ctx.command.name != "completion" and ctx.params.get("verbose") is None:
            parent = ctx.parent
            while parent:
                if parent.params.get("verbose") is not None:
                    ctx.params["verbose"] = parent.params["verbose"]
                    break
                parent = parent.parent
        from mobilerun.log_handlers import configure_logging

        logger = logging.getLogger("mobilerun")
        previous = logger.handlers[:], logger.level, logger.propagate
        handler = logging.StreamHandler(sys.stderr)
        handler.setFormatter(SecretFormatter(ctx))
        try:
            # Libraries and OAuth flows may print progress directly.
            with redirect_stdout(sys.stderr):
                if ctx.command.name != "completion":
                    path = _config_path(ctx)
                    if ctx.params.get("verbose") is None:
                        ctx.params["verbose"] = config_debug(path)
                configure_logging(bool(ctx.params.get("verbose")), handler)
                return super().invoke(ctx)
        except (KeyboardInterrupt, asyncio.CancelledError):
            ctx.exit(130)
        except (EOFError, click.Abort) as exc:
            if _caused_by_interrupt(exc):
                ctx.exit(130)
            raise click.ClickException(INPUT_CLOSED) from None
        except click.exceptions.Exit:
            raise
        except Exception as exc:
            converted = convert_api_error(exc)
            if converted:
                text, document, diagnostic = converted
                if ctx.params.get("verbose"):
                    click.echo(diagnostic, err=True)
                exc = click.ClickException(text)
            else:
                if not isinstance(exc, click.ClickException):
                    if ctx.params.get("verbose"):
                        click.echo(
                            redact_secrets(traceback.format_exc(), ctx), err=True
                        )
                    exc = click.ClickException(str(exc) or type(exc).__name__)
                exc.message = local_device_hint(
                    redact_secrets(exc.message, ctx),
                    ctx.params.get("target", "local"),
                )
                document = {"error": exc.message}
            if (
                not isinstance(exc, click.UsageError)
                and ctx.params.get("json_output")
                and not ctx.obj["emitted"]
            ):
                emit(document, json_output=True)
            raise exc
        finally:
            logger.handlers, level, logger.propagate = previous
            logger.setLevel(level)


_RENAMED_COMMANDS = {
    "devices": ("mobilerun", "device", "list"),
    "whoami": ("mobilerun", "auth", "status"),
}


def _command_paths(command, path=("mobilerun",)):
    """Enumerate registered command paths without invoking callbacks."""
    yield path, command
    if isinstance(command, click.Group):
        for name, child in command.commands.items():
            if not child.hidden:
                yield from _command_paths(child, (*path, name))


def _follow(path, command, words):
    for word in words:
        if not isinstance(command, click.Group) or word not in command.commands:
            break
        path = (*path, word)
        command = command.commands[word]
    return path


class Group(HelpLayout, click.Group):
    command_class = Command
    group_class = type

    def __init__(self, *args, command_order=None, **kwargs):
        self.command_order = command_order
        super().__init__(*args, **kwargs)

    def list_commands(self, ctx):
        names = super().list_commands(ctx)
        if self.command_order:
            return [name for name in self.command_order if name in names] + [
                name for name in names if name not in self.command_order
            ]
        return names

    def resolve_command(self, ctx, args):
        try:
            return super().resolve_command(ctx, args)
        except click.UsageError as exc:
            if (
                not ctx.resilient_parsing
                and args
                and exc.message.startswith("No such command")
            ):
                matches = self.suggest_commands(ctx, args[0])
                if matches:
                    suggestions = ", ".join(
                        f"'{" ".join(_follow(path, command, args[1:]))}'"
                        for path, command in matches
                    )
                    exc.message += f" Did you mean {suggestions}?"
            raise

    def suggest_commands(self, ctx, name):
        paths = list(_command_paths(ctx.find_root().command))
        exact = [(path, command) for path, command in paths if path[-1] == name]
        if exact:
            return exact
        if name in _RENAMED_COMMANDS:
            return [
                (path, command)
                for path, command in paths
                if path == _RENAMED_COMMANDS[name]
            ]
        siblings = difflib.get_close_matches(
            name, self.list_commands(ctx), n=1, cutoff=0.6
        )
        if siblings:
            parent_path = next(path for path, command in paths if command is self)
            return [((*parent_path, siblings[0]), self.commands[siblings[0]])]
        closest = difflib.get_close_matches(
            name, [path[-1] for path, _ in paths], n=1, cutoff=0.6
        )
        if closest:
            return [
                next(
                    (path, command) for path, command in paths if path[-1] == closest[0]
                )
            ]
        return []


# The same declarations are reused everywhere, including groups.
no_input_option = click.option(
    "--no-input", is_flag=True, help="Never prompt for input."
)
verbose_option = click.option(
    "-v",
    "--verbose",
    is_flag=True,
    default=None,
    envvar="MOBILERUN_DEBUG",
    show_envvar=True,
    help="Enable verbose logs.",
)
config_option = click.option(
    "-c",
    "--config",
    "config_path",
    type=click.Path(dir_okay=False),
    envvar="MOBILERUN_CONFIG",
    show_envvar=True,
    help="Config file.",
)
device_option = click.option(
    "-d",
    "--device",
    envvar="MOBILERUN_DEVICE",
    show_envvar=True,
    help="ADB serial, Portal URL, or cloud device id.",
)
target_option = click.option(
    "-t",
    "--target",
    type=click.Choice(["local", "cloud"]),
    default="local",
    envvar="MOBILERUN_TARGET",
    show_envvar=True,
    show_default=True,
    help="Where to look for devices when no device is specified.",
)
platform_option = click.option(
    "-P",
    "--platform",
    type=click.Choice(["android", "ios"]),
    default=None,
    help="Device platform (otherwise use config).",
)
api_url_option = click.option(
    "--api-url",
    default=DEFAULT_API_URL,
    envvar=["MOBILERUN_BASE_URL", "MOBILERUN_API_BASE_URL"],
    show_envvar=True,
    show_default=True,
    help="Cloud API URL.",
)
auth_url_option = click.option(
    "--auth-url",
    default=DEFAULT_AUTH_URL,
    envvar="MOBILERUN_AUTH_URL",
    show_envvar=True,
    help="Mobilerun sign-in URL.",
)
tcp_option = click.option("--tcp/--no-tcp", default=None, help="Use local Android TCP.")
json_option = click.option(
    "-j", "--json", "json_output", is_flag=True, help="Print one JSON document."
)
model_option = click.option("-m", "--model", help="LLM model.")
llm_url_option = click.option("-u", "--llm-url", help="LLM API URL.")
max_steps_option = click.option("-s", "--max-steps", type=int, help="Maximum steps.")


def device_options(function):
    for option in (
        device_option,
        target_option,
        platform_option,
        config_option,
        api_url_option,
        verbose_option,
    ):
        function = option(function)
    return function


def coro(function):
    @wraps(function)
    def wrapper(*args, **kwargs):
        return asyncio.run(function(*args, **kwargs))

    return wrapper


def emit(value, *, json_output=False):
    """Write data to the original stdout, even inside a progress redirect."""
    ctx = click.get_current_context(silent=True)
    output = stdout()
    click.echo(json.dumps(value, default=str) if json_output else value, file=output)
    if ctx and ctx.obj is not None and json_output:
        ctx.obj["emitted"] = True


def _ui_cell(value):
    if isinstance(value, datetime):
        value = value.isoformat()
    return "".join(
        " " if unicodedata.category(char) in {"Cc", "Cf", "Zl", "Zp"} else char
        for char in str(value if value is not None else "")
    )


def emit_rows(headers, rows):
    """Print tab-separated data, adding a header only on terminal stdout."""
    output = stdout()

    def line(values):
        return "\t".join(_ui_cell(value) for value in values)

    if output.isatty():
        emit(line(headers))
    for row in rows:
        emit(line(row))


def stdout():
    ctx = click.get_current_context(silent=True)
    return ctx.obj.get("stdout", sys.stdout) if ctx and ctx.obj else sys.stdout


def examples(*lines, docs=None):
    text = "\b\nExamples:\n" + "\n".join("  " + line for line in lines)
    return text + (f"\n\nDocs: {docs}" if docs else "")


@contextmanager
def cloud_client(api_url):
    # Keep the SDK and core imports out of help, completion, and version startup.
    from mobilerun_core.connection.cloud import make_sdk_client

    from mobilerun.cli.selection import require_cloud_api_key

    client = make_sdk_client(require_cloud_api_key(), api_url)
    try:
        yield client
    finally:
        client.close()


def _issue_line(issue, prefix=""):
    message = issue.get("message", "")
    if issue.get("line") is not None:
        message = f"line {issue['line']}: {message}"
    elif isinstance(issue.get("field"), str):
        message = f"{issue['field'] or '(document)'}: {message}"
    repair = issue.get("repair")
    hint = repair.get("hint") if isinstance(repair, dict) else None
    if hint:
        message += f" — {hint}"
    return prefix + message


def print_issues(document):
    """Render a validation document: errors as lines, warnings with a prefix."""
    errors = document.get("errors")
    if isinstance(errors, list) and errors:
        for issue in errors:
            if isinstance(issue, dict):
                click.echo(_issue_line(issue), err=True)
            else:
                click.echo(str(issue), err=True)
    else:
        code = document.get("code")
        message = document.get("message", "")
        if code or message:
            click.echo(f"{code}: {message}" if code else message, err=True)
    warnings = document.get("warnings")
    for issue in warnings if isinstance(warnings, list) else []:
        if isinstance(issue, dict):
            click.echo(_issue_line(issue, "warning: "), err=True)


def refuse_existing(path, force):
    """Fail before any network call when the destination is taken."""
    if path.exists() and not force:
        raise click.ClickException(
            f"{path} already exists; use --force to overwrite it."
        )


def write_file(path, data, *, force):
    """Publish a complete file; without `force` only if the destination is free."""
    refuse_existing(path, force)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(
            dir=path.parent, prefix=".mobilerun-pull-", delete=False
        ) as stream:
            temporary = Path(stream.name)
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
        mask = os.umask(0)
        os.umask(mask)
        os.chmod(temporary, 0o666 & ~mask)
        if force:
            os.replace(temporary, path)
        else:
            # Linking publishes the complete file only if the destination is free.
            try:
                os.link(temporary, path)
            except OSError as exc:
                if exc.errno not in {
                    errno.EPERM,
                    errno.ENOTSUP,
                    errno.EOPNOTSUPP,
                    errno.EXDEV,
                }:
                    raise
                fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o666)
                with os.fdopen(fd, "wb") as stream:
                    stream.write(data)
                    stream.flush()
                    os.fsync(stream.fileno())
    except FileExistsError:  # lost the race after the pre-check
        raise click.ClickException(
            f"{path} already exists; use --force to overwrite it."
        ) from None
    except OSError as exc:
        raise click.ClickException(f"Cannot write {path}: {exc}") from None
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def all_pages(fetch):
    """Collect raw SDK response pages with the API's shared pagination shape."""
    items = []
    page = 1
    while True:
        result = fetch(page=page)
        items.extend(item for item in result.items if item is not None)
        if not result.pagination.has_next:
            return items
        page += 1


def _json_default(value):
    return value.isoformat() if isinstance(value, datetime) else str(value)


def print_model(item, json_output):
    """Render a response model as JSON or field/value rows."""
    document = item.model_dump(mode="json" if json_output else "python", by_alias=True)
    if json_output:
        emit(document, json_output=True)
        return
    emit_rows(
        ("FIELD", "VALUE"),
        (
            (
                key,
                (
                    json.dumps(value, default=_json_default)
                    if isinstance(value, (dict, list))
                    else value
                ),
            )
            for key, value in document.items()
        ),
    )


def print_models(items, json_output, headers, row):
    """Render response models as one JSON array or as rows."""
    if json_output:
        emit(
            [item.model_dump(mode="json", by_alias=True) for item in items],
            json_output=True,
        )
    else:
        emit_rows(headers, (row(item) for item in items))


def confirm_destructive(message, *, yes, no_input):
    """Use the same prompt and automation policy for every destructive command."""
    if yes:
        return
    if not input_allowed(no_input):
        raise click.UsageError(
            "This action requires --yes when input is unavailable or --no-input is set."
        )
    if not click.confirm(message, err=True):
        raise click.ClickException("Action cancelled.")
