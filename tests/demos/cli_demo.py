"""Tour the read-only Mobilerun CLI.

Run: python -m tests.demos.cli_demo
Needs: Mobilerun installed; login is needed for cloud commands.
Cost: free. No resources are created, modified, or deleted.
"""

import os
import re
import subprocess

# --- Change these ---
DEVICE_ID = None  # Optionally diagnose one Android device.

# 1. Help shows commands; running mobilerun alone opens an interactive menu.
print("In a terminal, run 'mobilerun' to open the interactive menu.", flush=True)

# 2. List account, devices, resources, workspace, credentials, billing, and plugins.
COMMANDS = [
    ["--help"],
    ["account", "status"],
    ["device", "list", "--json"],
    ["doctor", *([DEVICE_ID] if DEVICE_ID else [])],
    ["proxy", "list"],
    ["mailbox", "list"],
    ["number", "list"],
    ["webhook", "list"],
    ["workspace", "files", "list"],
    ["credentials", "list"],
    ["billing", "commands"],
    ["plugins", "list"],
    ["completion", "zsh", "--print"],
    ["mailbox", "create", "--help"],
    ["webhook", "get"],  # Missing required ID: a non-interactive usage error.
    ["doctor", "--debug"],
]
for command in COMMANDS:
    print("\n$ mobilerun " + " ".join(command), flush=True)
    result = subprocess.run(
        ["mobilerun", *command],
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
    )
    output = result.stdout + result.stderr
    if command == ["doctor", "--debug"]:
        output = "[Debug output hidden: it may contain private diagnostics.]\n"
    # URLs can contain signed tokens; never print them or the configured API key.
    output = re.sub(r"https?://[^\s\"']+", "[URL hidden]", output)
    api_key = os.environ.get("MOBILERUN_API_KEY")
    if api_key:
        output = output.replace(api_key, "[API key hidden]")
    print(output, end="" if output.endswith("\n") else "\n")
    print(f"exit: {result.returncode}", flush=True)

# 3. JSON output is machine-readable; diagnostics and prompts go to stderr.
print("--json writes JSON to stdout; inspect exit codes and stderr separately.")
print("Without a terminal, missing values fail; --yes approves supported actions.")
print("--debug enables diagnostic detail; use it carefully around private data.")
