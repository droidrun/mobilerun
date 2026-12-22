"""Create, inspect, update and delete a cloud vault credential.

Run: python tests/demos/vault_demo.py
Needs: a Mobilerun login (MOBILERUN_API_KEY or mobilerun account login).
Cost: free. Deletes the uniquely named credential it creates.
"""

from uuid import uuid4

from mobilerun_core import Mobilerun
from mobilerun_core.errors import CloudCredentialsRequired

# --- Change these ---
PACKAGE = "ai.mobilerun.demo"
NAME = f"demo-{uuid4().hex}"  # Unique so cleanup never deletes an existing entry.
PASSWORD = "demo-vault-secret"  # Replace only in a private environment.
UPDATED_PASSWORD = "demo-vault-secret-updated"

# 1. Open a logged-in session; the account vault stores the credential.
try:
    with Mobilerun() as run:
        try:
            # 2. Save a credential and list packages without printing values.
            vault = run.credentials.upsert(PACKAGE, NAME, {"password": PASSWORD})
            print("Saved credential.")
            print("Vault packages:", [item.id for item in run.credentials.list()])

            # 3. Connect by package and inspect field metadata or look up a Secret.
            vault = run.credentials.connect(PACKAGE)
            print("Credential names:", vault.credential_names)
            print(
                "Fields:",
                [
                    entry.fields
                    for entry in vault.entries
                    if entry.credential_name == NAME
                ],
            )
            secret = vault.lookup(NAME, field="password")
            print("Credential loaded without revealing its value.")

            # 4. Change one field; cloud tasks must use vault references, not values.
            vault.update(NAME, "password", UPDATED_PASSWORD)
            print("Updated password field.")
        finally:
            # 5. Recover by package even if save succeeded but its response failed.
            try:
                vault = run.credentials.connect(PACKAGE)
            except LookupError:
                print("No package to clean up.")
            else:
                if NAME in vault.credential_names:
                    vault.delete(NAME)
                    print("Deleted demo credential.")
except CloudCredentialsRequired:
    print("Log in with `mobilerun account login` or set MOBILERUN_API_KEY.")
