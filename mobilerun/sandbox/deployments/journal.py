"""Write-ahead receipt operations for a workflow cutover."""

import json

from mobilerun.models.billing import Billing

from ..models import Artifact, CutoverState, OwnershipReceipt
from ..receipts import ReceiptStore, checkpoint, sha256_hex, stage_key


class CutoverJournal:
    """Keep the latest receipt and its cutover progress together."""

    def __init__(
        self,
        store: ReceiptStore,
        receipt: OwnershipReceipt,
        artifact: Artifact,
        mode: Billing,
        state: CutoverState,
    ) -> None:
        self.store = store
        self.receipt = receipt
        self.artifact = artifact
        self.mode = mode
        self.state = state

    def save(self) -> None:
        self.receipt = checkpoint(self.store, self.receipt, self.state)

    def intent(self, stage: str) -> str:
        self.state["pending"] = stage
        self.save()
        # Include the full document so device/schema-only changes get new keys.
        identity: list[object] = [self.state["desired"], self.state["old_ids"]]
        if "retarget_generation" in self.state:
            identity.append(self.state["retarget_generation"])
        digest = sha256_hex(json.dumps(identity, sort_keys=True))
        key = stage_key(self.store.scope, self.receipt.name, digest, stage)
        self.receipt = self.store.record_stage(self.receipt, stage, key)
        return key

    def done(self, stage: str) -> None:
        self.state["done"].append(stage)
        self.state["pending"] = None
        self.save()
