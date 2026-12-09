"""R1: Cryptographic receipts for audit trail.

Deterministic ReceiptEnvelope + Merkle-root Ledger.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from typing import Self


@dataclass(frozen=True, slots=True)
class ReceiptEnvelope:
    """Immutable receipt for a single inference turn."""

    prev_hash: str
    model_fingerprint: str
    prompt_hash: str
    output_hash: str
    fhe_ciphertext_hash: str
    receipt_hash: str = field(init=False)

    def __post_init__(self) -> None:
        # Deterministic hash over all fields
        content = (
            self.prev_hash + self.model_fingerprint + self.prompt_hash + self.output_hash + self.fhe_ciphertext_hash
        )
        object.__setattr__(self, "receipt_hash", hashlib.sha256(content.encode()).hexdigest())

    @classmethod
    def compute(
        cls,
        prev_hash: str,
        model_fingerprint: str,
        prompt_hash: str,
        output_hash: str,
        fhe_ciphertext_hash: str,
    ) -> Self:
        return cls(
            prev_hash=prev_hash,
            model_fingerprint=model_fingerprint,
            prompt_hash=prompt_hash,
            output_hash=output_hash,
            fhe_ciphertext_hash=fhe_ciphertext_hash,
        )

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), sort_keys=True)

    def to_dict(self) -> dict[str, str]:
        return {
            "prev_hash": self.prev_hash,
            "model_fingerprint": self.model_fingerprint,
            "prompt_hash": self.prompt_hash,
            "output_hash": self.output_hash,
            "fhe_ciphertext_hash": self.fhe_ciphertext_hash,
            "receipt_hash": self.receipt_hash,
        }

    @classmethod
    def from_dict(cls, data: dict[str, str]) -> Self:
        """Rebuild a receipt from its serialized fields.

        The stored ``receipt_hash`` is cross-checked against a recomputation;
        a mismatch raises ``ValueError`` (tamper detection on load).
        """
        receipt = cls(
            prev_hash=data["prev_hash"],
            model_fingerprint=data["model_fingerprint"],
            prompt_hash=data["prompt_hash"],
            output_hash=data["output_hash"],
            fhe_ciphertext_hash=data["fhe_ciphertext_hash"],
        )
        stored_hash = data.get("receipt_hash")
        if stored_hash is not None and stored_hash != receipt.receipt_hash:
            raise ValueError(f"receipt_hash mismatch for {receipt.receipt_hash!r}")
        return receipt

    @classmethod
    def from_json(cls, raw: str) -> Self:
        return cls.from_dict(json.loads(raw))


class Ledger:
    """Append-only Merkle-root ledger of receipts.

    The root is the duplicate-last pairwise tree: at every level whose node
    count is odd, the last node is paired with itself. It is computed from a
    frontier of complete subtrees (one per set bit of the receipt count), so
    ``append`` and ``root_hash`` cost O(log n) hashing instead of rebuilding
    every level per call — a request on a process-lifetime ledger no longer
    pays for the whole history.

    Retention is the append-only contract: every envelope stays in memory for
    the process lifetime (roughly 400 bytes per receipt) so that
    ``verify_chain``, iteration and audit export can reach it. A deployment
    that needs the chain to survive a restart or to bound its memory uses
    :mod:`ai.receipts.persistence`.
    """

    def __init__(self) -> None:
        self._receipts: list[ReceiptEnvelope] = []
        self._leaves: list[str] = []
        self._frontier: dict[int, str] = {}
        self._last_hash: str | None = None

    def _clear(self) -> None:
        """Drop every retained envelope and the derived root state."""
        self._receipts = []
        self._leaves = []
        self._frontier = {}
        self._last_hash = None

    def append(self, receipt: ReceiptEnvelope) -> None:
        self._receipts.append(receipt)
        self._leaves.append(receipt.receipt_hash)
        self._append_frontier(receipt.receipt_hash)

    def _append_frontier(self, leaf: str) -> None:
        """Merge ``leaf`` into the subtree frontier; O(log n)."""
        carry, level = leaf, 0
        while level in self._frontier:
            carry = hashlib.sha256((self._frontier.pop(level) + carry).encode()).hexdigest()
            level += 1
        self._frontier[level] = carry
        self._last_hash = leaf

    @property
    def last_receipt_hash(self) -> str | None:
        """Hash of the most recently appended receipt, or ``None`` if empty."""
        return self._last_hash

    def root_hash(self) -> str:
        if not self._frontier:
            return hashlib.sha256(b"empty-ledger").hexdigest()

        levels = sorted(self._frontier)
        root = self._frontier[levels[0]]
        level = levels[0]
        for current in levels[1:]:
            node = root
            for _ in range(current - level):
                node = hashlib.sha256((node + node).encode()).hexdigest()
            root = hashlib.sha256((self._frontier[current] + node).encode()).hexdigest()
            level = current + 1
        return root

    def __len__(self) -> int:
        return len(self._receipts)

    def __iter__(self):
        return iter(self._receipts)

    def verify_chain(self) -> bool:
        """Verify hash integrity and prev-hash linkage of every receipt.

        Genesis receipt may carry an arbitrary ``prev_hash`` (callers use
        ``"0"*64``); every later receipt must chain to its predecessor.
        An empty ledger is vacuously valid.
        """
        previous_hash: str | None = None
        for receipt in self._receipts:
            recomputed = ReceiptEnvelope.compute(
                prev_hash=receipt.prev_hash,
                model_fingerprint=receipt.model_fingerprint,
                prompt_hash=receipt.prompt_hash,
                output_hash=receipt.output_hash,
                fhe_ciphertext_hash=receipt.fhe_ciphertext_hash,
            )
            if recomputed.receipt_hash != receipt.receipt_hash:
                return False
            if previous_hash is not None and receipt.prev_hash != previous_hash:
                return False
            previous_hash = receipt.receipt_hash
        return True
