"""R1: the Ledger's incremental Merkle root matches the pairwise tree exactly.

``Ledger.root_hash()`` keeps a frontier of complete subtrees and folds it, so an
append or a root read costs O(log n) hashing instead of rebuilding every level.
The fold must reproduce the pairwise duplicate-last tree the ledger shipped
with, byte for byte: a receipt sequence has exactly one root, and a different
root would silently invalidate every ``receipt_root_hash`` already handed to a
caller.
"""

from __future__ import annotations

import hashlib

import pytest

from ai.receipts.receipt import Ledger, ReceiptEnvelope


def _hash_pair(left: str, right: str) -> str:
    return hashlib.sha256((left + right).encode()).hexdigest()


def _reference_root(leaves: list[str]) -> str:
    """The pairwise tree: duplicate the last node at every odd level."""
    if not leaves:
        return hashlib.sha256(b"empty-ledger").hexdigest()
    level = list(leaves)
    while len(level) > 1:
        if len(level) % 2 == 1:
            level.append(level[-1])
        level = [_hash_pair(level[i], level[i + 1]) for i in range(0, len(level), 2)]
    return level[0]


def _receipt(prev_hash: str, payload: str) -> ReceiptEnvelope:
    return ReceiptEnvelope.compute(
        prev_hash=prev_hash,
        model_fingerprint="model-v1",
        prompt_hash=hashlib.sha256(f"prompt-{payload}".encode()).hexdigest(),
        output_hash=hashlib.sha256(f"output-{payload}".encode()).hexdigest(),
        fhe_ciphertext_hash=hashlib.sha256(f"cipher-{payload}".encode()).hexdigest(),
    )


@pytest.mark.parametrize("length", [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 15, 16, 17, 31, 32, 33, 64, 100, 257, 1000])
def test_incremental_root_matches_pairwise_tree(length: int) -> None:
    ledger = Ledger()
    leaves: list[str] = []
    previous = "0" * 64
    for index in range(length):
        receipt = _receipt(previous, f"turn-{index}")
        previous = receipt.receipt_hash
        ledger.append(receipt)
        leaves.append(receipt.receipt_hash)

    assert ledger.root_hash() == _reference_root(leaves)
    assert ledger.last_receipt_hash == (leaves[-1] if leaves else None)


def test_root_changes_with_every_append() -> None:
    ledger = Ledger()
    roots = [ledger.root_hash()]
    previous = "0" * 64
    for index in range(8):
        receipt = _receipt(previous, f"step-{index}")
        previous = receipt.receipt_hash
        ledger.append(receipt)
        roots.append(ledger.root_hash())

    assert len(set(roots)) == len(roots)


def test_verify_chain_still_reads_the_retained_envelopes() -> None:
    ledger = Ledger()
    previous = "0" * 64
    for index in range(4):
        receipt = _receipt(previous, f"audit-{index}")
        previous = receipt.receipt_hash
        ledger.append(receipt)

    assert ledger.verify_chain() is True
    assert len(ledger) == 4


def test_restore_on_a_populated_ledger_rebuilds_the_same_root(tmp_path) -> None:
    from ai.receipts.persistence import PersistentLedger, SQLiteReceiptStore

    ledger = PersistentLedger(SQLiteReceiptStore(tmp_path / "ledger.db"))
    previous = "0" * 64
    hashes: list[str] = []
    for index in range(5):
        receipt = _receipt(previous, f"restore-{index}")
        previous = receipt.receipt_hash
        hashes.append(receipt.receipt_hash)
        ledger.append(receipt)

    root_before = ledger.root_hash()
    assert ledger.restore() == 5
    assert ledger.root_hash() == root_before
    assert ledger.restore() == 5
    assert ledger.root_hash() == root_before
    assert ledger.last_receipt_hash == hashes[-1]
