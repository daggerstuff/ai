"""Guard-rail: ``inference/services/database.py`` must refuse to store PHI unencrypted.

The dedup campaign deleted the shadow ``services/`` tier in favour of
``inference/services/`` because the two copies diverged in exactly one security
control. The shadow tier's ``_encrypt_phi`` replaced this failing branch::

    if os.environ.get("NODE_ENV") == "production":
        raise RuntimeError("PHI_ENCRYPTION_KEY not set in production. ...")

with a bare comment and then proceeded to write ``_insecure_mode=True``
payloads. Deleting the shadow tier only preserves the control if the surviving
copy still raises, and nothing in the repository asserted that before this
file, so the property is pinned here rather than left to re-emergence by copy.

``TestProductionRefusal`` pins the raise, ``TestDevelopmentFallback`` pins the
deliberate dev-only path it falls back to, ``TestKeyHandling`` pins that a
validly configured deploy does not sit on that branch, and
``TestShadowTierIsGone`` pins that the refused twin stays deleted.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from inference.services import database

#: A base64-encoded 32-byte key, the shape ``_encrypt_phi`` decodes and length-checks.
_VALID_KEY = "AAECAwQFBgcICQoLDA0ODxAREhMUFRYXGBkaGxwdHh8="

#: The message the survivor must raise; the shadow tier dropped it entirely.
_REFUSAL_MESSAGE = "PHI_ENCRYPTION_KEY not set in production"


@pytest.fixture
def database_module(monkeypatch: pytest.MonkeyPatch) -> Any:
    """The ``database`` module with PHI_ENCRYPTION_KEY and NODE_ENV unset.

    ``_encrypt_phi`` reads both environment variables at call time, so a test
    can re-arm either branch after importing the module.
    """
    monkeypatch.delenv("PHI_ENCRYPTION_KEY", raising=False)
    monkeypatch.delenv("NODE_ENV", raising=False)

    return database


class TestProductionRefusal:
    """The S1 property: production without a key must not encrypt-or-store."""

    def test_raises_in_production_without_key(self, database_module: Any, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("NODE_ENV", "production")

        service = database_module.DatabaseService("mongodb://localhost:27017")

        with pytest.raises(RuntimeError, match=_REFUSAL_MESSAGE):
            service._encrypt_phi({"session_notes": "synthetic"})

    def test_raises_rather_than_writing_insecure_payload(
        self, database_module: Any, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The refused path must not silently produce a storable document.

        The shadow tier's replacement branch set ``_insecure_mode=True`` and
        returned, so an except-less caller would have persisted plaintext PHI.
        """
        monkeypatch.setenv("NODE_ENV", "production")

        service = database_module.DatabaseService("mongodb://localhost:27017")

        with pytest.raises(RuntimeError):
            service._encrypt_phi({"session_notes": "synthetic"})

    def test_empty_key_also_refuses(self, database_module: Any, monkeypatch: pytest.MonkeyPatch) -> None:
        """An empty-string key is falsy, so it must take the refusal branch."""
        monkeypatch.setenv("NODE_ENV", "production")
        monkeypatch.setenv("PHI_ENCRYPTION_KEY", "")

        service = database_module.DatabaseService("mongodb://localhost:27017")

        with pytest.raises(RuntimeError, match=_REFUSAL_MESSAGE):
            service._encrypt_phi({"session_notes": "synthetic"})

    def test_production_check_is_evaluated_at_encryption_time(
        self, database_module: Any, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """NODE_ENV is read inside ``_encrypt_phi``, not only in ``__init__``."""
        monkeypatch.setenv("NODE_ENV", "development")

        service = database_module.DatabaseService("mongodb://localhost:27017")
        # Development permits the fallback path.
        payload = service._encrypt_phi({"session_notes": "synthetic"})
        assert payload["_insecure_mode"] is True

        # Flipping NODE_ENV afterwards must re-arm the refusal.
        monkeypatch.setenv("NODE_ENV", "production")
        with pytest.raises(RuntimeError, match=_REFUSAL_MESSAGE):
            service._encrypt_phi({"session_notes": "synthetic"})


class TestDevelopmentFallback:
    """The deliberate non-production path, which must stay clearly marked."""

    def test_marks_payload_insecure(self, database_module: Any, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("NODE_ENV", "development")

        service = database_module.DatabaseService("mongodb://localhost:27017")
        payload = service._encrypt_phi({"session_notes": "synthetic"})

        assert payload["_insecure_mode"] is True
        assert "_encryption_timestamp" in payload
        assert payload["session_notes"] == "synthetic"

    def test_does_not_raise_outside_production(self, database_module: Any, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("NODE_ENV", "test")

        service = database_module.DatabaseService("mongodb://localhost:27017")
        payload = service._encrypt_phi({"session_notes": "synthetic"})

        assert payload["_insecure_mode"] is True


class TestKeyHandling:
    """A correctly configured deploy must not take the insecure branch."""

    def test_valid_key_encrypts_without_insecure_marker(
        self, database_module: Any, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("PHI_ENCRYPTION_KEY", _VALID_KEY)
        monkeypatch.setenv("NODE_ENV", "production")

        service = database_module.DatabaseService("mongodb://localhost:27017")
        payload = service._encrypt_phi({"session_notes": "synthetic"})

        assert "_insecure_mode" not in payload
        assert payload["ciphertext"] != ""
        assert payload["_encrypted"] is True
        assert payload["_encryption_algorithm"] == "AES-256-GCM"

    def test_key_is_read_from_the_environment(self, database_module: Any, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("PHI_ENCRYPTION_KEY", _VALID_KEY)
        service = database_module.DatabaseService("mongodb://localhost:27017")
        assert service._encryption_key == _VALID_KEY


class TestShadowTierIsGone:
    """The deleted twin must stay deleted: its absence is the control's guard.

    The ``services/`` package was removed by the same commit that added this
    file. The guard is deliberately expressed against the filesystem rather than
    as a ``ModuleNotFoundError`` assertion so it stays meaningful on the
    pre-delete tree as well.
    """

    def test_shadow_database_is_not_on_disk(self) -> None:
        repo_root = Path(__file__).resolve().parents[3]

        assert not (repo_root / "services" / "database.py").exists()
        assert not (repo_root / "qa" / "services" / "ingestion" / "gate.py").exists()

    def test_surviving_database_is_on_disk(self) -> None:
        repo_root = Path(__file__).resolve().parents[3]

        assert (repo_root / "inference" / "services" / "database.py").is_file()
        assert (repo_root / "inference" / "services" / "ingestion" / "gate.py").is_file()
