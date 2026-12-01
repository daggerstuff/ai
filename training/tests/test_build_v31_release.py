from __future__ import annotations

from training import build_v31_release as release


def test_the_runtime_shuffle_seed_matches_the_manifest_seed() -> None:
    assert release._Release.shuffle_seed == release.SHUFFLE_SEED
