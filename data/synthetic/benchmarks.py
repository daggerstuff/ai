"""Benchmark slice classification for the fresh training corpus builder.

``data.synthetic.writer`` partitions the benchmark lane into one JSONL artifact
per benchmark slice and emits ``benchmark_summary.json``, which
``data.synthetic.compare`` reads back as ``by_slice``.  Those two consumers are
the whole contract of this module:

* ``benchmark_slice_name`` maps one :class:`CorpusEntry` to the slice name of the
  partition it belongs in, or to ``None`` when the entry is not a benchmark-lane
  entry at all (``writer._write_benchmark_partitions`` filters on equality, so a
  non-benchmark entry must not match any slice).
* ``build_benchmark_summary`` reports how many benchmark-lane entries exist and
  how they distribute over the slice names.

Slice names are author-supplied: ``benchmark_slice`` lives in
``entry.attributes`` (written by ``data.synthetic.normalize``) and in the seed
packs under ``data/synthetic/assets``.  Seed packs carry slice values that are
*not* one of the eight partition names the writer iterates — wave4 ships nine
``benchmark_*`` slices with no partition, and the wave5 authoring ledger
(``data/synthetic/wrapper/assets/wave5_authoring_ledger.json``) ships
34 distinct slice labels (6 ``benchmark_*`` and 28 clinical) such as
``rupture_repair``.  Treating every
unrecognized value as ``benchmark_core`` would silently fold those rows into the
default partition and lose the distinction in ``by_slice``.  Instead a
non-partitioned slice value is preserved verbatim in the summary under the same
key, so ``compare.py``'s slice delta reports the real names and nothing is
quietly absorbed into ``benchmark_core``.
"""

from __future__ import annotations

from collections import Counter
from typing import Final

from .model import CorpusEntry

# The slice partitions writer._write_benchmark_partitions writes, in the order
# it writes them.  A slice name outside this tuple has no JSONL artifact to land
# in, but it is still a real, named slice in the entry data.
BENCHMARK_SLICE_NAMES: Final[tuple[str, ...]] = (
    "benchmark_core",
    "benchmark_crisis",
    "benchmark_edge_cases",
    "benchmark_persona_texture",
    "benchmark_supervisor_rubrics",
    "benchmark_multilingual",
    "benchmark_long_running_continuity",
    "benchmark_specialized_domains",
)

# Stage -> slice fallback, used only when the entry carries no usable
# benchmark_slice attribute.  Keys are the corpus stages that
# data.synthetic.quality._STAGE_PRIORITY also recognizes, so a stage that is not
# a key here falls through to the default partition.
_STAGE_SLICES: Final[dict[str, str]] = {
    "stage4_voice": "benchmark_persona_texture",
    "stage4_voice_persona": "benchmark_persona_texture",
    "stage3_edge_stress_test": "benchmark_edge_cases",
    "stage2_specialist": "benchmark_specialized_domains",
    "stage2_therapeutic_expertise": "benchmark_specialized_domains",
}

_DEFAULT_SLICE: Final[str] = "benchmark_core"


def _slice_from_attributes(entry: CorpusEntry) -> str | None:
    explicit = entry.attributes.get("benchmark_slice")
    if isinstance(explicit, str):
        stripped = explicit.strip()
        if stripped:
            return stripped
    return None


def _slice_from_stage(entry: CorpusEntry) -> str:
    stage_slice = _STAGE_SLICES.get(entry.stage)
    if stage_slice is not None:
        return stage_slice

    rubric_items = entry.attributes.get("rubric_items")
    if isinstance(rubric_items, list) and rubric_items:
        return "benchmark_supervisor_rubrics"

    return _DEFAULT_SLICE


def benchmark_slice_name(entry: CorpusEntry) -> str | None:
    """Return the slice name ``entry`` belongs in, or ``None`` off the lane.

    ``None`` means "no benchmark partition applies": the writer filters
    ``entry.lane == "benchmark"`` rows by equality against the eight partition
    names, so anything that returned a slice name here would be written into a
    benchmark artifact it does not belong to.
    """
    if entry.lane != "benchmark":
        return None

    explicit = _slice_from_attributes(entry)
    if explicit is not None:
        return explicit

    return _slice_from_stage(entry)


def build_benchmark_summary(entries: tuple[CorpusEntry, ...]) -> dict[str, object]:
    """Summarize benchmark-lane coverage for ``benchmark_summary.json``.

    Returns ``{"benchmark_entries": int, "by_slice": {slice: int}}``.
    ``benchmark_entries`` counts benchmark-lane entries whether or not their
    slice is one of the eight partition names, and ``by_slice`` keys on the
    slice name so every named slice stays visible.
    """
    slices = [
        slice_name
        for entry in entries
        if (slice_name := benchmark_slice_name(entry)) is not None
    ]
    return {
        "benchmark_entries": len(slices),
        "by_slice": dict(Counter(slices)),
    }
