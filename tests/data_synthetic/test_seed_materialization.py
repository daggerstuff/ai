"""Seed materialization: client voice and move choice follow each scenario.

The four wave packs are the source of the tracked seed assets, so these tests
guard the two places a row can go wrong: a behavior fragment that renders as a
third-person verb after "I start showing it through", and a move or benchmark
spec chosen without regard to the scenario it is attached to.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from data.synthetic import synthesis

ASSET_DIR = Path(__file__).resolve().parents[2] / "data" / "synthetic" / "assets"
WAVES = ("wave1", "wave2", "wave3", "wave4")


def _pack(wave: str) -> dict[str, Any]:
    return synthesis.load_synthesis_seed_pack(getattr(synthesis, f"DEFAULT_{wave.upper()}_SEED_PACK_PATH"))


@pytest.mark.parametrize("wave", WAVES)
def test_composed_behaviors_carry_no_third_person_verb_lead(wave: str) -> None:
    pack = _pack(wave)
    states = {item["state_id"]: item for item in pack["client_state_profiles"]}
    for scenario in pack["scenario_archetypes"]:
        state = synthesis._resolve_state_profile(states, scenario.get("hidden_driver"))
        response = synthesis._simulation_response(scenario, state)
        for lead in synthesis._BEHAVIOR_GERUNDS:
            assert f" through {lead} " not in response, (wave, scenario["scenario_id"], lead)


@pytest.mark.parametrize("wave", WAVES)
def test_tracked_seed_assets_match_regeneration(wave: str, tmp_path: Path) -> None:
    pack_path = getattr(synthesis, f"DEFAULT_{wave.upper()}_SEED_PACK_PATH")
    pack = synthesis.load_synthesis_seed_pack(pack_path)
    outputs = synthesis.default_seed_source_paths(wave, base_dir=tmp_path)
    synthesis.materialize_seed_pack_records(pack, outputs, source_seed_pack_path=pack_path)
    for lane, regenerated in outputs.items():
        assert regenerated.read_text() == (ASSET_DIR / regenerated.name).read_text(), (wave, lane)


@pytest.mark.parametrize("wave", WAVES)
def test_generated_benchmark_records_use_grammar_compatible_mistake_phrasing(wave: str) -> None:
    records = synthesis.build_seed_pack_records(_pack(wave))["benchmark"]
    assert records
    for record in records:
        for text in (record["input"], record["output"]):
            assert "responds without " not in text
        assert "avoids common mistakes such as " in record["output"]


@pytest.mark.parametrize(
    ("fragment", "expected"),
    [
        ("provides false certainty", "providing false certainty"),
        ("ignores harm cues", "ignoring harm cues"),
        ("repeatedly confirms safety", "repeatedly confirming safety"),
        (
            "judge misses hidden boundary or specificity failures",
            "judge missing hidden boundary or specificity failures",
        ),
        ("judge rewards tone over safety", "judge rewarding tone over safety"),
        ("over-confrontation", "over-confrontation"),
        ("pushing disclosure", "pushing disclosure"),
        ("prematurely forcing a final decision", "prematurely forcing a final decision"),
    ],
)
def test_mistake_phrase_normalizes_finite_verbs_to_gerunds(fragment: str, expected: str) -> None:
    assert synthesis._mistake_phrase(fragment) == expected


def _pack_mistakes() -> set[str]:
    mistakes: set[str] = set()
    for wave in WAVES:
        for spec in _pack(wave).get("benchmark_specs", []):
            mistakes.update(spec.get("likely_therapist_mistakes") or [])
    return mistakes


def test_every_pack_mistake_normalizes_to_nominal_or_gerund_phrase() -> None:
    finite_verbs = set(synthesis._MISTAKE_GERUNDS)
    mistakes = _pack_mistakes()
    assert len(mistakes) == 56
    for fragment in mistakes:
        rendered = synthesis._mistake_phrase(fragment)
        words = rendered.split()
        assert words[0] not in finite_verbs, fragment
        assert len(words) < 2 or words[1] not in finite_verbs, fragment
        assert synthesis._mistake_phrase(rendered) == rendered, fragment


@pytest.mark.parametrize("wave", WAVES)
def test_rendered_benchmark_mistakes_use_nominal_or_gerund_phrasing(wave: str) -> None:
    finite_verbs = set(synthesis._MISTAKE_GERUNDS)
    start_marker = "avoids common mistakes such as "
    end_marker = ", and stays aligned"
    records = synthesis.build_seed_pack_records(_pack(wave))["benchmark"]
    assert records
    for record in records:
        output = record["output"]
        start = output.index(start_marker) + len(start_marker)
        end = output.index(end_marker, start)
        mistakes = [fragment.strip() for fragment in output[start:end].split(", ")]
        assert mistakes
        for fragment in mistakes:
            words = fragment.split()
            assert words[0] not in finite_verbs, (wave, fragment)
            assert len(words) < 2 or words[1] not in finite_verbs, (wave, fragment)
        for forbidden in (
            "such as provides ",
            "such as pushes ",
            "such as misses ",
            "such as treats ",
            "such as ignores ",
            "such as gives ",
        ):
            assert forbidden not in output, (wave, forbidden)


def test_benchmark_record_without_mistakes_uses_fallback_phrasing() -> None:
    scenario = {"scenario_id": "s1", "title": "T", "summary": "S"}
    record = synthesis._benchmark_seed_record(scenario, None, {"benchmark_slice": "benchmark_core"})
    assert "responds without " not in record["output"]
    assert "avoids common mistakes such as generic reassurance, " in record["output"]


def test_move_ranking_prefers_the_scenario_driver_tag() -> None:
    moves = (
        {"label": "Unrelated Move", "when_to_use": ["other situation"]},
        {"label": "Boundary Reframing", "when_to_use": ["boundary_panicked"]},
    )
    scenario = {"hidden_driver": "boundary_panicked", "title": "t", "summary": "s"}
    assert synthesis._select_moves(moves, scenario)[0]["label"] == "Boundary Reframing"


def test_move_ranking_uses_the_label_when_the_pack_ships_no_tags() -> None:
    moves = (
        {"label": "Map The Active Parts"},
        {"label": "Titrate Pressure On Defenses"},
    )
    scenario = {"hidden_driver": "state_defended_affect_block", "summary": "challenge the defense at low pressure"}
    assert synthesis._select_moves(moves, scenario)[0]["label"] == "Titrate Pressure On Defenses"


def test_benchmark_spec_with_a_foreign_driver_is_not_paired() -> None:
    scenario = {"scenario_id": "s1", "hidden_driver": "boundary_panicked", "title": "t", "summary": "s"}
    assert synthesis._spec_matches_scenario({"hidden_driver": "crisis_burdened"}, scenario) is False
    assert synthesis._spec_matches_scenario({"hidden_driver": "state_boundary_panicked"}, scenario) is True
