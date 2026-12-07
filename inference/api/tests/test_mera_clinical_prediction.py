"""
Tests for PIX-3912: Mera Hierarchical Clinical Prediction endpoint.
"""

import sys

import pytest

from ai.inference.api.pixel_inference_service import (
    ClinicalPredictionRequest,
    ClinicalPredictionResponse,
    MeraClinicalPredictionEngine,
)

from . import _mera_stubs

# Restore the real inference_wrapper (or drop the mock) so later test modules
# that import it directly are not poisoned by this stub.
if _mera_stubs.REAL_INFERENCE_WRAPPER is not None:
    sys.modules["inference_wrapper"] = _mera_stubs.REAL_INFERENCE_WRAPPER
else:
    sys.modules.pop("inference_wrapper", None)


class TestMeraClinicalPredictionEngine:
    @pytest.fixture
    def engine(self):
        eng = MeraClinicalPredictionEngine()
        eng.initialize()
        return eng

    @pytest.mark.asyncio
    async def test_predict_returns_ranked_diagnoses(self, engine):
        req = ClinicalPredictionRequest(
            patient_presentation=(
                "Patient reports depressed mood, insomnia, poor concentration, and fatigue for 3 weeks."
            ),
            top_k=3,
        )
        resp = await engine.predict(req)
        assert isinstance(resp, ClinicalPredictionResponse)
        assert len(resp.ranked_diagnoses) == 3
        assert resp.inference_time_ms > 0
        assert resp.hierarchy_coverage > 100

        # Check ranking order
        for i, diag in enumerate(resp.ranked_diagnoses):
            assert diag.rank == i + 1
            assert diag.condition_id
            assert diag.condition_name
            assert 0.0 <= diag.final_score <= 1.0

    @pytest.mark.asyncio
    async def test_predict_with_evidence(self, engine):
        req = ClinicalPredictionRequest(
            patient_presentation=(
                "Patient reports depressed mood, insomnia, poor concentration, and fatigue for 3 weeks."
            ),
            top_k=5,
            include_evidence=True,
        )
        resp = await engine.predict(req)
        # At least one diagnosis should have evidence (conditions with symptom leaves)
        diagnoses_with_evidence = [d for d in resp.ranked_diagnoses if d.evidence]
        assert len(diagnoses_with_evidence) > 0
        for diag in diagnoses_with_evidence:
            for ev in diag.evidence:
                assert ev.finding_type
                assert ev.description

    @pytest.mark.asyncio
    async def test_predict_with_test_results(self, engine):
        req = ClinicalPredictionRequest(
            patient_presentation=(
                "Patient reports depressed mood, insomnia, poor concentration, and fatigue for 3 weeks."
            ),
            top_k=2,
            test_results=[
                {"name": "sleep_study", "value": "abnormal", "flag": "abnormal"},
            ],
        )
        resp = await engine.predict(req)
        assert len(resp.ranked_diagnoses) == 2

    def test_engine_status(self, engine):
        status = engine.get_status()
        assert status["initialized"] is True
        assert status["mera_available"] is True
        assert status["hierarchy_size"] > 100
