"""
PIX-510 Task 4: Cross-Language Memory API
FastAPI service for memory operations (CRUD + search + scoring).

Endpoints:
  POST   /memories              Create memory block
  GET    /memories              Search/list memories
  GET    /memories/{id}         Get single memory
  PATCH  /memories/{id}         Update memory
  DELETE /memories/{id}         Delete memory
  POST   /memories/score        Score existing memory by id
  GET    /memories/trajectory   Session emotional trajectory

Acceptance: all CRUD, filtering by importance/emotion/date, p95 < 100ms.
OpenAPI spec auto-generated. TypeScript client mirrors 1:1.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Annotated, Any

from fastapi import Depends, FastAPI, HTTPException, Query, status
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from ai.research.emotion_classifier import EmotionClassificationResult, EmotionClassifier, EmotionTrajectory
from ai.research.importance_scorer import ImportanceScorer
from ai.research.schema import (
    ConsentGate,
    ConsolidationPhase,
    MemoryBlock,
    MemoryConsolidation,
    MemoryEmotions,
    MemoryGating,
    MemoryImportance,
    MemorySearchFilters,
    MemoryWriteInput,
    PIIStatus,
)

# ─── In-memory store ───────────────────────────────────────────────────────────


class MemoryStore:
    """Simple in-memory store — replace with Redis/PostgreSQL backend for production."""

    def __init__(self) -> None:
        self._store: dict[str, MemoryBlock] = {}
        self._index: dict[str, list[str]] = {}  # tenantId → list of ids

    def put(self, block: MemoryBlock) -> MemoryBlock:
        self._store[block.id] = block
        if block.tenant_id not in self._index:
            self._index[block.tenant_id] = []
        if block.id not in self._index[block.tenant_id]:
            self._index[block.tenant_id].append(block.id)
        return block

    def get(self, memory_id: str, tenant_id: str) -> MemoryBlock | None:
        block = self._store.get(memory_id)
        if block is None or block.tenant_id != tenant_id:
            return None
        return block

    def delete(self, memory_id: str, tenant_id: str) -> bool:
        block = self._store.get(memory_id)
        if block is None or block.tenant_id != tenant_id:
            return False
        del self._store[memory_id]
        if memory_id in self._index.get(tenant_id, []):
            self._index[tenant_id].remove(memory_id)
        return True

    def search(self, filters: MemorySearchFilters) -> list[MemoryBlock]:
        results: list[MemoryBlock] = []
        ids = self._index.get(filters.tenant_id, [])
        for mid in ids:
            block = self._store.get(mid)
            if block is None:
                continue

            if filters.session_id and block.session_id != filters.session_id:
                continue
            if filters.min_importance is not None and block.importance.raw < filters.min_importance:
                continue
            if filters.max_importance is not None and block.importance.raw > filters.max_importance:
                continue
            if filters.emotions and not any(
                c.lower() in [e.lower() for e in filters.emotions] for c in block.emotions.categories
            ):
                continue
            if filters.crisis_only and not block.gating.crisis_flag:
                continue
            if filters.date_from and block.timestamp < filters.date_from:
                continue
            if filters.date_to and block.timestamp > filters.date_to:
                continue
            if filters.consolidation_phases and block.consolidation.phase not in filters.consolidation_phases:
                continue

            results.append(block)

        results.sort(key=lambda b: b.importance.raw, reverse=True)
        offset = filters.offset or 0
        limit = filters.limit or 50
        return results[offset : offset + limit]

    @property
    def total_count(self) -> int:
        return sum(len(ids) for ids in self._index.values())


# ─── Dependency factories (overridable in tests) ──────────────────────────────


def get_store() -> MemoryStore:
    """Factory for MemoryStore. Override via app.dependency_overrides in tests."""
    return MemoryStore()


def get_scorer() -> ImportanceScorer:
    """Factory for ImportanceScorer. Override via app.dependency_overrides in tests."""
    return ImportanceScorer.from_env()


def get_classifier() -> EmotionClassifier:
    """Factory for EmotionClassifier. Override via app.dependency_overrides in tests."""
    return EmotionClassifier(mode="lexicon")


# ─── FastAPI app ──────────────────────────────────────────────────────────────

app = FastAPI(
    title="Pixelated Memory API",
    description="Cross-language memory service for therapeutic AI — PIX-510 Sprint 1",
    version="1.0.0",
    docs_url="/docs",
    redoc_url="/redoc",
    openapi_url="/openapi.json",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ─── Helpers ──────────────────────────────────────────────────────────────────


def _id() -> str:
    return f"mem_{int(time.time_ns() / 1_000_000):x}"


def _now() -> int:
    return int(time.time_ns() / 1_000_000)


def _has_crisis_signal(content: str) -> bool:
    """Keyword crisis screen over the write content.

    The keyword list is production-owned clinical policy: callers may only
    raise the flag, never lower it below this automatic classification
    (see ``_build_memory_block``).
    """
    crisis_keywords = ("suicide", "self-harm", "panic")
    content_lower = content.lower()
    return any(kw in content_lower for kw in crisis_keywords)


def _build_memory_block(
    input_data: MemoryWriteInput,
    emotions: MemoryEmotions | None,
    gating: MemoryGating | None,
    scorer: ImportanceScorer,
    classifier: EmotionClassifier,
) -> MemoryBlock:
    now = _now()

    if emotions is None:
        result = classifier.classify(input_data.content)
        emotions = MemoryEmotions(
            valence=result.valence,
            arousal=result.arousal,
            categories=result.categories,
        )
    if gating is None:
        gating = MemoryGating(
            pii_status=PIIStatus.ABSENT,
            crisis_flag=_has_crisis_signal(input_data.content),
            trauma_indicators=[],
            consent_gate=ConsentGate.OPEN,
        )
    elif _has_crisis_signal(input_data.content):
        # Gating is caller-supplied and therefore untrusted. Floor the crisis
        # flag at the automatic classification: a caller can raise it (a
        # conservative escalation) but can never suppress it.
        gating = gating.model_copy(update={"crisis_flag": True})

    block = MemoryBlock(
        id=_id(),
        tenant_id=input_data.tenant_id,
        session_id=input_data.session_id,
        content=input_data.content,
        timestamp=now,
        importance=MemoryImportance(raw=0, recency=0, relevance=0, emotional_weight=1, actionability=0.5),
        emotions=emotions,
        gating=gating,
        consolidation=MemoryConsolidation(
            phase=ConsolidationPhase.RAW,
            last_processed=now,
            rem_cycles=3,
            schema_references=[],
        ),
    )

    block.importance.raw = scorer.score(block)
    return block


def _trajectory_payload(
    session_id: str,
    results: list[MemoryBlock],
    emotion_results: list[EmotionClassificationResult],
    traj: EmotionTrajectory | None,
) -> dict[str, Any]:
    """Build the ``/memories/trajectory/{session_id}`` payload once, for both branches."""
    return {
        "sessionId": session_id,
        "memoryCount": len(results),
        "trend": traj.trend if traj is not None else "stable",
        "crisisIndicators": traj.crisis_indicators if traj is not None else [],
        "maxIntensity": traj.max_intensity if traj is not None else 0.0,
        "trajectory": (
            [
                {
                    "memoryId": b.id,
                    "valence": r.valence,
                    "arousal": r.arousal,
                    "dominance": r.dominance,
                }
                for b, r in zip(results, emotion_results, strict=False)
            ]
            if traj is not None
            else []
        ),
    }


# ─── Request/response models ──────────────────────────────────────────────────


class ScoreResponse(BaseModel):
    id: str
    importance: MemoryImportance
    components: dict[str, float]


class HealthResponse(BaseModel):
    status: str
    memory_count: int
    scorer_latency_ms: float
    classifier_latency_ms: float


class TenantScopeQuery(BaseModel):
    """Tenant scoping shared by memory endpoints."""

    tenant_id: str


class MemorySearchQuery(BaseModel):
    """Query-string filters for memory search."""

    tenant_id: str
    session_id: str | None = None
    min_importance: float | None = Field(default=None, ge=0.0, le=1.0)
    max_importance: float | None = Field(default=None, ge=0.0, le=1.0)
    emotions: str | None = None
    crisis_only: bool = False
    date_from: int | None = None
    date_to: int | None = None
    consolidation_phases: str | None = None
    limit: int = Field(default=50, ge=1, le=1000)
    offset: int = Field(default=0, ge=0)


class MemoryUpdateBody(BaseModel):
    """Patch fields for memory update."""

    content: str | None = None
    importance: float | None = None
    consolidation_phase: ConsolidationPhase | None = None


class MemoryScoreQuery(BaseModel):
    """Query-string fields for on-demand memory scoring."""

    tenant_id: str
    context: str = ""


class MemoryScoreBody(BaseModel):
    """Body fields for on-demand memory scoring."""

    memory_id: str


class TrajectoryQuery(BaseModel):
    """Query-string fields for session trajectory lookup."""

    tenant_id: str
    limit: int = Field(default=50, ge=1, le=500)


# ─── Type aliases for injected dependencies ───────────────────────────────────

StoreDep = Annotated[MemoryStore, Depends(get_store)]
ScorerDep = Annotated[ImportanceScorer, Depends(get_scorer)]
ClassifierDep = Annotated[EmotionClassifier, Depends(get_classifier)]


@dataclass(frozen=True)
class MemoryProcessors:
    """Scoring/classification pair injected together."""

    scorer: ImportanceScorer
    classifier: EmotionClassifier


def get_processors(
    scorer: ScorerDep,
    classifier: ClassifierDep,
) -> MemoryProcessors:
    return MemoryProcessors(scorer=scorer, classifier=classifier)


ProcessorsDep = Annotated[MemoryProcessors, Depends(get_processors)]


# ─── Endpoints ────────────────────────────────────────────────────────────────


@app.get("/health", response_model=HealthResponse, tags=["health"])
async def health(store: StoreDep, processors: ProcessorsDep):
    now = time.perf_counter()
    processors.scorer.benchmark(100)
    scorer_ms = (time.perf_counter() - now) * 1000

    now = time.perf_counter()
    processors.classifier.benchmark_latency("I feel anxious", n=100)
    classifier_ms = (time.perf_counter() - now) * 1000

    return HealthResponse(
        status="ok",
        memory_count=store.total_count,
        scorer_latency_ms=round(scorer_ms / 100, 4),
        classifier_latency_ms=round(classifier_ms / 100, 4),
    )


@app.post("/memories", response_model=MemoryBlock, status_code=status.HTTP_201_CREATED, tags=["memories"])
async def create_memory(
    input_data: MemoryWriteInput,
    store: StoreDep,
    processors: ProcessorsDep,
):
    """Create a new memory block. Auto-computes importance and emotion classification."""
    block = _build_memory_block(
        input_data,
        input_data.emotions,
        input_data.gating,
        processors.scorer,
        processors.classifier,
    )
    return store.put(block)


@app.get("/memories", response_model=list[MemoryBlock], tags=["memories"])
async def search_memories(
    query: Annotated[MemorySearchQuery, Query()],
    store: StoreDep,
):
    filters = MemorySearchFilters(
        tenant_id=query.tenant_id,
        session_id=query.session_id,
        min_importance=query.min_importance,
        max_importance=query.max_importance,
        emotions=[e.strip() for e in query.emotions.split(",")] if query.emotions else None,
        crisis_only=query.crisis_only,
        date_from=query.date_from,
        date_to=query.date_to,
        consolidation_phases=[ConsolidationPhase(p.strip()) for p in query.consolidation_phases.split(",")]
        if query.consolidation_phases
        else None,
        limit=query.limit,
        offset=query.offset,
    )
    return store.search(filters)


@app.get("/memories/{memory_id}", response_model=MemoryBlock, tags=["memories"])
async def get_memory(
    memory_id: str,
    query: Annotated[TenantScopeQuery, Query()],
    store: StoreDep,
):
    block = store.get(memory_id, query.tenant_id)
    if block is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Memory not found")
    return block


@app.patch("/memories/{memory_id}", response_model=MemoryBlock, tags=["memories"])
async def update_memory(
    memory_id: str,
    tenant: Annotated[TenantScopeQuery, Query()],
    store: StoreDep,
    processors: ProcessorsDep,
    patch: MemoryUpdateBody,
):
    block = store.get(memory_id, tenant.tenant_id)
    if block is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Memory not found")

    if patch.content is not None:
        block.content = patch.content
        result = processors.classifier.classify(patch.content)
        block.emotions = MemoryEmotions(
            valence=result.valence,
            arousal=result.arousal,
            categories=result.categories,
        )
        block.importance.raw = processors.scorer.score(block)

    if patch.importance is not None:
        block.importance.raw = min(max(patch.importance, 0.0), 1.0)

    if patch.consolidation_phase is not None:
        block.consolidation.phase = patch.consolidation_phase

    block.consolidation.last_processed = _now()
    return store.put(block)


@app.delete("/memories/{memory_id}", status_code=status.HTTP_204_NO_CONTENT, tags=["memories"])
async def delete_memory(
    memory_id: str,
    query: Annotated[TenantScopeQuery, Query()],
    store: StoreDep,
):
    deleted = store.delete(memory_id, query.tenant_id)
    if not deleted:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Memory not found")


@app.post("/memories/score", response_model=ScoreResponse, tags=["scoring"])
async def score_memory(
    query: Annotated[MemoryScoreQuery, Query()],
    store: StoreDep,
    scorer: ScorerDep,
    body: MemoryScoreBody,
):
    block = store.get(body.memory_id, query.tenant_id)
    if block is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Memory not found")

    block.importance.raw = scorer.score(block, query.context)
    components = scorer.score_components(block, query.context)

    return ScoreResponse(
        id=block.id,
        importance=MemoryImportance(
            raw=components["raw"],
            recency=components["recency"],
            relevance=components["relevance"],
            emotional_weight=components["emotionalWeight"],
            actionability=components["actionability"],
        ),
        components={
            "recency": components["recency"],
            "relevance": components["relevance"],
            "emotionalWeight": components["emotionalWeight"],
            "actionability": components["actionability"],
        },
    )


@app.get("/memories/trajectory/{session_id}", response_model=dict, tags=["trajectory"])
async def get_trajectory(
    session_id: str,
    query: Annotated[TrajectoryQuery, Query()],
    store: StoreDep,
    classifier: ClassifierDep,
):
    results = store.search(
        MemorySearchFilters(
            tenant_id=query.tenant_id,
            session_id=session_id,
            limit=query.limit,
            offset=0,
        )
    )

    if not results:
        return _trajectory_payload(session_id, results, [], None)

    emotion_results = [classifier.classify(b.content) for b in results]

    traj = classifier.session_trajectory(emotion_results)

    return _trajectory_payload(session_id, results, emotion_results, traj)


# ─── Entry point ──────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=8000)
