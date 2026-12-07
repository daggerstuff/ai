"""
PIX-510: Sprint 1 - Memory Schema & Unification
Canonical memory block schema for therapeutic AI system.

Python dataclass mirror of src/types/memory.ts — keep in sync.
JSON Schema: ai/research/schema.json
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from enum import StrEnum

from pydantic import AliasChoices, BaseModel, Field

# ─── Enumerations (must match TypeScript counterparts exactly) ────────────────


class PIIStatus(StrEnum):
    ABSENT = "absent"
    REDACTED = "redacted"
    PRESENT = "present"


class ConsentGate(StrEnum):
    OPEN = "open"
    RESTRICTED = "restricted"
    BLOCKED = "blocked"


class ConsolidationPhase(StrEnum):
    RAW = "raw"
    CONSOLIDATED = "consolidated"
    ARCHIVED = "archived"
    LATENT = "latent"
    FORGOTTEN = "forgotten"


# ─── Nested value objects ──────────────────────────────────────────────────────


class MemoryImportance(BaseModel):
    """Importance scoring breakdown — mirrors MemoryImportance in memory.ts"""

    raw: float = Field(ge=0.0, le=1.0, description="Computed composite score")
    recency: float = Field(ge=0.0, le=1.0, description="Exponential decay factor (τ=7d)")
    relevance: float = Field(ge=0.0, le=1.0, description="Cosine similarity to query")
    emotional_weight: float = Field(
        validation_alias=AliasChoices("emotional_weight", "emotionalWeight"),
        serialization_alias="emotionalWeight",
        ge=1.0,
        le=5.0,
        description="Crisis multiplier (1.0=normal, 5.0=crisis)",
    )
    actionability: float = Field(ge=0.0, le=1.0, description="Goal-relevance score")
    reverie_potential: float = Field(
        validation_alias=AliasChoices("reverie_potential", "reveriePotential"),
        serialization_alias="reveriePotential",
        default=0.0,
        ge=0.0,
        le=1.0,
        description="Potential for subconscious surfacing as reverie",
    )

    model_config = {"populate_by_name": True, "serialize_by_alias": True}


class MemoryEmotions(BaseModel):
    """Emotional tagging — mirrors MemoryEmotions in memory.ts"""

    valence: float = Field(ge=-1.0, le=1.0, description="Negative to positive affect")
    arousal: float = Field(ge=0.0, le=1.0, description="Calm to intense activation")
    categories: list[str] = Field(
        default_factory=list,
        description="Plutchik wheel: joy, sadness, anger, fear, surprise, disgust, trust, anticipation",
    )


class MemoryGating(BaseModel):
    """Safety and consent gating metadata — mirrors MemoryGating in memory.ts"""

    pii_status: PIIStatus = Field(
        default=PIIStatus.ABSENT,
        validation_alias=AliasChoices("pii_status", "piiStatus"),
        serialization_alias="piiStatus",
    )
    crisis_flag: bool = Field(
        default=False, validation_alias=AliasChoices("crisis_flag", "crisisFlag"), serialization_alias="crisisFlag"
    )
    trauma_indicators: list[str] = Field(
        validation_alias=AliasChoices("trauma_indicators", "traumaIndicators"),
        serialization_alias="traumaIndicators",
        default_factory=list,
    )
    consent_gate: ConsentGate = Field(
        default=ConsentGate.OPEN,
        validation_alias=AliasChoices("consent_gate", "consentGate"),
        serialization_alias="consentGate",
    )

    model_config = {"populate_by_name": True, "serialize_by_alias": True}


class MemoryConsolidation(BaseModel):
    """Consolidation / lifecycle state — mirrors MemoryConsolidation in memory.ts"""

    phase: ConsolidationPhase = ConsolidationPhase.RAW
    last_processed: int = Field(
        validation_alias=AliasChoices("last_processed", "lastProcessed"),
        serialization_alias="lastProcessed",
        ge=0,
        description="Unix timestamp ms",
    )
    rem_cycles: int = Field(
        validation_alias=AliasChoices("rem_cycles", "remCycles"),
        serialization_alias="remCycles",
        ge=0,
        description="Remaining consolidation cycles",
    )
    schema_references: list[str] = Field(
        validation_alias=AliasChoices("schema_references", "schemaReferences"),
        serialization_alias="schemaReferences",
        default_factory=list,
        description="Prior schema version pointers",
    )
    reverie_eligible: bool = Field(
        validation_alias=AliasChoices("reverie_eligible", "reverieEligible"),
        serialization_alias="reverieEligible",
        default=False,
        description="Whether this memory can surface as a reverie",
    )
    reverie_phase: str = Field(
        validation_alias=AliasChoices("reverie_phase", "reveriePhase"),
        serialization_alias="reveriePhase",
        default="dormant",
        description="Reverie lifecycle phase: dormant|seeded|surfacing|active|fading",
    )

    model_config = {"populate_by_name": True, "serialize_by_alias": True}


# ─── Primary entity ────────────────────────────────────────────────────────────


class MemoryBlock(BaseModel):
    """
    Canonical memory block — all fields required for tenant isolation and safety.
    Mirrors MemoryBlock interface in src/types/memory.ts
    """

    id: str
    tenant_id: str = Field(validation_alias=AliasChoices("tenant_id", "tenantId"), serialization_alias="tenantId")
    session_id: str = Field(validation_alias=AliasChoices("session_id", "sessionId"), serialization_alias="sessionId")
    content: str
    timestamp: int = Field(ge=0, description="Unix timestamp ms")

    importance: MemoryImportance = Field(
        default_factory=lambda: MemoryImportance(
            raw=0.0, recency=0.0, relevance=0.0, emotional_weight=1.0, actionability=0.0, reverie_potential=0.0
        )
    )
    emotions: MemoryEmotions = Field(default_factory=lambda: MemoryEmotions(valence=0.0, arousal=0.0, categories=[]))
    gating: MemoryGating = Field(
        default_factory=lambda: MemoryGating(
            pii_status=PIIStatus.ABSENT,
            crisis_flag=False,
            trauma_indicators=[],
            consent_gate=ConsentGate.OPEN,
        )
    )
    consolidation: MemoryConsolidation = Field(
        default_factory=lambda: MemoryConsolidation(
            phase=ConsolidationPhase.RAW,
            last_processed=0,
            rem_cycles=0,
            schema_references=[],
            reverie_eligible=False,
            reverie_phase="dormant",
        )
    )

    model_config = {
        "populate_by_name": True,
        "serialize_by_alias": True,
        "json_schema_extra": {
            "example": {
                "id": "mem_01HX4...",
                "tenantId": "tenant_abc",
                "sessionId": "sess_xyz",
                "content": "Client expressed anxiety about upcoming session transition",
                "timestamp": 1715600000000,
                "importance": {
                    "raw": 0.72,
                    "recency": 0.85,
                    "relevance": 0.91,
                    "emotionalWeight": 2.0,
                    "actionability": 0.65,
                    "reveriePotential": 0.0,
                },
                "emotions": {
                    "valence": -0.3,
                    "arousal": 0.7,
                    "categories": ["anxiety", "fear"],
                },
                "gating": {
                    "piiStatus": "absent",
                    "crisisFlag": False,
                    "traumaIndicators": [],
                    "consentGate": "open",
                },
                "consolidation": {
                    "phase": "raw",
                    "lastProcessed": 1715600000000,
                    "remCycles": 3,
                    "schemaReferences": [],
                    "reverieEligible": False,
                    "reveriePhase": "dormant",
                },
            }
        },
    }


# ─── Supporting types ─────────────────────────────────────────────────────────


class MemoryRef(BaseModel):
    """Lightweight memory reference for search results and listings."""

    id: str
    tenant_id: str = Field(validation_alias=AliasChoices("tenant_id", "tenantId"), serialization_alias="tenantId")
    session_id: str = Field(validation_alias=AliasChoices("session_id", "sessionId"), serialization_alias="sessionId")
    content: str  # Truncated / redacted
    timestamp: int
    importance_raw: float = Field(alias="importance.raw", serialization_alias="importance.raw", ge=0.0, le=1.0)
    emotions_valence: float = Field(alias="emotions.valence", serialization_alias="emotions.valence", ge=-1.0, le=1.0)
    crisis_flag: bool = Field(
        validation_alias=AliasChoices("crisis_flag", "crisisFlag", "gating.crisisFlag"),
        serialization_alias="gating.crisisFlag",
    )

    model_config = {"populate_by_name": True, "serialize_by_alias": True}


class MemorySearchFilters(BaseModel):
    """Search and query filter parameters."""

    tenant_id: str = Field(validation_alias=AliasChoices("tenant_id", "tenantId"), serialization_alias="tenantId")
    session_id: str | None = Field(
        default=None, validation_alias=AliasChoices("session_id", "sessionId"), serialization_alias="sessionId"
    )
    min_importance: float | None = Field(
        validation_alias=AliasChoices("min_importance", "minImportance"),
        serialization_alias="minImportance",
        default=None,
        ge=0.0,
        le=1.0,
    )
    max_importance: float | None = Field(
        validation_alias=AliasChoices("max_importance", "maxImportance"),
        serialization_alias="maxImportance",
        default=None,
        ge=0.0,
        le=1.0,
    )
    emotions: list[str] | None = None
    crisis_only: bool = Field(
        default=False, validation_alias=AliasChoices("crisis_only", "crisisOnly"), serialization_alias="crisisOnly"
    )
    date_from: int | None = Field(
        validation_alias=AliasChoices("date_from", "dateFrom"), serialization_alias="dateFrom", default=None, ge=0
    )
    date_to: int | None = Field(
        validation_alias=AliasChoices("date_to", "dateTo"), serialization_alias="dateTo", default=None, ge=0
    )
    consolidation_phases: list[ConsolidationPhase] | None = Field(
        default=None,
        validation_alias=AliasChoices("consolidation_phases", "consolidationPhases"),
        serialization_alias="consolidationPhases",
    )
    limit: int = Field(default=50, ge=1, le=1000)
    offset: int = Field(default=0, ge=0)

    model_config = {"populate_by_name": True, "serialize_by_alias": True}


class MemoryWriteInput(BaseModel):
    """Memory write input — id is server-generated if omitted."""

    tenant_id: str = Field(validation_alias=AliasChoices("tenant_id", "tenantId"), serialization_alias="tenantId")
    session_id: str = Field(validation_alias=AliasChoices("session_id", "sessionId"), serialization_alias="sessionId")
    content: str
    emotions: MemoryEmotions | None = None
    gating: MemoryGating | None = None

    model_config = {"populate_by_name": True, "serialize_by_alias": True}


@dataclass
class ScoringWeights:
    """
    Importance scoring weights — mirrors ScoringWeights in memory.ts.
    Configurable via environment variables.
    """

    alpha: float = 0.25  # recency weight
    beta: float = 0.25  # relevance weight
    gamma: float = 0.30  # emotional weight
    delta: float = 0.20  # actionability weight
    decay_tau_days: float = 7.0  # exponential decay time constant

    @classmethod
    def from_env(cls) -> ScoringWeights:
        import os

        return cls(
            alpha=float(os.environ.get("MEMORY_SCORE_ALPHA", "0.25")),
            beta=float(os.environ.get("MEMORY_SCORE_BETA", "0.25")),
            gamma=float(os.environ.get("MEMORY_SCORE_GAMMA", "0.30")),
            delta=float(os.environ.get("MEMORY_SCORE_DELTA", "0.20")),
            decay_tau_days=float(os.environ.get("MEMORY_DECAY_TAU_DAYS", "7.0")),
        )

    def compute_importance(
        self,
        recency: float,
        relevance: float,
        emotional_weight: float,
        actionability: float,
    ) -> float:
        """Compute composite importance score using weighted formula."""
        raw = (
            self.alpha * recency
            + self.beta * relevance
            + self.gamma * (emotional_weight / 5.0)  # normalise to [0,1]
            + self.delta * actionability
        )
        return round(min(raw, 1.0), 6)

    @staticmethod
    def decay_factor(age_seconds: float, tau_days: float = 7.0) -> float:
        """Exponential decay: e^(-age / tau)."""
        tau_seconds = tau_days * 86400
        return math.exp(-age_seconds / tau_seconds)
