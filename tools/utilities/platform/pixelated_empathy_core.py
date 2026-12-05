"""Compatibility shim for legacy ``pixelated_empathy_core`` imports.

The canonical module lives at ``tools.utilities.pixelated_empathy_core``.
This shim re-exports its public API so scripts inside
``tools/utilities/platform/`` that do ``from pixelated_empathy_core import ...``
keep working when this directory is first on ``sys.path``.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from tools.utilities.pixelated_empathy_core import (
    ClientPersonality,
    DifficultClientGenerator,
    DifficultClientProfile,
    DifficultyLevel,
    SessionObjective,
    SupervisorEvaluation,
    TherapistSkillAssessment,
    TrainingSession,
)

__all__ = [
    "ClientPersonality",
    "DifficultClientGenerator",
    "DifficultClientProfile",
    "DifficultyLevel",
    "SessionObjective",
    "SupervisorEvaluation",
    "TherapistSkillAssessment",
    "TrainingSession",
]
