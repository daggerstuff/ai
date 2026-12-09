from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any

from ai.pipelines.data_processing.journal.mcp.auth.authorization import AuthorizationHandler
from ai.pipelines.data_processing.journal.models.dataset_models import (
    AcquiredDataset,
    DatasetEvaluation,
    DatasetSource,
    EvaluationUpdate,
    IntegrationPlan,
    ResearchLog,
    ResearchProgress,
    ResearchSession,
)
from ai.pipelines.data_processing.journal.orchestrator.types import ProgressSnapshot, SessionState


@dataclass
class StubSessionBundle:
    """Bundled session fixtures for fake orchestrator and service stubs."""

    session: ResearchSession
    sources: list[DatasetSource] = field(default_factory=list)
    evaluations: list[DatasetEvaluation] = field(default_factory=list)
    acquisitions: list[AcquiredDataset] = field(default_factory=list)
    integration_plans: list[IntegrationPlan] = field(default_factory=list)
    report: dict[str, Any] | None = None


class AllowAllAuthorization(AuthorizationHandler):
    """Authorization handler that grants all requests (test only)."""

    async def authorize(
        self,
        _user: dict[str, Any],
        _resource: str,
        _action: str,
    ) -> bool:
        return True

    async def require_authorization(
        self,
        _user: dict[str, Any],
        _resource: str,
        _action: str,
    ) -> None:
        return None


class FakeOrchestrator:
    """Lightweight orchestrator stub for MCP integration and E2E tests."""

    def __init__(self, bundle: StubSessionBundle) -> None:
        self.session = bundle.session
        self.state = SessionState(
            sources=deepcopy(bundle.sources),
            evaluations=deepcopy(bundle.evaluations),
            access_requests=[],
            acquired_datasets=deepcopy(bundle.acquisitions),
            integration_plans=deepcopy(bundle.integration_plans),
        )
        self.progress = ResearchProgress(
            sources_identified=len(self.state.sources),
            datasets_evaluated=len(self.state.evaluations),
            access_established=len([d for d in self.state.acquired_datasets if d.storage_path]),
            datasets_acquired=len(self.state.acquired_datasets),
            integration_plans_created=len(self.state.integration_plans),
            last_updated=datetime.now(UTC),
        )
        self.history: list[ProgressSnapshot] = [
            ProgressSnapshot(
                timestamp=self.progress.last_updated or datetime.now(UTC),
                progress=self.progress,
                metrics={
                    "sources_identified": self.progress.sources_identified,
                    "datasets_evaluated": self.progress.datasets_evaluated,
                    "datasets_acquired": self.progress.datasets_acquired,
                },
            ),
        ]
        self.activity_log: list[ResearchLog] = [
            ResearchLog(
                timestamp=datetime.now(UTC),
                activity_type="session_start",
                description="Session initialized for testing",
                outcome="success",
            )
        ]
        self.error_log: list[dict[str, str]] = []
        self.report = bundle.report or {
            "report_id": f"report_{bundle.session.session_id}",
            "session_id": bundle.session.session_id,
            "report_type": "summary_report",
            "format": "json",
            "generated_date": datetime.now(UTC).isoformat(),
            "content": {"summary": "Test report"},
        }

    def _validate_session_id(self, session_id: str) -> None:
        if session_id != self.session.session_id:
            raise KeyError(session_id)

    def get_progress(self, session_id: str) -> ResearchProgress:
        self._validate_session_id(session_id)
        return self.progress

    def get_progress_history(self, session_id: str) -> list[ProgressSnapshot]:
        self._validate_session_id(session_id)
        return list(self.history)

    def get_session_state(self, session_id: str) -> SessionState:
        self._validate_session_id(session_id)
        return self.state

    def get_activity_log(self, session_id: str) -> list[ResearchLog]:
        self._validate_session_id(session_id)
        return list(self.activity_log)

    def get_error_log(self, session_id: str) -> list[dict[str, str]]:
        self._validate_session_id(session_id)
        return list(self.error_log)

    def generate_progress_report(self, session_id: str) -> dict[str, Any]:
        self._validate_session_id(session_id)
        return deepcopy(self.report)

    def update_sources(self, sources: list[DatasetSource]) -> None:
        self.state.sources = deepcopy(sources)
        self._update_progress_counts()

    def update_evaluations(self, evaluations: list[DatasetEvaluation]) -> None:
        self.state.evaluations = deepcopy(evaluations)
        self._update_progress_counts()

    def update_acquisitions(self, acquisitions: list[AcquiredDataset]) -> None:
        self.state.acquired_datasets = deepcopy(acquisitions)
        self._update_progress_counts()

    def update_integration_plans(self, plans: list[IntegrationPlan]) -> None:
        self.state.integration_plans = deepcopy(plans)
        self._update_progress_counts()

    def _update_progress_counts(self) -> None:
        self.progress.sources_identified = len(self.state.sources)
        self.progress.datasets_evaluated = len(self.state.evaluations)
        self.progress.datasets_acquired = len(self.state.acquired_datasets)
        self.progress.access_established = len([d for d in self.state.acquired_datasets if d.storage_path])
        self.progress.integration_plans_created = len(self.state.integration_plans)
        self.progress.last_updated = datetime.now(UTC)
        self.history.append(
            ProgressSnapshot(
                timestamp=self.progress.last_updated,
                progress=self.progress,
                metrics={
                    "sources_identified": self.progress.sources_identified,
                    "datasets_evaluated": self.progress.datasets_evaluated,
                    "datasets_acquired": self.progress.datasets_acquired,
                },
            )
        )


class FakeCommandHandlerService:
    """CommandHandlerService stub wired to the fake orchestrator."""

    def __init__(self, bundle: StubSessionBundle) -> None:
        self.session = deepcopy(bundle.session)
        self.sources = [deepcopy(source) for source in bundle.sources]
        self.evaluations = [deepcopy(evaluation) for evaluation in bundle.evaluations]
        self.acquisitions = [deepcopy(acquisition) for acquisition in bundle.acquisitions]
        self.integration_plans = [deepcopy(plan) for plan in bundle.integration_plans]
        self.report = deepcopy(bundle.report) if bundle.report else None
        self.orchestrator = FakeOrchestrator(
            StubSessionBundle(
                session=self.session,
                sources=self.sources,
                evaluations=self.evaluations,
                acquisitions=self.acquisitions,
                integration_plans=self.integration_plans,
                report=self.report,
            )
        )
        self._reports: dict[str, dict[str, Any]] = {}
        if self.orchestrator.report:
            self._reports[self.orchestrator.report["report_id"]] = deepcopy(self.orchestrator.report)

    # Session management -------------------------------------------------
    def create_session(
        self,
        target_sources: list[str],
        search_keywords: dict[str, list[str]],
        weekly_targets: dict[str, int] | None = None,
        session_id: str | None = None,
    ) -> ResearchSession:
        if session_id and session_id != self.session.session_id:
            self.session.session_id = session_id
        self.session.target_sources = target_sources
        self.session.search_keywords = search_keywords
        if weekly_targets is not None:
            self.session.weekly_targets = weekly_targets
        self.session.start_date = datetime.now(UTC)
        self.orchestrator.session = self.session
        self.orchestrator.state = SessionState()
        return self.session

    def list_sessions(self) -> list[ResearchSession]:
        return [self.session]

    def get_session(self, session_id: str) -> ResearchSession:
        if session_id != self.session.session_id:
            raise ValueError(f"Session {session_id} not found")
        return self.session

    def update_session(
        self,
        session_id: str,
        target_sources: list[str] | None = None,
        search_keywords: dict[str, list[str]] | None = None,
        weekly_targets: dict[str, int] | None = None,
        current_phase: str | None = None,
    ) -> ResearchSession:
        if session_id != self.session.session_id:
            raise ValueError(f"Session {session_id} not found")
        if target_sources is not None:
            self.session.target_sources = target_sources
        if search_keywords is not None:
            self.session.search_keywords = search_keywords
        if weekly_targets is not None:
            self.session.weekly_targets = weekly_targets
        if current_phase is not None:
            self.session.current_phase = current_phase
        return self.session

    def delete_session(self, session_id: str) -> None:
        if session_id != self.session.session_id:
            raise ValueError(f"Session {session_id} not found")

    # Discovery ----------------------------------------------------------
    def initiate_discovery(
        self,
        session_id: str,
        keywords: list[str],
        sources: Any,
    ) -> dict[str, Any]:
        self.orchestrator._validate_session_id(session_id)
        normalized_sources = sources
        if isinstance(normalized_sources, str):
            normalized_sources = [normalized_sources]
        self.session.target_sources = normalized_sources
        self.session.search_keywords = {"default": keywords}
        self.orchestrator.update_sources(self.sources)
        return {
            "session_id": session_id,
            "total_sources": len(self.sources),
        }

    def get_sources(self, session_id: str) -> list[DatasetSource]:
        self.orchestrator._validate_session_id(session_id)
        return deepcopy(self.sources)

    def get_source(self, session_id: str, source_id: str) -> DatasetSource:
        self.orchestrator._validate_session_id(session_id)
        for source in self.sources:
            if source.source_id == source_id:
                return deepcopy(source)
        raise ValueError(f"Source {source_id} not found")

    # Evaluation ---------------------------------------------------------
    def initiate_evaluation(
        self,
        session_id: str,
        source_ids: list[str] | None = None,
    ) -> dict[str, Any]:
        self.orchestrator._validate_session_id(session_id)
        evaluations = [
            evaluation for evaluation in self.evaluations if not source_ids or evaluation.source_id in source_ids
        ]
        self.orchestrator.update_evaluations(evaluations)
        return {
            "session_id": session_id,
            "evaluations": [
                {
                    "evaluation_id": f"eval_{evaluation.source_id}",
                    "source_id": evaluation.source_id,
                    "overall_score": evaluation.overall_score,
                }
                for evaluation in evaluations
            ],
        }

    def get_evaluations(self, session_id: str) -> list[DatasetEvaluation]:
        self.orchestrator._validate_session_id(session_id)
        return deepcopy(self.evaluations)

    def get_evaluation(self, session_id: str, evaluation_id: str) -> DatasetEvaluation:
        self.orchestrator._validate_session_id(session_id)
        source_id = evaluation_id.replace("eval_", "")
        for evaluation in self.evaluations:
            if evaluation.source_id == source_id:
                return deepcopy(evaluation)
        raise ValueError(f"Evaluation {evaluation_id} not found")

    def update_evaluation(
        self,
        session_id: str,
        evaluation_id: str,
        updates: EvaluationUpdate,
    ) -> DatasetEvaluation:
        evaluation = self.get_evaluation(session_id, evaluation_id)
        if updates.therapeutic_relevance is not None:
            evaluation.therapeutic_relevance = updates.therapeutic_relevance
        if updates.data_structure_quality is not None:
            evaluation.data_structure_quality = updates.data_structure_quality
        if updates.training_integration is not None:
            evaluation.training_integration = updates.training_integration
        if updates.ethical_accessibility is not None:
            evaluation.ethical_accessibility = updates.ethical_accessibility
        if updates.priority_tier is not None:
            evaluation.priority_tier = updates.priority_tier
        return evaluation

    # Acquisition --------------------------------------------------------
    def initiate_acquisition(
        self,
        session_id: str,
        source_ids: list[str] | None = None,
    ) -> dict[str, Any]:
        self.orchestrator._validate_session_id(session_id)
        acquisitions = [
            acquisition for acquisition in self.acquisitions if not source_ids or acquisition.source_id in source_ids
        ]
        self.orchestrator.update_acquisitions(acquisitions)
        return {
            "session_id": session_id,
            "acquired": [acquisition.source_id for acquisition in acquisitions],
        }

    def get_acquisitions(self, session_id: str) -> list[AcquiredDataset]:
        self.orchestrator._validate_session_id(session_id)
        return deepcopy(self.acquisitions)

    def get_acquisition(self, session_id: str, acquisition_id: str) -> AcquiredDataset:
        self.orchestrator._validate_session_id(session_id)
        source_id = acquisition_id.replace("acq_", "")
        for acquisition in self.acquisitions:
            if acquisition.source_id == source_id:
                return deepcopy(acquisition)
        raise ValueError(f"Acquisition {acquisition_id} not found")

    def update_acquisition(
        self,
        session_id: str,
        acquisition_id: str,
        status: str | None = None,
    ) -> AcquiredDataset:
        acquisition = self.get_acquisition(session_id, acquisition_id)
        if status == "completed":
            acquisition.storage_path = acquisition.storage_path or "/tmp/dataset.zip"
        return acquisition

    # Integration --------------------------------------------------------
    def initiate_integration(
        self,
        session_id: str,
        source_ids: list[str] | None = None,
        target_format: str = "chatml",
    ) -> dict[str, Any]:
        self.orchestrator._validate_session_id(session_id)
        plans = [plan for plan in self.integration_plans if not source_ids or plan.source_id in source_ids]
        for plan in plans:
            plan.dataset_format = target_format
        self.orchestrator.update_integration_plans(plans)
        return {
            "session_id": session_id,
            "plans": [{"source_id": plan.source_id, "target_format": target_format} for plan in plans],
        }

    def get_integration_plans(self, session_id: str) -> list[IntegrationPlan]:
        self.orchestrator._validate_session_id(session_id)
        return deepcopy(self.integration_plans)

    def get_integration_plan(self, session_id: str, plan_id: str) -> IntegrationPlan:
        self.orchestrator._validate_session_id(session_id)
        source_id = plan_id.replace("plan_", "")
        for plan in self.integration_plans:
            if plan.source_id == source_id:
                return deepcopy(plan)
        raise ValueError(f"Integration plan {plan_id} not found")

    # Reports ------------------------------------------------------------
    def generate_report(
        self,
        session_id: str,
        report_type: str,
        report_format: str,
        date_range: dict[str, str] | None = None,
    ) -> dict[str, Any]:
        self.orchestrator._validate_session_id(session_id)
        report = {
            "report_id": f"report_{session_id}_{report_type}",
            "session_id": session_id,
            "report_type": report_type,
            "format": report_format,
            "generated_date": datetime.now(UTC),
            "content": {
                "summary": f"{report_type} generated in {format}",
                "date_range": date_range,
            },
            "file_path": None,
        }
        self._reports[report["report_id"]] = deepcopy(report)
        return report

    def get_report(self, session_id: str, report_id: str) -> dict[str, Any]:
        self.orchestrator._validate_session_id(session_id)
        if report_id not in self._reports:
            raise ValueError(f"Report {report_id} not found")
        return deepcopy(self._reports[report_id])

    def list_reports(self, session_id: str) -> list[dict[str, Any]]:
        self.orchestrator._validate_session_id(session_id)
        return [deepcopy(report) for report in self._reports.values()]
