"""
Unified Discovery Service

Implements the DiscoveryServiceProtocol to provide a unified interface
for discovering dataset sources from multiple platforms.
"""

import logging
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from ai.pipelines.data_processing.journal.discovery.deduplication import Deduplicator
from ai.pipelines.data_processing.journal.discovery.doaj_client import DOAJClient
from ai.pipelines.data_processing.journal.discovery.pubmed_client import PubMedClient
from ai.pipelines.data_processing.journal.discovery.repository_clients import (
    ClinicalTrialsClient,
    DryadClient,
    ZenodoClient,
)
from ai.pipelines.data_processing.journal.models.dataset_models import DatasetSource, ResearchSession
from ai.pipelines.data_processing.journal.orchestrator.types import DiscoveryServiceProtocol

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class DiscoveryClients:
    """Optional preconfigured client dependencies for DiscoveryService."""

    pubmed_client: PubMedClient | None = None
    doaj_client: DOAJClient | None = None
    dryad_client: DryadClient | None = None
    zenodo_client: ZenodoClient | None = None
    clinical_trials_client: ClinicalTrialsClient | None = None
    deduplicator: Deduplicator | None = None


class DiscoveryService(DiscoveryServiceProtocol):
    """Unified discovery service for multiple academic sources."""

    def __init__(
        self,
        config: dict | None = None,
        clients: DiscoveryClients | None = None,
    ):
        """Initialize discovery service."""
        self.config = config or {}
        injected = clients or DiscoveryClients()

        # Initialize clients
        discovery_config = self.config.get("discovery", {})

        # PubMed client
        pubmed_config = discovery_config.get("pubmed", {})
        self.pubmed_client = injected.pubmed_client or PubMedClient(
            api_key=pubmed_config.get("api_key"),
            base_url=pubmed_config.get("base_url", "https://eutils.ncbi.nlm.nih.gov/entrez/eutils"),
            search_limit=pubmed_config.get("search_limit", 100),
        )

        # DOAJ client
        doaj_config = discovery_config.get("doaj", {})
        self.doaj_client = injected.doaj_client or DOAJClient(
            base_url=doaj_config.get("base_url", "https://doaj.org/api/v2"),
        )

        # Repository clients
        repos_config = discovery_config.get("repositories", {})

        dryad_config = repos_config.get("dryad", {})
        self.dryad_client = injected.dryad_client or DryadClient(
            base_url=dryad_config.get("base_url", "https://datadryad.org/api/v2"),
        )

        zenodo_config = repos_config.get("zenodo", {})
        self.zenodo_client = injected.zenodo_client or ZenodoClient(
            base_url=zenodo_config.get("base_url", "https://zenodo.org/api"),
        )

        clinical_trials_config = repos_config.get("clinical_trials", {})
        self.clinical_trials_client = injected.clinical_trials_client or ClinicalTrialsClient(
            base_url=clinical_trials_config.get("base_url", "https://clinicaltrials.gov/api/v2"),
        )

        # Deduplicator
        self.deduplicator = injected.deduplicator or Deduplicator()

    @staticmethod
    def _extract_keywords(search_keywords: Any) -> tuple[list[str], list[str]]:
        if isinstance(search_keywords, dict):
            raw_therapeutic = search_keywords.get("therapeutic", [])
            raw_dataset = search_keywords.get("dataset", [])
            therapeutic = (
                raw_therapeutic if isinstance(raw_therapeutic, list) else ([raw_therapeutic] if raw_therapeutic else [])
            )
            dataset = raw_dataset if isinstance(raw_dataset, list) else ([raw_dataset] if raw_dataset else [])
            return therapeutic + dataset, therapeutic
        if isinstance(search_keywords, list):
            return search_keywords, search_keywords
        return [], []

    @staticmethod
    def _safe_discover(label: str, discover_fn: Callable[[], list[DatasetSource]]) -> list[DatasetSource]:
        try:
            sources = discover_fn()
            logger.info(f"Found {len(sources)} sources from {label}")
            return sources
        except Exception as e:
            logger.error(f"Error discovering from {label}: {e}", exc_info=True)
            return []

    def discover_sources(self, session: ResearchSession) -> list[DatasetSource]:
        """
        Discover dataset sources for the given research session.

        Args:
            session: ResearchSession with target sources and search keywords

        Returns:
            List of discovered DatasetSource objects
        """
        all_sources: list[DatasetSource] = []
        target_sources = session.target_sources or []
        all_keywords, therapeutic_keywords = self._extract_keywords(session.search_keywords or {})

        logger.info(f"Starting discovery for sources: {target_sources}, keywords: {all_keywords}")

        providers: list[tuple[tuple[str, ...], str, Callable[[], list[DatasetSource]]]] = [
            (("pubmed", "pubmed_central"), "PubMed", lambda: self._discover_pubmed(all_keywords)),
            (("doaj",), "DOAJ", lambda: self._discover_doaj(all_keywords, therapeutic_keywords)),
            (("dryad",), "Dryad", lambda: self._discover_dryad(all_keywords)),
            (("zenodo",), "Zenodo", lambda: self._discover_zenodo(all_keywords)),
            (
                ("clinical_trials", "clinicaltrials"),
                "ClinicalTrials.gov",
                lambda: self._discover_clinical_trials(all_keywords),
            ),
        ]
        for aliases, label, fn in providers:
            if any(alias in target_sources for alias in aliases):
                all_sources.extend(self._safe_discover(label, fn))

        if all_sources:
            all_sources = self.deduplicator.deduplicate(all_sources)

        logger.info(f"Total unique sources discovered: {len(all_sources)}")
        return all_sources

    def _discover_pubmed(self, keywords: list[str]) -> list[DatasetSource]:
        """Discover sources from PubMed Central."""
        if not keywords:
            keywords = ["therapy", "counseling", "psychotherapy"]

        return self.pubmed_client.search(
            keywords=keywords,
            max_results=self.config.get("discovery", {}).get("pubmed", {}).get("search_limit", 100),
        )

    def _discover_doaj(self, keywords: list[str], therapeutic_keywords: list[str]) -> list[DatasetSource]:
        """Discover sources from DOAJ."""
        if not keywords and not therapeutic_keywords:
            keywords = ["therapy", "counseling", "psychotherapy"]
            therapeutic_keywords = keywords

        return self.doaj_client.search_articles(
            keywords=keywords,
            therapeutic_keywords=therapeutic_keywords,
            max_results=100,
        )

    def _discover_dryad(self, keywords: list[str]) -> list[DatasetSource]:
        """Discover sources from Dryad."""
        if not keywords:
            keywords = ["therapy", "counseling", "psychotherapy"]

        return self.dryad_client.search(keywords=keywords, max_results=100)

    def _discover_zenodo(self, keywords: list[str]) -> list[DatasetSource]:
        """Discover sources from Zenodo."""
        if not keywords:
            keywords = ["therapy", "counseling", "psychotherapy"]

        return self.zenodo_client.search(keywords=keywords, max_results=100)

    def _discover_clinical_trials(self, keywords: list[str]) -> list[DatasetSource]:
        """Discover sources from ClinicalTrials.gov."""
        if not keywords:
            keywords = ["therapy", "counseling", "psychotherapy"]

        return self.clinical_trials_client.search(
            keywords=keywords,
            condition="Mental Health",
            status="COMPLETED",
            max_results=100,
        )
