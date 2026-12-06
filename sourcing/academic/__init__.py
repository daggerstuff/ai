"""
Academic Sourcing Engine for Pixelated Empathy AI Training Data Expansion

Unified module for acquiring psychology and therapy books/papers from:
- API sources (ArXiv, Semantic Scholar, CrossRef)
- Publisher integrations (APA, Springer, Oxford, etc.)
- Web scraping fallback (Google Scholar)

This consolidates:
- ai/pipelines/orchestrator/sourcing/academic_sourcing.py
- ai/scripts/acquire_academic_psychology_books.py
- ai/sourcing/academic/ (original OOP design)
"""

# Note: The following modules are planned but not yet implemented in the directory structure:
# from .metadata_extraction.metadata_extractor import MetadataExtractor
# from .anonymization.anonymizer import ContentAnonymizer
from pipelines.data_processing.academic.anonymization.anonymizer import AnonymizationResult, ContentAnonymizer

# API Integration
from pipelines.data_processing.academic.api.main import app as academic_sourcing_api

# DOI Resolution
from pipelines.data_processing.academic.doi_resolution.doi_resolver import DOIResolver, DOISearcher
from pipelines.data_processing.academic.metadata_extraction.metadata_extractor import (
    ExtractedMetadata,
    MetadataExtractor,
)
from pipelines.data_processing.academic.publishers.apa_publisher import APAPublisher
from pipelines.data_processing.academic.publishers.base_publisher import BasePublisher, BookContent, BookFormat
from pipelines.data_processing.academic.publishers.cambridge_publisher import CambridgePublisher
from pipelines.data_processing.academic.publishers.elsevier_publisher import ElsevierPublisher
from pipelines.data_processing.academic.publishers.oxford_publisher import OxfordPublisher
from pipelines.data_processing.academic.publishers.springer_publisher import SpringerPublisher
from pipelines.data_processing.academic.publishers.taylor_francis_publisher import TaylorFrancisPublisher
from pipelines.data_processing.academic.publishers.wiley_publisher import WileyPublisher
from pipelines.data_processing.academic.therapy_dataset_sourcing import (
    ConversationFormat,
    DatasetMetadata,
    DatasetSource,
    TherapyDatasetSourcing,
    find_therapy_datasets,
)

from .academic_sourcing import (
    AcademicSourcingEngine,
    BookMetadata,
    SourceType,
    SourcingStrategy,
    create_academic_sourcing_engine,
)

__all__ = [
    "APAPublisher",
    # API
    "academic_sourcing_api",
    # Main engine
    "AcademicSourcingEngine",
    "AnonymizationResult",
    # Publisher base classes
    "BasePublisher",
    "BookContent",
    "BookFormat",
    "BookMetadata",
    "CambridgePublisher",
    "ContentAnonymizer",
    "ConversationFormat",
    "DOIResolver",
    # DOI Resolution
    "DOISearcher",
    "DatasetMetadata",
    "DatasetSource",
    "ElsevierPublisher",
    "ExtractedMetadata",
    "MetadataExtractor",
    "OxfordPublisher",
    "SourceType",
    "SourcingStrategy",
    "SpringerPublisher",
    "TaylorFrancisPublisher",
    # Therapy dataset sourcing
    "TherapyDatasetSourcing",
    "WileyPublisher",
    "create_academic_sourcing_engine",
    "find_therapy_datasets",
    "get_all_publishers",
    # Utility functions
    "get_publisher",
]


def get_publisher(publisher_name: str) -> BasePublisher:
    """Get a publisher instance by name"""
    publisher_map = {
        "apa": APAPublisher(),
        "elsevier": ElsevierPublisher(),
        "springer": SpringerPublisher(),
        "wiley": WileyPublisher(),
        "oup": OxfordPublisher(),
        "oxford": OxfordPublisher(),
        "cambridge": CambridgePublisher(),
        "taylor_francis": TaylorFrancisPublisher(),
    }
    if publisher := publisher_map.get(publisher_name.lower()):
        return publisher
    raise ValueError(f"Publisher '{publisher_name}' not implemented yet")


def get_all_publishers() -> list[BasePublisher]:
    """Get all available publisher instances"""
    return [
        APAPublisher(),
        ElsevierPublisher(),
        SpringerPublisher(),
        WileyPublisher(),
        OxfordPublisher(),
        CambridgePublisher(),
        TaylorFrancisPublisher(),
    ]
