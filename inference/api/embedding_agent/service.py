"""
Embedding Agent Service - Core business logic for embedding operations.

This service wraps the ClinicalKnowledgeEmbedder and provides:
- Single and batch text embedding
- Similarity search across clinical knowledge
- Caching and performance optimization
- GPU acceleration support
"""

import hashlib
import logging
import random
import time
import uuid
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from threading import Lock
from typing import TYPE_CHECKING, Any, ClassVar

from ai.tools.utilities.torch_proxy import torch

if TYPE_CHECKING:
    from sentence_transformers import SentenceTransformer as _SentenceTransformerType

try:
    import numpy as np

    NUMPY_AVAILABLE = True
except ImportError:
    NUMPY_AVAILABLE = False

try:
    from sentence_transformers import SentenceTransformer

    TRANSFORMERS_AVAILABLE = True
except ImportError:
    TRANSFORMERS_AVAILABLE = False

try:
    import importlib.util

    FAISS_AVAILABLE = importlib.util.find_spec("faiss") is not None
except Exception:
    FAISS_AVAILABLE = False

from .models import (
    BatchEmbeddingItem,
    BatchEmbeddingRequest,
    BatchEmbeddingResponse,
    EmbeddingAgentConfig,
    EmbeddingAgentStatus,
    EmbeddingModel,
    EmbeddingRequest,
    EmbeddingResponse,
    KnowledgeType,
    KnowledgeUpsertRequest,
    KnowledgeUpsertResponse,
    SimilarityMatch,
    SimilaritySearchRequest,
    SimilaritySearchResponse,
)
from .qdrant_store import KnowledgeUpsertRecord, QdrantKnowledgeStore

# Try to import the clinical knowledge embedder
try:
    import sys

    sys.path.insert(0, str(Path(__file__).parent.parent.parent / "pixel"))

    from data.clinical_knowledge_embedder import (
        ClinicalKnowledgeEmbedder,
        EmbeddingConfig,
        KnowledgeItem,
    )

    CLINICAL_EMBEDDER_AVAILABLE = True
except ImportError:
    CLINICAL_EMBEDDER_AVAILABLE = False
    ClinicalKnowledgeEmbedder = None
    EmbeddingConfig = None
    KnowledgeItem = None

logger = logging.getLogger(__name__)


class EmbeddingAgentService:
    """
    Core service for embedding operations.

    Provides text embedding, batch embedding, and similarity search
    capabilities with caching, GPU support, and performance tracking.
    """

    # Model dimension mappings
    MODEL_DIMENSIONS: ClassVar = {
        EmbeddingModel.MINILM_L6_V2: 384,
        EmbeddingModel.MINILM_L12_V2: 384,
        EmbeddingModel.MPNET_BASE_V2: 768,
        EmbeddingModel.BGE_SMALL: 384,
        EmbeddingModel.BGE_BASE: 768,
        EmbeddingModel.CLINICAL_BERT: 768,
    }

    def __init__(
        self,
        config: EmbeddingAgentConfig | None = None,
        project_root: Path | None = None,
        qdrant_store: QdrantKnowledgeStore | None = None,
    ):
        """
        Initialize the embedding agent service.

        Args:
            config: Configuration for the embedding agent
            project_root: Root path for loading clinical knowledge
            qdrant_store: Optional preconfigured Qdrant store (for custom/test clients)
        """
        self.config = config or EmbeddingAgentConfig()
        self.project_root = project_root or Path(__file__).parent.parent.parent.parent

        # Threading lock for thread-safe operations
        self._lock = Lock()

        # Statistics tracking
        self._start_time = datetime.now(UTC)
        self._requests_processed = 0
        self._total_response_time_ms = 0.0
        self._last_request_at: datetime | None = None

        # Embedding cache
        self._embedding_cache: dict[str, tuple[list[float], str]] = {}

        # Initialize models
        self._embedding_model: _SentenceTransformerType | None = None
        self._clinical_embedder: Any | None = None
        self._faiss_index = None
        self._knowledge_items: list[Any] = []
        self._qdrant_store: QdrantKnowledgeStore | None = qdrant_store

        # Load model on initialization
        self._initialize_model()
        if self._qdrant_store is None:
            self._initialize_qdrant_store()

        logger.info(f"EmbeddingAgentService initialized with model: {self.config.model_name}")

    def _initialize_qdrant_store(self) -> None:
        """Initialize the persistent Qdrant store when enabled in config."""
        if not self.config.use_qdrant:
            return
        try:
            self._qdrant_store = QdrantKnowledgeStore(
                url=self.config.qdrant_url or "http://localhost:6333",
                api_key=self.config.qdrant_api_key,
                collection_name=self.config.qdrant_collection,
                embedding_dimension=self.config.embedding_dimension,
            )
            logger.info(f"Configured Qdrant store on collection {self.config.qdrant_collection}")
        except Exception as e:
            logger.warning(f"Failed to initialize Qdrant store, using in-memory fallback: {e}")
            self._qdrant_store = None

    def _initialize_model(self) -> None:
        """Initialize the embedding model."""
        if not TRANSFORMERS_AVAILABLE:
            logger.warning("sentence-transformers not available. Running in mock mode.")
            return

        try:
            device = "cuda" if self.config.use_gpu else "cpu"

            # Check CUDA availability if GPU requested
            if self.config.use_gpu:
                try:
                    if not torch.cuda.is_available():
                        logger.warning("GPU requested but CUDA not available. Falling back to CPU.")
                        device = "cpu"
                except ImportError:
                    logger.warning("PyTorch not available. Cannot check GPU. Using CPU.")
                    device = "cpu"

            self._embedding_model = SentenceTransformer(self.config.model_name.value, device=device)

            # Update dimension from actual model
            actual_dim = self._embedding_model.get_sentence_embedding_dimension()
            if actual_dim is not None and actual_dim != self.config.embedding_dimension:
                logger.info(
                    "Updating embedding dimension from "
                    f"{self.config.embedding_dimension} "
                    f"to {actual_dim} based on loaded model"
                )
                self.config = self.config.model_copy(update={"embedding_dimension": int(actual_dim)})

            logger.info(
                f"Loaded embedding model: {self.config.model_name.value} on {device} with dimension {actual_dim}"
            )

        except Exception as e:
            logger.error(f"Failed to load embedding model: {e}")
            self._embedding_model = None

    def _initialize_clinical_embedder(self) -> None:
        """Initialize the clinical knowledge embedder if available."""
        if not CLINICAL_EMBEDDER_AVAILABLE:
            logger.warning("ClinicalKnowledgeEmbedder not available")
            return

        try:
            if EmbeddingConfig is None or ClinicalKnowledgeEmbedder is None:
                logger.warning("EmbeddingConfig or ClinicalKnowledgeEmbedder is None")
                return

            embedding_config = EmbeddingConfig(
                model_name=self.config.model_name.value,
                batch_size=self.config.batch_size,
                max_length=self.config.max_text_length,
                normalize_embeddings=self.config.normalize_embeddings,
                cache_embeddings=self.config.cache_embeddings,
                embedding_dimension=self.config.embedding_dimension,
            )

            self._clinical_embedder = ClinicalKnowledgeEmbedder(
                config=embedding_config,
                project_root=self.project_root,
            )

            logger.info("ClinicalKnowledgeEmbedder initialized")

        except Exception as e:
            logger.error(f"Failed to initialize clinical embedder: {e}")

    def _get_text_hash(self, text: str) -> str:
        """Generate a hash for caching purposes."""
        return hashlib.sha256(text.encode("utf-8")).hexdigest()

    def _generate_embedding_id(self) -> str:
        """Generate a unique embedding ID."""
        return f"emb_{uuid.uuid4().hex[:16]}"

    def _update_stats(self, response_time_ms: float) -> None:
        """Update service statistics."""
        with self._lock:
            self._requests_processed += 1
            self._total_response_time_ms += response_time_ms
            self._last_request_at = datetime.now(UTC)

    def embed_text(self, request: EmbeddingRequest) -> EmbeddingResponse:
        """
        Generate embedding for a single text.

        Args:
            request: The embedding request

        Returns:
            EmbeddingResponse with the generated embedding
        """
        start_time = time.time()

        text = request.text
        text_hash = self._get_text_hash(text)
        model_name = request.model or self.config.model_name

        # Check cache first
        cache_key = f"{model_name.value}:{text_hash}"
        if self.config.cache_embeddings and cache_key in self._embedding_cache:
            embedding, embedding_id = self._embedding_cache[cache_key]
            processing_time = (time.time() - start_time) * 1000
            self._update_stats(processing_time)

            return EmbeddingResponse(
                embedding=embedding,
                embedding_id=embedding_id,
                model_used=model_name.value,
                dimension=len(embedding),
                text_hash=text_hash,
                cached=True,
                processing_time_ms=processing_time,
            )

        # Generate embedding
        embedding = self._generate_embedding(text, model_name)
        embedding_id = self._generate_embedding_id()

        # Cache the embedding
        if self.config.cache_embeddings:
            self._embedding_cache[cache_key] = (embedding, embedding_id)

        processing_time = (time.time() - start_time) * 1000
        self._update_stats(processing_time)

        return EmbeddingResponse(
            embedding=embedding,
            embedding_id=embedding_id,
            model_used=model_name.value,
            dimension=len(embedding),
            text_hash=text_hash,
            cached=False,
            processing_time_ms=processing_time,
        )

    def _generate_embedding(
        self,
        text: str,
        _model: EmbeddingModel,
    ) -> list[float]:
        """
        Generate embedding using the model.

        Args:
            text: Text to embed
            model: Model to use

        Returns:
            List of floats representing the embedding
        """
        if self._embedding_model is None:
            # Generate mock embedding
            return self._generate_mock_embedding(text)

        try:
            # Truncate text if necessary
            truncated_text = text[: self.config.max_text_length]

            # Generate embedding
            embedding = self._embedding_model.encode(
                truncated_text,
                normalize_embeddings=self.config.normalize_embeddings,
                show_progress_bar=False,
            )

            # Convert to list
            if hasattr(embedding, "tolist"):
                return [float(v) for v in embedding.tolist()]
            return [float(v) for v in embedding]

        except Exception as e:
            logger.error(f"Error generating embedding: {e}")
            return self._generate_mock_embedding(text)

    def _generate_mock_embedding(self, text: str) -> list[float]:
        """Generate a deterministic mock embedding for testing."""
        text_hash = self._get_text_hash(text)
        hash_int = int(text_hash[:8], 16)

        if NUMPY_AVAILABLE:
            np.random.seed(hash_int)
            embedding = np.random.normal(0, 1, self.config.embedding_dimension)
            # Normalize
            norm = np.linalg.norm(embedding)
            if norm > 0:
                embedding = embedding / norm
            return embedding.tolist()
        # Simple deterministic mock

        random.seed(hash_int)
        embedding = [random.gauss(0, 1) for _ in range(self.config.embedding_dimension)]
        # Simple normalization
        norm = sum(x**2 for x in embedding) ** 0.5
        if norm > 0:
            embedding = [x / norm for x in embedding]
        return embedding

    def embed_batch(self, request: BatchEmbeddingRequest) -> BatchEmbeddingResponse:
        """
        Generate embeddings for multiple texts.

        Args:
            request: The batch embedding request

        Returns:
            BatchEmbeddingResponse with all embeddings
        """
        start_time = time.time()

        model_name = request.model or self.config.model_name
        embeddings: list[BatchEmbeddingItem] = []
        cached_count = 0

        # Process texts
        texts_to_embed: list[tuple[int, str]] = []

        for i, text in enumerate(request.texts):
            text_hash = self._get_text_hash(text)
            cache_key = f"{model_name.value}:{text_hash}"

            # Check cache
            if self.config.cache_embeddings and cache_key in self._embedding_cache:
                embedding, embedding_id = self._embedding_cache[cache_key]
                embeddings.append(
                    BatchEmbeddingItem(
                        index=i,
                        embedding=embedding,
                        embedding_id=embedding_id,
                        text_hash=text_hash,
                        cached=True,
                    )
                )
                cached_count += 1
            else:
                texts_to_embed.append((i, text))

        # Batch generate embeddings for uncached texts
        if texts_to_embed:
            batch_embeddings = self._batch_generate_embeddings(
                [t[1] for t in texts_to_embed],
                model_name,
            )

            for (idx, text), emb in zip(texts_to_embed, batch_embeddings, strict=False):
                text_hash = self._get_text_hash(text)
                embedding_id = self._generate_embedding_id()
                cache_key = f"{model_name.value}:{text_hash}"

                # Cache
                if self.config.cache_embeddings:
                    self._embedding_cache[cache_key] = (emb, embedding_id)

                embeddings.append(
                    BatchEmbeddingItem(
                        index=idx,
                        embedding=emb,
                        embedding_id=embedding_id,
                        text_hash=text_hash,
                        cached=False,
                    )
                )

        # Sort by original index
        embeddings.sort(key=lambda x: x.index)

        processing_time = (time.time() - start_time) * 1000
        self._update_stats(processing_time)

        return BatchEmbeddingResponse(
            embeddings=embeddings,
            total_count=len(request.texts),
            cached_count=cached_count,
            generated_count=len(request.texts) - cached_count,
            model_used=model_name.value,
            dimension=self.config.embedding_dimension,
            processing_time_ms=processing_time,
        )

    def _batch_generate_embeddings(
        self,
        texts: list[str],
        _model: EmbeddingModel,
    ) -> list[list[float]]:
        """Generate embeddings for multiple texts efficiently."""
        if self._embedding_model is None:
            return [self._generate_mock_embedding(t) for t in texts]

        try:
            # Truncate texts
            truncated_texts = [t[: self.config.max_text_length] for t in texts]

            # Batch encode
            embeddings = self._embedding_model.encode(
                truncated_texts,
                batch_size=self.config.batch_size,
                normalize_embeddings=self.config.normalize_embeddings,
                show_progress_bar=False,
            )

            # Convert to list of lists
            result = []
            for emb in embeddings:
                if hasattr(emb, "tolist"):
                    result.append(emb.tolist())
                else:
                    result.append(list(emb))
            return result

        except Exception as e:
            logger.error(f"Error in batch embedding: {e}")
            return [self._generate_mock_embedding(t) for t in texts]

    def search_similar(
        self,
        request: SimilaritySearchRequest,
    ) -> SimilaritySearchResponse:
        """
        Search for similar items in the knowledge base.

        Args:
            request: The similarity search request

        Returns:
            SimilaritySearchResponse with matching items
        """
        start_time = time.time()

        # Get or generate query embedding
        if request.query_embedding:
            query_embedding = request.query_embedding
            query_embedding_id = self._generate_embedding_id()
        else:
            embed_request = EmbeddingRequest(text=request.query)
            embed_response = self.embed_text(embed_request)
            query_embedding = embed_response.embedding
            query_embedding_id = embed_response.embedding_id

        total_searched = len(self._knowledge_items)
        matches: list[SimilarityMatch] | None = None

        if self._qdrant_store is not None:
            try:
                matches = self._qdrant_store.search(
                    query_vector=query_embedding,
                    top_k=request.top_k,
                    knowledge_types=request.knowledge_types,
                    min_similarity=request.min_similarity,
                    include_metadata=request.include_metadata,
                )
                total_searched = self._qdrant_store.count()
            except Exception as e:
                logger.warning(f"Qdrant search failed, falling back to in-memory items: {e}")
                matches = None

        if matches is None:
            matches = self._search_knowledge_items(
                query_embedding=query_embedding,
                top_k=request.top_k,
                knowledge_types=request.knowledge_types,
                min_similarity=request.min_similarity,
                include_metadata=request.include_metadata,
            )

        processing_time = (time.time() - start_time) * 1000
        self._update_stats(processing_time)

        return SimilaritySearchResponse(
            matches=matches,
            query_embedding_id=query_embedding_id,
            total_searched=total_searched,
            processing_time_ms=processing_time,
            model_used=self.config.model_name.value,
        )

    def _item_matches_type(self, item: Any, knowledge_types: list[KnowledgeType] | None) -> bool:
        if not knowledge_types:
            return True
        item_type = getattr(item, "knowledge_type", "general")
        return item_type in [kt.value for kt in knowledge_types]

    def _item_similarity(self, query_embedding: list[float], query_np: Any, item_embedding: Any) -> float:
        if NUMPY_AVAILABLE and query_np is not None:
            item_np = np.array(item_embedding)
            if self.config.normalize_embeddings:
                norm = np.linalg.norm(item_np)
                if norm > 0:
                    item_np = item_np / norm
            return float(np.dot(query_np, item_np))
        dot_product = sum(a * b for a, b in zip(query_embedding, item_embedding, strict=False))
        norm_q = sum(x**2 for x in query_embedding) ** 0.5
        norm_i = sum(x**2 for x in item_embedding) ** 0.5
        return dot_product / (norm_q * norm_i) if norm_q * norm_i > 0 else 0.0

    def _to_similarity_match(self, item: Any, similarity: float, include_metadata: bool) -> SimilarityMatch:
        return SimilarityMatch(
            item_id=getattr(item, "id", str(uuid.uuid4())),
            content=getattr(item, "content", "")[:500],  # Truncate content
            similarity_score=similarity,
            knowledge_type=KnowledgeType(getattr(item, "knowledge_type", "general")),
            source=getattr(item, "source", "unknown"),
            metadata=getattr(item, "metadata", {}) if include_metadata else None,
        )

    def _search_knowledge_items(
        self,
        query_embedding: list[float],
        top_k: int,
        knowledge_types: list[KnowledgeType] | None,
        min_similarity: float,
        include_metadata: bool,
    ) -> list[SimilarityMatch]:
        """Search through indexed knowledge items."""
        if not self._knowledge_items:
            # Return empty if no knowledge loaded
            return []

        matches = []
        query_np = None

        if NUMPY_AVAILABLE:
            query_np = np.array(query_embedding)
            if self.config.normalize_embeddings:
                norm = np.linalg.norm(query_np)
                if norm > 0:
                    query_np = query_np / norm

        for item in self._knowledge_items:
            if not self._item_matches_type(item, knowledge_types):
                continue

            item_embedding = getattr(item, "embedding", None)
            if item_embedding is None:
                continue

            similarity = self._item_similarity(query_embedding, query_np, item_embedding)

            # Apply threshold
            if similarity >= min_similarity:
                matches.append(self._to_similarity_match(item, similarity, include_metadata))

        # Sort by similarity and take top_k
        matches.sort(key=lambda x: x.similarity_score, reverse=True)
        return matches[:top_k]

    def upsert_knowledge_items(self, request: KnowledgeUpsertRequest) -> KnowledgeUpsertResponse:
        """Embed and persist knowledge items in Qdrant (with in-memory fallback)."""
        batch_response = self.embed_batch(BatchEmbeddingRequest(texts=[item.content for item in request.items]))
        records: list[KnowledgeUpsertRecord] = []

        for item, emb_item in zip(request.items, batch_response.embeddings, strict=True):
            item_id = item.item_id or self._get_text_hash(item.content)[:24]
            records.append(
                KnowledgeUpsertRecord(
                    item_id=item_id,
                    content=item.content,
                    embedding=emb_item.embedding,
                    knowledge_type=item.knowledge_type,
                    source=item.source,
                    metadata=item.metadata,
                )
            )

        if self._qdrant_store is not None:
            try:
                count = self._qdrant_store.upsert_items(records, batch_size=self.config.batch_size)
                return KnowledgeUpsertResponse(
                    upserted_count=count,
                    backend="qdrant",
                    collection=self._qdrant_store.collection_name,
                )
            except Exception as e:
                logger.warning(f"Qdrant upsert failed, falling back to in-memory store: {e}")

        @dataclass
        class _MemoryKnowledgeItem:
            id: str
            content: str
            embedding: list[float]
            knowledge_type: str
            source: str
            metadata: dict[str, Any]

        existing_by_id = {getattr(it, "id", None): idx for idx, it in enumerate(self._knowledge_items)}
        for rec in records:
            mem_item = _MemoryKnowledgeItem(
                id=rec.item_id,
                content=rec.content,
                embedding=rec.embedding,
                knowledge_type=rec.knowledge_type.value,
                source=rec.source,
                metadata=rec.metadata,
            )
            if rec.item_id in existing_by_id:
                self._knowledge_items[existing_by_id[rec.item_id]] = mem_item
            else:
                existing_by_id[rec.item_id] = len(self._knowledge_items)
                self._knowledge_items.append(mem_item)

        return KnowledgeUpsertResponse(upserted_count=len(records), backend="memory", collection=None)

    def _sync_loaded_items_to_qdrant(self, knowledge_items: list[Any]) -> None:
        """Persist loaded clinical knowledge items to Qdrant when enabled."""
        if self._qdrant_store is None or not knowledge_items:
            return
        records: list[KnowledgeUpsertRecord] = []
        for item in knowledge_items:
            emb = getattr(item, "embedding", None)
            content = getattr(item, "content", "")
            if emb is None or not content:
                continue
            raw_type = str(getattr(item, "knowledge_type", KnowledgeType.GENERAL.value))
            try:
                ktype = KnowledgeType(raw_type)
            except ValueError:
                ktype = KnowledgeType.GENERAL
            item_id = str(getattr(item, "id", "") or self._get_text_hash(content)[:24])
            records.append(
                KnowledgeUpsertRecord(
                    item_id=item_id,
                    content=content,
                    embedding=[float(v) for v in emb],
                    knowledge_type=ktype,
                    source=str(getattr(item, "source", "clinical_embedder")),
                    metadata=dict(getattr(item, "metadata", {}) or {}),
                )
            )
        if records:
            self._qdrant_store.upsert_items(records, batch_size=self.config.batch_size)

    def load_knowledge_base(self) -> int:
        """
        Load clinical knowledge into the service.

        Returns:
            Number of knowledge items loaded
        """
        if not CLINICAL_EMBEDDER_AVAILABLE:
            logger.warning("Clinical embedder not available")
            return 0

        if self._clinical_embedder is None:
            self._initialize_clinical_embedder()

        if self._clinical_embedder is None:
            return 0

        try:
            # Extract and embed knowledge
            knowledge_items, _ = self._clinical_embedder.process_all_knowledge()
            self._knowledge_items = knowledge_items
            self._sync_loaded_items_to_qdrant(knowledge_items)

            logger.info(f"Loaded {len(knowledge_items)} knowledge items")
            return len(knowledge_items)

        except Exception as e:
            logger.error(f"Error loading knowledge base: {e}")
            return 0

    def get_status(self) -> EmbeddingAgentStatus:
        """
        Get the current status of the embedding agent.

        Returns:
            EmbeddingAgentStatus with current metrics
        """
        uptime = (datetime.now(UTC) - self._start_time).total_seconds()
        avg_response_time = (
            self._total_response_time_ms / self._requests_processed if self._requests_processed > 0 else 0.0
        )

        # Check GPU memory if available
        gpu_memory = None
        gpu_available = False
        if self.config.use_gpu:
            try:
                if torch.cuda.is_available():
                    gpu_available = True
                    gpu_memory = torch.cuda.memory_allocated() / (1024 * 1024)
            except ImportError:
                pass

        knowledge_count = len(self._knowledge_items)
        qdrant_enabled = self._qdrant_store is not None
        qdrant_collection = self._qdrant_store.collection_name if self._qdrant_store is not None else None
        if self._qdrant_store is not None:
            try:
                knowledge_count = self._qdrant_store.count()
            except Exception as e:
                logger.warning(f"Failed to query Qdrant point count: {e}")

        return EmbeddingAgentStatus(
            status="healthy" if self._embedding_model is not None else "degraded",
            model_loaded=self._embedding_model is not None,
            model_name=self.config.model_name.value,
            embedding_dimension=self.config.embedding_dimension,
            cache_size=len(self._embedding_cache),
            knowledge_items_count=knowledge_count,
            qdrant_enabled=qdrant_enabled,
            qdrant_collection=qdrant_collection,
            gpu_available=gpu_available,
            gpu_memory_used_mb=gpu_memory,
            uptime_seconds=uptime,
            requests_processed=self._requests_processed,
            average_response_time_ms=avg_response_time,
            last_request_at=self._last_request_at,
        )

    def clear_cache(self) -> int:
        """
        Clear the embedding cache.

        Returns:
            Number of cached items cleared
        """
        with self._lock:
            count = len(self._embedding_cache)
            self._embedding_cache.clear()
            logger.info(f"Cleared {count} cached embeddings")
            return count

    def shutdown(self) -> None:
        """Clean up resources on shutdown."""
        logger.info("Shutting down EmbeddingAgentService")
        self._embedding_model = None
        self._clinical_embedder = None
        self._embedding_cache.clear()
        self._knowledge_items.clear()
        if self._qdrant_store is not None:
            self._qdrant_store.close()
            self._qdrant_store = None
