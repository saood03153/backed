"""
Qdrant vector store for JobScout AI.

Collections:
    cv_profiles  - one vector per uploaded CV (skills/roles summary)
    job_results  - one vector per evaluated job (title + description)

Embeddings are generated using Google Gemini text embeddings via
`langchain_google_genai` (already used by this project).

If QDRANT_URL is set in .env, connects to that instance (local Docker or Qdrant Cloud).
Otherwise uses an in-memory store - data is lost on restart, but works with zero setup.

All sync-heavy operations (embedding + Qdrant network I/O) run in asyncio.to_thread()
so they never block the FastAPI event loop.
"""

import asyncio
from typing import List, Optional

from langchain_google_genai import GoogleGenerativeAIEmbeddings
from qdrant_client import QdrantClient
from qdrant_client.models import (
    Distance,
    FieldCondition,
    Filter,
    MatchValue,
    PointStruct,
    VectorParams,
)

from app.config import GOOGLE_API_KEY, QDRANT_API_KEY, QDRANT_URL
from app.logger import logger

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

_CV_COLLECTION = "cv_profiles"
_JOBS_COLLECTION = "job_results"

# ---------------------------------------------------------------------------
# Module-level singletons
# ---------------------------------------------------------------------------

_client: Optional[QdrantClient] = None
_embedder: Optional[GoogleGenerativeAIEmbeddings] = None
_VECTOR_SIZE = 768  # Gemini embedding output dimension (hardcoded to avoid startup probe)


# ---------------------------------------------------------------------------
# Embedding helpers
# ---------------------------------------------------------------------------


def _get_embedder() -> GoogleGenerativeAIEmbeddings:
    """Create and cache the Google embedding client once."""
    global _embedder
    if _embedder is None:
        if not GOOGLE_API_KEY:
            raise RuntimeError("GOOGLE_API_KEY is required for vector embeddings.")
        _embedder = GoogleGenerativeAIEmbeddings(
            model="models/embedding-001",
            google_api_key=GOOGLE_API_KEY,
        )
    return _embedder





def _embed(texts: List[str]) -> List[List[float]]:
    """
    Embed a list of strings into 384-dim float vectors.

    Args:
        texts: List of strings to embed.

    Returns:
        List of float vectors (each length 384).
    """
    return _get_embedder().embed_documents(texts)


# ---------------------------------------------------------------------------
# Internal utilities
# ---------------------------------------------------------------------------


def _get_client() -> QdrantClient:
    if _client is None:
        raise RuntimeError(
            "Qdrant not initialised. Ensure connect_to_qdrant() was called at startup."
        )
    return _client


def _collection_exists(name: str) -> bool:
    return any(c.name == name for c in _get_client().get_collections().collections)


def _ensure_collection(name: str) -> None:
    """Create a cosine-distance collection if it does not already exist."""
    if not _collection_exists(name):
        _get_client().create_collection(
            collection_name=name,
            vectors_config=VectorParams(size=_VECTOR_SIZE, distance=Distance.COSINE),
        )
        logger.info(f"[QDRANT] Created collection '{name}'")


# ---------------------------------------------------------------------------
# Lifecycle
# ---------------------------------------------------------------------------


def _connect_sync() -> None:
    """Synchronous connect — called once at FastAPI startup via asyncio.to_thread."""
    global _client

    if QDRANT_URL:
        _client = QdrantClient(url=QDRANT_URL, api_key=QDRANT_API_KEY or None)
        logger.info(f"[QDRANT] Connected to {QDRANT_URL}")
    else:
        _client = QdrantClient(location=":memory:")
        logger.info(
            "[QDRANT] Using in-memory Qdrant. "
            "Set QDRANT_URL in .env for persistent storage."
        )

    # Ensure both collections exist (embeddings initialized lazily on first use)
    _ensure_collection(_CV_COLLECTION)
    _ensure_collection(_JOBS_COLLECTION)
    logger.info(f"[QDRANT] Collections ready: '{_CV_COLLECTION}', '{_JOBS_COLLECTION}'")


async def connect_to_qdrant() -> None:
    """
    Async entry point called during FastAPI lifespan startup.

    Connects to Qdrant and ensures both collections exist.
    Embeddings are lazily initialized on first use to avoid startup delays.
    """
    await asyncio.to_thread(_connect_sync)


async def close_qdrant() -> None:
    """Close the Qdrant connection gracefully during FastAPI shutdown."""
    global _client
    if _client:
        _client.close()
        logger.info("[QDRANT] Connection closed.")


# ---------------------------------------------------------------------------
# CV vectors
# ---------------------------------------------------------------------------


def _upsert_cv_sync(cv_id: str, text: str, payload: dict) -> None:
    vector = _embed([text])[0]
    _get_client().upsert(
        collection_name=_CV_COLLECTION,
        points=[
            PointStruct(
                id=cv_id,
                vector=vector,
                payload={**payload, "cv_id": cv_id},
            )
        ],
    )
    logger.info(f"[QDRANT] CV vector stored for cv_id={cv_id}")


async def upsert_cv_vector(cv_id: str, text: str, payload: dict) -> None:
    """
    Embed and store a CV profile vector in Qdrant.

    Args:
        cv_id: UUID string used as the Qdrant point ID.
        text:  Representative text of the CV (skills + roles + education).
        payload: Metadata stored alongside the vector (skills list, location, etc.)

    Never raises — errors are logged and the pipeline continues.
    """
    try:
        await asyncio.to_thread(_upsert_cv_sync, cv_id, text, payload)
    except Exception as exc:
        logger.warning(f"[QDRANT] Failed to store CV vector for {cv_id}: {exc}")


# ---------------------------------------------------------------------------
# Job vectors
# ---------------------------------------------------------------------------


def _upsert_jobs_sync(jobs: List[dict]) -> None:
    if not jobs:
        return

    # Build text representation for each job
    texts = [
        (
            f"{j.get('title', '')} at {j.get('company', '')}. "
            f"Location: {j.get('location', '')}. "
            f"{j.get('description', '')}"
        )[:1500]
        for j in jobs
    ]

    vectors = _embed(texts)

    points = [
        PointStruct(
            id=job["job_id"],
            vector=vec,
            payload={
                "cv_id": job.get("cv_id", ""),
                "job_id": job.get("job_id", ""),
                "title": job.get("title", ""),
                "company": job.get("company", ""),
                "location": job.get("location", ""),
                "url": job.get("url", ""),
                "match_score": job.get("match_score", 0),
                "category": job.get("category", ""),
                "is_perfect_match": job.get("is_perfect_match", False),
                "is_remote": job.get("is_remote", False),
                "is_pakistan_based": job.get("is_pakistan_based", False),
            },
        )
        for job, vec in zip(jobs, vectors)
    ]

    _get_client().upsert(collection_name=_JOBS_COLLECTION, points=points)
    logger.info(f"[QDRANT] {len(points)} job vectors stored")


async def upsert_job_vectors(jobs: List[dict]) -> None:
    """
    Embed and store all evaluated job vectors in Qdrant in a single batch.

    Args:
        jobs: List of evaluated job dicts (must have 'job_id' field).

    Never raises — errors are logged and the pipeline continues.
    """
    try:
        await asyncio.to_thread(_upsert_jobs_sync, jobs)
    except Exception as exc:
        logger.warning(f"[QDRANT] Failed to store job vectors: {exc}")


# ---------------------------------------------------------------------------
# Semantic search
# ---------------------------------------------------------------------------


def _search_jobs_sync(cv_id: str, query: str, limit: int) -> List[dict]:
    vector = _embed([query])[0]
    results = _get_client().search(
        collection_name=_JOBS_COLLECTION,
        query_vector=vector,
        query_filter=Filter(
            must=[FieldCondition(key="cv_id", match=MatchValue(value=cv_id))]
        ),
        limit=limit,
        with_payload=True,
    )
    return [{"semantic_score": round(r.score, 4), **r.payload} for r in results]


async def search_similar_jobs(
    cv_id: str, query: str, limit: int = 10
) -> List[dict]:
    """
    Perform a semantic vector search over stored job results for a given CV.

    Embeds `query` and returns the `limit` most semantically similar jobs
    that belong to `cv_id`, ranked by cosine similarity score.

    Args:
        cv_id:  UUID of the CV whose jobs to search within.
        query:  Natural-language search query (e.g. "remote Python backend jobs").
        limit:  Maximum number of results to return (default 10).

    Returns:
        List of job metadata dicts with an added 'semantic_score' (0–1).
        Returns an empty list on any error.
    """
    try:
        return await asyncio.to_thread(_search_jobs_sync, cv_id, query, limit)
    except Exception as exc:
        logger.warning(f"[QDRANT] Semantic search failed: {exc}")
        return []


def _search_cvs_sync(query: str, limit: int) -> List[dict]:
    vector = _embed([query])[0]
    results = _get_client().search(
        collection_name=_CV_COLLECTION,
        query_vector=vector,
        limit=limit,
        with_payload=True,
    )
    return [{"semantic_score": round(r.score, 4), **r.payload} for r in results]


async def search_similar_cvs(query: str, limit: int = 5) -> List[dict]:
    """
    Find CVs whose skill profile is semantically similar to `query`.

    Useful for finding candidates with similar backgrounds.

    Args:
        query: Text describing the desired profile (e.g. "machine learning engineer").
        limit: Maximum number of results (default 5).

    Returns:
        List of CV metadata dicts with 'semantic_score'. Empty list on error.
    """
    try:
        return await asyncio.to_thread(_search_cvs_sync, query, limit)
    except Exception as exc:
        logger.warning(f"[QDRANT] CV semantic search failed: {exc}")
        return []
