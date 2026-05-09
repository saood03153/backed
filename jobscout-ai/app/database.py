"""
Database layer for JobScout AI using Motor (async MongoDB driver).

Manages the connection lifecycle and exposes all CRUD operations
used by the agent pipeline and API routers.

Collections:
  - cvs: Stores parsed CV documents indexed by cv_id.
  - job_results: Stores evaluated and categorised job results indexed by cv_id.
"""

import re
from typing import List, Optional

import dns.resolver
from motor.motor_asyncio import AsyncIOMotorClient

from app.config import MONGODB_URL, DATABASE_NAME
from app.logger import logger

# Module-level references set during startup
_client: Optional[AsyncIOMotorClient] = None
_db = None


def _resolve_srv_to_direct(url: str) -> str:
    """
    Convert a mongodb+srv:// URI into a direct mongodb:// URI.

    Uses Google's public DNS (8.8.8.8 / 8.8.4.4) and Cloudflare (1.1.1.1)
    to bypass corporate / school DNS servers that block external SRV lookups.

    Returns the original URL unchanged if it is not an SRV URI or if all
    resolution attempts fail (Motor will then try on its own).
    """
    if not url.startswith("mongodb+srv://"):
        return url

    match = re.match(r"mongodb\+srv://([^@]+)@([^/?]+)([^?]*)(\?.*)?", url)
    if not match:
        logger.warning("[DB] Could not parse mongodb+srv:// URL; using as-is.")
        return url

    credentials, srv_host, path, query_str = match.groups()
    path = path or ""
    extra_opts = query_str.lstrip("?") if query_str else ""

    # Use public DNS resolvers to bypass broken corporate/school DNS
    resolver = dns.resolver.Resolver(configure=False)
    resolver.nameservers = ["8.8.8.8", "8.8.4.4", "1.1.1.1"]
    resolver.lifetime = 15.0
    resolver.timeout = 5.0

    try:
        srv_answers = resolver.resolve(f"_mongodb._tcp.{srv_host}", "SRV")
        hosts = [f"{str(r.target).rstrip('.')}:{r.port}" for r in srv_answers]
        logger.info(f"[DB] SRV resolved via public DNS → {len(hosts)} shard(s): {', '.join(hosts)}")

        txt_opts = ""
        try:
            txt_answers = resolver.resolve(srv_host, "TXT")
            txt_opts = "".join(b.decode() for rdata in txt_answers for b in rdata.strings)
        except Exception:
            pass

        all_opts_parts = []
        if txt_opts:
            all_opts_parts.append(txt_opts)
        if extra_opts:
            all_opts_parts.append(extra_opts)
        if "tls=" not in "".join(all_opts_parts) and "ssl=" not in "".join(all_opts_parts):
            all_opts_parts.append("tls=true")

        direct_url = f"mongodb://{credentials}@{','.join(hosts)}{path}?{'&'.join(all_opts_parts)}"
        return direct_url

    except Exception as exc:
        logger.warning(f"[DB] Public-DNS SRV resolution failed ({exc}); using original URL.")
        return url


async def connect_to_mongo() -> None:
    """
    Open an async connection to MongoDB Atlas and initialise the database handle.

    Resolves the mongodb+srv:// URI via Google's public DNS to avoid corporate
    DNS restrictions, then passes a direct mongodb:// URL to Motor so Motor
    never needs to perform its own (blocking) SRV lookup.

    Called once during FastAPI lifespan startup.
    """
    global _client, _db
    direct_url = _resolve_srv_to_direct(MONGODB_URL)
    _client = AsyncIOMotorClient(
        direct_url,
        serverSelectionTimeoutMS=30000,
        connectTimeoutMS=30000,
        socketTimeoutMS=30000,
    )
    await _client.admin.command("ping")
    _db = _client[DATABASE_NAME]
    logger.info(f"Connected to MongoDB database: {DATABASE_NAME}")


async def close_mongo_connection() -> None:
    """
    Close the MongoDB connection.

    Called once during FastAPI lifespan shutdown.
    """
    global _client
    if _client:
        _client.close()
        logger.info("MongoDB connection closed.")


def get_db():
    """
    Return the active database instance.

    Raises:
        RuntimeError: If connect_to_mongo() has not been called yet.
    """
    if _db is None:
        raise RuntimeError(
            "Database not initialised. Ensure connect_to_mongo() was called during startup."
        )
    return _db


# ---------------------------------------------------------------------------
# CV operations
# ---------------------------------------------------------------------------


async def save_cv(cv_data: dict) -> str:
    """
    Insert a new CV document into the 'cvs' collection.

    Args:
        cv_data: Dict containing at minimum a 'cv_id' key.

    Returns:
        The cv_id string of the inserted document.
    """
    db = get_db()
    await db.cvs.insert_one(cv_data)
    return cv_data["cv_id"]


async def update_cv(cv_id: str, update_data: dict) -> None:
    """
    Apply a partial update to an existing CV document.

    Args:
        cv_id: The UUID string identifying the CV.
        update_data: Dict of fields to set via MongoDB $set operator.
    """
    db = get_db()
    await db.cvs.update_one({"cv_id": cv_id}, {"$set": update_data})


async def get_cv(cv_id: str) -> Optional[dict]:
    """
    Retrieve a single CV document by its cv_id.

    Args:
        cv_id: The UUID string identifying the CV.

    Returns:
        The CV document dict (without the internal _id field),
        or None if no document is found.
    """
    db = get_db()
    return await db.cvs.find_one({"cv_id": cv_id}, {"_id": 0})


# ---------------------------------------------------------------------------
# Job result operations
# ---------------------------------------------------------------------------


async def save_job_results(jobs: List[dict]) -> None:
    """
    Insert a list of job result documents into the 'job_results' collection.

    Args:
        jobs: List of job result dicts to insert. No-op if the list is empty.
    """
    if not jobs:
        return
    db = get_db()
    await db.job_results.insert_many(jobs)


async def get_jobs_by_cv(cv_id: str) -> List[dict]:
    """
    Retrieve all job results associated with a given CV.

    Args:
        cv_id: The UUID string identifying the CV.

    Returns:
        List of job result dicts (without the internal _id field).
        Returns an empty list if no results exist yet.
    """
    db = get_db()
    cursor = db.job_results.find({"cv_id": cv_id}, {"_id": 0})
    return await cursor.to_list(length=None)


async def get_perfect_matches(cv_id: str) -> List[dict]:
    """
    Retrieve all job results where is_perfect_match is True for a given CV.

    Args:
        cv_id: The UUID string identifying the CV.

    Returns:
        List of perfect-match job result dicts (without internal _id).
    """
    db = get_db()
    cursor = db.job_results.find(
        {"cv_id": cv_id, "is_perfect_match": True},
        {"_id": 0},
    )
    return await cursor.to_list(length=None)
