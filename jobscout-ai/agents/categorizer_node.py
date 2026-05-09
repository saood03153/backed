"""
Categorizer node — Step 5 (final) of the JobScout AI pipeline.

Classifies every evaluated job as remote/physical and Pakistan-based /
international using keyword detection, applies Pakistan-first sorting
within each category, sets is_perfect_match, then bulk-saves all results
to MongoDB and marks the CV as 'complete'.
"""

from agents.state import AgentState
from app.database import save_job_results, update_cv
from app.logger import logger
from app.vector_store import upsert_job_vectors

# Keywords used for remote-work detection (case-insensitive)
_REMOTE_KEYWORDS = ["remote", "work from home", "wfh", "distributed", "anywhere"]

# Keywords used for Pakistan-based detection (case-insensitive)
_PAKISTAN_KEYWORDS = [
    "pakistan",
    "karachi",
    "lahore",
    "islamabad",
    "rawalpindi",
    "peshawar",
    "pk",
    ".pk",
]

# Maps (is_remote, is_pakistan_based) → category string
_CATEGORY_MAP = {
    (True, True): "Remote_Pakistan",
    (True, False): "Remote_International",
    (False, True): "Physical_Pakistan",
    (False, False): "Physical_International",
}


async def categorizer_node(state: AgentState) -> AgentState:
    """
    Categorizer node: classifies, sorts, and persists all evaluated jobs.

    For every job in state['evaluated_jobs']:
      1. Detect is_remote using title + description keywords.
      2. Detect is_pakistan_based using location + company + description + URL.
      3. Assign category string from the detection matrix.
      4. Set is_perfect_match = True if match_score >= 80.

    Within each category, jobs are sorted:
      - Pakistan-based jobs first.
      - Then descending by match_score.

    All categorised jobs are saved to the 'job_results' MongoDB collection,
    and the parent CV document status is updated to 'complete'.

    Args:
        state: Current AgentState — must have 'evaluated_jobs' and 'cv_id'.

    Returns:
        Updated AgentState with 'categorized_jobs' dict populated.
    """
    evaluated_jobs = state["evaluated_jobs"]
    cv_id = state["cv_id"]

    categorized: dict = {
        "Remote_Pakistan": [],
        "Remote_International": [],
        "Physical_Pakistan": [],
        "Physical_International": [],
    }

    jobs_to_save: list = []

    for job in evaluated_jobs:
        is_remote = _detect_remote(job)
        is_pakistan_based = _detect_pakistan(job)
        match_score = job.get("match_score", 0)
        is_perfect_match = match_score >= 80

        category = _CATEGORY_MAP[(is_remote, is_pakistan_based)]

        # Mutate job in-place with categorization fields
        job["is_remote"] = is_remote
        job["is_pakistan_based"] = is_pakistan_based
        job["is_perfect_match"] = is_perfect_match
        job["category"] = category

        categorized[category].append(job)
        jobs_to_save.append(job)

    # Sort each category: Pakistan-based first → then match_score descending
    for cat_name in categorized:
        categorized[cat_name] = sorted(
            categorized[cat_name],
            key=lambda j: (not j["is_pakistan_based"], -j.get("match_score", 0)),
        )

    # Persist all job results to MongoDB
    await save_job_results(jobs_to_save)

    # Store job embeddings in Qdrant for semantic search
    await upsert_job_vectors(jobs_to_save)

    # Mark CV as fully processed
    await update_cv(cv_id, {"status": "complete"})

    total = len(jobs_to_save)
    perfect_count = sum(1 for j in jobs_to_save if j["is_perfect_match"])
    logger.info(f"[CATEGORIZER] Saved {total} jobs. Perfect matches: {perfect_count}")

    return {**state, "categorized_jobs": categorized}


# ---------------------------------------------------------------------------
# Detection helpers
# ---------------------------------------------------------------------------


def _detect_remote(job: dict) -> bool:
    """
    Return True if the job appears to be a remote position.

    Checks the job title and description for any of the _REMOTE_KEYWORDS.

    Args:
        job: Evaluated job dict.

    Returns:
        True if remote indicators are found, False otherwise.
    """
    title = (job.get("title") or "").lower()
    description = (job.get("description") or "").lower()
    combined = title + " " + description
    return any(kw in combined for kw in _REMOTE_KEYWORDS)


def _detect_pakistan(job: dict) -> bool:
    """
    Return True if the job is based in Pakistan.

    Checks the job location, company name, description, and URL for any of
    the _PAKISTAN_KEYWORDS.

    Args:
        job: Evaluated job dict.

    Returns:
        True if Pakistan indicators are found, False otherwise.
    """
    location = (job.get("location") or "").lower()
    company = (job.get("company") or "").lower()
    description = (job.get("description") or "").lower()
    url = (job.get("url") or "").lower()
    combined = location + " " + company + " " + description + " " + url
    return any(kw in combined for kw in _PAKISTAN_KEYWORDS)
