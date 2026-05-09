"""
Evaluator node — Step 4 of the JobScout AI pipeline.

For every raw Tavily search result, this node calls the LLM to score
the match against the candidate CV, identify matching / missing skills,
generate interview questions for high-scoring jobs, and build a complete
JobResult dict ready for the categorizer.

Up to 3 LLM calls run concurrently (controlled by a semaphore) to
balance speed against rate-limit safety.
"""

import asyncio
from datetime import datetime, timezone
from typing import Optional
from urllib.parse import urlparse
from uuid import uuid4

from agents.state import AgentState
from app.logger import logger
from utils.helpers import call_llm_with_fallback, parse_llm_json

_SYSTEM_PROMPT = """\
You are a career coach and job matching expert. Analyze the match between a \
candidate's CV and a job listing. Return ONLY a valid JSON object:
{
  "match_score": integer between 0 and 100,
  "reasoning": "A detailed 2-3 sentence paragraph explaining the match score, \
highlighting strengths and weaknesses",
  "matching_skills": [list of skills the candidate HAS that the job requires],
  "missing_skills": [list of skills the job requires that the candidate LACKS],
  "interview_questions": [
    only include this if match_score >= 80, otherwise empty list.
    If included, generate exactly 3 objects:
    {
      "question": "hyper-specific interview question",
      "focus_area": "what skill or gap this tests"
    }
    Questions must reference specific details from BOTH the job description \
AND the candidate's skill gaps.
  ]
}\
"""

_RETRY_SYSTEM_PROMPT = (
    _SYSTEM_PROMPT
    + "\n\nIMPORTANT: Return ONLY the raw JSON object. "
    "No markdown fences, no explanations, no preamble whatsoever."
)

_SAFE_EVAL_DEFAULTS = {
    "match_score": 0,
    "reasoning": "Could not evaluate this job due to a processing error.",
    "matching_skills": [],
    "missing_skills": [],
    "interview_questions": [],
}


async def evaluator_node(state: AgentState) -> AgentState:
    """
    Evaluator node: scores every raw search result against the candidate CV.

    Each job evaluation is an independent LLM call. A semaphore limits
    concurrent calls to 3 to avoid hitting Groq rate limits. Failed
    evaluations are logged and skipped — the pipeline never crashes on a
    single job failure.

    Args:
        state: Current AgentState — must have 'raw_search_results' and
               'cv_metadata' populated.

    Returns:
        Updated AgentState with 'evaluated_jobs' populated.
    """
    cv_metadata = state["cv_metadata"]
    raw_jobs = state["raw_search_results"]
    cv_id = state["cv_id"]

    semaphore = asyncio.Semaphore(1)

    async def evaluate_with_semaphore(job: dict) -> Optional[dict]:
        async with semaphore:
            try:
                return await _evaluate_single_job(job, cv_metadata, cv_id)
            except Exception as exc:
                logger.error(
                    f"[EVALUATOR] Unhandled error for job '{job.get('url', '')}': {exc}"
                )
                return None

    results = await asyncio.gather(
        *[evaluate_with_semaphore(job) for job in raw_jobs]
    )

    evaluated_jobs = [r for r in results if r is not None]
    return {**state, "evaluated_jobs": evaluated_jobs}


async def _evaluate_single_job(
    job: dict, cv_metadata: dict, cv_id: str
) -> Optional[dict]:
    """
    Evaluate a single Tavily search result against the CV profile using the LLM.

    Builds the candidate + job context prompt, calls the LLM, parses the
    JSON response, and returns a fully populated job result dict.

    Args:
        job: A single raw Tavily result dict.
        cv_metadata: Parsed CV data dict.
        cv_id: UUID string of the parent CV.

    Returns:
        A complete job result dict ready for the categorizer, or None on
        unrecoverable failure.
    """
    title = job.get("title", "Unknown Position")
    url = job.get("url", "")
    raw_content = job.get("raw_content") or job.get("content", "")
    description = raw_content[:1500] if raw_content else ""

    company = _extract_company(title, url)
    location = _extract_location(raw_content, url)

    skills = cv_metadata.get("skills", [])
    experience_details = cv_metadata.get("experience_details", [])
    experience_years = cv_metadata.get("experience_years", 0)

    user_prompt = (
        f"CANDIDATE SKILLS: {skills}\n"
        f"CANDIDATE EXPERIENCE: {experience_details}\n"
        f"CANDIDATE YEARS: {experience_years}\n\n"
        f"JOB TITLE: {title}\n"
        f"JOB COMPANY: {company}\n"
        f"JOB DESCRIPTION: {description}"
    )

    parsed = await _call_evaluator_llm(title, company, user_prompt)

    match_score = int(parsed.get("match_score", 0))
    reasoning = parsed.get("reasoning", "No reasoning provided.")
    matching_skills = parsed.get("matching_skills", [])
    missing_skills = parsed.get("missing_skills", [])
    # Only include interview questions when the LLM honoured the >=80 condition
    interview_questions = (
        parsed.get("interview_questions", []) if match_score >= 80 else []
    )

    logger.info(f"[EVALUATOR] {title} at {company} → score: {match_score}/100")

    return {
        "job_id": str(uuid4()),
        "cv_id": cv_id,
        "title": title,
        "company": company,
        "location": location,
        "url": url,
        "description": description,
        "match_score": match_score,
        "reasoning": reasoning,
        "skill_gap": {
            "matching_skills": matching_skills,
            "missing_skills": missing_skills,
        },
        # Categorization fields — set to defaults, filled by categorizer_node
        "category": "",
        "is_pakistan_based": False,
        "is_remote": False,
        "is_perfect_match": False,
        "interview_questions": interview_questions,
        "found_at": datetime.now(timezone.utc).isoformat(),
    }


async def _call_evaluator_llm(title: str, company: str, user_prompt: str) -> dict:
    """
    Call the LLM to evaluate a job match.

    Retries once with a stricter prompt on JSON parse failure.
    Returns safe defaults on total failure so the pipeline continues.

    Args:
        title: Job title (used only for logging).
        company: Company name (used only for logging).
        user_prompt: Pre-formatted candidate + job context string.

    Returns:
        Parsed evaluation dict with match_score, reasoning, skills, etc.
    """
    try:
        content = await call_llm_with_fallback(_SYSTEM_PROMPT, user_prompt)
        return parse_llm_json(content)
    except Exception as exc:
        logger.warning(
            f"[EVALUATOR] First attempt failed for '{title}' at '{company}': {exc}. "
            "Retrying…"
        )

    try:
        content = await call_llm_with_fallback(_RETRY_SYSTEM_PROMPT, user_prompt)
        return parse_llm_json(content)
    except Exception as exc:
        logger.error(
            f"[EVALUATOR] Both attempts failed for '{title}' at '{company}': {exc}. "
            "Using safe defaults."
        )
        return _SAFE_EVAL_DEFAULTS.copy()


# ---------------------------------------------------------------------------
# Extraction helpers
# ---------------------------------------------------------------------------


def _extract_company(title: str, url: str) -> str:
    """
    Best-effort extraction of the company name from the listing title or URL.

    Tries common job-board title patterns ("Title at Company",
    "Title | Company") before falling back to the URL domain.

    Args:
        title: Page title from the Tavily result.
        url: URL of the job listing.

    Returns:
        Company name string, or 'Unknown' if no pattern matched.
    """
    # Pattern: "Job Title at Company Name"
    if " at " in title:
        candidate = title.split(" at ")[-1].split(" - ")[0].split(" | ")[0].strip()
        if 2 < len(candidate) < 60:
            return candidate

    # Pattern: "Job Title | Company Name"
    if " | " in title:
        parts = title.split(" | ")
        if len(parts) >= 2:
            candidate = parts[-1].strip()
            if 2 < len(candidate) < 60:
                return candidate

    # Fallback: domain name from URL
    try:
        domain = urlparse(url).netloc.replace("www.", "")
        return domain.split(".")[0].title()
    except Exception:
        return "Unknown"


def _extract_location(content: str, url: str) -> str:
    """
    Best-effort extraction of the job location from content text or URL.

    Checks for Pakistani city names first, then 'Pakistan', then 'remote'.

    Args:
        content: Raw content from the Tavily result.
        url: URL of the job listing.

    Returns:
        Location string such as 'Karachi, Pakistan', 'Remote', or 'Unknown'.
    """
    pakistan_cities = [
        "karachi",
        "lahore",
        "islamabad",
        "rawalpindi",
        "peshawar",
        "multan",
        "quetta",
        "faisalabad",
    ]
    content_lower = (content or "").lower()
    url_lower = (url or "").lower()
    combined = content_lower + " " + url_lower

    for city in pakistan_cities:
        if city in combined:
            return city.title() + ", Pakistan"

    if "pakistan" in combined or ".pk" in url_lower:
        return "Pakistan"

    if "remote" in combined or "work from home" in combined or "wfh" in combined:
        return "Remote"

    return "Unknown"
