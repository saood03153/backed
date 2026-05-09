"""
Strategist node — Step 2 of the JobScout AI pipeline.

Reads the parsed CV profile from state and instructs the LLM to generate
10 targeted Tavily search queries: 5 for physical jobs in Pakistan and 5
for remote opportunities (3 Pakistan-focused + 2 international).
"""

from agents.state import AgentState
from app.logger import logger
from utils.helpers import call_llm_with_fallback, parse_llm_json

_SYSTEM_PROMPT = """\
You are a job search strategist. Generate targeted job search queries based on the \
candidate profile. Return ONLY a valid JSON object:
{
  "pakistan_queries": [
    list of exactly 4 search queries for finding RECENT jobs physically in Pakistan,
    each query must include job title + "Pakistan" or a Pakistani city \
(Karachi, Lahore, Islamabad, etc.).
    Do NOT use the word "list" — return actual query strings.
  ],
  "remote_queries": [
    list of exactly 4 search queries for remote work,
    first 2 queries should target Pakistani remote companies,
    last 2 should target international remote opportunities.
    Do NOT use the word "list" — return actual query strings.
  ]
}
Make queries very specific to the candidate's top skills and experience level. \
Focus on active job postings, hiring now.\
"""

_RETRY_SYSTEM_PROMPT = (
    _SYSTEM_PROMPT
    + "\n\nIMPORTANT: Return ONLY the raw JSON object. "
    "No markdown fences, no explanations, no preamble whatsoever."
)

_DEFAULT_QUERIES = {
    "pakistan_queries": [
        "software developer jobs Pakistan",
        "software engineer Karachi",
        "developer jobs Lahore",
        "IT jobs Islamabad",
    ],
    "remote_queries": [
        "remote developer jobs Pakistan",
        "work from home software engineer Pakistan",
        "remote software developer international",
        "remote full stack developer worldwide",
    ],
}


async def strategist_node(state: AgentState) -> AgentState:
    """
    Strategist node: generates tailored job search queries from the CV profile.

    Reads skills, experience details, location, and years of experience from
    state['cv_metadata'], builds a candidate-profile prompt, and asks the LLM
    to produce 5 Pakistan physical-job queries and 5 remote-job queries.

    Args:
        state: Current AgentState — must have 'cv_metadata' populated.

    Returns:
        Updated AgentState with 'pakistan_queries' and 'remote_queries' set.
    """
    cv_metadata = state["cv_metadata"]
    skills = cv_metadata.get("skills", [])
    experience_details = cv_metadata.get("experience_details", [])
    location = cv_metadata.get("location", "Unknown")
    experience_years = cv_metadata.get("experience_years", 0)

    user_prompt = (
        f"Skills: {skills}. "
        f"Experience: {experience_details}. "
        f"Location: {location}. "
        f"Years: {experience_years}"
    )

    parsed = await _generate_queries(state["cv_id"], user_prompt)

    pakistan_queries: list = parsed.get("pakistan_queries", [])
    remote_queries: list = parsed.get("remote_queries", [])

    # Log all generated queries
    logger.info(
        f"[STRATEGIST] Generated {len(pakistan_queries)} Pakistan queries (targeting recent listings) "
        f"for CV {state['cv_id']}:"
    )
    for q in pakistan_queries:
        logger.info(f"[STRATEGIST]   PK: {q}")

    logger.info(f"[STRATEGIST] Generated {len(remote_queries)} remote queries:")
    for q in remote_queries:
        logger.info(f"[STRATEGIST]   Remote: {q}")

    return {**state, "pakistan_queries": pakistan_queries, "remote_queries": remote_queries}


async def _generate_queries(cv_id: str, user_prompt: str) -> dict:
    """
    Call the LLM to produce job search queries.

    Retries once with a stricter prompt on JSON parse failure.
    Falls back to generic default queries on total failure.

    Args:
        cv_id: CV identifier used for logging.
        user_prompt: Formatted candidate profile string.

    Returns:
        Dict with 'pakistan_queries' and 'remote_queries' lists.
    """
    try:
        content = await call_llm_with_fallback(_SYSTEM_PROMPT, user_prompt)
        return parse_llm_json(content)
    except Exception as exc:
        logger.warning(
            f"[STRATEGIST] First LLM attempt failed for CV {cv_id}: {exc}. Retrying…"
        )

    try:
        content = await call_llm_with_fallback(_RETRY_SYSTEM_PROMPT, user_prompt)
        return parse_llm_json(content)
    except Exception as exc:
        logger.error(
            f"[STRATEGIST] Both LLM attempts failed for CV {cv_id}: {exc}. "
            "Using default queries."
        )
        return _DEFAULT_QUERIES.copy()
