"""
Ingest node — Step 1 of the JobScout AI pipeline.

Retrieves the raw CV text from MongoDB, sends it to the LLM to extract
structured profile data (skills, experience, education, location), then
writes the extracted fields back to MongoDB and populates cv_metadata
in the pipeline state.
"""

from app.database import get_cv, update_cv
from app.logger import logger
from app.vector_store import upsert_cv_vector
from agents.state import AgentState
from utils.helpers import call_llm_with_fallback, parse_llm_json

_SYSTEM_PROMPT = """\
You are a CV parsing expert. Extract structured information from the following CV text. \
Return ONLY a valid JSON object with these exact keys:
{
  "skills": [list of technical and soft skills],
  "experience_years": integer total years of work experience,
  "experience_details": [list of job titles and roles],
  "education": [list of degrees and certifications],
  "location": "city, country string"
}\
"""

_RETRY_SYSTEM_PROMPT = (
    _SYSTEM_PROMPT
    + "\n\nIMPORTANT: Return ONLY the raw JSON object. "
    "No markdown fences, no explanations, no preamble whatsoever."
)

_SAFE_DEFAULTS = {
    "skills": [],
    "experience_years": 0,
    "experience_details": [],
    "education": [],
    "location": "Unknown",
}


async def ingest_node(state: AgentState) -> AgentState:
    """
    Ingest node: extracts structured data from a CV using the LLM.

    Steps:
      1. Fetch the CV document from MongoDB using state['cv_id'].
      2. Call the LLM (Groq → Gemini fallback) with the full CV text.
      3. Parse the JSON response into structured fields.
      4. Persist the extracted fields back to the 'cvs' collection.
      5. Populate state['cv_metadata'] with the parsed data.

    Args:
        state: Current AgentState — must have 'cv_id' set.

    Returns:
        Updated AgentState with 'cv_metadata' populated.
    """
    cv_id = state["cv_id"]

    # 1. Retrieve CV document
    cv_doc = await get_cv(cv_id)
    if not cv_doc:
        logger.error(f"[INGEST] CV {cv_id} not found in database.")
        return {**state, "error": f"CV {cv_id} not found in database."}

    full_text = cv_doc.get("full_text", "")

    # 2 & 3. Call LLM and parse result
    parsed = await _extract_cv_fields(cv_id, full_text)

    skills = parsed.get("skills", [])
    exp = parsed.get("experience_years", 0)
    experience_details = parsed.get("experience_details", [])
    education = parsed.get("education", [])
    location = parsed.get("location", "Unknown")

    # 4. Persist extracted fields to MongoDB
    await update_cv(
        cv_id,
        {
            "skills": skills,
            "experience_years": exp,
            "experience_details": experience_details,
            "education": education,
            "location": location,
            "status": "analyzed",
        },
    )

    # 5. Store CV embedding in Qdrant for semantic search
    cv_embed_text = (
        f"Skills: {', '.join(skills)}. "
        f"Roles: {', '.join(experience_details)}. "
        f"Education: {', '.join(education)}. "
        f"Location: {location}. "
        f"{full_text[:800]}"
    )
    await upsert_cv_vector(
        cv_id,
        cv_embed_text,
        {
            "filename": cv_doc.get("filename", ""),
            "skills": skills,
            "location": location,
            "experience_years": exp,
        },
    )

    # 6. Build cv_metadata dict
    cv_metadata = {
        "cv_id": cv_id,
        "filename": cv_doc.get("filename", ""),
        "full_text": full_text,
        "skills": skills,
        "experience_years": exp,
        "experience_details": experience_details,
        "education": education,
        "location": location,
        "uploaded_at": cv_doc.get("uploaded_at", ""),
    }

    logger.info(
        f"[INGEST] Extracted {len(skills)} skills, {exp} years exp from CV {cv_id}"
    )

    return {**state, "cv_metadata": cv_metadata}


async def _extract_cv_fields(cv_id: str, full_text: str) -> dict:
    """
    Call the LLM to extract structured fields from raw CV text.

    Tries once with the standard prompt; on any parse failure, retries
    once with a stricter prompt. Returns safe empty defaults if both
    attempts fail so the pipeline can continue.

    Args:
        cv_id: CV identifier (used only for logging).
        full_text: Raw CV text to send to the LLM.

    Returns:
        Dict with keys: skills, experience_years, experience_details,
        education, location.
    """
    # First attempt
    try:
        content = await call_llm_with_fallback(_SYSTEM_PROMPT, full_text)
        return parse_llm_json(content)
    except Exception as exc:
        logger.warning(
            f"[INGEST] First LLM attempt failed for CV {cv_id}: {exc}. Retrying…"
        )

    # Second attempt with stricter instructions
    try:
        content = await call_llm_with_fallback(_RETRY_SYSTEM_PROMPT, full_text)
        return parse_llm_json(content)
    except Exception as exc:
        logger.error(
            f"[INGEST] Both LLM attempts failed for CV {cv_id}: {exc}. "
            "Using safe defaults."
        )
        return _SAFE_DEFAULTS.copy()
