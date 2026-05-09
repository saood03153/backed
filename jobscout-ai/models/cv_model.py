"""
Pydantic models for CV data.

CVMetadata is the canonical representation of a parsed CV document
stored in the 'cvs' MongoDB collection.
"""

from datetime import datetime
from typing import List

from pydantic import BaseModel


class CVMetadata(BaseModel):
    """
    Structured representation of a parsed candidate CV.

    Fields are populated by the ingest_node after LLM extraction
    and stored in MongoDB alongside the raw full_text.
    """

    cv_id: str
    """UUID string — primary lookup key in MongoDB."""

    filename: str
    """Original uploaded filename (e.g. 'john_doe_resume.pdf')."""

    full_text: str
    """Raw text extracted from the CV file before LLM processing."""

    skills: List[str]
    """Technical and soft skills found in the CV (e.g. ['Python', 'FastAPI', 'Docker'])."""

    experience_years: int
    """Estimated total years of professional work experience."""

    experience_details: List[str]
    """Job titles and roles identified in the CV (e.g. ['Senior Backend Engineer', 'Intern'])."""

    education: List[str]
    """Academic degrees and certifications (e.g. ['BSc Computer Science', 'AWS Certified'])."""

    location: str
    """Candidate's primary city and country (e.g. 'Karachi, Pakistan')."""

    uploaded_at: datetime
    """UTC timestamp of when the CV was uploaded."""
