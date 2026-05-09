"""
LangGraph state definition for the JobScout AI agent pipeline.

AgentState is the shared mutable object passed between every node
in the StateGraph. Each node reads relevant fields and returns an
updated copy of the state dict.
"""

from typing import Dict, List, Optional, TypedDict


class AgentState(TypedDict):
    """
    Shared state object threaded through all nodes in the JobScout pipeline.

    Fields are progressively populated as the graph executes:
      ingest_node     → cv_metadata
      strategist_node → pakistan_queries, remote_queries
      searcher_node   → raw_search_results
      evaluator_node  → evaluated_jobs
      categorizer_node → categorized_jobs
    """

    cv_id: str
    """UUID string identifying the CV being processed."""

    cv_metadata: Dict
    """Full parsed CV data as a plain dict (mirrors CVMetadata fields)."""

    pakistan_queries: List[str]
    """Tavily search queries targeting physical jobs in Pakistan."""

    remote_queries: List[str]
    """Tavily search queries targeting remote job opportunities."""

    raw_search_results: List[Dict]
    """Raw Tavily search result dicts, deduplicated by URL."""

    evaluated_jobs: List[Dict]
    """Job dicts enriched with match_score, reasoning, skill_gap, and
    interview_questions by the evaluator_node."""

    categorized_jobs: Dict
    """
    Final output keyed by category name:
      {
        "Remote_Pakistan": [...],
        "Remote_International": [...],
        "Physical_Pakistan": [...],
        "Physical_International": [...]
      }
    """

    error: Optional[str]
    """Set to an error message string if any node encounters a fatal error."""
