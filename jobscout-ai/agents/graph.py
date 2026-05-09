"""
LangGraph StateGraph for the JobScout AI agent pipeline.

Defines and compiles the five-node directed graph:
  ingest → strategist → searcher → evaluator → categorizer → END

Also exposes run_agent() as the single async entry point used by
the CV upload router to kick off background analysis.
"""

from langgraph.graph import END, StateGraph

from agents.categorizer_node import categorizer_node
from agents.evaluator_node import evaluator_node
from agents.ingest_node import ingest_node
from agents.searcher_node import searcher_node
from agents.state import AgentState
from agents.strategist_node import strategist_node
from app.logger import logger


def build_graph():
    """
    Build and compile the JobScout AI LangGraph StateGraph.

    Node execution order:
      1. ingest       — extract CV structure from raw text via LLM
      2. strategist   — generate search queries from CV profile
      3. searcher     — fetch job listings via Tavily AI
      4. evaluator    — score each job against the CV via LLM
      5. categorizer  — classify, sort, and persist results

    Returns:
        A compiled LangGraph runnable that accepts AgentState and
        supports async invocation via ainvoke().
    """
    workflow = StateGraph(AgentState)

    workflow.add_node("ingest", ingest_node)
    workflow.add_node("strategist", strategist_node)
    workflow.add_node("searcher", searcher_node)
    workflow.add_node("evaluator", evaluator_node)
    workflow.add_node("categorizer", categorizer_node)

    workflow.set_entry_point("ingest")
    workflow.add_edge("ingest", "strategist")
    workflow.add_edge("strategist", "searcher")
    workflow.add_edge("searcher", "evaluator")
    workflow.add_edge("evaluator", "categorizer")
    workflow.add_edge("categorizer", END)

    return workflow.compile()


# Compiled graph — instantiated once at module import time
jobscout_graph = build_graph()


async def run_agent(cv_id: str) -> dict:
    """
    Execute the full JobScout AI pipeline for a given CV.

    Creates an initial AgentState with only cv_id set, invokes the
    compiled graph asynchronously, and returns the final categorized_jobs
    dict. On pipeline-level failure, logs the error and returns an empty dict.

    Args:
        cv_id: UUID string identifying the CV document in MongoDB.

    Returns:
        A dict keyed by category name:
        {
          "Remote_Pakistan": [...],
          "Remote_International": [...],
          "Physical_Pakistan": [...],
          "Physical_International": [...]
        }
        Returns {} if the pipeline fails entirely.
    """
    initial_state: AgentState = {
        "cv_id": cv_id,
        "cv_metadata": {},
        "pakistan_queries": [],
        "remote_queries": [],
        "raw_search_results": [],
        "evaluated_jobs": [],
        "categorized_jobs": {},
        "error": None,
    }

    try:
        final_state = await jobscout_graph.ainvoke(initial_state)
        return final_state.get("categorized_jobs", {})
    except Exception as exc:
        logger.error(f"[GRAPH] Agent pipeline failed for CV {cv_id}: {exc}")
        return {}
