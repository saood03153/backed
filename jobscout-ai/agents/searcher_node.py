"""
Searcher node — Step 3 of the JobScout AI pipeline.

Executes all generated search queries against the Tavily AI search API,
collects results, deduplicates by URL, and stores the flat list in state.

Tavily's synchronous client is run in a thread pool via asyncio.to_thread
so it never blocks the FastAPI event loop.
"""

import asyncio

from tavily import TavilyClient

from agents.state import AgentState
from app.config import TAVILY_API_KEY
from app.logger import logger


async def searcher_node(state: AgentState) -> AgentState:
    """
    Searcher node: fetches real-time job listings via Tavily for every query.

    Combines state['pakistan_queries'] and state['remote_queries'], executes
    each query with search_depth='advanced' and max_results=5, deduplicates
    all results by URL, and saves them to state['raw_search_results'].

    Individual query failures are logged and skipped — the node never crashes
    the pipeline on a Tavily API error.

    Args:
        state: Current AgentState — must have 'pakistan_queries' and
               'remote_queries' populated.

    Returns:
        Updated AgentState with 'raw_search_results' populated.
    """
    all_queries = state["pakistan_queries"] + state["remote_queries"]
    client = TavilyClient(api_key=TAVILY_API_KEY)

    seen_urls: set = set()
    all_results: list = []

    for query in all_queries:
        # Stop once we have enough unique jobs — keeps LLM costs low
        if len(all_results) >= 25:
            break
        try:
            results = await asyncio.to_thread(_execute_search, client, query)
            for item in results:
                if len(all_results) >= 25:
                    break
                url = item.get("url", "")
                if url and url not in seen_urls:
                    seen_urls.add(url)
                    all_results.append(item)
        except Exception as exc:
            logger.warning(f"[SEARCHER] Query failed: '{query}' — {exc}")
            continue

    count = len(all_results)
    logger.info(f"[SEARCHER] Found {count} unique job listings (capped at 25)")

    return {**state, "raw_search_results": all_results}


def _execute_search(client: TavilyClient, query: str) -> list:
    """
    Execute a single Tavily search synchronously.

    Intended to be run in a thread pool via asyncio.to_thread.

    Args:
        client: An initialised TavilyClient instance.
        query: The search query string.

    Returns:
        List of result dicts from Tavily (may be empty).
    """
    import datetime
    current_year = datetime.datetime.now().year
    # Append current year to bias Tavily toward fresh listings
    dated_query = f"{query} {current_year} jobs"
    response = client.search(
        query=dated_query,
        search_depth="advanced",
        max_results=3,
        include_raw_content=True,
        days=30,           # Only results published in the last 30 days
    )
    return response.get("results", [])
