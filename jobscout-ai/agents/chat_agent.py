"""
Context-aware career chat agent using a LangGraph single-node graph.

Exposes chat() as the public async entry point. On each invocation it:
  1. Fetches fresh CV and job-result context from MongoDB.
  2. Appends the user's new message to the conversation history.
  3. Invokes a one-node LangGraph graph (chat_node) that calls the LLM
     with the full system prompt + full message history.
  4. Returns the assistant's reply string.

The backend is stateless — the frontend owns the conversation history and
sends it with every request.
"""

from typing import Dict, List, TypedDict

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_groq import ChatGroq
from langgraph.graph import END, StateGraph

from app.config import GOOGLE_API_KEY, GROQ_API_KEY
from app.database import get_cv, get_jobs_by_cv
from app.logger import logger
from app.vector_store import search_similar_jobs


# ---------------------------------------------------------------------------
# State
# ---------------------------------------------------------------------------


class ChatState(TypedDict):
    """
    State object for the single-node chat graph.
    """

    cv_id: str
    """UUID of the CV being discussed."""

    messages: List[Dict]
    """
    Full conversation history as a list of dicts:
    [{"role": "user"|"assistant", "content": "..."}]
    """

    cv_context: str
    """CV profile formatted as a human-readable multi-line string."""

    jobs_context: str
    """Top-20 job results formatted as a human-readable multi-line string."""


# ---------------------------------------------------------------------------
# Context builder
# ---------------------------------------------------------------------------


async def build_context(cv_id: str, user_message: str = "") -> tuple:
    """
    Fetch CV and job data and format them as readable strings for the LLM.

    When `user_message` is provided, performs a Qdrant semantic vector search
    to find the most contextually relevant jobs for the question. Falls back
    to score-ranked MongoDB results if Qdrant returns nothing.

    Args:
        cv_id: UUID of the CV to build context for.
        user_message: The current chat message (used for semantic job search).

    Returns:
        A tuple of (cv_context_string, jobs_context_string).
    """
    # --- CV context ---
    cv_doc = await get_cv(cv_id)
    if not cv_doc:
        cv_context = "No CV data found."
    else:
        skills_str = ", ".join(cv_doc.get("skills", [])) or "Not specified"
        roles_str = ", ".join(cv_doc.get("experience_details", [])) or "Not specified"
        edu_str = ", ".join(cv_doc.get("education", [])) or "Not specified"
        cv_context = (
            f"Filename: {cv_doc.get('filename', 'Unknown')}\n"
            f"Skills: {skills_str}\n"
            f"Experience: {cv_doc.get('experience_years', 0)} years\n"
            f"Roles: {roles_str}\n"
            f"Education: {edu_str}\n"
            f"Location: {cv_doc.get('location', 'Unknown')}"
        )

    # --- Jobs context ---
    # Use Qdrant semantic search when a user message is available so the LLM
    # receives the most *relevant* jobs for the question, not just the
    # highest-scored ones.  Fall back to score-ranked MongoDB results if
    # Qdrant returns nothing (e.g. first run before vectors are stored).
    top_jobs = []

    if user_message.strip():
        semantic_jobs = await search_similar_jobs(cv_id, user_message, limit=15)
        if semantic_jobs:
            top_jobs = semantic_jobs
            logger.info(
                f"[CHAT] Semantic search returned {len(top_jobs)} jobs "
                f"for cv_id={cv_id}"
            )

    if not top_jobs:
        # Fallback: top-20 by match_score from MongoDB
        all_jobs = await get_jobs_by_cv(cv_id)
        all_jobs.sort(key=lambda j: j.get("match_score", 0), reverse=True)
        top_jobs = all_jobs[:20]

    if not top_jobs:
        jobs_context = "No job results found yet. The analysis may still be running."
    else:
        lines = []
        for i, job in enumerate(top_jobs, 1):
            skill_gap = job.get("skill_gap", {})
            missing = skill_gap.get("missing_skills", [])
            missing_str = ", ".join(missing) if missing else "None"
            lines.append(
                f"{i}. {job.get('title', 'Unknown')} at {job.get('company', 'Unknown')} "
                f"[{job.get('category', 'Unknown')}] — Score: {job.get('match_score', 0)}/100\n"
                f"   Missing Skills: {missing_str}"
            )
        jobs_context = "\n".join(lines)

    return cv_context, jobs_context


# ---------------------------------------------------------------------------
# Chat node
# ---------------------------------------------------------------------------


async def chat_node(state: ChatState) -> ChatState:
    """
    Chat node: calls the LLM with the full system context and message history.

    Converts the message history list into LangChain message objects, prepends
    the system prompt with CV and job context, and appends the assistant reply
    to the messages list before returning the updated state.

    Args:
        state: Current ChatState with messages, cv_context, jobs_context.

    Returns:
        Updated ChatState with the assistant's reply appended to messages.
    """
    cv_context = state["cv_context"]
    jobs_context = state["jobs_context"]
    messages = state["messages"]

    system_content = (
        "You are JobScout AI, a personal career assistant. You have full access to the "
        "user's CV and their job search results. Use this context to give personalized, "
        "specific advice.\n\n"
        f"--- USER CV PROFILE ---\n{cv_context}\n\n"
        f"--- JOB SEARCH RESULTS ---\n{jobs_context}\n\n"
        "Answer questions like:\n"
        "- Why did I score low for a specific job?\n"
        "- What skills should I learn next?\n"
        "- Which companies are hiring people like me?\n"
        "- How can I improve my profile?\n\n"
        "Always reference specific job titles, companies, and skill names from the "
        "context. Be direct and actionable."
    )

    # Build the full LangChain message list
    lc_messages: list = [SystemMessage(content=system_content)]
    for msg in messages:
        role = msg.get("role", "user")
        content = msg.get("content", "")
        if role == "user":
            lc_messages.append(HumanMessage(content=content))
        elif role == "assistant":
            lc_messages.append(AIMessage(content=content))

    reply = await _call_chat_llm(lc_messages)

    updated_messages = messages + [{"role": "assistant", "content": reply}]
    logger.info(f"[CHAT] Replied to cv_id={state['cv_id']}")

    return {**state, "messages": updated_messages}


async def _call_chat_llm(lc_messages: list) -> str:
    """
    Invoke the LLM for conversational replies with Groq primary / Gemini fallback.

    Args:
        lc_messages: Full list of LangChain message objects.

    Returns:
        The assistant reply string. Falls back to an apology message if
        both providers fail.
    """
    groq_error = None

    try:
        groq_llm = ChatGroq(
            groq_api_key=GROQ_API_KEY,
            model_name="llama-3.3-70b-versatile",
            temperature=0.7,
        )
        response = await groq_llm.ainvoke(lc_messages)
        return response.content
    except Exception as exc:
        groq_error = exc
        logger.warning(f"[CHAT] Groq failed: {exc}. Falling back to Gemini.")

    try:
        gemini_llm = ChatGoogleGenerativeAI(
            model="gemini-2.0-flash-lite",
            google_api_key=GOOGLE_API_KEY,
            temperature=0.7,
        )
        response = await gemini_llm.ainvoke(lc_messages)
        return response.content
    except Exception as gemini_exc:
        logger.error(f"[CHAT] Gemini also failed: {gemini_exc}")
        return (
            "I'm sorry, I'm having trouble connecting to the AI service right now. "
            "Please try again in a moment."
        )


# ---------------------------------------------------------------------------
# Graph
# ---------------------------------------------------------------------------


def _build_chat_graph():
    """
    Build and compile the single-node chat LangGraph graph.

    Returns:
        A compiled LangGraph runnable ready for ainvoke().
    """
    workflow = StateGraph(ChatState)
    workflow.add_node("chat", chat_node)
    workflow.set_entry_point("chat")
    workflow.add_edge("chat", END)
    return workflow.compile()


_chat_graph = _build_chat_graph()


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------


async def chat(cv_id: str, user_message: str, history: List[Dict]) -> str:
    """
    Main entry point for the chat agent.

    Fetches fresh CV and job context from MongoDB, appends the user's new
    message to the provided history, invokes the chat graph, and returns
    the assistant's reply.

    Args:
        cv_id: UUID of the CV to use as conversation context.
        user_message: The latest message from the user.
        history: Full prior conversation history as a list of
                 {"role": "user"|"assistant", "content": "..."} dicts.

    Returns:
        The assistant's reply as a plain string.
    """
    cv_context, jobs_context = await build_context(cv_id, user_message)

    # Append user message to history before passing to graph
    updated_history = history + [{"role": "user", "content": user_message}]

    initial_state: ChatState = {
        "cv_id": cv_id,
        "messages": updated_history,
        "cv_context": cv_context,
        "jobs_context": jobs_context,
    }

    final_state = await _chat_graph.ainvoke(initial_state)
    messages = final_state.get("messages", [])

    # Return the last assistant message
    for msg in reversed(messages):
        if msg.get("role") == "assistant":
            return msg["content"]

    return "No response generated."
