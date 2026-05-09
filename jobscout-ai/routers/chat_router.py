"""
Chat router — stateless conversational career assistant endpoint.

Endpoint:
  POST /api/chat
"""

from typing import List, Optional

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel

from agents.chat_agent import chat

router = APIRouter()


# ---------------------------------------------------------------------------
# Request / response schemas
# ---------------------------------------------------------------------------


class ChatMessage(BaseModel):
    """A single message in the conversation history."""

    role: str
    """Either 'user' or 'assistant'."""

    content: str
    """The message text."""


class ChatRequest(BaseModel):
    """Request body for the POST /chat endpoint."""

    cv_id: str
    """UUID of the CV to use as context for the conversation."""

    message: str
    """The user's latest message."""

    history: Optional[List[ChatMessage]] = []
    """
    Full prior conversation history. The backend is stateless — the
    frontend must supply the complete history on every request.
    """


# ---------------------------------------------------------------------------
# Endpoint
# ---------------------------------------------------------------------------


@router.post("/chat")
async def chat_endpoint(request: ChatRequest):
    """
    Send a message to the JobScout AI career assistant.

    The assistant has full access to the user's CV profile and all job
    search results stored in MongoDB. It uses this context to give
    personalised, actionable career advice.

    The backend is stateless: the frontend owns the conversation history
    and must include it in every request. The reply is appended
    server-side and returned; the frontend should append it locally.

    Args:
        request: ChatRequest body with cv_id, message, and optional history.

    Returns:
        JSON with the assistant's reply string and the cv_id echo.

    Raises:
        HTTPException(400): If cv_id is missing or the message is blank.
    """
    if not request.cv_id:
        raise HTTPException(status_code=400, detail="cv_id is required.")

    if not request.message.strip():
        raise HTTPException(status_code=400, detail="message cannot be empty.")

    # Convert Pydantic models to plain dicts for the chat agent
    history_dicts = [
        {"role": msg.role, "content": msg.content}
        for msg in (request.history or [])
    ]

    reply = await chat(
        cv_id=request.cv_id,
        user_message=request.message,
        history=history_dicts,
    )

    return {
        "reply": reply,
        "cv_id": request.cv_id,
    }
