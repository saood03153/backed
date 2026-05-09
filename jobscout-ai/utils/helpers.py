"""
Shared LLM utility functions used across all agent nodes.

Provides:
  - call_llm_with_fallback(): Groq primary → Gemini fallback LLM calls.
  - parse_llm_json(): Robust JSON extraction from LLM responses.
"""

import asyncio
import json
import re
from typing import List

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_groq import ChatGroq

from app.config import GOOGLE_API_KEY, GROQ_API_KEY
from app.logger import logger


def _parse_groq_retry_after(error_str: str) -> float:
    """
    Extract the suggested retry-after delay (in seconds) from a Groq 429 error.

    Groq rate-limit messages include text like "Please try again in 2.88s."
    This parses that value. Returns a 5-second default if no value is found.

    Args:
        error_str: String representation of the Groq exception.

    Returns:
        Number of seconds to wait before retrying, plus a 0.5 s safety buffer.
    """
    match = re.search(r"Please try again in (\d+(?:\.\d+)?)s", error_str)
    return float(match.group(1)) + 0.5 if match else 5.0


def parse_llm_json(content: str) -> dict:
    """
    Parse a JSON object from an LLM response string.

    Strips markdown code fences (```json ... ``` or ``` ... ```) that
    some models emit despite being instructed not to, then parses the
    cleaned string as JSON.

    Args:
        content: Raw string output from an LLM invocation.

    Returns:
        Parsed Python dict.

    Raises:
        json.JSONDecodeError: If the content cannot be parsed as valid JSON
                              even after stripping code fences.
    """
    content = content.strip()
    # Remove opening fence: ```json or ```
    content = re.sub(r"^```(?:json)?\s*\n?", "", content, flags=re.MULTILINE)
    # Remove closing fence: ```
    content = re.sub(r"\n?\s*```\s*$", "", content, flags=re.MULTILINE)
    return json.loads(content.strip())


async def call_llm_with_fallback(system_prompt: str, user_prompt: str) -> str:
    """
    Invoke an LLM with Groq (llama-3.3-70b-versatile) as primary and Google Gemini
    (gemini-2.0-flash-lite) as automatic fallback.

    When Groq returns a rate-limit (429) error it parses the suggested retry
    delay from the error message, waits that many seconds, then retries Groq
    once more before falling back to Gemini. This avoids hammering a dead
    Gemini free-tier quota when Groq just needs a short pause.

    For non-rate-limit Groq errors (auth failure, model error, etc.) the call
    falls through to Gemini immediately without waiting.

    Args:
        system_prompt: System instructions for the LLM.
        user_prompt: The user content / data to process.

    Returns:
        Raw string content from the first successful LLM response.

    Raises:
        RuntimeError: If both Groq and Gemini fail on all attempts.
    """
    messages = [
        SystemMessage(content=system_prompt),
        HumanMessage(content=user_prompt),
    ]

    groq_error = None

    # --- Primary: Groq (with one rate-limit retry) ---
    for attempt in range(2):
        try:
            groq_llm = ChatGroq(
                groq_api_key=GROQ_API_KEY,
                model_name="llama-3.3-70b-versatile",
                temperature=0,
            )
            response = await groq_llm.ainvoke(messages)
            return response.content
        except Exception as exc:
            groq_error = exc
            err_str = str(exc)
            is_rate_limit = "rate_limit_exceeded" in err_str or (
                "429" in err_str and "rate" in err_str.lower()
            )
            if is_rate_limit and attempt == 0:
                wait = _parse_groq_retry_after(err_str)
                logger.info(
                    f"Groq rate limited — waiting {wait:.1f}s then retrying..."
                )
                await asyncio.sleep(wait)
                continue
            # Non-rate-limit error, or second attempt also failed — fall through
            logger.warning(f"Groq LLM failed ({exc}). Falling back to Google Gemini.")
            break

    # --- Fallback: Google Gemini ---
    try:
        gemini_llm = ChatGoogleGenerativeAI(
            model="gemini-2.0-flash-lite",
            google_api_key=GOOGLE_API_KEY,
            temperature=0,
        )
        response = await gemini_llm.ainvoke(messages)
        return response.content
    except Exception as gemini_exc:
        logger.error(f"Google Gemini also failed: {gemini_exc}")
        raise RuntimeError(
            f"Both LLMs failed. Groq error: {groq_error}. Gemini error: {gemini_exc}"
        )


async def call_chat_llm_with_fallback(lc_messages: List) -> str:
    """
    Invoke an LLM for conversational chat with Groq primary and Gemini fallback.

    Applies the same rate-limit wait-and-retry strategy as
    call_llm_with_fallback so that short Groq TPM pauses do not surface as
    Gemini errors when Gemini quota is exhausted.

    Args:
        lc_messages: List of LangChain message objects (SystemMessage, HumanMessage,
                     AIMessage) representing the full conversation.

    Returns:
        The assistant's reply as a plain string.
    """
    groq_error = None

    for attempt in range(2):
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
            err_str = str(exc)
            is_rate_limit = "rate_limit_exceeded" in err_str or (
                "429" in err_str and "rate" in err_str.lower()
            )
            if is_rate_limit and attempt == 0:
                wait = _parse_groq_retry_after(err_str)
                logger.info(f"[CHAT] Groq rate limited — waiting {wait:.1f}s then retrying...")
                await asyncio.sleep(wait)
                continue
            logger.warning(f"[CHAT] Groq failed ({exc}). Falling back to Gemini.")
            break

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
