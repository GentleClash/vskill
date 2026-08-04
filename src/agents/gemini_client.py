"""
Gemini API client with automatic retry for 503/429 errors.

The Gemini API frequently returns 503 (model overloaded) and 429 
(rate limit) errors. This module wraps the genai client to silently
retry with exponential backoff.
"""

import os
import time
import random
import logging
from typing import Optional

from google import genai
from google.genai import types

logger = logging.getLogger(__name__)

# Suppress noisy google_genai warning messages (e.g., about non-text parts in responses during tool use)
logging.getLogger("google_genai").setLevel(logging.ERROR)
logging.getLogger("google.genai").setLevel(logging.ERROR)


# HTTP status codes that trigger retry
RETRYABLE_CODES = {503, 429}

# Default retry config
MAX_RETRIES = 5
BASE_DELAY = 2.0    # seconds
MAX_DELAY = 60.0    # seconds
JITTER = 0.5        # ±50% jitter factor


def create_genai_client(api_key: Optional[str] = None, location: Optional[str] = None) -> genai.Client:
    """Create a google.genai.Client based on environment configuration."""
    enterprise_str = os.getenv("GEMINI_ENTERPRISE", "").lower()
    enterprise = enterprise_str in ("true", "1", "yes")
    project = os.getenv("GEMINI_PROJECT")
    
    # Use passed location if provided, else get from environment
    loc = location or os.getenv("GEMINI_LOCATION")

    kwargs = {}
    if enterprise or project:
        kwargs["enterprise"] = True
        if project:
            kwargs["project"] = project
        if loc:
            kwargs["location"] = loc
    else:
        # Standard Developer API uses API key
        key = api_key or os.getenv("GEMINI_API_KEY")
        if key:
            kwargs["api_key"] = key
            
    return genai.Client(**kwargs)


class GeminiClient:
    """Gemini API client with automatic retry on transient errors."""

    def __init__(
        self,
        api_key: Optional[str] = None,
        max_retries: int = MAX_RETRIES,
        client: Optional[genai.Client] = None,
        location: Optional[str] = None,
    ):
        if client is not None:
            self._client = client
        else:
            self._client = create_genai_client(api_key=api_key, location=location)
        self._max_retries = max_retries
        logger.debug(
            "GeminiClient initialized with max_retries=%d", max_retries)

    def generate_content(
        self,
        model: str,
        contents,
        config: Optional[types.GenerateContentConfig] = None,
    ):
        """
        Call generate_content with automatic retry on 503/429.

        Retries with exponential backoff + jitter.
        """
        last_error = None
        logger.info(
            "GeminiClient.generate_content called with model='%s'", model)
        logger.debug("GeminiClient contents schema/length: %s",
                     len(contents) if isinstance(contents, list) else 1)

        for attempt in range(self._max_retries + 1):
            logger.debug("GeminiClient: Attempt %d/%d to generate content",
                         attempt + 1, self._max_retries + 1)
            try:
                response = self._client.models.generate_content(
                    model=model,
                    contents=contents,
                    config=config,
                )

                logger.info(
                    "GeminiClient: generate_content succeeded on attempt %d", attempt + 1)

                # Log token usage from response metadata
                usage = getattr(response, 'usage_metadata', None)
                if usage:
                    logger.info(
                        "TOKENS [%s]: prompt=%s, candidates=%s, total=%s, cached=%s",
                        model,
                        getattr(usage, 'prompt_token_count', '?'),
                        getattr(usage, 'candidates_token_count', '?'),
                        getattr(usage, 'total_token_count', '?'),
                        getattr(usage, 'cached_content_token_count', '0'),
                    )

                if hasattr(response, 'candidates') and response.candidates:
                    parts = response.candidates[0].content.parts
                    has_fc = any(p.function_call is not None for p in parts)
                    if has_fc:
                        fc_names = [
                            p.function_call.name for p in parts if p.function_call]
                        logger.debug(
                            "GeminiClient: Response contains function calls: %s", fc_names)
                    else:
                        text = "".join(p.text for p in parts if p.text)
                        logger.debug("GeminiClient: Response text: %s", text)

                return response
            except Exception as e:
                error_str = str(e)
                error_code = _extract_status_code(e)
                logger.warning(
                    "GeminiClient: Attempt %d failed. Error Code: %s | Message: %s",
                    attempt + 1, error_code, error_str
                )

                if error_code in RETRYABLE_CODES or _is_retryable_message(error_str):
                    last_error = e
                    delay = _backoff_delay(attempt)
                    logger.info(
                        "GeminiClient: Retryable error detected. Sleeping for %.2f seconds before retry...", delay)
                    time.sleep(delay)
                    continue
                else:
                    logger.error(
                        "GeminiClient: Non-retryable error occurred: %s. Raising immediately.", error_str, exc_info=True)
                    raise

        # Exhausted all retries
        logger.critical(
            "GeminiClient: API failed after %d attempts. Raising error.", self._max_retries + 1)
        raise RuntimeError(
            f"Gemini API failed after {self._max_retries} retries: {last_error}"
        ) from last_error


def _extract_status_code(error: Exception) -> int:
    """Extract HTTP status code from a Gemini API error."""
    # google.genai errors store status code in various places
    status_code = getattr(error, 'status_code', None)
    if status_code is not None:
        try:
            return int(status_code)
        except (ValueError, TypeError):
            pass

    code = getattr(error, 'code', None)
    if code is not None:
        try:
            return int(code)
        except (ValueError, TypeError):
            pass

    # Parse from error message: "503 ..." or "429 ..."
    error_str = str(error)
    for code in RETRYABLE_CODES:
        if str(code) in error_str:
            return code

    return 0


def _is_retryable_message(error_str: str) -> bool:
    """Check if the error message indicates a retryable condition."""
    retryable_phrases = [
        "model is overloaded",
        "model under pressure",
        "service unavailable",
        "resource exhausted",
        "too many requests",
        "rate limit",
        "temporarily unavailable",
        "internal error",
        "deadline exceeded",
        "RESOURCE_EXHAUSTED",
        "UNAVAILABLE",
    ]
    error_lower = error_str.lower()
    return any(phrase.lower() in error_lower for phrase in retryable_phrases)


def _backoff_delay(attempt: int) -> float:
    """Calculate exponential backoff delay with jitter."""
    delay = min(BASE_DELAY * (2 ** attempt), MAX_DELAY)
    jitter_range = delay * JITTER
    delay += random.uniform(-jitter_range, jitter_range)
    return max(0.5, delay)
