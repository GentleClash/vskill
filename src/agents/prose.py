"""
Prose Agent: transforms resolver output into battle narration.

Uses Gemini 3.5 Flash via the Interactions API for server-side
state management. Each turn's prose references the previous via
previous_interaction_id, giving the model narrative continuity
and benefiting from implicit caching of the system prompt.
"""

import json
import logging
from pathlib import Path
from typing import Optional

from google import genai
from google.genai import types

from src.agents.gemini_client import GeminiClient, create_genai_client
from src.battle.state import SessionState

PROMPT_PATH = Path(__file__).parent / "prompts" / "prose.txt"
MODEL = "gemini-3.5-flash"

logger = logging.getLogger(__name__)


def _load_prompt_template() -> str:
    return PROMPT_PATH.read_text()


class _ProseResult(str):
    """String subclass that carries the interaction ID for continuity."""
    __interaction_id__: Optional[str] = None


def run_prose_agent(
    session: SessionState,
    resolution: dict,
    api_key: str,
    previous_interaction_id: Optional[str] = None,
) -> str:
    """
    Generate battle prose for the current turn.

    Uses the Interactions API for stateful prose generation.
    Pass the previous_interaction_id from the last turn's prose
    to maintain narrative continuity across turns.

    Args:
        session: Current battle session state.
        resolution: The resolver's canonical turn account.
        api_key: Gemini API key.
        previous_interaction_id: ID from the previous turn's prose interaction.

    Returns:
        Battle prose as a _ProseResult (string with __interaction_id__ attr).
    """
    logger.info("run_prose_agent: generating battle prose for turn %d",
                session.turn_number + 1)
    logger.debug("run_prose_agent: previous_interaction_id is %s",
                 previous_interaction_id)

    template = _load_prompt_template()
    system_prompt = template.format(
        resolver_output=json.dumps(resolution, indent=2),
        turn_number=session.turn_number + 1,
        fighter_a_name=session.fighter_a.name,
        fighter_a_verse=session.fighter_a.origin,
        fighter_a_condition=session.fighter_a.condition.value,
        fighter_b_name=session.fighter_b.name,
        fighter_b_verse=session.fighter_b.origin,
        fighter_b_condition=session.fighter_b.condition.value,
    )
    logger.debug("Prose system prompt generated (%d chars)",
                 len(system_prompt))

    # Build the Interactions API client
    client = create_genai_client(api_key=api_key, location="global")

    try:
        # Use Interactions API for stateful prose
        kwargs = {
            "model": MODEL,
            "input": "Write the battle prose for this turn.",
            "system_instruction": system_prompt,
            "generation_config": {
                "temperature": 0.9,
            },
        }

        if previous_interaction_id:
            kwargs["previous_interaction_id"] = previous_interaction_id

        logger.info("run_prose_agent: sending stateful interaction request (continuity=%s)",
                    previous_interaction_id is not None)
        interaction = client.interactions.create(**kwargs)

        # Build result with interaction ID for continuity
        result = _ProseResult(interaction.output_text.strip())
        result.__interaction_id__ = interaction.id
        logger.info(
            "run_prose_agent: stateful prose generated. New interaction_id=%s", interaction.id)
        return result

    except Exception as e:
        # Fallback to generateContent if Interactions API fails
        logger.warning("run_prose_agent: Interactions API call failed: %s. Falling back to generateContent.", str(
            e), exc_info=True)
        retry_client = GeminiClient.__new__(GeminiClient)
        retry_client._client = client
        retry_client._max_retries = 5

        logger.info(
            "run_prose_agent: requesting content generation fallback...")
        response = retry_client.generate_content(
            model=MODEL,
            contents="Write the battle prose for this turn.",
            config=types.GenerateContentConfig(
                system_instruction=system_prompt,
                temperature=0.9,
            ),
        )
        logger.info("run_prose_agent: fallback prose generated successfully.")
        return response.text.strip()
