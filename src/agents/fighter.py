"""
Fighter Agent: decides what a character does each turn.

Uses Gemini 3.5 Flash with function calling for ability retrieval.
One instance per character, both run in parallel.

Supports two modes:
1. **Cached mode**: Uses explicit context cache with full character
   sheet baked in. Only sends dynamic per-turn context. No system_instruction
   or tools in generate_content — they're in the cache.
2. **Uncached mode** (fallback): Sends system_instruction + tools each turn.
"""

import json
import logging
from pathlib import Path
from typing import Optional

from google.genai import types

from src.agents.gemini_client import GeminiClient
from src.agents.schemas import FighterDeclaration

from src.battle.state import FighterState, SessionState
from src.retrieval.tools import (
    TOOL_DECLARATIONS,
    RetrievalCache,
    get_abilities_list,
    get_ability_detail,
    get_ability_detail_batch,
    search_abilities,
    get_character_lore,
)

PROMPT_PATH = Path(__file__).parent / "prompts" / "fighter.txt"
MODEL = "gemini-3.5-flash"

logger = logging.getLogger(__name__)


def _load_prompt_template() -> str:
    return PROMPT_PATH.read_text()


def _build_system_prompt(
    fighter: FighterState,
    opponent: FighterState,
    session: SessionState,
    core_data: dict,
) -> str:
    """Build the fighter agent's FULL system prompt (uncached mode)."""
    template = _load_prompt_template()

    last_turn = session.get_last_turn()
    if last_turn:
        last_summary = json.dumps(last_turn.resolution, indent=2)
    else:
        last_summary = "This is the first turn. No previous actions."

    recent = session.get_recent_history()
    if recent:
        recent_str = json.dumps(recent, indent=2)
    else:
        recent_str = "No history yet."

    return template.format(
        character_name=fighter.name,
        verse=fighter.origin,
        tier=fighter.tier,
        classification=core_data.get("classification", ""),
        summary=core_data.get("summary", ""),
        combat_personality=fighter.combat_personality,
        character_id=fighter.character_id,
        turn_number=session.turn_number + 1,
        own_condition=fighter.condition.value,
        own_effects=fighter.effects_summary,
        opponent_name=opponent.name,
        opponent_condition=opponent.condition.value,
        opponent_effects=opponent.effects_summary,
        last_turn_summary=last_summary,
        recent_history=recent_str,
    )


def _build_turn_context(
    fighter: FighterState,
    opponent: FighterState,
    session: SessionState,
) -> str:
    """Build the dynamic per-turn context (cached mode user message)."""
    last_turn = session.get_last_turn()
    if last_turn:
        last_summary = json.dumps(last_turn.resolution, indent=2)
    else:
        last_summary = "This is the first turn. No previous actions."

    recent = session.get_recent_history()
    if recent:
        recent_str = json.dumps(recent, indent=2)
    else:
        recent_str = "No history yet."

    return f"""## Turn Context
**Turn:** {session.turn_number + 1}
**Your character:** {fighter.name} (character_id: {fighter.character_id})
**Your condition:** {fighter.condition.value}
**Your active effects:** {fighter.effects_summary}
**Opponent ({opponent.name}) condition:** {opponent.condition.value}
**Opponent active effects:** {opponent.effects_summary}

### What happened last turn:
{last_summary}

### Recent fight history:
{recent_str}

Decide your action for this turn."""


def _handle_tool_call(
    function_call: types.FunctionCall,
    character_id: int,
    cache: RetrievalCache,
) -> dict:
    """Execute a retrieval tool call and return the result."""
    name = function_call.name
    args = dict(function_call.args) if function_call.args else {}

    # Force character_id to be the fighter's own ID (prevent hallucination)
    if "character_id" in args:
        args["character_id"] = character_id

    logger.debug("Fighter Agent (ID: %d) executing tool call '%s' with args: %s",
                 character_id, name, args)

    if name == "get_abilities_list":
        return get_abilities_list(character_id, cache)
    elif name == "search_abilities":
        return search_abilities(
            character_id, args.get("query", ""), cache
        )
    elif name == "get_ability_detail":
        return get_ability_detail(
            character_id, args.get("ability_name", ""), cache
        )
    elif name == "get_ability_detail_batch":
        return get_ability_detail_batch(
            character_id, args.get("ability_names", []), cache
        )
    elif name == "get_character_lore":
        return get_character_lore(character_id, cache)

    else:
        logger.error(
            "Fighter Agent (ID: %d) encountered unknown tool: %s", character_id, name)
        return {"error": f"Unknown tool: {name}"}


def run_fighter_agent(
    fighter: FighterState,
    opponent: FighterState,
    session: SessionState,
    core_data: dict,
    cache: RetrievalCache,
    api_key: str,
    cached_content_name: Optional[str] = None,
) -> dict:
    """
    Run the fighter agent for one turn.

    Args:
        fighter: This fighter's state.
        opponent: The opponent's state.
        session: Current session state (for history).
        core_data: Character core data dict.
        cache: Shared retrieval cache.
        api_key: Gemini API key.
        cached_content_name: If set, use explicit context cache.
            When using a cache, system_instruction and tools are NOT sent
            in generate_content — they're baked into the cache.

    Returns the fighter's action declaration as a dict.
    """
    logger.info("run_fighter_agent: starting turn %d decision for %s (ID: %d, cached=%s)",
                session.turn_number + 1, fighter.name, fighter.character_id,
                cached_content_name is not None)

    client = GeminiClient(api_key=api_key)

    if cached_content_name:
        return _run_cached_mode(
            client, fighter, opponent, session, cache, cached_content_name
        )
    else:
        return _run_uncached_mode(
            client, fighter, opponent, session, core_data, cache
        )


def _run_cached_mode(
    client: GeminiClient,
    fighter: FighterState,
    opponent: FighterState,
    session: SessionState,
    cache: RetrievalCache,
    cached_content_name: str,
) -> dict:
    """
    Run fighter agent with explicit context cache.

    The cache contains: system_instruction + full character sheet + tools.
    We only send the dynamic per-turn context as user message.
    No system_instruction, tools, or tool_config in generate_content.
    """
    turn_context = _build_turn_context(fighter, opponent, session)
    logger.debug("Fighter Agent %s (cached): turn context %d chars",
                 fighter.name, len(turn_context))

    contents = [
        types.Content(
            role="user",
            parts=[types.Part(text=turn_context)],
        )
    ]

    # Agentic loop: handle tool calls until we get a text response
    max_iterations = 10
    for iteration in range(max_iterations):
        logger.debug("Fighter Agent %s (cached): iteration %d/%d",
                     fighter.name, iteration + 1, max_iterations)

        # CACHED MODE: no system_instruction, no tools — they're in the cache
        response = client.generate_content(
            model=MODEL,
            contents=contents,
            config=types.GenerateContentConfig(
                cached_content=cached_content_name,
                response_mime_type="application/json",
                response_schema=FighterDeclaration,
                temperature=0.7,
            ),
        )

        candidate = response.candidates[0]
        parts = candidate.content.parts

        has_function_call = any(
            p.function_call is not None for p in parts
        )

        if not has_function_call:
            text = "".join(p.text for p in parts if p.text)
            logger.info("Fighter Agent %s (cached): final response after %d iterations",
                        fighter.name, iteration + 1)
            parsed_result = _parse_declaration(text, fighter.name)
            logger.info("Fighter Agent %s chose action: %s",
                        fighter.name, parsed_result.get("chosen_ability"))
            return parsed_result

        # Process function calls
        contents.append(candidate.content)

        function_response_parts = []
        for part in parts:
            if part.function_call is not None:
                result = _handle_tool_call(
                    part.function_call, fighter.character_id, cache
                )
                logger.debug("Fighter Agent %s: tool '%s' response size: %d chars",
                             fighter.name, part.function_call.name, len(str(result)))
                function_response_parts.append(
                    types.Part(
                        function_response=types.FunctionResponse(
                            name=part.function_call.name,
                            response={"result": result},
                        )
                    )
                )

        contents.append(
            types.Content(role="user", parts=function_response_parts)
        )

    # Fallback
    logger.warning("Fighter Agent %s (cached) exhausted iterations.", fighter.name)
    return FighterDeclaration(
        chosen_ability="basic attack",
        target="opponent",
        intent="offensive",
        reasoning="Agent exhausted tool call iterations, defaulting to basic attack.",
    ).model_dump()


def _run_uncached_mode(
    client: GeminiClient,
    fighter: FighterState,
    opponent: FighterState,
    session: SessionState,
    core_data: dict,
    cache: RetrievalCache,
) -> dict:
    """
    Run fighter agent without cache (fallback mode).

    Sends full system_instruction + tools every call.
    """
    system_prompt = _build_system_prompt(fighter, opponent, session, core_data)
    logger.debug("Fighter Agent %s (uncached): system prompt %d chars",
                 fighter.name, len(system_prompt))

    gemini_tools = types.Tool(
        function_declarations=[
            types.FunctionDeclaration(**decl) for decl in TOOL_DECLARATIONS
        ]
    )

    contents = [
        types.Content(
            role="user",
            parts=[types.Part(text="Decide your action for this turn.")],
        )
    ]

    max_iterations = 10
    for iteration in range(max_iterations):
        logger.debug("Fighter Agent %s (uncached): iteration %d/%d",
                     fighter.name, iteration + 1, max_iterations)
        response = client.generate_content(
            model=MODEL,
            contents=contents,
            config=types.GenerateContentConfig(
                system_instruction=system_prompt,
                tools=[gemini_tools],
                response_mime_type="application/json",
                response_schema=FighterDeclaration,
                temperature=0.7,
            ),
        )

        candidate = response.candidates[0]
        parts = candidate.content.parts

        has_function_call = any(
            p.function_call is not None for p in parts
        )

        if not has_function_call:
            text = "".join(p.text for p in parts if p.text)
            logger.info("Fighter Agent %s (uncached): final response after %d iterations",
                        fighter.name, iteration + 1)
            parsed_result = _parse_declaration(text, fighter.name)
            logger.info("Fighter Agent %s chose action: %s",
                        fighter.name, parsed_result.get("chosen_ability"))
            return parsed_result

        contents.append(candidate.content)

        function_response_parts = []
        for part in parts:
            if part.function_call is not None:
                result = _handle_tool_call(
                    part.function_call, fighter.character_id, cache
                )
                logger.debug("Fighter Agent %s: tool '%s' response size: %d chars",
                             fighter.name, part.function_call.name, len(str(result)))
                function_response_parts.append(
                    types.Part(
                        function_response=types.FunctionResponse(
                            name=part.function_call.name,
                            response={"result": result},
                        )
                    )
                )

        contents.append(
            types.Content(role="user", parts=function_response_parts)
        )

    logger.warning("Fighter Agent %s (uncached) exhausted iterations.", fighter.name)
    return FighterDeclaration(
        chosen_ability="basic attack",
        target="opponent",
        intent="offensive",
        reasoning="Agent exhausted tool call iterations, defaulting to basic attack.",
    ).model_dump()


def _parse_declaration(text: str, fighter_name: str = "") -> dict:
    """Extract declaration from the fighter agent's response.

    With response_schema, Gemini returns valid JSON matching FighterDeclaration.
    Try Pydantic parsing first, fall back to manual JSON extraction.
    """
    logger.debug(
        "Parsing fighter declaration for %s. Text length: %d", fighter_name, len(text))
    try:
        parsed = FighterDeclaration.model_validate_json(text).model_dump()
        logger.debug("Successfully validated declaration via Pydantic model.")
        return parsed
    except Exception as e:
        logger.warning(
            "Pydantic validation failed for fighter declaration: %s", str(e))

    json_str = _extract_json_string(text)
    if json_str:
        try:
            parsed = json.loads(json_str)
            logger.debug("Successfully parsed declaration manually.")
            return parsed
        except json.JSONDecodeError as e:
            logger.warning(
                "Manual JSON decoding failed for extracted block: %s", str(e))

    logger.error(
        "Failed to parse fighter declaration. Returning default unknown structure.")
    return {
        "chosen_ability": "unknown",
        "target": "opponent",
        "intent": "offensive",
        "reasoning": text[:500],
    }


def _extract_json_string(text: str) -> str | None:
    """Extract a JSON string from text with code fences or raw braces."""
    if "```json" in text:
        start = text.index("```json") + 7
        end = text.index("```", start)
        return text[start:end].strip()
    elif "```" in text:
        start = text.index("```") + 3
        end = text.index("```", start)
        return text[start:end].strip()
    elif "{" in text:
        start = text.index("{")
        depth = 0
        for i in range(start, len(text)):
            if text[i] == "{":
                depth += 1
            elif text[i] == "}":
                depth -= 1
                if depth == 0:
                    return text[start:i + 1]
    return None
