"""
Resolver Agent: determines what actually happened each turn.

Takes both fighter declarations, resolves contradictions and ability
interactions, and produces the canonical turn account.
Uses Gemini 3.5 Flash with optional tool calling for ability verification.
"""

import json
import logging
from pathlib import Path

from google.genai import types

from src.agents.gemini_client import GeminiClient
from src.agents.schemas import Resolution

from src.battle.state import SessionState
from src.retrieval.tools import (
    TOOL_DECLARATIONS,
    RetrievalCache,
    search_abilities,
    get_ability_detail,
    get_ability_detail_batch,
)

PROMPT_PATH = Path(__file__).parent / "prompts" / "resolver.txt"
MODEL = "gemini-3.5-flash"

logger = logging.getLogger(__name__)


def _load_prompt_template() -> str:
    return PROMPT_PATH.read_text()


def _build_system_prompt(
    session: SessionState,
    fighter_a_declaration: dict,
    fighter_b_declaration: dict,
) -> str:
    """Build the resolver's system prompt with all context."""
    template = _load_prompt_template()

    fa = session.fighter_a
    fb = session.fighter_b

    return template.format(
        turn_number=session.turn_number + 1,
        fighter_a_name=fa.name,
        fighter_a_id=fa.character_id,
        fighter_a_condition=fa.condition.value,
        fighter_a_effects=fa.effects_summary,
        fighter_b_name=fb.name,
        fighter_b_id=fb.character_id,
        fighter_b_condition=fb.condition.value,
        fighter_b_effects=fb.effects_summary,
        fighter_a_declaration=json.dumps(fighter_a_declaration, indent=2),
        fighter_b_declaration=json.dumps(fighter_b_declaration, indent=2),
    )


def _handle_tool_call(
    function_call: types.FunctionCall,
    session: SessionState,
    cache: RetrievalCache,
) -> dict:
    """Execute a retrieval tool call for the resolver."""
    name = function_call.name
    args = dict(function_call.args) if function_call.args else {}

    character_id = int(args.get("character_id", 0))

    # Verify the character_id belongs to one of the fighters
    valid_ids = {session.fighter_a.character_id, session.fighter_b.character_id}
    if character_id not in valid_ids:
        logger.error("Resolver Agent _handle_tool_call: invalid character_id %d (expected %s)", character_id, valid_ids)
        return {"error": f"Invalid character_id {character_id}"}

    logger.debug("Resolver Agent executing tool call '%s' for character ID %d with args: %s", name, character_id, args)

    if name == "search_abilities":
        return search_abilities(character_id, args.get("query", ""), cache)
    elif name == "get_ability_detail":
        return get_ability_detail(
            character_id, args.get("ability_name", ""), cache
        )
    elif name == "get_ability_detail_batch":
        return get_ability_detail_batch(
            character_id, args.get("ability_names", []), cache
        )
    else:
        logger.error("Resolver Agent encountered unknown tool: %s", name)
        return {"error": f"Unknown tool: {name}"}


def run_resolver_agent(
    session: SessionState,
    fighter_a_declaration: dict,
    fighter_b_declaration: dict,
    cache: RetrievalCache,
    api_key: str,
) -> dict:
    """
    Run the resolver agent for one turn.

    Returns the canonical resolution as a dict.
    """
    logger.info("run_resolver_agent: starting turn %d resolution", session.turn_number + 1)
    logger.debug("Fighter A declaration: %s", fighter_a_declaration)
    logger.debug("Fighter B declaration: %s", fighter_b_declaration)

    client = GeminiClient(api_key=api_key)

    system_prompt = _build_system_prompt(
        session, fighter_a_declaration, fighter_b_declaration
    )
    logger.debug("Resolver system prompt generated (%d chars)", len(system_prompt))

    # Resolver gets a subset of tools (search + detail, not list)
    resolver_tools = [
        decl for decl in TOOL_DECLARATIONS
        if decl["name"] in ("search_abilities", "get_ability_detail", "get_ability_detail_batch")
    ]

    gemini_tools = types.Tool(
        function_declarations=[
            types.FunctionDeclaration(**decl) for decl in resolver_tools
        ]
    )

    contents = [
        types.Content(
            role="user",
            parts=[types.Part(text="Resolve this turn.")],
        )
    ]

    # Agentic loop
    max_iterations = 8
    for iteration in range(max_iterations):
        logger.debug("Resolver Agent: iteration %d/%d of tool-use loop", iteration + 1, max_iterations)
        response = client.generate_content(
            model=MODEL,
            contents=contents,
            config=types.GenerateContentConfig(
                system_instruction=system_prompt,
                tools=[gemini_tools],
                response_mime_type="application/json",
                response_schema=Resolution,
                temperature=0.3,  # Lower temperature for more consistent resolution
            ),
        )

        candidate = response.candidates[0]
        parts = candidate.content.parts

        has_function_call = any(p.function_call is not None for p in parts)

        if not has_function_call:
            text = "".join(p.text for p in parts if p.text)
            logger.info("Resolver Agent: final text response received after %d iterations", iteration + 1)
            parsed_result = _parse_resolution(text)
            logger.info("Resolver Agent successfully resolved turn: %s events, fight_continues=%s", len(parsed_result.get("events", [])), parsed_result.get("fight_continues"))
            return parsed_result

        contents.append(candidate.content)

        function_response_parts = []
        for part in parts:
            if part.function_call is not None:
                result = _handle_tool_call(
                    part.function_call, session, cache
                )
                logger.debug("Resolver Agent: tool '%s' response size: %d chars", part.function_call.name, len(str(result)))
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
    logger.warning("Resolver Agent exhausted all %d tool iterations. Using fallback resolution.", max_iterations)
    return {
        "events": [{"description": "Both fighters clash inconclusively.", "outcome": "stalemate"}],
        "state_changes": {
            "fighter_a": {"condition": session.fighter_a.condition.value, "effects_added": [], "effects_removed": []},
            "fighter_b": {"condition": session.fighter_b.condition.value, "effects_added": [], "effects_removed": []},
        },
        "contradiction_resolution": "Resolver exhausted iterations.",
        "fight_continues": True,
        "fight_end_reason": None,
    }


def _parse_resolution(text: str) -> dict:
    """Extract JSON resolution from the resolver's response.

    With response_schema, Gemini returns valid JSON matching Resolution.
    Try Pydantic parsing first, fall back to manual extraction.
    """
    logger.debug("Parsing resolution. Text length: %d", len(text))
    # Try Pydantic parsing (from response_schema)
    try:
        parsed = Resolution.model_validate_json(text).model_dump()
        logger.debug("Successfully validated resolution via Pydantic model.")
        return parsed
    except Exception as e:
        logger.warning("Pydantic validation failed for resolution: %s", str(e))

    # Fallback: manual JSON extraction
    json_str = _extract_json_string(text)
    if json_str:
        try:
            result = json.loads(json_str)
            logger.debug("Successfully parsed resolution manually.")
            if "events" not in result:
                result["events"] = [{"description": text[:200]}]
            if "state_changes" not in result:
                result["state_changes"] = {}
            if "fight_continues" not in result:
                result["fight_continues"] = True
            return result
        except json.JSONDecodeError as e:
            logger.warning("Manual JSON decoding failed for extracted block: %s", str(e))


    return _fallback_resolution(text)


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


def _fallback_resolution(text: str) -> dict:
    """Create a minimal resolution when parsing fails."""
    return {
        "events": [{"description": text[:500], "outcome": "unclear"}],
        "state_changes": {},
        "contradiction_resolution": "Resolution output could not be parsed.",
        "fight_continues": True,
        "fight_end_reason": None,
    }
