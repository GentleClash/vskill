"""
Explicit context caching for fighter agents.

Creates a Gemini CachedContent object per fighter at fight start, containing:
- Static system instruction (character identity, rules, personality)
- Full character sheet (all abilities with descriptions — NO truncation)
- Tool declarations (baked into cache)

Each turn, the fighter agent calls generate_content with cached_content=name
and only sends the dynamic per-turn context (conditions, last turn, history).

Constraints:
- tools, system_instruction, and tool_config MUST be in the cache, not in generate_content
- Minimum token threshold: 4,096 tokens (easily met by any character sheet)
- Cache TTL: 10 minutes (a fight typically lasts 2-5 minutes)
"""

import logging
from pathlib import Path
from typing import Optional

from google import genai
from google.genai import types
from src.agents.gemini_client import create_genai_client

from src.retrieval.tools import (
    TOOL_DECLARATIONS,
    RetrievalCache,
    get_abilities_list,
    get_ability_detail,
    get_character_lore,
)

logger = logging.getLogger(__name__)

PROMPT_PATH = Path(__file__).parent / "prompts" / "fighter.txt"
STATIC_PROMPT_PATH = Path(__file__).parent / "prompts" / "fighter_static.txt"
MODEL = "gemini-3.5-flash"
CACHE_TTL = "600s"  # 10 minutes


def _build_full_character_sheet(
    character_id: int,
    core_data: dict,
    cache: RetrievalCache,
) -> str:
    """
    Build the complete character sheet with ALL ability details.

    No truncation — the full descriptions are included so the agent
    has complete information without needing tool calls for basic lookups.
    """
    abilities = get_abilities_list(character_id, cache)
    lore = get_character_lore(character_id, cache)

    # Build detailed abilities section
    abilities_text = []
    for ab in abilities:
        detail = get_ability_detail(character_id, ab["name"], cache)
        desc = detail.get("description", "No description available.")
        abilities_text.append(
            f"### {ab['name']} ({ab['type']})\n{desc}"
        )

    sheet = f"""# Character Sheet: {core_data.get('name', 'Unknown')}

## Identity
- **Name:** {core_data.get('name', 'Unknown')}
- **Verse:** {core_data.get('verse', 'Unknown')}
- **Tier:** {core_data.get('tier', 'Unknown')}
- **Classification:** {core_data.get('classification', 'Unknown')}

## Summary
{core_data.get('summary', 'No summary available.')}

## Lore & Personality
- **Intelligence:** {lore.get('intelligence', 'Unknown')}
- **Weaknesses:** {lore.get('weaknesses', 'Unknown')}
- **Stamina:** {lore.get('stamina', 'Unknown')}
- **Standard Equipment:** {lore.get('standard_equipment', 'Unknown')}

## Complete Abilities ({len(abilities)} total)

{chr(10).join(abilities_text)}
"""
    logger.info(
        "Built full character sheet for %s: %d abilities, %d chars (~%d tokens)",
        core_data.get("name"), len(abilities), len(sheet), len(sheet) // 4,
    )
    return sheet


def _load_static_prompt() -> str:
    """Load the static (cacheable) portion of the fighter prompt."""
    if STATIC_PROMPT_PATH.exists():
        return STATIC_PROMPT_PATH.read_text()

    # Fallback: generate from the full template by stripping dynamic placeholders
    # This should not normally happen — the static prompt file should be created
    logger.warning(
        "fighter_static.txt not found, using inline static prompt")
    return _INLINE_STATIC_PROMPT


_INLINE_STATIC_PROMPT = """You are a Fighter Agent in the VS Battles Simulator.

## Your Character
Your complete character sheet (identity, abilities, lore) is provided in the cached context.
You have access to ALL of your abilities — their full descriptions are included.

## Your Role
You decide what your character does each turn based ONLY on their documented abilities from the VS Battles Wiki. You are playing this character — think like them, fight like them.

## Rules
1. **Only use documented abilities.** You may ONLY use abilities that appear in your character sheet. If an ability isn't listed, you cannot use it.
2. **Never invent abilities.** Do not create powers, resistances, or techniques that aren't in your character sheet.
3. **Never assume the opponent's abilities.** You know the opponent's name and current state, but not their full ability set.
4. **Play in character.** Use your character's combat personality to guide decisions.
5. **Declare ONE primary action per turn.** You may also declare a secondary/contingency action.
6. **React to what happened last turn.** If the opponent used a specific ability against you, respond appropriately.

## Available Tools
Even though your full ability sheet is in context, you still have retrieval tools for focused queries:
- `get_abilities_list(character_id)` — Re-list all ability names.
- `search_abilities(character_id, query)` — Semantic search for specific concepts (e.g., "resistance to fire").
- `get_ability_detail(character_id, ability_name)` — Re-read a specific ability's full description.
- `get_ability_detail_batch(character_id, ability_names)` — Re-read multiple abilities at once.

## Output Format
Output your declaration in this JSON format:

```json
{
  "chosen_ability": "Exact ability name from your character sheet",
  "target": "opponent",
  "intent": "offensive|defensive|utility|counter",
  "reasoning": "Why this ability right now, given the opponent's state and last action",
  "secondary_action": {
    "ability": "Exact ability name (optional)",
    "intent": "What this does if the primary is countered",
    "condition": "When to use this instead"
  }
}
```

Think carefully. The Resolver will evaluate whether your action succeeds based on actual ability interactions.
"""


def create_fighter_cache(
    character_id: int,
    core_data: dict,
    cache: RetrievalCache,
    api_key: str,
) -> Optional[str]:
    """
    Create an explicit Gemini context cache for a fighter.

    Returns the cache name string (e.g., "cachedContents/xxx") on success,
    or None if caching fails (caller should fall back to uncached mode).
    """
    try:
        # Build the full character sheet
        sheet = _build_full_character_sheet(character_id, core_data, cache)

        # Build static system instruction
        static_prompt = _load_static_prompt()
        system_instruction = f"{static_prompt}\n\n{sheet}"

        # Build tool declarations for the cache
        gemini_tools = types.Tool(
            function_declarations=[
                types.FunctionDeclaration(**decl)
                for decl in TOOL_DECLARATIONS
            ]
        )

        # Create the Gemini client
        client = create_genai_client(api_key=api_key)

        display_name = f"fighter_{core_data.get('name', 'unknown')}_{character_id}"

        logger.info(
            "Creating context cache for %s (ID: %d). "
            "System instruction: %d chars, TTL: %s",
            core_data.get("name"), character_id,
            len(system_instruction), CACHE_TTL,
        )

        cached_content = client.caches.create(
            model=MODEL,
            config=types.CreateCachedContentConfig(
                system_instruction=system_instruction,
                contents=[
                    types.Content(
                        role="user",
                        parts=[types.Part(
                            text="You are ready. Wait for turn instructions."
                        )],
                    ),
                    types.Content(
                        role="model",
                        parts=[types.Part(
                            text="Understood. I have reviewed my complete character sheet and am ready for combat. Awaiting turn context."
                        )],
                    ),
                ],
                tools=[gemini_tools],
                display_name=display_name,
                ttl=CACHE_TTL,
            ),
        )

        logger.info(
            "Context cache created for %s: name=%s",
            core_data.get("name"), cached_content.name,
        )
        return cached_content.name

    except Exception as e:
        logger.warning(
            "Failed to create context cache for %s (ID: %d): %s. "
            "Fighter will use uncached mode.",
            core_data.get("name"), character_id, str(e),
            exc_info=True,
        )
        return None


def delete_fighter_cache(cache_name: str, api_key: str):
    """Delete a fighter's context cache after the fight ends."""
    try:
        client = create_genai_client(api_key=api_key)
        client.caches.delete(name=cache_name)
        logger.info("Deleted context cache: %s", cache_name)
    except Exception as e:
        logger.warning(
            "Failed to delete context cache %s: %s (it will auto-expire via TTL)",
            cache_name, str(e),
        )
