"""
Retrieval tool functions for the VS Simulator agent system.

These are the ONLY way agents access character data. They form a tiered
access contract: start cheap, go deeper only when needed.

All functions return plain Python dicts/lists — agents cannot
directly query the database.
"""

from dataclasses import dataclass, field
import logging
from typing import Optional

from src.db.connection import get_db
from src.retrieval.embeddings import get_search

logger = logging.getLogger(__name__)


# ── Session-Level Cache ────────────────────────────────────────────────────────

class RetrievalCache:
    """
    Per-session cache for retrieval results.

    Once an ability list or detail is fetched, it's never fetched again
    from the database in the same fight session.

    Thread-safe: uses a lock for concurrent access from parallel fighter agents.
    """

    def __init__(self):
        import threading
        self._lock = threading.Lock()
        self._abilities_lists: dict[int, list[dict]] = {}
        self._ability_details: dict[tuple[int, str], dict] = {}
        self._character_lore: dict[int, dict] = {}
        logger.debug("RetrievalCache instantiated.")

    def get_abilities_list(self, character_id: int):
        with self._lock:
            cached = self._abilities_lists.get(character_id)
            logger.debug("RetrievalCache.get_abilities_list: character_id=%d (hit=%s)", character_id, cached is not None)
            return cached

    def set_abilities_list(self, character_id: int, data: list[dict]):
        with self._lock:
            logger.debug("RetrievalCache.set_abilities_list: character_id=%d (count=%d)", character_id, len(data))
            self._abilities_lists[character_id] = data

    def get_ability_detail(self, character_id: int, name: str):
        with self._lock:
            cached = self._ability_details.get((character_id, name))
            logger.debug("RetrievalCache.get_ability_detail: character_id=%d, name='%s' (hit=%s)", character_id, name, cached is not None)
            return cached

    def set_ability_detail(self, character_id: int, name: str, data: dict):
        with self._lock:
            logger.debug("RetrievalCache.set_ability_detail: character_id=%d, name='%s'", character_id, name)
            self._ability_details[(character_id, name)] = data

    def clear(self):
        with self._lock:
            logger.debug("RetrievalCache cleared.")
            self._abilities_lists.clear()
            self._ability_details.clear()
            self._character_lore.clear()



# ── Tool Functions ─────────────────────────────────────────────────────────────

def get_character_core(character_id: int) -> dict:
    """
    Get identity data for a character.

    Returns: name, verse (origin), tier, classification, and summary.
    Always small. Injected into agent context at fight start.
    """
    logger.info("get_character_core called for character_id=%d", character_id)
    db = get_db()
    row = db.fetchone(
        """SELECT name, origin, tier, classification, summary
           FROM characters WHERE id = ?""",
        (character_id,),
    )
    if not row:
        logger.error("get_character_core failed: Character %d not found in DB", character_id)
        return {"error": f"Character {character_id} not found"}

    result = {
        "name": row["name"],
        "verse": row["origin"],
        "tier": row["tier"],
        "classification": row["classification"],
        "summary": row["summary"],
    }
    logger.debug("get_character_core result: %s", result)
    return result


def get_abilities_list(
    character_id: int, cache: Optional[RetrievalCache] = None
) -> list[dict]:
    """
    Get the complete list of ability names for a character.

    Returns names and types only — no descriptions.
    Cached in session after first call.
    """
    logger.info("get_abilities_list called for character_id=%d", character_id)
    if cache:
        cached = cache.get_abilities_list(character_id)
        if cached is not None:
            return cached

    db = get_db()
    rows = db.fetchall(
        """SELECT id, name, type FROM abilities
           WHERE character_id = ?
           ORDER BY type, name""",
        (character_id,),
    )

    result = [
        {"id": r["id"], "name": r["name"], "type": r["type"]}
        for r in rows
    ]

    logger.debug("get_abilities_list loaded %d abilities from database", len(result))
    if cache is not None:
        cache.set_abilities_list(character_id, result)

    return result



def search_abilities(
    character_id: int,
    query: str,
    cache: Optional[RetrievalCache] = None,
    top_k: int = 5,
) -> list[dict]:
    """
    Semantic search over a character's ability descriptions.

    Args:
        character_id: The character to search within.
        query: Free-form natural language query
               (e.g., "resistance to time manipulation").
        top_k: Number of results to return.

    Returns:
        List of {name, type, similarity, summary} dicts, best match first.
    """
    logger.info("search_abilities: character_id=%d, query='%s', top_k=%d", character_id, query, top_k)
    db = get_db()
    search = get_search()

    # Get all ability IDs for this character
    abilities = get_abilities_list(character_id, cache)
    if not abilities:
        logger.warning("search_abilities: No abilities found for character_id=%d", character_id)
        return []

    ability_ids = [a["id"] for a in abilities]
    id_to_info = {a["id"]: a for a in abilities}

    # Semantic search within this character's abilities
    results = search.search_by_ability_ids(ability_ids, query, top_k)

    output = []
    for ability_id, score in results:
        info = id_to_info.get(ability_id, {})

        # Get a one-line summary (first 200 chars of description)
        detail = _get_cached_detail(character_id, info.get("name", ""), cache)
        summary = detail.get("description", "")[:200]
        if len(detail.get("description", "")) > 200:
            summary += "..."

        output.append({
            "name": info.get("name", "Unknown"),
            "type": info.get("type", "power"),
            "similarity": round(score, 4),
            "summary": summary,
        })

    logger.debug("search_abilities returned %d matched abilities", len(output))
    return output


def get_ability_detail(
    character_id: int,
    ability_name: str,
    cache: Optional[RetrievalCache] = None,
) -> dict:
    """
    Get the full description of a single named ability.

    The ability_name MUST be an exact string from get_abilities_list
    or search_abilities. Agents cannot invent ability names.
    """
    logger.info("get_ability_detail: character_id=%d, ability_name='%s'", character_id, ability_name)
    return _get_cached_detail(character_id, ability_name, cache)


def get_ability_detail_batch(
    character_id: int,
    ability_names: list[str],
    cache: Optional[RetrievalCache] = None,
) -> list[dict]:
    """
    Get full descriptions for multiple abilities in one call.

    Same as get_ability_detail but batched for efficiency.
    """
    logger.info("get_ability_detail_batch: character_id=%d, ability_names=%s", character_id, ability_names)
    return [
        _get_cached_detail(character_id, name, cache)
        for name in ability_names
    ]


def get_character_lore(
    character_id: int, cache: Optional[RetrievalCache] = None
) -> dict:
    """
    Get personality notes, combat tendencies, and lore.

    Called once per character at fight start. Cached in session.
    """
    logger.info("get_character_lore called for character_id=%d", character_id)
    if cache:
        cached = cache.get_ability_detail(character_id, '__lore__')
        if cached is not None:
            return cached

    db = get_db()
    row = db.fetchone(
        "SELECT summary, info_stats FROM characters WHERE id = ?",
        (character_id,),
    )
    if not row:
        logger.error("get_character_lore failed: Character %d not found in DB", character_id)
        return {"error": f"Character {character_id} not found"}

    import json
    info_stats = json.loads(row["info_stats"]) if row["info_stats"] else {}

    result = {
        "summary": row["summary"],
        "intelligence": info_stats.get("Intelligence", ""),
        "weaknesses": info_stats.get("Weaknesses", ""),
        "stamina": info_stats.get("Stamina", ""),
        "standard_equipment": info_stats.get("Standard Equipment", ""),
    }

    logger.debug("get_character_lore loaded successfully for character_id=%d", character_id)
    if cache is not None:
        cache.set_ability_detail(character_id, '__lore__', result)

    return result


# ── Internal Helpers ───────────────────────────────────────────────────────────

def _get_cached_detail(
    character_id: int,
    ability_name: str,
    cache: Optional[RetrievalCache],
) -> dict:
    """Get ability detail with optional cache lookup."""
    cache_key_name = ability_name

    if cache:
        cached = cache.get_ability_detail(character_id, cache_key_name)
        if cached is not None:
            return cached

    logger.debug("Retrieval DB Lookup: character_id=%d, ability_name='%s'", character_id, ability_name)
    db = get_db()
    row = db.fetchone(
        """SELECT name, type, description FROM abilities
           WHERE character_id = ? AND name = ?""",
        (character_id, ability_name),
    )

    if not row:
        logger.warning("Ability '%s' not found for character_id=%d in database", ability_name, character_id)
        result = {
            "name": ability_name,
            "error": f"Ability '{ability_name}' not found for character {character_id}",
        }
    else:
        result = {
            "name": row["name"],
            "type": row["type"],
            "description": row["description"],
        }

    if cache is not None:
        cache.set_ability_detail(character_id, cache_key_name, result)

    return result



# ── Tool Declarations (for Gemini function calling) ────────────────────────────

TOOL_DECLARATIONS = [
    {
        "name": "get_abilities_list",
        "description": (
            "Get the complete list of ability and attack names for a character. "
            "Returns names and types only, no descriptions. Use this to get an "
            "overview before investigating specific abilities."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "character_id": {
                    "type": "integer",
                    "description": "The character's database ID.",
                }
            },
            "required": ["character_id"],
        },
    },
    {
        "name": "search_abilities",
        "description": (
            "Semantic search over a character's abilities. Use a natural language "
            "query to find relevant abilities (e.g., 'resistance to time manipulation', "
            "'can fly', 'regeneration from death'). Returns top matches with summaries."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "character_id": {
                    "type": "integer",
                    "description": "The character's database ID.",
                },
                "query": {
                    "type": "string",
                    "description": (
                        "Natural language description of the ability concept "
                        "you're looking for."
                    ),
                },
            },
            "required": ["character_id", "query"],
        },
    },
    {
        "name": "get_ability_detail",
        "description": (
            "Get the full description of a single named ability. The ability_name "
            "must be an exact name returned by get_abilities_list or search_abilities. "
            "Do NOT invent ability names."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "character_id": {
                    "type": "integer",
                    "description": "The character's database ID.",
                },
                "ability_name": {
                    "type": "string",
                    "description": "Exact ability name from a previous lookup.",
                },
            },
            "required": ["character_id", "ability_name"],
        },
    },
    {
        "name": "get_ability_detail_batch",
        "description": (
            "Get full descriptions for multiple abilities at once. Use when you "
            "need to review several abilities before making a decision. All names "
            "must be exact strings from previous lookups."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "character_id": {
                    "type": "integer",
                    "description": "The character's database ID.",
                },
                "ability_names": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "List of exact ability names.",
                },
            },
            "required": ["character_id", "ability_names"],
        },
    },
    {
        "name": "get_character_lore",
        "description": (
            "Get personality notes, combat tendencies, weaknesses, stamina, "
            "and equipment for a character. Use at fight start to understand "
            "how the character fights."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "character_id": {
                    "type": "integer",
                    "description": "The character's database ID.",
                }
            },
            "required": ["character_id"],
        },
    },
]
