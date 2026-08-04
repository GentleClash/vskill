"""
Fuzzy character name resolution.

Finds characters by name using FTS5 (BM25 ranked) with fallback
to the VS Battles Wiki opensearch API for unmatched queries.
"""

import json
import urllib.request
import urllib.parse
import logging
from dataclasses import dataclass
from typing import Optional

from src.db.connection import get_db

logger = logging.getLogger(__name__)


@dataclass
class CharacterMatch:
    """A character search result."""
    id: int
    page_title: str
    name: str
    origin: str
    tier: str
    score: Optional[float] = None  # BM25 rank (lower = better match)


def find_character(query: str, limit: int = 5) -> list[CharacterMatch]:
    """
    Fuzzy search for a character by name.

    Uses FTS5 BM25 ranking scoped to page_title and name columns.
    Falls back to wiki opensearch API if no local results found.

    Args:
        query: User's search string (e.g., "goku", "naruto part 1", "superman")
        limit: Maximum results to return.

    Returns:
        List of CharacterMatch, best match first.
    """
    logger.info("find_character called with query='%s', limit=%d", query, limit)
    db = get_db()

    # Sanitize query for FTS5 (escape special chars)
    clean_query = _fts5_escape(query)
    logger.debug("Searching with FTS5. Cleaned query: '%s'", clean_query)

    # Primary: FTS5 search over page_title and name
    results = db.fetchall(
        """SELECT c.id, c.page_title, c.name, c.origin, c.tier, f.rank
           FROM characters_fts f
           JOIN characters c ON c.id = f.rowid
           WHERE characters_fts MATCH ?
           ORDER BY f.rank
           LIMIT ?""",
         (f"page_title:{clean_query} OR name:{clean_query}", limit),
    )

    if results:
        logger.info("FTS5 query search returned %d matches", len(results))
        return [
            CharacterMatch(
                id=r["id"],
                page_title=r["page_title"],
                name=r["name"],
                origin=r["origin"],
                tier=r["tier"],
                score=r["rank"],
            )
            for r in results
        ]

    logger.debug("FTS5 search yielded no results. Trying LIKE database search fallback.")

    # Fallback: LIKE search (handles cases FTS5 tokenizer misses)
    like_pattern = f"%{query}%"
    results = db.fetchall(
        """SELECT id, page_title, name, origin, tier
           FROM characters
           WHERE page_title LIKE ? OR name LIKE ?
           ORDER BY
             CASE WHEN page_title LIKE ? THEN 0 ELSE 1 END,
             LENGTH(page_title)
           LIMIT ?""",
        (like_pattern, like_pattern, like_pattern, limit),
    )

    if results:
        logger.info("LIKE database search fallback returned %d matches", len(results))
        return [
            CharacterMatch(
                id=r["id"],
                page_title=r["page_title"],
                name=r["name"],
                origin=r["origin"],
                tier=r["tier"],
            )
            for r in results
        ]

    logger.info("Database searches returned no matches. Falling back to Wiki OpenSearch API.")
    # Last resort: wiki opensearch API
    return _wiki_opensearch(query, limit)


def resolve_character(query: str) -> Optional[CharacterMatch]:
    """
    Resolve a query to a single best-match character.

    Returns None if no match found.
    """
    logger.info("Resolving query '%s' to a single best character match", query)
    matches = find_character(query, limit=1)
    if matches:
        logger.info("Resolved query '%s' to character match: %s (id=%d)", query, matches[0].name, matches[0].id)
        return matches[0]
    logger.warning("Could not resolve query '%s' to any character", query)
    return None



def _fts5_escape(query: str) -> str:
    """Escape special FTS5 characters and format for search."""
    # Remove FTS5 operators that could break the query
    cleaned = query.replace('"', '').replace("'", '')
    for char in ['(', ')', '{', '}', '[', ']', '*', '+', '-', '^', '~', ':']:
        cleaned = cleaned.replace(char, ' ')
    # Collapse whitespace and add implicit OR between words for broad matching
    words = cleaned.split()
    if not words:
        return '""'
    # Use prefix matching on last word for autocomplete-like behavior
    if len(words) == 1:
        return f'"{words[0]}"*'
    return " ".join(f'"{w}"' for w in words)


def _wiki_opensearch(query: str, limit: int) -> list[CharacterMatch]:
    """Fallback: search the VS Battles Wiki opensearch API."""
    db = get_db()
    encoded_query = urllib.parse.quote(query)
    url = (
        f"https://vsbattles.fandom.com/api.php?"
        f"action=opensearch&format=json&search={encoded_query}"
        f"&limit={limit}&formatversion=2"
    )

    logger.debug("Requesting wiki opensearch API: %s", url)
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "VSSkill/1.0"})
        with urllib.request.urlopen(req, timeout=10) as resp:
            result = json.loads(resp.read())
            titles = result[1] if len(result) > 1 else []
            logger.debug("Wiki OpenSearch response titles: %s", titles)
    except Exception as e:
        logger.error("Failed wiki opensearch API request to %s: %s", url, str(e), exc_info=True)
        return []

    # Try to match returned titles to our local DB
    matches = []
    for title in titles:
        logger.debug("Attempting to resolve wiki title '%s' in local database", title)
        row = db.fetchone(
            "SELECT id, page_title, name, origin, tier FROM characters WHERE page_title = ?",
            (title,),
        )
        if row:
            logger.debug("Successfully matched wiki title '%s' to character ID %d", title, row["id"])
            matches.append(
                CharacterMatch(
                    id=row["id"],
                    page_title=row["page_title"],
                    name=row["name"],
                    origin=row["origin"],
                    tier=row["tier"],
                )
            )
        else:
            logger.warning("Wiki title '%s' was not found in local database characters table", title)

    logger.info("Wiki OpenSearch fallback query '%s' resolved to %d local matches", query, len(matches))
    return matches

