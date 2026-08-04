#!/usr/bin/env python3
"""
Ingestion pipeline: vswiki.json → SQLite database.

Handles:
- Malformed JSON repair (item-by-item via json_repair)
- Ability name/description splitting
- Inline citation stripping
- Notable attacks ingestion
- FTS5 index creation
"""

import json
import re
import sqlite3
import sys
from pathlib import Path
from json_repair import repair_json
from tqdm import tqdm

# ── Paths ──────────────────────────────────────────────────────────────────────

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
JSON_PATH = PROJECT_ROOT / "assets" / "vswiki.json"
DB_PATH = PROJECT_ROOT / "data" / "vskill.db"


# ── Citation Stripping ─────────────────────────────────────────────────────────

def strip_citations(text: str) -> str:
    """Remove inline citations from ability text (best-effort, ~90% coverage)."""
    # "Naruto Chapter 538" / "Chapter 538" / "Episode 3"
    text = re.sub(
        r'(?:[A-Z][a-zA-Z\s\-:\']{0,40})?'
        r'(?:Chapter|Episode|Volume|Issue)\s+\d+[\w\-]*',
        '', text
    )
    # "Book Name, Page 123" / "Databook, page 45-46"
    text = re.sub(r'[A-Z][\w\s]{2,30},\s*[Pp]ages?\s+\d+[\-\d]*', '', text)
    # Japanese book refs "Jin no Sho, page 202"
    text = re.sub(r'[A-Za-z][\w\s]*no\s+Sh[oō],?\s*pages?\s+\d+[\-\d]*', '', text)
    # "Tō no Sho, Page 195" style  
    text = re.sub(r'[A-ZŌōū][\w\s]*,\s*Page\s+\d+', '', text)
    # Collapse multiple spaces / leading/trailing whitespace
    text = re.sub(r'\s{2,}', ' ', text).strip()
    return text


def clean_summary(text: str, character_name: str) -> str:
    """
    Clean the summary field.
    
    Fixes the 'Nihongo' template artifact: the VS Battles Wiki uses
    {{Nihongo|Name|Kanji}} templates for Japanese names, and the scraper
    dumps the literal word 'Nihongo' where the character's actual name
    should be. This affects ~1,531 characters.
    """
    if not text:
        return text
    
    # Replace leading "Nihongo" with the character's first name
    # Handles: "Nihongo is a..." -> "Saitama is a..."
    # Also: "Nihongo are the..." -> "Abyss Mages are the..."
    first_name = character_name.split(',')[0].split('(')[0].strip()
    if first_name and text.startswith('Nihongo'):
        text = first_name + text[7:]  # len('Nihongo') == 7
    
    # Replace remaining inline "Nihongo" (e.g., "known as the Nihongo")
    # Use str.replace (not re.sub) because names can contain backslashes
    text = text.replace('the Nihongo', f'the {first_name}')
    text = text.replace('a Nihongo', f'a {first_name}')
    text = text.replace('an Nihongo', f'an {first_name}')
    
    # Strip citations from summary too
    text = strip_citations(text)
    
    return text


# ── Ability Name/Description Splitting ─────────────────────────────────────────

def split_ability(raw_text: str) -> tuple[str, str]:
    """
    Split 'AbilityName (description)' into (name, full_cleaned_text).
    
    Returns (name, cleaned_description) where description is the full text
    with citations stripped. Name is the part before the first '('.
    """
    cleaned = strip_citations(raw_text)
    
    # Try to split on first '('
    paren_idx = cleaned.find('(')
    if paren_idx > 0:
        name = cleaned[:paren_idx].strip()
        # Remove trailing commas, semicolons, ampersands from name
        name = name.rstrip(',;& ')
        if name:
            return name, cleaned
    
    # No parens or name was empty → use full text as both
    # Truncate name to first 80 chars for display
    name = cleaned[:80].strip()
    if len(cleaned) > 80:
        name = name.rsplit(' ', 1)[0]  # Don't break mid-word
    return name, cleaned


def split_notable_attack(raw_text: str) -> tuple[str, str]:
    """
    Split 'AttackName: description' into (name, full_cleaned_text).
    """
    cleaned = strip_citations(raw_text)
    
    # Try to split on first ':'
    colon_idx = cleaned.find(':')
    if 0 < colon_idx < 80:  # Colon should be in a reasonable name-length range
        name = cleaned[:colon_idx].strip()
        if name:
            return name, cleaned
    
    # Fallback: use truncated text as name
    name = cleaned[:80].strip()
    if len(cleaned) > 80:
        name = name.rsplit(' ', 1)[0]
    return name, cleaned


# ── JSON Streaming + Repair ────────────────────────────────────────────────────

def stream_items(json_path: Path) -> list[dict]:
    """
    Read the malformed JSON file using boundary-based item-by-item repair.
    
    Full-file json_repair merges ~19K items due to unescaped quotes breaking
    JSON boundaries. Instead, we split on the reliable boundary pattern
    ("page_id": DIGITS }) and repair each item individually.
    This achieves 100% recovery of all items.
    """
    print(f"Reading {json_path} ({json_path.stat().st_size / 1e6:.0f} MB)...")
    raw = json_path.read_text(errors='replace')
    
    # Find all item-ending boundaries: "page_id": <digits> <ws> }
    boundary_pattern = re.compile(r'"page_id":\s*\d+\s*\}')
    boundaries = [(m.start(), m.end()) for m in boundary_pattern.finditer(raw)]
    print(f"Found {len(boundaries)} item boundaries")
    
    # First item starts at the first { after the opening [
    first_open = raw.index('{')
    
    items = []
    failed = 0
    repaired_count = 0
    
    for i in tqdm(range(len(boundaries)), desc="Parsing items"):
        # Determine start of this item
        if i == 0:
            start = first_open
        else:
            # Find the next { after the previous boundary's closing }
            prev_end = boundaries[i - 1][1]
            start = raw.find('{', prev_end)
            if start < 0:
                failed += 1
                continue
        
        end = boundaries[i][1]
        item_str = raw[start:end]
        
        # Fast path: try json.loads directly (works for ~95% of items)
        try:
            obj = json.loads(item_str)
            if isinstance(obj, dict) and 'page_id' in obj:
                items.append(obj)
                continue
        except json.JSONDecodeError:
            pass
        
        # Slow path: repair malformed JSON (unescaped quotes etc.)
        try:
            repaired = repair_json(item_str)
            obj = json.loads(repaired)
            if isinstance(obj, dict) and 'page_id' in obj:
                items.append(obj)
                repaired_count += 1
            else:
                failed += 1
        except Exception:
            failed += 1
    
    print(f"Parsed {len(items)} items ({repaired_count} needed repair), {failed} failed")
    return items


# ── SQLite Schema ──────────────────────────────────────────────────────────────

SCHEMA_SQL = """
-- Core character data
CREATE TABLE IF NOT EXISTS characters (
    id              INTEGER PRIMARY KEY,
    page_id         INTEGER UNIQUE NOT NULL,
    page_title      TEXT NOT NULL,
    name            TEXT NOT NULL,
    origin          TEXT,
    tier            TEXT,
    classification  TEXT,
    summary         TEXT,
    info_stats      TEXT,
    key_forms       TEXT
);

-- Abilities (powers + notable attacks unified)
CREATE TABLE IF NOT EXISTS abilities (
    id              INTEGER PRIMARY KEY,
    character_id    INTEGER NOT NULL REFERENCES characters(id),
    type            TEXT NOT NULL CHECK(type IN ('power', 'attack')),
    name            TEXT NOT NULL,
    description     TEXT NOT NULL,
    UNIQUE(character_id, type, name)
);

CREATE INDEX IF NOT EXISTS idx_abilities_character ON abilities(character_id);

-- FTS5 for character name search
CREATE VIRTUAL TABLE IF NOT EXISTS characters_fts USING fts5(
    page_title, name, origin, classification,
    content='characters', content_rowid='id'
);

-- Triggers to keep FTS5 in sync
CREATE TRIGGER IF NOT EXISTS characters_ai AFTER INSERT ON characters BEGIN
    INSERT INTO characters_fts(rowid, page_title, name, origin, classification)
    VALUES (new.id, new.page_title, new.name, new.origin, new.classification);
END;

-- FTS5 for ability text search
CREATE VIRTUAL TABLE IF NOT EXISTS abilities_fts USING fts5(
    name, description,
    content='abilities', content_rowid='id'
);

CREATE TRIGGER IF NOT EXISTS abilities_ai AFTER INSERT ON abilities BEGIN
    INSERT INTO abilities_fts(rowid, name, description)
    VALUES (new.id, new.name, new.description);
END;
"""


# ── Ingestion Logic ────────────────────────────────────────────────────────────

def create_db(db_path: Path) -> sqlite3.Connection:
    """Create/reset the SQLite database with schema."""
    db_path.parent.mkdir(parents=True, exist_ok=True)
    
    # Remove existing DB for clean rebuild
    if db_path.exists():
        db_path.unlink()
        print(f"Removed existing database: {db_path}")
    
    conn = sqlite3.connect(str(db_path))
    conn.executescript(SCHEMA_SQL)
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA synchronous=NORMAL")
    conn.execute("PRAGMA cache_size=-64000")  # 64MB cache
    print(f"Created database: {db_path}")
    return conn


def ingest_item(conn: sqlite3.Connection, item: dict) -> tuple[int, int, int]:
    """
    Ingest a single character item into the database.
    
    Returns (1, num_powers, num_attacks) on success, (0, 0, 0) on skip.
    """
    info = item.get('info_and_stats', {})
    name = info.get('Name', '').strip()
    page_title = item.get('page_title', '').strip()
    page_id = item.get('page_id')
    
    if not name or not page_id:
        return 0, 0, 0
    
    # Insert character
    try:
        cursor = conn.execute(
            """INSERT INTO characters 
               (page_id, page_title, name, origin, tier, classification, 
                summary, info_stats, key_forms)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (
                page_id,
                page_title,
                name,
                info.get('Origin', ''),
                info.get('Tier', ''),
                info.get('Classification', ''),
                clean_summary(item.get('summary', ''), name),
                json.dumps(info),
                info.get('Key'),
            )
        )
        char_id = cursor.lastrowid
    except sqlite3.IntegrityError:
        # Duplicate page_id — skip
        return 0, 0, 0
    
    # Insert powers_and_abilities
    num_powers = 0
    for raw_ability in item.get('powers_and_abilities', []):
        if not raw_ability or not isinstance(raw_ability, str):
            continue
        ab_name, ab_desc = split_ability(raw_ability)
        if not ab_name:
            continue
        try:
            conn.execute(
                """INSERT OR IGNORE INTO abilities 
                   (character_id, type, name, description)
                   VALUES (?, 'power', ?, ?)""",
                (char_id, ab_name, ab_desc)
            )
            num_powers += 1
        except sqlite3.IntegrityError:
            pass  # Duplicate ability name for this character
    
    # Insert notable_attacks
    num_attacks = 0
    for raw_attack in item.get('notable_attacks', []):
        if not raw_attack or not isinstance(raw_attack, str):
            continue
        at_name, at_desc = split_notable_attack(raw_attack)
        if not at_name:
            continue
        try:
            conn.execute(
                """INSERT OR IGNORE INTO abilities 
                   (character_id, type, name, description)
                   VALUES (?, 'attack', ?, ?)""",
                (char_id, at_name, at_desc)
            )
            num_attacks += 1
        except sqlite3.IntegrityError:
            pass
    
    return 1, num_powers, num_attacks


def run_ingestion():
    """Main ingestion pipeline."""
    print("=" * 60)
    print("VS Simulator — Data Ingestion Pipeline")
    print("=" * 60)
    
    # Step 1: Load and repair JSON
    items = stream_items(JSON_PATH)
    if not items:
        print("ERROR: No items loaded from JSON. Aborting.")
        sys.exit(1)
    
    # Step 2: Create database
    conn = create_db(DB_PATH)
    
    # Step 3: Ingest items
    total_chars = 0
    total_powers = 0
    total_attacks = 0
    skipped = 0
    
    print(f"\nIngesting {len(items)} items into SQLite...")
    for item in tqdm(items, desc="Ingesting characters"):
        chars, powers, attacks = ingest_item(conn, item)
        if chars:
            total_chars += chars
            total_powers += powers
            total_attacks += attacks
        else:
            skipped += 1
    
    conn.commit()
    
    # Step 4: Verify
    char_count = conn.execute("SELECT COUNT(*) FROM characters").fetchone()[0]
    ability_count = conn.execute("SELECT COUNT(*) FROM abilities").fetchone()[0]
    power_count = conn.execute(
        "SELECT COUNT(*) FROM abilities WHERE type='power'"
    ).fetchone()[0]
    attack_count = conn.execute(
        "SELECT COUNT(*) FROM abilities WHERE type='attack'"
    ).fetchone()[0]
    
    # Quick FTS5 test (column-scoped + BM25 ranked)
    fts_tests = {'goku': None, 'naruto': None, 'superman': None, 'saitama': None}
    for query in fts_tests:
        results = conn.execute(
            """SELECT c.page_title FROM characters_fts f
               JOIN characters c ON c.id = f.rowid
               WHERE characters_fts MATCH ?
               ORDER BY rank LIMIT 3""",
            (f'page_title:{query} OR name:{query}',)
        ).fetchall()
        fts_tests[query] = [r[0] for r in results]
    
    conn.close()
    
    db_size_mb = DB_PATH.stat().st_size / 1e6
    
    print(f"\n{'=' * 60}")
    print(f"Ingestion Complete!")
    print(f"{'=' * 60}")
    print(f"  Characters: {char_count:,}")
    print(f"  Powers:     {power_count:,}")
    print(f"  Attacks:    {attack_count:,}")
    print(f"  Total abilities: {ability_count:,}")
    print(f"  Skipped:    {skipped:,}")
    print(f"  DB size:    {db_size_mb:.1f} MB")
    print(f"  DB path:    {DB_PATH}")
    print(f"\n  FTS5 search tests:")
    for query, results in fts_tests.items():
        print(f"    '{query}' → {results}")


if __name__ == "__main__":
    run_ingestion()
