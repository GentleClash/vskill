"""
Turn orchestrator: manages the fight loop.

Each turn: Fighter A ∥ Fighter B → Resolver → Apply State → Prose → Display.
Both fighter agents run in parallel (simultaneous action selection).
"""

import json
import logging
from concurrent.futures import ThreadPoolExecutor
from typing import Optional, Callable

from src.battle.state import (
    SessionState, FighterState, TurnRecord,
    Condition, ActiveEffect, EffectType,
)
from src.retrieval.tools import (
    RetrievalCache, get_character_core, get_character_lore,
)
from src.retrieval.character_lookup import resolve_character, CharacterMatch
from src.agents.fighter import run_fighter_agent
from src.agents.resolver import run_resolver_agent
from src.agents.prose import run_prose_agent
from src.agents.context_cache import create_fighter_cache, delete_fighter_cache

logger = logging.getLogger(__name__)

MAX_TURNS = 20  # Safety limit to prevent infinite fights


def create_session(
    char_a_query: str,
    char_b_query: str,
) -> tuple[SessionState, dict, dict]:
    """
    Set up a new fight session by resolving character names.

    Returns (session, core_a, core_b) or raises ValueError if not found.
    """
    logger.info("create_session called: char_a_query='%s', char_b_query='%s'", char_a_query, char_b_query)

    match_a = resolve_character(char_a_query)
    if not match_a:
        logger.error("create_session failed: character not found for query '%s'", char_a_query)
        raise ValueError(f"Character not found: '{char_a_query}'")

    match_b = resolve_character(char_b_query)
    if not match_b:
        logger.error("create_session failed: character not found for query '%s'", char_b_query)
        raise ValueError(f"Character not found: '{char_b_query}'")

    logger.info(
        "Resolved Fighter A to '%s' (ID: %d, Tier: %s), Fighter B to '%s' (ID: %d, Tier: %s)",
        match_a.name, match_a.id, match_a.tier, match_b.name, match_b.id, match_b.tier
    )

    core_a = get_character_core(match_a.id)
    core_b = get_character_core(match_b.id)

    lore_a = get_character_lore(match_a.id)
    lore_b = get_character_lore(match_b.id)

    fighter_a = FighterState(
        character_id=match_a.id,
        name=match_a.name,
        origin=match_a.origin,
        tier=match_a.tier,
        combat_personality=_build_personality(lore_a),
    )

    fighter_b = FighterState(
        character_id=match_b.id,
        name=match_b.name,
        origin=match_b.origin,
        tier=match_b.tier,
        combat_personality=_build_personality(lore_b),
    )

    logger.debug("Fighter A combat personality generated (%d chars)", len(fighter_a.combat_personality))
    logger.debug("Fighter B combat personality generated (%d chars)", len(fighter_b.combat_personality))

    session = SessionState(fighter_a=fighter_a, fighter_b=fighter_b)
    return session, core_a, core_b


def run_turn(
    session: SessionState,
    core_a: dict,
    core_b: dict,
    cache: RetrievalCache,
    api_key: str,
    on_status: Optional[Callable[[str], None]] = None,
    cache_name_a: Optional[str] = None,
    cache_name_b: Optional[str] = None,
) -> tuple[str, bool]:
    """
    Execute a single turn of the fight.

    Args:
        session: Current session state.
        core_a: Character core data for fighter A.
        core_b: Character core data for fighter B.
        cache: Shared retrieval cache.
        api_key: Gemini API key.
        on_status: Optional callback for status updates.
        cache_name_a: Gemini context cache name for fighter A.
        cache_name_b: Gemini context cache name for fighter B.

    Returns:
        (resolution, fight_over) tuple.
    """
    turn_num = session.turn_number + 1
    logger.info("--- Starting Turn %d ---", turn_num)
    logger.info(
        "Fighter States before Turn %d: %s [%s] | %s [%s]",
        turn_num, session.fighter_a.name, session.fighter_a.condition.value,
        session.fighter_b.name, session.fighter_b.condition.value
    )

    def status(msg: str):
        if on_status:
            on_status(msg)

    # Step 1: Both fighters decide in parallel (simultaneous action selection)
    # They share the same session state, so both see last turn's resolution.
    # Neither sees what the other is choosing THIS turn — correct behavior.
    status(f"Turn {turn_num}: {session.fighter_a.name} and {session.fighter_b.name} are thinking...")

    logger.info("Turn %d: dispatching parallel fighter agent threads", turn_num)
    with ThreadPoolExecutor(max_workers=2, thread_name_prefix="fighter") as pool:
        future_a = pool.submit(
            run_fighter_agent,
            fighter=session.fighter_a,
            opponent=session.fighter_b,
            session=session,
            core_data=core_a,
            cache=cache,
            api_key=api_key,
            cached_content_name=cache_name_a,
        )
        future_b = pool.submit(
            run_fighter_agent,
            fighter=session.fighter_b,
            opponent=session.fighter_a,
            session=session,
            core_data=core_b,
            cache=cache,
            api_key=api_key,
            cached_content_name=cache_name_b,
        )
        declaration_a = future_a.result()
        declaration_b = future_b.result()

    logger.info("Turn %d decisions: %s chose '%s' | %s chose '%s'",
                turn_num, session.fighter_a.name, declaration_a.get("chosen_ability"),
                session.fighter_b.name, declaration_b.get("chosen_ability"))
    status(f"  → {session.fighter_a.name} chose: {declaration_a.get('chosen_ability', '???')}")
    status(f"  → {session.fighter_b.name} chose: {declaration_b.get('chosen_ability', '???')}")

    # Step 2: Resolver determines what happened
    status(f"Turn {turn_num}: Resolving...")
    logger.info("Turn %d: calling resolver agent", turn_num)
    resolution = run_resolver_agent(
        session=session,
        fighter_a_declaration=declaration_a,
        fighter_b_declaration=declaration_b,
        cache=cache,
        api_key=api_key,
    )
    logger.info("Turn %d: resolved. Events count = %d, fight_continues = %s",
                turn_num, len(resolution.get("events", [])), resolution.get("fight_continues"))
    logger.debug("Turn %d raw resolution: %s", turn_num, resolution)

    # Step 3: Apply state changes
    logger.debug("Turn %d: applying state changes to session", turn_num)
    _apply_state_changes(session, resolution)

    # Step 4: Create turn record
    record = TurnRecord(
        turn_number=turn_num,
        fighter_a_action=declaration_a,
        fighter_b_action=declaration_b,
        resolution=resolution,
        state_after={
            "fighter_a": {
                "condition": session.fighter_a.condition.value,
                "effects": session.fighter_a.effects_summary,
            },
            "fighter_b": {
                "condition": session.fighter_b.condition.value,
                "effects": session.fighter_b.effects_summary,
            },
        },
    )
    session.add_turn(record)
    logger.debug("Turn %d: record added to history", turn_num)

    # Step 5: Check terminal conditions
    fight_over = _check_terminal(session, resolution)
    logger.info("Turn %d: terminal check returned fight_over = %s (winner = %s)", turn_num, fight_over, session.winner)

    # Prose is NOT generated here — it's overlapped with the next turn in run_fight
    return resolution, fight_over


def _generate_prose_for_turn(
    session: SessionState,
    resolution: dict,
    api_key: str,
    turn_num: int,
    on_status: Optional[Callable[[str], None]] = None,
) -> str:
    """Generate prose for a turn. Called from background thread or synchronously."""
    if on_status:
        on_status(f"Turn {turn_num}: Writing prose...")
    logger.info("Turn %d: calling prose agent for narration", turn_num)
    prose = run_prose_agent(
        session=session,
        resolution=resolution,
        api_key=api_key,
        previous_interaction_id=getattr(session, '_prose_interaction_id', None),
    )
    # Store the interaction ID for next turn's prose continuity
    interaction_id = getattr(prose, '__interaction_id__', None)
    if interaction_id:
        session._prose_interaction_id = interaction_id
        logger.debug("Turn %d: prose interaction ID stored: %s", turn_num, interaction_id)
    return str(prose)


def run_fight(
    char_a_query: str,
    char_b_query: str,
    api_key: str,
    on_status: Optional[Callable[[str], None]] = None,
    on_prose: Optional[Callable[[int, str], None]] = None,
    max_turns: int = MAX_TURNS,
) -> SessionState:
    """
    Run a complete fight from start to finish.

    Prose generation is overlapped with the next turn's fighter decisions
    to reduce total fight time. The flow is:

      Turn N: Fighters → Resolver → [background: Prose N]
      Turn N+1: Fighters (parallel with Prose N) → Resolver → ...

    Args:
        char_a_query: Name/search for fighter A.
        char_b_query: Name/search for fighter B.
        api_key: Gemini API key.
        on_status: Callback for status updates.
        on_prose: Callback for prose output (turn_number, prose_text).
        max_turns: Maximum turns before forced draw.

    Returns:
        Final session state.
    """
    logger.info("Starting run_fight. Fighter A: '%s', Fighter B: '%s', max_turns=%d", char_a_query, char_b_query, max_turns)
    def status(msg):
        if on_status:
            on_status(msg)

    # Create session
    status("Setting up fight...")
    session, core_a, core_b = create_session(char_a_query, char_b_query)
    cache = RetrievalCache()

    status(f"\n⚔️  {session.fighter_a.name} vs {session.fighter_b.name}  ⚔️")
    status(f"   {session.fighter_a.origin} vs {session.fighter_b.origin}")
    status(f"   Tiers: {session.fighter_a.tier[:50]} vs {session.fighter_b.tier[:50]}")

    # Create explicit context caches for both fighters
    status("Creating context caches...")
    cache_name_a = create_fighter_cache(
        session.fighter_a.character_id, core_a, cache, api_key
    )
    cache_name_b = create_fighter_cache(
        session.fighter_b.character_id, core_b, cache, api_key
    )
    if cache_name_a and cache_name_b:
        status("  ✓ Context caches created (full character sheets loaded)")
        logger.info("Both fighter caches created: A=%s, B=%s", cache_name_a, cache_name_b)
    else:
        status("  ⚠ Context caching unavailable, using standard mode")
        logger.warning(
            "Context caching partial/failed: A=%s, B=%s. Falling back to uncached.",
            cache_name_a, cache_name_b
        )

    # Prose executor — one thread for background prose generation
    prose_executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="prose")
    pending_prose_future = None
    pending_prose_turn = None

    # Fight loop
    for turn in range(1, max_turns + 1):
        logger.info("Starting fight loop iteration for turn %d", turn)

        # Before this turn's fighters start, collect the PREVIOUS turn's prose
        # (it has been generating in the background while we set up)
        if pending_prose_future is not None:
            try:
                prose_text = pending_prose_future.result()
                if on_prose:
                    on_prose(pending_prose_turn, prose_text)
            except Exception as e:
                logger.error("Prose generation failed for turn %d: %s", pending_prose_turn, e)
                if on_prose:
                    on_prose(pending_prose_turn, f"[Prose generation failed: {e}]")
            pending_prose_future = None

        resolution, fight_over = run_turn(
            session, core_a, core_b, cache, api_key, on_status,
            cache_name_a=cache_name_a, cache_name_b=cache_name_b,
        )

        if fight_over:
            # Last turn — generate prose synchronously (nothing to overlap with)
            logger.info("Fight ended in turn %d, generating final prose synchronously", turn)
            prose_text = _generate_prose_for_turn(
                session, resolution, api_key, turn, on_status
            )
            if on_prose:
                on_prose(turn, prose_text)
            break
        else:
            # Fight continues — generate prose in background while next turn starts
            logger.info("Turn %d: dispatching prose to background thread", turn)
            pending_prose_future = prose_executor.submit(
                _generate_prose_for_turn,
                session, resolution, api_key, turn, on_status,
            )
            pending_prose_turn = turn

    # Collect any remaining background prose (shouldn't normally happen, but safety net)
    if pending_prose_future is not None:
        try:
            prose_text = pending_prose_future.result()
            if on_prose:
                on_prose(pending_prose_turn, prose_text)
        except Exception as e:
            logger.error("Final prose collection failed for turn %d: %s", pending_prose_turn, e)

    prose_executor.shutdown(wait=False)

    # If we hit max turns, declare a draw
    if not session.fight_over:
        logger.warning("Fight reached max_turns (%d) without terminal condition. Declaring draw.", max_turns)
        session.fight_over = True
        session.winner = None
        status(f"\nFight ended after {max_turns} turns — Draw!")

    # Cleanup context caches
    if cache_name_a:
        delete_fighter_cache(cache_name_a, api_key)
    if cache_name_b:
        delete_fighter_cache(cache_name_b, api_key)

    logger.info("run_fight completed. Final session: Winner=%s, Turns=%d", session.winner, session.turn_number)
    return session



# ── Internal Helpers ───────────────────────────────────────────────────────────

def _build_personality(lore: dict) -> str:
    """Build combat personality description from lore data."""
    parts = []
    if lore.get("summary"):
        parts.append(lore["summary"][:300])
    if lore.get("intelligence"):
        parts.append(f"Intelligence: {lore['intelligence'][:200]}")
    if lore.get("weaknesses"):
        parts.append(f"Weaknesses: {lore['weaknesses'][:200]}")
    return "\n".join(parts) if parts else "Unknown fighting style."


def _apply_state_changes(session: SessionState, resolution: dict):
    """Apply the resolver's state changes to the session."""
    state_changes = resolution.get("state_changes", {})
    logger.debug("Applying resolved state changes: %s", state_changes)

    for fighter_key, fighter in [
        ("fighter_a", session.fighter_a),
        ("fighter_b", session.fighter_b),
    ]:
        changes = state_changes.get(fighter_key, {})

        # Update condition (normalize casing: "Defeated" -> "defeated")
        new_condition = changes.get("condition")
        if new_condition:
            try:
                old_cond = fighter.condition
                new_cond_enum = Condition(new_condition.lower().strip())
                if old_cond != new_cond_enum:
                    fighter.condition = new_cond_enum
                    logger.info("Condition Change: %s condition updated from %s to %s", fighter.name, old_cond.value, fighter.condition.value)
            except ValueError:
                logger.warning("Condition Change: invalid condition string '%s' ignored for %s", new_condition, fighter.name)
                pass  # Invalid condition string, keep current

        # Add effects (normalize: "Conceptually erased" -> "conceptually_erased")
        for effect_data in changes.get("effects_added", []):
            raw_type = effect_data.get("type", "empowered")
            normalized_type = raw_type.lower().strip().replace(" ", "_")
            try:
                effect = ActiveEffect(
                    type=EffectType(normalized_type),
                    description=effect_data.get("description", ""),
                    source_ability=effect_data.get("source_ability", ""),
                    duration=effect_data.get("duration"),
                )
                fighter.active_effects.append(effect)
                logger.info("Effect Added: %s gained effect '%s' (type=%s, source='%s', duration=%s)",
                            fighter.name, effect.description, effect.type.value, effect.source_ability, effect.duration)
            except (ValueError, KeyError) as e:
                logger.warning("Effect Added failed: unrecognized effect type '%s' for %s: %s", normalized_type, fighter.name, str(e))
                pass  # Unrecognized effect type, skip

        # Remove effects (normalize before comparison)
        for effect_type_str in changes.get("effects_removed", []):
            normalized = effect_type_str.lower().strip().replace(" ", "_")
            old_len = len(fighter.active_effects)
            fighter.active_effects = [
                e for e in fighter.active_effects
                if e.type.value != normalized
            ]
            if len(fighter.active_effects) < old_len:
                logger.info("Effect Removed: removed effect type '%s' from %s", normalized, fighter.name)

        # Tick down durations
        for effect in fighter.active_effects[:]:
            if effect.duration is not None:
                effect.duration -= 1
                logger.debug("Effect Tick: %s effect '%s' duration ticked down to %d", fighter.name, effect.description, effect.duration)
                if effect.duration <= 0:
                    fighter.active_effects.remove(effect)
                    logger.info("Effect Expired: %s effect '%s' expired", fighter.name, effect.description)



def _check_terminal(session: SessionState, resolution: dict) -> bool:
    """Check if the fight is over."""
    # Explicit end from resolver
    if not resolution.get("fight_continues", True):
        session.fight_over = True
        reason = resolution.get("fight_end_reason", "")
        # Determine winner from conditions
        if session.fighter_a.condition == Condition.DEFEATED:
            session.winner = "b"
        elif session.fighter_b.condition == Condition.DEFEATED:
            session.winner = "a"
        return True

    # Check conditions
    if session.fighter_a.condition == Condition.DEFEATED:
        session.fight_over = True
        session.winner = "b"
        return True
    if session.fighter_b.condition == Condition.DEFEATED:
        session.fight_over = True
        session.winner = "a"
        return True

    return False
