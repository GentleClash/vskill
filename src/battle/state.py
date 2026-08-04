"""
Battle state model for the VS Simulator.

Defines the narrative/categorical state system: conditions, effects,
fighter state, and full session state. No numeric HP or damage values.
"""

import json
from dataclasses import dataclass, field
from enum import Enum
from typing import Optional


# ── Condition States ───────────────────────────────────────────────────────────

class Condition(str, Enum):
    """Character condition states (narrative, not numeric)."""
    INTACT = "intact"          # No meaningful damage
    PRESSURED = "pressured"    # Taking damage but fully functional
    STAGGERED = "staggered"    # Significantly impaired
    BROKEN = "broken"          # Major systems failing, close to defeat
    DEFEATED = "defeated"      # Cannot continue

    @property
    def severity(self) -> int:
        """Numeric severity for comparison (higher = worse)."""
        return {
            "intact": 0,
            "pressured": 1,
            "staggered": 2,
            "broken": 3,
            "defeated": 4,
        }[self.value]


# ── Persistent Effects ─────────────────────────────────────────────────────────

class EffectType(str, Enum):
    """All possible persistent effect categories. No new categories at runtime."""
    SEALED = "sealed"                       # Abilities inaccessible
    CONCEPTUALLY_ERASED = "conceptually_erased"  # Existence being unmade
    SOUL_SEVERED = "soul_severed"           # Soul damaged/separated
    TEMPORAL_LOCKED = "temporal_locked"     # Trapped in time
    CAUSALLY_SEVERED = "causally_severed"   # Cause-effect chain broken
    REGENERATING = "regenerating"           # Recovering from condition downgrade
    EMPOWERED = "empowered"                 # Buff/transformation active
    BERSERK = "berserk"                     # Uncontrolled aggressive state


@dataclass
class ActiveEffect:
    """A persistent effect currently active on a character."""
    type: EffectType
    description: str            # What specifically is happening
    source_ability: str         # Which ability caused this
    duration: Optional[int] = None  # Turns remaining (None = indefinite)

    def to_dict(self) -> dict:
        return {
            "type": self.type.value,
            "description": self.description,
            "source_ability": self.source_ability,
            "duration": self.duration,
        }

    @classmethod
    def from_dict(cls, data: dict) -> "ActiveEffect":
        return cls(
            type=EffectType(data["type"]),
            description=data["description"],
            source_ability=data["source_ability"],
            duration=data.get("duration"),
        )


# ── Fighter State ──────────────────────────────────────────────────────────────

@dataclass
class FighterState:
    """State of a single fighter in a battle session."""
    character_id: int
    name: str
    origin: str
    tier: str
    condition: Condition = Condition.INTACT
    active_effects: list[ActiveEffect] = field(default_factory=list)
    combat_personality: str = ""  # Generated at session start from lore

    def to_dict(self) -> dict:
        return {
            "character_id": self.character_id,
            "name": self.name,
            "origin": self.origin,
            "tier": self.tier,
            "condition": self.condition.value,
            "active_effects": [e.to_dict() for e in self.active_effects],
            "combat_personality": self.combat_personality,
        }

    @classmethod
    def from_dict(cls, data: dict) -> "FighterState":
        return cls(
            character_id=data["character_id"],
            name=data["name"],
            origin=data["origin"],
            tier=data["tier"],
            condition=Condition(data["condition"]),
            active_effects=[
                ActiveEffect.from_dict(e) for e in data.get("active_effects", [])
            ],
            combat_personality=data.get("combat_personality", ""),
        )

    @property
    def effects_summary(self) -> str:
        """One-line summary of active effects for agent context."""
        if not self.active_effects:
            return "None"
        return ", ".join(
            f"{e.type.value}: {e.description}" for e in self.active_effects
        )


# ── Turn Record ────────────────────────────────────────────────────────────────

@dataclass
class TurnRecord:
    """Structured summary of a single turn (for agent context, not prose)."""
    turn_number: int
    fighter_a_action: dict    # What fighter A declared
    fighter_b_action: dict    # What fighter B declared
    resolution: dict          # What actually happened
    state_after: dict         # Conditions and effects after resolution

    def to_dict(self) -> dict:
        return {
            "turn_number": self.turn_number,
            "fighter_a_action": self.fighter_a_action,
            "fighter_b_action": self.fighter_b_action,
            "resolution": self.resolution,
            "state_after": self.state_after,
        }

    @classmethod
    def from_dict(cls, data: dict) -> "TurnRecord":
        return cls(
            turn_number=data["turn_number"],
            fighter_a_action=data["fighter_a_action"],
            fighter_b_action=data["fighter_b_action"],
            resolution=data["resolution"],
            state_after=data["state_after"],
        )


# ── Session State ──────────────────────────────────────────────────────────────

@dataclass
class SessionState:
    """
    Full state of a battle session.

    Serializable to JSON for persistence (pause/resume fights).
    """
    fighter_a: FighterState
    fighter_b: FighterState
    turn_number: int = 0
    turn_history: list[TurnRecord] = field(default_factory=list)
    compressed_history: str = ""  # Summary of turns beyond sliding window
    fight_over: bool = False
    winner: Optional[str] = None  # "a", "b", or None for draw

    # Sliding window size for turn history in agent context
    HISTORY_WINDOW = 5

    def get_recent_history(self) -> list[dict]:
        """Get last N turns for agent context (structured, not prose)."""
        recent = self.turn_history[-self.HISTORY_WINDOW:]
        return [t.to_dict() for t in recent]

    def get_last_turn(self) -> Optional[TurnRecord]:
        """Get the most recent turn record, or None if fight just started."""
        return self.turn_history[-1] if self.turn_history else None

    def add_turn(self, record: TurnRecord):
        """Add a completed turn to history."""
        self.turn_history.append(record)
        self.turn_number = record.turn_number

    def to_dict(self) -> dict:
        return {
            "fighter_a": self.fighter_a.to_dict(),
            "fighter_b": self.fighter_b.to_dict(),
            "turn_number": self.turn_number,
            "turn_history": [t.to_dict() for t in self.turn_history],
            "compressed_history": self.compressed_history,
            "fight_over": self.fight_over,
            "winner": self.winner,
        }

    @classmethod
    def from_dict(cls, data: dict) -> "SessionState":
        return cls(
            fighter_a=FighterState.from_dict(data["fighter_a"]),
            fighter_b=FighterState.from_dict(data["fighter_b"]),
            turn_number=data.get("turn_number", 0),
            turn_history=[
                TurnRecord.from_dict(t) for t in data.get("turn_history", [])
            ],
            compressed_history=data.get("compressed_history", ""),
            fight_over=data.get("fight_over", False),
            winner=data.get("winner"),
        )

    def to_json(self) -> str:
        """Serialize to JSON string."""
        return json.dumps(self.to_dict(), indent=2)

    @classmethod
    def from_json(cls, json_str: str) -> "SessionState":
        """Deserialize from JSON string."""
        return cls.from_dict(json.loads(json_str))

    def save(self, path: str):
        """Save session to file."""
        with open(path, "w") as f:
            f.write(self.to_json())

    @classmethod
    def load(cls, path: str) -> "SessionState":
        """Load session from file."""
        with open(path) as f:
            return cls.from_json(f.read())
