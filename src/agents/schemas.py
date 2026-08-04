"""
Pydantic schemas for structured Gemini outputs.

These models are used with response_schema in GenerateContentConfig
to guarantee valid JSON from the LLM, eliminating manual parsing.

When tools are also configured, the model returns function_call structures
during the tool loop, and uses the schema only for the final text response.
"""

from typing import Optional, List
from pydantic import BaseModel, Field


# ── Fighter Agent Schemas ──────────────────────────────────────────────────────

class SecondaryAction(BaseModel):
    """Optional secondary action (defensive, strategic, etc.)."""
    ability: str = Field(description="Name of the secondary ability used")
    intent: str = Field(description="What this secondary action aims to achieve")
    condition: str = Field(description="When this secondary action triggers")


class FighterDeclaration(BaseModel):
    """A fighter's declared action for the current turn."""
    chosen_ability: str = Field(description="Name of the ability to use this turn")
    target: str = Field(description="Target of the ability (e.g., 'opponent', 'self', 'area')")
    intent: str = Field(description="What the fighter hopes to achieve (e.g., 'offensive', 'defensive', 'utility')")
    reasoning: str = Field(description="Brief IC reasoning for this choice, referencing the character's combat style")
    secondary_action: Optional[SecondaryAction] = Field(
        default=None,
        description="Optional secondary action to pair with the primary"
    )


# ── Resolver Agent Schemas ─────────────────────────────────────────────────────

class TurnEvent(BaseModel):
    """A single event that happened during the turn."""
    description: str = Field(description="What happened in this event")
    outcome: str = Field(description="Result of the event (e.g., 'hit', 'blocked', 'dodged', 'stalemate')")


class EffectChange(BaseModel):
    """An effect to add to or remove from a fighter."""
    type: str = Field(description="Effect type (e.g., 'empowered', 'weakened', 'regenerating', 'stunned')")
    description: str = Field(default="", description="Description of what this effect does")
    source_ability: str = Field(default="", description="The ability that caused this effect")
    duration: Optional[int] = Field(default=None, description="How many turns this effect lasts (null=permanent)")


class FighterStateChange(BaseModel):
    """State changes for one fighter after the turn."""
    condition: str = Field(description="Fighter's condition after this turn (e.g., 'healthy', 'injured', 'critical', 'defeated')")
    effects_added: List[EffectChange] = Field(default_factory=list, description="New effects to apply")
    effects_removed: List[str] = Field(default_factory=list, description="Effect types to remove")


class StateChanges(BaseModel):
    """State changes for both fighters."""
    fighter_a: FighterStateChange
    fighter_b: FighterStateChange


class Resolution(BaseModel):
    """The resolver's canonical turn account."""
    events: List[TurnEvent] = Field(description="Sequence of events that occurred this turn")
    state_changes: StateChanges = Field(description="State changes for both fighters")
    contradiction_resolution: Optional[str] = Field(
        default=None,
        description="How contradictions between fighter declarations were resolved"
    )
    fight_continues: bool = Field(description="Whether the fight continues after this turn")
    fight_end_reason: Optional[str] = Field(
        default=None,
        description="If fight_continues is false, explain why the fight ended"
    )
