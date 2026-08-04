# VS Simulator: Design Specification

## 1. Project Overview

VS Simulator is a character battle simulation system grounded in the VS Battles Wiki. The
simulator resolves fights using only the documented abilities of each character, no invented
powers, no numeric stat systems, no arbitrary rules. The outcome of any action is determined
by whether the acting character's ability set can logically produce that effect against the
defending character's documented resistances and nature.

The first version covers **Pit Mode only**: a fully autonomous fight between two characters,
observed by the user. All other modes (player vs character, gauntlet, alliance) are future
extensions built on top of the same core.

The central design principle is: **the wiki is the ground truth.** If an ability is not in
the database, it does not exist in the fight.

---

## 2. Scope of v1: Pit Mode

Pit Mode is a fully autonomous character-vs-character fight. The system:

- Accepts two character names as input
- Resolves the fight turn by turn
- Narrates each turn as readable prose
- Continues until one character reaches a terminal state

The user observes. There is no player input during the fight in v1.

Everything else like player attacks, summoning, timers, gauntlet chains etc. is out of scope for
v1.

---

## 3. Data Layer

### 3.1 Source

All character data comes from the VS Battles Wiki, which is a MediaWiki installation. The
MediaWiki API exposes all page content without scraping. The data pipeline is a one-time
bulk fetch followed by periodic refresh.

The fetch produces raw wikitext per character page. Parsing happens offline after fetch, not
at runtime.

#### IMPORTANT LINKS: 
    1. https://vsbattles.fandom.com/api.php?action=opensearch&format=json&search={fuzzy_word}&limit=4&formatversion=2

### 3.2 What Gets Stored Per Character

Each character page on VS Battles Wiki follows a standard template. The fields extracted
and stored are:

- **Identity**: name, aliases, verse (franchise), tier classification
- **Abilities list**: the full list of named abilities exactly as written on the wiki
- **Ability descriptions**: the text body for each individual ability
- **Lore notes**: personality, combat behavior where documented, notable feats
- **Raw wikitext**: preserved verbatim as fallback and for re-parsing

The ability descriptions are the most critical field. They are what the agent system uses to
reason about what a character can and cannot do.

### 3.3 Database Structure

Storage is SQLite. The schema must support:

- Fast lookup by character name (exact and fuzzy)
- Fast lookup of the ability list for a given character
- Fast lookup of a specific ability's description given a character and ability name
- Full-text search across ability descriptions
- Semantic search across ability descriptions (see 3.4)

The exact schema is implementation-defined. These are the queries that must be efficient.

### 3.4 Semantic Search Index

VS Battles ability names are inconsistent. Two abilities that mean the same thing may have
completely different names on different character pages. A keyword approach fails here.

For each ability description, a vector embedding is generated offline at parse time and
stored alongside the text. At query time, a natural language concept (e.g., "resistance to
soul attacks") is embedded and matched against stored embeddings by cosine similarity.

The embedding model runs locally. It is not a Gemini call. It is a small, fast sentence
embedding model. This component has no per-query API cost.

### 3.5 Data Freshness

VS Battles pages are occasionally updated. The pipeline should support re-fetching a
character page and re-parsing it without rebuilding the full database. This is a background
maintenance task, not a runtime concern.

---

## 4. Retrieval Tool Layer

The agent system accesses character data only through a defined set of retrieval functions.
Agents cannot directly query the database. The functions form a tiered access contract:
start cheap, go deeper only when needed.

### 4.1 Tool Definitions

**`get_character_core(character_id)`**
Returns identity data: name, verse, tier classification, and a one-paragraph lore summary.
This is the only data injected into agent context at fight start without a function call.
It is always present. It is always small.

**`get_abilities_list(character_id)`**
Returns the complete list of ability names for a character, exactly as stored. No
descriptions. Names only.
Use case: agent needs an overview of what a character has before deciding which to
investigate further.
Cached in session after first call. Never fetched twice per fight.

**`search_abilities(character_id, query)`**
Performs semantic search over ability descriptions for a given character and returns the top
matching ability names with a one-line summary of each.
Use case: agent knows the concept it needs (e.g., "can this character resist time
manipulation") but does not want to scan a long list manually.
The query is free-form natural language. The backend handles embedding and similarity
matching.
This is the most frequently used tool in practice.

**`get_ability_detail(character_id, ability_name)`**
Returns the full stored description for a single named ability.
The ability name must be an exact string returned by `get_abilities_list` or
`search_abilities`. Agents cannot invent ability names.
Cached per ability per session. Never fetched twice for the same ability in the same fight.

**`get_ability_detail_batch(character_id, ability_names[])`**
Same as `get_ability_detail` but accepts multiple ability names and returns all descriptions
in one call.
Use case: when a player action or opponent move touches multiple ability domains at once and
the agent needs all of them before reasoning.

**`get_character_lore(character_id)`**
Returns personality notes, combat tendencies, and notable behavioral feats documented on
the wiki page.
Use case: called once per character at fight start to inform how the fighter agent plays
that character. Not used during regular turns.
Cached in session after first call.

### 4.2 Enforcement Rules

- Agents may not reference an ability that was not returned by a retrieval function.
- Agents may not call `get_ability_detail` with a name they invented. Names must come from
  list or search results.
- Tools return structured data. They do not narrate or interpret. Interpretation is the
  agent's job.

---

## 5. Battle State Model

### 5.1 No Numeric Stats

The simulator uses no numeric HP, damage values, attack power numbers, or defense ratings.
These would require arbitrary mappings between incomparable tier systems and produce false
precision. The VS Battles tier system itself is descriptive, not arithmetic.

State is **narrative and categorical**. The system tracks condition, not a health bar.

### 5.2 Condition States

Every character in a fight has one of the following conditions at any point in time:

| Condition | Meaning |
|---|---|
| **Intact** | No meaningful damage or limitation has occurred |
| **Pressured** | Sustaining damage or disadvantage but fully functional |
| **Staggered** | Significantly impaired: speed, reaction, or key abilities compromised |
| **Broken** | Major systems failing: close to defeat, operating on last resources |
| **Defeated** | Cannot continue by any means available to them |

State transitions are determined by the Resolver agent based on ability interactions. No
transition is automatic. Every transition requires logical justification from the character's
documented abilities.

### 5.3 Persistent Effects

Some abilities produce effects that outlast a single turn. These are tracked as **active
effects** on a character, stored as part of session state.

All possible effect categories are defined here. No new categories are added at runtime.

| Effect | Meaning |
|---|---|
| **Sealed** | One or more specific abilities are inaccessible this fight or for N turns |
| **Conceptually erased** | Character's existence is being unmade — requires existence-type ability to resist |
| **Soul severed** | Soul is separated, damaged, or extracted — may negate body-based regeneration |
| **Temporal locked** | Trapped in a time loop, frozen, or cut off from the timestream |
| **Causally severed** | Character's cause-and-effect chain is broken — actions may not produce effects |
| **Regenerating** | Actively recovering from a previous condition downgrade |
| **Empowered** | A buff, transformation, or awakening is active |
| **Berserk** | In an uncontrolled aggressive state — may attack without strategic reasoning |

Active effects are stored as a list per character in session state. Effects are added by the
Resolver when an ability interaction produces them. Effects are removed when the target's
abilities logically neutralize them, or when the Resolver determines they have lapsed.

### 5.4 Terminal Conditions

A fight ends when one character reaches **Defeated** and no remaining active ability can
reverse that state. The following abilities, when documented, can reverse or resist defeat:

- Resurrection / Revival abilities
- True Immortality (Type classifications matter here)
- Regeneration (Mid-Godly tier or above can regenerate from conceptual destruction)
- Conceptual/Abstract existence that survives physical defeat

The Resolver is responsible for checking whether a Defeated character has any such ability
before declaring the fight over. If they do, the Defeated condition becomes **Broken**
instead and the fight continues with the revival as the next event.

---

## 6. Agent System

### 6.1 Architecture Overview

Four agents operate per turn. Two run in parallel (the fighters), two run sequentially after
(resolver then prose writer).

```
Fighter Agent A  ──┐
                   ├──► Resolver Agent ──► Prose Agent ──► Output
Fighter Agent B  ──┘
```

### 6.2 Fighter Agent

**One per character. Both run in parallel.**

**Responsibility:** Given the current battle state and what the opponent did last turn,
decide what this character does next. The decision must be grounded in the character's
documented abilities.

**What it knows at the start of each turn:**
- Character core data (always in context, see 4.1)
- Current condition of both characters
- Active effects on both characters
- A summary of what happened last turn
- The opponent's last declared action

**What it can do:**
- Call any retrieval tool to look up abilities
- Reason about which ability is appropriate given opponent's state and last action
- Declare an action: what ability is being used, what it targets, what the intent is

**Constraints:**
- May only use abilities confirmed by retrieval
- May not invent counters or resistances for the opponent
- Should play the character consistent with their documented personality and lore
- Must declare one primary action per turn. May declare a secondary/contingency action.

**Output:** A structured declaration of intent. Fields are implementation-defined based on
what the API and model actually expose, but must include at minimum: which ability was
chosen, what it is targeting, and the reasoning behind the choice.

This step is reasoning-heavy. Model selection is an implementation decision.

### 6.3 Resolver Agent

**One per turn. Runs after both fighter outputs are received.**

**Responsibility:** Given both fighter declarations, determine what actually happened this
turn. This includes resolving contradictions (both declared an attack simultaneously),
applying ability interactions, and producing a clean canonical account of the turn.

**What it knows:**
- Both fighter output declarations
- Current session state (conditions + active effects going in)
- Access to retrieval tools if it needs to verify an ability interaction

**What it produces:**
- What actually happened for each character
- Any changes to condition states
- Any new active effects added or removed
- Flags for the next turn (e.g., an ability is now exhausted, a character is mid-
  transformation)
- Whether any contradiction was present and how it was resolved

**Contradiction resolution logic:**
When both characters declare offensive actions simultaneously, the Resolver reasons through
the ability interaction to determine who lands, who is interrupted, whether both land, or
whether a stalemate occurs. This requires actual ability reasoning. This step is
moderately reasoning-heavy.

**Output:** A structured canonical account of the turn. Fields are implementation-defined.

### 6.4 Prose Agent

**One per turn. Runs after the Resolver.**

**Responsibility:** Turn the Resolver's canonical account into readable battle prose. This
is a creative writing task, not a reasoning task.

**What it receives:**
- The Resolver's structured output
- Character names and verse context
- Tone/style guidelines (defined once in system prompt, never changes)

**What it must not do:**
- Invent ability effects not present in the Resolver output
- Change what happened — only how it is described
- Add new information about character capabilities

**Output:** A prose passage describing the turn. Length and style are defined in the system
prompt.

This step is not reasoning-heavy. The system prompt for this agent is large and entirely
static across all turns of all fights. This matters for caching behavior with the API.

### 6.5 Session Initialisation

Before the first turn, a session setup phase runs:

1. Load core data for both characters (always small, see 4.1)
2. Call `get_character_lore()` for both characters
3. Each fighter agent uses lore to form a "combat personality" note that persists in its
   context for the whole session
4. Set both characters to **Intact** condition with no active effects
5. Begin turn 1

---

## 7. Session State

The session object must track:

- Character A identity and condition
- Character B identity and condition
- Active effects list for each character
- Turn number
- Turn history (structured summary of each past turn, not prose)
- Per-session retrieval cache (ability lists and descriptions already fetched)
- Combat personality notes for each fighter agent

The turn history is fed back to fighter agents each turn so they are aware of what has
already happened and do not repeat themselves. The history is structured, not prose. The
prose output is for the user, not for the agents.

The retrieval cache means any ability fetched once in a session is never fetched again from
the database. This is an in-memory dict keyed by `(character_id, ability_name)`.

---

## 8. Data Pipeline (Build Time)

The data pipeline is a separate offline process. It runs once to build the database and
periodically to update it. It is not part of the runtime system.

### Steps

1. **Fetch** — Query the MediaWiki API for all character pages in the VS Battles character
   categories. Save raw wikitext to disk, one file per character.

2. **Parse** — For each raw page, extract structured fields: identity, tier, abilities list,
   per-ability descriptions, lore notes. Store in SQLite.

3. **Embed** — For each ability description, generate a vector embedding and store it
   alongside the text record. This enables `search_abilities()` semantic search at runtime.

4. **Index** — Build FTS (full-text search) indexes for character name lookup and ability
   text lookup.

### Notes

- The wiki uses a standard character page template. Parsing is regex + structure-aware
  extraction, not LLM-based.
- Ability descriptions vary wildly in length. Some are one sentence. Some are several
  paragraphs with sub-classifications (e.g., Immortality Type 1 through Type 9).
- The pipeline must handle re-parsing a single character page without rebuilding everything.

---

## 9. System Boundaries

What this system is and is not:

| It is | It is not |
|---|---|
| A grounded ability-reasoning engine | A powerscaling debate resolver |
| A narrative generator constrained by wiki data | A free-form creative writing tool |
| A fight simulator between documented characters | A character builder or custom character system |
| Deterministic in what characters *can* do | Deterministic in *who wins* — outcomes emerge from reasoning |

The system should be entertaining and surprising. But surprise comes from the richness of
documented abilities, not from the system making things up.

---

## 10. Future Modes (Not v1)

These are design-compatible extensions, noted here to ensure v1 architecture does not block
them:

**Hunt Mode** — A player replaces one fighter agent. Player input is freeform text. The
system must parse player intent and map it to an action declaration in the same format a
fighter agent would produce. The rest of the pipeline (resolver, prose) is unchanged.

**Alliance Mode** — Player plus one summoned character fight together against an opponent.
The summoned character is a second fighter agent. Player gets turn input; summoned character
acts autonomously.

**Intervention Mode** — Pit Mode with a timed input window. During auto-fight, the player
can submit an action. If submitted within the window, it is injected as a third declaration
into the Resolver for that turn.

**Gauntlet Mode** — Sequential fights against multiple opponents. Session state resets
between fights but character condition from the previous fight can optionally carry over.

None of these require changing the data layer, the tool contract, or the state model. They
require extending the turn orchestration and adding player input parsing.

