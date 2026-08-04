#!/usr/bin/env python3
"""
VS Simulator — CLI Entry Point.

Usage:
    python -m src.main "Goku" "Superman"
    python -m src.main "Naruto" "Saitama" --turns 10
    python -m src.main --list "goku"

Requires GEMINI_API_KEY environment variable.
"""

from dotenv import load_dotenv
from rich import box
from rich.rule import Rule
from rich.text import Text
from rich.markdown import Markdown
from rich.panel import Panel
from rich.console import Console
import argparse
import os
import sys

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import logging
from src.logging_config import setup_logging
setup_logging()

logger = logging.getLogger(__name__)

load_dotenv()

console = Console()


def main():
    logger.info("Initializing VS Battles Simulator. CLI Arguments: %s", sys.argv)
    parser = argparse.ArgumentParser(
        description="VS Battles Simulator — AI-powered character fights"
    )
    parser.add_argument(
        "fighter_a", nargs="?", help="First character name/search query"
    )
    parser.add_argument(
        "fighter_b", nargs="?", help="Second character name/search query"
    )
    parser.add_argument(
        "--turns", type=int, default=15, help="Maximum turns (default: 15)"
    )
    parser.add_argument(
        "--list", "-l", dest="search_query",
        help="Search for characters instead of fighting"
    )
    parser.add_argument(
        "--save", "-s", dest="save_path",
        help="Save session to JSON file after fight"
    )

    args = parser.parse_args()

    # Character search mode
    if args.search_query:
        logger.info("Command: Search mode query='%s'", args.search_query)
        _search_characters(args.search_query)
        return

    # Fight mode
    if not args.fighter_a or not args.fighter_b:
        logger.warning("Command: Fight mode failed due to missing fighter names")
        parser.print_help()
        console.print(
            "\n[red]Error: Two character names required for a fight.[/red]")
        sys.exit(1)

    logger.info(
        "Command: Fight mode fighter_a='%s', fighter_b='%s', turns=%d, save_path=%s",
        args.fighter_a, args.fighter_b, args.turns, args.save_path
    )
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        logger.critical("GEMINI_API_KEY environment variable is not set")
        console.print(
            "[red]Error: GEMINI_API_KEY environment variable not set.[/red]\n"
            "Set it with: export GEMINI_API_KEY=your_key_here"
        )
        sys.exit(1)

    _run_fight(args.fighter_a, args.fighter_b,
               api_key, args.turns, args.save_path)


def _search_characters(query: str):
    """Search for characters and display results."""
    from src.retrieval.character_lookup import find_character

    logger.info("Performing character search for query: '%s'", query)
    results = find_character(query, limit=10)

    if not results:
        logger.info("Search query '%s' returned 0 results", query)
        console.print(f"[yellow]No characters found for '{query}'[/yellow]")
        return

    logger.info("Search query '%s' returned %d matches", query, len(results))
    console.print(f"\n[bold]Search results for '{query}':[/bold]\n")

    for i, match in enumerate(results, 1):
        tier_short = match.tier[:50] + \
            "..." if len(match.tier) > 50 else match.tier
        console.print(
            f"  [cyan]{i}.[/cyan] [bold]{match.page_title}[/bold]"
            f"  [dim]({match.origin})[/dim]"
            f"  [dim italic]Tier: {tier_short}[/dim italic]"
        )


def _run_fight(
    char_a: str, char_b: str, api_key: str,
    max_turns: int, save_path: str = None,
):
    """Run a fight with rich terminal output."""
    from src.battle.orchestrator import run_fight

    logger.info("Initializing fight runner for '%s' vs '%s' (max_turns=%d)", char_a, char_b, max_turns)
    console.print()
    console.print(
        Panel(
            "[bold white]⚔️  VS BATTLES SIMULATOR  ⚔️[/bold white]",
            box=box.DOUBLE,
            style="bold cyan",
        )
    )

    def on_status(msg: str):
        logger.info("[Fight Status] %s", msg.strip())
        if msg.startswith("\n⚔️"):
            console.print()
            console.print(
                Panel(
                    Text(msg.strip(), style="bold white"),
                    box=box.HEAVY,
                    style="red",
                )
            )
        elif msg.startswith("  →"):
            console.print(f"  [green]{msg.strip()}[/green]")
        else:
            console.print(f"  [dim]{msg}[/dim]")

    def on_prose(turn_num: int, prose: str):
        logger.info("[Fight Prose] Turn %d prose generated (%d chars)", turn_num, len(prose))
        console.print()
        console.print(
            Rule(f"[bold yellow]Turn {turn_num}[/bold yellow]", style="yellow"))
        console.print()
        console.print(Markdown(prose))
        console.print()

    try:
        session = run_fight(
            char_a_query=char_a,
            char_b_query=char_b,
            api_key=api_key,
            on_status=on_status,
            on_prose=on_prose,
            max_turns=max_turns,
        )
    except ValueError as e:
        logger.error("ValueError in run_fight: %s", str(e), exc_info=True)
        console.print(f"\n[red]Error: {e}[/red]")
        sys.exit(1)
    except Exception as e:
        logger.critical("Unexpected exception in run_fight: %s", str(e), exc_info=True)
        console.print(f"\n[red]Unexpected error: {e}[/red]")
        import traceback
        traceback.print_exc()
        sys.exit(1)

    # Print fight result
    console.print()
    console.print(Rule(style="bold"))

    if session.winner == "a":
        winner = session.fighter_a.name
        loser = session.fighter_b.name
    elif session.winner == "b":
        winner = session.fighter_b.name
        loser = session.fighter_a.name
    else:
        winner = None

    if winner:
        logger.info("Fight concluded. Winner: %s in %d turns", winner, session.turn_number)
        console.print(
            Panel(
                f"[bold green]🏆 WINNER: {winner}[/bold green]\n"
                f"[dim]defeated {loser} in {session.turn_number} turns[/dim]",
                box=box.DOUBLE,
                style="green",
            )
        )
    else:
        logger.info("Fight concluded. Draw after %d turns", session.turn_number)
        console.print(
            Panel(
                f"[bold yellow]🤝 DRAW[/bold yellow]\n"
                f"[dim]Fight ended after {session.turn_number} turns[/dim]",
                box=box.DOUBLE,
                style="yellow",
            )
        )

    # Final state summary
    console.print(f"\n[bold]Final State:[/bold]")
    console.print(
        f"  {session.fighter_a.name}: "
        f"[{'red' if session.fighter_a.condition.value == 'defeated' else 'cyan'}]"
        f"{session.fighter_a.condition.value}[/] "
        f"| Effects: {session.fighter_a.effects_summary}"
    )
    console.print(
        f"  {session.fighter_b.name}: "
        f"[{'red' if session.fighter_b.condition.value == 'defeated' else 'cyan'}]"
        f"{session.fighter_b.condition.value}[/] "
        f"| Effects: {session.fighter_b.effects_summary}"
    )

    # Save session if requested
    if save_path:
        logger.info("Saving fight session output to JSON file: %s", save_path)
        session.save(save_path)
        console.print(f"\n[dim]Session saved to {save_path}[/dim]")



if __name__ == "__main__":
    main()
