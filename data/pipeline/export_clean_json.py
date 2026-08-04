#!/usr/bin/env python3
"""
Export repaired JSON: reads the malformed vswiki.json using boundary-based
repair and writes a clean, valid JSON file.

Usage (run in your terminal — takes ~5-10 min):
    vskill-venv/bin/python3 data/pipeline/export_clean_json.py

Output: assets/vswiki_clean.json (~200 MB)
"""

import json
import re
from pathlib import Path
from json_repair import repair_json
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
JSON_PATH = PROJECT_ROOT / "assets" / "vswiki.json"
CLEAN_PATH = PROJECT_ROOT / "assets" / "vswiki.json"


def main():
    print(f"Reading {JSON_PATH} ({JSON_PATH.stat().st_size / 1e6:.0f} MB)...")
    raw = JSON_PATH.read_text(errors='replace')

    # Find all item-ending boundaries: "page_id": <digits> <ws> }
    boundary_pattern = re.compile(r'"page_id":\s*\d+\s*\}')
    boundaries = [(m.start(), m.end()) for m in boundary_pattern.finditer(raw)]
    print(f"Found {len(boundaries)} item boundaries")

    first_open = raw.index('{')

    items = []
    failed = 0
    repaired_count = 0

    for i in tqdm(range(len(boundaries)), desc="Parsing items"):
        if i == 0:
            start = first_open
        else:
            prev_end = boundaries[i - 1][1]
            start = raw.find('{', prev_end)
            if start < 0:
                failed += 1
                continue

        end = boundaries[i][1]
        item_str = raw[start:end]

        # Fast path
        try:
            obj = json.loads(item_str)
            if isinstance(obj, dict) and 'page_id' in obj:
                items.append(obj)
                continue
        except json.JSONDecodeError:
            pass

        # Slow path: repair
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

    print(
        f"\nParsed {len(items)} items ({repaired_count} needed repair), {failed} failed")

    # Write clean JSON
    print(f"\nWriting clean JSON to {CLEAN_PATH} ...")
    with open(CLEAN_PATH, 'w', encoding='utf-8') as f:
        json.dump(items, f, ensure_ascii=False, indent=2)

    clean_size = CLEAN_PATH.stat().st_size / 1e6
    print(f"\nDone! {CLEAN_PATH} ({clean_size:.0f} MB)")
    print(f"  Items: {len(items):,}")
    print(f"  Failed: {failed}")
    print(f"  You can now use this file with standard json.loads() — no repair needed.")


if __name__ == "__main__":
    main()
