#!/usr/bin/env python3
"""
Embedding pipeline: SQLite ability descriptions → FAISS index.

Reads all ability descriptions from vskill.db, generates embeddings using
sentence-transformers (all-MiniLM-L6-v2, 384-dim), and builds a FAISS
IndexFlatIP for cosine similarity search.

Outputs:
  - data/abilities.faiss    — FAISS index file
  - data/faiss_id_map.json  — maps FAISS index position → SQLite ability ID

Expected runtime: ~15-30 min on CPU for ~348K descriptions.
"""

import json
import sqlite3
import time
from pathlib import Path

import faiss
import numpy as np
from sentence_transformers import SentenceTransformer
from tqdm import tqdm

# ── Paths ──────────────────────────────────────────────────────────────────────

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
DB_PATH = PROJECT_ROOT / "data" / "vskill.db"
FAISS_PATH = PROJECT_ROOT / "data" / "abilities.faiss"
ID_MAP_PATH = PROJECT_ROOT / "data" / "faiss_id_map.json"

# ── Config ─────────────────────────────────────────────────────────────────────

MODEL_NAME = "all-MiniLM-L6-v2"
EMBEDDING_DIM = 384
BATCH_SIZE = 256  # Sentences per batch for encoding


# ── Main Pipeline ──────────────────────────────────────────────────────────────

def run_embedding():
    print("=" * 60)
    print("VS Simulator — Embedding Pipeline")
    print("=" * 60)

    # Step 1: Load model
    print(f"\nLoading model: {MODEL_NAME} ...")
    model = SentenceTransformer(MODEL_NAME)
    print(f"Model loaded. Embedding dim: {model.get_embedding_dimension()}")

    # Step 2: Read all ability descriptions from SQLite
    print(f"\nReading ability descriptions from {DB_PATH} ...")
    conn = sqlite3.connect(str(DB_PATH))
    rows = conn.execute(
        "SELECT id, description FROM abilities ORDER BY id"
    ).fetchall()
    conn.close()

    ability_ids = [row[0] for row in rows]
    descriptions = [row[1] for row in rows]
    total = len(descriptions)
    print(f"Loaded {total:,} ability descriptions")

    # Step 3: Generate embeddings in batches
    print(f"\nGenerating embeddings (batch_size={BATCH_SIZE})...")
    print(
        f"Estimated time: {total / 300 / 60:.0f}–{total / 200 / 60:.0f} minutes on CPU\n")

    start_time = time.time()
    all_embeddings = []

    for i in tqdm(range(0, total, BATCH_SIZE), desc="Embedding batches",
                  total=(total + BATCH_SIZE - 1) // BATCH_SIZE):
        batch = descriptions[i:i + BATCH_SIZE]
        embeddings = model.encode(
            batch,
            show_progress_bar=False,
            normalize_embeddings=True,  # L2-normalize for cosine similarity via dot product
            batch_size=BATCH_SIZE,
        )
        all_embeddings.append(embeddings)

    elapsed = time.time() - start_time
    rate = total / elapsed
    print(
        f"\nEmbedding complete: {total:,} descriptions in {elapsed:.0f}s ({rate:.0f} items/sec)")

    # Step 4: Build FAISS index
    print(f"\nBuilding FAISS IndexFlatIP ...")
    embeddings_matrix = np.vstack(all_embeddings).astype(np.float32)
    assert embeddings_matrix.shape == (total, EMBEDDING_DIM), \
        f"Shape mismatch: {embeddings_matrix.shape} vs ({total}, {EMBEDDING_DIM})"

    # Inner product on L2-normalized = cosine similarity
    index = faiss.IndexFlatIP(EMBEDDING_DIM)
    index.add(embeddings_matrix)
    print(f"FAISS index built: {index.ntotal:,} vectors, {EMBEDDING_DIM} dims")

    # Step 5: Save FAISS index + ID mapping
    faiss.write_index(index, str(FAISS_PATH))
    faiss_size_mb = FAISS_PATH.stat().st_size / 1e6
    print(f"FAISS index saved: {FAISS_PATH} ({faiss_size_mb:.1f} MB)")

    id_map = {str(faiss_pos): ability_id for faiss_pos,
              ability_id in enumerate(ability_ids)}
    ID_MAP_PATH.write_text(json.dumps(id_map))
    print(f"ID map saved: {ID_MAP_PATH} ({len(id_map):,} entries)")

    # Step 6: Quick verification
    print(f"\n{'=' * 60}")
    print(f"Verification")
    print(f"{'=' * 60}")

    # Test: search for "resistance to time manipulation"
    test_queries = [
        "resistance to time manipulation",
        "can fly and move at super speed",
        "regeneration from complete destruction",
    ]

    conn = sqlite3.connect(str(DB_PATH))

    for query in test_queries:
        query_emb = model.encode(
            [query], normalize_embeddings=True).astype(np.float32)
        distances, indices = index.search(query_emb, 5)

        print(f"\n  Query: \"{query}\"")
        for rank, (dist, idx) in enumerate(zip(distances[0], indices[0])):
            ability_id = ability_ids[idx]
            row = conn.execute(
                """SELECT a.name, a.type, c.page_title
                   FROM abilities a JOIN characters c ON a.character_id = c.id
                   WHERE a.id = ?""",
                (ability_id,)
            ).fetchone()
            if row:
                print(
                    f"    {rank+1}. [{dist:.4f}] {row[2]} → {row[1]}: {row[0]}")

    conn.close()

    print(f"\n{'=' * 60}")
    print(f"Embedding Pipeline Complete!")
    print(f"{'=' * 60}")
    print(f"  Total vectors:  {index.ntotal:,}")
    print(f"  Dimensions:     {EMBEDDING_DIM}")
    print(f"  FAISS index:    {faiss_size_mb:.1f} MB")
    print(f"  Time elapsed:   {elapsed:.0f}s ({elapsed/60:.1f} min)")
    print(f"  Rate:           {rate:.0f} items/sec")


if __name__ == "__main__":
    run_embedding()
