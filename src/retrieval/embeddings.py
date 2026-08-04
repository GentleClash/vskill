"""
Embedding model loader and semantic search over FAISS index.

Loads the sentence-transformers model and FAISS index once,
then provides fast per-character ability search.
"""

import json
import logging
from pathlib import Path
from typing import Optional

import faiss
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
FAISS_PATH = PROJECT_ROOT / "data" / "abilities.faiss"
ID_MAP_PATH = PROJECT_ROOT / "data" / "faiss_id_map.json"
MODEL_NAME = "all-MiniLM-L6-v2"

logger = logging.getLogger(__name__)


class EmbeddingSearch:
    """Manages the embedding model and FAISS index for semantic ability search."""

    def __init__(self):
        self._model = None
        self._index: Optional[faiss.IndexFlatIP] = None
        self._id_map: Optional[dict[int, int]] = None  # faiss_pos -> ability_id
        self._reverse_map: Optional[dict[int, int]] = None  # ability_id -> faiss_pos
        logger.debug("EmbeddingSearch object instantiated.")

    def _ensure_loaded(self):
        """Lazy-load model and index on first use."""
        if self._index is not None:
            return

        import time
        logger.info("Lazy-loading embedding model '%s' and FAISS index from '%s'...", MODEL_NAME, FAISS_PATH)
        start_time = time.time()

        from sentence_transformers import SentenceTransformer

        self._model = SentenceTransformer(MODEL_NAME)
        self._index = faiss.read_index(str(FAISS_PATH))

        with open(ID_MAP_PATH) as f:
            raw_map = json.load(f)
        # faiss_pos (int) -> ability_id (int)
        self._id_map = {int(k): int(v) for k, v in raw_map.items()}
        # ability_id (int) -> faiss_pos (int)
        self._reverse_map = {v: k for k, v in self._id_map.items()}

        duration = time.time() - start_time
        logger.info("Embedding model and FAISS index loaded in %.4f seconds.", duration)

    def embed_query(self, query: str) -> np.ndarray:
        """Embed a single query string. Returns (1, dim) normalized array."""
        self._ensure_loaded()
        logger.debug("Embedding query: '%s'", query)
        import time
        start_time = time.time()
        embedding = self._model.encode(
            [query], normalize_embeddings=True
        ).astype(np.float32)
        duration = time.time() - start_time
        logger.debug("Query embedded in %.4f seconds.", duration)
        return embedding


    def search_by_ability_ids(
        self, ability_ids: list[int], query: str, top_k: int = 5
    ) -> list[tuple[int, float]]:
        """
        Search within a specific set of ability IDs (typically one character's abilities).

        Args:
            ability_ids: List of SQLite ability IDs to search within.
            query: Natural language query string.
            top_k: Number of results to return.

        Returns:
            List of (ability_id, similarity_score) tuples, highest first.
        """
        self._ensure_loaded()
        logger.debug("search_by_ability_ids: query='%s', checking %d ability IDs", query, len(ability_ids))

        # Get FAISS positions for these ability IDs
        faiss_positions = []
        valid_ability_ids = []
        for aid in ability_ids:
            pos = self._reverse_map.get(aid)
            if pos is not None:
                faiss_positions.append(pos)
                valid_ability_ids.append(aid)

        if not faiss_positions:
            logger.warning("search_by_ability_ids: No valid FAISS positions found for ability IDs")
            return []

        logger.debug("Reconstructing %d vectors from FAISS index", len(faiss_positions))
        # Reconstruct vectors for these positions
        vectors = np.zeros(
            (len(faiss_positions), self._index.d), dtype=np.float32
        )
        for i, pos in enumerate(faiss_positions):
            self._index.reconstruct(pos, vectors[i])

        # Embed query and compute similarities
        query_emb = self.embed_query(query)  # (1, dim)
        similarities = np.dot(vectors, query_emb.T).flatten()  # (n,)

        # Sort by similarity (descending)
        top_indices = np.argsort(similarities)[::-1][:top_k]
        results = [
            (valid_ability_ids[idx], float(similarities[idx]))
            for idx in top_indices
        ]
        logger.debug("search_by_ability_ids: resolved top matches: %s", results)
        return results

    def search_global(
        self, query: str, top_k: int = 10
    ) -> list[tuple[int, float]]:
        """
        Search across ALL abilities globally.

        Returns list of (ability_id, similarity_score) tuples.
        """
        self._ensure_loaded()
        logger.debug("search_global: query='%s', top_k=%d", query, top_k)
        query_emb = self.embed_query(query)
        distances, indices = self._index.search(query_emb, top_k)

        results = [
            (self._id_map[int(idx)], float(dist))
            for dist, idx in zip(distances[0], indices[0])
            if int(idx) in self._id_map
        ]
        logger.debug("search_global results count: %d, matches: %s", len(results), results)
        return results



# Module-level singleton
_search: Optional[EmbeddingSearch] = None


def get_search() -> EmbeddingSearch:
    """Get or create the module-level EmbeddingSearch singleton."""
    global _search
    if _search is None:
        _search = EmbeddingSearch()
    return _search
