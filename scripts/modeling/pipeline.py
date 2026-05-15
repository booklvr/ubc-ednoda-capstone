"""
- Author: Tianhao Cao
- Last Updated: 2026-05-07

Three-layer sentence retrieval pipeline for ESL grammar-aligned recommendations.

Layers:
    1. Grammar filter  (hard)  — keep candidates sharing ≥1 grammar tag with the query
    2. CEFR filter     (hard)  — keep candidates at the requested difficulty level
    3. Semantic rank   (soft)  — rank survivors by MiniLM cosine similarity

Requires: data/interim/tagged_sentences_with_embeddings.parquet (built by build_embeddings.py)

Usage (CLI):
    conda run -n ednoda python scripts/modeling/pipeline.py \\
        --sentence "Do you like pizza?" --difficulty A2 --top 5

Usage (module):
    from scripts.modeling.pipeline import recommend_sentences
    results = recommend_sentences("Do you like pizza?", difficulty="A2")
"""

import sys
import argparse
from pathlib import Path
from functools import lru_cache

import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(Path(__file__).parent))

INDEX_PATH = REPO_ROOT / "data" / "interim" / "tagged_sentences_with_embeddings.parquet"
MODEL_NAME = "all-MiniLM-L6-v2"

CEFR_ORDER = ["A1", "A2", "B1", "B2", "C1", "C2"]

_QUOTE_MAP = str.maketrans(
    {
        "‘": "'",  # left single quotation mark
        "’": "'",  # right single quotation mark
        "“": '"',  # left double quotation mark
        "”": '"',  # right double quotation mark
    }
)


def _normalize(text: str) -> str:
    return text.translate(_QUOTE_MAP)


# ---------------------------------------------------------------------------
# Lazy-loaded singletons
# ---------------------------------------------------------------------------

_index: pd.DataFrame | None = None
_model: SentenceTransformer | None = None
_embeddings_matrix: np.ndarray | None = None


def _load_index() -> tuple[pd.DataFrame, np.ndarray]:
    global _index, _embeddings_matrix
    if _index is None:
        if not INDEX_PATH.exists():
            raise FileNotFoundError(
                f"Index not found at {INDEX_PATH}. " "Run build_embeddings.py first."
            )
        df = pd.read_parquet(INDEX_PATH)
        # Normalise grammar_tags to plain Python lists for consistent set ops
        df["grammar_tags"] = df["grammar_tags"].apply(
            lambda t: (
                list(t) if hasattr(t, "__iter__") and not isinstance(t, str) else []
            )
        )
        _index = df
        _embeddings_matrix = np.array(df["embedding"].tolist(), dtype=np.float32)
    return _index, _embeddings_matrix


def _get_model() -> SentenceTransformer:
    global _model
    if _model is None:
        _model = SentenceTransformer(MODEL_NAME)
    return _model


# ---------------------------------------------------------------------------
# Core API
# ---------------------------------------------------------------------------


def recommend_sentences(
    target_sentence: str,
    difficulty: str | None = None,
    grammar_tags: list[str] | None = None,
    top_n: int = 10,
    expand_cefr: bool = True,
) -> list[dict]:
    """Return top-N grammar-aligned sentences ranked by semantic similarity.

    Args:
        target_sentence: The input sentence to find matches for.
        difficulty: Target CEFR level (e.g. "A2"). If None, skips CEFR filter.
        grammar_tags: Grammar template names to filter by. If None, auto-detects
            from target_sentence using the grammar_template matcher.
        top_n: Maximum number of results to return.
        expand_cefr: If True and no results after strict CEFR filter, expand to
            adjacent CEFR levels before giving up.

    Returns:
        List of dicts with keys: text, source_dataset, cefr_level,
        grammar_tags, similarity.
    """
    df, emb_matrix = _load_index()

    # --- Auto-detect grammar tags if not provided ---
    if grammar_tags is None:
        from grammar_template import nlp, matcher as dep_matcher

        doc = nlp(_normalize(target_sentence))
        matches = dep_matcher(doc)
        seen: set[str] = set()
        grammar_tags = []
        for match_id, _ in matches:
            name = (
                nlp.vocab.strings[match_id] if isinstance(match_id, int) else match_id
            )
            if name not in seen:
                seen.add(name)
                grammar_tags.append(name)

    # --- Layer 1: grammar filter + overlap count ---
    tag_set = set(grammar_tags) if grammar_tags else set()
    if tag_set:
        overlap_counts = df["grammar_tags"].apply(lambda tags: len(tag_set & set(tags)))
        mask_grammar = overlap_counts > 0
    else:
        overlap_counts = pd.Series([0] * len(df), index=df.index)
        mask_grammar = pd.Series([True] * len(df), index=df.index)

    # --- Layer 2: CEFR filter ---
    if difficulty:
        mask_cefr = df["cefr_level"] == difficulty
        combined = mask_grammar & mask_cefr
        # Expand to adjacent levels if too few results
        if expand_cefr and combined.sum() < top_n and difficulty in CEFR_ORDER:
            idx = CEFR_ORDER.index(difficulty)
            neighbours = []
            if idx > 0:
                neighbours.append(CEFR_ORDER[idx - 1])
            if idx < len(CEFR_ORDER) - 1:
                neighbours.append(CEFR_ORDER[idx + 1])
            for nb in neighbours:
                combined = combined | (mask_grammar & (df["cefr_level"] == nb))
                if combined.sum() >= top_n:
                    break
    else:
        combined = mask_grammar

    candidates = df[combined].copy()
    cand_emb = emb_matrix[combined.values]
    cand_overlap = overlap_counts[combined].values

    if len(candidates) == 0:
        return []

    # --- Layer 3: weighted ranking (tag overlap group → semantic similarity) ---
    model = _get_model()
    query_emb = model.encode(
        [_normalize(target_sentence)],
        normalize_embeddings=True,
        convert_to_numpy=True,
    )[0]

    # Embeddings are L2-normalised → dot product = cosine similarity
    sim_scores = cand_emb @ query_emb

    # Sort by (overlap_count DESC, similarity DESC): overlap is the primary key,
    # similarity breaks ties within the same overlap bucket.
    sort_keys = np.lexsort((sim_scores * -1, cand_overlap * -1))
    top_idx = sort_keys[:top_n]

    results = []
    for i in top_idx:
        row = candidates.iloc[i]
        results.append(
            {
                "text": row["text"],
                "source_dataset": row["source_dataset"],
                "cefr_level": row["cefr_level"] if pd.notna(row["cefr_level"]) else None,
                "grammar_tags": row["grammar_tags"],
                "similarity": float(sim_scores[i]),
                "tag_overlap": int(cand_overlap[i]),
            }
        )
    return results


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def _cli() -> None:
    parser = argparse.ArgumentParser(
        description="Retrieve grammar-aligned ESL sentences via three-layer pipeline"
    )
    parser.add_argument("--sentence", required=True, help="Target sentence")
    parser.add_argument(
        "--difficulty",
        default=None,
        choices=CEFR_ORDER,
        help="Target CEFR level (A1–C2). Omit to skip CEFR filter.",
    )
    parser.add_argument(
        "--tags",
        nargs="*",
        default=None,
        help="Grammar tag names (space-separated). Omit to auto-detect from sentence.",
    )
    parser.add_argument(
        "--top", type=int, default=10, help="Number of results (default 10)"
    )
    parser.add_argument(
        "--no-expand",
        action="store_true",
        help="Disable adjacent-CEFR expansion when results are scarce",
    )
    args = parser.parse_args()

    print(f"\nQuery : {args.sentence!r}")
    print(f"CEFR  : {args.difficulty or '(any)'}")

    results = recommend_sentences(
        target_sentence=args.sentence,
        difficulty=args.difficulty,
        grammar_tags=args.tags,
        top_n=args.top,
        expand_cefr=not args.no_expand,
    )

    if not results:
        print("\nNo matching sentences found.")
        return

    print(f"Tags  : {results[0]['grammar_tags'] if args.tags is None else args.tags}\n")
    print(f"{'#':<3}  {'sim':>5}  {'ovlp':>4}  {'CEFR':<4}  {'source':<20}  sentence")
    print("-" * 85)
    for i, r in enumerate(results, 1):
        cefr = r["cefr_level"] or "—"
        src = r["source_dataset"][:18]
        print(f"{i:<3}  {r['similarity']:.3f}  {r['tag_overlap']:>4}  {cefr:<4}  {src:<20}  {r['text']}")


if __name__ == "__main__":
    _cli()
