<<<<<<< HEAD
"""
Experiment: RoBERTa MLM-based slot filling for ESL sentence variation.

Instead of looking up CEFR-J vocabulary, this approach masks the slot word
and lets roberta-base predict contextually appropriate replacements.
The model naturally handles grammar (gradable adverbs, noun semantics, etc.)
without any hardcoded rules.

Optional CEFR filtering: predictions can be filtered against the CEFR-J
vocabulary to enforce difficulty level constraints.

Usage:
    conda run -n ednoda python experiments/slot_filling_roberta.py \\
        --sentence "Do you like baseball?" --top 10

    # with CEFR filter:
    conda run -n ednoda python experiments/slot_filling_roberta.py \\
        --sentence "Do you like baseball?" --difficulty A1 --top 10
"""

import sys
import argparse
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "scripts" / "modeling"))

import torch
from transformers import pipeline

MODEL_NAME = "roberta-base"

# ---------------------------------------------------------------------------
# Lazy singletons
# ---------------------------------------------------------------------------

_fill_mask = None
_cefrj_lookup: dict[tuple[str, str], set[str]] | None = None  # (lemma, cefr) → set


def _get_pipeline(device: str = "cpu"):
    global _fill_mask
    if _fill_mask is None:
        print(f"Loading {MODEL_NAME} on {device}...")
        _fill_mask = pipeline("fill-mask", model=MODEL_NAME, device=device)
    return _fill_mask


def _get_cefrj_lookup() -> dict[str, str]:
    """Returns {lemma: cefr_level} for all CEFR-J vocabulary."""
    global _cefrj_lookup
    if _cefrj_lookup is None:
        import pandas as pd
        df = pd.read_parquet(REPO_ROOT / "data" / "interim" / "cefrj_vocabulary.parquet")
        _cefrj_lookup = dict(zip(df["lemma"].str.lower(), df["cefr_level"]))
    return _cefrj_lookup


# ---------------------------------------------------------------------------
# Core
# ---------------------------------------------------------------------------

def _find_slot(sentence: str):
    """Reuse the priority-based slot finder from slot_filler.py."""
    from slot_filler import find_slots
    slots = find_slots(sentence)
    return slots[0] if slots else None


def fill_slots_roberta(
    sentence: str,
    top_k: int = 10,
    difficulty: str | None = None,
    device: str = "cpu",
    min_semantic_sim: float = 0.3,
) -> list[dict]:
    """Predict slot-filling candidates using RoBERTa MLM.

    Args:
        sentence: Template sentence with a content-word slot.
        top_k: Number of results to return.
        difficulty: If set (e.g. "A2"), filter predictions to only words
            present in CEFR-J at that level or below.
        device: Compute device – "cuda", "mps", or "cpu".
        min_semantic_sim: Minimum MiniLM cosine similarity between the
            original slot word and each candidate. Filters out words from
            unrelated semantic groups (e.g. "Edit" when slot is "volleyball").
            Set to 0.0 to disable.

    Returns:
        List of dicts: text, slot_word, replacement, bert_score,
        semantic_sim, cefr_level.
    """
    slot = _find_slot(sentence)
    if slot is None:
        return []

    token, _ = slot

    # Embed the original slot word once for semantic similarity comparisons
    from slot_filler import _embed_word
    orig_emb = _embed_word(token.lemma_.lower())

    # Build masked sentence
    masked = sentence[:token.idx] + "<mask>" + sentence[token.idx + len(token.text):]

    pipe = _get_pipeline(device)
    raw_results = pipe(masked, top_k=max(top_k * 10, 100))

    cefrj = _get_cefrj_lookup() if difficulty else {}
    CEFR_ORDER = ["A1", "A2", "B1", "B2", "C1", "C2"]
    max_cefr_idx = CEFR_ORDER.index(difficulty) if difficulty and difficulty in CEFR_ORDER else None

    results = []
    for pred in raw_results:
        word = pred["token_str"].strip()
        word_lower = word.lower().lstrip("Ġ")

        if not word_lower.isalpha():
            continue
        if word_lower == token.text.lower() or word_lower == token.lemma_.lower():
            continue

        # CEFR filter
        cefr_of_word = cefrj.get(word_lower)
        if max_cefr_idx is not None:
            if cefr_of_word is None:
                continue
            if CEFR_ORDER.index(cefr_of_word) > max_cefr_idx:
                continue

        # Semantic similarity filter — keeps candidates in the same semantic group
        cand_emb = _embed_word(word_lower)
        sem_sim = float(orig_emb @ cand_emb)
        if sem_sim < min_semantic_sim:
            continue

        new_text = sentence[:token.idx] + word.lstrip("Ġ") + sentence[token.idx + len(token.text):]

        results.append({
            "text": new_text,
            "slot_word": token.text,
            "replacement": word.lstrip("Ġ"),
            "bert_score": round(pred["score"], 4),
            "semantic_sim": round(sem_sim, 3),
            "cefr_level": cefr_of_word or "—",
        })

        if len(results) >= top_k:
            break

    return results


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def _cli():
    parser = argparse.ArgumentParser(
        description="RoBERTa MLM slot filling experiment for ESL sentences"
    )
    parser.add_argument("--sentence", required=True)
    parser.add_argument(
        "--difficulty",
        default=None,
        choices=["A1", "A2", "B1", "B2", "C1", "C2"],
        help="If set, filter predictions to this CEFR level or below",
    )
    parser.add_argument("--top", type=int, default=10)
    parser.add_argument(
        "--device",
        default="cpu",
        choices=["cuda", "mps", "cpu"],
        help="Compute device: cuda, mps (Apple Silicon), or cpu",
    )
    parser.add_argument(
        "--min-sim", type=float, default=0.3,
        help="Minimum MiniLM semantic similarity to original word (default 0.3)",
    )
    args = parser.parse_args()

    print(f"\nTemplate  : {args.sentence!r}")
    print(f"CEFR cap  : {args.difficulty or '(none)'}")
    print(f"Min sim   : {args.min_sim}")
    print(f"Device    : {args.device}\n")

    results = fill_slots_roberta(
        sentence=args.sentence,
        top_k=args.top,
        difficulty=args.difficulty,
        device=args.device,
        min_semantic_sim=args.min_sim,
    )

    if not results:
        print("No results (no slot found or all predictions filtered out).")
        return

    slot_word = results[0]["slot_word"]
    print(f"Slot      : {slot_word!r}\n")
    print(f"{'bert':>6}  {'sem':>5}  {'CEFR':<4}  {'replacement':<16}  generated sentence")
    print("-" * 80)
    for r in results:
        print(f"{r['bert_score']:>6.4f}  {r['semantic_sim']:>5.3f}  {r['cefr_level']:<4}  {r['replacement']:<16}  {r['text']}")


if __name__ == "__main__":
    _cli()
||||||| parent of e685421 (Resolve .gitignore conflict issue, again)
=======
"""
Experiment: RoBERTa MLM-based slot filling for ESL sentence variation.

Instead of looking up CEFR-J vocabulary, this approach masks the slot word
and lets roberta-base predict contextually appropriate replacements.
The model naturally handles grammar (gradable adverbs, noun semantics, etc.)
without any hardcoded rules.

Optional CEFR filtering: predictions can be filtered against the CEFR-J
vocabulary to enforce difficulty level constraints.

Usage:
    conda run -n ednoda python experiments/slot_filling_roberta.py \\
        --sentence "Do you like baseball?" --top 10

    # with CEFR filter:
    conda run -n ednoda python experiments/slot_filling_roberta.py \\
        --sentence "Do you like baseball?" --difficulty A1 --top 10
"""

import sys
import argparse
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "scripts" / "modeling"))

from transformers import pipeline

MODEL_NAME = "roberta-base"

# ---------------------------------------------------------------------------
# Lazy singletons
# ---------------------------------------------------------------------------

_fill_mask = None
_cefrj_lookup: dict[tuple[str, str], set[str]] | None = None  # (lemma, cefr) → set


def _get_pipeline():
    global _fill_mask
    if _fill_mask is None:
        print(f"Loading {MODEL_NAME}...")
        _fill_mask = pipeline("fill-mask", model=MODEL_NAME)
    return _fill_mask


def _get_cefrj_lookup() -> dict[str, str]:
    """Returns {lemma: cefr_level} for all CEFR-J vocabulary."""
    global _cefrj_lookup
    if _cefrj_lookup is None:
        import pandas as pd
        df = pd.read_parquet(REPO_ROOT / "data" / "interim" / "cefrj_vocabulary.parquet")
        _cefrj_lookup = dict(zip(df["lemma"].str.lower(), df["cefr_level"]))
    return _cefrj_lookup


# ---------------------------------------------------------------------------
# Core
# ---------------------------------------------------------------------------

def _find_slot(sentence: str):
    """Reuse the priority-based slot finder from slot_filler.py."""
    from slot_filler import find_slots
    slots = find_slots(sentence)
    return slots[0] if slots else None


def fill_slots_roberta(
    sentence: str,
    top_k: int = 10,
    difficulty: str | None = None,
) -> list[dict]:
    """Predict slot-filling candidates using RoBERTa MLM.

    Args:
        sentence: Template sentence with a content-word slot.
        top_k: Number of raw predictions to request from the model.
        difficulty: If set (e.g. "A2"), filter predictions to only words
            present in CEFR-J at that level or below.

    Returns:
        List of dicts: text, slot_word, replacement, score, cefr_level.
    """
    slot = _find_slot(sentence)
    if slot is None:
        return []

    token, _ = slot

    # Build masked sentence: replace slot token with <mask>
    masked = sentence[:token.idx] + "<mask>" + sentence[token.idx + len(token.text):]

    pipe = _get_pipeline()
    # Request more than top_k to have room after filtering
    raw_results = pipe(masked, top_k=max(top_k * 5, 50))

    cefrj = _get_cefrj_lookup() if difficulty else {}

    CEFR_ORDER = ["A1", "A2", "B1", "B2", "C1", "C2"]
    max_cefr_idx = CEFR_ORDER.index(difficulty) if difficulty and difficulty in CEFR_ORDER else None

    results = []
    for pred in raw_results:
        word = pred["token_str"].strip()
        word_lower = word.lower().lstrip("Ġ")  # RoBERTa uses Ġ prefix for space-prefixed tokens

        # Skip punctuation, numbers, multi-word predictions
        if not word_lower.isalpha():
            continue
        # Skip the original word
        if word_lower == token.text.lower() or word_lower == token.lemma_.lower():
            continue

        # CEFR filter: word must exist in CEFR-J at or below target level
        cefr_of_word = cefrj.get(word_lower)
        if max_cefr_idx is not None:
            if cefr_of_word is None:
                continue
            if CEFR_ORDER.index(cefr_of_word) > max_cefr_idx:
                continue

        new_text = sentence[:token.idx] + word.lstrip("Ġ") + sentence[token.idx + len(token.text):]

        results.append({
            "text": new_text,
            "slot_word": token.text,
            "replacement": word.lstrip("Ġ"),
            "score": round(pred["score"], 4),
            "cefr_level": cefr_of_word or "—",
        })

        if len(results) >= top_k:
            break

    return results


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def _cli():
    parser = argparse.ArgumentParser(
        description="RoBERTa MLM slot filling experiment for ESL sentences"
    )
    parser.add_argument("--sentence", required=True)
    parser.add_argument(
        "--difficulty",
        default=None,
        choices=["A1", "A2", "B1", "B2", "C1", "C2"],
        help="If set, filter predictions to this CEFR level or below",
    )
    parser.add_argument("--top", type=int, default=10)
    args = parser.parse_args()

    print(f"\nTemplate  : {args.sentence!r}")
    print(f"CEFR cap  : {args.difficulty or '(none)'}\n")

    results = fill_slots_roberta(
        sentence=args.sentence,
        top_k=args.top,
        difficulty=args.difficulty,
    )

    if not results:
        print("No results (no slot found or all predictions filtered out).")
        return

    slot_word = results[0]["slot_word"]
    print(f"Slot      : {slot_word!r}\n")
    print(f"{'score':>6}  {'CEFR':<4}  {'replacement':<16}  generated sentence")
    print("-" * 75)
    for r in results:
        print(f"{r['score']:>6.4f}  {r['cefr_level']:<4}  {r['replacement']:<16}  {r['text']}")


if __name__ == "__main__":
    _cli()
>>>>>>> e685421 (Resolve .gitignore conflict issue, again)
