"""
- Author: Tianhao Cao
- Last Updated: 2026-05-09

Slot-filling generation module for ESL sentence variation.

Given a retrieved template sentence (e.g. "Do you like baseball?"), identifies
content-word slots (nouns, verbs, adjectives) and substitutes them with
CEFR-J vocabulary at the target difficulty level, ranked by MiniLM semantic
similarity to the original slot word.

Pipeline per slot:
    1. Filter CEFR-J vocab by same POS + target CEFR level
    2. Rank candidates by cosine similarity to the original slot word embedding
    3. Apply basic morphology (singular/plural, article a/an)
    4. Return top-k sentence variants

Usage (CLI):
    conda run -n ednoda python scripts/modeling/slot_filler.py \\
        --sentence "Do you like baseball?" --difficulty A1 --variants 5

Usage (module):
    from scripts.modeling.slot_filler import fill_slots
    variants = fill_slots("Do you like baseball?", difficulty="A1", top_k=5)
"""

import re
import sys
import argparse
from pathlib import Path
from functools import lru_cache

import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(Path(__file__).parent))

VOCAB_PATH = REPO_ROOT / "data" / "interim" / "cefrj_vocabulary.parquet"
MODEL_NAME = "all-MiniLM-L6-v2"

# spaCy POS → CEFR-J pos column values
_POS_MAP = {
    "NOUN": "noun",
    "ADJ": "adjective",
    "ADV": "adverb",
    # VERB intentionally excluded: verbs define the grammar structure
}

# Slot priority: (POS, allowed_deps) pairs checked in order.
# First match wins. VERB is never a slot.
_SLOT_PRIORITY = [
    # 1. Object/complement nouns — most natural ESL swap
    ("NOUN", {"dobj", "pobj", "attr", "oprd", "dative"}),
    # 2. Subject nouns — only if no object found (avoids pronoun subjects via _SKIP_LEMMAS)
    ("NOUN", {"nsubj", "nsubjpass"}),
    # 3. Attributive or predicative adjectives
    ("ADJ",  {"amod", "acomp"}),
    # 4. Root-adjacent adverbs only (skip modifiers-of-modifiers like "very")
    ("ADV",  {"advmod"}),
]

# Tokens to never replace (pronouns, auxiliaries, common function words)
_SKIP_LEMMAS = {
    "i", "you", "he", "she", "it", "we", "they", "me", "him", "her", "us", "them",
    "my", "your", "his", "its", "our", "their",
    "be", "do", "have", "can", "will", "would", "could", "should", "may", "might",
    "this", "that", "these", "those", "there",
    "a", "an", "the",
}

_VOWELS = set("aeiouAEIOU")

# ---------------------------------------------------------------------------
# Lazy singletons
# ---------------------------------------------------------------------------

_vocab_df: pd.DataFrame | None = None
_model: SentenceTransformer | None = None
_vocab_embeddings: dict[str, np.ndarray] = {}


def _load_vocab() -> pd.DataFrame:
    global _vocab_df
    if _vocab_df is None:
        df = pd.read_parquet(VOCAB_PATH)
        # Keep only mappable POS types
        df = df[df["pos"].isin(_POS_MAP.values())].reset_index(drop=True)
        _vocab_df = df
    return _vocab_df


def _get_model() -> SentenceTransformer:
    global _model
    if _model is None:
        _model = SentenceTransformer(MODEL_NAME)
    return _model


@lru_cache(maxsize=2048)
def _embed_word(word: str) -> np.ndarray:
    emb = _get_model().encode([word], normalize_embeddings=True, convert_to_numpy=True)
    return emb[0]


# ---------------------------------------------------------------------------
# Morphology helpers
# ---------------------------------------------------------------------------

def _apply_article(word: str, original_token) -> str:
    """Replace 'a'/'an' determiner before word if original had one."""
    if original_token is None:
        return word
    # Check if the original token has a determiner child 'a' or 'an'
    det_children = [c for c in original_token.children if c.dep_ == "det" and c.lemma_ in ("a", "an")]
    if not det_children:
        return word
    article = "an" if word[0] in _VOWELS else "a"
    return f"{article} {word}"


def _match_number(candidate_lemma: str, original_token) -> str:
    """Return singular or plural form to match the original token's number."""
    if original_token is None or original_token.tag_ not in ("NNS", "NNPS"):
        return candidate_lemma
    # Naive pluralisation
    if candidate_lemma.endswith(("s", "x", "z", "ch", "sh")):
        return candidate_lemma + "es"
    if candidate_lemma.endswith("y") and candidate_lemma[-2] not in "aeiou":
        return candidate_lemma[:-1] + "ies"
    return candidate_lemma + "s"


def _preserve_case(new_word: str, original_text: str) -> str:
    if original_text[0].isupper():
        return new_word[0].upper() + new_word[1:]
    return new_word


# ---------------------------------------------------------------------------
# Core API
# ---------------------------------------------------------------------------

def find_slots(sentence: str):
    """Return list of (token, cefrj_pos) for replaceable content words.

    Slots are returned in priority order:
        1. Object/complement NOUNs  (dobj, pobj, attr, oprd, dative)
        2. Subject NOUNs            (nsubj, nsubjpass)
        3. ADJectives               (amod, acomp)
        4. Root-adjacent ADVs       (advmod whose head.dep_ == ROOT)
    VERBs are never slots — they define the grammar structure.
    """
    from grammar_template import nlp
    doc = nlp(sentence)
    root_token = next((t for t in doc if t.dep_ == "ROOT"), None)

    for pos_tag, allowed_deps in _SLOT_PRIORITY:
        candidates = []
        for token in doc:
            if token.pos_ != pos_tag:
                continue
            if token.lemma_.lower() in _SKIP_LEMMAS:
                continue
            if token.dep_ not in allowed_deps:
                continue
            # For ADV: only allow direct children of ROOT to avoid
            # selecting modifiers-of-modifiers (e.g. "very" in "very quickly")
            if pos_tag == "ADV" and token.head != root_token:
                continue
            candidates.append((token, _POS_MAP[pos_tag]))
        if candidates:
            return candidates

    return []


def _rank_candidates(
    original_lemma: str,
    pos: str,
    difficulty: str,
    top_k: int,
) -> list[str]:
    vocab = _load_vocab()
    pool = vocab[(vocab["pos"] == pos) & (vocab["cefr_level"] == difficulty)]
    if pool.empty:
        return []

    candidates = pool["lemma"].dropna().unique().tolist()
    candidates = [c for c in candidates if c.lower() != original_lemma.lower()]
    if not candidates:
        return []

    orig_emb = _embed_word(original_lemma)
    cand_embs = np.array([_embed_word(c) for c in candidates], dtype=np.float32)
    scores = cand_embs @ orig_emb
    top_idx = np.argsort(scores)[::-1][:top_k]
    return [candidates[i] for i in top_idx]


def fill_slots(
    sentence: str,
    difficulty: str,
    top_k: int = 5,
    max_slots: int = 1,
) -> list[dict]:
    """Generate sentence variants by substituting content-word slots.

    Args:
        sentence: Template sentence from the retrieval pipeline.
        difficulty: Target CEFR level for replacement words (e.g. "A1").
        top_k: Number of candidate replacements per slot.
        max_slots: Maximum number of slots to fill (default 1 — the most
            salient content word). Filling multiple slots compounds errors.

    Returns:
        List of dicts with keys: text, slot_word, replacement, similarity.
        Empty list if no replaceable slot is found.
    """
    slots = find_slots(sentence)
    if not slots:
        return []

    results = []
    for token, pos in slots[:max_slots]:
        candidates = _rank_candidates(token.lemma_, pos, difficulty, top_k)
        orig_emb = _embed_word(token.lemma_)

        for cand_lemma in candidates:
            surface = _match_number(cand_lemma, token)
            surface = _preserve_case(surface, token.text)
            article_surface = _apply_article(surface, token)

            # Replace in sentence (handle a/an article swap for nouns)
            det_children = [c for c in token.children if c.dep_ == "det" and c.lemma_ in ("a", "an")]
            if det_children:
                old_span = f"{det_children[0].text} {token.text}"
                new_text = re.sub(re.escape(old_span), article_surface, sentence, flags=re.IGNORECASE, count=1)
            else:
                new_text = re.sub(r'\b' + re.escape(token.text) + r'\b', surface, sentence, count=1)

            cand_emb = _embed_word(cand_lemma)
            sim = float(orig_emb @ cand_emb)

            results.append({
                "text": new_text,
                "slot_word": token.text,
                "replacement": surface,
                "similarity": sim,
            })

    return results


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def _cli() -> None:
    parser = argparse.ArgumentParser(
        description="Generate ESL sentence variants via CEFR-J slot filling"
    )
    parser.add_argument("--sentence", required=True, help="Template sentence")
    parser.add_argument(
        "--difficulty",
        required=True,
        choices=["A1", "A2", "B1", "B2", "C1", "C2"],
        help="Target CEFR level for replacement words",
    )
    parser.add_argument(
        "--variants", type=int, default=5, help="Number of variants to generate (default 5)"
    )
    parser.add_argument(
        "--max-slots", type=int, default=1, help="Max content-word slots to fill (default 1)"
    )
    args = parser.parse_args()

    print(f"\nTemplate : {args.sentence!r}")
    print(f"CEFR     : {args.difficulty}\n")

    slots = find_slots(args.sentence)
    if not slots:
        print("No replaceable slots found.")
        return

    print(f"Slots found: {[(t.text, pos) for t, pos in slots[:args.max_slots]]}\n")

    variants = fill_slots(
        sentence=args.sentence,
        difficulty=args.difficulty,
        top_k=args.variants,
        max_slots=args.max_slots,
    )

    if not variants:
        print(f"No CEFR-J {args.difficulty} candidates found for this slot.")
        return

    print(f"{'sim':>5}  {'slot':<12}  {'→ replacement':<16}  generated sentence")
    print("-" * 75)
    for v in variants:
        print(f"{v['similarity']:.3f}  {v['slot_word']:<12}  {v['replacement']:<16}  {v['text']}")


if __name__ == "__main__":
    _cli()
