"""
- Author: Tianhao Cao
- Last Updates: 2026-05-06

Evaluate grammar template coverage across a sentence parquet file.

See docs/grammar_tagging.md for full usage, benchmark results, and normalisation notes.

Usage:
    python scripts/modeling/check_grammar_coverage.py
    python scripts/modeling/check_grammar_coverage.py --parquet data/interim/cefr_sp_sentences.parquet
    python scripts/modeling/check_grammar_coverage.py --save-unmatched
"""

import sys
import argparse
from pathlib import Path
from collections import defaultdict

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(Path(__file__).parent))

from grammar_template import nlp, matcher  # noqa: E402

DEFAULT_PARQUET = REPO_ROOT / "data" / "interim" / "ednoda_sentences.parquet"

TEMPLATE_NAMES = [nlp.vocab.strings[key] for key in matcher._patterns]

# Curly apostrophes prevent spaCy from splitting contractions correctly.
# e.g. U+2019 right-single-quote keeps the contraction as one token with wrong lemma.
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


def run_coverage_check(parquet_path: Path, save_unmatched: bool = False) -> None:
    df = pd.read_parquet(parquet_path)
    total_raw = len(df)

    # Exclude single-word vocabulary items (ednoda-specific node_type)
    n_vocab = 0
    if "node_type" in df.columns:
        vocab_mask = df["node_type"] == "vocab"
        n_vocab = int(vocab_mask.sum())
        df = df[~vocab_mask].reset_index(drop=True)

    total = len(df)
    unmatched_out = parquet_path.parent / (parquet_path.stem + "_unmatched.csv")

    print(f"Loaded {total_raw:,} rows from {parquet_path.name}")
    if n_vocab:
        print(f"  Excluded {n_vocab:,} vocab items (node_type='vocab')")
    print(f"  Evaluating {total:,} sentences\n")

    match_counts = defaultdict(int)
    # Track per-sentence: which templates matched
    rows_with_tags = []

    for _, row in df.iterrows():
        text = _normalize(str(row["text"]))
        doc = nlp(text)
        matches = matcher(doc)

        matched_tags = set()
        for match_id, _ in matches:
            name = (
                nlp.vocab.strings[match_id] if isinstance(match_id, int) else match_id
            )
            matched_tags.add(name)

        for name in matched_tags:
            match_counts[name] += 1

        rows_with_tags.append((row, matched_tags))

    matched_rows = [r for r, tags in rows_with_tags if tags]
    unmatched_rows = [r for r, tags in rows_with_tags if not tags]
    n_matched = len(matched_rows)
    n_unmatched = len(unmatched_rows)

    # --- Template-level stats ---
    print("=== Match counts per template ===")
    for name in TEMPLATE_NAMES:
        count = match_counts[name]
        pct = count / total * 100
        bar = "#" * int(pct)
        print(f"  {name:<30}  {count:>6} / {total:>6}  ({pct:5.1f}%)  {bar}")

    # --- Overall coverage ---
    print(f"\n=== Overall coverage ===")
    print(f"  Matched   : {n_matched:>6} / {total}  ({n_matched / total * 100:.1f}%)")
    print(
        f"  Unmatched : {n_unmatched:>6} / {total}  ({n_unmatched / total * 100:.1f}%)"
    )

    # --- Coverage by CEFR level ---
    if "cefr_level" in df.columns:
        print("\n=== Coverage by CEFR level ===")
        cefr_order = ["A1", "A2", "B1", "B2", "C1", "C2"]
        level_col = df["cefr_level"].fillna("unknown")
        matched_levels = level_col[
            [i for i, (_, tags) in enumerate(rows_with_tags) if tags]
        ]
        unmatched_levels = level_col[
            [i for i, (_, tags) in enumerate(rows_with_tags) if not tags]
        ]

        for level in cefr_order:
            n_total_lv = (level_col == level).sum()
            if n_total_lv == 0:
                continue
            n_match_lv = (matched_levels == level).sum()
            pct = n_match_lv / n_total_lv * 100
            bar = "#" * int(pct / 5)
            print(f"  {level}  {n_match_lv:>5} / {n_total_lv:>5}  ({pct:5.1f}%)  {bar}")

    # --- Top matched templates overall ---
    print("\n=== Top 10 templates by match count ===")
    for name, count in sorted(match_counts.items(), key=lambda x: -x[1])[:10]:
        pct = count / total * 100
        print(f"  {name:<30}  {count:>6}  ({pct:.1f}%)")

    # --- Sample unmatched sentences ---
    if unmatched_rows:
        unmatched_df = pd.DataFrame(unmatched_rows)

        print("\n=== Sample unmatched sentences (first 30) ===")
        sample_cols = [
            c for c in ["cefr_level", "node_type", "text"] if c in unmatched_df.columns
        ]
        for _, r in unmatched_df.head(30).iterrows():
            parts = [f"[{r[c]}]" for c in sample_cols if c != "text"]
            print(f"  {'  '.join(parts)}  {r.get('text', '')}")

        if save_unmatched:
            unmatched_df.to_csv(unmatched_out, index=False)
            print(f"\nUnmatched sentences saved to: {unmatched_out}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Check grammar template coverage over a sentence parquet file"
    )
    parser.add_argument(
        "--parquet",
        type=Path,
        default=DEFAULT_PARQUET,
        help="Path to the parquet file to evaluate (default: ednoda_sentences.parquet)",
    )
    parser.add_argument(
        "--save-unmatched",
        action="store_true",
        help="Save unmatched sentences to <parquet_stem>_unmatched.csv",
    )
    args = parser.parse_args()
    run_coverage_check(parquet_path=args.parquet, save_unmatched=args.save_unmatched)
