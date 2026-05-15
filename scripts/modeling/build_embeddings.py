"""
- Author: Tianhao Cao
- Last Updated: 2026-05-07

Compute MiniLM sentence embeddings for all grammar-tagged sentences.

Loads Ednoda + CEFR-SP parquet files, runs grammar matching to keep only
matched rows, then encodes with all-MiniLM-L6-v2. Saves a single parquet:
    data/interim/tagged_sentences_with_embeddings.parquet

Columns added:
    grammar_tags   list[str]  — template names that matched the sentence
    embedding      list[float] — 384-dim MiniLM vector

Usage:
    conda run -n ednoda python scripts/modeling/build_embeddings.py
    conda run -n ednoda python scripts/modeling/build_embeddings.py --batch-size 64
"""

import sys
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer
from tqdm import tqdm

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(Path(__file__).parent))

from grammar_template import nlp, matcher

SOURCES = [
    REPO_ROOT / "data" / "interim" / "ednoda_sentences.parquet",
    REPO_ROOT / "data" / "interim" / "cefr_sp_sentences.parquet",
]
OUTPUT = REPO_ROOT / "data" / "interim" / "tagged_sentences_with_embeddings.parquet"
MODEL_NAME = "all-MiniLM-L6-v2"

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


def _get_grammar_tags(text: str) -> list[str]:
    doc = nlp(_normalize(text))
    matches = matcher(doc)
    seen = set()
    tags = []
    for match_id, _ in matches:
        name = nlp.vocab.strings[match_id] if isinstance(match_id, int) else match_id
        if name not in seen:
            seen.add(name)
            tags.append(name)
    return tags


def load_and_tag(paths: list[Path]) -> pd.DataFrame:
    frames = []
    for path in paths:
        if not path.exists():
            print(f"  [skip] {path.name} not found")
            continue
        df = pd.read_parquet(path)
        raw = len(df)

        # Exclude vocab items (ednoda-specific)
        if "node_type" in df.columns:
            df = df[df["node_type"] != "vocab"].reset_index(drop=True)

        print(f"  {path.name}: {raw:,} rows → {len(df):,} after vocab exclusion")

        print(f"    Running grammar matching...")
        tags_list = [
            _get_grammar_tags(str(row["text"]))
            for _, row in tqdm(df.iterrows(), total=len(df), leave=False)
        ]
        df = df.copy()
        df["grammar_tags"] = tags_list

        before = len(df)
        df = df[df["grammar_tags"].map(len) > 0].reset_index(drop=True)
        print(
            f"    Grammar-tagged: {len(df):,} / {before:,} ({len(df)/before*100:.1f}%)"
        )

        frames.append(df)

    return pd.concat(frames, ignore_index=True)


def build_embeddings(df: pd.DataFrame, batch_size: int) -> np.ndarray:
    model = SentenceTransformer(MODEL_NAME)
    texts = df["text"].tolist()
    print(f"\nEncoding {len(texts):,} sentences with {MODEL_NAME}...")
    embeddings = model.encode(
        texts,
        batch_size=batch_size,
        show_progress_bar=True,
        convert_to_numpy=True,
        normalize_embeddings=True,
    )
    return embeddings


def main(batch_size: int) -> None:
    print("=== Loading and tagging sentences ===")
    df = load_and_tag(SOURCES)
    print(f"\nTotal tagged sentences: {len(df):,}")

    embeddings = build_embeddings(df, batch_size)

    df["embedding"] = [emb.tolist() for emb in embeddings]

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(OUTPUT, index=False)
    print(f"\nSaved: {OUTPUT}")
    print(f"Shape: {df.shape}")
    print(f"Columns: {df.columns.tolist()}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Build MiniLM embeddings for grammar-tagged ESL sentences"
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=128,
        help="Encoding batch size (default: 128)",
    )
    args = parser.parse_args()
    main(batch_size=args.batch_size)
