"""Source-specific ingestion logic."""
from __future__ import annotations

import json
import math
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import re

try:
    import spacy
except ImportError:
    spacy = None  # type: ignore[assignment]

try:
    import fitz
except ImportError:
    fitz = None  # type: ignore[assignment]

from .io_utils import TABULAR_SUFFIXES, ensure_columns, read_tabular
from .normalize import cefr_to_numeric, normalize_cefr, normalize_text
from .schemas import GRAMMAR_REFERENCE_COLUMNS, SENTENCES_COLUMNS, TextbookMetadata, VOCABULARY_REFERENCE_COLUMNS
from .sources import CEFRJ_C1C2_FILE, CEFRJ_GRAMMAR_FILE, CEFRJ_VOCAB_FILE, discover_icle_files, discover_celva_files

TEXT_COLUMN_CANDIDATES = ["sentence", "text", "content", "example", "utterance"]
CEFR_COLUMN_CANDIDATES = ["cefr", "level", "difficulty", "cefr_level", "cecrl"]


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _choose_column(columns: list[str], candidates: list[str]) -> str | None:
    lowered = {c.lower(): c for c in columns}
    for key in lowered:
        for cand in candidates:
            if cand in key:
                return lowered[key]
    return None


def _infer_split(filename: str) -> str | None:
    f = filename.lower()
    if "train" in f:
        return "train"
    if "valid" in f or "dev" in f:
        return "validation"
    if "test" in f:
        return "test"
    return None


def _numeric_level_to_cefr(value: object) -> str | None:
    try:
        numeric = int(float(value))
    except (TypeError, ValueError):
        return None
    mapping = {1.0: "A1", 2.0: "A2", 2.5: "A2+", 3.0: "B1", 3.5: "B1+", 4.0: "B2", 4.5: "B2+", 5.0: "C1", 6.0: "C2"}
    return mapping.get(numeric)


def _cefr_sp_headerless_frame(path: Path) -> pd.DataFrame | None:
    if path.suffix.lower() not in {".txt", ".tsv"}:
        return None
    try:
        df = pd.read_csv(path, sep="\t", header=None)
    except Exception:
        return None
    if df.shape[1] < 3:
        return None
    return df.iloc[:, :3].rename(columns={0: "sentence", 1: "label_a", 2: "label_b"})


def _resolve_cefr_sp_label(record: pd.Series) -> tuple[str | None, dict[str, int | None]]:
    label_a = _numeric_level_to_cefr(record.get("label_a"))
    label_b = _numeric_level_to_cefr(record.get("label_b"))
    numeric_a = cefr_to_numeric(label_a)
    numeric_b = cefr_to_numeric(label_b)

    if numeric_a is not None and numeric_b is not None:
        resolved_numeric = math.floor(((numeric_a + numeric_b) / 2) + 0.5)
        resolved = _numeric_level_to_cefr(resolved_numeric)
    else:
        resolved = label_a or label_b

    return resolved, {
        "label_a_numeric": numeric_a,
        "label_b_numeric": numeric_b,
        "resolved_numeric": cefr_to_numeric(resolved),
    }


def ingest_cefr_sp(raw_dir: Path) -> pd.DataFrame:
    if not raw_dir.exists():
        print(f"[WARN] CEFR-SP raw directory not found: {raw_dir}")
        return ensure_columns(pd.DataFrame(), SENTENCES_COLUMNS)

    rows: list[dict] = []
    scanned_files: list[str] = []
    skipped_files: list[dict[str, str]] = []
    ts = _utc_now()
    tabular_files = [
        path for path in raw_dir.rglob("*") if path.is_file() and path.suffix.lower() in TABULAR_SUFFIXES
    ]
    if not tabular_files:
        print(f"[WARN] No tabular CEFR-SP files found under {raw_dir}")
        return ensure_columns(pd.DataFrame(), SENTENCES_COLUMNS)

    for path in tabular_files:
        scanned_files.append(str(path.relative_to(raw_dir)))
        try:
            df = read_tabular(path)
        except Exception as exc:
            skipped_files.append({"file": str(path.relative_to(raw_dir)), "reason": f"read_error: {exc}"})
            print(f"[WARN] Skipping CEFR-SP file {path}: read error")
            continue
        if df.empty:
            skipped_files.append({"file": str(path.relative_to(raw_dir)), "reason": "empty_table"})
            continue
        text_col = _choose_column(list(df.columns), TEXT_COLUMN_CANDIDATES)
        cefr_col = _choose_column(list(df.columns), CEFR_COLUMN_CANDIDATES)
        cefr_sp_headerless = None
        if not text_col:
            cefr_sp_headerless = _cefr_sp_headerless_frame(path)
            if cefr_sp_headerless is not None:
                df = cefr_sp_headerless
                text_col = "sentence"
        if not text_col:
            skipped_files.append({"file": str(path.relative_to(raw_dir)), "reason": "no_text_column_detected"})
            print(f"[WARN] Skipping CEFR-SP file {path}: no text-like column detected")
            continue
        split = _infer_split(path.name)
        for idx, record in df.iterrows():
            text_raw = record.get(text_col)
            text_norm = normalize_text(text_raw)
            if not text_norm:
                continue
            metadata = {
                "relative_file": str(path.relative_to(raw_dir)),
                "scanned_files": scanned_files,
                "skipped_files": skipped_files,
            }
            if cefr_sp_headerless is not None:
                cefr, label_metadata = _resolve_cefr_sp_label(record)
                metadata.update(label_metadata)
            else:
                cefr = normalize_cefr(record.get(cefr_col)) if cefr_col else None
            rows.append(
                {
                    "record_id": f"cefr_sp::{path.stem}::{idx}",
                    "source_dataset": "cefr_sp",
                    "source_subdataset": path.name,
                    "source_record_id": str(idx),
                    "text": str(text_raw),
                    "text_normalized": text_norm,
                    "lang": "en",
                    "granularity": "sentence",
                    "cefr_level": cefr,
                    "cefr_numeric": cefr_to_numeric(cefr),
                    "difficulty_source": "gold",
                    "topic_hint": pd.NA,
                    "grammar_hint": pd.NA,
                    "grade_hint": pd.NA,
                    "region_hint": pd.NA,
                    "node_type": pd.NA,
                    "license_label": "Unknown (verify upstream)",
                    "license_url": pd.NA,
                    "is_publicly_redistributable": False,
                    "split": split,
                    "metadata_json": json.dumps(metadata),
                    "created_at_utc": ts,
                }
            )
    return ensure_columns(pd.DataFrame(rows), SENTENCES_COLUMNS)

def ingest_ace_cefr(raw_dir: Path) -> pd.DataFrame:
    raw_csv = raw_dir / "ace_cefr_labeled.csv"
    if not raw_csv.exists():
        print(f"[WARN] Ace-CEFR raw file not found: {raw_csv}")
        return ensure_columns(pd.DataFrame(), SENTENCES_COLUMNS)

    df = pd.read_csv(raw_csv)
    rows: list[dict] = []
    ts = _utc_now()

    for idx, record in df.iterrows():
        cefr_numeric = record.get("label")
        text_raw = record.get("text")
        text_norm = normalize_text(text_raw)
        
        if not text_norm:
            continue
            
        rows.append(
            {
                "record_id": f"ace_cefr::{idx}",
                "source_dataset": "ace_cefr",
                "source_subdataset": raw_csv.name,
                "source_record_id": str(idx),
                "text": str(text_raw),
                "text_normalized": text_norm,
                "lang": "en",
                "granularity": "sentence",
                "cefr_level": _numeric_level_to_cefr(cefr_numeric),
                "cefr_numeric": cefr_numeric,
                "difficulty_source": "gold",
                "topic_hint": pd.NA,
                "grammar_hint": pd.NA,
                "grade_hint": pd.NA,
                "region_hint": pd.NA,
                "node_type": pd.NA,
                "license_label": "cc0-1.0",
                "license_url": "https://creativecommons.org/publicdomain/zero/1.0/deed.en",
                "is_publicly_redistributable": True,
                "metadata_json": json.dumps({"raw_label": cefr_numeric}),
                "created_at_utc": ts,
            }
        )
        
    return ensure_columns(pd.DataFrame(rows), SENTENCES_COLUMNS)

def ingest_cefr_level(raw_dir: Path) -> pd.DataFrame:
    files = sorted(raw_dir.glob("*.csv")) if raw_dir.exists() else []
    if not files:
        print(f"[WARN] CEFR-level raw directory not found or empty: {raw_dir}")
        return ensure_columns(pd.DataFrame(), SENTENCES_COLUMNS)
    rows: list[dict] = []
    ts = _utc_now()
    for path in files:
        df = pd.read_csv(path)
        split = _infer_split(path.name)
        for idx, record in df.iterrows():
            text_raw = record.get("text")
            text_norm = normalize_text(text_raw)
            if not text_norm:
                continue
            cefr = normalize_cefr(record.get("label"))
            rows.append(
                {
                    "record_id": f"cefr_level::{path.stem}::{idx}",
                    "source_dataset": "cefr_level",
                    "source_subdataset": path.name,
                    "source_record_id": str(idx),
                    "text": str(text_raw),
                    "text_normalized": text_norm,
                    "lang": "en",
                    "granularity": "sentence",
                    "cefr_level": cefr,
                    "cefr_numeric": cefr_to_numeric(cefr),
                    "difficulty_source": "gold",
                    "topic_hint": pd.NA,
                    "grammar_hint": pd.NA,
                    "grade_hint": pd.NA,
                    "region_hint": pd.NA,
                    "node_type": pd.NA,
                    "license_label": "CC0: Public Domain",
                    "license_url": "https://creativecommons.org/publicdomain/zero/1.0/",
                    "is_publicly_redistributable": True,
                    "split": split,
                    "metadata_json": json.dumps(
                        {
                            "label_original": record.get("label_original"),
                            "change_reason": record.get("change_reason"),
                        }
                    ),
                    "created_at_utc": ts,
                }
            )
    return ensure_columns(pd.DataFrame(rows), SENTENCES_COLUMNS)

def ingest_icle(raw_dir: Path) -> pd.DataFrame:    
    data_files = discover_icle_files(raw_dir)
    if not data_files:
        print(f"[WARN] ICLE raw directory empty or not found: {raw_dir}")
        return ensure_columns(pd.DataFrame(), SENTENCES_COLUMNS)
        
    df_list = []
    for path in data_files:
        df_list.append(pd.read_json(path))
        
    df = pd.concat(df_list, ignore_index=True)

    if spacy is None:
        print("[WARN] ingest_icle: spacy not installed — pip install spacy")
        return ensure_columns(pd.DataFrame(), SENTENCES_COLUMNS)
    nlp = spacy.load("en_core_web_sm", disable=["ner", "tagger", "lemmatizer"])
      
    rows: list[dict] = []
    ts = _utc_now()
    for idx, row in df.iterrows():
        text = str(row.get("text", row.get("document", "")))
        if not text:
            continue
        
        # remove title sentence
        text = re.sub(r'^Title:.*?(?:\n\s*\n|\r\n\s*\r\n)', '', text, flags=re.IGNORECASE | re.DOTALL)

        raw_cefr = row.get("cefr_level")
        cefr = normalize_cefr(raw_cefr)
        
        # Split document into sentences
        doc = nlp(text)
        for sent_idx, sent in enumerate(doc.sents):
            sent_text = sent.text.strip()
            if not sent_text:
                continue
                
            rows.append({
                "record_id": f"icle::{row.get('title')}::sent_{sent_idx}",
                "source_record_id": f"doc_{idx}",
                "source_dataset": "icle500_en",
                "source_subdataset": path.name,
                "text": sent_text,
                "text_normalized": normalize_text(sent_text),
                "cefr_level": cefr,
                "cefr_numeric": cefr_to_numeric(cefr),
                "license_label": "cc0-1.0",
                "license_url": "https://creativecommons.org/publicdomain/zero/1.0/deed.en",
                "lang": "en",
                "granularity": "sentence",
                "difficulty_source": "gold",
                "topic_hint": pd.NA,
                "grammar_hint": pd.NA,
                "grade_hint": pd.NA,
                "region_hint": pd.NA,
                "node_type": pd.NA,
                "is_publicly_redistributable": True,
                "metadata_json": json.dumps({"raw_label": cefr, "doc_sent_idx": f"{row.get('title')}::sent_{sent_idx}"}),
                "created_at_utc": ts,
            })
            
    return ensure_columns(pd.DataFrame(rows), SENTENCES_COLUMNS)

def ingest_celva(raw_dir: Path) -> pd.DataFrame:
    files = discover_celva_files(raw_dir)
    if not files:
        print(f"[WARN] CELVA raw directory empty or not found: {raw_dir}")
        return ensure_columns(pd.DataFrame(), SENTENCES_COLUMNS)
        
    if spacy is None:
        print("[WARN] ingest_celva: spacy not installed — pip install spacy")
        return ensure_columns(pd.DataFrame(), SENTENCES_COLUMNS)
    nlp = spacy.load("en_core_web_sm", disable=["ner", "tagger", "lemmatizer"])
      
    rows: list[dict] = []
    ts = _utc_now()
    for path in files:
        df = pd.read_csv(path)
        lowered_cols = {c.lower(): c for c in df.columns}
        
        text_col = lowered_cols.get("texte_etudiant")
        cefr_col = lowered_cols.get("note_dialang_ecrit") or _choose_column(list(df.columns), CEFR_COLUMN_CANDIDATES)        
        id_col = lowered_cols.get("pseudo")
        topic_col = lowered_cols.get("domaine de specialite")
        
        if not text_col:
            print(f"[WARN] ingest_celva: no text column found in {path.name}")
            continue
            
        for idx, row in df.iterrows():
            text = str(row.get(text_col, ""))
            if not text or text.lower() == "nan":
                continue

            # prioritise Note_dialang_ecrit but use CECRL otherwise    
            raw_cefr = row.get(lowered_cols.get("note_dialang_ecrit")) if lowered_cols.get("note_dialang_ecrit") else None
            if pd.isna(raw_cefr) or str(raw_cefr).strip() == "":
                raw_cefr = row.get(lowered_cols.get("cecrl")) if lowered_cols.get("cecrl") else None
            
            cefr = normalize_cefr(raw_cefr)
            doc_id = str(row.get(id_col, idx)) if id_col else str(idx)
            topic = str(row.get(topic_col, pd.NA)) if topic_col and not pd.isna(row.get(topic_col)) else pd.NA
                        
            # Sentence splitting
            doc = nlp(text)
            for sent_idx, sent in enumerate(doc.sents):
                sent_text = sent.text.strip()
                if not sent_text:
                    continue
                    
                rows.append({
                    "record_id": f"celva::{doc_id}::sent_{sent_idx}",
                    "source_record_id": doc_id,
                    "source_dataset": "celva",
                    "source_subdataset": path.name,
                    "text": sent_text,
                    "text_normalized": normalize_text(sent_text),
                    "cefr_level": cefr,
                    "cefr_numeric": cefr_to_numeric(cefr),
                    "license_label": "CC-BY 4.0 / Etalab 2.0",
                    "license_url": "https://nakala.fr/10.34847/nkl.41d57kb0",
                    "lang": "en",
                    "granularity": "sentence",
                    "difficulty_source": "gold",
                    "topic_hint": topic,
                    "grammar_hint": pd.NA,
                    "grade_hint": pd.NA,
                    "region_hint": pd.NA,
                    "node_type": pd.NA,
                    "is_publicly_redistributable": True,
                    "metadata_json": json.dumps({"doc_sent_idx": f"{doc_id}::sent_{sent_idx}"}),
                    "created_at_utc": ts,
                })
                
    return ensure_columns(pd.DataFrame(rows), SENTENCES_COLUMNS)

def _normalize_vocab_record(record: pd.Series, idx: int, list_name: str, ts: str) -> dict:
    cefr = normalize_cefr(record.get("cefr") or record.get("level"))
    headword = normalize_text(record.get("headword") or record.get("word"))
    return {
        "record_id": f"cefrj_vocab::{list_name}::{idx}",
        "source_dataset": "cefrj",
        "source_record_id": str(idx),
        "headword": headword,
        "lemma": normalize_text(record.get("lemma") or headword),
        "surface_form": normalize_text(record.get("surface_form") or headword),
        "pos": normalize_text(record.get("pos")),
        "cefr_level": cefr,
        "cefr_numeric": cefr_to_numeric(cefr),
        "list_name": list_name,
        "license_label": "CEFR-J terms (verify)",
        "license_url": pd.NA,
        "metadata_json": json.dumps({"raw": {k: (None if pd.isna(v) else str(v)) for k, v in record.items()}}),
        "created_at_utc": ts,
    }


def ingest_cefrj_vocabulary(vocab_csv: Path, c1c2_csv: Path | None = None) -> pd.DataFrame:
    rows: list[dict] = []
    ts = _utc_now()
    files = [(vocab_csv, "cefrj_vocabulary_profile"), (c1c2_csv, "octanove_c1c2")]
    for path, list_name in files:
        if not path or not path.exists():
            if list_name == "cefrj_vocabulary_profile":
                print(f"[WARN] Required CEFR-J vocabulary file missing: {path}")
            continue
        df = pd.read_csv(path)
        normalized = {c.lower(): c for c in df.columns}

        vocab_col = normalized.get("headword") or normalized.get("word")
        pos_col = normalized.get("pos")
        cefr_col = normalized.get("cefr") or normalized.get("level")
        lemma_col = normalized.get("lemma")
        if vocab_col and pos_col and cefr_col:
            print(f"[INFO] Using explicit CEFR-J vocabulary mapping for {path.name}")
            for idx, record in df.iterrows():
                metadata = {
                    "core_inventory_1": record.get(normalized.get("coreinventory 1")),
                    "core_inventory_2": record.get(normalized.get("coreinventory 2")),
                    "threshold": record.get(normalized.get("threshold")),
                    "notes": record.get(normalized.get("notes")),
                }
                rows.append(
                    {
                        "record_id": f"cefrj_vocab::{list_name}::{idx}",
                        "source_dataset": "cefrj",
                        "source_record_id": str(idx),
                        "headword": normalize_text(record.get(vocab_col)),
                        "lemma": normalize_text(record.get(lemma_col) or record.get(vocab_col)),
                        "surface_form": normalize_text(record.get(vocab_col)),
                        "pos": normalize_text(record.get(pos_col)),
                        "cefr_level": normalize_cefr(record.get(cefr_col)),
                        "cefr_numeric": cefr_to_numeric(record.get(cefr_col)),
                        "list_name": list_name,
                        "license_label": "CEFR-J terms (verify)",
                        "license_url": pd.NA,
                        "metadata_json": json.dumps(
                            {"raw": {k: (None if pd.isna(v) else str(v)) for k, v in metadata.items() if v is not None}}
                        ),
                        "created_at_utc": ts,
                    }
                )
            continue

        print(f"[WARN] Falling back to heuristic CEFR-J vocabulary mapping for {path.name}")
        for idx, record in df.iterrows():
            rows.append(_normalize_vocab_record(record, idx, list_name, ts))
    return ensure_columns(pd.DataFrame(rows), VOCABULARY_REFERENCE_COLUMNS)


def ingest_cefrj_grammar(grammar_csv: Path) -> pd.DataFrame:
    if not grammar_csv.exists():
        print(f"[WARN] Required CEFR-J grammar file missing: {grammar_csv}")
        return ensure_columns(pd.DataFrame(), GRAMMAR_REFERENCE_COLUMNS)
    ts = _utc_now()
    rows: list[dict] = []
    df = pd.read_csv(grammar_csv)

    normalized = {c.lower(): c for c in df.columns}
    explicit_cols = {"id", "shorthand code", "grammatical item", "sentence type", "cefr-j level"}
    legacy_cols = {"category", "level", "pattern"}
    if explicit_cols.issubset(normalized):
        print(f"[INFO] Using explicit CEFR-J grammar mapping for {grammar_csv.name}")
        for idx, record in df.iterrows():
            cefr = normalize_cefr(record.get(normalized["cefr-j level"]) or record.get(normalized.get("freq*disp")))
            tags = [
                normalize_text(record.get(normalized.get("shorthand code"))),
                normalize_text(record.get(normalized.get("sentence type"))),
            ]
            tags = [tag for tag in tags if tag]
            examples = [normalize_text(record.get(normalized.get("grammatical item")))]
            examples = [example for example in examples if example]
            metadata = {
                "cefr_j_level_raw": record.get(normalized.get("cefr-j level")),
                "freq_disp": record.get(normalized.get("freq*disp")),
                "core_inventory": record.get(normalized.get("core inventory")),
                "egp": record.get(normalized.get("egp")),
                "gselo": record.get(normalized.get("gselo")),
                "notes": record.get(normalized.get("notes")),
                "shorthand_code": record.get(normalized.get("shorthand code")),
            }
            rows.append(
                {
                    "record_id": f"cefrj_grammar::{idx}",
                    "source_dataset": "cefrj",
                    "source_record_id": str(record.get(normalized["id"])),
                    "grammar_item": normalize_text(record.get(normalized["grammatical item"])),
                    "grammar_description": normalize_text(record.get(normalized.get("sentence type"))),
                    "cefr_level": cefr,
                    "cefr_numeric": cefr_to_numeric(cefr),
                    "framework": "CEFR-J",
                    "tags_json": json.dumps(tags),
                    "examples_json": json.dumps(examples),
                    "license_label": "CEFR-J terms (verify)",
                    "license_url": pd.NA,
                    "metadata_json": json.dumps(
                        {"raw": {k: (None if pd.isna(v) else str(v)) for k, v in metadata.items() if v is not None}},
                        ensure_ascii=False,
                    ),
                    "created_at_utc": ts,
                }
            )
        return ensure_columns(pd.DataFrame(rows), GRAMMAR_REFERENCE_COLUMNS)

    if legacy_cols.issubset(normalized):
        print(f"[INFO] Using explicit CEFR-J grammar mapping for legacy-format {grammar_csv.name}")
        for idx, record in df.iterrows():
            cefr = normalize_cefr(record.get(normalized["level"]))
            tags = [normalize_text(record.get(normalized["category"]))]
            tags = [tag for tag in tags if tag]
            examples = [normalize_text(record.get(normalized.get("example")))]
            examples = [example for example in examples if example]
            metadata = {
                "category": record.get(normalized.get("category")),
                "description": record.get(normalized.get("description")),
            }
            rows.append(
                {
                    "record_id": f"cefrj_grammar::{idx}",
                    "source_dataset": "cefrj",
                    "source_record_id": str(idx),
                    "grammar_item": normalize_text(record.get(normalized["pattern"])),
                    "grammar_description": normalize_text(record.get(normalized.get("description"))),
                    "cefr_level": cefr,
                    "cefr_numeric": cefr_to_numeric(cefr),
                    "framework": "CEFR-J",
                    "tags_json": json.dumps(tags),
                    "examples_json": json.dumps(examples),
                    "license_label": "CEFR-J terms (verify)",
                    "license_url": pd.NA,
                    "metadata_json": json.dumps({"raw": {k: (None if pd.isna(v) else str(v)) for k, v in metadata.items() if v is not None}}),
                    "created_at_utc": ts,
                }
            )
        return ensure_columns(pd.DataFrame(rows), GRAMMAR_REFERENCE_COLUMNS)

    print(f"[WARN] Falling back to heuristic CEFR-J grammar mapping for {grammar_csv.name}")
    for idx, record in df.iterrows():
        cefr = normalize_cefr(record.get("cefr") or record.get("level"))
        grammar_item = normalize_text(record.get("grammar_item") or record.get("category") or record.get("pattern"))
        grammar_description = normalize_text(record.get("grammar_description") or record.get("description"))
        rows.append(
            {
                "record_id": f"cefrj_grammar::{idx}",
                "source_dataset": "cefrj",
                "source_record_id": str(idx),
                "grammar_item": grammar_item,
                "grammar_description": grammar_description,
                "cefr_level": cefr,
                "cefr_numeric": cefr_to_numeric(cefr),
                "framework": "CEFR-J",
                "tags_json": json.dumps(record.get("tags", [] if pd.isna(record.get("tags")) else [str(record.get("tags"))])),
                "examples_json": json.dumps(record.get("example", [] if pd.isna(record.get("example")) else [str(record.get("example"))])),
                "license_label": "CEFR-J terms (verify)",
                "license_url": pd.NA,
                "metadata_json": json.dumps({"raw": {k: (None if pd.isna(v) else str(v)) for k, v in record.items()}}),
                "created_at_utc": ts,
            }
        )
    return ensure_columns(pd.DataFrame(rows), GRAMMAR_REFERENCE_COLUMNS)


def ingest_ednoda_snapshot(snapshot_dir: Path) -> pd.DataFrame:
    if not snapshot_dir.exists():
        print(f"[WARN] Ednoda snapshot directory not found (optional): {snapshot_dir}")
        return ensure_columns(pd.DataFrame(), SENTENCES_COLUMNS)
    files = sorted(snapshot_dir.glob("*.csv"))
    if not files:
        print(f"[WARN] No Ednoda snapshot CSV found (optional): {snapshot_dir}")
        return ensure_columns(pd.DataFrame(), SENTENCES_COLUMNS)
    ts = _utc_now()
    rows: list[dict] = []
    df = pd.read_csv(files[0])
    text_col = _choose_column(list(df.columns), TEXT_COLUMN_CANDIDATES) or "text"
    cefr_col = _choose_column(list(df.columns), CEFR_COLUMN_CANDIDATES)
    lowered = {c.lower(): c for c in df.columns}
    education_node_id_col = lowered.get("education_node_id") or lowered.get("node_id") or lowered.get("id")
    textbook_col = lowered.get("textbook") or lowered.get("textbook_name")
    unit_col = lowered.get("unit") or lowered.get("unit_name") or lowered.get("textbook_unit")
    region_col = lowered.get("region") or lowered.get("region_hint")
    grade_col = lowered.get("grades") or lowered.get("grade") or lowered.get("grade_hint")
    topic_col = lowered.get("topic_hint") or lowered.get("topic")
    grammar_col = lowered.get("grammar_hint")
    analysis_col = lowered.get("analysis_json") or lowered.get("analysis")
    lang_col = lowered.get("lang")
    split_col = lowered.get("split")
    license_label_col = lowered.get("license_label")
    license_url_col = lowered.get("license_url")
    redistributable_col = lowered.get("is_publicly_redistributable")
    for idx, record in df.iterrows():
        text_raw = record.get(text_col)
        text_norm = normalize_text(text_raw)
        if not text_norm:
            continue
        cefr = normalize_cefr(record.get(cefr_col)) if cefr_col else None
        node_type = normalize_text(record.get("node_type")) or pd.NA
        metadata = {k: (None if pd.isna(v) else str(v)) for k, v in record.items()}
        rows.append(
            {
                "record_id": f"ednoda_snapshot::{record.get(education_node_id_col) if education_node_id_col else idx}",
                "source_dataset": "ednoda_snapshot",
                "source_subdataset": files[0].name,
                "source_record_id": str(record.get(education_node_id_col) if education_node_id_col else idx),
                "text": str(text_raw),
                "text_normalized": text_norm,
                "lang": normalize_text(record.get(lang_col) or "en"),
                "granularity": normalize_text(record.get("granularity") or node_type or "sentence"),
                "cefr_level": cefr,
                "cefr_numeric": cefr_to_numeric(cefr),
                "difficulty_source": normalize_text(record.get("difficulty_source") or "unknown"),
                "topic_hint": record.get(topic_col, pd.NA) if topic_col else pd.NA,
                "grammar_hint": record.get(grammar_col, pd.NA) if grammar_col else pd.NA,
                "grade_hint": record.get(grade_col, pd.NA) if grade_col else pd.NA,
                "region_hint": record.get(region_col, pd.NA) if region_col else pd.NA,
                "node_type": node_type,
                "license_label": normalize_text(record.get(license_label_col) or "Internal/Private"),
                "license_url": record.get(license_url_col, pd.NA) if license_url_col else pd.NA,
                "is_publicly_redistributable": bool(record.get(redistributable_col, False)) if redistributable_col else False,
                "split": normalize_text(record.get(split_col)) or _infer_split(files[0].name),
                "analysis_json": record.get(analysis_col, pd.NA) if analysis_col else pd.NA,
                "metadata_json": json.dumps(
                    {
                        "raw": metadata,
                        "textbook": record.get(textbook_col, None) if textbook_col else None,
                        "unit": record.get(unit_col, None) if unit_col else None,
                    },
                    ensure_ascii=False,
                ),
                "created_at_utc": ts,
            }
        )
    return ensure_columns(pd.DataFrame(rows), SENTENCES_COLUMNS)


class PDFTextExtractor:
    """Extracts raw text from a textbook PDF using PyMuPDF.

    publisher_config is a plain dict with at minimum a 'front_matter_pages'
    key whose value is a 1-indexed (start, end) inclusive tuple.
    """

    def __init__(self, pdf_path: str, publisher_config: dict) -> None:
        """Open the PDF document and store the publisher configuration."""
        self._pdf_path = pdf_path
        self._publisher_config = publisher_config
        self._doc = None
        if fitz is None:
            print("[WARN] PDFTextExtractor: PyMuPDF is not installed — pip install pymupdf")
            return
        try:
            self._doc = fitz.open(pdf_path)
        except Exception as exc:
            print(f"[WARN] PDFTextExtractor: could not open {pdf_path} — {exc}")

    def extract_front_matter(self) -> str:
        """Return concatenated text from the publisher-defined front-matter page range.

        Page numbers in publisher_config are 1-indexed and the range is inclusive.
        Falls back to OCR via pytesseract if the extracted text has fewer than 50 words.
        Returns an empty string if the document could not be opened.
        """
        if self._doc is None:
            return ""
        start, end = self._publisher_config.get("front_matter_pages", (1, 30))
        parts: list[str] = []
        for page_idx in range(max(0, start - 1), min(end, len(self._doc))):
            try:
                parts.append(self._doc[page_idx].get_text())
            except Exception as exc:
                print(f"[WARN] PDFTextExtractor: error reading page {page_idx + 1} of {self._pdf_path} — {exc}")
        text = "\n".join(parts)
        if self._text_is_usable(text):
            return text
        return self._ocr_front_matter(start, end)

    @staticmethod
    def _text_is_usable(text: str) -> bool:
        """Return True when the text contains more than 50 whitespace-delimited words."""
        return len(text.split()) > 50

    def _ocr_front_matter(self, start: int, end: int) -> str:
        """Attempt pytesseract OCR on the front-matter page range.

        Returns OCR text, or an empty string if pytesseract is not installed or
        every page fails. Never raises.
        """
        print(f"[WARN] PDFTextExtractor: text not usable — attempting OCR fallback for {self._pdf_path}")
        try:
            import pytesseract as _pytesseract
            from PIL import Image as _PIL_Image
        except ImportError:
            print("[WARN] PDFTextExtractor: pytesseract not installed — returning empty string (brew install tesseract && pip install pytesseract)")
            return ""
        lang = self._publisher_config.get("lang", "eng")
        parts: list[str] = []
        for page_idx in range(max(0, start - 1), min(end, len(self._doc))):
            try:
                pix = self._doc[page_idx].get_pixmap(matrix=fitz.Matrix(2, 2))
                img = _PIL_Image.frombytes("RGB", [pix.width, pix.height], pix.samples)
                parts.append(_pytesseract.image_to_string(img, lang=lang))
            except Exception as exc:
                print(f"[WARN] PDFTextExtractor: OCR failed on page {page_idx + 1} of {self._pdf_path} — {exc}")
        return "\n".join(parts)

    def extract_toc(self) -> list[dict]:
        """Return level-1 TOC entries from the PDF's embedded outline.

        Uses fitz doc.get_toc() which returns [[level, title, page], ...].
        Only level-1 entries (top-level chapters) are included; sub-sections
        are ignored.  Returns an empty list when the PDF has no outline or
        the document could not be opened.
        """
        if self._doc is None:
            return []
        try:
            toc = self._doc.get_toc()
        except Exception as exc:
            print(f"[WARN] PDFTextExtractor: get_toc() failed for {self._pdf_path} — {exc}")
            return []
        result: list[dict] = []
        for i, (level, title, page) in enumerate(entry for entry in toc if entry[0] == 1):
            result.append({"unit_number": i + 1, "title": title, "starting_page": page})
        return result

    def extract_full_text(self) -> str:
        """Return concatenated text from every page of the PDF.

        Returns an empty string if the document could not be opened.
        """
        if self._doc is None:
            return ""
        parts: list[str] = []
        for page_idx in range(len(self._doc)):
            try:
                parts.append(self._doc[page_idx].get_text())
            except Exception as exc:
                print(f"[WARN] PDFTextExtractor: error reading page {page_idx + 1} of {self._pdf_path} — {exc}")
        return "\n".join(parts)


class PDFImageExtractor:
    """Renders and saves the textbook cover image (page 1) at 2× zoom.

    output_dir must be the covers directory (e.g. 'assets/covers').  Stored paths
    are always relative to comply with the project convention.
    """

    def __init__(self, pdf_path: str, textbook_id: str, output_dir: str) -> None:
        """Open the PDF document and configure the output destination."""
        self._pdf_path = pdf_path
        self._textbook_id = textbook_id
        self._output_dir = Path(output_dir)
        self._doc = None
        if fitz is None:
            print("[WARN] PDFImageExtractor: PyMuPDF is not installed — pip install pymupdf")
            return
        try:
            self._doc = fitz.open(pdf_path)
        except Exception as exc:
            print(f"[WARN] PDFImageExtractor: could not open {pdf_path} — {exc}")

    def extract_cover(self) -> str | None:
        """Render page 1 at 2× zoom, save as JPEG, and return the relative path.

        Returns None on any failure without raising.
        """
        if self._doc is None:
            return None
        try:
            self._output_dir.mkdir(parents=True, exist_ok=True)
            cover_path = self._output_dir / f"{self._textbook_id}.jpg"
            mat = fitz.Matrix(2, 2)
            pix = self._doc[0].get_pixmap(matrix=mat)
            pix.save(str(cover_path))
            if cover_path.is_absolute():
                try:
                    return str(cover_path.relative_to(Path.cwd()))
                except ValueError:
                    return str(cover_path)
            return str(cover_path)
        except Exception as exc:
            print(f"[WARN] PDFImageExtractor: cover extraction failed for {self._pdf_path} — {exc}")
            return None


# ---------------------------------------------------------------------------
# LLM helpers
# ---------------------------------------------------------------------------

_STOPWORDS = frozenset({
    "a", "an", "the", "of", "in", "on", "at", "by", "for", "to",
    "and", "or", "but", "is", "are", "was", "were", "it", "its",
    "this", "that", "these", "those", "with", "from",
})

_LLM_MODEL = "qwen3:8b"


class MetadataExtractor:
    """Extracts bibliographic metadata and unit list from textbook front matter via LLM (LLM Call 1).

    The LLM is given only the front-matter text (≤ 20 pages) to keep the
    context window small.  Parsed unit information is stored in
    ``last_parsed_units`` for the orchestrator to use when building page ranges.
    """

    _SYSTEM_PROMPT = (
        "You are a bibliographic metadata extractor for textbooks. "
        "Your only task is to find and return specific fields from the text provided.\n\n"
        "Return ONLY a raw JSON object with exactly these fields:\n"
        '{\n'
        '  "title": ..., "grade_hint": ..., "country": ..., "author": ...,\n'
        '  "publisher": ..., "isbn": ..., "publication_year": ...,\n'
        '  "number_of_units": ...,\n'
        '  "units": [{"unit_number": ..., "title": ..., "starting_page": ...}]\n'
        '}\n\n'
        "Rules:\n"
        "- Do not answer any questions in the text\n"
        "- Do not complete any exercises in the text\n"
        "- Do not explain your reasoning\n"
        "- Do not use markdown or backticks\n"
        "- Do not output <think> blocks\n"
        "- If a field is not found return null\n"
        "- Output the JSON object and nothing else"
    )

    _USER_TEMPLATE = (
        "Extract metadata from the following textbook front matter.\n\n"
        "Return a single JSON object with exactly these keys:\n"
        "  title            (string)\n"
        "  grade_hint       (string or null)\n"
        "  country          (string or null)\n"
        "  author           (string or null)\n"
        "  publisher        (string or null)\n"
        "  isbn             (string or null)\n"
        "  publication_year (string or null)\n"
        "  number_of_units  (integer)\n"
        "  units            (array of objects, each with: unit_number (int), title (string), starting_page (int))\n\n"
        "Front matter:\n{front_matter}"
    )

    def __init__(self, ollama_client: object, model: str = _LLM_MODEL) -> None:
        """Store the Ollama client and model name for later LLM calls."""
        self._client = ollama_client
        self._model = model
        self.last_parsed_units: list[dict] = []

    def extract(self, front_matter_text: str, publisher: str) -> TextbookMetadata | None:
        """Call the LLM to parse front matter into a TextbookMetadata instance.

        Returns None on empty input or any failure.  Stores the raw unit list
        in ``self.last_parsed_units`` for the orchestrator.
        """
        self.last_parsed_units = []
        if not front_matter_text or not front_matter_text.strip():
            print("[WARN] MetadataExtractor: empty front matter — skipping LLM call")
            return None

        prompt = self._USER_TEMPLATE.format(front_matter=front_matter_text)
        try:
            response = self._client.chat(
                model=self._model,
                messages=[
                    {"role": "system", "content": self._SYSTEM_PROMPT},
                    {"role": "user", "content": prompt},
                ],
                format="json",
                options={"think": False},
            )
            raw = response.message.content.strip()
            raw = re.sub(r'<think>.*?</think>', '', raw, flags=re.DOTALL).strip()
        except Exception as exc:
            print(f"[ERROR] MetadataExtractor: LLM call failed — {exc}")
            return None

        try:
            parsed = json.loads(raw)
        except json.JSONDecodeError:
            # Last-resort: find the first {...} block in the response
            m = re.search(r'\{.*\}', raw, flags=re.DOTALL)
            if m:
                try:
                    parsed = json.loads(m.group())
                except json.JSONDecodeError as exc2:
                    print(f"[ERROR] MetadataExtractor: JSON parse failed — {exc2}\nRaw: {raw[:200]}")
                    return None
            else:
                print(f"[ERROR] MetadataExtractor: no JSON object found in response\nRaw: {raw[:200]}")
                return None

        self.last_parsed_units = parsed.get("units") or []

        try:
            return TextbookMetadata(
                title=str(parsed["title"]) if parsed.get("title") else None,
                grade_hint=parsed.get("grade_hint"),
                country=parsed.get("country"),
                author=parsed.get("author"),
                publisher=parsed.get("publisher") or publisher,
                isbn=parsed.get("isbn"),
                publication_year=str(parsed["publication_year"]) if parsed.get("publication_year") else None,
                number_of_units=int(parsed.get("number_of_units") or len(self.last_parsed_units) or 0),
                cover_image_path=None,
            )
        except Exception as exc:
            print(f"[ERROR] MetadataExtractor: TextbookMetadata construction failed — {exc}")
            return None


class UnitSummarizer:
    """Generates a short description for each textbook unit via LLM (LLM Call 2).

    Retrieves relevant chunks from ChromaDB and trims to ≤ 700 words of context
    before calling the LLM, so the prompt stays small regardless of PDF length.
    """

    _SYSTEM_PROMPT = (
        "You are an educational content summarizer. "
        "Output only raw JSON. No markdown. No backticks. No explanation. No preamble."
    )

    _USER_TEMPLATE = (
        "Write a one-sentence description of the following textbook unit.\n\n"
        "Unit title: {title}\n\n"
        "Sample content:\n{context}\n\n"
        'Return a JSON object with exactly one key: {{"description": "<sentence>"}}'
    )

    def __init__(self, ollama_client: object, chroma_collection: object, model: str = _LLM_MODEL) -> None:
        """Store the Ollama client, ChromaDB collection, and model name for context retrieval."""
        self._client = ollama_client
        self._collection = chroma_collection
        self._model = model

    @staticmethod
    def _is_vague(title: str) -> bool:
        """Return True when a title has fewer than 4 non-stopword words."""
        words = [w for w in title.lower().split() if w not in _STOPWORDS]
        return len(words) < 4

    @staticmethod
    def _trim_to_words(text: str, max_words: int = 700) -> str:
        """Truncate text to at most max_words whitespace-delimited words."""
        words = text.split()
        if len(words) <= max_words:
            return text
        return " ".join(words[:max_words])

    def summarize(self, unit_title: str, page_range: tuple[int, int]) -> str:
        """Return a one-sentence description for the unit, or '' on any failure.

        Primary retrieval uses a semantic query on the unit title.
        Falls back to a page-range filter when the title is too vague.
        Context is trimmed to 700 words before being sent to the LLM.
        """
        context = ""
        try:
            if self._is_vague(unit_title):
                start, end = page_range
                result = self._collection.get(
                    where={"$and": [{"page": {"$gte": start}}, {"page": {"$lte": end}}]},
                    limit=5,
                )
                docs: list[str] = result.get("documents") or []
            else:
                result = self._collection.query(query_texts=[unit_title], n_results=5)
                nested: list[list[str]] = result.get("documents") or [[]]
                docs = nested[0] if nested else []
            context = self._trim_to_words(" ".join(d for d in docs if d))
        except Exception as exc:
            print(f"[WARN] UnitSummarizer: context retrieval failed for '{unit_title}' — {exc}")

        if not context.strip():
            return ""

        prompt = self._USER_TEMPLATE.format(title=unit_title, context=context)
        try:
            response = self._client.chat(
                model=self._model,
                messages=[
                    {"role": "system", "content": self._SYSTEM_PROMPT},
                    {"role": "user", "content": prompt},
                ],
                format="json",
                options={"think": False},
            )
            raw = response.message.content.strip()
            raw = re.sub(r'<think>.*?</think>', '', raw, flags=re.DOTALL).strip()
        except Exception as exc:
            print(f"[ERROR] UnitSummarizer: LLM call failed for '{unit_title}' — {exc}")
            return ""

        try:
            parsed = json.loads(raw)
            return str(parsed.get("description") or "")
        except json.JSONDecodeError as exc:
            print(f"[ERROR] UnitSummarizer: JSON parse failed for '{unit_title}' — {exc}\nRaw: {raw[:200]}")
            return ""
