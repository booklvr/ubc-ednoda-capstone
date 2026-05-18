"""Validation checks for processed tables."""

from __future__ import annotations

import json
import re
from pathlib import Path

import pandas as pd
from pydantic import ValidationError

from .schemas import (
    ALLOWED_CEFR_LEVELS,
    GRAMMAR_REFERENCE_COLUMNS,
    LICENSES_COLUMNS,
    SENTENCES_COLUMNS,
    SOURCE_REGISTRY_COLUMNS,
    TextbookRecord,
    VOCABULARY_REFERENCE_COLUMNS,
)


_ISBN_RE = re.compile(r'^97[89][- ]?\d{10}$')
_YEAR_MIN = 1950
_YEAR_MAX = 2026


def validate_record(record: dict) -> list[str]:
    """Return a list of failure reason strings for a single record dict.

    Returns an empty list when the record passes all checks or is a skipped stub.
    Checks (in order):
      - stub detection (status == "skipped") → always passes
      - title missing or fewer than 3 words
      - publication_year outside 1950–2026
      - isbn present but not matching ^97[89][- ]?\\d{10}$
      - units list empty
      - all TOC entries were filtered as front/back matter
      - any unit title is fewer than 2 chars or purely numeric
    """
    if record.get("status") == "skipped":
        return []

    failures: list[str] = []
    metadata = record.get("metadata") or {}
    units = record.get("units") or []

    title = metadata.get("title")
    if not title or len(str(title).split()) < 3:
        failures.append("title missing or too short")

    year_raw = metadata.get("publication_year")
    if year_raw is not None:
        try:
            year = int(str(year_raw).strip())
            if year < _YEAR_MIN or year > _YEAR_MAX:
                failures.append("implausible publication year")
        except ValueError:
            failures.append("implausible publication year")

    isbn = metadata.get("isbn")
    if isbn is not None and not _ISBN_RE.match(str(isbn).strip()):
        failures.append("isbn format invalid")

    front_matter = metadata.get("front_matter") or []
    back_matter = metadata.get("back_matter") or []
    if not units:
        if front_matter or back_matter:
            failures.append("all TOC entries filtered as front/back matter")
        failures.append("no units extracted")
    else:
        if any(
            len(str(u.get("title", "")).strip()) < 2 or str(u.get("title", "")).strip().isdigit()
            for u in units
        ):
            failures.append("suspicious unit title")

    return failures


def validate_table(df: pd.DataFrame, key_cols: list[str], name: str) -> dict:
    report = {
        "table": name,
        "row_count": int(len(df)),
        "null_counts": df.isna().sum().to_dict(),
        "duplicate_count_on_key": int(df.duplicated(subset=key_cols).sum()) if key_cols else 0,
    }
    if "cefr_level" in df.columns:
        values = df["cefr_level"].dropna().astype(str)
        invalid = sorted(v for v in values.unique() if v not in ALLOWED_CEFR_LEVELS)
        report["cefr_distribution"] = df["cefr_level"].value_counts(dropna=False).to_dict()
        report["invalid_cefr_levels"] = invalid
    if name == "sentences" and not df.empty:
        report["duplicate_record_id"] = int(df.duplicated(subset=["record_id"]).sum())
        report["duplicate_text_cefr"] = int(df.duplicated(subset=["text_normalized", "cefr_level"]).sum())
    return report


def schema_check(df: pd.DataFrame, expected_cols: list[str]) -> dict:
    actual = list(df.columns)
    return {
        "expected": expected_cols,
        "actual": actual,
        "missing": [c for c in expected_cols if c not in actual],
        "extra": [c for c in actual if c not in expected_cols],
        "order_matches": actual == expected_cols,
    }


def read_processed_tables(processed_dir: Path) -> dict[str, pd.DataFrame]:
    names = ["sentences", "vocabulary_reference", "grammar_reference", "source_registry", "licenses"]
    output = {}
    for name in names:
        path = processed_dir / f"{name}.parquet"
        output[name] = pd.read_parquet(path) if path.exists() else pd.DataFrame()
    return output


def expected_schema_map() -> dict[str, list[str]]:
    return {
        "sentences": SENTENCES_COLUMNS,
        "vocabulary_reference": VOCABULARY_REFERENCE_COLUMNS,
        "grammar_reference": GRAMMAR_REFERENCE_COLUMNS,
        "source_registry": SOURCE_REGISTRY_COLUMNS,
        "licenses": LICENSES_COLUMNS,
    }


def validate_jsonl(path: str) -> dict:
    """Validate every line of a JSONL file against the TextbookRecord schema.

    Returns a dict with keys: total, passed, failed, errors.
    Each entry in errors contains: textbook_id, line, error.
    """
    total = 0
    passed = 0
    failed = 0
    stubs = 0
    errors: list[dict] = []

    try:
        with open(path, encoding="utf-8") as fh:
            for line_num, raw_line in enumerate(fh, start=1):
                line = raw_line.strip()
                if not line:
                    continue
                total += 1

                try:
                    data = json.loads(line)
                except json.JSONDecodeError as exc:
                    failed += 1
                    errors.append({"textbook_id": None, "line": line_num, "error": f"JSON parse error: {exc}"})
                    print(f"[WARN] validate_jsonl: line {line_num} — JSON parse error: {exc}")
                    continue

                textbook_id = data.get("textbook_id", f"line_{line_num}") if isinstance(data, dict) else f"line_{line_num}"

                # Stub records are a valid output state — count separately, do not flag as failures
                if isinstance(data, dict) and data.get("status") == "skipped":
                    stubs += 1
                    continue

                try:
                    TextbookRecord.model_validate(data)
                    passed += 1
                except ValidationError as exc:
                    failed += 1
                    errors.append({"textbook_id": textbook_id, "line": line_num, "error": str(exc)})
                    print(f"[WARN] validate_jsonl: {textbook_id} (line {line_num}) failed — {exc}")

    except FileNotFoundError:
        print(f"[WARN] validate_jsonl: file not found: {path}")
        return {"total": 0, "passed": 0, "failed": 0, "stubs": 0, "errors": [{"textbook_id": None, "line": None, "error": f"file not found: {path}"}]}

    return {"total": total, "passed": passed, "failed": failed, "stubs": stubs, "errors": errors}
