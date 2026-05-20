#!/usr/bin/env python
from __future__ import annotations

from pathlib import Path
import sys

SRC_DIR = Path(__file__).resolve().parents[2] / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from datetime import datetime, timezone

import pandas as pd

from ednoda_capstone_data.preprocessing.io_utils import ensure_columns
from ednoda_capstone_data.preprocessing.schemas import LICENSES_COLUMNS, SENTENCES_COLUMNS, SOURCE_REGISTRY_COLUMNS


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _read(path: Path) -> pd.DataFrame:
    return pd.read_parquet(path) if path.exists() else pd.DataFrame()


def main() -> None:
    interim = Path("data/interim")
    processed = Path("data/processed")
    processed.mkdir(parents=True, exist_ok=True)

    sentence_frames = [_read(interim / "cefr_sp_sentences.parquet"), _read(interim / "ednoda_sentences.parquet"),  _read(interim / "ace_cefr_sentences.parquet"), _read(interim / "cefr_level_sentences.parquet"), _read(interim / "icle_sentences.parquet"), _read(interim / "celva_sentences.parquet")]
    sentences = pd.concat([f for f in sentence_frames if not f.empty], ignore_index=True) if any(not f.empty for f in sentence_frames) else pd.DataFrame()
    ensure_columns(sentences, SENTENCES_COLUMNS).to_parquet(processed / "sentences.parquet", index=False)

    _read(interim / "cefrj_vocabulary.parquet").to_parquet(processed / "vocabulary_reference.parquet", index=False)
    _read(interim / "cefrj_grammar.parquet").to_parquet(processed / "grammar_reference.parquet", index=False)

    now = _now()
    source_registry = pd.DataFrame(
        [
            {
                "source_dataset": "cefr_sp",
                "source_name": "CEFR-SP",
                "source_url": "https://github.com/yukiar/CEFR-SP",
                "local_raw_path": "data/raw/cefr_sp",
                "download_method": "manual_or_scripted",
                "ingest_script": "scripts/preprocessing/ingest_cefr_sp.py",
                "license_label": "Unknown (verify upstream)",
                "license_url": pd.NA,
                "notes": "Recursive tabular ingestion with heuristic text/cefr detection. Upstream corpus expected under /CEFR-SP in the source repo.",
                "version_or_commit": "unknown",
                "last_verified_utc": now,
                "included_in_v1": True,
            },
            {
                "source_dataset": "cefrj",
                "source_name": "CEFR-J",
                "source_url": "https://github.com/openlanguageprofiles/olp-en-cefrj",
                "local_raw_path": "data/raw/cefrj",
                "download_method": "manual_or_scripted",
                "ingest_script": "scripts/preprocessing/ingest_cefrj_vocabulary.py;scripts/preprocessing/ingest_cefrj_grammar.py",
                "license_label": "CEFR-J terms (verify)",
                "license_url": pd.NA,
                "notes": "Includes vocabulary profile and grammar profile; optional Octanove C1/C2 file. Project site: http://www.cefr-j.org/.",
                "version_or_commit": "1.5 + 20180315",
                "last_verified_utc": now,
                "included_in_v1": True,
            },
            {
                "source_dataset": "ednoda_snapshot",
                "source_name": "Ednoda snapshot",
                "source_url": pd.NA,
                "local_raw_path": "data/raw/ednoda_snapshot",
                "download_method": "internal_export",
                "ingest_script": "scripts/preprocessing/ingest_ednoda_snapshot.py",
                "license_label": "Internal/Private",
                "license_url": pd.NA,
                "notes": "Optional snapshot for research; redistribution likely restricted.",
                "version_or_commit": "snapshot",
                "last_verified_utc": now,
                "included_in_v1": True,
            },
            {
                "source_dataset": "ace_cefr",
                "source_name": "Ace-CEFR",
                "source_url": "https://arxiv.org/src/2506.14046v1/anc/ace_cefr_labeled.csv",
                "local_raw_path": "data/raw/ace_cefr",
                "download_method": "manual_or_scripted",
                "ingest_script": "scripts/preprocessing/ingest_ace_cefr.py",
                "license_label": "CC0 1.0 Universal",
                "license_url": "https://creativecommons.org/publicdomain/zero/1.0/deed.en",
                "notes": "Learner-focused sentence corpus.",
                "version_or_commit": "arXiv:2506.14046v1",
                "last_verified_utc": now,
                "included_in_v1": False,
            },
            {
                "source_dataset": "cefr_level",
                "source_name": "CEFR Leveled A1-A2 Sentences",
                "source_url": "https://www.kaggle.com/datasets/amontgomerie/cefr-levelled-english-texts",
                "local_raw_path": "data/raw/cefr_level",
                "download_method": "manual",
                "ingest_script": "scripts/preprocessing/ingest_cefr_level.py",
                "license_label": "CC0: Public Domain",
                "license_url": "https://creativecommons.org/publicdomain/zero/1.0/",
                "notes": "A1/A2 labeled sentence corpus with original labels and change reasons.",
                "version_or_commit": "unknown",
                "last_verified_utc": now,
                "included_in_v1": False,
            },
            {
                "source_dataset": "icle500_en",
                "source_name": "UniversalCEFR icle500_en",
                "source_url": "https://huggingface.co/datasets/UniversalCEFR/icle500_en",
                "local_raw_path": "data/raw/icle500_en",
                "download_method": "scripted",
                "ingest_script": "scripts/preprocessing/ingest_icle.py",
                "license_label": "cc0-1.0 (verify)",
                "license_url": "https://creativecommons.org/publicdomain/zero/1.0/deed.en",
                "notes": "International Corpus of Learner English. Part of UniversalCEFR.",
                "version_or_commit": "unknown",
                "last_verified_utc": now,
                "included_in_v1": False,
            },
            {
                "source_dataset": "celva",
                "source_name": "CELVA",
                "source_url": "https://nakala.fr/collection/10.34847/nkl.5f8an0ke",
                "local_raw_path": "data/raw/celva",
                "download_method": "scripted",
                "ingest_script": "scripts/preprocessing/ingest_celva.py",
                "license_label": "CC-BY 4.0 / Etalab Open License 2.0",
                "license_url": "https://nakala.fr/collection/10.34847/nkl.5f8an0ke",
                "notes": "L2 learner language data for the study of English for Specific Purposes.",
                "version_or_commit": "unknown",
                "last_verified_utc": now,
                "included_in_v1": False,
            },
        ]
    )
    ensure_columns(source_registry, SOURCE_REGISTRY_COLUMNS).to_parquet(processed / "source_registry.parquet", index=False)

    licenses = pd.DataFrame(
        [
            {
                "source_dataset": "cefr_sp",
                "license_label": "Unknown (verify upstream)",
                "license_url": pd.NA,
                "usage_notes": "Use for internal research until license verified.",
                "redistribution_notes": "Do not redistribute derived raw text without explicit confirmation.",
                "verified_from": "CEFR-SP source repository",
                "last_verified_utc": now,
            },
            {
                "source_dataset": "cefrj",
                "license_label": "CEFR-J terms (verify)",
                "license_url": "http://www.cefr-j.org/",
                "usage_notes": "Academic research usage expected; confirm terms per dataset files.",
                "redistribution_notes": "Redistribute only when terms clearly permit.",
                "verified_from": "CEFR-J project website",
                "last_verified_utc": now,
            },
            {
                "source_dataset": "ednoda_snapshot",
                "license_label": "Internal/Private",
                "license_url": pd.NA,
                "usage_notes": "Restricted to approved capstone collaborators.",
                "redistribution_notes": "No public redistribution.",
                "verified_from": "Ednoda internal guidance",
                "last_verified_utc": now,
            },
            {
                "source_dataset": "ace_cefr",
                "license_label": "CC0 1.0 Universal",
                "license_url": "https://creativecommons.org/publicdomain/zero/1.0/",
                "usage_notes": "Can copy, modify, distribute and perform the work, even for commercial purposes, all without asking permission.",
                "redistribution_notes": "Can distribute under CC0 1.0 Universal license.",
                "verified_from": "arXiv source files",
                "last_verified_utc": now,
            },
            {
                "source_dataset": "cefr_level",
                "license_label": "CC0: Public Domain",
                "license_url": "https://creativecommons.org/publicdomain/zero/1.0/",
                "usage_notes": "Public domain — free to copy, modify, distribute and use for any purpose without restriction.",
                "redistribution_notes": "No restrictions on redistribution.",
                "verified_from": "Kaggle dataset page",
                "last_verified_utc": now,
            },
            {
                "source_dataset": "icle500_en",
                "license_label": "CC0 1.0 Universal",
                "license_url": "https://creativecommons.org/publicdomain/zero/1.0/",
                "usage_notes": "Can copy, modify, distribute and perform the work, even for commercial purposes, all without asking permission.",
                "redistribution_notes": "Can distribute under CC0 1.0 Universal license.",
                "verified_from": "https://github.com/UniversalCEFR/universalcefr-data-directory",
                "last_verified_utc": now,
            },
            {
                "source_dataset": "celva",
                "license_label": "CC-BY 4.0 / Etalab Open License 2.0",
                "license_url": "https://nakala.fr/collection/10.34847/nkl.5f8an0ke",
                "usage_notes": "Use with citation (Gaillat, T. 2023).",
                "redistribution_notes": "Can distribute based on licenses.",
                "verified_from": "Nakala",
                "last_verified_utc": now,
            },
        ]
    )
    ensure_columns(licenses, LICENSES_COLUMNS).to_parquet(processed / "licenses.parquet", index=False)
    print("Merged processed tables.")


if __name__ == "__main__":
    main()
