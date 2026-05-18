#!/usr/bin/env python
"""Orchestration script: ingest textbook PDFs into data/processed/ednoda_textbooks.jsonl."""
from __future__ import annotations

from pathlib import Path
import sys

SRC_DIR = Path(__file__).resolve().parents[2] / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import argparse
import hashlib
import json

from ednoda_capstone_data.features.surface import TextEmbedder
from ednoda_capstone_data.preprocessing.ingest import (
    MetadataExtractor,
    PDFImageExtractor,
    PDFTextExtractor,
    UnitSummarizer,
)
from ednoda_capstone_data.preprocessing.normalize import chunk_text_paragraph_aware
from ednoda_capstone_data.preprocessing.schemas import TextbookRecord, Unit
from ednoda_capstone_data.preprocessing.sources import PUBLISHER_REGISTRY
from ednoda_capstone_data.preprocessing.validate import validate_jsonl, validate_record

try:
    import ollama as _ollama
    _OLLAMA_AVAILABLE = True
except ImportError:
    _OLLAMA_AVAILABLE = False

try:
    import chromadb as _chromadb
    _CHROMADB_AVAILABLE = True
except ImportError:
    _CHROMADB_AVAILABLE = False

try:
    import fitz
except ImportError:
    fitz = None  # type: ignore[assignment]


# ---------------------------------------------------------------------------
# Preflight
# ---------------------------------------------------------------------------

def _preflight_check(model: str, skip_embeddings: bool = False) -> None:
    """Abort with a clear error if any hard pipeline dependency is missing or Ollama is not ready."""
    missing: list[str] = []
    if not _OLLAMA_AVAILABLE:
        missing.append("ollama — pip install ollama")
    if not skip_embeddings and not _CHROMADB_AVAILABLE:
        missing.append("chromadb — pip install chromadb")
    if fitz is None:
        missing.append("pymupdf — pip install pymupdf")
    if missing:
        print("[ERROR] Missing required pipeline dependencies:")
        for item in missing:
            print(f"  {item}")
        raise SystemExit(1)

    # Verify Ollama server is reachable before processing any PDFs
    try:
        models_response = _ollama.list()
        available_models = [m.model for m in models_response.models]
    except Exception as exc:
        print(f"[ERROR] Ollama server is not reachable at localhost:11434 — {exc}")
        print("  Start it with: ollama serve")
        raise SystemExit(1)

    # Verify the requested model has been pulled locally
    model_found = any(m == model or m.startswith(model + ":") for m in available_models)
    if not model_found:
        print(f"[ERROR] Model '{model}' is not available locally.")
        print(f"  Pull it with: ollama pull {model}")
        print(f"  Available models: {', '.join(available_models) or 'none'}")
        raise SystemExit(1)

    print(f"[OK] Pipeline dependency check passed (Ollama model: {model})")


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

_FRONT_MATTER_TITLES: frozenset[str] = frozenset({
    "Cover", "Title Page", "Copyright Page",
    "Contents", "Table of Contents", "Preface",
})

_BACK_MATTER_TITLES: frozenset[str] = frozenset({
    "Index", "Answer Key", "Answer key",
})

_BACK_MATTER_PREFIXES: tuple[str, ...] = ("Appendix",)


def _classify_toc_entries(
    toc_units: list[dict],
) -> tuple[list[str], list[dict], list[str]]:
    """Split TOC entries into (front_matter_titles, content_units, back_matter_titles).

    Front matter: exact title match against known front-matter names.
    Back matter: exact match against known back-matter names, or title starts with 'Appendix'.
    Content: everything else; unit_number is re-assigned sequentially from 1.
    """
    front_matter: list[str] = []
    back_matter: list[str] = []
    content: list[dict] = []

    for entry in toc_units:
        title = entry.get("title", "")
        if title in _FRONT_MATTER_TITLES:
            front_matter.append(title)
        elif title in _BACK_MATTER_TITLES or any(title.startswith(p) for p in _BACK_MATTER_PREFIXES):
            back_matter.append(title)
        else:
            content.append(entry)

    for i, entry in enumerate(content):
        content[i] = {**entry, "unit_number": i + 1}

    return front_matter, content, back_matter


def _generate_textbook_id(pdf_path: Path) -> str:
    """Return a stable textbook_id derived from the PDF filename."""
    return "txt_" + hashlib.sha256(pdf_path.name.encode()).hexdigest()[:8]


def _load_existing_records(jsonl_path: Path) -> dict[str, dict]:
    """Return a mapping of textbook_id → record dict for every record in the JSONL."""
    if not jsonl_path.exists():
        return {}
    records: dict[str, dict] = {}
    with open(jsonl_path, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                record = json.loads(line)
                if tid := record.get("textbook_id"):
                    records[tid] = record
            except json.JSONDecodeError:
                pass
    return records


def _is_complete_record(record: dict) -> bool:
    """Return True when the record has a non-null title and at least one unit."""
    title = record.get("metadata", {}).get("title")
    units = record.get("units", [])
    return bool(title) and len(units) > 0


def _remove_record_from_jsonl(jsonl_path: Path, textbook_id: str) -> None:
    """Rewrite the JSONL without the line whose textbook_id matches."""
    if not jsonl_path.exists():
        return
    kept: list[str] = []
    with open(jsonl_path, encoding="utf-8") as fh:
        for line in fh:
            stripped = line.strip()
            if not stripped:
                continue
            try:
                record = json.loads(stripped)
                if record.get("textbook_id") != textbook_id:
                    kept.append(stripped)
            except json.JSONDecodeError:
                kept.append(stripped)
    with open(jsonl_path, "w", encoding="utf-8") as fh:
        for line in kept:
            fh.write(line + "\n")


def _get_total_pages(pdf_path: Path) -> int:
    """Return the page count of the PDF, or 0 if it cannot be opened."""
    if fitz is None:
        return 0
    try:
        return len(fitz.open(str(pdf_path)))
    except Exception:
        return 0


def _build_page_ranges(
    unit_infos: list[dict],
    total_pages: int,
) -> list[tuple[int, int, str, int]]:
    """Convert the LLM-parsed unit list to (start, end, title, unit_number) tuples.

    Units are sorted by starting_page.  Each unit ends one page before the next
    unit starts; the final unit ends at total_pages.
    """
    if not unit_infos:
        return []
    sorted_units = sorted(unit_infos, key=lambda u: int(u.get("starting_page") or 0))
    result: list[tuple[int, int, str, int]] = []
    for i, unit in enumerate(sorted_units):
        start = max(1, int(unit.get("starting_page") or 1))
        title = str(unit.get("title") or f"Unit {i + 1}")
        unit_num = int(unit.get("unit_number") or (i + 1))
        if i + 1 < len(sorted_units):
            next_start = max(start + 1, int(sorted_units[i + 1].get("starting_page") or (start + 1)))
            end = next_start - 1
        else:
            end = total_pages if total_pages > start else start + 20
        result.append((start, max(start, end), title, unit_num))
    return result


def _store_chunks(
    pdf_path: Path,
    textbook_id: str,
    full_text: str,
    collection: object,
    text_embedder: TextEmbedder,
) -> None:
    """Chunk PDF text, embed, and upsert into the ChromaDB collection.

    Attempts page-by-page chunking (preserving page metadata) when fitz is
    available.  Falls back to chunking the full text blob without page metadata.
    """
    chunks_with_pages: list[tuple[str, int]] = []

    if fitz is not None:
        try:
            doc = fitz.open(str(pdf_path))
            for page_idx in range(len(doc)):
                page_text = doc[page_idx].get_text()
                for chunk in chunk_text_paragraph_aware(page_text):
                    chunks_with_pages.append((chunk, page_idx + 1))
        except Exception as exc:
            print(f"[WARN] _store_chunks: page-by-page extraction failed, using full text — {exc}")

    if not chunks_with_pages:
        for chunk in chunk_text_paragraph_aware(full_text):
            chunks_with_pages.append((chunk, 0))

    if not chunks_with_pages:
        return

    texts = [c for c, _ in chunks_with_pages]
    embeddings = text_embedder.embed(texts)

    for i, (text, page) in enumerate(chunks_with_pages):
        chunk_id = f"{textbook_id}_chunk_{i}"
        emb = embeddings[i] if i < len(embeddings) else []
        meta = {"textbook_id": textbook_id, "page": page, "chunk_index": i}
        try:
            add_kwargs: dict = {"ids": [chunk_id], "documents": [text], "metadatas": [meta]}
            if emb:
                add_kwargs["embeddings"] = [emb]
            collection.add(**add_kwargs)
        except Exception as exc:
            print(f"[WARN] _store_chunks: failed to store {chunk_id} — {exc}")


def _build_unit_list(
    unit_page_ranges: list[tuple[int, int, str, int]],
    pdf_path: Path,
    textbook_id: str,
    full_text: str,
    skip_embeddings: bool,
    chroma_client: object | None,
    text_embedder: object | None,
    ollama_client: object,
    ollama_model: str,
) -> list[Unit]:
    """Build and return Unit objects from page ranges.

    When skip_embeddings is False and both chroma_client and text_embedder are
    available, chunks are stored and LLM unit descriptions are generated.
    Otherwise units are built with description=None.
    """
    units: list[Unit] = []
    if not skip_embeddings and chroma_client is not None and text_embedder is not None:
        collection = chroma_client.get_or_create_collection(
            name=textbook_id,
            metadata={"hnsw:space": "cosine"},
        )
        _store_chunks(pdf_path, textbook_id, full_text, collection, text_embedder)
        summarizer = UnitSummarizer(ollama_client, collection, model=ollama_model)
        for start, end, title, unit_num in unit_page_ranges:
            description = summarizer.summarize(title, (start, end))
            units.append(Unit(unit_number=unit_num, title=title, description=description or None, page_range=(start, end)))
    else:
        for start, end, title, unit_num in unit_page_ranges:
            units.append(Unit(unit_number=unit_num, title=title, description=None, page_range=(start, end)))
    return units


def _run_validation_pass(output_path: Path) -> None:
    """Read the master JSONL and run validate_record on every complete record.

    Stub records are counted separately and never flagged.  Read-only — no
    records are modified or removed.
    """
    if not output_path.exists():
        return
    complete = passed = flagged = stubs = 0
    with open(output_path, encoding="utf-8") as fh:
        for raw_line in fh:
            stripped = raw_line.strip()
            if not stripped:
                continue
            try:
                record = json.loads(stripped)
            except json.JSONDecodeError:
                continue
            if record.get("status") == "skipped":
                stubs += 1
                continue
            complete += 1
            failures = validate_record(record)
            if failures:
                flagged += 1
                tid = record.get("textbook_id", "unknown")
                print(f"[WARN] {tid}: {', '.join(failures)}")
            else:
                passed += 1
    print(f"\nPost-ingestion validation:")
    print(f"  Complete records : {complete}")
    print(f"  Passed           : {passed}")
    print(f"  Flagged          : {flagged} (see warnings above)")
    print(f"  Skipped stubs    : {stubs}")


# ---------------------------------------------------------------------------
# Per-PDF pipeline
# ---------------------------------------------------------------------------

def _process_pdf(
    pdf_path: Path,
    textbook_id: str,
    publisher: str,
    assets_dir: Path,
    ollama_client: object,
    ollama_model: str,
    chroma_client: object | None,
    text_embedder: TextEmbedder | None,
    skip_embeddings: bool = False,
    front_matter_pages: int = 30,
) -> TextbookRecord | dict | None:
    """Run the full ingestion pipeline for one PDF.

    Returns a TextbookRecord on success, a skipped-stub dict if both validation
    attempts fail, or None on a hard pipeline failure (metadata extraction returned
    None).  Steps 3 and 4 (ChromaDB + unit summarisation) are skipped when
    skip_embeddings=True.  front_matter_pages overrides the publisher config end
    page at runtime.
    """
    publisher_cfg = PUBLISHER_REGISTRY.get(publisher, PUBLISHER_REGISTRY["default"])
    fm_start = publisher_cfg.front_matter_pages[0]
    config_dict = {
        "front_matter_pages": (fm_start, front_matter_pages),
        "known_toc_keywords": publisher_cfg.known_toc_keywords,
        "lang": publisher_cfg.lang,
    }

    # Step 1A — text extraction (full text only needed for embeddings)
    text_extractor = PDFTextExtractor(str(pdf_path), config_dict)
    toc_units = text_extractor.extract_toc()
    front_matter = text_extractor.extract_front_matter()
    full_text = text_extractor.extract_full_text() if not skip_embeddings else ""

    # Step 1B — cover image at 2× zoom
    img_extractor = PDFImageExtractor(str(pdf_path), textbook_id, str(assets_dir / "covers"))
    cover_path = img_extractor.extract_cover()
    if cover_path:
        print(f"[INFO] {textbook_id}: cover saved → {cover_path}")

    # Step 2 — LLM metadata extraction
    meta_extractor = MetadataExtractor(ollama_client, model=ollama_model)
    metadata = meta_extractor.extract(front_matter, publisher)
    if metadata is None:
        print(f"[WARN] {textbook_id}: metadata extraction returned None — skipping PDF")
        return None
    if cover_path:
        metadata = metadata.model_copy(update={"cover_image_path": cover_path})

    total_pages = _get_total_pages(pdf_path)
    fm_titles: list[str] = []
    bm_titles: list[str] = []
    if toc_units:
        fm_titles, content_units, bm_titles = _classify_toc_entries(toc_units)
        print(f"[INFO] {textbook_id}: units from PDF outline "
              f"({len(content_units)} content, {len(fm_titles)} front matter, {len(bm_titles)} back matter)")
        unit_page_ranges = _build_page_ranges(content_units, total_pages)
        metadata = metadata.model_copy(update={"front_matter": fm_titles, "back_matter": bm_titles})
    else:
        print(f"[INFO] {textbook_id}: units from LLM extraction ({len(meta_extractor.last_parsed_units)} units)")
        unit_page_ranges = _build_page_ranges(meta_extractor.last_parsed_units, total_pages)

    # Assemble initial record
    units = _build_unit_list(
        unit_page_ranges, pdf_path, textbook_id, full_text,
        skip_embeddings, chroma_client, text_embedder, ollama_client, ollama_model,
    )
    record = TextbookRecord(textbook_id=textbook_id, metadata=metadata, units=units)

    # Validate — if passes, return immediately
    failures = validate_record(json.loads(record.model_dump_json()))
    if not failures:
        return record

    # --- Retry: re-run metadata LLM call with hint text and extended front-matter range ---
    print(f"[WARN] {textbook_id}: validation failed ({'; '.join(failures)}) — retrying with extended front matter")
    retry_config = {
        "front_matter_pages": (fm_start, front_matter_pages + 10),
        "known_toc_keywords": publisher_cfg.known_toc_keywords,
        "lang": publisher_cfg.lang,
    }
    retry_extractor = PDFTextExtractor(str(pdf_path), retry_config)
    hints_prefix = (
        "Note: A previous extraction attempt found these issues:\n"
        + "\n".join(f"- {f}" for f in failures)
        + "\n\nPlease look more carefully for the missing or incorrect fields.\n\n"
    )
    retry_front_matter = hints_prefix + retry_extractor.extract_front_matter()
    retry_metadata = meta_extractor.extract(retry_front_matter, publisher)

    retry_failures: list[str]
    if retry_metadata is None:
        print(f"[WARN] {textbook_id}: retry metadata extraction returned None")
        retry_failures = failures
    else:
        if cover_path:
            retry_metadata = retry_metadata.model_copy(update={"cover_image_path": cover_path})
        # Reuse toc_units if available (outline doesn't change); else use updated last_parsed_units
        if toc_units:
            retry_unit_page_ranges = unit_page_ranges
            retry_metadata = retry_metadata.model_copy(update={"front_matter": fm_titles, "back_matter": bm_titles})
        else:
            retry_unit_page_ranges = _build_page_ranges(meta_extractor.last_parsed_units, total_pages)
        retry_units = _build_unit_list(
            retry_unit_page_ranges, pdf_path, textbook_id, full_text,
            skip_embeddings, chroma_client, text_embedder, ollama_client, ollama_model,
        )
        retry_record = TextbookRecord(textbook_id=textbook_id, metadata=retry_metadata, units=retry_units)
        retry_failures = validate_record(json.loads(retry_record.model_dump_json()))
        if not retry_failures:
            return retry_record

    # Both attempts failed — return a skipped stub
    stub_reason = retry_failures[0]
    stub: dict = {
        "textbook_id": textbook_id,
        "status": "skipped",
        "filename": pdf_path.name,
        "reason": stub_reason,
        "validation_failures": retry_failures,
    }
    print(f"[SKIP] {pdf_path.name} → {textbook_id} written as skipped stub ({stub_reason})")
    return stub


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(description="Ingest textbook PDFs into ednoda_textbooks.jsonl")
    parser.add_argument("--input",           default="data/raw/pdfs/",                       help="Directory of PDF files to ingest")
    parser.add_argument("--output",          default="data/processed/ednoda_textbooks.jsonl", help="Output JSONL path")
    parser.add_argument("--assets",          default="assets/",                               help="Root assets directory")
    parser.add_argument("--publisher",       default="default",                               help="Publisher key from PUBLISHER_REGISTRY")
    parser.add_argument("--model",           default="qwen3:8b",                              help="Ollama model name (must be pulled locally)")
    parser.add_argument("--skip-embeddings",     action="store_true",  help="Skip ChromaDB chunking and LLM unit summarisation")
    parser.add_argument("--front-matter-pages",  type=int, default=30, help="Override the publisher config front_matter_pages end value")
    parser.add_argument("--reprocess-skipped",   action="store_true", default=False, help="Reprocess all previously skipped stub records")
    args = parser.parse_args()

    _preflight_check(args.model, skip_embeddings=args.skip_embeddings)

    input_dir   = Path(args.input)
    output_path = Path(args.output)
    assets_dir  = Path(args.assets)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    (assets_dir / "covers").mkdir(parents=True, exist_ok=True)
    Path("data/processed/records").mkdir(parents=True, exist_ok=True)
    if not args.skip_embeddings:
        Path("data/vectorstore").mkdir(parents=True, exist_ok=True)

    if args.publisher not in PUBLISHER_REGISTRY:
        print(f"[WARN] Publisher '{args.publisher}' not in registry — falling back to 'default'")

    ollama_client = _ollama.Client()

    if not args.skip_embeddings:
        chroma_client: object | None = _chromadb.PersistentClient(path="data/vectorstore")
        text_embedder: TextEmbedder | None = TextEmbedder()
    else:
        chroma_client = None
        text_embedder = None

    existing_records = _load_existing_records(output_path)
    print(f"[INFO] {len(existing_records)} existing record(s) in {output_path}")

    if args.reprocess_skipped:
        to_reprocess = [tid for tid, rec in existing_records.items() if rec.get("status") == "skipped"]
        for tid in to_reprocess:
            print(f"[INFO] {tid}: reprocessing previously skipped record")
            _remove_record_from_jsonl(output_path, tid)
            record_path = Path("data/processed/records") / f"{tid}.json"
            if record_path.exists():
                record_path.unlink()
            del existing_records[tid]
        if to_reprocess:
            print(f"[INFO] {len(to_reprocess)} skipped stub(s) removed for reprocessing")

    pdf_files = sorted(input_dir.glob("*.pdf"))
    if not pdf_files:
        print(f"[WARN] No PDF files found in {input_dir}")

    total = skipped = passed = failed = stubs = 0

    for pdf_path in pdf_files:
        total += 1
        textbook_id = _generate_textbook_id(pdf_path)

        if textbook_id in existing_records:
            existing = existing_records[textbook_id]
            if existing.get("status") == "skipped":
                print(f"[SKIP] {pdf_path.name} ({textbook_id}) — previously written as stub (use --reprocess-skipped to retry)")
                skipped += 1
                continue
            if _is_complete_record(existing):
                print(f"[SKIP] {pdf_path.name} ({textbook_id}) — already in output")
                skipped += 1
                continue
            print(f"[INFO] {pdf_path.name} ({textbook_id}) — existing record incomplete (null title or no units), reprocessing")
            _remove_record_from_jsonl(output_path, textbook_id)
            record_path = Path("data/processed/records") / f"{textbook_id}.json"
            if record_path.exists():
                record_path.unlink()

        print(f"\n[INFO] Processing {pdf_path.name} → {textbook_id}")
        try:
            record = _process_pdf(
                pdf_path            = pdf_path,
                textbook_id         = textbook_id,
                publisher           = args.publisher,
                assets_dir          = assets_dir,
                ollama_client       = ollama_client,
                ollama_model        = args.model,
                chroma_client       = chroma_client,
                text_embedder       = text_embedder,
                skip_embeddings     = args.skip_embeddings,
                front_matter_pages  = args.front_matter_pages,
            )
        except Exception as exc:
            print(f"[FAIL] {pdf_path.name} — unexpected error in _process_pdf: {exc}")
            failed += 1
            continue

        if record is None:
            print(f"[FAIL] {pdf_path.name} — pipeline returned no record")
            failed += 1
            continue

        # Handle skipped stub
        if isinstance(record, dict) and record.get("status") == "skipped":
            with open(output_path, "a", encoding="utf-8") as fh:
                fh.write(json.dumps(record, ensure_ascii=False) + "\n")
            print(f"[OK]   {pdf_path.name} → {textbook_id} written as stub to {output_path}")
            stub_record_path = Path("data/processed/records") / f"{textbook_id}.json"
            stub_record_path.write_text(
                json.dumps(record, indent=2, ensure_ascii=False),
                encoding="utf-8",
            )
            print(f"[OK]   Individual stub file: {stub_record_path}")
            stubs += 1
            continue

        # Validate before writing
        try:
            TextbookRecord.model_validate(record.model_dump())
        except Exception as exc:
            print(f"[FAIL] {pdf_path.name} — schema validation failed: {exc}")
            failed += 1
            continue

        # Append to master JSONL
        with open(output_path, "a", encoding="utf-8") as fh:
            fh.write(record.model_dump_json() + "\n")
        print(f"[OK]   {pdf_path.name} → {textbook_id} appended to {output_path}")

        # Write individual pretty-printed record file
        record_path = Path("data/processed/records") / f"{textbook_id}.json"
        record_path.write_text(
            json.dumps(json.loads(record.model_dump_json()), indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        print(f"[OK]   Individual record: {record_path}")
        passed += 1

    print(f"\n{'=' * 60}")
    print(f"Ingestion complete")
    print(f"  Total PDFs found     : {total}")
    print(f"  Passed validation    : {passed}")
    print(f"  Skipped (duplicate)  : {skipped}")
    print(f"  Written as stubs     : {stubs}")
    print(f"  Failed               : {failed}")
    print(f"{'=' * 60}")

    # Run validate_jsonl on the output and surface any issues
    if output_path.exists():
        result = validate_jsonl(str(output_path))
        print(f"\nJSONL validation: total={result['total']} passed={result['passed']} failed={result['failed']} stubs={result.get('stubs', 0)}")
        if result["errors"]:
            for err in result["errors"]:
                print(f"  [WARN] {err}")
        _run_validation_pass(output_path)


if __name__ == "__main__":
    main()
