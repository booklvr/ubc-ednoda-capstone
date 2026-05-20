#!/usr/bin/env python
from __future__ import annotations

from pathlib import Path
import sys

SRC_DIR = Path(__file__).resolve().parents[2] / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import argparse
import json

from ednoda_capstone_data.preprocessing.sources import (
    RAW_CEFRJ_DIR,
    RAW_CEFR_SP_DIR,
    RAW_EDNODA_DIR,
    RAW_ACE_CEFR_DIR,
    RAW_CEFR_LEVEL_DIR,
    RAW_ICLE_DIR,
    RAW_CELVA_DIR,
    discover_cefr_sp_tabular_files,
    discover_ednoda_snapshot_files,
    discover_cefr_level_files,
    discover_icle_files,
    discover_celva_files,
    optional_cefrj_paths,
    required_cefrj_paths,
)


_PIPELINE_DEPS: list[tuple[str, str]] = [
    ("fitz",                 "pip install pymupdf"),
    ("chromadb",             "pip install chromadb"),
    ("sentence_transformers","pip install sentence-transformers"),
    ("clip",                 "pip install git+https://github.com/openai/CLIP.git"),
    ("nltk",                 "pip install nltk"),
    ("spacy",                "pip install spacy && python -m spacy download en_core_web_sm"),
    ("ollama",               "pip install ollama"),
    ("pydantic",             "pip install pydantic"),
]


def _check_pipeline_deps() -> dict[str, bool]:
    """Try to import each pipeline dependency and print PASS/FAIL with install hints."""
    results: dict[str, bool] = {}
    print("\nPipeline dependency check:")
    for mod_name, install_hint in _PIPELINE_DEPS:
        try:
            __import__(mod_name)
            print(f"  [PASS] {mod_name}")
            results[mod_name] = True
        except ImportError:
            print(f"  [FAIL] {mod_name} — {install_hint}")
            results[mod_name] = False
    return results


def _check_ollama_server(model: str) -> dict[str, bool]:
    """Verify the Ollama server is reachable and the requested model is available locally.

    Returns a dict with keys 'ollama_server_reachable' and 'model_available'.
    Never raises — all failures are logged and reflected in the return value.
    """
    results: dict[str, bool] = {"ollama_server_reachable": False, "model_available": False}
    print("\nOllama server check:")
    try:
        import ollama as _ollama_mod
        models_response = _ollama_mod.list()
        results["ollama_server_reachable"] = True
        print("  [PASS] Ollama server reachable at localhost:11434")
        available = [m.model for m in models_response.models]
        model_found = any(m == model or m.startswith(model + ":") for m in available)
        results["model_available"] = model_found
        if model_found:
            print(f"  [PASS] Model '{model}' is available locally")
        else:
            print(f"  [FAIL] Model '{model}' not found — run: ollama pull {model}")
            if available:
                print(f"         Available models: {', '.join(available)}")
            else:
                print("         No models pulled yet")
    except ImportError:
        print("  [SKIP] ollama not installed — skipping server check")
    except Exception as exc:
        print(f"  [FAIL] Ollama server not reachable at localhost:11434 — {exc}")
        print("         Start it with: ollama serve")
    return results


def _check_jsonl_integrity(jsonl_path: Path) -> dict:
    """Read the master JSONL line by line and report parse errors.

    Returns a dict with keys: jsonl_exists, jsonl_valid_lines, jsonl_invalid_lines.
    Prints [SKIP] if the file is missing, [WARN] per bad JSON line.
    """
    print("\nJSONL integrity check:")
    if not jsonl_path.exists():
        print(f"  [SKIP] {jsonl_path} not found — no JSONL to check")
        return {"jsonl_exists": False, "jsonl_valid_lines": 0, "jsonl_invalid_lines": 0}

    valid = 0
    invalid = 0
    with open(jsonl_path, encoding="utf-8") as fh:
        for line_num, raw_line in enumerate(fh, start=1):
            stripped = raw_line.strip()
            if not stripped:
                continue
            try:
                json.loads(stripped)
                valid += 1
            except json.JSONDecodeError as exc:
                invalid += 1
                print(f"  [WARN] line {line_num}: {exc}")

    status = "OK" if invalid == 0 else "ERRORS"
    print(f"  [{status}] {jsonl_path}: {valid} valid, {invalid} invalid line(s)")
    return {"jsonl_exists": True, "jsonl_valid_lines": valid, "jsonl_invalid_lines": invalid}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--for-build",   action="store_true",                                          help="Exit non-zero when required v1 sources are missing")
    parser.add_argument("--model",       default="qwen3:8b",                                          help="Ollama model to check availability for")
    parser.add_argument("--jsonl",       default="data/processed/ednoda_textbooks.jsonl",             help="Path to master JSONL to integrity-check")
    args = parser.parse_args()

    for path in [RAW_CEFR_SP_DIR, RAW_CEFRJ_DIR, RAW_EDNODA_DIR, RAW_ACE_CEFR_DIR, RAW_CEFR_LEVEL_DIR, Path("data/interim"), Path("data/processed")]:
        path.mkdir(parents=True, exist_ok=True)

    dep_results = _check_pipeline_deps()
    all_pipeline_deps_present = all(dep_results.values())

    ollama_status = _check_ollama_server(args.model)
    jsonl_integrity = _check_jsonl_integrity(Path(args.jsonl))

    cefr_sp_files = discover_cefr_sp_tabular_files(RAW_CEFR_SP_DIR)
    cefrj_required = required_cefrj_paths(RAW_CEFRJ_DIR)
    cefrj_optional = optional_cefrj_paths(RAW_CEFRJ_DIR)
    ednoda_files = discover_ednoda_snapshot_files(RAW_EDNODA_DIR)
    ace_cefr_files = discover_cefr_sp_tabular_files(RAW_ACE_CEFR_DIR)
    cefr_level_files = discover_cefr_level_files(RAW_CEFR_LEVEL_DIR)
    icle_files = discover_icle_files(RAW_ICLE_DIR)
    celva_files = discover_celva_files(RAW_CELVA_DIR)

    status = {
        "all_pipeline_deps_present": all_pipeline_deps_present,
        "dep_status": dep_results,
        "ollama_server_reachable": ollama_status["ollama_server_reachable"],
        "ollama_model_available": ollama_status["model_available"],
        "ollama_model_checked": args.model,
        "cefr_sp_present": len(cefr_sp_files) > 0,
        "cefr_sp_file_count": len(cefr_sp_files),
        "cefrj_vocab_present": cefrj_required["vocabulary"].exists(),
        "cefrj_grammar_present": cefrj_required["grammar"].exists(),
        "cefrj_optional_c1c2_present": cefrj_optional["octanove_c1c2"].exists(),
        "ednoda_snapshot_present": len(ednoda_files) > 0,
        "ace_cefr_present": len(ace_cefr_files) > 0,
        "cefr_level_present": len(cefr_level_files) > 0,
        "cefr_level_file_count": len(cefr_level_files),
        "icle_present": len(icle_files) > 0,
        "icle_file_count": len(icle_files),
        "celva_present": len(celva_files) > 0,
        "celva_file_count": len(celva_files),
        "jsonl_exists": jsonl_integrity["jsonl_exists"],
        "jsonl_valid_lines": jsonl_integrity["jsonl_valid_lines"],
        "jsonl_invalid_lines": jsonl_integrity["jsonl_invalid_lines"],
    }

    print("\nPDF pipeline check report")
    print(f"- All pipeline deps present: {all_pipeline_deps_present}")
    print(f"- Ollama server reachable: {ollama_status['ollama_server_reachable']}")
    print(f"- Ollama model '{args.model}' available: {ollama_status['model_available']}")
    print(f"- CEFR-SP present: {status['cefr_sp_present']} ({status['cefr_sp_file_count']} tabular files found)")
    print(f"- CEFR-J vocabulary present: {status['cefrj_vocab_present']} ({cefrj_required['vocabulary']})")
    print(f"- CEFR-J grammar present: {status['cefrj_grammar_present']} ({cefrj_required['grammar']})")
    print(f"- Ednoda snapshot present (optional): {status['ednoda_snapshot_present']}")
    print(f"- Ace-CEFR present: {status['ace_cefr_present']}")
    print(f"- CEFR-level present (optional): {status['cefr_level_present']} ({status['cefr_level_file_count']} files found)")
    print(f"- ICLE present (optional): {status['icle_present']} ({status['icle_file_count']} files found)")
    print(f"- CELVA present (optional): {status['celva_present']} ({status['celva_file_count']} files found)")
    print(f"- JSONL exists: {status['jsonl_exists']} ({status['jsonl_valid_lines']} valid, {status['jsonl_invalid_lines']} invalid line(s))")

    manifest_path = Path("data/processed/pdf_pipeline_status.json")
    manifest_path.write_text(json.dumps(status, indent=2), encoding="utf-8")

    missing_required = not (status["cefr_sp_present"] and status["cefrj_vocab_present"] and status["cefrj_grammar_present"])
    if args.for_build and missing_required:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
