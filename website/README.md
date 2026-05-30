# Ednoda ESL Sentence Generator — Website

A localhost web interface for testing RoBERTa-based CEFR-aligned ESL sentence slot filling.

## Prerequisites

- Python 3.10+
- The data pipeline must have been run at least once so that `data/interim/cefrj_vocabulary.parquet` exists
- Run all commands from the **repo root** (`ednoda/`), not from inside `website/`

---

## Setup

### 1. Install model dependencies

The website requires packages not included in the main `requirements.txt`:

```bash
pip install -r website/requirements.txt
```

This installs: `fastapi`, `uvicorn`, `transformers`, `torch`, `sentence-transformers`, `pydantic`.

### 2. Verify the data pipeline has been run

```bash
python scripts/preprocessing/build_all.py
```

This generates `data/interim/cefrj_vocabulary.parquet`, which the API uses for CEFR-level vocabulary filtering.

---

## Starting the Server

```bash
python website/app.py
```

The server starts at `http://127.0.0.1:8000`.

> **Note:** First startup downloads `roberta-base` (~500 MB) and `all-MiniLM-L6-v2` (~90 MB) from HuggingFace. These are cached locally after the first run.

---

## Usage

| URL | Description |
|---|---|
| `http://localhost:8000` | Web UI — input sentences and view results |
| `http://localhost:8000/docs` | Swagger UI — interactive API documentation |
| `http://localhost:8000/health` | Health check — confirms vocab file is loaded |

### Web UI

1. Enter an English sentence in the text box (e.g. `Do you like baseball?`)
2. Optionally select a target CEFR level to filter replacements by difficulty
3. Adjust the number of results and minimum semantic similarity if needed
4. Click **Generate** (or press `Cmd+Enter` / `Ctrl+Enter`)

### API (direct call)

```bash
curl -X POST http://localhost:8000/api/fill \
  -H "Content-Type: application/json" \
  -d '{
    "sentence": "Do you like baseball?",
    "difficulty": "A1",
    "top_k": 10,
    "min_sim": 0.3
  }'
```

**Request fields:**

| Field | Type | Required | Default | Description |
|---|---|---|---|---|
| `sentence` | string | Yes | — | Input sentence to generate variants from |
| `difficulty` | string | No | `null` | CEFR level cap (`A1`–`C2`). `null` = no filter |
| `top_k` | int | No | `10` | Max number of results (1–30) |
| `min_sim` | float | No | `0.3` | Minimum semantic similarity to the original slot word (0.0–1.0) |

**Response fields:**

| Field | Type | Description |
|---|---|---|
| `text` | string | Generated sentence variant |
| `slot_word` | string | The original word that was replaced |
| `replacement` | string | The word substituted by RoBERTa |
| `bert_score` | float | RoBERTa's predicted probability for this token |
| `semantic_sim` | float | MiniLM cosine similarity between original and replacement |
| `cefr_level` | string | CEFR-J level of the replacement word, or `—` if not in vocabulary |

---

## How It Works

```
Input sentence
     │
     ▼
Slot detection (spaCy DependencyMatcher)
  → Identifies the most replaceable content word
     │
     ▼
Masking → RoBERTa fill-mask
  → Predicts top-N contextually appropriate replacements
     │
     ▼
Filters applied:
  1. Alphabetic tokens only
  2. CEFR-J vocabulary filter (if difficulty is set)
  3. Minimum semantic similarity (MiniLM cosine)
     │
     ▼
Ranked results returned
```

---

## Troubleshooting

| Problem | Fix |
|---|---|
| `No replaceable slot found` | The sentence has no content-word slot (noun/adj/adv). Try a sentence with a clear object, e.g. `I enjoy reading books.` |
| `vocab not found` error | Run `python scripts/preprocessing/build_all.py` first |
| Slow first request | Normal — models are loading into memory. Subsequent requests are fast |
| `ModuleNotFoundError: transformers` | Run `pip install -r website/requirements.txt` |
| Port 8000 already in use | Run `python website/app.py` after changing the port in `app.py` line: `port=8000` |
