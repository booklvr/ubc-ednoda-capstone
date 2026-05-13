# Slot Filling with RoBERTa MLM

**Script**: `experiments/slot_filling_roberta.py`

Alternative slot-filling approach using RoBERTa's Masked Language Model (MLM) head to predict contextually appropriate word replacements, instead of the production CEFR-J vocabulary lookup.

## Motivation

The production approach (`slot_filler.py`) uses MiniLM embeddings to rank words from a CEFR-J vocabulary list. RoBERTa MLM can generate replacements directly from context without a curated word list, which means:

- Grammar is handled naturally by the model (gradable adjectives, noun co-occurrence, etc.)
- No hardcoded morphological rules are needed
- Vocabulary is not limited to CEFR-J entries

CEFR difficulty filtering and semantic similarity filtering are available as optional post-processing steps.

## Usage

```bash
# Without filters
conda run -n ednoda python experiments/slot_filling_roberta.py \
    --sentence "Do you like baseball?" --top 10

# With CEFR cap and semantic similarity threshold
conda run -n ednoda python experiments/slot_filling_roberta.py \
    --sentence "Do you like baseball?" --difficulty A1 --min-sim 0.4 --top 10

# On Apple Silicon
conda run -n ednoda python experiments/slot_filling_roberta.py \
    --sentence "Do you like baseball?" --device mps --top 10
```

### CLI Arguments

| Argument | Required | Default | Description |
|---|---|---|---|
| `--sentence` | yes | — | Template sentence to vary |
| `--top` | no | `10` | Number of candidates to return |
| `--difficulty` | no | none | CEFR cap: `A1 A2 B1 B2 C1 C2`. Filters to this level or easier. |
| `--device` | no | `cpu` | Compute device: `cuda`, `mps` (Apple Silicon), or `cpu` |
| `--min-sim` | no | `0.3` | Minimum MiniLM cosine similarity to the original slot word |

### Example Output

```
Template  : 'Do you like baseball?'
CEFR cap  : A1
Min sim   : 0.3
Device    : cpu

Slot      : 'baseball'

  bert    sem  CEFR  replacement       generated sentence
--------------------------------------------------------------------------------
0.1823  0.712  A1    football          Do you like football?
0.1204  0.634  A1    music             Do you like music?
0.0891  0.401  —     basketball        Do you like basketball?
...
```

## API

### `fill_slots_roberta(sentence, top_k=10, difficulty=None, device="cpu", min_semantic_sim=0.3)`

```python
from experiments.slot_filling_roberta import fill_slots_roberta

results = fill_slots_roberta(
    sentence="Do you like baseball?",
    top_k=10,
    difficulty="A1",        # or None to disable CEFR filter
    device="cpu",           # "cuda", "mps", or "cpu"
    min_semantic_sim=0.3,   # set to 0.0 to disable semantic filter
)
```

**Parameters**:

| Parameter | Type | Default | Description |
|---|---|---|---|
| `sentence` | `str` | — | Template sentence containing a content-word slot |
| `top_k` | `int` | `10` | Maximum number of results to return |
| `difficulty` | `str \| None` | `None` | CEFR ceiling (`"A1"` through `"C2"`), or `None` to disable |
| `device` | `str` | `"cpu"` | Compute device passed to the HuggingFace pipeline |
| `min_semantic_sim` | `float` | `0.3` | Minimum MiniLM cosine similarity between the original slot word and each candidate. Rejects words from unrelated semantic groups. Set to `0.0` to disable. |

**Returns**: `list[dict]`, each entry containing:

| Key | Type | Description |
|---|---|---|
| `text` | str | Full generated sentence with the replacement word |
| `slot_word` | str | The original word that was replaced |
| `replacement` | str | The predicted replacement word |
| `bert_score` | float | RoBERTa fill-mask confidence score (0–1) |
| `semantic_sim` | float | MiniLM cosine similarity to the original slot word (0–1) |
| `cefr_level` | str | CEFR-J level of the replacement word, or `"—"` if not in vocabulary |

Returns an empty list if no slot is found or all predictions are filtered out.

## How It Works

```
sentence
    │
    ▼
_find_slot()              ← reuses find_slots() from slot_filler.py
    │                       selects the highest-priority content word
    ▼
embed original slot word  ← _embed_word() from slot_filler.py (MiniLM)
    │
    ▼
build masked sentence     ← replaces slot token with <mask>
    │
    ▼
roberta-base fill-mask    ← requests top max(top_k * 10, 100) predictions
    │
    ▼
filter predictions:
  • skip non-alphabetic tokens (punctuation, numbers, multi-word)
  • skip original word and its lemma
  • if difficulty set: skip words absent from CEFR-J or above the cap
  • if min_semantic_sim > 0: skip words whose MiniLM similarity to the
    original slot word is below the threshold
    │
    ▼
return top_k results
```

### CEFR Level Ordering

`A1 < A2 < B1 < B2 < C1 < C2`

A word at level `B1` passes a `B1` cap but is rejected by an `A2` cap.

### Semantic Similarity Filter

Each candidate is embedded with `_embed_word()` (MiniLM, from `slot_filler.py`) and its cosine similarity to the original slot word's lemma embedding is computed. Candidates below `min_semantic_sim` are discarded. This prevents the model from substituting words that are contextually plausible but semantically unrelated to the slot (e.g. predicting `"Edit"` for a sports-noun slot).

### RoBERTa Token Handling

RoBERTa prefixes space-separated tokens with `Ġ` (e.g. `Ġfootball`). The script strips this prefix from both the word string and the reconstructed sentence to produce clean output.

## Lazy Singletons

Both the model pipeline and the CEFR-J lookup table are loaded on first use and cached for the lifetime of the process:

| Singleton | Load trigger | Source |
|---|---|---|
| `_fill_mask` | First call to `fill_slots_roberta()` | HuggingFace `roberta-base` |
| `_cefrj_lookup` | First call with `difficulty` set | `data/interim/cefrj_vocabulary.parquet` |

## Dependencies

| Package | Purpose |
|---|---|
| `transformers` | HuggingFace `fill-mask` pipeline |
| `torch` | Backend for the Transformer model |
| `pandas` | Reading CEFR-J parquet file |
| `slot_filler` (local) | `find_slots()` for slot detection; `_embed_word()` for semantic similarity |

## Relationship to Production Approach

| | RoBERTa MLM (this experiment) | MiniLM+CEFR-J (production) |
|---|---|---|
| Vocabulary source | Model's training corpus | CEFR-J word list |
| Grammar handling | Implicit (learned by model) | Morphological rules in `slot_filler.py` |
| Semantic filtering | MiniLM cosine similarity (`min_semantic_sim`) | Integral to candidate ranking |
| CEFR filtering | Optional post-processing | Integral to candidate generation |
| Latency (single request) | Higher (Transformer inference) | Lower (embedding lookup) |
| Scalability | Degrades at high concurrency | See `load_test_comparison.py` |

See [`load_test_comparison.md`](load_test_comparison.md) for quantitative scalability data comparing both approaches.
