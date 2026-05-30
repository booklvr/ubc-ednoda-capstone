from __future__ import annotations

import sys
from functools import lru_cache
from pathlib import Path
from typing import Optional

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "scripts" / "modeling"))
sys.path.insert(0, str(REPO_ROOT / "src"))

import numpy as np
import pandas as pd
import spacy
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from sentence_transformers import SentenceTransformer
from transformers import pipeline as hf_pipeline

VOCAB_PATH = REPO_ROOT / "data" / "interim" / "cefrj_vocabulary.parquet"
ROBERTA_MODEL = "roberta-base"
MINILM_MODEL = "all-MiniLM-L6-v2"
CEFR_ORDER = ["A1", "A2", "B1", "B2", "C1", "C2"]

_POS_MAP = {"NOUN": "noun", "ADJ": "adjective", "ADV": "adverb"}
_SLOT_PRIORITY = [
    ("NOUN", {"dobj", "pobj", "attr", "oprd", "dative"}),
    ("NOUN", {"nsubj", "nsubjpass"}),
    ("ADJ",  {"amod", "acomp"}),
    ("ADV",  {"advmod"}),
]
_SKIP_LEMMAS = {
    "i", "you", "he", "she", "it", "we", "they", "me", "him", "her", "us", "them",
    "my", "your", "his", "its", "our", "their",
    "be", "do", "have", "can", "will", "would", "could", "should", "may", "might",
    "this", "that", "these", "those", "there",
    "a", "an", "the",
}

app = FastAPI(
    title="Ednoda ESL Sentence Generator",
    description="RoBERTa-based slot filling for CEFR-aligned ESL sentence variation.",
    version="1.0.0",
)

app.mount("/static", StaticFiles(directory=Path(__file__).parent / "static"), name="static")

_fill_mask = None
_minilm: Optional[SentenceTransformer] = None
_cefrj_lookup: Optional[dict] = None
_nlp = None


@app.exception_handler(Exception)
async def global_exception_handler(request: Request, exc: Exception):
    return JSONResponse(status_code=500, content={"detail": str(exc)})


def _get_nlp():
    global _nlp
    if _nlp is None:
        _nlp = spacy.load("en_core_web_sm")
    return _nlp


def _get_fill_mask():
    global _fill_mask
    if _fill_mask is None:
        _fill_mask = hf_pipeline("fill-mask", model=ROBERTA_MODEL)
    return _fill_mask


def _get_minilm() -> SentenceTransformer:
    global _minilm
    if _minilm is None:
        _minilm = SentenceTransformer(MINILM_MODEL)
    return _minilm


@lru_cache(maxsize=4096)
def _embed_word(word: str) -> np.ndarray:
    emb = _get_minilm().encode([word], normalize_embeddings=True, convert_to_numpy=True)
    return emb[0]


def _get_cefrj_lookup() -> dict:
    global _cefrj_lookup
    if _cefrj_lookup is None:
        if not VOCAB_PATH.exists():
            raise RuntimeError(f"CEFR-J vocabulary not found at {VOCAB_PATH}. Run the build pipeline first.")
        df = pd.read_parquet(VOCAB_PATH)
        _cefrj_lookup = dict(zip(df["lemma"].str.lower(), df["cefr_level"]))
    return _cefrj_lookup


def _find_slot(sentence: str):
    nlp = _get_nlp()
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
            if pos_tag == "ADV" and token.head != root_token:
                continue
            candidates.append((token, _POS_MAP[pos_tag]))
        if candidates:
            return candidates[0]
    return None


class FillRequest(BaseModel):
    sentence: str = Field(..., example="Do you like baseball?")
    difficulty: Optional[str] = Field(None, example="A1", description="Target CEFR level. Leave empty for no filter.")
    top_k: int = Field(10, ge=1, le=30, description="Number of results to return.")
    min_sim: float = Field(0.3, ge=0.0, le=1.0, description="Minimum semantic similarity to original slot word.")


class FillResult(BaseModel):
    text: str
    slot_word: str
    replacement: str
    bert_score: float
    semantic_sim: float
    cefr_level: str


class HealthResponse(BaseModel):
    status: str
    vocab_loaded: bool
    vocab_path: str


@app.get("/", include_in_schema=False)
def root():
    return FileResponse(Path(__file__).parent / "static" / "index.html")


@app.get("/health", response_model=HealthResponse, tags=["System"])
def health():
    return HealthResponse(
        status="ok",
        vocab_loaded=VOCAB_PATH.exists(),
        vocab_path=str(VOCAB_PATH),
    )


@app.post("/api/fill", response_model=list[FillResult], tags=["Generation"])
def fill_slots(req: FillRequest):
    if req.difficulty and req.difficulty not in CEFR_ORDER:
        raise HTTPException(status_code=400, detail=f"Invalid CEFR level '{req.difficulty}'. Must be one of {CEFR_ORDER}.")

    slot = _find_slot(req.sentence)
    if slot is None:
        raise HTTPException(status_code=422, detail="No replaceable content-word slot found in this sentence.")

    token, _ = slot
    orig_emb = _embed_word(token.lemma_.lower())
    masked = req.sentence[:token.idx] + "<mask>" + req.sentence[token.idx + len(token.text):]

    pipe = _get_fill_mask()
    raw_preds = pipe(masked, top_k=max(req.top_k * 10, 100))

    cefrj = _get_cefrj_lookup() if req.difficulty else {}
    max_cefr_idx = CEFR_ORDER.index(req.difficulty) if req.difficulty and req.difficulty in CEFR_ORDER else None

    results: list[FillResult] = []
    for pred in raw_preds:
        word = pred["token_str"].strip().lstrip("Ġ")
        word_lower = word.lower()

        if not word_lower.isalpha():
            continue
        if word_lower in {token.text.lower(), token.lemma_.lower()}:
            continue

        cefr_of_word = cefrj.get(word_lower)
        if max_cefr_idx is not None:
            if cefr_of_word is None:
                continue
            if CEFR_ORDER.index(cefr_of_word) > max_cefr_idx:
                continue

        cand_emb = _embed_word(word_lower)
        sem_sim = float(orig_emb @ cand_emb)
        if sem_sim < req.min_sim:
            continue

        new_text = req.sentence[:token.idx] + word + req.sentence[token.idx + len(token.text):]
        results.append(
            FillResult(
                text=new_text,
                slot_word=token.text,
                replacement=word,
                bert_score=round(pred["score"], 4),
                semantic_sim=round(sem_sim, 3),
                cefr_level=cefr_of_word or "—",
            )
        )

        if len(results) >= req.top_k:
            break

    return results


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("app:app", host="127.0.0.1", port=8000, reload=True)
