"""Canonical processed-table schemas for capstone v1."""

from __future__ import annotations

from typing import Optional

from pydantic import BaseModel, Field


SENTENCES_COLUMNS = [
    "record_id",
    "source_dataset",
    "source_subdataset",
    "source_record_id",
    "text",
    "text_normalized",
    "lang",
    "granularity",
    "cefr_level",
    "cefr_numeric",
    "difficulty_source",
    "topic_hint",
    "grammar_hint",
    "grade_hint",
    "region_hint",
    "node_type",
    "license_label",
    "license_url",
    "is_publicly_redistributable",
    "split",
    "analysis_json",
    "metadata_json",
    "created_at_utc",
]

VOCABULARY_REFERENCE_COLUMNS = [
    "record_id",
    "source_dataset",
    "source_record_id",
    "headword",
    "lemma",
    "surface_form",
    "pos",
    "cefr_level",
    "cefr_numeric",
    "list_name",
    "license_label",
    "license_url",
    "metadata_json",
    "created_at_utc",
]

GRAMMAR_REFERENCE_COLUMNS = [
    "record_id",
    "source_dataset",
    "source_record_id",
    "grammar_item",
    "grammar_description",
    "cefr_level",
    "cefr_numeric",
    "framework",
    "tags_json",
    "examples_json",
    "license_label",
    "license_url",
    "metadata_json",
    "created_at_utc",
]

SOURCE_REGISTRY_COLUMNS = [
    "source_dataset",
    "source_name",
    "source_url",
    "local_raw_path",
    "download_method",
    "ingest_script",
    "license_label",
    "license_url",
    "notes",
    "version_or_commit",
    "last_verified_utc",
    "included_in_v1",
]

LICENSES_COLUMNS = [
    "source_dataset",
    "license_label",
    "license_url",
    "usage_notes",
    "redistribution_notes",
    "verified_from",
    "last_verified_utc",
]

ALLOWED_CEFR_LEVELS = ["A1", "A2", "B1", "B2", "C1", "C2"]


class ImageAsset(BaseModel):
    """A single image extracted from a textbook page."""

    image_id: str
    path: str
    page: int
    caption: Optional[str] = None
    embedding_vector_id: Optional[str] = None


class Unit(BaseModel):
    """One curriculum unit within a textbook."""

    unit_number: int
    title: str
    description: Optional[str] = None
    page_range: Optional[tuple[int, int]] = None
    images: list[ImageAsset] = Field(default_factory=list, exclude=True)


class TextbookMetadata(BaseModel):
    """Bibliographic and structural metadata for a single textbook."""

    title: Optional[str]
    grade_hint: Optional[str]
    country: Optional[str]
    author: Optional[str]
    publisher: Optional[str]
    isbn: Optional[str] = None
    publication_year: Optional[str]
    number_of_units: int
    cover_image_path: Optional[str]
    front_matter: list[str] = []
    back_matter: list[str] = []


class TextbookRecord(BaseModel):
    """Top-level JSONL record representing one fully ingested textbook."""

    textbook_id: str
    metadata: TextbookMetadata
    units: list[Unit]
