"""Features subpackage — sentence-level feature extraction helpers."""

from .surface import (
    compact_json,
    compute_surface_features,
    count_selected_pos,
    lexical_density_from_pos,
    safe_divide,
    surface_tokens,
    utc_now,
)

__all__ = [
    "compact_json",
    "compute_surface_features",
    "count_selected_pos",
    "lexical_density_from_pos",
    "safe_divide",
    "surface_tokens",
    "utc_now",
]
