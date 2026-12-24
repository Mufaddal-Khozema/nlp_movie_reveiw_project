"""Export the latest analysis layer from SQLite to web/data.js.

Implemented in phase M5. Until then ``export()`` fails with an actionable
message; ``python build_site.py --mock`` copies the design fixture instead.
"""
from __future__ import annotations

from pathlib import Path


def export(
    *,
    split_reviews: bool = False,
    web_dir: str | Path | None = None,
) -> Path:
    """Write ``web/data.js`` from ``data/reviews.db`` (not implemented yet)."""
    raise RuntimeError(
        "No analysis yet - the NLP pipeline (phase M5) has not been implemented. "
        "Use `python build_site.py --mock` for the design fixture, or initialise/"
        "populate the pipeline first."
    )
