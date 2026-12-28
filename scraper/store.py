"""SQLite storage layer for the Pakistani film & TV review corpus.

One database (``data/reviews.db``, WAL mode) with three logical layers:

* raw scrape data      -> ``titles``, ``reviews``
* scrape bookkeeping   -> ``scrape_runs``, ``scrape_state``
* analysis outputs     -> ``analysis_runs`` + every table keyed by ``run_id``

CLI::

    python -m scraper.store init
    python -m scraper.store status
    python -m scraper.store reset-analysis

Use ``--db PATH`` (or the ``REVIEWS_DB`` environment variable) to target a
different database file.
"""
from __future__ import annotations

import argparse
import json
import os
import sqlite3
import sys
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Iterator, Mapping, Sequence

from scraper.config import db_path

DEFAULT_DB = db_path()
SCHEMA_VERSION = "4"

TITLE_COLUMNS = (
    "id",
    "title",
    "original_title",
    "type",
    "imdb_type",
    "parent_series_id",
    "parent_series_title",
    "season_number",
    "episode_number",
    "release_year",
    "languages",
    "genres",
    "runtime_min",
    "imdb_id",
    "imdb_rating",
    "imdb_votes",
    "imdb_review_total",
    "letterboxd_slug",
    "letterboxd_rating",
    "letterboxd_reviews",
    "poster_url",
    "synopsis",
    "discovered_via",
    "active",
)

REVIEW_COLUMNS = (
    "title_id",
    "source",
    "source_review_id",
    "author",
    "author_id",
    "rating",
    "rating_raw",
    "review_date",
    "summary",
    "body",
    "word_count",
    "lang",
    "helpful_votes",
    "permalink",
    "scraped_at",
)

ANALYSIS_TABLES = (
    "aspect_mentions",
    "opinions",
    "ngrams",
    "reviewer_profiles",
    "segments",
    "title_themes",
    "themes",
    "title_coords",
    "similarity",
    "aspects",
    "analysis_runs",
)

ALL_TABLES = (
    "schema_meta",
    "titles",
    "reviews",
    "scrape_runs",
    "scrape_state",
    *reversed(ANALYSIS_TABLES),
)

SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS schema_meta (
  key   TEXT PRIMARY KEY,
  value TEXT
);

-- 3.1 Raw + metadata ---------------------------------------------------------

CREATE TABLE IF NOT EXISTS titles (
  id                TEXT PRIMARY KEY,          -- 'ttXXXXXXX' or 'lb:<slug>'
  title             TEXT NOT NULL,
  original_title    TEXT,
  type              TEXT NOT NULL CHECK (type IN ('movie','show')),
  imdb_type         TEXT,                      -- raw IMDb titleType id: movie, tvSeries, tvEpisode, ...
  parent_series_id  TEXT,                      -- IMDb id of the parent series when this row is an episode
  parent_series_title TEXT,                    -- parent series display title
  season_number     INTEGER,                   -- season number for episodes
  episode_number    INTEGER,                   -- episode number within the season
  release_year      INTEGER,
  languages         TEXT,                      -- JSON array e.g. ["ur","pa"]
  genres            TEXT,                      -- JSON array
  runtime_min       INTEGER,
  imdb_id           TEXT,
  imdb_rating       REAL,
  imdb_votes        INTEGER,
  imdb_review_total INTEGER,
  letterboxd_slug   TEXT,
  letterboxd_rating REAL,
  letterboxd_reviews INTEGER,
  poster_url        TEXT,
  synopsis          TEXT,
  discovered_via    TEXT,
  active            INTEGER DEFAULT 1
);

CREATE TABLE IF NOT EXISTS reviews (
  id               INTEGER PRIMARY KEY AUTOINCREMENT,
  title_id         TEXT NOT NULL REFERENCES titles(id),
  source           TEXT NOT NULL CHECK (source IN ('imdb','letterboxd')),
  source_review_id TEXT NOT NULL,
  author           TEXT,
  author_id        TEXT,
  rating           REAL,                       -- normalized 0-10
  rating_raw       TEXT,
  review_date      TEXT,                       -- ISO date
  summary          TEXT,
  body             TEXT NOT NULL,
  word_count       INTEGER,
  lang             TEXT,                       -- en | ur-roman | mixed | ur-arabic
  helpful_votes    INTEGER,
  permalink        TEXT,
  scraped_at       TEXT NOT NULL,
  UNIQUE (source, source_review_id)
);

CREATE INDEX IF NOT EXISTS idx_reviews_title ON reviews(title_id, source);
CREATE INDEX IF NOT EXISTS idx_reviews_author ON reviews(author_id);

CREATE TABLE IF NOT EXISTS scrape_runs (
  id          INTEGER PRIMARY KEY AUTOINCREMENT,
  source      TEXT,
  title_id    TEXT,
  started_at  TEXT,
  finished_at TEXT,
  pages       INTEGER,
  reviews_new INTEGER,
  status      TEXT,                            -- ok | blocked | error | exhausted
  note        TEXT
);

CREATE TABLE IF NOT EXISTS scrape_state (
  source      TEXT,
  title_id    TEXT,
  next_page   INTEGER DEFAULT 1,
  pages_done  INTEGER DEFAULT 0,
  reviews_done INTEGER DEFAULT 0,
  done        INTEGER DEFAULT 0,
  updated_at  TEXT,
  PRIMARY KEY (source, title_id)
);

-- 3.2 Analysis layer ---------------------------------------------------------

CREATE TABLE IF NOT EXISTS analysis_runs (
  run_id      INTEGER PRIMARY KEY AUTOINCREMENT,
  stage       TEXT,
  started_at  TEXT,
  finished_at TEXT,
  params      TEXT
);

CREATE TABLE IF NOT EXISTS ngrams (
  run_id    INTEGER,
  title_id  TEXT,                              -- '__corpus__' for global
  n         INTEGER CHECK (n IN (1,2,3)),
  term      TEXT,
  count     INTEGER,
  doc_freq  INTEGER,
  tfidf     REAL,
  log_odds  REAL,
  PRIMARY KEY (run_id, title_id, n, term)
);

CREATE TABLE IF NOT EXISTS aspects (
  run_id    INTEGER,
  aspect_id INTEGER,
  canonical TEXT,
  aliases   TEXT,
  seed      INTEGER,
  PRIMARY KEY (run_id, aspect_id)
);

CREATE TABLE IF NOT EXISTS aspect_mentions (
  run_id     INTEGER,
  review_id  INTEGER,
  title_id   TEXT,
  aspect_id  INTEGER,
  matched_term TEXT,
  sentence   TEXT,
  polarity   REAL,
  confidence REAL,
  method     TEXT
);

CREATE INDEX IF NOT EXISTS idx_mentions_run_title
  ON aspect_mentions(run_id, title_id, aspect_id);

CREATE TABLE IF NOT EXISTS opinions (
  run_id      INTEGER,
  review_id   INTEGER,
  title_id    TEXT,
  aspect_id   INTEGER,
  aspect_term TEXT,
  opinion_term TEXT,
  polarity    REAL,
  relation    TEXT,
  sentence    TEXT
);

CREATE INDEX IF NOT EXISTS idx_opinions_run_aspect
  ON opinions(run_id, aspect_id, title_id);

CREATE TABLE IF NOT EXISTS reviewer_profiles (
  run_id          INTEGER,
  author_key      TEXT,
  titles_reviewed INTEGER,
  reviews_written INTEGER,
  mean_rating     REAL,
  std_rating      REAL,
  technical_score REAL,
  story_score     REAL,
  sentiment_mean  REAL,
  polarity_spread REAL,
  segment_id      INTEGER,
  PRIMARY KEY (run_id, author_key)
);

CREATE TABLE IF NOT EXISTS segments (
  run_id      INTEGER,
  segment_id  INTEGER,
  label       TEXT,
  description TEXT,
  size        INTEGER,
  top_terms   TEXT,
  centroid    TEXT,
  silhouette  REAL,
  PRIMARY KEY (run_id, segment_id)
);

CREATE TABLE IF NOT EXISTS themes (
  run_id     INTEGER,
  model      TEXT NOT NULL DEFAULT 'nmf',
  title_id   TEXT NOT NULL DEFAULT '',
  theme_id   INTEGER,
  label      TEXT,
  top_terms  TEXT,
  coherence  REAL,
  PRIMARY KEY (run_id, model, title_id, theme_id)
);

CREATE TABLE IF NOT EXISTS title_themes (
  run_id   INTEGER,
  model    TEXT NOT NULL DEFAULT 'nmf',
  title_id TEXT,
  theme_id INTEGER,
  weight   REAL,
  PRIMARY KEY (run_id, model, title_id, theme_id)
);

CREATE TABLE IF NOT EXISTS similarity (
  run_id INTEGER,
  a      TEXT,
  b      TEXT,
  score  REAL,
  method TEXT,
  PRIMARY KEY (run_id, a, b, method)
);

CREATE TABLE IF NOT EXISTS title_coords (
  run_id   INTEGER,
  title_id TEXT,
  x        REAL,
  y        REAL,
  cluster  INTEGER,
  method   TEXT,
  PRIMARY KEY (run_id, title_id, method)
);

CREATE INDEX IF NOT EXISTS idx_ngrams_title ON ngrams(run_id, title_id, n);
CREATE INDEX IF NOT EXISTS idx_title_themes_title ON title_themes(run_id, model, title_id);
CREATE INDEX IF NOT EXISTS idx_similarity_a ON similarity(run_id, a, method);
"""


# ---------------------------------------------------------------------------
# Connection / schema
# ---------------------------------------------------------------------------

def utcnow() -> str:
    """UTC timestamp in ISO-8601 form (seconds precision, trailing Z)."""
    return (
        datetime.now(timezone.utc)
        .replace(microsecond=0)
        .isoformat()
        .replace("+00:00", "Z")
    )


def connect(path: str | os.PathLike[str] | None = None) -> sqlite3.Connection:
    """Open a connection with WAL, foreign keys and Row factory enabled."""
    target = Path(path) if path else DEFAULT_DB
    if str(target) != ":memory:":
        target.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(target), timeout=30)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA foreign_keys=ON")
    conn.execute("PRAGMA busy_timeout=30000")
    return conn


_TITLE_MIGRATION_COLUMNS = {
    "imdb_type": "TEXT",
    "parent_series_id": "TEXT",
    "parent_series_title": "TEXT",
    "season_number": "INTEGER",
    "episode_number": "INTEGER",
}


def _migrate_titles(conn: sqlite3.Connection) -> None:
    """Add episode-differentiator columns to pre-v2 ``titles`` tables."""
    existing = {
        str(r[1]) for r in conn.execute("PRAGMA table_info(titles)").fetchall()
    }
    if not existing:
        return
    for column, decl in _TITLE_MIGRATION_COLUMNS.items():
        if column not in existing:
            conn.execute(f"ALTER TABLE titles ADD COLUMN {column} {decl}")


def _migrate_themes(conn: sqlite3.Connection) -> None:
    """Rebuild pre-v4 theme tables, whose keys lacked the per-title scope.

    Theme rows are derived analysis output and are cheap to regenerate; older
    tables cannot hold per-title NMF / Top2Vec / BERTopic themes because their
    primary keys lacked ``model`` and/or ``title_id``.
    """
    cols = {
        str(r[1]) for r in conn.execute("PRAGMA table_info(themes)").fetchall()
    }
    if cols and "title_id" not in cols:
        conn.executescript(
            "DROP INDEX IF EXISTS idx_title_themes_title;"
            "DROP TABLE IF EXISTS title_themes;"
            "DROP TABLE IF EXISTS themes;"
        )
        conn.executescript(SCHEMA_SQL)


def init_db(conn: sqlite3.Connection | None = None) -> None:
    """Create every table/index if missing and apply additive column migrations."""
    owns = conn is None
    if owns:
        conn = connect()
    try:
        _migrate_titles(conn)
        _migrate_themes(conn)
        conn.executescript(SCHEMA_SQL)
        conn.execute(
            "INSERT INTO schema_meta(key, value) VALUES('schema_version', ?) "
            "ON CONFLICT(key) DO UPDATE SET value = excluded.value",
            (SCHEMA_VERSION,),
        )
        conn.commit()
    finally:
        if owns:
            conn.close()


def _json_field(value: Any) -> Any:
    if isinstance(value, (list, tuple, dict)):
        return json.dumps(value, ensure_ascii=False)
    return value


# ---------------------------------------------------------------------------
# Titles / reviews
# ---------------------------------------------------------------------------

def upsert_titles(
    conn: sqlite3.Connection,
    titles: Iterable[Mapping[str, Any]],
    commit: bool = True,
) -> int:
    """Insert or update title rows, updating only columns present in each dict.

    ``id``, ``title`` and ``type`` are required for every row. Existing rows
    keep their values for columns that are not supplied.
    """
    count = 0
    for raw in titles:
        row = dict(raw)
        missing = [k for k in ("id", "title", "type") if not row.get(k)]
        if missing:
            raise ValueError(f"Title row missing required field(s): {missing}")
        bad = [k for k in row if k not in TITLE_COLUMNS]
        if bad:
            raise ValueError(f"Unknown title column(s): {bad}")
        if row["type"] not in ("movie", "show"):
            raise ValueError(
                f"Title {row['id']!r}: type must be 'movie' or 'show', got {row['type']!r}"
            )
        row["id"] = str(row["id"]).strip()
        row["title"] = str(row["title"]).strip()
        for key in ("languages", "genres"):
            if key in row:
                row[key] = _json_field(row[key])
        if "active" in row:
            row["active"] = 1 if row["active"] else 0

        columns = list(row.keys())
        placeholders = ", ".join("?" for _ in columns)
        updates = ", ".join(
            f"{col} = excluded.{col}" for col in columns if col != "id"
        )
        sql = (
            f"INSERT INTO titles ({', '.join(columns)}) VALUES ({placeholders}) "
            f"ON CONFLICT(id) DO UPDATE SET {updates}"
        )
        conn.execute(sql, [row[c] for c in columns])
        count += 1
    if commit:
        conn.commit()
    return count


def insert_reviews(
    conn: sqlite3.Connection,
    reviews: Iterable[Mapping[str, Any]],
    commit: bool = True,
) -> dict[str, int]:
    """Insert review rows, ignoring duplicates on ``(source, source_review_id)``.

    Returns ``{"seen": n, "inserted": new, "duplicates": n - new}``.
    """
    seen = 0
    inserted = 0
    now = utcnow()
    for raw in reviews:
        row = dict(raw)
        bad = [k for k in row if k not in REVIEW_COLUMNS]
        if bad:
            raise ValueError(f"Unknown review column(s): {bad}")
        for required in ("title_id", "source", "source_review_id", "body"):
            if required not in row or row[required] is None:
                raise ValueError(f"Review row missing required field {required!r}")
        if row["source"] not in ("imdb", "letterboxd"):
            raise ValueError(f"Invalid review source: {row['source']!r}")
        row["source_review_id"] = str(row["source_review_id"])
        row["body"] = str(row["body"])
        if not row.get("scraped_at"):
            row["scraped_at"] = now
        if row.get("word_count") is None:
            row["word_count"] = len(row["body"].split())

        # Use the full column list so defaults / NULLs are explicit.
        cols = [c for c in REVIEW_COLUMNS if c in row]
        placeholders = ", ".join("?" for _ in cols)
        sql = (
            f"INSERT INTO reviews ({', '.join(cols)}) VALUES ({placeholders}) "
            "ON CONFLICT(source, source_review_id) DO NOTHING"
        )
        cur = conn.execute(sql, [row[c] for c in cols])
        seen += 1
        if cur.rowcount > 0:
            inserted += 1
    if commit:
        conn.commit()
    return {"seen": seen, "inserted": inserted, "duplicates": seen - inserted}


# ---------------------------------------------------------------------------
# Scrape state / runs
# ---------------------------------------------------------------------------

_STATE_DEFAULTS = {
    "next_page": 1,
    "pages_done": 0,
    "reviews_done": 0,
    "done": 0,
    "updated_at": None,
}


def get_state(
    conn: sqlite3.Connection, source: str, title_id: str
) -> dict[str, Any]:
    """Return the scrape cursor for ``(source, title_id)`` (defaults if absent)."""
    row = conn.execute(
        "SELECT next_page, pages_done, reviews_done, done, updated_at "
        "FROM scrape_state WHERE source = ? AND title_id = ?",
        (source, title_id),
    ).fetchone()
    if row is None:
        return dict(_STATE_DEFAULTS)
    return dict(row)


def set_state(
    conn: sqlite3.Connection,
    source: str,
    title_id: str,
    *,
    next_page: int | None = None,
    pages_done: int | None = None,
    reviews_done: int | None = None,
    done: int | bool | None = None,
    commit: bool = True,
) -> dict[str, Any]:
    """Update the scrape cursor; unspecified fields keep their existing values."""
    state = get_state(conn, source, title_id)
    if next_page is not None:
        state["next_page"] = int(next_page)
    if pages_done is not None:
        state["pages_done"] = int(pages_done)
    if reviews_done is not None:
        state["reviews_done"] = int(reviews_done)
    if done is not None:
        state["done"] = 1 if done else 0
    state["updated_at"] = utcnow()
    conn.execute(
        "INSERT INTO scrape_state "
        "(source, title_id, next_page, pages_done, reviews_done, done, updated_at) "
        "VALUES (?, ?, ?, ?, ?, ?, ?) "
        "ON CONFLICT(source, title_id) DO UPDATE SET "
        "next_page = excluded.next_page, pages_done = excluded.pages_done, "
        "reviews_done = excluded.reviews_done, done = excluded.done, "
        "updated_at = excluded.updated_at",
        (
            source,
            title_id,
            state["next_page"],
            state["pages_done"],
            state["reviews_done"],
            state["done"],
            state["updated_at"],
        ),
    )
    if commit:
        conn.commit()
    return state


def start_run(
    conn: sqlite3.Connection, source: str, title_id: str, *, commit: bool = True
) -> int:
    """Open a ``scrape_runs`` row with status 'running' and return its id."""
    cur = conn.execute(
        "INSERT INTO scrape_runs (source, title_id, started_at, status) "
        "VALUES (?, ?, ?, 'running')",
        (source, title_id, utcnow()),
    )
    if commit:
        conn.commit()
    return int(cur.lastrowid)


def finish_run(
    conn: sqlite3.Connection,
    run_id: int,
    *,
    status: str = "ok",
    pages: int = 0,
    reviews_new: int = 0,
    note: str | None = None,
    commit: bool = True,
) -> None:
    """Close a ``scrape_runs`` row with final counters and status."""
    allowed = {"ok", "blocked", "error", "exhausted"}
    if status not in allowed:
        raise ValueError(f"status must be one of {sorted(allowed)}, got {status!r}")
    conn.execute(
        "UPDATE scrape_runs SET finished_at = ?, pages = ?, reviews_new = ?, "
        "status = ?, note = ? WHERE id = ?",
        (utcnow(), int(pages), int(reviews_new), status, note, int(run_id)),
    )
    if commit:
        conn.commit()


# ---------------------------------------------------------------------------
# Analysis runs
# ---------------------------------------------------------------------------

@contextmanager
def analysis_run(
    conn: sqlite3.Connection,
    stage: str,
    params: Mapping[str, Any] | None = None,
) -> Iterator[int]:
    """Context manager that records a stage execution in ``analysis_runs``.

    Yields the new ``run_id``. Commits on success, rolls back uncommitted work
    on exception and always stamps ``finished_at``.
    """
    params_json = (
        json.dumps(dict(params), sort_keys=True, ensure_ascii=False, default=str)
        if params is not None
        else None
    )
    cur = conn.execute(
        "INSERT INTO analysis_runs (stage, started_at, params) VALUES (?, ?, ?)",
        (stage, utcnow(), params_json),
    )
    run_id = int(cur.lastrowid)
    conn.commit()
    try:
        yield run_id
    except BaseException:
        conn.rollback()
        conn.execute(
            "UPDATE analysis_runs SET finished_at = ? WHERE run_id = ?",
            (utcnow(), run_id),
        )
        conn.commit()
        raise
    else:
        conn.execute(
            "UPDATE analysis_runs SET finished_at = ? WHERE run_id = ?",
            (utcnow(), run_id),
        )
        conn.commit()


def latest_run(conn: sqlite3.Connection, stage: str | None = None) -> int | None:
    """Latest completed ``run_id`` (optionally for one stage)."""
    if stage:
        row = conn.execute(
            "SELECT run_id FROM analysis_runs WHERE stage = ? AND finished_at IS NOT NULL "
            "ORDER BY run_id DESC LIMIT 1",
            (stage,),
        ).fetchone()
    else:
        row = conn.execute(
            "SELECT run_id FROM analysis_runs WHERE finished_at IS NOT NULL "
            "ORDER BY run_id DESC LIMIT 1"
        ).fetchone()
    return int(row["run_id"]) if row else None


# ---------------------------------------------------------------------------
# Utilities / CLI
# ---------------------------------------------------------------------------

def table_counts(conn: sqlite3.Connection) -> dict[str, int]:
    """Row counts for every user table in the database."""
    names = [
        r[0]
        for r in conn.execute(
            "SELECT name FROM sqlite_master WHERE type = 'table' "
            "AND name NOT LIKE 'sqlite_%' ORDER BY name"
        ).fetchall()
    ]
    return {
        name: int(conn.execute(f'SELECT COUNT(*) FROM "{name}"').fetchone()[0])
        for name in names
    }


def reset_analysis(conn: sqlite3.Connection) -> dict[str, int]:
    """Delete only analysis-layer rows (raw reviews/titles/scrape state stay)."""
    removed: dict[str, int] = {}
    for table in ANALYSIS_TABLES:
        cur = conn.execute(f'DELETE FROM "{table}"')
        removed[table] = cur.rowcount if cur.rowcount is not None else 0
    conn.commit()
    return removed


def _cmd_init(args: argparse.Namespace) -> int:
    target = Path(args.db)
    init_db(connect(target))
    print(f"Initialized database: {target}")
    conn = connect(target)
    try:
        counts = table_counts(conn)
    finally:
        conn.close()
    print(f"Tables: {len(counts)} ({', '.join(sorted(counts))})")
    return 0


def _cmd_status(args: argparse.Namespace) -> int:
    target = Path(args.db)
    if not target.exists():
        print(
            f"Database not found: {target}\n"
            "Run `python -m scraper.store init` first.",
            file=sys.stderr,
        )
        return 1
    conn = connect(target)
    try:
        counts = table_counts(conn)
        print(f"Database: {target}")
        width = max((len(k) for k in counts), default=10)
        for name in sorted(counts):
            print(f"  {name:<{width}}  {counts[name]:>8}")
        # Helpful scrape summary
        state = conn.execute(
            "SELECT COUNT(*) AS total, SUM(done) AS done FROM scrape_state"
        ).fetchone()
        print(
            f"scrape_state: {state['total'] or 0} rows, {state['done'] or 0} done"
        )
        titles = conn.execute(
            "SELECT COUNT(*) AS total, SUM(active) AS active FROM titles"
        ).fetchone()
        print(
            f"titles: {titles['total'] or 0} rows, {titles['active'] or 0} active"
        )
    finally:
        conn.close()
    return 0


def _cmd_reset_analysis(args: argparse.Namespace) -> int:
    target = Path(args.db)
    if not target.exists():
        print(f"Database not found: {target}", file=sys.stderr)
        return 1
    conn = connect(target)
    try:
        removed = reset_analysis(conn)
    finally:
        conn.close()
    print("Cleared analysis layer:")
    for name, count in removed.items():
        print(f"  {name:<18} {count:>8} rows removed")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m scraper.store",
        description="SQLite schema + store helpers for the review corpus.",
    )
    parser.add_argument(
        "--db",
        default=os.environ.get("REVIEWS_DB", str(DEFAULT_DB)),
        help="Path to the SQLite database (default: data/reviews.db).",
    )
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("init", help="Create the schema if missing (idempotent).")
    sub.add_parser("status", help="Print row counts per table.")
    sub.add_parser("reset-analysis", help="Drop analysis-layer rows only.")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    handlers = {
        "init": _cmd_init,
        "status": _cmd_status,
        "reset-analysis": _cmd_reset_analysis,
    }
    return handlers[args.command](args)


if __name__ == "__main__":
    raise SystemExit(main())
