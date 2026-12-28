"""Unified CLI for discovery, IMDb scraping, Letterboxd scraping, and status.

Usage::

    python -m scraper.run --discover
    python -m scraper.run --imdb tt19719976
    python -m scraper.run --imdb all --min-votes 50
    python -m scraper.run --lb joyland-2022
    python -m scraper.run --lb all
    python -m scraper.run --status
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

from scraper.browser import BlockedError, DomainPacer
from scraper.config import db_path
from scraper.discover import run_discovery
from scraper.imdb import backfill_episode_metadata, reparse_imdb_reviews, scrape_imdb_reviews
from scraper.letterboxd import reparse_letterboxd_reviews, scrape_letterboxd_reviews
from scraper.store import connect, init_db


def _print_status(conn) -> None:
    titles_total = conn.execute("SELECT COUNT(*) FROM titles").fetchone()[0]
    titles_active = conn.execute("SELECT COUNT(*) FROM titles WHERE active = 1").fetchone()[0]
    reviews_total = conn.execute("SELECT COUNT(*) FROM reviews").fetchone()[0]
    by_source = conn.execute(
        "SELECT source, COUNT(*) AS n FROM reviews GROUP BY source ORDER BY source"
    ).fetchall()
    done_imdb = conn.execute(
        "SELECT COUNT(*) FROM scrape_state WHERE source='imdb' AND title_id != '__listing__' AND done=1"
    ).fetchone()[0]
    done_lb = conn.execute(
        "SELECT COUNT(*) FROM scrape_state WHERE source='letterboxd' AND title_id != '__listing__' AND done=1"
    ).fetchone()[0]
    print(f"Titles: {titles_total} total ({titles_active} active)")
    print(f"Reviews: {reviews_total} total " + ", ".join(f"{r['source']}={r['n']}" for r in by_source))
    print(f"Completed scrape_state: imdb={done_imdb}, letterboxd={done_lb}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m scraper.run")
    parser.add_argument("--db", type=Path, default=None, help="Override SQLite DB path")
    parser.add_argument("--discover", action="store_true", help="Paginate IMDb & Letterboxd listing URLs")
    parser.add_argument("--skip-lb-enrich", action="store_true", help="Skip Letterboxd film-page enrichment during discovery")
    parser.add_argument("--imdb", type=str, default=None, help="Scrape IMDb reviews for <title_id|all>")
    parser.add_argument("--lb", type=str, default=None, help="Scrape Letterboxd reviews for <title_id|slug|all>")
    parser.add_argument("--limit", type=int, default=None, help="Max titles to process in batch mode")
    parser.add_argument("--min-votes", type=int, default=0, help="Minimum imdb_votes filter for --imdb all")
    parser.add_argument("--reparse", action="store_true", help="Rebuild reviews from saved raw snapshots")
    parser.add_argument("--force-playwright", action="store_true", help="Force Playwright fallback for Letterboxd")
    parser.add_argument(
        "--backfill-episodes",
        action="store_true",
        help="Fill imdb_type + parent-series/season/episode columns from raw listing snapshots",
    )
    parser.add_argument("--status", action="store_true", help="Print corpus and scrape progress")
    args = parser.parse_args(argv)

    target_db = args.db or db_path()
    conn = connect(target_db)
    init_db(conn)

    try:
        if args.backfill_episodes:
            summary = backfill_episode_metadata(conn, fetch_missing=True)
            print("Episode backfill:", summary)

        if args.status and not (args.discover or args.imdb or args.lb):
            _print_status(conn)
            return 0

        if args.discover:
            summary = run_discovery(conn, skip_lb_enrich=args.skip_lb_enrich)
            print("Discovery summary:", summary)

        if args.imdb:
            pacer = DomainPacer(min_delay=0.8, max_delay=1.8)
            if args.imdb == "all":
                rows = conn.execute(
                    """
                    SELECT t.id, t.imdb_id
                    FROM titles t
                    LEFT JOIN scrape_state s ON s.source = 'imdb' AND s.title_id = t.id
                    WHERE t.active = 1
                      AND t.imdb_id IS NOT NULL
                      AND COALESCE(t.imdb_votes, 0) >= ?
                      AND COALESCE(s.done, 0) = 0
                    ORDER BY COALESCE(t.imdb_votes, 0) DESC
                    """,
                    (args.min_votes,),
                ).fetchall()
                if args.limit:
                    rows = rows[: args.limit]
                print(f"IMDb batch: {len(rows)} titles queued")
                for idx, r in enumerate(rows, 1):
                    try:
                        if args.reparse:
                            res = reparse_imdb_reviews(conn, r["id"])
                        else:
                            res = scrape_imdb_reviews(conn, r["id"], imdb_id=r["imdb_id"], pacer=pacer)
                        print(f"[{idx}/{len(rows)}] {r['id']}: {res}", flush=True)
                    except BlockedError as exc:
                        print(f"[{idx}/{len(rows)}] BLOCKED {r['id']}: {exc}", file=sys.stderr)
                        break
                    except Exception as exc:
                        print(f"[{idx}/{len(rows)}] ERROR {r['id']}: {exc}", file=sys.stderr)
            else:
                tid = args.imdb
                if args.reparse:
                    res = reparse_imdb_reviews(conn, tid)
                else:
                    res = scrape_imdb_reviews(conn, tid, pacer=pacer)
                print(f"IMDb {tid}: {res}")

        if args.lb:
            pacer = DomainPacer(min_delay=1.5, max_delay=2.8)
            if args.lb == "all":
                rows = conn.execute(
                    """
                    SELECT t.id, t.letterboxd_slug
                    FROM titles t
                    LEFT JOIN scrape_state s ON s.source = 'letterboxd' AND s.title_id = t.id
                    WHERE t.active = 1
                      AND t.letterboxd_slug IS NOT NULL
                      AND COALESCE(s.done, 0) = 0
                    ORDER BY COALESCE(t.imdb_votes, 0) DESC, t.release_year DESC
                    """
                ).fetchall()
                if args.limit:
                    rows = rows[: args.limit]
                print(f"Letterboxd batch: {len(rows)} titles queued")
                for idx, r in enumerate(rows, 1):
                    try:
                        if args.reparse:
                            res = reparse_letterboxd_reviews(conn, r["id"], r["letterboxd_slug"])
                        else:
                            res = scrape_letterboxd_reviews(
                                conn,
                                r["id"],
                                r["letterboxd_slug"],
                                pacer=pacer,
                                force_playwright=args.force_playwright,
                            )
                        print(f"[{idx}/{len(rows)}] {r['id']} ({r['letterboxd_slug']}): {res}", flush=True)
                    except BlockedError as exc:
                        print(f"[{idx}/{len(rows)}] BLOCKED {r['id']}: {exc}", file=sys.stderr)
                        break
                    except Exception as exc:
                        print(f"[{idx}/{len(rows)}] ERROR {r['id']}: {exc}", file=sys.stderr)
            else:
                # Allow passing either title_id ('tt...' / 'lb:...') or raw slug
                row = conn.execute(
                    "SELECT id, letterboxd_slug FROM titles WHERE id = ? OR letterboxd_slug = ?",
                    (args.lb, args.lb),
                ).fetchone()
                tid = row["id"] if row else f"lb:{args.lb}"
                slug = (row["letterboxd_slug"] if row else None) or args.lb.removeprefix("lb:")
                if args.reparse:
                    res = reparse_letterboxd_reviews(conn, tid, slug)
                else:
                    res = scrape_letterboxd_reviews(
                        conn,
                        tid,
                        slug,
                        pacer=pacer,
                        force_playwright=args.force_playwright,
                    )
                print(f"Letterboxd {tid} ({slug}): {res}")

        if args.status:
            _print_status(conn)
        return 0
    finally:
        conn.close()


if __name__ == "__main__":
    raise SystemExit(main())
