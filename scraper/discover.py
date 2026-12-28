"""Title discovery from the two configured listing URLs (IMDb + Letterboxd).

Reads ``config/discovery.yaml`` and paginates both listings to exhaustion,
saving raw snapshots and ``scrape_state`` checkpoints so interrupted runs
resume cleanly. Writes ``data/exports/discovery_report.csv``.
"""
from __future__ import annotations

import csv
import json
import re
import sqlite3
import time
import urllib.parse
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlencode, urlparse, urlunparse

from bs4 import BeautifulSoup

from scraper.browser import (
    BlockedError,
    BrowserSession,
    DomainPacer,
    curl_get,
    save_snapshot,
)
from scraper.config import EXPORTS_DIR, load_discovery
from scraper.imdb import episode_fields_from_title_node, fetch_title_metadata, map_imdb_type
from scraper.letterboxd import LB_BASE, fetch_film_metadata
from scraper.store import (
    finish_run,
    get_state,
    set_state,
    start_run,
    upsert_titles,
)

IMDB_ATS_HASH = "eefe939b5e3591ccea6c1df5967b65b6aa59fa00dc41a1da32781dfcff2d9015"


def _with_count_250(url: str, sort_override: str | None = None) -> str:
    parsed = urlparse(url)
    qs = parse_qs(parsed.query, keep_blank_values=True)
    qs["count"] = ["250"]
    if sort_override:
        qs["sort"] = [sort_override]
    flat = {k: v[0] for k, v in qs.items()}
    return urlunparse(parsed._replace(query=urlencode(flat)))


def _imdb_item_from_next(it: dict[str, Any]) -> dict[str, Any]:
    rt = it.get("runtime")
    return {
        "id": it["titleId"],
        "title": it.get("titleText") or it["titleId"],
        "original_title": it.get("originalTitleText"),
        "type": map_imdb_type((it.get("titleType") or {}).get("id")),
        **episode_fields_from_title_node(it),
        "release_year": it.get("releaseYear"),
        "genres": it.get("genres") or None,
        "runtime_min": int(round(rt / 60)) if isinstance(rt, (int, float)) and rt > 0 else None,
        "imdb_id": it["titleId"],
        "imdb_rating": (it.get("ratingSummary") or {}).get("aggregateRating") or None,
        "imdb_votes": (it.get("ratingSummary") or {}).get("voteCount") or 0,
        "poster_url": (it.get("primaryImage") or {}).get("url") or None,
        "synopsis": it.get("plot") or None,
        "discovered_via": "imdb",
    }


def _imdb_item_from_edge(edge: dict[str, Any]) -> dict[str, Any]:
    t = (edge.get("node") or {}).get("title") or {}
    plot_obj = t.get("plot")
    plot_txt = None
    if isinstance(plot_obj, dict):
        pt = plot_obj.get("plotText")
        if isinstance(pt, dict):
            plot_txt = pt.get("plainText")
    tg = t.get("titleGenres")
    genres = [g.get("text") for g in (tg.get("genres") or []) if g.get("text")] if isinstance(tg, dict) else None
    rt = (t.get("runtime") or {}).get("seconds") if isinstance(t.get("runtime"), dict) else t.get("runtime")
    return {
        "id": t["id"],
        "title": (t.get("titleText") or {}).get("text") or t["id"],
        "original_title": (t.get("originalTitleText") or {}).get("text"),
        "type": map_imdb_type((t.get("titleType") or {}).get("id")),
        **episode_fields_from_title_node(t),
        "release_year": (t.get("releaseYear") or {}).get("year"),
        "genres": genres or None,
        "runtime_min": int(round(rt / 60)) if isinstance(rt, (int, float)) and rt > 0 else None,
        "imdb_id": t["id"],
        "imdb_rating": (t.get("ratingsSummary") or {}).get("aggregateRating"),
        "imdb_votes": (t.get("ratingsSummary") or {}).get("voteCount") or 0,
        "poster_url": (t.get("primaryImage") or {}).get("url"),
        "synopsis": plot_txt,
        "discovered_via": "imdb",
    }


def _paginate_imdb_search(
    browser: BrowserSession,
    listing_url: str,
    *,
    sort_by: str,
    sort_order: str,
    page_offset: int = 0,
    pacer: DomainPacer,
) -> tuple[list[dict[str, Any]], int, bool]:
    """Load page 1 via Playwright, then paginate ``AdvancedTitleSearch`` GraphQL."""
    assert browser.context is not None
    _, html = browser.goto(listing_url)
    m = re.search(r'<script id="__NEXT_DATA__"[^>]*>(.*?)</script>', html, re.S)
    if not m:
        raise RuntimeError(f"Could not find __NEXT_DATA__ on IMDb listing {listing_url}")

    next_data = json.loads(m.group(1))
    tr = next_data["props"]["pageProps"]["searchResults"]["titleResults"]
    items = [_imdb_item_from_next(it) for it in tr.get("titleListItems") or []]
    save_snapshot("imdb", "__listing__", page_offset + 1, json.dumps(tr, ensure_ascii=False), ext="json")

    cur = tr.get("endCursor")
    total = int(tr.get("total") or len(items))
    pages = 1
    hit_es_bug = False

    while cur and len(items) < total and pages < 45:
        pacer.wait("https://caching.graphql.imdb.com/")
        variables = {
            "after": cur,
            "first": 250,
            "locale": "en-US",
            "originCountryConstraint": {"anyPrimaryCountries": ["PK"]},
            "sortBy": sort_by,
            "sortOrder": sort_order,
        }
        ext = json.dumps({"persistedQuery": {"sha256Hash": IMDB_ATS_HASH, "version": 1}}, separators=(",", ":"))
        params = {
            "operationName": "AdvancedTitleSearch",
            "variables": json.dumps(variables, separators=(",", ":")),
            "extensions": ext,
        }
        full_url = "https://caching.graphql.imdb.com/?" + urllib.parse.urlencode(params)
        r = browser.context.request.get(
            full_url,
            headers={
                "origin": "https://www.imdb.com",
                "referer": listing_url,
                "x-imdb-client-name": "imdb-web-next",
            },
        )
        if r.status != 200:
            break
        payload = r.json()
        if payload.get("errors") and not (payload.get("data") or {}).get("advancedTitleSearch"):
            hit_es_bug = True
            break
        ats = (payload.get("data") or {}).get("advancedTitleSearch") or {}
        edges = ats.get("edges") or []
        if not edges:
            break
        pages += 1
        save_snapshot("imdb", "__listing__", page_offset + pages, json.dumps(ats, ensure_ascii=False), ext="json")
        items.extend(_imdb_item_from_edge(e) for e in edges)
        pi = ats.get("pageInfo") or {}
        cur = pi.get("endCursor") if pi.get("hasNextPage") else None

    return items, pages, hit_es_bug


def discover_imdb(
    conn: sqlite3.Connection,
    imdb_list_url: str,
    exclude_ids: set[str],
    *,
    pacer: DomainPacer | None = None,
) -> tuple[list[dict[str, Any]], int]:
    """Discover IMDb titles from ``imdb_list_url`` (with votes-desc fallback if ES cursor errors)."""
    pacer = pacer or DomainPacer(min_delay=0.8, max_delay=1.6)
    run_id = start_run(conn, "imdb", "__listing__")
    all_by_id: dict[str, dict[str, Any]] = {}
    pages_total = 0

    try:
        with BrowserSession(headless=False, pacer=pacer) as browser:
            url_primary = _with_count_250(imdb_list_url)
            items1, p1, hit_bug = _paginate_imdb_search(
                browser,
                url_primary,
                sort_by="RELEASE_DATE",
                sort_order="ASC",
                page_offset=0,
                pacer=pacer,
            )
            pages_total += p1
            for it in items1:
                all_by_id[it["id"]] = it

            # If IMDb's release_date ES cursor fails at 7,500, also walk num_votes,desc
            if hit_bug or len(all_by_id) < 10000:
                url_votes = _with_count_250(imdb_list_url, sort_override="num_votes,desc")
                items2, p2, _ = _paginate_imdb_search(
                    browser,
                    url_votes,
                    sort_by="USER_RATING_COUNT",
                    sort_order="DESC",
                    page_offset=pages_total,
                    pacer=pacer,
                )
                pages_total += p2
                for it in items2:
                    all_by_id.setdefault(it["id"], it)

        rows: list[dict[str, Any]] = []
        for tid, it in all_by_id.items():
            if tid in exclude_ids:
                it["active"] = 0
            else:
                it["active"] = 1 if (it.get("imdb_votes") or 0) > 0 else 0
            rows.append(it)

        upsert_titles(conn, rows)
        set_state(conn, "imdb", "__listing__", next_page=pages_total + 1, pages_done=pages_total, reviews_done=len(rows), done=True)
        finish_run(conn, run_id, pages=pages_total, reviews_new=len(rows), status="exhausted")
        return rows, pages_total
    except Exception as exc:
        finish_run(conn, run_id, pages=pages_total, reviews_new=len(all_by_id), status="error", note=str(exc))
        raise


def _lb_esi_url(list_url: str, page_num: int = 1) -> str:
    """Convert ``https://letterboxd.com/films/country/pakistan/...`` to its ESI fragment URL."""
    parsed = urlparse(list_url)
    path = parsed.path.rstrip("/")
    if not path.startswith("/csi/films/films-browser-list"):
        path = path.replace("/films/", "/csi/films/films-browser-list/", 1)
    if page_num > 1:
        path = f"{path}/page/{page_num}"
    return f"{LB_BASE}{path}/?esiAllowFilters=true"


def discover_letterboxd(
    conn: sqlite3.Connection,
    lb_list_url: str,
    *,
    pacer: DomainPacer | None = None,
    enrich_films: bool = True,
) -> tuple[list[dict[str, Any]], int]:
    """Discover Letterboxd films from ``lb_list_url`` and cross-link IMDb IDs."""
    pacer = pacer or DomainPacer(min_delay=1.2, max_delay=2.4)
    run_id = start_run(conn, "letterboxd", "__listing__")
    discovered: list[dict[str, Any]] = []
    seen_slugs: set[str] = set()
    page_num = 1

    try:
        while True:
            esi_url = _lb_esi_url(lb_list_url, page_num)
            resp = curl_get(
                esi_url,
                headers={"Referer": lb_list_url, "X-Requested-With": "XMLHttpRequest"},
                pacer=pacer,
                timeout=30,
            )
            save_snapshot("letterboxd", "__listing__", page_num, resp.text, ext="html")
            soup = BeautifulSoup(resp.text, "lxml")
            cards = soup.select("li.posteritem [data-item-slug]")
            if not cards:
                break

            for el in cards:
                slug = (el.get("data-item-slug") or "").strip()
                if not slug or slug in seen_slugs:
                    continue
                seen_slugs.add(slug)
                raw_name = (el.get("data-item-name") or slug).strip()
                ym = re.search(r"\((\d{4})\)\s*$", raw_name)
                year = int(ym.group(1)) if ym else None
                title = re.sub(r"\s*\(\d{4}\)\s*$", "", raw_name).strip() or slug
                discovered.append(
                    {
                        "slug": slug,
                        "title": title,
                        "release_year": year,
                    }
                )

            next_el = soup.select_one("a.next")
            if not next_el:
                break
            page_num += 1

        # Check which slugs are already in DB so re-runs don't re-fetch film pages
        existing_by_slug = {
            r["letterboxd_slug"]: r["id"]
            for r in conn.execute("SELECT id, letterboxd_slug FROM titles WHERE letterboxd_slug IS NOT NULL").fetchall()
        }
        existing_imdb_ids = {
            r["id"]: r["discovered_via"]
            for r in conn.execute("SELECT id, discovered_via FROM titles").fetchall()
        }

        upserts: list[dict[str, Any]] = []
        for idx, item in enumerate(discovered, 1):
            slug = item["slug"]
            if slug in existing_by_slug:
                item["id"] = existing_by_slug[slug]
                item["status"] = "existing"
                continue

            meta = fetch_film_metadata(slug, pacer=pacer) if enrich_films else {
                "title": item["title"],
                "type": "movie",
                "release_year": item["release_year"],
                "letterboxd_slug": slug,
            }
            imdb_id = meta.get("imdb_id")
            if imdb_id and imdb_id in existing_imdb_ids:
                # Merge Letterboxd info onto the existing IMDb title row
                via = "both" if existing_imdb_ids[imdb_id] in ("imdb", "both") else "letterboxd"
                upserts.append(
                    {
                        "id": imdb_id,
                        "title": meta["title"],
                        "type": "movie",
                        "imdb_id": imdb_id,
                        "letterboxd_slug": slug,
                        "letterboxd_rating": meta.get("letterboxd_rating"),
                        "discovered_via": via,
                        "active": 1,
                    }
                )
                item["id"] = imdb_id
                item["status"] = "merged_imdb"
            else:
                tid = f"lb:{slug}"
                meta["id"] = tid
                meta["discovered_via"] = "letterboxd"
                meta["active"] = 1
                upserts.append(meta)
                item["id"] = tid
                item["status"] = "new_lb"

            if idx % 25 == 0:
                upsert_titles(conn, upserts)
                upserts.clear()

        if upserts:
            upsert_titles(conn, upserts)

        set_state(conn, "letterboxd", "__listing__", next_page=page_num + 1, pages_done=page_num, reviews_done=len(discovered), done=True)
        finish_run(conn, run_id, pages=page_num, reviews_new=len(discovered), status="exhausted")
        return discovered, page_num
    except Exception as exc:
        finish_run(conn, run_id, pages=page_num, reviews_new=len(discovered), status="error", note=str(exc))
        raise


def run_discovery(conn: sqlite3.Connection, *, skip_lb_enrich: bool = False) -> dict[str, Any]:
    """Run full discovery for both configured listing URLs and write ``discovery_report.csv``."""
    cfg = load_discovery()
    imdb_url = cfg["imdb_list_url"]
    lb_url = cfg["letterboxd_list_url"]
    if not imdb_url or not lb_url:
        missing = [k for k, v in (("imdb_list_url", imdb_url), ("letterboxd_list_url", lb_url)) if not v]
        raise ValueError(
            f"config/discovery.yaml is missing required URL(s): {', '.join(missing)}. "
            "Please paste both listing URLs before running --discover."
        )

    exclude_ids = {str(x).strip() for x in cfg.get("exclude_imdb_ids") or [] if str(x).strip()}

    imdb_rows, imdb_pages = discover_imdb(conn, imdb_url, exclude_ids)
    lb_rows, lb_pages = discover_letterboxd(conn, lb_url, enrich_films=not skip_lb_enrich)

    EXPORTS_DIR.mkdir(parents=True, exist_ok=True)
    report_path = EXPORTS_DIR / "discovery_report.csv"
    with report_path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["source", "id", "title", "year", "type", "status"])
        for r in imdb_rows:
            w.writerow(["imdb", r["id"], r["title"], r.get("release_year") or "", r["type"], "active" if r.get("active") else "inactive"])
        for r in lb_rows:
            w.writerow(["letterboxd", r.get("id", f"lb:{r['slug']}"), r["title"], r.get("release_year") or "", "movie", r.get("status", "ok")])

    overlap = conn.execute("SELECT COUNT(*) FROM titles WHERE discovered_via = 'both'").fetchone()[0]
    summary = {
        "imdb_pages": imdb_pages,
        "imdb_titles": len(imdb_rows),
        "imdb_active": sum(1 for r in imdb_rows if r.get("active")),
        "letterboxd_pages": lb_pages,
        "letterboxd_titles": len(lb_rows),
        "overlap_both": overlap,
        "report_path": str(report_path),
    }
    return summary
