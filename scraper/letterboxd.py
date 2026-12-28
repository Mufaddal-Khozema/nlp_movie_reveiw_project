"""Letterboxd film metadata and review scraper.

Primary fetch uses ``curl_cffi`` (``impersonate="chrome"``) with automatic
Playwright fallback (via ``BrowserSession``) on 403/challenge responses.
All selectors are read from ``config/selectors.yaml``.
"""
from __future__ import annotations

import json
import re
import sqlite3
from datetime import datetime
from typing import Any

from bs4 import BeautifulSoup

from scraper.browser import (
    BlockedError,
    BrowserSession,
    DomainPacer,
    curl_get,
    load_snapshots,
    read_snapshot,
    save_snapshot,
)
from scraper.config import load_selectors
from scraper.store import (
    finish_run,
    get_state,
    insert_reviews,
    set_state,
    start_run,
    upsert_titles,
)

LB_BASE = "https://letterboxd.com"


def _parse_star_rating(text: str | None) -> tuple[float | None, str | None]:
    if not text:
        return None, None
    raw = text.strip()
    stars = raw.count("★") + (0.5 if "½" in raw else 0.0)
    if stars > 0:
        return round(stars * 2.0, 2), raw
    m = re.search(r"(\d+(?:\.\d+)?)", raw)
    if m:
        val = float(m.group(1))
        return (round(val * 2.0, 2) if val <= 5.0 else round(val, 2)), raw
    return None, raw


def _fetch_html(
    url: str,
    *,
    pacer: DomainPacer,
    browser: BrowserSession | None = None,
    force_playwright: bool = False,
) -> tuple[str, BrowserSession | None]:
    if not force_playwright:
        try:
            resp = curl_get(url, pacer=pacer, timeout=30)
            return resp.text, browser
        except BlockedError:
            pass
    if browser is None:
        browser = BrowserSession(headless=False, pacer=pacer)
        browser.__enter__()
    _, html = browser.goto(url)
    return html, browser


def parse_film_page(html_text: str, slug: str) -> dict[str, Any]:
    """Parse ``/film/{slug}/`` metadata (including cross-linked IMDb id if present)."""
    sel = load_selectors()["letterboxd"]["film_page"]
    soup = BeautifulSoup(html_text, "lxml")

    title = None
    og_title = soup.select_one('meta[property="og:title"], meta[name="twitter:title"]')
    if og_title and og_title.get("content"):
        title = re.sub(r"\s*\(\d{4}\)\s*$", "", og_title["content"].strip())
    if not title:
        h1 = soup.select_one(sel["title"])
        if h1:
            txt = h1.get_text(" ", strip=True)
            if "your life in film" not in txt.lower():
                title = txt
    if not title:
        title = slug.replace("-", " ").title()

    year = None
    y_el = soup.select_one(sel["year"])
    if y_el:
        ym = re.search(r"(19\d{2}|20\d{2})", y_el.get_text(strip=True))
        if ym:
            year = int(ym.group(1))

    lb_rating = None
    r_el = soup.select_one(sel["rating"])
    if r_el and r_el.get("content"):
        rm = re.search(r"(\d+(?:\.\d+)?)", r_el["content"])
        if rm:
            lb_rating = float(rm.group(1))

    imdb_id = None
    imdb_el = soup.select_one(sel.get("imdb_link") or 'a[href*="imdb.com/title/"]')
    if imdb_el and imdb_el.get("href"):
        im = re.search(r"(tt\d+)", imdb_el["href"])
        if im:
            imdb_id = im.group(1)

    poster_url = None
    og_img = soup.select_one('meta[property="og:image"]')
    if og_img and og_img.get("content"):
        poster_url = og_img["content"].strip()
    if not poster_url:
        p_el = soup.select_one(sel["poster"])
        if p_el and p_el.get("src"):
            poster_url = p_el["src"].strip()

    synopsis_el = soup.select_one(sel["synopsis"])
    synopsis = synopsis_el.get_text(" ", strip=True) if synopsis_el else None

    genres = [g.get_text(strip=True) for g in soup.select(sel["genres"]) if g.get_text(strip=True)]

    return {
        "title": title,
        "type": "movie",
        "release_year": year,
        "genres": genres or None,
        "imdb_id": imdb_id,
        "letterboxd_slug": slug,
        "letterboxd_rating": lb_rating,
        "poster_url": poster_url,
        "synopsis": synopsis,
    }


def fetch_film_metadata(
    slug: str,
    *,
    pacer: DomainPacer | None = None,
    force_playwright: bool = False,
) -> dict[str, Any]:
    pacer = pacer or DomainPacer(min_delay=1.5, max_delay=3.0)
    url = f"{LB_BASE}/film/{slug}/"
    browser: BrowserSession | None = None
    try:
        html_text, browser = _fetch_html(url, pacer=pacer, force_playwright=force_playwright)
        return parse_film_page(html_text, slug)
    finally:
        if browser is not None:
            browser.__exit__(None, None, None)


def parse_reviews_page(html_text: str, title_id: str, slug: str) -> tuple[list[dict[str, Any]], str | None]:
    """Parse one Letterboxd ``/film/{slug}/reviews/`` HTML page."""
    sel = load_selectors()["letterboxd"]["reviews"]
    soup = BeautifulSoup(html_text, "lxml")

    rows: list[dict[str, Any]] = []
    for card in soup.select(sel["card"]):
        link_el = card.select_one(sel["review_link"])
        href = link_el.get("href", "") if link_el else ""
        permalink = f"{LB_BASE}{href}" if href.startswith("/") else (href or None)

        like_el = card.select_one(sel["likes"])
        like_count: int | None = None
        review_uid: str | None = None
        owner: str | None = None
        if like_el:
            dc = like_el.get("data-count")
            if dc is not None and str(dc).isdigit():
                like_count = int(dc)
            owner = like_el.get("data-owner")
            ident = like_el.get("data-likeable-identifier")
            if ident:
                try:
                    parsed_ident = json.loads(ident)
                    review_uid = parsed_ident.get("uid") or parsed_ident.get("lid")
                except Exception:
                    pass

        if not review_uid and href:
            review_uid = href.strip("/")
        if not review_uid:
            continue

        disp_el = card.select_one(sel["display_name"])
        author = disp_el.get_text(strip=True) if disp_el else owner
        author_id = owner
        if not author_id and href:
            m = re.match(r"^/([^/]+)/film/", href)
            if m:
                author_id = m.group(1)

        rating_el = card.select_one(sel["rating"])
        rating_val, rating_raw = _parse_star_rating(rating_el.get_text(strip=True) if rating_el else None)

        date_el = card.select_one(sel["date"])
        date_str = None
        if date_el:
            raw_date = (date_el.get("datetime") or date_el.get_text(strip=True) or "").strip()
            if raw_date:
                if re.match(r"^\d{4}-\d{2}-\d{2}", raw_date):
                    date_str = raw_date[:10]
                else:
                    for fmt in ("%d %b %Y", "%b %d, %Y", "%d %B %Y"):
                        try:
                            date_str = datetime.strptime(raw_date, fmt).strftime("%Y-%m-%d")
                            break
                        except ValueError:
                            pass
                    if not date_str:
                        date_str = raw_date

        body_el = card.select_one(sel["body"])
        body = body_el.get_text("\n", strip=True) if body_el else ""
        if not body:
            continue

        rows.append(
            {
                "title_id": title_id,
                "source": "letterboxd",
                "source_review_id": str(review_uid),
                "author": author,
                "author_id": author_id,
                "rating": rating_val,
                "rating_raw": rating_raw,
                "review_date": date_str,
                "summary": None,
                "body": body,
                "helpful_votes": like_count,
                "permalink": permalink,
            }
        )

    next_el = soup.select_one(sel["next_page"])
    next_href = next_el.get("href") if next_el else None
    next_url = f"{LB_BASE}{next_href}" if next_href and next_href.startswith("/") else next_href
    return rows, next_url


def reparse_letterboxd_reviews(conn: sqlite3.Connection, title_id: str, slug: str) -> dict[str, int]:
    """Rebuild Letterboxd review rows from saved HTML snapshots."""
    snaps = load_snapshots("letterboxd", title_id)
    inserted = 0
    skipped = 0
    for snap in snaps:
        html_text = read_snapshot(snap)
        rows, _ = parse_reviews_page(html_text, title_id, slug)
        res = insert_reviews(conn, rows)
        inserted += res["inserted"]
        skipped += res["duplicates"]
    return {"snapshots": len(snaps), "inserted": inserted, "duplicates": skipped}


def scrape_letterboxd_reviews(
    conn: sqlite3.Connection,
    title_id: str,
    slug: str,
    *,
    pacer: DomainPacer | None = None,
    force_playwright: bool = False,
    max_pages: int = 200,
) -> dict[str, Any]:
    """Scrape all Letterboxd review pages for ``slug``."""
    pacer = pacer or DomainPacer(min_delay=1.5, max_delay=3.0)
    state = get_state(conn, "letterboxd", title_id)
    if state and state["done"]:
        return {"title_id": title_id, "status": "already_done", "pages": 0, "reviews_new": 0}

    run_id = start_run(conn, "letterboxd", title_id)
    pages_new = 0
    reviews_new = 0
    browser: BrowserSession | None = None

    try:
        exists = conn.execute("SELECT 1 FROM titles WHERE id = ?", (title_id,)).fetchone()
        if not exists:
            meta = fetch_film_metadata(slug, pacer=pacer, force_playwright=force_playwright)
            meta["id"] = title_id
            meta["discovered_via"] = "letterboxd"
            meta["active"] = 1
            upsert_titles(conn, [meta])

        page_num = (state["next_page"] if state else 1) or 1
        pages_done = (state["pages_done"] if state else 0) or 0
        reviews_done = (state["reviews_done"] if state else 0) or 0

        url = f"{LB_BASE}/film/{slug}/reviews/" if page_num == 1 else f"{LB_BASE}/film/{slug}/reviews/page/{page_num}/"

        while url and pages_done < max_pages:
            html_text, browser = _fetch_html(
                url,
                pacer=pacer,
                browser=browser,
                force_playwright=force_playwright,
            )
            save_snapshot("letterboxd", title_id, page_num, html_text, ext="html")
            rows, next_url = parse_reviews_page(html_text, title_id, slug)
            res = insert_reviews(conn, rows)
            reviews_new += res["inserted"]
            pages_done += 1
            pages_new += 1
            reviews_done += len(rows)
            page_num += 1

            done_now = (not next_url) or (len(rows) == 0) or (pages_done >= max_pages)
            set_state(
                conn,
                "letterboxd",
                title_id,
                next_page=page_num,
                pages_done=pages_done,
                reviews_done=reviews_done,
                done=done_now,
            )
            if done_now:
                break
            url = next_url

        # Update letterboxd_reviews count on the title row
        conn.execute(
            "UPDATE titles SET letterboxd_reviews = ? WHERE id = ?",
            (reviews_done, title_id),
        )
        conn.commit()

        finish_run(conn, run_id, pages=pages_new, reviews_new=reviews_new, status="exhausted")
        return {
            "title_id": title_id,
            "status": "exhausted",
            "pages": pages_new,
            "reviews_new": reviews_new,
            "reviews_done": reviews_done,
        }
    except BlockedError as exc:
        finish_run(conn, run_id, pages=pages_new, reviews_new=reviews_new, status="blocked", note=str(exc))
        raise
    except Exception as exc:
        finish_run(conn, run_id, pages=pages_new, reviews_new=reviews_new, status="error", note=str(exc))
        raise
    finally:
        if browser is not None:
            browser.__exit__(None, None, None)
