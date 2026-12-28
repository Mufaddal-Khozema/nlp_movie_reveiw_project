"""IMDb title metadata enrichment and review scraper.

Primary path uses IMDb's public GraphQL API (``api.graphql.imdb.com``) via
``curl_cffi`` (Chrome TLS impersonation), saving each page as a gzipped JSON
snapshot under ``data/raw/imdb/{title_id}/page-NNNN.json.gz``.

Includes:
* ``fetch_title_metadata(imdb_id)`` -> enriches ``titles`` fields + ``imdb_review_total``.
* ``scrape_imdb_reviews(conn, title_id, ...)`` -> full cursor pagination to exhaustion
  with ``scrape_state`` resume and ``scrape_runs`` logging.
* ``reparse_imdb_reviews(conn, title_id)`` -> rebuilds DB rows purely from saved
  ``.json.gz`` or ``.html.gz`` snapshots without network calls.
"""
from __future__ import annotations

import gzip
import html as html_lib
import json
import re
import sqlite3
from pathlib import Path
from typing import Any

from bs4 import BeautifulSoup

from scraper.browser import (
    BlockedError,
    DomainPacer,
    curl_post,
    load_snapshots,
    read_snapshot,
    save_snapshot,
)
from scraper.config import RAW_DIR, load_selectors
from scraper.store import (
    finish_run,
    get_state,
    insert_reviews,
    set_state,
    start_run,
    upsert_titles,
)

IMDB_GQL_URL = "https://api.graphql.imdb.com/"
MAX_REVIEWS_CAP = 5000

TITLE_META_QUERY = """
query TitleMeta($const: ID!) {
  title(id: $const) {
    id
    titleText { text }
    originalTitleText { text }
    titleType { id }
    series {
      series { id titleText { text } originalTitleText { text } }
      displayableEpisodeNumber {
        displayableSeason { text }
        episodeNumber { text }
      }
    }
    releaseYear { year }
    runtime { seconds }
    ratingsSummary { aggregateRating voteCount }
    spokenLanguages { spokenLanguages { id text } }
    genres { genres { text } }
    primaryImage { url }
    plot { plotText { plainText } }
    reviews(first: 1) { total }
  }
}
"""

REVIEWS_QUERY = """
fragment TitleReview on Review {
  id
  author { username { text } userId profileId }
  summary { originalText }
  text { originalText { plaidHtml(showLineBreak: true) } }
  authorRating
  submissionDate
  helpfulness { upVotes downVotes }
  spoiler
}
query TitleReviewsRefine(
  $const: ID!,
  $first: Int!,
  $after: ID,
  $sort: ReviewsSort,
  $filter: ReviewsFilter
) {
  title(id: $const) {
    reviews(first: $first, after: $after, sort: $sort, filter: $filter) {
      total
      pageInfo { endCursor hasNextPage hasPreviousPage }
      edges { node { ...TitleReview } }
    }
  }
}
"""

SHOW_TYPES = {"tvSeries", "tvMiniSeries", "tvSpecial", "tvShort", "tvEpisode", "podcastSeries"}
EPISODE_TYPES = {"tvEpisode", "podcastEpisode"}


def map_imdb_type(raw_type: str | None) -> str:
    return "show" if raw_type in SHOW_TYPES else "movie"


def _int_or_none(value: Any) -> int | None:
    if value is None:
        return None
    text = str(value).strip()
    if not text:
        return None
    try:
        return int(text)
    except ValueError:
        return None


def episode_fields_from_title_node(title_obj: dict[str, Any]) -> dict[str, Any]:
    """Extract the episode differentiator from an IMDb GraphQL title node.

    Works for both ``titleListItems`` (Next.js page 1 payload) and GraphQL
    ``edges[].node.title`` objects. Non-episode titles get ``imdb_type`` only
    (plus empty parent fields).
    """
    raw_type = (title_obj.get("titleType") or {}).get("id")
    series_block = title_obj.get("series") or {}
    parent = series_block.get("series") or {}
    parent_id = parent.get("id")
    parent_title = (
        (parent.get("titleText") or {}).get("text")
        or (parent.get("originalTitleText") or {}).get("text")
    )
    ep_num = series_block.get("displayableEpisodeNumber") or {}
    season = _int_or_none((ep_num.get("displayableSeason") or {}).get("text"))
    episode = _int_or_none((ep_num.get("episodeNumber") or {}).get("text"))
    return {
        "imdb_type": raw_type,
        "parent_series_id": parent_id,
        "parent_series_title": parent_title,
        "season_number": season,
        "episode_number": episode,
    }


def _gql_headers(imdb_id: str) -> dict[str, str]:
    return {
        "content-type": "application/json",
        "x-imdb-client-name": "imdb-web-next",
        "x-imdb-user-country": "US",
        "x-imdb-user-language": "en-US",
        "origin": "https://www.imdb.com",
        "referer": f"https://www.imdb.com/title/{imdb_id}/reviews/",
    }


def _clean_plaid_html(raw: str | None) -> str:
    if not raw:
        return ""
    text = re.sub(r"<br\s*/?>", "\n", raw, flags=re.IGNORECASE)
    text = re.sub(r"</p\s*>", "\n\n", text, flags=re.IGNORECASE)
    text = re.sub(r"<[^>]+>", "", text)
    text = html_lib.unescape(text)
    lines = [ln.strip() for ln in text.splitlines()]
    return "\n".join(ln for ln in lines if ln != "" or True).strip()


def fetch_title_metadata(
    imdb_id: str,
    *,
    pacer: DomainPacer | None = None,
) -> dict[str, Any] | None:
    """Fetch metadata + ``imdb_review_total`` for one IMDb ``tt...`` id."""
    payload = {"query": TITLE_META_QUERY, "variables": {"const": imdb_id}}
    resp = curl_post(
        IMDB_GQL_URL,
        json_body=payload,
        headers=_gql_headers(imdb_id),
        pacer=pacer,
        timeout=30,
    )
    data = resp.json()
    t = (data.get("data") or {}).get("title")
    if not t:
        return None

    langs = [
        x.get("id")
        for x in ((t.get("spokenLanguages") or {}).get("spokenLanguages") or [])
        if x.get("id")
    ]
    genres = [
        x.get("text")
        for x in ((t.get("genres") or {}).get("genres") or [])
        if x.get("text")
    ]
    rt_sec = (t.get("runtime") or {}).get("seconds")
    runtime_min = int(round(rt_sec / 60)) if isinstance(rt_sec, (int, float)) and rt_sec > 0 else None
    rs = t.get("ratingsSummary") or {}
    rev_total = (t.get("reviews") or {}).get("total")
    plot_txt = ((t.get("plot") or {}).get("plotText") or {}).get("plainText")

    episode_fields = episode_fields_from_title_node(t)
    return {
        "id": imdb_id,
        "title": (t.get("titleText") or {}).get("text") or imdb_id,
        "original_title": (t.get("originalTitleText") or {}).get("text"),
        "type": map_imdb_type((t.get("titleType") or {}).get("id")),
        **episode_fields,
        "release_year": (t.get("releaseYear") or {}).get("year"),
        "languages": langs or None,
        "genres": genres or None,
        "runtime_min": runtime_min,
        "imdb_id": imdb_id,
        "imdb_rating": rs.get("aggregateRating"),
        "imdb_votes": rs.get("voteCount"),
        "imdb_review_total": rev_total,
        "poster_url": (t.get("primaryImage") or {}).get("url"),
        "synopsis": plot_txt,
        "discovered_via": "imdb",
    }


def _parse_gql_reviews(payload: dict[str, Any], title_id: str, imdb_id: str) -> tuple[list[dict[str, Any]], int | None, str | None, bool]:
    rev_block = ((payload.get("data") or {}).get("title") or {}).get("reviews") or {}
    total = rev_block.get("total")
    page_info = rev_block.get("pageInfo") or {}
    end_cursor = page_info.get("endCursor")
    has_next = bool(page_info.get("hasNextPage"))

    rows: list[dict[str, Any]] = []
    for edge in rev_block.get("edges") or []:
        node = (edge or {}).get("node") or {}
        rw_id = node.get("id")
        if not rw_id:
            continue
        author_obj = node.get("author") or {}
        author_name = (author_obj.get("username") or {}).get("text")
        author_id = author_obj.get("userId") or author_obj.get("profileId")
        rating = node.get("authorRating")
        rating_f = float(rating) if isinstance(rating, (int, float)) else None
        summary = (node.get("summary") or {}).get("originalText")
        body_html = ((node.get("text") or {}).get("originalText") or {}).get("plaidHtml")
        body = _clean_plaid_html(body_html)
        if not body:
            continue
        helpful = (node.get("helpfulness") or {}).get("upVotes")
        date_str = node.get("submissionDate")
        rows.append(
            {
                "title_id": title_id,
                "source": "imdb",
                "source_review_id": str(rw_id),
                "author": author_name,
                "author_id": author_id,
                "rating": rating_f,
                "rating_raw": str(rating) if rating is not None else None,
                "review_date": date_str,
                "summary": summary,
                "body": body,
                "helpful_votes": int(helpful) if isinstance(helpful, int) else None,
                "permalink": f"https://www.imdb.com/review/{rw_id}/",
            }
        )
    return rows, total, end_cursor, has_next


def _parse_html_reviews(html_text: str, title_id: str) -> list[dict[str, Any]]:
    """Fallback HTML parser driven by ``config/selectors.yaml``."""
    sel = load_selectors()["imdb"]["reviews"]
    soup = BeautifulSoup(html_text, "lxml")
    rows: list[dict[str, Any]] = []
    for card in soup.select(sel["card"]):
        link_el = card.select_one(sel["review_link"])
        href = link_el.get("href", "") if link_el else ""
        m = re.search(r"(rw\d+)", href)
        rw_id = m.group(1) if m else None
        if not rw_id:
            continue
        body_el = card.select_one(sel["body"])
        body = body_el.get_text("\n", strip=True) if body_el else ""
        if not body:
            continue
        author_el = card.select_one(sel["author"])
        author = author_el.get_text(strip=True) if author_el else None
        author_id = None
        if author_el and author_el.get("href"):
            um = re.search(r"(ur\d+)", author_el["href"])
            if um:
                author_id = um.group(1)
        rating_el = card.select_one(sel["rating"])
        rating_raw = rating_el.get_text(strip=True) if rating_el else None
        rating_f = None
        if rating_raw:
            rm = re.search(r"(\d+(?:\.\d+)?)", rating_raw)
            if rm:
                rating_f = float(rm.group(1))
        date_el = card.select_one(sel["date"])
        summary_el = card.select_one(sel["summary"])
        rows.append(
            {
                "title_id": title_id,
                "source": "imdb",
                "source_review_id": rw_id,
                "author": author,
                "author_id": author_id,
                "rating": rating_f,
                "rating_raw": rating_raw,
                "review_date": date_el.get_text(strip=True) if date_el else None,
                "summary": summary_el.get_text(strip=True) if summary_el else None,
                "body": body,
                "helpful_votes": None,
                "permalink": f"https://www.imdb.com/review/{rw_id}/",
            }
        )
    return rows


def reparse_imdb_reviews(conn: sqlite3.Connection, title_id: str) -> dict[str, int]:
    """Rebuild IMDb review rows for ``title_id`` from saved raw snapshots."""
    snaps = load_snapshots("imdb", title_id)
    inserted = 0
    skipped = 0
    for snap in snaps:
        text = read_snapshot(snap)
        if snap.name.endswith(".json.gz"):
            rows, _, _, _ = _parse_gql_reviews(json.loads(text), title_id, title_id)
        else:
            rows = _parse_html_reviews(text, title_id)
        res = insert_reviews(conn, rows)
        inserted += res["inserted"]
        skipped += res["duplicates"]
    return {"snapshots": len(snaps), "inserted": inserted, "duplicates": skipped}


def scrape_imdb_reviews(
    conn: sqlite3.Connection,
    title_id: str,
    *,
    imdb_id: str | None = None,
    pacer: DomainPacer | None = None,
    max_reviews: int = MAX_REVIEWS_CAP,
    enrich_meta: bool = True,
) -> dict[str, Any]:
    """Scrape all IMDb reviews for ``title_id`` using GraphQL cursor pagination."""
    pacer = pacer or DomainPacer(min_delay=1.2, max_delay=2.5)
    target_tt = imdb_id or title_id

    state = get_state(conn, "imdb", title_id)
    if state and state["done"]:
        return {"title_id": title_id, "status": "already_done", "pages": 0, "reviews_new": 0}

    run_id = start_run(conn, "imdb", title_id)
    pages_new = 0
    reviews_new = 0
    total_reported: int | None = None

    try:
        if enrich_meta:
            meta = fetch_title_metadata(target_tt, pacer=pacer)
            if meta:
                meta["id"] = title_id
                meta["active"] = 1 if (meta.get("imdb_review_total") or 0) > 0 else 0
                upsert_titles(conn, [meta])
                total_reported = meta.get("imdb_review_total")

        page_num = (state["next_page"] if state else 1) or 1
        pages_done = (state["pages_done"] if state else 0) or 0
        reviews_done = (state["reviews_done"] if state else 0) or 0
        cursor: str | None = None

        # Resume cursor from the last saved snapshot if continuing mid-title
        if pages_done > 0:
            snaps = load_snapshots("imdb", title_id)
            if snaps:
                last_data = json.loads(read_snapshot(snaps[-1]))
                pi = (((last_data.get("data") or {}).get("title") or {}).get("reviews") or {}).get("pageInfo") or {}
                cursor = pi.get("endCursor")
                if not pi.get("hasNextPage"):
                    set_state(conn, "imdb", title_id, next_page=page_num, pages_done=pages_done, reviews_done=reviews_done, done=True)
                    finish_run(conn, run_id, pages=0, reviews_new=0, status="exhausted", note="resumed at final page")
                    return {"title_id": title_id, "status": "exhausted", "pages": 0, "reviews_new": 0}

        while reviews_done < max_reviews:
            variables: dict[str, Any] = {
                "const": target_tt,
                "first": 25,
                "sort": {"by": "HELPFULNESS_SCORE", "order": "DESC"},
            }
            if cursor:
                variables["after"] = cursor

            data = None
            for attempt in range(4):
                try:
                    resp = curl_post(
                        IMDB_GQL_URL,
                        json_body={"query": REVIEWS_QUERY, "variables": variables},
                        headers=_gql_headers(target_tt),
                        pacer=pacer,
                        timeout=30,
                    )
                    data = resp.json()
                    if "errors" in data and not (data.get("data") or {}).get("title"):
                        raise RuntimeError(f"IMDb GraphQL errors: {data['errors'][:1]}")
                    break
                except BlockedError:
                    if attempt == 3:
                        raise
                    pacer.backoff(attempt)

            assert data is not None
            save_snapshot("imdb", title_id, page_num, json.dumps(data, ensure_ascii=False), ext="json")
            rows, total, end_cursor, has_next = _parse_gql_reviews(data, title_id, target_tt)
            if total is not None:
                total_reported = total

            res = insert_reviews(conn, rows)
            reviews_new += res["inserted"]
            pages_done += 1
            pages_new += 1
            reviews_done += len(rows)
            page_num += 1

            done_now = (not has_next) or (not end_cursor) or (len(rows) == 0) or (reviews_done >= max_reviews)
            set_state(
                conn,
                "imdb",
                title_id,
                next_page=page_num,
                pages_done=pages_done,
                reviews_done=reviews_done,
                done=done_now,
            )

            if done_now:
                break
            cursor = end_cursor

        note = None
        if total_reported is not None and reviews_done != total_reported:
            note = f"scraped={reviews_done} vs reported_total={total_reported}"
        status = "exhausted"
        finish_run(conn, run_id, pages=pages_new, reviews_new=reviews_new, status=status, note=note)
        return {
            "title_id": title_id,
            "status": status,
            "pages": pages_new,
            "reviews_new": reviews_new,
            "reviews_done": reviews_done,
            "reported_total": total_reported,
        }
    except BlockedError as exc:
        finish_run(conn, run_id, pages=pages_new, reviews_new=reviews_new, status="blocked", note=str(exc))
        raise
    except Exception as exc:
        finish_run(conn, run_id, pages=pages_new, reviews_new=reviews_new, status="error", note=str(exc))
        raise


def _read_listing_title_fields() -> dict[str, dict[str, Any]]:
    """Collect per-title type/parent metadata from saved IMDb listing snapshots."""
    listing_dir: Path = RAW_DIR / "imdb" / "__listing__"
    fields_by_id: dict[str, dict[str, Any]] = {}
    if not listing_dir.exists():
        return fields_by_id

    def merge(tid: str, node: dict[str, Any]) -> None:
        fields = episode_fields_from_title_node(node)
        prev = fields_by_id.get(tid)
        if prev is None:
            fields_by_id[tid] = fields
            return
        # Prefer the entry that carries the parent series / episode number.
        for key, value in fields.items():
            if value is not None and prev.get(key) is None:
                prev[key] = value

    for path in sorted(listing_dir.glob("page-*.json.gz")):
        try:
            payload = json.loads(gzip.decompress(path.read_bytes()))
        except (OSError, ValueError):
            continue
        for item in payload.get("titleListItems") or []:
            tid = item.get("titleId")
            if tid:
                merge(tid, item)
        for edge in payload.get("edges") or []:
            node = ((edge or {}).get("node") or {}).get("title") or {}
            tid = node.get("id")
            if tid:
                merge(tid, node)
    return fields_by_id


def backfill_episode_metadata(
    conn: sqlite3.Connection,
    *,
    fetch_missing: bool = False,
    pacer: DomainPacer | None = None,
) -> dict[str, int]:
    """Populate episode differentiator columns from listing snapshots.

    Sets ``imdb_type`` for every IMDb title seen in the saved listing pages and
    copies the parent series + season/episode numbers for episodes. Episodes
    whose listing entry lacked a series block (e.g. page-1 Next.js items) can
    be enriched with ``fetch_missing=True`` via the GraphQL metadata query.
    """
    fields_by_id = _read_listing_title_fields()
    rows = conn.execute(
        "SELECT id, imdb_id, imdb_type, parent_series_id, parent_series_title, "
        "season_number, episode_number FROM titles"
    ).fetchall()

    updated = 0
    need_fetch: list[str] = []
    for row in rows:
        tid = row["id"]
        fields = fields_by_id.get(tid) or {}
        merged = {
            "imdb_type": fields.get("imdb_type") or row["imdb_type"],
            "parent_series_id": fields.get("parent_series_id") or row["parent_series_id"],
            "parent_series_title": fields.get("parent_series_title") or row["parent_series_title"],
            "season_number": fields.get("season_number")
            if fields.get("season_number") is not None
            else row["season_number"],
            "episode_number": fields.get("episode_number")
            if fields.get("episode_number") is not None
            else row["episode_number"],
        }
        changed = any(merged[k] != row[k] for k in merged)
        if changed:
            conn.execute(
                "UPDATE titles SET imdb_type = ?, parent_series_id = ?, "
                "parent_series_title = ?, season_number = ?, episode_number = ? "
                "WHERE id = ?",
                (
                    merged["imdb_type"],
                    merged["parent_series_id"],
                    merged["parent_series_title"],
                    merged["season_number"],
                    merged["episode_number"],
                    tid,
                ),
            )
            updated += 1
        is_episode = merged["imdb_type"] in EPISODE_TYPES or bool(merged["parent_series_id"])
        if is_episode and not merged["parent_series_id"] and row["imdb_id"]:
            need_fetch.append(tid)
    conn.commit()

    fetched = 0
    if fetch_missing and need_fetch:
        pacer = pacer or DomainPacer(min_delay=1.2, max_delay=2.4)
        for idx, tid in enumerate(need_fetch, 1):
            meta = fetch_title_metadata(tid, pacer=pacer)
            if meta:
                meta["id"] = tid
                upsert_titles(conn, [meta])
                fetched += 1

    return {
        "listing_titles": len(fields_by_id),
        "titles_updated": updated,
        "episodes_missing_parent": len(need_fetch),
        "fetched": fetched,
    }
