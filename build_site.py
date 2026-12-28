"""One command: export analysis -> regenerate web/data.js.

Usage::

    python build_site.py             # export from data/reviews.db (needs NLP pipeline)
    python build_site.py --mock      # copy web/mock/data.mock.js -> web/data.js
    python build_site.py --split-reviews   # accepted; used by export once M5 exists

The generated ``web/data.js`` is a classic script declaring
``window.SITE_DATA = {...};`` so every page opens directly from ``file://``
with no server and no fetch calls.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Sequence

ROOT = Path(__file__).resolve().parent
WEB_DIR = ROOT / "web"
DATA_JS = WEB_DIR / "data.js"
MOCK_JS = WEB_DIR / "mock" / "data.mock.js"

REQUIRED_TOP_LEVEL = (
    "meta",
    "corpus_stats",
    "titles",
    "aspects",
    "opinions",
    "aspect_evidence",
    "segments",
    "themes",
    "similarity",
    "reviews",
    "eval",
    "slide_stats",
)

TITLE_KEYS = (
    "id", "title", "original_title", "type", "year", "languages", "genres",
    "poster_url", "imdb_rating", "letterboxd_rating", "imdb_id",
    "letterboxd_slug", "review_count", "avg_rating", "rating_histogram",
    "ngrams", "cluster_id", "aspects", "themes", "audience_mix", "phrases",
    "opinion_pairs", "segment_id", "similar_to", "quotes",
)

REVIEW_SOURCES = ("imdb", "letterboxd")
REVIEW_LANGS = ("en", "ur-roman", "mixed", "ur-arabic")
CLUSTER_COLOR_VARS = tuple(f"--c{i}" for i in range(6))


def _is_num(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _close(a: float, b: float, tol: float = 0.02) -> bool:
    return abs(float(a) - float(b)) <= tol + 1e-9


def _polarity_issue(asp: dict[str, Any]) -> str | None:
    """Validate aspect polarity shares/counts produced by nlp.export."""
    shares = [asp.get(k) for k in ("pos", "neu", "neg")]
    if not all(_is_num(v) for v in shares):
        return "pos/neu/neg must be numbers"
    if any(float(v) < -1e-9 or float(v) > 1.0 + 1e-9 for v in shares):
        return "pos/neu/neg must be shares between 0 and 1"
    counts = [asp.get(k) for k in ("pos_count", "neu_count", "neg_count")]
    if not all(isinstance(v, int) and not isinstance(v, bool) and v >= 0 for v in counts):
        return "pos_count/neu_count/neg_count must be non-negative integers"
    mentions = asp.get("mentions")
    if _is_num(mentions) and sum(counts) != int(mentions):
        return f"polarity counts sum to {sum(counts)} (expected {int(mentions)} mentions)"
    total = sum(float(v) for v in shares)
    if mentions == 0:
        if total != 0:
            return "pos/neu/neg shares must be 0 when mentions is 0"
    elif not _close(total, 1.0, tol=0.02):
        return f"pos/neu/neg shares sum to {total:.3f} (expected ~1.0)"
    return None


def parse_payload(text: str) -> dict[str, Any]:
    """Parse the ``window.SITE_DATA = {...};`` classic-script envelope."""
    stripped = text.lstrip("\ufeff").strip()
    # Skip leading // comment lines (the mock fixture carries a short header).
    lines = stripped.splitlines()
    while lines and lines[0].lstrip().startswith("//"):
        lines.pop(0)
    stripped = "\n".join(lines).strip()
    prefix = "window.SITE_DATA = "
    if not stripped.startswith(prefix):
        raise ValueError(
            "data.js must start with `window.SITE_DATA = ` (classic script, no modules)."
        )
    body = stripped[len(prefix):].strip()
    if body.endswith(";"):
        body = body[:-1].rstrip()
    try:
        payload = json.loads(body)
    except json.JSONDecodeError as exc:
        raise ValueError(f"data.js payload is not valid JSON: {exc}") from exc
    if not isinstance(payload, dict):
        raise ValueError("SITE_DATA payload must be a JSON object.")
    return payload


def validate_payload(payload: dict[str, Any]) -> list[str]:
    """Return a list of schema problems (empty list == payload is valid).

    Enforces the ``web/data.js`` contract and the reference-facing guarantees
    listed in docs/PLAN.md section 3.3. Fixture-agnostic: works for both the
    mock fixture and a real export.
    """
    errors: list[str] = []
    missing = [k for k in REQUIRED_TOP_LEVEL if k not in payload]
    if missing:
        errors.append(f"missing top-level key(s): {', '.join(missing)}")

    meta = payload.get("meta") or {}
    for k in ("generated_at", "schema_version", "mock", "run_ids"):
        if k not in meta:
            errors.append(f"meta.{k} missing")
    if not isinstance(meta.get("mock"), bool):
        errors.append("meta.mock must be a boolean")

    # ---- optional per-model ABSA metadata (schema 1.5) ------------------
    aspect_models_raw = payload.get("aspect_models")
    aspect_model_ids: set[str] | None = None
    if aspect_models_raw is not None:
        if not isinstance(aspect_models_raw, dict):
            errors.append("aspect_models must be an object")
        else:
            aspect_model_ids = set()
            for mid, am in aspect_models_raw.items():
                if not isinstance(am, dict):
                    errors.append(f"aspect_models[{mid!r}] must be an object")
                    continue
                for field in ("id", "label", "method"):
                    if field not in am:
                        errors.append(f"aspect_models[{mid!r}].{field} missing")
                if am.get("id") != mid:
                    errors.append(f"aspect_models[{mid!r}].id must equal its key")
                aspect_model_ids.add(mid)

    # ---- optional per-model theme metadata (schema 1.6+, per-title in 1.7) --
    theme_models_raw = payload.get("theme_models")
    theme_model_ids: set[str] | None = None
    if theme_models_raw is not None:
        if not isinstance(theme_models_raw, dict):
            errors.append("theme_models must be an object")
        else:
            theme_model_ids = set()
            for mid, tm in theme_models_raw.items():
                if not isinstance(tm, dict):
                    errors.append(f"theme_models[{mid!r}] must be an object")
                    continue
                for field in ("id", "label", "method"):
                    if field not in tm:
                        errors.append(f"theme_models[{mid!r}].{field} missing")
                if tm.get("id") != mid:
                    errors.append(f"theme_models[{mid!r}].id must equal its key")
                if "min_reviews" in tm and (
                    not isinstance(tm["min_reviews"], int) or isinstance(tm["min_reviews"], bool)
                    or tm["min_reviews"] < 1
                ):
                    errors.append(f"theme_models[{mid!r}].min_reviews must be a positive integer")
                theme_model_ids.add(mid)

    stats = payload.get("corpus_stats") or {}
    for k in ("titles", "movies", "shows", "reviews", "reviewers", "sources",
              "languages", "date_min", "date_max", "avg_rating"):
        if k not in stats:
            errors.append(f"corpus_stats.{k} missing")
    if not isinstance(stats.get("sources"), dict):
        errors.append("corpus_stats.sources must be an object")
    if not isinstance(stats.get("languages"), dict):
        errors.append("corpus_stats.languages must be an object")

    # ---- collect referenced entities first (needed by cross-ref checks) ----
    segments = payload.get("segments")
    if not isinstance(segments, list):
        errors.append("segments must be a list")
        segments = []
    segment_ids: set[Any] = set()
    for i, seg in enumerate(segments):
        if not isinstance(seg, dict):
            errors.append(f"segments[{i}] must be an object")
            continue
        for field in ("id", "label", "description", "size", "top_terms", "members"):
            if field not in seg:
                errors.append(f"segments[{i}].{field} missing")
        if "id" in seg:
            if seg["id"] in segment_ids:
                errors.append(f"segments[{i}].id ({seg['id']!r}) is duplicated")
            segment_ids.add(seg["id"])

    titles = payload.get("titles")
    if not isinstance(titles, list):
        errors.append("titles must be a list")
        titles = []
    title_ids: list[Any] = []
    title_by_id: dict[Any, dict[str, Any]] = {}
    title_cluster: dict[Any, Any] = {}
    for i, title in enumerate(titles):
        if not isinstance(title, dict):
            errors.append(f"titles[{i}] must be an object")
            continue
        for k in TITLE_KEYS:
            if k not in title:
                errors.append(f"titles[{i}].{k} missing")
        tid = title.get("id")
        if tid in title_by_id:
            errors.append(f"titles[{i}].id ({tid!r}) is duplicated")
        else:
            title_by_id[tid] = title
            title_ids.append(tid)
            title_cluster[tid] = title.get("cluster_id")
    title_id_set = set(title_by_id)
    if stats:
        if len(titles) != stats.get("titles"):
            errors.append(
                f"titles length ({len(titles)}) != corpus_stats.titles ({stats.get('titles')})"
            )

    # ---- titles ---------------------------------------------------------
    for i, title in enumerate(titles):
        if not isinstance(title, dict):
            continue
        tid = title.get("id")

        # ngrams
        ng = title.get("ngrams") or {}
        for order in ("1", "2", "3"):
            if order not in ng:
                errors.append(f"titles[{i}].ngrams['{order}'] missing")
            elif not isinstance(ng[order], list):
                errors.append(f"titles[{i}].ngrams['{order}'] must be a list")
            else:
                for j, item in enumerate(ng[order]):
                    if not isinstance(item, dict) or any(
                        f not in item for f in ("term", "count", "tfidf", "log_odds")
                    ):
                        errors.append(
                            f"titles[{i}].ngrams['{order}'][{j}] must have term/count/tfidf/log_odds"
                        )

        # rating histogram
        hist = title.get("rating_histogram")
        if not isinstance(hist, list) or len(hist) != 10:
            errors.append(f"titles[{i}].rating_histogram must have 10 bins")
        elif not all(_is_num(v) for v in hist):
            errors.append(f"titles[{i}].rating_histogram bins must be numbers")

        # aspects / themes / audience mix / phrases / pairs
        ta = title.get("aspects")
        if not isinstance(ta, list):
            errors.append(f"titles[{i}].aspects must be a list")
        else:
            for j, asp in enumerate(ta):
                if not isinstance(asp, dict) or any(
                    f not in asp for f in (
                        "canonical", "mentions", "sentiment", "pos", "neu", "neg",
                        "pos_count", "neu_count", "neg_count",
                    )
                ):
                    errors.append(
                        f"titles[{i}].aspects[{j}] must have canonical/mentions/sentiment/"
                        "pos/neu/neg/pos_count/neu_count/neg_count"
                    )
                else:
                    issue = _polarity_issue(asp)
                    if issue:
                        errors.append(f"titles[{i}].aspects[{j}] {issue}")

        # optional per-model aspect rows for the ABSA model tabs
        tabm = title.get("aspects_by_model")
        if tabm is not None:
            if not isinstance(tabm, dict):
                errors.append(f"titles[{i}].aspects_by_model must be an object")
            else:
                for mid, rows in tabm.items():
                    if aspect_model_ids is not None and mid not in aspect_model_ids:
                        errors.append(
                            f"titles[{i}].aspects_by_model[{mid!r}] is not declared in aspect_models"
                        )
                    if not isinstance(rows, list):
                        errors.append(f"titles[{i}].aspects_by_model[{mid!r}] must be a list")
                        continue
                    for j, asp in enumerate(rows):
                        if not isinstance(asp, dict) or any(
                            f not in asp
                            for f in (
                                "canonical", "mentions", "sentiment", "pos", "neu", "neg",
                                "pos_count", "neu_count", "neg_count",
                            )
                        ):
                            errors.append(
                                f"titles[{i}].aspects_by_model[{mid!r}][{j}] must have "
                                "canonical/mentions/sentiment/pos/neu/neg/"
                                "pos_count/neu_count/neg_count"
                            )
                        else:
                            issue = _polarity_issue(asp)
                            if issue:
                                errors.append(
                                    f"titles[{i}].aspects_by_model[{mid!r}][{j}] {issue}"
                                )

        tt = title.get("themes")
        if not isinstance(tt, list):
            errors.append(f"titles[{i}].themes must be a list")
        else:
            for j, th in enumerate(tt):
                if not isinstance(th, dict) or "label" not in th or "weight" not in th:
                    errors.append(f"titles[{i}].themes[{j}] must have label/weight")

        # optional per-model theme rows for the theme model tabs
        tbm = title.get("themes_by_model")
        if tbm is not None:
            if not isinstance(tbm, dict):
                errors.append(f"titles[{i}].themes_by_model must be an object")
            else:
                for mid, rows in tbm.items():
                    if theme_model_ids is not None and mid not in theme_model_ids:
                        errors.append(
                            f"titles[{i}].themes_by_model[{mid!r}] is not declared in theme_models"
                        )
                    if not isinstance(rows, list):
                        errors.append(f"titles[{i}].themes_by_model[{mid!r}] must be a list")
                        continue
                    weight_sum = 0.0
                    weights_ok = True
                    for j, th in enumerate(rows):
                        if not isinstance(th, dict) or "label" not in th or "weight" not in th:
                            errors.append(
                                f"titles[{i}].themes_by_model[{mid!r}][{j}] must have label/weight"
                            )
                            weights_ok = False
                            continue
                        w = th.get("weight")
                        if not _is_num(w) or float(w) < -1e-9 or float(w) > 1.0 + 1e-9:
                            errors.append(
                                f"titles[{i}].themes_by_model[{mid!r}][{j}].weight must be a share between 0 and 1"
                            )
                            weights_ok = False
                        else:
                            weight_sum += float(w)
                    if rows and weights_ok and not _close(weight_sum, 1.0, tol=0.02):
                        errors.append(
                            f"titles[{i}].themes_by_model[{mid!r}] weights sum to "
                            f"{weight_sum:.3f} (expected ~1.0)"
                        )

        mix = title.get("audience_mix")
        if not isinstance(mix, list) or not mix:
            errors.append(f"titles[{i}].audience_mix must be a non-empty list")
        else:
            share_sum = 0.0
            for j, entry in enumerate(mix):
                if not isinstance(entry, dict) or "segment_id" not in entry or "share" not in entry:
                    errors.append(f"titles[{i}].audience_mix[{j}] must have segment_id/share")
                    continue
                if entry["segment_id"] not in segment_ids:
                    errors.append(
                        f"titles[{i}].audience_mix[{j}].segment_id ({entry['segment_id']!r}) "
                        "does not match any segments[].id"
                    )
                if not _is_num(entry["share"]) or entry["share"] <= 0:
                    errors.append(f"titles[{i}].audience_mix[{j}].share must be a positive number")
                else:
                    share_sum += entry["share"]
            if mix and not _close(share_sum, 1.0, tol=0.02):
                errors.append(
                    f"titles[{i}].audience_mix shares sum to {share_sum:.3f} (expected ~1.0)"
                )

        phrases = title.get("phrases")
        if not isinstance(phrases, list):
            errors.append(f"titles[{i}].phrases must be a list")
        else:
            for j, p in enumerate(phrases):
                if not isinstance(p, dict) or "term" not in p or "polarity" not in p:
                    errors.append(f"titles[{i}].phrases[{j}] must have term/polarity")

        pairs = title.get("opinion_pairs")
        if not isinstance(pairs, list):
            errors.append(f"titles[{i}].opinion_pairs must be a list")
        else:
            for j, p in enumerate(pairs):
                if not isinstance(p, dict) or any(
                    f not in p for f in ("aspect", "opinion", "polarity", "count")
                ):
                    errors.append(
                        f"titles[{i}].opinion_pairs[{j}] must have aspect/opinion/polarity/count"
                    )

        # similar_to references
        sim_to = title.get("similar_to")
        if not isinstance(sim_to, list):
            errors.append(f"titles[{i}].similar_to must be a list")
        else:
            for j, s in enumerate(sim_to):
                if not isinstance(s, dict) or "id" not in s or "score" not in s:
                    errors.append(f"titles[{i}].similar_to[{j}] must have id/score")
                elif s["id"] not in title_id_set:
                    errors.append(
                        f"titles[{i}].similar_to[{j}].id ({s['id']!r}) does not reference a title"
                    )
                elif s["id"] == tid:
                    errors.append(f"titles[{i}].similar_to[{j}] references the title itself")

        # episodes nested under a TV series (optional for older fixtures)
        if "episodes" in title:
            eps = title.get("episodes")
            if not isinstance(eps, list):
                errors.append(f"titles[{i}].episodes must be a list")
            else:
                for j, ep in enumerate(eps):
                    if not isinstance(ep, dict) or "id" not in ep:
                        errors.append(f"titles[{i}].episodes[{j}] must be an object with id")
                    elif ep["id"] not in title_id_set:
                        errors.append(
                            f"titles[{i}].episodes[{j}].id ({ep['id']!r}) does not reference a title"
                        )

        quotes = title.get("quotes")
        if not isinstance(quotes, list):
            errors.append(f"titles[{i}].quotes must be a list")
        else:
            for j, q in enumerate(quotes):
                if not isinstance(q, dict) or any(
                    f not in q for f in ("text", "rating", "source", "author")
                ):
                    errors.append(
                        f"titles[{i}].quotes[{j}] must have text/rating/source/author"
                    )

    # ---- global collections ---------------------------------------------
    for key, fields in (
        ("aspects", (
            "id", "canonical", "aliases", "mentions", "sentiment",
            "pos", "neu", "neg", "pos_count", "neu_count", "neg_count", "top_opinions",
        )),
        ("opinions", ("aspect", "opinion", "polarity", "count", "example")),
        ("aspect_evidence", ("id", "aspect", "title_id", "term", "sentence", "polarity", "confidence", "method")),
        ("themes", ("id", "label", "top_terms", "coherence")),
        ("reviews", ("id", "title_id", "source", "author", "rating", "date", "summary", "body", "lang", "permalink")),
    ):
        items = payload.get(key)
        if not isinstance(items, list):
            errors.append(f"{key} must be a list")
            continue
        for i, item in enumerate(items):
            if not isinstance(item, dict):
                errors.append(f"{key}[{i}] must be an object")
                continue
            for field in fields:
                if field not in item:
                    errors.append(f"{key}[{i}].{field} missing")

    for i, asp in enumerate(payload.get("aspects") or []):
        if not isinstance(asp, dict):
            continue
        issue = _polarity_issue(asp)
        if issue:
            errors.append(f"aspects[{i}] {issue}")
        for j, top in enumerate(asp.get("top_opinions") or []):
            if not isinstance(top, dict) or any(f not in top for f in ("term", "count", "polarity")):
                errors.append(f"aspects[{i}].top_opinions[{j}] must have term/count/polarity")
        amodels = asp.get("models")
        if amodels is not None:
            if not isinstance(amodels, dict):
                errors.append(f"aspects[{i}].models must be an object")
            else:
                for mid, mm in amodels.items():
                    if aspect_model_ids is not None and mid not in aspect_model_ids:
                        errors.append(
                            f"aspects[{i}].models[{mid!r}] is not declared in aspect_models"
                        )
                    if not isinstance(mm, dict) or any(
                        f not in mm for f in (
                            "mentions", "sentiment", "pos", "neu", "neg",
                            "pos_count", "neu_count", "neg_count",
                        )
                    ):
                        errors.append(
                            f"aspects[{i}].models[{mid!r}] must have mentions/sentiment/"
                            "pos/neu/neg/pos_count/neu_count/neg_count"
                        )
                    else:
                        issue = _polarity_issue(mm)
                        if issue:
                            errors.append(f"aspects[{i}].models[{mid!r}] {issue}")

    for i, seg in enumerate(segments):
        if not isinstance(seg, dict):
            continue
        members = seg.get("members")
        if not isinstance(members, list):
            errors.append(f"segments[{i}].members must be a list")
            continue
        for j, member in enumerate(members):
            if member not in title_id_set:
                errors.append(
                    f"segments[{i}].members[{j}] ({member!r}) does not reference a title"
                )

    # ---- reviews cross-refs + corpus_stats consistency -------------------
    reviews = payload.get("reviews")
    if not isinstance(reviews, list):
        reviews = []
    review_ids: set[Any] = set()
    review_count_by_title: dict[Any, int] = {}
    rating_sum_by_title: dict[Any, float] = {}
    source_counts: dict[str, int] = {}
    lang_counts: dict[str, int] = {}
    authors: set[Any] = set()
    all_dates: list[str] = []
    total_rating = 0.0
    for i, rv in enumerate(reviews):
        if not isinstance(rv, dict):
            continue
        rid = rv.get("id")
        if rid in review_ids:
            errors.append(f"reviews[{i}].id ({rid!r}) is duplicated")
        review_ids.add(rid)
        tid = rv.get("title_id")
        if tid not in title_id_set:
            errors.append(f"reviews[{i}].title_id ({tid!r}) does not reference a title")
        else:
            review_count_by_title[tid] = review_count_by_title.get(tid, 0) + 1
            rating = rv.get("rating")
            if _is_num(rating):
                rating_sum_by_title[tid] = rating_sum_by_title.get(tid, 0.0) + float(rating)
        if "rating" in rv and (not _is_num(rv["rating"]) or not 0 <= rv["rating"] <= 10):
            errors.append(f"reviews[{i}].rating must be a number in 0..10")
        if rv.get("source") not in REVIEW_SOURCES:
            errors.append(f"reviews[{i}].source must be one of {REVIEW_SOURCES}")
        else:
            source_counts[rv["source"]] = source_counts.get(rv["source"], 0) + 1
        if rv.get("lang") not in REVIEW_LANGS:
            errors.append(f"reviews[{i}].lang must be one of {REVIEW_LANGS}")
        else:
            lang_counts[rv["lang"]] = lang_counts.get(rv["lang"], 0) + 1
        if "author" in rv:
            authors.add(rv["author"])
        if isinstance(rv.get("date"), str):
            all_dates.append(rv["date"])
        if _is_num(rv.get("rating")):
            total_rating += float(rv["rating"])

    for i, evd in enumerate(payload.get("aspect_evidence") or []):
        if isinstance(evd, dict) and evd.get("title_id") not in title_id_set:
            errors.append(
                f"aspect_evidence[{i}].title_id ({evd.get('title_id')!r}) does not reference a title"
            )

    # per-title review_count / histogram / avg_rating consistency
    for i, title in enumerate(titles):
        if not isinstance(title, dict):
            continue
        tid = title.get("id")
        actual_count = review_count_by_title.get(tid, 0)
        if title.get("review_count") != actual_count:
            errors.append(
                f"titles[{i}].review_count ({title.get('review_count')!r}) != "
                f"reviews rows for title ({actual_count})"
            )
        hist = title.get("rating_histogram")
        if isinstance(hist, list) and len(hist) == 10 and all(_is_num(v) for v in hist):
            if sum(hist) != actual_count:
                errors.append(
                    f"titles[{i}].rating_histogram sums to {sum(hist)} (expected {actual_count})"
                )
        avg = title.get("avg_rating")
        if actual_count:
            expected_avg = rating_sum_by_title.get(tid, 0.0) / actual_count
            if not _is_num(avg) or not _close(avg, expected_avg, tol=0.02):
                errors.append(
                    f"titles[{i}].avg_rating ({avg!r}) != mean of its review ratings ({expected_avg:.2f})"
                )

    # corpus_stats internal consistency
    if stats:
        type_counts = {"movie": 0, "show": 0}
        for t in titles:
            if isinstance(t, dict) and t.get("type") in type_counts:
                type_counts[t["type"]] += 1
        if stats.get("movies") != type_counts["movie"]:
            errors.append(
                f"corpus_stats.movies ({stats.get('movies')!r}) != titles of type movie ({type_counts['movie']})"
            )
        if stats.get("shows") != type_counts["show"]:
            errors.append(
                f"corpus_stats.shows ({stats.get('shows')!r}) != titles of type show ({type_counts['show']})"
            )
        if stats.get("reviews") != len(reviews):
            errors.append(
                f"corpus_stats.reviews ({stats.get('reviews')!r}) != reviews length ({len(reviews)})"
            )
        if stats.get("reviewers") != len(authors):
            errors.append(
                f"corpus_stats.reviewers ({stats.get('reviewers')!r}) != distinct review authors ({len(authors)})"
            )
        sources = stats.get("sources") if isinstance(stats.get("sources"), dict) else {}
        for src in REVIEW_SOURCES:
            if sources.get(src) != source_counts.get(src, 0):
                errors.append(
                    f"corpus_stats.sources.{src} ({sources.get(src)!r}) != "
                    f"review rows for {src} ({source_counts.get(src, 0)})"
                )
        if sum(v for v in sources.values() if _is_num(v)) != len(reviews):
            errors.append(
                f"corpus_stats.sources counts ({sum(v for v in sources.values() if _is_num(v))}) "
                f"!= reviews length ({len(reviews)})"
            )
        languages = stats.get("languages") if isinstance(stats.get("languages"), dict) else {}
        for lang in REVIEW_LANGS:
            if languages.get(lang) != lang_counts.get(lang, 0):
                errors.append(
                    f"corpus_stats.languages[{lang!r}] ({languages.get(lang)!r}) != "
                    f"review rows ({lang_counts.get(lang, 0)})"
                )
        if sum(v for v in languages.values() if _is_num(v)) != len(reviews):
            errors.append(
                f"corpus_stats.languages counts ({sum(v for v in languages.values() if _is_num(v))}) "
                f"!= reviews length ({len(reviews)})"
            )
        if all_dates:
            if stats.get("date_min") != min(all_dates):
                errors.append(
                    f"corpus_stats.date_min ({stats.get('date_min')!r}) != earliest review date ({min(all_dates)!r})"
                )
            if stats.get("date_max") != max(all_dates):
                errors.append(
                    f"corpus_stats.date_max ({stats.get('date_max')!r}) != latest review date ({max(all_dates)!r})"
                )
        if reviews:
            corpus_avg = total_rating / len(reviews)
            if not _is_num(stats.get("avg_rating")) or not _close(stats.get("avg_rating"), corpus_avg, tol=0.02):
                errors.append(
                    f"corpus_stats.avg_rating ({stats.get('avg_rating')!r}) != mean review rating ({corpus_avg:.2f})"
                )

    # ---- similarity: matrix, coords, clusters ----------------------------
    sim = payload.get("similarity") or {}
    for k in ("method", "labels", "matrix", "coords", "clusters"):
        if k not in sim:
            errors.append(f"similarity.{k} missing")

    labels = sim.get("labels") if isinstance(sim.get("labels"), list) else []
    matrix = sim.get("matrix") if isinstance(sim.get("matrix"), list) else []
    coords = sim.get("coords") if isinstance(sim.get("coords"), list) else []
    clusters = sim.get("clusters") if isinstance(sim.get("clusters"), list) else []
    if "labels" in sim and not isinstance(sim.get("labels"), list):
        errors.append("similarity.labels must be a list")
    if "matrix" in sim and not isinstance(sim.get("matrix"), list):
        errors.append("similarity.matrix must be a list")
    if "coords" in sim and not isinstance(sim.get("coords"), list):
        errors.append("similarity.coords must be a list")
    if "clusters" in sim and not isinstance(sim.get("clusters"), list):
        errors.append("similarity.clusters must be a list")

    if labels:
        if len(set(labels)) != len(labels):
            errors.append("similarity.labels contains duplicates")
        for i, label in enumerate(labels):
            if label not in title_id_set:
                errors.append(f"similarity.labels[{i}] ({label!r}) does not reference a title")
        if set(labels) != title_id_set:
            errors.append(
                "similarity.labels must list every title exactly once "
                f"(missing {len(title_id_set - set(labels))}, extra {len(set(labels) - title_id_set)})"
            )
        n = len(labels)
        if len(matrix) != n:
            errors.append(f"similarity.matrix has {len(matrix)} rows (expected {n})")
        else:
            for i, row in enumerate(matrix):
                if not isinstance(row, list) or len(row) != n:
                    errors.append(f"similarity.matrix[{i}] must have {n} entries")
                    break
                if not all(_is_num(v) for v in row):
                    errors.append(f"similarity.matrix[{i}] must contain numbers")
                    break

    # coords: one entry per title with x/y + matching cluster
    coord_ids: list[Any] = []
    for i, c in enumerate(coords):
        if not isinstance(c, dict) or any(f not in c for f in ("id", "x", "y", "cluster")):
            errors.append(f"similarity.coords[{i}] must have id/x/y/cluster")
            continue
        if not _is_num(c.get("x")) or not _is_num(c.get("y")):
            errors.append(f"similarity.coords[{i}] x/y must be numbers")
        cid = c.get("id")
        if cid not in title_id_set:
            errors.append(f"similarity.coords[{i}].id ({cid!r}) does not reference a title")
        else:
            coord_ids.append(cid)
            if c.get("cluster") != title_cluster.get(cid):
                errors.append(
                    f"similarity.coords[{i}].cluster ({c.get('cluster')!r}) != "
                    f"titles[{cid!r}].cluster_id ({title_cluster.get(cid)!r})"
                )
    if len(coord_ids) != len(set(coord_ids)):
        errors.append("similarity.coords lists a title more than once")
    if coords and set(coord_ids) != title_id_set:
        errors.append(
            "similarity.coords must include every title exactly once "
            f"(missing {len(title_id_set - set(coord_ids))}, extra {len(set(coord_ids) - title_id_set)})"
        )

    # clusters: id/label/color_var/members; every title in exactly one cluster
    cluster_ids: set[Any] = set()
    member_counts: dict[Any, int] = {}
    for i, cl in enumerate(clusters):
        if not isinstance(cl, dict):
            errors.append(f"similarity.clusters[{i}] must be an object")
            continue
        for field in ("id", "label", "color_var", "members"):
            if field not in cl:
                errors.append(f"similarity.clusters[{i}].{field} missing")
        cid = cl.get("id")
        if cid in cluster_ids:
            errors.append(f"similarity.clusters[{i}].id ({cid!r}) is duplicated")
        cluster_ids.add(cid)
        if "color_var" in cl and cl["color_var"] not in CLUSTER_COLOR_VARS:
            errors.append(
                f"similarity.clusters[{i}].color_var ({cl['color_var']!r}) must be one of "
                f"{', '.join(CLUSTER_COLOR_VARS)}"
            )
        members = cl.get("members")
        if isinstance(members, list):
            expected_members = {tid for tid in title_ids if title_cluster.get(tid) == cid}
            for j, member in enumerate(members):
                if member not in title_id_set:
                    errors.append(
                        f"similarity.clusters[{i}].members[{j}] ({member!r}) does not reference a title"
                    )
                else:
                    member_counts[member] = member_counts.get(member, 0) + 1
                    if title_cluster.get(member) != cid:
                        errors.append(
                            f"similarity.clusters[{i}].members[{j}] ({member!r}) has "
                            f"cluster_id {title_cluster.get(member)!r}, not {cid!r}"
                        )
            if set(members) != expected_members:
                errors.append(
                    f"similarity.clusters[{i}].members does not match titles with cluster_id {cid!r}"
                )
        else:
            errors.append(f"similarity.clusters[{i}].members must be a list")

    for i, title in enumerate(titles):
        if not isinstance(title, dict):
            continue
        cid = title.get("cluster_id")
        if cid not in cluster_ids:
            errors.append(
                f"titles[{i}].cluster_id ({cid!r}) does not match any similarity.clusters[].id"
            )
    if clusters:
        for tid in title_ids:
            if member_counts.get(tid, 0) != 1:
                errors.append(
                    f"title {tid!r} appears in {member_counts.get(tid, 0)} similarity.clusters[].members "
                    "(expected exactly 1)"
                )

    # ---- optional extra map projections (TF-IDF / LSA-SVD / XLM-R) ------
    methods = sim.get("methods")
    if methods is not None:
        if not isinstance(methods, dict):
            errors.append("similarity.methods must be an object")
        else:
            for mid, m_obj in methods.items():
                if not isinstance(m_obj, dict):
                    errors.append(f"similarity.methods[{mid!r}] must be an object")
                    continue
                for field in ("id", "label", "coords", "clusters"):
                    if field not in m_obj:
                        errors.append(f"similarity.methods[{mid!r}].{field} missing")
                if m_obj.get("id") != mid:
                    errors.append(f"similarity.methods[{mid!r}].id must equal its key")
                m_coords = m_obj.get("coords") if isinstance(m_obj.get("coords"), list) else []
                m_clusters = m_obj.get("clusters") if isinstance(m_obj.get("clusters"), list) else []
                if "coords" in m_obj and not isinstance(m_obj.get("coords"), list):
                    errors.append(f"similarity.methods[{mid!r}].coords must be a list")
                if "clusters" in m_obj and not isinstance(m_obj.get("clusters"), list):
                    errors.append(f"similarity.methods[{mid!r}].clusters must be a list")

                m_coord_cluster: dict[str, Any] = {}
                m_coord_ids: list[str] = []
                for i, c in enumerate(m_coords):
                    if not isinstance(c, dict) or any(f not in c for f in ("id", "x", "y", "cluster")):
                        errors.append(f"similarity.methods[{mid!r}].coords[{i}] must have id/x/y/cluster")
                        continue
                    if not _is_num(c.get("x")) or not _is_num(c.get("y")):
                        errors.append(f"similarity.methods[{mid!r}].coords[{i}] x/y must be numbers")
                    cid = c.get("id")
                    if cid not in title_id_set:
                        errors.append(
                            f"similarity.methods[{mid!r}].coords[{i}].id ({cid!r}) does not reference a title"
                        )
                    else:
                        m_coord_ids.append(cid)
                        m_coord_cluster[cid] = c.get("cluster")
                if len(m_coord_ids) != len(set(m_coord_ids)):
                    errors.append(f"similarity.methods[{mid!r}].coords lists a title more than once")
                if m_coords and set(m_coord_ids) != title_id_set:
                    errors.append(
                        f"similarity.methods[{mid!r}].coords must include every title exactly once "
                        f"(missing {len(title_id_set - set(m_coord_ids))}, extra {len(set(m_coord_ids) - title_id_set)})"
                    )

                m_cluster_ids: set[Any] = set()
                m_member_counts: dict[Any, int] = {}
                for i, cl in enumerate(m_clusters):
                    if not isinstance(cl, dict):
                        errors.append(f"similarity.methods[{mid!r}].clusters[{i}] must be an object")
                        continue
                    for field in ("id", "label", "color_var", "members"):
                        if field not in cl:
                            errors.append(f"similarity.methods[{mid!r}].clusters[{i}].{field} missing")
                    cl_id = cl.get("id")
                    if cl_id in m_cluster_ids:
                        errors.append(f"similarity.methods[{mid!r}].clusters[{i}].id ({cl_id!r}) is duplicated")
                    m_cluster_ids.add(cl_id)
                    if "color_var" in cl and cl["color_var"] not in CLUSTER_COLOR_VARS:
                        errors.append(
                            f"similarity.methods[{mid!r}].clusters[{i}].color_var ({cl['color_var']!r}) must be one of "
                            f"{', '.join(CLUSTER_COLOR_VARS)}"
                        )
                    members = cl.get("members")
                    if isinstance(members, list):
                        expected_members = {
                            tid for tid in title_ids if m_coord_cluster.get(tid) == cl_id
                        }
                        for j, member in enumerate(members):
                            if member not in title_id_set:
                                errors.append(
                                    f"similarity.methods[{mid!r}].clusters[{i}].members[{j}] ({member!r}) "
                                    "does not reference a title"
                                )
                            else:
                                m_member_counts[member] = m_member_counts.get(member, 0) + 1
                                if m_coord_cluster.get(member) != cl_id:
                                    errors.append(
                                        f"similarity.methods[{mid!r}].clusters[{i}].members[{j}] ({member!r}) has "
                                        f"cluster {m_coord_cluster.get(member)!r}, not {cl_id!r}"
                                    )
                        if set(members) != expected_members:
                            errors.append(
                                f"similarity.methods[{mid!r}].clusters[{i}].members does not match "
                                f"coords with cluster {cl_id!r}"
                            )
                    else:
                        errors.append(f"similarity.methods[{mid!r}].clusters[{i}].members must be a list")
                if m_clusters:
                    for tid in title_ids:
                        if m_member_counts.get(tid, 0) != 1:
                            errors.append(
                                f"similarity.methods[{mid!r}]: title {tid!r} appears in "
                                f"{m_member_counts.get(tid, 0)} cluster members (expected exactly 1)"
                            )
                    for tid, cid in m_coord_cluster.items():
                        if cid not in m_cluster_ids:
                            errors.append(
                                f"similarity.methods[{mid!r}].coords[{tid!r}].cluster ({cid!r}) "
                                "does not match any cluster id"
                            )

    ev = payload.get("eval") or {}
    for k in ("absa", "aspect_extraction", "segments", "themes", "similarity"):
        if k not in ev:
            errors.append(f"eval.{k} missing")

    if not isinstance(payload.get("slide_stats"), dict):
        errors.append("slide_stats must be an object")
    return errors


def validate_text(text: str) -> dict[str, Any]:
    payload = parse_payload(text)
    errors = validate_payload(payload)
    if errors:
        preview = "\n  - " + "\n  - ".join(errors[:20])
        more = f"\n  ... and {len(errors) - 20} more" if len(errors) > 20 else ""
        raise ValueError(f"data.js failed the schema shape self-check:{preview}{more}")
    return payload


def _report(payload: dict[str, Any], target: Path) -> None:
    meta = payload["meta"]
    size = target.stat().st_size
    print(
        f"Wrote {target} ({size:,} bytes) | mock={meta['mock']} | "
        f"titles={len(payload['titles'])} reviews={len(payload['reviews'])} "
        f"aspects={len(payload['aspects'])} opinions={len(payload['opinions'])} "
        f"evidence={len(payload['aspect_evidence'])} themes={len(payload['themes'])}"
    )


def use_mock(target: Path = DATA_JS, mock_path: Path = MOCK_JS) -> int:
    if not mock_path.exists():
        print(f"ERROR: mock fixture not found: {mock_path}", file=sys.stderr)
        return 1
    text = mock_path.read_text(encoding="utf-8")
    try:
        payload = validate_text(text)
    except ValueError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(text, encoding="utf-8")
    if payload["meta"].get("mock") is not True:
        print("WARNING: mock fixture does not declare meta.mock = true", file=sys.stderr)
    _report(payload, target)
    print("Schema shape self-check: OK")
    return 0


def export_from_db(target: Path = DATA_JS, split_reviews: bool = False) -> int:
    try:
        from nlp.export import export
    except ImportError as exc:
        print(f"ERROR: could not import nlp.export: {exc}", file=sys.stderr)
        return 1
    try:
        export(split_reviews=split_reviews)
    except Exception as exc:  # noqa: BLE001 - surface clear CLI error
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    if not target.exists():
        print(
            f"ERROR: export finished but {target} was not written.\n"
            "Run `python build_site.py --mock` to use the design fixture.",
            file=sys.stderr,
        )
        return 1
    text = target.read_text(encoding="utf-8")
    try:
        payload = validate_text(text)
    except ValueError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    _report(payload, target)
    print("Schema shape self-check: OK")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Regenerate web/data.js from SQLite (or copy the mock fixture)."
    )
    parser.add_argument(
        "--mock", action="store_true",
        help="Copy web/mock/data.mock.js to web/data.js (design fixture).",
    )
    parser.add_argument(
        "--split-reviews", action="store_true",
        help="Accepted placeholder: write reviews to web/data.reviews.js if payload is huge (M5+).",
    )
    parser.add_argument(
        "--web-dir", default=str(WEB_DIR),
        help="Override the output web/ folder (default: web/).",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    web_dir = Path(args.web_dir)
    target = web_dir / "data.js"
    mock_path = web_dir / "mock" / "data.mock.js"
    if args.mock:
        if args.split_reviews:
            print("Note: --split-reviews is a placeholder; mock fixture stays in one file.")
        return use_mock(target=target, mock_path=mock_path)
    return export_from_db(target=target, split_reviews=args.split_reviews)


if __name__ == "__main__":
    raise SystemExit(main())
