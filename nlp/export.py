"""Stage 9: Export the latest analysis layer from SQLite to web/data.js.

Reads the latest ``run_id`` for every NLP stage from ``data/reviews.db``,
assembles the full ``window.SITE_DATA`` payload conforming to ``build_site.py``,
writes ``web/data.js`` (classic script, no fetch/CORS) and
``data/exports/site_data.json``.

CLI::
    python -m nlp.export
"""
from __future__ import annotations

import json
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import yaml

from nlp.preprocess import clean_raw_text
from scraper.store import connect

ROOT = Path(__file__).resolve().parent.parent
CLUSTER_LABELS_PATH = ROOT / "data" / "labeled" / "cluster_labels.yaml"
EVAL_DIR = ROOT / "docs" / "eval"
EXPORTS_DIR = ROOT / "data" / "exports"


def _latest_run_ids(conn) -> dict[str, int | None]:
    stages = ("preprocess", "ngrams", "aspects", "absa", "opinions", "segments", "themes", "similarity")
    out: dict[str, int | None] = {}
    for st in stages:
        row = conn.execute(
            "SELECT MAX(run_id) FROM analysis_runs WHERE stage = ?", (st,)
        ).fetchone()
        out[st] = int(row[0]) if row and row[0] is not None else None
    return out


def _is_num(v: Any) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool)


def _load_eval_json(name: str) -> dict[str, Any]:
    p = EVAL_DIR / name
    if p.exists():
        return json.loads(p.read_text(encoding="utf-8"))
    return {}


ABSA_MODEL_SPECS: tuple[tuple[str, str, str, str], ...] = (
    (
        "logreg_vader",
        "logreg+vader",
        "VADER + LogR",
        "TF-IDF (word 1–2 + char 3–5) LogisticRegression trained on the 300-review gold set, blended 70/30 with VADER compound.",
    ),
    (
        "xlm_roberta",
        "xlm_roberta",
        "XLM-RoBERTa",
        "Multilingual XLM-RoBERTa sentiment model (cardiffnlp), P(positive) − P(negative).",
    ),
)
ABSA_METHOD_TO_MODEL = {method: mid for mid, method, _label, _desc in ABSA_MODEL_SPECS}

THEME_MODEL_SPECS: tuple[tuple[str, str, str, str], ...] = (
    (
        "nmf",
        "tfidf+nmf",
        "NMF",
        "Per-title NMF over TF-IDF (word 1–2) terms from the title's own review chunks.",
    ),
    (
        "top2vec",
        "top2vec+xlm-roberta",
        "Top2Vec",
        "Per-title Top2Vec over XLM-RoBERTa chunk embeddings with document-space word prototypes.",
    ),
    (
        "xlm_roberta",
        "bertopic+xlm-roberta",
        "XLM-RoBERTa",
        "Per-title BERTopic clustering over XLM-RoBERTa chunk embeddings, with c-TF-IDF topic terms.",
    ),
)


def _agg_polarities(pols: list[float]) -> dict[str, Any]:
    """Aggregate mention polarities into sentiment + positive/neutral/negative shares.

    ``pos``/``neu``/``neg`` are normalized shares in [0, 1] that sum to 1.0
    (drift from 3-decimal rounding is absorbed by the largest share), and the
    matching ``*_count`` fields hold the raw mention counts behind them.
    """
    n = len(pols)
    if not n:
        return {
            "mentions": 0,
            "sentiment": 0.0,
            "pos": 0.0,
            "neu": 0.0,
            "neg": 0.0,
            "pos_count": 0,
            "neu_count": 0,
            "neg_count": 0,
        }
    pos_c = sum(1 for p in pols if p >= 0.15)
    neg_c = sum(1 for p in pols if p <= -0.15)
    neu_c = n - pos_c - neg_c
    shares = {
        "pos": round(pos_c / n, 3),
        "neu": round(neu_c / n, 3),
        "neg": round(neg_c / n, 3),
    }
    drift = round(1.0 - sum(shares.values()), 3)
    if drift:
        key = max(shares, key=shares.get)
        shares[key] = round(max(0.0, min(1.0, shares[key] + drift)), 3)
    return {
        "mentions": n,
        "sentiment": round(sum(pols) / n, 3),
        "pos": shares["pos"],
        "neu": shares["neu"],
        "neg": shares["neg"],
        "pos_count": pos_c,
        "neu_count": neu_c,
        "neg_count": neg_c,
    }


def _build_aspect_extraction_eval(
    conn,
    absa_run_id: int,
    aspects_run_id: int | None = None,
) -> dict[str, Any]:
    """Describe aspect-discovery + ABSA coverage from the latest ABSA run."""
    total_reviews = int(conn.execute("SELECT COUNT(*) FROM reviews").fetchone()[0])
    # Use the primary model's rows so the two model passes are not double counted.
    row = conn.execute(
        """
        SELECT COUNT(*) AS mentions,
               COUNT(DISTINCT review_id) AS covered_reviews,
               COUNT(DISTINCT aspect_id) AS aspects_hit
        FROM aspect_mentions
        WHERE run_id = ? AND method = 'logreg+vader'
        """,
        (absa_run_id,),
    ).fetchone()
    if not row or not row["mentions"]:
        row = conn.execute(
            """
            SELECT COUNT(*) AS mentions,
                   COUNT(DISTINCT review_id) AS covered_reviews,
                   COUNT(DISTINCT aspect_id) AS aspects_hit
            FROM aspect_mentions
            WHERE run_id = ?
            """,
            (absa_run_id,),
        ).fetchone()
    mentions = int(row["mentions"] or 0)
    covered = int(row["covered_reviews"] or 0)
    aspects_hit = int(row["aspects_hit"] or 0)
    methods = [
        r[0] for r in conn.execute(
            "SELECT DISTINCT method FROM aspect_mentions WHERE run_id = ? ORDER BY method",
            (absa_run_id,),
        ).fetchall()
    ]
    discover_params: dict[str, Any] = {}
    if aspects_run_id is not None:
        p_row = conn.execute(
            "SELECT params FROM analysis_runs WHERE run_id = ?", (aspects_run_id,)
        ).fetchone()
        if p_row and p_row["params"]:
            try:
                discover_params = json.loads(p_row["params"])
            except Exception:
                discover_params = {}
    payload: dict[str, Any] = {
        "method": "discovered aspects (noun-phrase mining + context clustering) matched by alias regex; scored with VADER+LogReg and XLM-RoBERTa",
        "discovery_method": discover_params.get("method", "discovered_noun_phrases+context_cluster"),
        "discovery_candidates": discover_params.get("candidates"),
        "aspect_models": methods,
        "labeled_spans": 0,
        "precision": None,
        "recall": None,
        "f1": None,
        "note": (
            "No hand-labeled aspect spans in data/labeled/; precision/recall not "
            "computed. Coverage metrics are computed from SQLite aspect_mentions "
            "(primary model pass)."
        ),
        "aspects_hit": aspects_hit,
        "mentions": mentions,
        "reviews_with_mentions": covered,
        "reviews_total": total_reviews,
        "review_coverage": round(covered / total_reviews, 4) if total_reviews else 0.0,
        "mentions_per_covered_review": round(mentions / covered, 2) if covered else 0.0,
    }
    EVAL_DIR.mkdir(parents=True, exist_ok=True)
    (EVAL_DIR / "aspect_extraction.json").write_text(
        json.dumps(payload, indent=2), encoding="utf-8"
    )
    return payload


def export(
    *,
    split_reviews: bool = False,
    web_dir: str | Path | None = None,
    db_path: str | Path | None = None,
) -> Path:
    """Write ``web/data.js`` (and optionally ``web/data.reviews.js``) from ``data/reviews.db``."""
    wdir = Path(web_dir) if web_dir else (ROOT / "web")
    wdir.mkdir(parents=True, exist_ok=True)
    EXPORTS_DIR.mkdir(parents=True, exist_ok=True)

    conn = connect(db_path)
    try:
        run_ids = _latest_run_ids(conn)
        missing = [k for k, v in run_ids.items() if v is None]
        if missing:
            raise RuntimeError(
                f"Missing analysis run(s) for: {', '.join(missing)}. "
                "Run `python -m nlp.run --all` first."
            )

        # 1. Load titles with >= 1 review
        title_rows = conn.execute(
            """
            SELECT t.*
            FROM titles t
            WHERE EXISTS (SELECT 1 FROM reviews r WHERE r.title_id = t.id)
            ORDER BY t.id
            """
        ).fetchall()
        if not title_rows:
            raise RuntimeError("No titles with reviews found in data/reviews.db.")

        title_ids = [r["id"] for r in title_rows]
        title_id_set = set(title_ids)

        # 2. Load reviews for those titles
        raw_reviews = conn.execute(
            """
            SELECT id, title_id, source, author, author_id, rating, review_date, summary, body, lang, permalink
            FROM reviews
            ORDER BY id
            """
        ).fetchall()

        # Pre-compute per-title known rating mean for filling NULL ratings cleanly
        known_rat_by_title: dict[str, list[float]] = defaultdict(list)
        for r in raw_reviews:
            if r["rating"] is not None:
                known_rat_by_title[r["title_id"]].append(float(r["rating"]))

        title_fallback_rating: dict[str, float] = {}
        for tr in title_rows:
            tid = tr["id"]
            if known_rat_by_title[tid]:
                title_fallback_rating[tid] = sum(known_rat_by_title[tid]) / len(known_rat_by_title[tid])
            elif tr["imdb_rating"] is not None:
                title_fallback_rating[tid] = float(tr["imdb_rating"])
            elif tr["letterboxd_rating"] is not None:
                title_fallback_rating[tid] = float(tr["letterboxd_rating"]) * 2.0
            else:
                title_fallback_rating[tid] = 7.0

        # Build exported reviews list & per-title stats
        exported_reviews: list[dict[str, Any]] = []
        rev_by_title: dict[str, list[dict[str, Any]]] = defaultdict(list)
        source_counts = {"imdb": 0, "letterboxd": 0}
        lang_counts = {"en": 0, "ur-roman": 0, "mixed": 0, "ur-arabic": 0}
        authors_set: set[str] = set()
        all_dates: list[str] = []
        rating_sum_all = 0.0
        rev_author_key: dict[int, str] = {}

        for r in raw_reviews:
            tid = r["title_id"]
            if tid not in title_id_set:
                continue
            src = r["source"]
            author = (r["author"] or "Anonymous").strip() or "Anonymous"
            akey = r["author_id"] or f"{src}:{author.lower()}"
            rev_author_key[int(r["id"])] = akey

            rat = float(r["rating"]) if r["rating"] is not None else title_fallback_rating[tid]
            rat = round(max(0.0, min(10.0, rat)), 2)
            lang = r["lang"] if r["lang"] in lang_counts else "en"
            dt = r["review_date"] or "2024-01-01"
            clean_body = clean_raw_text(None, r["body"], src)

            rv_obj = {
                "id": int(r["id"]),
                "title_id": tid,
                "source": src,
                "author": author,
                "rating": rat,
                "date": dt,
                "summary": (r["summary"] or "").strip(),
                "body": clean_body,
                "lang": lang,
                "permalink": r["permalink"] or "",
            }
            exported_reviews.append(rv_obj)
            rev_by_title[tid].append(rv_obj)
            source_counts[src] += 1
            lang_counts[lang] += 1
            authors_set.add(author)
            all_dates.append(dt)
            rating_sum_all += rat

        # 3. Load aspects
        aspect_rows = conn.execute(
            "SELECT aspect_id, canonical, aliases FROM aspects WHERE run_id = ? ORDER BY aspect_id",
            (run_ids["aspects"],),
        ).fetchall()
        asp_id_to_canon = {int(r["aspect_id"]): r["canonical"] for r in aspect_rows}

        # 4. Load aspect_mentions
        mention_rows = conn.execute(
            """
            SELECT rowid, review_id, title_id, aspect_id, matched_term, sentence, polarity, confidence, method
            FROM aspect_mentions WHERE run_id = ?
            """,
            (run_ids["absa"],),
        ).fetchall()

        # Per-method aspect aggregation: the default fields stay on the primary
        # model (logreg+vader), while every title also carries per-model rows
        # for the ABSA model-switching tabs.
        title_asp_model_stats: dict[str, dict[str, dict[int, list[float]]]] = defaultdict(
            lambda: defaultdict(lambda: defaultdict(list))
        )
        global_asp_model_pols: dict[str, dict[int, list[float]]] = defaultdict(lambda: defaultdict(list))
        mention_methods_present = sorted({m["method"] for m in mention_rows})
        primary_method = (
            ABSA_MODEL_SPECS[0][1]
            if ABSA_MODEL_SPECS[0][1] in mention_methods_present
            else (mention_methods_present[0] if mention_methods_present else ABSA_MODEL_SPECS[0][1])
        )
        aspect_evidence: list[dict[str, Any]] = []
        primary_rows = [m for m in mention_rows if m["method"] == primary_method]

        for idx, m in enumerate(primary_rows):
            tid = m["title_id"]
            aid = int(m["aspect_id"])
            pol = float(m["polarity"])
            if len(aspect_evidence) < 2500 and idx % max(1, len(primary_rows) // 2000) == 0:
                aspect_evidence.append({
                    "id": int(m["rowid"]),
                    "aspect": asp_id_to_canon.get(aid, "other"),
                    "title_id": tid,
                    "term": m["matched_term"],
                    "sentence": m["sentence"],
                    "polarity": round(pol, 3),
                    "confidence": round(float(m["confidence"]), 3),
                    "method": m["method"],
                })

        for m in mention_rows:
            method = m["method"]
            tid = m["title_id"]
            aid = int(m["aspect_id"])
            pol = float(m["polarity"])
            title_asp_model_stats[tid][method][aid].append(pol)
            global_asp_model_pols[method][aid].append(pol)

        def _aspect_rows_for(stats_by_aid: dict[int, list[float]]) -> list[dict[str, Any]]:
            rows: list[dict[str, Any]] = []
            for aid, pols in sorted(
                stats_by_aid.items(),
                key=lambda x: (-len(x[1]), asp_id_to_canon.get(x[0], "other")),
            ):
                agg = _agg_polarities(pols)
                rows.append({
                    "canonical": asp_id_to_canon.get(aid, "other"),
                    "mentions": agg["mentions"],
                    "sentiment": agg["sentiment"],
                    "pos": agg["pos"],
                    "neu": agg["neu"],
                    "neg": agg["neg"],
                    "pos_count": agg["pos_count"],
                    "neu_count": agg["neu_count"],
                    "neg_count": agg["neg_count"],
                })
            return rows

        # 5. Load opinions
        opinion_rows = conn.execute(
            """
            SELECT title_id, aspect_id, opinion_term, polarity, sentence
            FROM opinions WHERE run_id = ?
            """,
            (run_ids["opinions"],),
        ).fetchall()

        title_op_counts: dict[str, Counter[tuple[str, str]]] = defaultdict(Counter)
        title_op_pols: dict[str, dict[tuple[str, str], list[float]]] = defaultdict(lambda: defaultdict(list))
        global_op_counts: Counter[tuple[str, str]] = Counter()
        global_op_pols: dict[tuple[str, str], list[float]] = defaultdict(list)
        global_op_example: dict[tuple[str, str], str] = {}
        asp_op_counts: dict[int, Counter[str]] = defaultdict(Counter)
        asp_op_pols: dict[int, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))

        for op in opinion_rows:
            tid = op["title_id"]
            aid = int(op["aspect_id"])
            acan = asp_id_to_canon.get(aid, "other")
            oterm = op["opinion_term"]
            pol = float(op["polarity"])
            key = (acan, oterm)

            title_op_counts[tid][key] += 1
            title_op_pols[tid][key].append(pol)
            global_op_counts[key] += 1
            global_op_pols[key].append(pol)
            if key not in global_op_example:
                global_op_example[key] = op["sentence"]
            asp_op_counts[aid][oterm] += 1
            asp_op_pols[aid][oterm].append(pol)

        # Global aspects list (default sentiment = primary model; per-model
        # metrics are attached under "models" for clients that want them).
        exported_aspects = []
        aspect_model_methods = sorted(mention_methods_present)
        for r in aspect_rows:
            aid = int(r["aspect_id"])
            pols = global_asp_model_pols[primary_method].get(aid, [])
            agg = _agg_polarities(pols)
            top_ops = []
            for oterm, cnt in asp_op_counts[aid].most_common(10):
                op_p = asp_op_pols[aid][oterm]
                top_ops.append({
                    "term": oterm,
                    "count": int(cnt),
                    "polarity": round(sum(op_p) / len(op_p), 3),
                })
            per_model: dict[str, Any] = {}
            for meth in aspect_model_methods:
                mid = ABSA_METHOD_TO_MODEL.get(meth, meth)
                m_agg = _agg_polarities(global_asp_model_pols[meth].get(aid, []))
                per_model[mid] = {
                    "mentions": m_agg["mentions"],
                    "sentiment": m_agg["sentiment"],
                    "pos": m_agg["pos"],
                    "neu": m_agg["neu"],
                    "neg": m_agg["neg"],
                    "pos_count": m_agg["pos_count"],
                    "neu_count": m_agg["neu_count"],
                    "neg_count": m_agg["neg_count"],
                }
            exported_aspects.append({
                "id": aid,
                "canonical": r["canonical"],
                "aliases": json.loads(r["aliases"]),
                "mentions": agg["mentions"],
                "sentiment": agg["sentiment"],
                "pos": agg["pos"],
                "neu": agg["neu"],
                "neg": agg["neg"],
                "pos_count": agg["pos_count"],
                "neu_count": agg["neu_count"],
                "neg_count": agg["neg_count"],
                "top_opinions": top_ops,
                "models": per_model,
            })

        # Global opinions list (top 200)
        exported_opinions = []
        for (acan, oterm), cnt in global_op_counts.most_common(200):
            ps = global_op_pols[(acan, oterm)]
            exported_opinions.append({
                "aspect": acan,
                "opinion": oterm,
                "polarity": round(sum(ps) / len(ps), 3),
                "count": int(cnt),
                "example": global_op_example[(acan, oterm)],
            })

        # 6. Load segments + reviewer_profiles
        seg_rows = conn.execute(
            "SELECT segment_id, label, description, size, top_terms FROM segments WHERE run_id = ? ORDER BY segment_id",
            (run_ids["segments"],),
        ).fetchall()
        author_to_seg = {
            r["author_key"]: int(r["segment_id"])
            for r in conn.execute(
                "SELECT author_key, segment_id FROM reviewer_profiles WHERE run_id = ?",
                (run_ids["segments"],),
            )
        }

        title_seg_counts: dict[str, Counter[int]] = defaultdict(Counter)
        for rv in exported_reviews:
            akey = rev_author_key[rv["id"]]
            sid = author_to_seg.get(akey, 0)
            title_seg_counts[rv["title_id"]][sid] += 1

        seg_members: dict[int, list[str]] = defaultdict(list)
        title_primary_seg: dict[str, int] = {}
        for tid in title_ids:
            counts = title_seg_counts[tid]
            primary = counts.most_common(1)[0][0] if counts else int(seg_rows[0]["segment_id"])
            title_primary_seg[tid] = primary
            seg_members[primary].append(tid)

        exported_segments = [
            {
                "id": int(r["segment_id"]),
                "label": r["label"],
                "description": r["description"],
                "size": int(r["size"]),
                "top_terms": json.loads(r["top_terms"]),
                "members": seg_members.get(int(r["segment_id"]), []),
            }
            for r in seg_rows
        ]

        # 7. Load per-title themes + title_themes for every theme model in the latest run
        themes_eval = _load_eval_json("themes.json")
        theme_eval_models = (
            themes_eval.get("models") if isinstance(themes_eval.get("models"), dict) else {}
        )
        min_theme_reviews = 10
        if _is_num(themes_eval.get("min_reviews")):
            min_theme_reviews = int(themes_eval["min_reviews"])

        th_rows = conn.execute(
            "SELECT model, title_id, theme_id, label, top_terms, coherence "
            "FROM themes WHERE run_id = ? ORDER BY model, title_id, theme_id",
            (run_ids["themes"],),
        ).fetchall()
        th_by_model_title: dict[str, dict[str, list[dict[str, Any]]]] = defaultdict(
            lambda: defaultdict(list)
        )
        th_lookup: dict[tuple[str, str, int], dict[str, Any]] = {}
        for r in th_rows:
            model_id = str(r["model"] or "nmf")
            tid = str(r["title_id"] or "")
            theme_id = int(r["theme_id"])
            entry = {
                "id": theme_id,
                "title_id": tid,
                "label": r["label"],
                "top_terms": json.loads(r["top_terms"]),
                "coherence": round(float(r["coherence"]), 4),
            }
            th_by_model_title[model_id][tid].append(entry)
            th_lookup[(model_id, tid, theme_id)] = entry

        # Keep the canonical model order from THEME_MODEL_SPECS, then any extras.
        spec_order = [spec[0] for spec in THEME_MODEL_SPECS]
        present_theme_models = [
            mid for mid in spec_order if mid in th_by_model_title
        ] + sorted(mid for mid in th_by_model_title if mid not in spec_order)
        if not present_theme_models:
            raise RuntimeError(
                "Latest themes run has no themes rows. Run `python -m nlp.themes` first."
            )
        primary_theme_model = (
            "nmf" if "nmf" in present_theme_models else present_theme_models[0]
        )

        title_themes_by_model: dict[str, dict[str, list[dict[str, Any]]]] = {
            mid: defaultdict(list) for mid in present_theme_models
        }
        # Legacy top-level `themes` catalog: aggregate the primary model's
        # per-title theme labels by name so older pages can still look up labels.
        aggregate_by_label: dict[str, dict[str, Any]] = {}
        for r in conn.execute(
            "SELECT model, title_id, theme_id, weight FROM title_themes "
            "WHERE run_id = ? ORDER BY model, title_id, weight DESC, theme_id",
            (run_ids["themes"],),
        ):
            model_id = str(r["model"] or "nmf")
            if model_id not in title_themes_by_model:
                continue
            tid = str(r["title_id"] or "")
            theme_id = int(r["theme_id"])
            entry = th_lookup.get((model_id, tid, theme_id))
            label = entry["label"] if entry else f"Theme {theme_id}"
            weight = round(float(r["weight"]), 3)
            title_themes_by_model[model_id][tid].append({
                "label": label,
                "weight": weight,
            })
            if model_id == primary_theme_model:
                agg = aggregate_by_label.get(label)
                if agg is None:
                    agg = {
                        "label": label,
                        "top_terms": list(entry["top_terms"]) if entry else [],
                        "coherences": [],
                        "weight": 0.0,
                        "titles": set(),
                    }
                    aggregate_by_label[label] = agg
                elif entry and not agg["top_terms"]:
                    agg["top_terms"] = list(entry["top_terms"])
                if entry:
                    agg["coherences"].append(float(entry["coherence"]))
                agg["weight"] += weight
                agg["titles"].add(tid)

        exported_themes: list[dict[str, Any]] = []
        for new_id, (_label, agg) in enumerate(
            sorted(aggregate_by_label.items(), key=lambda kv: (-kv[1]["weight"], kv[0]))
        ):
            coh = (
                round(float(sum(agg["coherences"]) / len(agg["coherences"])), 4)
                if agg["coherences"] else 0.0
            )
            exported_themes.append({
                "id": new_id,
                "label": agg["label"],
                "top_terms": agg["top_terms"][:10],
                "coherence": coh,
                "weight": round(float(agg["weight"]), 3),
                "n_titles": len(agg["titles"]),
            })
        title_themes_map = title_themes_by_model[primary_theme_model]

        theme_models: dict[str, dict[str, Any]] = {}
        spec_by_id = {mid: (method, label, desc) for mid, method, label, desc in THEME_MODEL_SPECS}
        for mid in present_theme_models:
            method, label, desc = spec_by_id.get(
                mid, (mid, mid.replace("_", " ").title(), "")
            )
            m_eval = theme_eval_models.get(mid) if isinstance(theme_eval_models.get(mid), dict) else {}
            titles_for_mid = th_by_model_title[mid]
            n_titles = len(titles_for_mid)
            n_theme_rows = sum(len(v) for v in titles_for_mid.values())
            meta: dict[str, Any] = {
                "id": mid,
                "label": label,
                "method": method,
                "description": desc,
                "min_reviews": min_theme_reviews,
                "n_titles": n_titles,
                "n_themes_total": n_theme_rows,
                "avg_themes_per_title": round(n_theme_rows / n_titles, 2) if n_titles else 0.0,
            }
            if _is_num(m_eval.get("coherence")):
                meta["coherence"] = float(m_eval["coherence"])
            if _is_num(m_eval.get("fallback_titles")):
                meta["fallback_titles"] = int(m_eval["fallback_titles"])
            if m_eval.get("embedding_model"):
                meta["embedding_model"] = str(m_eval["embedding_model"])
            theme_models[mid] = meta

        # 8. Load similarity + title_coords + cluster_labels.yaml
        coord_rows = conn.execute(
            "SELECT title_id, x, y, cluster, method FROM title_coords WHERE run_id = ?",
            (run_ids["similarity"],),
        ).fetchall()
        coords_by_method: dict[str, dict[str, dict[str, Any]]] = defaultdict(dict)
        for r in coord_rows:
            m = str(r["method"] or "tfidf-mds")
            coords_by_method[m][r["title_id"]] = {
                "id": r["title_id"],
                "x": round(float(r["x"]), 3),
                "y": round(float(r["y"]), 3),
                "cluster": int(r["cluster"]),
            }
        baseline_coords = coords_by_method.get("tfidf-mds")
        if baseline_coords is None and coords_by_method:
            baseline_coords = next(iter(coords_by_method.values()))
        coords_by_tid = baseline_coords or {}

        cluster_labels: dict[int, str] = {}
        if CLUSTER_LABELS_PATH.exists():
            cl_yaml = yaml.safe_load(CLUSTER_LABELS_PATH.read_text(encoding="utf-8")) or {}
            for k, v in (cl_yaml.get("clusters") or {}).items():
                cluster_labels[int(k)] = str(v)

        cluster_members: dict[int, list[str]] = defaultdict(list)
        for tid in title_ids:
            cid = coords_by_tid[tid]["cluster"] if tid in coords_by_tid else 0
            cluster_members[cid].append(tid)

        exported_clusters = []
        for cid in sorted(cluster_members.keys()):
            exported_clusters.append({
                "id": cid,
                "label": cluster_labels.get(cid, f"Cluster {cid}"),
                "color_var": f"--c{cid % 6}",
                "members": cluster_members[cid],
            })

        # Extra map projections (TF-IDF baseline + LSA/SVD + XLM-RoBERTa)
        sim_eval = _load_eval_json("similarity.json")
        eval_methods = sim_eval.get("methods") if isinstance(sim_eval.get("methods"), dict) else {}
        method_specs = (
            ("tfidf", "TF-IDF", "tfidf-mds"),
            ("lsa_svd", "LSA / SVD", "lsa-svd-mds"),
            ("xlm_roberta", "XLM-RoBERTa", "xlm-roberta-mds"),
        )
        methods_export: dict[str, Any] = {}
        for mid, default_label, coords_method in method_specs:
            rows = coords_by_method.get(coords_method)
            if not rows:
                continue
            em = eval_methods.get(mid) if isinstance(eval_methods.get(mid), dict) else {}
            method_clusters = exported_clusters
            if mid != "tfidf":
                labels_by_cid: dict[int, str] = {}
                for k, v in (em.get("clusters") or {}).items():
                    if isinstance(v, dict):
                        labels_by_cid[int(k)] = str(v.get("label") or f"Cluster {k}")
                    else:
                        labels_by_cid[int(k)] = str(v)
                members_by_cid: dict[int, list[str]] = defaultdict(list)
                for tid in title_ids:
                    if tid in rows:
                        members_by_cid[int(rows[tid]["cluster"])].append(tid)
                method_clusters = [
                    {
                        "id": cid,
                        "label": labels_by_cid.get(cid, f"Cluster {cid}"),
                        "color_var": f"--c{cid % 6}",
                        "members": members_by_cid[cid],
                    }
                    for cid in sorted(members_by_cid)
                ]
            entry: dict[str, Any] = {
                "id": mid,
                "label": str(em.get("label") or default_label),
                "method": str(em.get("method") or f"{mid}-cosine+mds"),
                "description": str(em.get("description") or ""),
                "silhouette": em.get("silhouette"),
                "coords": [rows[tid] for tid in title_ids if tid in rows],
                "clusters": method_clusters,
            }
            for extra_key in (
                "n_components",
                "explained_variance_ratio",
                "model",
                "max_reviews_per_title",
                "max_length",
            ):
                if extra_key in em:
                    entry[extra_key] = em[extra_key]
            methods_export[mid] = entry

        sim_neighbors: dict[str, list[dict[str, Any]]] = defaultdict(list)
        sim_pair_scores: dict[tuple[str, str], float] = {}
        for r in conn.execute(
            "SELECT a, b, score FROM similarity WHERE run_id = ? ORDER BY score DESC",
            (run_ids["similarity"],),
        ):
            a, b, sc = r["a"], r["b"], round(float(r["score"]), 3)
            sim_pair_scores[(a, b)] = sc
            if len(sim_neighbors[a]) < 6 and b in title_id_set and b != a:
                sim_neighbors[a].append({"id": b, "score": sc})

        # Build square similarity matrix aligned with title_ids
        sim_matrix: list[list[float]] = []
        for a in title_ids:
            row = []
            for b in title_ids:
                if a == b:
                    row.append(1.0)
                else:
                    row.append(sim_pair_scores.get((a, b), sim_pair_scores.get((b, a), 0.0)))
            sim_matrix.append(row)

        # 9. Load ngrams per title
        title_ngrams: dict[str, dict[str, list[dict[str, Any]]]] = {
            tid: {"1": [], "2": [], "3": []} for tid in title_ids
        }
        for r in conn.execute(
            """
            SELECT title_id, n, term, count, tfidf, log_odds
            FROM ngrams
            WHERE run_id = ? AND title_id != '__corpus__'
            ORDER BY tfidf DESC
            """,
            (run_ids["ngrams"],),
        ):
            tid = r["title_id"]
            n_str = str(r["n"])
            if tid in title_ngrams and len(title_ngrams[tid][n_str]) < 20:
                title_ngrams[tid][n_str].append({
                    "term": r["term"],
                    "count": int(r["count"]),
                    "tfidf": round(float(r["tfidf"]), 4),
                    "log_odds": round(float(r["log_odds"]), 3),
                })

        # 10. Assemble titles[]
        exported_titles: list[dict[str, Any]] = []
        movies_n = 0
        shows_n = 0
        episodes_n = 0
        for tr in title_rows:
            tid = tr["id"]
            ttype = tr["type"]
            title_keys = set(tr.keys())
            imdb_type = tr["imdb_type"] if "imdb_type" in title_keys else None
            parent_series_id = tr["parent_series_id"] if "parent_series_id" in title_keys else None
            parent_series_title = tr["parent_series_title"] if "parent_series_title" in title_keys else None
            season_number = tr["season_number"] if "season_number" in title_keys else None
            episode_number = tr["episode_number"] if "episode_number" in title_keys else None
            is_episode = bool(parent_series_id) or imdb_type in ("tvEpisode", "podcastEpisode")
            if ttype == "movie":
                movies_n += 1
            else:
                shows_n += 1
            if is_episode:
                episodes_n += 1

            revs = rev_by_title[tid]
            rev_count = len(revs)
            avg_rat = round(sum(rv["rating"] for rv in revs) / rev_count, 2) if rev_count else 0.0

            hist = [0] * 10
            for rv in revs:
                b = min(9, max(0, int(round(rv["rating"])) - 1))
                hist[b] += 1

            # Aspects per title (default = primary model, plus per-model rows for tabs)
            title_model_stats = title_asp_model_stats[tid]
            asp_list = _aspect_rows_for(title_model_stats.get(primary_method, {}))
            aspects_by_model: dict[str, list[dict[str, Any]]] = {}
            for meth in aspect_model_methods:
                mid = ABSA_METHOD_TO_MODEL.get(meth, meth)
                aspects_by_model[mid] = _aspect_rows_for(title_model_stats.get(meth, {}))

            # Audience mix (positive shares summing to 1.0)
            seg_c = title_seg_counts[tid]
            tot_seg = sum(seg_c.values())
            mix = []
            if tot_seg > 0:
                for sid, c in seg_c.most_common():
                    mix.append({"segment_id": sid, "share": round(c / tot_seg, 4)})
                # Adjust rounding drift on first item so sum == 1.0
                diff = round(1.0 - sum(x["share"] for x in mix), 4)
                mix[0]["share"] = round(mix[0]["share"] + diff, 4)
            else:
                mix = [{"segment_id": exported_segments[0]["id"], "share": 1.0}]

            # Phrases (from top log-odds ngrams + opinion terms)
            phrases = []
            seen_ph = set()
            for (acan, oterm), cnt in title_op_counts[tid].most_common(10):
                if oterm not in seen_ph:
                    ps = title_op_pols[tid][(acan, oterm)]
                    phrases.append({"term": oterm, "polarity": round(sum(ps) / len(ps), 3)})
                    seen_ph.add(oterm)
            for gram in (title_ngrams[tid]["2"] + title_ngrams[tid]["1"])[:12]:
                t = gram["term"]
                if t not in seen_ph:
                    phrases.append({"term": t, "polarity": 0.0})
                    seen_ph.add(t)
                if len(phrases) >= 16:
                    break

            # Opinion pairs
            op_pairs = []
            for (acan, oterm), cnt in title_op_counts[tid].most_common(12):
                ps = title_op_pols[tid][(acan, oterm)]
                op_pairs.append({
                    "aspect": acan,
                    "opinion": oterm,
                    "polarity": round(sum(ps) / len(ps), 3),
                    "count": int(cnt),
                })

            # Representative quotes (up to 4)
            quotes = []
            for rv in sorted(revs, key=lambda x: len(x["body"]), reverse=True):
                if 25 <= len(rv["body"]) <= 350:
                    quotes.append({
                        "text": rv["body"],
                        "rating": rv["rating"],
                        "source": rv["source"],
                        "author": rv["author"],
                    })
                if len(quotes) >= 4:
                    break
            if not quotes and revs:
                rv = revs[0]
                quotes.append({
                    "text": rv["body"][:280],
                    "rating": rv["rating"],
                    "source": rv["source"],
                    "author": rv["author"],
                })

            cid = coords_by_tid[tid]["cluster"] if tid in coords_by_tid else 0
            exported_titles.append({
                "id": tid,
                "title": tr["title"],
                "original_title": tr["original_title"] or tr["title"],
                "type": ttype,
                "imdb_type": imdb_type or "",
                "is_episode": is_episode,
                "parent_series_id": parent_series_id or "",
                "parent_series_title": parent_series_title or "",
                "season_number": int(season_number) if season_number is not None else None,
                "episode_number": int(episode_number) if episode_number is not None else None,
                "episodes": [],
                "year": int(tr["release_year"]) if tr["release_year"] else None,
                "languages": json.loads(tr["languages"]) if tr["languages"] else [],
                "genres": json.loads(tr["genres"]) if tr["genres"] else [],
                "poster_url": tr["poster_url"] or "",
                "imdb_rating": tr["imdb_rating"],
                "letterboxd_rating": tr["letterboxd_rating"],
                "imdb_id": tr["imdb_id"] or "",
                "letterboxd_slug": tr["letterboxd_slug"] or "",
                "review_count": rev_count,
                "avg_rating": avg_rat,
                "rating_histogram": hist,
                "ngrams": title_ngrams[tid],
                "cluster_id": cid,
                "aspects": asp_list,
                "aspects_by_model": aspects_by_model,
                "themes": title_themes_map.get(tid, []),
                "themes_by_model": {
                    mid: title_themes_by_model[mid].get(tid, [])
                    for mid in present_theme_models
                },
                "audience_mix": mix,
                "phrases": phrases,
                "opinion_pairs": op_pairs,
                "segment_id": title_primary_seg[tid],
                "similar_to": sim_neighbors.get(tid, []),
                "quotes": quotes,
            })

        # Nest episodes with corpus reviews inside their parent series entry.
        episodes_by_parent: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for t in exported_titles:
            if t["is_episode"] and t["parent_series_id"]:
                episodes_by_parent[t["parent_series_id"]].append({
                    "id": t["id"],
                    "title": t["title"],
                    "season_number": t["season_number"],
                    "episode_number": t["episode_number"],
                    "review_count": t["review_count"],
                    "avg_rating": t["avg_rating"],
                })
        for t in exported_titles:
            eps = episodes_by_parent.get(t["id"])
            if eps:
                eps.sort(key=lambda e: (
                    e["season_number"] if e["season_number"] is not None else 0,
                    e["episode_number"] if e["episode_number"] is not None else 0,
                    e["title"],
                ))
                t["episodes"] = eps

        absa_eval = _load_eval_json("absa.json")
        eval_models = absa_eval.get("models") if isinstance(absa_eval.get("models"), dict) else {}
        aspect_models: dict[str, dict[str, Any]] = {}
        for mid, method, label, desc in ABSA_MODEL_SPECS:
            if method not in mention_methods_present:
                continue
            m_eval = eval_models.get(mid) if isinstance(eval_models.get(mid), dict) else {}
            entry: dict[str, Any] = {
                "id": mid,
                "label": label,
                "method": method,
                "description": desc,
            }
            for metric_key in (
                "heldout_accuracy",
                "heldout_macro_f1",
                "blend_heldout_accuracy",
                "blend_heldout_macro_f1",
            ):
                if metric_key in m_eval and _is_num(m_eval.get(metric_key)):
                    entry[metric_key] = float(m_eval[metric_key])
            if m_eval.get("model"):
                entry["model"] = m_eval["model"]
            aspect_models[mid] = entry
        for meth in mention_methods_present:
            mid = ABSA_METHOD_TO_MODEL.get(meth, meth)
            if mid not in aspect_models:
                aspect_models[mid] = {
                    "id": mid,
                    "label": mid.replace("_", " ").title(),
                    "method": meth,
                    "description": "",
                }

        eval_block = {
            "absa": absa_eval,
            "aspect_extraction": _build_aspect_extraction_eval(
                conn, run_ids["absa"], run_ids.get("aspects")
            ),
            "sentiment_300_benchmark": _load_eval_json("sentiment_300_benchmark.json"),
            "segments": _load_eval_json("segments.json"),
            "themes": themes_eval,
            "similarity": sim_eval,
        }

        corpus_stats = {
            "titles": len(exported_titles),
            "movies": movies_n,
            "shows": shows_n,
            "episodes": episodes_n,
            "reviews": len(exported_reviews),
            "reviewers": len(authors_set),
            "sources": source_counts,
            "languages": lang_counts,
            "date_min": min(all_dates) if all_dates else "",
            "date_max": max(all_dates) if all_dates else "",
            "avg_rating": round(rating_sum_all / len(exported_reviews), 2) if exported_reviews else 0.0,
        }

        top_titles_slide = [
            {"id": t["id"], "title": t["title"], "review_count": t["review_count"], "avg_rating": t["avg_rating"]}
            for t in sorted(exported_titles, key=lambda x: x["review_count"], reverse=True)[:10]
        ]

        payload: dict[str, Any] = {
            "meta": {
                "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                "schema_version": "1.7",
                "mock": False,
                "run_ids": run_ids,
            },
            "corpus_stats": corpus_stats,
            "titles": exported_titles,
            "aspects": exported_aspects,
            "aspect_models": aspect_models,
            "opinions": exported_opinions,
            "aspect_evidence": aspect_evidence,
            "segments": exported_segments,
            "themes": exported_themes,
            "theme_models": theme_models,
            "similarity": {
                "method": "tfidf-cosine+mds",
                "labels": title_ids,
                "matrix": sim_matrix,
                "coords": [coords_by_tid[tid] for tid in title_ids if tid in coords_by_tid],
                "clusters": exported_clusters,
                "methods": methods_export,
            },
            "reviews": exported_reviews,
            # eval_block uses themes_eval loaded above (kept for compatibility).
            "eval": eval_block,
            "slide_stats": {
                "corpus": corpus_stats,
                "top_titles": top_titles_slide,
                "top_aspects": [
                    {"canonical": a["canonical"], "mentions": a["mentions"], "sentiment": a["sentiment"]}
                    for a in sorted(exported_aspects, key=lambda x: x["mentions"], reverse=True)[:8]
                ],
                "segments": [
                    {"label": s["label"], "size": s["size"]} for s in exported_segments
                ],
                "clusters": [
                    {"label": c["label"], "count": len(c["members"])} for c in exported_clusters
                ],
            },
        }

        out_json = EXPORTS_DIR / "site_data.json"
        out_json.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")

        out_js = wdir / "data.js"
        if split_reviews:
            reviews_only = payload["reviews"]
            payload_main = dict(payload)
            payload_main["reviews"] = []
            out_js.write_text(
                "// web/data.js — GENERATED by nlp.export, do not edit\n"
                f"window.SITE_DATA = {json.dumps(payload_main, ensure_ascii=False)};\n",
                encoding="utf-8",
            )
            (wdir / "data.reviews.js").write_text(
                f"window.SITE_DATA.reviews = {json.dumps(reviews_only, ensure_ascii=False)};\n",
                encoding="utf-8",
            )
        else:
            out_js.write_text(
                "// web/data.js — GENERATED by nlp.export, do not edit\n"
                f"window.SITE_DATA = {json.dumps(payload, ensure_ascii=False)};\n",
                encoding="utf-8",
            )

        size_mb = out_js.stat().st_size / (1024 * 1024)
        print(f"Exported {out_js} ({size_mb:.2f} MB)")
        if size_mb > 40.0 and not split_reviews:
            print("WARNING: web/data.js exceeds 40 MB; consider running with --split-reviews.")
        return out_js
    finally:
        conn.close()


if __name__ == "__main__":
    export()
