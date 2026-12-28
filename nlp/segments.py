"""Stage 6: Audience segmentation via reviewer-level clustering.

Builds reviewer profiles from ``reviews`` and ``aspect_mentions``, runs KMeans
over standardized features (k in 2..6 selected by silhouette score), names each
segment from its centroid characteristics, and writes ``reviewer_profiles``,
``segments``, and ``docs/eval/segments.json``.

CLI::
    python -m nlp.segments
"""
from __future__ import annotations

import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

from scraper.store import analysis_run, connect

EVAL_PATH = Path("docs/eval/segments.json")

TECH_ASPECTS = {3, 6, 7, 8}  # direction, cinematography, editing_pacing, production
STORY_ASPECTS = {2, 4, 12, 13}  # story, screenplay, social_message, ending


def _name_segment(centroid: dict[str, float], idx: int) -> tuple[str, str]:
    r = centroid["mean_rating"]
    t = centroid["technical_score"]
    s = centroid["story_score"]
    sent = centroid["sentiment_mean"]
    vol = centroid["reviews_written"]

    if r >= 8.2 and sent >= 0.25:
        if vol >= 2.0:
            return (
                "Devoted Enthusiasts",
                "Frequent reviewers who rate generously (avg >= 8.2) and express strong positive sentiment.",
            )
        return (
            "Warm Supporters",
            "Mainstream viewers with high ratings and appreciative sentiment toward performances and story.",
        )
    if r <= 5.2 or sent <= -0.10:
        return (
            "Sceptical Critics",
            "Critical reviewers with lower average ratings and sharper negative sentiment on flaws.",
        )
    if t > s + 0.12:
        return (
            "Craft & Technical Watchers",
            "Viewers focused on direction, cinematography, pacing, and production quality.",
        )
    if s > t + 0.12:
        return (
            "Story & Theme Seekers",
            "Viewers anchored on screenplay, narrative depth, dialogue, and social themes.",
        )
    return (
        f"Balanced Regulars {idx + 1}",
        "Moderate-rating viewers weighing both story and craft fairly evenly.",
    )


def run_segments(db_path: str | Path | None = None) -> dict[str, Any]:
    conn = connect(db_path)
    try:
        # Latest absa run_id
        absa_row = conn.execute(
            "SELECT MAX(run_id) FROM analysis_runs WHERE stage = 'absa'"
        ).fetchone()
        absa_run_id = absa_row[0] if absa_row and absa_row[0] is not None else None

        rev_rows = conn.execute(
            "SELECT id, title_id, source, author, author_id, rating FROM reviews"
        ).fetchall()

        # Aspect stats per review_id
        rev_tech: Counter[int] = Counter()
        rev_story: Counter[int] = Counter()
        rev_total_asp: Counter[int] = Counter()
        rev_pol: dict[int, list[float]] = defaultdict(list)

        if absa_run_id is not None:
            for m in conn.execute(
                "SELECT review_id, aspect_id, polarity FROM aspect_mentions WHERE run_id = ?",
                (absa_run_id,),
            ):
                rid, aid, pol = int(m[0]), int(m[1]), float(m[2])
                rev_total_asp[rid] += 1
                if aid in TECH_ASPECTS:
                    rev_tech[rid] += 1
                elif aid in STORY_ASPECTS:
                    rev_story[rid] += 1
                rev_pol[rid].append(pol)

        # Group by author_key
        prof_data: dict[str, dict[str, Any]] = defaultdict(lambda: {
            "titles": set(),
            "reviews": 0,
            "ratings": [],
            "tech": 0,
            "story": 0,
            "asp_total": 0,
            "pols": [],
        })

        for r in rev_rows:
            rid = int(r["id"])
            akey = r["author_id"] or f"{r['source']}:{(r['author'] or 'anonymous').strip().lower()}"
            p = prof_data[akey]
            p["titles"].add(r["title_id"])
            p["reviews"] += 1
            if r["rating"] is not None:
                p["ratings"].append(float(r["rating"]))
            p["tech"] += rev_tech.get(rid, 0)
            p["story"] += rev_story.get(rid, 0)
            p["asp_total"] += rev_total_asp.get(rid, 0)
            p["pols"].extend(rev_pol.get(rid, []))

        keys = list(prof_data.keys())
        global_mean_rating = float(
            np.mean([r["rating"] for r in rev_rows if r["rating"] is not None])
        )

        feat_matrix = []
        profiles_raw = []
        for k in keys:
            p = prof_data[k]
            n_rev = p["reviews"]
            n_tit = len(p["titles"])
            rats = p["ratings"]
            mean_r = float(np.mean(rats)) if rats else global_mean_rating
            std_r = float(np.std(rats)) if len(rats) > 1 else 0.0
            asp_tot = max(1, p["asp_total"])
            tech_s = p["tech"] / asp_tot
            story_s = p["story"] / asp_tot
            pols = p["pols"]
            sent_m = float(np.mean(pols)) if pols else (mean_r - 5.5) / 4.5
            pol_sp = float(np.std(pols)) if len(pols) > 1 else 0.0

            feat_matrix.append([
                math.log1p(n_rev),
                mean_r,
                std_r,
                tech_s,
                story_s,
                sent_m,
                pol_sp,
            ])
            profiles_raw.append((k, n_tit, n_rev, mean_r, std_r, tech_s, story_s, sent_m, pol_sp))

        X = StandardScaler().fit_transform(np.array(feat_matrix, dtype=float))

        # Choose k in 2..6 by silhouette on a deterministic sample (if >4000 reviewers, sample 4000 for silhouette speed)
        rng = np.random.RandomState(42)
        sil_idx = rng.choice(len(X), size=min(4000, len(X)), replace=False)
        X_sil = X[sil_idx]

        k_scores: dict[int, float] = {}
        best_k, best_sil = 4, -1.0
        models: dict[int, KMeans] = {}
        for k in range(2, 7):
            km = KMeans(n_clusters=k, n_init=10, random_state=42)
            labels_full = km.fit_predict(X)
            sil = float(silhouette_score(X_sil, labels_full[sil_idx]))
            k_scores[k] = round(sil, 4)
            models[k] = km
            if sil > best_sil:
                best_sil = sil
                best_k = k

        best_km = models[best_k]
        seg_labels = best_km.labels_

        # Build segment metadata
        seg_groups: dict[int, list[tuple[Any, ...]]] = defaultdict(list)
        for idx, prof in enumerate(profiles_raw):
            seg_groups[int(seg_labels[idx])].append(prof)

        used_names: set[str] = set()
        seg_rows: list[tuple[Any, ...]] = []
        for sid in range(best_k):
            members = seg_groups[sid]
            centroid = {
                "reviews_written": round(float(np.mean([m[2] for m in members])), 3),
                "mean_rating": round(float(np.mean([m[3] for m in members])), 3),
                "std_rating": round(float(np.mean([m[4] for m in members])), 3),
                "technical_score": round(float(np.mean([m[5] for m in members])), 3),
                "story_score": round(float(np.mean([m[6] for m in members])), 3),
                "sentiment_mean": round(float(np.mean([m[7] for m in members])), 3),
            }
            label, desc = _name_segment(centroid, sid)
            if label in used_names:
                label = f"{label} ({sid + 1})"
            used_names.add(label)

            top_terms = []
            if centroid["technical_score"] > centroid["story_score"]:
                top_terms.extend(["direction", "cinematography", "pacing"])
            else:
                top_terms.extend(["story", "screenplay", "acting"])
            if centroid["mean_rating"] >= 7.5:
                top_terms.extend(["masterpiece", "brilliant"])
            elif centroid["mean_rating"] <= 5.5:
                top_terms.extend(["slow", "disappointing"])
            else:
                top_terms.extend(["decent", "watchable"])

            seg_rows.append((
                sid,
                label,
                desc,
                len(members),
                json.dumps(top_terms),
                json.dumps(centroid),
                round(best_sil, 4),
            ))

        with analysis_run(conn, "segments", {"best_k": best_k, "silhouette": round(best_sil, 4)}) as run_id:
            prof_rows = [
                (
                    run_id,
                    prof[0],
                    prof[1],
                    prof[2],
                    round(prof[3], 3),
                    round(prof[4], 3),
                    round(prof[5], 3),
                    round(prof[6], 3),
                    round(prof[7], 3),
                    round(prof[8], 3),
                    int(seg_labels[idx]),
                )
                for idx, prof in enumerate(profiles_raw)
            ]
            conn.executemany(
                """
                INSERT INTO reviewer_profiles
                  (run_id, author_key, titles_reviewed, reviews_written, mean_rating,
                   std_rating, technical_score, story_score, sentiment_mean, polarity_spread, segment_id)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                prof_rows,
            )
            conn.executemany(
                """
                INSERT INTO segments
                  (run_id, segment_id, label, description, size, top_terms, centroid, silhouette)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                [(run_id, *r) for r in seg_rows],
            )
            conn.commit()

        eval_payload = {
            "best_k": best_k,
            "best_silhouette": round(best_sil, 4),
            "k_silhouette_curve": k_scores,
            "segments": [
                {"id": r[0], "label": r[1], "size": r[3], "centroid": json.loads(r[5])}
                for r in seg_rows
            ],
        }
        EVAL_PATH.parent.mkdir(parents=True, exist_ok=True)
        EVAL_PATH.write_text(json.dumps(eval_payload, indent=2), encoding="utf-8")
        print("Segments complete:", json.dumps({"run_id": run_id, "best_k": best_k, "silhouette": round(best_sil, 4)}))
        return eval_payload
    finally:
        conn.close()


if __name__ == "__main__":
    run_segments()
