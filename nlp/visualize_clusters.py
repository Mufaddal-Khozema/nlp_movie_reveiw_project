"""Render standalone SVG scatter plots for title clusters and reviewer segments.

Reads the latest ``similarity`` run (``title_coords``) and the latest ``segments``
run (``reviewer_profiles``) from ``data/reviews.db`` and writes:

  data/exports/clusters/title_clusters.svg
  data/exports/clusters/reviewer_segments.svg

Pure-Python SVG (no matplotlib dependency). CLI::

    python -m nlp.visualize_clusters
"""
from __future__ import annotations

import json
import math
import sqlite3
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parent.parent
DB_PATH = ROOT / "data" / "reviews.db"
OUT_DIR = ROOT / "data" / "exports" / "clusters"
SIMILARITY_EVAL = ROOT / "docs" / "eval" / "similarity.json"

PALETTE = ["#2563eb", "#dc2626", "#16a34a", "#d97706", "#7c3aed", "#0891b2", "#be185d", "#4d7c0f"]
METHODS = [
    ("tfidf-mds", "TF-IDF + MDS (Ward k=6)"),
    ("lsa-svd-mds", "LSA/SVD + MDS (Ward k=6)"),
    ("xlm-roberta-mds", "XLM-RoBERTa + MDS (Ward k=6)"),
]
MDS_RANGE = 10.0


def _esc(text: str) -> str:
    return (
        str(text)
        .replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
        .replace('"', "&quot;")
    )


def _load_cluster_labels() -> dict[str, dict[int, str]]:
    labels: dict[str, dict[int, str]] = {"tfidf-mds": {}}
    try:
        ev = json.loads(SIMILARITY_EVAL.read_text(encoding="utf-8"))
        for mkey, mdata in (ev.get("methods") or {}).items():
            method = mdata.get("method")
            if method:
                labels[method] = {
                    int(k): str(v.get("label", f"Cluster {k}"))
                    for k, v in (mdata.get("clusters") or {}).items()
                }
    except (OSError, ValueError):
        pass
    try:
        import yaml

        ypath = ROOT / "data" / "labeled" / "cluster_labels.yaml"
        cy = (yaml.safe_load(ypath.read_text(encoding="utf-8")) or {}).get("clusters") or {}
        labels["tfidf-mds"] = {int(k): str(v) for k, v in cy.items()}
    except Exception:
        pass
    return labels


def render_title_clusters(conn: sqlite3.Connection, out_path: Path) -> int:
    run_id = conn.execute("SELECT MAX(run_id) FROM title_coords").fetchone()[0]
    if run_id is None:
        raise RuntimeError("No title_coords rows found; run `python -m nlp.similarity` first.")

    names = {
        r[0]: r[1]
        for r in conn.execute("SELECT id, title FROM titles")
    }
    labels = _load_cluster_labels()

    rows = conn.execute(
        "SELECT title_id, x, y, cluster, method FROM title_coords WHERE run_id = ?",
        (run_id,),
    ).fetchall()
    by_method: dict[str, list[tuple[str, float, float, int]]] = {}
    for tid, x, y, cid, method in rows:
        by_method.setdefault(method, []).append((tid, float(x), float(y), int(cid)))

    panel_w, plot_h, top = 500, 420, 64
    legend_h = 150
    width = panel_w * len(METHODS)
    height = top + plot_h + legend_h + 24
    margin_l, margin_r = 34, 20
    inner_w = panel_w - margin_l - margin_r

    parts: list[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
        f'viewBox="0 0 {width} {height}" font-family="ui-sans-serif, system-ui, sans-serif">',
        f'<rect width="{width}" height="{height}" fill="#ffffff"/>',
        f'<text x="20" y="30" font-size="20" font-weight="700" fill="#111827">'
        f"Title clusters across representations (similarity run {run_id})</text>",
        f'<text x="20" y="51" font-size="12" fill="#6b7280">'
        f"2D metric MDS on cosine distance; {len(rows) // max(1, len(METHODS))} titles per panel</text>",
    ]

    for p_idx, (method, title) in enumerate(METHODS):
        ox = p_idx * panel_w + margin_l
        points = by_method.get(method, [])
        x0, y0 = p_idx * panel_w, top

        def sx(x: float) -> float:
            return ox + ((x + MDS_RANGE) / (2 * MDS_RANGE)) * inner_w

        def sy(y: float) -> float:
            return top + plot_h - ((y + MDS_RANGE) / (2 * MDS_RANGE)) * plot_h

        parts.append(f'<rect x="{x0 + 6}" y="{y0}" width="{panel_w - 12}" height="{plot_h}" '
                     f'rx="8" fill="#f9fafb" stroke="#e5e7eb"/>')
        parts.append(f'<text x="{x0 + 18}" y="{y0 + 22}" font-size="14" font-weight="700" fill="#111827">'
                     f"{_esc(title)}</text>")

        m_labels = labels.get(method, {})
        clusters = sorted({p[3] for p in points})
        for tid, x, y, cid in points:
            color = PALETTE[cid % len(PALETTE)]
            tname = names.get(tid, tid)
            parts.append(
                f'<circle cx="{sx(x):.1f}" cy="{sy(y):.1f}" r="4.2" fill="{color}" '
                f'fill-opacity="0.72" stroke="#ffffff" stroke-width="0.5">'
                f"<title>{_esc(tname)} — cluster {cid}</title></circle>"
            )

        ly = top + plot_h + 20
        for i, cid in enumerate(clusters):
            col_x = x0 + 18 + (i % 2) * (panel_w // 2 - 8)
            row_y = ly + (i // 2) * 20
            color = PALETTE[cid % len(PALETTE)]
            cnt = sum(1 for p in points if p[3] == cid)
            label = m_labels.get(cid, f"Cluster {cid}")
            if len(_esc(label)) > 34:
                label = label[:33] + "…"
            parts.append(f'<rect x="{col_x}" y="{row_y - 9}" width="10" height="10" rx="2" fill="{color}"/>')
            parts.append(f'<text x="{col_x + 15}" y="{row_y}" font-size="11" fill="#374151">'
                         f"{_esc(label)} ({cnt})</text>")

    parts.append("</svg>")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(parts), encoding="utf-8")
    return len(rows)


def render_reviewer_segments(conn: sqlite3.Connection, out_path: Path) -> int:
    run_id = conn.execute("SELECT MAX(run_id) FROM segments").fetchone()[0]
    if run_id is None:
        raise RuntimeError("No segments rows found; run `python -m nlp.segments` first.")

    seg_rows = conn.execute(
        "SELECT segment_id, label, size, silhouette FROM segments WHERE run_id = ? ORDER BY segment_id",
        (run_id,),
    ).fetchall()
    prof_rows = conn.execute(
        """
        SELECT reviews_written, mean_rating, std_rating, technical_score,
               story_score, sentiment_mean, polarity_spread, segment_id
        FROM reviewer_profiles WHERE run_id = ?
        """,
        (run_id,),
    ).fetchall()
    if not prof_rows:
        raise RuntimeError(f"No reviewer_profiles rows for segments run {run_id}.")

    raw = np.array(
        [[math.log1p(r[0]), r[1], r[2], r[3], r[4], r[5], r[6]] for r in prof_rows],
        dtype=float,
    )
    seg_ids = np.array([int(r[7]) for r in prof_rows])
    z = StandardScaler().fit_transform(raw)
    xy = PCA(n_components=2, random_state=42).fit_transform(z)
    max_abs = max(1e-6, float(np.abs(xy).max()))
    xy = xy / max_abs * 10.0

    width, height = 940, 640
    plot_x, plot_y, plot_w, plot_h = 60, 70, 760, 520

    def sx(x: float) -> float:
        return plot_x + ((x + MDS_RANGE) / (2 * MDS_RANGE)) * plot_w

    def sy(y: float) -> float:
        return plot_y + plot_h - ((y + MDS_RANGE) / (2 * MDS_RANGE)) * plot_h

    sil = float(seg_rows[0][3]) if seg_rows else 0.0
    parts: list[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
        f'viewBox="0 0 {width} {height}" font-family="ui-sans-serif, system-ui, sans-serif">',
        f'<rect width="{width}" height="{height}" fill="#ffffff"/>',
        f'<text x="20" y="30" font-size="20" font-weight="700" fill="#111827">'
        f"Reviewer segments (segments run {run_id}, k={len(seg_rows)}, silhouette={sil:.4f})</text>",
        f'<text x="20" y="50" font-size="12" fill="#6b7280">'
        f"PCA of standardized reviewer features; {len(raw)} reviewers</text>",
        f'<rect x="{plot_x}" y="{plot_y}" width="{plot_w}" height="{plot_h}" rx="8" '
        f'fill="#f9fafb" stroke="#e5e7eb"/>',
    ]

    # Plot minority segments first, largest last so sparse clusters stay visible.
    seg_sizes = {int(r[0]): int(r[2]) for r in seg_rows}
    order = sorted(range(len(raw)), key=lambda i: -seg_sizes.get(int(seg_ids[i]), 0))
    for i in order:
        cid = int(seg_ids[i])
        color = PALETTE[cid % len(PALETTE)]
        parts.append(
            f'<circle cx="{sx(xy[i, 0]):.1f}" cy="{sy(xy[i, 1]):.1f}" r="2.1" '
            f'fill="{color}" fill-opacity="0.38"/>'
        )

    for seg_id, label, size, _ in seg_rows:
        mask = seg_ids == int(seg_id)
        if not mask.any():
            continue
        cx, cy = float(xy[mask, 0].mean()), float(xy[mask, 1].mean())
        color = PALETTE[int(seg_id) % len(PALETTE)]
        parts.append(
            f'<circle cx="{sx(cx):.1f}" cy="{sy(cy):.1f}" r="7" fill="{color}" '
            f'stroke="#ffffff" stroke-width="2"/>'
        )
        parts.append(
            f'<text x="{sx(cx) + 11:.1f}" y="{sy(cy) - 8:.1f}" font-size="12" font-weight="700" '
            f'fill="{color}">{_esc(label)} (n={size})</text>'
        )

    lx, ly = 845, 90
    parts.append(f'<text x="{lx}" y="{ly}" font-size="13" font-weight="700" fill="#111827">Segments</text>')
    for idx, (seg_id, label, size, _) in enumerate(seg_rows):
        yy = ly + 26 + idx * 36
        color = PALETTE[int(seg_id) % len(PALETTE)]
        parts.append(f'<rect x="{lx}" y="{yy - 11}" width="12" height="12" rx="3" fill="{color}"/>')
        parts.append(f'<text x="{lx + 19}" y="{yy}" font-size="12" font-weight="600" fill="#111827">'
                     f"{_esc(label)}</text>")
        parts.append(f'<text x="{lx + 19}" y="{yy + 15}" font-size="11" fill="#6b7280">'
                     f"n={size}</text>")

    parts.append("</svg>")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(parts), encoding="utf-8")
    return len(raw)


def run_visualize() -> dict[str, str]:
    conn = sqlite3.connect(DB_PATH)
    try:
        title_path = OUT_DIR / "title_clusters.svg"
        seg_path = OUT_DIR / "reviewer_segments.svg"
        n_titles = render_title_clusters(conn, title_path)
        n_reviewers = render_reviewer_segments(conn, seg_path)
    finally:
        conn.close()
    result = {
        "title_clusters": str(title_path.relative_to(ROOT)),
        "reviewer_segments": str(seg_path.relative_to(ROOT)),
        "titles_plotted": n_titles,
        "reviewers_plotted": n_reviewers,
    }
    print("Visualizations written:", json.dumps(result))
    return result


if __name__ == "__main__":
    run_visualize()
