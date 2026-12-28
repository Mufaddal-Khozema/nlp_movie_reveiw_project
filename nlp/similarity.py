"""Stage 8: Cross-title thematic similarity, clustering (k=6), and 2D MDS projections.

Builds three representations for every title from its review text:
  * TF-IDF (baseline): sparse bag-of-words TF-IDF centroids.
  * LSA / SVD: dense latent-semantic projection of the TF-IDF matrix.
  * XLM-RoBERTa: mean-pooled XLM-RoBERTa (base) review embeddings.

Each representation is clustered with Ward agglomerative clustering (k=6, mapped
to --c0..--c5 in the atlas) and projected to 2D with metric MDS on cosine
distance. Results are written to SQLite tables ``similarity`` (TF-IDF
neighbours) and ``title_coords`` (all three methods), plus
``data/labeled/cluster_labels.yaml``, ``data/models/xlm_roberta_*`` (embedding
cache), and ``docs/eval/similarity.json``.

CLI::

    python -m nlp.similarity
"""
from __future__ import annotations

import hashlib
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import yaml
from sklearn.cluster import AgglomerativeClustering
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.manifold import MDS
from sklearn.metrics import silhouette_score
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.preprocessing import normalize

from nlp.preprocess import ALL_STOPWORDS, iter_clean_reviews
from scraper.store import analysis_run, connect

ROOT = Path(__file__).resolve().parent.parent
CLUSTER_LABELS_PATH = ROOT / "data" / "labeled" / "cluster_labels.yaml"
EVAL_PATH = ROOT / "docs" / "eval" / "similarity.json"
XLM_CACHE_DIR = ROOT / "data" / "models"

N_CLUSTERS = 6
LSA_COMPONENTS = 50
XLM_MODEL_NAME = "FacebookAI/xlm-roberta-base"
XLM_MAX_REVIEWS_PER_TITLE = 40
XLM_MAX_LENGTH = 256
XLM_BATCH_SIZE = 16
MDS_RANDOM_STATE = 42

METHOD_SPECS: tuple[dict[str, str], ...] = (
    {
        "id": "tfidf",
        "label": "TF-IDF",
        "coords_method": "tfidf-mds",
        "method": "tfidf-cosine+mds",
        "description": "Sparse term-frequency × inverse-document-frequency review profiles, compared by cosine distance.",
    },
    {
        "id": "lsa_svd",
        "label": "LSA / SVD",
        "coords_method": "lsa-svd-mds",
        "method": "lsa-svd-cosine+mds",
        "description": f"Truncated SVD of the TF-IDF matrix ({LSA_COMPONENTS} latent semantic components), compared by cosine distance.",
    },
    {
        "id": "xlm_roberta",
        "label": "XLM-RoBERTa",
        "coords_method": "xlm-roberta-mds",
        "method": "xlm-roberta-cosine+mds",
        "description": f"Mean-pooled {XLM_MODEL_NAME} embeddings of up to {XLM_MAX_REVIEWS_PER_TITLE} sampled reviews per title, compared by cosine distance.",
    },
)


# ---------------------------------------------------------------------------
# Shared clustering / projection helpers
# ---------------------------------------------------------------------------

def _ward_clusters(vectors: np.ndarray, n_clusters: int = N_CLUSTERS) -> tuple[np.ndarray, float]:
    agg = AgglomerativeClustering(n_clusters=n_clusters, metric="euclidean", linkage="ward")
    labels = agg.fit_predict(vectors)
    sil = float(silhouette_score(vectors, labels))
    return labels, sil


def _mds_coords(sim_matrix: np.ndarray) -> np.ndarray:
    """2D metric MDS on cosine distance, scaled to [-10, 10]."""
    dist_matrix = np.clip(1.0 - sim_matrix, 0.0, 2.0)
    np.fill_diagonal(dist_matrix, 0.0)
    mds = MDS(
        n_components=2,
        metric="precomputed",
        random_state=MDS_RANDOM_STATE,
        n_init=4,
        max_iter=300,
        normalized_stress="auto",
    )
    coords_2d = mds.fit_transform(dist_matrix)
    max_abs = max(1e-6, float(np.abs(coords_2d).max()))
    return (coords_2d / max_abs) * 10.0


def _auto_cluster_label(
    cluster_tids: list[str],
    title_genres: dict[str, list[str]],
    X_dense: np.ndarray,
    tid_to_idx: dict[str, int],
    vocab: np.ndarray,
) -> str:
    # Combine top genres + top distinguishing TF-IDF terms
    idxs = [tid_to_idx[t] for t in cluster_tids]
    mean_vec = X_dense[idxs].mean(axis=0)
    top_terms = [str(vocab[i]) for i in mean_vec.argsort()[::-1][:3]]

    genre_counts: dict[str, int] = defaultdict(int)
    for t in cluster_tids:
        for g in title_genres.get(t, []):
            genre_counts[g] += 1
    top_genre = max(genre_counts, key=genre_counts.get) if genre_counts else ""
    if top_genre and top_terms:
        return f"{top_genre} · {top_terms[0].title()} & {top_terms[1].title()}"
    if len(top_terms) >= 2:
        return f"{top_terms[0].title()} & {top_terms[1].title()}"
    return "Mixed Screen"


def _distinctive_cluster_labels(
    cluster_ids: np.ndarray,
    n_clusters: int,
    tids: list[str],
    title_genres: dict[str, list[str]],
    X_dense: np.ndarray,
    tid_to_idx: dict[str, int],
    vocab: np.ndarray,
) -> dict[int, str]:
    """Cluster labels for non-TF-IDF methods, derived from each group's most
    distinctive TF-IDF terms (cluster mean minus corpus mean) + top genre."""
    members: dict[int, list[str]] = defaultdict(list)
    for i, tid in enumerate(tids):
        members[int(cluster_ids[i])].append(tid)
    overall = X_dense.mean(axis=0)
    labels: dict[int, str] = {}
    used: set[str] = set()
    for cid in range(n_clusters):
        c_tids = members.get(cid, [])
        idxs = [tid_to_idx[t] for t in c_tids]
        mean_vec = X_dense[idxs].mean(axis=0) if idxs else np.zeros(X_dense.shape[1])
        diff = mean_vec - overall
        order = np.argsort(diff)[::-1]
        terms: list[str] = []
        for i in order:
            term = str(vocab[int(i)]).strip()
            if term and term not in terms:
                terms.append(term)
            if len(terms) >= 4:
                break
        genre_counts: dict[str, int] = defaultdict(int)
        for t in c_tids:
            for g in title_genres.get(t, []):
                genre_counts[g] += 1
        top_genre = max(genre_counts, key=genre_counts.get) if genre_counts else ""
        label = ""
        for offset in (0, 1):
            pair = terms[offset:offset + 2]
            if len(pair) < 2:
                break
            if top_genre:
                label = f"{top_genre} · {pair[0].title()} & {pair[1].title()}"
            else:
                label = f"{pair[0].title()} & {pair[1].title()}"
            if label not in used:
                break
        if not label:
            label = f"{top_genre or 'Cluster'} {cid + 1}"
        if label in used:
            label = f"{label} ({cid + 1})"
        used.add(label)
        labels[cid] = label
    return labels


def _clusters_eval(labels_map: dict[int, str], cluster_ids: np.ndarray) -> dict[str, dict[str, Any]]:
    sizes: dict[int, int] = defaultdict(int)
    for cid in cluster_ids:
        sizes[int(cid)] += 1
    return {
        int(k): {"label": v, "size": int(sizes.get(int(k), 0))}
        for k, v in sorted(labels_map.items())
    }


# ---------------------------------------------------------------------------
# XLM-RoBERTa title embeddings
# ---------------------------------------------------------------------------

def _clean_texts_by_title() -> dict[str, list[tuple[int, str]]]:
    by_title: dict[str, list[tuple[int, str]]] = defaultdict(list)
    for rec in iter_clean_reviews():
        txt = (rec.get("text") or "").strip()
        if txt:
            rid = rec.get("id")
            by_title[rec["title_id"]].append((int(rid) if rid is not None else 0, txt))
    for tid in by_title:
        by_title[tid].sort(key=lambda item: item[0])
    return by_title


def _sample_title_texts(items: list[tuple[int, str]], cap: int) -> list[str]:
    """Evenly spaced deterministic sample across a title's reviews."""
    if len(items) <= cap:
        return [text for _, text in items]
    idxs = [int(round(i * (len(items) - 1) / (cap - 1))) for i in range(cap)]
    return [items[i][1] for i in idxs]


def _embedding_cache_path(tids: list[str], sampled: dict[str, list[str]]) -> Path:
    h = hashlib.sha1()
    h.update(f"{XLM_MODEL_NAME}|{XLM_MAX_LENGTH}|{XLM_MAX_REVIEWS_PER_TITLE}".encode("utf-8"))
    for tid in tids:
        h.update(tid.encode("utf-8"))
        for txt in sampled.get(tid, []):
            h.update(b"\0")
            h.update(txt.encode("utf-8", "ignore"))
    return XLM_CACHE_DIR / f"xlm_roberta_title_emb_{h.hexdigest()[:16]}.npz"


def _xlm_title_embeddings(tids: list[str], sampled: dict[str, list[str]]) -> np.ndarray:
    """Return L2-normalised (n_titles, 768) XLM-RoBERTa title centroids.

    Each sampled review is encoded with XLM-RoBERTa-base, mean-pooled over its
    tokens, and L2-normalised; a title vector is the normalised mean of its
    review vectors. Embeddings are cached on disk keyed by the sampled texts.
    """
    cache_path = _embedding_cache_path(tids, sampled)
    if cache_path.exists():
        data = np.load(cache_path, allow_pickle=False)
        if data["ids"].tolist() == list(tids):
            print(f"XLM-RoBERTa embeddings loaded from {cache_path.name}")
            return data["embeddings"].astype(np.float32)

    import torch
    from transformers import AutoModel, AutoTokenizer

    jobs: list[tuple[int, int, str]] = []
    for idx, tid in enumerate(tids):
        for txt in sampled.get(tid, []):
            jobs.append((len(txt), idx, txt))
    jobs.sort(key=lambda x: x[0])
    n_batches = (len(jobs) + XLM_BATCH_SIZE - 1) // XLM_BATCH_SIZE

    # Resume from a partial checkpoint if a previous run was interrupted.
    partial_path = cache_path.with_suffix(".partial.npz")
    hidden = 0
    sums: np.ndarray | None = None
    counts: np.ndarray | None = None
    start_batch = 0
    if partial_path.exists():
        try:
            p = np.load(partial_path, allow_pickle=False)
            if p["ids"].tolist() == list(tids) and int(p["job_count"]) == len(jobs):
                sums = p["sums"].astype(np.float64)
                counts = p["counts"].astype(np.int64)
                hidden = int(sums.shape[1])
                start_batch = min(int(p["done_batches"]), n_batches)
                print(f"Resuming XLM-RoBERTa encoding from batch {start_batch + 1}/{n_batches}", flush=True)
        except Exception:
            start_batch, sums, counts, hidden = 0, None, None, 0

    if start_batch >= n_batches and sums is not None and counts is not None:
        print("XLM-RoBERTa encoding already complete in partial checkpoint.", flush=True)
    else:
        tokenizer = AutoTokenizer.from_pretrained(XLM_MODEL_NAME)
        model = AutoModel.from_pretrained(XLM_MODEL_NAME)
        model.eval()
        if sums is None or counts is None:
            hidden = int(model.config.hidden_size)
            sums = np.zeros((len(tids), hidden), dtype=np.float64)
            counts = np.zeros(len(tids), dtype=np.int64)
        XLM_CACHE_DIR.mkdir(parents=True, exist_ok=True)
        print(f"Encoding {len(jobs)} sampled reviews with {XLM_MODEL_NAME} in {n_batches} batches...", flush=True)
        for b_i, start in enumerate(range(start_batch * XLM_BATCH_SIZE, len(jobs), XLM_BATCH_SIZE), start=start_batch):
            batch = jobs[start:start + XLM_BATCH_SIZE]
            texts = [b[2] for b in batch]
            enc = tokenizer(
                texts,
                padding=True,
                truncation=True,
                max_length=XLM_MAX_LENGTH,
                return_tensors="pt",
            )
            with torch.inference_mode():
                out = model(**enc)
                last = out.last_hidden_state
                mask = enc["attention_mask"].unsqueeze(-1).to(last.dtype)
                pooled = (last * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-9)
                pooled = torch.nn.functional.normalize(pooled, p=2, dim=1)
            vecs = pooled.cpu().numpy().astype(np.float64)
            for (_, idx, _), vec in zip(batch, vecs):
                sums[idx] += vec
                counts[idx] += 1
            if (b_i + 1) % 20 == 0 or b_i == n_batches - 1:
                np.savez(
                    partial_path,
                    ids=np.array(tids),
                    job_count=np.array(len(jobs)),
                    done_batches=np.array(b_i + 1),
                    sums=sums,
                    counts=counts,
                )
            if b_i % 25 == 0 or b_i == n_batches - 1:
                print(f"  XLM-R batch {b_i + 1}/{n_batches}", flush=True)

    assert sums is not None and counts is not None
    means = sums / np.maximum(counts, 1)[:, None]
    norms = np.linalg.norm(means, axis=1, keepdims=True)
    embeddings = (means / np.maximum(norms, 1e-12)).astype(np.float32)

    XLM_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(cache_path, ids=np.array(tids), embeddings=embeddings)
    try:
        partial_path.unlink()
    except OSError:
        pass
    print(f"Saved XLM-RoBERTa embeddings to {cache_path.name}")
    return embeddings


# ---------------------------------------------------------------------------
# Main stage
# ---------------------------------------------------------------------------

def run_similarity(db_path: str | Path | None = None, n_clusters: int = N_CLUSTERS) -> dict[str, Any]:
    title_docs: dict[str, list[str]] = defaultdict(list)
    text_by_title = _clean_texts_by_title()
    for rec in iter_clean_reviews():
        tid = rec["title_id"]
        toks = [t for t in rec["lemmas"] if len(t) >= 3 and t not in ALL_STOPWORDS and not t.isdigit()]
        if toks:
            title_docs[tid].extend(toks)

    # Ensure every title with >=1 review in DB is included even if all lemmas were filtered
    conn = connect(db_path)
    try:
        db_titles = conn.execute(
            """
            SELECT t.id, t.title, t.genres
            FROM titles t
            WHERE EXISTS (SELECT 1 FROM reviews r WHERE r.title_id = t.id)
            ORDER BY t.id
            """
        ).fetchall()

        tids = [r["id"] for r in db_titles]
        title_names = {r["id"]: r["title"] for r in db_titles}
        title_genres = {
            r["id"]: (json.loads(r["genres"]) if r["genres"] else [])
            for r in db_titles
        }

        # --- Shared TF-IDF matrix (documents = concatenated filtered lemmas) ---
        corpus = [" ".join(title_docs.get(tid, ["pakistani"])) for tid in tids]
        vec = TfidfVectorizer(
            ngram_range=(1, 2),
            min_df=2,
            max_df=0.80,
            max_features=5000,
            sublinear_tf=True,
        )
        X = vec.fit_transform(corpus)
        vocab = np.array(vec.get_feature_names_out())
        X_dense = X.toarray()
        tid_to_idx = {tid: i for i, tid in enumerate(tids)}

        # =====================================================================
        # 1) TF-IDF (baseline, unchanged)
        # =====================================================================
        sim_matrix = cosine_similarity(X)
        np.fill_diagonal(sim_matrix, 1.0)
        tfidf_cluster_ids, tfidf_sil = _ward_clusters(X_dense, n_clusters)
        tfidf_coords = _mds_coords(sim_matrix)

        cluster_members: dict[int, list[str]] = defaultdict(list)
        for i, tid in enumerate(tids):
            cluster_members[int(tfidf_cluster_ids[i])].append(tid)
        labels_map: dict[int, str] = {}
        for cid in range(n_clusters):
            labels_map[cid] = _auto_cluster_label(
                cluster_members[cid], title_genres, X_dense, tid_to_idx, vocab
            )

        CLUSTER_LABELS_PATH.parent.mkdir(parents=True, exist_ok=True)
        CLUSTER_LABELS_PATH.write_text(
            yaml.safe_dump(
                {"clusters": {int(k): v for k, v in sorted(labels_map.items())}},
                sort_keys=False,
                allow_unicode=True,
            ),
            encoding="utf-8",
        )

        # =====================================================================
        # 2) LSA / SVD (TruncatedSVD on TF-IDF, cosine distance)
        # =====================================================================
        n_comp = min(LSA_COMPONENTS, X.shape[1] - 1, X.shape[0] - 1)
        svd = TruncatedSVD(n_components=n_comp, random_state=MDS_RANDOM_STATE, n_iter=7)
        lsa_vecs = normalize(svd.fit_transform(X))
        lsa_sim = cosine_similarity(lsa_vecs)
        np.fill_diagonal(lsa_sim, 1.0)
        lsa_cluster_ids, lsa_sil = _ward_clusters(lsa_vecs, n_clusters)
        lsa_coords = _mds_coords(lsa_sim)
        lsa_labels = _distinctive_cluster_labels(
            lsa_cluster_ids, n_clusters, tids, title_genres, X_dense, tid_to_idx, vocab
        )

        # =====================================================================
        # 3) XLM-RoBERTa (mean-pooled review embeddings, cosine distance)
        # =====================================================================
        sampled_texts = {
            tid: _sample_title_texts(text_by_title.get(tid, []), XLM_MAX_REVIEWS_PER_TITLE)
            for tid in tids
        }
        xlm_vecs = _xlm_title_embeddings(tids, sampled_texts)
        xlm_vecs = normalize(xlm_vecs)
        xlm_sim = cosine_similarity(xlm_vecs)
        np.fill_diagonal(xlm_sim, 1.0)
        xlm_cluster_ids, xlm_sil = _ward_clusters(xlm_vecs, n_clusters)
        xlm_coords = _mds_coords(xlm_sim)
        xlm_labels = _distinctive_cluster_labels(
            xlm_cluster_ids, n_clusters, tids, title_genres, X_dense, tid_to_idx, vocab
        )

        # =====================================================================
        # Persist: neighbours for TF-IDF only; coords for all three methods
        # =====================================================================
        sim_rows: list[tuple[str, str, float, str]] = []
        n_t = len(tids)
        for i in range(n_t):
            row_scores = sim_matrix[i]
            top_idx = np.argsort(row_scores)[::-1]
            kept = 0
            for j in top_idx:
                if i == j:
                    continue
                sim_rows.append((tids[i], tids[j], round(float(row_scores[j]), 4), "tfidf-cosine"))
                kept += 1
                if kept >= 25:
                    break

        method_coord_sets = {
            "tfidf-mds": (tfidf_coords, tfidf_cluster_ids),
            "lsa-svd-mds": (lsa_coords, lsa_cluster_ids),
            "xlm-roberta-mds": (xlm_coords, xlm_cluster_ids),
        }
        coord_rows: list[tuple[Any, ...]] = []
        for method_name, (coords, labels_arr) in method_coord_sets.items():
            for i in range(n_t):
                coord_rows.append((
                    tids[i],
                    round(float(coords[i, 0]), 4),
                    round(float(coords[i, 1]), 4),
                    int(labels_arr[i]),
                    method_name,
                ))

        with analysis_run(conn, "similarity", {"method": "tfidf-cosine+lsa-svd+xlm-roberta", "n_clusters": n_clusters}) as run_id:
            conn.executemany(
                "INSERT OR REPLACE INTO similarity (run_id, a, b, score, method) VALUES (?, ?, ?, ?, ?)",
                [(run_id, *r) for r in sim_rows],
            )
            conn.executemany(
                "INSERT OR REPLACE INTO title_coords (run_id, title_id, x, y, cluster, method) VALUES (?, ?, ?, ?, ?, ?)",
                [(run_id, *r) for r in coord_rows],
            )
            conn.commit()

        # Sanity check: top-3 neighbors for top titles (TF-IDF)
        examples = []
        for sample_tid in tids[:5]:
            i = tid_to_idx[sample_tid]
            top_j = [j for j in np.argsort(sim_matrix[i])[::-1] if j != i][:3]
            examples.append({
                "title": title_names[sample_tid],
                "neighbors": [
                    {"title": title_names[tids[j]], "score": round(float(sim_matrix[i, j]), 4)}
                    for j in top_j
                ],
            })

        methods_eval = {
            "tfidf": {
                "id": "tfidf",
                "label": "TF-IDF",
                "method": "tfidf-cosine+mds",
                "description": METHOD_SPECS[0]["description"],
                "silhouette": round(tfidf_sil, 4),
                "clusters": _clusters_eval(labels_map, tfidf_cluster_ids),
            },
            "lsa_svd": {
                "id": "lsa_svd",
                "label": "LSA / SVD",
                "method": "lsa-svd-cosine+mds",
                "description": METHOD_SPECS[1]["description"],
                "n_components": int(n_comp),
                "explained_variance_ratio": round(float(svd.explained_variance_ratio_.sum()), 4),
                "silhouette": round(lsa_sil, 4),
                "clusters": _clusters_eval(lsa_labels, lsa_cluster_ids),
            },
            "xlm_roberta": {
                "id": "xlm_roberta",
                "label": "XLM-RoBERTa",
                "method": "xlm-roberta-cosine+mds",
                "description": METHOD_SPECS[2]["description"],
                "model": XLM_MODEL_NAME,
                "max_reviews_per_title": XLM_MAX_REVIEWS_PER_TITLE,
                "max_length": XLM_MAX_LENGTH,
                "silhouette": round(xlm_sil, 4),
                "clusters": _clusters_eval(xlm_labels, xlm_cluster_ids),
            },
        }

        eval_payload: dict[str, Any] = {
            "method": "tfidf-cosine+mds",
            "n_titles": n_t,
            "n_clusters": n_clusters,
            "silhouette": round(tfidf_sil, 4),
            "clusters": _clusters_eval(labels_map, tfidf_cluster_ids),
            "sample_neighbors": examples,
            "methods": methods_eval,
        }
        EVAL_PATH.parent.mkdir(parents=True, exist_ok=True)
        EVAL_PATH.write_text(json.dumps(eval_payload, indent=2), encoding="utf-8")
        print(
            "Similarity complete:",
            json.dumps({
                "run_id": run_id,
                "n_titles": n_t,
                "silhouette": {
                    "tfidf": round(tfidf_sil, 4),
                    "lsa_svd": round(lsa_sil, 4),
                    "xlm_roberta": round(xlm_sil, 4),
                },
            }),
        )
        return eval_payload
    finally:
        conn.close()


if __name__ == "__main__":
    run_similarity()
