"""Stage 2: Unigram, bigram, and trigram extraction with TF-IDF and log-odds.

Computes per-title and corpus-wide (``__corpus__``) n-grams (n in {1, 2, 3})
from the preprocessed review cache and writes them to SQLite ``ngrams``.

CLI::
    python -m nlp.ngrams
"""
from __future__ import annotations

import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from nlp.preprocess import ALL_STOPWORDS, iter_clean_reviews
from scraper.store import analysis_run, connect

# Extra UI/boilerplate/generic words to suppress from n-grams
EXTRA_NOISE = {
    "review", "reviews", "spoiler", "spoilers", "handle", "truth",
    "translate", "translated", "watched", "rewatched", "liked",
    "http", "https", "www", "com", "imdb", "letterboxd",
}
STOPWORDS = ALL_STOPWORDS | EXTRA_NOISE


def _extract_ngrams(tokens: list[str], n: int) -> list[str]:
    if len(tokens) < n:
        return []
    out: list[str] = []
    for i in range(len(tokens) - n + 1):
        gram = tokens[i : i + n]
        # Skip if any token is <2 chars or numeric, or if all tokens are stopwords
        if any(len(t) < 2 or t.isdigit() for t in gram):
            continue
        if all(t in STOPWORDS for t in gram):
            continue
        if n > 1 and (gram[0] in STOPWORDS or gram[-1] in STOPWORDS):
            continue
        out.append(" ".join(gram))
    return out


def _log_odds_dirichlet(
    target_counts: Counter[str],
    corpus_counts: Counter[str],
    target_total: int,
    corpus_total: int,
    alpha: float = 0.05,
) -> dict[str, float]:
    """Monroe et al. (2008) log-odds ratio with informative Dirichlet prior."""
    vocab_size = max(1, len(corpus_counts))
    prior_total = alpha * vocab_size
    scores: dict[str, float] = {}
    for term, c_i in target_counts.items():
        c_rest = max(0, corpus_counts[term] - c_i)
        n_rest = max(1, corpus_total - target_total)
        # Informative prior proportional to background frequency
        a_w = alpha + (corpus_counts[term] / max(1, corpus_total)) * prior_total
        num_i = c_i + a_w
        den_i = (target_total + prior_total) - num_i
        num_r = c_rest + a_w
        den_r = (n_rest + prior_total) - num_r
        if den_i <= 0 or den_r <= 0 or num_i <= 0 or num_r <= 0:
            continue
        delta = math.log(num_i / den_i) - math.log(num_r / den_r)
        var = (1.0 / num_i) + (1.0 / num_r)
        scores[term] = round(delta / math.sqrt(var), 4)
    return scores


def run_ngrams(
    db_path: str | Path | None = None,
    top_per_title: int = 120,
    top_corpus: int = 400,
) -> dict[str, Any]:
    reviews = list(iter_clean_reviews())
    n_docs = len(reviews)

    # Per-title and corpus-wide counts per n
    title_tf: dict[int, dict[str, Counter[str]]] = {1: defaultdict(Counter), 2: defaultdict(Counter), 3: defaultdict(Counter)}
    corpus_tf: dict[int, Counter[str]] = {1: Counter(), 2: Counter(), 3: Counter()}
    corpus_df: dict[int, Counter[str]] = {1: Counter(), 2: Counter(), 3: Counter()}
    title_doc_counts: Counter[str] = Counter()

    for rec in reviews:
        tid = rec["title_id"]
        title_doc_counts[tid] += 1
        toks = rec["lemmas"]
        for n in (1, 2, 3):
            grams = _extract_ngrams(toks, n)
            if not grams:
                continue
            title_tf[n][tid].update(grams)
            corpus_tf[n].update(grams)
            corpus_df[n].update(set(grams))

    conn = connect(db_path)
    try:
        with analysis_run(conn, "ngrams", {"top_per_title": top_per_title, "top_corpus": top_corpus}) as run_id:
            rows_to_insert: list[tuple[Any, ...]] = []

            for n in (1, 2, 3):
                c_counts = corpus_tf[n]
                c_df = corpus_df[n]
                c_total = sum(c_counts.values())

                # Corpus-wide top terms
                for term, cnt in c_counts.most_common(top_corpus):
                    df = c_df[term]
                    idf = math.log((1 + n_docs) / (1 + df)) + 1.0
                    tfidf = round((cnt / max(1, c_total)) * idf, 6)
                    rows_to_insert.append((run_id, "__corpus__", n, term, int(cnt), int(df), tfidf, 0.0))

                # Per-title top terms
                for tid, tf_counter in title_tf[n].items():
                    t_total = sum(tf_counter.values())
                    if t_total == 0:
                        continue
                    min_cnt = 2 if title_doc_counts[tid] >= 5 else 1
                    log_odds = _log_odds_dirichlet(tf_counter, c_counts, t_total, c_total)

                    scored: list[tuple[float, str, int, int, float, float]] = []
                    for term, cnt in tf_counter.items():
                        if cnt < min_cnt:
                            continue
                        df = c_df[term]
                        idf = math.log((1 + n_docs) / (1 + df)) + 1.0
                        tfidf = round((cnt / t_total) * idf, 6)
                        lo = log_odds.get(term, 0.0)
                        # Rank by combination of TF-IDF and positive log-odds
                        rank_score = tfidf * (1.0 + max(0.0, lo))
                        scored.append((rank_score, term, int(cnt), int(df), tfidf, lo))

                    scored.sort(reverse=True)
                    for _, term, cnt, df, tfidf, lo in scored[:top_per_title]:
                        rows_to_insert.append((run_id, tid, n, term, cnt, df, tfidf, lo))

            conn.executemany(
                """
                INSERT OR REPLACE INTO ngrams (run_id, title_id, n, term, count, doc_freq, tfidf, log_odds)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                rows_to_insert,
            )
            conn.commit()

        summary = {"run_id": run_id, "rows_inserted": len(rows_to_insert)}
        print("N-grams complete:", json.dumps(summary))
        return summary
    finally:
        conn.close()


if __name__ == "__main__":
    run_ngrams()
