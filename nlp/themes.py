"""Stage 7: Per-title multi-model theme discovery (NMF, Top2Vec, BERTopic + XLM-R).

Only titles with at least ``MIN_REVIEWS_PER_TITLE`` reviews are modelled. For
each qualifying title, its reviews are split into sentence/paragraph chunks and
three topic models are fit *locally to that title*:

* ``nmf`` — TF-IDF (word 1–2) + Non-negative Matrix Factorization.
* ``top2vec`` — Top2Vec over XLM-RoBERTa chunk embeddings with document-space
  word prototypes built from the same title-local embeddings.
* ``xlm_roberta`` — BERTopic clustering over XLM-RoBERTa chunk embeddings with
  c-TF-IDF topic terms.

Each title's model writes local theme rows to ``themes`` / ``title_themes``
keyed by ``(run_id, model, title_id, theme_id)``. Titles below the review
threshold get no theme rows; the site shows an insufficient-reviews state for
them. The eval report is written to ``docs/eval/themes.json``.

CLI::

    python -m nlp.themes
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import re
import sys
import types
import warnings
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.decomposition import NMF
from sklearn.feature_extraction.text import TfidfVectorizer

from nlp.preprocess import (
    ALL_STOPWORDS,
    ROMAN_URDU_NORM,
    iter_clean_reviews,
    split_sentences,
)
from nlp.similarity import XLM_MODEL_NAME
from scraper.store import analysis_run, connect, init_db

ROOT = Path(__file__).resolve().parent.parent
EVAL_PATH = ROOT / "docs" / "eval" / "themes.json"
XLM_CACHE_DIR = ROOT / "data" / "models"

# Per-title sampling and chunking
MIN_REVIEWS_PER_TITLE = 10
MAX_REVIEWS_PER_TITLE = 30
CHUNK_TARGET_WORDS = 35
MAX_CHUNKS_PER_TITLE = 40
MIN_CHUNK_TOKENS = 3

# Local model configuration
MAX_LOCAL_THEMES = 5
MAX_THEME_WEIGHTS = 5
MIN_THEME_WEIGHT = 0.03
TOP2VEC_SOFTMAX_TEMPERATURE = 0.0002

# XLM-RoBERTa chunk embedding cache
XLM_CHUNK_MAX_LENGTH = 64
XLM_CHUNK_BATCH_SIZE = 32


# ---------------------------------------------------------------------------
# Shared helpers
# ---------------------------------------------------------------------------

def _umass_coherence(top_terms_list: list[list[str]], doc_term_sets: list[set[str]]) -> float:
    scores: list[float] = []
    for terms in top_terms_list:
        for i in range(1, len(terms)):
            for j in range(i):
                w1, w2 = terms[j], terms[i]
                d_w1 = sum(1 for d in doc_term_sets if w1 in d)
                d_both = sum(1 for d in doc_term_sets if w1 in d and w2 in d)
                if d_w1 > 0:
                    scores.append(math.log((d_both + 1.0) / d_w1))
    return float(np.mean(scores)) if scores else 0.0


def _label_theme(top_terms: list[str], idx: int) -> str:
    chosen: list[str] = []
    for t in top_terms:
        parts = str(t).split()
        w = parts[0] if parts else ""
        if w and w.isalpha() and w not in chosen and len(w) >= 3:
            chosen.append(w)
        if len(chosen) == 3:
            break
    if not chosen:
        return f"Theme {idx + 1}"
    return " / ".join(w.capitalize() for w in chosen)


def _select_weights(
    pairs: list[tuple[int, float]],
    *,
    max_themes: int = MAX_THEME_WEIGHTS,
    min_weight: float = MIN_THEME_WEIGHT,
) -> list[tuple[int, float]]:
    """Return the top theme shares after normalising to sum to 1."""
    positive = [
        (int(idx), float(w))
        for idx, w in pairs
        if w is not None and math.isfinite(float(w)) and float(w) > 0
    ]
    total = sum(w for _, w in positive)
    if total <= 1e-9:
        return []
    norm = [(idx, w / total) for idx, w in positive]
    ranked = sorted(norm, key=lambda x: x[1], reverse=True)
    kept = [(idx, w) for idx, w in ranked[:max_themes] if w >= min_weight]
    if not kept:
        return [(int(ranked[0][0]), 1.0)]
    ksum = sum(w for _, w in kept)
    return [(int(idx), round(w / ksum, 4)) for idx, w in kept]


def _sample_even(items: list[Any], cap: int) -> list[Any]:
    """Deterministic evenly spaced sample preserving source order."""
    if len(items) <= cap:
        return list(items)
    idxs = [int(round(i * (len(items) - 1) / (cap - 1))) for i in range(cap)]
    return [items[i] for i in idxs]


def _package_result(
    themes: list[dict[str, Any]],
    weight_pairs: list[tuple[int, float]],
    *,
    fallback: bool = False,
    reason: str = "",
) -> dict[str, Any]:
    """Keep only themes referenced by selected weights and reindex ids 0..n-1."""
    kept = _select_weights(weight_pairs)
    if not kept:
        return {}
    kept_ids = {int(i) for i, _ in kept}
    ordered_old = [int(t["theme_id"]) for t in themes if int(t["theme_id"]) in kept_ids]
    if not ordered_old:
        return {}
    id_map = {old: new for new, old in enumerate(ordered_old)}
    out_themes: list[dict[str, Any]] = []
    for t in themes:
        old = int(t["theme_id"])
        if old not in id_map:
            continue
        nt = dict(t)
        nt["theme_id"] = id_map[old]
        out_themes.append(nt)
    out_weights = [
        {"theme_id": id_map[int(i)], "weight": float(w)}
        for i, w in kept
        if int(i) in id_map
    ]
    coh = round(float(np.mean([t["coherence"] for t in out_themes])), 4) if out_themes else 0.0
    result: dict[str, Any] = {
        "themes": out_themes,
        "weights": out_weights,
        "fallback": fallback,
        "coherence": coh,
    }
    if reason:
        result["reason"] = reason
    return result


def _fallback_result(
    tokens_list: list[list[str]],
    doc_term_sets: list[set[str]],
    *,
    reason: str = "",
) -> dict[str, Any]:
    """Single-theme fallback when a local model cannot form stable topics."""
    counts = Counter(tok for tokens in tokens_list for tok in tokens)
    top_terms = [w for w, _ in counts.most_common(10)]
    label = _label_theme(top_terms, 0) if top_terms else "General"
    coh = _umass_coherence([top_terms[:8]], doc_term_sets) if top_terms else 0.0
    result: dict[str, Any] = {
        "themes": [{
            "theme_id": 0,
            "label": label,
            "top_terms": top_terms,
            "coherence": round(float(coh), 4),
        }],
        "weights": [{"theme_id": 0, "weight": 1.0}],
        "fallback": True,
        "coherence": round(float(coh), 4),
    }
    if reason:
        result["reason"] = reason
    return result


def _adaptive_cluster_params(n_docs: int) -> tuple[int, int, int]:
    """Return ``(umap_neighbors, umap_components, min_cluster_size)``."""
    nn = min(10, max(2, n_docs // 3))
    nn = min(nn, n_docs - 1)
    nc = min(5, max(2, n_docs // 5))
    nc = min(nc, nn, n_docs - 1)
    mcs = 2 if n_docs < 25 else 3
    return int(nn), int(nc), int(mcs)


# ---------------------------------------------------------------------------
# Document preparation (review chunks + local lemmatisation)
# ---------------------------------------------------------------------------

def _build_title_chunks(
    only_tids: set[str] | None = None,
) -> tuple[dict[str, list[dict[str, Any]]], dict[str, int]]:
    """Build per-title sentence/paragraph chunks with filtered lemmas.

    Returns ``(chunks_by_title, review_counts)``. Every title with at least
    ``MIN_REVIEWS_PER_TITLE`` clean reviews is included; ``only_tids`` limits
    processing for debugging/tests.
    """
    reviews_by_title: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for rec in iter_clean_reviews():
        reviews_by_title[rec["title_id"]].append(rec)

    review_counts = {tid: len(recs) for tid, recs in reviews_by_title.items()}
    qualifying = sorted(
        tid for tid, count in review_counts.items() if count >= MIN_REVIEWS_PER_TITLE
    )
    if only_tids is not None:
        qualifying = [tid for tid in qualifying if tid in only_tids]

    # Raw chunks per title (reviews are evenly sampled, then sentence chunks).
    raw_by_title: dict[str, list[str]] = {}
    for tid in qualifying:
        sampled = _sample_even(reviews_by_title[tid], MAX_REVIEWS_PER_TITLE)
        chunks: list[str] = []
        for rec in sampled:
            raw_text = (rec.get("text") or "").strip()
            sents = rec.get("sentences") or split_sentences(raw_text)
            if isinstance(sents, str):
                sents = [sents]
            cur: list[str] = []
            wc = 0
            for sent in sents:
                sent = str(sent).strip()
                if not sent:
                    continue
                cur.append(sent)
                wc += len(sent.split())
                if wc >= CHUNK_TARGET_WORDS:
                    chunks.append(" ".join(cur))
                    cur = []
                    wc = 0
            if cur:
                chunks.append(" ".join(cur))
            elif not sents and raw_text:
                chunks.append(raw_text)
        chunks = _sample_even(chunks, MAX_CHUNKS_PER_TITLE)
        raw_by_title[tid] = chunks

    # Lemmatise all chunks in one spaCy pipeline pass.
    flat_texts: list[str] = []
    offsets: dict[str, tuple[int, int]] = {}
    for tid in qualifying:
        start = len(flat_texts)
        flat_texts.extend(raw_by_title[tid])
        offsets[tid] = (start, len(flat_texts))

    import spacy

    nlp = spacy.load("en_core_web_sm", disable=["ner"])
    flat_tokens: list[list[str]] = []
    for doc in nlp.pipe(flat_texts, batch_size=128):
        toks: list[str] = []
        for tok in doc:
            if tok.is_space or tok.is_punct:
                continue
            lem = tok.lemma_.lower().strip()
            if not lem or lem == "-pron-":
                lem = tok.text.lower()
            lem = ROMAN_URDU_NORM.get(lem, lem)
            if len(lem) >= 3 and lem not in ALL_STOPWORDS and not lem.isdigit():
                toks.append(lem)
        flat_tokens.append(toks)

    chunks_by_title: dict[str, list[dict[str, Any]]] = {}
    for tid in qualifying:
        start, end = offsets[tid]
        docs: list[dict[str, Any]] = []
        for raw, toks in zip(flat_texts[start:end], flat_tokens[start:end]):
            if len(toks) < MIN_CHUNK_TOKENS:
                continue
            docs.append({
                "text": raw,
                "tokens": toks,
                "doc": " ".join(toks),
            })
        if not docs:
            # Extremely short/stopword-only reviews: fall back to the cached
            # review lemmas so the title still gets an explicit theme result.
            sampled = _sample_even(reviews_by_title[tid], MAX_REVIEWS_PER_TITLE)
            all_toks: list[str] = []
            raw_parts: list[str] = []
            for rec in sampled:
                toks = [
                    t for t in rec.get("lemmas", [])
                    if len(t) >= 3 and t not in ALL_STOPWORDS and not t.isdigit()
                ]
                if toks:
                    all_toks.extend(toks)
                    raw_parts.append(rec.get("text") or " ".join(toks))
            if all_toks:
                docs.append({
                    "text": " ".join(raw_parts),
                    "tokens": all_toks,
                    "doc": " ".join(all_toks),
                })
        if docs:
            chunks_by_title[tid] = docs

    return chunks_by_title, review_counts


# ---------------------------------------------------------------------------
# XLM-RoBERTa chunk embeddings (cached + resumable)
# ---------------------------------------------------------------------------

def _chunk_embedding_cache_path(ids: list[str], texts: list[str]) -> Path:
    h = hashlib.sha1()
    h.update(f"{XLM_MODEL_NAME}|{XLM_CHUNK_MAX_LENGTH}|{len(ids)}".encode("utf-8"))
    for cid, text in zip(ids, texts):
        h.update(b"\0")
        h.update(cid.encode("utf-8"))
        h.update(b"\0")
        h.update(text.encode("utf-8", "ignore"))
    return XLM_CACHE_DIR / f"xlm_roberta_theme_chunk_emb_{h.hexdigest()[:16]}.npz"


def _find_local_safetensors(model_name: str) -> Path | None:
    """Locate a cached ``model.safetensors`` snapshot without network access."""
    try:
        from huggingface_hub import try_to_load_from_cache

        cached = try_to_load_from_cache(model_name, "model.safetensors")
        if isinstance(cached, str) and Path(cached).exists():
            return Path(cached)
    except Exception:
        pass
    roots: list[Path] = []
    hf_home = os.environ.get("HF_HOME")
    if hf_home:
        roots.append(Path(hf_home) / "hub")
    hf_hub = os.environ.get("HUGGINGFACE_HUB_CACHE")
    if hf_hub:
        roots.append(Path(hf_hub))
    roots.append(Path.home() / ".cache" / "huggingface" / "hub")
    repo_dir = "models--" + model_name.replace("/", "--")
    for root in roots:
        for path in sorted((root / repo_dir).glob("snapshots/*/model.safetensors")):
            if path.exists():
                return path
    return None


def _load_xlm_roberta_low_memory() -> tuple[Any, Any]:
    """Load XLM-RoBERTa as bfloat16 on CPU with a resumable low-peak loader.

    Full float32 loading needs ~1.1 GB plus a transient state-dict copy, which
    can exceed the commit limit on memory-constrained Windows machines. We
    allocate the model directly in bfloat16 and stream weights from the cached
    safetensors file in bounded row blocks. Quality is effectively identical to
    float32 embeddings while halving resident memory.
    """
    import torch
    from transformers import AutoConfig, AutoModel, AutoTokenizer

    try:
        tokenizer = AutoTokenizer.from_pretrained(XLM_MODEL_NAME, local_files_only=True)
    except Exception:
        tokenizer = AutoTokenizer.from_pretrained(XLM_MODEL_NAME)

    config = AutoConfig.from_pretrained(XLM_MODEL_NAME, local_files_only=True)
    st_path = _find_local_safetensors(XLM_MODEL_NAME)
    old_dtype = torch.get_default_dtype()
    if st_path is not None:
        try:
            from safetensors import safe_open

            torch.set_default_dtype(torch.bfloat16)
            try:
                model = AutoModel.from_config(config)
            finally:
                torch.set_default_dtype(old_dtype)
            params = dict(model.named_parameters())
            with safe_open(str(st_path), framework="pt", device="cpu") as f:
                fkeys = set(f.keys())
                with torch.no_grad():
                    for name, dest in params.items():
                        fk = f"roberta.{name}" if f"roberta.{name}" in fkeys else name
                        if fk not in fkeys:
                            raise KeyError(f"missing weight {name}")
                        sl = f.get_slice(fk)
                        shape = dest.shape
                        if len(shape) <= 1:
                            dest.copy_(sl[:].to(dest.dtype))
                        else:
                            rows = int(shape[0])
                            row_elems = max(1, dest.numel() // rows)
                            step = max(1, 4_000_000 // row_elems)
                            for start in range(0, rows, step):
                                end = min(rows, start + step)
                                dest[start:end].copy_(sl[start:end].to(dest.dtype))
            model.eval()
            print(
                "Loaded XLM-RoBERTa from cached safetensors "
                "in low-memory bfloat16 mode",
                flush=True,
            )
            return tokenizer, model
        except Exception as exc:  # noqa: BLE001
            print(
                f"Low-memory XLM-R load failed ({type(exc).__name__}: {exc}); "
                "trying standard loader",
                flush=True,
            )
            torch.set_default_dtype(old_dtype)

    try:
        model = AutoModel.from_pretrained(XLM_MODEL_NAME, local_files_only=True)
    except Exception:
        model = AutoModel.from_pretrained(XLM_MODEL_NAME)
    model.eval()
    return tokenizer, model


def _load_or_compute_chunk_embeddings(
    chunks_by_title: dict[str, list[dict[str, Any]]],
) -> dict[str, np.ndarray]:
    """Encode every title chunk once with XLM-RoBERTa (L2-normalised, cached)."""
    flat_chunks: list[tuple[str, int]] = []
    ids: list[str] = []
    texts: list[str] = []
    for tid in sorted(chunks_by_title):
        for i, chunk in enumerate(chunks_by_title[tid]):
            flat_chunks.append((tid, i))
            ids.append(f"{tid}:{i}")
            texts.append(chunk["text"])

    if not ids:
        return {}

    cache_path = _chunk_embedding_cache_path(ids, texts)
    if cache_path.exists():
        try:
            saved = np.load(cache_path, allow_pickle=False)
            if saved["ids"].tolist() == ids:
                emb = saved["embeddings"].astype(np.float32)
                norms = np.linalg.norm(emb, axis=1, keepdims=True)
                emb = emb / np.maximum(norms, 1e-12)
                print(f"Loaded XLM-RoBERTa chunk embeddings from {cache_path.name}", flush=True)
                return _split_embeddings_by_title(chunks_by_title, emb)
        except Exception:
            pass

    import torch

    try:
        torch.set_num_threads(max(1, min(8, os.cpu_count() or 4)))
    except Exception:
        pass
    tokenizer, model = _load_xlm_roberta_low_memory()
    hidden = int(getattr(model.config, "hidden_size", 768))

    n = len(texts)
    batch_size = XLM_CHUNK_BATCH_SIZE
    n_batches = (n + batch_size - 1) // batch_size
    order = np.argsort([len(t) for t in texts], kind="stable").astype(np.int32)

    partial_path = cache_path.with_name(cache_path.stem + ".partial.npz")
    emb = np.zeros((n, hidden), dtype=np.float32)
    start_batch = 0
    if partial_path.exists():
        try:
            p = np.load(partial_path, allow_pickle=False)
            if (
                int(p["n_chunks"]) == n
                and p["order"].tolist() == order.tolist()
                and "emb" in p
            ):
                emb = p["emb"].astype(np.float32)
                start_batch = min(int(p["done_batches"]), n_batches)
                print(
                    f"Resuming XLM-R chunk embeddings at batch {start_batch + 1}/{n_batches}",
                    flush=True,
                )
        except Exception:
            start_batch = 0

    if start_batch < n_batches:
        print(
            f"Encoding {n} title chunks with {XLM_MODEL_NAME} "
            f"in {n_batches} batches (max_length={XLM_CHUNK_MAX_LENGTH})...",
            flush=True,
        )
        for b_i in range(start_batch, n_batches):
            start = b_i * batch_size
            batch_idx = order[start:start + batch_size]
            batch_texts = [texts[int(i)] for i in batch_idx]
            enc = tokenizer(
                batch_texts,
                padding=True,
                truncation=True,
                max_length=XLM_CHUNK_MAX_LENGTH,
                return_tensors="pt",
            )
            with torch.inference_mode():
                out = model(**enc)
                last = out.last_hidden_state
                mask = enc["attention_mask"].unsqueeze(-1).to(last.dtype)
                pooled = (last * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-9)
                pooled = torch.nn.functional.normalize(pooled.float(), p=2, dim=1)
            vecs = pooled.cpu().numpy().astype(np.float32)
            emb[batch_idx] = vecs
            done = b_i + 1
            if done % 10 == 0 or done == n_batches:
                np.savez(
                    partial_path,
                    n_chunks=np.array(n),
                    order=order,
                    done_batches=np.array(done),
                    emb=emb,
                )
            if done % 20 == 0 or done == n_batches:
                print(f"  XLM-R chunk batch {done}/{n_batches}", flush=True)

    norms = np.linalg.norm(emb, axis=1, keepdims=True)
    emb = (emb / np.maximum(norms, 1e-12)).astype(np.float32)
    XLM_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(cache_path, ids=np.array(ids), embeddings=emb)
    try:
        partial_path.unlink()
    except OSError:
        pass
    print(f"Saved XLM-RoBERTa chunk embeddings to {cache_path.name}", flush=True)
    return _split_embeddings_by_title(chunks_by_title, emb)


def _split_embeddings_by_title(
    chunks_by_title: dict[str, list[dict[str, Any]]],
    emb: np.ndarray,
) -> dict[str, np.ndarray]:
    out: dict[str, np.ndarray] = {}
    offset = 0
    for tid in sorted(chunks_by_title):
        n = len(chunks_by_title[tid])
        out[tid] = emb[offset:offset + n].astype(np.float32)
        offset += n
    return out


# ---------------------------------------------------------------------------
# Per-title NMF
# ---------------------------------------------------------------------------

def _fit_nmf_title(
    docs: list[str],
    tokens_list: list[list[str]],
    doc_term_sets: list[set[str]],
) -> dict[str, Any]:
    n = len(docs)
    if n < 2:
        return _fallback_result(tokens_list, doc_term_sets, reason="too_few_chunks")
    try:
        vec = TfidfVectorizer(
            ngram_range=(1, 2),
            min_df=1,
            max_df=0.9,
            max_features=800,
            sublinear_tf=True,
        )
        X = vec.fit_transform(docs)
        vocab = np.asarray(vec.get_feature_names_out())
        n_features = int(X.shape[1])
        if n_features < 2:
            return _fallback_result(tokens_list, doc_term_sets, reason="vocab_too_small")
        k = min(MAX_LOCAL_THEMES, max(2, n // 8), n_features - 1, n - 1)
        if k < 2:
            return _fallback_result(tokens_list, doc_term_sets, reason="k_too_small")
        nmf = NMF(n_components=k, init="nndsvda", max_iter=300, random_state=42)
        W = nmf.fit_transform(X)
        H = nmf.components_

        theme_rows: list[dict[str, Any]] = []
        for tidx in range(k):
            top_idx = H[tidx].argsort()[::-1][:10]
            terms = [str(vocab[i]) for i in top_idx]
            label = _label_theme(terms, tidx)
            coh = _umass_coherence([terms[:8]], doc_term_sets)
            theme_rows.append({
                "theme_id": tidx,
                "label": label,
                "top_terms": terms,
                "coherence": round(float(coh), 4),
            })

        sums = W.sum(axis=0)
        result = _package_result(
            theme_rows,
            [(i, float(w)) for i, w in enumerate(sums)],
        )
        if result:
            return result
        return _fallback_result(tokens_list, doc_term_sets, reason="zero_weights")
    except Exception as exc:  # noqa: BLE001 - per-title fallback instead of failing run
        return _fallback_result(
            tokens_list, doc_term_sets, reason=f"error:{type(exc).__name__}"
        )


# ---------------------------------------------------------------------------
# Per-title Top2Vec
# ---------------------------------------------------------------------------

def _ensure_gensim_shim() -> None:
    """Allow importing Top2Vec on Python versions where gensim cannot build.

    Top2Vec only imports gensim at module import time for doc2vec / ngram
    helpers. This pipeline uses Top2Vec's custom-embedding path with prebuilt
    tokenization, so minimal stand-ins are sufficient.
    """
    try:
        import gensim  # noqa: F401
        return
    except Exception:
        for name in list(sys.modules):
            if name == "gensim" or name.startswith("gensim."):
                sys.modules.pop(name, None)

    def strip_tags(text: str) -> str:
        return re.sub(r"<[^>]+>", "", str(text))

    def simple_preprocess(
        document: str,
        deacc: bool = False,
        min_len: int = 2,
        max_len: int = 15,
    ) -> list[str]:
        text = strip_tags(document).lower()
        if deacc:
            import unicodedata
            text = unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode("ascii")
        tokens = re.findall(r"[a-z0-9]+", text)
        return [t for t in tokens if min_len <= len(t) <= max_len]

    class _UnsupportedGensim:
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            raise RuntimeError(
                "gensim is unavailable; this Top2Vec fallback only supports the custom embedding path"
            )

    gensim = types.ModuleType("gensim")
    utils = types.ModuleType("gensim.utils")
    models = types.ModuleType("gensim.models")
    doc2vec = types.ModuleType("gensim.models.doc2vec")
    phrases = types.ModuleType("gensim.models.phrases")
    parsing = types.ModuleType("gensim.parsing")
    preprocessing = types.ModuleType("gensim.parsing.preprocessing")

    utils.simple_preprocess = simple_preprocess
    doc2vec.Doc2Vec = _UnsupportedGensim
    doc2vec.TaggedDocument = _UnsupportedGensim
    phrases.Phrases = _UnsupportedGensim
    preprocessing.strip_tags = strip_tags

    gensim.utils = utils
    gensim.models = models
    gensim.parsing = parsing
    models.doc2vec = doc2vec
    models.phrases = phrases
    parsing.preprocessing = preprocessing

    sys.modules.update({
        "gensim": gensim,
        "gensim.utils": utils,
        "gensim.models": models,
        "gensim.models.doc2vec": doc2vec,
        "gensim.models.phrases": phrases,
        "gensim.parsing": parsing,
        "gensim.parsing.preprocessing": preprocessing,
    })


def _fit_top2vec_title(
    tid: str,
    docs: list[str],
    tokens_list: list[list[str]],
    emb: np.ndarray,
    doc_term_sets: list[set[str]],
) -> dict[str, Any]:
    n = len(docs)
    if n < 4:
        return _fallback_result(tokens_list, doc_term_sets, reason="too_few_chunks")
    try:
        _ensure_gensim_shim()
        from top2vec import Top2Vec

        tokenized = [doc.split() for doc in docs]
        token_counts = Counter(tok for tokens in tokenized for tok in tokens)
        min_count = 2 if n < 40 else 3
        vocab = sorted(w for w, c in token_counts.items() if c > min_count)
        while not vocab and min_count >= 0:
            min_count -= 1
            vocab = sorted(w for w, c in token_counts.items() if c > min_count)
        if len(vocab) < 2:
            return _fallback_result(tokens_list, doc_term_sets, reason="vocab_too_small")
        token_sets = [set(tokens) for tokens in tokenized]

        # Build document lookup (mean vector if lemma text repeats) and local
        # document-space word prototypes so Top2Vec's nearest-word rankings
        # stay aligned with its topic vectors.
        doc_lookup: dict[str, np.ndarray] = {}
        doc_counts: dict[str, int] = Counter()
        for text, vec in zip(docs, emb):
            vec = np.asarray(vec, dtype=np.float32)
            if text in doc_lookup:
                doc_lookup[text] = doc_lookup[text] + vec
                doc_counts[text] += 1
            else:
                doc_lookup[text] = vec.copy()
                doc_counts[text] = 1
        for text, count in doc_counts.items():
            v = doc_lookup[text] / max(count, 1)
            doc_lookup[text] = v / max(float(np.linalg.norm(v)), 1e-12)

        word_emb = np.zeros((len(vocab), emb.shape[1]), dtype=np.float32)
        for j, word in enumerate(vocab):
            member_idx = [i for i, tokens in enumerate(token_sets) if word in tokens]
            mean_vec = emb[member_idx].mean(axis=0)
            word_emb[j] = mean_vec / max(float(np.linalg.norm(mean_vec)), 1e-12)
        word_lookup = {w: word_emb[i] for i, w in enumerate(vocab)}

        def _embed(batch: list[str]) -> np.ndarray:
            rows: list[np.ndarray] = []
            for text in batch:
                vec = doc_lookup.get(text)
                if vec is None:
                    vec = word_lookup.get(text)
                if vec is None:
                    vec = np.zeros((emb.shape[1],), dtype=np.float32)
                rows.append(np.asarray(vec, dtype=np.float32))
            return np.vstack(rows).astype(np.float32)

        nn, nc, mcs = _adaptive_cluster_params(n)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            model = Top2Vec(
                documents=docs,
                document_ids=[f"{tid}:{i}" for i in range(n)],
                embedding_model=_embed,
                tokenizer=str.split,
                use_embedding_model_tokenizer=False,
                min_count=min_count,
                ngram_vocab=False,
                embedding_batch_size=64,
                topic_merge_delta=0.0001,
                umap_args={
                    "n_neighbors": nn,
                    "n_components": nc,
                    "min_dist": 0.0,
                    "metric": "cosine",
                    "random_state": 42,
                    "n_jobs": 1,
                },
                hdbscan_args={
                    "min_cluster_size": mcs,
                    "min_samples": 1,
                    "metric": "euclidean",
                    "cluster_selection_method": "eom",
                },
                verbose=False,
            )

        num_topics = int(model.get_num_topics())
        if num_topics < 1:
            return _fallback_result(tokens_list, doc_term_sets, reason="no_topics")

        sizes = np.asarray(model.topic_sizes, dtype=float)
        n_available = min(num_topics, len(sizes), len(model.topic_words))
        order_idx = [
            int(j) for j in np.argsort(sizes[:n_available])[::-1]
        ][:MAX_LOCAL_THEMES]
        if not order_idx:
            return _fallback_result(tokens_list, doc_term_sets, reason="no_topics")

        theme_rows: list[dict[str, Any]] = []
        for new_idx, old_idx in enumerate(order_idx):
            words = [str(w) for w in model.topic_words[old_idx][:10] if str(w).strip()]
            label = _label_theme(words, new_idx)
            coh = _umass_coherence([words[:8]], doc_term_sets)
            theme_rows.append({
                "theme_id": new_idx,
                "label": label,
                "top_terms": words,
                "coherence": round(float(coh), 4),
            })

        topic_vectors = np.asarray(model.topic_vectors, dtype=np.float32)[order_idx]
        doc_vectors = np.asarray(model.document_vectors, dtype=np.float32)
        if doc_vectors.ndim != 2 or doc_vectors.shape[0] != n:
            doc_vectors = emb
        if topic_vectors.ndim != 2 or topic_vectors.shape[1] != doc_vectors.shape[1]:
            return _fallback_result(tokens_list, doc_term_sets, reason="vector_shape")
        sims = doc_vectors @ topic_vectors.T
        logits = (sims - sims.max(axis=1, keepdims=True)) / TOP2VEC_SOFTMAX_TEMPERATURE
        probs = np.exp(logits)
        probs /= np.maximum(probs.sum(axis=1, keepdims=True), 1e-12)
        sums = probs.sum(axis=0)
        result = _package_result(
            theme_rows,
            [(j, float(w)) for j, w in enumerate(sums)],
        )
        if result:
            return result
        return _fallback_result(tokens_list, doc_term_sets, reason="zero_weights")
    except Exception as exc:  # noqa: BLE001
        return _fallback_result(
            tokens_list, doc_term_sets, reason=f"error:{type(exc).__name__}"
        )


# ---------------------------------------------------------------------------
# Per-title BERTopic + XLM-RoBERTa
# ---------------------------------------------------------------------------

def _fit_bertopic_title(
    docs: list[str],
    tokens_list: list[list[str]],
    emb: np.ndarray,
    doc_term_sets: list[set[str]],
) -> dict[str, Any]:
    n = len(docs)
    if n < 4:
        return _fallback_result(tokens_list, doc_term_sets, reason="too_few_chunks")
    try:
        from bertopic import BERTopic
        from hdbscan import HDBSCAN
        from sklearn.feature_extraction.text import CountVectorizer
        from umap import UMAP

        nn, nc, mcs = _adaptive_cluster_params(n)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            topic_model = BERTopic(
                embedding_model=None,
                umap_model=UMAP(
                    n_neighbors=nn,
                    n_components=nc,
                    min_dist=0.0,
                    metric="cosine",
                    random_state=42,
                    n_jobs=1,
                ),
                hdbscan_model=HDBSCAN(
                    min_cluster_size=mcs,
                    min_samples=1,
                    metric="euclidean",
                    cluster_selection_method="eom",
                    prediction_data=True,
                ),
                vectorizer_model=CountVectorizer(
                    ngram_range=(1, 2),
                    min_df=1,
                    max_features=600,
                ),
                calculate_probabilities=True,
                verbose=False,
            )
            topics, probs = topic_model.fit_transform(docs, embeddings=emb)

        topics = [int(t) for t in topics]
        topic_sizes = topic_model.topic_sizes_
        all_topic_ids = sorted(
            (int(t) for t in topic_sizes.keys() if int(t) != -1),
            key=lambda t: (-int(topic_sizes[t]), t),
        )
        kept_topic_ids = all_topic_ids[:MAX_LOCAL_THEMES]
        if not kept_topic_ids:
            return _fallback_result(tokens_list, doc_term_sets, reason="no_topics")

        theme_rows: list[dict[str, Any]] = []
        for new_idx, bt_id in enumerate(kept_topic_ids):
            terms = [
                str(term)
                for term, _score in (topic_model.get_topic(bt_id) or [])[:10]
            ]
            label = _label_theme(terms, new_idx)
            coh = _umass_coherence([terms[:8]], doc_term_sets)
            theme_rows.append({
                "theme_id": new_idx,
                "label": label,
                "top_terms": terms,
                "coherence": round(float(coh), 4),
            })

        # BERTopic probability columns correspond to non-outlier topic ids in
        # ascending order (0..k-1), excluding -1.
        sorted_orig_ids = sorted(int(t) for t in topic_sizes.keys() if int(t) != -1)
        sums = np.zeros(len(kept_topic_ids), dtype=np.float64)
        prob_ok = False
        if probs is not None:
            prob_matrix = probs.toarray() if hasattr(probs, "toarray") else np.asarray(probs)
            prob_matrix = np.asarray(prob_matrix, dtype=np.float64)
            if prob_matrix.ndim == 1:
                prob_matrix = prob_matrix.reshape(n, -1)
            if prob_matrix.shape[0] == n and prob_matrix.shape[1] == len(sorted_orig_ids):
                prob_ok = True
                col_by_topic = {tid: j for j, tid in enumerate(sorted_orig_ids)}
                for k_idx, bt_id in enumerate(kept_topic_ids):
                    col = col_by_topic.get(bt_id)
                    if col is not None and col < prob_matrix.shape[1]:
                        sums[k_idx] = float(np.clip(prob_matrix[:, col], 0.0, None).sum())

        if not prob_ok or float(sums.sum()) <= 1e-9:
            # Fallback to cosine similarity against topic centroids.
            centroids = np.zeros((len(kept_topic_ids), emb.shape[1]), dtype=np.float32)
            for k_idx, bt_id in enumerate(kept_topic_ids):
                member_idx = [i for i, t in enumerate(topics) if t == bt_id]
                if not member_idx:
                    continue
                c = emb[member_idx].mean(axis=0)
                centroids[k_idx] = c / max(float(np.linalg.norm(c)), 1e-12)
            sims = np.clip(emb @ centroids.T, 0.0, None)
            sums = sims.sum(axis=0).astype(np.float64)

        result = _package_result(
            theme_rows,
            [(j, float(w)) for j, w in enumerate(sums)],
        )
        if result:
            return result
        return _fallback_result(tokens_list, doc_term_sets, reason="zero_weights")
    except Exception as exc:  # noqa: BLE001
        return _fallback_result(
            tokens_list, doc_term_sets, reason=f"error:{type(exc).__name__}"
        )


# ---------------------------------------------------------------------------
# Stage entrypoint
# ---------------------------------------------------------------------------

MODEL_IDS = ("nmf", "top2vec", "xlm_roberta")


def run_themes(
    db_path: str | Path | None = None,
    *,
    only_tids: set[str] | None = None,
) -> dict[str, Any]:
    chunks_by_title, review_counts = _build_title_chunks(only_tids=only_tids)
    tids = sorted(chunks_by_title.keys())
    print(
        f"Themes: {len(tids)} titles qualify (>= {MIN_REVIEWS_PER_TITLE} reviews) "
        f"of {len(review_counts)} reviewed titles; "
        f"{sum(len(v) for v in chunks_by_title.values())} local chunks",
        flush=True,
    )
    if not tids:
        raise RuntimeError(
            f"No titles have at least {MIN_REVIEWS_PER_TITLE} reviews; nothing to model"
        )

    emb_by_title = _load_or_compute_chunk_embeddings(chunks_by_title)

    theme_rows_by_model: dict[str, list[tuple[str, int, str, list[str], float]]] = {
        mid: [] for mid in MODEL_IDS
    }
    title_weights_by_model: dict[str, list[tuple[str, int, float]]] = {
        mid: [] for mid in MODEL_IDS
    }
    per_title_eval: dict[str, dict[str, Any]] = {}
    fallback_counts: dict[str, int] = {mid: 0 for mid in MODEL_IDS}
    theme_coherences: dict[str, list[float]] = {mid: [] for mid in MODEL_IDS}

    for idx, tid in enumerate(tids, start=1):
        chunks = chunks_by_title[tid]
        docs = [c["doc"] for c in chunks]
        tokens_list = [c["tokens"] for c in chunks]
        doc_term_sets = [set(tokens) for tokens in tokens_list]
        emb = emb_by_title[tid]

        results = {
            "nmf": _fit_nmf_title(docs, tokens_list, doc_term_sets),
            "top2vec": _fit_top2vec_title(
                tid, docs, tokens_list, emb, doc_term_sets
            ),
            "xlm_roberta": _fit_bertopic_title(
                docs, tokens_list, emb, doc_term_sets
            ),
        }

        entry_models: dict[str, Any] = {}
        for mid in MODEL_IDS:
            res = results[mid]
            if res.get("fallback"):
                fallback_counts[mid] += 1
            weights_by_id = {
                int(w["theme_id"]): float(w["weight"]) for w in res["weights"]
            }
            for th in res["themes"]:
                theme_rows_by_model[mid].append((
                    tid,
                    int(th["theme_id"]),
                    str(th["label"]),
                    [str(t) for t in th["top_terms"]],
                    float(th["coherence"]),
                ))
                theme_coherences[mid].append(float(th["coherence"]))
            for w in res["weights"]:
                title_weights_by_model[mid].append((
                    tid, int(w["theme_id"]), float(w["weight"])
                ))
            entry_models[mid] = {
                "n_themes": len(res["themes"]),
                "coherence": float(res["coherence"]),
                "fallback": bool(res.get("fallback")),
                "themes": [
                    {
                        "label": th["label"],
                        "weight": weights_by_id.get(int(th["theme_id"]), 0.0),
                        "coherence": th["coherence"],
                        "top_terms": th["top_terms"][:6],
                    }
                    for th in res["themes"]
                ],
            }
            if res.get("reason"):
                entry_models[mid]["reason"] = res["reason"]

        per_title_eval[tid] = {
            "review_count": int(review_counts.get(tid, len(chunks))),
            "n_chunks": len(chunks),
            "models": entry_models,
        }

        if idx % 10 == 0 or idx == len(tids):
            print(f"  fitted {idx}/{len(tids)} titles", flush=True)

    model_eval: dict[str, Any] = {}
    summary_for_db: dict[str, Any] = {}
    for mid in MODEL_IDS:
        n_themes_total = len(theme_rows_by_model[mid])
        coh_vals = theme_coherences[mid]
        avg_coh = round(float(np.mean(coh_vals)), 4) if coh_vals else 0.0
        avg_themes = round(n_themes_total / len(tids), 2) if tids else 0.0
        summary = {
            "model": mid,
            "min_reviews": MIN_REVIEWS_PER_TITLE,
            "n_titles": len(tids),
            "n_themes_total": n_themes_total,
            "avg_themes_per_title": avg_themes,
            "coherence": avg_coh,
            "fallback_titles": fallback_counts[mid],
        }
        if mid in ("top2vec", "xlm_roberta"):
            summary["embedding_model"] = XLM_MODEL_NAME
        model_eval[mid] = summary
        summary_for_db[mid] = {
            "n_titles": len(tids),
            "n_themes_total": n_themes_total,
            "avg_themes_per_title": avg_themes,
            "coherence": avg_coh,
            "fallback_titles": fallback_counts[mid],
        }

    print(
        "Themes complete:",
        json.dumps({
            "titles_modeled": len(tids),
            "titles_total": len(review_counts),
            "models": {
                mid: {
                    "avg_themes": round(len(theme_rows_by_model[mid]) / len(tids), 2),
                    "coherence": model_eval[mid]["coherence"],
                    "fallback_titles": fallback_counts[mid],
                }
                for mid in MODEL_IDS
            },
        }),
        flush=True,
    )

    conn = connect(db_path)
    try:
        init_db(conn)
        params: dict[str, Any] = {
            "min_reviews": MIN_REVIEWS_PER_TITLE,
            "max_reviews_per_title": MAX_REVIEWS_PER_TITLE,
            "chunk_target_words": CHUNK_TARGET_WORDS,
            "max_chunks_per_title": MAX_CHUNKS_PER_TITLE,
            "max_themes_per_title": MAX_LOCAL_THEMES,
            "models": list(MODEL_IDS),
            "primary_model": "nmf",
            "model_summary": summary_for_db,
            "titles_total": len(review_counts),
            "titles_modeled": len(tids),
            "titles_skipped": len(review_counts) - len(tids),
        }
        with analysis_run(conn, "themes", params) as run_id:
            for mid in MODEL_IDS:
                conn.executemany(
                    "INSERT INTO themes "
                    "(run_id, model, title_id, theme_id, label, top_terms, coherence) "
                    "VALUES (?, ?, ?, ?, ?, ?, ?)",
                    [
                        (run_id, mid, tid, tidx, lbl, json.dumps(terms), coh)
                        for tid, tidx, lbl, terms, coh in theme_rows_by_model[mid]
                    ],
                )
                conn.executemany(
                    "INSERT INTO title_themes "
                    "(run_id, model, title_id, theme_id, weight) "
                    "VALUES (?, ?, ?, ?, ?)",
                    [
                        (run_id, mid, tid, th_id, w)
                        for tid, th_id, w in title_weights_by_model[mid]
                    ],
                )
            conn.commit()

        eval_payload: dict[str, Any] = {
            "min_reviews": MIN_REVIEWS_PER_TITLE,
            "titles_total": len(review_counts),
            "titles_modeled": len(tids),
            "titles_skipped": len(review_counts) - len(tids),
            "models": model_eval,
            "titles": per_title_eval,
        }
        EVAL_PATH.parent.mkdir(parents=True, exist_ok=True)
        EVAL_PATH.write_text(json.dumps(eval_payload, indent=2), encoding="utf-8")
        print(f"Themes run_id={run_id} written; eval -> {EVAL_PATH}", flush=True)
        return eval_payload
    finally:
        conn.close()


if __name__ == "__main__":
    run_themes()
