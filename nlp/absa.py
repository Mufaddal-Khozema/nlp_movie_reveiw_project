"""Stage 4: Aspect-Based Sentiment Analysis (ABSA).

Scores every aspect-mentioning sentence with **two** sentiment models over the
discovered aspect patterns from ``nlp.aspects``:

1. ``logreg+vader`` — TF-IDF (word 1-2 + char_wb 3-5) LogisticRegression
   trained on ``data/labeled/sentiment_300_gold.csv`` (saved to
   ``data/models/absa.joblib``) blended 70/30 with VADER compound polarity.
2. ``xlm_roberta`` — ``cardiffnlp/twitter-xlm-roberta-base-sentiment``
   (XLM-RoBERTa multilingual sentiment), P(positive) − P(negative), with a
   sentence-prediction cache in ``data/models/xlm_roberta_sentiment_cache.json``.

Evaluation metrics for both models are written to ``docs/eval/absa.json`` and
both methods are stored in SQLite ``aspect_mentions`` under the same run so the
site can offer model tabs on the aspect bar chart.

CLI::

    python -m nlp.absa
"""
from __future__ import annotations

import csv
import hashlib
import json
import re
from pathlib import Path
from typing import Any

import joblib
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, f1_score
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import FeatureUnion, Pipeline
from tqdm import tqdm
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

from nlp.aspects import build_aspect_patterns
from nlp.preprocess import clean_raw_text, iter_clean_reviews
from scraper.store import analysis_run, connect

GOLD_PATH = Path("data/labeled/sentiment_300_gold.csv")
MODEL_PATH = Path("data/models/absa.joblib")
EVAL_PATH = Path("docs/eval/absa.json")
XLM_CACHE_PATH = Path("data/models/xlm_roberta_sentiment_cache.json")

LABELS = ["negative", "neutral", "positive"]
MODEL_LOGREG_ID = "logreg_vader"
MODEL_LOGREG_METHOD = "logreg+vader"
MODEL_XLM_ID = "xlm_roberta"
MODEL_XLM_METHOD = "xlm_roberta"
XLM_MODEL_ID = "cardiffnlp/twitter-xlm-roberta-base-sentiment"
XLM_MAX_LENGTH = 128
XLM_BATCH_SIZE = 16
LOGREG_SCORE_BATCH = 4096


# ---------------------------------------------------------------------------
# LogReg + VADER gold training / evaluation
# ---------------------------------------------------------------------------

def _load_gold(path: Path = GOLD_PATH) -> tuple[list[str], list[str]]:
    texts, labels = [], []
    with path.open(encoding="utf-8") as f:
        for row in csv.DictReader(f):
            texts.append(clean_raw_text(row["summary"], row["body"], row["source"]))
            labels.append(row["gold_sentiment"].strip())
    return texts, labels


def _build_classifier() -> Pipeline:
    feats = FeatureUnion([
        ("word", TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True)),
        ("char", TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=3, sublinear_tf=True)),
    ])
    return Pipeline([
        ("feats", feats),
        ("clf", LogisticRegression(max_iter=1000, C=1.5, class_weight="balanced", random_state=42)),
    ])


# ---------------------------------------------------------------------------
# XLM-RoBERTa sentiment model
# ---------------------------------------------------------------------------

_XLM_CACHE: dict[str, list[float]] | None = None


def _text_key(text: str) -> str:
    return hashlib.sha1((text or "").encode("utf-8", "ignore")).hexdigest()[:20]


def _load_xlm_cache(path: Path = XLM_CACHE_PATH) -> dict[str, list[float]]:
    global _XLM_CACHE
    if _XLM_CACHE is not None:
        return _XLM_CACHE
    cache: dict[str, list[float]] = {}
    if path.exists():
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(raw, dict) and isinstance(raw.get("scores"), dict):
                cache = raw["scores"]
            elif isinstance(raw, dict):
                cache = raw
        except Exception:
            cache = {}
    _XLM_CACHE = cache
    return cache


def _save_xlm_cache(path: Path = XLM_CACHE_PATH) -> None:
    if _XLM_CACHE is None:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {"model": XLM_MODEL_ID, "scores": _XLM_CACHE}
    path.write_text(json.dumps(payload, separators=(",", ":")), encoding="utf-8")


def _xlm_label_indices(id2label: dict[Any, Any]) -> tuple[int, int, int]:
    """Resolve negative/neutral/positive class indexes for the HF model."""
    neg = neu = pos = None
    for k, v in id2label.items():
        idx = int(k)
        lbl = str(v).lower()
        if "neg" in lbl:
            neg = idx
        elif "pos" in lbl:
            pos = idx
        elif "neu" in lbl:
            neu = idx
    if None not in (neg, neu, pos):
        return int(neg), int(neu), int(pos)
    # cardiffnlp/twitter-xlm-roberta-base-sentiment convention: LABEL_0/1/2
    # -> negative / neutral / positive.
    n = len(id2label) if id2label else 3
    if n == 3:
        return 0, 1, 2
    raise ValueError(f"Unsupported XLM-RoBERTa sentiment label mapping: {id2label}")


def score_xlm_texts(
    texts: list[str],
    batch_size: int = XLM_BATCH_SIZE,
    max_length: int = XLM_MAX_LENGTH,
) -> list[tuple[float, float, str]]:
    """Score texts with the cached XLM-RoBERTa sentiment model.

    Loads the model once per call, sorts uncached sentences by length for
    efficient padding, checkpoints the on-disk cache every 1024 sentences and
    returns ``(polarity, confidence, predicted_label)`` per input where
    polarity = P(positive) - P(negative) in [-1, 1].
    """
    cache = _load_xlm_cache()
    out: list[tuple[float, float, str] | None] = [None] * len(texts)
    missing: list[str] = []
    missing_keys: list[str] = []
    seen_missing: set[str] = set()

    for i, text in enumerate(texts):
        key = _text_key(text)
        hit = cache.get(key)
        if hit is not None:
            pred_label = LABELS[max(0, min(2, int(round(hit[2]))))] if len(hit) > 2 else "neutral"
            # cache stores [polarity, confidence, class_index]
            out[i] = (float(hit[0]), float(hit[1]), pred_label)
        elif key not in seen_missing:
            seen_missing.add(key)
            missing.append(text)
            missing_keys.append(key)

    if missing:
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(XLM_MODEL_ID)
        model = AutoModelForSequenceClassification.from_pretrained(XLM_MODEL_ID)
        model.eval()
        neg_i, neu_i, pos_i = _xlm_label_indices(getattr(model.config, "id2label", {}) or {})

        # Sort by length so short batches are not padded to the longest sentence
        # in the whole corpus; keep original missing-list indexes for the cache.
        order = sorted(range(len(missing)), key=lambda i: len(missing[i]))
        checkpoint_every = 1024
        since_save = 0
        n_done = 0
        try:
            for batch_no, start in enumerate(range(0, len(order), batch_size)):
                idxs = order[start:start + batch_size]
                batch = [missing[i] or "" for i in idxs]
                enc = tokenizer(
                    batch,
                    padding=True,
                    truncation=True,
                    max_length=max_length,
                    return_tensors="pt",
                )
                with torch.inference_mode():
                    logits = model(**enc).logits
                    probs = torch.softmax(logits, dim=-1).cpu().numpy()
                for i, row in zip(idxs, probs):
                    p_pos = float(row[pos_i])
                    p_neg = float(row[neg_i])
                    best = int(np.argmax(row))
                    label = LABELS[neg_i] if best == neg_i else (LABELS[pos_i] if best == pos_i else LABELS[neu_i])
                    cls_idx = LABELS.index(label)
                    pol = round(max(-1.0, min(1.0, p_pos - p_neg)), 4)
                    cache[missing_keys[i]] = [pol, round(float(row[best]), 4), cls_idx]
                del enc, logits, probs
                if batch_no % 64 == 0:
                    import gc
                    gc.collect()
                n_done += len(idxs)
                since_save += len(idxs)
                if since_save >= checkpoint_every:
                    _save_xlm_cache()
                    since_save = 0
                    print(f"  xlm-roberta scored {n_done}/{len(order)} uncached sentences", flush=True)
        finally:
            _save_xlm_cache()
            del model, tokenizer
            try:
                import gc
                gc.collect()
            except Exception:
                pass

        for i, text in enumerate(texts):
            if out[i] is None:
                hit = cache.get(_text_key(text))
                if hit is not None:
                    pred_label = LABELS[max(0, min(2, int(round(hit[2]))))]
                    out[i] = (float(hit[0]), float(hit[1]), pred_label)
    return [r if r is not None else (0.0, 0.0, "neutral") for r in out]


# ---------------------------------------------------------------------------
# Training / evaluation
# ---------------------------------------------------------------------------

def train_and_eval_absa() -> tuple[Pipeline, dict[str, Any]]:
    texts, y = _load_gold()
    X_train, X_test, y_train, y_test = train_test_split(
        texts, y, test_size=0.20, stratify=y, random_state=42
    )

    # 1. VADER baseline on held-out split
    vader = SentimentIntensityAnalyzer()
    vader_preds = []
    for t in X_test:
        c = vader.polarity_scores(t)["compound"]
        vader_preds.append("positive" if c >= 0.05 else ("negative" if c <= -0.05 else "neutral"))

    # 2. Supervised LogisticRegression on train -> held-out
    pipe = _build_classifier()
    pipe.fit(X_train, y_train)
    clf_preds = pipe.predict(X_test)

    # 3. 5-fold stratified CV on full 300 gold set
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    cv_acc = cross_val_score(_build_classifier(), texts, y, cv=skf, scoring="accuracy")
    cv_f1 = cross_val_score(_build_classifier(), texts, y, cv=skf, scoring="f1_macro")

    # 4. XLM-RoBERTa sentiment model on the same held-out split (zero-shot)
    xlm_scored = score_xlm_texts(X_test)
    xlm_preds = [lbl for _pol, _conf, lbl in xlm_scored]

    # 5. Blend of LogReg + VADER on held-out split (same scoring rule as corpus)
    classes = list(pipe.classes_)
    probs_test = pipe.predict_proba(X_test)
    p_pos_i = classes.index("positive")
    p_neg_i = classes.index("negative")
    blend_preds = []
    for t, probs in zip(X_test, probs_test):
        clf_pol = float(probs[p_pos_i] - probs[p_neg_i])
        v_pol = vader.polarity_scores(t)["compound"]
        pol = 0.7 * clf_pol + 0.3 * v_pol
        blend_preds.append("positive" if pol >= 0.15 else ("negative" if pol <= -0.15 else "neutral"))

    # Refit on full 300 gold set for corpus inference
    final_pipe = _build_classifier()
    final_pipe.fit(texts, y)

    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(final_pipe, MODEL_PATH)

    logreg_acc = round(float(accuracy_score(y_test, clf_preds)), 4)
    logreg_f1 = round(float(f1_score(y_test, clf_preds, labels=LABELS, average="macro")), 4)
    xlm_acc = round(float(accuracy_score(y_test, xlm_preds)), 4)
    xlm_f1 = round(float(f1_score(y_test, xlm_preds, labels=LABELS, average="macro")), 4)
    blend_acc = round(float(accuracy_score(y_test, blend_preds)), 4)
    blend_f1 = round(float(f1_score(y_test, blend_preds, labels=LABELS, average="macro")), 4)

    metrics: dict[str, Any] = {
        "gold_dataset": str(GOLD_PATH),
        "n_total": len(texts),
        "n_train": len(X_train),
        "n_test": len(X_test),
        "vader_heldout": {
            "accuracy": round(float(accuracy_score(y_test, vader_preds)), 4),
            "macro_f1": round(float(f1_score(y_test, vader_preds, labels=LABELS, average="macro")), 4),
        },
        "logreg_heldout": {
            "accuracy": logreg_acc,
            "macro_f1": logreg_f1,
            "report": classification_report(y_test, clf_preds, labels=LABELS, output_dict=True, zero_division=0),
        },
        "logreg_5fold_cv": {
            "accuracy_mean": round(float(cv_acc.mean()), 4),
            "accuracy_std": round(float(cv_acc.std()), 4),
            "macro_f1_mean": round(float(cv_f1.mean()), 4),
            "macro_f1_std": round(float(cv_f1.std()), 4),
        },
        "xlm_roberta_heldout": {
            "accuracy": xlm_acc,
            "macro_f1": xlm_f1,
            "model": XLM_MODEL_ID,
            "report": classification_report(y_test, xlm_preds, labels=LABELS, output_dict=True, zero_division=0),
        },
        "logreg_vader_blend_heldout": {
            "accuracy": blend_acc,
            "macro_f1": blend_f1,
        },
        "models": {
            MODEL_LOGREG_ID: {
                "id": MODEL_LOGREG_ID,
                "label": "VADER + LogR",
                "method": MODEL_LOGREG_METHOD,
                "description": "TF-IDF (word 1–2 + char 3–5) LogisticRegression trained on the 300-review gold set, blended 70/30 with VADER compound.",
                "heldout_accuracy": logreg_acc,
                "heldout_macro_f1": logreg_f1,
                "blend_heldout_accuracy": blend_acc,
                "blend_heldout_macro_f1": blend_f1,
            },
            MODEL_XLM_ID: {
                "id": MODEL_XLM_ID,
                "label": "XLM-RoBERTa",
                "method": MODEL_XLM_METHOD,
                "model": XLM_MODEL_ID,
                "description": "Multilingual XLM-RoBERTa sentiment model (cardiffnlp), P(positive) − P(negative).",
                "heldout_accuracy": xlm_acc,
                "heldout_macro_f1": xlm_f1,
            },
        },
    }
    EVAL_PATH.parent.mkdir(parents=True, exist_ok=True)
    EVAL_PATH.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(
        "ABSA eval:",
        json.dumps({
            "vader_heldout": metrics["vader_heldout"],
            "logreg_heldout": {"accuracy": logreg_acc, "macro_f1": logreg_f1},
            "xlm_roberta_heldout": {"accuracy": xlm_acc, "macro_f1": xlm_f1},
            "logreg_5fold_cv": metrics["logreg_5fold_cv"],
        }),
    )
    return final_pipe, metrics


# ---------------------------------------------------------------------------
# Corpus scoring
# ---------------------------------------------------------------------------

def run_absa(db_path: str | Path | None = None) -> dict[str, Any]:
    clf, metrics = train_and_eval_absa()
    patterns = build_aspect_patterns()
    vader = SentimentIntensityAnalyzer()

    classes = list(clf.classes_)
    pos_idx = classes.index("positive")
    neg_idx = classes.index("negative")

    mentions_meta: list[tuple[int, str, int, str, str]] = []
    unique_sents: list[str] = []
    sent_to_uidx: dict[str, int] = {}

    for rec in iter_clean_reviews():
        rid = int(rec["id"])
        tid = rec["title_id"]
        for sent in rec["sentences"]:
            if len(sent) < 4:
                continue
            for asp_id, _canon, pat in patterns:
                m = pat.search(sent)
                if m:
                    mentions_meta.append((rid, tid, asp_id, m.group(0).lower(), sent))
                    if sent not in sent_to_uidx:
                        sent_to_uidx[sent] = len(unique_sents)
                        unique_sents.append(sent)

    # 1) LogReg + VADER sentence predictions (batched to keep memory bounded)
    logreg_preds: list[tuple[float, float]] = []
    for start in range(0, len(unique_sents), LOGREG_SCORE_BATCH):
        chunk = unique_sents[start:start + LOGREG_SCORE_BATCH]
        probs = clf.predict_proba(chunk)
        for i, sent in enumerate(chunk):
            p_pos = float(probs[i, pos_idx])
            p_neg = float(probs[i, neg_idx])
            clf_pol = p_pos - p_neg
            v_pol = vader.polarity_scores(sent)["compound"]
            pol = round(max(-1.0, min(1.0, 0.7 * clf_pol + 0.3 * v_pol)), 4)
            logreg_preds.append((pol, round(float(max(probs[i])), 4)))

    # 2) XLM-RoBERTa sentence predictions (cached on disk)
    xlm_scored = score_xlm_texts(unique_sents) if unique_sents else []

    rows_to_insert: list[tuple[Any, ...]] = []
    for rid, tid, asp_id, matched, sent in tqdm(mentions_meta, desc="absa-assemble"):
        uidx = sent_to_uidx[sent]
        lr_pol, lr_conf = logreg_preds[uidx]
        xlm_pol, xlm_conf, _lbl = xlm_scored[uidx]
        rows_to_insert.append((
            rid, tid, asp_id, matched, sent, lr_pol, lr_conf, MODEL_LOGREG_METHOD,
        ))
        rows_to_insert.append((
            rid, tid, asp_id, matched, sent, float(xlm_pol), float(xlm_conf), MODEL_XLM_METHOD,
        ))

    conn = connect(db_path)
    try:
        with analysis_run(
            conn,
            "absa",
            {
                "model": str(MODEL_PATH),
                "models": [MODEL_LOGREG_METHOD, MODEL_XLM_METHOD],
                "xlm_model": XLM_MODEL_ID,
                "aspect_source": "discovered",
            },
        ) as run_id:
            conn.executemany(
                """
                INSERT INTO aspect_mentions
                  (run_id, review_id, title_id, aspect_id, matched_term, sentence, polarity, confidence, method)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                [(run_id, *r) for r in rows_to_insert],
            )
            conn.commit()
        summary = {
            "run_id": run_id,
            "mentions_inserted": len(mentions_meta),
            "rows_inserted": len(rows_to_insert),
            "models": [MODEL_LOGREG_ID, MODEL_XLM_ID],
            "unique_sentences": len(unique_sents),
            "eval": str(EVAL_PATH),
        }
        print("ABSA complete:", json.dumps(summary))
        return summary
    finally:
        conn.close()


if __name__ == "__main__":
    run_absa()
