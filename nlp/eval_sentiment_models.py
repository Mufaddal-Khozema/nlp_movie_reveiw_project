"""Benchmark 5 sentiment models on 100 manually labeled reviews.

Models evaluated:
1. VADER (English) — vaderSentiment
2. XLM-RoBERTa (Multilingual) — cardiffnlp/twitter-xlm-roberta-base-sentiment
3. Multilingual DistilBERT — lxyuan/distilbert-base-multilingual-cased-sentiments-student
4. DistilBERT Emotion (Primarily English) — bhadresh-savani/distilbert-base-uncased-emotion
5. VADER-Multi (Translation-based) — deep_translator GoogleTranslator -> VADER

Outputs:
- Accuracy, Precision (macro & weighted), Recall (macro & weighted),
  F1-score (macro & weighted), and 3x3 Confusion Matrix per model.
- Saves results to docs/eval/sentiment_model_benchmark.json
"""
from __future__ import annotations

import argparse
import csv
import gc
import json
import re
import time
from pathlib import Path
from typing import Any

import torch
from deep_translator import GoogleTranslator
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    precision_recall_fscore_support,
)
from transformers import AutoModelForSequenceClassification, AutoTokenizer, XLMRobertaTokenizer, pipeline
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

LABELS = ["negative", "neutral", "positive"]

_LB_HEADER_RE = re.compile(
    r"^(?:[★½]+\s*\n)?(?:Liked\s*\n)?(?:(?:Re)?[Ww]atched by\s*\n[^\n]+\n\d{1,2}\s+[A-Za-z]{3}\s+\d{4}\s*\n)?"
    r"(?:This review may contain spoilers\.\s*\nI can handle the truth\.\s*\n)?",
    re.MULTILINE,
)
_LB_FOOTER_RE = re.compile(r"\n*Translate\s*\nTranslated from\s*\nby\s*$", re.MULTILINE)


def clean_review_text(summary: str, body: str, source: str) -> str:
    text = body or ""
    if source == "letterboxd":
        text = _LB_HEADER_RE.sub("", text, count=1)
        text = _LB_FOOTER_RE.sub("", text)
    if summary and summary.strip():
        text = f"{summary.strip()}. {text.strip()}"
    return re.sub(r"\s+", " ", text).strip()


def load_gold(path: Path) -> tuple[list[str], list[str]]:
    texts, gold = [], []
    with path.open(encoding="utf-8") as f:
        for row in csv.DictReader(f):
            texts.append(clean_review_text(row["summary"], row["body"], row["source"]))
            gold.append(row["gold_sentiment"].strip())
    return texts, gold


def eval_predictions(name: str, y_true: list[str], y_pred: list[str]) -> dict[str, Any]:
    acc = accuracy_score(y_true, y_pred)
    p_mac, r_mac, f1_mac, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=LABELS, average="macro", zero_division=0
    )
    p_wt, r_wt, f1_wt, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=LABELS, average="weighted", zero_division=0
    )
    p_cls, r_cls, f1_cls, sup_cls = precision_recall_fscore_support(
        y_true, y_pred, labels=LABELS, average=None, zero_division=0
    )
    cm = confusion_matrix(y_true, y_pred, labels=LABELS)
    return {
        "model": name,
        "accuracy": round(float(acc), 4),
        "precision_macro": round(float(p_mac), 4),
        "recall_macro": round(float(r_mac), 4),
        "f1_macro": round(float(f1_mac), 4),
        "precision_weighted": round(float(p_wt), 4),
        "recall_weighted": round(float(r_wt), 4),
        "f1_weighted": round(float(f1_wt), 4),
        "per_class": {
            lbl: {
                "precision": round(float(p_cls[i]), 4),
                "recall": round(float(r_cls[i]), 4),
                "f1": round(float(f1_cls[i]), 4),
                "support": int(sup_cls[i]),
            }
            for i, lbl in enumerate(LABELS)
        },
        "confusion_matrix_labels": LABELS,
        "confusion_matrix": cm.tolist(),
    }


def run_vader(texts: list[str]) -> list[str]:
    analyzer = SentimentIntensityAnalyzer()
    preds = []
    for t in texts:
        c = analyzer.polarity_scores(t)["compound"]
        if c >= 0.05:
            preds.append("positive")
        elif c <= -0.05:
            preds.append("negative")
        else:
            preds.append("neutral")
    return preds


def run_vader_multi(texts: list[str]) -> list[str]:
    analyzer = SentimentIntensityAnalyzer()
    translator = GoogleTranslator(source="auto", target="en")
    preds = []
    for t in texts:
        chunk = t[:4500]
        try:
            translated = translator.translate(chunk) or chunk
        except Exception:
            translated = chunk
        c = analyzer.polarity_scores(translated)["compound"]
        if c >= 0.05:
            preds.append("positive")
        elif c <= -0.05:
            preds.append("negative")
        else:
            preds.append("neutral")
    return preds


def run_hf_sentiment(model_id: str, texts: list[str]) -> list[str]:
    if "xlm-roberta" in model_id:
        tok = XLMRobertaTokenizer.from_pretrained(model_id)
        model = AutoModelForSequenceClassification.from_pretrained(model_id)
    else:
        tok = AutoTokenizer.from_pretrained(model_id)
        model = AutoModelForSequenceClassification.from_pretrained(model_id)
    clf = pipeline(
        "sentiment-analysis",
        model=model,
        tokenizer=tok,
        device=-1,
        truncation=True,
        max_length=512,
    )
    with torch.inference_mode():
        out = clf(texts, batch_size=1)
    del clf, model, tok
    gc.collect()
    preds = []
    for item in out:
        lbl = item["label"].lower()
        if lbl in ("positive", "label_2", "pos"):
            preds.append("positive")
        elif lbl in ("negative", "label_0", "neg"):
            preds.append("negative")
        else:
            preds.append("neutral")
    return preds


def run_distilbert_emotion(texts: list[str]) -> list[str]:
    model_id = "bhadresh-savani/distilbert-base-uncased-emotion"
    clf = pipeline(
        "text-classification",
        model=model_id,
        tokenizer=model_id,
        device=-1,
        truncation=True,
        max_length=512,
    )
    with torch.inference_mode():
        out = clf(texts, batch_size=1)
    del clf
    gc.collect()
    pos_emotions = {"joy", "love"}
    neg_emotions = {"sadness", "anger", "fear"}
    preds = []
    for item in out:
        lbl = item["label"].lower()
        if lbl in pos_emotions:
            preds.append("positive")
        elif lbl in neg_emotions:
            preds.append("negative")
        else:
            # 'surprise' mapped to neutral
            preds.append("neutral")
    return preds


def print_report(res: dict[str, Any]) -> None:
    print(f"\n=== {res['model']} ===")
    print(
        f"Accuracy: {res['accuracy']:.4f} | "
        f"Macro P/R/F1: {res['precision_macro']:.4f} / {res['recall_macro']:.4f} / {res['f1_macro']:.4f} | "
        f"Weighted P/R/F1: {res['precision_weighted']:.4f} / {res['recall_weighted']:.4f} / {res['f1_weighted']:.4f}"
    )
    print("Confusion Matrix (rows=true [neg, neu, pos], cols=pred [neg, neu, pos]):")
    for lbl, row in zip(LABELS, res["confusion_matrix"]):
        print(f"  {lbl:8s}: {row}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--gold", default="data/labeled/sentiment_300_gold.csv")
    ap.add_argument("--out", default="docs/eval/sentiment_300_benchmark.json")
    args = ap.parse_args()

    gold_path = Path(args.gold)
    texts, gold = load_gold(gold_path)
    print(f"Loaded {len(texts)} gold reviews from {gold_path}.")

    results = []

    runners = [
        ("VADER (English)", lambda: run_vader(texts)),
        ("XLM-RoBERTa (Multilingual)", lambda: run_hf_sentiment("cardiffnlp/twitter-xlm-roberta-base-sentiment", texts)),
        ("Multilingual DistilBERT", lambda: run_hf_sentiment("lxyuan/distilbert-base-multilingual-cased-sentiments-student", texts)),
        ("DistilBERT Emotion (English)", lambda: run_distilbert_emotion(texts)),
        ("VADER-Multi (Translation)", lambda: run_vader_multi(texts)),
    ]

    for name, fn in runners:
        t0 = time.time()
        print(f"Running {name}...")
        preds = fn()
        dt = time.time() - t0
        res = eval_predictions(name, gold, preds)
        res["elapsed_sec"] = round(dt, 2)
        results.append(res)
        print_report(res)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps({"n": len(texts), "results": results}, indent=2), encoding="utf-8")
    print(f"\nSaved benchmark results to {out_path}")


if __name__ == "__main__":
    main()
