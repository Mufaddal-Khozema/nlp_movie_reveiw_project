"""Stage 5: Opinion relationship mining (aspect -> opinion-word pairs).

Uses spaCy dependency rules (amod, acomp, nsubj, conj, neg) on aspect-mentioning
sentences, with a windowed adjective/sentiment-word fallback for Roman-Urdu and
informal sentences. Writes extracted pairs to SQLite ``opinions``.

CLI::
    python -m nlp.opinions
"""
from __future__ import annotations

import json
import re
from collections import defaultdict
from pathlib import Path
from typing import Any

import spacy
from tqdm import tqdm
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

from nlp.aspects import build_aspect_patterns
from nlp.preprocess import ALL_STOPWORDS, ROMAN_URDU_NORM, iter_clean_reviews
from scraper.store import analysis_run, connect

# Common Roman-Urdu opinion words (used for window fallback + polarity)
ROMAN_OPINION_POLARITY: dict[str, float] = {
    "acha": 0.65, "achi": 0.65, "zabardast": 0.90, "kamal": 0.90, "behtareen": 0.95,
    "shandar": 0.85, "umda": 0.85, "lazawab": 0.95, "mast": 0.75, "pyara": 0.75,
    "pyari": 0.75, "khubsurat": 0.80, "haseen": 0.80, "dilchasp": 0.75, "mazedar": 0.80,
    "jandar": 0.85, "dumdar": 0.80, "theek": 0.40, "sahi": 0.50,
    "bakwas": -0.90, "bekar": -0.85, "ghatiya": -0.95, "wahiyat": -0.95, "fazool": -0.85,
    "faltu": -0.80, "bura": -0.75, "buri": -0.75, "kharab": -0.80, "ganda": -0.85,
    "thakela": -0.80, "zaya": -0.85, "barbad": -0.90, "kamzor": -0.70, "sust": -0.65,
    "pheeka": -0.70, "pakau": -0.85, "bezaar": -0.80, "ghalat": -0.65,
}
NEG_CUES = {"not", "no", "never", "neither", "nor", "n't", "nahi", "na", "mat", "bina", "baghair"}


def _is_negated(tok: spacy.tokens.Token) -> bool:
    for ch in tok.children:
        if ch.dep_ == "neg" or ch.lower_ in NEG_CUES:
            return True
    if tok.head != tok:
        for ch in tok.head.children:
            if ch.dep_ == "neg" or ch.lower_ in NEG_CUES:
                return True
    return False


def _score_opinion(term: str, negated: bool, vader: SentimentIntensityAnalyzer) -> float:
    norm = ROMAN_URDU_NORM.get(term, term)
    if norm in ROMAN_OPINION_POLARITY:
        s = ROMAN_OPINION_POLARITY[norm]
    else:
        s = vader.polarity_scores(term)["compound"]
    if negated:
        s = -s * 0.8
    return round(max(-1.0, min(1.0, s)), 4)


def run_opinions(db_path: str | Path | None = None, batch_size: int = 256) -> dict[str, Any]:
    patterns = build_aspect_patterns()
    vader = SentimentIntensityAnalyzer()
    nlp = spacy.load("en_core_web_sm", disable=["ner"])

    # Collect unique sentences with aspect hits
    cand_items: list[tuple[int, str, int, str, str]] = []
    for rec in iter_clean_reviews():
        rid = int(rec["id"])
        tid = rec["title_id"]
        for sent in rec["sentences"]:
            if len(sent) < 6 or len(sent) > 400:
                continue
            for asp_id, _canon, pat in patterns:
                m = pat.search(sent)
                if m:
                    cand_items.append((rid, tid, asp_id, m.group(0).lower(), sent))

    # Deduplicate sentence strings for spaCy pipe speed
    unique_sents = list({item[4] for item in cand_items})
    sent_to_pairs: dict[str, list[tuple[str, str, float, str]]] = defaultdict(list)

    for sent, doc in zip(
        unique_sents,
        tqdm(nlp.pipe(unique_sents, batch_size=batch_size), total=len(unique_sents), desc="opinions-dep"),
    ):
        tokens = list(doc)
        for tok in tokens:
            t_low = tok.lower_
            if tok.pos_ in ("NOUN", "PROPN"):
                # 1. amod: "great acting", "boring story"
                for ch in tok.children:
                    if ch.dep_ == "amod" and ch.pos_ in ("ADJ", "VERB"):
                        op = ch.lemma_.lower()
                        if op not in ALL_STOPWORDS and len(op) >= 3:
                            pol = _score_opinion(op, _is_negated(ch) or _is_negated(tok), vader)
                            if abs(pol) >= 0.1:
                                sent_to_pairs[sent].append((t_low, op, pol, "amod"))
                # 2. nsubj + acomp/attr: "acting was brilliant", "story is slow"
                if tok.dep_ in ("nsubj", "nsubjpass") and tok.head.pos_ in ("ADJ", "VERB"):
                    hd = tok.head
                    if hd.pos_ == "ADJ":
                        op = hd.lemma_.lower()
                        if op not in ALL_STOPWORDS and len(op) >= 3:
                            pol = _score_opinion(op, _is_negated(hd), vader)
                            if abs(pol) >= 0.1:
                                sent_to_pairs[sent].append((t_low, op, pol, "nsubj-adj"))
                    for ch in hd.children:
                        if ch.dep_ in ("acomp", "oprd") and ch.pos_ == "ADJ":
                            op = ch.lemma_.lower()
                            if op not in ALL_STOPWORDS and len(op) >= 3:
                                pol = _score_opinion(op, _is_negated(ch) or _is_negated(hd), vader)
                                if abs(pol) >= 0.1:
                                    sent_to_pairs[sent].append((t_low, op, pol, "acomp"))

    rows_to_insert: list[tuple[Any, ...]] = []
    for rid, tid, asp_id, matched_term, sent in cand_items:
        extracted = sent_to_pairs.get(sent, [])
        matched_any = False
        for asp_tok, op_term, pol, rel in extracted:
            if asp_tok == matched_term or matched_term in asp_tok or asp_tok in matched_term:
                rows_to_insert.append((rid, tid, asp_id, matched_term, op_term, pol, rel, sent[:400]))
                matched_any = True
        if not matched_any:
            # Windowed co-occurrence fallback (especially for Roman-Urdu / short clauses)
            words = re.findall(r"[a-zA-Z']+", sent.lower())
            try:
                idx = words.index(matched_term.split()[0])
            except ValueError:
                idx = -1
            if idx >= 0:
                window = words[max(0, idx - 4) : min(len(words), idx + 5)]
                neg = any(w in NEG_CUES for w in window)
                for w in window:
                    wn = ROMAN_URDU_NORM.get(w, w)
                    if wn == matched_term or wn in ALL_STOPWORDS or len(wn) < 3:
                        continue
                    pol = _score_opinion(wn, neg, vader)
                    if abs(pol) >= 0.25:
                        rows_to_insert.append((rid, tid, asp_id, matched_term, wn, pol, "window", sent[:400]))
                        break

    conn = connect(db_path)
    try:
        with analysis_run(conn, "opinions", {"batch_size": batch_size}) as run_id:
            conn.executemany(
                """
                INSERT INTO opinions
                  (run_id, review_id, title_id, aspect_id, aspect_term, opinion_term, polarity, relation, sentence)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                [(run_id, *r) for r in rows_to_insert],
            )
            conn.commit()
        summary = {"run_id": run_id, "opinions_inserted": len(rows_to_insert)}
        print("Opinions complete:", json.dumps(summary))
        return summary
    finally:
        conn.close()


if __name__ == "__main__":
    run_opinions()
