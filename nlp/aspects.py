"""Stage 3: Discover aspects from the review corpus.

Instead of matching against a fixed taxonomy, this stage mines evaluable
noun phrases directly from the preprocessed reviews, prunes named entities and
generic nouns, scores each candidate by how often it is described with an
opinion word, and clusters contextually/lexically similar candidates into
canonical aspects.

Outputs:
* ``data/labeled/aspects_discovered.csv`` — discovered aspects + aliases
* ``data/labeled/aspect_merge_review.csv`` — candidate -> canonical audit trail
* SQLite ``aspects`` table rows for the new run (``seed = 0``)

``data/labeled/aspect_taxonomy.yaml`` is retained as an optional fallback for
older databases, but a normal pipeline run uses the discovered aspects.

CLI::

    python -m nlp.aspects
"""
from __future__ import annotations

import csv
import difflib
import json
import math
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import spacy
import yaml
from sklearn.cluster import AgglomerativeClustering
from sklearn.feature_extraction.text import TfidfTransformer
from sklearn.metrics.pairwise import cosine_similarity
from tqdm import tqdm
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

from nlp.preprocess import (
    ALL_STOPWORDS,
    ROMAN_URDU_NORM,
    iter_clean_reviews,
)
from scraper.store import analysis_run, connect

TAXONOMY_PATH = Path("data/labeled/aspect_taxonomy.yaml")
MERGE_REVIEW_PATH = Path("data/labeled/aspect_merge_review.csv")
DISCOVERED_PATH = Path("data/labeled/aspects_discovered.csv")

CANDIDATES_PATH = Path("data/labeled/aspect_candidates.json")
MAX_DOC_CHARS = 6000

# Discovery knobs (documented in docs/eval/aspect_extraction.json).
MIN_CANDIDATE_COUNT = 25
MIN_CANDIDATE_OPINION_HITS = 8
MAX_CANDIDATES_FOR_CLUSTERING = 120
MAX_ASPECTS = 24
CLUSTER_DISTANCE_THRESHOLD = 0.20
CONTEXT_WINDOW = 5
CONTEXT_MIN_DF = 3
CONTEXT_MAX_DF_RATIO = 0.35
CONTEXT_TOP_K = 60

# Entity-like spaCy labels rejected from candidate noun phrases.
ENTITY_TYPES = {
    "PERSON", "ORG", "GPE", "LOC", "WORK_OF_ART", "EVENT", "FAC",
    "NORP", "LANGUAGE", "PRODUCT", "MONEY", "QUANTITY", "CARDINAL",
}

# Generic nouns / evaluation words that are not evaluable film attributes.
GENERIC_TERMS = {
    "movie", "film", "cinema", "drama", "series", "serial", "show", "episode",
    "season", "review", "trailer", "teaser", "scene", "scenes", "time", "times",
    "way", "ways", "thing", "things", "life", "lives", "people", "person",
    "world", "lot", "lots", "kind", "kinds", "type", "types", "point", "points",
    "reason", "reasons", "fact", "facts", "word", "words", "mind", "minds",
    "heart", "hearts", "day", "days", "year", "years", "hand", "hands", "place",
    "places", "level", "levels", "bit", "bits", "part", "parts", "half", "rest",
    "start", "starts", "end", "ends", "expectation", "expectations", "hype",
    "credit", "credits", "subtitle", "subtitles", "viewer", "viewers",
    "audience", "audiences", "fan", "fans", "person", "guy", "guys", "girl",
    "girls", "boy", "boys", "man", "men", "woman", "women", "child", "children",
    "kid", "kids", "daughter", "daughters", "son", "sons", "father", "mother",
    "wife", "husband", "brother", "sister", "family", "families", "friend",
    "friends", "team", "teams", "industry", "country", "countries", "pakistan",
    "india", "society", "societies", "culture", "religion", "politics",
    "history", "money", "job", "jobs", "work", "works", "effort", "efforts",
    "problem", "problems", "issue", "issues", "idea", "ideas", "hope", "hopes",
    "dream", "dreams", "truth", "reality", "justice", "terrorism", "future",
    "experience", "experiences", "emotion", "emotions", "feeling", "feelings",
    "love", "hatred", "pain", "beauty", "attention", "impact", "detail",
    "details", "sense", "theme", "themes", "message", "messages", "depth",
    "talent", "talents", "legend", "masterpiece", "masterpieces", "superb",
    "good", "great", "best", "nice", "bad", "amazing", "beautiful", "excellent",
    "wonderful", "brilliant", "perfect", "awesome", "solid", "weak", "poor",
    "boring", "average", "okay", "decent", "fine", "stupid", "worst", "better",
    "worse", "first", "last", "new", "old", "only", "even", "much", "many",
    "something", "anything", "nothing", "everything", "notch", "air", "luck",
    "moment", "moments", "aspect", "aspects", "opinion", "opinions", "term",
    "terms", "date", "content", "age", "doubt", "screen", "big screen",
    "reviewer", "reviewers", "critic", "critics", "wannabe", "paisa", "waqt",
    "baat", "cheez", "log", "baatein", "kuch", "sab", "kya", "hai", "hain",
    "tha", "thi", "the", "aur", "bhi", "mein", "nahi", "nahin", "bohat",
    "zabardast", "kamal", "behtareen", "shandar", "lazawab", "bakwas", "bekar",
    "ghatiya", "wahiyat", "fazool", "faltu", "bura", "buri", "kharab", "ganda",
    "acha", "achi", "pyara", "pyari", "khubsurat", "haseen", "dilchasp",
    "mazedar", "jandar", "dumdar", "theek", "sahi", "ghalat", "zaroori",
    "zarurat", "chahiye", "chahiya", "lagta", "lagti", "lagay", "rehta",
    "dekha", "dekhna", "dekhni", "dekhi", "sunna", "suna", "parhna", "parha",
}

# Roman-Urdu opinion words (same list used by opinions.py).
ROMAN_OPINION_POLARITY: dict[str, float] = {
    "acha": 0.65, "achi": 0.65, "zabardast": 0.90, "kamal": 0.90,
    "behtareen": 0.95, "shandar": 0.85, "umda": 0.85, "lazawab": 0.95,
    "mast": 0.75, "pyara": 0.75, "pyari": 0.75, "khubsurat": 0.80,
    "haseen": 0.80, "dilchasp": 0.75, "mazedar": 0.80, "jandar": 0.85,
    "dumdar": 0.80, "theek": 0.40, "sahi": 0.50,
    "bakwas": -0.90, "bekar": -0.85, "ghatiya": -0.95, "wahiyat": -0.95,
    "fazool": -0.85, "faltu": -0.80, "bura": -0.75, "buri": -0.75,
    "kharab": -0.80, "ganda": -0.85, "thakela": -0.80, "zaya": -0.85,
    "barbad": -0.90, "kamzor": -0.70, "sust": -0.65, "pheeka": -0.70,
    "pakau": -0.85, "bezaar": -0.80, "ghalat": -0.65,
}

_TOK_RE = re.compile(r"[a-zA-Z']+")


# ---------------------------------------------------------------------------
# Compatibility loaders / pattern builder
# ---------------------------------------------------------------------------

def load_taxonomy(path: Path = TAXONOMY_PATH) -> list[dict[str, Any]]:
    """Optional hand-written fallback taxonomy (not used when discovery ran)."""
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    return data["aspects"]


def load_discovered_aspects(path: Path = DISCOVERED_PATH) -> list[dict[str, Any]]:
    """Load ``aspects_discovered.csv`` written by ``run_aspects``."""
    if not path.exists():
        return []
    out: list[dict[str, Any]] = []
    with path.open(encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            aliases = [a.strip().lower() for a in (row.get("aliases") or "").split("|") if a.strip()]
            canonical = (row.get("canonical") or "").strip().lower()
            if canonical and canonical not in aliases:
                aliases.insert(0, canonical)
            out.append({
                "id": int(row.get("aspect_id") or row.get("id") or len(out) + 1),
                "canonical": canonical,
                "aliases": aliases,
                "mentions": int(float(row.get("mentions") or 0)),
                "opinion_links": int(float(row.get("opinion_links") or 0)),
                "score": float(row.get("score") or 0),
                "members": [m.strip() for m in (row.get("members") or "").split("|") if m.strip()],
                "seed": 0,
            })
    return out


def _plural_variants(alias: str) -> list[str]:
    """Small deterministic morphological expansion so raw sentences match lemmas."""
    out = {alias}
    words = alias.split()
    if not words:
        return []
    last = words[-1]
    if last.endswith("y") and len(last) > 2 and last[-2] not in "aeiou":
        out.add(" ".join(words[:-1] + [last[:-1] + "ies"]))
    if last.endswith("s"):
        out.add(" ".join(words[:-1] + [last[:-1]]))
    elif last.endswith("ch") or last.endswith("sh") or last.endswith("x") or last.endswith("z"):
        out.add(" ".join(words[:-1] + [last + "es"]))
    else:
        out.add(" ".join(words[:-1] + [last + "s"]))
    # common -ing / -ion pairs
    if last.endswith("ing") and len(last) > 5:
        out.add(" ".join(words[:-1] + [last[:-3]]))
    return sorted(out)


def build_aspect_patterns(
    aspects: list[dict[str, Any]] | None = None,
) -> list[tuple[int, str, re.Pattern[str]]]:
    """Compile one case-insensitive alias regex per discovered aspect.

    Prefers ``aspects_discovered.csv``; falls back to the optional legacy
    taxonomy only when discovery artifacts do not exist yet.
    """
    if aspects is None:
        aspects = load_discovered_aspects()
        if not aspects:
            aspects = load_taxonomy()
    patterns: list[tuple[int, str, re.Pattern[str]]] = []
    for asp in aspects:
        expanded: set[str] = set()
        for alias in asp.get("aliases") or []:
            a = str(alias).strip().lower()
            if not a:
                continue
            if " " not in a:
                expanded.update(_plural_variants(a))
            else:
                expanded.add(a)
                # also expand the final token of multiword aliases
                expanded.update(_plural_variants(a))
        aliases = sorted(expanded, key=lambda s: (len(s.split()), len(s)), reverse=True)
        if not aliases:
            continue
        escaped = [re.escape(a) for a in aliases]
        pat = re.compile(r"\b(?:" + "|".join(escaped) + r")\b", re.IGNORECASE)
        patterns.append((int(asp["id"]), str(asp["canonical"]), pat))
    return patterns


# ---------------------------------------------------------------------------
# Candidate mining
# ---------------------------------------------------------------------------

_POL_CACHE: dict[str, float] = {}


def _opinion_polarity(term: str, vader: SentimentIntensityAnalyzer) -> float:
    low = (term or "").strip().lower()
    cached = _POL_CACHE.get(low)
    if cached is not None:
        return cached
    if low in ROMAN_OPINION_POLARITY:
        val = ROMAN_OPINION_POLARITY[low]
    elif not low:
        val = 0.0
    else:
        val = float(vader.polarity_scores(low)["compound"])
    _POL_CACHE[low] = val
    return val


def _discovery_knobs() -> dict[str, Any]:
    return {
        "min_candidate_count": MIN_CANDIDATE_COUNT,
        "min_candidate_opinion_hits": MIN_CANDIDATE_OPINION_HITS,
        "max_candidates_for_clustering": MAX_CANDIDATES_FOR_CLUSTERING,
        "max_aspects": MAX_ASPECTS,
        "cluster_distance_threshold": CLUSTER_DISTANCE_THRESHOLD,
        "context_window": CONTEXT_WINDOW,
        "context_min_df": CONTEXT_MIN_DF,
        "context_max_df_ratio": CONTEXT_MAX_DF_RATIO,
    }


def load_candidate_stats(path: Path = CANDIDATES_PATH) -> dict[str, dict[str, Any]]:
    data = json.loads(path.read_text(encoding="utf-8"))
    stats = data.get("stats", {})
    for st in stats.values():
        st["surfaces"] = Counter(st.get("surfaces") or {})
    return stats


def _norm_token(tok: Any) -> str:
    """Normalise a spaCy token while preserving gerund aspect terms (acting)."""
    low = tok.lower_.strip()
    if tok.pos_ == "VERB" and low.endswith("ing"):
        return ROMAN_URDU_NORM.get(low, low)
    lem = tok.lemma_.lower().strip()
    if not lem or lem == "-pron-":
        lem = low
    return ROMAN_URDU_NORM.get(lem, lem)


def _candidate_key_and_meta(
    doc: Any,
    chunk: Any,
    vader: SentimentIntensityAnalyzer,
) -> tuple[str, str, bool, bool] | None:
    """Return (key, root_surface, dep_opinion, window_opinion) for a noun chunk."""
    root = chunk.root
    root_ok = root.pos_ in ("NOUN", "PROPN") or (
        root.pos_ == "VERB" and root.lower_.strip().endswith("ing")
    )
    if not root_ok:
        return None
    if root.pos_ == "PROPN":
        return None
    # Reject named entities / proper nouns inside the chunk.
    for tk in chunk:
        if tk.pos_ == "PROPN" or tk.ent_type_ in ENTITY_TYPES:
            return None
        if tk.is_stop or tk.is_punct or tk.is_space:
            continue
    # Content tokens up to and including the head root.
    content: list[Any] = []
    for tk in chunk:
        if tk.i > root.i:
            continue
        if tk.is_stop or tk.is_punct or tk.is_space:
            continue
        if tk.pos_ not in ("NOUN", "PROPN", "ADJ", "VERB"):
            continue
        if tk.pos_ == "ADJ" and abs(_opinion_polarity(tk.lemma_.lower(), vader)) >= 0.15:
            continue
        content.append(tk)
    if not content:
        return None
    # Drop leading numeral/adjective-only modifiers; keep at most two words.
    words = [_norm_token(tk) for tk in content[-2:]]
    words = [w for w in words if len(w) >= 2 and not w.isdigit()]
    if not words:
        return None
    key = " ".join(words)
    if key in GENERIC_TERMS or words[-1] in GENERIC_TERMS:
        return None
    root_surface = root.lower_.strip()
    root_surface = ROMAN_URDU_NORM.get(root_surface, root_surface)

    # Dependency opinion link:
    #  - adjective modifying the head ("great acting")
    #  - subject/object of copula whose clause carries an adjective ("story was weak")
    dep_hit = False
    for ch in root.children:
        if ch.pos_ == "ADJ" and abs(_opinion_polarity(ch.lemma_.lower(), vader)) >= 0.15:
            if ch.dep_ in ("amod", "compound", "acomp", "oprd", "attr"):
                dep_hit = True
                break
    if not dep_hit:
        node = root
        for _ in range(3):
            if node.pos_ == "ADJ" and abs(_opinion_polarity(node.lemma_.lower(), vader)) >= 0.15:
                dep_hit = True
                break
            for ch in node.children:
                if ch is root:
                    continue
                if ch.pos_ == "ADJ" and abs(_opinion_polarity(ch.lemma_.lower(), vader)) >= 0.15:
                    dep_hit = True
                    break
            if dep_hit or node.head == node:
                break
            node = node.head

    # Window fallback for Roman-Urdu / informal / ungrammatical sentences.
    win_hit = False
    lo = max(0, chunk.start - 4)
    hi = min(len(doc), chunk.end + 4)
    for i in range(lo, hi):
        if chunk.start <= i < chunk.end:
            continue
        tk = doc[i]
        if tk.pos_ == "ADJ" or tk.lower_ in ROMAN_OPINION_POLARITY:
            if abs(_opinion_polarity(tk.lemma_.lower(), vader)) >= 0.15:
                win_hit = True
                break
    return key, root_surface, dep_hit, win_hit


def mine_candidate_stats(
    db_path: str | Path | None = None,
    batch_size: int = 128,
) -> dict[str, dict[str, Any]]:
    """Run spaCy over the clean review cache and collect candidate statistics."""
    nlp = spacy.load("en_core_web_sm")
    vader = SentimentIntensityAnalyzer()

    counts: Counter[str] = Counter()
    dep_hits: Counter[str] = Counter()
    win_hits: Counter[str] = Counter()
    surfaces: dict[str, Counter[str]] = defaultdict(Counter)
    capitalized: Counter[str] = Counter()
    lower_cased: Counter[str] = Counter()

    def _doc_texts():
        for rec in iter_clean_reviews():
            yield (rec.get("text") or "")[:MAX_DOC_CHARS]

    for doc in tqdm(
        nlp.pipe(_doc_texts(), batch_size=batch_size),
        total=None,
        desc="aspects-noun-chunks",
    ):
        for chunk in doc.noun_chunks:
            meta = _candidate_key_and_meta(doc, chunk, vader)
            if meta is None:
                continue
            key, root_surface, dep_hit, win_hit = meta
            # Names that slipped past NER are usually mostly capitalised in text.
            if chunk.root.text[:1].isupper():
                capitalized[key] += 1
            else:
                lower_cased[key] += 1
            counts[key] += 1
            surfaces[key][root_surface] += 1
            if dep_hit:
                dep_hits[key] += 1
            if win_hit:
                win_hits[key] += 1

    stats: dict[str, dict[str, Any]] = {}
    for key, cnt in counts.items():
        if cnt < MIN_CANDIDATE_COUNT:
            continue
        if key in GENERIC_TERMS or any(w in GENERIC_TERMS for w in key.split()):
            continue
        cap = capitalized.get(key, 0)
        low = lower_cased.get(key, 0)
        if cap + low > 0 and cap / (cap + low) >= 0.6:
            continue
        opinion_links = dep_hits.get(key, 0) + win_hits.get(key, 0)
        if opinion_links < MIN_CANDIDATE_OPINION_HITS:
            continue
        score = 2.0 * dep_hits.get(key, 0) + 1.0 * win_hits.get(key, 0)
        stats[key] = {
            "term": key,
            "count": int(cnt),
            "dep_links": int(dep_hits.get(key, 0)),
            "window_links": int(win_hits.get(key, 0)),
            "opinion_links": int(opinion_links),
            "score": round(float(score), 3),
            "surfaces": surfaces[key],
        }
    # Persist mined statistics so clustering can be re-run without re-parsing.
    try:
        CANDIDATES_PATH.parent.mkdir(parents=True, exist_ok=True)
        CANDIDATES_PATH.write_text(
            json.dumps(
                {"stats": stats, "knobs": _discovery_knobs()},
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )
    except OSError:
        pass
    return stats


# ---------------------------------------------------------------------------
# Context-based clustering
# ---------------------------------------------------------------------------

def _is_context_word(w: str, vader: SentimentIntensityAnalyzer) -> bool:
    """Topical context tokens only: skip stopwords, generic and opinion words."""
    if len(w) < 3 or w.isdigit() or w in ALL_STOPWORDS or w in GENERIC_TERMS:
        return False
    low = w.lower()
    if low in ROMAN_OPINION_POLARITY:
        return False
    if abs(float(vader.polarity_scores(low)["compound"])) >= 0.15:
        return False
    return True


def _build_context_matrix(
    candidates: list[str],
    surfaces: dict[str, Counter[str]],
) -> np.ndarray:
    """Co-occurrence context counts for each candidate term across reviews.

    Context vectors use lemmatized tokens (matching candidate keys) and drop
    opinion, generic and stop words so distinct aspects are not pulled together
    merely by sharing evaluative vocabulary such as "great" or "amazing".
    """
    vader = SentimentIntensityAnalyzer()
    word_ok_cache: dict[str, bool] = {}

    def _ok(w: str) -> bool:
        v = word_ok_cache.get(w)
        if v is None:
            v = _is_context_word(w, vader)
            word_ok_cache[w] = v
        return v

    # Map observed surface phrases to candidate indexes.
    form_map: dict[str, list[tuple[int, tuple[str, ...]]]] = defaultdict(list)
    seen: set[tuple[int, str]] = set()
    for idx, term in enumerate(candidates):
        forms = {term}
        for surf in surfaces.get(term, {}).keys():
            s = ROMAN_URDU_NORM.get(surf.lower().strip(), surf.lower().strip())
            if s:
                forms.add(s)
        for form in forms:
            toks = tuple(t for t in _TOK_RE.findall(form.lower()) if t)
            if not toks:
                continue
            key = (idx, " ".join(toks))
            if key in seen:
                continue
            seen.add(key)
            form_map[toks[0]].append((idx, toks))

    contexts: list[Counter[str]] = [Counter() for _ in candidates]
    doc_freq: Counter[str] = Counter()
    total_docs = 0
    if not form_map:
        return np.zeros((len(candidates), 1), dtype=float)

    for rec in tqdm(iter_clean_reviews(), desc="aspects-context"):
        total_docs += 1
        raw = rec.get("lemmas") or rec.get("tokens") or []
        tokens = [ROMAN_URDU_NORM.get(str(t).lower(), str(t).lower()) for t in raw]
        n = len(tokens)
        doc_seen: set[str] = set()
        for i, tok in enumerate(tokens):
            matches = form_map.get(tok)
            if not matches:
                continue
            for idx, form_toks in matches:
                flen = len(form_toks)
                if i + flen > n:
                    continue
                if flen > 1 and tuple(tokens[i:i + flen]) != form_toks:
                    continue
                lo = max(0, i - CONTEXT_WINDOW)
                hi = min(n, i + flen + CONTEXT_WINDOW)
                for j in range(lo, hi):
                    if i <= j < i + flen:
                        continue
                    w = tokens[j]
                    if not _ok(w):
                        continue
                    contexts[idx][w] += 1
                    if w not in doc_seen:
                        doc_seen.add(w)
                        doc_freq[w] += 1

    # Drop context terms that are too rare or appear in most reviews.
    max_df = max(CONTEXT_MIN_DF, int(total_docs * CONTEXT_MAX_DF_RATIO))
    vocab = [
        w for w in sorted({w for c in contexts for w in c})
        if CONTEXT_MIN_DF <= doc_freq[w] <= max_df
    ]
    if not vocab:
        return np.zeros((len(candidates), 1), dtype=float)
    vindex = {w: i for i, w in enumerate(vocab)}
    mat = np.zeros((len(candidates), len(vocab)), dtype=float)
    for idx, counter in enumerate(contexts):
        for w, cnt in counter.items():
            j = vindex.get(w)
            if j is not None:
                mat[idx, j] = float(cnt)
    return mat


def _cluster_candidates(
    stats: dict[str, dict[str, Any]],
    threshold: float = CLUSTER_DISTANCE_THRESHOLD,
) -> list[list[str]]:
    ranked = sorted(
        stats.keys(),
        key=lambda k: (-stats[k]["score"], -stats[k]["count"], k),
    )[:MAX_CANDIDATES_FOR_CLUSTERING]
    if not ranked:
        return []
    if len(ranked) == 1:
        return [ranked]

    surfaces = {k: stats[k]["surfaces"] for k in ranked}
    mat = _build_context_matrix(ranked, surfaces)
    if mat.shape[1] > 1 and mat.sum() > 0:
        tfidf = TfidfTransformer(norm="l2", sublinear_tf=True)
        dense = tfidf.fit_transform(mat).toarray()
        cos = cosine_similarity(dense)
    else:
        cos = np.zeros((len(ranked), len(ranked)), dtype=float)
        np.fill_diagonal(cos, 1.0)
    np.fill_diagonal(cos, 1.0)

    # Blend with lexical similarity so spelling variants stay together.
    n = len(ranked)
    sim = np.zeros((n, n), dtype=float)
    for i in range(n):
        sim[i, i] = 1.0
        for j in range(i + 1, n):
            lex = difflib.SequenceMatcher(None, ranked[i], ranked[j]).ratio()
            val = 0.82 * float(cos[i, j]) + 0.18 * lex
            # Strong lexical or spacing variants ("story line"/"storyline") merge.
            if lex >= 0.84:
                val = max(val, 0.55)
            compact_i = ranked[i].replace(" ", "")
            compact_j = ranked[j].replace(" ", "")
            if difflib.SequenceMatcher(None, compact_i, compact_j).ratio() >= 0.92:
                val = max(val, 0.95)
            sim[i, j] = sim[j, i] = val

    dist = np.clip(1.0 - sim, 0.0, 1.0)
    np.fill_diagonal(dist, 0.0)
    agg = AgglomerativeClustering(
        n_clusters=None,
        metric="precomputed",
        linkage="complete",
        distance_threshold=threshold,
    )
    labels = agg.fit_predict(dist)
    groups: dict[int, list[str]] = defaultdict(list)
    for idx, lbl in enumerate(labels):
        groups[int(lbl)].append(ranked[idx])

    clusters: list[list[str]] = []
    for terms in groups.values():
        terms.sort(key=lambda k: (-stats[k]["score"], -stats[k]["count"], k))
        clusters.append(terms)
    clusters.sort(
        key=lambda terms: (
            -sum(stats[t]["count"] for t in terms),
            -sum(stats[t]["score"] for t in terms),
        )
    )
    return clusters


def _build_discovered_aspects(
    stats: dict[str, dict[str, Any]],
    clusters: list[list[str]],
) -> tuple[list[dict[str, Any]], dict[str, tuple[str, str, float]]]:
    aspects: list[dict[str, Any]] = []
    mapping: dict[str, tuple[str, str, float]] = {}
    for terms in clusters:
        total_count = sum(int(stats[t]["count"]) for t in terms)
        total_links = sum(int(stats[t]["opinion_links"]) for t in terms)
        total_score = sum(float(stats[t]["score"]) for t in terms)
        if total_count < MIN_CANDIDATE_COUNT or not terms:
            continue
        # Canonical = highest aspecthood score term; tie-break by count.
        canonical = sorted(
            terms,
            key=lambda t: (-stats[t]["score"], -stats[t]["count"], len(t), t),
        )[0]
        aliases: list[str] = []
        def _valid_alias(a: str) -> bool:
            a = a.strip().lower()
            if len(a) < 2 or a in GENERIC_TERMS:
                return False
            if not re.fullmatch(r"[a-z]+(?: [a-z]+)*", a):
                return False
            return not any(w in GENERIC_TERMS for w in a.split())

        for term in terms:
            if term not in aliases and _valid_alias(term):
                aliases.append(term)
            # Raw root surfaces are intentionally not added: the lemmatized
            # member keys already cover plurals via ``_plural_variants`` and
            # surfaces of multiword chunks (e.g. "line" for "story line") would
            # otherwise match unrelated sentences.
        if canonical not in aliases:
            aliases.insert(0, canonical)
        # Keep aliases reasonable but complete enough for matching.
        aliases = aliases[:30]
        for term in terms:
            sim = 1.0 if term == canonical else 0.85
            mapping[term] = (canonical, "discovered_cluster", sim)
            for surf in stats[term]["surfaces"]:
                mapping.setdefault(surf, (canonical, "discovered_surface", 0.80))
        aspects.append({
            "id": len(aspects) + 1,
            "canonical": canonical,
            "aliases": aliases,
            "members": terms,
            "mentions": total_count,
            "opinion_links": total_links,
            "score": round(total_score, 3),
            "seed": 0,
        })
        if len(aspects) >= MAX_ASPECTS:
            break
    return aspects, mapping


def _write_discovered_csv(aspects: list[dict[str, Any]], path: Path = DISCOVERED_PATH) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow([
            "aspect_id", "canonical", "aliases", "mentions",
            "opinion_links", "score", "members",
        ])
        for asp in aspects:
            w.writerow([
                asp["id"],
                asp["canonical"],
                "|".join(asp["aliases"]),
                asp["mentions"],
                asp["opinion_links"],
                asp["score"],
                "|".join(asp["members"]),
            ])


def _write_merge_review(
    stats: dict[str, dict[str, Any]],
    mapping: dict[str, tuple[str, str, float]],
    path: Path = MERGE_REVIEW_PATH,
    limit: int = 250,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    top = sorted(stats.values(), key=lambda s: (-s["count"], s["term"]))[:limit]
    seen: set[str] = set()
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["candidate", "count", "mapped_canonical", "match_type", "similarity"])
        for st in top:
            term = st["term"]
            seen.add(term)
            if term in mapping:
                canon, match_type, sim = mapping[term]
                w.writerow([term, st["count"], canon, match_type, f"{sim:.2f}"])
            else:
                w.writerow([term, st["count"], "", "unmapped", "0.00"])


def discover_aspects(
    db_path: str | Path | None = None,
    stats: dict[str, dict[str, Any]] | None = None,
) -> tuple[list[dict[str, Any]], dict[str, dict[str, Any]], dict[str, tuple[str, str, float]]]:
    """Mine candidates, cluster them and return discovered aspects + audit data."""
    if stats is None:
        stats = mine_candidate_stats(db_path=db_path)
    clusters = _cluster_candidates(stats)
    aspects, mapping = _build_discovered_aspects(stats, clusters)
    if not aspects:
        # Very small / unusual corpus fallback: keep top candidates as aspects.
        ranked = sorted(stats.values(), key=lambda s: (-s["score"], -s["count"]))[:MAX_ASPECTS]
        for st in ranked:
            aspects.append({
                "id": len(aspects) + 1,
                "canonical": st["term"],
                "aliases": [st["term"]] + [s for s, _ in st["surfaces"].most_common(4)],
                "members": [st["term"]],
                "mentions": st["count"],
                "opinion_links": st["opinion_links"],
                "score": st["score"],
                "seed": 0,
            })
            mapping[st["term"]] = (st["term"], "discovered_singleton", 1.0)
    return aspects, stats, mapping


def run_aspects(
    db_path: str | Path | None = None,
    recluster: bool = False,
) -> dict[str, Any]:
    stats = None
    if recluster and CANDIDATES_PATH.exists():
        stats = load_candidate_stats()
    aspects, stats, mapping = discover_aspects(db_path=db_path, stats=stats)
    _write_discovered_csv(aspects)
    _write_merge_review(stats, mapping)

    conn = connect(db_path)
    try:
        with analysis_run(
            conn,
            "aspects",
            {
                "method": "discovered_noun_phrases+context_cluster",
                "discovered_csv": str(DISCOVERED_PATH),
                "candidates": len(stats),
                **_discovery_knobs(),
            },
        ) as run_id:
            rows = [
                (run_id, int(a["id"]), a["canonical"], json.dumps(a["aliases"]), 0)
                for a in aspects
            ]
            conn.executemany(
                "INSERT OR REPLACE INTO aspects (run_id, aspect_id, canonical, aliases, seed) VALUES (?, ?, ?, ?, ?)",
                rows,
            )
            conn.commit()
        summary = {
            "run_id": run_id,
            "method": "discovered_noun_phrases+context_cluster",
            "aspects_count": len(aspects),
            "aspects": [a["canonical"] for a in aspects],
            "discovered_csv": str(DISCOVERED_PATH),
            "merge_review": str(MERGE_REVIEW_PATH),
        }
        print("Aspects complete:", json.dumps(summary))
        return summary
    finally:
        conn.close()


if __name__ == "__main__":
    import sys

    run_aspects(recluster="--recluster" in sys.argv[1:])
