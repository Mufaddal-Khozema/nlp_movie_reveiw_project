"""Stage 1: Preprocessing, Letterboxd boilerplate cleaning, Roman-Urdu normalization,
language tagging, and spaCy lemmatization.

Reads raw reviews from SQLite ``reviews``, updates ``reviews.lang`` in SQLite,
logs an ``analysis_runs`` record, and writes deterministic cleaned records to
``data/exports/clean_reviews.jsonl`` so downstream stages load via
``iter_clean_reviews()`` without re-running spaCy.

CLI::
    python -m nlp.preprocess
"""
from __future__ import annotations

import html
import json
import re
import sqlite3
from collections import Counter
from pathlib import Path
from typing import Any, Iterator

import spacy
from tqdm import tqdm

from scraper.store import analysis_run, connect

CLEAN_CACHE_PATH = Path("data/exports/clean_reviews.jsonl")

# Letterboxd review UI boilerplate patterns observed in scraped bodies
_LB_HEADER_RE = re.compile(
    r"^(?:[★½]+\s*\n)?(?:Liked\s*\n)?(?:(?:Re)?[Ww]atched by\s*\n[^\n]+\n\d{1,2}\s+[A-Za-z]{3}\s+\d{4}\s*\n)?"
    r"(?:This review may contain spoilers\.\s*\nI can handle the truth\.\s*\n)?",
    re.MULTILINE,
)
_LB_FOOTER_RE = re.compile(r"\n*Translate\s*\nTranslated from\s*\nby\s*$", re.MULTILINE)
_HTML_TAG_RE = re.compile(r"<[^>]+>")
_URL_RE = re.compile(r"https?://\S+|www\.\S+")
_ARABIC_CHAR_RE = re.compile(r"[\u0600-\u06FF\u0750-\u077F\uFB50-\uFDFF\uFE70-\uFEFF]")
_LATIN_CHAR_RE = re.compile(r"[A-Za-z]")
_WORD_RE = re.compile(r"[a-zA-Z0-9']+")
_SENT_SPLIT_RE = re.compile(r"(?<=[.!?।۔])\s+|\n+")

# Curated Roman-Urdu spelling normalization map (160+ common variants)
ROMAN_URDU_NORM: dict[str, str] = {
    "achha": "acha", "accha": "acha", "achaa": "acha", "achay": "acha", "achy": "acha", "achi": "achi", "achhi": "achi",
    "bohot": "bohat", "boht": "bohat", "bahut": "bohat", "bht": "bohat", "bahot": "bohat", "buhat": "bohat", "bhut": "bohat",
    "nahin": "nahi", "nhi": "nahi", "nahee": "nahi", "naheen": "nahi", "nai": "nahi", "ny": "nahi",
    "zindgi": "zindagi", "zindagee": "zindagi", "pyaar": "pyar", "piaar": "pyar", "mohabbat": "mohabbat", "muhabbat": "mohabbat",
    "mohabat": "mohabbat", "ishq": "ishq", "ishk": "ishq", "kya": "kya", "kia": "kya", "kyun": "kyun", "kiun": "kyun", "q": "kyun",
    "kyunki": "kyunki", "kyunke": "kyunki", "kionke": "kyunki", "mein": "mein", "main": "mein", "me": "mein", "hum": "hum", "ham": "hum",
    "hain": "hain", "hen": "hain", "he": "hai", "hy": "hai", "h": "hai", "tha": "tha", "thay": "the", "thi": "thi",
    "zbrdast": "zabardast", "zabrdast": "zabardast", "zbrdst": "zabardast", "zabardust": "zabardast",
    "kamaal": "kamal", "kmaal": "kamal", "behtreen": "behtareen", "behtarin": "behtareen", "behtareen": "behtareen",
    "shandaar": "shandar", "shaandar": "shandar", "laajawab": "lazawab", "lajawab": "lazawab", "lazawaab": "lazawab",
    "bakwaas": "bakwas", "bkwass": "bakwas", "bakwas": "bakwas", "bekaar": "bekar", "bikaar": "bekar",
    "ghatia": "ghatiya", "ghatiyaa": "ghatiya", "wahiyaat": "wahiyat", "wahyat": "wahiyat", "fazul": "fazool", "fazol": "fazool",
    "faaltu": "faltu", "barbaad": "barbad", "zaaya": "zaya", "zayaa": "zaya",
    "kahaani": "kahani", "khani": "kahani", "adaakari": "adakari", "adaakaari": "adakari", "adakaari": "adakari",
    "mausiki": "music", "moseeqi": "music", "gana": "gaana", "gaanay": "gaane", "gaany": "gaane",
    "kirdaar": "kirdar", "kirdar": "kirdar", "manzar": "manzar", "manazir": "manzar",
    "dilchasp": "dilchasp", "mazedaar": "mazedar", "mazaidar": "mazedar", "maza": "maza", "mazaa": "maza", "mazay": "maze",
    "khubsoorat": "khubsurat", "khoobsurat": "khubsurat", "khubsurat": "khubsurat", "haseen": "haseen", "hasin": "haseen",
    "pyaara": "pyara", "pyaari": "pyari", "pyare": "pyare", "pyaray": "pyare",
    "tareef": "tareef", "taarif": "tareef", "taareef": "tareef",
    "pasand": "pasand", "psnd": "pasand", "nafrat": "nafrat", "nfrt": "nafrat",
    "gussa": "gussa", "ghusa": "gussa", "ghussa": "gussa", "udaas": "udaas", "udas": "udaas",
    "rona": "rona", "ronay": "rona", "rula": "rula", "rulaya": "rula", "hasaya": "hasa", "hasi": "hansi",
    "jaan": "jaan", "jaandar": "jandar", "dumdar": "dumdar", "dhamakedar": "dhamakedar",
    "theek": "theek", "thik": "theek", "thk": "theek", "sahi": "sahi", "sahee": "sahi",
    "galat": "ghalat", "ghalat": "ghalat", "jhoot": "jhoot", "jhut": "jhoot", "sach": "sach", "such": "sach",
    "waqai": "waqai", "waqi": "waqai", "bilkul": "bilkul", "blk": "bilkul", "kaafi": "kafi", "kafi": "kafi",
    "zyada": "zyada", "ziada": "zyada", "zada": "zyada", "thora": "thora", "thoda": "thora", "thori": "thori",
    "sirf": "sirf", "srf": "sirf", "lekin": "lekin", "lkn": "lekin", "magar": "magar", "mgr": "magar",
    "aur": "aur", "or": "aur", "bhi": "bhi", "bh": "bhi", "bi": "bhi", "kuch": "kuch", "kch": "kuch",
    "sab": "sab", "sub": "sab", "log": "log", "logon": "logon", "awam": "awam", "awaam": "awam",
    "mulk": "mulk", "qaum": "qaum", "qoum": "qaum", "mashra": "muashra", "muashra": "muashra",
    "aurat": "aurat", "auraton": "aurat", "mard": "mard", "bacha": "bacha", "bachon": "bachon",
    "baap": "baap", "maa": "maa", "ammi": "ammi", "abbu": "abbu", "bhai": "bhai", "behen": "behen", "behna": "behen",
    "shadi": "shadi", "shaadi": "shadi", "talaq": "talaq", "talaaq": "talaq",
    "waqt": "waqt", "wakt": "waqt", "duniya": "duniya", "dunya": "duniya",
    "dekha": "dekha", "dekhi": "dekhi", "dekho": "dekho", "dekhna": "dekhna", "dekhne": "dekhna",
    "samajh": "samajh", "smjh": "samajh", "samjha": "samajh",
    "lagta": "lagta", "lagti": "lagti", "laga": "laga", "lagi": "lagi",
    "karna": "karna", "krna": "karna", "kiya": "kiya", "kardi": "kardi", "kardia": "kardiya", "kardiya": "kardiya",
    "hota": "hota", "hoti": "hoti", "hogaya": "hogaya", "ho gaya": "hogaya", "hua": "hua", "hui": "hui",
    "apna": "apna", "apni": "apni", "apne": "apne", "hamara": "hamara", "hmara": "hamara", "hamari": "hamari",
    "tum": "tum", "aap": "aap", "woh": "woh", "wo": "woh", "yeh": "yeh", "ye": "yeh",
    "mera": "mera", "meri": "meri", "mere": "mere", "tera": "tera", "teri": "teri",
    "kooch": "kuch", "karin": "karin", "paise": "paise", "paisa": "paisa", "wasool": "wasool", "vasool": "wasool",
}

ROMAN_URDU_MARKERS: set[str] = {
    "acha", "achi", "bohat", "nahi", "kya", "kyun", "kyunki", "mein", "hum", "hain", "hai",
    "tha", "the", "thi", "zabardast", "kamal", "behtareen", "shandar", "lazawab", "bakwas",
    "bekar", "ghatiya", "wahiyat", "fazool", "faltu", "barbad", "kahani", "adakari", "kirdar",
    "khubsurat", "pyara", "pyari", "pasand", "nafrat", "gussa", "theek", "sahi", "ghalat",
    "bilkul", "kafi", "zyada", "thora", "sirf", "lekin", "magar", "aur", "bhi", "kuch",
    "sab", "log", "awam", "aurat", "mard", "baap", "maa", "bhai", "behen", "shadi",
    "waqt", "dekha", "dekhi", "dekho", "dekhna", "samajh", "lagta", "laga", "karna", "kiya",
    "hua", "hui", "apna", "apni", "apne", "hamara", "tum", "aap", "woh", "yeh", "mera", "meri",
    "mere", "se", "ko", "ka", "ki", "ke", "ne", "par", "pe", "tak", "toh", "to", "ya", "koi",
    "ek", "do", "teen", "sabse", "zyada", "wala", "wali", "wale", "drama", "serial",
    "paisa", "wasool", "zindabad", "maza", "dil", "jaan", "duniya",
}

ROMAN_URDU_STOPWORDS: set[str] = {
    "aur", "bhi", "bh", "toh", "se", "ko", "ka", "ki", "ke", "ne", "par", "pe", "mein",
    "hai", "hain", "tha", "the", "thi", "ho", "hota", "hoti", "hua", "hui", "kya", "kyun",
    "kyunki", "lekin", "magar", "ya", "woh", "yeh", "ye", "wo", "is", "us", "in", "un",
    "apna", "apni", "apne", "hum", "tum", "aap", "mera", "meri", "mere", "koi", "kuch",
    "sab", "ek", "tak", "karna", "kiya", "kar", "ke", "liye", "wala", "wali", "wale",
    "hi", "na", "sirf", "bas", "ab", "phir", "jab", "tab", "agar", "to", "jo", "jis",
}

ENGLISH_STOPWORDS: set[str] = {
    "a", "an", "the", "and", "or", "but", "if", "while", "as", "at", "by", "for", "from",
    "in", "into", "of", "on", "to", "with", "is", "am", "are", "was", "were", "be", "been",
    "being", "have", "has", "had", "do", "does", "did", "will", "would", "could", "should",
    "can", "may", "might", "must", "shall", "it", "its", "this", "that", "these", "those",
    "i", "me", "my", "we", "our", "you", "your", "he", "him", "his", "she", "her", "they",
    "them", "their", "what", "which", "who", "whom", "when", "where", "why", "how", "all",
    "each", "every", "both", "few", "more", "most", "other", "some", "such", "no", "nor",
    "not", "only", "own", "same", "so", "than", "too", "very", "just", "also", "then",
    "there", "here", "out", "up", "down", "about", "over", "after", "before", "between",
    "through", "during", "above", "below", "off", "again", "further", "once", "film",
    "movie", "movies", "show", "drama", "series", "watch", "watched", "watching", "one",
    "like", "really", "get", "make", "made", "see", "even", "much", "well", "good",
    "pakistani", "pakistan",
}

ALL_STOPWORDS: set[str] = ENGLISH_STOPWORDS | ROMAN_URDU_STOPWORDS


def clean_raw_text(summary: str | None, body: str, source: str) -> str:
    """Strip HTML, Letterboxd UI boilerplate, URLs, and collapse whitespace."""
    text = body or ""
    if source == "letterboxd":
        text = _LB_HEADER_RE.sub("", text, count=1)
        text = _LB_FOOTER_RE.sub("", text)
    text = html.unescape(text)
    text = _HTML_TAG_RE.sub(" ", text)
    text = _URL_RE.sub(" ", text)
    if summary and summary.strip():
        s_clean = html.unescape(_HTML_TAG_RE.sub(" ", summary.strip()))
        if s_clean and s_clean.lower() not in text.lower()[:120]:
            text = f"{s_clean}. {text.strip()}"
    return re.sub(r"\s+", " ", text).strip()


def normalize_roman_urdu_tokens(tokens: list[str]) -> list[str]:
    return [ROMAN_URDU_NORM.get(t, t) for t in tokens]


def detect_language(raw_text: str, norm_tokens: list[str]) -> str:
    """Tag review as 'ur-arabic', 'ur-roman', 'mixed', or 'en'."""
    arabic_n = len(_ARABIC_CHAR_RE.findall(raw_text))
    latin_n = len(_LATIN_CHAR_RE.findall(raw_text))
    if arabic_n > 10 and arabic_n >= 0.25 * max(1, arabic_n + latin_n):
        return "ur-arabic"

    if not norm_tokens:
        return "en"

    ur_hits = sum(1 for t in norm_tokens if t in ROMAN_URDU_MARKERS)
    ratio = ur_hits / len(norm_tokens)
    if ur_hits >= 3 and ratio >= 0.28:
        return "ur-roman"
    if ur_hits >= 2 and ratio >= 0.06:
        return "mixed"
    return "en"


def split_sentences(text: str) -> list[str]:
    parts = [p.strip() for p in _SENT_SPLIT_RE.split(text) if p and p.strip()]
    return parts if parts else ([text] if text else [])


def run_preprocess(db_path: str | Path | None = None, batch_size: int = 256) -> dict[str, Any]:
    """Preprocess all reviews, update ``reviews.lang``, and cache cleaned records."""
    CLEAN_CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
    nlp = spacy.load("en_core_web_sm", disable=["ner"])

    conn = connect(db_path)
    try:
        rows = conn.execute(
            "SELECT id, title_id, source, rating, summary, body FROM reviews ORDER BY id"
        ).fetchall()

        with analysis_run(conn, "preprocess", {"spacy_model": "en_core_web_sm"}) as run_id:
            cleaned_texts: list[str] = []
            meta_rows: list[tuple[int, str, str, float | None]] = []
            for r in rows:
                ct = clean_raw_text(r["summary"], r["body"], r["source"])
                cleaned_texts.append(ct)
                meta_rows.append((r["id"], r["title_id"], r["source"], r["rating"]))

            lang_counts: Counter[str] = Counter()
            lang_updates: list[tuple[str, int]] = []

            with CLEAN_CACHE_PATH.open("w", encoding="utf-8") as fout:
                for idx, doc in enumerate(
                    tqdm(
                        nlp.pipe(cleaned_texts, batch_size=batch_size),
                        total=len(cleaned_texts),
                        desc="preprocess",
                    )
                ):
                    rid, tid, src, rating = meta_rows[idx]
                    ct = cleaned_texts[idx]
                    raw_tokens = [t.lower() for t in _WORD_RE.findall(ct)]
                    norm_tokens = normalize_roman_urdu_tokens(raw_tokens)
                    lang = detect_language(ct, norm_tokens)
                    lang_counts[lang] += 1
                    lang_updates.append((lang, rid))

                    lemmas: list[str] = []
                    for tok in doc:
                        if tok.is_space or tok.is_punct:
                            continue
                        lem = tok.lemma_.lower().strip()
                        if not lem or lem == "-pron-":
                            lem = tok.text.lower()
                        lem = ROMAN_URDU_NORM.get(lem, lem)
                        if len(lem) >= 2:
                            lemmas.append(lem)

                    rec = {
                        "id": rid,
                        "title_id": tid,
                        "source": src,
                        "rating": rating,
                        "lang": lang,
                        "text": ct,
                        "tokens": norm_tokens,
                        "lemmas": lemmas,
                        "sentences": split_sentences(ct),
                    }
                    fout.write(json.dumps(rec, ensure_ascii=False) + "\n")

            conn.executemany("UPDATE reviews SET lang = ? WHERE id = ?", lang_updates)
            conn.commit()

        summary = {
            "run_id": run_id,
            "reviews_processed": len(rows),
            "languages": dict(lang_counts),
            "cache_path": str(CLEAN_CACHE_PATH),
        }
        print("Preprocess complete:", json.dumps(summary))
        return summary
    finally:
        conn.close()


def iter_clean_reviews(cache_path: Path = CLEAN_CACHE_PATH) -> Iterator[dict[str, Any]]:
    """Stream deterministic preprocessed review records from cache."""
    if not cache_path.exists():
        raise FileNotFoundError(
            f"{cache_path} not found. Run `python -m nlp.preprocess` first."
        )
    with cache_path.open(encoding="utf-8") as f:
        for line in f:
            if line.strip():
                yield json.loads(line)


if __name__ == "__main__":
    run_preprocess()
