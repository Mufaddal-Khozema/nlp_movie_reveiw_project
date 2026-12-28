"""Deterministic generator for the M1R design fixture ``web/mock/data.mock.js``.

Usage::

    python web/mock/generate_mock.py            # writes web/mock/data.mock.js
    python build_site.py --mock                 # validates + copies it to web/data.js

The generator is a *data-only* dev tool. It is never loaded by the site, and
every number in the fixture is produced here (the browser never seeds or
invents data). Output is fully deterministic: the same script always writes
the same bytes.

Fixture shape: 34 Pakistani titles grouped into 6 thematic clusters, 5
audience segments, 50 reviewers, ~270 reviews (4-12 per title), with every
derived field in the ``window.SITE_DATA`` contract (docs/PLAN.md section 3.3).
"""
from __future__ import annotations

import json
import math
import random
from collections import Counter, defaultdict
from pathlib import Path

OUT = Path(__file__).resolve().parent / "data.mock.js"
GENERATED_AT = "2026-12-20T00:00:00Z"


def polarity_shares(pos_c: int, neu_c: int, neg_c: int) -> dict[str, float]:
    """Normalize polarity counts into shares summing to 1.0 (matches nlp.export)."""
    n = pos_c + neu_c + neg_c
    if not n:
        return {"pos": 0.0, "neu": 0.0, "neg": 0.0}
    shares = {
        "pos": round(pos_c / n, 3),
        "neu": round(neu_c / n, 3),
        "neg": round(neg_c / n, 3),
    }
    drift = round(1.0 - sum(shares.values()), 3)
    if drift:
        key = max(shares, key=shares.get)
        shares[key] = round(max(0.0, min(1.0, shares[key] + drift)), 3)
    return shares

# --------------------------------------------------------------------------
# Static reference vocabulary
# --------------------------------------------------------------------------

CLUSTERS = [
    {"id": 0, "label": "Taboos and identity", "color_var": "--c0"},
    {"id": 1, "label": "Love and family", "color_var": "--c1"},
    {"id": 2, "label": "Duty and honour", "color_var": "--c2"},
    {"id": 3, "label": "Power and revenge", "color_var": "--c3"},
    {"id": 4, "label": "Nostalgic classics", "color_var": "--c4"},
    {"id": 5, "label": "Laughs and chaos", "color_var": "--c5"},
]

# (title, year, "F"/"T", imdb_rating, cluster_id). The first 31 titles come from
# the reference prototype's sample list; the last 3 are well-known additions
# that bring the fixture to 34 titles.
TITLES_RAW = [
    ("Joyland", 2022, "F", 8.1, 0),
    ("Zindagi Tamasha", 2019, "F", 7.9, 0),
    ("Laal Kabootar", 2019, "F", 7.4, 0),
    ("Bol", 2011, "F", 8.2, 0),
    ("Khuda Kay Liye", 2007, "F", 8.4, 0),
    ("Verna", 2017, "F", 7.7, 0),
    ("Churails", 2020, "T", 7.8, 0),
    ("Humsafar", 2011, "T", 9.0, 1),
    ("Cake", 2018, "F", 7.6, 1),
    ("Parey Hut Love", 2019, "F", 6.1, 1),
    ("Ishq Murshid", 2023, "T", 7.8, 1),
    ("Zindagi Gulzar Hai", 2012, "T", 8.5, 1),
    ("Mere Paas Tum Ho", 2019, "T", 7.4, 1),
    ("Sang-e-Mah", 2022, "T", 8.4, 1),
    ("Yakeen Ka Safar", 2017, "T", 8.6, 1),
    ("Ehd-e-Wafa", 2019, "T", 8.3, 2),
    ("Sinf-e-Aahan", 2022, "T", 7.5, 2),
    ("Alpha Bravo Charlie", 1998, "T", 8.6, 2),
    ("Waar", 2013, "F", 7.1, 2),
    ("Parwaz Hai Junoon", 2018, "F", 6.9, 2),
    ("The Legend of Maula Jatt", 2022, "F", 8.0, 3),
    ("Maula Jatt", 1979, "F", 7.9, 3),
    ("Tere Bin", 2022, "T", 7.2, 3),
    ("Teefa in Trouble", 2018, "F", 7.2, 3),
    ("Dhoop Kinare", 1987, "T", 8.6, 4),
    ("Waris", 1979, "T", 8.8, 4),
    ("Ankahi", 1982, "T", 8.5, 4),
    ("Tanhaiyaan", 1985, "T", 8.7, 4),
    ("Alif Noon", 1982, "T", 8.4, 4),
    ("Load Wedding", 2018, "F", 6.6, 5),
    ("Punjab Nahi Jaungi", 2017, "F", 6.9, 5),
    ("Na Maloom Afraad", 2014, "F", 6.5, 5),
    ("Jawani Phir Nahi Ani", 2015, "F", 6.2, 5),
    ("Actor in Law", 2016, "F", 7.4, 5),
]

ASPECTS = ["Acting", "Story", "Direction", "Music", "Visuals", "Dialogue", "Pacing", "Production"]
ASPECT_KEYS = [a.lower() for a in ASPECTS]
ASPECT_ALIASES = {
    "acting": ["performance", "performances", "cast", "lead performance", "acting"],
    "story": ["plot", "script", "storyline", "kahani", "narrative"],
    "direction": ["director", "helm", "filmmaking", "direction"],
    "music": ["songs", "ost", "background score", "soundtrack", "music"],
    "visuals": ["cinematography", "camera work", "frames", "visuals", "art direction"],
    "dialogue": ["dialogues", "lines", "writing", "dialogue", "script lines"],
    "pacing": ["editing", "length", "runtime", "pacing", "drag"],
    "production": ["budget", "sets", "costumes", "production", "production values"],
}

# Cluster -> base aspect sentiment profile (reference prototype's BI matrix).
BI = {
    0: [0.60, 0.50, 0.70, 0.10, 0.50, 0.50, -0.20, 0.00],
    1: [0.50, 0.20, 0.10, 0.70, 0.20, 0.40, -0.30, 0.30],
    2: [0.50, 0.40, 0.30, 0.60, 0.30, 0.50, 0.00, 0.30],
    3: [0.20, 0.00, 0.40, 0.30, 0.70, 0.50, 0.20, 0.50],
    4: [0.70, 0.70, 0.40, 0.50, -0.20, 0.80, 0.10, -0.30],
    5: [0.30, -0.20, -0.10, 0.30, 0.10, 0.20, 0.20, 0.30],
}

SEGMENTS = [
    {
        "id": 1,
        "label": "Drama devotees",
        "description": "Long-format loyalists who follow every episode and judge a drama by its story, characters and dialogue.",
        "top_terms": ["story", "acting", "dialogue", "ending", "episodes"],
        "bias": 0.45,
        "cluster_affinity": [1.6, 1.9, 1.6, 1.3, 1.0, 1.1],
    },
    {
        "id": 2,
        "label": "Casual mainstream",
        "description": "Weekend viewers who want entertainment, music and a good time at the cinema without overthinking it.",
        "top_terms": ["entertainment", "songs", "comedy", "hero", "masala"],
        "bias": -0.05,
        "cluster_affinity": [0.8, 1.2, 0.9, 1.4, 0.7, 1.7],
    },
    {
        "id": 3,
        "label": "Festival-minded cinephiles",
        "description": "Craft-first viewers who seek out festival titles and weigh direction, visuals and production above all.",
        "top_terms": ["direction", "visuals", "cinematography", "craft", "festival"],
        "bias": 0.25,
        "cluster_affinity": [1.5, 0.9, 1.0, 1.2, 1.0, 0.9],
    },
    {
        "id": 4,
        "label": "Diaspora nostalgia",
        "description": "Viewers abroad who rewatch classics and family dramas for the comfort of home and familiar voices.",
        "top_terms": ["nostalgia", "classic", "family", "home", "rewatch"],
        "bias": 0.50,
        "cluster_affinity": [1.1, 1.2, 1.1, 0.8, 2.4, 0.8],
    },
    {
        "id": 5,
        "label": "Sceptical critics",
        "description": "Hard-to-please reviewers who call out slow pacing, thin plots and overhype, and rate far below the crowd.",
        "top_terms": ["pacing", "predictable", "overrated", "dragged", "flaws"],
        "bias": -1.25,
        "cluster_affinity": [1.0, 1.0, 1.0, 1.0, 1.0, 1.0],
    },
]
SEGMENT_BY_ID = {s["id"]: s for s in SEGMENTS}

REVIEWERS = [
    ("Ayesha Khan", 1), ("Bilal Ahmed", 1), ("Sana Javed", 1), ("Hamza Ali", 1),
    ("Fatima Noor", 1), ("Usman Tariq", 1), ("Mahnoor Sheikh", 1), ("Ali Raza", 1),
    ("Hira Shah", 1), ("Danish Qureshi", 1), ("Nimra Aslam", 1), ("Tariq Mehmood", 1),
    ("Rabia Butt", 1), ("Kamran Yousaf", 1),
    ("Zainab Malik", 2), ("Omar Farooq", 2), ("Hassan Raza", 2), ("Mehwish Anwar", 2),
    ("Saad Chaudhry", 2), ("Areeba Siddiqui", 2), ("Faisal Iqbal", 2), ("Momina Tariq", 2),
    ("Ahmed Nawaz", 2), ("Laiba Khan", 2), ("Talha Munir", 2),
    ("Mariam Saeed", 3), ("Rayyan Haider", 3), ("Noor Fatima", 3), ("Shehryar Abbas", 3),
    ("Iman Zafar", 3), ("Arsalan Mir", 3), ("Zoya Rehman", 3), ("Sameer Kalhoro", 3),
    ("Anum Nadeem", 3), ("Haaris Sheikh", 3),
    ("Sara Mahmood", 4), ("Adnan Qazi", 4), ("Nida Hussain", 4), ("Faraz Ali", 4),
    ("Hina Rizvi", 4), ("Junaid Baig", 4), ("Rabab Ahmed", 4), ("Taimur Shah", 4),
    ("Alina Kazmi", 4),
    ("Zeeshan Haider", 5), ("Kiran Bashir", 5), ("Waqar Sattar", 5), ("Rida Anwar", 5),
    ("Shahzeb Alam", 5), ("Mahira Yousaf", 5),
]
REVIEWERS = [{"id": i + 1, "name": n, "segment_id": s} for i, (n, s) in enumerate(REVIEWERS)]

# Opinion words per aspect: (word, polarity)
OPINION_WORDS = {
    "acting": {
        "pos": [("superb", 0.86), ("layered", 0.78), ("natural", 0.72), ("zabardast", 0.82), ("convincing", 0.70)],
        "neg": [("wooden", -0.82), ("stiff", -0.74), ("uneven", -0.60), ("flat", -0.66)],
    },
    "story": {
        "pos": [("gripping", 0.84), ("moving", 0.74), ("layered", 0.70), ("engaging", 0.72)],
        "neg": [("predictable", -0.78), ("thin", -0.70), ("dragged", -0.68), ("confusing", -0.64)],
    },
    "direction": {
        "pos": [("bold", 0.80), ("assured", 0.76), ("confident", 0.72), ("masterful", 0.86)],
        "neg": [("confused", -0.76), ("flat", -0.66), ("muddy", -0.64), ("heavy-handed", -0.70)],
    },
    "music": {
        "pos": [("haunting", 0.80), ("soulful", 0.76), ("memorable", 0.72), ("melodious", 0.74)],
        "neg": [("forgettable", -0.70), ("loud", -0.62), ("forced", -0.68), ("repetitive", -0.66)],
    },
    "visuals": {
        "pos": [("stunning", 0.86), ("gorgeous", 0.80), ("rich", 0.72), ("shandar", 0.78)],
        "neg": [("dull", -0.72), ("flat", -0.64), ("cheap", -0.74), ("washed-out", -0.66)],
    },
    "dialogue": {
        "pos": [("powerful", 0.82), ("natural", 0.74), ("sharp", 0.76), ("poetic", 0.74)],
        "neg": [("preachy", -0.72), ("cringe", -0.78), ("wooden", -0.70), ("clumsy", -0.68)],
    },
    "pacing": {
        "pos": [("tight", 0.78), ("brisk", 0.72), ("steady", 0.66), ("well-judged", 0.70)],
        "neg": [("slow", -0.74), ("uneven", -0.66), ("dragged", -0.80), ("rushed", -0.68)],
    },
    "production": {
        "pos": [("polished", 0.78), ("rich", 0.72), ("handsome", 0.72), ("lavish", 0.76)],
        "neg": [("cheap", -0.78), ("shabby", -0.72), ("low-budget", -0.76), ("dated", -0.66)],
    },
}

EN_SENTENCES = {
    "acting": {
        "pos": ["The acting is {w}", "The performances are {w} and lived-in", "The cast delivers {w} work"],
        "neg": ["The acting feels {w}", "The performances are {w} at times", "The cast struggles with {w} material"],
    },
    "story": {
        "pos": ["The story is {w}", "The plot is {w} from the first scene", "The script unfolds in a {w} way"],
        "neg": ["The story is {w}", "The plot feels {w} by the second act", "The script takes a {w} turn"],
    },
    "direction": {
        "pos": ["The direction is {w}", "The director's vision is {w}", "The filmmaking feels {w}"],
        "neg": ["The direction is {w}", "The director's choices feel {w}", "The filmmaking feels {w}"],
    },
    "music": {
        "pos": ["The music is {w}", "The songs are {w} and fit the mood", "The background score is {w}"],
        "neg": ["The music is {w}", "The songs feel {w}", "The background score is {w}"],
    },
    "visuals": {
        "pos": ["The visuals are {w}", "The cinematography is {w}", "Every frame looks {w}"],
        "neg": ["The visuals look {w}", "The cinematography is {w}", "The frames look {w}"],
    },
    "dialogue": {
        "pos": ["The dialogue is {w}", "The lines are {w} and stay with you", "The writing is {w}"],
        "neg": ["The dialogue is {w}", "The lines sound {w}", "The writing feels {w}"],
    },
    "pacing": {
        "pos": ["The pacing is {w}", "The edit is {w} and never sags", "The runtime feels {w}"],
        "neg": ["The pacing is {w}", "The film drags in the middle and feels {w}", "The edit feels {w}"],
    },
    "production": {
        "pos": ["The production values are {w}", "The sets and costumes look {w}", "The overall look is {w}"],
        "neg": ["The production values are {w}", "The sets and costumes look {w}", "The overall look is {w}"],
    },
}

ROMAN_SENTENCES = {
    "acting": {"pos": ["Acting zabardast hai", "Performances lajawab hain"], "neg": ["Acting thodi kamzor lagti hai", "Performances uneven hain"]},
    "story": {"pos": ["Kahani dil ko chhu jati hai", "Story bilkul gripping hai"], "neg": ["Kahani predictible hai", "Story beech mein bhatak jati hai"]},
    "direction": {"pos": ["Direction lajawab hai", "Director ka kaam shandar hai"], "neg": ["Direction samajh nahi aayi", "Direction thodi flat lagti hai"]},
    "music": {"pos": ["Music kamaal ka hai", "Songs dil chhu jate hain"], "neg": ["Music bhoola dene wala hai", "Songs zabardasti ke lagte hain"]},
    "visuals": {"pos": ["Cinematography shandar hai", "Har frame khoobsurat hai"], "neg": ["Visuals thode dull lagte hain", "Camera work flat hai"]},
    "dialogue": {"pos": ["Dialogues bahut powerful hain", "Lines dil ko lagti hain"], "neg": ["Dialogues thode cringe hain", "Lines sun ke ajeeb lagti hain"]},
    "pacing": {"pos": ["Pacing bilkul tight hai", "Kahani tezi se chalti hai"], "neg": ["Pacing slow hai, beech mein drag karta hai", "Kahani kheenchti hai"]},
    "production": {"pos": ["Production values shandar hain", "Sets aur costumes rich lagte hain"], "neg": ["Production low budget lagti hai", "Sets thode saade lagte hain"]},
}

URDU_SENTENCES = {
    "acting": {"pos": ["اداکاری بہت شاندار ہے", "پرفارمنس لاجواب ہے"], "neg": ["اداکاری کمزور لگتی ہے", "پرفارمنس بے جان ہے"]},
    "story": {"pos": ["کہانی دل کو چھو جاتی ہے", "کہانی بہت دلچسپ ہے"], "neg": ["کہانی توقع کے مطابق نہیں", "کہانی درمیان میں بکھر جاتی ہے"]},
    "direction": {"pos": ["ہدایت کاری لاجواب ہے", "ڈائریکٹر کا کام شاندار ہے"], "neg": ["ہدایت کاری واضح نہیں", "ہدایت کاری کمزور لگتی ہے"]},
    "music": {"pos": ["موسیقی کمال کی ہے", "گیت دل کو چھو لیتے ہیں"], "neg": ["موسیقی یاد رہنے والی نہیں", "گیت زبردستی کے لگتے ہیں"]},
    "visuals": {"pos": ["ہر منظر خوبصورت ہے", "کیمرہ ورک شاندار ہے"], "neg": ["مناظر سادہ لگتے ہیں", "کیمرہ ورک کمزور ہے"]},
    "dialogue": {"pos": ["مکالمے بہت مضبوط ہیں", "مکالمے دل کو چھو لیتے ہیں"], "neg": ["مکالمے کمزور ہیں", "مکالمے مصنوعی لگتے ہیں"]},
    "pacing": {"pos": ["رفتار بہت مضبوط ہے", "کہانی تیزی سے آگے بڑھتی ہے"], "neg": ["رفتار سست ہے", "کہانی درمیان میں رک جاتی ہے"]},
    "production": {"pos": ["پروڈکشن شاندار ہے", "سیٹ اور کپڑے بہت اچھے ہیں"], "neg": ["پروڈکشن سادہ لگتی ہے", "سیٹ کمزور لگتے ہیں"]},
}

SUMMARY = {
    "en": {
        "pos": ["A rewarding watch that earns its praise.", "One of the strongest Pakistani titles in recent memory.", "A must-watch that stays with you after the credits.", "Confident storytelling and craft in equal measure."],
        "neg": ["A frustrating watch that never quite comes together.", "Good ideas buried under uneven execution.", "Hard to recommend unless you are a completist.", "The hype is louder than the film itself."],
        "mid": ["A mixed bag with moments worth the ticket.", "Solid in parts, uneven in others.", "Worth a look if the premise appeals to you.", "Ambitious, if not fully successful."],
    },
    "ur-roman": {
        "pos": ["Zabardast film, must watch!", "Dil ko chhu jane wali kahani.", "Ek baar zaroor dekhni chahiye.", "Lajawab acting aur music."],
        "neg": ["Utni achi nahi jitni hype hai.", "Kahani beech mein drag karti hai.", "Expectations ke mutabiq nahi.", "Thodi lambi aur slow lagti hai."],
        "mid": ["Kuch scenes zabardast, kuch average.", "Theek thak hai, ek dafa dekh sakte hain.", "Mix experience raha.", "Thodi uneven hai lekin interest bana rehta hai."],
    },
    "mixed": {
        "pos": ["Loved it — zabardast! Ek baar zaroor dekhein.", "Dil ko chhu gayi; a must watch.", "Superb craft aur zabardast performances."],
        "neg": ["Thoda overrated lagta hai; expected zyada tha.", "Pacing slow hai aur story predictable.", "Not worth the hype, honestly."],
        "mid": ["Theek thak hai — kuch parts superb, kuch slow.", "Decent watch; first half acha, second half uneven.", "Mixed feelings, but some scenes are worth it."],
    },
    "ur-arabic": {
        "pos": ["بہت شاندار فلم، ضرور دیکھیں۔", "دل کو چھو لینے والی کہانی۔", "اداکاری اور موسیقی لاجواب ہے۔"],
        "neg": ["توقع کے مطابق نہیں ہے۔", "کہانی درمیان میں سست ہو جاتی ہے۔", "اتنی اچھی نہیں جتنی مشہور ہے۔"],
        "mid": ["کچھ مناظر شاندار ہیں، کچھ کمزور۔", "ٹھیک ٹھیک ہے، ایک بار دیکھی جا سکتی ہے۔", "ملا جلا تجربہ رہا۔"],
    },
}

THEMES = [
    {"id": 1, "label": "Family", "top_terms": ["family", "ghar", "rishtay", "mother", "sacrifice"], "coherence": 0.74},
    {"id": 2, "label": "Honour", "top_terms": ["honour", "izzat", "sharam", "respect", "log kya kahenge"], "coherence": 0.71},
    {"id": 3, "label": "Class", "top_terms": ["class", "paisa", "rich", "poor", "status"], "coherence": 0.69},
    {"id": 4, "label": "Gender", "top_terms": ["women", "aurat", "freedom", "patriarchy", "daughter"], "coherence": 0.72},
    {"id": 5, "label": "Faith", "top_terms": ["faith", "imaan", "dua", "religion", "belief"], "coherence": 0.66},
    {"id": 6, "label": "Migration", "top_terms": ["migration", "videsh", "homesick", "roots", "abroad"], "coherence": 0.63},
    {"id": 7, "label": "Politics", "top_terms": ["politics", "power", "corruption", "system", "inqilab"], "coherence": 0.68},
    {"id": 8, "label": "Love", "top_terms": ["love", "ishq", "mohabbat", "romance", "heartbreak"], "coherence": 0.76},
]

# Cluster -> theme affinity (index matches THEMES order).
CLUSTER_THEME_AFFINITY = {
    0: [0.55, 0.50, 0.80, 1.00, 0.80, 0.30, 0.65, 0.35],
    1: [0.90, 0.45, 0.55, 0.45, 0.40, 0.40, 0.25, 1.00],
    2: [0.70, 1.00, 0.35, 0.40, 0.65, 0.25, 0.80, 0.20],
    3: [0.50, 0.80, 0.60, 0.30, 0.20, 0.20, 0.90, 0.45],
    4: [0.90, 0.60, 0.80, 0.75, 0.45, 0.35, 0.40, 0.70],
    5: [0.70, 0.35, 0.60, 0.35, 0.20, 0.55, 0.25, 0.90],
}

GENRES = {
    0: {"F": ["drama", "social"], "T": ["drama", "thriller"]},
    1: {"F": ["romance", "drama"], "T": ["drama", "romance"]},
    2: {"F": ["action", "patriotic"], "T": ["drama", "patriotic"]},
    3: {"F": ["action", "drama"], "T": ["drama", "thriller"]},
    4: {"F": ["drama", "classic"], "T": ["drama", "classic"]},
    5: {"F": ["comedy", "romance"], "T": ["comedy", "drama"]},
}


# --------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------

def rng_for(*parts) -> random.Random:
    """Stable per-key RNG (str seeding is deterministic across runs)."""
    return random.Random("|".join(str(p) for p in parts))


def clamp(v, lo, hi):
    return max(lo, min(hi, v))


def slugify(text: str) -> str:
    out = "".join(ch.lower() if ch.isalnum() else "-" for ch in text)
    while "--" in out:
        out = out.replace("--", "-")
    return out.strip("-")


def cap(s: str) -> str:
    return s[:1].upper() + s[1:]


def normalise_weights(pairs, total=1.0):
    s = sum(w for _, w in pairs) or 1.0
    out = [(k, round(w / s * total, 3)) for k, w in pairs]
    diff = round(total - sum(w for _, w in out), 3)
    if diff and out:
        k, w = max(out, key=lambda kv: kv[1])
        out[out.index((k, w))] = (k, round(w + diff, 3))
    return out


# --------------------------------------------------------------------------
# Titles
# --------------------------------------------------------------------------

def build_titles():
    assert len(TITLES_RAW) == 34, len(TITLES_RAW)
    titles = []
    aspect_base = {}
    for i, (name, year, kind, imdb_rating, cid) in enumerate(TITLES_RAW):
        t = {
            "id": f"tt91{i + 1:05d}",
            "title": name,
            "original_title": name,
            "type": "movie" if kind == "F" else "show",
            "year": year,
            "languages": ["ur", "pa"] if cid == 3 and kind == "F" and "Maula" in name else ["ur"],
            "genres": list(GENRES[cid][kind]),
            "poster_url": "",
            "imdb_rating": float(imdb_rating),
            "letterboxd_rating": round(clamp(imdb_rating - 0.3 + (rng_for("lb", i).random() - 0.5) * 0.5, 3.0, 9.6), 1),
            "imdb_id": f"tt91{i + 1:05d}",
            "letterboxd_slug": slugify(name),
            "cluster_id": cid,
        }
        titles.append(t)
        r = rng_for("aspects", i)
        aspect_base[t["id"]] = {
            ASPECT_KEYS[j]: round(clamp(BI[cid][j] + (r.random() - 0.5) * 0.7, -0.9, 0.92), 2)
            for j in range(len(ASPECTS))
        }
    return titles, aspect_base


# --------------------------------------------------------------------------
# Reviews + evidence
# --------------------------------------------------------------------------

def pick_word(r, aspect, positive):
    side = "pos" if positive else "neg"
    words = OPINION_WORDS[aspect][side]
    weights = [3.0, 2.0, 1.4, 1.0, 0.7][: len(words)]
    return r.choices(words, weights=weights, k=1)[0]


def make_sentence(r, sentence_lang, aspect, side, word):
    if sentence_lang == "ur-arabic":
        return r.choice(URDU_SENTENCES[aspect][side]) + "۔"
    if sentence_lang == "ur-roman":
        return r.choice(ROMAN_SENTENCES[aspect][side]) + "."
    return cap(r.choice(EN_SENTENCES[aspect][side]).format(w=word)) + "."


def build_reviews(titles, aspect_base):
    reviews = []
    evidence = []
    per_title = {
        t["id"]: {
            "aspect_pols": defaultdict(list),
            "pairs": defaultdict(lambda: {"count": 0, "pol_sum": 0.0, "sentence": ""}),
            "seg_counts": Counter(),
            "ratings": [],
        }
        for t in titles
    }
    next_review_id = 1
    next_evidence_id = 1
    lang_bag = ["en"] * 56 + ["ur-roman"] * 24 + ["mixed"] * 13 + ["ur-arabic"] * 7

    for i, t in enumerate(titles):
        tid = t["id"]
        cid = t["cluster_id"]
        is_show = t["type"] == "show"
        r_title = rng_for("title", i, tid)
        n_reviews = 4 + r_title.randrange(9)  # 4..12
        if i % 3 == 0 and n_reviews < 8:
            n_reviews = 8 + r_title.randrange(5)  # 8..12

        weights = []
        for rv in REVIEWERS:
            seg = SEGMENT_BY_ID[rv["segment_id"]]
            aff = seg["cluster_affinity"][cid]
            if is_show:
                aff *= 1.5 if rv["segment_id"] in (1, 4) else 0.9
            else:
                aff *= 1.25 if rv["segment_id"] in (2, 3) else 0.95
            if rv["segment_id"] == 5:
                aff *= 0.55
            weights.append(aff * (0.6 + rng_for("rvw", tid, rv["id"]).random() * 0.8))

        chosen = []
        pool = list(range(len(REVIEWERS)))
        pool_w = list(weights)
        for _ in range(n_reviews):
            pick = r_title.choices(pool, weights=pool_w, k=1)[0]
            idx = pool.index(pick)
            chosen.append(REVIEWERS[pick])
            pool.pop(idx)
            pool_w.pop(idx)

        for n, rv in enumerate(chosen):
            seg = SEGMENT_BY_ID[rv["segment_id"]]
            r = rng_for("review", tid, n, rv["id"])

            # rating
            base = t["imdb_rating"] + seg["bias"] + (r.random() - 0.5) * 0.6
            if t["type"] == "show" and seg["id"] in (1, 4):
                base += 0.15
            rating = clamp(base + r.gauss(0, 0.85), 2.0, 10.0)
            rating = round(rating * 2) / 2  # nearest 0.5

            # date / source / language
            y_lo = max(t["year"], 2010)
            year = r.randint(y_lo, 2026)
            date = f"{year:04d}-{r.randint(1, 12):02d}-{r.randint(1, 28):02d}"
            source = "imdb" if r.random() < 0.66 else "letterboxd"
            lang = r.choice(lang_bag)

            # aspects + sentences
            base_map = aspect_base[tid]
            offset = r.randrange(len(ASPECT_KEYS))
            n_mentions = 3 if r.random() < 0.35 else 2
            picked_aspects = []
            for k in range(n_mentions):
                a = ASPECT_KEYS[(offset + k) % len(ASPECT_KEYS)]
                if a not in picked_aspects:
                    picked_aspects.append(a)

            body_sentences = []
            for k, a in enumerate(picked_aspects):
                base_s = base_map[a]
                positive = r.random() < clamp((base_s + 1.0) / 2.0, 0.05, 0.95)
                side = "pos" if positive else "neg"
                word, wp = pick_word(r, a, positive)
                polarity = round(clamp(wp + r.gauss(0, 0.06), -0.98, 0.98), 2)
                if lang == "mixed":
                    s_lang = "en" if k % 2 == 0 else "ur-roman"
                else:
                    s_lang = lang
                sentence = make_sentence(r, s_lang, a, side, word)

                per_title[tid]["aspect_pols"][a].append(polarity)
                pair = per_title[tid]["pairs"][(a, word)]
                pair["count"] += 1
                pair["pol_sum"] += polarity
                if not pair["sentence"]:
                    pair["sentence"] = sentence
                evidence.append({
                    "id": next_evidence_id,
                    "aspect": a,
                    "title_id": tid,
                    "term": a,
                    "sentence": sentence,
                    "polarity": polarity,
                    "confidence": round(0.72 + r.random() * 0.25, 2),
                    "method": "spacy-absa" if (next_evidence_id % 3 == 0) else "vader+lexicon",
                })
                next_evidence_id += 1
                body_sentences.append(sentence)

            # optional closer
            if r.random() < 0.55:
                if lang == "ur-arabic":
                    closers = (["مجموعی طور پر ایک اچھا تجربہ ہے۔", "کچھ کمیاں ہیں لیکن مجموعی طور پر ٹھیک ہے۔", "دوبارہ دیکھنے کا دل کرتا ہے۔"]
                               if rating >= 7 else ["مجموعی طور پر مایوسی ہوئی۔", "کچھ مناظر اچھے ہیں لیکن فلم کمزور ہے۔", "دوبارہ نہیں دیکھوں گا۔"])
                elif lang == "ur-roman":
                    closers = (["Overall ek acha experience raha.", "Kuch kamiyan hain lekin theek hai.", "Dobara dekhne ka dil karta hai."]
                               if rating >= 7 else ["Overall mayus kar diya.", "Kuch scenes ache hain lekin total weak hai.", "Dobara nahi dekhunga."])
                else:
                    closers = (["Overall, a satisfying experience.", "A few rough edges, but it works.", "I would happily rewatch it."]
                               if rating >= 7 else ["Overall, a letdown.", "A few good scenes cannot save it.", "I would not revisit it."])
                body_sentences.append(r.choice(closers))

            body = " ".join(body_sentences).strip()
            bucket = "pos" if rating >= 7.5 else ("neg" if rating < 6.0 else "mid")
            summary = r.choice(SUMMARY[lang][bucket])

            rid = next_review_id
            next_review_id += 1
            if source == "imdb":
                permalink = f"https://www.imdb.com/review/rw9{rid:05d}/"
            else:
                permalink = f"https://letterboxd.com/{t['letterboxd_slug']}/review/{rid}/"
            reviews.append({
                "id": rid,
                "title_id": tid,
                "source": source,
                "author": rv["name"],
                "rating": rating,
                "date": date,
                "summary": summary,
                "body": body,
                "lang": lang,
                "permalink": permalink,
            })
            per_title[tid]["seg_counts"][rv["segment_id"]] += 1
            per_title[tid]["ratings"].append(rating)

    return reviews, evidence, per_title


# --------------------------------------------------------------------------
# Assemble payload
# --------------------------------------------------------------------------

def assemble():
    titles, aspect_base = build_titles()
    reviews, evidence, per_title = build_reviews(titles, aspect_base)
    reviews_by_title = defaultdict(list)
    for rv in reviews:
        reviews_by_title[rv["title_id"]].append(rv)

    full_pairs = {}
    for t in titles:
        tid = t["id"]
        pt = per_title[tid]
        t_reviews = reviews_by_title[tid]
        ratings = [rv["rating"] for rv in t_reviews]
        t["review_count"] = len(t_reviews)
        t["avg_rating"] = round(sum(ratings) / len(ratings), 2)
        hist = [0] * 10
        for rating in ratings:
            hist[min(9, max(0, int(math.floor(rating))))] += 1
        t["rating_histogram"] = hist

        # aspects
        t_aspects = []
        for a in ASPECT_KEYS:
            pols = pt["aspect_pols"].get(a, [])
            mentions = len(pols)
            pos_c = sum(1 for p in pols if p > 0.15)
            neg_c = sum(1 for p in pols if p < -0.15)
            neu_c = mentions - pos_c - neg_c
            shares = polarity_shares(pos_c, neu_c, neg_c)
            t_aspects.append({
                "canonical": a,
                "mentions": mentions,
                "sentiment": round(sum(pols) / mentions, 2) if mentions else 0.0,
                "pos": shares["pos"],
                "neu": shares["neu"],
                "neg": shares["neg"],
                "pos_count": pos_c,
                "neu_count": neu_c,
                "neg_count": neg_c,
            })
        t["aspects"] = t_aspects
        r_xlm = rng_for("xlm-aspects", tid)
        t_aspects_xlm = []
        for row in t_aspects:
            delta = r_xlm.uniform(-0.22, 0.22)
            x = dict(row)
            x["sentiment"] = round(clamp((row["sentiment"] or 0) + delta, -1, 1), 2)
            n = row["mentions"]
            pos_c, neu_c, neg_c = row["pos_count"], row["neu_count"], row["neg_count"]
            if n:
                if delta > 0.12 and neu_c > 0:
                    pos_c, neu_c = pos_c + 1, neu_c - 1
                elif delta < -0.12 and pos_c > 0:
                    pos_c, neu_c = pos_c - 1, neu_c + 1
                elif delta < -0.12 and neu_c > 0:
                    neg_c, neu_c = neg_c + 1, neu_c - 1
            shares = polarity_shares(pos_c, neu_c, neg_c)
            x["pos"], x["neu"], x["neg"] = shares["pos"], shares["neu"], shares["neg"]
            x["pos_count"], x["neu_count"], x["neg_count"] = pos_c, neu_c, neg_c
            t_aspects_xlm.append(x)
        t["aspects_by_model"] = {
            "logreg_vader": t_aspects,
            "xlm_roberta": t_aspects_xlm,
        }

        # opinion pairs + phrases
        pairs = []
        for (a, word), info in pt["pairs"].items():
            pairs.append({
                "aspect": a,
                "opinion": word,
                "polarity": round(info["pol_sum"] / info["count"], 2),
                "count": info["count"],
                "sentence": info["sentence"],
            })
        pairs.sort(key=lambda p: (-p["count"], -abs(p["polarity"]), p["aspect"], p["opinion"]))
        full_pairs[tid] = pairs
        t["opinion_pairs"] = [
            {"aspect": p["aspect"], "opinion": p["opinion"], "polarity": p["polarity"], "count": p["count"]}
            for p in pairs[:8]
        ]
        phrase_seen = set()
        phrases = []
        for p in pairs:
            term = f"{p['opinion']} {p['aspect']}"
            if term in phrase_seen:
                continue
            phrase_seen.add(term)
            phrases.append({"term": term, "polarity": p["polarity"]})
            if len(phrases) >= 8:
                break
        t["phrases"] = phrases

        # themes (top 4, normalised)
        r = rng_for("themes", tid)
        aff = CLUSTER_THEME_AFFINITY[t["cluster_id"]]
        raw = [(THEMES[k]["label"], aff[k] + r.random() * 0.35) for k in range(len(THEMES))]
        raw.sort(key=lambda kv: -kv[1])
        top4 = normalise_weights(raw[:4])
        top4.sort(key=lambda kv: -kv[1])
        t["themes"] = [{"label": lbl, "weight": w} for lbl, w in top4]
        # Per-model theme rows for the title-page theme tabs. Only the NMF
        # series feeds the legacy top-level themes aggregate.
        themes_by_model = {"nmf": t["themes"]}
        for mid, shift in (("top2vec", 1), ("xlm_roberta", 2)):
            rm = rng_for("themes-" + mid, tid)
            mraw = [
                (THEMES[k]["label"], aff[(k - shift) % len(THEMES)] + rm.random() * 0.35)
                for k in range(len(THEMES))
            ]
            mraw.sort(key=lambda kv: -kv[1])
            mtop = normalise_weights(mraw[:4])
            mtop.sort(key=lambda kv: -kv[1])
            themes_by_model[mid] = [{"label": lbl, "weight": w} for lbl, w in mtop]
        if t["review_count"] < 10:
            t["themes"] = []
            themes_by_model = {"nmf": [], "top2vec": [], "xlm_roberta": []}
        t["themes_by_model"] = themes_by_model

        # audience mix from reviewer segments
        seg_counts = pt["seg_counts"]
        total_rev = sum(seg_counts.values()) or 1
        mix = []
        for seg in SEGMENTS:
            c = seg_counts.get(seg["id"], 0)
            if c > 0:
                mix.append([seg["id"], round(c / total_rev, 3)])
        diff = round(1.0 - sum(s for _, s in mix), 3)
        if diff:
            j = max(range(len(mix)), key=lambda k: mix[k][1])
            mix[j][1] = round(mix[j][1] + diff, 3)
        mix.sort(key=lambda x: -x[1])
        t["audience_mix"] = [{"segment_id": sid, "share": share} for sid, share in mix]
        t["segment_id"] = mix[0][0]

        # quotes: 3 best reviews
        best = sorted(t_reviews, key=lambda rv: (-rv["rating"], -len(rv["body"]), rv["id"]))[:3]
        t["quotes"] = [
            {"text": rv["body"], "rating": rv["rating"], "source": rv["source"], "author": rv["author"]}
            for rv in best
        ]

        # ngrams
        r = rng_for("ngrams", tid)
        name_tokens = [w.lower() for w in t["title"].replace("-", " ").split() if len(w) > 2]
        candidates = ASPECT_KEYS + [p["opinion"] for p in pairs[:5]] + name_tokens[:2]
        seen = set()
        unigrams = []
        for term in candidates:
            if term in seen:
                continue
            seen.add(term)
            cnt = 4 + int(r.random() * 22) + (6 if term in name_tokens else 0)
            unigrams.append({"term": term, "count": cnt, "tfidf": round(0.22 + r.random() * 0.68, 2), "log_odds": round(0.2 + r.random() * 2.4, 2)})
        unigrams.sort(key=lambda x: (-x["count"], x["term"]))
        unigrams = unigrams[:10]
        bigrams = []
        for p in pairs[:6]:
            bigrams.append({"term": f"{p['opinion']} {p['aspect']}", "count": 2 + int(r.random() * 8) + p["count"] * 2, "tfidf": round(0.25 + r.random() * 0.6, 2), "log_odds": round(0.2 + r.random() * 2.0, 2)})
        for k in range(max(0, 6 - len(bigrams))):
            left = name_tokens[k % len(name_tokens)] if name_tokens else "title"
            bigrams.append({"term": f"{left} story" if k % 2 == 0 else f"watch {left}", "count": 2 + int(r.random() * 6), "tfidf": round(0.2 + r.random() * 0.5, 2), "log_odds": round(0.15 + r.random() * 1.4, 2)})
        bigrams = bigrams[:6]
        first_tok = name_tokens[0] if name_tokens else "title"
        last_tok = name_tokens[-1] if name_tokens else "title"
        trigram_bank = [
            "one of the best", "worth every minute", "could have been better",
            "a must watch", "kept me hooked", "waste of time",
            f"{first_tok} is a triumph", f"{last_tok} at its best",
        ]
        r.shuffle(trigram_bank)
        trigrams = []
        for term in trigram_bank[:5]:
            trigrams.append({"term": term, "count": 2 + int(r.random() * 5), "tfidf": round(0.2 + r.random() * 0.5, 2), "log_odds": round(0.15 + r.random() * 1.4, 2)})
        t["ngrams"] = {"1": unigrams, "2": bigrams, "3": trigrams}

    # ---- similarity matrix + coords + clusters + similar_to -------------
    n = len(titles)
    ids = [t["id"] for t in titles]
    cluster_of = {t["id"]: t["cluster_id"] for t in titles}
    matrix = [[1.0] * n for _ in range(n)]
    for a in range(n):
        for b in range(a + 1, n):
            ra = rng_for("sim", ids[a], ids[b])
            if cluster_of[ids[a]] == cluster_of[ids[b]]:
                v = 0.56 + ra.random() * 0.28
            else:
                v = 0.06 + ra.random() * 0.26
            v = round(v, 3)
            matrix[a][b] = matrix[b][a] = v

    hex_angles = [math.radians(a) for a in (210, 270, 330, 30, 90, 150)]
    coords = []
    for t in titles:
        cid = t["cluster_id"]
        members = [x["id"] for x in titles if x["cluster_id"] == cid]
        k = members.index(t["id"])
        cx, cy = 2.35 * math.cos(hex_angles[cid]), 2.35 * math.sin(hex_angles[cid])
        ang = k * 2.39996 + cid * 0.7
        rad = 0.28 + 0.07 * k
        coords.append({"id": t["id"], "x": round(cx + rad * math.cos(ang), 3), "y": round(cy + rad * math.sin(ang), 3), "cluster": cid})

    clusters = [
        {"id": c["id"], "label": c["label"], "color_var": c["color_var"],
         "members": [t["id"] for t in titles if t["cluster_id"] == c["id"]]}
        for c in CLUSTERS
    ]

    for i, t in enumerate(titles):
        row = matrix[i]
        ranked = sorted(({"id": ids[j], "score": row[j]} for j in range(n) if j != i), key=lambda x: (-x["score"], x["id"]))
        t["similar_to"] = ranked[:5]

    # ---- global aspects + global opinions -------------------------------
    global_aspects = []
    for idx, a in enumerate(ASPECT_KEYS):
        rows = [t["aspects"][idx] for t in titles]
        mentions = sum(x["mentions"] for x in rows)
        pol_sum = sum(x["sentiment"] * x["mentions"] for x in rows if x["mentions"])
        pos_c = sum(x["pos_count"] for x in rows)
        neu_c = sum(x["neu_count"] for x in rows)
        neg_c = sum(x["neg_count"] for x in rows)
        shares = polarity_shares(pos_c, neu_c, neg_c)
        op_agg = defaultdict(lambda: {"count": 0, "pol_sum": 0.0})
        for t in titles:
            for p in full_pairs[t["id"]]:
                if p["aspect"] == a:
                    op_agg[p["opinion"]]["count"] += p["count"]
                    op_agg[p["opinion"]]["pol_sum"] += p["polarity"] * p["count"]
        top_ops = sorted(
            ({"term": k, "count": v["count"], "polarity": round(v["pol_sum"] / v["count"], 2)} for k, v in op_agg.items()),
            key=lambda x: (-x["count"], x["term"]),
        )[:5]
        per_model = {}
        for mid in ("logreg_vader", "xlm_roberta"):
            m_rows = [t["aspects_by_model"][mid][idx] for t in titles]
            m_mentions = sum(x["mentions"] for x in m_rows)
            m_pol_sum = sum(x["sentiment"] * x["mentions"] for x in m_rows if x["mentions"])
            m_pos_c = sum(x["pos_count"] for x in m_rows)
            m_neu_c = sum(x["neu_count"] for x in m_rows)
            m_neg_c = sum(x["neg_count"] for x in m_rows)
            m_shares = polarity_shares(m_pos_c, m_neu_c, m_neg_c)
            per_model[mid] = {
                "mentions": m_mentions,
                "sentiment": round(m_pol_sum / m_mentions, 2) if m_mentions else 0.0,
                "pos": m_shares["pos"],
                "neu": m_shares["neu"],
                "neg": m_shares["neg"],
                "pos_count": m_pos_c,
                "neu_count": m_neu_c,
                "neg_count": m_neg_c,
            }
        global_aspects.append({
            "id": idx + 1,
            "canonical": a,
            "aliases": ASPECT_ALIASES[a],
            "mentions": mentions,
            "sentiment": round(pol_sum / mentions, 2) if mentions else 0.0,
            "pos": shares["pos"],
            "neu": shares["neu"],
            "neg": shares["neg"],
            "pos_count": pos_c,
            "neu_count": neu_c,
            "neg_count": neg_c,
            "top_opinions": top_ops,
            "models": per_model,
        })

    op_agg = {}
    for t in titles:
        for p in full_pairs[t["id"]]:
            key = (p["aspect"], p["opinion"])
            agg = op_agg.setdefault(key, {"count": 0, "pol_sum": 0.0, "example": p["sentence"]})
            agg["count"] += p["count"]
            agg["pol_sum"] += p["polarity"] * p["count"]
    global_opinions = [
        {"aspect": a, "opinion": o, "polarity": round(v["pol_sum"] / v["count"], 2), "count": v["count"], "example": v["example"]}
        for (a, o), v in sorted(op_agg.items(), key=lambda kv: (-kv[1]["count"], kv[0]))
    ]

    # ---- segments --------------------------------------------------------
    segments = []
    for seg in SEGMENTS:
        size = sum(1 for rv in REVIEWERS if rv["segment_id"] == seg["id"])
        member_scores = []
        for t in titles:
            share = next((m["share"] for m in t["audience_mix"] if m["segment_id"] == seg["id"]), 0.0)
            if share > 0:
                member_scores.append((t["id"], share))
        member_scores.sort(key=lambda x: (-x[1], x[0]))
        members = [tid for tid, share in member_scores if share >= 0.12][:10]
        if not members:
            members = [tid for tid, _ in member_scores[:5]]
        segments.append({
            "id": seg["id"], "label": seg["label"], "description": seg["description"],
            "size": size, "top_terms": list(seg["top_terms"]), "members": members,
        })

    # ---- themes ----------------------------------------------------------
    themes = []
    for th in THEMES:
        tw = [(t["themes"]) for t in titles]
        tot = 0.0
        cnt = 0
        for t_themes in tw:
            for x in t_themes:
                if x["label"] == th["label"]:
                    tot += x["weight"]
                    cnt += 1
        themes.append({
            "id": th["id"], "label": th["label"], "top_terms": list(th["top_terms"]),
            "coherence": th["coherence"], "weight": round(tot / cnt, 3) if cnt else 0.0,
            "title_count": cnt,
        })

    # ---- corpus stats ----------------------------------------------------
    sources = Counter(rv["source"] for rv in reviews)
    langs = Counter(rv["lang"] for rv in reviews)
    dates = sorted(rv["date"] for rv in reviews)
    corpus_stats = {
        "titles": len(titles),
        "movies": sum(1 for t in titles if t["type"] == "movie"),
        "shows": sum(1 for t in titles if t["type"] == "show"),
        "reviews": len(reviews),
        "reviewers": len({rv["author"] for rv in reviews}),
        "sources": {"imdb": sources.get("imdb", 0), "letterboxd": sources.get("letterboxd", 0)},
        "languages": {k: langs.get(k, 0) for k in ("en", "ur-roman", "mixed", "ur-arabic")},
        "date_min": dates[0],
        "date_max": dates[-1],
        "avg_rating": round(sum(rv["rating"] for rv in reviews) / len(reviews), 2),
    }

    # ---- eval ------------------------------------------------------------
    pair_rank1 = []
    for a_cluster in (0, 1):
        members = [t for t in titles if t["cluster_id"] == a_cluster]
        a, b = members[0], members[1]
        sim_to_b = {s["id"]: k + 1 for k, s in enumerate(a["similar_to"])}
        pair_rank1.append({"a": a["id"], "b": b["id"], "rank": sim_to_b.get(b["id"], 99)})
    ev = {
        "absa": {
            "labels": 300,
            "split": {"train": 240, "test": 60},
            "baseline": {
                "accuracy": 0.71, "macro_f1": 0.66,
                "per_class": {
                    "negative": {"precision": 0.68, "recall": 0.61, "f1": 0.64, "support": 22},
                    "neutral": {"precision": 0.62, "recall": 0.70, "f1": 0.66, "support": 12},
                    "positive": {"precision": 0.76, "recall": 0.73, "f1": 0.74, "support": 26},
                },
            },
            "classifier": {
                "accuracy": 0.84, "macro_f1": 0.81,
                "per_class": {
                    "negative": {"precision": 0.82, "recall": 0.77, "f1": 0.79, "support": 22},
                    "neutral": {"precision": 0.75, "recall": 0.83, "f1": 0.79, "support": 12},
                    "positive": {"precision": 0.89, "recall": 0.88, "f1": 0.88, "support": 26},
                },
            },
        },
        "aspect_extraction": {"precision": 0.82, "recall": 0.76, "f1": 0.79, "labeled_spans": 300},
        "segments": {
            "silhouette": 0.46, "k": 5,
            "sizes": [s["size"] for s in segments],
            "k_curve": [
                {"k": 2, "silhouette": 0.33}, {"k": 3, "silhouette": 0.39},
                {"k": 4, "silhouette": 0.43}, {"k": 5, "silhouette": 0.46},
                {"k": 6, "silhouette": 0.42}, {"k": 7, "silhouette": 0.37},
            ],
        },
        "themes": {"k": len(themes), "coherence": 0.71, "method": "NMF (word 1-2, TF-IDF)"},
        "similarity": {"method": "tfidf-cosine", "known_pairs_in_top3": pair_rank1},
    }

    # ---- slide stats -----------------------------------------------------
    top_pair = None
    for a in range(n):
        for b in range(a + 1, n):
            if top_pair is None or matrix[a][b] > top_pair[2]:
                top_pair = (titles[a]["title"], titles[b]["title"], matrix[a][b])
    slide_stats = {
        "mock": True,
        "generated_at": GENERATED_AT,
        "dataset": {
            **corpus_stats,
            "title_list": [{"id": t["id"], "title": t["title"], "type": t["type"], "year": t["year"]} for t in titles],
        },
        "results": {
            "absa": {"baseline_accuracy": 0.71, "classifier_accuracy": 0.84, "classifier_macro_f1": 0.81},
            "aspect_extraction": {"precision": 0.82, "recall": 0.76, "f1": 0.79},
            "segments": {"k": 5, "silhouette": 0.46, "labels": [s["label"] for s in segments]},
            "themes": {"k": len(themes), "coherence": 0.71, "labels": [th["label"] for th in themes]},
            "similarity": {"method": "tfidf-cosine", "top_pair": [top_pair[0], top_pair[1], top_pair[2]]},
            "top_aspects": [
                {"aspect": a["canonical"], "mentions": a["mentions"], "sentiment": a["sentiment"]}
                for a in sorted(global_aspects, key=lambda x: (-x["mentions"], x["canonical"]))[:5]
            ],
            "top_themes": [th["label"] for th in themes],
        },
        "screenshots": [
            "index.html", "title.html?id=" + titles[0]["id"],
        ],
    }

    meta = {
        "generated_at": GENERATED_AT,
        "schema_version": "1.7",
        "mock": True,
        "run_ids": {"preprocess": 1, "ngrams": 2, "aspects": 3, "absa": 4, "opinions": 5, "segments": 6, "themes": 7, "similarity": 8},
    }

    return {
        "meta": meta,
        "corpus_stats": corpus_stats,
        "titles": titles,
        "aspects": global_aspects,
        "aspect_models": {
            "logreg_vader": {
                "id": "logreg_vader",
                "label": "VADER + LogR",
                "method": "logreg+vader",
                "description": "TF-IDF LogisticRegression blended with VADER compound (mock fixture).",
            },
            "xlm_roberta": {
                "id": "xlm_roberta",
                "label": "XLM-RoBERTa",
                "method": "xlm_roberta",
                "description": "Multilingual XLM-RoBERTa sentiment model, P(positive) − P(negative) (mock fixture).",
            },
        },
        "opinions": global_opinions,
        "theme_models": {
            "nmf": {
                "id": "nmf",
                "label": "NMF",
                "method": "tfidf+nmf",
                "description": "Per-title NMF over TF-IDF terms (mock fixture).",
                "min_reviews": 10,
                "n_titles": sum(1 for t in titles if t["themes_by_model"]["nmf"]),
            },
            "top2vec": {
                "id": "top2vec",
                "label": "Top2Vec",
                "method": "top2vec+xlm-roberta",
                "description": "Per-title Top2Vec over XLM-RoBERTa embeddings (mock fixture).",
                "min_reviews": 10,
                "n_titles": sum(1 for t in titles if t["themes_by_model"]["top2vec"]),
            },
            "xlm_roberta": {
                "id": "xlm_roberta",
                "label": "XLM-RoBERTa",
                "method": "bertopic+xlm-roberta",
                "description": "Per-title BERTopic clustering over XLM-RoBERTa embeddings (mock fixture).",
                "min_reviews": 10,
                "n_titles": sum(1 for t in titles if t["themes_by_model"]["xlm_roberta"]),
            },
        },
        "aspect_evidence": evidence,
        "segments": segments,
        "themes": themes,
        "similarity": {"method": "cosine over TF-IDF review profiles (mock fixture)", "labels": ids, "matrix": matrix, "coords": coords, "clusters": clusters},
        "reviews": reviews,
        "eval": ev,
        "slide_stats": slide_stats,
    }


def main() -> int:
    payload = assemble()
    text = (
        "// web/mock/data.mock.js — GENERATED by web/mock/generate_mock.py; do not edit by hand.\n"
        "// MOCK FIXTURE: 34 Pakistani titles, 6 clusters, 5 segments, invented reviews.\n"
        "// Shape matches the window.SITE_DATA contract in docs/PLAN.md §3.3.\n"
        "// Copy to web/data.js with: python build_site.py --mock\n"
        "window.SITE_DATA = " + json.dumps(payload, ensure_ascii=False, separators=(",", ":")) + ";\n"
    )
    OUT.write_text(text, encoding="utf-8")
    cs = payload["corpus_stats"]
    print(f"Wrote {OUT} ({OUT.stat().st_size:,} bytes) | titles={cs['titles']} clusters={len(payload['similarity']['clusters'])} "
          f"segments={len(payload['segments'])} reviews={cs['reviews']} reviewers={cs['reviewers']} "
          f"evidence={len(payload['aspect_evidence'])} opinions={len(payload['opinions'])}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
