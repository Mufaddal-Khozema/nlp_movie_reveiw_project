import re
import sqlite3
from collections import Counter
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
import nltk
from nltk.corpus import stopwords

conn = sqlite3.connect("data/reviews.db")
rows = conn.execute("SELECT body FROM reviews WHERE body IS NOT NULL").fetchall()
conn.close()

analyzer = SentimentIntensityAnalyzer()
lexicon = analyzer.lexicon

word_counts = Counter()
for (sentence,) in rows:
    tokens = re.findall(r"\b[\w']+\b", str(sentence).lower())
    word_counts.update(tokens)

words = set(word_counts.keys())
known_words = words.intersection(lexicon.keys())
unknown_words = words.difference(lexicon.keys())

print("Total unique words:", len(words))
print("Words in VADER:", len(known_words))
print("Words not in VADER:", len(unknown_words), list(unknown_words)[:100])

missing_words = {
    word: count
    for word, count in word_counts.items()
    if word not in lexicon
}

top_missing = sorted(
    missing_words.items(),
    key=lambda x: x[1],
    reverse=True,
)

nltk.download("stopwords")

stop_words = set(stopwords.words("english"))

# All meaningful words, including words VADER recognizes
meaningful_tokens = {
    word: count
    for word, count in word_counts.items()
    if word not in stop_words
    and word.isalpha()
}

# Total meaningful word occurrences
total_meaningful = sum(meaningful_tokens.values())

# Meaningful words recognized by VADER
matched_meaningful = {
    word: count
    for word, count in meaningful_tokens.items()
    if word in lexicon
}

# Total recognized occurrences
matched_count = sum(matched_meaningful.values())

# Frequency-weighted coverage
meaningful_coverage = (
    matched_count / total_meaningful * 100
    if total_meaningful else 0
)

print("\nMeaningful vocabulary analysis:")
print("Unique meaningful words:", len(meaningful_tokens))
print("Unique meaningful words in VADER:", len(matched_meaningful))
print("Total meaningful occurrences:", total_meaningful)
print("Matched meaningful occurrences:", matched_count)
print(f"Meaningful token coverage: {meaningful_coverage:.2f}%")

# Top 50 most frequent meaningful words
print("\nTop 50 meaningful words:")
for word, count in sorted(
    meaningful_tokens.items(),
    key=lambda x: x[1],
    reverse=True
)[:50]:
    print(word, count, "VADER:", word in lexicon)
