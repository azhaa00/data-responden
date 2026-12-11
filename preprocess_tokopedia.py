"""Portable text preprocessing for the respondent-facing recommendation app."""

import json
import re
from functools import lru_cache
from pathlib import Path

from Sastrawi.StopWordRemover.StopWordRemoverFactory import StopWordRemoverFactory
from Sastrawi.Stemmer.StemmerFactory import StemmerFactory


STOPWORDS = set(StopWordRemoverFactory().get_stop_words())
STEMMER = StemmerFactory().create_stemmer()
CACHE_PATH = Path(__file__).resolve().parent / "stem_cache.json"


def case_folding(text):
    return text.lower() if isinstance(text, str) else ""


def remove_special_char(text):
    text = re.sub(r"[^a-zA-Z0-9\s]", " ", str(text))
    return re.sub(r"\s+", " ", text).strip()


def tokenize(text):
    return text.split() if text else []


def stopword_removal(tokens):
    return [word for word in tokens if word not in STOPWORDS]


@lru_cache(maxsize=100_000)
def _stem_word(word):
    return STEMMER.stem(word)


def stemming(tokens, cache=None):
    if cache is None:
        return [_stem_word(word) for word in tokens]
    output = []
    for word in tokens:
        if word not in cache:
            cache[word] = _stem_word(word)
        output.append(cache[word])
    return output


def load_stem_cache():
    if not CACHE_PATH.exists():
        return {}
    with CACHE_PATH.open(encoding="utf-8") as cache_file:
        return json.load(cache_file)


def preprocess_text(text):
    text = case_folding(text)
    text = remove_special_char(text)
    tokens = stopword_removal(tokenize(text))
    return " ".join(stemming(tokens))
