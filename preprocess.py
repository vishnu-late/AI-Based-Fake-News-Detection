"""
preprocess.py
-------------
Text pre-processing for the Fake News Detection project.

The SAME function (preprocess_text) is used for:
  * the training data in train_model.py, and
  * the news text typed by the user in app.py,
so that the model always sees text prepared in exactly the same way.

Steps (as described in the seminar report, Section 3.3 - 3.6):
  0. Handle missing / empty text
  1. Remove source artefacts and noise (URLs, HTML, @handles, special characters, digits)
  2. Convert text to lowercase
  3. Tokenization (NLTK word_tokenize)
  4. Stop-word removal (NLTK English list, keeping negation words)
  5. Stemming (NLTK Porter stemmer)
"""

import re
import string
from functools import lru_cache

import nltk
from nltk.stem import PorterStemmer

# ----------------------------------------------------------------------------
# NLTK resources
# ----------------------------------------------------------------------------
_RESOURCES = {
    "stopwords": "corpora/stopwords",
    "punkt_tab": "tokenizers/punkt_tab",
}
_USE_NLTK_TOKENIZER = True
_STOP_WORDS = None


def ensure_nltk_resources(verbose=True):
    """Make sure the NLTK data we need is available.

    Tries to download missing packages. If a download is impossible
    (for example, no internet), the code falls back to a simple regular
    expression tokenizer and scikit-learn's built-in English stop-word list,
    so the project still runs.
    """
    global _USE_NLTK_TOKENIZER
    for package, path in _RESOURCES.items():
        try:
            nltk.data.find(path)
        except LookupError:
            if verbose:
                print(f"[preprocess] NLTK package '{package}' not found - trying to download it ...")
            try:
                ok = nltk.download(package, quiet=True)
            except Exception:  # network or permission problem
                ok = False
            if not ok:
                if verbose:
                    print(f"[preprocess] WARNING: could not download '{package}'. "
                          "A built-in fallback will be used instead.")
                if package == "punkt_tab":
                    _USE_NLTK_TOKENIZER = False


# Negation words change the meaning of a sentence, so we keep them
# even though they appear in the standard stop-word list.
NEGATIONS = {"no", "not", "nor", "never", "against", "don't", "doesn't", "didn't",
             "isn't", "wasn't", "aren't", "weren't", "won't", "can't", "couldn't",
             "shouldn't", "wouldn't", "hasn't", "haven't", "hadn't"}


def get_stop_words():
    """Return the stop-word set (NLTK English list minus negation words)."""
    global _STOP_WORDS
    if _STOP_WORDS is None:
        try:
            from nltk.corpus import stopwords
            words = set(stopwords.words("english"))
        except LookupError:
            from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS
            words = set(ENGLISH_STOP_WORDS)
        _STOP_WORDS = {w for w in words if w not in NEGATIONS and "'" not in w}
    return _STOP_WORDS


_stemmer = PorterStemmer()


@lru_cache(maxsize=200_000)
def _stem(word):
    return _stemmer.stem(word)


# ----------------------------------------------------------------------------
# Regular expressions used for cleaning
# ----------------------------------------------------------------------------
# ISOT "real" articles start with a dateline such as "WASHINGTON (Reuters) - ".
# Fake articles often end with "Featured image via ..." or contain Twitter links.
# These are SOURCE artefacts, not signs of truth or falsehood. If we leave them
# in, the model simply learns "contains the word Reuters => real", which gives
# unrealistically high scores. We remove them before training (and for user input).
_RE_DATELINE = re.compile(r"^.{0,120}?\(reuters\)\s*[-–—]\s*", re.IGNORECASE)
_RE_SOURCE_WORDS = re.compile(r"\b(reuters|21st century wire|getty images?|ap photo)\b", re.IGNORECASE)
_RE_FEATURED = re.compile(r"(featured|photo|image)\s+(image\s+)?(via|by|credit)[^.\n]*", re.IGNORECASE)
_RE_URL = re.compile(r"(https?://\S+|www\.\S+|pic\.twitter\.com/\S+|\S+\.com/\S*)", re.IGNORECASE)
_RE_HTML = re.compile(r"<[^>]+>")
_RE_HANDLE = re.compile(r"@\w+")
_RE_NON_LETTER = re.compile(r"[^a-z\s]")
_RE_SPACES = re.compile(r"\s+")


def remove_source_artifacts(text):
    """Remove publisher datelines, agency names, image credits and links."""
    text = _RE_DATELINE.sub(" ", text)
    text = _RE_URL.sub(" ", text)
    text = _RE_FEATURED.sub(" ", text)
    text = _RE_SOURCE_WORDS.sub(" ", text)
    text = _RE_HANDLE.sub(" ", text)
    return text


def clean_text(text):
    """Steps 0-2: handle empty text, remove noise, lower-case."""
    if text is None:
        return ""
    text = str(text)
    if text.strip() == "" or text.strip().lower() == "nan":
        return ""
    text = _RE_HTML.sub(" ", text)
    text = remove_source_artifacts(text)
    text = text.lower()
    text = text.replace("’", "'")
    text = _RE_NON_LETTER.sub(" ", text)  # removes punctuation, digits and special characters
    return _RE_SPACES.sub(" ", text).strip()


def tokenize(text):
    """Step 3: split cleaned text into word tokens."""
    if _USE_NLTK_TOKENIZER:
        try:
            return nltk.word_tokenize(text)
        except LookupError:
            pass
    return text.split()


def preprocess_text(text):
    """Full pipeline. Returns a single string of space-separated stemmed tokens.

    Example:
        >>> preprocess_text("BREAKING!!! Doctors SHOCKED by miracle cure http://x.com")
        'break doctor shock miracl cure'
    """
    cleaned = clean_text(text)
    if not cleaned:
        return ""
    stop_words = get_stop_words()
    tokens = [t for t in tokenize(cleaned)
              if t not in string.punctuation and len(t) > 1 and t not in stop_words]
    return " ".join(_stem(t) for t in tokens)


if __name__ == "__main__":
    ensure_nltk_resources()
    demo = ("WASHINGTON (Reuters) - BREAKING!!! Doctors are SHOCKED as a miracle cure "
            "is hidden by the Government, share now http://bit.ly/x @someone")
    print("Original    :", demo)
    print("Cleaned     :", clean_text(demo))
    print("Tokens      :", tokenize(clean_text(demo)))
    print("Pre-processed:", preprocess_text(demo))
