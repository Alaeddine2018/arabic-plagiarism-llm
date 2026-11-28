import re

_DIACRITICS = re.compile("[ً-ْـ]")

STOPWORDS = set(
    "من الى إلى في على عن ان أن إن او أو ما لا لم لن هذا هذه ذلك تلك التي الذي ثم قد كان كانت مع بين كل بعد قبل "
    "حتى اذا إذا هو هي هم نحن كما لكن بل حيث عند منذ اي أي غير بعض و ف ب ل".split())

# sentence-like units: up to and including . ! ? ؟ or a line break
SENTENCE = re.compile(r"[^.!?؟\n]+[.!?؟]?")


def normalize(word):
    w = _DIACRITICS.sub("", word)
    w = re.sub("[إأآٱ]", "ا", w)
    return w.replace("ة", "ه").replace("ى", "ي")


def word_spans(text):
    """(normalized word, start, end) for every word of the text."""
    return [(normalize(m.group(0)), m.start(), m.end()) for m in re.finditer(r"\w+", text)]


def light_stem(w):
    for p in ("وال", "بال", "كال", "فال", "لل", "ال"):
        if w.startswith(p) and len(w) - len(p) >= 3:
            w = w[len(p):]
            break
    for s in ("ها", "ان", "ات", "ون", "ين", "يه", "ه", "ي"):
        if w.endswith(s) and len(w) - len(s) >= 3:
            w = w[:-len(s)]
            break
    return w


def content_words(spans):
    """Stemmed words without stopwords and one-letter words, keeping their offsets."""
    return [(light_stem(w), a, b) for w, a, b in spans if w not in STOPWORDS and len(w) > 1]


def sentences(text, min_words=4):
    """(start, end, set of stemmed content words) of each sentence with at least min_words of them."""
    out = []
    for m in SENTENCE.finditer(text):
        ws = {w for w, _, _ in content_words(word_spans(m.group(0)))}
        if len(ws) >= min_words:
            start = m.start() + (len(m.group(0)) - len(m.group(0).lstrip()))
            out.append((start, m.end(), ws))
    return out


def shingles(text, k=8):
    w = [x for x, _, _ in word_spans(text)]
    return {" ".join(w[i:i + k]) for i in range(0, max(0, len(w) - k + 1))}
