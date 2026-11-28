"""Units sent to the LLM: each sentence of the suspicious document, paired with the source window
(best sentence and its neighbours) that contains the largest share of its words."""
from collections import defaultdict

from .text import SENTENCE, word_spans, content_words


def suspicious_units(text, min_words=4, max_words=45, piece=30):
    """Sentences of the suspicious document. Sentences longer than max_words (shuffled text often
    lost its punctuation) are cut into pieces of 30 words. Returns (start, end, set of words)."""
    out = []
    for m in SENTENCE.finditer(text):
        ws = content_words(word_spans(m.group(0)))
        if len(ws) < min_words:
            continue
        off = m.start()
        if len(ws) <= max_words:
            out.append((off + ws[0][1], off + ws[-1][2], {w for w, _, _ in ws}))
        else:
            for i in range(0, len(ws), piece):
                p = ws[i:i + piece]
                if len(p) >= min_words:
                    out.append((off + p[0][1], off + p[-1][2], {w for w, _, _ in p}))
    return out


def source_sentences(text):
    out = []
    for m in SENTENCE.finditer(text):
        ws = content_words(word_spans(m.group(0)))
        if ws:
            off = m.start()
            out.append((off + ws[0][1], off + ws[-1][2], {w for w, _, _ in ws}))
    return out


def units_for_pair(stext, rtext, min_containment=0.3, win=1):
    """One unit per suspicious sentence whose best source window (sentence +- win neighbours) holds at
    least min_containment of its words. 'lex' is that share; the reported source span keeps only the
    window sentences that share at least two words with the unit.

    Note: when two windows tie, the first one met wins, and the order in which candidates are met
    depends on Python's string hashing. Two runs can therefore pick a different window for a few
    units (about 0.6% in our runs). The units actually scored are saved next to each score file."""
    U, S = suspicious_units(stext), source_sentences(rtext)
    if not U or not S:
        return []
    inv = defaultdict(set)
    for j, (_, _, ws) in enumerate(S):
        for w in ws:
            inv[w].add(j)
    out = []
    for a, b, ws in U:
        best, bj = 0.0, None
        for j in {j for w in ws for j in inv.get(w, ())}:
            window = set().union(*(S[k][2] for k in range(max(0, j - win), min(len(S), j + win + 1))))
            c = len(ws & window) / len(ws)
            if c > best:
                best, bj = c, j
        if bj is None or best < min_containment:
            continue
        rng = range(max(0, bj - win), min(len(S), bj + win + 1))
        shared = {k: len(ws & S[k][2]) for k in rng}
        top = max(shared.values())
        ks = [k for k in rng if shared[k] >= max(2, 0.5 * top)] or [bj]
        w0, w1 = S[max(0, bj - win)][0], S[min(len(S), bj + win + 1) - 1][1]
        out.append(dict(so=a, s1=b, ro=S[min(ks)][0], r1=S[max(ks)][1], lex=best,
                        a_text=stext[a:b], b_text=rtext[w0:w1]))
    return out


def to_detections(units, keep, max_gap=300, min_len=60):
    """Accepted units of one pair merged into passages (so, sl, ro, rl)."""
    out = []
    for a, b, c, d in sorted((u["so"], u["s1"], u["ro"], u["r1"]) for u, k in zip(units, keep) if k):
        # merge when close in the suspicious document and near or overlapping in the source
        if out and a - out[-1][1] <= max_gap and max(c - out[-1][3], out[-1][2] - d, 0) <= 4 * max_gap:
            o = out[-1]
            o[1] = max(o[1], b)
            o[2] = min(o[2], c)
            o[3] = max(o[3], d)
        else:
            out.append([a, b, c, d])
    return [dict(so=a, sl=b - a, ro=c, rl=d - c) for a, b, c, d in out if b - a >= min_len]
