"""Classical text alignment baselines: shared n-grams, sentence overlap and sentence embeddings."""
from collections import Counter, defaultdict

from .text import word_spans, content_words, sentences


def align_ngrams(stext, rtext, n=3, max_gap=250, min_seeds=3, min_len=80):
    """Seeds are shared n-grams of stemmed content words. Seeds closer than max_gap characters in
    both documents are merged; passages with at least min_seeds seeds and min_len characters are kept."""
    S = content_words(word_spans(stext))
    R = content_words(word_spans(rtext))
    if len(S) < n or len(R) < n:
        return []
    rpos = defaultdict(list)
    for i in range(len(R) - n + 1):
        rpos[tuple(w for w, _, _ in R[i:i + n])].append(i)
    seeds = []
    for i in range(len(S) - n + 1):
        for j in rpos.get(tuple(w for w, _, _ in S[i:i + n]), ())[:5]:
            seeds.append((S[i][1], S[i + n - 1][2], R[j][1], R[j + n - 1][2]))
    if not seeds:
        return []
    clusters = []
    for s in sorted(seeds):
        for c in clusters:
            if s[0] - c[1] <= max_gap and s[2] - c[3] <= max_gap and c[2] - s[3] <= max_gap:
                c[0], c[1] = min(c[0], s[0]), max(c[1], s[1])
                c[2], c[3] = min(c[2], s[2]), max(c[3], s[3])
                c[4] += 1
                break
        else:
            clusters.append([s[0], s[1], s[2], s[3], 1])
    return [dict(so=a, sl=b - a, ro=c, rl=d - c) for a, b, c, d, k in clusters
            if k >= min_seeds and b - a >= min_len and d - c >= min_len]


def merge_matches(matches, max_gap=300):
    """Sentence matches (s0, s1, r0, r1) merged into passages when close in both documents."""
    out = []
    for m in sorted(matches):
        if out and m[0] - out[-1][1] <= max_gap and -max_gap <= m[2] - out[-1][3] <= max_gap * 4 and \
                m[2] >= out[-1][2] - max_gap * 4:
            o = out[-1]
            o[1] = max(o[1], m[1])
            o[2] = min(o[2], m[2])
            o[3] = max(o[3], m[3])
        else:
            out.append(list(m))
    return out


def align_sentences(stext, rtext, theta=0.5, max_gap=300, min_len=60):
    """Each suspicious sentence goes to the source sentence with the highest Jaccard similarity of
    content words (a bag of words, so word shuffling does not hurt); matches >= theta are merged."""
    S, R = sentences(stext), sentences(rtext)
    if not S or not R:
        return []
    inv = defaultdict(set)
    for j, (_, _, ws) in enumerate(R):
        for w in ws:
            inv[w].add(j)
    matches = []
    for a, b, ws in S:
        best, bj = 0, None
        for j, inter in Counter(j for w in ws for j in inv.get(w, ())).items():
            jac = inter / len(ws | R[j][2])
            if jac > best:
                best, bj = jac, j
        if bj is not None and best >= theta:
            matches.append((a, b, R[bj][0], R[bj][1]))
    return [dict(so=a, sl=b - a, ro=c, rl=d - c) for a, b, c, d in merge_matches(matches, max_gap) if b - a >= min_len]


class EmbeddingAligner:
    """Same as align_sentences, with the cosine of e5 sentence embeddings instead of word overlap."""

    def __init__(self, encoder):
        self.enc = encoder
        self.cache = {}

    def _sentences(self, key, text):
        if key not in self.cache:
            spans = [(a, b) for a, b, _ in sentences(text, min_words=3)]
            emb = self.enc.encode([text[a:b] for a, b in spans], "query: ", max_len=128) if spans else None
            self.cache[key] = (spans, emb)
        return self.cache[key]

    def align(self, skey, stext, rkey, rtext, tau, max_gap=300, min_len=60):
        Ss, Se = self._sentences(skey, stext)
        Rs, Re = self._sentences(rkey, rtext)
        if Se is None or Re is None:
            return []
        v, j = (Se @ Re.T).float().max(1)
        m = [(Ss[i][0], Ss[i][1], Rs[jj][0], Rs[jj][1]) for i, (vv, jj) in enumerate(zip(v.tolist(), j.tolist())) if vv >= tau]
        return [dict(so=a, sl=b - a, ro=c, rl=d - c) for a, b, c, d in merge_matches(m, max_gap) if b - a >= min_len]


def run_aligner(fn, pairs, **kw):
    dets = []
    for d, r in pairs:
        for x in fn(d, r, **kw):
            x.update(susp=d, src=r)
            dets.append(x)
    return dets
