"""Groups of suspicious documents that share material, and folds that keep each group together.

Two documents are in the same source group when they take text from the same source document (or
from two sources that share at least half of their eight word sequences). The near duplicate groups
also join two suspicious documents when one of them has at least half of its eight word sequences
in the other. Documents without plagiarism cases are linked only by the second rule.
"""
import random
from collections import Counter, defaultdict

from .text import shingles


class _Union:
    def __init__(self, items):
        self.p = {x: x for x in items}

    def find(self, x):
        while self.p[x] != x:
            self.p[x] = self.p[self.p[x]]
            x = self.p[x]
        return x

    def join(self, a, b):
        self.p[self.find(a)] = self.find(b)


def _near_duplicates(texts, share=0.5):
    """Pairs (a, b) where at least `share` of the eight word sequences of a occur in b."""
    sh = {k: shingles(v) for k, v in texts.items()}
    inv = defaultdict(set)
    for k, s in sh.items():
        for x in s:
            inv[x].add(k)
    out = []
    for k in sorted(sh):
        s = sh[k]
        for o, n in Counter(o for x in s for o in inv[x] if o != k).items():
            if s and n / len(s) >= share:
                out.append((k, o))
    return out


def source_families(src, share=0.5):
    u = _Union(src)
    for a, b in _near_duplicates(src, share):
        u.join(a, b)
    return {k: u.find(k) for k in src}


def document_groups(susp, src, cases, near_duplicates=False, share=0.5):
    """Group label of every suspicious document."""
    fam = source_families(src, share)
    u = _Union(susp)
    first = {}
    for c in cases:
        f = fam[c["src"]]
        if f in first:
            u.join(c["susp"], first[f])
        else:
            first[f] = c["susp"]
    if near_duplicates:
        for a, b in _near_duplicates(susp, share):
            u.join(a, b)
    return {d: u.find(d) for d in susp}


def grouped_folds(groups, k=5, seed=0):
    """Whole groups assigned to k folds, largest first, each to the fold with fewest documents.
    With seed > 0 the groups of equal size are taken in a random order."""
    members = defaultdict(list)
    for d, g in groups.items():
        members[g].append(d)
    order = sorted(members, key=lambda g: (-len(members[g]), g))
    if seed:
        rng = random.Random(seed)
        rng.shuffle(order)
        order.sort(key=lambda g: -len(members[g]))
    F = [set() for _ in range(k)]
    for g in order:
        min(F, key=len).update(members[g])
    return F


def cross_fold_overlap(susp, F, share_of=0.5):
    """How much each held out document shares with the documents of the other folds: the mean share
    of its eight word sequences found there, and the number of documents with at least `share_of`."""
    sh = {k: shingles(v) for k, v in susp.items()}
    fold_of = {d: i for i, f in enumerate(F) for d in f}
    inv = defaultdict(set)
    for k, s in sh.items():
        for x in s:
            inv[x].add(fold_of[k])
    shares = []
    for k, s in sh.items():
        if s:
            shares.append(sum(1 for x in s if inv[x] - {fold_of[k]}) / len(s))
    return dict(mean_share=sum(shares) / len(shares), docs_over_half=sum(v >= share_of for v in shares),
                docs=len(shares))
