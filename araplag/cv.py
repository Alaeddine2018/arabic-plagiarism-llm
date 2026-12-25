"""Five-fold cross-validation over suspicious documents: every threshold is chosen on four folds
and applied to the fifth; the detections of the five held out folds are pooled and scored once."""
import random

import numpy as np

from .corpus import subset
from .plagdet import plagdet, by_obfuscation
from .units import to_detections


def folds(docs, k=5, seed=0):
    d = sorted(docs)
    random.Random(seed).shuffle(d)
    return [set(d[i::k]) for i in range(k)]


def auc(y, s):
    """ROC AUC with average ranks for ties."""
    y, s = np.asarray(y), np.asarray(s)
    r = np.empty(len(s))
    r[np.argsort(s)] = np.arange(1, len(s) + 1)
    _, inv, cnt = np.unique(s, return_inverse=True, return_counts=True)
    r = (np.bincount(inv, weights=r) / cnt)[inv]
    n1 = y.sum()
    n0 = len(y) - n1
    return float((r[y == 1].sum() - n1 * (n1 + 1) / 2) / max(n1 * n0, 1))


def rank01(x):
    return np.argsort(np.argsort(x)) / max(len(x) - 1, 1)


def combine_with_lexical(llm_scores, lex):
    """LLM and lexical evidence combined as the mean of their ranks within the run."""
    return (rank01(llm_scores) + rank01(lex)) / 2


def localize(units, keys, scores, threshold, gap, pairs):
    dets = []
    for p in pairs:
        u = units.get(p, [])
        if not u:
            continue
        keep = [scores[k] >= threshold for k in keys[p]]
        for x in to_detections(u, keep, gap):
            x.update(susp=p[0], src=p[1])
            dets.append(x)
    return dets


def evaluate(units, keys, scores, cases, F, true_pairs, cand_pairs):
    """Per fold, the (threshold, merge gap) that maximises pairs-given plagdet on the other folds.
    Returns the summary row and the pooled detections for both settings."""
    qs = np.unique(np.quantile(scores, np.linspace(0.02, 0.98, 33)))
    grid = [(float(t), g) for t in qs for g in (150, 300, 600)]
    chosen, given, full = [], [], []
    for f in F:
        rest = set().union(*[g for g in F if g is not f])
        rest_cases = subset(cases, rest)
        rest_pairs = [p for p in true_pairs if p[0] in rest]
        best = max(grid, key=lambda c: plagdet(rest_cases, localize(units, keys, scores, c[0], c[1], rest_pairs))["plagdet"])
        chosen.append(best)
        given += localize(units, keys, scores, best[0], best[1], [p for p in true_pairs if p[0] in f])
        full += localize(units, keys, scores, best[0], best[1], [p for p in cand_pairs if p[0] in f])
    row = dict(config_per_fold=chosen,
               pairs_given=plagdet(cases, given), pairs_given_by_obfuscation=by_obfuscation(cases, given),
               full_bm25=plagdet(cases, full), full_bm25_by_obfuscation=by_obfuscation(cases, full))
    return row, given, full


def rank_in(ref, x):
    """Rank of each value of x within the reference sample, scaled to [0, 1]; ties count one half."""
    ref = np.sort(np.asarray(ref))
    lo = np.searchsorted(ref, x, side="left")
    hi = np.searchsorted(ref, x, side="right")
    return (lo + hi) / 2 / len(ref)


def evaluate_frozen(units, keys, llm, lex, cases, F, true_pairs, cand_pairs, reference_pairs=None):
    """Like evaluate(), but nothing is computed on the held out fold before it is scored: the ranks of
    the combination are taken within the units of the tuning folds, the threshold grid is made of
    quantiles of the tuning units, and the chosen (threshold, gap) is then applied unchanged.
    llm is None for the lexical score alone, lex is None for an LLM score alone.
    reference_pairs limits the reference sample to the units of these pairs (default: every pair)."""
    n = len(lex) if lex is not None else len(llm)
    owner = np.full(n, None, dtype=object)
    for p, ks in keys.items():
        owner[ks] = p[0]
    allowed = np.ones(n, dtype=bool)
    if reference_pairs is not None:
        allowed[:] = False
        for p in reference_pairs:
            allowed[keys.get(p, [])] = True
    chosen, given, full = [], [], []
    for f in F:
        rest = set().union(*[g for g in F if g is not f])
        tune = np.array([d in rest for d in owner]) & allowed
        if llm is not None and lex is not None:
            scores = (rank_in(llm[tune], llm) + rank_in(lex[tune], lex)) / 2
        else:
            scores = llm if llm is not None else lex
        qs = np.unique(np.quantile(scores[tune], np.linspace(0.02, 0.98, 33)))
        grid = [(float(t), g) for t in qs for g in (150, 300, 600)]
        rest_cases = subset(cases, rest)
        rest_pairs = [p for p in true_pairs if p[0] in rest]
        best = max(grid, key=lambda c: plagdet(rest_cases, localize(units, keys, scores, c[0], c[1], rest_pairs))["plagdet"])
        chosen.append(best)
        given += localize(units, keys, scores, best[0], best[1], [p for p in true_pairs if p[0] in f])
        full += localize(units, keys, scores, best[0], best[1], [p for p in cand_pairs if p[0] in f])
    row = dict(config_per_fold=chosen,
               pairs_given=plagdet(cases, given), pairs_given_by_obfuscation=by_obfuscation(cases, given),
               full_bm25=plagdet(cases, full), full_bm25_by_obfuscation=by_obfuscation(cases, full))
    return row, given, full
