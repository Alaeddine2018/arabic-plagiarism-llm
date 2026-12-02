"""AUC of the units of the prompt and verbalizer check, from the files of prompt_sensitivity.py.

    python scripts/prompt_sensitivity_report.py --corpus ExAraCorpusPAN2015 \
        --run results/test/llm_allam_qwen --sens results/test/prompt_sensitivity

A unit is positive when it overlaps a plagiarism case in both documents (as in Table 6). The score
of a verbalizer is log P(yes tokens) minus log P(no tokens); with both languages the Arabic and
English groups are joined. The combination with the lexical score is the mean of the two ranks
within the sample.
"""
import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

from araplag.corpus import load_corpus, find_part


def auc(y, s):
    order = np.argsort(s, kind="mergesort")
    r = np.empty(len(s))
    r[order] = np.arange(1, len(s) + 1)
    s_sorted = s[order]                      # mid ranks for ties
    i = 0
    while i < len(s):
        j = i
        while j + 1 < len(s) and s_sorted[j + 1] == s_sorted[i]:
            j += 1
        r[order[i:j + 1]] = (i + j + 2) / 2
        i = j + 1
    n1 = y.sum()
    return float((r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * (len(y) - n1)))


def rank01(x):
    return np.argsort(np.argsort(x, kind="mergesort"), kind="mergesort") / (len(x) - 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", required=True)
    ap.add_argument("--run", required=True)
    ap.add_argument("--sens", required=True)
    a = ap.parse_args()
    _, _, cases = load_corpus(find_part(a.corpus, "test"))
    units = json.load(open(os.path.join(a.run, "units.json")))
    idx = np.load(os.path.join(a.sens, "sample_index.npy"))
    by_pair = {}
    for c in cases:
        by_pair.setdefault((c["susp"], c["src"]), []).append(c)
    y = []
    for i in idx:
        u = units[i]
        pair = tuple(u["pair"]) if not isinstance(u["pair"], str) else tuple(eval(u["pair"]))
        so, s1, ro, r1 = (int(u[k]) for k in ("so", "s1", "ro", "r1"))
        y.append(any(c["so"] < s1 and c["so"] + c["sl"] > so and c["ro"] < r1 and c["ro"] + c["rl"] > ro
                     for c in by_pair.get(pair, [])))
    y = np.array(y, dtype=int)
    lex = np.array([float(units[i]["lex"]) for i in idx])
    out = dict(units=len(y), positives=int(y.sum()), lexical=round(auc(y, lex), 4), models={})
    lse = lambda *cols: np.logaddexp.reduce(np.stack(cols, 1), axis=1)
    for m in ("allam", "qwen", "llama", "jais"):
        out["models"][m] = {}
        for p in ("ar1", "ar2", "en"):
            f = os.path.join(a.sens, f"{m}_{p}.npy")
            if not os.path.exists(f):
                continue
            L = np.load(f)
            scores = {"both": lse(L[:, 0], L[:, 2]) - lse(L[:, 1], L[:, 3]),
                      "ar": L[:, 0] - L[:, 1], "en": L[:, 2] - L[:, 3]}
            out["models"][m][p] = {v: dict(alone=round(auc(y, s), 4),
                                           with_lexical=round(auc(y, (rank01(s) + rank01(lex)) / 2), 4))
                                   for v, s in scores.items()}
        saved = os.path.join(a.run, f"scores_{m}.npy")
        for d in (a.run, a.run.replace("llm_allam_qwen", "llm_llama"), a.run.replace("llm_allam_qwen", "llm_jais")):
            f = os.path.join(d, f"scores_{m}.npy")
            if os.path.exists(f) and "ar1" in out["models"][m]:
                ref = np.load(f)
                if len(ref) == len(units):
                    L = np.load(os.path.join(a.sens, f"{m}_ar1.npy"))
                    s = lse(L[:, 0], L[:, 2]) - lse(L[:, 1], L[:, 3])
                    out["models"][m]["paper_scores"] = dict(auc=round(auc(y, ref[idx]), 4),
                                                            pearson_with_ar1_both=round(float(np.corrcoef(ref[idx], s)[0, 1]), 4))
                break
    print(json.dumps(out, indent=1))
    with open(os.path.join(a.sens, "report.json"), "w") as f:
        json.dump(out, f, indent=1)


if __name__ == "__main__":
    main()
