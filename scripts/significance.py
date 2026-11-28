"""Recompute the step-2 results from saved units and LLM scores, and compare each LLM+lexical
system with the lexical baseline by a bootstrap over suspicious documents (2,000 resamples).

    python scripts/significance.py --corpus ExAraCorpusPAN2015 --part test \
        --cands results/test/candidates_test.json --run results/test/llm_allam_qwen

No GPU needed: the LLM scores are read from scores_<model>.npy in the run folder.
"""
import argparse
import glob
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

from araplag.corpus import load_corpus, find_part
from araplag.plagdet import per_document, plagdet_from_sums
from araplag.cv import folds, evaluate, combine_with_lexical


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", required=True)
    ap.add_argument("--part", default="test", choices=["test", "train"])
    ap.add_argument("--cands", required=True)
    ap.add_argument("--run", required=True, help="folder with units.json and scores_<model>.npy")
    ap.add_argument("--resamples", type=int, default=2000)
    a = ap.parse_args()

    susp, src, cases = load_corpus(find_part(a.corpus, a.part))
    C = json.load(open(a.cands))
    C = C.get("bm25", C)
    F = folds(susp)
    true_pairs = sorted({(c["susp"], c["src"]) for c in cases})
    cand_pairs = sorted({(d, r) for d, rs in C.items() for r in rs})

    saved = json.load(open(os.path.join(a.run, "units.json")))
    units, keys = {}, {}
    for j, u in enumerate(saved):
        p = tuple(u["pair"])
        units.setdefault(p, []).append(u)
        keys.setdefault(p, []).append(j)
    lex = np.array([u["lex"] for u in saved], dtype=np.float32)

    systems = {"lexical": lex}
    for f in sorted(glob.glob(os.path.join(a.run, "scores_*.npy"))):
        model = os.path.basename(f)[7:-4]
        scores = np.load(f)
        systems[model] = scores
        systems[model + "+lexical"] = combine_with_lexical(scores, lex)

    dets, rows = {}, {}
    for name, scores in systems.items():
        row, given, full = evaluate(units, keys, scores, cases, F, true_pairs, cand_pairs)
        rows[name] = {k: v for k, v in row.items() if k in ("config_per_fold", "pairs_given", "full_bm25")}
        dets[name] = (given, full)
        print(f"{name:16s} pairs given {row['pairs_given']['plagdet']:.3f}   full BM25 {row['full_bm25']['plagdet']:.3f}")

    docs = sorted(susp)
    idx = np.random.default_rng(0).integers(0, len(docs), (a.resamples, len(docs)))
    tests = {}
    for k, setting in ((0, "pairs_given"), (1, "full_bm25")):
        sums = {}
        for name in dets:
            st = per_document(cases, dets[name][k])
            sums[name] = np.array([st[d] if d in st else np.zeros(6) for d in docs])
        base = sums["lexical"]
        for name in dets:
            if not name.endswith("+lexical"):
                continue
            obs = plagdet_from_sums(sums[name].sum(0)) - plagdet_from_sums(base.sum(0))
            diffs = np.array([plagdet_from_sums(sums[name][ix].sum(0)) - plagdet_from_sums(base[ix].sum(0)) for ix in idx])
            lo, hi = np.percentile(diffs, [2.5, 97.5])
            p = 2 * min((diffs <= 0).mean(), (diffs >= 0).mean())
            tests[f"{setting}:{name} - lexical"] = dict(diff=obs, ci95=[lo, hi], p_two_sided=p)
            print(f"{setting:12s} {name:16s} - lexical: {obs:+.3f}  95% CI [{lo:+.3f}, {hi:+.3f}]  p = {p:.4f}")

    with open(os.path.join(a.run, "significance.json"), "w") as f:
        json.dump(dict(results=rows, bootstrap=tests), f, indent=1, default=float)


if __name__ == "__main__":
    main()
