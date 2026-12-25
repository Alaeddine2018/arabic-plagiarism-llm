"""How much the rank reference depends on the ground truth source pairs (CPU, saved scores only).

The units of the released runs come from the union of the BM25 candidate pairs and the true pairs, so
that both settings can be scored. The true pairs missed by BM25 therefore add units to the reference
sample of the ranks and of the threshold quantiles. Three references are compared:

  all units          every unit of the evaluated part (main results of the paper)
  tuning folds       units of the candidate and true pairs of the tuning folds (frozen variant)
  tuning candidates  units of the BM25 candidate pairs of the tuning folds only: the reference holds
                     no pair that is known from the annotation alone

In the last two, nothing from the held out documents enters the reference.

    python scripts/rank_reference.py --corpus ExAraCorpusPAN2015 --part test \
        --cands results/test/candidates_test.json \
        --runs results/test/llm_allam_qwen results/test/llm_llama results/test/llm_jais \
        --out results/test/revision/rank_reference.json
"""
import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from araplag.corpus import load_corpus, find_part
from araplag.cv import folds, evaluate, evaluate_frozen, combine_with_lexical
from revision_analyses import load_run, short, doc_sums, bootstrap, log


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", required=True)
    ap.add_argument("--part", default="test", choices=["test", "train"])
    ap.add_argument("--cands", required=True)
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--resamples", type=int, default=2000)
    a = ap.parse_args()

    susp, src, cases = load_corpus(find_part(a.corpus, a.part))
    C = json.load(open(a.cands))
    C = C.get("bm25", C)
    true_pairs = sorted({(c["susp"], c["src"]) for c in cases})
    cand_pairs = sorted({(d, r) for d, rs in C.items() for r in rs})
    docs, F = sorted(susp), folds(susp)

    systems = []
    for run in a.runs:
        units, keys, lex, llms = load_run(run)
        if not systems:
            systems.append(("lexical", units, keys, None, lex))
            in_cand = np.zeros(len(lex), dtype=bool)
            for p in cand_pairs:
                in_cand[keys.get(p, [])] = True
            R = dict(part=a.part, true_pairs=len(true_pairs), candidate_pairs=len(cand_pairs),
                     all_pairs=len(set(true_pairs) | set(cand_pairs)),
                     true_pairs_not_retrieved=len(set(true_pairs) - set(cand_pairs)),
                     units=len(lex), units_of_true_pairs_not_retrieved=int((~in_cand).sum()))
            log(R)
        systems += [(m + "+lexical", units, keys, s, lex) for m, s in llms.items()]

    R["results"], full_dets, given_dets = {}, {}, {}
    for name, units, keys, llm, lex in systems:
        s = lex if llm is None else combine_with_lexical(llm, lex)
        rows = {"all units": evaluate(units, keys, s, cases, F, true_pairs, cand_pairs),
                "tuning folds": evaluate_frozen(units, keys, llm, lex, cases, F, true_pairs, cand_pairs),
                "tuning candidates": evaluate_frozen(units, keys, llm, lex, cases, F, true_pairs, cand_pairs,
                                                     reference_pairs=cand_pairs)}
        R["results"][name] = {k: short(v[0]) for k, v in rows.items()}
        for k, v in rows.items():
            given_dets[name, k], full_dets[name, k] = v[1], v[2]
        log(name + "  " + "  ".join(f"{k}: {v[0]['pairs_given']['plagdet']:.5f} / {v[0]['full_bm25']['plagdet']:.5f}"
                                    for k, v in rows.items()))

    R["bootstrap"] = {}
    for setting, dets in (("pairs_given", given_dets), ("full_bm25", full_dets)):
        for ref in ("tuning folds", "tuning candidates"):
            base = doc_sums(cases, dets["lexical", ref], docs)
            for name, *_ in systems[1:]:
                R["bootstrap"][f"{setting}: {name} - lexical, {ref}"] = bootstrap(
                    doc_sums(cases, dets[name, ref], docs), base, docs, a.resamples)
    log(json.dumps(R["bootstrap"], indent=1))
    with open(a.out, "w") as f:
        json.dump(R, f, indent=1, default=float)


if __name__ == "__main__":
    main()
