"""Step 2: LLM verification and passage localization.

Every pair (the BM25 candidates of step 1, plus the true pairs for the pairs-given setting) is cut
into units (araplag/units.py). Each LLM says whether a unit was taken from its source window. The
accepted units are merged into passages and scored with plagdet. The same units ranked by their
lexical containment give the lexical baseline, and the mean of the two ranks gives LLM+lexical.

    python scripts/verify_with_llm.py --corpus ExAraCorpusPAN2015 --part test \
        --cands results/test/candidates_test.json --models qwen,allam --out results/test

Gated models (Llama, ALLaM) need a Hugging Face token in the HF_TOKEN variable.
"""
import argparse
import gc
import json
import os
import sys
import time
from collections import defaultdict

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

from araplag.corpus import load_corpus, find_part, subset
from araplag.plagdet import plagdet, by_obfuscation, overlap
from araplag.units import units_for_pair
from araplag.llm import Verifier, MODELS, PROMPT
from araplag.cv import folds, auc, evaluate, localize, combine_with_lexical


def log(msg):
    print(time.strftime("%H:%M:%S"), msg, flush=True)


def summary(name, row):
    pg = row["pairs_given"]
    log(f"{name}: pairs given {pg['plagdet']:.3f} (P {pg['precision']:.3f} R {pg['recall']:.3f} "
        f"G {pg['granularity']:.3f}) | full BM25 {row['full_bm25']['plagdet']:.3f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", required=True)
    ap.add_argument("--cands", required=True, help="candidates file written by step 1")
    ap.add_argument("--part", default="test", choices=["test", "train"])
    ap.add_argument("--models", default="allam,qwen,llama,jais")
    ap.add_argument("--min_containment", type=float, default=0.3)
    ap.add_argument("--out", default="out")
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    susp, src, cases = load_corpus(find_part(a.corpus, a.part))
    C = json.load(open(a.cands))
    C = C.get("bm25", C)
    if a.smoke:
        with_cases = sorted({c["susp"] for c in cases})
        keep = set(with_cases[:30] + [d for d in sorted(susp) if d not in set(with_cases)][:10])
        susp = {d: susp[d] for d in keep}
        cases = subset(cases, keep)
    F = folds(susp)
    true_pairs = sorted({(c["susp"], c["src"]) for c in cases})
    cand_pairs = sorted({(d, r) for d, rs in C.items() if d in susp for r in rs})
    pairs = sorted(set(true_pairs) | set(cand_pairs))

    units = {p: units_for_pair(susp[p[0]], src[p[1]], a.min_containment) for p in pairs}
    flat, keys = [], {}
    for p in pairs:
        keys[p] = list(range(len(flat), len(flat) + len(units[p])))
        flat += units[p]
    by_pair = defaultdict(list)
    for c in cases:
        by_pair[(c["susp"], c["src"])].append(c)
    # a unit is "positive" when it overlaps a case of its pair in both documents
    gold = np.array([any(overlap(c["so"], c["so"] + c["sl"], u["so"], u["s1"]) > 0 and
                         overlap(c["ro"], c["ro"] + c["rl"], u["ro"], u["r1"]) > 0 for c in by_pair.get(p, []))
                     for p in pairs for u in units[p]])
    R = dict(part=a.part, n_pairs=dict(true=len(true_pairs), bm25=len(cand_pairs), union=len(pairs)),
             n_units=len(flat), n_units_overlapping_a_case=int(gold.sum()), prompt=PROMPT,
             models={}, results={}, unit_auc={}, pair_auc={})
    log(f"{len(susp)} suspicious, {len(cases)} cases, pairs {R['n_pairs']}, {len(flat)} units ({gold.sum()} positive)")
    with open(os.path.join(a.out, "units.json"), "w") as f:
        json.dump([dict(pair=list(p), so=u["so"], s1=u["s1"], ro=u["ro"], r1=u["r1"], lex=u["lex"])
                   for p in pairs for u in units[p]], f)

    def save():
        with open(os.path.join(a.out, f"results_step2_{a.part}.json"), "w") as f:
            json.dump(R, f, indent=1, default=float)

    # upper bound of this unit generation: keep exactly the positive units
    oracle = gold.astype(np.float32)
    R["results"]["oracle_units"] = dict(
        pairs_given=plagdet(cases, localize(units, keys, oracle, 0.5, 300, true_pairs)),
        full_bm25=plagdet(cases, localize(units, keys, oracle, 0.5, 300, cand_pairs)))

    lex = np.array([u["lex"] for u in flat], dtype=np.float32)
    R["results"]["lexical"] = evaluate(units, keys, lex, cases, F, true_pairs, cand_pairs)[0]
    R["unit_auc"]["lexical"] = auc(gold, lex)
    is_true = [p in set(true_pairs) for p in cand_pairs]
    R["pair_auc"]["lexical"] = auc(is_true, [max((lex[k] for k in keys[p]), default=-1) for p in cand_pairs])
    summary("lexical", R["results"]["lexical"])
    save()

    token = os.environ.get("HF_TOKEN") or None
    for key in [m.strip() for m in a.models.split(",") if m.strip()]:
        t0 = time.time()
        verifier = Verifier(key, token, log=log)
        scores = verifier.score(flat)
        bad = ~np.isfinite(scores)
        if bad.any():
            log(f"{key}: {int(bad.sum())} non-finite scores set to the minimum")
            scores[bad] = np.nanmin(np.where(bad, np.nan, scores))
        del verifier
        gc.collect()
        import torch
        torch.cuda.empty_cache()
        np.save(os.path.join(a.out, f"scores_{key}.npy"), scores)

        R["models"][key] = dict(repo=MODELS[key], minutes=(time.time() - t0) / 60)
        R["unit_auc"][key] = auc(gold, scores)
        R["results"][key] = evaluate(units, keys, scores, cases, F, true_pairs, cand_pairs)[0]
        both = combine_with_lexical(scores, lex)
        R["unit_auc"][key + "+lexical"] = auc(gold, both)
        R["results"][key + "+lexical"] = evaluate(units, keys, both, cases, F, true_pairs, cand_pairs)[0]
        R["pair_auc"][key] = auc(is_true, [max((scores[k] for k in keys[p]), default=-1e9) for p in cand_pairs])
        summary(key, R["results"][key])
        summary(key + "+lexical", R["results"][key + "+lexical"])
        save()


if __name__ == "__main__":
    main()
