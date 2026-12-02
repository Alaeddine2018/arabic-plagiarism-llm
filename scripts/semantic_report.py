"""Arabic semantic scorers against the LLM verifier, on the same units, windows, folds and frozen
thresholds (Section 5.10 of the revised paper).

    python scripts/semantic_report.py --corpus ExAraCorpusPAN2015 --part test \
        --cands results/test/candidates_test.json --run results/test/llm_allam_qwen \
        --semantic results/test/semantic --out results/test/semantic/report.json
"""
import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

from araplag.corpus import load_corpus, find_part
from araplag.cv import folds, evaluate_frozen
from revision_analyses import load_run, doc_sums, bootstrap
from prompt_sensitivity_report import auc


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", required=True)
    ap.add_argument("--part", default="test")
    ap.add_argument("--cands", required=True)
    ap.add_argument("--run", required=True)
    ap.add_argument("--semantic", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    susp, src, cases = load_corpus(find_part(a.corpus, a.part))
    C = json.load(open(a.cands))
    C = C.get("bm25", C)
    true_pairs = sorted({(c["susp"], c["src"]) for c in cases})
    cand_pairs = sorted({(d, r) for d, rs in C.items() for r in rs})
    docs = sorted(susp)
    F = folds(susp)
    units, keys, lex, llms = load_run(a.run)
    for f in sorted(os.listdir(a.semantic)):
        if f.startswith("scores_") and f.endswith(".npy"):
            llms[f[7:-4]] = np.load(os.path.join(a.semantic, f))
    # unit labels for the AUC
    by_pair = {}
    for c in cases:
        by_pair.setdefault((c["susp"], c["src"]), []).append(c)
    y = np.zeros(len(lex), dtype=int)
    for p, us in units.items():
        for u, k in zip(us, keys[p]):
            y[k] = any(c["so"] < u["s1"] and c["so"] + c["sl"] > u["so"] and c["ro"] < u["r1"] and c["ro"] + c["rl"] > u["ro"]
                       for c in by_pair.get(p, []))
    R = dict(part=a.part, unit_auc={"lexical": round(auc(y, lex), 4)}, systems={}, bootstrap={})
    dets = {}
    for name, llm, lx in [("lexical", None, lex)] + [(m, s, None) for m, s in llms.items()] + [(m + "+lexical", s, lex) for m, s in llms.items()]:
        row, given, full = evaluate_frozen(units, keys, llm, lx, cases, F, true_pairs, cand_pairs)
        dets[name] = (given, full)
        R["systems"][name] = {s: {k: round(row[s][k], 4) for k in ("precision", "recall", "granularity", "plagdet")}
                              for s in ("pairs_given", "full_bm25")}
        if llm is not None and lx is None:
            R["unit_auc"][name] = round(auc(y, llm), 4)
        print(f"{name:16s} {row['pairs_given']['plagdet']:.3f}  {row['full_bm25']['plagdet']:.3f}", flush=True)
    for k, setting in ((0, "pairs_given"), (1, "full_bm25")):
        base = doc_sums(cases, dets["lexical"][k], docs)
        q = doc_sums(cases, dets["qwen+lexical"][k], docs)
        for m in llms:
            if m in ("allam", "qwen", "llama", "jais"):
                continue
            x = doc_sums(cases, dets[m + "+lexical"][k], docs)
            R["bootstrap"][f"{setting}:{m}+lexical - lexical"] = bootstrap(x, base, docs)
            R["bootstrap"][f"{setting}:qwen+lexical - {m}+lexical"] = bootstrap(q, x, docs)
    print(json.dumps(R["unit_auc"]), json.dumps({k: (v["diff"], v["ci95"]) for k, v in R["bootstrap"].items()}, indent=0))
    with open(a.out, "w") as f:
        json.dump(R, f, indent=1)


if __name__ == "__main__":
    main()
