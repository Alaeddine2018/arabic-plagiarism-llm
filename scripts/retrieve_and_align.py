"""Step 1: source retrieval among Wikipedia distractors, then classical and embedding-based
text alignment, scored with plagdet on one AraPlagDet part.

    python scripts/retrieve_and_align.py --corpus ExAraCorpusPAN2015 --part test --out results/test

Every setting (retrieval depth, votes, thresholds, merge gaps) is chosen by five-fold
cross-validation over suspicious documents (see araplag/cv.py).
"""
import argparse
import json
import os
import sys
import time
from collections import defaultdict

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

from araplag.corpus import load_corpus, find_part, subset
from araplag.plagdet import plagdet, by_obfuscation
from araplag.retrieval import (load_wikipedia, passages, query_chunks, BM25, DenseEncoder,
                               reciprocal_rank_fusion, candidates_from, retrieval_scores, f2)
from araplag.align import align_sentences, align_ngrams, EmbeddingAligner, run_aligner
from araplag.cv import folds


def log(msg):
    print(time.strftime("%H:%M:%S"), msg, flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", required=True, help="folder that contains the AraPlagDet parts")
    ap.add_argument("--part", default="test", choices=["test", "train"])
    ap.add_argument("--wiki_n", type=int, default=100000)
    ap.add_argument("--out", default="out")
    ap.add_argument("--no_dense", action="store_true")
    ap.add_argument("--smoke", action="store_true", help="60 documents and 300 distractors")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    susp, src, cases = load_corpus(find_part(a.corpus, a.part))
    if a.smoke:
        with_cases = sorted({c["susp"] for c in cases})
        keep = with_cases[:45] + [d for d in sorted(susp) if d not in set(with_cases)][:15]
        susp = {d: susp[d] for d in keep}
        cases = subset(cases, set(keep))
        a.wiki_n = 300
    F = folds(susp)
    R = dict(part=a.part, fold_sizes=[len(f) for f in F])
    log(f"{len(susp)} suspicious, {len(src)} sources, {len(cases)} cases, folds {R['fold_sizes']}")

    wiki, removed = load_wikipedia(a.wiki_n, list(src.values()), log=log)
    R["wiki"] = dict(kept=len(wiki), removed_overlap=removed)
    encoder = None if a.no_dense else DenseEncoder()

    # ---- retrieval: the hits are computed once, the setting is chosen per fold
    collection = {**{f"src/{k}": v for k, v in src.items()}, **wiki}
    p_tok, p_txt, p_doc = [], [], []
    for name, text in collection.items():
        for p in passages(text):
            p_tok.append(p)
            p_txt.append(" ".join(p))
            p_doc.append(name)
    R["collection"] = dict(docs=len(collection), passages=len(p_tok))
    log(f"collection: {len(collection)} documents, {len(p_tok)} passages")

    q_doc, q_tok = [], []
    for d, t in susp.items():
        for ch in query_chunks(t):
            q_doc.append(d)
            q_tok.append(ch)
    hits = {"bm25": BM25(p_tok).topk(q_tok, 20)}
    log(f"BM25: {len(q_tok)} queries done")
    if encoder:
        P = encoder.encode(p_txt, "passage: ")
        hits["dense"] = encoder.topk(P, [" ".join(q) for q in q_tok], 20)
        del P
        hits["hybrid"] = [reciprocal_rank_fusion([x, y]) for x, y in zip(hits["bm25"], hits["dense"])]
        log("dense and hybrid retrieval done")

    only_sources = lambda docs: [x[4:] for x in docs if x.startswith("src/")]
    grid = [(k, v) for k in (1, 3, 5, 10) for v in (1, 2, 3, 5)]
    cands, R["retrieval"], R["retrieval_config_per_fold"] = {}, {}, {}
    for method, H in hits.items():
        per_doc = defaultdict(list)
        for d, h in zip(q_doc, H):
            per_doc[d].append(h)
        by_cfg = {cfg: {d: only_sources(candidates_from(per_doc[d], p_doc, cfg[0], cfg[1], 10)) for d in susp}
                  for cfg in grid}
        cands[method], chosen = {}, []
        for f in F:
            rest = set(susp) - f
            cfg = max(grid, key=lambda c: f2(retrieval_scores({d: by_cfg[c][d] for d in rest}, subset(cases, rest))))
            chosen.append(cfg)
            cands[method].update({d: by_cfg[cfg][d] for d in f})
        R["retrieval_config_per_fold"][method] = chosen
        R["retrieval"][method] = retrieval_scores(cands[method], cases)
        log(f"retrieval {method}: pair recall {R['retrieval'][method]['pair_recall']:.3f}, "
            f"precision {R['retrieval'][method]['pair_precision']:.3f}")
    with open(os.path.join(a.out, f"candidates_{a.part}.json"), "w") as f:
        json.dump(cands, f)

    # ---- alignment, on the true pairs and on the retrieved candidates
    true_pairs = sorted({(c["susp"], c["src"]) for c in cases})
    aligners = {"sentence-overlap": lambda d, r, **kw: align_sentences(susp[d], src[r], **kw),
                "ngram": lambda d, r, **kw: align_ngrams(susp[d], src[r], **kw)}
    grids = {"sentence-overlap": [dict(theta=t, max_gap=g) for t in (0.2, 0.3, 0.4, 0.5) for g in (150, 300, 600)],
             "ngram": [dict(n=n, max_gap=g, min_seeds=s) for n in (2, 3) for g in (150, 300) for s in (2, 3, 5)]}
    if encoder:
        ea = EmbeddingAligner(encoder)
        aligners["embedding-e5"] = lambda d, r, **kw: ea.align("s" + d, susp[d], "r" + r, src[r], **kw)
        grids["embedding-e5"] = [dict(tau=t, max_gap=g) for t in (0.80, 0.85, 0.88, 0.91, 0.94) for g in (150, 300, 600)]

    R["alignment"], R["align_config_per_fold"] = {}, {}
    for name, fn in aligners.items():
        all_dets = [run_aligner(fn, true_pairs, **kw) for kw in grids[name]]
        chosen, given = [], []
        for f in F:
            rest = set(susp) - f
            rest_cases = subset(cases, rest)
            i = max(range(len(grids[name])), key=lambda i: plagdet(rest_cases, subset(all_dets[i], rest))["plagdet"])
            chosen.append(i)
            given += subset(all_dets[i], f)
        R["align_config_per_fold"][name] = [grids[name][i] for i in chosen]
        row = {"pairs_given": plagdet(cases, given), "pairs_given_by_obfuscation": by_obfuscation(cases, given)}
        for method in cands:
            dets = []
            for f, i in zip(F, chosen):
                pairs = [(d, r) for d in sorted(f) for r in cands[method][d]]
                dets += run_aligner(fn, pairs, **grids[name][i])
            row[f"full_{method}"] = plagdet(cases, dets)
            row[f"full_{method}_by_obfuscation"] = by_obfuscation(cases, dets)
        R["alignment"][name] = row
        log(f"{name}: pairs given {row['pairs_given']['plagdet']:.3f} | "
            + " | ".join(f"full {m} {row[f'full_{m}']['plagdet']:.3f}" for m in cands))
        with open(os.path.join(a.out, f"results_step1_{a.part}.json"), "w") as f:
            json.dump(R, f, indent=1, default=float)


if __name__ == "__main__":
    main()
