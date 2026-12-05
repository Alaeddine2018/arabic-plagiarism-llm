"""Source retrieval and the full pipeline with harder distractors (test part).

Four pools of distractors are compared, each added to the 570 sources:
  base       the 100,000 Wikipedia articles of the paper
  near dup   base + every scanned article that shares three or more eight word sequences with a
             source (left out in the paper)
  topical    base + for each source, the 10 articles most similar to it by BM25 among the next
             200,000 articles of the dump
  all        base + near dup + topical
For each pool: BM25, dense (multilingual-e5-base) and hybrid retrieval with the folds and settings
of the paper; then, with the BM25 candidates, the lexical score and Qwen2.5 + lexical (frozen
thresholds), and where the cases and detections go. Units already scored in the paper reuse their
saved Qwen2.5 score; new units are scored here.

    python scripts/harder_negatives.py --corpus ExAraCorpusPAN2015 \
        --saved results/test/llm_allam_qwen --out results/test/harder_negatives
"""
import argparse
import glob
import json
import os
import sys
import time
from collections import defaultdict

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

from araplag.corpus import load_corpus, find_part, subset
from araplag.text import shingles, word_spans, content_words
from araplag.retrieval import (passages, query_chunks, BM25, DenseEncoder, reciprocal_rank_fusion,
                               candidates_from, retrieval_scores, f2)
from araplag.units import units_for_pair
from araplag.cv import folds, evaluate_frozen
from araplag.errors import error_breakdown


def log(msg):
    print(time.strftime("%H:%M:%S"), msg, flush=True)


def scan_wikipedia(sources, n_base, n_extra, fake=None, max_chars=6000):
    """Articles of at least 1,500 characters in dump order: the first n_base that do not overlap a
    source, the next n_extra that do not overlap a source, and every overlapping article met."""
    known = set()
    for t in sources:
        known |= shingles(t)
    if fake:
        stream = ({"id": os.path.basename(p), "text": open(p, encoding="utf-8").read()}
                  for p in sorted(glob.glob(os.path.join(fake, "**", "*.txt"), recursive=True)))
    else:
        from datasets import load_dataset
        stream = load_dataset("wikimedia/wikipedia", "20231101.ar", split="train", streaming=True)
    base, extra, near = {}, {}, {}
    for ex in stream:
        t = ex["text"]
        if len(t) < 1500:
            continue
        t = t[:max_chars]
        key = f"wiki/{ex['id']}"
        if len(shingles(t) & known) >= 3:
            near[key] = t
        elif len(base) < n_base:
            base[key] = t
        else:
            extra[key] = t
            if len(extra) >= n_extra:
                break
    return base, extra, near


def topical(src, extra, per_source=10):
    ids = sorted(extra)
    if not ids:
        return {}
    bm = BM25([[w for w, _, _ in content_words(word_spans(extra[i]))] for i in ids])
    queries = [[w for w, _, _ in content_words(word_spans(t))][:300] for t in src.values()]
    chosen = set()
    for hits in bm.topk(queries, per_source):
        chosen.update(ids[j] for j, _ in hits)
    return {i: extra[i] for i in sorted(chosen)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", required=True)
    ap.add_argument("--saved", required=True, help="run folder with units.json and scores_qwen.npy")
    ap.add_argument("--out", required=True)
    ap.add_argument("--n_base", type=int, default=100000)
    ap.add_argument("--n_extra", type=int, default=200000)
    ap.add_argument("--fake_wiki", default=None, help="folder of .txt files used instead of Wikipedia (code check)")
    ap.add_argument("--no_dense", action="store_true")
    ap.add_argument("--no_llm", action="store_true", help="new units get their lexical score (code check)")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    susp, src, cases = load_corpus(find_part(a.corpus, "test"))
    F = folds(susp)
    true_pairs = sorted({(c["susp"], c["src"]) for c in cases})
    R = {}

    base, extra, near = scan_wikipedia(list(src.values()), a.n_base, a.n_extra, a.fake_wiki)
    top = topical(src, extra)
    log(f"distractors: base {len(base)}, near duplicates {len(near)}, topical {len(top)} (from {len(extra)})")
    R["distractors"] = dict(base=len(base), near_duplicates=len(near), topical=len(top), extra_scanned=len(extra))
    with open(os.path.join(a.out, "distractor_ids.json"), "w") as f:
        json.dump(dict(base=sorted(base), near_duplicates=sorted(near), topical=sorted(top)), f)
    pools = {"base": base, "near dup": {**base, **near}, "topical": {**base, **top}, "all": {**base, **near, **top}}

    # passages of every document once; a pool is a subset of them
    allpass_doc, allpass_tok = [], []
    for name, text in {**{f"src/{k}": v for k, v in src.items()}, **base, **near, **top}.items():
        for p in passages(text):
            allpass_doc.append(name)
            allpass_tok.append(p)
    allpass_doc = np.array(allpass_doc, dtype=object)
    q_doc, q_tok = [], []
    for d, t in susp.items():
        for ch in query_chunks(t):
            q_doc.append(d)
            q_tok.append(ch)

    encoder = None if a.no_dense else DenseEncoder()
    if encoder:
        P_all = encoder.encode([" ".join(p) for p in allpass_tok], "passage: ")
        Q = encoder.encode([" ".join(q) for q in q_tok], "query: ")

    grid = [(k, v) for k in (1, 3, 5, 10) for v in (1, 2, 3, 5)]
    only_sources = lambda docs: [x[4:] for x in docs if x.startswith("src/")]
    R["retrieval"], cands_bm25 = {}, {}
    for pname, pool in pools.items():
        keep = np.array([d.startswith("src/") or d in pool for d in allpass_doc])
        idx = np.flatnonzero(keep)
        p_doc = list(allpass_doc[idx])
        hits = {"bm25": BM25([allpass_tok[i] for i in idx]).topk(q_tok, 20)}
        if encoder:
            torch = encoder.torch
            P = P_all[torch.as_tensor(idx, device=P_all.device)]
            dense = []
            for i in range(0, Q.shape[0], 256):
                v, j = torch.topk((Q[i:i + 256] @ P.T).float(), 20, dim=1)
                dense += [[(int(x), float(y)) for x, y in zip(jj.tolist(), vv.tolist())] for jj, vv in zip(j.cpu(), v.cpu())]
            hits["dense"] = dense
            hits["hybrid"] = [reciprocal_rank_fusion([x, y]) for x, y in zip(hits["bm25"], dense)]
        R["retrieval"][pname] = {"passages": int(len(idx))}
        for method, H in hits.items():
            per_doc = defaultdict(list)
            for d, h in zip(q_doc, H):
                per_doc[d].append(h)
            by_cfg = {cfg: {d: only_sources(candidates_from(per_doc[d], p_doc, cfg[0], cfg[1], 10)) for d in susp}
                      for cfg in grid}
            cand, chosen = {}, []
            for f in F:
                rest = set(susp) - f
                cfg = max(grid, key=lambda c: f2(retrieval_scores({d: by_cfg[c][d] for d in rest}, subset(cases, rest))))
                chosen.append(cfg)
                cand.update({d: by_cfg[cfg][d] for d in f})
            R["retrieval"][pname][method] = dict(config_per_fold=chosen, **retrieval_scores(cand, cases))
            if method == "bm25":
                cands_bm25[pname] = cand
            s = R["retrieval"][pname][method]
            log(f"{pname:9s} {method:6s} pair recall {s['pair_recall']:.3f} precision {s['pair_precision']:.3f} "
                f"candidates {s['avg_candidates']:.2f}")
    with open(os.path.join(a.out, "candidates_bm25.json"), "w") as f:
        json.dump(cands_bm25, f)

    # ---- units of every needed pair, with saved Qwen2.5 scores where the unit was scored before
    saved = json.load(open(os.path.join(a.saved, "units.json")))
    qs = np.load(os.path.join(a.saved, "scores_qwen.npy"))
    known_score = {}
    for u, s in zip(saved, qs):
        pair = tuple(u["pair"]) if not isinstance(u["pair"], str) else tuple(eval(u["pair"]))
        known_score[(pair, int(u["so"]), int(u["s1"]))] = float(s)
    need = sorted(set(true_pairs) | {(d, r) for c in cands_bm25.values() for d, rs in c.items() for r in rs})
    all_units = {p: units_for_pair(susp[p[0]], src[p[1]]) for p in need}
    new = [(p, i) for p in need for i, u in enumerate(all_units[p]) if (p, u["so"], u["s1"]) not in known_score]
    log(f"{len(need)} pairs, {sum(len(v) for v in all_units.values())} units, {len(new)} not scored before")
    R["units"] = dict(pairs=len(need), units=sum(len(v) for v in all_units.values()), new_units=len(new))
    new_scores = {}
    if new:
        if a.no_llm:
            new_scores = {(p, i): float("nan") for p, i in new}
        else:
            from araplag.llm import Verifier
            v = Verifier("qwen", token=os.environ.get("HF_TOKEN") or None, log=log)
            s = v.score([all_units[p][i] for p, i in new])
            new_scores = {k: float(x) for k, x in zip(new, s)}
            del v
    units, keys, llm, lex = {}, {}, [], []
    for p in need:
        for i, u in enumerate(all_units[p]):
            keys.setdefault(p, []).append(len(llm))
            units.setdefault(p, []).append(u)
            s = known_score.get((p, u["so"], u["s1"]), new_scores.get((p, i)))
            llm.append(u["lex"] * 10 - 5 if s is None or s != s else s)
            lex.append(u["lex"])
    llm, lex = np.array(llm, dtype=np.float32), np.array(lex, dtype=np.float32)

    R["pipeline"] = {}
    for pname, cand in cands_bm25.items():
        cand_pairs = sorted({(d, r) for d, rs in cand.items() for r in rs})
        sub_keys = {p: keys[p] for p in set(true_pairs) | set(cand_pairs) if p in keys}
        sub_units = {p: units[p] for p in sub_keys}
        R["pipeline"][pname] = {}
        for name, (l1, l2) in (("lexical", (None, lex)), ("qwen+lexical", (llm, lex))):
            row, given, full = evaluate_frozen(sub_units, sub_keys, l1, l2, cases, F, true_pairs, cand_pairs)
            R["pipeline"][pname][name] = dict(
                pairs_given=round(row["pairs_given"]["plagdet"], 4),
                full_bm25={k: round(row["full_bm25"][k], 4) for k in ("precision", "recall", "granularity", "plagdet")},
                errors=error_breakdown(cases, full, sub_units, cand_pairs, true_pairs))
            log(f"{pname:9s} {name:13s} pairs given {row['pairs_given']['plagdet']:.3f} full {row['full_bm25']['plagdet']:.3f}"
                f"  {R['pipeline'][pname][name]['errors']}")
    with open(os.path.join(a.out, "harder_negatives.json"), "w") as f:
        json.dump(R, f, indent=1, default=float)
    log("done")


if __name__ == "__main__":
    main()
