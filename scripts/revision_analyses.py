"""Analyses added for the revision, all from the saved units and scores (no GPU).

    python scripts/revision_analyses.py --corpus ExAraCorpusPAN2015 --part test \
        --cands results/test/candidates_test.json \
        --runs results/test/llm_allam_qwen results/test/llm_llama results/test/llm_jais \
        --out results/test/revision

1. frozen      ranks and thresholds fitted on the tuning folds only, then frozen
2. grouped     the same with folds that keep source groups and near duplicate groups together
3. repeated    the cross-validation repeated with other fold assignments
4. bootstrap   resampling of groups instead of documents, and the manual paraphrases alone
5. errors      missed sources, missed windows, rejected units and wrong pairs in the full setting
6. aligners    precision, recall and granularity by obfuscation for sentence overlap and containment
"""
import argparse
import json
import os
import sys
import time
from collections import defaultdict

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

from araplag.corpus import load_corpus, find_part, subset
from araplag.plagdet import plagdet, by_obfuscation, per_document, plagdet_from_sums
from araplag.cv import folds, evaluate, evaluate_frozen, combine_with_lexical
from araplag.groups import document_groups, grouped_folds, cross_fold_overlap
from araplag.align import align_sentences, run_aligner
from araplag.errors import error_breakdown


def log(msg):
    print(time.strftime("%H:%M:%S"), msg, flush=True)


def load_run(path):
    saved = json.load(open(os.path.join(path, "units.json")))
    units, keys = {}, {}
    for j, u in enumerate(saved):
        u = {k: (v if k == "pair" else float(v)) for k, v in u.items()}
        u["pair"] = tuple(eval(u["pair"])) if isinstance(u["pair"], str) else tuple(u["pair"])
        for k in ("so", "s1", "ro", "r1"):
            u[k] = int(u[k])
        units.setdefault(u["pair"], []).append(u)
        keys.setdefault(u["pair"], []).append(j)
    lex = np.array([float(u["lex"]) for u in saved], dtype=np.float32)
    llms = {os.path.basename(f)[7:-4]: np.load(os.path.join(path, f))
            for f in sorted(os.listdir(path)) if f.startswith("scores_") and f.endswith(".npy")}
    return units, keys, lex, llms


def short(row):
    return {s: {k: round(v, 4) for k, v in row[s].items() if k in ("precision", "recall", "granularity", "plagdet")}
            for s in ("pairs_given", "full_bm25")}


def doc_sums(cases, dets, docs):
    st = per_document(cases, dets)
    return np.array([st[d] if d in st else np.zeros(6) for d in docs])


def bootstrap(a, b, clusters, n=2000, seed=0):
    """Difference of corpus level plagdet, resampling clusters of documents (rows of a and b are
    per document sums; clusters maps each row to its cluster). A cluster drawn twice counts twice."""
    ids = sorted(set(clusters))
    rows = defaultdict(list)
    for i, c in enumerate(clusters):
        rows[c].append(i)
    rows = [np.array(rows[c]) for c in ids]
    rng = np.random.default_rng(seed)
    obs = plagdet_from_sums(a.sum(0)) - plagdet_from_sums(b.sum(0))
    diffs = []
    for _ in range(n):
        pick = np.concatenate([rows[i] for i in rng.integers(0, len(rows), len(rows))])
        diffs.append(plagdet_from_sums(a[pick].sum(0)) - plagdet_from_sums(b[pick].sum(0)))
    diffs = np.array(diffs)
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    p = min(1.0, 2 * min((diffs <= 0).mean(), (diffs >= 0).mean()))
    return dict(diff=round(float(obs), 4), ci95=[round(float(lo), 4), round(float(hi), 4)], p_two_sided=float(p),
                clusters=len(rows))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", required=True)
    ap.add_argument("--part", default="test", choices=["test", "train"])
    ap.add_argument("--cands", required=True)
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--resamples", type=int, default=2000)
    ap.add_argument("--repeats", type=int, default=10)
    ap.add_argument("--skip_aligners", action="store_true")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    susp, src, cases = load_corpus(find_part(a.corpus, a.part))
    C = json.load(open(a.cands))
    C = C.get("bm25", C)
    true_pairs = sorted({(c["susp"], c["src"]) for c in cases})
    cand_pairs = sorted({(d, r) for d, rs in C.items() for r in rs})
    docs = sorted(susp)
    F0 = folds(susp)
    R = dict(part=a.part)

    # ---- groups and folds
    g_src = document_groups(susp, src, cases)
    g_dup = document_groups(susp, src, cases, near_duplicates=True)
    F_src, F_dup = grouped_folds(g_src), grouped_folds(g_dup)
    R["groups"] = {}
    for name, g, F in (("documents", {d: d for d in susp}, F0), ("source groups", g_src, F_src),
                       ("near duplicate groups", g_dup, F_dup)):
        sizes = sorted((sum(1 for v in g.values() if v == x) for x in set(g.values())), reverse=True)
        R["groups"][name] = dict(groups=len(sizes), largest=sizes[:5], fold_sizes=[len(f) for f in F],
                                 overlap_across_folds=cross_fold_overlap(susp, F))
        log(f"{name}: {len(sizes)} groups, largest {sizes[:3]}, folds {[len(f) for f in F]}, "
            f"overlap {R['groups'][name]['overlap_across_folds']}")
    with open(os.path.join(a.out, "folds.json"), "w") as f:
        json.dump({"documents": [sorted(x) for x in F0], "source_groups": [sorted(x) for x in F_src],
                   "near_duplicate_groups": [sorted(x) for x in F_dup],
                   "group_of_document": {"source": g_src, "near_duplicate": g_dup}}, f, indent=0)

    # ---- one entry per system: (run, llm scores or None)
    lexical_done = False
    systems = []
    for run in a.runs:
        units, keys, lex, llms = load_run(run)
        if not lexical_done:
            systems.append(("lexical", units, keys, None, lex))
            lexical_done = True
        for m, s in llms.items():
            systems.append((m, units, keys, s, None))
            systems.append((m + "+lexical", units, keys, s, lex))

    # ---- 1. original protocol against frozen ranks and thresholds
    R["frozen"], dets = {}, {}
    for name, units, keys, llm, lex in systems:
        if llm is not None and lex is not None:
            orig = combine_with_lexical(llm, lex)
        else:
            orig = llm if llm is not None else lex
        row0, _, _ = evaluate(units, keys, orig, cases, F0, true_pairs, cand_pairs)
        row1, given, full = evaluate_frozen(units, keys, llm, lex, cases, F0, true_pairs, cand_pairs)
        dets[name] = (given, full, units, keys)
        R["frozen"][name] = dict(original=short(row0), frozen=short(row1),
                                 frozen_by_obfuscation={s: {o: round(v["plagdet"], 4) for o, v in row1[s + "_by_obfuscation"].items()}
                                                        for s in ("pairs_given", "full_bm25")},
                                 config_per_fold=row1["config_per_fold"])
        log(f"{name:16s} original {row0['pairs_given']['plagdet']:.3f} / {row0['full_bm25']['plagdet']:.3f}"
            f"   frozen {row1['pairs_given']['plagdet']:.3f} / {row1['full_bm25']['plagdet']:.3f}")

    # ---- 4. bootstrap of the frozen results: documents, source groups, near duplicate groups
    R["bootstrap"] = {}
    for k, setting in ((0, "pairs_given"), (1, "full_bm25")):
        base = doc_sums(cases, dets["lexical"][k], docs)
        for name in dets:
            if not name.endswith("+lexical"):
                continue
            x = doc_sums(cases, dets[name][k], docs)
            R["bootstrap"][f"{setting}:{name} - lexical"] = {
                "documents": bootstrap(x, base, docs, a.resamples),
                "source groups": bootstrap(x, base, [g_src[d] for d in docs], a.resamples),
                "near duplicate groups": bootstrap(x, base, [g_dup[d] for d in docs], a.resamples)}
            r = R["bootstrap"][f"{setting}:{name} - lexical"]
            log(f"{setting:11s} {name:16s} {r['documents']['diff']:+.3f}  docs {r['documents']['ci95']}  "
                f"src {r['source groups']['ci95']}  dup {r['near duplicate groups']['ci95']}")

    # manual paraphrases alone (documents that contain them are resampled)
    para = [c for c in cases if c["obf"].startswith("manual") and "paraph" in c["obf"]]
    pdocs = sorted({c["susp"] for c in para})
    ppairs = {(c["susp"], c["src"]) for c in para}
    R["paraphrase"] = dict(cases=len(para), documents=len(pdocs))
    for k, setting in ((0, "pairs_given"), (1, "full_bm25")):
        pick = lambda ds: [d for d in ds if (d["susp"], d["src"]) in ppairs]
        base = doc_sums(para, pick(dets["lexical"][k]), pdocs)
        R["paraphrase"][setting] = {"lexical": round(plagdet(para, pick(dets["lexical"][k]))["plagdet"], 4)}
        for name in dets:
            if name.endswith("+lexical"):
                x = doc_sums(para, pick(dets[name][k]), pdocs)
                R["paraphrase"][setting][name] = dict(plagdet=round(plagdet(para, pick(dets[name][k]))["plagdet"], 4),
                                                      **bootstrap(x, base, pdocs, a.resamples))
    log(f"paraphrase: {R['paraphrase']}")

    # ---- 5. error breakdown in the full setting
    R["errors"] = {}
    for name in ("lexical",) + tuple(n for n in dets if n.endswith("+lexical")):
        given, full, units, keys = dets[name]
        R["errors"][name] = error_breakdown(cases, full, units, cand_pairs, true_pairs)
    log(f"errors: {R['errors']}")

    # ---- 2. grouped folds, and 3. repeated fold assignments
    best = max((n for n in dets if n.endswith("+lexical")), key=lambda n: R["frozen"][n]["frozen"]["full_bm25"]["plagdet"])
    R["best_fusion"] = best
    pick_sys = {n: s for n, *s in systems if n in ("lexical", best)}
    R["grouped"], R["repeated"] = {}, {}
    for label, F in (("source groups", F_src), ("near duplicate groups", F_dup)):
        R["grouped"][label] = {}
        got = {}
        for n, (units, keys, llm, lex) in pick_sys.items():
            row, g_, f_ = evaluate_frozen(units, keys, llm, lex, cases, F, true_pairs, cand_pairs)
            R["grouped"][label][n] = short(row)
            got[n] = (g_, f_)
        for k, setting in ((0, "pairs_given"), (1, "full_bm25")):
            x = doc_sums(cases, got[best][k], docs)
            b = doc_sums(cases, got["lexical"][k], docs)
            groups = g_src if label == "source groups" else g_dup
            R["grouped"][label][f"{setting}: {best} - lexical"] = bootstrap(x, b, [groups[d] for d in docs], a.resamples)
        log(f"grouped {label}: {R['grouped'][label]}")
    for label, make in (("random document folds", lambda s: folds(susp, seed=s)),
                        ("source group folds", lambda s: grouped_folds(g_src, seed=s)),
                        ("near duplicate group folds", lambda s: grouped_folds(g_dup, seed=s))):
        diffs = defaultdict(list)
        for s in range(1, a.repeats + 1):
            F = make(s)
            res = {}
            for n, (units, keys, llm, lex) in pick_sys.items():
                row, _, _ = evaluate_frozen(units, keys, llm, lex, cases, F, true_pairs, cand_pairs)
                res[n] = row
            for setting in ("pairs_given", "full_bm25"):
                diffs[setting].append(res[best][setting]["plagdet"] - res["lexical"][setting]["plagdet"])
                diffs[setting + ":lexical"].append(res["lexical"][setting]["plagdet"])
                diffs[setting + ":" + best].append(res[best][setting]["plagdet"])
        R["repeated"][label] = {k: dict(mean=round(float(np.mean(v)), 4), min=round(float(np.min(v)), 4),
                                        max=round(float(np.max(v)), 4), n=len(v)) for k, v in diffs.items()}
        log(f"repeated {label}: {R['repeated'][label]}")

    # ---- 6. sentence overlap against containment, by obfuscation, under the same folds
    if not a.skip_aligners:
        grid = [dict(theta=t, max_gap=g) for t in (0.2, 0.3, 0.4, 0.5) for g in (150, 300, 600)]
        fn = lambda d, r, **kw: align_sentences(susp[d], src[r], **kw)
        all_dets = [run_aligner(fn, true_pairs, **kw) for kw in grid]
        given, full = [], []
        for f in F0:
            rest = set(susp) - f
            i = max(range(len(grid)), key=lambda i: plagdet(subset(cases, rest), subset(all_dets[i], rest))["plagdet"])
            given += subset(all_dets[i], f)
            full += run_aligner(fn, [p for p in cand_pairs if p[0] in f], **grid[i])
        R["aligners"] = {}
        for name, (g_, f_) in (("sentence overlap", (given, full)), ("lexical containment", dets["lexical"][:2])):
            R["aligners"][name] = {s: {o: {k: round(v[k], 4) for k in ("precision", "recall", "granularity", "plagdet")}
                                       for o, v in {**by_obfuscation(cases, d), "all": plagdet(cases, d)}.items()}
                                   for s, d in (("pairs_given", g_), ("full_bm25", f_))}
        log(f"aligners: {json.dumps(R['aligners'])[:600]}")

    with open(os.path.join(a.out, "revision_analyses.json"), "w") as f:
        json.dump(R, f, indent=1, default=float)
    log("done")


if __name__ == "__main__":
    main()
