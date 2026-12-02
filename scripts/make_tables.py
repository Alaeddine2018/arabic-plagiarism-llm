"""Tables 2 to 10 of the paper, printed in Markdown from the saved result files (no corpus, no GPU).

    python scripts/make_tables.py --results results

Tables 2 to 4 come from results_step1_<part>.json, Tables 5 to 8 from the results_step2.json and
significance.json files of the LLM runs, Table 9 adds the published values, and Table 10 repeats
Tables 4, 5 and 8 on the training part. Tables 11 to 14 of the revision are printed from
revision/revision_analyses.json when it exists.
"""
import argparse
import glob
import json
import os

ORDER = ["none", "word shuffling", "phrase shuffling", "manual synonym substitution", "manual paraphrasing"]
NAMES = {"lexical": "Lexical containment", "allam": "ALLaM-7B", "qwen": "Qwen2.5-7B", "llama": "Llama-3.1-8B",
         "jais": "Jais-6.7B", "oracle_units": "Oracle reference"}


def name(k):
    return NAMES[k] if "+" not in k else NAMES[k.split("+")[0]] + " + lexical"


def md(title, header, rows):
    print(f"\n{title}\n")
    print("| " + " | ".join(header) + " |")
    print("|" + "---|" * len(header))
    for r in rows:
        print("| " + " | ".join(str(x) for x in r) + " |")


def f3(x):
    return f"{x:.3f}"


def load_part(root, part):
    s1 = json.load(open(os.path.join(root, part, f"results_step1_{part}.json")))
    res, auc, sig = {}, {}, {}
    for run in sorted(glob.glob(os.path.join(root, part, "llm_*"))):
        r2 = json.load(open(os.path.join(run, "results_step2.json")))
        for k, v in r2["results"].items():
            res.setdefault(k, v)          # the lexical score and the oracle are taken from the first run
        for k, v in r2["unit_auc"].items():
            auc.setdefault(k, (v, r2.get("pair_judgment_auc", {}).get(k)))
        f = os.path.join(run, "significance.json")
        if os.path.exists(f):
            sig.update(json.load(open(f))["bootstrap"])
    return s1, res, auc, sig


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results")
    a = ap.parse_args()

    s1, res, auc, sig = load_part(a.results, "test")
    rows = []
    for m in ("bm25", "dense", "hybrid"):
        r = s1["retrieval"][m]
        cfg = sorted({tuple(c) for c in s1["retrieval_config_per_fold"][m]})
        rows.append([m, f3(r["pair_recall"]), f3(r["pair_precision"]), f"{r['avg_candidates']:.2f}", "; ".join(map(str, cfg))])
    md("Table 2. Source retrieval (test part)", ["Retriever", "Pair recall", "Pair precision", "Candidates", "(k, v)"], rows)
    md("Table 3. Cases whose source is retrieved, by obfuscation", ["Retriever"] + ORDER,
       [[m] + [f3(s1["retrieval"][m]["case_recall_by_obfuscation"][o]) for o in ORDER] for m in ("bm25", "dense", "hybrid")])
    rows = []
    for k, x in s1["alignment"].items():
        pg = x["pairs_given"]
        rows.append([k, f3(pg["precision"]), f3(pg["recall"]), f3(pg["granularity"]), f3(pg["plagdet"])] +
                    [f3(x[f"full_{m}"]["plagdet"]) for m in ("bm25", "dense", "hybrid")])
    md("Table 4. Classical aligners", ["Aligner", "P", "R", "G", "known", "BM25", "dense", "hybrid"], rows)
    keys = ["lexical", "allam", "qwen", "llama", "jais", "allam+lexical", "qwen+lexical", "llama+lexical", "jais+lexical", "oracle_units"]
    rows = []
    for k in keys:
        if k in res:
            g, f = res[k]["pairs_given"], res[k]["full_bm25"]
            rows.append([name(k)] + [f3(g[z]) for z in ("precision", "recall", "granularity", "plagdet")] +
                        [f3(f[z]) for z in ("precision", "recall", "granularity", "plagdet")])
    md("Table 5. Units and windows: known sources, then BM25 candidates", ["Score", "P", "R", "G", "plagdet", "P", "R", "G", "plagdet"], rows)
    md("Table 6. AUC of units and of candidate pairs", ["Score", "Unit AUC", "Pair AUC"],
       [[name(k), f3(v), f3(p) if p is not None else "-"] for k, (v, p) in auc.items()])
    md("Table 7. plagdet by obfuscation", ["Obfuscation", "Lexical", "ALLaM + lexical", "Qwen2.5 + lexical", "Lexical (BM25)", "Qwen2.5 + lexical (BM25)"],
       [[o, f3(res["lexical"]["pairs_given_by_obfuscation"][o]["plagdet"]), f3(res["allam+lexical"]["pairs_given_by_obfuscation"][o]["plagdet"]),
         f3(res["qwen+lexical"]["pairs_given_by_obfuscation"][o]["plagdet"]), f3(res["lexical"]["full_bm25_by_obfuscation"][o]["plagdet"]),
         f3(res["qwen+lexical"]["full_bm25_by_obfuscation"][o]["plagdet"])] for o in ORDER])
    md("Table 8. Paired bootstrap against the lexical score", ["Comparison", "Difference", "95% interval", "p"],
       [[k, f"{v['diff']:+.3f}", f"[{v['ci95'][0]:+.3f}, {v['ci95'][1]:+.3f}]", f"{v['p_two_sided']:.4f}"] for k, v in sig.items()])
    q = res["qwen+lexical"]
    md("Table 9. Rows of this work in the comparison with published results", ["System", "P", "R", "G", "plagdet"],
       [["Qwen2.5 + lexical, known sources", f3(q["pairs_given"]["precision"]), f3(q["pairs_given"]["recall"]),
         f3(q["pairs_given"]["granularity"]), f3(q["pairs_given"]["plagdet"])],
        ["Qwen2.5 + lexical, full", f3(q["full_bm25"]["precision"]), f3(q["full_bm25"]["recall"]),
         f3(q["full_bm25"]["granularity"]), f3(q["full_bm25"]["plagdet"])]])

    t1, tres, _, tsig = load_part(a.results, "train")
    rows = []
    so = t1["alignment"]["sentence-overlap"]
    rows.append(["Sentence overlap", f3(so["pairs_given"]["plagdet"]), f3(so["full_bm25"]["plagdet"]), "-"])
    for k in ["lexical", "allam+lexical", "qwen+lexical", "llama+lexical", "jais+lexical", "oracle_units"]:
        b = tsig.get(f"full_bm25:{k} - lexical")
        rows.append([name(k), f3(tres[k]["pairs_given"]["plagdet"]), f3(tres[k]["full_bm25"]["plagdet"]),
                     f"{b['diff']:+.3f} (p = {b['p_two_sided']:.4f})" if b else "-"])
    md("Table 10. Training part", ["Method", "known", "full", "difference (full)"], rows)

    for part in ("test", "train"):
        f = os.path.join(a.results, part, "revision", "revision_analyses.json")
        if not os.path.exists(f):
            continue
        R = json.load(open(f))
        md(f"Table 11 ({part}). Paper protocol against frozen ranks and thresholds", ["System", "known: paper", "known: frozen", "full: paper", "full: frozen"],
           [[name(k), f3(v["original"]["pairs_given"]["plagdet"]), f3(v["frozen"]["pairs_given"]["plagdet"]),
             f3(v["original"]["full_bm25"]["plagdet"]), f3(v["frozen"]["full_bm25"]["plagdet"])] for k, v in R["frozen"].items()])
        rows = []
        for g, x in R["grouped"].items():
            d = x["full_bm25: qwen+lexical - lexical"]
            rows.append([g, R["groups"][g]["groups"], f3(x["lexical"]["full_bm25"]["plagdet"]), f3(x["qwen+lexical"]["full_bm25"]["plagdet"]),
                         f"{d['diff']:+.3f} [{d['ci95'][0]:+.3f}, {d['ci95'][1]:+.3f}]"])
        md(f"Table 12 ({part}). Grouped folds", ["Folds", "Groups", "Lexical (full)", "Qwen2.5 + lexical (full)", "Difference"], rows)


if __name__ == "__main__":
    main()
