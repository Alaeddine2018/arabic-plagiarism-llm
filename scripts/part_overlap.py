"""How much text the training and test parts of AraPlagDet share (Section 3 of the paper).

Texts are compared through their sequences of eight normalized words.

    python scripts/part_overlap.py --corpus ExAraCorpusPAN2015
"""
import argparse
import hashlib
import json
import os
import sys
from collections import Counter, defaultdict

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

from araplag.corpus import load_corpus, find_part
from araplag.text import shingles


def hashed_shingles(text):
    return {hash(x) for x in shingles(text)}


def index(docs):
    inv = defaultdict(set)
    for name, sh in docs.items():
        for h in sh:
            inv[h].add(name)
    return inv


def best_single_share(sh, inv, exclude=None):
    """Largest share of sh found in one single document of the index."""
    c = Counter(d for h in sh for d in inv.get(h, ()) if d != exclude)
    return max(c.values()) / len(sh) if c and sh else 0.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", required=True)
    a = ap.parse_args()

    tr_susp, tr_src, tr_cases = load_corpus(find_part(a.corpus, "train"))
    te_susp, te_src, te_cases = load_corpus(find_part(a.corpus, "test"))
    md5 = lambda t: hashlib.md5(t.encode("utf-8")).hexdigest()
    out = dict(train=dict(suspicious=len(tr_susp), sources=len(tr_src), cases=len(tr_cases)),
               test=dict(suspicious=len(te_susp), sources=len(te_src), cases=len(te_cases)))

    out["identical_suspicious"] = len({md5(t) for t in tr_susp.values()} & {md5(t) for t in te_susp.values()})
    train_md5 = {md5(t) for t in tr_src.values()}
    out["test_sources_identical_to_a_training_source"] = sum(md5(t) in train_md5 for t in te_src.values())

    TR = {k: hashed_shingles(t) for k, t in tr_src.items()}
    TS = {k: hashed_shingles(t) for k, t in tr_susp.items()}
    ER = {k: hashed_shingles(t) for k, t in te_src.items()}
    ES = {k: hashed_shingles(t) for k, t in te_susp.items()}

    inv_tr_src = index(TR)
    shares = np.array([best_single_share(s, inv_tr_src) for s in ER.values()])
    out["test_sources_sharing_90pct_with_one_training_source"] = int((shares >= 0.9).sum())

    train_src_text = set().union(*TR.values())
    train_all_text = train_src_text | set().union(*TS.values())
    in_src = np.array([len(s & train_src_text) / len(s) for s in ES.values() if s])
    in_all = np.array([len(s & train_all_text) / len(s) for s in ES.values() if s])
    out["test_suspicious_mean_share_in_training_sources"] = float(in_src.mean())
    out["test_suspicious_with_half_their_text_in_training_part"] = int((in_all >= 0.5).sum())

    n = 0
    for c in te_cases:
        sh = hashed_shingles(te_src[c["src"]][c["ro"]:c["ro"] + c["rl"]])
        n += bool(sh) and len(sh & train_src_text) / len(sh) >= 0.5
    out["test_cases_whose_source_passage_is_in_training_sources"] = n

    for part, docs in (("test", ES), ("train", TS)):
        inv = index(docs)
        out[f"{part}_suspicious_sharing_half_with_another_of_the_part"] = sum(
            best_single_share(s, inv, exclude=k) >= 0.5 for k, s in docs.items() if s)

    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
