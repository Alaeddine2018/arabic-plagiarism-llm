"""Text of the saved units, rebuilt from the corpus and the offsets in units.json (the corpus text
itself is not redistributed in this repository).

    python scripts/unit_texts.py --corpus ExAraCorpusPAN2015 --part test \
        --units results/test/llm_allam_qwen/units.json --out unit_texts_test.jsonl

For each saved unit the window is rebuilt with the same code that produced it. When ties made the
original run pick another window (about 0.6% of units), the window is taken as the source sentences
that cover the saved source span, completed to three sentences.
"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

from araplag.corpus import load_corpus, find_part
from araplag.units import units_for_pair, source_sentences


def window_around(rtext, ro, r1, win=1):
    S = source_sentences(rtext)
    inside = [k for k, (a, b, _) in enumerate(S) if a < r1 and b > ro] or \
             [min(range(len(S)), key=lambda k: abs(S[k][0] - ro))]
    lo, hi = min(inside), max(inside)
    while hi - lo < 2 * win:
        if lo > 0:
            lo -= 1
        if hi - lo < 2 * win and hi < len(S) - 1:
            hi += 1
        if lo == 0 and hi == len(S) - 1:
            break
    return rtext[S[lo][0]:S[hi][1]]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", required=True)
    ap.add_argument("--part", default="test", choices=["test", "train"])
    ap.add_argument("--units", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    susp, src, _ = load_corpus(find_part(a.corpus, a.part))
    saved = json.load(open(a.units))
    rebuilt, same = {}, 0
    with open(a.out, "w", encoding="utf-8") as f:
        for u in saved:
            pair = tuple(u["pair"]) if not isinstance(u["pair"], str) else tuple(eval(u["pair"]))
            so, s1, ro, r1 = (int(u[k]) for k in ("so", "s1", "ro", "r1"))
            if pair not in rebuilt:
                rebuilt[pair] = {(x["so"], x["s1"]): x for x in units_for_pair(susp[pair[0]], src[pair[1]])}
            x = rebuilt[pair].get((so, s1))
            if x is not None and (x["ro"], x["r1"]) == (ro, r1):
                b, same = x["b_text"], same + 1
            else:
                b = window_around(src[pair[1]], ro, r1)
            f.write(json.dumps(dict(a=susp[pair[0]][so:s1], b=b), ensure_ascii=False) + "\n")
    print(f"{len(saved)} units, {same} windows rebuilt exactly, {len(saved) - same} from the saved span")


if __name__ == "__main__":
    main()
