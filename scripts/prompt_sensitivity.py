"""Prompt and verbalizer check, fixed before running: the four LLMs score the same random sample of
units with three prompts, and the answer is read with three verbalizers.

    python scripts/prompt_sensitivity.py --texts unit_texts_test.jsonl --model qwen --out sens

Prompts
  ar1  the prompt of the paper (Arabic)
  ar2  a shorter Arabic wording of the same question
  en   the English translation of the paper prompt
Verbalizers (read from the same forward pass)
  both  Arabic and English yes / no tokens (the paper)
  ar    Arabic tokens only
  en    English tokens only
For each prompt the file <model>_<prompt>.npy holds four columns per unit: log P of the Arabic yes
tokens, Arabic no tokens, English yes tokens and English no tokens.
"""
import argparse
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

from araplag.llm import Verifier, PROMPT, JAIS_TEMPLATE, cut

PROMPTS = {
    "ar1": PROMPT,
    "ar2": "اقرأ النصين. هل أُخذ محتوى النص (أ) من النص (ب)، حتى لو تغيّرت صياغته أو ترتيب كلماته؟ أجب بنعم أو لا فقط.\n\n(أ): {a}\n\n(ب): {b}",
    "en": ("Was passage (A) taken from passage (B), whether copied word for word, rephrased, with its words or phrases "
           "reordered, or with some words replaced by synonyms? Answer with one word only: yes or no.\n\n(A): {a}\n\n(B): {b}"),
}


def sample(n_units, n, seed=0):
    return np.sort(np.random.default_rng(seed).choice(n_units, n, replace=False))


class Probe(Verifier):
    def groups(self):
        first = lambda words: sorted({self.tok.encode(w, add_special_tokens=False)[0] for w in words})
        return [first(["نعم", " نعم"]), first(["لا", " لا"]), first(["Yes", " Yes", "yes", " yes"]),
                first(["No", " No", "no", " no"])]

    def text(self, template, a, b):
        q = template.format(a=cut(a, 70), b=cut(b, 150))
        if self.key == "jais":
            return JAIS_TEMPLATE.format(q=q)
        if self.chat:
            return self.tok.apply_chat_template([{"role": "user", "content": q}], tokenize=False, add_generation_prompt=True)
        return q

    def logprobs(self, template, rows, max_tokens=6144, max_batch=32):
        torch = self.torch
        G = self.groups()
        texts = [self.text(template, r["a"], r["b"]) for r in rows]
        lens = [len(self.tok.encode(t, add_special_tokens=False)) for t in texts]
        order = np.argsort(lens)[::-1]
        out = np.zeros((len(texts), 4), dtype=np.float32)
        dev = next(self.m.parameters()).device
        i = 0
        while i < len(order):
            bs = max(1, min(max_batch, max_tokens // (lens[order[i]] + 8)))
            idx = order[i:i + bs]
            enc = self.tok([texts[j] for j in idx], return_tensors="pt", padding=True,
                           add_special_tokens=not self.chat).to(dev)
            with torch.no_grad():
                try:
                    logits = self.m(**enc, logits_to_keep=1).logits[:, -1, :]
                except TypeError:
                    logits = self.m(**enc).logits[:, -1, :]
                lp = torch.log_softmax(logits.float(), -1)
                out[idx] = torch.stack([torch.logsumexp(lp[:, g], -1) for g in G], 1).cpu().numpy()
            i += bs
        return out, G


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--texts", required=True)
    ap.add_argument("--model", required=True, choices=["allam", "qwen", "llama", "jais"])
    ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, default=3000)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    rows = [json.loads(l) for l in open(a.texts, encoding="utf-8")]
    idx = sample(len(rows), a.n)
    np.save(os.path.join(a.out, "sample_index.npy"), idx)
    rows = [rows[i] for i in idx]
    v = Probe(a.model, token=os.environ.get("HF_TOKEN") or None)
    info = {}
    for name, template in PROMPTS.items():
        t0 = time.time()
        lp, G = v.logprobs(template, rows)
        np.save(os.path.join(a.out, f"{a.model}_{name}.npy"), lp)
        info[name] = dict(seconds=round(time.time() - t0), token_ids=G)
        print(f"{a.model} {name}: {len(rows)} units in {time.time() - t0:.0f}s, token groups {G}", flush=True)
    with open(os.path.join(a.out, f"{a.model}_info.json"), "w") as f:
        json.dump(info, f)


if __name__ == "__main__":
    main()
