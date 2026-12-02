"""Scores of the saved units by Arabic semantic models, written next to the LLM scores so that they
go through exactly the same thresholds, folds and fusion (scripts/revision_analyses.py).

    python scripts/semantic_scores.py --texts unit_texts_test.jsonl --out results/test/semantic

Models (no fine-tuning):
  gate    Omartificial-Intelligence-Space/GATE-AraBert-v1, Arabic sentence embeddings, cosine
  bgem3   BAAI/bge-m3, multilingual dense embeddings, cosine
  rerank  BAAI/bge-reranker-v2-m3, cross-encoder relevance score of the pair
The unit is cut at 70 words and the window at 150 words, as for the LLMs.
"""
import argparse
import json
import os
import time

import numpy as np

MODELS = {"gate": "Omartificial-Intelligence-Space/GATE-AraBert-v1",
          "bgem3": "BAAI/bge-m3",
          "rerank": "BAAI/bge-reranker-v2-m3"}


def cut(text, n):
    return " ".join(text.split()[:n])


def cosine_scores(name, A, B, batch):
    from sentence_transformers import SentenceTransformer
    m = SentenceTransformer(name, device="cuda")
    m.half()
    ea = m.encode(A, batch_size=batch, normalize_embeddings=True, convert_to_numpy=True, show_progress_bar=False)
    eb = m.encode(B, batch_size=batch, normalize_embeddings=True, convert_to_numpy=True, show_progress_bar=False)
    return (ea * eb).sum(1).astype(np.float32)


def rerank_scores(name, A, B, batch):
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(name)
    m = AutoModelForSequenceClassification.from_pretrained(name, torch_dtype=torch.float16).cuda().eval()
    out = np.zeros(len(A), dtype=np.float32)
    order = np.argsort([len(a) + len(b) for a, b in zip(A, B)])[::-1]
    for i in range(0, len(order), batch):
        idx = order[i:i + batch]
        enc = tok([A[j] for j in idx], [B[j] for j in idx], padding=True, truncation=True, max_length=512,
                  return_tensors="pt").to("cuda")
        with torch.no_grad():
            out[idx] = m(**enc).logits.view(-1).float().cpu().numpy()
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--texts", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--models", default="gate,bgem3,rerank")
    ap.add_argument("--limit", type=int, default=0, help="first n units only (quick check)")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    rows = [json.loads(l) for l in open(a.texts, encoding="utf-8")]
    if a.limit:
        rows = rows[:a.limit]
    A = [cut(r["a"], 70) for r in rows]
    B = [cut(r["b"], 150) for r in rows]
    for key in a.models.split(","):
        t0 = time.time()
        if key == "rerank":
            s = rerank_scores(MODELS[key], A, B, 32)
        else:
            s = cosine_scores(MODELS[key], A, B, 64)
        np.save(os.path.join(a.out, f"scores_{key}.npy"), s)
        print(f"{key}: {MODELS[key]}, {len(s)} units, {time.time() - t0:.0f}s, mean {s.mean():.3f}", flush=True)


if __name__ == "__main__":
    main()
