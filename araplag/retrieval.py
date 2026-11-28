"""Source retrieval: the source documents are mixed with Arabic Wikipedia articles, cut into
passages, and each suspicious document is queried chunk by chunk."""
import time
from collections import Counter, defaultdict

import numpy as np

from .text import word_spans, content_words, shingles


def load_wikipedia(n, known_sources, max_chars=6000, log=print):
    """First n articles of at least 1,500 characters from the wikimedia/wikipedia 20231101.ar dump,
    cut to max_chars. Articles sharing three or more eight-word shingles with an AraPlagDet source
    are left out, so a distractor can never be a real source."""
    from datasets import load_dataset
    ds = load_dataset("wikimedia/wikipedia", "20231101.ar", split="train", streaming=True)
    known = set()
    for t in known_sources:
        known |= shingles(t)
    docs, removed = {}, 0
    for ex in ds:
        t = ex["text"]
        if len(t) < 1500:
            continue
        t = t[:max_chars]
        if len(shingles(t) & known) >= 3:
            removed += 1
            continue
        docs[f"wiki/{ex['id']}"] = t
        if len(docs) >= n:
            break
    log(f"Wikipedia: {len(docs)} articles kept, {removed} left out because they overlap a source")
    return docs, removed


def passages(text, size=150):
    w = [x for x, _, _ in content_words(word_spans(text))]
    return [w[i:i + size] for i in range(0, max(1, len(w)), size)] or [[]]


def query_chunks(text, size=60):
    # chunks of 60 content words with 50% overlap
    w = [x for x, _, _ in content_words(word_spans(text))]
    return [w[i:i + size] for i in range(0, max(1, len(w) - size // 2), size // 2)] or [w]


class BM25:
    """BM25 (k1 = 1.2, b = 0.75) on a sparse matrix, fast enough for ~10^6 passages."""

    def __init__(self, docs_tokens, k1=1.2, b=0.75):
        from sklearn.feature_extraction.text import CountVectorizer
        self.vec = CountVectorizer(analyzer=lambda x: x, min_df=1)
        tf = self.vec.fit_transform(docs_tokens).tocsr().astype(np.float32)
        n = tf.shape[0]
        df = np.bincount(tf.indices, minlength=tf.shape[1])
        idf = np.log(1 + (n - df + .5) / (df + .5)).astype(np.float32)
        dl = np.asarray(tf.sum(1)).ravel()
        rows = np.repeat(np.arange(n), np.diff(tf.indptr))
        f = tf.data
        tf.data = idf[tf.indices] * f * (k1 + 1) / (f + k1 * (1 - b + b * dl[rows] / dl.mean()))
        self.W = tf.T.tocsr()

    def topk(self, queries, k):
        from sklearn.preprocessing import binarize
        Q = binarize(self.vec.transform(queries)).astype(np.float32)
        out = []
        for i in range(0, Q.shape[0], 64):
            S = (Q[i:i + 64] @ self.W).toarray()
            idx = np.argpartition(-S, min(k, S.shape[1] - 1), axis=1)[:, :k]
            for r, row in enumerate(idx):
                order = row[np.argsort(-S[r, row])]
                out.append([(int(j), float(S[r, j])) for j in order if S[r, j] > 0])
        return out


class DenseEncoder:
    """multilingual-e5-base with mean pooling and the 'query: ' / 'passage: ' prefixes."""

    def __init__(self, name="intfloat/multilingual-e5-base"):
        import torch
        from transformers import AutoModel, AutoTokenizer
        self.torch = torch
        self.dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.tok = AutoTokenizer.from_pretrained(name)
        model = AutoModel.from_pretrained(name)
        self.m = model.to(self.dev).eval().half() if self.dev.type == "cuda" else model.eval()

    def encode(self, texts, prefix, bs=128, max_len=256):
        torch = self.torch
        out = []
        for i in range(0, len(texts), bs):
            e = self.tok([prefix + t for t in texts[i:i + bs]], truncation=True, max_length=max_len,
                         padding=True, return_tensors="pt").to(self.dev)
            with torch.no_grad():
                h = self.m(**e).last_hidden_state
            a = e["attention_mask"].unsqueeze(-1).to(h.dtype)
            v = torch.nn.functional.normalize(((h * a).sum(1) / a.sum(1)).float(), dim=-1)
            out.append(v.half())
        return torch.cat(out)

    def topk(self, passage_vectors, queries, k):
        torch = self.torch
        Q = self.encode(queries, "query: ")
        out = []
        for i in range(0, Q.shape[0], 256):
            v, j = torch.topk((Q[i:i + 256] @ passage_vectors.T).float(), k, dim=1)
            out += [[(int(a), float(b)) for a, b in zip(jj.tolist(), vv.tolist())] for jj, vv in zip(j.cpu(), v.cpu())]
        return out


def reciprocal_rank_fusion(lists, k=60):
    scores = defaultdict(float)
    for hits in lists:
        for r, (j, _) in enumerate(hits):
            scores[j] += 1 / (k + r + 1)
    return sorted(scores.items(), key=lambda x: -x[1])


def candidates_from(hits_per_chunk, passage_doc, top_k, min_votes, max_cand):
    """Documents ranked by the number of query chunks that found one of their passages in the
    top_k (ties: sum of reciprocal ranks); documents with fewer than min_votes chunks are dropped."""
    votes, rr = Counter(), Counter()
    for hits in hits_per_chunk:
        seen = set()
        for r, (j, _) in enumerate(hits[:top_k]):
            d = passage_doc[j]
            if d in seen:
                continue
            seen.add(d)
            votes[d] += 1
            rr[d] += 1 / (r + 1)
    ranked = sorted(votes, key=lambda d: (-votes[d], -rr[d]))
    return [d for d in ranked if votes[d] >= min_votes][:max_cand]


def retrieval_scores(cand, cases):
    true = defaultdict(set)
    for c in cases:
        true[c["susp"]].add(c["src"])
    tp = sum(len(true[d] & set(v)) for d, v in cand.items())
    n_true = sum(len(v) for v in true.values())
    n_ret = sum(len(v) for v in cand.values())
    by_obf = defaultdict(list)
    for c in cases:
        by_obf[c["obf"]].append(c["src"] in cand.get(c["susp"], []))
    return dict(pair_recall=tp / max(n_true, 1), pair_precision=tp / max(n_ret, 1),
                avg_candidates=n_ret / max(len(cand), 1),
                case_recall_by_obfuscation={k: float(np.mean(v)) for k, v in by_obf.items()})


def f2(s):
    # recall weighted four times: wrong candidates are rejected later by the alignment step
    p, r = s["pair_precision"], s["pair_recall"]
    return 5 * p * r / max(4 * p + r, 1e-9)
