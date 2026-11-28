"""PAN plagdet (Potthast et al., 2010), as used in PAN and AraPlagDet 2015.

Precision and recall are macro-averaged over detections and cases at the character level,
counting characters of both the suspicious and the source document. A detection detects a
case only if they overlap in both documents. Granularity is the mean number of detections
per detected case, and plagdet = F1 / log2(1 + granularity).
"""
import math
from collections import defaultdict


def overlap(a0, a1, b0, b1):
    return max(0, min(a1, b1) - max(a0, b0))


def union_length(intervals):
    total, cur = 0, None
    for s, e in sorted(i for i in intervals if i[1] > i[0]):
        if cur is None or s > cur[1]:
            if cur:
                total += cur[1] - cur[0]
            cur = [s, e]
        else:
            cur[1] = max(cur[1], e)
    return total + (cur[1] - cur[0] if cur else 0)


def _matches(cases, dets):
    """For every case: the parts of it covered by detections; for every detection: the parts of cases it covers."""
    by_pair = defaultdict(list)
    for j, d in enumerate(dets):
        by_pair[(d["susp"], d["src"])].append(j)
    case_hits, det_hits = [], defaultdict(list)
    for c in cases:
        hits = []
        for j in by_pair.get((c["susp"], c["src"]), ()):
            d = dets[j]
            if overlap(c["so"], c["so"] + c["sl"], d["so"], d["so"] + d["sl"]) > 0 and \
                    overlap(c["ro"], c["ro"] + c["rl"], d["ro"], d["ro"] + d["rl"]) > 0:
                s = (max(c["so"], d["so"]), min(c["so"] + c["sl"], d["so"] + d["sl"]))
                r = (max(c["ro"], d["ro"]), min(c["ro"] + c["rl"], d["ro"] + d["rl"]))
                hits.append((s, r))
                det_hits[j].append((s, r))
        case_hits.append(hits)
    return case_hits, det_hits


def _case_recall(c, hits):
    return (union_length([h[0] for h in hits]) + union_length([h[1] for h in hits])) / (c["sl"] + c["rl"])


def _det_precision(d, hits):
    return (union_length([h[0] for h in hits]) + union_length([h[1] for h in hits])) / max(d["sl"] + d["rl"], 1)


def plagdet(cases, dets):
    case_hits, det_hits = _matches(cases, dets)
    rec = [_case_recall(c, h) for c, h in zip(cases, case_hits)]
    detected = [len(h) for h in case_hits if h]
    prec = [_det_precision(d, det_hits.get(j, [])) for j, d in enumerate(dets)]
    P = sum(prec) / len(prec) if prec else 0.0
    R = sum(rec) / len(rec) if rec else 0.0
    G = sum(detected) / len(detected) if detected else 1.0
    F = 2 * P * R / (P + R) if P + R else 0.0
    return dict(precision=P, recall=R, granularity=G, plagdet=F / math.log2(1 + G),
                n_cases=len(cases), n_dets=len(dets))


def by_obfuscation(cases, dets):
    out = {}
    for o in sorted({c["obf"] for c in cases}):
        cs = [c for c in cases if c["obf"] == o]
        pairs = {(c["susp"], c["src"]) for c in cs}
        out[o] = plagdet(cs, [d for d in dets if (d["susp"], d["src"]) in pairs])
    return out


def per_document(cases, dets):
    """Sums needed to recompute plagdet on any set of suspicious documents (used by the bootstrap):
    [sum of case recall, cases, sum of detection precision, detections, detections of detected cases,
    detected cases]."""
    stats = defaultdict(lambda: [0.0] * 6)
    case_hits, det_hits = _matches(cases, dets)
    for c, h in zip(cases, case_hits):
        x = stats[c["susp"]]
        x[0] += _case_recall(c, h)
        x[1] += 1
        if h:
            x[4] += len(h)
            x[5] += 1
    for j, d in enumerate(dets):
        x = stats[d["susp"]]
        x[2] += _det_precision(d, det_hits.get(j, []))
        x[3] += 1
    return stats


def plagdet_from_sums(v):
    R = v[0] / v[1]
    P = v[2] / v[3] if v[3] else 0
    G = v[4] / v[5] if v[5] else 1
    F = 2 * P * R / (P + R) if P + R else 0
    return F / math.log2(1 + G)
