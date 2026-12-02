"""Where the cases and detections of the full setting go."""
from collections import defaultdict

from .plagdet import _matches


def error_breakdown(cases, dets, units, cand_pairs, true_pairs):
    """Cases: detected, source not retrieved, no unit over the case, or units rejected.
    Detections: correct, on a wrong source pair, or on a true pair but outside every case."""
    cand = set(cand_pairs)
    case_hits, det_hits = _matches(cases, dets)
    out = defaultdict(int)
    for c, h in zip(cases, case_hits):
        p = (c["susp"], c["src"])
        if p not in cand:
            out["case_missed_source"] += 1
            continue
        over = [u for u in units.get(p, []) if u["so"] < c["so"] + c["sl"] and u["s1"] > c["so"]
                and u["ro"] < c["ro"] + c["rl"] and u["r1"] > c["ro"]]
        if h:
            out["case_detected"] += 1
        elif not over:
            out["case_missed_window"] += 1
        else:
            out["case_units_rejected"] += 1
    true = set(true_pairs)
    for j, d in enumerate(dets):
        if (d["susp"], d["src"]) not in true:
            out["det_wrong_pair"] += 1
        elif det_hits.get(j):
            out["det_correct"] += 1
        else:
            out["det_true_pair_no_case"] += 1
    out["cases"] = len(cases)
    out["detections"] = len(dets)
    return dict(out)
