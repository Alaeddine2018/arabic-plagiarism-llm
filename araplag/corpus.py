import glob
import os
import re

N_SUSPICIOUS = {"test": 601, "train": 607}


def read(path):
    # default newline handling, which is what the annotation offsets assume
    with open(path, encoding="utf-8") as f:
        return f.read()


def load_corpus(root):
    """Suspicious documents, source documents and plagiarism cases of one AraPlagDet part."""
    susp = {os.path.basename(p): read(p) for p in glob.glob(os.path.join(root, "suspicious-documents", "*.txt"))}
    src = {os.path.basename(p): read(p) for p in glob.glob(os.path.join(root, "source-documents", "*.txt"))}
    cases = []
    for f in sorted(glob.glob(os.path.join(root, "plagiarism-annotation", "**", "*.xml"), recursive=True)):
        t = read(f)
        doc = re.search(r'reference="([^"]+)"', t).group(1)
        for m in re.finditer(r"<feature [^>]*/>", t):
            a = dict(re.findall(r'(\w+)="([^"]*)"', m.group(0)))
            if "source_reference" not in a:
                continue
            cases.append(dict(susp=doc, src=a["source_reference"],
                              so=int(a["this_offset"]), sl=int(a["this_length"]),
                              ro=int(a["source_offset"]), rl=int(a["source_length"]),
                              obf=a.get("obfuscation", ""), type=a.get("type", "")))
    return susp, src, cases


def find_part(root, part):
    """Folder of the training or test part, recognised by its number of suspicious documents."""
    for d, sub, _ in os.walk(root, followlinks=True):
        if "suspicious-documents" in sub and \
                len(os.listdir(os.path.join(d, "suspicious-documents"))) == N_SUSPICIOUS[part]:
            return d
    raise FileNotFoundError(f"no {part} part (with {N_SUSPICIOUS[part]} suspicious documents) under {root}")


def subset(rows, docs):
    """Cases or detections whose suspicious document is in docs."""
    return [x for x in rows if x["susp"] in docs]
