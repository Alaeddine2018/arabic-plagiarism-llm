# Arabic plagiarism detection with LLMs as sentence verifiers

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24632976.svg)](https://doi.org/10.5281/zenodo.24632976)

Code and results for the paper

> M. E.-F. Saidi, M. A. Abderrahim. *Arabic Plagiarism Detection from Source Retrieval to Passage
> Localization with Large Language Models as Sentence Verifiers*. Submitted to the International
> Journal of Intelligent Engineering and Systems.

The pipeline works on the training and test parts of the AraPlagDet / ExAra corpus (FIRE 2015):

1. **Source retrieval.** The source documents are mixed with 100,000 Arabic Wikipedia articles.
   Each suspicious document is cut into chunks, and each chunk is a BM25 query (also dense e5 and a
   hybrid of both).
2. **Units.** Each sentence of the suspicious document is paired with the window of the candidate
   source that contains most of its words.
3. **Verification.** An instruction-tuned LLM is asked whether the sentence was taken from the
   window. The answer is read from the next-token logits, without training or generation. The score
   is used alone or averaged (by rank) with the lexical containment of the unit.
4. **Localization.** Accepted sentences are merged into passages and scored with PAN plagdet.

Every threshold is chosen by five-fold cross-validation over the suspicious documents of the
evaluated part. Nothing is tuned on one part and tested on the other.

## Main results (plagdet)

| System | Test, pairs given | Test, full pipeline | Train, full pipeline |
|---|---|---|---|
| Lexical containment | 0.886 | 0.819 | 0.876 |
| Qwen2.5 + lexical | 0.913 | 0.863 | 0.896 |
| ALLaM + lexical | 0.905 | 0.824 | 0.871 |
| Llama 3.1 + lexical | 0.823 | 0.731 | 0.763 |
| Jais + lexical | 0.712 | 0.588 | 0.650 |

On the test part, BM25 finds 91.9% of the true (suspicious, source) pairs, against 73.9% for
the dense retriever.

## Layout

```
araplag/
  corpus.py        reading AraPlagDet
  plagdet.py       PAN plagdet, per-obfuscation scores, per-document sums for the bootstrap
  text.py          normalization, light stemming, sentences, shingles
  retrieval.py     Wikipedia distractors, BM25, e5 retrieval, rank fusion, candidate voting
  align.py         n-gram, sentence-overlap and embedding alignment baselines
  units.py         sentence units and their source windows, merging into passages
  llm.py           prompt, models, yes/no scoring from the logits
  cv.py            folds, threshold selection, AUC, LLM + lexical combination
scripts/
  retrieve_and_align.py   step 1: retrieval and classical alignment
  verify_with_llm.py      step 2: LLM verification and localization
  significance.py         step 2 again from the saved scores + bootstrap against the lexical baseline
  part_overlap.py         text shared by the training and test parts
results/
  part_overlap.json
  test/  train/           candidates, step 1 results, and one folder per LLM run
```

Each `llm_*` folder holds `units.json` (pair, offsets and lexical score of every unit),
`scores_<model>.npy` (one LLM score per unit, in the same order) and `results_step2.json`.

## Setup

```bash
pip install -r requirements.txt
```

The corpus is not included. We used both parts (training and test) of the ExAra corpus, the
evaluation corpus for Arabic external plagiarism detection of the AraPlagDet PAN@FIRE 2015 shared
task. It is available on Zenodo: [10.5281/zenodo.6607799](https://doi.org/10.5281/zenodo.6607799).
Unpack it and pass the folder that contains both parts with `--corpus`. The parts are recognised by
their number of suspicious documents (607 for training, 601 for test).

If you use the corpus, cite its authors:

> I. Bensalem, I. Boukhalfa, P. Rosso, L. Abouenour, K. Darwish, S. Chikhi. Overview of the
> AraPlagDet PAN@FIRE2015 Shared Task on Arabic Plagiarism Detection. FIRE 2015 Working Notes,
> CEUR-WS vol. 1587, pp. 111-122, 2015.

## Reproducing

```bash
CORPUS=ExAraCorpusPAN2015

# step 1 (one GPU for the e5 model; the Wikipedia dump is streamed from Hugging Face)
python scripts/retrieve_and_align.py --corpus $CORPUS --part test --out results/test

# step 2 (we used two NVIDIA T4 GPUs; Llama and ALLaM need HF_TOKEN)
python scripts/verify_with_llm.py --corpus $CORPUS --part test \
    --cands results/test/candidates_test.json --models qwen,allam --out results/test/llm_allam_qwen

# tables and bootstrap from the saved scores (CPU, under a minute per run)
python scripts/significance.py --corpus $CORPUS --part test \
    --cands results/test/candidates_test.json --run results/test/llm_allam_qwen

python scripts/part_overlap.py --corpus $CORPUS
```

Use `--part train` and the `results/train` folders for the second evaluation set. Both steps accept
`--smoke` for a short check run.

`significance.py` and `part_overlap.py` reproduce the numbers of the paper exactly from the files in
`results/`. One thing to know if you rerun step 2: when two source windows fit a sentence equally
well, the window is picked by set iteration order, which depends on Python's string hashing. A
fresh run can therefore pair about 0.6% of the units with a neighbouring window. That is why each
run folder keeps its own `units.json`.

## License

Code: MIT. AraPlagDet, the Wikipedia dump and the LLMs keep their own licenses.
