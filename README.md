# Template-Disjoint Evaluation of Lightweight English and Bangla SMS Spam Detection Using Word- and Character-Level Features

**Course:** CSE477 Term Project · East West University
**Submitted to:** Ahmed Abdal Shafi Rasel, Senior Lecturer, Dept. of Computer Science & Engineering
**Status:** Final-paper reproducibility package in preparation

> **Final paper notebooks:** The eight verified executed notebooks are organized in
> [`notebooks/`](notebooks/README.md). The former Phase 1–6 notebooks are retained only
> under `notebooks/legacy/` and do not produce the final paper's complete results.

## Team

| Name | ID |
|---|---|
| Fahat Rahman Rafi | 2022-3-60-213 |
| Ayubur Rahman Tasdid | 2022-3-60-324 |
| Niger Sultana | 2022-3-60-227 |
| Zarif Syndeed Sikder | 2022-3-60-205 |

> Individual contribution percentages are submitted via a separate Google Sheet, per the
> instructor's submission guidelines, and are intentionally **not** listed in this repository
> or in the final report.

## TL;DR

Spammers reuse the same message template across many recipients, changing only a phone
number or link. Ordinary random train/test splitting lets near-identical copies of a
template land on both sides of the split, so a spam filter can partly just *recognize* a
message it has already memorized rather than *learn* what makes it spam — which inflates
reported accuracy.

We build lightweight classifiers (Naive Bayes / Logistic Regression / Linear SVM, word- and
character-level TF-IDF) for English (UCI SMS Spam Collection) and Bangla (BangalaBarta), then
compare **ordinary random-split evaluation** against **template-disjoint evaluation** (entire
message families kept wholly in training or wholly in testing) to measure how much the
inflation actually is, in both languages.

**Headline finding:** the random-split leakage effect is real in both languages but roughly
8× larger in Bangla — consistent with BangalaBarta's verified 56.4% exact-duplicate rate vs.
English's 7.2%. Character-level features degrade less than word-level features once templates
can no longer leak across the split.

## Research Questions

- **RQ1** — How much does ordinary random-split evaluation overestimate performance compared to template-disjoint evaluation?
- **RQ2** — Are character-level features more robust than word-level features once templates can't leak across the split?
- **RQ3** — Does the effect look the same in English and Bangla, or does it differ by language/dataset?
- **RQ4** — How much of the Bangla classification performance depends on structural shortcuts (URLs, phone numbers) rather than genuine language content?

## Repository Structure

```
.
├── README.md
├── requirements.txt
├── .gitignore
├── notebooks/
├── src/
├── data/
│   ├── README.md
│   └── raw/
├── artifacts/
├── results/
├── figures/
├── docs/
│   └── Literature_Review.docx
└── report/
    ├── main.tex
    ├── references.bib
    └── figures/
```

- **`notebooks/`** — Kaggle notebook(s), exported as `.ipynb`
- **`src/`** — standalone scripts, if any pipeline steps get factored out of the notebook
- **`data/`** — `README.md` has download instructions; raw data is **not** committed here (see Datasets below); `raw/` is gitignored
- **`artifacts/`** — `template_group_id` tables, fold-assignment tables
- **`results/`** — `*_baseline_results.csv`, `ablation_results.csv`, `phase5_*.csv`
- **`figures/`** — `fig1_random_vs_disjoint.png` … `fig6_family_sizes.png`
- **`report/`** — ACM `acmart` LaTeX source, once ported from the Word draft (Phase 7)

## Datasets

| | English — UCI SMS Spam Collection | Bangla — BangalaBarta |
|---|---|---|
| Source | Almeida & Gómez Hidalgo (2011), UCI ML Repository | Shahriyar & Tanbhir (2025), Mendeley Data |
| DOI | 10.24432/C5CC84 | 10.17632/jfkfbw3gzh (v2) |
| License | CC BY 4.0 | **CC BY-NC-SA 4.0 (non-commercial, share-alike)** |
| Rows | 5,574 (4,827 ham / 747 spam) | 2,772 (924 normal / 924 promo / 924 smish) |
| Exact duplicates | 403 (7.2%) | **1,564 (56.4%)** — only 1,208 truly unique |

> **The raw BangalaBarta file is not redistributed in this repository**, in compliance with
> its non-commercial/share-alike license. See `data/README.md` for the exact download link
> and instructions. The English file's CC BY 4.0 license permits redistribution with
> attribution; it may be included directly if convenient.

## Environment & Reproducibility

- Python 3.12.13, CPU only — this project's pipeline (pandas + scikit-learn on ~5.5k / ~2.7k
  short text messages) has no GPU dependency and doesn't need one.
- Fixed `RANDOM_SEED = 42` everywhere randomness appears (template clustering tie-breaks,
  cross-validation folds, bootstrap resampling).
- Exact library versions are pinned in `requirements.txt`, taken from the official Phase 1
  environment-check cell. **Open item:** the Phase 5/6 "fresh rebuild" chain (see Progress Log
  in the project's internal notes) may have run under slightly different library versions —
  re-run `pip freeze` in that session and reconcile before treating this file as final; a
  handful of the reported decimal-place figures below are known to drift slightly (not
  qualitatively) with `scikit-learn` point-release changes.
- `scikit-learn >= 1.1` is required for `StratifiedGroupKFold`.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## How to Reproduce

The pipeline is a sequence of rerunnable phases, each reading its inputs from disk and
writing its outputs to disk — no single monolithic notebook run is required to trust a
later phase's numbers, as long as earlier artifacts exist.

1. **Data audit** — load both datasets, assert row/label counts against the documented
   figures, compute exact-duplicate rates. *(Silent row loss throws no error — always check
   `df.shape` after loading.)*
2. **English pipeline** — build masking regexes (URLs/phones/numbers/amounts →
   placeholders) → three-level template grouping (exact / canonical / near-duplicate via
   char n-gram TF-IDF cosine similarity, threshold frozen at 0.85) → generate
   `StratifiedKFold` (random) and `StratifiedGroupKFold` (template-disjoint) fold
   assignments once, save them → train Naive Bayes / Logistic Regression / Linear SVM on
   word-TF-IDF and char-TF-IDF features → save per-fold, per-class metrics.
3. **Bangla pipeline** — identical frozen methodology applied unchanged, with only
   low-level preprocessing differences documented (Bangla digits, BD phone formats, Taka
   currency masking).
4. **Structural-shortcut ablations** — re-run on identifier-masked text; a
   structure-only baseline (has-URL / has-phone / has-amount / digit-count / length, no
   text at all) to quantify how much performance is non-linguistic.
5. **Statistical analysis** — paired fold differences with an exact sign-flip permutation
   test, and cluster-level bootstrap confidence intervals (resampling whole template
   families, not individual rows, since within-template rows are correlated).
6. **Figures & report** — six summary figures plus the final report.

Every step asserts **zero train/test template overlap** in the disjoint condition before
trusting any downstream number — this is checked in code, not assumed.

## Key Results

Cluster-bootstrap 95% CI of the random-minus-disjoint macro-F1 drop (percentage points;
2,000 resamples, seed 42):

| Config | English drop (95% CI) | Bangla drop (95% CI) |
|---|---|---|
| Word TF-IDF + LogReg | 0.89 pt [0.38, 1.46] | 5.88 pt [4.25, 7.74] |
| Word TF-IDF + Linear SVM | 0.36 pt [−0.12, 0.91] *(not significant)* | 6.00 pt [4.22, 7.98] |
| Char TF-IDF + LogReg | 0.87 pt [0.42, 1.39] | 2.77 pt [1.55, 4.27] |
| Char TF-IDF + Linear SVM | 0.64 pt [0.23, 1.12] | 2.67 pt [1.46, 4.13] |

- **RQ1:** 7 of 8 configurations' confidence intervals exclude zero — the leakage effect is
  detectable even in English, where the small sample (5 folds) makes an exact permutation
  test alone underpowered.
- **RQ2:** character features are decisively more robust in Bangla (≈2.5–2.8 pt drop vs.
  word features' ≈5.9–6.0 pt drop).
- **RQ3:** the same qualitative pattern holds in both languages; magnitude tracks
  duplication rate (~8× larger drop, ~8× the duplication).
- **RQ4:** a structure-only baseline (no message text) reaches ~0.84 macro F1 on the
  3-class Bangla task, against a 0.33 chance baseline — a substantial share of apparent
  performance is recoverable from non-linguistic fields alone.
- Recall falls and false-positive rate rises under the disjoint split in **8 of 8**
  configurations across both languages — the "memorization crutch" pattern predicted by
  the leakage hypothesis.

Full per-class metrics, threshold-sensitivity analysis, and all figures are in
`results/` and `figures/`.

## Limitations

- Neither dataset has timestamps or sender IDs, so template families are estimated, not
  confirmed campaigns.
- English (binary) and Bangla (three-class) are different tasks — results are compared as
  *methodological patterns*, never as directly comparable raw scores, and never used to
  claim one language is "harder."
- BangalaBarta has no per-record provenance; its effective unique sample size is ~1,208
  messages, not the full 2,772 rows.
- Prior published benchmarks on these datasets are cited as context only, never as direct
  score comparisons (different protocols, splits, and dataset versions).

## References

Core methodological anchor: Elangovan, A., He, J., & Verspoor, K. (2021). *Memorization vs.
Generalization: Quantifying Data Leakage in NLP Performance Evaluation.* EACL 2021,
pp. 1325–1335. https://doi.org/10.18653/v1/2021.eacl-main.113

Dataset sources:
- Almeida, T. A., Hidalgo, J. M. G., & Yamakami, A. (2011). *Contributions to the study of
  SMS spam filtering: New collection and results.* DocEng '11. https://doi.org/10.1145/2034691.2034742
- Shahriyar, M. F., & Tanbhir, G. (2025). *BangalaBarta: A spam/smishing SMS dataset
  Bangla* (v2) [Data set]. Mendeley Data. https://doi.org/10.17632/jfkfbw3gzh.2

Full reference list with BibTeX entries: `report/references.bib` (once ported — see
`docs/Literature_Review.docx` for the working 17-paper pool in the meantime).

## License

Project code in this repository is intended to be released under the MIT License (add a
`LICENSE` file once the team confirms). **This does not extend to the datasets** — see
Datasets above. The BangalaBarta license (CC BY-NC-SA 4.0) in particular restricts
non-commercial, share-alike redistribution of the raw data file itself, independent of the
code's own license.
