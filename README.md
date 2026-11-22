# Audited Template-Family-Disjoint Spam Evaluation

This repository contains the reproducibility materials for our final paper on random and inferred-template-family-disjoint evaluation of English SMS, Bangla SMS, and Enron email spam detection.

## Authors

- Fahat Rahman Rafi
- Ayubur Rahman Tasdid
- Niger Sultana
- Zarif Syndeed Sikder

Department of Computer Science and Engineering, East West University, Dhaka, Bangladesh.

## Study design

The pipeline builds label-blind template families from normalized equality, identifier-masked equality, and near-duplicate similarity. It compares ordinary stratified random five-fold validation with matched family-disjoint folds in which an inferred family cannot appear in both training and testing.

The reported evidence includes:

- 1,600 core English/Bangla SMS fits across eight model/input configurations, two split conditions, ten partition seeds, and five folds;
- threshold, masking, and neural-initialization checks;
- 1,600 Enron email fits across four classical configurations and four family thresholds;
- 30 BanglaBERT fits and 30 multilingual BERT fits across three seeds, two split conditions, and five folds; and
- two independently reviewed 200-pair human audits, followed by consensus resolution.

The transformer results are descriptive because three seed pairs do not support a reliable significance test.

## Repository structure

```text
notebooks/                 final executed Kaggle notebooks and execution guide
notebooks/legacy/          earlier Phase01-Phase06 workflow retained for history
human_audit/               independent labels, reviewed forms, consensus, and audit summary
results/source_data/       verified SMS audit and report-ready pipeline exports
results/consolidated/      final paper-facing result tables and evidence manifest
scripts/                   portable result-consolidation and figure-generation code
figures/paper/             final paper figures generated from verified results
CHECKPOINTS.md              checkpoint download location and SHA-256 hashes
```

## Final notebook sequence

The detailed notebook map is in [`notebooks/README.md`](notebooks/README.md).

```text
01_Data_Audit_Templates_and_Splits
    -> 02_Matched_Multiseed_Models
        -> 03_Ablations_and_Threshold_Sensitivity
        -> 02B_Deep_Initialization_Stability
            -> 04R_Revised_Statistics_and_Report_Exports

01_Data_Audit_Templates_and_Splits -> 07_BanglaBERT_Three_Seed_Leakage_Aware
01_Data_Audit_Templates_and_Splits -> 08_mBERT_Three_Seed_Leakage_Aware
Enron source archives              -> 06_Enron_Leakage_Aware_Classical_Extension
```

## Rebuilding the consolidated tables

1. Download the checkpoint ZIP files and verify their hashes using [`CHECKPOINTS.md`](CHECKPOINTS.md).
2. Install the consolidation dependencies:

```bash
python -m pip install -r requirements.txt
```

3. Run:

```bash
python scripts/consolidate_paper_results.py --checkpoint-dir /path/to/checkpoints
```

The script rebuilds `results/consolidated/` and the generated figures in `figures/paper/`.

## Reported result scope

- All 16 English/Bangla SMS comparisons have positive random-minus-disjoint macro-F1 gaps; 15 remain significant after Holm correction.
- The rounded gaps range from 0.30 to 2.63 percentage points in English and 2.48 to 10.50 points in Bangla.
- All four Enron configurations have positive ten-seed gaps of 0.15 to 0.25 points.
- BanglaBERT and mBERT have descriptive three-seed gaps of 1.75 and 2.24 points.
- The human audits report independent agreement before consensus and error rates after consensus. Because the samples target difficult boundaries, their error rates are not corpus-wide prevalence estimates.

These values are stored in `results/consolidated/` and traced to the checkpoint hashes in `results/consolidated/evidence_manifest.json`.

## Data availability

Raw datasets are not committed to this repository. Obtain them from the original sources cited in the paper:

- UCI SMS Spam Collection: https://archive.ics.uci.edu/dataset/228/sms+spam+collection
- BanglaBarta: https://doi.org/10.17632/jfkfbw3gzh.2
- Enron-Spam: https://www2.aueb.gr/users/ion/data/enron-spam/

The human-audit files contain masked message pairs needed to document the reported agreement and consensus calculations. See [`human_audit/README.md`](human_audit/README.md) for their scope.
