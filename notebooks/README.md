# Final paper notebooks

The eight notebooks in this directory are the executed Kaggle notebooks that produced the model-based evidence reported in the final paper. Their saved outputs and checkpoint hashes were checked against the archived paper results.

## Core SMS pipeline

1. `01_Data_Audit_Templates_and_Splits.ipynb` — validates the English and Bangla datasets, constructs template families, and creates matched fold plans.
2. `02_Matched_Multiseed_Models.ipynb` — runs the primary 10-seed random and template-disjoint comparison for the eight SMS model/input configurations.
3. `03_Ablations_and_Threshold_Sensitivity.ipynb` — runs threshold-sensitivity and masking/representation ablations.
4. `02B_Deep_Initialization_Stability.ipynb` — measures BiLSTM and TextCNN initialization stability.
5. `04R_Revised_Statistics_and_Report_Exports.ipynb` — consolidates the SMS runs, applies the paired statistical analysis, and exports the report-ready tables.

Recommended execution order:

```text
01 -> 02 -> 03 -----\
            02B -----> 04R
```

## Extension experiments

- `06_Enron_Leakage_Aware_Classical_Extension.ipynb` — 10-seed Enron email experiment across four family thresholds.
- `07_BanglaBERT_Three_Seed_Leakage_Aware.ipynb` — three-seed BanglaBERT experiment using the matched Bangla fold plan.
- `08_mBERT_Three_Seed_Leakage_Aware.ipynb` — three-seed multilingual BERT experiment using the matched Bangla fold plan.

The transformer notebooks depend on the audited Bangla data and fold artifacts created by notebook `01`.

## Scope

These notebooks cover the paper's model experiments, statistical summaries, sensitivity checks, and diagnostic analyses. The independent human-template audit was completed separately and requires the reviewed annotation files and consolidation code to reproduce its agreement and error-rate table.

## Legacy notebooks

The earlier `Phase01.ipynb` through `Phase06.ipynb` workflow is retained under `legacy/` for project history. It predates the final multiseed, Enron, and transformer experiments and must not be used as the source of the final paper results.
