# Human template-family audit

This directory contains the reviewed evidence for the two 200-pair human audits reported in the paper: one combined English/Bangla SMS audit and one Enron email audit.

## Files

- `sms/annotator_A_pre_consensus.xlsx` and `sms/annotator_B_pre_consensus.csv` preserve the independent SMS labels used to calculate raw agreement and Cohen's kappa.
- `sms/annotator_A_reviewed.xlsx` and `sms/annotator_B_reviewed.csv` preserve the reviewed SMS forms used during adjudication.
- `enron/annotator_A_reviewed.xlsx` and `enron/annotator_B_reviewed.xlsx` preserve the two independently reviewed Enron forms.
- `human_validation_results.xlsx` contains the reported summary, stratum-level error counts, disagreements, final consensus labels, and calculation notes.

Annotators are identified only as A and B. Agreement statistics use the independent labels recorded before consensus. False-merge and missed-merge rates use the final resolved labels. The samples deliberately emphasize difficult boundary cases, so their error rates are not estimates of corpus-wide prevalence.

## Label question

For each pair, annotators answered whether the masked messages represented the same campaign or template, meaning copies of one message in which only surface details such as phone numbers, URLs, amounts, or names differed. Available labels were `Same campaign/template`, `Different templates`, and `Unsure`.

## Data attribution

The masked SMS excerpts come from the UCI SMS Spam Collection and BanglaBarta datasets cited in the paper. The masked email excerpts come from the Enron-Spam collection. These files are provided only to document the reported audit; the original datasets remain available from their cited sources and are not redistributed here.
