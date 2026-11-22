import argparse
import hashlib
import io
import json
import os
import zipfile
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon


REPO_ROOT = Path(__file__).resolve().parents[1]

parser = argparse.ArgumentParser(
    description="Rebuild the consolidated tables and paper figures from verified checkpoints."
)
parser.add_argument(
    "--checkpoint-dir",
    type=Path,
    default=Path(os.environ.get("CSE477_CHECKPOINT_DIR", REPO_ROOT / "checkpoints")),
    help="Directory containing checkpoint_06_enron.zip, checkpoint_07_banglabert.zip, and checkpoint_08_mbert.zip.",
)
parser.add_argument(
    "--sms-data-root",
    type=Path,
    default=REPO_ROOT / "results" / "source_data",
    help="Directory containing the audited SMS CSV files and report_ready subdirectory.",
)
parser.add_argument(
    "--human-results",
    type=Path,
    default=REPO_ROOT / "human_audit" / "human_validation_results.xlsx",
)
parser.add_argument(
    "--output-dir",
    type=Path,
    default=REPO_ROOT / "results" / "consolidated",
)
parser.add_argument(
    "--figure-dir",
    type=Path,
    default=REPO_ROOT / "figures" / "paper",
)
args = parser.parse_args()

DATA_ROOT = args.sms_data_root.resolve()
OUT_DATA = args.output_dir.resolve()
FIGURE_ROOT = args.figure_dir.resolve()
checkpoint_dir = args.checkpoint_dir.resolve()
ENRON_ZIP = checkpoint_dir / "checkpoint_06_enron.zip"
BANGLABERT_ZIP = checkpoint_dir / "checkpoint_07_banglabert.zip"
MBERT_ZIP = checkpoint_dir / "checkpoint_08_mbert.zip"
HUMAN_RESULTS = args.human_results.resolve()

required_inputs = [
    ENRON_ZIP,
    BANGLABERT_ZIP,
    MBERT_ZIP,
    HUMAN_RESULTS,
    DATA_ROOT / "dataset_audit_summary.csv",
    DATA_ROOT / "template_group_summary.csv",
    DATA_ROOT / "random_split_template_leakage_seed42.csv",
    DATA_ROOT / "report_ready" / "table_primary_all_metrics_across_split_seeds.csv",
    DATA_ROOT / "report_ready" / "table_multiseed_gap_with_holm.csv",
    DATA_ROOT / "report_ready" / "table_rq2_retention_ratio_correctly_labeled.csv",
]
missing_inputs = [path for path in required_inputs if not path.is_file()]
if missing_inputs:
    formatted = "\n".join(f"- {path}" for path in missing_inputs)
    raise FileNotFoundError(f"Required reproducibility inputs are missing:\n{formatted}")

OUT_DATA.mkdir(parents=True, exist_ok=True)
FIGURE_ROOT.mkdir(parents=True, exist_ok=True)


def read_zip_csv(path, member):
    with zipfile.ZipFile(path) as archive:
        return pd.read_csv(io.BytesIO(archive.read(member)))


def read_zip_json(path, member):
    with zipfile.ZipFile(path) as archive:
        return json.loads(archive.read(member))


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def holm_adjust(p_values):
    values = np.asarray(p_values, dtype=float)
    order = np.argsort(values)
    adjusted = np.empty_like(values)
    running = 0.0
    count = len(values)
    for rank, index in enumerate(order):
        candidate = min(1.0, (count - rank) * values[index])
        running = max(running, candidate)
        adjusted[index] = running
    return adjusted


# Existing verified ten-seed SMS results.
sms_metrics = pd.read_csv(DATA_ROOT / "report_ready" / "table_primary_all_metrics_across_split_seeds.csv")
sms_gaps = pd.read_csv(DATA_ROOT / "report_ready" / "table_multiseed_gap_with_holm.csv")
sms_retention = pd.read_csv(DATA_ROOT / "report_ready" / "table_rq2_retention_ratio_correctly_labeled.csv")
sms_primary = sms_metrics.merge(
    sms_gaps[["dataset", "model", "feature", "gap_mean_points", "p_holm_16_tests"]],
    on=["dataset", "model", "feature"],
    how="left",
    validate="many_to_one",
)
sms_primary.to_csv(OUT_DATA / "sms_primary_all_metrics.csv", index=False)


# Enron audit and complete ten-seed primary-threshold summaries.
enron_audit = read_zip_csv(ENRON_ZIP, "results/dataset_audit_summary.csv").iloc[0]
enron_families = read_zip_csv(ENRON_ZIP, "results/template_family_summary.csv")
enron_exposure = read_zip_csv(ENRON_ZIP, "results/template_exposure_all_thresholds_seeds_folds.csv")
enron_folds = read_zip_csv(ENRON_ZIP, "results/enron_classical/fold_metrics.csv")

enron_primary_folds = enron_folds.loc[np.isclose(enron_folds["threshold"], 0.85)].copy()
enron_seedwise = (
    enron_primary_folds.groupby(["model", "feature", "split_seed", "condition"], as_index=False)[
        ["accuracy", "balanced_accuracy", "macro_f1", "weighted_f1", "average_precision"]
    ].mean()
)
enron_wide = enron_seedwise.pivot(
    index=["model", "feature", "split_seed"], columns="condition", values="macro_f1"
).reset_index()
enron_wide["gap"] = enron_wide["random"] - enron_wide["disjoint"]

enron_rows = []
for (model, feature), group in enron_wide.groupby(["model", "feature"], sort=True):
    result = wilcoxon(group["gap"], alternative="two-sided", zero_method="wilcox", method="exact")
    metric_group = enron_seedwise.loc[
        enron_seedwise["model"].eq(model) & enron_seedwise["feature"].eq(feature)
    ]
    random_row = metric_group.loc[metric_group["condition"].eq("random")]
    disjoint_row = metric_group.loc[metric_group["condition"].eq("disjoint")]
    enron_rows.append(
        {
            "dataset": "enron",
            "model": model,
            "feature": feature,
            "n_split_seeds": int(group["split_seed"].nunique()),
            "random_macro_f1": float(random_row["macro_f1"].mean()),
            "disjoint_macro_f1": float(disjoint_row["macro_f1"].mean()),
            "gap_points": float(group["gap"].mean() * 100),
            "gap_sd_points": float(group["gap"].std(ddof=1) * 100),
            "p_unadjusted": float(result.pvalue),
            "random_accuracy": float(random_row["accuracy"].mean()),
            "disjoint_accuracy": float(disjoint_row["accuracy"].mean()),
            "random_average_precision": float(random_row["average_precision"].mean()),
            "disjoint_average_precision": float(disjoint_row["average_precision"].mean()),
        }
    )
enron_primary = pd.DataFrame(enron_rows)
enron_primary["p_holm_4_tests"] = holm_adjust(enron_primary["p_unadjusted"])
enron_primary.to_csv(OUT_DATA / "enron_primary_summary.csv", index=False)
enron_seedwise.to_csv(OUT_DATA / "enron_primary_seedwise.csv", index=False)

enron_threshold = (
    enron_folds.groupby(["threshold", "model", "feature", "split_seed", "condition"], as_index=False)["macro_f1"]
    .mean()
    .pivot(index=["threshold", "model", "feature", "split_seed"], columns="condition", values="macro_f1")
    .reset_index()
)
enron_threshold["gap_points"] = (enron_threshold["random"] - enron_threshold["disjoint"]) * 100
enron_threshold_summary = (
    enron_threshold.groupby(["threshold", "model", "feature"], as_index=False)["gap_points"]
    .agg(["mean", "std", "min", "max"])
    .reset_index()
)
enron_threshold_summary.to_csv(OUT_DATA / "enron_threshold_sensitivity.csv", index=False)


# Transformer summaries; each checkpoint contains the full three-seed grid.
transformer_frames = []
for model_key, checkpoint in (("BanglaBERT", BANGLABERT_ZIP), ("mBERT", MBERT_ZIP)):
    member_key = "banglabert" if model_key == "BanglaBERT" else "mbert"
    seedwise = read_zip_csv(checkpoint, f"results/transformers/{member_key}/seedwise_metrics.csv")
    wide = seedwise.pivot(index="split_seed", columns="condition", values="macro_f1").reset_index()
    wide["gap_points"] = (wide["random"] - wide["disjoint"]) * 100
    transformer_frames.append(
        {
            "dataset": "ban",
            "model": model_key,
            "feature": "subword",
            "n_split_seeds": int(wide["split_seed"].nunique()),
            "random_macro_f1": float(wide["random"].mean()),
            "disjoint_macro_f1": float(wide["disjoint"].mean()),
            "gap_points": float(wide["gap_points"].mean()),
            "gap_sd_points": float(wide["gap_points"].std(ddof=1)),
            "random_above_disjoint_seeds": int((wide["gap_points"] > 0).sum()),
            "inference_scope": "descriptive; three seed pairs",
        }
    )
transformers = pd.DataFrame(transformer_frames)
transformers.to_csv(OUT_DATA / "transformer_baselines.csv", index=False)


# Human review summary already uses pre-consensus files for agreement and adjudicated labels for error rates.
human_raw = pd.read_excel(HUMAN_RESULTS, sheet_name="Paper Table", header=None)
human = human_raw.iloc[4:6, :10].copy()
human.columns = [
    "corpus", "pairs", "raw_agreement", "cohen_kappa", "disagreements",
    "final_same", "final_different", "final_unsure", "false_merge_rate", "missed_merge_rate",
]
human.to_csv(OUT_DATA / "human_validation_summary.csv", index=False)
sampling_raw = pd.read_excel(HUMAN_RESULTS, sheet_name="Sampling Metrics", header=None)
sampling = sampling_raw.iloc[4:16, :11].copy()
sampling.columns = [
    "corpus", "sampling_group", "pipeline_decision", "pairs", "resolved_pairs",
    "same", "different", "unsure", "error_type", "error_count", "error_rate",
]
sampling.to_csv(OUT_DATA / "human_validation_by_stratum.csv", index=False)


# One compact dataset table built only from verified sources.
core_audit = pd.read_csv(DATA_ROOT / "dataset_audit_summary.csv").set_index("dataset")
core_groups = pd.read_csv(DATA_ROOT / "template_group_summary.csv")
core_exposure = pd.read_csv(DATA_ROOT / "random_split_template_leakage_seed42.csv")

dataset_rows = []
for key, label, classes in (
    ("eng", "English SMS", "2 (4,827/747)"),
    ("ban", "Bangla SMS", "3 (924 each)"),
):
    audit = core_audit.loc[key]
    groups = core_groups.loc[(core_groups["dataset"] == key) & np.isclose(core_groups["threshold"], 0.85)].iloc[0]
    exposure = core_exposure.loc[(core_exposure["dataset"] == key) & (core_exposure["class"] == "overall"), "leakage_rate"].iloc[0]
    dataset_rows.append(
        {
            "corpus": label,
            "rows": int(audit["rows"]),
            "classes": classes,
            "exact_duplicate_rate": float(audit["exact_duplicate_rate"]),
            "template_families_085": int(groups["template_groups"]),
            "random_exposure": float(exposure),
            "exposure_scope": "seed 42",
        }
    )
enron_group = enron_families.loc[np.isclose(enron_families["threshold"], 0.85)].iloc[0]
enron_exposure_085 = enron_exposure.loc[
    np.isclose(enron_exposure["threshold"], 0.85)
    & enron_exposure["condition"].eq("random")
    & enron_exposure["class"].eq("overall")
]
dataset_rows.append(
    {
        "corpus": "Enron email",
        "rows": int(enron_audit["rows"]),
        "classes": f"2 ({int(enron_audit['ham']):,}/{int(enron_audit['spam']):,})",
        "exact_duplicate_rate": float(enron_audit["exact_duplicate_rate"]),
        "template_families_085": int(enron_group["template_groups"]),
        "random_exposure": float(
            enron_exposure_085.loc[enron_exposure_085["split_seed"].eq(42), "exposure_rate"].mean()
        ),
        "exposure_scope": "seed 42 mean over folds",
    }
)
datasets = pd.DataFrame(dataset_rows)
datasets.to_csv(OUT_DATA / "dataset_summary.csv", index=False)


# Split the former side-by-side plot into independent, single-column figures.
display_names = {
    ("logreg", "word"): "LR-word",
    ("svm", "word"): "SVM-word",
    ("bilstm", "word"): "BiLSTM-word",
    ("textcnn", "word"): "TextCNN-word",
    ("logreg", "char"): "LR-char",
    ("svm", "char"): "SVM-char",
    ("bilstm", "char"): "BiLSTM-char",
    ("textcnn", "char"): "TextCNN-char",
}
order = list(display_names)
colors = {"random": "#D97900", "disjoint": "#28658C"}


def make_primary_figure(dataset, title, filename):
    subset = sms_metrics.loc[sms_metrics["dataset"].eq(dataset)].copy()
    lookup = {
        (row.model, row.feature, row.condition): row.macro_f1_mean
        for row in subset.itertuples(index=False)
    }
    labels = [display_names[item] for item in order]
    random_values = np.array([lookup[(model, feature, "random")] for model, feature in order])
    disjoint_values = np.array([lookup[(model, feature, "disjoint")] for model, feature in order])
    y = np.arange(len(labels))
    width = 0.34
    fig, ax = plt.subplots(figsize=(3.48, 3.32), constrained_layout=True)
    first = ax.barh(y - width / 2, random_values, width, color=colors["random"], label="Random")
    second = ax.barh(y + width / 2, disjoint_values, width, color=colors["disjoint"], label="Template-disjoint")
    ax.set_yticks(y, labels)
    ax.invert_yaxis()
    ax.set_xlim(0.84, 1.012)
    ax.set_xticks([0.84, 0.88, 0.92, 0.96, 1.00])
    ax.set_xlabel("Macro-F1")
    ax.set_title(title, fontsize=9, fontweight="normal", pad=25)
    ax.grid(axis="x", color="#D9E0E6", linewidth=0.6)
    ax.set_axisbelow(True)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.tick_params(axis="both", labelsize=7)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.09), ncol=2, frameon=False, fontsize=6.5)
    for bars, values in ((first, random_values), (second, disjoint_values)):
        for bar, value in zip(bars, values):
            ax.text(
                min(value + 0.0012, 1.006),
                bar.get_y() + bar.get_height() / 2,
                f"{value:.3f}",
                va="center",
                ha="left",
                fontsize=6.2,
                color="#30343B",
            )
    fig.savefig(FIGURE_ROOT / filename, dpi=600, bbox_inches="tight", facecolor="white")
    plt.close(fig)


make_primary_figure("eng", "English SMS", "fig2_english_primary_bars.png")
make_primary_figure("ban", "Bangla SMS", "fig3_bangla_primary_bars.png")


def make_enron_threshold_figure(filename):
    order = [
        ("logreg", "char", "LR-char", "#0072B2", "o"),
        ("logreg", "word", "LR-word", "#E69F00", "s"),
        ("svm", "char", "SVM-char", "#009E73", "^"),
        ("svm", "word", "SVM-word", "#D55E00", "D"),
    ]
    fig, ax = plt.subplots(figsize=(3.48, 2.35), constrained_layout=True)
    for model, feature, label, color, marker in order:
        rows = enron_threshold_summary.loc[
            enron_threshold_summary["model"].eq(model)
            & enron_threshold_summary["feature"].eq(feature)
        ].sort_values("threshold")
        ax.errorbar(
            rows["threshold"],
            rows["mean"],
            yerr=rows["std"],
            label=label,
            color=color,
            marker=marker,
            markersize=4.0,
            linewidth=1.25,
            elinewidth=0.8,
            capsize=2.0,
        )
    ax.axhline(0, color="#444444", linewidth=0.7)
    ax.set_xlabel("Template-family similarity threshold")
    ax.set_ylabel("Random - disjoint macro-F1 (points)")
    ax.set_xticks([0.80, 0.85, 0.90, 0.95])
    ax.set_xlim(0.793, 0.957)
    ax.set_ylim(0.08, 0.35)
    ax.grid(axis="y", color="#D9D9D9", linewidth=0.55)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, 1.02),
        ncol=2,
        frameon=False,
        columnspacing=1.0,
        handlelength=2.0,
    )
    fig.savefig(FIGURE_ROOT / filename, dpi=600, bbox_inches="tight", facecolor="white")
    plt.close(fig)


make_enron_threshold_figure("fig4_enron_threshold_sensitivity.png")


manifest = {
    "created_from": {
        "enron_checkpoint": {"file": ENRON_ZIP.name, "sha256": sha256(ENRON_ZIP)},
        "banglabert_checkpoint": {"file": BANGLABERT_ZIP.name, "sha256": sha256(BANGLABERT_ZIP)},
        "mbert_checkpoint": {"file": MBERT_ZIP.name, "sha256": sha256(MBERT_ZIP)},
        "human_validation_workbook": {"file": HUMAN_RESULTS.name, "sha256": sha256(HUMAN_RESULTS)},
    },
    "primary_threshold": 0.85,
    "notes": [
        "SMS primary results are the verified ten-seed report-ready outputs from the prior paper build.",
        "Enron Wilcoxon tests use ten seed-level five-fold means and Holm adjustment over four Enron configurations.",
        "Transformer results are descriptive three-seed evidence and have no inferential p-value.",
        "Human agreement uses independent pre-consensus labels; error rates use final adjudicated labels.",
    ],
}
(OUT_DATA / "evidence_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

print("Dataset summary")
print(datasets.to_string(index=False))
print("\nEnron primary")
print(enron_primary.to_string(index=False))
print("\nTransformers")
print(transformers.to_string(index=False))
print("\nHuman validation")
print(human.to_string(index=False))
print("\nWrote consolidated evidence to", OUT_DATA)
