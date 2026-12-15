#!/usr/bin/env python3
"""Report all existing baseline/method rankings on the fixed M3 outer folds."""

import argparse
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.config import load_config
from src.ranking import resolve_io_roots, validate_ranking_file


MODEL_SOURCES = [
    ("B_tfidf", "baseline", "M1_tfidf"),
    ("B_ae", "baseline", "M3_ae32"),
    ("M1a_full", "method", "rankings_M1a_full.csv"),
    ("M1b_section", "method", "rankings_M1b_section.csv"),
    ("M1c_section_ae", "method", "rankings_M1c_section_ae.csv"),
    ("M2_rerank", "method", "rankings_M2_rerank.csv"),
    ("M2x_holistic", "method", "rankings_M2x_holistic.csv"),
    ("M3a_siamese", "method", "rankings_M3a_siamese.csv"),
    ("M3a_rand", "method", "rankings_M3a_rand.csv"),
    ("M3b_siamese_fused", "method", "rankings_M3b_siamese_fused.csv"),
]

LABEL_USAGE = {
    "B_tfidf": "No held-out hire labels used to fit the baseline representation or ranking; folds are reporting-only.",
    "B_ae": "No held-out hire labels used to fit the baseline AE or ranking; folds are reporting-only.",
    "M1a_full": "M1 uses no GT-hire labels; this fold assignment is reporting-only.",
    "M1b_section": "M1 uses no GT-hire labels; this fold assignment is reporting-only.",
    "M1c_section_ae": "M1 uses no GT-hire labels; this fold assignment is reporting-only.",
    "M2_rerank": "M2 uses no GT-hire labels for judging or reranking; labels are used only for evaluation.",
    "M2x_holistic": "M2 uses no GT-hire labels for judging or reranking; labels are used only for evaluation.",
    "M3a_siamese": "Uses R-fold hire labels for training and V-fold labels for inner selection; T-fold labels are held out; descriptive only.",
    "M3a_rand": "Uses R-fold hire labels for training and V-fold labels for inner selection; T-fold labels are held out; descriptive only.",
    "M3b_siamese_fused": "Uses the same nested M3a folds; T-fold labels are held out; descriptive only.",
}


def validate_outer_folds(folds):
    required = {"fold", "split", "jd_id"}
    if not required.issubset(folds.columns):
        raise ValueError(f"m3_folds.csv is missing columns: {sorted(required - set(folds.columns))}")
    fold_ids = sorted(pd.to_numeric(folds.fold, errors="raise").astype(int).unique().tolist())
    if len(fold_ids) != 5:
        raise ValueError(f"Expected five outer folds, found {len(fold_ids)}")
    all_jds = set(folds.jd_id.astype(str))
    checks = []
    for fold_id in fold_ids:
        subset = folds[folds.fold.astype(int) == fold_id]
        sets = {split: set(subset.loc[subset.split == split, "jd_id"].astype(str))
                for split in ("T", "V", "R")}
        train_jds = sets["V"] | sets["R"]
        if len(sets["T"]) != 6 or len(sets["V"]) != 5 or len(sets["R"]) != 19:
            raise ValueError(
                f"Fold {fold_id} expected T=6, V=5, R=19; found "
                f"T={len(sets['T'])}, V={len(sets['V'])}, R={len(sets['R'])}"
            )
        if sets["T"] & train_jds or sets["V"] & sets["R"] or sets["T"] | train_jds != all_jds:
            raise ValueError(f"Fold {fold_id} JD partitions overlap or do not cover the corpus")
        checks.append({
            "fold": fold_id,
            "n_train_jds": len(train_jds),
            "n_inner_train_jds": len(sets["R"]),
            "n_validation_jds": len(sets["V"]),
            "n_test_jds": len(sets["T"]),
            "test_jds": sets["T"],
        })
    return checks


def known_hire_rank_map(frame, candidate_ids, jd_ids, relevant_cv_by_jd):
    validate_ranking_file(frame, candidate_ids, jd_ids, relevant_cv_by_jd)
    hires = frame[pd.to_numeric(frame.is_relevant, errors="coerce") == 1]
    return dict(zip(hires.jd_id.astype(str), hires["rank"].astype(int)))


def calculate_fold_records(fold_checks, rank_maps):
    fold_rows = []
    summary_rows = []
    for model, rank_map in rank_maps.items():
        recalls = []
        mrrs = []
        for check in fold_checks:
            jds = sorted(check["test_jds"])
            ranks = np.asarray([rank_map[jd_id] for jd_id in jds], dtype=int)
            recall = float(np.mean(ranks <= 10))
            mrr = float(np.mean(np.where(ranks <= 10, 1.0 / ranks, 0.0)))
            recalls.append(recall)
            mrrs.append(mrr)
            fold_rows.append({
                "record_type": "fold", "model": model, "fold": check["fold"],
                "n_train_jds": check["n_train_jds"],
                "n_inner_train_jds": check["n_inner_train_jds"],
                "n_validation_jds": check["n_validation_jds"],
                "n_test_jds": check["n_test_jds"],
                "recall_at_10": recall, "mrr_at_10": mrr,
                "recall_mean": None, "recall_sd": None,
                "mrr_mean": None, "mrr_sd": None,
                "label_usage": LABEL_USAGE[model],
            })
        summary_rows.append({
            "record_type": "mean_sd", "model": model, "fold": "mean_sd",
            "n_train_jds": 24, "n_inner_train_jds": 19,
            "n_validation_jds": 5, "n_test_jds": 6,
            "recall_at_10": None, "mrr_at_10": None,
            "recall_mean": float(np.mean(recalls)),
            "recall_sd": float(np.std(recalls, ddof=1)),
            "mrr_mean": float(np.mean(mrrs)),
            "mrr_sd": float(np.std(mrrs, ddof=1)),
            "label_usage": LABEL_USAGE[model],
        })
    return pd.DataFrame(fold_rows + summary_rows)


def plot_fold_heatmaps(frame, output_path):
    folds = sorted(frame.loc[frame.record_type == "fold", "fold"].astype(int).unique())
    present_models = set(frame.loc[frame.record_type == "fold", "model"].astype(str))
    models = [model for model, _, _ in MODEL_SOURCES if model in present_models]
    fig, axes = plt.subplots(1, 2, figsize=(15, 7), constrained_layout=True)
    for axis, metric, title, cmap, upper in (
        (axes[0], "recall_at_10", "Recall@10 by outer fold", "YlGnBu", 1.0),
        (axes[1], "mrr_at_10", "MRR@10 by outer fold", "magma", None),
    ):
        matrix = np.asarray([
            [float(frame.loc[(frame.record_type == "fold") & (frame.model == model)
                             & (frame.fold.astype(str) == str(fold)), metric].iloc[0])
             for fold in folds]
            for model in models
        ])
        image = axis.imshow(matrix, aspect="auto", cmap=cmap, vmin=0,
                            vmax=upper if upper is not None else max(0.5, float(matrix.max())))
        axis.set_title(title)
        axis.set_xlabel("Outer fold")
        axis.set_xticks(np.arange(len(folds)), [str(fold) for fold in folds])
        axis.set_yticks(np.arange(len(models)), models)
        axis.set_ylabel("Model")
        threshold = float(matrix.max()) * 0.55
        for row in range(matrix.shape[0]):
            for column in range(matrix.shape[1]):
                axis.text(column, row, f"{matrix[row, column]:.2f}", ha="center", va="center",
                          color="white" if matrix[row, column] < threshold else "black", fontsize=8)
        fig.colorbar(image, ax=axis, shrink=0.8)
    fig.suptitle("Known-hire metrics across the five M3 outer folds\n"
                 "All folds contain 24 training JDs and 6 test JDs")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=180)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=None)
    parser.add_argument("--input-root", default=None)
    parser.add_argument("--output-root", default=None)
    args = parser.parse_args()
    config = load_config(args.config)
    input_root, output_root = resolve_io_roots(config["_out_dir"], args.input_root, args.output_root)
    processed = input_root / "data" / "processed"
    methods_data = processed / "methods"
    methods_dir = input_root / "results" / "methods"
    output_dir = output_root / "results" / "methods"
    folds = pd.read_csv(methods_dir / "m3_folds.csv")
    fold_checks = validate_outer_folds(folds)
    gt = pd.read_csv(processed / "ground_truth.csv")
    jd_ids = gt.jd_id.astype(str).tolist()
    hired_by_jd = dict(zip(gt.jd_id.astype(str), gt.hired_cv_id.astype(str)))
    candidate_ids = pd.read_csv(methods_data / "candidate_pool_ids.csv").cv_id.astype(str).tolist()
    baseline = pd.read_csv(processed / "rankings.csv")
    rank_maps = {}
    for public_name, source_kind, source_name in MODEL_SOURCES:
        if source_kind == "baseline":
            frame = baseline[baseline.model == source_name].copy()
            frame["model"] = public_name
        else:
            frame = pd.read_csv(methods_dir / source_name)
        rank_maps[public_name] = known_hire_rank_map(frame, candidate_ids, jd_ids, hired_by_jd)

    result = calculate_fold_records(fold_checks, rank_maps)
    output_dir.mkdir(parents=True, exist_ok=True)
    output_csv = output_dir / "per_fold_all_models.csv"
    result.to_csv(output_csv, index=False)
    figure_path = output_dir / "figures" / "per_fold_all_models.png"
    plot_fold_heatmaps(result, figure_path)
    notes_path = output_dir / "per_fold_all_models.md"
    notes_path.write_text(
        "# Per-fold Metrics Across All Models\n\n"
        "Metrics are computed from existing rankings only; no training or LLM calls were made.\n\n"
        "All five outer folds were verified: 24 non-test training JDs (19 inner-train + 5 validation) "
        "and 6 test JDs per fold. M3 uses R-fold hire labels for training and V-fold labels for inner "
        "selection; T-fold labels are held out. Baseline, M1, and M2 do not use any of these fold labels "
        "for fitting or ranking; this partition is reporting-only for those models. M3 results are descriptive.\n\n"
        f"CSV: `{output_csv.name}`. Figure: `{figure_path.name}`.\n",
        encoding="utf-8",
    )
    print(pd.DataFrame(fold_checks).drop(columns="test_jds").to_json(orient="records", indent=2))
    print(f"wrote {output_csv}")
    print(f"wrote {figure_path}")
    print(f"wrote {notes_path}")


if __name__ == "__main__":
    main()