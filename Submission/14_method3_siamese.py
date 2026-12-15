#!/usr/bin/env python3
"""Train the nested-CV NumPy Siamese adapter and write out-of-fold rankings."""

import argparse
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.adapter import adapt_vector, train_adapter
from src.config import load_config
from src.embeddings import cache_key, load_vector_cache, model_cache_dir
from src.folds import build_nested_folds, build_triplets, sample_anchor_negatives
from src.gate import check_baseline_gate
from src.preregistration import verify_preregistration
from src.ranking import rank_with_tiebreak, resolve_io_roots, validate_ranking_file, zscore


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def read_jsonl(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def make_triplets(anchor_ids, allowed_jds, fold, hired_by_jd, role_by_jd, pool_ids,
                  m1a_by_jd, negative_config, seed, variant):
    triplets = []
    stats = []
    for anchor_index, jd_id in enumerate(sorted(anchor_ids)):
        negative_ids, counts = sample_anchor_negatives(
            anchor_jd=jd_id,
            positive_cv=hired_by_jd[jd_id],
            pool_cv_ids=pool_ids,
            training_jd_ids=allowed_jds,
            hired_cv_by_jd=hired_by_jd,
            role_family_by_jd=role_by_jd,
            m1a_ranked_cv_ids=m1a_by_jd[jd_id],
            n_per_anchor=int(negative_config["n_per_anchor"]),
            hard_from_top=int(negative_config["hard_from_m1a_top"]),
            other_train_hired=negative_config["other_train_hired"],
            other_hired_max=int(negative_config["other_hired_max"]),
            seed=seed + anchor_index,
            variant=variant,
        )
        triplets.extend((jd_id, hired_by_jd[jd_id], negative_id) for negative_id in negative_ids)
        stats.append({"fold": fold, "jd_id": jd_id, "variant": variant, **counts})
    return triplets, stats


def score_jd(jd_id, candidate_ids, jd_vectors, cv_vectors, matrix_a, matrix_b):
    query = adapt_vector(jd_vectors[jd_id], matrix_a, matrix_b)
    scores = {cv_id: float(query @ adapt_vector(cv_vectors[cv_id], matrix_a, matrix_b))
              for cv_id in candidate_ids}
    return scores


def validation_mrr(jd_ids, candidate_ids, relevant_by_jd, jd_vectors, cv_vectors, matrix_a, matrix_b):
    reciprocal_ranks = []
    for jd_id in jd_ids:
        scores = score_jd(jd_id, candidate_ids, jd_vectors, cv_vectors, matrix_a, matrix_b)
        ordered = rank_with_tiebreak(scores)
        rank = ordered.index(relevant_by_jd[jd_id]) + 1
        reciprocal_ranks.append(1.0 / rank if rank <= 10 else 0.0)
    return float(np.mean(reciprocal_ranks)) if reciprocal_ranks else 0.0


def train_outer_fold(fold, seed, variant, config, jd_vectors, cv_vectors,
                     candidate_ids, relevant_by_jd, role_by_jd, pool_ids, m1a_by_jd):
    settings = config["methods"]["m3"]
    negative_config = settings["negatives"]
    base_seed = int(seed) + int(fold["fold"]) * 10000
    train_triplets, train_stats = make_triplets(
        fold["R"], fold["R"], fold["fold"], relevant_by_jd, role_by_jd,
        pool_ids, m1a_by_jd, negative_config, base_seed, variant,
    )
    validation_triplets, validation_stats = make_triplets(
        fold["V"], fold["V"], fold["fold"], relevant_by_jd, role_by_jd,
        pool_ids, m1a_by_jd, negative_config, base_seed + 5000, variant,
    )
    candidates = settings["inner_search"]
    search_rows = []
    best = None
    combination_index = 0
    for rank in candidates["rank"]:
        for margin in candidates["margin"]:
            matrix_a, matrix_b, summary = train_adapter(
                jd_vectors, cv_vectors, train_triplets, validation_triplets,
                rank=int(rank), margin=float(margin), l2=float(settings["l2"]),
                learning_rate=float(settings["lr"]), max_epochs=int(settings["max_epochs"]),
                patience=int(settings["patience"]), seed=base_seed + combination_index,
            )
            mrr = validation_mrr(
                fold["V"], candidate_ids, relevant_by_jd, jd_vectors, cv_vectors,
                matrix_a, matrix_b,
            )
            row = {"fold": fold["fold"], "seed": seed, "variant": variant,
                   "rank": int(rank), "margin": float(margin),
                   "best_epoch": int(summary["best_epoch"]), "inner_mrr_at_10": mrr}
            search_rows.append(row)
            selection_key = (mrr, -int(rank), -float(margin))
            if best is None or selection_key > best["selection_key"]:
                best = {"rank": int(rank), "margin": float(margin),
                        "best_epoch": int(summary["best_epoch"]), "selection_key": selection_key}
            combination_index += 1

    refit_jds = sorted(set(fold["R"]) | set(fold["V"]))
    refit_triplets, refit_stats = make_triplets(
        refit_jds, refit_jds, fold["fold"], relevant_by_jd, role_by_jd,
        pool_ids, m1a_by_jd, negative_config, base_seed + 9000, variant,
    )
    matrix_a, matrix_b, refit_summary = train_adapter(
        jd_vectors, cv_vectors, refit_triplets, None,
        rank=best["rank"], margin=best["margin"], l2=float(settings["l2"]),
        learning_rate=float(settings["lr"]), max_epochs=int(best["best_epoch"]),
        patience=int(settings["patience"]), seed=base_seed + 9999,
    )
    rows = []
    for jd_id in fold["T"]:
        scores = score_jd(jd_id, candidate_ids, jd_vectors, cv_vectors, matrix_a, matrix_b)
        for rank, cv_id in enumerate(rank_with_tiebreak(scores), 1):
            rows.append({"model": "M3a_rand" if variant == "random" else "M3a_siamese",
                         "jd_id": jd_id, "cv_id": cv_id, "rank": rank,
                         "score": scores[cv_id], "fold": fold["fold"], "seed": seed,
                         "is_relevant": int(cv_id == relevant_by_jd[jd_id])})
    history = [{"fold": fold["fold"], "seed": seed, "variant": variant,
                "best_epoch": refit_summary["best_epoch"], **row}
               for row in refit_summary["history"]]
    triplet_stats = train_stats + validation_stats + refit_stats
    return rows, search_rows, history, triplet_stats, (matrix_a, matrix_b, best)


def build_fused_rankings(m3_frame, m1c_frame):
    rows = []
    for jd_id, subset in m3_frame.groupby("jd_id", sort=False):
        m1c = m1c_frame[m1c_frame.jd_id.astype(str) == str(jd_id)]
        m1c_scores = dict(zip(m1c.cv_id.astype(str), m1c.score.astype(float)))
        subset_scores = dict(zip(subset.cv_id.astype(str), subset.score.astype(float)))
        cv_ids = list(subset_scores)
        fused = 0.5 * zscore([subset_scores[cv_id] for cv_id in cv_ids]) + 0.5 * zscore(
            [m1c_scores[cv_id] for cv_id in cv_ids]
        )
        score_by_cv = dict(zip(cv_ids, fused))
        relevant = dict(zip(subset.cv_id.astype(str), subset.is_relevant.astype(int)))
        for rank, cv_id in enumerate(rank_with_tiebreak(score_by_cv), 1):
            rows.append({"model": "M3b_siamese_fused", "jd_id": str(jd_id), "cv_id": cv_id,
                         "rank": rank, "score": float(score_by_cv[cv_id]),
                         "fold": int(subset["fold"].iloc[0]), "seed": int(subset["seed"].iloc[0]),
                         "is_relevant": int(relevant[cv_id])})
    return pd.DataFrame(rows)


def build_seeded_fused_rankings(m3a_frame, m1c_frame, seeds):
    fused_frames = []
    for seed in seeds:
        seed_frame = m3a_frame[m3a_frame.seed.astype(int) == int(seed)]
        fused_frames.append(build_fused_rankings(seed_frame, m1c_frame))
    return pd.concat(fused_frames, ignore_index=True) if fused_frames else pd.DataFrame()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=None)
    parser.add_argument("--input-root", default=None)
    parser.add_argument("--output-root", default=None)
    parser.add_argument("--registration-root", default=None)
    parser.add_argument("--allow-provisional", action="store_true")
    parser.add_argument("--allow-unregistered", action="store_true")
    args = parser.parse_args()
    config = load_config(args.config)
    input_root, output_root = resolve_io_roots(config["_out_dir"], args.input_root, args.output_root)
    registration_root = Path(args.registration_root or input_root).resolve()
    registration_status, _ = verify_preregistration(
        registration_root, allow_unregistered=args.allow_unregistered
    )
    if args.allow_unregistered:
        registration_status = "POST_HOC"
    gate = check_baseline_gate(input_root, output_root, allow_provisional=args.allow_provisional)
    if not gate["passed"] and not args.allow_provisional:
        raise SystemExit(2)
    registration = input_root / "results" / "methods" / "preregistration.json"
    if not registration.exists() and not args.allow_unregistered:
        raise SystemExit(f"Missing pre-registration: {registration}")

    methods = config["methods"]
    embedding = methods["embedding"]
    environment = json.loads((input_root / "results" / "methods" / "environment.json").read_text(encoding="utf-8"))
    model_digest = environment["embedding"]["model_digest"]
    cache_dir = model_cache_dir(input_root / embedding["cache_dir"], model_digest)
    cache_index, cache_vectors = load_vector_cache(cache_dir)
    sections = read_jsonl(input_root / "data" / "processed" / "methods" / "sections.jsonl")
    docs = read_jsonl(input_root / "data" / "processed" / "documents.jsonl")
    docs_by_id = {row["doc_id"]: row for row in docs}
    jd_ids = [str(row["doc_id"]) for row in sections if row["doc_type"] == "gt_jd"]
    candidate_ids = sorted(
        str(row["doc_id"]) for row in sections if row["doc_type"] in ("gt_cv", "pool_cv")
        and docs_by_id[row["doc_id"]].get("split") != "excluded_duplicate_cv"
    )
    required_document_ids = set(jd_ids) | set(candidate_ids)
    vectors = {}
    for document in sections:
        doc_id = str(document["doc_id"])
        if doc_id not in required_document_ids:
            continue
        text = str(document.get("sections", {}).get("full", "") or "").strip()
        if not text:
            raise SystemExit(f"M3 requires a non-empty full section: {doc_id}")
        key = cache_key("ollama", embedding["model"], model_digest, text)
        if key not in cache_index:
            raise SystemExit(f"Missing M3 full-section embedding cache key: {doc_id}")
        vectors[text] = cache_vectors[cache_index[key]]

    jd_vectors = {row["doc_id"]: vectors[row["sections"]["full"]]
                  for row in sections if row["doc_type"] == "gt_jd"}
    cv_vectors = {row["doc_id"]: vectors[row["sections"]["full"]]
                  for row in sections if row["doc_type"] in ("gt_cv", "pool_cv")}
    ground_truth = pd.read_csv(input_root / "data" / "processed" / "ground_truth.csv")
    relevant_by_jd = dict(zip(ground_truth.jd_id.astype(str), ground_truth.hired_cv_id.astype(str)))
    role_by_jd = {row["doc_id"]: row.get("role_family") for row in docs if row["doc_type"] == "gt_jd"}
    m1a = pd.read_csv(input_root / "results" / "methods" / "rankings_M1a_full.csv")
    m1a_by_jd = {jd_id: group.sort_values("rank").cv_id.astype(str).tolist()
                 for jd_id, group in m1a.groupby(m1a.jd_id.astype(str), sort=False)}
    folds = build_nested_folds(
        jd_ids, relevant_by_jd, role_by_jd,
        n_folds=int(methods["m3"]["outer_folds"]),
        inner_val_jds=int(methods["m3"]["inner_val_jds"]),
        seed=int(methods["m3"]["fold_seed"]),
    )
    fold_rows = [
        {"fold": fold["fold"], "split": split, "jd_id": jd_id,
         "role_family": role_by_jd.get(jd_id, "unknown")}
        for fold in folds for split in ("T", "V", "R") for jd_id in fold[split]
    ]
    output_methods = output_root / "results" / "methods"
    output_methods.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(fold_rows).to_csv(output_methods / "m3_folds.csv", index=False)
    pool_ids = {cv_id for cv_id in candidate_ids if docs_by_id[cv_id]["doc_type"] == "pool_cv"}
    all_rows = {"M3a_siamese": [], "M3a_rand": []}
    search_rows, history_rows, triplet_rows = [], [], []
    settings = methods["m3"]
    for variant, model_name in (("main", "M3a_siamese"), ("random", "M3a_rand")):
        for seed in settings["seeds"]:
            for fold in folds:
                rows, searches, history, stats, parameters = train_outer_fold(
                    fold, int(seed), variant, config, jd_vectors, cv_vectors,
                    candidate_ids, relevant_by_jd, role_by_jd, pool_ids, m1a_by_jd,
                )
                all_rows[model_name].extend(rows)
                search_rows.extend(searches)
                history_rows.extend(history)
                triplet_rows.extend(stats)
                if int(seed) == 42:
                    models_root = output_root / "models" / "methods" / "m3"
                    models_root.mkdir(parents=True, exist_ok=True)
                    matrix_a, matrix_b, best = parameters
                    np.savez_compressed(models_root / f"fold_{fold['fold']}_seed_{seed}_{variant}.npz",
                                        A=matrix_a, B=matrix_b, best_rank=best["rank"],
                                        best_margin=best["margin"], best_epoch=best["best_epoch"])

    all_seed_frames = {model_name: pd.DataFrame(rows) for model_name, rows in all_rows.items()}
    m1c = pd.read_csv(input_root / "results" / "methods" / "rankings_M1c_section_ae.csv")
    all_seed_frames["M3b_siamese_fused"] = build_seeded_fused_rankings(
        all_seed_frames["M3a_siamese"], m1c, settings["seeds"]
    )
    output_frames = {}
    for model_name, all_seed_frame in all_seed_frames.items():
        frame = all_seed_frame[all_seed_frame.seed.astype(int) == 42].copy()
        validate_ranking_file(frame, candidate_ids, jd_ids, relevant_by_jd)
        output_frames[model_name] = frame
        frame.to_csv(output_methods / f"rankings_{model_name}.csv", index=False)
    pd.DataFrame(search_rows).to_csv(output_methods / "m3_inner_search.csv", index=False)
    pd.DataFrame(history_rows).to_csv(output_methods / "m3_training_history.csv", index=False)
    pd.DataFrame(triplet_rows).to_csv(output_methods / "m3_triplet_stats.csv", index=False)

    fold_metric_rows = []
    seed_metric_rows = []
    descriptive_rows = []
    baseline_rankings = pd.read_csv(input_root / "data" / "processed" / "rankings.csv")
    baseline_hires = baseline_rankings[
        (baseline_rankings.model == "M3_ae32") & (baseline_rankings.is_relevant == 1)
    ]
    baseline_hire_ranks = dict(zip(baseline_hires.jd_id.astype(str), baseline_hires["rank"].astype(int)))
    m1a_hires = m1a[m1a.is_relevant == 1]
    m1a_hire_ranks = dict(zip(m1a_hires.jd_id.astype(str), m1a_hires["rank"].astype(int)))
    for model_name, all_seed_frame in all_seed_frames.items():
        for fold in folds:
            subset = all_seed_frame[(all_seed_frame.seed.astype(int) == 42)
                                    & all_seed_frame.jd_id.astype(str).isin(fold["T"])]
            relevant = subset[subset.is_relevant == 1].drop_duplicates("jd_id").set_index("jd_id")
            ranks = relevant["rank"].astype(float).to_numpy()
            reciprocal = np.where(ranks <= 10, 1.0 / ranks, 0.0)
            fold_jds = list(fold["T"])
            baseline_fold_ranks = np.asarray([baseline_hire_ranks[jd_id] for jd_id in fold_jds], dtype=float)
            m1a_fold_ranks = np.asarray([m1a_hire_ranks[jd_id] for jd_id in fold_jds], dtype=float)
            fold_metric_rows.append({"model": model_name, "fold": fold["fold"], "n_jds": len(ranks),
                                     "hits_at_10": int((ranks <= 10).sum()),
                                     "recall_at_10": float(np.mean(ranks <= 10)),
                                     "mrr_at_10": float(reciprocal.mean()),
                                     "delta_recall_at_10_vs_B_ae": float(np.mean(ranks <= 10) - np.mean(baseline_fold_ranks <= 10)),
                                     "delta_recall_at_10_vs_M1a_full": float(np.mean(ranks <= 10) - np.mean(m1a_fold_ranks <= 10))})
        for seed in settings["seeds"]:
            seed_rows = all_seed_frame[all_seed_frame.seed.astype(int) == int(seed)]
            relevant = seed_rows[seed_rows.is_relevant == 1].drop_duplicates("jd_id")
            ranks = relevant["rank"].astype(float).to_numpy()
            reciprocal = np.where(ranks <= 10, 1.0 / ranks, 0.0)
            seed_metric_rows.append({"model": model_name, "seed": int(seed),
                                     "recall_at_10": float(np.mean(ranks <= 10)),
                                     "mrr_at_10": float(reciprocal.mean())})
        seed42 = all_seed_frame[all_seed_frame.seed.astype(int) == 42]
        relevant = seed42[seed42.is_relevant == 1].drop_duplicates("jd_id")
        ranks = relevant["rank"].astype(float).to_numpy()
        fold_subset = [row for row in fold_metric_rows if row["model"] == model_name]
        descriptive_rows.append({
            "model": model_name, "n_jds": len(ranks), "hits_at_10": int((ranks <= 10).sum()),
            "recall_at_10": float(np.mean(ranks <= 10)),
            "mrr_at_10": float(np.mean(np.where(ranks <= 10, 1.0 / ranks, 0.0))),
            "fold_recall_at_10": ";".join(f"{row['recall_at_10']:.6f}" for row in fold_subset),
            "fold_recall_mean": float(np.mean([row["recall_at_10"] for row in fold_subset])),
            "fold_recall_sd": float(np.std([row["recall_at_10"] for row in fold_subset], ddof=1)),
            "fold_delta_vs_B_ae": ";".join(f"{row['delta_recall_at_10_vs_B_ae']:.6f}" for row in fold_subset),
            "fold_delta_vs_M1a_full": ";".join(f"{row['delta_recall_at_10_vs_M1a_full']:.6f}" for row in fold_subset),
        })
    pd.DataFrame(fold_metric_rows).to_csv(output_methods / "m3_fold_metrics.csv", index=False)
    pd.DataFrame(seed_metric_rows).to_csv(output_methods / "m3_seed_variance.csv", index=False)
    pd.DataFrame(descriptive_rows).to_csv(output_methods / "m3_descriptive.csv", index=False)
    summary = {
        "folds": len(folds), "seeds": list(settings["seeds"]),
        "candidate_count": len(candidate_ids), "jd_count": len(jd_ids),
        "statistical_role": "descriptive_only", "registration_status": registration_status,
    }
    (output_methods / "m3_run_status.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()