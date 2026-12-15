#!/usr/bin/env python3
"""Register and compare methods against the frozen baseline artifacts."""

import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
PROJECT_ROOT = ROOT.parent
sys.path.insert(0, str(ROOT))
from src.config import load_config
from src.audits import summarize_constraint_audit, summarize_reason_audit
from src.gate import check_baseline_gate
from src.metrics import (
    exact_mcnemar,
    holm_adjust,
    paired_bootstrap_delta,
    paired_hit_counts,
    summarize_ranks,
    wilcoxon_mrr_test,
)
from src.ranking import resolve_io_roots, validate_ranking_file


METHOD_CODE = [
    "src/sections.py", "src/sensitive.py", "src/embeddings.py", "src/ranking.py",
    "src/metrics.py", "src/gate.py", "src/judge.py", "src/adapter.py", "src/folds.py",
    "src/preregistration.py", "src/audits.py",
    "scripts/10_build_sections.py", "scripts/10b_b_ae_audit.py", "scripts/11_embed_documents.py",
    "scripts/12_method1_biencoder.py", "scripts/13_method2_rerank.py",
    "scripts/14_method3_siamese.py", "scripts/15_compare_methods.py",
    "scripts/16_method_error_analysis.py", "scripts/17_invariance_check.py",
    "scripts/04_rank_and_evaluate.py", "src/data.py", "src/llm.py", "src/keywords.py", "src/config.py",
]
DATA_FILES = [
    "data/processed/documents.jsonl", "data/processed/ground_truth.csv",
    "data/processed/jd_extracted.jsonl", "data/processed/cv_extracted.jsonl",
    "data/processed/rankings.csv", "data/processed/methods/candidate_pool_ids.csv",
    "data/processed/methods/anon_map.json", "data/processed/methods/sections.jsonl",
    "results/methods/sensitive_rewrites.csv", "results/methods/b_ae_sensitive_audit.csv",
    "results/methods/b_ae_sensitive_clusters.csv", "results/methods/b_ae_fusion_decision.json",
    "data/processed/keyword_to_cluster.json", "data/processed/keyword_clusters.csv",
    "models/keyword_mapper.pkl", "data/processed/document_keyword_matrix.npz",
    "data/processed/heldout_keyword_coverage.csv",
    "results/checks_report.json", "results/tables/f1_leakage_summary.csv",
    "results/tables/extraction_quality_summary.csv", "data/processed/extraction_summary.json",
]


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def markdown_table(frame):
    if frame.empty:
        return "_No rows._"
    columns = [str(column) for column in frame.columns]
    lines = ["| " + " | ".join(columns) + " |", "|" + "|".join(["---"] * len(columns)) + "|"]
    for row in frame.itertuples(index=False, name=None):
        cells = []
        for value in row:
            if isinstance(value, (list, tuple, dict)):
                cells.append(json.dumps(value, ensure_ascii=False))
            elif value is None or (np.isscalar(value) and pd.isna(value)):
                cells.append("")
            else:
                cells.append(str(value))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def story_tbd_sources():
    return [
        {"story_element": "Baseline results", "source_files": "VALIDATION.md; data/processed/metrics_summary.csv",
         "fields": "recall_at_10, hits, mrr_at_10 by model"},
        {"story_element": "B_role within-family reference", "source_files": "results/tables/role_family_pool_audit.csv",
         "fields": "random_within_family_recall_at_10 where jd_id=__mean__"},
        {"story_element": "Primary M2 vs B_ae test", "source_files": "results/methods/primary_test.json",
         "fields": "delta, paired_bootstrap.ci_low/ci_high, p_value, fixed, broken"},
        {"story_element": "Exploratory metrics and tests", "source_files": "results/methods/method_comparison.csv; results/methods/exploratory_tests.csv",
         "fields": "Recall@10, hits, MRR@10, delta, CI, Holm-adjusted p"},
        {"story_element": "M2 reliability", "source_files": "results/methods/m2_reason_coverage.csv; results/methods/m2_run_status.json",
         "fields": "shortlisted_pairs, readable_reasons, imputed_pairs, fallback_jds, constraint_imputed, constraint_downgraded, seed-7 stability"},
        {"story_element": "Reason and constraint audits", "source_files": "results/methods/m2_reason_audit_result.json; results/methods/m2_constraint_audit_result.json",
         "fields": "weighted support/CI/denominators; false-violation count/denominator/agreement"},
        {"story_element": "M3 descriptive results", "source_files": "results/methods/m3_descriptive.csv; results/methods/m3_fold_metrics.csv; results/methods/m3_seed_variance.csv",
         "fields": "overall metrics, per-fold values, fold mean/SD, whole-procedure seed variance"},
        {"story_element": "Fairness and baseline fusion", "source_files": "results/methods/invariance_check.json; results/methods/sensitive_rewrites.csv; results/methods/b_ae_fusion_decision.json",
         "fields": "invariance status/assertions, rewrite count, use_b_ae_in_m1c"},
        {"story_element": "Baseline misses fixed/broken", "source_files": "results/methods/transitions.csv",
         "fields": "per-model transition counts: fixed, broken, still-miss, still-hit"},
    ]


def location_filter_enabled(config):
    return bool(config.get("methods", config).get("m2", {}).get("location_filter", {}).get("enabled", False))


def annotate_constraint_audit_applicability(result, filter_enabled):
    if result.get("status") == "not_applicable" and not filter_enabled:
        return {**result, "reason": "location_filter_disabled"}
    return result


def write_comparison_figures(output_methods, rank_vectors, primary_test, exploratory):
    figure_dir = output_methods / "figures"
    figure_dir.mkdir(parents=True, exist_ok=True)
    names = [name for name in rank_vectors if name not in {"M0_random"}]
    if names:
        figure, axis = plt.subplots(figsize=(max(8, len(names) * 0.8), 5))
        rng = np.random.default_rng(42)
        for index, name in enumerate(names):
            ranks = rank_vectors[name].to_numpy(dtype=float)
            axis.scatter(index + rng.normal(0, 0.035, len(ranks)), ranks, s=18, alpha=0.65)
        axis.set_xticks(range(len(names)), names, rotation=35, ha="right")
        axis.set_ylabel("Known-hire rank (lower is better)")
        axis.set_ylim(131, 0)
        axis.set_title("Known-hire ranks by model")
        figure.tight_layout()
        figure.savefig(figure_dir / "known_hire_ranks.png", dpi=160)
        plt.close(figure)

    primary_interval = primary_test["paired_bootstrap"]
    deltas = [{"model": "M2_rerank (primary)", "delta": primary_test["delta"],
               "ci_low": primary_interval["ci_low"], "ci_high": primary_interval["ci_high"]}]
    for row in exploratory:
        if row["metric"] == "recall_at_10" and row["model"] != "M2_rerank":
            deltas.append(row)
    if deltas:
        figure, axis = plt.subplots(figsize=(8, max(4, len(deltas) * 0.35)))
        y_values = np.arange(len(deltas))
        estimates = np.asarray([row["delta"] for row in deltas])
        lower = estimates - np.asarray([row["ci_low"] for row in deltas])
        upper = np.asarray([row["ci_high"] for row in deltas]) - estimates
        axis.errorbar(estimates, y_values, xerr=[lower, upper], fmt="o", capsize=3)
        axis.axvline(0, color="black", linewidth=1)
        axis.set_yticks(y_values, [row["model"] for row in deltas])
        axis.set_xlabel("Δ Recall@10 vs B_ae (95% paired bootstrap CI)")
        axis.set_title("Primary and exploratory comparisons")
        figure.tight_layout()
        figure.savefig(figure_dir / "delta_recall_at_10.png", dpi=160)
        plt.close(figure)


def _fingerprint(root, relative_paths):
    result = {}
    missing = []
    for relative in relative_paths:
        path = root / relative
        if path.is_file():
            result[relative.replace("\\", "/")] = sha256_file(path)
        elif path.is_dir():
            files = sorted(item for item in path.rglob("*") if item.is_file())
            if not files:
                missing.append(relative)
            for item in files:
                name = item.relative_to(root).as_posix()
                result[name] = sha256_file(item)
        else:
            missing.append(relative)
    return result, missing


def collect_fingerprints(root, config):
    fixed_paths = METHOD_CODE + DATA_FILES + [
        "config.yaml", "prompts/judge_system.txt", "prompts/judge_user.txt",
        "results/methods/environment.json",
    ]
    paths, missing = _fingerprint(root, fixed_paths)
    embedding_cache = root / config["methods"]["embedding"]["cache_dir"]
    if embedding_cache.exists():
        cache_hashes, cache_missing = _fingerprint(root, [embedding_cache.relative_to(root).as_posix()])
        paths.update(cache_hashes)
        missing.extend(cache_missing)
    freeze = subprocess.check_output(
        [sys.executable, "-m", "pip", "freeze"], text=True, cwd=str(root)
    )
    paths["environment/pip-freeze.sha256"] = hashlib.sha256(freeze.encode("utf-8")).hexdigest()
    environment_path = root / "results" / "methods" / "environment.json"
    environment = json.loads(environment_path.read_text(encoding="utf-8")) if environment_path.exists() else {}
    return paths, sorted(set(missing)), environment


def _check_registration_preconditions(root, config, allow_provisional=False):
    output_methods = root / "results" / "methods"
    gate = check_baseline_gate(root, root, allow_provisional=allow_provisional)
    failures = []
    if not gate["passed"] and not allow_provisional:
        failures.append("baseline gate failed")

    coverage_gate = output_methods / "section_coverage_gate.csv"
    acceptance = output_methods / "section_coverage_acceptance.json"
    if coverage_gate.exists():
        coverage = pd.read_csv(coverage_gate)
        if "passed" not in coverage or not coverage["passed"].astype(bool).all():
            if not acceptance.exists():
                failures.append("section coverage gate failed without an acceptance record")
    else:
        failures.append("section_coverage_gate.csv is missing")

    fusion_path = output_methods / "b_ae_fusion_decision.json"
    if not fusion_path.exists():
        failures.append("b_ae_fusion_decision.json is missing")

    embedding_status_path = output_methods / "embedding_cache_status.csv"
    if not embedding_status_path.exists():
        failures.append("embedding_cache_status.csv is missing")
    else:
        status = pd.read_csv(embedding_status_path)
        if "n_missing" not in status or int(status["n_missing"].sum()) != 0:
            failures.append("embedding cache is incomplete")

    environment_path = output_methods / "environment.json"
    environment = json.loads(environment_path.read_text(encoding="utf-8")) if environment_path.exists() else {}
    if not environment.get("embedding", {}).get("model_digest"):
        failures.append("embedding model digest is unresolved")
    if not environment.get("judge", {}).get("model_digest"):
        failures.append("judge model digest is unresolved")
    if config["methods"]["m2"].get("enable_m2b_cross_encoder") and not environment.get("cross_encoder", {}).get("model_digest"):
        failures.append("enabled cross-encoder digest is unresolved")

    for relative in ("sections.jsonl", "anon_map.json", "candidate_pool_ids.csv"):
        if not (root / "data" / "processed" / "methods" / relative).exists():
            failures.append(f"Stage 10 output is missing: {relative}")
    if failures:
        raise SystemExit("Cannot register: " + "; ".join(failures))
    return gate


def register(root, config, allow_provisional=False, amendment=None):
    _check_registration_preconditions(root, config, allow_provisional)
    fingerprints, missing, environment = collect_fingerprints(root, config)
    if missing:
        raise SystemExit("Cannot register; missing fingerprint inputs: " + ", ".join(missing))
    registration_path = root / "results" / "methods" / "preregistration.json"
    prior = json.loads(registration_path.read_text(encoding="utf-8")) if registration_path.exists() else None
    registration = {
        "status": "AMENDED" if amendment else "REGISTERED",
        "registered_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "primary": config["methods"]["eval"]["primary"],
        "exploratory_correction": config["methods"]["eval"]["exploratory_correction"],
        "fingerprints": fingerprints,
        "environment": environment,
    }
    if amendment:
        registration["amendment"] = amendment
        registration["previous_fingerprints"] = prior.get("fingerprints", {}) if prior else {}
    registration_path.parent.mkdir(parents=True, exist_ok=True)
    registration_path.write_text(json.dumps(registration, indent=2), encoding="utf-8")
    return registration


def verify_registration(root, config, allow_unregistered=False):
    path = root / "results" / "methods" / "preregistration.json"
    if not path.exists():
        if allow_unregistered:
            return "POST_HOC", {"missing_registration": True}
        raise SystemExit("Missing preregistration; register before evaluating method rankings")
    registration = json.loads(path.read_text(encoding="utf-8"))
    current, missing, _ = collect_fingerprints(root, config)
    original = registration.get("fingerprints", {})
    differences = {
        key: {"registered": original.get(key), "current": current.get(key)}
        for key in sorted(set(original) | set(current))
        if original.get(key) != current.get(key)
    }
    differences["missing_inputs"] = missing
    if differences and (len(differences) > 1 or differences.get("missing_inputs")):
        (root / "results" / "methods" / "registration_diff.json").write_text(
            json.dumps(differences, indent=2), encoding="utf-8"
        )
        return "POST_HOC", differences
    return registration.get("status", "REGISTERED"), differences


def ranking_hire_ranks(frame):
    relevant = frame[pd.to_numeric(frame["is_relevant"], errors="coerce") == 1]
    if relevant.duplicated("jd_id").any():
        raise ValueError("Ranking file has multiple known positives for a JD")
    return relevant.set_index(relevant.jd_id.astype(str))["rank"].astype(int).sort_index()


def ranking_row(model_name, ranks):
    summary = summarize_ranks(ranks.to_numpy())
    return {"model": model_name, **summary}


def _load_method_frame(path, candidate_ids, jd_ids, relevant_cv_by_jd):
    frame = pd.read_csv(path)
    validate_ranking_file(frame, candidate_ids, jd_ids, relevant_cv_by_jd)
    return frame


def compare(root, output_root, config, allow_unregistered=False, allow_provisional=False):
    output_methods = output_root / "results" / "methods"
    output_methods.mkdir(parents=True, exist_ok=True)
    status, differences = verify_registration(root, config, allow_unregistered)
    gate = check_baseline_gate(root, output_root, allow_provisional=allow_provisional)
    if not gate["passed"] and not allow_provisional:
        raise SystemExit("Baseline gate failed; comparison blocked")

    processed = root / "data" / "processed"
    gt = pd.read_csv(processed / "ground_truth.csv")
    jd_ids = gt.jd_id.astype(str).tolist()
    relevant_cv_by_jd = dict(zip(gt.jd_id.astype(str), gt.hired_cv_id.astype(str)))
    candidate_ids = pd.read_csv(output_root / "data" / "processed" / "methods" / "candidate_pool_ids.csv").cv_id.astype(str).tolist()
    baseline = pd.read_csv(processed / "rankings.csv")
    models = {"B_ae": baseline[baseline.model == "M3_ae32"].copy(),
              "B_tfidf": baseline[baseline.model == "M1_tfidf"].copy()}
    for model_name, frame in models.items():
        frame["model"] = model_name
        validate_ranking_file(frame, candidate_ids, jd_ids, relevant_cv_by_jd)

    method_files = {
        "M1a_full": "rankings_M1a_full.csv",
        "M1b_section": "rankings_M1b_section.csv",
        "M1c_section_ae": "rankings_M1c_section_ae.csv",
        "M2_rerank": "rankings_M2_rerank.csv",
        "M2x_holistic": "rankings_M2x_holistic.csv",
        "M2b_cross_encoder": "rankings_M2b_cross_encoder.csv",
    }
    for model_name, filename in method_files.items():
        path = output_methods / filename
        if path.exists():
            models[model_name] = _load_method_frame(path, candidate_ids, jd_ids, relevant_cv_by_jd)
    for model_name, filename in (("M3a_siamese", "rankings_M3a_siamese.csv"),
                                 ("M3a_rand", "rankings_M3a_rand.csv"),
                                 ("M3b_siamese_fused", "rankings_M3b_siamese_fused.csv")):
        path = output_methods / filename
        if path.exists():
            models[model_name] = _load_method_frame(path, candidate_ids, jd_ids, relevant_cv_by_jd)

    rank_vectors = {name: ranking_hire_ranks(frame).reindex(jd_ids) for name, frame in models.items()}
    metric_rows = [ranking_row(name, ranks) for name, ranks in rank_vectors.items()]
    random_samples = pd.read_csv(processed / "random_baseline.csv").recall_at_10
    metric_rows.append({"model": "M0_random", "n_queries": len(jd_ids),
                        "recall_at_10": float(random_samples.mean()), "hits_at_10": None,
                        "mrr_at_10": None, "mean_hire_rank": None, "median_hire_rank": None,
                        "role": "descriptive_reference"})
    metrics_frame = pd.DataFrame(metric_rows)
    per_jd_ranks = pd.DataFrame({name: ranks for name, ranks in rank_vectors.items()})
    per_jd_ranks.index.name = "jd_id"
    per_jd_ranks.reset_index().to_csv(output_methods / "per_jd_ranks.csv", index=False)

    role_family = dict(zip(gt.jd_id.astype(str), gt.role_family.fillna("unknown").astype(str)))
    role_rows = []
    for model_name, ranks in rank_vectors.items():
        for family in sorted(set(role_family.values())):
            family_ids = [jd_id for jd_id in jd_ids if role_family[jd_id] == family]
            values = ranks.reindex(family_ids).to_numpy(dtype=int)
            role_rows.append({"model": model_name, "role_family": family, "n_jds": len(values),
                              "hits_at_10": int((values <= 10).sum()),
                              "recall_at_10": float(np.mean(values <= 10)),
                              "mrr_at_10": float(np.mean(np.where(values <= 10, 1.0 / values, 0.0)))})
    role_metrics = pd.DataFrame(role_rows)
    role_metrics.to_csv(output_methods / "role_family_metrics.csv", index=False)

    b_ae_ranks = rank_vectors["B_ae"].to_numpy(dtype=int)
    primary_ranks = rank_vectors.get("M2_rerank")
    if primary_ranks is None:
        raise SystemExit("M2_rerank rankings are missing")
    primary_ranks = primary_ranks.to_numpy(dtype=int)
    fixed, broken = paired_hit_counts(b_ae_ranks, primary_ranks, 10)
    primary_test = exact_mcnemar(fixed, broken)
    primary_test.update({
        "model": "M2_rerank", "comparator": "B_ae", "metric": "recall_at_10",
        "delta": float(np.mean(primary_ranks <= 10) - np.mean(b_ae_ranks <= 10)),
        "paired_bootstrap": paired_bootstrap_delta((b_ae_ranks <= 10).astype(int),
                                                    (primary_ranks <= 10).astype(int)),
        "claim": "outperforms" if primary_test["p_value"] < 0.05 and fixed > broken else "no_statistically_reliable_difference",
    })
    (output_methods / "primary_test.json").write_text(json.dumps(primary_test, indent=2), encoding="utf-8")

    b_ae_rr = np.where(b_ae_ranks <= 10, 1.0 / b_ae_ranks, 0.0)
    exploratory = []
    m1c_dropped = not bool(read_json(output_root / "results" / "methods" / "b_ae_fusion_decision.json").get("use_b_ae_in_m1c", True))
    tested_models = [name for name in models if name not in {"B_ae", "M3a_siamese", "M3a_rand", "M3b_siamese_fused", "M0_random"}
                     and not (m1c_dropped and name == "M1c_section_ae")]
    for model_name in tested_models:
        ranks = rank_vectors[model_name].to_numpy(dtype=int)
        if model_name == "M2_rerank":
            rr = np.where(ranks <= 10, 1.0 / ranks, 0.0)
            test = wilcoxon_mrr_test(b_ae_ranks, ranks)
            delta = paired_bootstrap_delta(b_ae_rr, rr)
            exploratory.append({"model": model_name, "metric": "mrr_at_10", "raw_p": test["p_value"],
                                "statistic": test["statistic"], "n_nonzero": test["n_nonzero"],
                                "delta": delta["estimate"], "ci_low": delta["ci_low"], "ci_high": delta["ci_high"]})
            continue
        fixed_count, broken_count = paired_hit_counts(b_ae_ranks, ranks, 10)
        hit_test = exact_mcnemar(fixed_count, broken_count)
        hit_delta = paired_bootstrap_delta((b_ae_ranks <= 10).astype(int), (ranks <= 10).astype(int))
        exploratory.append({"model": model_name, "metric": "recall_at_10", "raw_p": hit_test["p_value"],
                            "statistic": hit_test["statistic"], "n_nonzero": fixed_count + broken_count,
                            "fixed": fixed_count, "broken": broken_count,
                            "delta": hit_delta["estimate"], "ci_low": hit_delta["ci_low"], "ci_high": hit_delta["ci_high"]})
        rr = np.where(ranks <= 10, 1.0 / ranks, 0.0)
        mrr_test = wilcoxon_mrr_test(b_ae_ranks, ranks)
        mrr_delta = paired_bootstrap_delta(b_ae_rr, rr)
        exploratory.append({"model": model_name, "metric": "mrr_at_10", "raw_p": mrr_test["p_value"],
                            "statistic": mrr_test["statistic"], "n_nonzero": mrr_test["n_nonzero"],
                            "delta": mrr_delta["estimate"], "ci_low": mrr_delta["ci_low"], "ci_high": mrr_delta["ci_high"]})
    adjusted = holm_adjust([row["raw_p"] for row in exploratory])
    for row, adjusted_p in zip(exploratory, adjusted):
        row["holm_adjusted_p"] = adjusted_p
        row["label"] = "exploratory; not a confirmatory claim"
    exploratory_frame = pd.DataFrame(exploratory)
    exploratory_frame.to_csv(output_methods / "exploratory_tests.csv", index=False)
    metrics_frame.to_csv(output_methods / "method_comparison.csv", index=False)

    descriptive_path = output_methods / "m3_descriptive.csv"
    m3_descriptive = pd.read_csv(descriptive_path) if descriptive_path.exists() else pd.DataFrame()
    reason_coverage_path = output_methods / "m2_reason_coverage.csv"
    reason_coverage = pd.read_csv(reason_coverage_path) if reason_coverage_path.exists() else pd.DataFrame()
    reason_audit_path = output_methods / "m2_reason_audit_result.json"
    constraint_audit_path = output_methods / "m2_constraint_audit_result.json"
    m2_run_status_path = output_methods / "m2_run_status.json"
    m2_run_status = read_json(m2_run_status_path) if m2_run_status_path.exists() else {}
    m2_stability_path = output_methods / "m2_stability.csv"
    m2_stability = pd.read_csv(m2_stability_path) if m2_stability_path.exists() else pd.DataFrame()
    m2_stability_summary_path = output_methods / "m2_stability_summary.json"
    m2_stability_summary = read_json(m2_stability_summary_path) if m2_stability_summary_path.exists() else {}
    reason_sample_path = output_methods / "m2_reason_audit_sample.csv"
    reason_blind_path = output_methods / "m2_reason_audit_blind.csv"
    constraint_sample_path = output_methods / "m2_constraint_audit_sample.csv"
    constraint_blind_path = output_methods / "m2_constraint_audit_blind.csv"
    bootstrap_resamples = int(config["methods"]["m2"]["audit"]["bootstrap_resamples"])
    reason_audit = (
        summarize_reason_audit(pd.read_csv(reason_sample_path), pd.read_csv(reason_blind_path),
                               bootstrap_resamples, seed=42)
        if reason_sample_path.exists() and reason_blind_path.exists()
        else (read_json(reason_audit_path) if reason_audit_path.exists() else {"status": "not_audited"})
    )
    constraint_audit = (
        summarize_constraint_audit(pd.read_csv(constraint_sample_path), pd.read_csv(constraint_blind_path),
                                   bootstrap_resamples, seed=42)
        if constraint_sample_path.exists() and constraint_blind_path.exists()
        else (read_json(constraint_audit_path) if constraint_audit_path.exists() else {"status": "not_audited"})
    )
    constraint_audit = annotate_constraint_audit_applicability(
        constraint_audit, location_filter_enabled(config)
    )
    reason_audit_path.write_text(json.dumps(reason_audit, indent=2), encoding="utf-8")
    constraint_audit_path.write_text(json.dumps(constraint_audit, indent=2), encoding="utf-8")
    reason_audit_status = reason_audit.get("status", "labelled")
    constraint_audit_status = constraint_audit.get("status", "labelled")
    invariance_path = output_methods / "invariance_check.json"
    invariance_status = read_json(invariance_path).get("status", "not_run") if invariance_path.exists() else "not_run"
    fusion_decision = read_json(output_methods / "b_ae_fusion_decision.json")
    use_location_filter = location_filter_enabled(config)
    m2b_ran = "M2b_cross_encoder" in models
    b_role_audit_path = root / "results" / "tables" / "role_family_pool_audit.csv"
    b_role_reference = None
    if b_role_audit_path.exists():
        b_role_audit = pd.read_csv(b_role_audit_path)
        mean_row = b_role_audit[b_role_audit.jd_id.astype(str) == "__mean__"]
        if len(mean_row):
            b_role_reference = float(mean_row.random_within_family_recall_at_10.iloc[0])
    conditional_status = {
        "location_filter_statement": {"condition": "methods.m2.location_filter.enabled", "enabled": use_location_filter,
                                       "default": False, "only_explicit_location_conflicts": True},
        "fairness_verified_sentence": {"condition": "invariance_check.json status is pass", "holds": invariance_status == "pass", "status": invariance_status},
        "b_ae_dropped_sentence": {"condition": "use_b_ae_in_m1c is false", "holds": not bool(fusion_decision.get("use_b_ae_in_m1c", True)), "use_b_ae_in_m1c": bool(fusion_decision.get("use_b_ae_in_m1c", True))},
        "reason_audit_sentence": {"condition": "reason audit labelled", "holds": reason_audit_status not in {"not_audited", "not_applicable"}, "status": reason_audit_status},
        "constraint_audit_sentence": {"condition": "constraint audit labelled/not_applicable", "holds": constraint_audit_status not in {"not_audited"}, "status": constraint_audit_status},
        "m2_fallback_status": {"fallback_jds": m2_run_status.get("fallback_jds"),
                    "parse_failure_rate": m2_run_status.get("parse_failure_rate")},
        "b_role_reference": {"condition": "role_family_pool_audit.csv has a mean row", "holds": b_role_reference is not None, "value": b_role_reference},
        "m2b_row": {"condition": "M2b_cross_encoder ranking exists", "holds": m2b_ran},
    }
    (output_methods / "conditional_story_status.json").write_text(json.dumps(conditional_status, indent=2), encoding="utf-8")
    tbd_sources = story_tbd_sources()
    for item in tbd_sources:
        sources = [value.strip() for value in item["source_files"].split(";")]
        item["available_sources"] = [
            source for source in sources
            if (output_root / source).is_file() if source.startswith("results/methods/")
        ] + [
            source for source in sources
            if (root / source).is_file() if not source.startswith("results/methods/")
        ]
    (output_methods / "story_tbd_source_map.json").write_text(json.dumps(tbd_sources, indent=2), encoding="utf-8")
    conditional_frame = pd.DataFrame([
        {"story_statement": name, **details} for name, details in conditional_status.items()
    ])
    tbd_frame = pd.DataFrame(tbd_sources)
    if not m3_descriptive.empty:
        m3_descriptive.to_csv(output_methods / "m3_descriptive.csv", index=False)
    write_comparison_figures(output_methods, rank_vectors, primary_test, exploratory)
    primary_bootstrap = primary_test["paired_bootstrap"]
    primary_frame = pd.DataFrame([{
        "model": "M2_rerank", "comparator": "B_ae", "delta_recall_at_10": primary_test["delta"],
        "ci_low": primary_bootstrap["ci_low"], "ci_high": primary_bootstrap["ci_high"],
        "mcnemar_exact_p": primary_test["p_value"], "fixed": fixed, "broken": broken,
        "claim": primary_test["claim"],
    }])
    md_lines = [
        "# Method Comparison",
        f"Registration: {status}",
        f"Baseline gate: {'OK' if gate['passed'] else 'PROVISIONAL'}",
        f"M1c B_ae fusion: {'enabled' if fusion_decision.get('use_b_ae_in_m1c') else 'dropped'}",
        f"Optional location filter: {'enabled' if use_location_filter else 'disabled'}; explicit conflicts only; unknown stays eligible.",
        f"Primary M2 vs B_ae Recall@10 difference: {primary_test['delta']:.3f}; exact McNemar p={primary_test['p_value']:.4f}.",
        "M3 results are descriptive only; no p-values are reported.",
        "",
        "## Main Metrics\n\n",
        markdown_table(metrics_frame),
        "\n\n## Primary Test\n\n",
        markdown_table(primary_frame),
        "\n\n## Exploratory Tests (Holm-adjusted)\n\n",
        markdown_table(exploratory_frame),
        "\n\n## Role-family Breakdown\n\n",
        markdown_table(role_metrics),
        "\n\n## Method 2 Reliability\n\n",
        markdown_table(reason_coverage),
        "\n\n## Method 2 Stability\n\n",
        markdown_table(m2_stability),
        f"\nStability summary: {json.dumps(m2_stability_summary, ensure_ascii=False)}.\n",
        "\n\n## Method 3 (Descriptive Only)\n\n",
        markdown_table(m3_descriptive),
        "\n\n## Human Audit Status\n\n",
        "Reason audit: `" + reason_audit_status + "`.\n\n",
        "```json\n" + json.dumps(reason_audit, indent=2, ensure_ascii=False) + "\n```\n\n",
        "Constraint audit: `" + constraint_audit_status + "`.\n\n",
        "```json\n" + json.dumps(constraint_audit, indent=2, ensure_ascii=False) + "\n```\n",
        "\n\n## B_role Reference\n\n",
        f"Within-family random Recall@10: {b_role_reference if b_role_reference is not None else 'not available'}.\n",
        f"M2 run status: fallback JDs={m2_run_status.get('fallback_jds', 'not run')}; parse-failure rate={m2_run_status.get('parse_failure_rate', 'not run')}.\n",
        f"Fairness invariance check status: {invariance_status}.\n",
        "\n## Conditional Story Checks\n\n",
        markdown_table(conditional_frame),
        "\n\n## Story TBD Source Map\n\n",
        markdown_table(tbd_frame),
    ]
    (output_methods / "method_comparison.md").write_text("\n".join(md_lines), encoding="utf-8")
    (output_methods / "compare_status.json").write_text(json.dumps({
        "registration_status": status, "baseline_gate_passed": gate["passed"],
        "m1c_identical_to_m1b": m1c_dropped,
        "registration_differences": differences,
    }, indent=2), encoding="utf-8")
    print(json.dumps({"conditional_story_status": conditional_status,
                      "story_tbd_source_map": tbd_sources}, indent=2))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=None)
    parser.add_argument("--input-root", default=None)
    parser.add_argument("--output-root", default=None)
    actions = parser.add_mutually_exclusive_group()
    actions.add_argument("--register", action="store_true")
    actions.add_argument("--amend", default=None)
    parser.add_argument("--allow-provisional", action="store_true")
    parser.add_argument("--allow-unregistered", action="store_true")
    args = parser.parse_args()
    config = load_config(args.config)
    input_root, output_root = resolve_io_roots(config["_out_dir"], args.input_root, args.output_root)
    if args.register or args.amend:
        if input_root != output_root:
            raise SystemExit("Registration must write to the official artifact root")
        register(input_root, config, args.allow_provisional, args.amend)
        return
    compare(input_root, output_root, config, args.allow_unregistered, args.allow_provisional)


if __name__ == "__main__":
    main()
