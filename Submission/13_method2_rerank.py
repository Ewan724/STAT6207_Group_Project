#!/usr/bin/env python3
"""Retrieve-then-rerank the M1c shortlist with the local scorecard judge."""

import argparse
import hashlib
import json
from pathlib import Path
import re
import sys
import time

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.config import load_config
from src.embeddings import model_cache_dir, resolve_ollama_model
from src.gate import check_baseline_gate
from src.judge import (
    ScorecardError,
    build_rerankings,
    apply_location_filter,
    compute_constraint_fit,
    compute_judge_score,
    detect_constraints,
    parse_scorecard_response,
    render_user_prompt,
    validate_scorecard,
)
from src.llm import call_ollama
from src.preregistration import verify_preregistration
from src.ranking import resolve_io_roots, validate_ranking_file
from src.sensitive import neutralise_jd


def read_json(path, default=None):
    if not path.exists():
        return default
    return json.loads(path.read_text(encoding="utf-8"))


def read_jsonl(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def judge_cache_key(model_tag, model_digest, schema_version, system_prompt, user_prompt, options):
    payload = "|".join([
        model_tag, model_digest, str(schema_version), system_prompt, user_prompt,
        str(options.get("temperature")), str(options.get("seed")),
        str(options.get("num_ctx")), str(options.get("num_predict")),
    ])
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def build_jd_block(jd_sections, jd_extraction, constraints, config):
    methods = config["methods"]
    sensitive_log = []
    requirements = neutralise_jd(jd_sections.get("requirements", ""), methods, sensitive_log)
    extractions = [
        neutralise_jd(str(item), methods, sensitive_log)
        for item in (jd_extraction.get("nice_to_have_keywords") or [])
    ]
    nice_to_have = [value for value in extractions if value]
    lines = [f"Title: {jd_sections.get('title', '')}".strip()]
    must_haves = jd_sections.get("requirement_items") or []
    if must_haves:
        lines.append("Must-haves: " + "; ".join(str(item) for item in must_haves))
    if nice_to_have:
        lines.append("Nice-to-haves: " + "; ".join(nice_to_have))
    min_years = jd_extraction.get("min_years_experience")
    if min_years is not None:
        lines.append(f"Minimum years of experience: {min_years}")
    if requirements:
        lines.append("Requirements: " + requirements)
    responsibilities = str(jd_sections.get("responsibilities") or "").strip()
    if responsibilities:
        lines.append("Responsibilities: " + responsibilities)
    return "\n".join(line for line in lines if line), sensitive_log


def build_cv_block(cv_sections, anon_id, max_chars):
    full = str(cv_sections.get("full") or "").strip()
    if len(full) <= max_chars:
        return f"Candidate {anon_id}\n{full}", False
    priority = "\n\n".join([
        str(cv_sections.get("headline") or "").strip(),
        "\n\n".join(cv_sections.get("experience_entries") or []),
    ]).strip()
    if not priority:
        priority = full
    return f"Candidate {anon_id}\n{priority[:max_chars]}", True


def build_location_filter_constraints(jd_sections, jd_extraction, config, enabled):
    if not enabled:
        return []
    return detect_constraints(jd_sections, config, jd_extraction)


def allocate_audit_quotas(counts, sample_size, minimums=None):
    counts = {key: max(0, int(value)) for key, value in counts.items()}
    total = min(max(0, int(sample_size)), sum(counts.values()))
    if total == sum(counts.values()):
        return counts
    keys = list(counts)
    population = sum(counts.values())
    ideal = {key: total * counts[key] / population for key in keys} if population else {key: 0 for key in keys}
    quotas = {key: min(counts[key], int(np.floor(ideal[key]))) for key in keys}
    minimums = minimums or {}
    minimums = {key: min(counts[key], int(minimums.get(key, 0))) for key in keys}
    if sum(minimums.values()) <= total:
        quotas = {key: max(quotas[key], minimums[key]) for key in keys}
    while sum(quotas.values()) > total:
        candidates = [key for key in keys if quotas[key] > minimums[key]]
        if not candidates:
            break
        key = max(candidates, key=lambda item: (quotas[item] - ideal[item], item))
        quotas[key] -= 1
    while sum(quotas.values()) < total:
        candidates = [key for key in keys if quotas[key] < counts[key]]
        if not candidates:
            break
        key = max(candidates, key=lambda item: (ideal[item] - quotas[item], item))
        quotas[key] += 1
    return quotas


def spread_sample_by_jd(frame, sample_size, seed):
    if frame.empty or sample_size <= 0:
        result = frame.iloc[0:0].copy()
        result["inclusion_probability"] = pd.Series(dtype=float)
        return result
    if sample_size >= len(frame):
        result = frame.copy()
        result["inclusion_probability"] = 1.0
        return result

    rng = np.random.default_rng(seed)
    groups = {str(jd_id): group for jd_id, group in frame.groupby(frame.jd_id.astype(str), sort=True)}
    jd_ids = list(groups)
    order = [jd_ids[index] for index in rng.permutation(len(jd_ids))]
    quotas = {jd_id: 0 for jd_id in jd_ids}
    if sample_size < len(jd_ids):
        selected = rng.choice(jd_ids, size=sample_size, replace=False).tolist()
        quotas.update({jd_id: 1 for jd_id in selected})
    else:
        quotas.update({jd_id: 1 for jd_id in jd_ids})
        remaining = sample_size - len(jd_ids)
        while remaining:
            changed = False
            for jd_id in order:
                if quotas[jd_id] < len(groups[jd_id]):
                    quotas[jd_id] += 1
                    remaining -= 1
                    changed = True
                    if remaining == 0:
                        break
            if not changed:
                break

    selected_rows = []
    for jd_id in jd_ids:
        quota = quotas[jd_id]
        if quota == 0:
            continue
        group = groups[jd_id]
        chosen = rng.choice(group.index.to_numpy(), size=quota, replace=False)
        subset = group.loc[chosen].copy()
        jd_selection_probability = sample_size / len(jd_ids) if sample_size < len(jd_ids) else 1.0
        subset["inclusion_probability"] = jd_selection_probability * quota / len(group)
        selected_rows.append(subset)
    return pd.concat(selected_rows, ignore_index=True) if selected_rows else frame.iloc[0:0].copy()


def make_reason_audit_samples(judgments, m2_ranking, pair_specs, config, seed=42):
    rank_map = m2_ranking.set_index([m2_ranking.jd_id.astype(str), m2_ranking.cv_id.astype(str)])["rank"]
    population = judgments.copy()
    population["final_rank"] = [rank_map.get((str(row.jd_id), str(row.cv_id)))
                                for row in population.itertuples(index=False)]
    population = population[
        population.reason_format_valid.astype(bool)
        & population.final_rank.notna()
        & (population.final_rank <= 30)
    ].copy()
    population["stratum"] = np.where(population.final_rank <= 10, "S1", "S2")
    audit_config = config["methods"]["m2"]["audit"]
    counts = population.stratum.value_counts().to_dict()
    targets = allocate_audit_quotas(
        {key: counts.get(key, 0) for key in ("S1", "S2")},
        int(audit_config["reason_sample_size"]),
        {key: int(audit_config["reason_min_per_stratum"]) for key in ("S1", "S2")},
    )
    samples = [spread_sample_by_jd(
        population[population.stratum == stratum], quota, seed + index
    ) for index, (stratum, quota) in enumerate(targets.items()) if quota]
    selected = pd.concat(samples, ignore_index=True) if samples else population.iloc[0:0].copy()
    specs = {(str(row["jd_id"]), str(row["cv_id"])): row for row in pair_specs}
    rng = np.random.default_rng(seed + 100)
    order = rng.permutation(len(selected)) if len(selected) else []
    blind_rows = []
    sample_rows = []
    for audit_index, row_index in enumerate(order, 1):
        row = selected.iloc[int(row_index)]
        spec = specs[(str(row.jd_id), str(row.cv_id))]
        audit_id = f"R{audit_index:03d}"
        sample_rows.append({"audit_id": audit_id, "jd_id": str(row.jd_id), "anon_id": row.anon_id,
                            "stratum": row.stratum, "inclusion_probability": row.inclusion_probability})
        blind_rows.append({"audit_id": audit_id, "reason": row.reason,
                           "cv_excerpt": spec["cv_block"], "supported": "", "notes": ""})
    return (pd.DataFrame(sample_rows, columns=["audit_id", "jd_id", "anon_id", "stratum", "inclusion_probability"]),
            pd.DataFrame(blind_rows, columns=["audit_id", "reason", "cv_excerpt", "supported", "notes"]),
            {"status": "not_audited", "eligible_pairs": int(len(population)),
             "sampled_pairs": int(len(selected)), "strata_population": {key: counts.get(key, 0) for key in ("S1", "S2")}})


def make_constraint_audit_samples(constraint_rows, constraints_by_jd, pair_specs, config, seed=42):
    specs = {(str(row["jd_id"]), str(row["cv_id"])): row for row in pair_specs}
    population_rows = []
    for row in constraint_rows:
        constraint = next((item for item in constraints_by_jd.get(str(row["jd_id"]), [])
                           if item["id"] == row["constraint_id"]), {})
        spec = specs.get((str(row["jd_id"]), str(row.get("cv_id", ""))))
        if spec is None:
            spec = next((item for item in pair_specs
                         if str(item["jd_id"]) == str(row["jd_id"])
                         and str(item["anon_id"]) == str(row["anon_id"])), None)
        if spec is None:
            continue
        population_rows.append({
            **row, "stratum": str(row["final_status"])[0].upper(),
            "constraint_text": constraint.get("requirement", ""),
            "jd_constraint_excerpt": constraint.get("requirement", ""),
            "cv_excerpt": spec["cv_block"],
        })
    population = pd.DataFrame(population_rows)
    if population.empty:
        empty_sample = pd.DataFrame(columns=["audit_id", "jd_id", "anon_id", "constraint_id", "stratum", "inclusion_probability"])
        empty_blind = pd.DataFrame(columns=["audit_id", "constraint_text", "category",
                                            "jd_constraint_excerpt", "cv_excerpt", "llm_evidence", "correct_status", "notes"])
        return empty_sample, empty_blind, {"status": "not_applicable", "population": 0, "sampled": 0}

    audit_config = config["methods"]["m2"]["audit"]
    counts = population.stratum.value_counts().to_dict()
    sample_size = min(int(audit_config["constraint_sample_size"]), len(population))
    violate_quota = min(counts.get("V", 0), int(audit_config["constraint_violates_census_max"]))
    other_size = sample_size - violate_quota
    other_quotas = allocate_audit_quotas(
        {key: counts.get(key, 0) for key in ("M", "U")}, other_size,
        {key: int(audit_config["constraint_min_per_other_stratum"]) for key in ("M", "U")},
    )
    targets = {"V": violate_quota, **other_quotas}
    samples = [spread_sample_by_jd(
        population[population.stratum == stratum], quota, seed + index
    ) for index, (stratum, quota) in enumerate(targets.items()) if quota]
    selected = pd.concat(samples, ignore_index=True) if samples else population.iloc[0:0].copy()
    rng = np.random.default_rng(seed + 100)
    order = rng.permutation(len(selected)) if len(selected) else []
    sample_rows = []
    blind_rows = []
    for audit_index, row_index in enumerate(order, 1):
        row = selected.iloc[int(row_index)]
        audit_id = f"C{audit_index:03d}"
        sample_rows.append({"audit_id": audit_id, "jd_id": str(row.jd_id), "anon_id": row.anon_id,
                            "constraint_id": row.constraint_id, "stratum": row.stratum,
                            "inclusion_probability": row.inclusion_probability})
        blind_rows.append({"audit_id": audit_id, "constraint_text": row.constraint_text,
                           "category": row.category,
                           "jd_constraint_excerpt": row.jd_constraint_excerpt,
                           "cv_excerpt": row.cv_excerpt, "llm_evidence": row.evidence,
                           "correct_status": "", "notes": ""})
    status = "not_audited" if len(selected) else "not_applicable"
    return (pd.DataFrame(sample_rows), pd.DataFrame(blind_rows),
            {"status": status, "population": int(len(population)), "sampled": int(len(selected)),
             "strata_population": {key: counts.get(key, 0) for key in ("V", "M", "U")}})


def reason_evidence_overlap(reason, cv_text):
    stopwords = {"about", "above", "after", "again", "against", "being", "below", "between",
                 "could", "experience", "their", "there", "these", "those", "through", "under",
                 "using", "which", "while", "with", "from", "have", "that", "this", "were"}
    words = [word for word in re.findall(r"\b[a-z]{4,}\b", str(reason).casefold()) if word not in stopwords]
    if not words:
        return 0.0
    cv_words = set(re.findall(r"\b[a-z]{4,}\b", str(cv_text).casefold()))
    return sum(word in cv_words for word in words) / len(words)


def write_blind_audit(path, generated, label_columns):
    path = Path(path)
    generated = generated.copy()
    if path.exists():
        existing = pd.read_csv(path, dtype=str).fillna("")
        if any(existing.get(column, pd.Series(dtype=str)).astype(str).str.strip().ne("").any()
               for column in label_columns):
            identity_columns = [column for column in generated.columns if column not in label_columns]
            same_sample = (
                len(existing) == len(generated)
                and all(column in existing for column in identity_columns)
                and existing[identity_columns].reset_index(drop=True).equals(
                    generated[identity_columns].astype(str).fillna("").reset_index(drop=True)
                )
            )
            if not same_sample:
                raise SystemExit(f"Human labels exist for a different audit sample; preserving {path}")
            for column in label_columns:
                generated[column] = existing[column].values
    path.parent.mkdir(parents=True, exist_ok=True)
    generated.to_csv(path, index=False)


def summarize_stability(primary_judgments, alternate_judgments, primary_rankings, alternate_rankings):
    primary = pd.DataFrame(primary_judgments)[["jd_id", "cv_id", "judge_score"]].rename(
        columns={"judge_score": "primary_score"}
    )
    alternate = pd.DataFrame(alternate_judgments)[["jd_id", "cv_id", "judge_score"]].rename(
        columns={"judge_score": "alternate_score"}
    )
    paired = primary.merge(alternate, on=["jd_id", "cv_id"], how="inner")
    paired["primary_score"] = pd.to_numeric(paired.primary_score, errors="coerce")
    paired["alternate_score"] = pd.to_numeric(paired.alternate_score, errors="coerce")
    paired = paired.dropna(subset=["primary_score", "alternate_score"])
    rho = None
    if len(paired) >= 2 and paired.primary_score.nunique() > 1 and paired.alternate_score.nunique() > 1:
        from scipy.stats import spearmanr
        rho = float(spearmanr(paired.primary_score, paired.alternate_score).statistic)

    overlap_rows = []
    for jd_id in sorted(set(primary_rankings.jd_id.astype(str)) & set(alternate_rankings.jd_id.astype(str))):
        primary_top = set(primary_rankings[
            (primary_rankings.jd_id.astype(str) == jd_id) & (primary_rankings["rank"] <= 10)
        ].cv_id.astype(str))
        alternate_top = set(alternate_rankings[
            (alternate_rankings.jd_id.astype(str) == jd_id) & (alternate_rankings["rank"] <= 10)
        ].cv_id.astype(str))
        overlap_rows.append({"jd_id": jd_id, "top10_overlap": len(primary_top & alternate_top) / 10.0})
    overlap = pd.DataFrame(overlap_rows)
    return {
        "spearman_judge_score": rho,
        "n_paired_scores": int(len(paired)),
        "mean_top10_overlap": float(overlap.top10_overlap.mean()) if len(overlap) else None,
        "n_jds": int(len(overlap)),
        "per_jd": overlap,
    }


def run_stage(args):
    config = load_config(args.config)
    input_root, output_root = resolve_io_roots(config["_out_dir"], args.input_root, args.output_root)
    gate_root = Path(args.gate_root or input_root).resolve()
    registration_root = Path(args.registration_root or input_root).resolve()
    gate = check_baseline_gate(gate_root, output_root, allow_provisional=args.allow_provisional)
    if not gate["passed"] and not args.allow_provisional:
        raise SystemExit(2)

    registration_status, _ = verify_preregistration(
        registration_root, allow_unregistered=args.allow_unregistered
    )
    if args.allow_unregistered:
        registration_status = "POST_HOC"

    methods = config["methods"]
    m2 = methods["m2"]
    location_filter_enabled = bool(m2.get("location_filter", {}).get("enabled", False))
    judge_config = m2["judge"]
    model = judge_config["model"]
    output_methods = output_root / "results" / "methods"
    output_methods.mkdir(parents=True, exist_ok=True)
    input_processed = input_root / "data" / "processed"
    output_processed = output_root / "data" / "processed"
    output_methods_data = output_processed / "methods"
    sections = read_jsonl(output_methods_data / "sections.jsonl")
    sections_by_id = {row["doc_id"]: row for row in sections}
    docs = read_jsonl(input_processed / "documents.jsonl")
    source_names = [str(row.get("source_path", "")).replace("\\", "/").rsplit("/", 1)[-1]
                    for row in docs if row.get("source_path")]
    document_ids = [str(row["doc_id"]) for row in docs]
    jd_extractions = {row["doc_id"]: row for row in read_jsonl(input_processed / "jd_extracted.jsonl")}
    anon_map = read_json(output_methods_data / "anon_map.json")
    environment_path = input_root / "results" / "methods" / "environment.json"
    if not environment_path.exists():
        environment_path = output_methods / "environment.json"
    environment = read_json(environment_path, {})
    environment_output_path = output_methods / "environment.json"
    judge_environment = environment.get("judge", {})
    model_digest = judge_environment.get("model_digest")
    base_url = config["ollama"]["base_url"]
    system_prompt = (ROOT / "prompts" / "judge_system.txt").read_text(encoding="utf-8")
    user_template = (ROOT / "prompts" / "judge_user.txt").read_text(encoding="utf-8")
    timeout = int(config["ollama"].get("timeout", 300))
    options = {
        "temperature": float(judge_config["temperature"]),
        "seed": int(judge_config["seed"]),
        "num_ctx": int(judge_config["num_ctx"]),
        "num_predict": int(judge_config["answer_token_reserve"]),
    }

    ranking_path = output_methods / "rankings_M1c_section_ae.csv"
    if not ranking_path.exists():
        raise SystemExit(f"Stage 13 requires M1c rankings: {ranking_path}")
    stage1 = pd.read_csv(ranking_path)
    ground_truth = pd.read_csv(input_processed / "ground_truth.csv")
    candidate_ids = pd.read_csv(input_processed / "methods" / "candidate_pool_ids.csv").cv_id.astype(str).tolist()
    jd_ids = ground_truth.jd_id.astype(str).tolist()
    relevant_cv_by_jd = dict(zip(ground_truth.jd_id.astype(str), ground_truth.hired_cv_id.astype(str)))
    gt_jds = [row for row in sections if row["doc_type"] == "gt_jd"]
    pair_specs = []
    cut_log = []
    constraints_by_jd = {}
    for jd in gt_jds:
        jd_id = str(jd["doc_id"])
        jd_extraction = jd_extractions.get(jd_id, {})
        constraints = build_location_filter_constraints(
            jd["sections"], jd_extraction, config, location_filter_enabled
        )
        constraints_by_jd[jd_id] = constraints
        jd_block, rewrite_log = build_jd_block(jd["sections"], jd_extraction, constraints, config)
        jd_limit = int(judge_config["jd_max_chars"])
        if len(jd_block) > jd_limit:
            jd_block = jd_block[:jd_limit]
            cut_log.append({"jd_id": jd_id, "cv_id": "", "field": "jd_block", "original_chars": len(jd_block), "kept_chars": jd_limit})
        shortlist = stage1[stage1.jd_id.astype(str) == jd_id].sort_values("rank").head(int(m2["top_k"]))
        constraint_list = json.dumps(constraints, ensure_ascii=False)
        for row in shortlist.itertuples(index=False):
            cv_id = str(row.cv_id)
            cv_section = sections_by_id[cv_id]["sections"]
            anon_id = anon_map[cv_id]
            cv_block, was_cut = build_cv_block(cv_section, anon_id, int(judge_config["cv_max_chars"]))
            if was_cut:
                cut_log.append({"jd_id": jd_id, "cv_id": anon_id, "field": "cv_block",
                                "original_chars": len(cv_section.get("full", "")),
                                "kept_chars": min(len(cv_block), int(judge_config["cv_max_chars"]))})
            prompt = render_user_prompt(user_template, jd_block, constraints, cv_block, config)
            # The full user payload must not reveal source IDs, filenames, or label markers.
            from src.sections import assert_safe_text
            assert_safe_text(prompt, document_ids, source_names)
            pair_specs.append({
                "jd_id": jd_id, "cv_id": cv_id, "anon_id": anon_id,
                "stage1_rank": int(row.rank), "stage1_score": float(row.score),
                "is_relevant": int(row.is_relevant), "jd_block": jd_block,
                "cv_block": cv_block, "prompt": prompt, "constraints": constraints,
            })

    input_cache_root = input_root / "data" / "processed" / "methods" / "judge_cache"
    output_cache_root = output_root / "data" / "processed" / "methods" / "judge_cache"
    cache_status_path = output_methods / "judge_cache_status.csv"
    cache_misses_path = output_methods / "judge_cache_misses.csv"
    cache_source_dir = model_cache_dir(input_cache_root, model_digest or "unresolved")
    cache_output_dir = model_cache_dir(output_cache_root, model_digest or "unresolved")

    def assign_cache_keys(digest):
        for spec in pair_specs:
            spec["cache_key"] = judge_cache_key(
                model, digest, int(judge_config["scorecard_schema_version"]),
                system_prompt, spec["prompt"], options,
            )

    def find_misses(directory):
        misses = []
        for spec in pair_specs:
            cache_path = directory / f"{spec['cache_key']}.json"
            if not cache_path.exists():
                misses.append(spec)
                continue
            try:
                cached = json.loads(cache_path.read_text(encoding="utf-8"))
            except json.JSONDecodeError:
                misses.append(spec)
                continue
            if cached.get("cache_key") != spec["cache_key"] or not isinstance(cached.get("scorecard"), dict):
                misses.append(spec)
        return misses

    assign_cache_keys(model_digest or "unresolved")
    misses = find_misses(cache_source_dir)
    if not args.offline and not args.audit_only and misses:
        try:
            model_info = resolve_ollama_model(base_url, model, timeout=10)
        except Exception as error:
            pd.DataFrame([{"doc_type": "gt_jd", "section": "shortlist", "n_items": len(pair_specs),
                           "n_cached": len(pair_specs) - len(misses), "n_missing": len(misses)}]).to_csv(
                cache_status_path, index=False
            )
            pd.DataFrame([{"jd_id": row["jd_id"], "anon_id": row["anon_id"], "cache_key": row["cache_key"]}
                          for row in misses]).to_csv(cache_misses_path, index=False)
            print(f"Cannot resolve judge model {model}: {error}", file=sys.stderr)
            raise SystemExit(2)
        resolved_digest = model_info["model_digest"]
        if model_digest and resolved_digest != model_digest:
            pd.DataFrame([{"jd_id": row["jd_id"], "anon_id": row["anon_id"], "cache_key": row["cache_key"]}
                          for row in misses]).to_csv(cache_misses_path, index=False)
            raise SystemExit("Resolved judge digest differs from the registered environment; amend before scoring")
        model_digest = model_digest or resolved_digest
        cache_source_dir = model_cache_dir(input_cache_root, model_digest)
        cache_output_dir = model_cache_dir(output_cache_root, model_digest)
        assign_cache_keys(model_digest)
        misses = find_misses(cache_source_dir)
        if not judge_environment.get("model_digest"):
            environment["judge"] = {
                "backend": judge_config["backend"], "model_tag": model,
                "model_digest": model_digest, "context_length": model_info.get("context_length"),
                "ollama_version": model_info["ollama_version"],
            }
            environment_output_path.parent.mkdir(parents=True, exist_ok=True)
            environment_output_path.write_text(json.dumps(environment, indent=2), encoding="utf-8")

    status_frame = pd.DataFrame([{
        "doc_type": "gt_jd", "section": "shortlist", "n_items": len(pair_specs),
        "n_cached": len(pair_specs) - len(misses), "n_missing": len(misses),
    }])
    status_frame.to_csv(cache_status_path, index=False)
    if args.audit_only:
        print(json.dumps({"mode": "audit-only", "items": len(pair_specs),
                          "cached": len(pair_specs) - len(misses), "missing": len(misses)}, indent=2))
        return
    if not model_digest:
        pd.DataFrame([{"jd_id": row["jd_id"], "anon_id": row["anon_id"], "cache_key": row["cache_key"]}
                      for row in misses]).to_csv(cache_misses_path, index=False)
        raise SystemExit("Judge model digest is unresolved; run online mode on an Ollama-enabled machine")
    if args.offline and misses:
        pd.DataFrame([{"jd_id": row["jd_id"], "anon_id": row["anon_id"], "cache_key": row["cache_key"]}
                      for row in misses]).to_csv(cache_misses_path, index=False)
        raise SystemExit(f"Offline judge cache has {len(misses)} misses")

    cache_objects = {}
    for spec in pair_specs:
        source_cache_path = cache_source_dir / f"{spec['cache_key']}.json"
        if source_cache_path.exists():
            try:
                cache_objects[spec["cache_key"]] = json.loads(source_cache_path.read_text(encoding="utf-8"))
                continue
            except json.JSONDecodeError:
                pass
        errors = []
        scorecard = None
        for attempt in range(int(judge_config["max_retries"]) + 1):
            prompt = spec["prompt"]
            if attempt:
                prompt += "\nPrevious response was invalid. Return one valid JSON object only."
            try:
                raw, _ = call_ollama(base_url, model, system_prompt, prompt, options, timeout=timeout)
                parsed = parse_scorecard_response(raw)
                try:
                    scorecard = validate_scorecard(parsed, spec["constraints"])
                except ScorecardError:
                    if attempt < int(judge_config["max_retries"]):
                        raise
                    scorecard = validate_scorecard(parsed, spec["constraints"], allow_constraint_imputation=True)
                break
            except Exception as error:
                errors.append(str(error))
        cache_object = {
            "cache_key": spec["cache_key"], "model_digest": model_digest,
            "scorecard": scorecard, "errors": errors,
            "parse_status": "failed" if scorecard is None else "ok",
        }
        output_cache_path = cache_output_dir / f"{spec['cache_key']}.json"
        output_cache_path.parent.mkdir(parents=True, exist_ok=True)
        output_cache_path.write_text(json.dumps(cache_object, ensure_ascii=False), encoding="utf-8")
        cache_objects[spec["cache_key"]] = cache_object

    judgments = []
    constraint_audit_rows = []
    for spec in pair_specs:
        cache_object = cache_objects[spec["cache_key"]]
        scorecard = cache_object.get("scorecard")
        parse_status = cache_object.get("parse_status", "failed")
        if scorecard is None:
            judge_score = None
            holistic_score = None
            constraint_fit = None
            constraint_rows = []
            location_filter_excluded = False
            reason = ""
            constraint_imputed = False
            unexpected_fields = []
        else:
            constraint_fit, constraint_rows = compute_constraint_fit(
                spec["constraints"], scorecard.get("constraint_items", []),
                spec["cv_block"], spec["jd_block"], config,
            )
            location_filter_excluded = location_filter_enabled and any(
                row["category"] == "worksite_location" and row["final_status"] == "violates"
                for row in constraint_rows
            )
            constraint_imputed = bool(scorecard.get("constraint_imputed", False))
            unexpected_fields = scorecard.get("unexpected_fields", [])
            judge_score = compute_judge_score(scorecard, config)
            holistic_score = int(scorecard["overall"]) / 10.0
            reason = scorecard.get("reason", "")
        for constraint_row in constraint_rows:
            constraint_audit_rows.append({
                "jd_id": spec["jd_id"], "cv_id": spec["cv_id"], "anon_id": spec["anon_id"],
                "constraint_id": constraint_row["constraint_id"],
                "category": constraint_row["category"],
                "llm_status": constraint_row["llm_status"],
                "final_status": constraint_row["final_status"],
                "failed_rule": constraint_row["failed_rule"],
                "evidence": constraint_row["evidence"],
            })
        judgments.append({
            "jd_id": spec["jd_id"], "cv_id": spec["cv_id"], "anon_id": spec["anon_id"],
            "stage1_rank": spec["stage1_rank"], "stage1_score": spec["stage1_score"],
            "is_relevant": spec["is_relevant"], "must_have_coverage": scorecard.get("must_have_coverage") if scorecard else None,
            "experience_relevance": scorecard.get("experience_relevance") if scorecard else None,
            "domain_fit": scorecard.get("domain_fit") if scorecard else None,
            "seniority_fit": scorecard.get("seniority_fit") if scorecard else None,
            "constraint_fit": constraint_fit, "overall": scorecard.get("overall") if scorecard else None,
            "location_filter_excluded": location_filter_excluded,
            "judge_score": judge_score, "holistic_score": holistic_score,
            "reason": reason, "missing_requirements": json.dumps(scorecard.get("missing_requirements", []), ensure_ascii=False) if scorecard else "[]",
            "parse_status": parse_status,
            "reason_format_valid": bool(parse_status == "ok" and reason and len(reason.split()) <= 40),
            "constraint_imputed": constraint_imputed,
            "unexpected_fields": json.dumps(unexpected_fields),
        })

    judgments_frame = pd.DataFrame(judgments)
    processed_methods = output_root / "data" / "processed" / "methods"
    processed_methods.mkdir(parents=True, exist_ok=True)
    judgments_frame.to_csv(processed_methods / "m2_judgements.csv", index=False)
    pd.DataFrame(constraint_audit_rows).to_csv(output_methods / "m2_constraint_items.csv", index=False)
    pd.DataFrame(cut_log).to_csv(output_methods / "m2_truncation.csv", index=False)
    miss_count = int((judgments_frame.parse_status == "failed").sum())
    parse_failure_rate = miss_count / len(judgments_frame) if len(judgments_frame) else 0.0
    stage1_rankings = stage1[stage1.jd_id.astype(str).isin({row["jd_id"] for row in pair_specs})]
    ranking_frames = {}
    summaries = {"M2_rerank": [], "M2x_holistic": []}
    for jd_id, group in stage1_rankings.groupby(stage1_rankings.jd_id.astype(str), sort=False):
        jd_judgments = [row for row in judgments if row["jd_id"] == jd_id]
        m2_frame, m2_summary = build_rerankings(group, jd_judgments, config, "judge_score")
        holistic_frame, holistic_summary = build_rerankings(group, jd_judgments, config, "holistic_score")
        excluded_cv_ids = {
            str(row["cv_id"]) for row in jd_judgments if row.get("location_filter_excluded", False)
        }
        if location_filter_enabled:
            m2_frame = apply_location_filter(m2_frame, {str(jd_id): excluded_cv_ids})
            holistic_frame = apply_location_filter(holistic_frame, {str(jd_id): excluded_cv_ids})
        ranking_frames.setdefault("M2_rerank", []).append(m2_frame)
        ranking_frames.setdefault("M2x_holistic", []).append(holistic_frame)
        summaries["M2_rerank"].append(m2_summary)
        summaries["M2x_holistic"].append(holistic_summary)
    failed_jds = sum(summary["jd_fallback"] for summary in summaries["M2_rerank"])
    pair_specs_by_id = {(str(row["jd_id"]), str(row["cv_id"])): row for row in pair_specs}
    constraint_downgraded = sum(
        row["llm_status"] == "violates" and row["final_status"] == "unknown"
        for row in constraint_audit_rows
    )
    unexpected_field_count = sum(len(json.loads(value)) for value in judgments_frame.unexpected_fields)
    overlap_values = [
        reason_evidence_overlap(row.reason, pair_specs_by_id[(str(row.jd_id), str(row.cv_id))]["cv_block"])
        for row in judgments_frame.itertuples(index=False) if row.reason_format_valid
    ]
    reason_overlap = float(np.mean(overlap_values)) if overlap_values else 0.0
    coverage_rows = []
    for model_name, rows in summaries.items():
        coverage_rows.append({
            "model": model_name,
            "shortlisted_pairs": len(judgments),
            "readable_reasons": int(judgments_frame.reason_format_valid.sum()),
            "imputed_pairs": int(sum(row["imputed_pairs"] for row in rows)),
            "fallback_jds": int(sum(row["jd_fallback"] for row in rows)),
            "constraint_imputed_pairs": int(judgments_frame.constraint_imputed.sum()),
            "constraint_downgraded": int(constraint_downgraded),
            "unexpected_fields": int(unexpected_field_count),
            "reason_evidence_overlap_proxy": reason_overlap,
            "parse_failure_rate": parse_failure_rate,
        })
    pd.DataFrame(coverage_rows).to_csv(output_methods / "m2_reason_coverage.csv", index=False)
    for model_name, frames in ranking_frames.items():
        output_frame = pd.concat(frames, ignore_index=True)
        validate_ranking_file(output_frame, candidate_ids, jd_ids, relevant_cv_by_jd)
        output_frame.to_csv(output_methods / f"rankings_{model_name}.csv", index=False)

    stability_config = m2["stability_check"]
    alternate_seed = int(stability_config["alt_seed"])
    stability_jd_count = min(int(stability_config["n_jds"]), len(jd_ids))
    stability_rng = np.random.default_rng(42)
    stability_jds = sorted(stability_rng.choice(sorted(jd_ids), size=stability_jd_count, replace=False).tolist())
    alternate_options = dict(options)
    alternate_options["seed"] = alternate_seed
    alternate_specs = []
    for spec in pair_specs:
        if str(spec["jd_id"]) not in stability_jds:
            continue
        alternate_spec = dict(spec)
        alternate_spec["cache_key"] = judge_cache_key(
            model, model_digest, int(judge_config["scorecard_schema_version"]),
            system_prompt, spec["prompt"], alternate_options,
        )
        alternate_specs.append(alternate_spec)
    alternate_cache_objects = {}
    alternate_missing = []
    for spec in alternate_specs:
        source_path = cache_source_dir / f"{spec['cache_key']}.json"
        cached = None
        if source_path.exists():
            try:
                candidate = json.loads(source_path.read_text(encoding="utf-8"))
                if candidate.get("cache_key") == spec["cache_key"] and isinstance(candidate.get("scorecard"), dict):
                    cached = candidate
            except json.JSONDecodeError:
                pass
        if cached is None:
            alternate_missing.append(spec)
        else:
            alternate_cache_objects[spec["cache_key"]] = cached
    stability_path = output_methods / "m2_stability.csv"
    if args.offline and alternate_missing:
        pd.DataFrame([{"status": "blocked_cache_miss", "alternate_seed": alternate_seed,
                       "n_jds": stability_jd_count, "n_items": len(alternate_specs),
                       "n_missing": len(alternate_missing)}]).to_csv(stability_path, index=False)
        pd.DataFrame([{"jd_id": row["jd_id"], "anon_id": row["anon_id"], "cache_key": row["cache_key"]}
                      for row in alternate_missing]).to_csv(output_methods / "m2_stability_cache_misses.csv", index=False)
        raise SystemExit(f"Offline stability cache has {len(alternate_missing)} misses")
    for spec in alternate_missing:
        errors = []
        scorecard = None
        for attempt in range(int(judge_config["max_retries"]) + 1):
            prompt = spec["prompt"]
            if attempt:
                prompt += "\nPrevious response was invalid. Return one valid JSON object only."
            try:
                raw, _ = call_ollama(base_url, model, system_prompt, prompt,
                                     alternate_options, timeout=timeout)
                parsed = parse_scorecard_response(raw)
                try:
                    scorecard = validate_scorecard(parsed, spec["constraints"])
                except ScorecardError:
                    if attempt < int(judge_config["max_retries"]):
                        raise
                    scorecard = validate_scorecard(
                        parsed, spec["constraints"], allow_constraint_imputation=True
                    )
                break
            except Exception as error:
                errors.append(str(error))
        cache_object = {
            "cache_key": spec["cache_key"], "model_digest": model_digest,
            "scorecard": scorecard, "errors": errors,
            "parse_status": "failed" if scorecard is None else "ok",
        }
        output_path = cache_output_dir / f"{spec['cache_key']}.json"
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(json.dumps(cache_object, ensure_ascii=False), encoding="utf-8")
        alternate_cache_objects[spec["cache_key"]] = cache_object

    alternate_judgments = []
    for spec in alternate_specs:
        cache_object = alternate_cache_objects[spec["cache_key"]]
        scorecard = cache_object.get("scorecard")
        parse_status = cache_object.get("parse_status", "failed")
        if scorecard is None:
            judge_score = None
            holistic_score = None
            location_filter_excluded = False
        else:
            _, alternate_constraint_rows = compute_constraint_fit(
                spec["constraints"], scorecard.get("constraint_items", []),
                spec["cv_block"], spec["jd_block"], config,
            )
            location_filter_excluded = location_filter_enabled and any(
                row["category"] == "worksite_location" and row["final_status"] == "violates"
                for row in alternate_constraint_rows
            )
            judge_score = compute_judge_score(scorecard, config)
            holistic_score = int(scorecard["overall"]) / 10.0
        alternate_judgments.append({
            "jd_id": spec["jd_id"], "cv_id": spec["cv_id"],
            "stage1_rank": spec["stage1_rank"], "stage1_score": spec["stage1_score"],
            "is_relevant": spec["is_relevant"], "judge_score": judge_score,
            "holistic_score": holistic_score, "parse_status": parse_status,
            "location_filter_excluded": location_filter_excluded,
        })
    alternate_rankings = []
    stability_stage1 = stage1[stage1.jd_id.astype(str).isin(stability_jds)]
    for jd_id, group in stability_stage1.groupby(stability_stage1.jd_id.astype(str), sort=False):
        jd_judgments = [row for row in alternate_judgments if str(row["jd_id"]) == str(jd_id)]
        alternate_frame, _ = build_rerankings(group, jd_judgments, config, "judge_score")
        excluded_cv_ids = {
            str(row["cv_id"]) for row in jd_judgments if row.get("location_filter_excluded", False)
        }
        if location_filter_enabled:
            alternate_frame = apply_location_filter(alternate_frame, {str(jd_id): excluded_cv_ids})
        alternate_rankings.append(alternate_frame)
    alternate_ranking = pd.concat(alternate_rankings, ignore_index=True) if alternate_rankings else pd.DataFrame()
    primary_ranking = pd.concat(ranking_frames["M2_rerank"], ignore_index=True)
    stability = summarize_stability(judgments, alternate_judgments, primary_ranking, alternate_ranking)
    stability_rows = stability["per_jd"].copy()
    if stability_rows.empty:
        stability_rows = pd.DataFrame([{"jd_id": "", "top10_overlap": None}])
    stability_rows["status"] = "complete"
    stability_rows["alternate_seed"] = alternate_seed
    stability_rows["spearman_judge_score"] = stability["spearman_judge_score"]
    stability_rows["n_paired_scores"] = stability["n_paired_scores"]
    stability_rows["mean_top10_overlap"] = stability["mean_top10_overlap"]
    stability_rows.to_csv(stability_path, index=False)
    (output_methods / "m2_stability_summary.json").write_text(json.dumps({
        "status": "complete", "alternate_seed": alternate_seed,
        "n_jds": stability["n_jds"], "n_paired_scores": stability["n_paired_scores"],
        "spearman_judge_score": stability["spearman_judge_score"],
        "mean_top10_overlap": stability["mean_top10_overlap"],
    }, indent=2), encoding="utf-8")

    m2_ranking = pd.concat(ranking_frames["M2_rerank"], ignore_index=True)
    reason_sample, reason_blind, reason_audit_status = make_reason_audit_samples(
        judgments_frame, m2_ranking, pair_specs, config
    )
    write_blind_audit(output_methods / "m2_reason_audit_blind.csv", reason_blind, ("supported", "notes"))
    reason_sample.to_csv(output_methods / "m2_reason_audit_sample.csv", index=False)
    constraint_sample, constraint_blind, constraint_audit_status = make_constraint_audit_samples(
        constraint_audit_rows, constraints_by_jd, pair_specs, config
    )
    write_blind_audit(output_methods / "m2_constraint_audit_blind.csv", constraint_blind,
                      ("correct_status", "notes"))
    constraint_sample.to_csv(output_methods / "m2_constraint_audit_sample.csv", index=False)
    constraints_table = [{
        "jd_id": jd_id,
        "categories": ";".join(sorted({item["category"] for item in constraints})),
        "matched_sentences": json.dumps([item["requirement"] for item in constraints], ensure_ascii=False),
    } for jd_id, constraints in constraints_by_jd.items()]
    pd.DataFrame(constraints_table, columns=["jd_id", "categories", "matched_sentences"]).to_csv(
        output_methods / "m2_constraints.csv", index=False
    )
    for path, default_status in (
        (output_methods / "m2_reason_audit_result.json", reason_audit_status),
        (output_methods / "m2_constraint_audit_result.json", constraint_audit_status),
    ):
        existing = read_json(path, {})
        if existing.get("status") != "labelled":
            path.write_text(json.dumps(default_status, indent=2), encoding="utf-8")
    run_status = {
        "registration_status": registration_status,
        "baseline_gate_status": "OK" if gate["passed"] else "PROVISIONAL",
        "location_filter_enabled": location_filter_enabled,
        "location_filter_excluded_pairs": int(judgments_frame.location_filter_excluded.sum()),
        "parse_failure_rate": parse_failure_rate,
        "fallback_jds": failed_jds,
        "judge_model_digest": model_digest,
    }
    (output_methods / "m2_run_status.json").write_text(json.dumps(run_status, indent=2), encoding="utf-8")
    if parse_failure_rate > float(judge_config["max_parse_failure_rate"]) or failed_jds > int(judge_config["max_failed_jds"]):
        raise SystemExit("Stage 13 exceeded its registered parse-failure/fallback limits")
    print(json.dumps(run_status, indent=2))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=None)
    parser.add_argument("--input-root", default=None)
    parser.add_argument("--output-root", default=None)
    parser.add_argument("--gate-root", default=None)
    parser.add_argument("--registration-root", default=None)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--offline", action="store_true")
    modes.add_argument("--audit-only", action="store_true")
    parser.add_argument("--allow-provisional", action="store_true")
    parser.add_argument("--allow-unregistered", action="store_true")
    run_stage(parser.parse_args())


if __name__ == "__main__":
    main()