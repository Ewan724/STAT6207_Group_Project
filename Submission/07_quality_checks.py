#!/usr/bin/env python3
"""Integrity and fairness checks, including the tie-break audit requested in feedback."""
import argparse, json, re, sys
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.config import load_config, add_common_args

def missing_jd_role_family_labels(docs):
    jd_labels = {d.get("role_family") for d in docs
                 if d.get("doc_type") == "gt_jd" and d.get("role_family")}
    cv_labels = {d.get("role_family") for d in docs
                 if d.get("doc_type") in ("pool_cv", "gt_cv") and d.get("role_family")}
    return sorted(jd_labels - cv_labels)

def pre_evaluation_read_result(scripts_dir):
    script_names=("00_validate_data.py","01_extract_keywords.py","01b_extraction_quality.py",
                  "02_merge_keywords.py","03_build_autoencoder.py")
    target_pattern=r"(?:ground_truth\.csv|rankings\.csv|metrics_[A-Za-z0-9_*.-]*\.csv)"
    read_patterns=[re.compile(r"(?:read_csv|read_table)\s*\([^)]*"+target_pattern,re.I|re.S),
                   re.compile(r"open\s*\([^)]*"+target_pattern,re.I|re.S)]
    violations=[]
    for script_name in script_names:
        script_path=scripts_dir/script_name
        source=script_path.read_text(encoding="utf-8")
        if any(pattern.search(source) for pattern in read_patterns):
            violations.append(script_name)
    return not violations, f"Pre-stage-04 scripts reading GT/ranking/metric artifacts: {violations or 'none'}"

def truncation_audit_result(audit_path,by_doc_path):
    if not audit_path.exists() or not by_doc_path.exists():
        return False, "computed truncation audit is missing"
    audit=pd.read_csv(audit_path)
    by_doc=pd.read_csv(by_doc_path)
    summary_truncated=int(audit.documents_truncated_after_chunking.fillna(0).sum())
    doc_truncated=int(by_doc.truncated.fillna(True).sum())
    uncovered=int((by_doc.chars_covered<by_doc.char_count).sum())
    marker_prompts=int(by_doc.prompt_contains_truncation_marker.fillna(True).sum())
    passed=(summary_truncated==0 and doc_truncated==0 and uncovered==0 and marker_prompts==0)
    return passed,(f"summary_truncated={summary_truncated}, document_truncated={doc_truncated}, "
                   f"uncovered={uncovered}, truncation_marker_prompts={marker_prompts}")

def validation_claims_result(out,tables):
    coverage_path=tables/"heldout_query_coverage.csv"
    tie_path=tables/"tie_bias_audit.csv"
    claims_path=tables/"validation_claims.json"
    validation_path=out/"VALIDATION.md"
    if not all(path.exists() for path in (coverage_path,tie_path,claims_path,validation_path)):
        return False,"held-out coverage, tie audit, claims, or VALIDATION.md is missing"
    coverage=pd.read_csv(coverage_path)
    p08_rows=coverage[coverage.jd_id.astype(str)=="P08"]
    actual_p08_count=int(p08_rows.n_mapped_clusters.iloc[0]) if len(p08_rows) else None
    claims=json.loads(claims_path.read_text(encoding="utf-8"))
    actual_tie_exists=tie_path.exists()
    report=validation_path.read_text(encoding="utf-8")
    stale_p08=(actual_p08_count is not None and actual_p08_count>0 and
               re.search(r"P08.{0,250}(?:zero[- ]mapped|all[- ]zero|all zero|no exact keyword.cluster match)",
                         report,re.I|re.S) is not None)
    stale_tie=(actual_tie_exists and "Tie audit not available at generation time" in report)
    claims_match=(claims.get("p08_n_mapped_clusters")==actual_p08_count and
                  claims.get("tie_audit_exists")==actual_tie_exists)
    return claims_match and not stale_p08 and not stale_tie,(
        f"P08 mapped clusters source/report={actual_p08_count}/{claims.get('p08_n_mapped_clusters')}; "
        f"tie audit exists={actual_tie_exists}; stale P08 claim={bool(stale_p08)}; stale tie claim={bool(stale_tie)}")


def main():
    p = argparse.ArgumentParser(); add_common_args(p); args = p.parse_args()
    cfg = load_config(args.config); out = Path(cfg["_out_dir"])
    proc = out / "data" / "processed"; tables = out / "results" / "tables"
    tables.mkdir(parents=True, exist_ok=True)

    docs = [json.loads(l) for l in open(proc / "documents.jsonl", encoding="utf-8")]
    by_id = {d["doc_id"]: d for d in docs}
    valid = json.load(open(proc / "validation_summary.json", encoding="utf-8"))
    gt = pd.read_csv(proc / "ground_truth.csv")
    rankings = pd.read_csv(proc / "rankings.csv")
    summary = pd.read_csv(proc / "metrics_summary.csv")
    vec = json.load(open(out / "models" / "vectorizer.json", encoding="utf-8"))
    ae = json.load(open(out / "models" / "autoencoder_config.json", encoding="utf-8"))
    cluster_metrics = json.load(open(proc / "cluster_metrics.json", encoding="utf-8"))
    rcfg = json.load(open(proc / "ranking_config.json", encoding="utf-8"))

    checks = []

    def check(name, ok, detail):
        checks.append({"check": name, "passed": bool(ok), "detail": detail})

    marker_pattern = re.compile(r"\bP\d{2}\s*·", re.IGNORECASE)
    label_marker_docs = []
    for doc in docs:
        if doc.get("doc_type") not in ("gt_cv", "pool_cv"):
            continue
        text = doc.get("raw_text") or ""
        if ("hired for" in text.lower() or "cv of the hired candidate" in text.lower()
                or marker_pattern.search(text)):
            label_marker_docs.append(doc["doc_id"])

    cache_dir = out / "data" / "cache" / "llm"
    check("no_label_markers_in_cv_text", not label_marker_docs,
          f"CV documents with label markers={label_marker_docs[:10]}")
    leakage_summary_path=tables/"f1_leakage_summary.csv"
    if leakage_summary_path.exists():
        leakage_summary=pd.read_csv(leakage_summary_path)
        gt_leaks=leakage_summary.loc[leakage_summary.doc_type=="gt_cv","suspect_leak_count"]
        gt_suspect_count=int(gt_leaks.iloc[0]) if len(gt_leaks) else None
    else:
        gt_suspect_count=None
    check("no_suspect_label_leak_in_extraction",gt_suspect_count==0,
          f"gt_cv suspect leaked keywords={gt_suspect_count if gt_suspect_count is not None else 'audit missing'}")
    cache_entries_by_doc={}
    for cache_path in cache_dir.glob("*.json"):
        try:
            cache_obj=json.loads(cache_path.read_text(encoding="utf-8"))
        except (OSError,json.JSONDecodeError):
            continue
        if cache_obj.get("doc_id"):
            cache_entries_by_doc.setdefault(cache_obj.get("doc_id"),[]).append(cache_obj)
    cache_fallback_doc_ids={}
    for doc_id,entries in cache_entries_by_doc.items():
        chunk_entries=[entry for entry in entries if "#chunk_" in entry.get("cache_key","")]
        active_entries=chunk_entries or entries
        fallback_entries=[entry for entry in active_entries if entry.get("status")=="fallback"]
        if fallback_entries:
            doc_type=fallback_entries[0].get("doc_type")
            cache_fallback_doc_ids.setdefault(doc_type,set()).add(doc_id)
    cv_type_counts={doc_type:sum(1 for doc in docs if doc.get("doc_type")==doc_type)
                    for doc_type in ("gt_cv","pool_cv")}
    fallback_shares={doc_type:(len(cache_fallback_doc_ids.get(doc_type,set()))/count if count else 0.0)
                     for doc_type,count in cv_type_counts.items()}
    no_fallback_imbalance=(abs(fallback_shares["gt_cv"]-fallback_shares["pool_cv"])<=0.05)
    check("no_fallback_imbalance",no_fallback_imbalance,
          f"fallback shares gt_cv={fallback_shares['gt_cv']:.3f}, pool_cv={fallback_shares['pool_cv']:.3f}")

    # 1. ground truth integrity
    check("gt_pair_count", len(gt) == valid.get("gt_jds") == valid.get("gt_cvs"),
          f"{len(gt)} labelled pairs vs {valid.get('gt_jds')} GT JDs / {valid.get('gt_cvs')} hired CVs")
    check("gt_unique_ids", gt.jd_id.is_unique and gt.hired_cv_id.is_unique,
          f"unique jd={gt.jd_id.is_unique}, unique cv={gt.hired_cv_id.is_unique}")
    check("gt_all_heldout", all(by_id[c]["split"] == "heldout" for c in gt.hired_cv_id) and
          all(by_id[j]["split"] == "heldout" for j in gt.jd_id), "all GT docs marked heldout")

    # 2. no GT leakage into training corpus
    train_ids = {d["doc_id"] for d in docs if (d["doc_type"] == "pool_cv" and d.get("split") == "train_pool")
                 or (d["doc_type"] == "unlabelled_jd" and d.get("split") == "train_jd")}
    leaked = train_ids & (set(gt.jd_id) | set(gt.hired_cv_id))
    check("no_gt_in_train", not leaked, f"{len(leaked)} GT docs in train corpus")

    # 3. vectorizer / AE fit metadata
    check("idf_train_only_vectorizer", vec.get("idf_fit") == "train_only_no_gt", vec.get("idf_fit"))
    check("idf_train_only_ae", ae.get("idf_fit") == "train_only_no_gt", ae.get("idf_fit"))
    cluster_fields = set(cluster_metrics.get("weighted_fields", []))
    ae_fields = set(ae.get("vectorized_fields", []))
    check("weighted_fields_consistent", cluster_fields == ae_fields, f"02 fields={sorted(cluster_fields)}; 03 fields={sorted(ae_fields)}")
    check("no_pre_evaluation_artifact_reads", *pre_evaluation_read_result(ROOT/"scripts"))
    check("tie_break_not_lexicographic", rcfg.get("tie_break") == "md5_hash_of_cv_id", rcfg.get("tie_break"))

    # 4. candidate pool size
    n_candidates = len(set(rankings.cv_id))
    expected_candidates = (valid.get("pool_cvs_total", 100) + valid.get("gt_cvs", 30)
                           - valid.get("cv_duplicates_excluded", 0))
    check("candidate_pool_size", n_candidates == expected_candidates,
          f"{n_candidates} candidates ranked vs {expected_candidates} expected")
    excluded_cv_ids = {d["doc_id"] for d in docs if d.get("split") == "excluded_duplicate_cv"}
    ranked_excluded = excluded_cv_ids & set(rankings.cv_id)
    check("no_duplicate_candidate_in_pool", not ranked_excluded,
          f"{len(ranked_excluded)} excluded duplicate CV IDs appear in rankings")
    check("no_long_document_truncation", *truncation_audit_result(
        tables/"truncation_audit.csv",tables/"truncation_audit_by_doc.csv"))
    check("validation_claims_match_sources",*validation_claims_result(out,tables))
    check("jd_role_family_label_alignment_informational", True, f"JD role-family labels with no CV-side equivalent: {missing_jd_role_family_labels(docs) or 'none'}")
    expected_models = {"M0_random", "M1_tfidf", "M2_svd32", "M3_ae32", "M4_ae_meta",
                       "M5_hybrid", "M6_role_heuristic"}
    check("all_models_reported", expected_models <= set(summary.model),
          f"models={sorted(summary.model)}")

    # 5. tie-break audit
    tie_rows = []
    for model in ["M1_tfidf", "M2_svd32", "M3_ae32"]:
        for jd_id, g in rankings[rankings.model == model].groupby("jd_id"):
            hired = gt.loc[gt.jd_id == jd_id, "hired_cv_id"].iloc[0]
            g = g.copy()
            hs = round(float(g.loc[g.cv_id == hired, "score"].iloc[0]), 6)
            tied = g[g.score.round(6) == hs].sort_values("rank")
            if len(tied) < 2:
                continue
            hired_pos = int((tied.cv_id == hired).argmax())
            tie_rows.append({
                "model": model, "jd_id": jd_id, "tied_score": hs, "tie_group_size": len(tied),
                "hired_position_in_tie": hired_pos + 1,
                "hired_rank": int(g.loc[g.cv_id == hired, "rank"].iloc[0]),
                "tie_members": ";".join(tied.cv_id.tolist()[:12]),
                "hired_first_in_tie": hired_pos == 0,
                "hired_last_in_tie": hired_pos == len(tied) - 1,
            })
    tie_cols = ["model", "jd_id", "tied_score", "tie_group_size", "hired_position_in_tie",
                "hired_rank", "tie_members", "hired_first_in_tie", "hired_last_in_tie"]
    tie_df = pd.DataFrame(tie_rows, columns=tie_cols)
    tie_df.to_csv(tables / "tie_bias_audit.csv", index=False)
    m3_ties = tie_df[tie_df.model == "M3_ae32"] if len(tie_df) else pd.DataFrame()
    if len(m3_ties):
        frac_cand_first = m3_ties.tie_members.str.startswith("CAND").mean()
        check("tie_break_first_member_prefix_informational", True,
              f"{len(m3_ties)} M3 tie groups; CAND-first share {frac_cand_first:.2f} "
              f"(hash order is ID-neutral; this is an observation, not a pass/fail rule)")
    else:
        check("tie_break_first_member_prefix_informational", True, "no tied scores at 6dp for M3")

    # 6. lexicographic-vs-hash counterfactual for every JD and model
    import hashlib
    cmp_rows = []
    for model in ["M1_tfidf", "M2_svd32", "M3_ae32"]:
        for jd_id, g in rankings[rankings.model == model].groupby("jd_id"):
            hired = gt.loc[gt.jd_id == jd_id, "hired_cv_id"].iloc[0]
            scores = dict(zip(g.cv_id, g.score))
            hash_order = g.sort_values("rank").cv_id.tolist()
            lex_order = sorted(g.cv_id, key=lambda c: (-round(float(scores[c]), 6), c))
            hash_rank = hash_order.index(hired) + 1
            lex_rank = lex_order.index(hired) + 1
            hs = round(float(scores[hired]), 6)
            tie_group = sum(1 for s in scores.values() if round(float(s), 6) == hs)
            cmp_rows.append({
                "model": model, "jd_id": jd_id, "hired_cv_id": hired,
                "hash_rank": hash_rank, "lexicographic_rank": lex_rank,
                "rank_delta_lex_minus_hash": lex_rank - hash_rank,
                "tie_group_size": tie_group,
                "hired_cand_id": hired.startswith("CAND"),
            })
    cmp_df = pd.DataFrame(cmp_rows)
    cmp_df.to_csv(tables / "tie_break_comparison.csv", index=False)
    cmp_df[(cmp_df.model == "M3_ae32") & (cmp_df.jd_id.isin(["P02", "P07", "P08"]))].to_csv(
        tables / "feedback_cases.csv", index=False)
    m3cmp = cmp_df[cmp_df.model == "M3_ae32"]
    changed = m3cmp[m3cmp.rank_delta_lex_minus_hash != 0]
    check("tie_break_counterfactual_informational", True,
          f"{len(changed)}/{len(m3cmp)} M3 JDs would change rank under the old lexicographic tie-break"
          + (f"; max delta {int(changed.rank_delta_lex_minus_hash.abs().max())}" if len(changed) else "")
          + ". Actual tie-break is hash (checked above).")

    # 6b. held-out query representation coverage (diagnostic)
    warnings = []
    coverage_path = proc / "heldout_keyword_coverage.csv"
    if coverage_path.exists():
        mapping_log = pd.read_csv(coverage_path)
        heldout_terms = mapping_log[mapping_log.doc_type == "gt_jd"]
        cov = (heldout_terms.groupby("doc_id")
               .agg(n_mapped_clusters=("cluster_id", "nunique"),
                    n_extracted_terms=("keyword", "size"),
                    exact=("mapping_type", lambda values: int((values == "exact").sum())),
                    nearest=("mapping_type", lambda values: int((values == "nearest").sum())),
                    unmatched=("mapping_type", lambda values: int(values.isin(
                        ["unmatched", "unmatched_confusable"]).sum())))
               .reset_index().rename(columns={"doc_id": "jd_id"})
               .sort_values(["n_mapped_clusters", "jd_id"]))
        cov.to_csv(tables / "heldout_query_coverage.csv", index=False)
        zero = cov[cov.n_mapped_clusters == 0]
        if len(zero):
            ids = ", ".join(zero.jd_id.tolist())
            warnings.append(
                f"Held-out query representation: {len(zero)} JD(s) ({ids}) have no exact or nearest mapped "
                f"clusters. Their content vectors may be all-zero; see results/tables/heldout_query_coverage.csv.")
        check("heldout_query_coverage_informational", True,
              f"{len(cov) - len(zero)}/{len(cov)} held-out JDs have >=1 exact or nearest mapped cluster"
              + (f"; zero: {', '.join(zero.jd_id.tolist())}" if len(zero) else ""))

    # 6c. old lexicographic tie-break counterfactual: did it inflate any model?
    if len(cmp_df):
        for model in ["M1_tfidf", "M2_svd32", "M3_ae32"]:
            sub = cmp_df[cmp_df.model == model]
            hash_hits = int((sub.hash_rank <= 10).sum())
            lex_hits = int((sub.lexicographic_rank <= 10).sum())
            if lex_hits > hash_hits:
                warnings.append(
                    f"Old lexicographic tie-break would have reported {model} Recall@10 = "
                    f"{lex_hits}/{len(sub)} instead of the hash-based {hash_hits}/{len(sub)}. "
                    f"The difference comes from a large all-zero-score tie, so the old rule inflated the "
                    f"headline; the hash rule removes that ID-order artefact.")

    # 7. feedback cases present
    for case in ["P02", "P07", "P08"]:
        sub = rankings[(rankings.model == "M3_ae32") & (rankings.jd_id == case)]
        hired = gt.loc[gt.jd_id == case, "hired_cv_id"].iloc[0]
        rank = int(sub.loc[sub.cv_id == hired, "rank"].iloc[0]) if len(sub) else None
        crow = cmp_df[(cmp_df.model == "M3_ae32") & (cmp_df.jd_id == case)]
        extra = ""
        if len(crow):
            c = crow.iloc[0]
            extra = (f", tie_group={int(c.tie_group_size)}, "
                     f"old_lex_rank={int(c.lexicographic_rank)}, delta={int(c.rank_delta_lex_minus_hash)}")
        check(f"feedback_case_{case}", rank is not None, f"AE-32 rank={rank}{extra}")

    # 8. random baseline sanity
    expected = 10 / expected_candidates
    rand = summary[summary.model == "M0_random"]
    random_samples = pd.read_csv(proc / "random_baseline.csv")
    empirical = float(random_samples["recall_at_10"].mean()) if len(random_samples) else None
    single_run = float(rand.recall_at_10.iloc[0]) if len(rand) else None
    check("random_baseline_sane", empirical is not None and abs(empirical - expected) <= 0.01, f"simulation_mean={empirical}, expected={expected:.3f}, simulations={len(random_samples)}")
    check("random_baseline_single_run_informational", True, f"M0 single-run Recall@10={single_run}; simulation mean={empirical}")

    report = {"checks": checks, "n_checks": len(checks), "n_passed": sum(c["passed"] for c in checks),
              "warnings": warnings,
              "n_candidates": n_candidates, "n_gt_pairs": len(gt),
              "train_docs": len(train_ids), "heldout_docs": len(by_id) - len(train_ids)}
    json.dump(report, open(out / "results" / "checks_report.json", "w"), indent=2)
    print(json.dumps({k: report[k] for k in ["n_checks", "n_passed", "n_candidates", "n_gt_pairs"]}, indent=2))
    if warnings:
        print("WARNINGS:")
        for w in warnings:
            print(" -", w)
    failed = [c for c in checks if not c["passed"]]
    if failed:
        print("FAILED CHECKS:")
        for c in failed:
            print(" -", c["check"], ":", c["detail"])
        sys.exit(1)
    print("all checks passed")


if __name__ == "__main__":
    main()
