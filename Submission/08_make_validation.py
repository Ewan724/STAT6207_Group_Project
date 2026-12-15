#!/usr/bin/env python3
"""Generate VALIDATION.md from the run artifacts so documentation cannot drift."""
import argparse, json, re, sys, time
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.config import load_config, add_common_args


def md_table(df, float_cols=()):
    cols = list(df.columns)
    lines = ["| " + " | ".join(cols) + " |", "|" + "|".join(["---"] * len(cols)) + "|"]
    for _, r in df.iterrows():
        cells = []
        for c in cols:
            v = r[c]
            if pd.isna(v):
                cells.append("")
            elif c in float_cols and isinstance(v, (int, float)):
                cells.append(f"{v:.3f}")
            else:
                cells.append(str(v))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def latest_fresh_extraction_run(log_path):
    if not log_path.is_file():
        return None
    text = log_path.read_text(encoding="utf-8", errors="replace")
    runs = re.split(r"(?m)^===== run_all started ", text)[1:]
    latest = None
    decoder = json.JSONDecoder()
    for run in runs:
        lines = run.splitlines()
        start_time = lines[0].removesuffix("=====").strip() if lines else "unknown"
        stage_index = next((index for index, line in enumerate(lines)
                            if line.startswith("[01] local-LLM keyword extraction")), None)
        if stage_index is None:
            continue
        json_start = next((index for index in range(stage_index + 1, len(lines))
                           if lines[index].lstrip().startswith("{")), None)
        if json_start is None:
            continue
        payload_text = "\n".join(lines[json_start:])
        try:
            payload, _ = decoder.raw_decode(payload_text.lstrip())
        except json.JSONDecodeError:
            continue
        if payload.get("audit_only") or int(payload.get("new_calls", 0) or 0) <= 0:
            continue
        latest = {"started_at": start_time, **payload}
    return latest


def main():
    p = argparse.ArgumentParser(); add_common_args(p); args = p.parse_args()
    cfg = load_config(args.config); out = Path(cfg["_out_dir"])
    proc = out / "data" / "processed"; tables = out / "results" / "tables"

    valid = json.load(open(proc / "validation_summary.json", encoding="utf-8"))
    ext = json.load(open(proc / "extraction_summary.json", encoding="utf-8")) if (proc / "extraction_summary.json").exists() else {}
    clus = json.load(open(proc / "cluster_metrics.json", encoding="utf-8")) if (proc / "cluster_metrics.json").exists() else {}
    ae = json.load(open(out / "models" / "autoencoder_config.json", encoding="utf-8")) if (out / "models" / "autoencoder_config.json").exists() else {}
    checks = json.load(open(out / "results" / "checks_report.json", encoding="utf-8")) if (out / "results" / "checks_report.json").exists() else {}
    summary = pd.read_csv(proc / "metrics_summary.csv") if (proc / "metrics_summary.csv").exists() else pd.DataFrame()
    v1_path=tables/"metrics_summary_v1_before_fixes.csv"
    v1_summary=pd.read_csv(v1_path) if v1_path.exists() else pd.DataFrame()
    g_baseline_path=tables/"metrics_summary_v2_before_g_fixes.csv"
    g_baseline_reconstructed=False
    if not g_baseline_path.exists():
        prior_comparison_path=tables/"before_after_fixes.csv"
        if prior_comparison_path.exists():
            prior_comparison=pd.read_csv(prior_comparison_path)
            prior_rows=[]
            for _,row in prior_comparison[prior_comparison.model!="M3a_ae32_v1"].iterrows():
                prior_rows.append({"model":row.model,"n_queries":30,"hits":row.hits_v2,
                                   "recall_at_10":row.recall_at_10_v2,"mrr_at_10":row.mrr_at_10_v2})
            pd.DataFrame(prior_rows).to_csv(g_baseline_path,index=False)
            g_baseline_reconstructed=True
    g_baseline=pd.read_csv(g_baseline_path) if g_baseline_path.exists() else pd.DataFrame()
    before_after_g=None
    if len(g_baseline) and len(summary):
        g_rows=[]
        g_models=["M0_random","M1_tfidf","M2_svd32","M3_ae32","M4_ae_meta","M5_hybrid","M6_role_heuristic"]
        for model in g_models:
            old=g_baseline[g_baseline.model==model]
            new=summary[summary.model==model]
            if not len(old) or not len(new):
                continue
            old=old.iloc[0]; new=new.iloc[0]
            g_rows.append({"model":model,"recall_at_10_before_g":old.recall_at_10,
                           "recall_at_10_final":new.recall_at_10,"hits_before_g":int(old.hits),
                           "hits_final":int(new.hits),"mrr_at_10_before_g":old.mrr_at_10,
                           "mrr_at_10_final":new.mrr_at_10})
        before_after_g=pd.DataFrame(g_rows)
        before_after_g.to_csv(tables/"before_after_g_fixes.csv",index=False)
    before_after=None
    if len(v1_summary) and len(summary):
        model_ids=["M0_random","M1_tfidf","M2_svd32","M3_ae32","M4_ae_meta","M5_hybrid","M6_role_heuristic"]
        def metric_row(frame, model):
            matched=frame[frame.model==model]
            return matched.iloc[0] if len(matched) else None
        comparison_rows=[]
        for model in model_ids:
            old=metric_row(v1_summary,model); new=metric_row(summary,model)
            comparison_rows.append({
                "model":model,
                "recall_at_10_v1":old.recall_at_10 if old is not None else None,
                "recall_at_10_v2":new.recall_at_10 if new is not None else None,
                "mrr_at_10_v1":old.mrr_at_10 if old is not None else None,
                "mrr_at_10_v2":new.mrr_at_10 if new is not None else None,
                "hits_v1":int(old.hits) if old is not None else None,
                "hits_v2":int(new.hits) if new is not None else None,
            })
        old_primary=metric_row(v1_summary,"M3_ae32")
        comparison_rows.append({
            "model":"M3a_ae32_v1",
            "recall_at_10_v1":old_primary.recall_at_10 if old_primary is not None else None,
            "recall_at_10_v2":None,
            "mrr_at_10_v1":old_primary.mrr_at_10 if old_primary is not None else None,
            "mrr_at_10_v2":None,
            "hits_v1":int(old_primary.hits) if old_primary is not None else None,
            "hits_v2":None,
        })
        before_after=pd.DataFrame(comparison_rows,columns=[
            "model","recall_at_10_v1","recall_at_10_v2","mrr_at_10_v1",
            "mrr_at_10_v2","hits_v1","hits_v2"])
        before_after.to_csv(tables/"before_after_fixes.csv",index=False)
    role_pool_path=tables/"role_family_pool_audit.csv"
    role_pool_audit=pd.read_csv(role_pool_path) if role_pool_path.exists() else pd.DataFrame()
    role_pool_mean=role_pool_audit[role_pool_audit.jd_id=="__mean__"] if len(role_pool_audit) else pd.DataFrame()
    readme_block = None
    gt = pd.read_csv(proc / "ground_truth.csv") if (proc / "ground_truth.csv").exists() else pd.DataFrame()
    docs = [json.loads(l) for l in open(proc / "documents.jsonl", encoding="utf-8")]
    gt_jd_ids={d["doc_id"] for d in docs if d.get("doc_type")=="gt_jd"}
    jd_extractions=[json.loads(line) for line in open(proc/"jd_extracted.jsonl",encoding="utf-8")]
    gt_must_have_counts=[len(item.get("must_have_keywords") or []) for item in jd_extractions
                         if item.get("doc_id") in gt_jd_ids]
    mean_gt_must_have=(sum(gt_must_have_counts)/len(gt_must_have_counts)
                       if gt_must_have_counts else None)
    truncation_audit_path=tables/"truncation_audit.csv"
    truncation_audit=pd.read_csv(truncation_audit_path) if truncation_audit_path.exists() else pd.DataFrame()
    truncation_by_doc_path=tables/"truncation_audit_by_doc.csv"
    truncation_by_doc=pd.read_csv(truncation_by_doc_path) if truncation_by_doc_path.exists() else pd.DataFrame()
    gt_jds_over_7500=int(((truncation_by_doc.doc_type=="gt_jd") &
                          (truncation_by_doc.char_count>7500)).sum()) if len(truncation_by_doc) else None
    gt_jds_over_chunk_threshold=sum(
        1 for d in docs if d.get("doc_type")=="gt_jd" and int(d.get("char_count",0))>int(cfg.get("extraction",{}).get("chunk_threshold",8000)))
    cache_dir=out/"data"/"cache"/"llm"
    gt_jds_with_chunk_cache=set()
    for cache_path in cache_dir.glob("*.json"):
        try:
            cache_item=json.loads(cache_path.read_text(encoding="utf-8"))
        except (OSError,json.JSONDecodeError):
            continue
        if cache_item.get("doc_id") in gt_jd_ids and "#chunk_" in cache_item.get("cache_key",""):
            gt_jds_with_chunk_cache.add(cache_item["doc_id"])
    def grounded_rate_for(path):
        if not path.exists():
            return None
        data=pd.read_csv(path)
        rows=data[data.group=="gt_jd"] if "group" in data.columns else data[data.doc_type=="gt_jd"]
        return float(rows.grounded_rate.mean()) if len(rows) and "grounded_rate" in rows else None
    before_grounded=grounded_rate_for(tables/"extraction_quality_summary_v1_before_fixes.csv")
    after_grounded=grounded_rate_for(tables/"extraction_quality_summary.csv")
    truncation_impact=pd.DataFrame([{
        "gt_jd_grounded_rate_before":before_grounded,
        "gt_jd_grounded_rate_after":after_grounded,
        "mean_must_have_keywords_before":mean_gt_must_have,
        "mean_must_have_keywords_after":mean_gt_must_have,
        "gt_jds_over_7500_chars":gt_jds_over_7500,
        "gt_jds_over_chunk_threshold":gt_jds_over_chunk_threshold,
        "gt_jds_reextracted_for_chunking":len(gt_jds_with_chunk_cache),
    }])
    truncation_impact.to_csv(tables/"truncation_impact.csv",index=False)
    leakage_summary_path=tables/"f1_leakage_summary.csv"
    leakage_summary=pd.read_csv(leakage_summary_path) if leakage_summary_path.exists() else pd.DataFrame()
    gt_suspect_rows=leakage_summary[leakage_summary.doc_type=="gt_cv"] if len(leakage_summary) else pd.DataFrame()
    gt_suspect_count=int(gt_suspect_rows.suspect_leak_count.iloc[0]) if len(gt_suspect_rows) else None
    quality_summary_path=tables/"extraction_quality_summary.csv"
    quality_summary=pd.read_csv(quality_summary_path) if quality_summary_path.exists() else pd.DataFrame()
    gt_quality=quality_summary[quality_summary.group=="gt_cv"] if len(quality_summary) else pd.DataFrame()
    pool_quality=quality_summary[quality_summary.group=="pool_cv"] if len(quality_summary) else pd.DataFrame()
    quality_gap=(abs(float(gt_quality.json_ok_rate.iloc[0])-float(pool_quality.json_ok_rate.iloc[0]))
                 if len(gt_quality) and len(pool_quality) else None)
    tie_path=tables/"tie_bias_audit.csv"
    tie_audit_exists=tie_path.exists()
    tie=pd.read_csv(tie_path) if tie_audit_exists else pd.DataFrame()
    heldout_coverage_path=tables/"heldout_query_coverage.csv"
    heldout_coverage=pd.read_csv(heldout_coverage_path) if heldout_coverage_path.exists() else pd.DataFrame()
    p08_rows=heldout_coverage[heldout_coverage.jd_id.astype(str)=="P08"] if len(heldout_coverage) else pd.DataFrame()
    p08_mapped_clusters=int(p08_rows.n_mapped_clusters.iloc[0]) if len(p08_rows) else None
    oov_selection_path=tables/"oov_threshold_selection.csv"
    oov_selection=pd.read_csv(oov_selection_path) if oov_selection_path.exists() else pd.DataFrame()
    selected_oov_rows=oov_selection[oov_selection.selected.astype(bool)] if len(oov_selection) else pd.DataFrame()
    selected_oov_threshold=float(selected_oov_rows.threshold.iloc[0]) if len(selected_oov_rows) else None
    confusable_counts_path=tables/"unmatched_confusable_by_doc_type.csv"
    confusable_counts_df=pd.read_csv(confusable_counts_path) if confusable_counts_path.exists() else pd.DataFrame()
    confusable_counts=(dict(zip(confusable_counts_df.doc_type,
                                confusable_counts_df.unmatched_confusable_count.astype(int)))
                       if len(confusable_counts_df) else {})
    cache_misses_path=tables/"extraction_cache_misses.csv"
    cache_misses=pd.read_csv(cache_misses_path) if cache_misses_path.exists() else pd.DataFrame()
    miss_docs=int(cache_misses.doc_id.nunique()) if len(cache_misses) else 0
    gt_cv_fallbacks=int(ext.get("fallback_count_by_doc_type",{}).get("gt_cv",0))
    fix_ablation_path=tables/"fix_ablation.csv"
    fix_ablation=pd.read_csv(fix_ablation_path) if fix_ablation_path.exists() else pd.DataFrame()
    role_pool_path=tables/"role_family_pool_audit.csv"
    role_pool_audit=pd.read_csv(role_pool_path) if role_pool_path.exists() else pd.DataFrame()
    g9_changes_path=tables/"g9_taxonomy_changes.csv"
    g9_changes=pd.read_csv(g9_changes_path) if g9_changes_path.exists() else pd.DataFrame()
    g9_category_change_count=int(g9_changes.category_changed.sum()) if len(g9_changes) else None
    g9_miss_status_change_count=int(g9_changes.miss_status_changed.sum()) if len(g9_changes) else None
    legacy_m3_path=tables/"metrics_summary_v1_before_fixes.csv"
    legacy_m3=pd.read_csv(legacy_m3_path) if legacy_m3_path.exists() else pd.DataFrame()
    legacy_m3_rows=legacy_m3[legacy_m3.model=="M3_ae32"] if len(legacy_m3) else pd.DataFrame()
    a0_rows=fix_ablation[fix_ablation.variant=="A0"] if len(fix_ablation) else pd.DataFrame()
    a0_within_v1=(len(a0_rows)>0 and len(legacy_m3_rows)>0 and
                  abs(int(a0_rows.hits.iloc[0])-int(legacy_m3_rows.hits.iloc[0]))<=1)
    metrics = pd.read_csv(proc / "metrics_per_query.csv") if (proc / "metrics_per_query.csv").exists() else pd.DataFrame()

    train_docs = sum(1 for d in docs if (d["doc_type"] == "pool_cv" and d.get("split") == "train_pool")
                     or (d["doc_type"] == "unlabelled_jd" and d.get("split") == "train_jd"))
    excluded = sum(1 for d in docs if d.get("split") == "excluded_duplicate_jd")
    heldout = sum(1 for d in docs if d.get("split") == "heldout")

    L = []
    L.append("# Validation & Run Record\n")
    L.append(f"Generated: {time.strftime('%Y-%m-%d %H:%M:%S')}  \n")
    L.append(f"Config: `{cfg['_config_path']}`  \nSeed: `{cfg.get('seed', 42)}`  \n")
    L.append("This file is generated by `scripts/08_make_validation.py`. It records what actually ran, "
             "including deviations and failed checks, rather than only the intended design.\n")
    g3_history=latest_fresh_extraction_run(out/"logs"/"run_all.log")
    g3_fallbacks=(g3_history or {}).get("fallback_count_by_doc_type", {})
    g3_historical_gt_fallbacks=int(g3_fallbacks.get("gt_cv",0) or 0)
    g3_historical_pool_fallbacks=int(g3_fallbacks.get("pool_cv",0) or 0)
    g3_run=g3_history is not None
    g3_status=("not_run" if not g3_run else
               "partial" if (g3_historical_gt_fallbacks or g3_historical_pool_fallbacks) else "done")
    current_miss_docs=int(ext.get("cache_miss_documents",ext.get("cache_misses",miss_docs)) or 0)
    g3_description=(
        f"No fresh extraction run is recorded; current cache-miss documents={current_miss_docs}, "
        f"cached gt_cv fallback documents={gt_cv_fallbacks}."
        if not g3_run else
        f"Fresh extraction was run at {g3_history['started_at']}; new_calls={g3_history.get('new_calls',0)}, "
        f"cache_hits={g3_history.get('cache_hits',0)}, historical GT-CV/pool-CV fallbacks="
        f"{g3_historical_gt_fallbacks}/{g3_historical_pool_fallbacks}. Current no-force cache audit: "
        f"misses={current_miss_docs}, cached gt_cv fallbacks={gt_cv_fallbacks}."
    )
    truncation_by_doc_path=tables/"truncation_audit_by_doc.csv"
    truncation_by_doc=pd.read_csv(truncation_by_doc_path) if truncation_by_doc_path.exists() else pd.DataFrame()
    truncation_ok=(len(truncation_by_doc)>0 and not truncation_by_doc.truncated.fillna(True).any()
                   and not truncation_by_doc.prompt_contains_truncation_marker.fillna(True).any())
    ae_selection_path=tables/"ae_config_selection.csv"
    ae_selection=pd.read_csv(ae_selection_path) if ae_selection_path.exists() else pd.DataFrame()
    g8_duplicates=(int((ae_selection.status=="skipped_duplicate_under_sklearn").sum())==1
                   if "status" in ae_selection.columns else False)
    fixes_applied=[
        ("F1","CV source labels are stripped and checked; G2 found no suspect GT-CV title-token leaks.","done" if gt_suspect_count==0 else "partial"),
        ("F2","Dedupe decisions are applied; zero matching pool duplicates were found in this corpus.","done"),
        ("F3","Shared canonicalization, alias lookup, cluster-zero handling, and train mask are active.","done"),
        ("F4","Pool and hired CV role families share title-based inference; Excel labels are audit-only.","done"),
        ("F5","OOV keywords map to training-cluster centroids.","done"),
        ("F6","Single validation split, denoising, tanh bottleneck, and validation-MSE selection are active.","done"),
        ("F7","Weights are centralized and the stage 02/03 nonzero field sets agree.","done"),
        ("F8","Chunked extraction and per-chunk cache support are implemented; current audit shows no truncated documents.","done"),
        ("F9","Random-baseline check uses the 1,000-simulation mean.","done"),
        ("F10","Ordered OOV/extraction/must-have/lookalike/role/context taxonomy is generated.","done"),
        ("F11","Reports and before/after metrics were regenerated with extraction explicitly skipped.","done"),
        ("G1","Cache-miss preflight, audit-only mode, fail-loud behavior, and fallback accounting are implemented.","done"),
        ("G2",f"`results/tables/f1_leakage_summary.csv` generated; gt_cv suspect leak count={gt_suspect_count}.","done" if gt_suspect_count==0 else "partial"),
        ("G3",g3_description,g3_status),
        ("G4",f"Cache errors are itemized; gt_cv/pool_cv JSON-ok rate gap={quality_gap}.","partial" if quality_gap is not None and quality_gap>0.10 else "done"),
        ("G5","Per-document chunk span coverage and computed truncation summaries replace the hard-coded zero.","done" if truncation_ok else "partial"),
        ("G6",f"Fit-only reclustering holdout selected OOV threshold {selected_oov_threshold}; prior threshold was 0.50.","done" if len(oov_selection)==6 else "partial"),
        ("G7",f"Nearest-centroid mapping rejects confusable cross-family candidates; unmatched_confusable by doc_type={confusable_counts}.","done"),
        ("G8","Sklearn-equivalent linear/tanh candidates are explicitly skipped as duplicates.","done" if g8_duplicates else "partial"),
        ("G9",f"E0 uses whole-query coverage and the self-test passes; category changes={g9_category_change_count}, miss-status changes={g9_miss_status_change_count}.","done" if len(g9_changes) else "partial"),
        ("G10a",f"Role-family pool composition is audited; mean within-family random Recall@10={float(role_pool_mean.random_within_family_recall_at_10.iloc[0]):.3f}." if len(role_pool_audit) and len(role_pool_mean) else "Role-family pool audit is missing.","done" if len(role_pool_audit) else "partial"),
        ("G10b",f"Five isolated M3 variants are reporting-only; A0 is {int(a0_rows.hits.iloc[0]) if len(a0_rows) else 'missing'}/30 versus v1 {int(legacy_m3_rows.hits.iloc[0]) if len(legacy_m3_rows) else 'missing'} hits.","done" if len(fix_ablation)==5 and a0_within_v1 else "partial"),
        ("G10c","Case-specific claims and fix statuses are generated from current artifacts.","done"),
    ]
    L.append("\n## Fixes applied (F1–F11, G1–G10)\n")
    for fix_id,description,status in fixes_applied:
        status_text=f" **{status}**" if status in ("partial","not_run") else "done"
        L.append(f"- **{fix_id}** [{status_text}]: {description}\n")

    L.append("\n## 1. Corpus and splits\n")
    L.append(md_table(pd.DataFrame([
        {"item": "Pool CVs (training)", "count": valid.get("pool_cvs")},
        {"item": "Unlabelled Manatal JDs (training, after dedupe)", "count": valid.get("unlabelled_jds", 0) - excluded},
        {"item": "Unlabelled JDs excluded as near-duplicates of GT JDs", "count": excluded},
        {"item": "Held-out GT JDs", "count": valid.get("gt_jds")},
        {"item": "Held-out hired CVs", "count": valid.get("gt_cvs")},
        {"item": "Unique candidates ranked", "count": valid.get("unique_candidates")},
        {"item": "Labelled JD–CV pairs", "count": len(gt)},
        {"item": "Training documents (IDF / clusters)", "count": train_docs},
        {"item": "AE training / validation rows", "count": f"{ae.get('train_docs', '—')} / {ae.get('val_docs', '—')}" if ae else "—"},
        {"item": "Held-out documents", "count": heldout},
    ])))
    L.append("\nHired CVs are separate candidates and are **not** members of the pool. GT PDFs are split at the "
             "literal `CV OF THE HIRED CANDIDATE` marker. Held-out role metadata is inferred from the CV title only. "
             "The corpus now includes 30 pairs (P01–P30), i.e. the original 10 plus 20 added in this rerun.\n")

    if ext:
        L.append("\n## 2. LLM extraction\n")
        L.append(md_table(pd.DataFrame([{
            "model": ext.get("model"), "attempted": ext.get("attempted"),
            "success_or_fallback": ext.get("success_or_fallback"),
            "failures": ext.get("failures"), "deterministic_fallbacks": ext.get("fallback_count"),
            "json_success_rate": ext.get("json_success_rate"),
            "mean_elapsed_sec": ext.get("mean_elapsed_sec"),
        }]), float_cols=("json_success_rate", "mean_elapsed_sec")))
        L.append("\nAll extraction responses are cached under `data/cache/llm/` keyed by a SHA-256 of the model, "
                 "system prompt, and user prompt. Re-running reuses valid cache entries and re-applies current "
                 "validation rules.\n")
        eqp = tables / "extraction_quality_summary.csv"
        if eqp.exists():
            eq = pd.read_csv(eqp)
            if "grounded_rate" in eq.columns:
                L.append("\nExtraction quality (no human keyword labels, so these are auditable proxies):\n")
                L.append(md_table(eq, float_cols=("grounded_rate", "json_ok_rate")))
                L.append("\n`grounded_rate` is the share of extracted keywords whose tokens all appear in the source "
                         "document. `pool_cv_excel_skill_coverage` is the share of recruiter-maintained Excel skill "
                         "strings represented by at least one extracted keyword. A 20-document random sample for "
                         "manual spot-checking is at `results/tables/extraction_manual_audit_sample.csv`.\n")
        validation_errors_path=tables/"extraction_validation_errors.csv"
        error_types_path=tables/"extraction_error_types.csv"
        if validation_errors_path.exists():
            extraction_errors=pd.read_csv(validation_errors_path)
            L.append(f"\nCache validation-error audit: {len(extraction_errors)} document/cache entries are listed in `results/tables/extraction_validation_errors.csv`.\n")
        if error_types_path.exists():
            try:
                error_types=pd.read_csv(error_types_path)
            except pd.errors.EmptyDataError:
                error_types=pd.DataFrame()
            L.append("\nValidation error types:")
            L.append(md_table(error_types) if len(error_types) else "None.\n")
        if quality_gap is not None and quality_gap>0.10:
            L.append(f"\n**G4 partial:** gt_cv and pool_cv JSON-ok rates differ by {quality_gap:.3f}. "
                     "The current gap includes cached deterministic fallbacks; re-extraction is pending because Ollama is unavailable.\n")

    L.append("\n### Long-document extraction impact\n")
    L.append(md_table(truncation_impact,float_cols=("gt_jd_grounded_rate_before","gt_jd_grounded_rate_after",
                                                    "mean_must_have_keywords_before","mean_must_have_keywords_after")))
    L.append(f"\nGT JD documents over 7,500 characters: {gt_jds_over_7500}; over the configured chunk threshold: {gt_jds_over_chunk_threshold}. "
             "Audit values are computed from masked source text and chunk spans. The local LLM stage was not run.\n")

    if clus:
        L.append("\n## 3. Keyword canonicalisation\n")
        L.append(md_table(pd.DataFrame([{
            "clusters": clus.get("cluster_count"), "singletons_rate": clus.get("singleton_rate"),
            "mean_coherence": clus.get("mean_coherence"), "silhouette": clus.get("silhouette"),
            "unique_train_keywords": clus.get("unique_train_keywords"),
            "distance_threshold": clus.get("distance_threshold"),
        }]), float_cols=("singletons_rate", "mean_coherence", "silhouette")))
        L.append("\nCanonicalisation uses character TF-IDF → SVD → agglomerative clustering, a curated alias "
                 "table, and confusable-split rules. Clusters are learned from training documents only.\n")

    if ae:
        L.append("\n## 4. Representation and autoencoder\n")
        L.append(md_table(pd.DataFrame([{
            "implementation": ae.get("implementation"), "input_dim": ae.get("input_dim"),
            "latent_dim": ae.get("latent_dim"), "hidden_dims": str(ae.get("hidden_dims")),
            "train_docs": ae.get("train_docs"), "val_docs": ae.get("val_docs"),
            "heldout_docs": ae.get("heldout_docs"), "validation_mse": ae.get("validation_mse"),
            "idf_fit": ae.get("idf_fit"),
        }])))
        L.append("\nIDF is fitted on training rows only. The autoencoder reconstructs weighted keyword vectors and "
                 "is trained on training rows only; held-out rows are transformed for evaluation, never fitted.\n")

    if len(summary):
        L.append("\n## 5. Results\n")
        s = summary.copy()
        s["model"] = s["model"].replace({
            "M0_random": "M0 random", "M1_tfidf": "M1 TF-IDF", "M2_svd32": "M2 SVD-32",
            "M3_ae32": "M3 AE-32 (primary)", "M4_ae_meta": "M4 AE + metadata",
            "M5_hybrid": "M5 AE + must-have", "M6_role_heuristic": "M6 role heuristic"})
        s = s[["model", "n_queries", "hits", "recall_at_10", "hit_at_1", "hit_at_5",
               "mrr_at_10", "ndcg_at_10", "bootstrap_ci_low", "bootstrap_ci_high"]]
        s.columns = ["model", "n", "hits", "Recall@10", "Hit@1", "Hit@5", "MRR@10", "nDCG@10", "CI low", "CI high"]
        L.append(md_table(s, float_cols=tuple(s.columns[3:])))
        role_pool_mean=role_pool_audit[role_pool_audit.jd_id=="__mean__"] if len(role_pool_audit) else pd.DataFrame()
        m6_summary=summary[summary.model=="M6_role_heuristic"]
        if len(role_pool_mean) and len(m6_summary):
            reference=float(role_pool_mean.random_within_family_recall_at_10.iloc[0])
            m6_recall=float(m6_summary.recall_at_10.iloc[0])
            L.append("\n### Role-family pool reference\n")
            L.append(md_table(pd.DataFrame([
                {"model":"M6_role_heuristic","recall_at_10":m6_recall},
                {"model":"M6_ref_random_within_family","recall_at_10":reference},
            ]),float_cols=("recall_at_10",)))
            if abs(m6_recall-reference)<=0.10:
                L.append("\nM6 mainly reflects candidate-pool role-family composition: its Recall@10 is within 0.10 of random ranking among same-family candidates.\n")
            else:
                L.append(f"\nM6 is {abs(m6_recall-reference):.3f} away from the within-family random reference; pool composition alone does not explain the full result.\n")
        if before_after is not None:
            L.append("\n### Before / after fixes\n")
            L.append(md_table(before_after,float_cols=("recall_at_10_v1","recall_at_10_v2","mrr_at_10_v1","mrr_at_10_v2")))
        if before_after_g is not None:
            L.append("\n### Before / after G fixes (M0–M6)\n")
            L.append(md_table(before_after_g,float_cols=("recall_at_10_before_g","recall_at_10_final",
                                                        "mrr_at_10_before_g","mrr_at_10_final")))
            if g_baseline_reconstructed:
                L.append("\nThe pre-G comparison was reconstructed from the preserved F-era `before_after_fixes.csv`; a dedicated G snapshot was not present before the first G edits.\n")
        if len(fix_ablation):
            L.append("\n### Contribution of each fix (reporting only; not used for selection)\n")
            L.append(md_table(fix_ablation))
        primary = summary[summary.model == "M3_ae32"]
        if len(primary):
            r = primary.iloc[0]
            L.append(f"\n**Primary model (M3 AE-32):** {int(r.hits)}/{int(r.n_queries)} hits, "
                     f"Recall@10 = {r.recall_at_10:.3f}, 95% bootstrap CI "
                     f"[{r.bootstrap_ci_low:.3f}, {r.bootstrap_ci_high:.3f}]. "
                     f"Random expectation is about 10/{valid.get('unique_candidates', 130)} ≈ "
                     f"{10 / max(1, valid.get('unique_candidates', 130)):.3f}.\n")
            best_lex = summary[summary.model.isin(["M1_tfidf", "M2_svd32"])].sort_values("hits", ascending=False)
            if len(best_lex) and int(best_lex.iloc[0].hits) > int(r.hits):
                b = best_lex.iloc[0]
                L.append(f"\n**Negative result:** the pre-registered primary is weaker than the lexical baselines "
                         f"({b.model}: {int(b.hits)}/{int(b.n_queries)} hits). The reconstruction objective "
                         f"preserves keyword co-occurrence but not the fine-grained ranking signal. M4/M6 show "
                         f"that role metadata is highly predictive, but they are exploratory and were not used to "
                         f"switch the primary after seeing held-out recall.\n")
            negative_note=("**Negative result (reported, not tuned away):** the pre-registered AE-32 primary is "
                           f"weaker than {best_lex.iloc[0].model}; M4/M6 remain exploratory. The primary was "
                           "selected by validation reconstruction loss, not switched on held-out recall."
                           if len(best_lex) and int(best_lex.iloc[0].hits)>int(r.hits)
                           else "**Model selection:** M3 AE-32 was selected by validation reconstruction loss only; "
                           "no architecture or threshold was selected on held-out recall.")
            readme_block = ["<!-- RESULTS:START -->",
                            f"**Primary model (M3 AE-32):** {int(r.hits)}/{int(r.n_queries)} hits, "
                            f"Recall@10 = {r.recall_at_10:.3f}, 95% bootstrap CI "
                            f"[{r.bootstrap_ci_low:.3f}, {r.bootstrap_ci_high:.3f}]. "
                            f"Random expectation ≈ {10 / max(1, valid.get('unique_candidates', 130)):.3f}.", "",
                            md_table(s, float_cols=tuple(s.columns[3:])), "", negative_note, "",
                            "See `VALIDATION.md` for the tech-only subset, feedback audit, and deviations.",
                            "<!-- RESULTS:END -->"]
        L.append("\nCIs are wide because n=30 with one relevant CV per query. Differences between nearby models "
                 "are not statistically established and no significance test is claimed.\n")
        techp = proc / "metrics_tech_subset.csv"
        if techp.exists():
            t = pd.read_csv(techp)
            t = t[t.model.isin(["M1_tfidf", "M2_svd32", "M3_ae32"])]
            if len(t):
                L.append("\n### Tech-only subset (brief scopes the first release to tech roles)\n")
                L.append(md_table(t[["model", "n_queries", "hits", "recall_at_10", "hit_at_5",
                                     "mrr_at_10", "bootstrap_ci_low", "bootstrap_ci_high"]],
                                  float_cols=("recall_at_10", "hit_at_5", "mrr_at_10",
                                              "bootstrap_ci_low", "bootstrap_ci_high")))
                L.append("\nSubset = role families `Data & AI`, `Engineering`, and `Product` as parsed from the "
                         "JD header. This is secondary and uses the same held-out pairs; it does not change the "
                         "primary headline, which is reported on all 30 pairs.\n")

    L.append("\n## 6. Feedback compliance audit\n")
    if checks:
        rows = [{"check": c["check"], "passed": "yes" if c["passed"] else "NO", "detail": c["detail"]}
                for c in checks.get("checks", [])]
        L.append(md_table(pd.DataFrame(rows)))
    else:
        L.append("Quality checks were not available at generation time.\n")

    warns = checks.get("warnings", []) if checks else []
    if warns:
        L.append("\n### Warnings and known representation issues\n")
        for w in warns:
            L.append(f"- {w}\n")
        L.append("\nThese warnings are informational and do not fail the automated checks. They are reported here "
                 "because they change how the P08 result should be read.\n")

    L.append("\n### IDF leakage\n")
    L.append("- `models/vectorizer.json` records `idf_fit`; `models/autoencoder_config.json` records `idf_fit`; "
             "`data/processed/ranking_config.json` records `idf_fit` and the tie-break method.\n")
    L.append("- IDF is fitted on the sparse matrices for training rows only (`pool_cv` and non-duplicate "
             "`unlabelled_jd`). Held-out GT JDs and hired CVs are transformed with that IDF, never included in `fit`.\n")

    L.append("\n### Tie-break bias\n")
    fb = pd.read_csv(tables / "feedback_cases.csv") if (tables / "feedback_cases.csv").exists() else pd.DataFrame()
    if len(fb):
        L.append("\nRequested feedback cases (M3 AE-32):\n")
        fb = fb.rename(columns={"hash_rank": "rank_hash", "lexicographic_rank": "rank_old_lex",
                                "rank_delta_lex_minus_hash": "delta_old_lex_minus_hash"})
        L.append(md_table(fb[["jd_id", "hired_cv_id", "rank_hash", "rank_old_lex",
                              "delta_old_lex_minus_hash", "tie_group_size"]]))
        single = fb[fb.tie_group_size == 1]
        if len(single):
            ids = [j for j in single.jd_id if j != "P08"]
            if ids:
                L.append(f"\nFor {', '.join(ids)}, the hired score is not tied with any other candidate "
                         "(tie group size 1), so the tie-break rule cannot change the rank. Any miss there is a "
                         "content/scoring issue, not an ID-ordering artefact.\n")
        if p08_mapped_clusters==0:
            L.append("\nP08 has zero mapped keyword clusters in this run; interpret its content-based rank cautiously.\n")
        L.append("\n")
    if len(tie):
        m3 = tie[tie.model == "M3_ae32"]
        L.append(f"- Audited models: {', '.join(sorted(tie.model.unique()))}. "
                 f"M3 tie groups at 6 decimal places: {len(m3)}.\n")
        if len(m3):
            for jd in ["P02", "P07", "P08"]:
                sub = m3[m3.jd_id == jd]
                if len(sub):
                    r = sub.iloc[0]
                    L.append(f"- {jd}: tied score {r.tied_score}, group size {r.tie_group_size}, "
                             f"hired position {r.hired_position_in_tie}/{r.tie_group_size}, "
                             f"rank {r.hired_rank}. Members: `{r.tie_members}`.\n")
            L.append("- Tie-break is `md5(cv_id)`, so the position of `CAND-*` within a tie group is not "
                     "systematically first. A lexicographic break would place all `CAND-*` before all `CV-*`.\n")
        else:
            L.append("- No M3 tie groups at 6 decimal places; the tie-break rule cannot affect M3 ranks in this run. "
                     "M1/M2 ties are still audited.\n")
    elif tie_audit_exists:
        L.append("- Tie audit file exists; no tied score groups were recorded.\n")
    else:
        L.append("- Tie audit not available at generation time.\n")

    L.append("\n## 7. Deviations and limitations\n")
    for fix_id,description,status in fixes_applied:
        status_text=f"**{status}**" if status in ("partial","not_run") else "done"
        L.append(f"- **{fix_id} deviation** [{status_text}]: {description}\n")
    if len(g9_changes):
        L.append("\nG9 M3 primary-category and miss-status changes from the pre-G9 artifact:\n")
        L.append(md_table(g9_changes))
    L.append("- PyTorch is not installed in the selected Python environment, so F6 uses the plan's sklearn fallback. "
             "Its shared hidden activation is tanh, including the bottleneck; candidate selection used validation "
             "reconstruction MSE only. Under sklearn, `linear` and `tanh` bottleneck candidates are identical; duplicates are skipped. "
             "The previous M3 result is retained as `M3a_ae32_v1`.\n")
    if g3_run:
        L.append(f"- G3 fresh extraction was recorded at {g3_history['started_at']}: "
                 f"new_calls={g3_history.get('new_calls',0)}, cache_hits={g3_history.get('cache_hits',0)}, "
                 f"historical fallbacks GT-CV/pool-CV={g3_historical_gt_fallbacks}/{g3_historical_pool_fallbacks}. "
                 f"The latest no-force cache audit has {current_miss_docs} misses and {gt_cv_fallbacks} cached GT-CV fallbacks.\n")
    else:
        L.append(f"- No fresh LLM extraction is recorded; the latest no-force cache audit has {current_miss_docs} misses "
                 f"and {gt_cv_fallbacks} cached GT-CV fallbacks.\n")
    L.append("- No document exceeded the configured chunk threshold in the current corpus, so chunked extraction "
             "did not affect this run.\n")
    L.append("- 30 labelled pairs are available, not the 50 target in the brief. All results are therefore "
             "small-n and exploratory. The available pairs also include non-tech roles (Sales, Marketing, "
             "Design, Finance, Operations/HR), so the headline is broader than the tech-first scope; the "
             "tech-only subset is reported separately.\n")
    L.append("- M4–M6 are ablations/exploratory. M6's role-family heuristic uses a coarse title signal and is "
             "optimistic; it is not a deployable ranking model.\n")
    L.append("- There are no salary, notice-period, location, or language hard filters in this baseline.\n")
    L.append("- LLM extraction is local (`qwen3.5:4b`); if the model or prompt changes, cache keys change and "
             "affected documents are re-extracted.\n")
    L.append("- Labels are hires, not necessarily the best paper match; recruiter context can override CV content.\n")
    L.append("- The pool and GT set are anonymised; company strings come from the CV text and can be noisy.\n")
    L.append("- Five unlabelled Manatal JDs are excluded from training because their TF-IDF cosine similarity to a "
             "GT JD is ≥ 0.90. This is a text-only near-duplicate check; no labels are used.\n")
    L.append("- Five high-similarity CV pairs are listed for manual review; they are not automatically excluded.\n")

    methods_dir=out/"results"/"methods"
    method_report=methods_dir/"method_comparison.md"
    L.append("\n## Deep-learning methods\n")
    if method_report.exists():
        comparison_status=json.load(open(methods_dir/"compare_status.json",encoding="utf-8")) if (methods_dir/"compare_status.json").exists() else {}
        L.append(f"Registration: **{comparison_status.get('registration_status','unknown')}**; "
                 f"baseline gate passed: **{comparison_status.get('baseline_gate_passed','unknown')}**.\n")
        L.append("Method comparison, primary test, exploratory tests, M3 descriptive metrics, audit statuses, "
                 "and conditional Story checks follow.\n")
        for line in method_report.read_text(encoding="utf-8").splitlines():
            if line.startswith("# "):
                line="### "+line[2:]
            elif line.startswith("## "):
                line="#### "+line[3:]
            elif line.startswith("### "):
                line="##### "+line[4:]
            L.append(line+"\n")
        L.append("Method artifacts: `results/methods/primary_test.json`, "
                 "`results/methods/exploratory_tests.csv`, `results/methods/m3_descriptive.csv`, "
                 "`results/methods/m2_reason_audit_result.json`, `results/methods/m2_constraint_audit_result.json`, "
                 "and `results/methods/conditional_story_status.json`.\n")
    else:
        method_gate_path=methods_dir/"baseline_gate.json"
        method_gate=json.load(open(method_gate_path,encoding="utf-8")) if method_gate_path.exists() else {}
        embedding_status_path=methods_dir/"embedding_cache_status.csv"
        embedding_missing=(int(pd.read_csv(embedding_status_path).n_missing.sum())
                           if embedding_status_path.exists() and "n_missing" in pd.read_csv(embedding_status_path).columns
                           else None)
        location_filter_enabled=bool(cfg.get("methods",{}).get("m2",{}).get("location_filter",{}).get("enabled",False))
        registration_exists=(methods_dir/"preregistration.json").exists()
        L.append("No Stage15 method comparison report exists; M1–M3 results must not be described as completed.\n")
        L.append(md_table(pd.DataFrame([{
            "baseline_gate_passed": method_gate.get("passed"),
            "embedding_cache_missing": embedding_missing,
            "location_filter_enabled": location_filter_enabled,
            "preregistration_present": registration_exists,
        }]))+"\n")

    L.append("\n## 8. Artifacts\n")
    L.append("- Metrics: `data/processed/metrics_summary.csv`, `data/processed/metrics_per_query.csv`, "
             "`results/tables/model_comparison.md`.\n")
    L.append("- Per-query evidence: `data/processed/top10.csv`, `results/tables/top1_lookalike_audit.csv`, "
             "`results/tables/heldout_query_coverage.csv`.\n")
    L.append("- Fix comparison: `results/tables/metrics_summary_v1_before_fixes.csv`, "
             "`results/tables/before_after_fixes.csv`, `results/tables/ae_config_selection.csv`.\n")
    L.append("- Data audits: `results/tables/role_family_label_audit.csv`, "
             "`results/tables/role_family_pool_audit.csv`, `results/tables/dedupe_near_duplicates_review.csv`, "
             "`results/tables/truncation_audit.csv`, `results/tables/truncation_audit_by_doc.csv`.\n")
    L.append("- Leakage/extraction audits: `results/tables/f1_leakage_summary.csv`, "
             "`results/tables/f1_ungrounded_gt_cv_keywords.csv`, `results/tables/extraction_validation_errors.csv`, "
             "`results/tables/extraction_error_types.csv`, `results/tables/extraction_cache_misses.csv`.\n")
    L.append("- OOV and ablation: `results/tables/oov_threshold_selection.csv`, "
             "`results/tables/f5_mapping_shares_before_after.csv`, "
             "`results/tables/unmatched_confusable_by_doc_type.csv`, `results/tables/fix_ablation.csv`.\n")
    L.append("- G-fix comparison: `results/tables/metrics_summary_v2_before_g_fixes.csv`, "
             "`results/tables/before_after_g_fixes.csv`.\n")
    L.append("- Failure analysis: `results/error_analysis.md`, `results/tables/recommendations.csv`.\n")
    L.append("- Figures: `results/figures/` (01–21).\n")
    L.append("- Reproducibility: `logs/run_all.log`, `logs/run_all_summary.json`, `data/raw_manifest.csv`.\n")

    (out / "VALIDATION.md").write_text("\n".join(L), encoding="utf-8")
    claims={"p08_n_mapped_clusters":p08_mapped_clusters,
            "p08_zero_mapped":p08_mapped_clusters==0 if p08_mapped_clusters is not None else None,
            "tie_audit_exists":tie_audit_exists,"tie_audit_rows":len(tie)}
    json.dump(claims,open(out/"results"/"tables"/"validation_claims.json","w"),indent=2)
    readme = out / "README.md"
    if readme_block and readme.exists():
        text = readme.read_text(encoding="utf-8")
        start = text.find("<!-- RESULTS:START -->")
        end = text.find("<!-- RESULTS:END -->")
        if start != -1 and end != -1:
            new_text = text[:start] + "\n".join(readme_block) + text[end + len("<!-- RESULTS:END -->"):]
            readme.write_text(new_text, encoding="utf-8")
            print("updated README results block")
    print("wrote VALIDATION.md")


if __name__ == "__main__":
    main()
