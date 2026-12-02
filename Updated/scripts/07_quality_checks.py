#!/usr/bin/env python3
"""Integrity and fairness checks, including the tie-break audit requested in feedback."""
import argparse, json, sys
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "group assignment"))
from src.config import load_config, add_common_args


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
    rcfg = json.load(open(proc / "ranking_config.json", encoding="utf-8"))

    checks = []

    def check(name, ok, detail):
        checks.append({"check": name, "passed": bool(ok), "detail": detail})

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
    check("tie_break_not_lexicographic", rcfg.get("tie_break") == "md5_hash_of_cv_id", rcfg.get("tie_break"))

    # 4. candidate pool size
    n_candidates = len(set(rankings.cv_id))
    check("candidate_pool_size", n_candidates == valid.get("unique_candidates"),
          f"{n_candidates} candidates ranked vs {valid.get('unique_candidates')} expected")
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
    from scipy import sparse
    matrix_path = proc / "document_keyword_matrix.npz"
    index_path = proc / "document_matrix_index.csv"
    if matrix_path.exists() and index_path.exists():
        X = sparse.load_npz(matrix_path)
        midx = pd.read_csv(index_path)
        jd_ext = {d["doc_id"]: d for d in
                  [json.loads(l) for l in open(proc / "jd_extracted.jsonl", encoding="utf-8")]}
        cov_rows = []
        for _, r in midx[midx.doc_type == "gt_jd"].iterrows():
            ext = jd_ext.get(r.doc_id, {})
            n_terms = sum(len(ext.get(f) or []) for f in
                          ["must_have_keywords", "nice_to_have_keywords", "tools_technologies",
                           "domain_knowledge", "key_responsibilities", "soft_skills"])
            cov_rows.append({"jd_id": r.doc_id, "n_mapped_clusters": int(X.getrow(int(r.row)).nnz),
                             "n_extracted_terms": int(n_terms)})
        cov = pd.DataFrame(cov_rows).sort_values(["n_mapped_clusters", "jd_id"])
        cov.to_csv(tables / "heldout_query_coverage.csv", index=False)
        zero = cov[cov.n_mapped_clusters == 0]
        if len(zero):
            ids = ", ".join(zero.jd_id.tolist())
            warnings.append(
                f"Held-out query representation: {len(zero)} JD(s) ({ids}) have zero exact keyword-cluster "
                f"matches after train-only canonicalisation. Their TF-IDF/SVD query vectors are all-zero, so "
                f"M1/M2 cannot rank them by content and the observed order is the hash tie-break. This is a "
                f"representation limitation, not model evidence. See results/tables/heldout_query_coverage.csv.")
        check("heldout_query_coverage_informational", True,
              f"{len(cov) - len(zero)}/{len(cov)} held-out JDs have >=1 mapped cluster"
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
    expected = 10 / n_candidates
    rand = summary[summary.model == "M0_random"]
    actual = float(rand.recall_at_10.iloc[0]) if len(rand) else None
    check("random_baseline_sane", actual is not None and 0.02 <= actual <= 0.20,
          f"empirical={actual}, expected~{expected:.3f}")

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
