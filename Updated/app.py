#!/usr/bin/env python3
"""Five-page Streamlit report for the AI CV matching baseline.

Run from the project root:
    streamlit run "group assignment/app.py"
"""
import json
from pathlib import Path

import pandas as pd
import streamlit as st

APP = Path(__file__).resolve().parent
PROC = APP / "data" / "processed"
FIGS = APP / "results" / "figures"
TABLES = APP / "results" / "tables"
MODELS = APP / "models"

st.set_page_config(page_title="AI CV Matching — Baseline", page_icon="🎯", layout="wide")


@st.cache_data(show_spinner=False)
def read_csv(path):
    p = Path(path)
    if not p.exists():
        return pd.DataFrame()
    try:
        return pd.read_csv(p)
    except pd.errors.EmptyDataError:
        return pd.DataFrame()


@st.cache_data(show_spinner=False)
def read_json(path):
    p = Path(path)
    return json.load(open(p, encoding="utf-8")) if p.exists() else {}


@st.cache_data(show_spinner=False)
def read_text(path):
    p = Path(path)
    return p.read_text(encoding="utf-8") if p.exists() else ""


def show_fig(name, caption=None):
    p = FIGS / name
    if p.exists():
        st.image(str(p), caption=caption, width="stretch")
    else:
        st.info(f"Figure not generated yet: {name}")


def page_overview():
    st.title("AI CV Matching — Baseline")
    st.caption("Local-only pipeline: anonymised JDs/CVs → LLM extraction → keyword canonicalisation → "
               "autoencoder embeddings → ranked shortlist with reasons.")

    summary = read_csv(PROC / "metrics_summary.csv")
    gt = read_csv(PROC / "ground_truth.csv")
    valid = read_json(PROC / "validation_summary.json")
    checks = read_json(APP / "results" / "checks_report.json")

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Labelled JD–CV pairs", len(gt) if len(gt) else "—")
    c2.metric("Candidate pool", valid.get("unique_candidates", "—"))
    c3.metric("Pool CVs / unlabelled JDs", f"{valid.get('pool_cvs', '—')} / {valid.get('unlabelled_jds', '—')}")
    if len(summary):
        primary = summary[summary.model == "M3_ae32"].iloc[0]
        c4.metric("AE-32 Recall@10", f"{primary.recall_at_10:.2f}",
                  help=f"{int(primary.hits)}/{int(primary.n_queries)}; 95% bootstrap CI "
                       f"[{primary.bootstrap_ci_low:.2f}, {primary.bootstrap_ci_high:.2f}]")
    else:
        c4.metric("AE-32 Recall@10", "—")

    st.markdown("""
### What this system does
Given a job description, return a ranked shortlist of anonymised CVs with a short reason for each.
The primary model is **M3: a 32-dimensional autoencoder trained on the training corpus only**, ranked by
cosine similarity. M1 (TF-IDF), M2 (SVD), M4–M6 are reported as baselines/ablations, not as the primary model.

### Feedback fixes kept in this rerun
- **IDF is fit on training documents only** (`pool_cv` + non-duplicate `unlabelled_jd`); held-out GT JDs and hired CVs never contribute to IDF.
- **Ties are broken by a deterministic MD5 hash of the CV ID**, not by lexicographic ID, so `CAND-*` IDs are not systematically ranked first.
- **Role metadata for held-out hired CVs is inferred from the CV title only**, never copied from the paired JD.
""")
    show_fig("01_system_architecture.png")
    if checks:
        st.success(f"Quality checks: {checks.get('n_passed')}/{checks.get('n_checks')} passed.")
    st.info("Honest scope: n=30 labelled pairs, one relevant CV per query, wide confidence intervals. "
            "No significance claims are made. See VALIDATION.md for deviations.")


def page_data():
    st.title("1 · Data & Validation")
    valid = read_json(PROC / "validation_summary.json")
    gt = read_csv(PROC / "ground_truth.csv")
    docs = read_csv(PROC / "document_matrix_index.csv")

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Pool CVs", valid.get("pool_cvs", "—"))
    c2.metric("GT JDs", valid.get("gt_jds", "—"))
    c3.metric("Hired CVs", valid.get("gt_cvs", "—"))
    c4.metric("Unlabelled JDs (training)",
              valid.get("unlabelled_jds", 0) - valid.get("jd_duplicates_excluded", 0),
              help=f"{valid.get('jd_duplicates_excluded', 0)} near-duplicates of GT JDs excluded")

    st.subheader("Split protocol")
    st.markdown("""
- **Training corpus:** 100 pool CVs and 50 Manatal unlabelled JDs (near-duplicates of GT JDs excluded).
- **Held-out evaluation:** 30 GT PDFs, each split at the `CV OF THE HIRED CANDIDATE` marker into one JD and the hired CV.
- **Leakage guard:** hired CVs are *not* added to the pool; they are separate eligible candidates. Keyword clusters and IDF are learned from the training corpus only.
""")
    show_fig("02_data_split.png")
    if len(docs):
        st.subheader("Document inventory")
        st.dataframe(docs.groupby(["doc_type", "split"], dropna=False).size().reset_index(name="count"),
                     width="stretch", hide_index=True)

    st.subheader(f"Ground truth ({len(gt)} pairs)")
    if len(gt):
        st.dataframe(
            gt[["jd_id", "jd_title", "role_family", "jd_location", "hired_cv_id", "hired_cv_title", "hired_cv_company"]],
            width="stretch", hide_index=True)

    with st.expander("Dedupe and alignment reports"):
        for name, label in [("dedupe_report.csv", "Hired CV vs pool CV duplicates"),
                            ("jd_dedupe_report.csv", "Unlabelled JD vs GT JD duplicates"),
                            ("cv_alignment_report.csv", "PDF ↔ Excel CV alignment")]:
            df = read_csv(PROC / name)
            st.markdown(f"**{label}** — {len(df)} rows")
            if len(df):
                st.dataframe(df.head(40), width="stretch", hide_index=True)

    q = read_csv(TABLES / "extraction_quality_summary.csv")
    if len(q):
        st.subheader("LLM extraction quality")
        st.caption("`grounded_rate` = share of extracted keywords whose tokens all appear in the source "
                   "document (precision proxy). `pool_cv_excel_skill_coverage` = share of the recruiter "
                   "Excel skill strings represented by extracted keywords (recall proxy). There are no "
                   "human keyword labels, so these are auditable proxies rather than a labelled F1.")
        st.dataframe(q, width="stretch", hide_index=True)


def page_pipeline():
    st.title("2 · Pipeline & Models")
    vec = read_json(MODELS / "vectorizer.json")
    ae = read_json(MODELS / "autoencoder_config.json")
    clusters = read_json(PROC / "cluster_metrics.json")

    st.markdown("""
| Stage | Method |
|---|---|
| Extraction | Local Ollama `qwen3.5:4b`, JSON schema validation, retry then deterministic fallback |
| Canonicalisation | Character TF-IDF → SVD → agglomerative clustering + curated alias table + confusable split rules |
| Representation | Weighted keyword counts (must-have 3.0, tools 2.0, skills 2.0, nice-to-have 1.0, …) |
| IDF | Fitted on training corpus only, then L2-normalised |
| Autoencoder | 256 → 64 → 32 → 64 → 256, ReLU, reconstruction loss (sklearn MLPRegressor) |
| Ranking | Cosine similarity in 32-d latent space; MD5-hash tie-break |
""")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Keyword clusters", ae.get("cluster_count", len(vec.get("cluster_ids", [])) or "—"))
    c2.metric("AE input dim", ae.get("input_dim", "—"))
    c3.metric("Latent dim", ae.get("latent_dim", "—"))
    c4.metric("Validation MSE", f"{ae.get('validation_mse', float('nan')):.5f}" if ae.get("validation_mse") is not None else "—")

    st.subheader("Models compared")
    st.markdown("""
- **M0 random** — uniform random shortlist; empirical sanity baseline.
- **M1 TF-IDF** — sparse keyword TF-IDF cosine (train-only IDF).
- **M2 SVD-32** — truncated SVD of TF-IDF, cosine.
- **M3 AE-32 (primary)** — 32-d autoencoder embedding, cosine. Chosen a priori by reconstruction protocol, not test recall.
- **M4 AE + metadata** — small role-family bonus (exploratory; role metadata for held-out CVs inferred independently from the CV title).
- **M5 AE + must-have** — adds must-have coverage (exploratory).
- **M6 role heuristic** — role-family match dominates (exploratory; broad titles make this an optimistic upper bound, not a deployable model).
""")
    show_fig("06_ae_architecture.png")
    show_fig("07_ae_loss_curves.png")
    show_fig("08_ae_reconstruction_error.png")
    if clusters:
        st.subheader("Keyword clustering diagnostics")
        st.json(clusters)
    show_fig("04_keyword_cluster_sizes.png")
    show_fig("05_keyword_merge_examples.png")


def page_results():
    st.title("3 · Results & Error Analysis")
    summary = read_csv(PROC / "metrics_summary.csv")
    if len(summary):
        show = summary.copy()
        show["model"] = show["model"].replace({
            "M0_random": "M0 random", "M1_tfidf": "M1 TF-IDF", "M2_svd32": "M2 SVD-32",
            "M3_ae32": "M3 AE-32 (primary)", "M4_ae_meta": "M4 AE + metadata",
            "M5_hybrid": "M5 AE + must-have", "M6_role_heuristic": "M6 role heuristic"})
        cols = ["model", "n_queries", "hits", "recall_at_10", "hit_at_1", "hit_at_5",
                "mrr_at_10", "ndcg_at_10", "bootstrap_ci_low", "bootstrap_ci_high"]
        st.dataframe(show[cols], width="stretch", hide_index=True,
                     column_config={
                         "recall_at_10": st.column_config.NumberColumn(format="%.3f"),
                         "mrr_at_10": st.column_config.NumberColumn(format="%.3f"),
                         "ndcg_at_10": st.column_config.NumberColumn(format="%.3f"),
                         "bootstrap_ci_low": st.column_config.NumberColumn(format="%.3f"),
                         "bootstrap_ci_high": st.column_config.NumberColumn(format="%.3f"),
                     })
        primary = show[show.model.str.startswith("M3")].iloc[0]
        st.info(f"Primary M3 AE-32: {int(primary.hits)}/{int(primary.n_queries)} hits, "
                f"Recall@10={primary.recall_at_10:.2f}, 95% bootstrap CI "
                f"[{primary.bootstrap_ci_low:.2f}, {primary.bootstrap_ci_high:.2f}]. "
                "With n=30 the interval is wide; differences between nearby models are not statistically established.")
        lexical = show[show.model.isin(["M1 TF-IDF", "M2 SVD-32"])]
        if len(lexical) and int(lexical.hits.max()) > int(primary.hits):
            best = lexical.sort_values("hits", ascending=False).iloc[0]
            st.warning(f"Negative result (reported, not tuned away): the pre-registered M3 AE-32 primary is "
                       f"weaker than {best.model} ({int(best.hits)}/{int(best.n_queries)} hits). M4/M6 show "
                       f"that role metadata is highly predictive, but they remain exploratory; the primary "
                       f"model was not switched after seeing held-out recall.")

    cov = read_csv(TABLES / "heldout_query_coverage.csv")
    if len(cov):
        zero = cov[cov.n_mapped_clusters == 0]
        if len(zero):
            st.warning(f"Representation limitation: {', '.join(zero.jd_id.tolist())} has zero exact "
                       f"keyword-cluster matches after train-only canonicalisation. Its TF-IDF/SVD query "
                       f"vector is all-zero, so it is ranked by the hash tie-break rather than content. "
                       f"See `VALIDATION.md`; this case is uninformative for all models.")
        with st.expander("Held-out query coverage"):
            st.dataframe(cov.sort_values("n_mapped_clusters"), width="stretch", hide_index=True)

    show_fig("11_recall_at_10_ci.png")
    show_fig("12_cumulative_recall.png")
    show_fig("13_hired_rank_distribution.png")
    show_fig("14_hired_vs_top1_score.png")
    show_fig("15_score_gap.png")

    st.subheader("Per-role breakdown")
    role = read_csv(TABLES / "per_role_metrics.csv")
    if len(role):
        st.dataframe(role, width="stretch", hide_index=True)

    tech = read_csv(TABLES / "tech_subset_comparison.csv")
    if len(tech):
        st.subheader("Tech-only subset (secondary)")
        st.caption("Role families Data & AI, Engineering, and Product as parsed from the JD header. "
                   "Same held-out pairs; the headline metric remains all 30 pairs.")
        st.dataframe(tech, width="stretch", hide_index=True)

    st.subheader("Tie-bias audit (feedback check)")
    tie = read_csv(TABLES / "tie_bias_audit.csv")
    if len(tie):
        m3 = tie[tie.model == "M3_ae32"]
        st.dataframe(m3, width="stretch", hide_index=True)
        st.caption("Positions are within the tied score group; a lexicographic ID tie-break would push CAND-* "
                   "ahead of CV-* systematically. This rerun uses MD5 hashes instead.")
    else:
        st.success("No tied scores at 6 decimal places for the audited models — tie-break cannot bias ranks.")

    st.subheader("Top-1 look-alike audit")
    audit = read_csv(TABLES / "top1_lookalike_audit.csv")
    if len(audit):
        st.dataframe(audit, width="stretch", hide_index=True)

    st.subheader("Error analysis")
    err = read_text(APP / "results" / "error_analysis.md")
    if err:
        st.markdown(err)
    else:
        st.info("Run stage 05 to generate error_analysis.md.")


def page_demo():
    st.title("4 · Shortlist Explorer")
    gt = read_csv(PROC / "ground_truth.csv")
    top10 = read_csv(PROC / "top10.csv")
    metrics = read_csv(PROC / "metrics_per_query.csv")
    if not len(gt) or not len(top10):
        st.info("Run stages 04–05 to populate the shortlist.")
        return

    c1, c2 = st.columns([2, 1])
    jd_id = c1.selectbox("Job description", gt.jd_id.tolist(),
                         format_func=lambda j: f"{j} — {gt.loc[gt.jd_id == j, 'jd_title'].iloc[0]}")
    model = c2.selectbox("Model", ["M3_ae32", "M1_tfidf", "M2_svd32", "M4_ae_meta", "M5_hybrid", "M6_role_heuristic"])
    row = gt[gt.jd_id == jd_id].iloc[0]
    hired = row.hired_cv_id
    mrow = metrics[(metrics.model == model) & (metrics.jd_id == jd_id)]
    if len(mrow):
        r = mrow.iloc[0]
        a, b, c = st.columns(3)
        a.metric("Hired CV rank", int(r["rank"]))
        b.metric("Hired CV score", f"{float(r.score):.3f}")
        c.metric("Must-have coverage", f"{float(r.must_have_coverage_hired):.0%}")
        st.caption(f"Ground truth: {hired} — {row.hired_cv_title} at {row.hired_cv_company}.")

    sub = top10[(top10.model == model) & (top10.jd_id == jd_id)].sort_values("rank")
    if len(sub):
        sub = sub.copy()
        sub["hired?"] = sub.cv_id.eq(hired).map({True: "✅", False: ""})
        st.dataframe(
            sub[["rank", "hired?", "cv_id", "cv_title", "cv_company", "role_family", "score",
                 "must_have_matches", "missing_must_haves", "reason"]],
            width="stretch", hide_index=True)
    else:
        st.info("No shortlist rows for this model/JD.")


PAGES = {
    "Overview": page_overview,
    "1 · Data & Validation": page_data,
    "2 · Pipeline & Models": page_pipeline,
    "3 · Results & Error Analysis": page_results,
    "4 · Shortlist Explorer": page_demo,
}

with st.sidebar:
    st.markdown("## 🎯 AI CV Matching")
    choice = st.radio("Page", list(PAGES), label_visibility="collapsed")
    st.divider()
    st.caption("Local Ollama only · seed 42 · train-only IDF · hash tie-break")

PAGES[choice]()
