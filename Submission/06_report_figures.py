#!/usr/bin/env python3
"""Report figures and summary tables (figures 01, 02, 11-14, 21)."""
import argparse, json, sys
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.config import load_config, add_common_args

MODEL_LABELS = {
    "M0_random": "M0 random",
    "M1_tfidf": "M1 TF-IDF",
    "M2_svd32": "M2 SVD-32",
    "M3_ae32": "M3 AE-32 (primary)",
    "M4_ae_meta": "M4 AE + metadata",
    "M5_hybrid": "M5 AE + must-have",
    "M6_role_heuristic": "M6 role heuristic",
}


def box(ax, x, y, w, h, text, color="#E8F1FA", edge="#4C78A8"):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.02",
                                linewidth=1.2, edgecolor=edge, facecolor=color))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=8.5)


def architecture_figure(path, counts):
    fig, ax = plt.subplots(figsize=(13, 4.2))
    ax.set_xlim(0, 13); ax.set_ylim(0, 4); ax.axis("off")
    stages = [
        (f"Inputs\n{counts['pool']} pool CVs\n{counts['hired']} hired CVs\n{counts['jds']} JDs", 0.15, 1.6),
        ("Parse + split\nGT marker split\nPII masking", 1.95, 1.6),
        ("Local LLM extraction\nqwen3.5:4b\nJSON + schema checks", 3.75, 1.6),
        ("Canonicalise\nfuzzy cluster\n+ curated aliases", 5.55, 1.6),
        ("Represent\nweighted keyword\nTF-IDF -> AE-32", 7.35, 1.6),
        ("Rank\ncosine similarity\nhash tie-break", 9.15, 1.6),
        ("Evaluate\nRecall@10 / MRR\nCI + error analysis", 10.95, 1.6),
    ]
    for text, x, y in stages:
        box(ax, x, y, 1.65, 1.05, text)
    for i in range(len(stages) - 1):
        ax.annotate("", xy=(stages[i + 1][1] - 0.02, 2.12), xytext=(stages[i][1] + 1.67, 2.12),
                    arrowprops=dict(arrowstyle="->", color="#333333", lw=1.2))
    ax.text(6.5, 3.35, "AI CV Matching Baseline — System Architecture", ha="center", fontsize=13, weight="bold")
    ax.text(6.5, 0.75, "Train-only IDF  ·  no GT leakage  ·  deterministic seed 42  ·  local Ollama only",
            ha="center", fontsize=9, color="#555555")
    fig.tight_layout()
    fig.savefig(path, dpi=220)
    plt.close(fig)


def data_split_figure(path, docs, gt):
    counts = {
        "Pool CVs\n(train)": sum(d["doc_type"] == "pool_cv" for d in docs),
        "Unlabelled JDs\n(train)": sum(d["doc_type"] == "unlabelled_jd" and d.get("split") == "train_jd" for d in docs),
        "Excluded\nduplicate JDs": sum(d.get("split") == "excluded_duplicate_jd" for d in docs),
        "GT JDs\n(held out)": sum(d["doc_type"] == "gt_jd" for d in docs),
        "Hired CVs\n(held out)": sum(d["doc_type"] == "gt_cv" for d in docs),
    }
    colors = ["#4C78A8", "#B279A2", "#BBBBBB", "#54A24B", "#F58518"]
    fig, ax = plt.subplots(figsize=(8, 4.2))
    bars = ax.bar(list(counts), list(counts.values()), color=colors)
    for b, v in zip(bars, counts.values()):
        ax.text(b.get_x() + b.get_width() / 2, v + 1, str(v), ha="center", fontsize=10)
    ax.set_ylabel("Documents")
    ax.set_title(f"Corpus and split ({len(gt)} labelled JD–hired-CV pairs)")
    ax.set_ylim(0, max(counts.values()) * 1.18)
    fig.tight_layout()
    fig.savefig(path, dpi=220)
    plt.close(fig)


def metrics_figure(path, summary, n_candidates, n_jds):
    s = summary.copy()
    fig, ax = plt.subplots(figsize=(10, 4.6))
    labels = [MODEL_LABELS.get(m, m) for m in s["model"]]
    x = np.arange(len(s))
    vals = s["recall_at_10"].values
    lo = vals - s["bootstrap_ci_low"].values
    hi = s["bootstrap_ci_high"].values - vals
    colors = ["#B0B0B0" if m != "M3_ae32" else "#E45756" for m in s["model"]]
    bars = ax.bar(x, vals, color=colors)
    ax.errorbar(x, vals, yerr=[lo, hi], fmt="none", ecolor="#333333", capsize=4, lw=1)
    for b, v, h in zip(bars, vals, s["hits"].values):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.025, f"{h}/{int(s['n_queries'].iloc[0])}", ha="center", fontsize=8)
    ax.set_xticks(x); ax.set_xticklabels(labels, rotation=20, ha="right", fontsize=8)
    ax.set_ylabel("Recall@10 (hired CV in top 10)")
    ax.set_ylim(0, 1.05)
    ax.axhline(10 / n_candidates, color="gray", ls=":", lw=1)
    ax.text(len(s) - 0.5, 10 / n_candidates + 0.015, f"random ≈ 10/{n_candidates}", ha="right", fontsize=8, color="gray")
    ax.set_title(f"Retrieval performance with bootstrap 95% CIs (n={n_jds} JDs)")
    fig.tight_layout()
    fig.savefig(path, dpi=220)
    plt.close(fig)


def cumulative_recall_figure(path, rankings):
    fig, ax = plt.subplots(figsize=(8.5, 4.6))
    ks = list(range(1, 11))
    for model in [m for m in rankings["model"].unique() if m != "M0_random"]:
        sub = rankings[rankings.model == model]
        n = sub["jd_id"].nunique()
        rel = sub[sub.is_relevant == 1]
        curve = [(rel["rank"] <= k).sum() / n for k in ks]
        lw = 2.6 if model == "M3_ae32" else 1.2
        if model == "M3_ae32":
            ax.plot(ks, curve, marker="o", lw=lw, label=MODEL_LABELS[model], color="#E45756")
        else:
            ax.plot(ks, curve, marker=".", lw=lw, alpha=0.75, label=MODEL_LABELS.get(model, model))
    ax.set_xlabel("k (shortlist size)"); ax.set_ylabel("Recall@k")
    ax.set_xticks(ks); ax.set_ylim(0, 1.02)
    ax.grid(alpha=0.25)
    ax.legend(fontsize=7, ncol=2)
    ax.set_title("Cumulative recall by shortlist size")
    fig.tight_layout()
    fig.savefig(path, dpi=220)
    plt.close(fig)


def rank_distribution_figure(path, metrics):
    fig, ax = plt.subplots(figsize=(8, 4.4))
    data, labels = [], []
    for model, lab in [("M1_tfidf", "M1 TF-IDF"), ("M2_svd32", "M2 SVD-32"), ("M3_ae32", "M3 AE-32")]:
        vals = metrics[metrics.model == model]["rank"].clip(upper=60)
        data.append(vals.values); labels.append(lab)
    try:
        parts = ax.boxplot(data, tick_labels=labels, patch_artist=True, showfliers=True)
    except TypeError:
        parts = ax.boxplot(data, labels=labels, patch_artist=True, showfliers=True)
    for patch, c in zip(parts["boxes"], ["#72B7B2", "#F2CF5B", "#E45756"]):
        patch.set_facecolor(c); patch.set_alpha(0.7)
    ax.axhline(10, color="gray", ls="--", lw=1)
    ax.text(2.55, 11, "top-10 cut-off", fontsize=8, color="gray")
    ax.set_ylabel("Rank of hired CV (capped at 60)")
    ax.set_title("Rank distribution of the hired candidate")
    fig.tight_layout()
    fig.savefig(path, dpi=220)
    plt.close(fig)


def score_margin_figure(path, metrics):
    m = metrics[metrics.model == "M3_ae32"].copy()
    hit = m["rank"] <= 10
    fig, ax = plt.subplots(figsize=(6.2, 5))
    ax.scatter(m.loc[hit, "score"], m.loc[hit, "top1_score"], s=34, color="#54A24B", label="hit (rank ≤ 10)")
    ax.scatter(m.loc[~hit, "score"], m.loc[~hit, "top1_score"], s=34, color="#E45756", label="miss (rank > 10)")
    lo = min(m["score"].min(), m["top1_score"].min()) - 0.03
    hi = max(m["score"].max(), m["top1_score"].max()) + 0.03
    ax.plot([lo, hi], [lo, hi], ls="--", color="gray", lw=1)
    ax.set_xlabel("Hired CV score"); ax.set_ylabel("Top-1 CV score")
    ax.set_title("AE-32: hired score vs top-1 score")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=220)
    plt.close(fig)


def score_gap_figure(path, metrics):
    m = metrics[metrics.model == "M3_ae32"].copy()
    gap = m["top1_score"] - m["score"]
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.hist(gap, bins=15, color="#4C78A8", alpha=0.8)
    ax.axvline(0, color="gray", ls="--", lw=1)
    ax.set_xlabel("Top-1 score − hired score (0 means hired was ranked first)")
    ax.set_ylabel("JD count")
    ax.set_title("AE-32 score gap to the top-ranked candidate")
    fig.tight_layout()
    fig.savefig(path, dpi=220)
    plt.close(fig)


def top10_count_figure(path, rankings):
    fig, ax = plt.subplots(figsize=(7, 3.8))
    for model, color in [("M1_tfidf", "#72B7B2"), ("M3_ae32", "#E45756")]:
        sub = rankings[(rankings.model == model) & (rankings.is_relevant == 1)]
        ax.hist(sub["rank"], bins=np.arange(0.5, 21.5, 1), alpha=0.6, label=MODEL_LABELS[model], color=color)
    ax.set_xlabel("Rank of hired CV (bins, values > 20 omitted)"); ax.set_ylabel("JD count")
    ax.set_title("Where the hired CV lands (TF-IDF vs AE-32)")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=220)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser(); add_common_args(p); args = p.parse_args()
    cfg = load_config(args.config); out = Path(cfg["_out_dir"])
    proc = out / "data" / "processed"; figs = out / "results" / "figures"; tables = out / "results" / "tables"
    figs.mkdir(parents=True, exist_ok=True); tables.mkdir(parents=True, exist_ok=True)

    docs = [json.loads(l) for l in open(proc / "documents.jsonl", encoding="utf-8")]
    gt = pd.read_csv(proc / "ground_truth.csv")
    summary = pd.read_csv(proc / "metrics_summary.csv")
    metrics = pd.read_csv(proc / "metrics_per_query.csv")
    rankings = pd.read_csv(proc / "rankings.csv")
    top10 = pd.read_csv(proc / "top10.csv")

    architecture_figure(figs / "01_system_architecture.png", {
        "pool": sum(d["doc_type"] == "pool_cv" for d in docs),
        "hired": sum(d["doc_type"] == "gt_cv" for d in docs),
        "jds": sum(d["doc_type"] in ("gt_jd", "unlabelled_jd") for d in docs),
    })
    data_split_figure(figs / "02_data_split.png", docs, gt)
    metrics_figure(figs / "11_recall_at_10_ci.png", summary,
                   n_candidates=rankings.cv_id.nunique(), n_jds=gt.jd_id.nunique())
    cumulative_recall_figure(figs / "12_cumulative_recall.png", rankings)
    rank_distribution_figure(figs / "13_hired_rank_distribution.png", metrics)
    score_margin_figure(figs / "14_hired_vs_top1_score.png", metrics)
    score_gap_figure(figs / "15_score_gap.png", metrics)
    top10_count_figure(figs / "21_hired_rank_histogram.png", rankings)

    # model comparison table
    table = summary[["model", "n_queries", "hits", "recall_at_10", "hit_at_1", "hit_at_5",
                     "mrr_at_10", "ndcg_at_10", "bootstrap_ci_low", "bootstrap_ci_high"]].copy()
    table["model_label"] = table["model"].map(MODEL_LABELS).fillna(table["model"])
    table.to_csv(tables / "model_comparison.csv", index=False)
    md = table[["model_label", "hits", "n_queries", "recall_at_10", "hit_at_5",
                "mrr_at_10", "bootstrap_ci_low", "bootstrap_ci_high"]].copy()
    md.columns = ["model", "hits", "n", "recall@10", "hit@5", "mrr@10", "ci_low", "ci_high"]
    lines = ["| " + " | ".join(md.columns) + " |", "|" + "|".join(["---"] * len(md.columns)) + "|"]
    for _, r in md.iterrows():
        lines.append("| " + " | ".join(
            f"{r[c]:.3f}" if isinstance(r[c], float) else str(r[c]) for c in md.columns) + " |")
    role_pool_path=tables/"role_family_pool_audit.csv"
    if role_pool_path.exists():
        role_pool=pd.read_csv(role_pool_path)
        role_mean=role_pool[role_pool.jd_id=="__mean__"]
        m6_summary=summary[summary.model=="M6_role_heuristic"]
        if len(role_mean) and len(m6_summary):
            reference=float(role_mean.random_within_family_recall_at_10.iloc[0])
            m6_recall=float(m6_summary.recall_at_10.iloc[0])
            lines.extend([
                "",
                "## Role-family pool reference",
                "",
                "| model | Recall@10 |",
                "|---|---:|",
                f"| M6 role heuristic | {m6_recall:.3f} |",
                f"| M6_ref_random_within_family | {reference:.3f} |",
            ])
            if abs(m6_recall-reference)<=0.10:
                lines.extend(["", "M6 mainly reflects candidate-pool role-family composition: its Recall@10 is within 0.10 of random ranking among same-family candidates."])
            else:
                lines.extend(["", f"M6 is {abs(m6_recall-reference):.3f} away from the within-family random reference; the pool-composition baseline does not by itself explain its full result."])
    (tables / "model_comparison.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    # secondary tech-focused subset (brief scopes the project to tech roles)
    techp = proc / "metrics_tech_subset.csv"
    if techp.exists():
        tech = pd.read_csv(techp)
        tech["model_label"] = tech["model"].map(MODEL_LABELS).fillna(tech["model"])
        tech.to_csv(tables / "tech_subset_comparison.csv", index=False)
        tlines = ["| model | hits | n | recall@10 | hit@5 | mrr@10 | ci_low | ci_high |",
                  "|---|---|---|---|---|---|---|---|"]
        for _, r in tech.iterrows():
            tlines.append(f"| {r.model_label} | {int(r.hits)} | {int(r.n_queries)} | "
                          f"{r.recall_at_10:.3f} | {r.hit_at_5:.3f} | {r.mrr_at_10:.3f} | "
                          f"{r.bootstrap_ci_low:.3f} | {r.bootstrap_ci_high:.3f} |")
        (tables / "tech_subset_comparison.md").write_text("\n".join(tlines) + "\n", encoding="utf-8")

    # per-role breakdown for primary + TF-IDF
    role_rows = []
    for model in ["M1_tfidf", "M3_ae32"]:
        sub = metrics[metrics.model == model]
        for role, g in sub.groupby("role_family"):
            role_rows.append({"model": model, "role_family": role, "n": len(g),
                              "recall_at_10": float(g["hit_at_10"].mean()),
                              "mrr_at_10": float(g["reciprocal_rank"].mean())})
    pd.DataFrame(role_rows).to_csv(tables / "per_role_metrics.csv", index=False)

    # look-alike audit: top-1 vs hired
    audit = []
    for _, r in metrics[metrics.model == "M3_ae32"].iterrows():
        gt_row = gt[gt.jd_id == r.jd_id].iloc[0]
        t1 = top10[(top10.model == "M3_ae32") & (top10.jd_id == r.jd_id) & (top10["rank"] == 1)].iloc[0]
        audit.append({
            "jd_id": r.jd_id, "jd_title": gt_row.jd_title, "role_family": r.role_family,
            "hired_cv_id": r.hired_cv_id, "hired_rank": int(r["rank"]),
            "hired_score": round(float(r["score"]), 4), "top1_cv_id": r.top1_cv_id,
            "top1_score": round(float(r.top1_score), 4),
            "top1_role_family": t1.role_family,
            "same_role": bool(t1.role_family == r.role_family),
            "must_have_coverage_hired": round(float(r.must_have_coverage_hired), 3),
            "outcome": "hit@10" if r["rank"] <= 10 else "miss@10",
        })
    pd.DataFrame(audit).to_csv(tables / "top1_lookalike_audit.csv", index=False)

    print("wrote report figures and tables")


if __name__ == "__main__":
    main()
