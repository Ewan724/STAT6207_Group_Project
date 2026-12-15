#!/usr/bin/env python3
"""Generate PU-aware per-method transition and error diagnostics."""

import argparse
import json
from pathlib import Path
import sys

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.config import load_config
from src.preregistration import verify_preregistration
from src.ranking import resolve_io_roots


def load_rank(path):
    frame = pd.read_csv(path)
    if "model" not in frame:
        frame["model"] = path.stem.replace("rankings_", "")
    return frame


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=None)
    parser.add_argument("--input-root", default=None)
    parser.add_argument("--output-root", default=None)
    parser.add_argument("--registration-root", default=None)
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
    baseline_proc = input_root / "data" / "processed"
    methods_dir = output_root / "results" / "methods"
    methods_dir.mkdir(parents=True, exist_ok=True)

    ground_truth = pd.read_csv(baseline_proc / "ground_truth.csv")
    error_path = baseline_proc / "error_analysis.csv"
    error_analysis = pd.read_csv(error_path) if error_path.exists() else pd.DataFrame()
    baseline_rankings = pd.read_csv(baseline_proc / "rankings.csv")
    baseline_ae = baseline_rankings[baseline_rankings.model == "M3_ae32"].copy()
    base_hire_ranks = baseline_ae[baseline_ae.is_relevant == 1].set_index("jd_id")["rank"].to_dict()

    model_files = {
        "M1a_full": "rankings_M1a_full.csv",
        "M1b_section": "rankings_M1b_section.csv",
        "M1c_section_ae": "rankings_M1c_section_ae.csv",
        "M2_rerank": "rankings_M2_rerank.csv",
        "M2x_holistic": "rankings_M2x_holistic.csv",
        "M3a_siamese": "rankings_M3a_siamese.csv",
        "M3a_rand": "rankings_M3a_rand.csv",
        "M3b_siamese_fused": "rankings_M3b_siamese_fused.csv",
    }
    rankings = {"B_ae": baseline_ae}
    for model, filename in model_files.items():
        path = methods_dir / filename
        if path.exists():
            rankings[model] = load_rank(path)

    transition_rows = []
    for model, frame in rankings.items():
        if model == "B_ae":
            continue
        hired = frame[frame.is_relevant == 1]
        for row in hired.itertuples(index=False):
            jd_id = str(row.jd_id)
            base_rank = int(base_hire_ranks[jd_id])
            method_rank = int(row.rank)
            base_hit = base_rank <= 10
            method_hit = method_rank <= 10
            if not base_hit and method_hit:
                outcome = "fixed"
            elif base_hit and not method_hit:
                outcome = "broken"
            elif base_hit:
                outcome = "still_hit"
            else:
                outcome = "still_miss"
            if len(error_analysis):
                category_rows = error_analysis[
                    (error_analysis.model == "M3_ae32")
                    & (error_analysis.jd_id.astype(str) == jd_id)
                ]
                category = category_rows.primary_failure_category.iloc[0] if len(category_rows) else "unknown"
            else:
                category = "unknown"
            transition_rows.append({
                "model": model, "jd_id": jd_id, "baseline_rank": base_rank,
                "method_rank": method_rank, "baseline_hit": int(base_hit),
                "method_hit": int(method_hit), "transition": outcome,
                "baseline_failure_category": category,
                "fold": getattr(row, "fold", None),
            })
    transitions = pd.DataFrame(transition_rows)
    transitions.to_csv(methods_dir / "transitions.csv", index=False)

    m1_components_path = methods_dir / "m1_components.csv.gz"
    m1_view = pd.DataFrame()
    if m1_components_path.exists() and "M1a_full" in rankings:
        components = pd.read_csv(m1_components_path)
        m1_ranking = rankings["M1a_full"]
        still_misses = transitions[(transitions.model == "M1a_full") & (transitions.transition == "still_miss")]
        hires = dict(zip(ground_truth.jd_id.astype(str), ground_truth.hired_cv_id.astype(str)))
        rows = []
        for item in still_misses.itertuples(index=False):
            candidates = m1_ranking[m1_ranking.jd_id.astype(str) == item.jd_id]
            if candidates.empty:
                continue
            top1 = str(candidates.sort_values("rank").iloc[0].cv_id)
            for role, cv_id in (("known_hire", hires[item.jd_id]), ("top1", top1)):
                match = components[(components.jd_id.astype(str) == item.jd_id)
                                   & (components.cv_id.astype(str) == str(cv_id))]
                if len(match):
                    row = match.iloc[0].to_dict()
                    row["role"] = role
                    rows.append(row)
        m1_view = pd.DataFrame(rows)
        m1_view.to_csv(methods_dir / "m1_still_miss_components.csv", index=False)

    m2_view = pd.DataFrame()
    if "M2_rerank" in rankings and "M1c_section_ae" in rankings:
        hired = dict(zip(ground_truth.jd_id.astype(str), ground_truth.hired_cv_id.astype(str)))
        m1c_ranks = rankings["M1c_section_ae"].set_index(["jd_id", "cv_id"])["rank"]
        m2_ranks = rankings["M2_rerank"].set_index(["jd_id", "cv_id"])["rank"]
        rows = []
        for jd_id, cv_id in hired.items():
            if (jd_id, cv_id) not in m1c_ranks.index or (jd_id, cv_id) not in m2_ranks.index:
                continue
            stage1_rank = int(m1c_ranks.loc[(jd_id, cv_id)])
            final_rank = int(m2_ranks.loc[(jd_id, cv_id)])
            rows.append({
                "jd_id": jd_id, "known_hire_cv_id": cv_id,
                "stage1_rank": stage1_rank, "final_rank": final_rank,
                "loss_stage": "stage1" if stage1_rank > 30 else
                              ("stage2" if final_rank > 10 else "hit"),
            })
        m2_view = pd.DataFrame(rows)
        m2_view.to_csv(methods_dir / "m2_stage_loss.csv", index=False)

    m3_view = pd.DataFrame()
    if "M3a_siamese" in rankings and "M1a_full" in rankings:
        m3_ranks = rankings["M3a_siamese"][rankings["M3a_siamese"].is_relevant == 1]
        m1a_ranks = rankings["M1a_full"][rankings["M1a_full"].is_relevant == 1]
        m3_view = m3_ranks[["jd_id", "cv_id", "rank"]].rename(columns={"rank": "m3_rank"}).merge(
            m1a_ranks[["jd_id", "rank"]].rename(columns={"rank": "m1a_rank"}), on="jd_id", how="inner"
        )
        m3_view["rank_change_m3_minus_m1a"] = m3_view.m3_rank - m3_view.m1a_rank
        if "fold" in m3_ranks.columns:
            fold_map = m3_ranks.set_index("jd_id").fold.to_dict()
            m3_view["fold"] = m3_view.jd_id.map(fold_map)
        m3_view.to_csv(methods_dir / "m3_rank_change.csv", index=False)

    summary = transitions.groupby(["model", "transition"], dropna=False).size().rename("n").reset_index()
    lines = [
        "# Method Error Analysis\n\n",
        f"Registration: {registration_status}\n\n",
        "Other candidates are unlabelled; a non-hire ranked first is not labelled as wrong.\n\n",
        "## Transitions\n\n", summary.to_markdown(index=False), "\n\n",
    ]
    if len(m2_view):
        stage_loss = m2_view.groupby("loss_stage").size().rename("n").reset_index()
        lines.extend(["## M2 Stage Loss\n\n", stage_loss.to_markdown(index=False), "\n\n"])
    if len(m3_view):
        fold_stats = m3_view.groupby("fold").rank_change_m3_minus_m1a.agg(["count", "mean", "median"])
        lines.extend(["## M3 Fold Rank Changes\n\n", fold_stats.to_markdown(), "\n"])
    (methods_dir / "method_error_analysis.md").write_text("".join(lines), encoding="utf-8")
    (methods_dir / "method_error_analysis_status.json").write_text(
        json.dumps({"registration_status": registration_status}, indent=2), encoding="utf-8"
    )


if __name__ == "__main__":
    main()
