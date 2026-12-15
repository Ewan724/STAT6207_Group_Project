#!/usr/bin/env python3
"""Export presentation-safe figures and aggregate results to Project/Present."""

import csv
import json
from pathlib import Path
import shutil

import yaml

ROOT = Path(__file__).resolve().parents[1]
PROJECT_ROOT = ROOT.parent
PRESENT = PROJECT_ROOT / "Present"

FIGURES = [
    ("11_recall_at_10_ci.png", "baseline_recall_at_10_ci.png",
     "各基線方法在 30 個 held-out JD 上的 Recall@10 與 bootstrap 95% 信賴區間；可用來呈現不同檢索設定的整體差異。"),
    ("16_ae_vs_tfidf_ranks.png", "ae_vs_tfidf_hired_rank_by_jd.png",
     "逐 JD 比較 TF-IDF 與 AE-32 找回已聘 CV 的名次；縱軸名次越小越好，P01–P30 為匿名 JD 編號。"),
    ("17_error_taxonomy.png", "ae32_failure_taxonomy.png",
     "AE-32 未命中案例的主要錯誤類型計數，協助說明檢索失敗來源，而非模型效能總分。"),
    ("20_extraction_quality.png", "keyword_grounding_quality.png",
     "不同文件類型的抽取關鍵字 grounding rate 分布；衡量抽取詞是否能在來源文字找到，不代表排序準確率。"),
    ("21_hired_rank_histogram.png", "hired_cv_rank_distribution.png",
     "TF-IDF 與 AE-32 下已聘 CV 的名次分布；圖中依原圖設定將大於 20 的名次截去。"),
]
OPTIONAL_METHOD_FIGURES = [
    ("known_hire_ranks.png", "methods_known_hire_ranks.png",
     "v7 方法的已聘 CV 名次分布；只有 Stage15 真正完成後才會出現。"),
    ("delta_recall_at_10.png", "methods_delta_recall_at_10.png",
     "v7 primary 與 exploratory Recall@10 相對 B_ae 的差值及 paired-bootstrap 95% CI；M3 不納入檢定。"),
    ("per_fold_all_models.png", "v7_per_fold_all_models.png",
     "B_tfidf、B_ae、M1/M2/M3 所有模型在五個 outer fold 的 Recall@10 與 MRR@10；每 fold 為 24 個訓練 JD、6 個測試 JD。"),
]
RESULT_FILES = [
    ("data/processed/metrics_summary.csv", "results/baseline_metrics_summary.csv",
     "基線方法的整體指標，包括 Recall@10、MRR@10、Hit@1/5/10 與信賴區間。"),
    ("data/processed/ablation_results.csv", "results/baseline_ablation_results.csv",
     "基線消融實驗的 aggregate 結果，用於說明不同訊號或設定的影響。"),
    ("results/checks_report.json", "results/baseline_integrity_checks.json",
     "資料切分、標籤洩漏、候選池、抽取與排名完整性檢查；請以其中 passed 狀態為準。"),
    ("VALIDATION.md", "results/baseline_validation.md",
     "基線執行紀錄、資料規模、方法定義、品質檢查與目前限制。"),
    ("results/tables/tech_subset_comparison.csv", "results/baseline_tech_subset.csv",
     "技術職缺子集合比較；子集合結果應與全體 30 個 JD 的主結果分開報告。"),
]
METHOD_RESULTS = [
    ("results/methods/method_comparison.csv", "results/v7_method_comparison.csv",
     "v7 各方法 aggregate 指標；只有已生成並通過 gate 的結果才會被匯出。"),
    ("results/methods/method_comparison.md", "results/v7_method_comparison.md",
     "v7 比較報告，含 primary、exploratory、role-family 與 reliability 摘要。"),
    ("results/methods/primary_test.json", "results/v7_primary_test.json",
     "預先註冊的 M2 vs B_ae Recall@10 paired comparison 與 exact McNemar / bootstrap 結果。"),
    ("results/methods/exploratory_tests.csv", "results/v7_exploratory_tests.csv",
     "探索性比較及 Holm 校正；不可作為 confirmatory claim。"),
    ("results/methods/role_family_metrics.csv", "results/v7_role_family_metrics.csv",
     "不同 role-family 的方法 aggregate 結果，用於呈現分組差異。"),
    ("results/methods/m2_reason_coverage.csv", "results/v7_m2_reason_coverage.csv",
     "M2 shortlist pair、可讀理由、imputation、fallback、constraint downgrade 與 evidence-overlap proxy 的 aggregate 統計。"),
    ("results/methods/m2_reason_audit_result.json", "results/v7_m2_reason_audit_result.json",
     "理由人工抽查的加權支持率、JD-cluster bootstrap CI 與樣本數；未標註時明確顯示 not_audited。"),
    ("results/methods/m2_constraint_audit_result.json", "results/v7_m2_constraint_audit_result.json",
     "Constraint 人工抽查的錯誤違規數、分母與加權 agreement；未標註或不適用時保留狀態。"),
    ("results/methods/m2_stability_summary.json", "results/v7_m2_stability_summary.json",
     "M2 alternate-seed stability 的全域 Spearman correlation 與平均 top-10 overlap。"),
    ("results/methods/m3_descriptive.csv", "results/v7_m3_descriptive.csv",
     "M3 nested Siamese adapter 的 seed/fold 描述性結果；依計畫不報 p-value。"),
    ("results/methods/m3_fold_metrics.csv", "results/v7_m3_fold_metrics.csv",
     "M3 各 outer fold 的 Recall@10、MRR@10，以及相對 B_ae/M1a 的 Recall@10 差值。"),
    ("results/methods/m3_seed_variance.csv", "results/v7_m3_seed_variance.csv",
     "M3 whole-procedure seed variance；結果僅作描述，不做顯著性檢定。"),
    ("results/methods/per_fold_all_models.csv", "results/v7_per_fold_all_models.csv",
     "所有 baseline/M1/M2/M3 模型的 per-fold Recall@10、MRR@10、mean/SD 與訓練 fold label usage 說明。"),
    ("results/methods/per_fold_all_models.md", "results/v7_per_fold_all_models.md",
     "Fold 尺寸驗證、baseline/M1/M2 未使用訓練 fold labels 的方法說明。"),
    ("results/methods/method_error_analysis.md", "results/v7_method_error_analysis.md",
     "各方法 aggregate 的 fixed/broken transitions、M2 stage loss 與 M3 fold rank-change 摘要。"),
    ("results/methods/conditional_story_status.json", "results/v7_conditional_story_status.json",
        "標示 fairness、預設關閉的 location filter、M1c fusion 等敘述狀態。"),
    ("results/methods/story_tbd_source_map.json", "results/v7_story_tbd_source_map.json",
     "Story 所有待填數值對應的來源檔案與欄位。"),
    ("results/methods/invariance_check.json", "results/v7_invariance_check.json",
     "敏感欄位 counterfactual invariance 結果；Stage17 報告使用匿名候選 ID。"),
    ("results/methods/m2_run_status.json", "results/v7_m2_run_status.json",
     "M2 parse-failure rate、fallback JD 數與 judge digest 狀態。"),
]


def copy_entry(source_relative, destination_relative, description, manifest):
    source = ROOT / source_relative
    if not source.is_file():
        return False
    destination = PRESENT / destination_relative
    destination.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source, destination)
    manifest.append({"path": destination_relative.replace("\\", "/"), "source": source_relative,
                     "description": description})
    return True


def read_csv_rows(path):
    if not path.is_file():
        return []
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def main():
    manifest = []
    copied_figures = []
    PRESENT.mkdir(parents=True, exist_ok=True)
    managed_paths = {f"figures/{destination}" for _, destination, _ in FIGURES + OPTIONAL_METHOD_FIGURES}
    managed_paths.update(destination for _, destination, _ in RESULT_FILES + METHOD_RESULTS)
    previous_manifest_path = PRESENT / "manifest.json"
    if previous_manifest_path.exists():
        previous_manifest = json.loads(previous_manifest_path.read_text(encoding="utf-8"))
        for entry in previous_manifest:
            path = str(entry.get("path", "")).replace("\\", "/")
            source = ROOT / str(entry.get("source", ""))
            destination = PRESENT / path
            if path in managed_paths and not source.is_file() and destination.is_file():
                destination.unlink()
    for source_name, destination_name, description in FIGURES:
        if copy_entry(f"results/figures/{source_name}", f"figures/{destination_name}", description, manifest):
            copied_figures.append(destination_name)
    for source_name, destination_name, description in OPTIONAL_METHOD_FIGURES:
        source = ROOT / "results" / "methods" / "figures" / source_name
        if source.is_file():
            destination = PRESENT / "figures" / destination_name
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, destination)
            manifest.append({"path": f"figures/{destination_name}",
                             "source": f"results/methods/figures/{source_name}",
                             "description": description})
            copied_figures.append(destination_name)

    copied_results = []
    for source_name, destination_name, description in RESULT_FILES + METHOD_RESULTS:
        if copy_entry(source_name, destination_name, description, manifest):
            copied_results.append(destination_name)

    metrics_path = ROOT / "data" / "processed" / "metrics_summary.csv"
    metrics = {row.get("model"): row for row in read_csv_rows(metrics_path)}
    random_rows = read_csv_rows(ROOT / "data" / "processed" / "random_baseline.csv")
    random_reference = (
        sum(float(row["recall_at_10"]) for row in random_rows) / len(random_rows)
        if random_rows else 10 / 130
    )
    role_pool_rows = read_csv_rows(ROOT / "results" / "tables" / "role_family_pool_audit.csv")
    role_pool_mean = next((row for row in role_pool_rows if row.get("jd_id") == "__mean__"), {})
    within_family_reference = role_pool_mean.get("random_within_family_recall_at_10")
    checks_path = ROOT / "results" / "checks_report.json"
    checks = json.loads(checks_path.read_text(encoding="utf-8")) if checks_path.exists() else {}
    check_rows = checks.get("checks", [])
    passed_checks = sum(bool(row.get("passed")) for row in check_rows)

    methods_root = ROOT / "results" / "methods"
    methods_config = (yaml.safe_load((ROOT / "config.yaml").read_text(encoding="utf-8")) or {}).get("methods", {})
    location_filter_enabled = bool(methods_config.get("m2", {}).get("location_filter", {}).get("enabled", False))
    required_method_rankings = [
        "rankings_M1a_full.csv", "rankings_M1b_section.csv", "rankings_M1c_section_ae.csv",
        "rankings_M2_rerank.csv", "rankings_M2x_holistic.csv",
        "rankings_M3a_siamese.csv", "rankings_M3a_rand.csv", "rankings_M3b_siamese_fused.csv",
    ]
    missing_method_rankings = [name for name in required_method_rankings
                               if not (methods_root / name).is_file()]
    required_method_artifacts = [
        "method_comparison.csv", "primary_test.json", "exploratory_tests.csv",
        "m2_reason_coverage.csv", "m2_stability_summary.json", "m3_descriptive.csv",
        "m3_fold_metrics.csv", "m3_seed_variance.csv", "method_error_analysis.md",
        "invariance_check.json", "per_fold_all_models.csv",
    ]
    missing_method_artifacts = [name for name in required_method_artifacts
                                if not (methods_root / name).is_file()]
    embedding_status_path = methods_root / "embedding_cache_status.csv"
    embedding_rows = read_csv_rows(embedding_status_path)
    embedding_missing = sum(int(float(row.get("n_missing", 0) or 0)) for row in embedding_rows)
    gate_path = methods_root / "baseline_gate.json"
    baseline_gate = json.loads(gate_path.read_text(encoding="utf-8")) if gate_path.exists() else {}
    gate_status = (
        "passed" if baseline_gate.get("passed")
        else "provisional" if baseline_gate.get("provisional")
        else "failed" if baseline_gate
        else "not available"
    )
    registration_path = methods_root / "preregistration.json"
    registration = json.loads(registration_path.read_text(encoding="utf-8")) if registration_path.exists() else {}
    invariance_path = methods_root / "invariance_check.json"
    invariance = json.loads(invariance_path.read_text(encoding="utf-8")) if invariance_path.exists() else {}
    invariance_status = invariance.get("status", "not_run")
    reason_audit_path = methods_root / "m2_reason_audit_result.json"
    reason_audit = json.loads(reason_audit_path.read_text(encoding="utf-8")) if reason_audit_path.exists() else {"status": "not_audited"}
    constraint_audit_path = methods_root / "m2_constraint_audit_result.json"
    constraint_audit = json.loads(constraint_audit_path.read_text(encoding="utf-8")) if constraint_audit_path.exists() else {"status": "not_applicable"}
    methods_complete = (
        not missing_method_rankings and not missing_method_artifacts and embedding_missing == 0
        and baseline_gate.get("passed") is True and registration_path.is_file()
        and invariance_status == "pass"
    )
    methods_blocked = (
        embedding_missing > 0 or baseline_gate.get("passed") is not True
        or not registration_path.is_file()
    )
    methods_status = "complete" if methods_complete else "blocked" if methods_blocked else "incomplete"
    run_status = {
        "baseline": {
            "n_queries": int(float(metrics.get("M3_ae32", {}).get("n_queries", 0) or 0)),
            "B_ae_recall_at_10": float(metrics.get("M3_ae32", {}).get("recall_at_10", 0) or 0),
            "B_role_recall_at_10": float(metrics.get("M6_role_heuristic", {}).get("recall_at_10", 0) or 0),
            "M0_random_expected_recall_at_10": random_reference,
            "B_role_within_family_random_recall_at_10": (
                float(within_family_reference) if within_family_reference not in (None, "") else None
            ),
            "integrity_checks_passed": passed_checks,
            "integrity_checks_total": len(check_rows),
            "baseline_gate": gate_status,
        },
        "v7_methods": {
            "status": methods_status,
            "missing_rankings": missing_method_rankings,
            "missing_artifacts": missing_method_artifacts,
            "embedding_cache_missing": embedding_missing,
            "registration_status": registration.get("status", "missing"),
            "location_filter_enabled": location_filter_enabled,
            "invariance_status": invariance_status,
            "reason_audit_status": reason_audit.get("status", "not_audited"),
            "reason_audit_labelled": reason_audit.get("n_labelled", 0),
            "reason_audit_sampled": reason_audit.get("n_expected", 0),
            "constraint_audit_status": constraint_audit.get("status", "not_applicable"),
            "comparison_exists": (methods_root / "method_comparison.csv").is_file(),
        },
        "presentation_figures": copied_figures,
        "presentation_results": copied_results,
    }
    PRESENT.mkdir(parents=True, exist_ok=True)
    (PRESENT / "run_status.json").write_text(json.dumps(run_status, indent=2), encoding="utf-8")
    (PRESENT / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")

    ae = metrics.get("M3_ae32", {})
    role = metrics.get("M6_role_heuristic", {})
    lines = [
        "# 簡報素材與結果索引",
        "",
        "本資料夾只收錄 aggregate 指標、匿名化圖表與執行狀態；未匯出 CV/JD 原文、top-10 個案明細或案例圖。",
        "",
        "## 核心結果",
        "",
        f"- 評估規模：{run_status['baseline']['n_queries']} 個 held-out JD。",
        f"- B_ae（AE-32）Recall@10：{float(ae.get('recall_at_10', 0) or 0):.3f} "
        f"（{int(float(ae.get('hits', 0) or 0))}/{run_status['baseline']['n_queries']}）。",
        f"- B_role（role-family heuristic）Recall@10：{float(role.get('recall_at_10', 0) or 0):.3f} "
        f"（{int(float(role.get('hits', 0) or 0))}/{run_status['baseline']['n_queries']}）；此為基線參考方法，不應與 v7 新方法混稱。",
        f"- M0 random expected Recall@10：{random_reference:.3f}（10/130 的抽樣平均；非單次隨機結果）。",
        f"- B_role within-family random reference：{float(within_family_reference):.3f}。"
        if within_family_reference not in (None, "") else "- B_role within-family random reference：not available。",
        f"- Integrity checks：{passed_checks}/{len(check_rows)} passed。",
        f"- Baseline gate：{gate_status}。",
        f"- v7 方法執行狀態：{methods_status}；embedding cache missing={embedding_missing}；"
        f"registration={registration.get('status', 'missing')}；location filter enabled={location_filter_enabled}；"
        f"invariance={invariance_status}。",
        f"- M2 reason audit：{reason_audit.get('status', 'not_audited')}；"
        f"已標註 {reason_audit.get('n_labelled', 0)}/{reason_audit.get('n_expected', 0)} 個樣本；"
        f"reason 是否有 CV 證據支持尚未經人工核對。",
        f"- M2 location audit：{constraint_audit.get('status', 'not_applicable')}；"
        f"{ 'location filter enabled' if location_filter_enabled else 'location filter disabled'}。",
        "",
        "## 圖表",
        "",
    ]
    for filename in copied_figures:
        entry = next(item for item in manifest if item["path"] == f"figures/{filename}")
        lines.append(f"### `{filename}`")
        lines.append("")
        lines.append(entry["description"])
        lines.append("")
    lines.extend(["## 結果檔", ""])
    for filename in copied_results:
        entry = next(item for item in manifest if item["path"] == filename)
        lines.append(f"- `{filename}`：{entry['description']}")
    lines.extend([
        "",
        "## 解讀限制",
        "",
        "- 本資料集有 30 個 held-out JD；CI 反映小樣本不確定性，請同時呈現命中數與區間。",
        "- 原始基線圖沿用 M0–M6 命名；其中 M3_ae32 對應 B_ae，M6_role_heuristic 對應 B_role。這些標籤與 v7 的 M1/M2/M3 命名不同。",
        "- B_role 是 role-family heuristic，結果很高但不是語意模型；role-family 參考值需和其他方法公平性／資料限制一併說明。",
        "- 若 v7 方法尚未完成 registration、模型 cache 或 invariance check，請勿把空缺或 blocked 狀態描述成模型比較結果。",
        "- Location filter is optional and disabled by default; when enabled it only demotes explicit, evidence-verified location conflicts. Unknown status remains eligible.",
        "- 個案圖與推薦明細未匯出，避免在簡報包散佈候選人或職缺層級資訊。",
        "",
        "來源檔案、複製路徑與每項素材說明見 `manifest.json`；目前狀態見 `run_status.json`。",
        "",
    ])
    (PRESENT / "README.md").write_text("\n".join(lines), encoding="utf-8")
    print(json.dumps({"present_dir": str(PRESENT), "figures": len(copied_figures),
                      "results": len(copied_results), "v7_status": run_status["v7_methods"]["status"]}, indent=2))


if __name__ == "__main__":
    main()