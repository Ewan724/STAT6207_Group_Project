#!/usr/bin/env python3
"""Run reporting-only F3/F5/F6/F7 ablations in isolated output directories.

No variant is used to select the production model or configuration.
"""
import copy
import json
import shutil
import subprocess
import sys
from pathlib import Path

import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[2]
APP = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(APP))
from src.config import find_project_root, load_config

VARIANTS = [
    ("A0", False, False, "v1", "v1"),
    ("A1", True, False, "v1", "v1"),
    ("A2", True, True, "v1", "v1"),
    ("A3", True, True, "v2", "v1"),
    ("A4", True, True, "v2", "v2"),
]
INPUT_ARTIFACTS = ("documents.jsonl", "jd_extracted.jsonl", "cv_extracted.jsonl", "ground_truth.csv")


def run_stage(script_path, config_path, project_root):
    result = subprocess.run(
        [sys.executable, str(script_path), "--config", str(config_path)],
        cwd=project_root, capture_output=True, text=True,
    )
    if result.returncode:
        raise RuntimeError(f"{script_path.name} failed: {result.stderr[-2000:]}")


def main():
    base_config = load_config(APP / "config.yaml")
    project_root = Path(base_config["_project_root"])
    main_out = Path(base_config["_out_dir"])
    main_proc = main_out / "data" / "processed"
    ablation_root = main_out / "results" / "ablation"
    results = []

    for variant, alias_lookup, oov_mapping, ae_variant, weights_variant in VARIANTS:
        variant_out = ablation_root / variant
        variant_proc = variant_out / "data" / "processed"
        variant_proc.mkdir(parents=True, exist_ok=True)
        for artifact in INPUT_ARTIFACTS:
            source = main_proc / artifact
            if not source.exists():
                raise FileNotFoundError(f"Required ablation input is missing: {source}")
            shutil.copy2(source, variant_proc / artifact)

        variant_config = {key: copy.deepcopy(value) for key, value in base_config.items()
                          if not key.startswith("_")}
        variant_config["output_dir"] = variant_out.relative_to(project_root).as_posix()
        variant_config["ablation"] = {
            "alias_lookup": alias_lookup,
            "oov_mapping": oov_mapping,
            "ae_variant": ae_variant,
            "weights_variant": weights_variant,
            "models": ["M3_ae32"],
        }
        config_path = variant_out / "variant_config.yaml"
        config_path.write_text(yaml.safe_dump(variant_config, sort_keys=False), encoding="utf-8")

        run_stage(APP / "scripts" / "02_merge_keywords.py", config_path, project_root)
        run_stage(APP / "scripts" / "03_build_autoencoder.py", config_path, project_root)
        run_stage(APP / "scripts" / "04_rank_and_evaluate.py", config_path, project_root)
        metrics = pd.read_csv(variant_proc / "metrics_summary.csv")
        row = metrics.loc[metrics.model == "M3_ae32"].iloc[0]
        results.append({"variant": variant, "recall_at_10": float(row.recall_at_10),
                        "hits": int(row.hits), "mrr_at_10": float(row.mrr_at_10),
                        "hit_at_5": float(row.hit_at_5)})
        print(f"{variant}: {int(row.hits)}/{int(row.n_queries)} M3 hits")

    output_path = main_out / "results" / "tables" / "fix_ablation.csv"
    pd.DataFrame(results, columns=["variant", "recall_at_10", "hits", "mrr_at_10", "hit_at_5"]).to_csv(
        output_path, index=False)
    print(f"wrote reporting-only ablation results: {output_path}")


if __name__ == "__main__":
    main()