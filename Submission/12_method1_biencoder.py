#!/usr/bin/env python3
"""Score Method 1 variants from cached section embeddings."""

import argparse
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.config import load_config
from src.embeddings import cache_key, collect_section_texts, load_vector_cache, model_cache_dir
from src.gate import check_baseline_gate
from src.method1 import score_queries
from src.preregistration import verify_preregistration
from src.ranking import resolve_io_roots, validate_ranking_file


def load_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def load_jsonl(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=None)
    parser.add_argument("--input-root", default=None)
    parser.add_argument("--output-root", default=None)
    parser.add_argument("--gate-root", default=None)
    parser.add_argument("--registration-root", default=None)
    parser.add_argument("--allow-provisional", action="store_true")
    parser.add_argument("--allow-unregistered", action="store_true")
    args = parser.parse_args()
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

    processed = input_root / "data" / "processed"
    output_processed = output_root / "data" / "processed"
    output_methods_data = output_processed / "methods"
    output_methods = output_root / "results" / "methods"
    output_methods.mkdir(parents=True, exist_ok=True)
    sections = load_jsonl(output_methods_data / "sections.jsonl")
    documents = load_jsonl(processed / "documents.jsonl")
    documents_by_id = {document["doc_id"]: document for document in documents}
    jd_rows = [row for row in sections if row["doc_type"] == "gt_jd"]
    candidate_rows = [
        row for row in sections
        if row["doc_type"] in ("pool_cv", "gt_cv")
        and documents_by_id[row["doc_id"]].get("split") != "excluded_duplicate_cv"
    ]
    if not jd_rows or not candidate_rows:
        raise ValueError("Stage 12 requires GT JDs and the registered candidate pool")

    environment_path = input_root / "results" / "methods" / "environment.json"
    if not environment_path.exists():
        environment_path = output_methods / "environment.json"
    environment = load_json(environment_path) if environment_path.exists() else {}
    embedding_environment = environment.get("embedding", {})
    digest = embedding_environment.get("model_digest")
    if not digest:
        raise SystemExit("Stage 12 requires a resolved embedding model digest")
    embedding_config = config["methods"]["embedding"]
    input_embedding_cache = model_cache_dir(input_root / embedding_config["cache_dir"], digest)
    output_embedding_cache = model_cache_dir(output_root / embedding_config["cache_dir"], digest)
    embedding_cache = input_embedding_cache if (input_embedding_cache / "index.csv").exists() else output_embedding_cache
    index, cached_vectors = load_vector_cache(embedding_cache)
    collected = collect_section_texts(
        output_methods_data / "sections.jsonl",
        target_doc_types=("gt_jd", "gt_cv", "pool_cv"),
        max_chars=int(embedding_config.get("max_chars", 24000)),
    )
    vector_by_text = {}
    missing = []
    for item in collected:
        key = cache_key("ollama", embedding_config["model"], digest, item["text"])
        if key not in index:
            missing.append({"doc_id": item["doc_id"], "section": item["section"], "key": key})
        else:
            vector_by_text[item["text"]] = cached_vectors[index[key]]
    if missing:
        pd.DataFrame(missing).to_csv(output_methods / "m1_embedding_cache_misses.csv", index=False)
        print(f"Stage 12 has {len(missing)} embedding cache misses.", file=sys.stderr)
        raise SystemExit(2)

    ground_truth = pd.read_csv(processed / "ground_truth.csv")
    relevant_cv_by_jd = dict(zip(ground_truth["jd_id"].astype(str), ground_truth["hired_cv_id"].astype(str)))
    baseline_rankings = pd.read_csv(processed / "rankings.csv")
    baseline_ae = baseline_rankings[baseline_rankings["model"] == "M3_ae32"]
    b_ae_scores = {
        (str(row.jd_id), str(row.cv_id)): float(row.score)
        for row in baseline_ae.itertuples(index=False)
    }
    fusion_path = input_root / "results" / "methods" / "b_ae_fusion_decision.json"
    if not fusion_path.exists():
        fusion_path = output_methods / "b_ae_fusion_decision.json"
    fusion_decision = load_json(fusion_path)
    use_b_ae = bool(fusion_decision["use_b_ae_in_m1c"])

    frames, components, fallback_counts = score_queries(
        jd_rows,
        candidate_rows,
        vector_by_text,
        config["methods"]["m1"]["weights"],
        b_ae_scores=b_ae_scores,
        use_b_ae=use_b_ae,
        relevant_cv_by_jd=relevant_cv_by_jd,
    )
    candidate_ids = [str(row["doc_id"]) for row in candidate_rows]
    jd_ids = [str(row["doc_id"]) for row in jd_rows]
    model_names = {
        "M1a_full": "rankings_M1a_full.csv",
        "M1b_section": "rankings_M1b_section.csv",
        "M1c_section_ae": "rankings_M1c_section_ae.csv",
    }
    for model_name, frame in frames.items():
        validate_ranking_file(frame, candidate_ids, jd_ids, relevant_cv_by_jd)
        frame.to_csv(output_methods / model_names[model_name], index=False)
    components.to_csv(output_methods / "m1_components.csv.gz", index=False, compression="gzip")

    candidate_type = {str(row["doc_id"]): row["doc_type"] for row in candidate_rows}
    substitution_rows = []
    for component in ("title", "requirements", "responsibilities"):
        for doc_type in ("gt_cv", "pool_cv"):
            substitution_rows.append({
                "doc_type": doc_type,
                "component": component,
                "n_substitutions": int(fallback_counts.get(doc_type, {}).get(component, 0)),
            })
    pd.DataFrame(substitution_rows).to_csv(output_methods / "m1_component_fallbacks.csv", index=False)
    status = {
        "registration_status": registration_status,
        "baseline_gate_status": "OK" if gate["passed"] else "PROVISIONAL",
        "use_b_ae_in_m1c": use_b_ae,
        "n_jds": len(jd_ids),
        "n_candidates": len(candidate_ids),
    }
    (output_methods / "m1_run_status.json").write_text(json.dumps(status, indent=2), encoding="utf-8")
    print(json.dumps(status, indent=2))


if __name__ == "__main__":
    main()