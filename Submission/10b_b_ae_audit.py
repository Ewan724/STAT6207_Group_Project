#!/usr/bin/env python3
"""Audit whether the fixed baseline AE contains protected-attribute features."""

import argparse
import json
import pickle
from pathlib import Path
import sys

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.config import load_config
from src.keywords import field_keywords, map_keyword, train_mask
from src.sensitive import sensitive_pattern_matches


def read_jsonl(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def run_audit(input_root, config):
    input_root = Path(input_root)
    processed = input_root / "data" / "processed"
    methods = config["methods"]
    docs = read_jsonl(processed / "documents.jsonl")
    docs_by_id = {row["doc_id"]: row for row in docs}
    matrix_index = pd.read_csv(processed / "document_matrix_index.csv")
    matrix_doc_ids = matrix_index["doc_id"].astype(str).tolist()
    fit_ids = {
        doc_id for doc_id, is_fit in zip(matrix_doc_ids, train_mask(matrix_doc_ids, docs_by_id))
        if is_fit
    }
    extraction_jd = {row["doc_id"]: row for row in read_jsonl(processed / "jd_extracted.jsonl")}
    extraction_cv = {row["doc_id"]: row for row in read_jsonl(processed / "cv_extracted.jsonl")}
    keyword_to_cluster_raw = json.loads((processed / "keyword_to_cluster.json").read_text(encoding="utf-8"))
    keyword_to_cluster = {str(key): int(value) for key, value in keyword_to_cluster_raw.items()}
    clusters = pd.read_csv(processed / "keyword_clusters.csv")
    cluster_labels = dict(zip(clusters["cluster_id"].astype(int), clusters["canonical_label"].astype(str)))

    with (input_root / "models" / "keyword_mapper.pkl").open("rb") as stream:
        mapper = pickle.load(stream)
    threshold = float(mapper.get("threshold", config.get("keywords", {}).get("oov_threshold", 0.60)))
    ablation = config.get("ablation", {})
    weights = (config.get("weights_v1", {}) if ablation.get("weights_variant", "v2") == "v1"
               else config.get("weights", {}))
    alias_lookup = bool(ablation.get("alias_lookup", True))
    oov_mapping = bool(ablation.get("oov_mapping", True))

    keyword_rows = []
    for doc_id in matrix_doc_ids:
        document = docs_by_id[doc_id]
        is_jd = document["doc_type"] in ("gt_jd", "unlabelled_jd")
        extraction = (extraction_jd if is_jd else extraction_cv).get(doc_id, {})
        field_weights = weights.get("jd" if is_jd else "cv", {})
        for field, weight in field_weights.items():
            if float(weight) == 0.0:
                continue
            for keyword in field_keywords(extraction, field):
                if isinstance(keyword, dict):
                    continue
                term = str(keyword or "").strip()
                if not term or len(term.split()) > 6:
                    continue
                matches = sensitive_pattern_matches(term, methods)
                if not matches:
                    continue
                cluster_id, mapping_type, similarity = map_keyword(
                    term, keyword_to_cluster, mapper, threshold,
                    alias_lookup=alias_lookup, oov_mapping=oov_mapping,
                )
                keyword_rows.append({
                    "doc_id": doc_id,
                    "doc_type": document["doc_type"],
                    "is_ae_fit_row": doc_id in fit_ids,
                    "field": field,
                    "keyword": term,
                    "matched_patterns": ";".join(sorted({item["pattern_group"] for item in matches})),
                    "mapping_type": mapping_type,
                    "mapped_cluster": int(cluster_id) if cluster_id is not None else None,
                    "cluster_label": cluster_labels.get(int(cluster_id)) if cluster_id is not None else None,
                    "mapping_similarity": float(similarity),
                })

    cluster_rows = []
    for row in clusters.itertuples(index=False):
        cluster_id = int(row.cluster_id)
        label = str(row.canonical_label)
        member_values = [member.strip() for member in str(row.members).split(" | ") if member.strip()]
        for term in [label, *member_values]:
            matches = sensitive_pattern_matches(term, methods)
            if matches:
                cluster_rows.append({
                    "cluster_id": cluster_id,
                    "canonical_label": label,
                    "matching_term": term,
                    "matched_patterns": ";".join(sorted({item["pattern_group"] for item in matches})),
                })

    sensitive_mapped = any(row["mapped_cluster"] is not None for row in keyword_rows)
    cluster_label_or_member_match = bool(cluster_rows)
    use_b_ae = not (sensitive_mapped or cluster_label_or_member_match)
    decision = {
        "use_b_ae_in_m1c": use_b_ae,
        "sensitive_keyword_rows": len(keyword_rows),
        "sensitive_mapped_keyword_rows": sum(row["mapped_cluster"] is not None for row in keyword_rows),
        "sensitive_cluster_label_or_member_rows": len(cluster_rows),
        "ae_fit_rows": len(fit_ids),
        "matrix_documents": len(matrix_doc_ids),
        "reason": "no mapped sensitive feature found" if use_b_ae else
                  "mapped sensitive feature found in keyword or cluster data",
    }
    return keyword_rows, cluster_rows, decision


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=None)
    parser.add_argument("--input-root", default=None)
    parser.add_argument("--output-root", default=None)
    args = parser.parse_args()
    config = load_config(args.config)
    input_root = Path(args.input_root or config["_out_dir"]).resolve()
    output_root = Path(args.output_root or config["_out_dir"]).resolve()
    keyword_rows, cluster_rows, decision = run_audit(input_root, config)
    results_dir = output_root / "results" / "methods"
    results_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(keyword_rows, columns=[
        "doc_id", "doc_type", "is_ae_fit_row", "field", "keyword", "matched_patterns",
        "mapping_type", "mapped_cluster", "cluster_label", "mapping_similarity",
    ]).to_csv(results_dir / "b_ae_sensitive_audit.csv", index=False)
    pd.DataFrame(cluster_rows, columns=[
        "cluster_id", "canonical_label", "matching_term", "matched_patterns",
    ]).to_csv(results_dir / "b_ae_sensitive_clusters.csv", index=False)
    (results_dir / "b_ae_fusion_decision.json").write_text(
        json.dumps(decision, indent=2), encoding="utf-8"
    )
    print(json.dumps(decision, indent=2))


if __name__ == "__main__":
    main()