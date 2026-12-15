#!/usr/bin/env python3
"""Build, neutralise, and audit the text sections consumed by methods M1/M2."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
import sys
sys.path.insert(0, str(ROOT))
from src.config import load_config
from src.sections import build_document_sections


def read_jsonl(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def write_jsonl(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")


def nonempty(value):
    if isinstance(value, list):
        return any(str(item).strip() for item in value)
    return bool(str(value or "").strip())


def build_coverage(sections):
    rows = []
    for doc_type in sorted({row["doc_type"] for row in sections}):
        subset = [row for row in sections if row["doc_type"] == doc_type]
        section_names = sorted({key for row in subset for key in row["sections"]})
        record = {"doc_type": doc_type, "n_docs": len(subset)}
        for name in section_names:
            record[f"{name}_share_nonempty"] = sum(
                nonempty(row["sections"].get(name)) for row in subset
            ) / len(subset)
        record["mean_experience_entries"] = float(np.mean([
            len(row["sections"].get("experience_entries", [])) for row in subset
        ])) if subset else 0.0
        record["mean_requirement_items"] = float(np.mean([
            len(row["sections"].get("requirement_items", [])) for row in subset
        ])) if subset else 0.0
        sources = pd.Series([row.get("experience_source") or "none" for row in subset]).value_counts(normalize=True)
        for source, share in sources.items():
            record[f"experience_source_{source}_share"] = float(share)
        rows.append(record)
    return pd.DataFrame(rows).fillna(0.0)


def build_coverage_gate(sections, methods_config):
    config = methods_config["sections"]["coverage_gate"]
    cv_types = ("gt_cv", "pool_cv")
    jd_types = ("gt_jd", "unlabelled_jd")
    rows = []

    def add(metric, group, value, threshold, passed):
        rows.append({"metric": metric, "group": group, "value": float(value),
                     "threshold": float(threshold), "passed": bool(passed)})

    by_type = {doc_type: [row for row in sections if row["doc_type"] == doc_type]
               for doc_type in set(cv_types + jd_types)}
    section_keys = ("headline", "skills", "experience_entries", "full")
    for section_name in section_keys:
        shares = {}
        for doc_type in cv_types:
            documents = by_type[doc_type]
            shares[doc_type] = sum(nonempty(row["sections"].get(section_name)) for row in documents) / len(documents) if documents else 0.0
        gap = abs(shares["gt_cv"] - shares["pool_cv"])
        add(f"{section_name}_gt_pool_gap", "all_cvs", gap, config["max_gt_pool_gap"], gap <= config["max_gt_pool_gap"])

    for doc_type in cv_types:
        documents = by_type[doc_type]
        no_experience = sum(row.get("experience_source") == "none" for row in documents) / len(documents) if documents else 1.0
        fallback = sum(str(row.get("experience_source", "")).startswith("fallback_") for row in documents) / len(documents) if documents else 1.0
        add("experience_source_none_share", doc_type, no_experience, config["max_experience_none_share"], no_experience <= config["max_experience_none_share"])
        add("experience_source_fallback_share", doc_type, fallback, config["max_experience_fallback_share"], fallback <= config["max_experience_fallback_share"])
        documents_count = len(documents)
        for section_name, threshold in config["cv_min_share"].items():
            if section_name == "experience_entries":
                share = sum(bool(row["sections"].get(section_name)) for row in documents) / documents_count if documents_count else 0.0
            else:
                share = sum(nonempty(row["sections"].get(section_name)) for row in documents) / documents_count if documents_count else 0.0
            add(f"{section_name}_absolute_coverage", doc_type, share, threshold, share >= threshold)

    all_jds = [row for doc_type in jd_types for row in by_type[doc_type]]
    for section_name, threshold in config["jd_min_share"].items():
        if section_name == "requirements_or_items":
            share = sum(nonempty(row["sections"].get("requirements")) or
                        nonempty(row["sections"].get("requirement_items")) for row in all_jds) / len(all_jds) if all_jds else 0.0
        else:
            share = sum(nonempty(row["sections"].get(section_name)) for row in all_jds) / len(all_jds) if all_jds else 0.0
        add(f"{section_name}_absolute_coverage", "all_jds", share, threshold, share >= threshold)
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=None)
    parser.add_argument("--input-root", default=None)
    parser.add_argument("--output-root", default=None)
    parser.add_argument("--accept-coverage", default=None,
                        help="accept a failed coverage gate with a written reason")
    args = parser.parse_args()
    config = load_config(args.config)
    input_root = Path(args.input_root or config["_out_dir"]).resolve()
    output_root = Path(args.output_root or config["_out_dir"]).resolve()
    processed = input_root / "data" / "processed"
    methods_config = config["methods"]
    documents = read_jsonl(processed / "documents.jsonl")
    cv_extractions = {row["doc_id"]: row for row in read_jsonl(processed / "cv_extracted.jsonl")}
    jd_extractions = {row["doc_id"]: row for row in read_jsonl(processed / "jd_extracted.jsonl")}
    document_ids = [str(row["doc_id"]) for row in documents]
    source_names = []
    for row in documents:
        source_path = str(row.get("source_path", "")).replace("\\", "/")
        if source_path:
            name = source_path.rsplit("/", 1)[-1]
            source_names.extend([name, name.rsplit(".", 1)[0]])

    rewrite_log = []
    numeric_log = []
    section_rows = []
    for document in documents:
        is_jd = document["doc_type"] in ("gt_jd", "unlabelled_jd")
        extraction = (jd_extractions if is_jd else cv_extractions).get(document["doc_id"], {})
        section_rows.append(build_document_sections(
            document, extraction, methods_config, document_ids, source_names,
            rewrite_log, numeric_log,
        ))

    methods_data = output_root / "data" / "processed" / "methods"
    methods_results = output_root / "results" / "methods"
    methods_data.mkdir(parents=True, exist_ok=True)
    methods_results.mkdir(parents=True, exist_ok=True)
    sections_path = methods_data / "sections.jsonl"
    write_jsonl(sections_path, section_rows)

    candidates = sorted(
        row["doc_id"] for row in documents
        if row["doc_type"] in ("pool_cv", "gt_cv") and row.get("split") != "excluded_duplicate_cv"
    )
    shuffled_candidates = candidates.copy()
    np.random.default_rng(42).shuffle(shuffled_candidates)
    anon_map = {doc_id: f"C{index:03d}" for index, doc_id in enumerate(shuffled_candidates, 1)}
    anon_path = methods_data / "anon_map.json"
    anon_bytes = (json.dumps(anon_map, ensure_ascii=False, indent=2, sort_keys=True) + "\n").encode("utf-8")
    if anon_path.exists() and anon_path.read_bytes() != anon_bytes:
        raise ValueError("Existing anon_map.json differs from deterministic stage-10 mapping")
    anon_path.write_bytes(anon_bytes)
    pd.DataFrame([{"cv_id": doc_id, "anon_id": anon_map[doc_id]} for doc_id in candidates]).to_csv(
        methods_data / "candidate_pool_ids.csv", index=False
    )

    coverage = build_coverage(section_rows)
    coverage.to_csv(methods_results / "section_coverage.csv", index=False)
    coverage_gate = build_coverage_gate(section_rows, methods_config)
    coverage_gate.to_csv(methods_results / "section_coverage_gate.csv", index=False)

    rewrite_columns = ["doc_id", "doc_type", "section", "original_text", "action", "replacement"]
    numeric_columns = ["doc_id", "doc_type", "section", "span"]
    pd.DataFrame(rewrite_log, columns=rewrite_columns).to_csv(
        methods_results / "sensitive_rewrites.csv", index=False
    )
    pd.DataFrame(numeric_log, columns=numeric_columns).to_csv(
        methods_results / "mask_kept_numeric_spans.csv", index=False
    )

    failures = coverage_gate[~coverage_gate["passed"]]
    if len(failures) and args.accept_coverage:
        (methods_results / "section_coverage_acceptance.json").write_text(
            json.dumps({"reason": args.accept_coverage, "failed_checks": failures.to_dict("records")}, indent=2),
            encoding="utf-8",
        )
    print(json.dumps({
        "documents": len(section_rows),
        "candidates": len(candidates),
        "section_rows": len(coverage),
        "coverage_checks": len(coverage_gate),
        "coverage_failures": failures.to_dict("records"),
        "coverage_accepted": bool(args.accept_coverage),
    }, indent=2))
    if len(failures) and not args.accept_coverage:
        raise SystemExit(2)


if __name__ == "__main__":
    main()