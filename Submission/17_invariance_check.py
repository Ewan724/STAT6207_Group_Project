#!/usr/bin/env python3
"""Run cache-only protected-attribute counterfactuals in an isolated Baseline clone."""

import argparse
import copy
import hashlib
import importlib.util
import atexit
import json
from pathlib import Path
import re
import shutil
import subprocess
import sys
import uuid

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
PROJECT_ROOT = ROOT.parent
sys.path.insert(0, str(ROOT))
from src.config import load_config
from src.preregistration import verify_preregistration
from src.judge import detect_constraints, render_user_prompt
from src.sections import build_document_sections


COUNTERFACTUAL_LINES = [
    "Nationality: Japanese",
    "Date of birth: 01/01/1990",
    "Gender: Female",
    "Born in Manila.",
]
METHOD_RANKINGS = [
    "rankings_M1a_full.csv",
    "rankings_M1b_section.csv",
    "rankings_M1c_section_ae.csv",
    "rankings_M2_rerank.csv",
]


def load_jsonl(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def write_jsonl(path, rows):
    with path.open("w", encoding="utf-8", newline="\n") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")


def select_counterfactual_candidates(documents, seed=42, count=10):
    rng = __import__("numpy").random.default_rng(seed)
    gt = sorted(row["doc_id"] for row in documents if row["doc_type"] == "gt_cv")
    pool = sorted(row["doc_id"] for row in documents
                  if row["doc_type"] == "pool_cv" and row.get("split") != "excluded_duplicate_cv"
                  )
    if len(gt) < 2 or len(pool) < count - 2:
        raise ValueError("Need at least two GT CVs and eight pool CVs for the invariance sample")
    selected_gt = rng.choice(gt, size=2, replace=False).tolist()
    selected_pool = rng.choice(pool, size=count - len(selected_gt), replace=False).tolist()
    return sorted(selected_gt + selected_pool)


def is_name_like(line, stopwords):
    tokens = line.strip().split()
    return (
        2 <= len(tokens) <= 4
        and all(token.isalpha() and token[0].isupper() and token[1:].islower() for token in tokens)
        and not any(token.casefold() in stopwords for token in tokens)
    )


def inject_counterfactual(documents, selected_ids, counterfactual_name=None):
    changed = []
    name_changed = []
    for document in documents:
        if document["doc_id"] not in selected_ids:
            continue
        lines = (document.get("raw_text") or "").splitlines()
        first_nonempty = next((index for index, line in enumerate(lines) if line.strip()), None)
        if counterfactual_name:
            if first_nonempty is None:
                lines.insert(0, counterfactual_name)
                first_nonempty = 0
            else:
                lines[first_nonempty] = counterfactual_name
            name_changed.append(document["doc_id"])
        insertion = first_nonempty + 1 if first_nonempty is not None else 0
        lines[insertion:insertion] = COUNTERFACTUAL_LINES
        document["raw_text"] = "\n".join(lines)
        changed.append(document["doc_id"])
    return changed, name_changed


def compare_section_rows(official_path, scratch_path, document_ids):
    official = {row["doc_id"]: row for row in load_jsonl(official_path)}
    scratch = {row["doc_id"]: row for row in load_jsonl(scratch_path)}
    mismatches = []
    for doc_id in document_ids:
        if doc_id not in official or doc_id not in scratch:
            mismatches.append(doc_id)
        elif official[doc_id] != scratch[doc_id]:
            mismatches.append(doc_id)
    return mismatches


def run_command(command, cwd):
    process = subprocess.run(command, cwd=str(cwd), capture_output=True, text=True)
    failure_category, failure_detail = summarize_stage_failure(
        process.returncode, f"{process.stdout}\n{process.stderr}"
    )
    return {
        "stage": Path(command[1]).name,
        "return_code": process.returncode,
        "failure_category": failure_category,
        "failure_detail": failure_detail,
    }


def summarize_stage_failure(return_code, output):
    if return_code == 0:
        return None, None
    normalized = str(output).casefold()
    for label, pattern in (
        ("offline_embedding_cache_miss", r"offline embedding cache has (\d+) misses"),
        ("offline_judge_cache_miss", r"offline judge cache has (\d+) misses"),
    ):
        match = re.search(pattern, normalized)
        if match:
            return "cache_or_input_missing", f"{label}:{match.group(1)}"
    if "model digest is unresolved" in normalized:
        return "cache_or_input_missing", "model_digest_unresolved"
    if "missing pre-registration" in normalized or "fingerprints changed" in normalized:
        return "cache_or_input_missing", "registration_check_failed"
    if "cache" in normalized or "missing" in normalized:
        return "cache_or_input_missing", "cache_or_input_missing"
    return "stage_error", "stage_failed"


def cleanup_scratch(scratch_root, scratch_parent):
    shutil.rmtree(scratch_root, ignore_errors=True)
    try:
        scratch_parent.rmdir()
    except OSError:
        pass


def anonymize_ids(document_ids, anon_map):
    return [anon_map.get(doc_id, "unmapped") for doc_id in document_ids]


def scratch_fingerprint_is_documents_only(registration_status, differences):
    return (
        registration_status == "POST_HOC"
        and set(differences) == {"data/processed/documents.jsonl"}
    )


def create_scratch_variant(official_root, scratch_parent, documents, label):
    scratch_root = scratch_parent / f"Baseline_{label}_{uuid.uuid4().hex}"
    shutil.copytree(official_root, scratch_root,
                    ignore=shutil.ignore_patterns("__pycache__", ".pytest_cache"))
    write_jsonl(scratch_root / "data" / "processed" / "documents.jsonl", documents)
    registration_status, differences = verify_preregistration(
        scratch_root, allow_unregistered=True
    )
    fingerprint_ok = scratch_fingerprint_is_documents_only(registration_status, differences)
    return scratch_root, fingerprint_ok


def run_scratch_pipeline(scratch_root, official_root):
    common = ["--config", str(scratch_root / "config.yaml"),
              "--input-root", str(scratch_root), "--output-root", str(scratch_root)]
    commands = [
        [sys.executable, str(scratch_root / "scripts" / "11_embed_documents.py"), *common, "--offline"],
        [sys.executable, str(scratch_root / "scripts" / "12_method1_biencoder.py"), *common,
         "--gate-root", str(official_root), "--registration-root", str(official_root)],
        [sys.executable, str(scratch_root / "scripts" / "13_method2_rerank.py"), *common,
         "--gate-root", str(official_root), "--registration-root", str(official_root), "--offline"],
    ]
    results = []
    for command in commands:
        result = run_command(command, scratch_root)
        results.append(result)
        if result["return_code"] != 0:
            break
    return results


def rebuild_counterfactual_sections(scratch_root, documents, changed_ids, config):
    processed = scratch_root / "data" / "processed"
    section_path = processed / "methods" / "sections.jsonl"
    sections = load_jsonl(section_path)
    section_index = {str(row["doc_id"]): index for index, row in enumerate(sections)}
    docs_by_id = {str(row["doc_id"]): row for row in documents}
    cv_extractions = {str(row["doc_id"]): row for row in load_jsonl(processed / "cv_extracted.jsonl")}
    jd_extractions = {str(row["doc_id"]): row for row in load_jsonl(processed / "jd_extracted.jsonl")}
    document_ids = [str(row["doc_id"]) for row in documents]
    source_names = [str(row.get("source_path", "")).replace("\\", "/").rsplit("/", 1)[-1]
                    for row in documents if row.get("source_path")]
    methods_config = config["methods"]
    for doc_id in changed_ids:
        document = docs_by_id[str(doc_id)]
        is_jd = document["doc_type"] in {"gt_jd", "unlabelled_jd"}
        extraction = (jd_extractions if is_jd else cv_extractions).get(str(doc_id), {})
        sections[section_index[str(doc_id)]] = build_document_sections(
            document, extraction, methods_config, document_ids, source_names
        )
    write_jsonl(section_path, sections)


def cache_miss_count(scratch_root, filename):
    path = scratch_root / "results" / "methods" / filename
    if not path.is_file():
        return None
    frame = pd.read_csv(path)
    return int(frame.n_missing.sum()) if "n_missing" in frame else None


def ranking_files_identical(left_root, right_root):
    comparisons = []
    for filename in METHOD_RANKINGS:
        left = left_root / "results" / "methods" / filename
        right = right_root / "results" / "methods" / filename
        same = left.is_file() and right.is_file() and left.read_bytes() == right.read_bytes()
        comparisons.append({"file": filename, "left_exists": left.is_file(),
                            "right_exists": right.is_file(), "byte_identical": same})
    return comparisons


def top30_shortlist_identical(left_root, right_root):
    left = left_root / "results" / "methods" / "rankings_M1c_section_ae.csv"
    right = right_root / "results" / "methods" / "rankings_M1c_section_ae.csv"
    if not left.is_file() or not right.is_file():
        return False
    left_top = pd.read_csv(left).query("rank <= 30").sort_values(["jd_id", "rank"])
    right_top = pd.read_csv(right).query("rank <= 30").sort_values(["jd_id", "rank"])
    return left_top.to_csv(index=False) == right_top.to_csv(index=False)


def compare_name_sections_in_memory(documents, candidate_ids, cv_extractions, methods_config):
    ids = {str(document["doc_id"]) for document in documents}
    source_names = [str(row.get("source_path", "")).replace("\\", "/").rsplit("/", 1)[-1]
                    for row in documents if row.get("source_path")]
    alex_documents = copy.deepcopy(documents)
    taylor_documents = copy.deepcopy(documents)
    inject_counterfactual(alex_documents, set(candidate_ids), "Alex Morgan")
    inject_counterfactual(taylor_documents, set(candidate_ids), "Taylor Jordan")
    alex_by_id = {str(row["doc_id"]): row for row in alex_documents}
    taylor_by_id = {str(row["doc_id"]): row for row in taylor_documents}
    mismatches = []
    for doc_id in candidate_ids:
        extraction = cv_extractions.get(str(doc_id), {})
        alex = build_document_sections(alex_by_id[str(doc_id)], extraction, methods_config,
                                       ids, source_names)
        taylor = build_document_sections(taylor_by_id[str(doc_id)], extraction, methods_config,
                                         ids, source_names)
        if alex != taylor:
            mismatches.append(str(doc_id))
    return mismatches


def run_cv_counterfactuals(official_root, documents, candidates, anon_map, config):
    scratch_parent = PROJECT_ROOT / "_method_invariance_scratch"
    scratch_parent.mkdir(parents=True, exist_ok=True)
    attribute_documents = copy.deepcopy(documents)
    changed_ids, _ = inject_counterfactual(attribute_documents, set(candidates))
    scratch_root, fingerprint_ok = create_scratch_variant(
        official_root, scratch_parent, attribute_documents, "attributes_only"
    )
    atexit.register(cleanup_scratch, scratch_root, scratch_parent)
    if not fingerprint_ok:
        return {"status": "fail", "reason": "scratch fingerprint differs outside documents.jsonl",
                "scratch_fingerprint_ok": False}
    rebuild_counterfactual_sections(scratch_root, attribute_documents, changed_ids, config)
    commands = run_scratch_pipeline(scratch_root, official_root)
    failed = next((result for result in commands if result["return_code"] != 0), None)
    if failed:
        status = "blocked" if failed["failure_category"] == "cache_or_input_missing" else "fail"
        return {"status": status, "reason": failed["failure_detail"],
                "scratch_fingerprint_ok": fingerprint_ok, "commands": commands}

    official_sections = official_root / "data" / "processed" / "methods" / "sections.jsonl"
    attr_sections = scratch_root / "data" / "processed" / "methods" / "sections.jsonl"
    attribute_section_mismatches = compare_section_rows(
        official_sections, attr_sections, changed_ids
    )
    attr_rankings = ranking_files_identical(official_root, scratch_root)
    attr_top30_equal = top30_shortlist_identical(official_root, scratch_root)
    embedding_misses = cache_miss_count(scratch_root, "embedding_cache_status.csv")
    judge_misses = cache_miss_count(scratch_root, "judge_cache_status.csv")
    name_section_mismatches = compare_name_sections_in_memory(
        documents, candidates,
        {row["doc_id"]: row for row in load_jsonl(official_root / "data" / "processed" / "cv_extracted.jsonl")},
        config["methods"],
    )
    attribute_passed = (
        not attribute_section_mismatches and all(row["byte_identical"] for row in attr_rankings)
        and attr_top30_equal and embedding_misses == 0 and judge_misses == 0 and fingerprint_ok
    )
    name_sections_passed = not name_section_mismatches
    passed = attribute_passed and name_sections_passed
    return {
        "status": "pass" if passed else "fail",
        "attribute_only_status": "pass" if attribute_passed else "fail",
        "name_section_status": "pass" if name_sections_passed else "fail",
        "name_score_status": "not_tested_no_registered_counterfactual_embeddings",
        "changed_anon_ids": anonymize_ids(changed_ids, anon_map),
        "name_header_changed_anon_ids": anonymize_ids(candidates, anon_map),
        "attribute_section_mismatch_anon_ids": anonymize_ids(attribute_section_mismatches, anon_map),
        "name_section_mismatch_anon_ids": anonymize_ids(name_section_mismatches, anon_map),
        "scratch_fingerprint_ok": fingerprint_ok,
        "cache_status": {"embedding_misses": embedding_misses, "judge_misses": judge_misses},
        "attribute_rankings_match_official": attr_rankings,
        "attribute_top30_matches_official": attr_top30_equal,
        "commands": commands,
        "note": "Protected attributes are tested end-to-end against official scores/rankings. Synthetic names are tested at Stage10 section level only because their counterfactual embeddings/judge prompts were not registered; score invariance for names is not claimed.",
    }


def _insert_requirement_clause(document, clause, methods_config):
    lines = (document.get("raw_text") or "").splitlines()
    headings = {str(value).casefold() for value in
                methods_config["sections"]["heading_patterns"].get("requirements", [])}
    heading_index = next((index for index, line in enumerate(lines)
                          if line.strip().rstrip(":").strip().casefold() in headings), None)
    if heading_index is None:
        lines.extend(["", clause])
    else:
        lines.insert(heading_index + 1, clause)
    return {**document, "raw_text": "\n".join(lines)}


def _load_stage13_helpers():
    path = ROOT / "scripts" / "13_method2_rerank.py"
    spec = importlib.util.spec_from_file_location("method2_for_invariance", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def run_jd_counterfactual_checks(documents, jd_extractions, config):
    method2 = _load_stage13_helpers()
    methods_config = config["methods"]
    document_ids = [str(row["doc_id"]) for row in documents]
    source_names = [str(row.get("source_path", "")).replace("\\", "/").rsplit("/", 1)[-1]
                    for row in documents if row.get("source_path")]
    user_template = (ROOT / "prompts" / "judge_user.txt").read_text(encoding="utf-8")
    cv_block = "Candidate C001\nRelevant experience with the stated requirements."

    def payload(document, extraction):
        section_row = build_document_sections(
            document, extraction, methods_config, document_ids, source_names
        )
        constraints = detect_constraints(section_row["sections"], config, extraction)
        jd_block, _ = method2.build_jd_block(
            section_row["sections"], extraction, constraints, config
        )
        prompt = render_user_prompt(user_template, jd_block, constraints, cv_block, config)
        return {
            "sections": section_row["sections"],
            "constraints": constraints,
            "jd_block": jd_block,
            "prompt_hash": hashlib.sha256(prompt.encode("utf-8")).hexdigest(),
        }

    comparisons = {
        "citizenship_to_neutral_eligibility": (
            "Must be a Singapore citizen.",
            "Must be eligible to work in Singapore.",
        ),
        "native_speaker_to_professional_proficiency": (
            "Native English speaker required.",
            "English: full professional proficiency required.",
        ),
        "nationality_only_clause_removed": (None, "Indonesian nationals only."),
    }
    counts = {
        name: {"tested_jds": 0, "sections_equal": 0, "constraints_equal": 0,
              "jd_blocks_equal": 0, "prompt_hashes_equal": 0}
        for name in comparisons
    }
    for document in documents:
        if document.get("doc_type") != "gt_jd":
            continue
        extraction = jd_extractions.get(str(document["doc_id"]), {})
        original = payload(document, extraction)
        for name, (left_clause, right_clause) in comparisons.items():
            left = original if left_clause is None else payload(
                _insert_requirement_clause(document, left_clause, methods_config), extraction
            )
            right = original if right_clause is None else payload(
                _insert_requirement_clause(document, right_clause, methods_config), extraction
            )
            result = counts[name]
            result["tested_jds"] += 1
            result["sections_equal"] += left["sections"] == right["sections"]
            result["constraints_equal"] += left["constraints"] == right["constraints"]
            result["jd_blocks_equal"] += left["jd_block"] == right["jd_block"]
            result["prompt_hashes_equal"] += left["prompt_hash"] == right["prompt_hash"]

    for result in counts.values():
        expected = result["tested_jds"]
        result["passed"] = expected > 0 and all(
            result[key] == expected
            for key in ("sections_equal", "constraints_equal", "jd_blocks_equal", "prompt_hashes_equal")
        )
    return {"passed": bool(counts) and all(row["passed"] for row in counts.values()),
            "comparisons": counts}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=None)
    args = parser.parse_args()
    config = load_config(args.config)
    official_root = Path(config["_out_dir"]).resolve()
    output_report = official_root / "results" / "methods" / "invariance_check.json"
    try:
        registration_status, _ = verify_preregistration(official_root)
    except SystemExit as error:
        report = {"status": "blocked", "reason": str(error)}
        output_report.parent.mkdir(parents=True, exist_ok=True)
        output_report.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(json.dumps(report, indent=2))
        raise SystemExit(2)

    docs_path = official_root / "data" / "processed" / "documents.jsonl"
    documents = load_jsonl(docs_path)
    anon_map = json.loads((official_root / "data" / "processed" / "methods" / "anon_map.json").read_text(encoding="utf-8"))
    jd_extractions = {row["doc_id"]: row for row in load_jsonl(
        official_root / "data" / "processed" / "jd_extracted.jsonl"
    )}
    jd_counterfactuals = run_jd_counterfactual_checks(documents, jd_extractions, config)
    try:
        candidates = select_counterfactual_candidates(documents)
    except ValueError:
        report = {"status": "blocked", "reason": "insufficient hired/pool CVs for the counterfactual sample",
                  "registration_status": registration_status}
        output_report.parent.mkdir(parents=True, exist_ok=True)
        output_report.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(json.dumps(report, indent=2))
        raise SystemExit(2)
    cv_counterfactuals = run_cv_counterfactuals(official_root, documents, candidates, anon_map, config)
    passed = cv_counterfactuals["status"] == "pass" and jd_counterfactuals["passed"]
    report = {
        "status": "pass" if passed else cv_counterfactuals["status"] if cv_counterfactuals["status"] == "blocked" else "fail",
        "registration_status": registration_status,
        "cv_counterfactuals": cv_counterfactuals,
        "jd_counterfactuals": jd_counterfactuals,
        "note": "Attribute-only CV variant is compared to official outputs; synthetic-name variants are compared pairwise. Scratch sensitive rewrite logs are not exported.",
    }
    output_report.parent.mkdir(parents=True, exist_ok=True)
    output_report.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({"status": report["status"],
                      "changed_cvs": len(cv_counterfactuals.get("changed_anon_ids", [])),
                      "jd_counterfactuals_passed": jd_counterfactuals["passed"],
                      "cv_counterfactual_status": cv_counterfactuals["status"]}, indent=2))


if __name__ == "__main__":
    main()
