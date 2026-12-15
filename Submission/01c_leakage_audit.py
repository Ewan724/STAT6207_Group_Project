#!/usr/bin/env python3
"""Audit stale CV extraction terms against cleaned text and GT JD title tokens.

Ground-truth JD titles are used only for this diagnostic. This output is never
consumed by clustering, representation fitting, ranking, or model selection.
"""
import argparse
import json
import re
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.config import add_common_args, load_config
from src.keywords import field_keywords
from src.llm import keyword_in_text

TITLE_STOPWORDS = {"of", "and", "the", "for", "in", "a", "an", "&", "-"}


def title_tokens(value):
    return {token for token in re.split(r"[^a-z0-9]+", str(value or "").lower())
            if len(token) >= 3 and token not in TITLE_STOPWORDS}


def main():
    parser = argparse.ArgumentParser()
    add_common_args(parser)
    args = parser.parse_args()
    cfg = load_config(args.config)
    out = Path(cfg["_out_dir"])
    proc = out / "data" / "processed"
    tables = out / "results" / "tables"
    tables.mkdir(parents=True, exist_ok=True)

    docs = {doc["doc_id"]: doc for doc in
            (json.loads(line) for line in open(proc / "documents.jsonl", encoding="utf-8"))}
    cv_extractions = {item["doc_id"]: item for item in
                      (json.loads(line) for line in open(proc / "cv_extracted.jsonl", encoding="utf-8"))}
    ground_truth = pd.read_csv(proc / "ground_truth.csv")
    paired_jd = dict(zip(ground_truth.hired_cv_id.astype(str), ground_truth.jd_id.astype(str)))
    paired_titles = dict(zip(ground_truth.jd_id.astype(str), ground_truth.jd_title.fillna("").astype(str)))
    all_title_tokens = set().union(*(title_tokens(title) for title in paired_titles.values()))
    cv_weights = cfg.get("weights", {}).get("cv", {})

    rows = []
    docs_by_type = {"gt_cv": set(), "pool_cv": set()}
    for doc_id, doc in docs.items():
        doc_type = doc.get("doc_type")
        if doc_type not in docs_by_type:
            continue
        docs_by_type[doc_type].add(doc_id)
        extraction = cv_extractions.get(doc_id, {})
        source_text = doc.get("raw_text", "") or ""
        jd_id = paired_jd.get(doc_id, "")
        comparison_tokens = title_tokens(paired_titles.get(jd_id, "")) if jd_id else all_title_tokens
        for field, weight in cv_weights.items():
            if float(weight) == 0.0:
                continue
            for value in field_keywords(extraction, field):
                keyword = str(value).strip()
                grounded = keyword_in_text(keyword, source_text)
                shared = sorted(title_tokens(keyword) & comparison_tokens)
                suspect = not grounded and bool(shared)
                rows.append({
                    "doc_id": doc_id,
                    "doc_type": doc_type,
                    "paired_jd_id": jd_id,
                    "field": field,
                    "keyword": keyword,
                    "grounded": grounded,
                    "suspect_leak": suspect,
                    "shared_tokens": "; ".join(shared),
                })

    keywords = pd.DataFrame(rows, columns=["doc_id", "doc_type", "paired_jd_id", "field", "keyword",
                                           "grounded", "suspect_leak", "shared_tokens"])
    keywords.to_csv(tables / "f1_ungrounded_gt_cv_keywords.csv", index=False)
    summaries = []
    for doc_type, document_ids in docs_by_type.items():
        subset = keywords[keywords.doc_type == doc_type]
        suspect_rows = subset[subset.suspect_leak]
        summaries.append({
            "doc_type": doc_type,
            "n_docs": len(document_ids),
            "n_keywords": len(subset),
            "ungrounded_share": float((~subset.grounded).mean()) if len(subset) else 0.0,
            "suspect_leak_count": int(len(suspect_rows)),
            "docs_with_suspect_leak": int(suspect_rows.doc_id.nunique()),
        })
    pd.DataFrame(summaries).to_csv(tables / "f1_leakage_summary.csv", index=False)
    print(pd.DataFrame(summaries).to_string(index=False))


if __name__ == "__main__":
    main()