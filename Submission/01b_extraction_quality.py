#!/usr/bin/env python3
"""Extraction quality: grounding against source text plus Excel-skill coverage.

There are no human keyword labels, so we measure two things that can be audited
without fabricating a gold standard:

1. Grounding (precision proxy): every extracted keyword's tokens must appear in
   the source document text. A keyword that is not grounded is likely invented.
2. Coverage (recall proxy): how many of the recruiter-maintained Excel skill
   strings are represented by at least one extracted keyword.

A small random sample is exported for manual spot-checking. The numbers are
proxies, not a labelled F1, and the report says so.
"""
import argparse, json, random, re, sys
from collections import Counter, defaultdict
from pathlib import Path
import pandas as pd
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.config import load_config, add_common_args
from src.data import load_excel
from src.llm import merge_chunk_extractions

CV_FIELDS = ["skills", "tools_technologies", "domains", "certifications"]
JD_FIELDS = ["must_have_keywords", "nice_to_have_keywords", "tools_technologies",
             "domain_knowledge", "key_responsibilities"]


def norm_tokens(s):
    s = str(s or "").lower()
    s = re.sub(r"[^a-z0-9+#.]+", " ", s)
    return [t for t in s.split() if t]


def grounded(term, doc_tokens_set):
    toks = norm_tokens(term)
    if not toks:
        return False
    return all(t in doc_tokens_set for t in toks)


def main():
    p = argparse.ArgumentParser(); add_common_args(p); args = p.parse_args()
    cfg = load_config(args.config)
    root = Path(cfg["_project_root"]); out = Path(cfg["_out_dir"])
    proc = out / "data" / "processed"; tables = out / "results" / "tables"
    tables.mkdir(parents=True, exist_ok=True)

    docs = {d["doc_id"]: d for d in (json.loads(l) for l in open(proc / "documents.jsonl", encoding="utf-8"))}
    cache_entries=defaultdict(list)
    validation_errors_by_doc={}
    error_counts=Counter()
    error_docs=defaultdict(set)
    for cache_path in (out / "data" / "cache" / "llm").glob("*.json"):
        c=json.load(open(cache_path,encoding="utf-8"))
        if not c.get("doc_id"):
            continue
        cache_entries[c["doc_id"]].append(c)
        errors=c.get("validation_errors") or []
        if errors:
            aggregate=validation_errors_by_doc.setdefault(c["doc_id"],{
                "doc_type":c.get("doc_type"),"statuses":set(),"errors":[]})
            aggregate["statuses"].add(c.get("status"))
            aggregate["errors"].extend(str(error) for error in errors)
        for error in errors:
            lower=str(error).lower()
            if "httpconnectionpool" in lower or "connectionerror" in lower or "connection refused" in lower:
                error_type="ollama_connection"
            elif "json parse" in lower or "json decode" in lower:
                error_type="json_parse"
            elif "not a dict" in lower or "not an object" in lower:
                error_type="wrong_json_type"
            elif "missing" in lower and "field" in lower:
                error_type="missing_field"
            elif "not_in_source" in lower or "ungrounded" in lower:
                error_type="ungrounded_keyword"
            else:
                error_type="other_validation_error"
            error_counts[error_type]+=1
            error_docs[error_type].add(c["doc_id"])
    validation_error_rows=[{
        "doc_id":doc_id,"doc_type":aggregate["doc_type"],
        "status":"fallback" if "fallback" in aggregate["statuses"] else
                 ("ok" if aggregate["statuses"]=={"ok"} else ";".join(sorted(str(x) for x in aggregate["statuses"]))),
        "validation_errors":"; ".join(aggregate["errors"]),
    } for doc_id,aggregate in sorted(validation_errors_by_doc.items())]
    pd.DataFrame(validation_error_rows,columns=["doc_id","doc_type","status","validation_errors"]).to_csv(
        tables/"extraction_validation_errors.csv",index=False)
    pd.DataFrame([{"error_type":error_type,"n_errors":count,
                   "n_docs":len(error_docs[error_type])}
                  for error_type,count in sorted(error_counts.items())]).to_csv(
        tables/"extraction_error_types.csv",index=False)
    cache={}
    for doc_id,entries in cache_entries.items():
        chunk_entries=[entry for entry in entries if '#chunk_' in entry.get('cache_key','')]
        if chunk_entries:
            entries=chunk_entries
        parsed_chunks=[entry["parsed"] for entry in entries if isinstance(entry.get("parsed"),dict)]
        if not parsed_chunks:
            continue
        merged=merge_chunk_extractions(parsed_chunks)
        statuses=[entry.get("status") for entry in entries]
        cache[doc_id]={"doc_id":doc_id,"doc_type":entries[0].get("doc_type"),
                       "parsed":merged,
                       "status":"fallback" if "fallback" in statuses else
                                ("ok" if all(status=="ok" for status in statuses) else statuses[0]),
                       "validation_errors":[error for entry in entries
                                            for error in entry.get("validation_errors",[]) or []]}

    rows = []
    for doc_id, d in docs.items():
        c = cache.get(doc_id)
        if not c:
            continue
        parsed = c["parsed"]
        fields = JD_FIELDS if d["doc_type"] in ("gt_jd", "unlabelled_jd") else CV_FIELDS
        doc_tokens = set(norm_tokens(d.get("raw_text", "")))
        terms = [t for f in fields for t in (parsed.get(f) or [])]
        n_g = sum(1 for t in terms if grounded(t, doc_tokens))
        by_field = {}
        for f in fields:
            vals = parsed.get(f) or []
            if vals:
                by_field[f] = sum(1 for t in vals if grounded(t, doc_tokens)) / len(vals)
        rows.append({
            "doc_id": doc_id, "doc_type": d["doc_type"], "split": d.get("split"),
            "n_terms": len(terms), "n_grounded": n_g,
            "grounded_rate": n_g / len(terms) if terms else None,
            "json_ok": c.get("status") == "ok",
            "extraction_status":c.get("status"),
            "n_validation_errors": len(c.get("validation_errors") or []),
            **{f"grounded_{k}": v for k, v in by_field.items()},
        })
    df = pd.DataFrame(rows)
    df.to_csv(proc / "extraction_quality.csv", index=False)

    json_ok_definition=("Share of documents whose every cache entry has status=ok and a parsed JSON object; "
                        "fallback output is not counted as JSON ok.")
    def agg(sub):
        return {
            "docs": len(sub),
            "terms": int(sub.n_terms.sum()),
            "grounded_rate": sub.n_grounded.sum() / sub.n_terms.sum() if sub.n_terms.sum() else None,
            "json_ok_rate": sub.json_ok.mean() if len(sub) else None,
            "docs_with_validation_errors": int((sub.n_validation_errors > 0).sum()),
            "json_ok_rate_definition":json_ok_definition,
        }

    summary = []
    for label, sub in [("all", df)] + [(t, df[df.doc_type == t]) for t in sorted(df.doc_type.unique())]:
        if len(sub):
            summary.append({"group": label, **agg(sub)})

    # Excel skill coverage for pool CVs (recruiter-maintained skill lists).
    _, cv_xls = load_excel(root / cfg["paths"]["xlsx"])
    cv_xls["Ref"] = cv_xls["Ref"].astype(str).str.strip()
    cov_rows = []
    for _, r in cv_xls.iterrows():
        ref = r["Ref"]; c = cache.get(ref)
        if not c:
            continue
        ext_terms = [t for f in CV_FIELDS for t in (c["parsed"].get(f) or [])]
        ext_tokens = set()
        for t in ext_terms:
            ext_tokens |= set(norm_tokens(t))
        excel_skills = [s for s in re.split(r"[,;|/\n]+", str(r.get("Skills", "") or "")) if s.strip()]
        matched = sum(1 for s in excel_skills if grounded(s, ext_tokens))
        cov_rows.append({
            "ref": ref, "excel_skills": len(excel_skills), "matched": matched,
            "coverage": matched / len(excel_skills) if excel_skills else None,
        })
    cov = pd.DataFrame(cov_rows)
    if len(cov):
        cov.to_csv(proc / "extraction_skill_coverage.csv", index=False)
        summary.append({
            "group": "pool_cv_excel_skill_coverage", "docs": len(cov),
            "terms": int(cov.excel_skills.sum()),
            "grounded_rate": float(cov.matched.sum() / cov.excel_skills.sum()),
            "json_ok_rate": None, "docs_with_validation_errors": None,
            "json_ok_rate_definition":json_ok_definition,
        })

    summ = pd.DataFrame(summary)
    summ.to_csv(tables / "extraction_quality_summary.csv", index=False)

    # Random sample for manual spot-check (seed 42).
    rng = random.Random(int(cfg.get("seed", 42)))
    sample = df.sample(n=min(20, len(df)), random_state=rng.randint(0, 10**6)).copy()
    sample["doc_id"] = sample["doc_id"].astype(str)

    def terms_for(doc_id):
        c = cache.get(doc_id)
        if not c:
            return ""
        p = c["parsed"]
        fields = JD_FIELDS if docs[doc_id]["doc_type"] in ("gt_jd", "unlabelled_jd") else CV_FIELDS
        obj = {f: p.get(f) for f in fields if p.get(f)}
        return json.dumps(obj, ensure_ascii=False)[:3000]

    sample["extracted_terms"] = sample["doc_id"].map(terms_for)
    sample.to_csv(tables / "extraction_manual_audit_sample.csv", index=False)
    worst = df.sort_values("grounded_rate").head(10)
    worst.to_csv(tables / "extraction_quality_worst10.csv", index=False)
    old = tables / "extraction_quality_worst5.csv"
    if old.exists():
        old.unlink()

    print(summ.to_string(index=False))


if __name__ == "__main__":
    main()
