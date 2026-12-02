#!/usr/bin/env python3
import argparse, json, re, sys, time
from pathlib import Path
import pandas as pd
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "group assignment"))
from src.config import load_config, add_common_args
from src.data import mask_pii
from src.llm import prompt_hash, call_ollama, extract_json, normalize_keyword, valid_keyword_phrase, keyword_in_text

JD_FIELDS = ["must_have_keywords","nice_to_have_keywords","tools_technologies","domain_knowledge","education_requirements","certifications","languages","soft_skills","key_responsibilities"]
CV_FIELDS = ["skills","tools_technologies","domains","education","certifications","languages","locations","soft_skills","work_history"]

def write_jsonl(path, rows):
    with open(path, "w", encoding="utf-8") as f:
        for r in rows: f.write(json.dumps(r, ensure_ascii=False) + "\n")

def validate_and_clean(parsed, doc, source_text):
    errs, uns = [], []
    if not isinstance(parsed, dict): return None, ["not a dict"], uns
    is_jd = doc["doc_type"] in ("gt_jd","unlabelled_jd")
    parsed["doc_id"] = doc["doc_id"]; parsed["doc_type"] = "jd" if is_jd else "cv"
    kw_fields = JD_FIELDS if is_jd else ["skills","tools_technologies","domains","soft_skills"]
    for field in kw_fields:
        val = parsed.get(field)
        if val is None: parsed[field] = []; continue
        if not isinstance(val, list): val = re.split(r",|;|\n", str(val))
        cleaned, seen = [], set()
        for item in val:
            if isinstance(item, dict): cleaned.append(item); continue
            k = normalize_keyword(item)
            if not k: continue
            parts = [normalize_keyword(p) for p in re.split(r",|;", k)] if ("," in k or ";" in k) else [k]
            for p in parts:
                if not p or not valid_keyword_phrase(p):
                    continue
                if not keyword_in_text(p, source_text):
                    uns.append({"doc_id":doc["doc_id"],"field":field,"keyword":p,"reason":"not_in_source"}); continue
                key=p.lower()
                if key in seen: continue
                seen.add(key); cleaned.append(p)
        parsed[field] = cleaned
    if is_jd:
        parsed.setdefault("job_title", doc.get("title")); parsed.setdefault("role_family", doc.get("role_family"))
        parsed.setdefault("seniority","unknown"); parsed.setdefault("remote","unknown")
        for f in JD_FIELDS: parsed.setdefault(f, [])
    else:
        parsed.setdefault("current_title", doc.get("title")); parsed.setdefault("current_company", doc.get("company"))
        parsed.setdefault("role_family", doc.get("role_family")); parsed.setdefault("seniority","unknown")
        for f in CV_FIELDS: parsed.setdefault(f, [] if f not in ("education","work_history") else [])
    return parsed, errs, uns

def deterministic_fallback(doc, text, is_jd):
    lines = [l.strip("- •\t ") for l in (text or "").splitlines()]
    skills, in_skills = [], False
    for l in lines:
        if not l: continue
        low=l.lower()
        if any(h in low for h in ["skills","requirements","qualifications","nice to have","bonus","technical"]):
            in_skills=True
            if ":" in l: skills.extend([p.strip() for p in re.split(r",|;|\|", l.split(":",1)[1]) if p.strip()])
            continue
        if in_skills:
            if len(l) < 80 and ("," in l or ";" in l): skills.extend([p.strip() for p in re.split(r",|;|\|", l) if p.strip()])
            elif len(l.split()) <= 4: skills.append(l)
            if len(skills)>60: break
    skills = [s for s in skills if 1<=len(s.split())<=4][:40]
    if is_jd:
        return {"doc_id":doc["doc_id"],"doc_type":"jd","job_title":doc.get("title"),"role_family":doc.get("role_family"),"seniority":"unknown","location":None,"remote":"unknown","min_years_experience":None,"must_have_keywords":skills[:25],"nice_to_have_keywords":skills[25:35],"tools_technologies":[],"domain_knowledge":[],"education_requirements":[],"certifications":[],"languages":[],"soft_skills":[],"key_responsibilities":[]}
    return {"doc_id":doc["doc_id"],"doc_type":"cv","current_title":doc.get("title"),"current_company":doc.get("company"),"role_family":doc.get("role_family"),"seniority":"unknown","total_years_experience":None,"skills":skills[:30],"tools_technologies":[],"domains":[],"education":[],"certifications":[],"languages":[],"locations":[],"soft_skills":[],"work_history":[]}

def main():
    parser = argparse.ArgumentParser(); add_common_args(parser); args = parser.parse_args()
    cfg = load_config(args.config); root=Path(cfg["_project_root"]); out=Path(cfg["_out_dir"])
    proc=out/"data"/"processed"; cache_dir=out/"data"/"cache"/"llm"; cache_dir.mkdir(parents=True, exist_ok=True)
    prompts_dir=out/"prompts"
    system_prompt=open(prompts_dir/"system_extraction.txt",encoding="utf-8").read()
    jd_tmpl=open(prompts_dir/"jd_extraction.txt",encoding="utf-8").read()
    cv_tmpl=open(prompts_dir/"cv_extraction.txt",encoding="utf-8").read()
    docs=[json.loads(l) for l in open(proc/"documents.jsonl",encoding="utf-8")]
    targets=[d for d in docs if d["doc_type"] in ("pool_cv","gt_cv","gt_jd","unlabelled_jd")]
    targets.sort(key=lambda d:(d["doc_type"],d["doc_id"]))
    if args.limit: targets=targets[:args.limit]
    model=args.model or cfg["ollama"]["model"]; base_url=cfg["ollama"]["base_url"]
    options={"temperature":cfg["ollama"]["temperature"],"seed":cfg["ollama"]["seed"],"num_ctx":cfg["ollama"]["num_ctx"],"num_predict":cfg["ollama"]["num_predict"],"top_p":cfg["ollama"]["top_p"]}
    timeout=cfg["ollama"].get("timeout",300)
    failures, unsupported, results_jd, results_cv, times = [], [], [], [], []
    success=fallback_count=0
    for doc in targets:
        doc_id=doc["doc_id"]; doc_type=doc["doc_type"]; is_jd=doc_type in ("gt_jd","unlabelled_jd")
        cache_path=cache_dir/f"{doc_id}.json"
        text=mask_pii(doc.get("raw_text","") or "")
        text_for_prompt=text[:7500]+"\n[...truncated...]" if len(text)>8000 else text
        tmpl=jd_tmpl if is_jd else cv_tmpl
        user_prompt=tmpl.replace("{DOC_ID}",doc_id).replace("{DOCUMENT_TEXT}",text_for_prompt)
        ph=prompt_hash(system_prompt,user_prompt,model)
        if cache_path.exists() and not args.force:
            try:
                cached=json.loads(cache_path.read_text(encoding="utf-8"))
                if cached.get("prompt_hash")==ph and cached.get("status") in ("ok","fallback") and cached.get("parsed"):
                    # Re-apply current validation rules so cache entries benefit from code fixes.
                    # Prefer re-parsing the original raw response: that can recover terms the
                    # previous validator dropped, while keeping the same prompt/model.
                    p = None
                    raw_cached = cached.get("raw_response") or ""
                    if raw_cached:
                        reparsed = extract_json(raw_cached)
                        if reparsed is not None:
                            p,_,uns=validate_and_clean(reparsed,doc,text)
                            unsupported.extend(uns)
                    if p is None:
                        p,_,uns=validate_and_clean(cached["parsed"],doc,text)
                        unsupported.extend(uns)
                    if not p: raise ValueError("cached extraction failed re-validation")
                    (results_jd if is_jd else results_cv).append(p); success+=1
                    if cached.get("status")=="fallback": fallback_count+=1
                    continue
            except Exception: pass
        t0=time.time(); status="ok"; raw=""; parsed=None; errs=[]
        try:
            raw,_=call_ollama(base_url,model,system_prompt,user_prompt,options,timeout=timeout)
            parsed=extract_json(raw)
            if parsed is None: raise ValueError("JSON parse failed")
            parsed,verrs,uns=validate_and_clean(parsed,doc,text); errs.extend(verrs); unsupported.extend(uns)
            if not parsed: raise ValueError("Validation failed")
        except Exception as e:
            errs.append(str(e))
            try:
                corr=user_prompt+f"\n\nPrevious response invalid ({e}). Return only valid JSON."
                raw,_=call_ollama(base_url,model,system_prompt,corr,options,timeout=timeout)
                parsed=extract_json(raw)
                if parsed is None: raise ValueError("JSON parse failed after retry")
                parsed,verrs,uns=validate_and_clean(parsed,doc,text); errs.extend(verrs); unsupported.extend(uns)
            except Exception as e2:
                errs.append(str(e2)); parsed=deterministic_fallback(doc,text,is_jd); status="fallback"; fallback_count+=1
        elapsed=time.time()-t0; times.append(elapsed)
        if parsed: parsed["doc_id"]=doc_id; parsed["doc_type"]="jd" if is_jd else "cv"
        cache_obj={"doc_id":doc_id,"doc_type":doc_type,"model":model,"prompt_hash":ph,"timestamp":time.strftime("%Y-%m-%dT%H:%M:%S"),"elapsed_sec":round(elapsed,3),"status":status,"raw_response":(raw or "")[:200000],"parsed":parsed,"validation_errors":errs}
        cache_path.write_text(json.dumps(cache_obj,ensure_ascii=False),encoding="utf-8")
        if parsed and status in ("ok","fallback"):
            success+=1; (results_jd if is_jd else results_cv).append(parsed)
        else:
            failures.append({"doc_id":doc_id,"doc_type":doc_type,"error":"; ".join(errs[-3:])})
        if len(times)%10==0: print(f"processed {len(times)}/{len(targets)} ok={success}", flush=True)
    write_jsonl(proc/"jd_extracted.jsonl", sorted(results_jd,key=lambda x:x.get("doc_id","")))
    write_jsonl(proc/"cv_extracted.jsonl", sorted(results_cv,key=lambda x:x.get("doc_id","")))
    pd.DataFrame(failures).to_csv(proc/"extraction_failures.csv", index=False)
    pd.DataFrame(unsupported).to_csv(proc/"unsupported_keywords.csv", index=False)
    mean_elapsed = (sum(times)/len(times)) if times else None
    if mean_elapsed is None:
        cached_times = []
        for doc in targets:
            cp = cache_dir / f"{doc['doc_id']}.json"
            if cp.exists():
                try:
                    cached_times.append(float(json.loads(cp.read_text(encoding="utf-8")).get("elapsed_sec") or 0))
                except Exception:
                    pass
        mean_elapsed = (sum(cached_times)/len(cached_times)) if cached_times else None
    summary={"attempted":len(targets),"success_or_fallback":success,"failures":len(failures),"fallback_count":fallback_count,"json_success_rate":(success/len(targets)) if targets else 0,"mean_elapsed_sec":mean_elapsed,"model":model,"new_calls":len(times),"cache_hits":len(targets)-len(times)}
    json.dump(summary, open(proc/"extraction_summary.json","w"), indent=2)
    print(json.dumps(summary, indent=2))

if __name__ == "__main__":
    main()
