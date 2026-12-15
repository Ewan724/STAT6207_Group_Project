#!/usr/bin/env python3
import argparse, json, math, re, sys, time
from pathlib import Path
import pandas as pd
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.config import load_config, add_common_args
from src.data import mask_pii
from src.llm import (chunk_spans, merge_chunk_extractions, prompt_hash, call_ollama,
                     extract_json, normalize_keyword, valid_keyword_phrase,
                     keyword_in_text, ollama_available)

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

def build_extraction_plan(targets, cache_dir, model, system_prompt, jd_tmpl, cv_tmpl,
                          chunk_threshold, chunk_size, chunk_overlap, force=False,
                          allow_fallback=False):
    plans=[]
    miss_rows=[]
    truncation_rows=[]
    for doc in targets:
        doc_id=doc['doc_id']; doc_type=doc['doc_type']
        is_jd=doc_type in ('gt_jd','unlabelled_jd')
        text=mask_pii(doc.get('raw_text','') or '')
        spans=chunk_spans(text,chunk_size,chunk_overlap) if len(text)>chunk_threshold else [(0,len(text))]
        template=jd_tmpl if is_jd else cv_tmpl
        chunk_plans=[]
        prompt_markers=[]
        for chunk_index,(start,end) in enumerate(spans,1):
            chunk=text[start:end]
            cache_key=doc_id if len(spans)==1 else f'{doc_id}#chunk_{chunk_index}'
            cache_path=cache_dir/f'{cache_key}.json'
            user_prompt=template.replace('{DOC_ID}',doc_id).replace('{DOCUMENT_TEXT}',chunk)
            ph=prompt_hash(system_prompt,user_prompt,model)
            cache_hit=False
            if cache_path.exists() and not force:
                try:
                    cached=json.loads(cache_path.read_text(encoding='utf-8'))
                    status=cached.get('status')
                    valid_status=(status=='ok' or
                                  (status=='fallback' and allow_fallback
                                   and bool(cached.get('fallback_reason'))))
                    cache_hit=(cached.get('prompt_hash')==ph and valid_status
                               and bool(cached.get('parsed')))
                except (OSError,json.JSONDecodeError):
                    cache_hit=False
            plan={'doc':doc,'doc_id':doc_id,'doc_type':doc_type,'is_jd':is_jd,
                  'chunk_index':chunk_index,'chunk_count':len(spans),'chunk':chunk,
                  'cache_key':cache_key,'cache_path':cache_path,'prompt_hash':ph,
                  'user_prompt':user_prompt,'cache_hit':cache_hit}
            chunk_plans.append(plan)
            prompt_markers.append('[...truncated...]' in system_prompt or
                                  '[...truncated...]' in user_prompt)
            if not cache_hit:
                miss_rows.append({'doc_id':doc_id,'doc_type':doc_type,'chunk_key':cache_key,
                                  'chunk_index':chunk_index,'chunk_count':len(spans),
                                  'prompt_hash':ph,'reason':'forced' if force else
                                  ('missing_cache' if not cache_path.exists() else 'prompt_hash_or_cache_invalid')})
        covered_spans=sorted((start,end) for start,end in spans if end>start)
        chars_covered=0; covered_until=0
        for start,end in covered_spans:
            chars_covered+=max(0,end-max(start,covered_until))
            covered_until=max(covered_until,end)
        truncation_rows.append({'doc_id':doc_id,'doc_type':doc_type,'char_count':len(text),
                                'n_chunks':len(spans),'chars_covered':chars_covered,
                                'truncated':chars_covered<len(text),
                                'prompt_contains_truncation_marker':any(prompt_markers)})
        plans.append({'doc':doc,'doc_id':doc_id,'doc_type':doc_type,'is_jd':is_jd,
                      'source_text':text,'chunks':chunk_plans})
    return plans,miss_rows,truncation_rows

def write_extraction_audits(out, misses, truncation_rows, chunk_threshold):
    tables=out/'results'/'tables'; tables.mkdir(parents=True,exist_ok=True)
    miss_columns=['doc_id','doc_type','chunk_key','chunk_index','chunk_count','prompt_hash','reason']
    pd.DataFrame(misses,columns=miss_columns).to_csv(tables/'extraction_cache_misses.csv',index=False)
    by_doc=pd.DataFrame(truncation_rows)
    by_doc.to_csv(tables/'truncation_audit_by_doc.csv',index=False)
    if len(by_doc):
        audit=(by_doc.groupby('doc_type').agg(
            documents_over_chunk_threshold=('char_count',lambda values:int((values>chunk_threshold).sum())),
            documents_chunked=('n_chunks',lambda values:int((values>1).sum())),
            documents_truncated_after_chunking=('truncated','sum')).reset_index())
    else:
        audit=pd.DataFrame(columns=['doc_type','documents_over_chunk_threshold','documents_chunked',
                                    'documents_truncated_after_chunking'])
    audit.to_csv(tables/'truncation_audit.csv',index=False)
    return audit

def fallback_cache_counts(targets,cache_dir):
    docs_by_type={doc_type:{doc['doc_id'] for doc in targets if doc['doc_type']==doc_type}
                  for doc_type in sorted({doc['doc_type'] for doc in targets})}
    entries_by_doc={}
    for cache_path in cache_dir.glob('*.json'):
        try:
            cached=json.loads(cache_path.read_text(encoding='utf-8'))
        except (OSError,json.JSONDecodeError):
            continue
        doc_type=cached.get('doc_type'); doc_id=cached.get('doc_id')
        if doc_type in docs_by_type and doc_id in docs_by_type[doc_type]:
            entries_by_doc.setdefault(doc_id,[]).append(cached)
    fallback_ids={doc_type:set() for doc_type in docs_by_type}
    docs_type={doc['doc_id']:doc['doc_type'] for doc in targets}
    for doc_id,entries in entries_by_doc.items():
        chunks=[entry for entry in entries if '#chunk_' in entry.get('cache_key','')]
        active_entries=chunks or entries
        if any(entry.get('status')=='fallback' for entry in active_entries):
            fallback_ids[docs_type[doc_id]].add(doc_id)
    counts={doc_type:len(ids) for doc_type,ids in fallback_ids.items()}
    shares={doc_type:(counts[doc_type]/len(docs_by_type[doc_type]) if docs_by_type[doc_type] else 0.0)
            for doc_type in docs_by_type}
    return counts,shares

def main():
    parser = argparse.ArgumentParser(); add_common_args(parser)
    parser.add_argument('--allow-fallback',action='store_true',help='allow deterministic extraction fallback')
    parser.add_argument('--audit-only',action='store_true',help='audit cache/chunk plans without modifying extraction outputs')
    args = parser.parse_args()
    cfg = load_config(args.config); root=Path(cfg["_project_root"]); out=Path(cfg["_out_dir"])
    proc=out/"data"/"processed"; cache_dir=out/"data"/"cache"/"llm"; cache_dir.mkdir(parents=True, exist_ok=True)
    prompts_dir=out/"prompts"
    system_prompt=open(prompts_dir/"system_extraction.txt",encoding="utf-8").read()
    jd_tmpl=open(prompts_dir/"jd_extraction.txt",encoding="utf-8").read()
    cv_tmpl=open(prompts_dir/"cv_extraction.txt",encoding="utf-8").read()
    docs=[json.loads(l) for l in open(proc/"documents.jsonl",encoding="utf-8")]
    extraction_cfg=cfg.get('extraction',{})
    chunk_threshold=int(extraction_cfg.get('chunk_threshold',8000))
    chunk_size=int(extraction_cfg.get('chunk_size',6000))
    chunk_overlap=int(extraction_cfg.get('chunk_overlap',300))
    targets=[d for d in docs if d["doc_type"] in ("pool_cv","gt_cv","gt_jd","unlabelled_jd")]
    targets.sort(key=lambda d:(d["doc_type"],d["doc_id"]))
    if args.limit: targets=targets[:args.limit]
    model=args.model or cfg["ollama"]["model"]; base_url=cfg["ollama"]["base_url"]
    options={"temperature":cfg["ollama"]["temperature"],"seed":cfg["ollama"]["seed"],"num_ctx":cfg["ollama"]["num_ctx"],"num_predict":cfg["ollama"]["num_predict"],"top_p":cfg["ollama"]["top_p"]}
    estimated_prompt_tokens=math.ceil((len(system_prompt)+max(len(jd_tmpl),len(cv_tmpl))+chunk_size)/3)
    required_context=estimated_prompt_tokens+int(options['num_predict'])
    if required_context>int(options['num_ctx']):
        raise ValueError(f"num_ctx={options['num_ctx']} is below estimated prompt + output budget {required_context}")
    plans,cache_misses,truncation_rows=build_extraction_plan(
        targets,cache_dir,model,system_prompt,jd_tmpl,cv_tmpl,
        chunk_threshold,chunk_size,chunk_overlap,args.force,args.allow_fallback)
    truncation_audit=write_extraction_audits(out,cache_misses,truncation_rows,chunk_threshold)
    fallback_summary_path=proc/"extraction_audit_summary.json"
    audit_doc_counts={doc_type:sum(1 for doc in targets if doc['doc_type']==doc_type)
                      for doc_type in sorted({doc['doc_type'] for doc in targets})}
    audit_result={"audit_only":bool(args.audit_only),"target_documents":len(targets),
                  "cache_miss_chunks":len(cache_misses),"cache_miss_documents":len({row['doc_id'] for row in cache_misses}),
                  "documents_by_type":audit_doc_counts,"ollama_checked":False,
                  "truncation_summary":truncation_audit.to_dict(orient='records')}
    if args.audit_only:
        fallback_counts,fallback_shares=fallback_cache_counts(targets,cache_dir)
        audit_result['fallback_count_by_doc_type']=fallback_counts
        audit_result['fallback_share_by_doc_type']=fallback_shares
        extraction_summary_path=proc/'extraction_summary.json'
        if extraction_summary_path.exists():
            existing_summary=json.loads(extraction_summary_path.read_text(encoding='utf-8'))
        else:
            existing_summary={}
        existing_summary.update({
            'audit_only':True,
            'fallback_count_by_doc_type':fallback_counts,
            'fallback_share_by_doc_type':fallback_shares,
            'cache_misses':len(cache_misses),
            'cache_miss_documents':audit_result['cache_miss_documents'],
            'cache_hits':sum(plan['cache_hit'] for document_plan in plans for plan in document_plan['chunks']),
        })
        json.dump(existing_summary,open(extraction_summary_path,'w'),indent=2)
        json.dump(audit_result,open(fallback_summary_path,'w'),indent=2)
        print(json.dumps(audit_result,indent=2))
        return
    ollama_up=True
    if cache_misses:
        ollama_up=ollama_available(base_url,timeout=5.0)
        audit_result['ollama_checked']=True
        audit_result['ollama_available']=ollama_up
        json.dump(audit_result,open(fallback_summary_path,'w'),indent=2)
        if not ollama_up and not args.allow_fallback:
            grouped={doc_type:sorted({row['doc_id'] for row in cache_misses if row['doc_type']==doc_type})
                     for doc_type in sorted({row['doc_type'] for row in cache_misses})}
            print('Ollama is unavailable and extraction cache misses exist. No extraction outputs were changed.',file=sys.stderr)
            print(json.dumps(grouped,indent=2),file=sys.stderr)
            sys.exit(2)
    timeout=cfg["ollama"].get("timeout",300)
    failures, unsupported, results_jd, results_cv, times = [], [], [], [], []
    new_calls=0
    fallback_doc_ids_by_type={doc_type:set() for doc_type in audit_doc_counts}
    completed_doc_ids=set()
    successful_doc_ids=set()
    chunks_attempted=sum(len(document_plan['chunks']) for document_plan in plans)
    for document_plan in plans:
        doc=document_plan['doc']; doc_id=document_plan['doc_id']; doc_type=document_plan['doc_type']
        is_jd=document_plan['is_jd']; parsed_chunks=[]; doc_errors=[]; doc_statuses=[]
        for chunk_plan in document_plan['chunks']:
            chunk=chunk_plan['chunk']; cache_path=chunk_plan['cache_path']
            cache_key=chunk_plan['cache_key']; user_prompt=chunk_plan['user_prompt']
            status='ok'; parsed=None; raw=''; errs=[]; fallback_reason=None
            if chunk_plan['cache_hit']:
                try:
                    cached=json.loads(cache_path.read_text(encoding='utf-8'))
                    cached_parsed=None
                    raw_cached=cached.get('raw_response') or ''
                    if raw_cached:
                        reparsed=extract_json(raw_cached)
                        if reparsed is not None:
                            cached_parsed,_,uns=validate_and_clean(reparsed,doc,chunk)
                            unsupported.extend(uns)
                    if cached_parsed is None:
                        cached_parsed,_,uns=validate_and_clean(cached['parsed'],doc,chunk)
                        unsupported.extend(uns)
                    if not cached_parsed:
                        raise ValueError('cached extraction failed re-validation')
                    parsed_chunks.append(cached_parsed)
                    status=cached.get('status','ok')
                    doc_statuses.append(status)
                    if status=='fallback': fallback_doc_ids_by_type.setdefault(doc_type,set()).add(doc_id)
                    continue
                except Exception as cache_error:
                    doc_errors.append(f"{cache_key}: {cache_error}")
            if not ollama_up:
                parsed=deterministic_fallback(doc,chunk,is_jd)
                status='fallback'
                fallback_reason='ollama_unavailable'
            else:
                t0=time.time()
                try:
                    raw,_=call_ollama(base_url,model,system_prompt,user_prompt,options,timeout=timeout)
                    parsed=extract_json(raw)
                    if parsed is None: raise ValueError('JSON parse failed')
                    parsed,verrs,uns=validate_and_clean(parsed,doc,chunk)
                    errs.extend(verrs); unsupported.extend(uns)
                    if not parsed: raise ValueError('Validation failed')
                except Exception as error:
                    errs.append(str(error))
                    try:
                        retry_prompt=user_prompt+f"\n\nPrevious response invalid ({error}). Return only valid JSON."
                        raw,_=call_ollama(base_url,model,system_prompt,retry_prompt,options,timeout=timeout)
                        parsed=extract_json(raw)
                        if parsed is None: raise ValueError('JSON parse failed after retry')
                        parsed,verrs,uns=validate_and_clean(parsed,doc,chunk)
                        errs.extend(verrs); unsupported.extend(uns)
                    except Exception as retry_error:
                        errs.append(str(retry_error))
                        if not args.allow_fallback:
                            doc_errors.extend(errs)
                            continue
                        parsed=deterministic_fallback(doc,chunk,is_jd)
                        status='fallback'
                        fallback_reason='ollama_call_failed_after_retry'
                times.append(time.time()-t0)
                new_calls+=1
            if parsed:
                parsed['doc_id']=doc_id; parsed['doc_type']='jd' if is_jd else 'cv'
            cache_obj={'doc_id':doc_id,'cache_key':cache_key,'doc_type':doc_type,'model':model,
                       'prompt_hash':chunk_plan['prompt_hash'],
                       'timestamp':time.strftime('%Y-%m-%dT%H:%M:%S'),
                       'elapsed_sec':round(times[-1],3) if ollama_up and times else 0.0,
                       'status':status,'raw_response':(raw or '')[:200000],
                       'parsed':parsed,'validation_errors':errs}
            if fallback_reason:
                cache_obj['fallback_reason']=fallback_reason
            cache_path.write_text(json.dumps(cache_obj,ensure_ascii=False),encoding='utf-8')
            if parsed and status in ('ok','fallback'):
                parsed_chunks.append(parsed); doc_statuses.append(status)
                if status=='fallback': fallback_doc_ids_by_type.setdefault(doc_type,set()).add(doc_id)
            else:
                doc_errors.extend(errs)
        if doc_errors and not args.allow_fallback:
            failures.append({'doc_id':doc_id,'doc_type':doc_type,'error':'; '.join(doc_errors[-3:])})
            continue
        if parsed_chunks:
            merged=merge_chunk_extractions(parsed_chunks)
            merged['doc_id']=doc_id; merged['doc_type']='jd' if is_jd else 'cv'
            (results_jd if is_jd else results_cv).append(merged)
            completed_doc_ids.add(doc_id)
            if not any(status=='fallback' for status in doc_statuses):
                successful_doc_ids.add(doc_id)
        else:
            failures.append({'doc_id':doc_id,'doc_type':doc_type,'error':'; '.join(doc_errors[-3:])})
    if failures and not args.allow_fallback:
        pd.DataFrame(failures).to_csv(proc/'extraction_failures.csv',index=False)
        print(f"Extraction failed for {len(failures)} document(s); existing extraction JSONL files were not overwritten.",file=sys.stderr)
        sys.exit(1)
    write_jsonl(proc/"jd_extracted.jsonl", sorted(results_jd,key=lambda x:x.get("doc_id","")))
    write_jsonl(proc/"cv_extracted.jsonl", sorted(results_cv,key=lambda x:x.get("doc_id","")))
    pd.DataFrame(failures).to_csv(proc/"extraction_failures.csv", index=False)
    pd.DataFrame(unsupported).to_csv(proc/"unsupported_keywords.csv", index=False)
    mean_elapsed = (sum(times)/len(times)) if times else None
    if mean_elapsed is None:
        cached_times = []
        target_ids={doc['doc_id'] for doc in targets}
        for cache_path in cache_dir.glob('*.json'):
            try:
                cached=json.loads(cache_path.read_text(encoding='utf-8'))
                if cached.get('doc_id') in target_ids:
                    cached_times.append(float(cached.get('elapsed_sec') or 0))
            except Exception:
                pass
        mean_elapsed = (sum(cached_times)/len(cached_times)) if cached_times else None
    fallback_count_by_doc_type={doc_type:len(fallback_doc_ids_by_type.get(doc_type,set()))
                                for doc_type in sorted({doc['doc_type'] for doc in targets})}
    fallback_share_by_doc_type={doc_type:(fallback_count_by_doc_type[doc_type]/audit_doc_counts[doc_type]
                                           if audit_doc_counts.get(doc_type) else 0.0)
                                for doc_type in fallback_count_by_doc_type}
    summary={"attempted":len(targets),"attempted_chunks":chunks_attempted,
             "success":len(successful_doc_ids),"success_or_fallback":len(completed_doc_ids),
             "failures":len(failures),"fallback_count":sum(fallback_count_by_doc_type.values()),
             "fallback_count_by_doc_type":fallback_count_by_doc_type,
             "fallback_share_by_doc_type":fallback_share_by_doc_type,
             "json_success_rate":(len(successful_doc_ids)/len(targets)) if targets else 0,
             "mean_elapsed_sec":mean_elapsed,"model":model,"new_calls":new_calls,
             "cache_hits":sum(chunk_plan['cache_hit'] for document_plan in plans
                              for chunk_plan in document_plan['chunks'])}
    json.dump(summary, open(proc/"extraction_summary.json","w"), indent=2)
    print(json.dumps(summary, indent=2))

if __name__ == "__main__":
    main()
