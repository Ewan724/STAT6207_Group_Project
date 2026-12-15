#!/usr/bin/env python3
import argparse, json, re, sys
from collections import Counter
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.config import load_config, add_common_args
from src.data import sha256_file, extract_pdf_text, split_gt_pdf, clean_cv_text, clean_jd_text, normalize_text, load_excel

def norm_cmp(s): return re.sub(r"[^a-z0-9]+", " ", str(s or "").lower()).strip()

def text_value(value):
    return "" if pd.isna(value) else str(value).strip()

def parse_cv_title_company(text):
    lines = [l.strip() for l in text.splitlines() if l.strip()]
    lines = [l for l in lines if not l.lower().startswith("hired for:")]
    title = lines[0][:120] if lines else ""
    company = ""
    if len(lines) > 1:
        cand = lines[1]
        if " · " in cand:
            company = cand.split(" · ")[0].strip()
        elif not re.search(r"\d{4}", cand) and len(cand) < 100:
            company = cand
    return title, company

def infer_role_family(title, text=None):
    # Infer from the CV's own job title only (never from the paired JD).
    s = (title or "").lower()
    rules = [
        ("Sales & BD", r"\b(business development|sales|sdr|account executive)\b"),
        ("Operations & HR", r"\b(human resources|hr|recruit|people|talent)\b"),
        ("Finance & Legal", r"\b(finance|financial|accounting|fund|controller|audit|tax)\b"),
        ("Design & Creative", r"\b(ui/ux|ui - ux|design|video editor|creative)\b"),
        ("Product", r"\b(product manager|product owner|product lead|product)\b"),
        ("Marketing", r"\b(marketing|growth|seo|content|brand)\b"),
        ("Data & AI", r"\b(data scientist|data engineer|data analyst|data science|business intelligence|business analyst|analytics|machine learning|artificial intelligence|ai|llm)\b"),
        ("Engineering", r"\b(engineer|developer|devops|site reliability|software|tech lead|full stack|fullstack|backend|frontend|protocol|rust)\b"),
    ]
    for fam, pat in rules:
        if re.search(pat, s, re.I):
            return fam
    return None

def parse_jd_meta(raw_text, jd_text, jd_id):
    lines = [l.strip() for l in jd_text.splitlines() if l.strip()]
    title = lines[0] if lines else ""
    role = ""
    m = re.search(r"P\d{2}\s*·\s*JOB DESCRIPTION\s*·\s*(.+)", raw_text or "")
    if m:
        role = m.group(1).strip()
    loc, salary = None, None
    for l in lines[1:10]:
        if salary is None and re.search(r"(\$|SGD|MYR|IDR|\bRM\b|HKD|THB|USD|EUR|salary)", l, re.I) and len(l) < 70:
            salary = l
        low = l.lower()
        looks_like_location = low.startswith("location:") or low.startswith("remote") or ("," in l)
        if loc is None and looks_like_location and len(l) < 70 and not low.startswith("hiring:") and re.search(
                r"\b(Malaysia|Singapore|Indonesia|Thailand|Hong Kong|Vietnam|Remote|Philippines|Taiwan|India|Australia|Dubai|Bahrain|United Arab Emirates)\b", l, re.I):
            loc = re.split(r"\s*·\s*", l)[0].strip()
    return title, role, loc, salary

def main():
    parser = argparse.ArgumentParser(); add_common_args(parser); args = parser.parse_args()
    cfg = load_config(args.config); root = Path(cfg["_project_root"]); out = Path(cfg["_out_dir"])
    proc = out/"data"/"processed"; proc.mkdir(parents=True, exist_ok=True)
    cv_dir = root/cfg["paths"]["cv_dir"]; gt_dir = root/cfg["paths"]["gt_dir"]; xlsx_path = root/cfg["paths"]["xlsx"]
    jd_xls, cv_xls = load_excel(xlsx_path); cv_xls["Ref"] = cv_xls["Ref"].astype(str).str.strip()
    docs, manifest = [], []
    pool_cvs = {}
    for p in sorted(cv_dir.glob("CV-*.pdf")):
        raw, pages = extract_pdf_text(p); text = clean_cv_text(raw); doc_id=p.stem
        row=cv_xls[cv_xls["Ref"]==doc_id]
        title=text_value(row.iloc[0].get("Current title")) if len(row) else ""
        if not title:
            title=next((line.strip() for line in text.splitlines() if line.strip()), "")
        company=text_value(row.iloc[0].get("Current company")) if len(row) else ""
        role_family_excel=text_value(row.iloc[0].get("Role family")) if len(row) else ""
        role=infer_role_family(title)
        rec={"doc_id":doc_id,"doc_type":"pool_cv","source_path":str(p.relative_to(root)),"title":title,"role_family":role,"role_family_excel":role_family_excel,"company":company,"raw_text":text,"pages":pages,"char_count":len(text),"split":"train_pool","notes":"role_family inferred from current title"}
        docs.append(rec); pool_cvs[doc_id]=rec
        manifest.append({"path":str(p.relative_to(root)),"file_size":p.stat().st_size,"sha256":sha256_file(p),"pages":pages,"doc_id":doc_id})

    gt_files = sorted(gt_dir.glob("P*.pdf"))
    gt_jds, gt_cvs, gt_rows = {}, {}, []
    for i, p in enumerate(gt_files, start=1):
        m = re.search(r"(P\d{2})", p.name); jd_id = m.group(1) if m else f"P{i:02d}"
        raw, pages = extract_pdf_text(p)
        try:
            jd_text, cv_text = split_gt_pdf(raw); note=""
        except Exception as e:
            jd_text, cv_text = clean_jd_text(raw), ""; note=str(e)
        cand_id = f"CAND-{100+i:03d}"
        cv_title, cv_company = parse_cv_title_company(cv_text)
        jd_title, jd_role, jd_loc, jd_salary = parse_jd_meta(raw, jd_text, jd_id)
        docs.append({"doc_id":jd_id,"doc_type":"gt_jd","source_path":str(p.relative_to(root)),"title":jd_title,"role_family":jd_role,"raw_text":jd_text,"pages":pages,"char_count":len(jd_text),"split":"heldout","notes":note})
        cv_role = infer_role_family(cv_title, cv_text)
        cv_rec={"doc_id":cand_id,"doc_type":"gt_cv","source_path":str(p.relative_to(root)),"title":cv_title,"role_family":cv_role,"role_family_excel":"","company":cv_company,"raw_text":cv_text,"pages":pages,"char_count":len(cv_text),"split":"heldout","notes":f"from {jd_id}; {note}; role_family inferred from CV text (no JD leakage)".strip("; ")}
        docs.append(cv_rec); gt_cvs[cand_id]=cv_rec; gt_jds[jd_id]=docs[-2]
        gt_rows.append({"jd_id":jd_id,"jd_title":jd_title,"role_family":jd_role,"jd_location":jd_loc,"jd_salary":jd_salary,"hired_cv_id":cand_id,"hired_cv_title":cv_title,"hired_cv_company":cv_company,"source_pdf":str(p.relative_to(root)),"notes":note})
        manifest.append({"path":str(p.relative_to(root)),"file_size":p.stat().st_size,"sha256":sha256_file(p),"pages":pages,"doc_id":jd_id})
    gt_df=pd.DataFrame(gt_rows).sort_values("jd_id"); gt_df.to_csv(proc/"ground_truth.csv", index=False)

    unlabelled=[]
    for idx,row in jd_xls.iterrows():
        doc_id=f"JD-{idx+1:03d}"
        title=str(row.get("Position","") or ""); role=str(row.get("Role family","") or "")
        header=f"Title: {title}\nRole family: {role}\nCountry: {row.get('Country','')}\nCity: {row.get('City','')}\nRemote: {row.get('Remote','')}\nContract type: {row.get('Contract type','')}\nSalary: {row.get('Salary min','')}-{row.get('Salary max','')} {row.get('Currency','')} {row.get('Salary frequency','')}\n"
        raw_text=normalize_text(header+"\n"+str(row.get('Job description','') or ''))
        rec={"doc_id":doc_id,"doc_type":"unlabelled_jd","source_path":str(xlsx_path.relative_to(root))+"#JD Examples","title":title,"role_family":role,"raw_text":raw_text,"pages":1,"char_count":len(raw_text),"split":"train_jd","notes":""}
        docs.append(rec); unlabelled.append(rec)
    manifest.append({"path":str(xlsx_path.relative_to(root)),"file_size":xlsx_path.stat().st_size,"sha256":sha256_file(xlsx_path),"pages":None,"doc_id":"XLSX"})

    # dedupe hired vs pool
    dedupe_rows=[]
    pool_ids=list(pool_cvs.keys()); pool_texts=[pool_cvs[i]["raw_text"] for i in pool_ids]
    if pool_texts:
        vec=TfidfVectorizer(max_features=5000, stop_words="english"); pool_mat=vec.fit_transform(pool_texts)
        for _,g in gt_df.iterrows():
            cid=g["hired_cv_id"]; sims=cosine_similarity(vec.transform([gt_cvs[cid]["raw_text"]]), pool_mat)[0]
            top_idx=np.argsort(-sims)[:3]
            best_id=pool_ids[top_idx[0]]; best=pool_cvs[best_id]; best_sim=float(sims[top_idx[0]])
            tmatch=norm_cmp(g["hired_cv_title"])==norm_cmp(best.get("title",""))
            cmatch=norm_cmp(g["hired_cv_company"])==norm_cmp(best.get("company",""))
            dup=(best_sim>=0.95 and tmatch and cmatch)
            dedupe_rows.append({"hired_cv_id":cid,"jd_id":g["jd_id"],"top1_pool_cv":pool_ids[top_idx[0]],"top1_cosine":round(float(sims[top_idx[0]]),4),"top2_pool_cv":pool_ids[top_idx[1]],"top2_cosine":round(float(sims[top_idx[1]]),4),"top3_pool_cv":pool_ids[top_idx[2]],"top3_cosine":round(float(sims[top_idx[2]]),4),"top1_title":best.get("title",""),"top1_company":best.get("company",""),"title_match":tmatch,"company_match":cmatch,"decision":"map_to_existing" if dup else "keep_new"})
    excluded_pool_cv_ids = set()
    for row in dedupe_rows:
        if row["decision"] != "map_to_existing":
            continue
        matched_cv = pool_cvs.get(row["top1_pool_cv"])
        if matched_cv is None:
            continue
        matched_cv["split"] = "excluded_duplicate_cv"
        note = f"duplicate of {row['hired_cv_id']}"
        existing_notes = matched_cv.get("notes", "")
        if note not in existing_notes:
            matched_cv["notes"] = f"{existing_notes}; {note}".strip("; ")
        excluded_pool_cv_ids.add(matched_cv["doc_id"])
    cv_duplicates_excluded = len(excluded_pool_cv_ids)
    dedupe_df = pd.DataFrame(dedupe_rows)
    dedupe_df.to_csv(proc/"dedupe_report.csv", index=False)
    tables = out/"results"/"tables"
    tables.mkdir(parents=True, exist_ok=True)
    dedupe_df[dedupe_df.top1_cosine >= 0.80].to_csv(
        tables/"dedupe_near_duplicates_review.csv", index=False)

    # jd dedupe
    jd_dedupe=[]
    gt_ids=list(gt_jds.keys()); gt_texts=[gt_jds[i]["raw_text"] for i in gt_ids]
    un_texts=[u["raw_text"] for u in unlabelled]; un_ids=[u["doc_id"] for u in unlabelled]
    if gt_texts and un_texts:
        vec=TfidfVectorizer(max_features=5000, stop_words="english"); mat=vec.fit_transform(gt_texts+un_texts)
        sims=cosine_similarity(mat[len(gt_texts):], mat[:len(gt_texts)])
        for i,uid in enumerate(un_ids):
            j=int(np.argmax(sims[i])); sim=float(sims[i,j]); ex=sim>=0.90
            jd_dedupe.append({"unlabelled_jd_id":uid,"nearest_gt_jd":gt_ids[j],"cosine":round(sim,4),"exclude_from_training":bool(ex),"reason":"cosine>=0.90" if ex else "ok"})
    pd.DataFrame(jd_dedupe).to_csv(proc/"jd_dedupe_report.csv", index=False)
    exclude={r['unlabelled_jd_id'] for r in jd_dedupe if r.get('exclude_from_training')}
    for d in docs:
        if d['doc_id'] in exclude: d['split']='excluded_duplicate_jd'; d['notes']=(d.get('notes','')+'; near-duplicate of GT JD').strip('; ')

    # cv alignment
    align=[]
    for _,row in cv_xls.iterrows():
        ref=str(row.get('Ref','')); pdf=pool_cvs.get(ref); pdf_text=(pdf['raw_text'][:2000] if pdf else ''); x_title=str(row.get('Current title','') or ''); x_company=str(row.get('Current company','') or '')
        align.append({"ref":ref,"pdf_exists":ref in pool_cvs,"excel_title":x_title,"excel_company":x_company,"pdf_title":pdf['title'] if pdf else '',"title_in_pdf_text":norm_cmp(x_title) in norm_cmp(pdf_text) if x_title else False,"company_in_pdf_text":norm_cmp(x_company) in norm_cmp(pdf_text) if x_company else False,"match_ok":bool((norm_cmp(x_title) in norm_cmp(pdf_text)) or (norm_cmp(x_company) in norm_cmp(pdf_text)) or not x_title)})
    pd.DataFrame(align).to_csv(proc/"cv_alignment_report.csv", index=False)

    with open(proc/"documents.jsonl","w",encoding="utf-8") as f:
        for d in docs: f.write(json.dumps(d, ensure_ascii=False)+"\n")
    pd.DataFrame(manifest).drop_duplicates(subset=['path','doc_id']).to_csv(out/"data"/"raw_manifest.csv", index=False)
    jd_role_counts=Counter(d["role_family"] for d in docs
                           if d["doc_type"]=="gt_jd" and d.get("role_family"))
    cv_role_counts=Counter(d["role_family"] for d in docs
                           if d["doc_type"] in ("pool_cv","gt_cv") and d.get("role_family"))
    role_labels=sorted(set(jd_role_counts)|set(cv_role_counts))
    pd.DataFrame([{"label":label,"jd_header_count":jd_role_counts.get(label,0),
                   "inferred_cv_count":cv_role_counts.get(label,0),
                   "exists_on_jd_side":label in jd_role_counts,
                   "exists_on_cv_side":label in cv_role_counts,
                   "one_sided":(label in jd_role_counts) != (label in cv_role_counts)}
                  for label in role_labels]).to_csv(tables/"role_family_label_audit.csv", index=False)
    pool_cvs_total = sum(1 for d in docs if d['doc_type']=='pool_cv')
    pool_cvs_train = sum(1 for d in docs if d['doc_type']=='pool_cv' and d.get('split')=='train_pool')
    gt_cvs_count = sum(1 for d in docs if d['doc_type']=='gt_cv')
    summary={"pool_cvs":pool_cvs_train,"pool_cvs_total":pool_cvs_total,"gt_cvs":gt_cvs_count,"gt_jds":sum(1 for d in docs if d['doc_type']=='gt_jd'),"unlabelled_jds":sum(1 for d in docs if d['doc_type']=='unlabelled_jd'),"unique_candidates":pool_cvs_train+gt_cvs_count,"cv_duplicates_excluded":cv_duplicates_excluded,"jd_duplicates_excluded":len(exclude)}
    json.dump(summary, open(proc/"validation_summary.json","w"), indent=2)
    print(json.dumps(summary, indent=2))

if __name__ == "__main__":
    main()
