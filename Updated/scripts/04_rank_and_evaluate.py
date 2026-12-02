#!/usr/bin/env python3
import argparse, hashlib, json, math, random, sys
from pathlib import Path
import numpy as np, pandas as pd
from scipy import sparse
from sklearn.feature_extraction.text import TfidfTransformer
from sklearn.decomposition import TruncatedSVD
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "group assignment"))
from src.config import load_config, add_common_args

def cosine(a,b):
    return float(np.dot(a,b)/((np.linalg.norm(a)*np.linalg.norm(b))+1e-9))

def main():
    p=argparse.ArgumentParser(); add_common_args(p); args=p.parse_args(); cfg=load_config(args.config)
    out=Path(cfg['_out_dir']); proc=out/'data'/'processed'; tables=out/'results'/'tables'; tables.mkdir(parents=True, exist_ok=True)
    emb=pd.read_csv(proc/'document_embeddings.csv')
    docs=[json.loads(l) for l in open(proc/'documents.jsonl',encoding='utf-8')]
    docs_by_id={d['doc_id']:d for d in docs}
    gt=pd.read_csv(proc/'ground_truth.csv')
    jd_ext={d['doc_id']:d for d in [json.loads(l) for l in open(proc/'jd_extracted.jsonl',encoding='utf-8')]}
    cv_ext={d['doc_id']:d for d in [json.loads(l) for l in open(proc/'cv_extracted.jsonl',encoding='utf-8')]}
    clusters=pd.read_csv(proc/'keyword_clusters.csv')
    ktc_raw=json.load(open(proc/'keyword_to_cluster.json',encoding='utf-8'))
    ktc={str(k):int(v) for k,v in ktc_raw.items()}; ktc.update({str(k).lower():int(v) for k,v in ktc_raw.items()})
    clabel=dict(zip(clusters['cluster_id'].astype(int), clusters['canonical_label']))
    X_counts=sparse.load_npz(proc/'document_keyword_matrix.npz').toarray().astype(np.float32)
    idx_df=pd.read_csv(proc/'document_matrix_index.csv')
    id_to_row=dict(zip(idx_df['doc_id'], idx_df['row']))

    # FEEDBACK FIX: fit IDF on training corpus only (no GT JDs/hired CVs)
    train_mask_fit=np.array([(docs_by_id[d]['doc_type']=='pool_cv') or (docs_by_id[d]['doc_type']=='unlabelled_jd' and docs_by_id[d].get('split')=='train_jd') for d in idx_df['doc_id']])
    tfidf=TfidfTransformer(sublinear_tf=True, norm='l2')
    tfidf.fit(sparse.csr_matrix(X_counts)[train_mask_fit])
    X_tfidf=tfidf.transform(sparse.csr_matrix(X_counts)).toarray().astype(np.float32)
    svd=TruncatedSVD(n_components=min(32,X_tfidf.shape[1]-1), random_state=42)
    # Fit SVD on training rows only, then transform all rows (no held-out fitting)
    svd.fit(X_tfidf[train_mask_fit])
    X_svd=svd.transform(X_tfidf); X_svd=X_svd/(np.linalg.norm(X_svd,axis=1,keepdims=True)+1e-9)

    cand_ids=sorted([d['doc_id'] for d in docs if d['doc_type'] in ('pool_cv','gt_cv')])
    jd_ids=gt['jd_id'].tolist(); N=len(cand_ids)
    dim_cols=[c for c in emb.columns if c.startswith('dim_')]
    E={r['doc_id']:r[dim_cols].values.astype(np.float32) for _,r in emb.iterrows()}

    def must_set(jd_id):
        ext=jd_ext.get(jd_id,{}); s=set()
        for k in ext.get('must_have_keywords',[]) or []:
            cid=ktc.get(str(k)) or ktc.get(str(k).lower())
            if cid is not None: s.add(int(cid))
        return s
    def cv_set(cv_id):
        ext=cv_ext.get(cv_id,{}); s=set()
        for field in ['skills','tools_technologies','domains','certifications']:
            for k in ext.get(field) or []:
                cid=ktc.get(str(k)) or ktc.get(str(k).lower())
                if cid is not None: s.add(int(cid))
        return s
    must_sets={j:must_set(j) for j in jd_ids}; cv_sets={c:cv_set(c) for c in cand_ids}
    cand_role={c:docs_by_id[c].get('role_family') for c in cand_ids}; jd_role={j:docs_by_id[j].get('role_family') for j in jd_ids}

    rankings=[]; top10=[]; models=['M0_random','M1_tfidf','M2_svd32','M3_ae32','M4_ae_meta','M5_hybrid','M6_role_heuristic']
    rng=np.random.default_rng(42)
    for model in models:
        for jd_id in jd_ids:
            scores={}
            if model=='M0_random':
                perm=rng.permutation(cand_ids); order=list(perm)
                for rnk,cid in enumerate(perm,1): scores[cid]=1.0/rnk
            elif model=='M1_tfidf':
                qv=X_tfidf[id_to_row[jd_id]]
                for c in cand_ids: cv=X_tfidf[id_to_row[c]]; scores[c]=float(np.dot(qv,cv)/((np.linalg.norm(qv)*np.linalg.norm(cv))+1e-9))
            elif model=='M2_svd32':
                qv=X_svd[id_to_row[jd_id]]
                for c in cand_ids: scores[c]=cosine(qv,X_svd[id_to_row[c]])
            elif model=='M3_ae32':
                qv=E[jd_id]
                for c in cand_ids: scores[c]=cosine(qv,E[c])
            elif model=='M4_ae_meta':
                qv=E[jd_id]
                for c in cand_ids:
                    base=cosine(qv,E[c]); bonus=0.1 if cand_role.get(c) and cand_role.get(c)==jd_role.get(jd_id) else 0.0
                    scores[c]=0.7*base+0.3*bonus
            elif model=='M5_hybrid':
                qv=E[jd_id]; ms=must_sets.get(jd_id,set())
                for c in cand_ids:
                    base=cosine(qv,E[c]); cov=len(ms&cv_sets.get(c,set()))/len(ms) if ms else 0.0
                    scores[c]=0.8*base+0.2*cov
            elif model=='M6_role_heuristic':
                qv=E[jd_id]
                for c in cand_ids:
                    base=cosine(qv,E[c]); same=1.0 if cand_role.get(c) and cand_role.get(c)==jd_role.get(jd_id) else 0.0
                    scores[c]=same*10+base
            if model!='M0_random':
                # FEEDBACK FIX: deterministic hash tie-break, not lexicographic ID (avoids CAND-* bias)
                order=sorted(cand_ids, key=lambda c:(-round(float(scores[c]),6), int(hashlib.md5(c.encode()).hexdigest(),16)))
            hired=gt.loc[gt['jd_id']==jd_id,'hired_cv_id'].iloc[0]
            for rank,cid in enumerate(order,1):
                sc=float(scores[cid]) if model!='M0_random' else 1.0/rank
                rankings.append({'model':model,'jd_id':jd_id,'cv_id':cid,'rank':rank,'score':round(sc,6),'is_relevant':int(cid==hired)})
    rank_df=pd.DataFrame(rankings); rank_df.to_csv(proc/'rankings.csv', index=False)

    # top10
    for model in models:
        for jd_id in jd_ids:
            sub=rank_df[(rank_df.model==model)&(rank_df.jd_id==jd_id)].sort_values('rank').head(10)
            ms=must_sets.get(jd_id,set())
            for _,r in sub.iterrows():
                cid=r['cv_id']; cov_ids=ms&cv_sets.get(cid,set()); miss=list(ms-cov_ids)
                cov_names=[clabel.get(i,str(i)) for i in list(cov_ids)[:5]]; miss_names=[clabel.get(i,str(i)) for i in miss[:3]]
                reason=f"Matches {len(cov_ids)}/{len(ms)} must-have skills"
                if cov_names: reason+=f" ({', '.join(cov_names)})"
                if miss_names: reason+=f"; missing {', '.join(miss_names)}"
                ext=cv_ext.get(cid,{}); meta=docs_by_id.get(cid,{})
                reason+=f". Role family: {meta.get('role_family','')}. Score {float(r['score']):.3f}."
                top10.append({'model':model,'jd_id':jd_id,'rank':int(r['rank']),'cv_id':cid,'cv_title':ext.get('current_title') or meta.get('title'),'cv_company':ext.get('current_company') or meta.get('company'),'role_family':meta.get('role_family'),'score':float(r['score']),'is_relevant':int(r['is_relevant']),'must_have_matches':len(cov_ids),'missing_must_haves':'; '.join(miss_names),'reason':reason[:600]})
    pd.DataFrame(top10).to_csv(proc/'top10.csv', index=False)

    # metrics
    metric_rows=[]; summ=[]
    for model in models:
        for jd_id in jd_ids:
            sub=rank_df[(rank_df.model==model)&(rank_df.jd_id==jd_id)].sort_values('rank')
            rel=sub[sub.is_relevant==1]; rank=int(rel.iloc[0]['rank']) if len(rel) else 999
            hit1,hit5,hit10=int(rank<=1),int(rank<=5),int(rank<=10)
            rr=(1.0/rank) if rank<=10 else 0.0; ndcg=(1.0/math.log2(rank+1)) if rank<=10 else 0.0
            top1=sub.iloc[0]; hired=gt.loc[gt.jd_id==jd_id,'hired_cv_id'].iloc[0]; ms=must_sets.get(jd_id,set())
            cov=len(ms&cv_sets.get(hired,set()))/len(ms) if ms else 0.0
            metric_rows.append({'model':model,'jd_id':jd_id,'jd_title':gt.loc[gt.jd_id==jd_id,'jd_title'].iloc[0],'role_family':gt.loc[gt.jd_id==jd_id,'role_family'].iloc[0],'hired_cv_id':hired,'rank':rank,'score':float(rel.iloc[0]['score']) if len(rel) else None,'hit_at_1':hit1,'hit_at_5':hit5,'hit_at_10':hit10,'reciprocal_rank':rr,'ndcg_at_10':ndcg,'must_have_coverage_hired':round(cov,4),'top1_cv_id':top1['cv_id'],'top1_score':float(top1['score']),'score_margin':(float(rel.iloc[0]['score'])-float(top1['score'])) if len(rel) else None})
    mdf=pd.DataFrame(metric_rows); mdf.to_csv(proc/'metrics_per_query.csv', index=False)
    for model in models:
        sub=mdf[mdf.model==model]; n=len(sub); hits=int(sub['hit_at_10'].sum()); recall=hits/n if n else 0
        z=1.96; p=recall; denom=1+z*z/n; center=(p+z*z/(2*n))/denom; margin=z*math.sqrt((p*(1-p)+z*z/(4*n))/n)/denom
        vals=sub['hit_at_10'].values.astype(float); rngb=np.random.default_rng(42); boots=[rngb.choice(vals,size=n,replace=True).mean() for _ in range(10000)]
        summ.append({'model':model,'n_queries':n,'hits':hits,'recall_at_10':round(recall,6),'hit_at_1':round(float(sub.hit_at_1.mean()),6),'hit_at_5':round(float(sub.hit_at_5.mean()),6),'mrr_at_10':round(float(sub.reciprocal_rank.mean()),6),'ndcg_at_10':round(float(sub.ndcg_at_10.mean()),6),'precision_at_10':round(float(sub.hit_at_10.mean()/10.0),6),'wilson_ci_low':round(max(0,center-margin),6),'wilson_ci_high':round(min(1,center+margin),6),'bootstrap_ci_low':round(float(np.percentile(boots,2.5)),6),'bootstrap_ci_high':round(float(np.percentile(boots,97.5)),6)})
    sdf=pd.DataFrame(summ); sdf.to_csv(proc/'metrics_summary.csv', index=False)
    # Secondary: tech-focused subset (brief scopes the project to tech roles).
    tech_roles={'Data & AI','Engineering','Product'}
    tech=[]
    for model in models:
        sub=mdf[(mdf.model==model)&(mdf.role_family.isin(tech_roles))]
        n2=len(sub)
        if not n2: continue
        hits2=int(sub['hit_at_10'].sum()); rec2=hits2/n2
        vals2=sub['hit_at_10'].values.astype(float); rngt=np.random.default_rng(42)
        boots2=[rngt.choice(vals2,size=n2,replace=True).mean() for _ in range(10000)]
        tech.append({'model':model,'n_queries':n2,'hits':hits2,'recall_at_10':round(rec2,6),
                     'hit_at_1':round(float(sub.hit_at_1.mean()),6),'hit_at_5':round(float(sub.hit_at_5.mean()),6),
                     'mrr_at_10':round(float(sub.reciprocal_rank.mean()),6),
                     'bootstrap_ci_low':round(float(np.percentile(boots2,2.5)),6),
                     'bootstrap_ci_high':round(float(np.percentile(boots2,97.5)),6)})
    pd.DataFrame(tech).to_csv(proc/'metrics_tech_subset.csv', index=False)
    notes={'M0_random':'uniform random','M1_tfidf':'TF-IDF cosine (train-only IDF)','M2_svd32':'SVD-32 cosine (train-only IDF)','M3_ae32':'Primary AE-32 cosine (train-only IDF)','M4_ae_meta':'AE + metadata','M5_hybrid':'AE + must-have (exploratory)','M6_role_heuristic':'Role-family heuristic'}
    sdf.assign(notes=sdf['model'].map(notes))[['model','recall_at_10','hit_at_1','mrr_at_10','notes']].to_csv(proc/'ablation_results.csv', index=False)
    # random baseline empirical
    gt_map=dict(zip(gt.jd_id,gt.hired_cv_id)); emp=[]; rng2=np.random.default_rng(42)
    for _ in range(1000):
        h=0
        for jd_id in jd_ids:
            perm=rng2.permutation(cand_ids); rank=int(np.where(perm==gt_map[jd_id])[0][0])+1
            if rank<=10: h+=1
        emp.append(h/len(jd_ids))
    pd.DataFrame({'recall_at_10':emp}).to_csv(proc/'random_baseline.csv', index=False)
    print(sdf.to_string(index=False)); print('expected_random',10/N)
    # save idf fit info
    json.dump({'idf_fit':'train_only_no_gt','tie_break':'md5_hash_of_cv_id','n_candidates':N,'n_jds':len(jd_ids)}, open(proc/'ranking_config.json','w'), indent=2)

if __name__=='__main__': main()
