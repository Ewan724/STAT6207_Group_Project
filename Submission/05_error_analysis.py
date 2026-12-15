#!/usr/bin/env python3
import argparse, json, math, pickle, sys
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.config import load_config, add_common_args
from src.keywords import field_keywords, map_keyword
from src.llm import keyword_in_text

LIKELY_IMPROVEMENTS = {
    'E0_representation_oov': 'Improve unseen-term mapping and expand training cluster coverage.',
    'E3_extraction_miss': 'Review extraction validation for the source-grounded missed terms.',
    'E2_no_must_have_signal': 'Improve must-have extraction and confirm the JD requirements section.',
    'E4_hard_negative_lookalike': 'Audit the top-ranked lookalike and its must-have evidence.',
    'E1_must_have_coverage_low': 'Improve must-have recall or assess a shortlist coverage constraint.',
    'E6_domain_industry_mismatch': 'Review role-family normalization and domain-specific evidence.',
    'E8_label_noise_or_recruiter_context': 'Review the hire label and recruiter context for this pair.',
}

def classify_miss(query_cluster_count, hired_cluster_count, unmatched_share,
                 extraction_missed_terms, must_clusters, cov_top1, cov_hired,
                 role_top1, role_hired, role_jd):
    categories=[]
    if query_cluster_count<3 or hired_cluster_count<3 or unmatched_share>0.5:
        categories.append('E0_representation_oov')
    if extraction_missed_terms:
        categories.append('E3_extraction_miss')
    if not must_clusters:
        categories.append('E2_no_must_have_signal')
    if cov_top1>cov_hired+0.2:
        categories.append('E4_hard_negative_lookalike')
    if cov_hired<0.3:
        categories.append('E1_must_have_coverage_low')
    if role_top1==role_jd and role_hired!=role_jd:
        categories.append('E6_domain_industry_mismatch')
    return (categories[0] if categories else 'E8_label_noise_or_recruiter_context',
            categories[1] if len(categories)>1 else '')

def run_taxonomy_self_test():
    cases=[
        ((5,5,0.0,[],set(),0.0,0.0,'A','A','A'),'E2_no_must_have_signal'),
        ((2,5,0.0,[],set(),0.0,0.0,'A','A','A'),'E0_representation_oov'),
        ((5,5,0.0,[],{1,2},0.8,0.8,'A','A','A'),'E8_label_noise_or_recruiter_context'),
    ]
    for arguments,expected in cases:
        actual,_=classify_miss(*arguments)
        if actual!=expected:
            raise AssertionError(f'Expected {expected}, got {actual}')
    print('error taxonomy self-test passed (3 cases)')

def main():
    p=argparse.ArgumentParser(); add_common_args(p); p.add_argument('--self-test',action='store_true'); args=p.parse_args()
    if args.self_test:
        run_taxonomy_self_test()
        return
    cfg=load_config(args.config)
    out=Path(cfg['_out_dir']); proc=out/'data'/'processed'; figs=out/'results'/'figures'; tables=out/'results'/'tables'; res=out/'results'
    for d in [figs,tables,res]: d.mkdir(parents=True, exist_ok=True)
    with open(out/'models'/'keyword_mapper.pkl','rb') as mapper_file:
        mapper=pickle.load(mapper_file)
    threshold=float(mapper.get('threshold',cfg.get('keywords',{}).get('oov_threshold',0.60)))
    cv_weights=cfg.get('weights',{}).get('cv',{})
    rankings=pd.read_csv(proc/'rankings.csv'); metrics=pd.read_csv(proc/'metrics_per_query.csv'); top10=pd.read_csv(proc/'top10.csv')
    gt=pd.read_csv(proc/'ground_truth.csv'); docs={d['doc_id']:d for d in [json.loads(l) for l in open(proc/'documents.jsonl',encoding='utf-8')]}
    prior_error_path=tables/'error_analysis_before_g9.csv'
    prior_errors=pd.read_csv(prior_error_path) if prior_error_path.exists() else pd.DataFrame()
    jd_ext={d['doc_id']:d for d in [json.loads(l) for l in open(proc/'jd_extracted.jsonl',encoding='utf-8')]}
    cv_ext={d['doc_id']:d for d in [json.loads(l) for l in open(proc/'cv_extracted.jsonl',encoding='utf-8')]}
    mapping_log=pd.read_csv(proc/'heldout_keyword_coverage.csv')
    mapped_clusters_by_doc={doc_id:set(int(value) for value in group.cluster_id.dropna())
                            for doc_id,group in mapping_log.groupby('doc_id')}
    unmatched_share_by_doc={}
    for doc_id,group in mapping_log.groupby('doc_id'):
        unmatched_share_by_doc[doc_id]=float(group.mapping_type.isin(
            ['unmatched','unmatched_confusable']).mean()) if len(group) else 0.0
    clusters=pd.read_csv(proc/'keyword_clusters.csv'); ktc_raw=json.load(open(proc/'keyword_to_cluster.json'))
    ktc={str(k):int(v) for k,v in ktc_raw.items()}
    clabel=dict(zip(clusters['cluster_id'].astype(int), clusters['canonical_label']))
    def query_clusters(jd_id):
        return mapped_clusters_by_doc.get(jd_id,set())
    def get_set(doc_id,is_jd=True):
        s=set()
        if is_jd:
            for k in (jd_ext.get(doc_id,{}).get('must_have_keywords') or []):
                cid,_,_=map_keyword(k,ktc,mapper,threshold)
                if cid is not None: s.add(int(cid))
        else:
            s.update(mapped_clusters_by_doc.get(doc_id,set()))
        return s
    rows=[]; md=["# Error Analysis\n\nPrimary model: **M3 AE-32 cosine** (pre-registered by validation reconstruction loss; not tuned on test recall). Comparison: **M1 TF-IDF**.\n\nFeedback fixes applied: IDF fit on training corpus only (no GT JDs/hired CVs); tie-break uses deterministic hash of CV ID, not lexicographic ID.\n\n"]
    for _,g in gt.iterrows():
        jd=g['jd_id']; hired=g['hired_cv_id']; must=get_set(jd,True); rf_j=docs.get(jd,{}).get('role_family')
        for model in ['M1_tfidf','M3_ae32']:
            sub=rankings[(rankings.model==model)&(rankings.jd_id==jd)].sort_values('rank')
            hr=int(sub[sub.cv_id==hired].iloc[0]['rank']); hs=float(sub[sub.cv_id==hired].iloc[0]['score'])
            top1=sub.iloc[0]; t1=top1['cv_id']; t1s=float(top1['score'])
            cov_h=len(must&get_set(hired,False))/len(must) if must else 0
            cov_t1=len(must&get_set(t1,False))/len(must) if must else 0
            miss_h=[clabel.get(i,str(i)) for i in list(must-get_set(hired,False))[:5]]
            miss_t1=[clabel.get(i,str(i)) for i in list(must-get_set(t1,False))[:5]]
            rf_h=docs.get(hired,{}).get('role_family'); rf_t1=docs.get(t1,{}).get('role_family')
            extraction_missed_terms=[]
            categories=[]
            if hr>10:
                cv_source=docs.get(hired,{}).get('raw_text','') or ''
                for keyword in jd_ext.get(jd,{}).get('must_have_keywords') or []:
                    if not keyword_in_text(keyword,cv_source):
                        continue
                    cluster_id,_,_=map_keyword(keyword,ktc,mapper,threshold)
                    if cluster_id not in get_set(hired,False):
                        extraction_missed_terms.append(str(keyword))
                cv_mapping=mapping_log[mapping_log.doc_id==hired]
                unmatched_share=unmatched_share_by_doc.get(hired,0.0)
                primary_category,secondary_category=classify_miss(
                    len(query_clusters(jd)),len(get_set(hired,False)),unmatched_share,
                    extraction_missed_terms,must,cov_t1,cov_h,rf_t1,rf_h,rf_j)
            else:
                primary_category='hit'
                secondary_category=''
            rows.append({'model':model,'jd_id':jd,'jd_title':g['jd_title'],'role_family':g['role_family'],'hired_cv_id':hired,'hired_rank':hr,'hired_score':hs,'top1_cv_id':t1,'top1_title':docs.get(t1,{}).get('title'),'top1_score':t1s,'score_margin':hs-t1s,'must_have_coverage_hired':round(cov_h,4),'must_have_coverage_top1':round(cov_t1,4),'missing_must_haves_hired':'; '.join(miss_h),'missing_must_haves_top1':'; '.join(miss_t1),'role_family_match_hired':rf_h==rf_j,'role_family_match_top1':rf_t1==rf_j,'primary_failure_category':primary_category,'secondary_failure_category':secondary_category,'extraction_missed_terms':'; '.join(extraction_missed_terms),'unmatched_keyword_share_hired':unmatched_share_by_doc.get(hired,0.0),'comment':''})
        m3=[r for r in rows if r['jd_id']==jd and r['model']=='M3_ae32'][-1]
        status=f"**HIT** (rank {m3['hired_rank']})" if m3['hired_rank']<=10 else f"**MISS** (rank {m3['hired_rank']})"
        md.append(f"## {jd} — {g['jd_title']}\n- Ground truth: `{hired}` ({g['hired_cv_title']}, {g['hired_cv_company']}). AE-32: {status}, score {m3['hired_score']:.3f}.\n- Top-1: `{m3['top1_cv_id']}` {m3['top1_title']} (score {m3['top1_score']:.3f}, margin {m3['score_margin']:.3f}). Must-have cov hired/top1: {m3['must_have_coverage_hired']:.2f}/{m3['must_have_coverage_top1']:.2f}.\n")
        if m3['hired_rank']>10: md.append(f"- Primary failure: `{m3['primary_failure_category']}`. Missing must-haves (hired): {m3['missing_must_haves_hired'] or 'n/a'}. Likely improvement: {LIKELY_IMPROVEMENTS[m3['primary_failure_category']]}\n\n")
        else: md.append("- Hired candidate appears in shortlist; ranking supported by overlap, but recruiter context may differ.\n\n")
    err_df=pd.DataFrame(rows)
    if len(prior_errors):
        prior_m3=prior_errors[prior_errors.model=='M3_ae32'][
            ['jd_id','hired_rank','primary_failure_category']]
        current_m3=err_df[err_df.model=='M3_ae32'][
            ['jd_id','hired_rank','primary_failure_category']]
        taxonomy_changes=prior_m3.merge(
            current_m3,on='jd_id',how='outer',
            suffixes=('_before_g9','_after_g9'))
        before_miss=taxonomy_changes.hired_rank_before_g9>10
        after_miss=taxonomy_changes.hired_rank_after_g9>10
        taxonomy_changes['miss_status_changed']=before_miss!=after_miss
        taxonomy_changes['category_changed']=(before_miss&after_miss&(
            taxonomy_changes.primary_failure_category_before_g9
            !=taxonomy_changes.primary_failure_category_after_g9))
        taxonomy_changes.to_csv(tables/'g9_taxonomy_changes.csv',index=False)
    err_df.to_csv(proc/'error_analysis.csv', index=False)
    (err_df.groupby(['model','primary_failure_category']).size()
     .reset_index(name='count').to_csv(tables/'error_summary.csv', index=False))
    # AE vs TF-IDF
    comp=[]
    for _,g in gt.iterrows():
        jd=g['jd_id']; t=metrics[(metrics.jd_id==jd)&(metrics.model=='M1_tfidf')].iloc[0]; a=metrics[(metrics.jd_id==jd)&(metrics.model=='M3_ae32')].iloc[0]
        comp.append({'jd_id':jd,'tfidf_rank':int(t['rank']),'ae_rank':int(a['rank']),'delta':int(t['rank'])-int(a['rank']),'winner':'AE' if a['rank']<t['rank'] else ('TFIDF' if t['rank']<a['rank'] else 'tie'),'explanation':''})
    pd.DataFrame(comp).to_csv(tables/'ae_vs_tfidf.csv', index=False)
    # figs
    m3=err_df[(err_df.model=='M3_ae32') & (err_df.hired_rank>10)]
    cats=m3['primary_failure_category'].value_counts()
    plt.figure(figsize=(8,4))
    if len(cats): cats.plot(kind='bar', color='#E45756'); plt.ylabel('Count')
    else: plt.text(0.5,0.5,'No AE-32 misses at rank > 10',ha='center',va='center')
    plt.title('Miss failure categories (AE-32)'); plt.tight_layout(); plt.savefig(figs/'17_error_taxonomy.png',dpi=200); plt.close()
    cdf=pd.DataFrame(comp); x=np.arange(len(cdf))
    plt.figure(figsize=(max(8,len(cdf)*0.5),4)); plt.plot(x,cdf['tfidf_rank'],'o-',label='TF-IDF'); plt.plot(x,cdf['ae_rank'],'o-',label='AE'); plt.axhline(10,color='gray',linestyle='--'); plt.xticks(x,cdf['jd_id'],rotation=45); plt.gca().invert_yaxis(); plt.ylabel('Rank (lower better)'); plt.legend(); plt.title('Hired CV Rank: AE vs TF-IDF'); plt.tight_layout(); plt.savefig(figs/'16_ae_vs_tfidf_ranks.png',dpi=200); plt.close()
    # case studies
    for cid, outname in [('P01','18_case_study_P01.png'),('P02','18_case_study_P02.png'),('P04','18_case_study_P04.png'),('P07','18_case_study_P07.png'),('P08','18_case_study_P08.png'),('P10','18_case_study_P10.png'),('P11','18_case_study_P11.png'),('P20','18_case_study_P20.png'),('P27','18_case_study_P27.png')]:
        if cid in set(gt['jd_id']): plot_case(cid,gt,rankings,jd_ext,cv_ext,ktc,clabel,mapper,threshold,cv_weights,figs,outname)
    # extraction quality fig
    eq=proc/'extraction_quality.csv'
    if eq.exists():
        edf=pd.read_csv(eq)
        plt.figure(figsize=(8,4))
        if 'grounded_rate' in edf.columns and 'doc_type' in edf.columns:
            for dt,color in [('pool_cv','#4C78A8'),('gt_cv','#F58518'),('gt_jd','#54A24B'),('unlabelled_jd','#B279A2')]:
                v=edf.loc[edf.doc_type==dt,'grounded_rate'].dropna()
                if len(v): plt.hist(v,bins=15,alpha=0.5,label=dt,color=color)
            plt.legend(fontsize=8); plt.title('Keyword grounding rate by document type')
            plt.xlabel('Share of extracted keywords found in source text'); plt.ylabel('Document count')
        else:
            metric='precision' if 'precision' in edf.columns else None
            if metric:
                plt.hist(edf[metric].dropna(),bins=20,color='#72B7B2')
                plt.title(f'Extraction quality ({metric})'); plt.xlabel(metric); plt.ylabel('CV count')
            else:
                plt.text(0.01,0.5,'Extraction quality columns not recognised',fontsize=10); plt.axis('off')
        plt.tight_layout(); plt.savefig(figs/'20_extraction_quality.png',dpi=200); plt.close()
    else:
        plt.figure(figsize=(6,3)); plt.text(0.01,0.5,'Extraction quality not available',fontsize=10); plt.axis('off'); plt.savefig(figs/'20_extraction_quality.png',dpi=200); plt.close()
    rec_defaults=[
        {'priority':'P0','issue':'Must-have underweighting','fix':'Hybrid/filter by must-have coverage','impact':3,'effort':2,'related_categories':['E1_must_have_coverage_low','E2_no_must_have_signal','E4_hard_negative_lookalike']},
        {'priority':'P0','issue':'Extraction noise/missing skills','fix':'Stronger local model / second pass','impact':3,'effort':3,'related_categories':['E3_extraction_miss']},
        {'priority':'P1','issue':'Keyword merge errors','fix':'Ontology + manual review','impact':2,'effort':2,'related_categories':['E0_representation_oov']},
        {'priority':'P1','issue':'Missing recruiter filters','fix':'Location/language/seniority/years filters','impact':3,'effort':2,'related_categories':['E6_domain_industry_mismatch']},
        {'priority':'P1','issue':'Reconstruction not ranking-aware','fix':'Sentence embeddings/cross-encoder','impact':3,'effort':3,'related_categories':['E8_label_noise_or_recruiter_context']},
        {'priority':'P2','issue':'Small/labelled set growing','fix':'Collect more labelled pairs, learning-to-rank','impact':3,'effort':4,'related_categories':['E8_label_noise_or_recruiter_context']},
        {'priority':'P2','issue':'Domain/years not modelled','fix':'Structured features and calibration','impact':2,'effort':2,'related_categories':['E6_domain_industry_mismatch']},
        {'priority':'P2','issue':'Score interpretability','fix':'Evidence spans and calibrated reasons','impact':2,'effort':2,'related_categories':[]},
    ]
    m3_miss_counts=err_df[(err_df.model=='M3_ae32')&(err_df.hired_rank>10)].primary_failure_category.value_counts()
    for recommendation in rec_defaults:
        recommendation['n_misses_supporting']=sum(
            int(m3_miss_counts.get(category,0)) for category in recommendation.pop('related_categories'))
    recs=pd.DataFrame(rec_defaults)
    recs.to_csv(tables/'recommendations.csv', index=False)
    plt.figure(figsize=(6,4))
    for _,r in recs.iterrows(): plt.scatter(r['effort'],r['impact'],s=80); plt.text(r['effort']+0.05,r['impact']+0.02,r['priority'],fontsize=8)
    plt.xlabel('Effort'); plt.ylabel('Expected impact'); plt.title('Recommendation Matrix'); plt.xlim(0.5,4.5); plt.ylim(0.5,3.5); plt.tight_layout(); plt.savefig(figs/'19_recommendation_matrix.png',dpi=200); plt.close()
    md.append('\n## Recommendations\n\n| Priority | Issue | Proposed fix | M3 misses supporting | Effort |\n|---|---|---|---:|---:|\n')
    for _,r in recs.iterrows(): md.append(f"| {r['priority']} | {r['issue']} | {r['fix']} | {int(r['n_misses_supporting'])} | {r['effort']} |\n")
    md.append('\n## Limitations\n\n')
    for lim in [f"n={len(gt)} labelled queries with one relevant CV per JD; labels may be noisy.","Hired candidate not necessarily best on paper.","No salary/notice/location/language hard filters in baseline.","LLM extraction noise and PDF truncation may drop evidence.","Keyword clustering heuristic; over/under-merging possible.","AE trained on small corpus and optimises reconstruction, not ranking.","IDF fit on training corpus only (feedback fix); tie-break by deterministic hash (feedback fix).","Random baseline ~10/N; CIs wide with small n; no significance claims."]:
        md.append(f"- {lim}\n")
    (res/'error_analysis.md').write_text(''.join(md), encoding='utf-8')
    print('wrote error analysis')

def plot_case(jd_id,gt,rankings,jd_ext,cv_ext,ktc,clabel,mapper,threshold,cv_weights,figs,outname):
    sub=rankings[(rankings.model=='M3_ae32')&(rankings.jd_id==jd_id)].sort_values('rank').head(10)
    ext_j=jd_ext.get(jd_id,{})
    must=[]; 
    for k in ext_j.get('must_have_keywords',[]) or []:
        cid,_,_=map_keyword(k,ktc,mapper,threshold)
        if cid is not None: must.append(int(cid))
    must=list(dict.fromkeys(must))[:12] or [0]
    cvs=sub['cv_id'].tolist(); mat=np.zeros((len(cvs),len(must)))
    for i,c in enumerate(cvs):
        cset=set()
        ext_c=cv_ext.get(c,{})
        for field,weight in cv_weights.items():
            if float(weight)==0.0: continue
            for k in field_keywords(ext_c,field):
                cid,_,_=map_keyword(k,ktc,mapper,threshold)
                if cid is not None: cset.add(int(cid))
        for j,m in enumerate(must): mat[i,j]=1.0 if m in cset else 0.0
    plt.figure(figsize=(max(6,len(must)*0.6),4)); plt.imshow(mat,aspect='auto',cmap='Blues'); plt.colorbar(label='Present')
    plt.yticks(range(len(cvs)), [f"{r.cv_id}{'(H)' if r.is_relevant else ''}" for r in sub.itertuples()])
    plt.xticks(range(len(must)), [clabel.get(m,str(m))[:18] for m in must], rotation=45, ha='right', fontsize=8)
    plt.title(f'Case Study {jd_id}: Top-10 vs Must-have (AE-32)'); plt.tight_layout(); plt.savefig(figs/outname,dpi=200); plt.close()

if __name__=='__main__': main()
