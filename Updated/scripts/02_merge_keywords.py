#!/usr/bin/env python3
import argparse, json, re, sys
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from sklearn.cluster import AgglomerativeClustering
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import TruncatedSVD
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.metrics import silhouette_score
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "group assignment"))
from src.config import load_config, add_common_args

CURATED = [("js","JavaScript"),("javascript","JavaScript"),("ts","TypeScript"),("typescript","TypeScript"),("gcp","Google Cloud Platform"),("google cloud","Google Cloud Platform"),("aws","AWS"),("amazon web services","AWS"),("azure","Microsoft Azure"),("k8s","Kubernetes"),("kubernetes","Kubernetes"),("postgres","PostgreSQL"),("postgresql","PostgreSQL"),("mysql","MySQL"),("sql server","SQL Server"),("mssql","SQL Server"),("ml","Machine Learning"),("machine learning","Machine Learning"),("ai","Artificial Intelligence"),("artificial intelligence","Artificial Intelligence"),("nlp","Natural Language Processing"),("llm","Large Language Model"),("rag","Retrieval-Augmented Generation"),("ci/cd","CI/CD"),("cicd","CI/CD"),("devops","DevOps"),("node.js","Node.js"),("nodejs","Node.js"),("react.js","React"),("reactjs","React"),("vue.js","Vue.js"),("vuejs","Vue.js"),("next.js","Next.js"),("nextjs","Next.js"),("c#","C#"),("c++","C++"),(".net",".NET"),("dotnet",".NET"),("power bi","Power BI"),("powerbi","Power BI"),("excel","Excel"),("ms excel","Excel"),("ifrs","IFRS"),("gaap","US GAAP"),("us gaap","US GAAP"),("fp&a","FP&A"),("erp","ERP"),("wms","WMS"),("oms","OMS"),("crm","CRM"),("seo","SEO"),("sem","SEM"),("gtm","Go-to-Market"),("b2b","B2B"),("b2c","B2C"),("p&l","P&L"),("kpi","KPI"),("sla","SLA"),("api","API"),("sdk","SDK"),("etl","ETL"),("elt","ELT"),("dbt","dbt"),("sql","SQL"),("nosql","NoSQL"),("ui","UI"),("ux","UX"),("figma","Figma"),("jira","JIRA"),("agile","Agile"),("scrum","Scrum"),("spark","Apache Spark"),("airflow","Apache Airflow"),("tableau","Tableau")]
CONFUSABLE=[({"java"},{"javascript"}),({"c"},{"c++","c#"}),({"react"},{"react native"}),({"sql"},{"nosql"}),({"mysql"},{"sql server"}),({"azure"},{"aws","gcp"}),({"aws"},{"gcp"}),({"power bi"},{"tableau"}),({"wms"},{"oms"}),({"ui"},{"ux"})]

def nrm(s):
    s=str(s or '').lower().strip(); s=re.sub(r"\s+"," ",s); return s.strip(' -•,.;:()[]{}')
ALIAS={nrm(k):v for k,v in CURATED}
def canon(raw):
    n=nrm(raw)
    if not n: return None
    if n in ALIAS: return ALIAS[n]
    if n.endswith('s') and len(n)>4 and not n.endswith('ss'):
        b=n[:-1]
        if b in ALIAS: return ALIAS[b]
    return raw.strip()

def split_confusable(members):
    def toks(s): return set(re.split(r"[^a-z0-9#+.]+", s.lower()))-{''}
    groups=[members]
    for a_set,b_set in CONFUSABLE:
        new=[]
        for g in groups:
            ga,gb,other=[],[],[]
            for m in g:
                mt=toks(m)|{m.lower().strip()}
                in_a=any(x in mt or x in m.lower() for x in a_set); in_b=any(x in mt or x in m.lower() for x in b_set)
                if in_a and not in_b: ga.append(m)
                elif in_b and not in_a: gb.append(m)
                else: other.append(m)
            if ga and gb:
                (ga if len(ga)>=len(gb) else gb).extend(other); new.extend([ga,gb])
            else: new.append(g)
        groups=new
    return groups

def main():
    p=argparse.ArgumentParser(); add_common_args(p); args=p.parse_args(); cfg=load_config(args.config)
    out=Path(cfg['_out_dir']); proc=out/'data'/'processed'; figs=out/'results'/'figures'; figs.mkdir(parents=True, exist_ok=True)
    docs={d['doc_id']:d for d in [json.loads(l) for l in open(proc/'documents.jsonl',encoding='utf-8')]}
    jd_docs=[json.loads(l) for l in open(proc/'jd_extracted.jsonl',encoding='utf-8')]
    cv_docs=[json.loads(l) for l in open(proc/'cv_extracted.jsonl',encoding='utf-8')]
    train_ids={did for did,m in docs.items() if (m['doc_type']=='pool_cv' and m.get('split')=='train_pool') or (m['doc_type']=='unlabelled_jd' and m.get('split')=='train_jd')}
    records=[]
    def add(did,dt,field,kw,w,in_train):
        if isinstance(kw,dict): return
        s=str(kw or '').strip()
        if not s or len(s.split())>6: return
        records.append((did,dt,field,s,w,in_train))
    for d in jd_docs:
        did=d.get('doc_id'); it=did in train_ids
        for k in d.get('must_have_keywords',[]) or []: add(did,'jd','must_have_keywords',k,3.0,it)
        for k in d.get('nice_to_have_keywords',[]) or []: add(did,'jd','nice_to_have_keywords',k,1.0,it)
        for k in d.get('tools_technologies',[]) or []: add(did,'jd','tools_technologies',k,2.0,it)
        for k in d.get('domain_knowledge',[]) or []: add(did,'jd','domain_knowledge',k,1.5,it)
        for k in d.get('key_responsibilities',[]) or []: add(did,'jd','key_responsibilities',k,0.5,it)
    for d in cv_docs:
        did=d.get('doc_id'); it=did in train_ids
        for k in d.get('skills',[]) or []: add(did,'cv','skills',k,2.0,it)
        for k in d.get('tools_technologies',[]) or []: add(did,'cv','tools_technologies',k,2.0,it)
        for k in d.get('domains',[]) or []: add(did,'cv','domains',k,1.5,it)
        for k in d.get('soft_skills',[]) or []: add(did,'cv','soft_skills',k,0.5,it)
        for k in d.get('certifications',[]) or []: add(did,'cv','certifications',k,0.5,it)
    train_records=[r for r in records if r[5]]
    kw_docs=defaultdict(set); kw_freq=Counter(); kw_fields=defaultdict(set)
    for did,dt,field,kw,w,it in train_records:
        c=canon(kw); 
        if not c: continue
        kw_docs[c].add(did); kw_freq[c]+=1; kw_fields[c].add(field)
    unique=list(kw_docs.keys())
    if not unique: print('no keywords', file=sys.stderr); sys.exit(1)
    vec=TfidfVectorizer(analyzer='char_wb', ngram_range=(3,5), min_df=1, sublinear_tf=True)
    X=vec.fit_transform(unique); ncomp=max(2,min(100,X.shape[1]-1,X.shape[0]-1))
    emb=TruncatedSVD(n_components=ncomp, random_state=42).fit_transform(X)
    emb=emb/(np.linalg.norm(emb,axis=1,keepdims=True)+1e-9)
    best_labels,best_t,best_k=None,0.35,0
    for t in [0.25,0.3,0.35,0.4,0.45]:
        lab=AgglomerativeClustering(n_clusters=None,distance_threshold=t,metric='cosine',linkage='average').fit_predict(emb)
        k=len(set(lab))
        if 100<=k<=200: best_labels,best_t,best_k=lab,t,k; break
    if best_labels is None:
        for t in [0.25,0.3,0.35,0.4,0.45,0.5]:
            lab=AgglomerativeClustering(n_clusters=None,distance_threshold=t,metric='cosine',linkage='average').fit_predict(emb)
            k=len(set(lab)); 
            if best_labels is None or abs(k-150)<abs(best_k-150): best_labels,best_t,best_k=lab,t,k
    cluster_members=defaultdict(list)
    for kw,lab in zip(unique,best_labels): cluster_members[int(lab)].append(kw)
    final={}; nid=0
    for lab,members in cluster_members.items():
        for g in split_confusable(members): final[nid]=g; nid+=1
    freq_map={k:len(kw_docs[k]) for k in unique}; tot_map={k:kw_freq[k] for k in unique}
    rows=[]; ktc={}
    for cid,members in final.items():
        ms=sorted(members,key=lambda x:(-freq_map.get(x,0),x.lower()))
        label=ms[0]
        for m in ms:
            if nrm(m) in ALIAS: label=ALIAS[nrm(m)]; break
        idxs=[unique.index(m) for m in ms if m in unique]
        coh=1.0
        if len(idxs)>=2:
            sim=cosine_similarity(emb[idxs]); coh=float((sim.sum()-len(idxs))/(len(idxs)*(len(idxs)-1)))
        rows.append({'cluster_id':cid,'canonical_label':label,'definition':'','members':' | '.join(ms),'size':len(ms),'doc_frequency':sum(freq_map.get(m,0) for m in ms),'total_frequency':sum(tot_map.get(m,0) for m in ms),'coherence':round(coh,4),'merge_method':'agglomerative_char_tfidf_svd','confidence':'medium'})
        for m in ms: ktc[m]=cid; ktc[nrm(m)]=cid
    cdf=pd.DataFrame(rows).sort_values(['doc_frequency','size'],ascending=[False,False]).reset_index(drop=True)
    cdf.to_csv(proc/'keyword_clusters.csv', index=False)
    json.dump({k:int(v) for k,v in ktc.items()}, open(proc/'keyword_to_cluster.json','w'))
    pd.DataFrame([{'raw_term':r,'canonical_term':c,'source':'curated','confidence':'high','notes':''} for r,c in CURATED]).to_csv(proc/'keyword_aliases.csv', index=False)
    # edges
    doc_clusters=defaultdict(set)
    for did,dt,field,kw,w,it in train_records:
        c=canon(kw); cid=ktc.get(c) or ktc.get(nrm(c))
        if cid is not None: doc_clusters[did].add(int(cid))
    ec=Counter()
    for did,cs in doc_clusters.items():
        cl=sorted(cs)
        for i in range(len(cl)):
            for j in range(i+1,len(cl)): ec[(cl[i],cl[j])]+=1
    pd.DataFrame([{'cluster_a':a,'cluster_b':b,'cooccurrence_docs':n} for (a,b),n in ec.items() if n>=2]).to_csv(proc/'keyword_edges.csv', index=False)
    try: sil=float(silhouette_score(emb, [ktc.get(k,0) for k in unique], metric='cosine')) if best_k>1 else None
    except Exception: sil=None
    metrics={'cluster_count':len(cdf),'singleton_rate':float((cdf['size']==1).mean()) if len(cdf) else 0,'silhouette':sil,'mean_coherence':float(cdf['coherence'].mean()) if len(cdf) else None,'merge_accuracy_sampled':None,'distance_threshold':best_t,'unique_train_keywords':len(unique),'embedding_method':'char_tfidf_svd'}
    json.dump(metrics, open(proc/'cluster_metrics.json','w'), indent=2)
    # figures
    top=cdf.sort_values('doc_frequency',ascending=False).head(30)
    plt.figure(figsize=(12,6)); plt.barh(range(len(top))[::-1], top['doc_frequency']); plt.yticks(range(len(top))[::-1], top['canonical_label'], fontsize=8); plt.xlabel('Document frequency'); plt.title('Top 30 Keyword Clusters'); plt.tight_layout(); plt.savefig(figs/'04_keyword_cluster_sizes.png', dpi=200); plt.close()
    multi=cdf[cdf['size']>1].sort_values('size',ascending=False).head(20)
    fig,ax=plt.subplots(figsize=(12,8)); ax.axis('off')
    rows2=[[r['canonical_label'], ', '.join(r['members'].split(' | ')[:5])] for _,r in multi.iterrows()]
    if rows2: t=ax.table(cellText=rows2,colLabels=['Canonical','Merged Variants'],loc='center',cellLoc='left'); t.auto_set_font_size(False); t.set_fontsize(8); t.scale(1,1.4)
    ax.set_title('Keyword Merge Examples'); plt.tight_layout(); plt.savefig(figs/'05_keyword_merge_examples.png', dpi=200); plt.close()
    try:
        import networkx as nx
        G=nx.Graph(); top_ids=set(cdf.sort_values('doc_frequency',ascending=False).head(40)['cluster_id'].astype(int))
        label={int(r.cluster_id):r.canonical_label for r in cdf.itertuples()}; freq={int(r.cluster_id):int(r.doc_frequency) for r in cdf.itertuples()}
        for _,e in pd.read_csv(proc/'keyword_edges.csv').iterrows():
            a,b=int(e.cluster_a),int(e.cluster_b)
            if a in top_ids and b in top_ids: G.add_edge(a,b,weight=int(e.cooccurrence_docs))
        for n in top_ids: G.add_node(n)
        pos=nx.spring_layout(G,seed=42,k=1.2); plt.figure(figsize=(12,9))
        nx.draw_networkx_edges(G,pos,alpha=0.2); nx.draw_networkx_nodes(G,pos,node_size=[max(50,freq.get(n,1)*8) for n in G.nodes],node_color='#4C78A8',alpha=0.8)
        top20=sorted(G.nodes,key=lambda n:freq.get(n,0),reverse=True)[:20]
        nx.draw_networkx_labels(G,pos,labels={n:label.get(n,str(n)) for n in top20},font_size=7)
        plt.title('Keyword Cluster Co-occurrence Network'); plt.axis('off'); plt.tight_layout(); plt.savefig(figs/'03_keyword_cluster_network.png', dpi=200); plt.close()
    except Exception as e: print('network failed',e)
    top25=cdf.sort_values('doc_frequency',ascending=False).head(25)
    plt.figure(figsize=(10,8)); plt.barh(range(len(top25))[::-1], top25['doc_frequency'], color='#72B7B2'); plt.yticks(range(len(top25))[::-1], top25['canonical_label'], fontsize=8); plt.title('Top 25 Keyword Clusters'); plt.tight_layout(); plt.savefig(figs/'05b_keyword_coverage_heatmap.png', dpi=200); plt.close()
    # QA samples
    qa=[]
    for _,r in cdf.sort_values('size',ascending=False).head(20).iterrows(): qa.append({'sample_type':'largest','cluster_id':int(r.cluster_id),'label':r.canonical_label,'members':r.members,'judgement':'needs_review','notes':''})
    for _,r in cdf.sort_values('coherence').head(20).iterrows(): qa.append({'sample_type':'lowest_coherence','cluster_id':int(r.cluster_id),'label':r.canonical_label,'members':r.members,'judgement':'needs_review','notes':''})
    pd.DataFrame(qa).to_csv(proc/'cluster_qa.csv', index=False)
    print(json.dumps(metrics, indent=2))

if __name__=='__main__': main()
