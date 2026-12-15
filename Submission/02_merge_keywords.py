#!/usr/bin/env python3
import argparse, json, pickle, re, sys
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from sklearn.cluster import AgglomerativeClustering
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import TruncatedSVD
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.metrics import silhouette_score
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.config import load_config, add_common_args
from src.keywords import ALIAS, CONFUSABLE, CURATED, canon, field_keywords, lookup_cluster, nrm, split_confusable, train_mask

def main():
    p=argparse.ArgumentParser(); add_common_args(p); args=p.parse_args(); cfg=load_config(args.config)
    out=Path(cfg['_out_dir']); proc=out/'data'/'processed'; figs=out/'results'/'figures'; figs.mkdir(parents=True, exist_ok=True)
    docs={d['doc_id']:d for d in [json.loads(l) for l in open(proc/'documents.jsonl',encoding='utf-8')]}
    jd_docs=[json.loads(l) for l in open(proc/'jd_extracted.jsonl',encoding='utf-8')]
    cv_docs=[json.loads(l) for l in open(proc/'cv_extracted.jsonl',encoding='utf-8')]
    all_doc_ids=list(docs)
    train_ids={did for did, is_train in zip(all_doc_ids, train_mask(all_doc_ids, docs)) if is_train}
    records=[]
    def add(did,dt,field,kw,w,in_train):
        if isinstance(kw,dict): return
        s=str(kw or '').strip()
        if not s or len(s.split())>6: return
        records.append((did,dt,field,s,w,in_train))
    ablation_cfg=cfg.get('ablation',{})
    weights=(cfg.get('weights_v1',{}) if ablation_cfg.get('weights_variant','v2')=='v1'
             else cfg.get('weights',{}))
    alias_lookup=bool(ablation_cfg.get('alias_lookup',True))
    for d in jd_docs:
        did=d.get('doc_id'); it=did in train_ids
        for field,weight in weights.get('jd',{}).items():
            if float(weight)==0.0: continue
            for keyword in field_keywords(d,field):
                add(did,'jd',field,keyword,float(weight),it)
    for d in cv_docs:
        did=d.get('doc_id'); it=did in train_ids
        for field,weight in weights.get('cv',{}).items():
            if float(weight)==0.0: continue
            for keyword in field_keywords(d,field):
                add(did,'cv',field,keyword,float(weight),it)
    train_records=[r for r in records if r[5]]
    kw_docs=defaultdict(set); kw_freq=Counter(); kw_fields=defaultdict(set)
    for did,dt,field,kw,w,it in train_records:
        c=canon(kw) if alias_lookup else str(kw).strip()
        if not c: continue
        kw_docs[c].add(did); kw_freq[c]+=1; kw_fields[c].add(field)
    unique=list(kw_docs.keys())
    if not unique: print('no keywords', file=sys.stderr); sys.exit(1)
    vec=TfidfVectorizer(analyzer='char_wb', ngram_range=(3,5), min_df=1, sublinear_tf=True)
    X=vec.fit_transform(unique); ncomp=max(2,min(100,X.shape[1]-1,X.shape[0]-1))
    svd=TruncatedSVD(n_components=ncomp, random_state=42)
    emb=svd.fit_transform(X)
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
    full_member_cluster={member:int(cid) for cid,members in final.items() for member in members}
    validation_rng=np.random.default_rng(42)
    validation_count=max(1,int(round(len(unique)*0.10)))
    validation_indices=set(validation_rng.choice(len(unique),size=validation_count,replace=False).tolist())
    fit_indices=[i for i in range(len(unique)) if i not in validation_indices]
    validation_terms=[unique[i] for i in sorted(validation_indices)]
    fit_terms=[unique[i] for i in fit_indices]
    if set(fit_terms)&set(validation_terms):
        raise AssertionError('Validation keywords must be excluded from fit-only pipeline inputs')
    validation_vectorizer=TfidfVectorizer(analyzer='char_wb',ngram_range=(3,5),min_df=1,sublinear_tf=True)
    fit_matrix=validation_vectorizer.fit_transform(fit_terms)
    validation_components=max(2,min(100,fit_matrix.shape[1]-1,fit_matrix.shape[0]-1))
    validation_svd=TruncatedSVD(n_components=validation_components,random_state=42)
    fit_embeddings=validation_svd.fit_transform(fit_matrix)
    fit_embeddings=fit_embeddings/(np.linalg.norm(fit_embeddings,axis=1,keepdims=True)+1e-9)
    validation_embeddings=validation_svd.transform(validation_vectorizer.transform(validation_terms))
    validation_embeddings=validation_embeddings/(np.linalg.norm(validation_embeddings,axis=1,keepdims=True)+1e-9)
    fit_labels=AgglomerativeClustering(n_clusters=None,distance_threshold=best_t,
                                       metric='cosine',linkage='average').fit_predict(fit_embeddings)
    fit_raw_members=defaultdict(list)
    for term,label_id in zip(fit_terms,fit_labels):
        fit_raw_members[int(label_id)].append(term)
    fit_member_cluster={}
    fit_clusters={}
    fit_cluster_id=0
    for members in fit_raw_members.values():
        for split_members in split_confusable(members):
            fit_clusters[fit_cluster_id]=split_members
            for term in split_members:
                fit_member_cluster[term]=fit_cluster_id
            fit_cluster_id+=1
    validation_cluster_ids=sorted(fit_clusters)
    validation_centroids=[]
    for cluster_id in validation_cluster_ids:
        member_rows=[i for i,term in enumerate(fit_terms) if fit_member_cluster[term]==cluster_id]
        centroid=fit_embeddings[member_rows].mean(axis=0)
        centroid=centroid/(np.linalg.norm(centroid)+1e-9)
        validation_centroids.append(centroid)
    validation_centroids=np.vstack(validation_centroids)
    validation_similarities=validation_embeddings@validation_centroids.T
    validation_best=np.argmax(validation_similarities,axis=1)
    validation_scores=validation_similarities[np.arange(len(validation_terms)),validation_best]
    validation_predictions=np.asarray(validation_cluster_ids)[validation_best]
    reference_clusters=[]
    for term in validation_terms:
        full_cluster=full_member_cluster[term]
        reference_members=[member for member in final[full_cluster] if member!=term]
        overlap=Counter(fit_member_cluster[member] for member in reference_members
                        if member in fit_member_cluster)
        reference_clusters.append(max(overlap,key=lambda cluster:(overlap[cluster],-cluster))
                                  if overlap else None)
    has_reference=np.asarray([cluster is not None for cluster in reference_clusters])
    reference_values=np.asarray([-1 if cluster is None else cluster for cluster in reference_clusters])
    threshold_rows=[]
    for threshold in (0.3,0.4,0.5,0.6,0.7,0.8):
        accepted=validation_scores>=threshold
        agreement_mask=accepted&has_reference
        agreement=float(np.mean(validation_predictions[agreement_mask]==reference_values[agreement_mask])) if agreement_mask.any() else 0.0
        threshold_rows.append({'threshold':threshold,'agreement':agreement,
                               'coverage':float(accepted.mean()),
                               'n_with_reference':int(has_reference.sum()),
                               'n_covered_with_reference':int(agreement_mask.sum()),
                               'validation_keywords':len(validation_terms),'selected':False})
    qualified=[row for row in threshold_rows
               if row['agreement']>=0.90 and row['n_covered_with_reference']>0]
    if qualified:
        selected_threshold=min(row['threshold'] for row in qualified)
    else:
        selected_threshold=max(threshold_rows,key=lambda row:(row['agreement'],row['threshold']))['threshold']
    for row in threshold_rows:
        row['selected']=row['threshold']==selected_threshold
        row['selection_basis']='fit_only_reclustering_holdout'
    tables=out/'results'/'tables'; tables.mkdir(parents=True,exist_ok=True)
    pd.DataFrame(threshold_rows).to_csv(tables/'oov_threshold_selection.csv',index=False)
    full_cluster_ids=sorted(final)
    full_centroids=[]
    unique_index={term:i for i,term in enumerate(unique)}
    for cluster_id in full_cluster_ids:
        member_rows=[unique_index[term] for term in final[cluster_id] if term in unique_index]
        centroid=emb[member_rows].mean(axis=0)
        centroid=centroid/(np.linalg.norm(centroid)+1e-9)
        full_centroids.append(centroid)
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
        for m in ms:
            for key in (m, m.lower(), nrm(m)):
                ktc[key]=cid
    cdf=pd.DataFrame(rows).sort_values(['doc_frequency','size'],ascending=[False,False]).reset_index(drop=True)
    cdf.to_csv(proc/'keyword_clusters.csv', index=False)
    json.dump({k:int(v) for k,v in ktc.items()}, open(proc/'keyword_to_cluster.json','w'))
    cluster_rows_by_id={int(row['cluster_id']):row for row in rows}
    mapper={'vectorizer':vec,'svd':svd,'centroids':np.vstack(full_centroids),
            'cluster_ids':full_cluster_ids,'cluster_labels':[cluster_rows_by_id[cid]['canonical_label'] for cid in full_cluster_ids],
            'cluster_members':[cluster_rows_by_id[cid]['members'].split(' | ') for cid in full_cluster_ids],
            'threshold':selected_threshold,'training_keyword_count':len(unique),
            'fit_scope':'training_keywords_only'}
    models=out/'models'; models.mkdir(parents=True,exist_ok=True)
    with open(models/'keyword_mapper.pkl','wb') as mapper_file:
        pickle.dump(mapper,mapper_file)
    pd.DataFrame([{'raw_term':r,'canonical_term':c,'source':'curated','confidence':'high','notes':''} for r,c in CURATED]).to_csv(proc/'keyword_aliases.csv', index=False)
    # edges
    doc_clusters=defaultdict(set)
    for did,dt,field,kw,w,it in train_records:
        cid=lookup_cluster(kw,ktc,use_alias=alias_lookup)
        if cid is not None: doc_clusters[did].add(int(cid))
    ec=Counter()
    for did,cs in doc_clusters.items():
        cl=sorted(cs)
        for i in range(len(cl)):
            for j in range(i+1,len(cl)): ec[(cl[i],cl[j])]+=1
    pd.DataFrame([{'cluster_a':a,'cluster_b':b,'cooccurrence_docs':n} for (a,b),n in ec.items() if n>=2]).to_csv(proc/'keyword_edges.csv', index=False)
    try: sil=float(silhouette_score(emb, [lookup_cluster(k,ktc,use_alias=alias_lookup) for k in unique], metric='cosine')) if best_k>1 else None
    except Exception: sil=None
    weighted_fields=sorted({field for group in weights.values() for field,weight in group.items()
                            if float(weight)!=0.0})
    metrics={'cluster_count':len(cdf),'singleton_rate':float((cdf['size']==1).mean()) if len(cdf) else 0,'silhouette':sil,'mean_coherence':float(cdf['coherence'].mean()) if len(cdf) else None,'merge_accuracy_sampled':None,'distance_threshold':best_t,'unique_train_keywords':len(unique),'embedding_method':'char_tfidf_svd','weighted_fields':weighted_fields}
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
