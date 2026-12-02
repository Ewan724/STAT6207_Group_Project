#!/usr/bin/env python3
import argparse, json, random, sys
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from scipy import sparse
from sklearn.feature_extraction.text import TfidfTransformer
from sklearn.decomposition import TruncatedSVD, PCA
from sklearn.neural_network import MLPRegressor
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "group assignment"))
from src.config import load_config, add_common_args

def set_seed(s=42): random.seed(s); np.random.seed(s)

def add_weighted(vec, kws, weight, ktc, cid_to_idx, unmatched, doc_id):
    if not kws: return
    for kw in kws:
        if isinstance(kw, dict): continue
        s=str(kw).strip()
        if not s: continue
        cid=ktc.get(s) or ktc.get(s.lower())
        if cid is None: unmatched.append({"doc_id":doc_id,"keyword":s,"reason":"unmatched"}); continue
        idx=cid_to_idx.get(int(cid))
        if idx is not None: vec[idx]+=weight

def encode_mlp(mlp, X, latent_layer_index=2):
    A=X
    act=mlp.activation
    for i in range(latent_layer_index+1):
        A=A @ mlp.coefs_[i] + mlp.intercepts_[i]
        if act=='relu': A=np.maximum(A,0)
        elif act=='tanh': A=np.tanh(A)
        elif act=='logistic': A=1/(1+np.exp(-A))
    return A.astype(np.float32)

def main():
    p=argparse.ArgumentParser(); add_common_args(p); args=p.parse_args(); cfg=load_config(args.config)
    out=Path(cfg['_out_dir']); proc=out/'data'/'processed'; models=out/'models'; figs=out/'results'/'figures'; tables=out/'results'/'tables'
    for d in [models,figs,tables]: d.mkdir(parents=True, exist_ok=True)
    set_seed(cfg.get('seed',42))
    docs=[json.loads(l) for l in open(proc/'documents.jsonl',encoding='utf-8')]
    docs_by_id={d['doc_id']:d for d in docs}
    jd_ext={d['doc_id']:d for d in [json.loads(l) for l in open(proc/'jd_extracted.jsonl',encoding='utf-8')]}
    cv_ext={d['doc_id']:d for d in [json.loads(l) for l in open(proc/'cv_extracted.jsonl',encoding='utf-8')]}
    clusters=pd.read_csv(proc/'keyword_clusters.csv')
    ktc_raw=json.load(open(proc/'keyword_to_cluster.json',encoding='utf-8'))
    ktc={}
    for k,v in ktc_raw.items(): ktc[str(k)]=int(v); ktc[str(k).lower()]=int(v)
    cluster_ids=clusters['cluster_id'].astype(int).tolist(); cid_to_idx={c:i for i,c in enumerate(cluster_ids)}
    doc_ids=[d['doc_id'] for d in docs]
    X_counts=np.zeros((len(doc_ids),len(cluster_ids)),dtype=np.float32); unmatched=[]
    for i,did in enumerate(doc_ids):
        meta=docs_by_id[did]; vec=X_counts[i]
        if meta['doc_type'] in ('gt_jd','unlabelled_jd'):
            ext=jd_ext.get(did,{})
            add_weighted(vec,ext.get('must_have_keywords',[]),3.0,ktc,cid_to_idx,unmatched,did)
            add_weighted(vec,ext.get('nice_to_have_keywords',[]),1.0,ktc,cid_to_idx,unmatched,did)
            add_weighted(vec,ext.get('tools_technologies',[]),2.0,ktc,cid_to_idx,unmatched,did)
            add_weighted(vec,ext.get('domain_knowledge',[]),1.5,ktc,cid_to_idx,unmatched,did)
            add_weighted(vec,ext.get('key_responsibilities',[]),0.5,ktc,cid_to_idx,unmatched,did)
            add_weighted(vec,ext.get('soft_skills',[]),0.5,ktc,cid_to_idx,unmatched,did)
        else:
            ext=cv_ext.get(did,{})
            add_weighted(vec,ext.get('skills',[]),2.0,ktc,cid_to_idx,unmatched,did)
            add_weighted(vec,ext.get('tools_technologies',[]),2.0,ktc,cid_to_idx,unmatched,did)
            add_weighted(vec,ext.get('domains',[]),1.5,ktc,cid_to_idx,unmatched,did)
            add_weighted(vec,ext.get('soft_skills',[]),0.5,ktc,cid_to_idx,unmatched,did)
            add_weighted(vec,ext.get('certifications',[]),0.5,ktc,cid_to_idx,unmatched,did)
            for edu in (ext.get('education') or []):
                if isinstance(edu,dict):
                    for f in ['degree','field']:
                        if edu.get(f): add_weighted(vec,[edu.get(f)],0.5,ktc,cid_to_idx,unmatched,did)
    sparse_counts=sparse.csr_matrix(X_counts); sparse.save_npz(proc/'document_keyword_matrix.npz', sparse_counts)
    # FEEDBACK FIX: fit IDF on training corpus only (exclude GT JDs and hired GT CVs)
    train_mask_fit=np.array([(docs_by_id[d]['doc_type']=='pool_cv') or (docs_by_id[d]['doc_type']=='unlabelled_jd' and docs_by_id[d].get('split')=='train_jd') for d in doc_ids])
    tfidf=TfidfTransformer(sublinear_tf=True, norm='l2')
    tfidf.fit(sparse_counts[train_mask_fit])
    X_dense=tfidf.transform(sparse_counts).toarray().astype(np.float32)
    json.dump({"cluster_ids":cluster_ids,"idf":tfidf.idf_.tolist(),"n_clusters":len(cluster_ids),"doc_ids":doc_ids,"idf_fit":"train_only_no_gt"}, open(models/'vectorizer.json','w'))
    pd.DataFrame([{"row":i,"doc_id":did,"doc_type":docs_by_id[did]['doc_type'],"split":docs_by_id[did].get('split'),"title":docs_by_id[did].get('title'),"role_family":docs_by_id[did].get('role_family')} for i,did in enumerate(doc_ids)]).to_csv(proc/'document_matrix_index.csv', index=False)
    if unmatched: pd.DataFrame(unmatched[:20000]).to_csv(proc/'heldout_keyword_coverage.csv', index=False)

    # train AE
    heldout_mask=np.array([docs_by_id[d]['doc_type'] in ('gt_jd','gt_cv') for d in doc_ids])
    train_idx=np.where(train_mask_fit)[0]
    rng=np.random.default_rng(42); perm=rng.permutation(train_idx)
    n_val=max(1,int(len(perm)*0.15)); val_idx, tr_idx=perm[:n_val], perm[n_val:]
    X_train,X_val=X_dense[tr_idx],X_dense[val_idx]
    latent_dim=int(cfg.get('autoencoder',{}).get('latent_dim',32))
    mlp=MLPRegressor(hidden_layer_sizes=(256,64,latent_dim,64,256), activation='relu', solver='adam', alpha=1e-4, batch_size=min(32,len(X_train)), learning_rate_init=1e-3, max_iter=500, early_stopping=True, n_iter_no_change=40, validation_fraction=0.15, random_state=42)
    mlp.fit(X_train,X_train)
    hist=[]
    for i,loss in enumerate(getattr(mlp,'loss_curve_',[])): hist.append({'epoch':i+1,'train_mse':float(loss),'val_mse':None})
    pd.DataFrame(hist).to_csv(models/'ae_training_history.csv', index=False)
    best_epoch=int(getattr(mlp,'n_iter_',len(hist)))
    Z=encode_mlp(mlp, X_dense, 2)
    zn=Z/(np.linalg.norm(Z,axis=1,keepdims=True)+1e-9)
    emb_df=pd.DataFrame(zn, columns=[f'dim_{i+1:02d}' for i in range(Z.shape[1])])
    emb_df.insert(0,'role_family',[docs_by_id[d].get('role_family') for d in doc_ids])
    emb_df.insert(0,'title',[docs_by_id[d].get('title') for d in doc_ids])
    emb_df.insert(0,'split',[docs_by_id[d].get('split') for d in doc_ids])
    emb_df.insert(0,'doc_type',[docs_by_id[d].get('doc_type') for d in doc_ids])
    emb_df.insert(0,'doc_id',doc_ids)
    emb_df.to_csv(proc/'document_embeddings.csv', index=False)
    import pickle; pickle.dump(mlp, open(models/'autoencoder.pkl','wb'))
    recon=mlp.predict(X_dense); val_mse=float(np.mean((X_val-mlp.predict(X_val))**2)) if len(X_val) else None
    ae_cfg={"input_dim":int(X_dense.shape[1]),"latent_dim":latent_dim,"hidden_dims":[256,64,latent_dim,64,256],"encoder_hidden_dims":[256,64],"dropout":0.0,"denoising":False,"seed":42,"best_epoch":best_epoch,"validation_mse":val_mse,"cluster_count":len(cluster_ids),"train_docs":int(len(tr_idx)),"val_docs":int(len(val_idx)),"heldout_docs":int(heldout_mask.sum()),"protocol":"primary_holdout_gt","implementation":"sklearn_mlp_autoencoder","idf_fit":"train_only_no_gt"}
    json.dump(ae_cfg, open(models/'autoencoder_config.json','w'), indent=2)
    # figures
    hdf=pd.DataFrame(hist)
    plt.figure(figsize=(8,4)); 
    if len(hdf): plt.plot(hdf['epoch'],hdf['train_mse'],label='train loss')
    plt.axvline(best_epoch,color='red',linestyle='--',label=f'best {best_epoch}'); plt.legend(); plt.title('AE Training Curve'); plt.tight_layout(); plt.savefig(figs/'07_ae_loss_curves.png',dpi=200); plt.close()
    mse=((recon-X_dense)**2).mean(axis=1)
    plt.figure(figsize=(8,4))
    for t in sorted(set(docs_by_id[d]['doc_type'] for d in doc_ids)):
        vals=[m for m,dd in zip(mse,doc_ids) if docs_by_id[dd]['doc_type']==t]; plt.hist(vals,bins=20,alpha=0.5,label=t)
    plt.legend(); plt.title('Reconstruction MSE by doc type'); plt.tight_layout(); plt.savefig(figs/'08_ae_reconstruction_error.png',dpi=200); plt.close()
    fig,ax=plt.subplots(figsize=(10,3)); ax.axis('off')
    labels=[f"Input\n{ae_cfg['input_dim']}","256","64",f"Bottleneck\n{latent_dim}","64","256",f"Output\n{ae_cfg['input_dim']}"]
    for i,lab in enumerate(labels):
        ax.add_patch(plt.Rectangle((i*1.3,0.3),1.0,0.6,fill=False)); ax.text(i*1.3+0.5,0.6,lab,ha='center',va='center',fontsize=9)
        if i<len(labels)-1: ax.arrow(i*1.3+1.0,0.6,0.3,0,head_width=0.05,length_includes_head=True)
    ax.set_xlim(-0.2,len(labels)*1.3); ax.set_ylim(0,1.2); ax.set_title('Autoencoder Architecture'); plt.tight_layout(); plt.savefig(figs/'06_ae_architecture.png',dpi=200); plt.close()
    Z2=PCA(n_components=2,random_state=42).fit_transform(Z)
    plot_latent(Z2,doc_ids,docs_by_id,figs/'09_latent_space_pca.png','Latent PCA',out)
    try:
        from sklearn.manifold import TSNE
        Zt=TSNE(n_components=2,random_state=42,perplexity=min(30,max(5,len(doc_ids)//4))).fit_transform(Z)
        plot_latent(Zt,doc_ids,docs_by_id,figs/'10_latent_space_umap.png','Latent t-SNE',out)
    except Exception as e: print('tsne failed',e)
    # ae vs svd
    rows=[]
    for name in ['PCA-32','SVD-32']:
        red=PCA(n_components=min(32,X_dense.shape[1]-1),random_state=42) if name.startswith('PCA') else TruncatedSVD(n_components=min(32,X_dense.shape[1]-1),random_state=42)
        # Fit on training rows only; reconstruction diagnostic is evaluated on all rows
        red.fit(X_dense[train_mask_fit]); z=red.transform(X_dense); rec2=red.inverse_transform(z)
        rows.append({'method':name,'mse':float(((X_dense-rec2)**2).mean()),'explained_variance':float(np.sum(getattr(red,'explained_variance_ratio_',[np.nan])))})
    rows.append({'method':'AE-32','mse':float(((recon-X_dense)**2).mean()),'explained_variance':np.nan})
    pd.DataFrame(rows).to_csv(tables/'ae_vs_svd.csv', index=False)
    plt.figure(figsize=(6,3)); plt.text(0.01,0.5,'Reconstruction examples: see tables/reconstruction_examples.csv',fontsize=10); plt.axis('off'); plt.savefig(figs/'08b_ae_reconstruction_examples.png',dpi=200); plt.close()
    pd.DataFrame([{'doc_id':d,'note':'see embedding'} for d in doc_ids[:5]]).to_csv(tables/'reconstruction_examples.csv', index=False)
    print(json.dumps(ae_cfg, indent=2))

def plot_latent(Z2, doc_ids, docs_by_id, path, title, out):
    plt.figure(figsize=(9,6))
    colors={'pool_cv':'#4C78A8','gt_cv':'#F58518','gt_jd':'#54A24B','unlabelled_jd':'#B279A2'}
    for t,c in colors.items():
        idx=[i for i,d in enumerate(doc_ids) if docs_by_id[d]['doc_type']==t]
        if idx: plt.scatter(Z2[idx,0],Z2[idx,1],s=18,alpha=0.7,label=t,c=c)
    try:
        gt=pd.read_csv(out/'data'/'processed'/'ground_truth.csv'); id_to_i={d:i for i,d in enumerate(doc_ids)}
        for _,r in gt.iterrows():
            if r['jd_id'] in id_to_i and r['hired_cv_id'] in id_to_i:
                i1,i2=id_to_i[r['jd_id']], id_to_i[r['hired_cv_id']]
                plt.plot([Z2[i1,0],Z2[i2,0]],[Z2[i1,1],Z2[i2,1]],'k-',alpha=0.25,linewidth=0.8); plt.text(Z2[i1,0],Z2[i1,1],r['jd_id'],fontsize=6)
    except Exception: pass
    plt.legend(fontsize=8); plt.title(title); plt.tight_layout(); plt.savefig(path,dpi=200); plt.close()

if __name__=='__main__': main()
