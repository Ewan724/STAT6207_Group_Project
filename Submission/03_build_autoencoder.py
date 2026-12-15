#!/usr/bin/env python3
import argparse, copy, json, random, sys
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from scipy import sparse
from sklearn.feature_extraction.text import TfidfTransformer
from sklearn.decomposition import TruncatedSVD, PCA
from sklearn.neural_network import MLPRegressor
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.config import load_config, add_common_args
from src.keywords import field_keywords, lookup_cluster, map_keyword, train_mask

def set_seed(s=42): random.seed(s); np.random.seed(s)

def add_weighted(vec, kws, weight, ktc, cid_to_idx, mapping_rows, doc_id, doc_type,
                 clabel, mapper, threshold, unmatched, baseline_rows,
                 alias_lookup=True,oov_mapping=True):
    if not kws: return
    for kw in kws:
        if isinstance(kw, dict): continue
        s=str(kw).strip()
        if not s: continue
        baseline_cluster=lookup_cluster(s,ktc,use_alias=alias_lookup)
        baseline_rows.append({'doc_id':doc_id,'doc_type':doc_type,
                      'mapping_type':'exact' if baseline_cluster is not None else 'unmatched'})
        cid,mapping_type,similarity=map_keyword(s,ktc,mapper,threshold,
                            alias_lookup=alias_lookup,
                            oov_mapping=oov_mapping)
        mapping_rows.append({"doc_id":doc_id,"doc_type":doc_type,"keyword":s,
                     "mapping_type":mapping_type,"cluster_id":cid,
                     "cluster_label":clabel.get(cid),"similarity":round(similarity,6)})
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

def train_autoencoder(X_dense, train_mask_fit, cfg):
    settings=cfg.get('autoencoder',{})
    implementation=settings.get('impl','sklearn')
    if implementation!='sklearn':
        raise NotImplementedError(f"Unsupported autoencoder implementation: {implementation}")
    seed=int(cfg.get('seed',42))
    training_indices=np.flatnonzero(train_mask_fit)
    permutation=np.random.default_rng(seed).permutation(training_indices)
    validation_count=max(1,int(len(permutation)*0.15))
    val_idx=permutation[:validation_count]
    train_idx=permutation[validation_count:]
    if not len(train_idx):
        raise ValueError('Autoencoder training split has no training rows')
    X_train,X_val=X_dense[train_idx],X_dense[val_idx]
    candidates=settings.get('candidate_configs') or [{
        'hidden_dims':settings.get('hidden_dims',[128]),
        'latent_dim':settings.get('latent_dim',32),
        'latent_activation':'tanh',
        'input_noise':settings.get('input_noise',0.0),
    }]
    candidate_results=[]
    selection_rows=[]
    effective_candidates={}
    max_epochs=int(settings.get('max_epochs',500))
    patience=int(settings.get('patience',40))
    learning_rate=float(settings.get('lr',1e-3))
    weight_decay=float(settings.get('weight_decay',1e-4))
    batch_size=int(settings.get('batch_size',16))
    for candidate_index,candidate in enumerate(candidates):
        hidden_dims=[int(size) for size in candidate.get('hidden_dims',settings.get('hidden_dims',[128]))]
        latent_dim=int(candidate.get('latent_dim',settings.get('latent_dim',32)))
        input_noise=float(candidate.get('input_noise',settings.get('input_noise',0.0)))
        requested_activation=str(candidate.get('latent_activation','tanh'))
        effective_activation='tanh'
        effective_key=(tuple(hidden_dims),latent_dim,effective_activation,input_noise)
        if effective_key in effective_candidates:
            selection_rows.append({
                'candidate_index':candidate_index,'hidden_dims':hidden_dims,
                'latent_dim':latent_dim,'requested_latent_activation':requested_activation,
                'effective_latent_activation':effective_activation,'input_noise':input_noise,
                'best_val_mse':np.nan,'best_epoch':np.nan,'epochs_trained':0,
                'status':'skipped_duplicate_under_sklearn',
                'duplicate_of':effective_candidates[effective_key],'selected':False,
            })
            continue
        effective_candidates[effective_key]=candidate_index
        model=MLPRegressor(
            hidden_layer_sizes=tuple(hidden_dims+[latent_dim]+list(reversed(hidden_dims))),
            activation='tanh',solver='adam',alpha=weight_decay,
            batch_size=min(batch_size,len(X_train)),learning_rate_init=learning_rate,
            max_iter=1,early_stopping=False,warm_start=True,random_state=seed,
        )
        noise_rng=np.random.default_rng(seed+candidate_index)
        best_state=None
        best_val_mse=float('inf')
        best_epoch=0
        epochs_without_improvement=0
        history=[]
        for epoch in range(1,max_epochs+1):
            if input_noise:
                keep_mask=noise_rng.random(X_train.shape)>=input_noise
                X_noisy=X_train*keep_mask
            else:
                X_noisy=X_train
            model.partial_fit(X_noisy,X_train)
            train_mse=float(np.mean((model.predict(X_train)-X_train)**2))
            val_mse=float(np.mean((model.predict(X_val)-X_val)**2))
            history.append({'candidate_index':candidate_index,'epoch':epoch,
                            'train_mse':train_mse,'val_mse':val_mse})
            if val_mse<best_val_mse:
                best_val_mse=val_mse
                best_epoch=epoch
                best_state=(copy.deepcopy(model.coefs_),copy.deepcopy(model.intercepts_))
                epochs_without_improvement=0
            else:
                epochs_without_improvement+=1
            if epochs_without_improvement>=patience:
                break
        model.coefs_,model.intercepts_=best_state
        result={
            'candidate_index':candidate_index,
            'hidden_dims':hidden_dims,
            'latent_dim':latent_dim,
            'requested_latent_activation':requested_activation,
            'effective_latent_activation':effective_activation,
            'input_noise':input_noise,
            'best_val_mse':best_val_mse,
            'best_epoch':best_epoch,
            'epochs_trained':len(history),
            'model':model,
            'history':history,
        }
        candidate_results.append(result)
        selection_rows.append({key:value for key,value in result.items()
                               if key not in ('model','history')}
                              | {'status':'trained','duplicate_of':None,'selected':False})
    selected=min(candidate_results,key=lambda result:result['best_val_mse'])
    selection=pd.DataFrame(selection_rows)
    selection.loc[selection.candidate_index==selected['candidate_index'],'selected']=True
    selected_config={key:selected[key] for key in (
        'hidden_dims','latent_dim','input_noise','effective_latent_activation',
        'requested_latent_activation')}
    selected_config['latent_activation']=selected_config.pop('effective_latent_activation')
    selected_config['selected_by']='val_reconstruction_mse'
    history=pd.DataFrame(selected['history'])
    return (selected['model'],history,selection,selected_config,train_idx,val_idx,
            selected['best_epoch'],selected['best_val_mse'])

def train_legacy_v1_autoencoder(X_dense,train_mask_fit,cfg):
    seed=int(cfg.get('seed',42))
    training_indices=np.flatnonzero(train_mask_fit)
    permutation=np.random.default_rng(seed).permutation(training_indices)
    validation_count=max(1,int(len(permutation)*0.15))
    val_idx=permutation[:validation_count]
    train_idx=permutation[validation_count:]
    model=MLPRegressor(hidden_layer_sizes=(256,64,32,64,256),activation='relu',
                       solver='adam',alpha=1e-4,batch_size=min(32,len(train_idx)),
                       learning_rate_init=1e-3,max_iter=500,early_stopping=True,
                       validation_fraction=0.15,n_iter_no_change=40,random_state=seed)
    model.fit(X_dense[train_idx],X_dense[train_idx])
    val_mse=float(np.mean((model.predict(X_dense[val_idx])-X_dense[val_idx])**2))
    selected_config={'hidden_dims':[256,64],'latent_dim':32,'input_noise':0.0,
                     'requested_latent_activation':'relu','latent_activation':'relu',
                     'selected_by':'legacy_v1_reference'}
    selection=pd.DataFrame([{'candidate_index':0,'hidden_dims':[256,64],'latent_dim':32,
                             'requested_latent_activation':'relu','effective_latent_activation':'relu',
                             'input_noise':0.0,'best_val_mse':val_mse,'best_epoch':int(model.n_iter_),
                             'epochs_trained':int(model.n_iter_),'status':'legacy_v1_reference',
                             'duplicate_of':None,'selected':True}])
    return model,selection,selected_config,train_idx,val_idx,int(model.n_iter_),val_mse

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
    for k,v in ktc_raw.items(): ktc[str(k)]=int(v)
    cluster_ids=clusters['cluster_id'].astype(int).tolist(); cid_to_idx={c:i for i,c in enumerate(cluster_ids)}
    clabel=dict(zip(clusters['cluster_id'].astype(int),clusters['canonical_label']))
    import pickle
    with open(models/'keyword_mapper.pkl','rb') as mapper_file:
        mapper=pickle.load(mapper_file)
    threshold=float(mapper.get('threshold',cfg.get('keywords',{}).get('oov_threshold',0.60)))
    doc_ids=[d['doc_id'] for d in docs]
    mapping_rows=[]
    baseline_rows=[]
    X_counts=np.zeros((len(doc_ids),len(cluster_ids)),dtype=np.float32); unmatched=[]
    ablation_cfg=cfg.get('ablation',{})
    weights=(cfg.get('weights_v1',{}) if ablation_cfg.get('weights_variant','v2')=='v1'
             else cfg.get('weights',{}))
    alias_lookup=bool(ablation_cfg.get('alias_lookup',True))
    oov_mapping=bool(ablation_cfg.get('oov_mapping',True))
    for i,did in enumerate(doc_ids):
        meta=docs_by_id[did]; vec=X_counts[i]
        if meta['doc_type'] in ('gt_jd','unlabelled_jd'):
            ext=jd_ext.get(did,{})
            field_weights=weights.get('jd',{})
        else:
            ext=cv_ext.get(did,{})
            field_weights=weights.get('cv',{})
        for field,weight in field_weights.items():
            if float(weight)==0.0: continue
            add_weighted(vec,field_keywords(ext,field),float(weight),ktc,cid_to_idx,
                         mapping_rows,did,meta['doc_type'],clabel,mapper,threshold,
                         unmatched,baseline_rows,alias_lookup,oov_mapping)
    sparse_counts=sparse.csr_matrix(X_counts); sparse.save_npz(proc/'document_keyword_matrix.npz', sparse_counts)
    # Fit IDF on the shared training population only.
    train_mask_fit=np.array(train_mask(doc_ids,docs_by_id))
    tfidf=TfidfTransformer(sublinear_tf=True, norm='l2')
    tfidf.fit(sparse_counts[train_mask_fit])
    X_dense=tfidf.transform(sparse_counts).toarray().astype(np.float32)
    json.dump({"cluster_ids":cluster_ids,"idf":tfidf.idf_.tolist(),"n_clusters":len(cluster_ids),"doc_ids":doc_ids,"idf_fit":"train_only_no_gt"}, open(models/'vectorizer.json','w'))
    pd.DataFrame([{"row":i,"doc_id":did,"doc_type":docs_by_id[did]['doc_type'],"split":docs_by_id[did].get('split'),"title":docs_by_id[did].get('title'),"role_family":docs_by_id[did].get('role_family')} for i,did in enumerate(doc_ids)]).to_csv(proc/'document_matrix_index.csv', index=False)
    coverage_path=proc/'heldout_keyword_coverage.csv'
    f3_table_path=tables/'f3_unmatched_before_after.csv'
    v1_train_unmatched=None
    if f3_table_path.exists():
        prior_f3=pd.read_csv(f3_table_path)
        v1_rows=prior_f3[prior_f3.version=='v1_before_f3']
        if len(v1_rows): v1_train_unmatched=int(v1_rows.training_unmatched.iloc[0])
    if v1_train_unmatched is None and coverage_path.exists():
        prior_coverage=pd.read_csv(coverage_path)
        if 'reason' in prior_coverage.columns and 'doc_id' in prior_coverage.columns:
            train_doc_ids={did for did,is_train in zip(doc_ids,train_mask_fit) if is_train}
            v1_train_unmatched=int(prior_coverage.doc_id.isin(train_doc_ids).sum())
    coverage_columns=['doc_id','doc_type','keyword','mapping_type','cluster_id','cluster_label','similarity']
    pd.DataFrame(mapping_rows,columns=coverage_columns).to_csv(coverage_path,index=False)
    mapping_frame=pd.DataFrame(mapping_rows,columns=coverage_columns)
    unmatched_confusable_counts=(mapping_frame[mapping_frame.mapping_type=='unmatched_confusable']
                                 .groupby('doc_type').size().to_dict())
    confusable_doc_types=sorted({doc['doc_type'] for doc in docs
                                 if doc['doc_type'] in ('gt_cv','pool_cv','gt_jd','unlabelled_jd')})
    pd.DataFrame([{'doc_type':doc_type,
                   'unmatched_confusable_count':int(unmatched_confusable_counts.get(doc_type,0))}
                  for doc_type in confusable_doc_types]).to_csv(
        tables/'unmatched_confusable_by_doc_type.csv',index=False)
    share_rows=[]
    for version,source_rows in [('before_f5',baseline_rows),('after_f5',mapping_rows)]:
        share_frame=pd.DataFrame(source_rows)
        if not share_frame.empty:
            counts=share_frame.groupby(['doc_type','mapping_type']).size().rename('keyword_count').reset_index()
            totals=counts.groupby('doc_type').keyword_count.transform('sum')
            counts['share']=counts.keyword_count/totals
            counts.insert(0,'version',version)
            share_rows.extend(counts.to_dict('records'))
    pd.DataFrame(share_rows,columns=['version','doc_type','mapping_type','keyword_count','share']).to_csv(
        tables/'f5_mapping_shares_before_after.csv',index=False)
    train_doc_ids={did for did,is_train in zip(doc_ids,train_mask_fit) if is_train}
    current_train_unmatched=sum(1 for row in baseline_rows
                                if row['mapping_type'].startswith('unmatched')
                                and row['doc_id'] in train_doc_ids)
    if v1_train_unmatched is not None:
        pd.DataFrame([
            {'version':'v1_before_f3','training_unmatched':v1_train_unmatched},
            {'version':'after_f3','training_unmatched':current_train_unmatched},
        ]).to_csv(tables/'f3_unmatched_before_after.csv', index=False)

    # Train and select only against a single seeded validation split of training rows.
    heldout_mask=np.array([docs_by_id[d]['doc_type'] in ('gt_jd','gt_cv') for d in doc_ids])
    ae_variant=ablation_cfg.get('ae_variant','v2')
    if ae_variant=='v1':
        mlp,selection,selected_config,train_idx,val_idx,best_epoch,val_mse=train_legacy_v1_autoencoder(
            X_dense,train_mask_fit,cfg)
        hist=None
    else:
        mlp,hist,selection,selected_config,train_idx,val_idx,best_epoch,val_mse=train_autoencoder(
            X_dense,train_mask_fit,cfg)
    if hist is not None:
        hist.to_csv(models/'ae_training_history.csv',index=False)
    else:
        pd.DataFrame(columns=['epoch','train_mse','val_mse']).to_csv(models/'ae_training_history.csv',index=False)
    selection.to_csv(tables/'ae_config_selection.csv',index=False)
    encoder_hidden_dims=selected_config['hidden_dims']
    latent_dim=int(selected_config['latent_dim'])
    Z=encode_mlp(mlp,X_dense,len(encoder_hidden_dims))
    zn=Z/(np.linalg.norm(Z,axis=1,keepdims=True)+1e-9)
    emb_df=pd.DataFrame(zn, columns=[f'dim_{i+1:02d}' for i in range(Z.shape[1])])
    emb_df.insert(0,'role_family',[docs_by_id[d].get('role_family') for d in doc_ids])
    emb_df.insert(0,'title',[docs_by_id[d].get('title') for d in doc_ids])
    emb_df.insert(0,'split',[docs_by_id[d].get('split') for d in doc_ids])
    emb_df.insert(0,'doc_type',[docs_by_id[d].get('doc_type') for d in doc_ids])
    emb_df.insert(0,'doc_id',doc_ids)
    emb_df.to_csv(proc/'document_embeddings.csv', index=False)
    import pickle; pickle.dump(mlp, open(models/'autoencoder.pkl','wb'))
    recon=mlp.predict(X_dense)
    ae_cfg={"input_dim":int(X_dense.shape[1]),"latent_dim":latent_dim,
            "hidden_dims":encoder_hidden_dims,"latent_activation":selected_config['latent_activation'],
            "selected_config":selected_config,"selected_by":selected_config['selected_by'],
            "denoising_input_noise":selected_config['input_noise'],"seed":int(cfg.get('seed',42)),
            "best_epoch":best_epoch,"validation_mse":float(val_mse),
            "cluster_count":len(cluster_ids),"train_docs":int(len(train_idx)),
            "val_docs":int(len(val_idx)),"heldout_docs":int(heldout_mask.sum()),
            "protocol":"legacy_v1_reference" if ae_variant=='v1' else "single_train_validation_split_reconstruction_only",
            "implementation":"sklearn_mlp_autoencoder","idf_fit":"train_only_no_gt",
            "vectorized_fields":sorted({field for fields in weights.values()
                                         for field,weight in fields.items() if float(weight)!=0.0})}
    json.dump(ae_cfg, open(models/'autoencoder_config.json','w'), indent=2)
    # figures
    hdf=pd.DataFrame(hist)
    plt.figure(figsize=(8,4)); 
    if len(hdf):
        plt.plot(hdf['epoch'],hdf['train_mse'],label='train MSE')
        plt.plot(hdf['epoch'],hdf['val_mse'],label='validation MSE')
    plt.axvline(best_epoch,color='red',linestyle='--',label=f'best {best_epoch}'); plt.legend(); plt.title('AE Training Curve'); plt.tight_layout(); plt.savefig(figs/'07_ae_loss_curves.png',dpi=200); plt.close()
    mse=((recon-X_dense)**2).mean(axis=1)
    plt.figure(figsize=(8,4))
    for t in sorted(set(docs_by_id[d]['doc_type'] for d in doc_ids)):
        vals=[m for m,dd in zip(mse,doc_ids) if docs_by_id[dd]['doc_type']==t]; plt.hist(vals,bins=20,alpha=0.5,label=t)
    plt.legend(); plt.title('Reconstruction MSE by doc type'); plt.tight_layout(); plt.savefig(figs/'08_ae_reconstruction_error.png',dpi=200); plt.close()
    fig,ax=plt.subplots(figsize=(10,3)); ax.axis('off')
    labels=[f"Input\n{ae_cfg['input_dim']}"]+[str(size) for size in encoder_hidden_dims]
    labels.append(f"Bottleneck\n{latent_dim}")
    labels.extend(str(size) for size in reversed(encoder_hidden_dims))
    labels.append(f"Output\n{ae_cfg['input_dim']}")
    for i,lab in enumerate(labels):
        ax.add_patch(plt.Rectangle((i*1.3,0.3),1.0,0.6,fill=False)); ax.text(i*1.3+0.5,0.6,lab,ha='center',va='center',fontsize=9)
        if i<len(labels)-1: ax.arrow(i*1.3+1.0,0.6,0.3,0,head_width=0.05,length_includes_head=True)
    ax.set_xlim(-0.2,len(labels)*1.3); ax.set_ylim(0,1.2); ax.set_title('Autoencoder Architecture'); plt.tight_layout(); plt.savefig(figs/'06_ae_architecture.png',dpi=200); plt.close()
    pca=PCA(n_components=2,random_state=42).fit(Z[train_mask_fit])
    Z2=pca.transform(Z)
    plot_latent(Z2,doc_ids,docs_by_id,figs/'09_latent_space_pca.png','Latent PCA')
    try:
        from sklearn.manifold import TSNE
        train_doc_ids=[doc_ids[i] for i in np.flatnonzero(train_mask_fit)]
        Zt=TSNE(n_components=2,random_state=42,perplexity=min(30,max(5,len(train_doc_ids)//4))).fit_transform(Z[train_mask_fit])
        plot_latent(Zt,train_doc_ids,docs_by_id,figs/'10_latent_space_umap.png','Latent t-SNE')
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

def plot_latent(Z2, doc_ids, docs_by_id, path, title):
    plt.figure(figsize=(9,6))
    colors={'pool_cv':'#4C78A8','gt_cv':'#F58518','gt_jd':'#54A24B','unlabelled_jd':'#B279A2'}
    for t,c in colors.items():
        idx=[i for i,d in enumerate(doc_ids) if docs_by_id[d]['doc_type']==t]
        if idx: plt.scatter(Z2[idx,0],Z2[idx,1],s=18,alpha=0.7,label=t,c=c)
    plt.legend(fontsize=8); plt.title(title); plt.tight_layout(); plt.savefig(path,dpi=200); plt.close()

if __name__=='__main__': main()
