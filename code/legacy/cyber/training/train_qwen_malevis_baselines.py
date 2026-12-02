#!/usr/bin/env python3
"""RODA-VLM Cyber: contract-verified, validation-only frozen-feature baselines.

Qwen/MaleVis only, using audited historical train/val feature caches.
No test access. Never overwrites an existing output directory.
"""
import argparse
import csv
import copy
import hashlib
import json
import random
import re
import sys
from pathlib import Path
from statistics import mean, stdev

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score
from sklearn.exceptions import ConvergenceWarning
from sklearn.preprocessing import normalize
import warnings


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', required=True, type=Path)
    p.add_argument('--output', type=Path)
    p.add_argument('--epochs', type=int, default=60)
    p.add_argument('--patience', type=int, default=12)
    p.add_argument('--hidden', type=int, default=256)
    p.add_argument('--batch-size', type=int, default=256)
    p.add_argument('--lr', type=float, default=0.001)
    p.add_argument('--seeds', type=int, nargs='+', default=[42,43,44])
    p.add_argument('--only', nargs='*', choices=['internvl3_2b/malevis','internvl3_2b/malimg','qwen25vl3b/malimg','qwen25vl3b/malevis'])
    p.add_argument('--threads', type=int, default=4)
    return p.parse_args()


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def scores(y, pred, classes):
    return dict(macro_f1=float(f1_score(y,pred,labels=list(range(classes)), average='macro', zero_division=0)),
                accuracy=float(accuracy_score(y,pred)),
                balanced_accuracy=float(balanced_accuracy_score(y,pred)))


def persist(path, rows, fields):
    with path.open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def train_mlp(xt, yt, xv, yv, classes, a, seed):
    seed_everything(seed)
    d=xt.shape[1]
    # A 1-hidden-layer network, separate from RODA's prototype/residual layers.
    net=torch.nn.Sequential(torch.nn.Linear(d,a.hidden),torch.nn.GELU(),
                            torch.nn.LayerNorm(a.hidden),torch.nn.Linear(a.hidden,classes))
    opt=torch.optim.AdamW(net.parameters(),lr=a.lr,weight_decay=1e-4)
    X=torch.from_numpy(xt)
    V=torch.from_numpy(xv)
    Y=torch.from_numpy(yt).long()
    best=-1.
    best_epoch=0
    best_pred=None
    best_state=None
    stale=0
    history=[]
    for epoch in range(1,a.epochs+1):
        net.train()
        generator=torch.Generator().manual_seed(seed*10000+epoch)
        indices=torch.randperm(len(Y), generator=generator)
        for ids in indices.split(a.batch_size):
            opt.zero_grad(set_to_none=True)
            loss=torch.nn.functional.cross_entropy(net(X[ids]),Y[ids])
            if not torch.isfinite(loss):
                raise RuntimeError('Nonfinite MLP loss')
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(),5.)
            opt.step()
        net.eval()
        with torch.inference_mode():
            pred=np.concatenate([net(V[i:i+512]).argmax(-1).numpy()
                                 for i in range(0,len(V),512)])
        measure=scores(yv,pred,classes)
        history.append({'epoch':epoch,**measure})
        if measure['macro_f1']>best+1e-8:
            best=measure['macro_f1']
            best_epoch=epoch
            best_pred=pred.copy()
            best_state=copy.deepcopy(net.state_dict())
            stale=0
        else:
            stale+=1
        if stale>=a.patience:
            break
    return best_pred,best_epoch,history, sum(p.numel() for p in net.parameters()),best_state




def historical_malevis_cache(root, role):
    """Read only the audited full, clean Qwen/MaleVis cache; never pixelgauss."""
    assert role in ('train', 'val')
    suffix = {
        'train': '59518d1707ce47fcdd6a',
        'val': 'b213dcc1ea1987e3b00b',
    }[role]
    folder = root/'cache'/'qwen25vl3b'/f'malevis_{role}_{suffix}'
    contract_path = folder/'contract.json'
    c = json.loads(contract_path.read_text())
    expected_n = {'train': 7372, 'val': 1301}[role]
    assert c['schema'] == 'cyber_qwen_blocks_v1'
    assert c['model'] == 'Qwen/Qwen2.5-VL-3B-Instruct'
    assert c['revision'] == '66285546d2b821cf421d4f5eb2576359d3770cd3'
    assert c['pooling'] == 'last_nonpadding_language_hidden'
    assert c['prompt'] == ('Describe the visual structure, texture and spatial patterns in this binary visualization. '
                           'Do not infer malware family or executable behavior.')
    assert c.get('role') == role
    manifest = root/'manifests'/'malevis_final_splits.csv'
    class_map = root/'configs'/'malevis_class_map.json'
    assert c['manifest_sha256'] == hashlib.sha256(manifest.read_bytes()).hexdigest()
    mapping = json.loads(class_map.read_text())
    assert sorted(mapping.values()) == list(range(26))
    with manifest.open(newline='') as f:
        truth = {r['path']: r for r in csv.DictReader(f) if r['role'] == role}
    paths, labels, hashes = c['input_paths'], c['labels'], c['input_hashes']
    assert len(paths) == len(labels) == len(hashes) == len(truth) == expected_n
    assert set(paths) == set(truth)
    for path, y, digest in zip(paths, labels, hashes):
        assert truth[path]['sha256'] == digest
        assert mapping[truth[path]['class_name']] == y
    assert not list(folder.glob('*.partial'))
    chunks = []
    for block in folder.glob('block_*.npz'):
        m = re.fullmatch(r'block_(\d+)_(\d+)\.npz', block.name)
        assert m is not None, block
        chunks.append((int(m[1]), int(m[2]), block))
    chunks.sort()
    cursor = 0
    arrays = []
    for start, end, block in chunks:
        assert start == cursor and end > start and end <= expected_n
        with np.load(block, allow_pickle=False) as z:
            x, y, p = z['features'], z['labels'], z['paths']
            assert x.shape == (end-start, 2048) and np.isfinite(x).all()
            assert np.array_equal(y, np.asarray(labels[start:end]))
            assert np.array_equal(p, np.asarray(paths[start:end]))
            arrays.append(x.copy())
        cursor = end
    assert cursor == expected_n
    assert len(chunks) == (expected_n+c['chunk']-1)//c['chunk']
    print('HISTORICAL_CACHE_VERIFIED', role, expected_n, 2048, flush=True)
    return np.concatenate(arrays).astype(np.float32), np.asarray(labels, dtype=np.int64), c, 2048

def main():
    a=parse_args()
    assert a.epochs>0 and a.patience>0 and a.hidden>0 and a.batch_size>0 and a.lr>0 and a.threads>0
    assert len(set(a.seeds))==len(a.seeds)
    torch.set_num_threads(a.threads)
    root=a.root.resolve()
    sys.path.insert(0,str(root/'code'))
    sys.path.insert(0,str(root/'scripts'))
    from train_journal import cache_read, EXPECTED
    out=a.output or root/'results/journal_tables/frozen_feature_baselines_v1'
    # No overwriting; enforce immutable result directory.
    out.mkdir(parents=True,exist_ok=False)
    combinations=[('qwen25vl3b','malevis')]
    if a.only is not None:
        chosen=set(a.only)
        combinations=[z for z in combinations if '/'.join(z) in chosen]
    records=[]
    manifest=[]
    for encoder,dataset in combinations:
        reader = historical_malevis_cache if (encoder,dataset) == ('qwen25vl3b','malevis') else (lambda root, role: cache_read(root,dataset,encoder,role))
        xtr,ytr,c_train,dim=reader(root,'train')
        xval,yval,c_val,val_dim=reader(root,'val')
        assert dim==val_dim
        classes=EXPECTED[dataset]['classes']
        assert set(np.unique(ytr))==set(range(classes))
        assert set(np.unique(yval))==set(range(classes))
        # Replicate the EXACT input transform used in RODA's FeatureClassifier.
        train_norm=normalize(xtr.astype(np.float32),norm='l2',axis=1).astype(np.float32)
        val_norm=normalize(xval.astype(np.float32),norm='l2',axis=1).astype(np.float32)
        train_mean=train_norm.mean(axis=0)
        train_std=np.maximum(train_norm.std(axis=0,ddof=0),1e-6)
        ztrain=np.ascontiguousarray((train_norm-train_mean)/train_std,dtype=np.float32)
        zval=np.ascontiguousarray((val_norm-train_mean)/train_std,dtype=np.float32)
        assert np.isfinite(ztrain).all() and np.isfinite(zval).all()
        print('CACHE_READY',encoder,dataset,len(ytr),len(yval),dim,flush=True)
        print('MIN_CLASS_TRAIN',int(np.bincount(ytr,minlength=classes).min()),flush=True)
        manifest.append({'encoder':encoder,'dataset':dataset,'train_manifest_sha256':c_train['manifest_sha256'],
                         'val_manifest_sha256':c_val['manifest_sha256'],
                         'train_contract_sha256':hashlib.sha256(json.dumps(c_train,sort_keys=True).encode()).hexdigest(),
                         'val_contract_sha256':hashlib.sha256(json.dumps(c_val,sort_keys=True).encode()).hexdigest(),
                         'dimension':dim,'train_n':len(ytr),'val_n':len(yval),'classes':classes})
        # Nearest class centroid; L2-normalized cosine similarity in the *standardized* embedding space.
        centroids=np.stack([ztrain[ytr==c].mean(axis=0) for c in range(classes)]).astype(np.float32)
        centroids=normalize(centroids,axis=1)
        np.savez_compressed(out/f"{encoder}_{dataset}_nearest_centroid.npz", centroids=centroids,mean=train_mean,std=train_std)
        prediction=(normalize(zval,axis=1)@centroids.T).argmax(axis=1)
        records.append({'encoder':encoder,'dataset':dataset,'method':'nearest_centroid',
                        'seed':'deterministic','selected_epoch':'',
                        'parameters':int(centroids.size),**scores(yval,prediction,classes)})
        print('BASELINE_PASS',encoder,dataset,'nearest_centroid',records[-1]['macro_f1'],flush=True)
        # A linear, multinomial logistic classifier (one deterministic fit, NOT 3 pseudo-independent seeds).
        linear=LogisticRegression(C=1.0,solver='lbfgs',max_iter=500,tol=1e-4)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always',ConvergenceWarning)
            linear.fit(ztrain,ytr)
        warning_msgs=[str(w.message) for w in caught if issubclass(w.category,ConvergenceWarning)]
        if warning_msgs:
            print('WARNING_LINEAR_NONCONVERGED',encoder,dataset,warning_msgs,flush=True)
        np.savez_compressed(out/f"{encoder}_{dataset}_linear.npz", coef=linear.coef_,intercept=linear.intercept_,classes=linear.classes_,mean=train_mean,std=train_std)
        pred=linear.predict(zval)
        records.append({'encoder':encoder,'dataset':dataset,'method':'linear_logreg_C1',
                        'seed':'deterministic','selected_epoch':'',
                        'parameters':int(linear.coef_.size+linear.intercept_.size),**scores(yval,pred,classes)})
        print('BASELINE_PASS',encoder,dataset,'linear',records[-1]['macro_f1'],flush=True)
        # Three independent seeds for the stochastic MLP.
        for seed in a.seeds:
            pred,epoch,history,params,best_state=train_mlp(ztrain,ytr,zval,yval,classes,a,seed)
            run_dir=out/f'{encoder}_{dataset}_mlp_seed{seed}'
            run_dir.mkdir()
            (run_dir/'history.json').write_text(json.dumps(history,indent=2)+'\n')
            torch.save({'state_dict':best_state,'mean':torch.from_numpy(train_mean),'std':torch.from_numpy(train_std),'hidden':a.hidden,'dimension':dim,'classes':classes,'epoch':epoch,'seed':seed,'encoder':encoder,'dataset':dataset,'train_contract':c_train,'val_contract':c_val},run_dir/'best.pt')
            records.append({'encoder':encoder,'dataset':dataset,'method':'mlp',
                            'seed':seed,'selected_epoch':epoch,'parameters':params,
                            **scores(yval,pred,classes)})
            print('BASELINE_PASS',encoder,dataset,'mlp',seed,epoch,records[-1]['macro_f1'],flush=True)
    fields=['encoder','dataset','method','seed','selected_epoch','parameters','macro_f1','accuracy','balanced_accuracy']
    persist(out/'validation_per_run.csv',records,fields)
    summaries=[]
    for encoder,dataset in combinations:
        for method in ('nearest_centroid','linear_logreg_C1','mlp'):
            sample=[r for r in records if (r['encoder'],r['dataset'],r['method'])==(encoder,dataset,method)]
            if not sample:continue
            vals=[r['macro_f1'] for r in sample]
            summaries.append({'encoder':encoder,'dataset':dataset,'method':method,'n_independent_fits':len(vals),
                              'macro_f1_mean':mean(vals),'macro_f1_sd':stdev(vals) if len(vals)>1 else '',
                              'macro_f1_min':min(vals),'macro_f1_max':max(vals)})
    persist(out/'validation_summary.csv',summaries,
            ['encoder','dataset','method','n_independent_fits','macro_f1_mean','macro_f1_sd','macro_f1_min','macro_f1_max'])
    config={'scope':'validation_only_no_test','encoder_dataset':combinations,
            'train_transform':'L2_normalize_then_train_mean_std_ddof0','nearest_centroid_metric':'cosine_on_standardized_vectors',
            'linear':{'estimator':'sklearn_LogisticRegression','C':1.0,'solver':'lbfgs','max_iter':500},
            'mlp':{'architecture':'Linear-GELU-LayerNorm-Linear','hidden':a.hidden,'epochs':a.epochs,
                   'patience':a.patience,'lr':a.lr,'batch_size':a.batch_size,'weight_decay':1e-4,'seeds':a.seeds},
            'contracts':manifest}
    (out/'protocol.json').write_text(json.dumps(config,indent=2)+'\n')
    print('BASELINES_COMPLETE',len(records),'runs',len(summaries),'summaries',out,flush=True)
    print('QWEN_MALEVIS_BASELINES_COMPLETE',flush=True)


if __name__=='__main__':main()
