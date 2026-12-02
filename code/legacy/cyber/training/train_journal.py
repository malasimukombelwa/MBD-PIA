#!/usr/bin/env python3
"""Train RODA on already extracted, pinned train/val VLM feature caches.
Preserves losses, initialization, normalization and checkpoint choices of archived
RODA cyber source. Does not access test data.
"""
import argparse, copy, csv, hashlib, json, os, random, re, time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score
from roda_vlm.models import RODAHead, FeatureClassifier, objective, js

EXPECTED = {'malevis': {'train':7372, 'val':1301, 'classes':26},
            'malimg': {'train':5085, 'val':1291, 'classes':24}}
PATTERN = re.compile(r'^block_(\d+)_(\d+)\.npz$')

def sha256(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for b in iter(lambda:f.read(1048576), b''): h.update(b)
    return h.hexdigest()

def cache_read(root, dataset, encoder, role):
    base=root/'cache'/encoder
    # Only the new journal cache family is accepted here. Qwen MaleVis
    # historical models/checkpoints should be reused, not retrained.
    folders=list(base.glob(f'{dataset}_{role}_journal_*/contract.json'))
    if dataset=='malimg' and encoder=='qwen25vl3b':
        folders=[
            p for p in folders
            if json.loads(p.read_text()).get('visual_max_pixels')==401408
        ]
    assert len(folders)==1, f'Expected exactly one compatible journal cache: {dataset}/{encoder}/{role}: {folders}'
    contract_file=folders[0]
    folder=contract_file.parent
    c=json.loads(contract_file.read_text())
    assert c['schema']=='roda_cyber_journal_features_v1'
    assert c['dataset']==dataset and c['role']==role
    assert c['model'] == {'qwen25vl3b':'Qwen/Qwen2.5-VL-3B-Instruct',
                          'internvl3_2b':'OpenGVLab/InternVL3-2B-hf'}[encoder]
    n=EXPECTED[dataset][role]
    assert len(c['input_paths'])==len(c['input_hashes'])==len(c['labels'])==n
    manifest=root/'manifests'/('malevis_final_splits.csv' if dataset=='malevis' else 'malimg_clean24_v1.csv')
    class_map=root/'configs'/f'{dataset}_class_map.json'
    assert sha256(manifest)==c['manifest_sha256']
    assert sha256(class_map)==c['class_map_sha256']
    mapping=json.loads(class_map.read_text())
    assert sorted(mapping.values())==list(range(EXPECTED[dataset]['classes']))
    with manifest.open(newline='') as f:
        truth={r['path']:r for r in csv.DictReader(f) if r['role']==role}
    assert set(truth)==set(c['input_paths'])
    for p, digest, y in zip(c['input_paths'],c['input_hashes'],c['labels']):
        assert truth[p]['sha256']==digest and mapping[truth[p]['class_name']]==y
    assert not list(folder.glob('*.partial'))
    dim=int(json.loads((folder/'feature_dim.json').read_text())['dimension'])
    blocks=[]
    for p in folder.glob('block_*.npz'):
        m=PATTERN.fullmatch(p.name); assert m, p
        blocks.append((int(m[1]),int(m[2]),p))
    blocks.sort()
    cursor=0; xs=[]
    for s,e,p in blocks:
        assert s==cursor and 0 < e-s <= c['chunk'] and e<=n, (cursor,p)
        with np.load(p, allow_pickle=False) as f:
            z=f['features']; y=f['labels']; paths=f['paths']
            assert z.shape==(e-s,dim) and np.isfinite(z).all(), p
            assert np.array_equal(y,np.asarray(c['labels'][s:e])) and np.array_equal(paths,np.asarray(c['input_paths'][s:e])),p
            xs.append(z.copy())
        cursor=e
    assert cursor==n and len(blocks)==(n+c['chunk']-1)//c['chunk'], (folder,cursor,n)
    x=np.concatenate(xs).astype(np.float32)
    return x,np.asarray(c['labels'],dtype=np.int64),c,dim

def seed_all(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)

def train(args, root, x_train,y_train,c_train,x_val,y_val,c_val,dim):
    classes=EXPECTED[args.dataset]['classes']
    zn_train=F.normalize(torch.from_numpy(x_train), dim=-1)
    zn_val=F.normalize(torch.from_numpy(x_val), dim=-1)
    mean=zn_train.mean(0)
    std=zn_train.std(0,unbiased=False).clamp_min(1e-6)
    xt=(zn_train-mean)/std
    yt=torch.from_numpy(y_train)
    assert torch.isfinite(xt).all()
    cfg_base=dict(classes=classes,hidden=args.hidden,levels=1,codes=16,
                  temperature=0.1,code_temperature=0.1,commitment=0.25)
    kinds=['proto','residual','rvq','pair','ps']
    assert args.method in kinds
    method=args.method
    ks=(1,2,4) if method=='proto' else (2,4)
    counts=torch.bincount(yt, minlength=classes)
    assert len(counts)==classes and (counts>0).all()
    min_class_n=int(counts.min().item())
    ks=tuple(k for k in ks if k<=min_class_n)
    assert ks, f'No admissible K for {args.dataset}'
    print('ADMISSIBLE_K', args.dataset, method, ks,
          'MIN_CLASS_TRAIN', min_class_n, flush=True)
    for k in ks:
        for seed in args.seeds:
            seed_all(seed)
            cfg=dict(cfg_base,prototypes_per_class=k)
            if method=='residual':
                # Original residual head is provided by the existing Narval project.
                from unquantized_roda_head import ContinuousResidualHead
                head=ContinuousResidualHead(dim,cfg,kind='roda')
            else:
                head=RODAHead(dim,cfg,kind='proto' if method=='proto' else 'roda')
            head.initialize(xt,yt,seed)
            model=FeatureClassifier(head,mean,std)
            opt=torch.optim.AdamW((p for p in model.parameters() if p.requires_grad),
                                  lr=args.lr,weight_decay=1e-4)
            run=root/'results'/'journal_vlm_v1'/args.encoder/args.dataset/method/f'{method}_k{k}_seed{seed}'
            # Never overwrite historical or previously completed runs.
            run.mkdir(parents=True,exist_ok=False)
            best=-1.; best_epoch=-1; stale=0; history=[]
            for epoch in range(1,args.epochs+1):
                model.train()
                generator=torch.Generator().manual_seed(seed*10000+epoch)
                indices=torch.randperm(len(yt),generator=generator)
                losses=[]; js_values=[]
                for ids in indices.split(args.batch_size):
                    opt.zero_grad(set_to_none=True)
                    out=model(torch.from_numpy(x_train[ids.numpy()]))
                    if method=='rvq':
                        loss=F.cross_entropy(out['logits'],yt[ids])+0.1*out['vq_loss']
                    elif method in ('pair','ps'):
                        noise=args.sigma*torch.randn(xt[ids].shape,generator=generator)
                        paired=model.head(xt[ids]+noise)
                        loss=objective('roda_'+method,out,paired,yt[ids],torch.zeros_like(yt[ids]),
                                       {'vq_weight':0.1,'ps_weight':args.ps_weight})
                        js_values.append(float(js(out['affinities'].detach(),paired['affinities'].detach())))
                    else:
                        loss=F.cross_entropy(out['logits'],yt[ids])
                    assert torch.isfinite(loss)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_((p for p in model.parameters() if p.requires_grad),5.)
                    opt.step()
                    losses.append(float(loss.detach()))
                model.eval()
                with torch.no_grad():
                    pred=np.concatenate([model(torch.from_numpy(x_val[i:i+512]))['logits'].argmax(-1).cpu().numpy()
                                         for i in range(0,len(y_val),512)])
                macro=float(f1_score(y_val,pred,labels=list(range(classes)),average='macro',zero_division=0))
                accuracy=float(accuracy_score(y_val,pred))
                item=dict(epoch=epoch,train_loss=float(np.mean(losses)),macro_f1=macro,accuracy=accuracy)
                if js_values: item['train_js']=float(np.mean(js_values))
                history.append(item)
                if macro>best+1e-8:
                    best=macro;best_epoch=epoch;stale=0
                    payload=dict(state_dict=copy.deepcopy(model.state_dict()),head_config=cfg,
                                 kind='proto' if method=='proto' else 'roda',dimension=dim,
                                 seed=seed,epoch=epoch,val_macro_f1=macro,
                                 normalization='l2_then_train_mean_std',train_contract=c_train,val_contract=c_val,
                                 method=method,dataset=args.dataset,encoder=args.encoder)
                    if method=='residual':payload['ablation']='continuous_residual'
                    if method in ('pair','ps'):
                        payload.update(training_objective='roda_'+method,
                                       perturbation_space='standardized_vlm_embedding',sigma=args.sigma,
                                       ps_weight=args.ps_weight,vq_weight=0.1)
                    tmp=run/'best.pt.partial';torch.save(payload,tmp);os.replace(tmp,run/'best.pt')
                else:stale+=1
                if epoch==1 or epoch%5==0 or stale>=args.patience:
                    print(f'PROGRESS {args.encoder} {args.dataset} {method} K={k} SEED={seed} EPOCH={epoch} F1={macro:.5f} BEST={best:.5f}',flush=True)
                if stale>=args.patience:break
            (run/'history.json').write_text(json.dumps(history,indent=2)+'\n')
            result=dict(method=f'roda_{method}_k{k}',dataset=args.dataset,encoder=args.encoder,
                        dimension=dim,seed=seed,best_epoch=best_epoch,val_macro_f1=best,
                        train_n=len(y_train),val_n=len(y_val),parameters=sum(p.numel() for p in model.parameters() if p.requires_grad),
                        config=cfg,train_manifest_sha256=c_train['manifest_sha256'],
                        train_revision=c_train['revision'])
            if method in ('pair','ps'):result.update(sigma=args.sigma,ps_weight=args.ps_weight,vq_weight=0.1)
            (run/'result.json').write_text(json.dumps(result,indent=2)+'\n')
            print(f'RUN_PASS {args.encoder} {args.dataset} {method} K={k} SEED={seed} F1={best:.6f}',flush=True)
    print('JOURNAL_TRAIN_PASS',args.encoder,args.dataset,method,flush=True)

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--root',type=Path,default=Path(os.environ.get('CYBER_ROOT','/scratch/'+os.environ.get('USER','')+'/RODA_VLM_CYBER_2026')))
    p.add_argument('--dataset',choices=['malevis','malimg'],required=True)
    p.add_argument('--encoder',choices=['qwen25vl3b','internvl3_2b'],required=True)
    p.add_argument('--method',choices=['proto','residual','rvq','pair','ps'],required=True)
    p.add_argument('--seeds',type=int,nargs='+',default=[42,43,44])
    p.add_argument('--epochs',type=int,default=60)
    p.add_argument('--patience',type=int,default=12)
    p.add_argument('--batch-size',type=int,default=256)
    p.add_argument('--hidden',type=int,default=256)
    p.add_argument('--lr',type=float,default=.001)
    p.add_argument('--sigma',type=float,default=.05)
    p.add_argument('--ps-weight',type=float,default=.1)
    p.add_argument('--audit-only',action='store_true')
    args=p.parse_args()
    assert len(set(args.seeds))==len(args.seeds)
    assert args.sigma>0 and args.ps_weight>=0
    torch.set_num_threads(4)
    root=args.root.resolve()
    x_train,y_train,c_train,dim=cache_read(root,args.dataset,args.encoder,'train')
    x_val,y_val,c_val,dim_val=cache_read(root,args.dataset,args.encoder,'val')
    assert dim==dim_val
    for key in ('manifest_sha256','class_map_sha256','model','revision','prompt','pooling','dtype','processor_fast','torch_version','transformers_version'):
        assert c_train[key]==c_val[key],key
    assert set(c_train['input_paths']).isdisjoint(c_val['input_paths'])
    assert set(c_train['input_hashes']).isdisjoint(c_val['input_hashes'])
    classes=EXPECTED[args.dataset]['classes']
    assert set(np.unique(y_train))==set(range(classes))
    assert set(np.unique(y_val))==set(range(classes))
    print('CACHE_AUDIT_PASS',args.encoder,args.dataset,dim,len(y_train),len(y_val),flush=True)
    if args.audit_only:return
    train(args,root,x_train,y_train,c_train,x_val,y_val,c_val,dim)

if __name__=='__main__':main()
