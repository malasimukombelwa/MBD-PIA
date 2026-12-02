#!/usr/bin/env python3
"""One-shot, strictly locked CPU final-test assessment of 4 RODA selections and 4 baseline families.
No training or tuning. Run only on trusted Narval project files. Output dir must not exist.
"""
import argparse, csv, hashlib, json, re, sys
from pathlib import Path
from collections import defaultdict
import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, confusion_matrix, classification_report

LOCK_SHA='e312d81b8baf52151b3571936b3a35dcbd7986bf8bc7c2a396d36c788da0c0de'
SETTINGS={('internvl3_2b','malevis'):('residual',4,1536,5042),('internvl3_2b','malimg'):('proto',1,1536,1642),('qwen25vl3b','malevis'):('proto',4,2048,5042),('qwen25vl3b','malimg'):('rvq',2,2048,1642)}
TEST_DIR={('qwen25vl3b','malevis'):'malevis_test_final_929ed374db641598c6b4',('internvl3_2b','malevis'):'malevis_test_final_journal_cf8429a97a88d88cbf93',('qwen25vl3b','malimg'):'malimg_test_journal_950e859f7dd2620de52c',('internvl3_2b','malimg'):'malimg_test_journal_8bf44cf90eed65d8b020'}

def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as handle:
        for part in iter(lambda:handle.read(1024*1024),b''):h.update(part)
    return h.hexdigest()

def ood_folder(root,encoder,dataset,role):
    from ood_transform import level_tag
    base = root/'cache'/encoder/'ood_v1'
    candidates = list(base.glob(f'{dataset}_{role}_{OOD_SHIFT}_{level_tag(OOD_LEVEL)}_*'))
    assert len(candidates)==1, (encoder,dataset,OOD_SHIFT,OOD_LEVEL,candidates)
    return candidates[0]

def verified_test(root,encoder,dataset,dim,n):
    folder=ood_folder(root,encoder,dataset,'test_final' if dataset=='malevis' else 'test')
    c=json.loads((folder/'contract.json').read_text())
    role='test_final' if dataset=='malevis' else 'test'
    assert c['role']==role
    assert c['ood_schema']=='roda_cyber_controlled_shift_v1'
    assert c['ood_shift']==OOD_SHIFT and float(c['ood_level'])==OOD_LEVEL
    assert c['ood_protocol_sha256']==OOD_PROTOCOL_SHA
    assert c['manifest_sha256']==sha(root/'manifests'/('malevis_final_splits.csv' if dataset=='malevis' else 'malimg_clean24_v1.csv'))
    cm=root/'configs'/f'{dataset}_class_map.json'
    mapping=json.loads(cm.read_text());assert set(mapping.values())==set(range(len(mapping)))
    if c.get('class_map_sha256'):assert c['class_map_sha256']==sha(cm)
    with (root/'manifests'/('malevis_final_splits.csv' if dataset=='malevis' else 'malimg_clean24_v1.csv')).open(newline='') as f:
        truth={r['path']:r for r in csv.DictReader(f) if r['role']==role}
    assert len(c['input_paths'])==len(c['input_hashes'])==len(c['labels'])==n
    assert set(c['input_paths'])==set(truth)
    for path,digest,label in zip(c['input_paths'],c['input_hashes'],c['labels']):
        assert truth[path]['sha256']==digest and mapping[truth[path]['class_name']]==label
    assert not list(folder.glob('*.partial'))
    files=[]
    for f in folder.glob('block_*.npz'):
        m=re.fullmatch(r'block_(\d+)_(\d+)\.npz',f.name);assert m,f
        files.append((int(m[1]),int(m[2]),f))
    files.sort();cursor=0;xs=[]
    for s,e,f in files:
        assert s==cursor and 0<e-s<=c['chunk']
        with np.load(f,allow_pickle=False) as data:
            x=data['features'];assert x.shape==(e-s,dim) and np.isfinite(x).all()
            assert np.array_equal(data['labels'],np.asarray(c['labels'][s:e]))
            assert np.array_equal(data['paths'],np.asarray(c['input_paths'][s:e]))
            xs.append(x.copy())
        cursor=e
    assert cursor==n and len(files)==(n+c['chunk']-1)//c['chunk']
    print('TEST_CACHE_VERIFIED',encoder,dataset,n,dim,flush=True)
    return np.concatenate(xs).astype(np.float32),np.asarray(c['labels'],dtype=np.int64),np.asarray(c['input_paths']),c

def baseline_dir(root,encoder,dataset):
    stem='qwen_malevis_baselines_v1' if (encoder,dataset)==('qwen25vl3b','malevis') else 'frozen_feature_baselines_v1'
    return root/'results'/'journal_tables'/stem

def normalizer_numpy(x,mean,std):
    x=x.astype(np.float32)
    x=x/np.maximum(np.linalg.norm(x,axis=-1,keepdims=True),1e-12)
    return np.ascontiguousarray((x-mean)/std,dtype=np.float32)

def ck_path(root,encoder,dataset,method,k,seed):
    if (encoder,dataset)==('qwen25vl3b','malevis'):
        assert method=='proto'
        return root/'results'/'roda_proto_malevis'/f'proto_k{k}_seed{seed}'/'best.pt'
    return root/'results'/'journal_vlm_v1'/encoder/dataset/method/f'{method}_k{k}_seed{seed}'/'best.pt'

def validate_ck(ck,encoder,dataset,method,k,seed,dim,test_contract):
    assert ck['seed']==seed and ck['dimension']==dim
    assert ck['head_config']['prototypes_per_class']==k
    assert ck['head_config']['classes']==(26 if dataset=='malevis' else 24)
    assert ck['normalization']=='l2_then_train_mean_std'
    if 'encoder' in ck:assert ck['encoder']==encoder
    if 'dataset' in ck:assert ck['dataset']==dataset
    if 'method' in ck:assert ck['method']==method
    # Test and training must match on image encoder, prompt, and pooling.
    train=ck['train_contract'];val=ck['val_contract']
    for field in ('model','revision','prompt','pooling','dtype','processor_fast','manifest_sha256'):
        assert train[field]==val[field]==test_contract[field],(encoder,dataset,field)
    if (encoder,dataset)==('qwen25vl3b','malimg'):
        assert train['visual_max_pixels']==val['visual_max_pixels']==test_contract['visual_max_pixels']==401408
    assert 'state_dict' in ck and 'mean' in ck['state_dict'] and 'std' in ck['state_dict']

def metrics(y,pred,classes):
    return dict(macro_f1=float(f1_score(y,pred,labels=list(range(classes)),average='macro',zero_division=0)),accuracy=float(accuracy_score(y,pred)),balanced_accuracy=float(balanced_accuracy_score(y,pred)))

def main():
    global OOD_SHIFT, OOD_LEVEL, OOD_PROTOCOL_SHA
    ap=argparse.ArgumentParser()
    ap.add_argument('--root',required=True,type=Path)
    ap.add_argument('--batch-size',type=int,default=256)
    ap.add_argument('--output',type=Path)
    ap.add_argument('--shift',choices=['gaussian_noise','contrast','gaussian_blur','jpeg'],required=True)
    ap.add_argument('--level',type=float,required=True)
    ap.add_argument('--preflight',action='store_true')
    args=ap.parse_args()
    OOD_SHIFT, OOD_LEVEL=args.shift,args.level
    OOD_PROTOCOL_SHA=hashlib.sha256((args.root/'configs/ood_v1/protocol.json').read_bytes()).hexdigest()
    root=args.root.resolve();assert args.batch_size>0
    sys.path[:0]=[str(root/'scripts'),str(root/'code')]
    from roda_vlm.models import RODAHead,FeatureClassifier
    from unquantized_roda_head import ContinuousResidualHead
    lock=root/'results/journal_tables/roda_vs_baselines_v1/locked_test_selection_v1.json'
    assert sha(lock)==LOCK_SHA,'LOCK_SHA256_MISMATCH'
    selections=json.loads(lock.read_text())['selected_models']
    assert len(selections)==4
    keyed={(x['encoder'],x['dataset']):x for x in selections}
    assert set(keyed)==set(SETTINGS)
    assert all(keyed[key]['method']==m and keyed[key]['k']==k and keyed[key]['seeds']==[42,43,44] for key,(m,k,d,n) in SETTINGS.items())
    # Before any test predictions, check checkpoint presence and baseline artifacts.
    for (encoder,dataset),(method,k,dim,n) in SETTINGS.items():
        bd=baseline_dir(root,encoder,dataset)
        for name in ('nearest_centroid','linear'):
            assert (bd/f'{encoder}_{dataset}_{name}.npz').is_file()
        for seed in (42,43,44):
            assert ck_path(root,encoder,dataset,method,k,seed).is_file()
            assert (bd/f'{encoder}_{dataset}_mlp_seed{seed}/best.pt').is_file()
    print('LOCKED_SELECTION_AND_MODEL_FILES_PASS',flush=True)
    if args.preflight:return
    from ood_transform import level_tag
    out=args.output or root/'results/journal_tables/ood_controlled_shift_v1'/f'{OOD_SHIFT}_{level_tag(OOD_LEVEL)}'
    out.mkdir(parents=True,exist_ok=False)
    scores=[]; preds=[]; classrows=[]
    for (encoder,dataset),(method,k,dim,n) in SETTINGS.items():
        x,y,paths,test_contract=verified_test(root,encoder,dataset,dim,n)
        classes=26 if dataset=='malevis' else 24
        bd=baseline_dir(root,encoder,dataset)
        def save_prediction(name,seed,pred):
            assert len(pred)==len(y) and np.asarray(pred).dtype.kind in 'iu'
            assert np.min(pred)>=0 and np.max(pred)<classes
            result=metrics(y,pred,classes)
            scores.append(dict(encoder=encoder,dataset=dataset,method=name,seed=seed,n_test=n,**result))
            preds.extend(dict(encoder=encoder,dataset=dataset,method=name,seed=seed,path=path,y_true=int(actual),y_pred=int(predicted)) for path,actual,predicted in zip(paths,y,pred))
            perclass=classification_report(y,pred,labels=list(range(classes)),output_dict=True,zero_division=0)
            for c in range(classes):
                z=perclass[str(c)];classrows.append(dict(encoder=encoder,dataset=dataset,method=name,seed=seed,class_id=c,precision=z['precision'],recall=z['recall'],f1=z['f1-score'],support=int(z['support'])))
            print('LOCKED_TEST_PASS',encoder,dataset,name,seed,result,flush=True)
        with np.load(bd/f'{encoder}_{dataset}_nearest_centroid.npz',allow_pickle=False) as z:
            norm=normalizer_numpy(x,z['mean'],z['std']);centroids=z['centroids']
            from sklearn.preprocessing import normalize
            pred=(normalize(norm,axis=1)@centroids.T).argmax(-1).astype(np.int64)
        save_prediction('nearest_centroid','deterministic',pred)
        with np.load(bd/f'{encoder}_{dataset}_linear.npz',allow_pickle=False) as z:
            norm=normalizer_numpy(x,z['mean'],z['std']);coef=z['coef'];intercept=z['intercept'];labels=z['classes']
            assert np.array_equal(labels,np.arange(classes))
            pred=labels[(norm@coef.T+intercept).argmax(-1)].astype(np.int64)
        save_prediction('linear_logreg_C1','deterministic',pred)
        for seed in (42,43,44):
            mc=torch.load(bd/f'{encoder}_{dataset}_mlp_seed{seed}/best.pt',map_location='cpu',weights_only=True)
            assert mc['encoder']==encoder and mc['dataset']==dataset and mc['seed']==seed
            assert mc['dimension']==dim and mc['classes']==classes
            for field in ('model','revision','prompt','pooling','dtype','processor_fast','manifest_sha256'):
                assert mc['train_contract'][field]==mc['val_contract'][field]==test_contract[field],field
            if (encoder,dataset)==('qwen25vl3b','malimg'):
                assert mc['train_contract']['visual_max_pixels']==test_contract['visual_max_pixels']==401408
            model=torch.nn.Sequential(torch.nn.Linear(dim,mc['hidden']),torch.nn.GELU(),torch.nn.LayerNorm(mc['hidden']),torch.nn.Linear(mc['hidden'],classes))
            model.load_state_dict(mc['state_dict'],strict=True);model.eval()
            z=torch.from_numpy(x)
            pred_parts=[]
            with torch.inference_mode():
                for s in range(0,n,args.batch_size):
                    inp=(F.normalize(z[s:s+args.batch_size],dim=-1)-mc['mean'])/mc['std']
                    pred_parts.append(model(inp).argmax(-1).numpy())
            save_prediction('mlp',seed,np.concatenate(pred_parts))
            path=ck_path(root,encoder,dataset,method,k,seed)
            ck=torch.load(path,map_location='cpu',weights_only=True)
            validate_ck(ck,encoder,dataset,method,k,seed,dim,test_contract)
            head=(ContinuousResidualHead(dim,ck['head_config'],kind='roda') if method=='residual' else RODAHead(dim,ck['head_config'],kind='proto' if method=='proto' else 'roda'))
            model=FeatureClassifier(head,ck['state_dict']['mean'],ck['state_dict']['std'])
            model.load_state_dict(ck['state_dict'],strict=True);model.eval()
            pred_parts=[]
            with torch.inference_mode():
                for s in range(0,n,args.batch_size):
                    pred_parts.append(model(z[s:s+args.batch_size])['logits'].argmax(-1).numpy())
            save_prediction(f'roda_{method}_k{k}',seed,np.concatenate(pred_parts))
    def write(name,rows):
        with (out/name).open('w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    write('test_metrics_per_run.csv',scores)
    write('test_predictions.csv',preds)
    write('test_per_class.csv',classrows)
    grouped=defaultdict(list)
    for r in scores:grouped[(r['encoder'],r['dataset'],r['method'])].append(r)
    from statistics import mean,stdev
    summary=[]
    for (encoder,dataset,method),records in sorted(grouped.items()):
        vals=[r['macro_f1'] for r in records]
        summary.append(dict(encoder=encoder,dataset=dataset,method=method,n_fits=len(vals),macro_f1_mean=mean(vals),macro_f1_sd=stdev(vals) if len(vals)>1 else ''))
    write('test_summary.csv',summary)
    (out/'protocol.json').write_text(json.dumps(dict(lock_sha256=LOCK_SHA,ood_protocol_sha256=OOD_PROTOCOL_SHA,ood_shift=OOD_SHIFT,ood_level=OOD_LEVEL,source='locked_checkpoints_and_baseline_artifacts',test_predictions_only=True,datasets=['malevis','malimg'],seeds=[42,43,44],note='No refit; controlled visual shift does not imply functional malware equivalence.'),indent=2)+'\n')
    assert len(scores)==4*(2+3+3)
    print('LOCKED_OOD_TEST_COMPLETE',len(scores),'model evaluations',out,flush=True)

if __name__=='__main__':main()
