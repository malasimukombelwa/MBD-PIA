"""Export token IDs and diagnose code usage; probes are descriptive, not privacy guarantees."""
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from .cache import read_cache
from .io import atomic, save_npz, write_json
from .train import load_classifier


def export(cache_dir, checkpoint):
    z, _, rows, cc = read_cache(cache_dir)
    ck = torch.load(checkpoint, map_location="cpu", weights_only=False)
    assert ck["cache_contract"] == cc
    if ck["kind"] != "roda": raise ValueError("Discrete diagnostics require a RODA checkpoint")
    model = load_classifier(ck, "cpu")
    outputs=[]
    with torch.no_grad():
        for block in np.array_split(z, max(1,int(np.ceil(len(z)/512)))):
            out=model(torch.tensor(block))
            outputs.append({k:out[k].numpy() for k in ['codes','affinities','latent','quantized','gate']})
    arrays={k:np.concatenate([o[k] for o in outputs]) for k in outputs[0]}
    folder=Path(checkpoint).parent/'discrete'
    save_npz(folder/'tokens_and_representations.npz',**arrays)
    table=rows.copy()
    table['prototype_token']=arrays['affinities'].argmax(1)
    for l in range(ck['head_config']['levels']):table[f'residual_token_{l}']=arrays['codes'][:,l]
    atomic(folder/'tokens.csv',lambda p:table.to_csv(p,index=False))
    train=(rows.role=='source_train')&(rows.domain!=ck['target'])
    val=(rows.role=='source_val')&(rows.domain!=ck['target'])
    usage=[]
    for level in range(ck['head_config']['levels']):
        count=np.bincount(arrays['codes'][train,level],minlength=ck['head_config']['codes'])
        probabilities=count[count>0]/count.sum()
        perplexity=float(np.exp(-(probabilities*np.log(probabilities)).sum()))
        usage.append(dict(level=level,active_codes=int((count>0).sum()),normalized_perplexity=perplexity/len(count)))
    probes=[]
    # Each probe scaler fitted exclusively to source_train. No target test model selection.
    for representation in ['latent','quantized']:
        feature=arrays[representation]
        mean=feature[train].mean(0);std=feature[train].std(0).clip(1e-4)
        x=(feature-mean)/std
        for label in ['label','domain']:
            probe=LogisticRegression(max_iter=1000,class_weight='balanced',random_state=ck['seed'])
            probe.fit(x[train],rows.loc[train,label])
            prediction=probe.predict(x[val])
            probes.append(dict(representation=representation,probe=label,macro_f1=float(f1_score(rows.loc[val,label],prediction,average='macro',zero_division=0))))
    write_json(folder/'diagnostics.json',dict(usage=usage,probes=probes,mean_gate_source_train=float(arrays['gate'][train].mean()),
        limitation='Hybrid classifier: affinities and gate remain continuous. Exported IDs are discrete; this is not a tokenizer pretrained across domains or a confidentiality guarantee.'))
    return folder
