#!/usr/bin/env python3
"""Read-only source-validation sweep of RODA semantic/residual logit fusion.

Uses the original working Narval audit for cache/contract/checkpoint verification.
No training, target-test access, or modification of historical runs.
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.metrics import f1_score

from roda_vlm.cache import read_cache
from roda_vlm.models import FeatureClassifier, RODAHead

EXPECTED = {
    'MNIST': (42, 43, 44),
    'MNIST-M': (42, 43, 44),
    'SVHN': (42, 43, 44),
    'SYN': (42, 43, 44),
    'USPS': (43, 44),
}
METHODS = ('roda_adv', 'roda_adv_ps')


def stable_seed(target, seed, subset_seed):
    digest = hashlib.sha256(f'{target}:{seed}:{subset_seed}'.encode()).hexdigest()
    return int(digest[:15], 16)


def load_model(ckpt):
    ck = torch.load(ckpt, map_location='cpu', weights_only=False)
    if ck.get('kind') != 'roda':
        raise ValueError(f'Expected RODA head: {ckpt}, got {ck.get("kind")}')
    head = RODAHead(ck['dimension'], ck['head_config'], ck['kind'])
    model = FeatureClassifier(head, ck['mean'], ck['std'])
    model.load_state_dict(ck['state_dict'], strict=True)
    return model.eval(), ck


def branch_forward(model, x):
    out = model(x)
    normalized = (F.normalize(x.float(), dim=-1, eps=1e-12) - model.mean) / model.std
    h = F.normalize(model.head.adapter(normalized), dim=-1)
    proto = F.normalize(model.head.prototypes, dim=-1)
    similarities = torch.einsum('bh,cph->bcp', h, proto) / model.head.cfg['temperature']
    semantic = torch.logsumexp(similarities, dim=2)
    full = out['logits']
    residual = full - semantic
    # Check independently against the actual residual classifier and learned gate.
    direct_residual = out['gate'] * model.head.residual_classifier(
        (h - out['affinities'] @ proto.flatten(0, 1))
        + (out['quantized'] - (h - out['affinities'] @ proto.flatten(0, 1))).detach()
    )
    if not torch.allclose(residual, direct_residual, atol=3e-5, rtol=3e-5):
        raise RuntimeError('Residual logit reconstruction does not match actual model')
    return out, semantic, residual


def f1(y, pred):
    return float(f1_score(y, pred, labels=list(range(10)), average='macro', zero_division=0))


def entropy_perplexity(codes, vocab):
    counts = np.bincount(codes.astype(np.int64), minlength=vocab)
    freq = counts / max(1, counts.sum())
    nonzero = freq[freq > 0]
    entropy = float(-(nonzero * np.log(nonzero)).sum())
    return {'unique_codes': int((counts > 0).sum()),
            'usage_fraction': float((counts > 0).mean()),
            'perplexity': float(np.exp(entropy)),
            'max_code_frequency': float(freq.max()),
            'entropy_normalized': float(entropy / np.log(vocab)) if vocab > 1 else 0.0}


LAMBDAS = (0.0, 0.5, 1.0, 2.0, 4.0, 8.0)


def evaluate(model, z, positions, labels, batch_size, target, seed, method, lambdas):
    sem_parts, residual_parts, gate_parts = [], [], []
    with torch.inference_mode():
        for start in range(0, len(positions), batch_size):
            ids = positions[start:start + batch_size]
            x = torch.as_tensor(np.asarray(z[ids], dtype=np.float32))
            out, semantic, residual = branch_forward(model, x)
            # Assert lambda=1 is the exact trained decision rule, per batch.
            if not torch.allclose(semantic + residual, out['logits'], atol=3e-5, rtol=3e-5):
                raise RuntimeError('Native fusion identity mismatch')
            sem_parts.append(semantic.cpu().numpy())
            residual_parts.append(residual.cpu().numpy())
            gate_parts.append(out['gate'].reshape(-1).cpu().numpy())
    sem = np.concatenate(sem_parts)
    res = np.concatenate(residual_parts)
    gates = np.concatenate(gate_parts)
    assert sem.shape == res.shape and len(sem) == len(labels)
    pred_sem = sem.argmax(axis=1)
    correct_sem = pred_sem == labels
    sem_margin = np.partition(sem, -2, axis=1)[:, -1] - np.partition(sem, -2, axis=1)[:, -2]
    mean_norm_sem = float(np.linalg.norm(sem, axis=1).mean())
    mean_norm_res = float(np.linalg.norm(res, axis=1).mean())
    rows = []
    predictions = []
    for lam in lambdas:
        fused = sem + lam * res
        pred = fused.argmax(axis=1)
        corr = pred == labels
        changed = pred != pred_sem
        f1_value = f1(labels, pred)
        rec = {
            'target': target, 'seed': int(seed), 'method': method,
            'lambda': float(lam), 'n': int(len(labels)),
            'macro_f1': f1_value,
            'macro_f1_semantic': f1(labels, pred_sem),
            'macro_f1_delta_vs_semantic': f1_value - f1(labels, pred_sem),
            'accuracy': float(corr.mean()),
            'accuracy_semantic': float(correct_sem.mean()),
            'flip_count': int(changed.sum()),
            'flip_rate': float(changed.mean()),
            'corrected_count': int((~correct_sem & corr).sum()),
            'degraded_count': int((correct_sem & ~corr).sum()),
            'mean_semantic_logit_norm': mean_norm_sem,
            'mean_gated_residual_logit_norm': mean_norm_res,
            'mean_gate': float(gates.mean()),
            'median_semantic_margin': float(np.median(sem_margin)),
            'source_only': True,
        }
        rows.append(rec)
        for j, pos in enumerate(positions):
            predictions.append({
                'target': target, 'seed': int(seed), 'method': method,
                'lambda': float(lam), 'cache_position': int(pos),
                'label': int(labels[j]),
                'prediction': int(pred[j]),
                'semantic_prediction': int(pred_sem[j]),
                'correct': int(corr[j]),
                'semantic_correct': int(correct_sem[j]),
                'semantic_margin': float(sem_margin[j]),
                'gate': float(gates[j]),
            })
    return rows, predictions


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--run-root', default='/project/def-missro01/RODA_VLM/runs/d343d6c21ee8a8f39711/qwen25vl3b')
    parser.add_argument('--output', default=str(Path.home() / 'roda_branch_diagnostic/fusion_sensitivity'))
    parser.add_argument('--lambdas', nargs='+', type=float, default=list(LAMBDAS))
    parser.add_argument('--save-predictions', action='store_true', help='Save all sampled source-only per-example predictions')
    parser.add_argument('--sample-cap', type=int, default=2000)
    parser.add_argument('--subset-seed', type=int, default=42)
    parser.add_argument('--batch-size', type=int, default=128)
    parser.add_argument('--targets', nargs='*', choices=list(EXPECTED), default=list(EXPECTED))
    parser.add_argument('--methods', nargs='+', choices=list(METHODS), default=list(METHODS))
    args = parser.parse_args()
    if args.sample_cap <= 0 or args.batch_size <= 0:
        parser.error('sample-cap and batch-size must be positive')
    if not args.lambdas or not all(np.isfinite(v) and v >= 0 for v in args.lambdas):
        parser.error('lambdas must be finite non-negative values')
    if 0.0 not in args.lambdas or 1.0 not in args.lambdas:
        parser.error('lambda=0 and lambda=1 are mandatory for audit invariants')
    if len(set(args.lambdas)) != len(args.lambdas):
        parser.error('duplicate lambda values')
    root = Path(args.run_root)
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    # All checkpoints under a study should use the same feature cache.
    first = None
    tasks = []
    for target in args.targets:
        for seed in EXPECTED[target]:
            for method in args.methods:
                cp = root / target / str(seed) / method / 'best.pt'
                if not cp.is_file():
                    raise FileNotFoundError(f'Required checkpoint absent: {cp}')
                tasks.append((target, seed, method, cp))
                if first is None:
                    first = cp
    _, first_ck = load_model(first)
    z, _, rows, contract = read_cache(Path(first_ck['cache_path']))
    if len(z) != len(rows):
        raise RuntimeError('Cache row/feature length mismatch')
    print('CACHE_LOADED', len(rows), z.shape, flush=True)
    results, all_predictions = [], []
    pos_cache = {}
    for i, (target, seed, method, cp) in enumerate(tasks, 1):
        model, ck = load_model(cp)
        if ck['target'] != target or int(ck['seed']) != seed or ck['method'] != method:
            raise RuntimeError(f'Checkpoint identity mismatch: {cp}')
        if ck.get('target_test_used') is not False:
            raise RuntimeError(f'Target leakage flag invalid: {cp}')
        if Path(ck['cache_path']).resolve() != Path(first_ck['cache_path']).resolve():
            raise RuntimeError(f'Mixed feature caches: {cp}')
        if ck['cache_contract'] != contract:
            raise RuntimeError(f'Mismatched extraction contract: {cp}')
        key = (target, seed)
        if key not in pos_cache:
            mask = ((rows.role == 'source_val') & (rows.domain != target)).to_numpy()
            positions = np.flatnonzero(mask)
            if len(positions) > args.sample_cap:
                rng = np.random.default_rng(stable_seed(target, seed, args.subset_seed))
                positions = np.sort(rng.choice(positions, args.sample_cap, replace=False))
            if not len(positions):
                raise RuntimeError(f'No source validation rows for {key}')
            if target in set(rows.iloc[positions].domain):
                raise RuntimeError(f'Target leakage in {key}')
            pos_cache[key] = positions
        positions = pos_cache[key]
        labels = rows.iloc[positions].label.to_numpy(dtype=np.int64)
        metrics, predictions = evaluate(
            model, z, positions, labels, args.batch_size,
            target, seed, method, args.lambdas
        )
        for record in metrics:
            record['selection_sha256'] = hashlib.sha256(positions.astype('<i8').tobytes()).hexdigest()
            record['checkpoint_path'] = str(cp)
        results.extend(metrics)
        if args.save_predictions:
            all_predictions.extend(predictions)
        native = next(r for r in metrics if r['lambda'] == 1.0)
        print(f'[{i:02d}/{len(tasks)}] {target:7s} {seed} {method:12s} '
              f'n={native["n"]} native_delta={native["macro_f1_delta_vs_semantic"]:+.5f} '
              f'flips={native["flip_count"]}', flush=True)

    df = pd.DataFrame(results)
    if set(args.methods) == set(METHODS):
        if not df.groupby(['target', 'seed'])['selection_sha256'].nunique().eq(1).all():
            raise RuntimeError('Paired source selection mismatch')
    if not df.groupby(['target', 'seed', 'method'])['selection_sha256'].nunique().eq(1).all():
        raise RuntimeError('Within-checkpoint selection mismatch')
    for _, grp in df.groupby(['target', 'seed', 'method']):
        zero = grp.loc[grp['lambda'] == 0.0].iloc[0]
        native = grp.loc[grp['lambda'] == 1.0].iloc[0]
        if abs(zero['macro_f1_delta_vs_semantic']) > 1e-12 or zero['flip_count'] != 0:
            raise RuntimeError('lambda=0 semantic-only identity failed')
        if int(native['n']) != int(zero['n']):
            raise RuntimeError('Inconsistent example count')
    df.to_csv(output / 'fusion_sensitivity.csv', index=False)
    if args.save_predictions:
        pd.DataFrame(all_predictions).to_csv(output / 'fusion_predictions_source_only.csv', index=False)
    grouped = df.groupby(['target', 'method', 'lambda'], as_index=False).agg(
        n_checkpoints=('seed', 'count'),
        delta_macro_f1_mean=('macro_f1_delta_vs_semantic', 'mean'),
        delta_macro_f1_std=('macro_f1_delta_vs_semantic', 'std'),
        flip_rate_mean=('flip_rate', 'mean'),
        corrections_mean=('corrected_count', 'mean'),
        degradations_mean=('degraded_count', 'mean'),
    )
    grouped.to_csv(output / 'fusion_grouped.csv', index=False)
    print('\n===== GLOBAL LAMBDA SWEEP (SOURCE VALIDATION ONLY) =====')
    print(df.groupby(['method', 'lambda']).agg(
        delta_mean=('macro_f1_delta_vs_semantic', 'mean'),
        flip_rate=('flip_rate', 'mean'),
        corrections=('corrected_count', 'mean'),
        degradations=('degraded_count', 'mean'),
    ).round(6).to_string())
    summary = {
        'checkpoint_root': str(root), 'sample_cap': args.sample_cap,
        'subset_seed': args.subset_seed, 'rows': len(df),
        'n_checkpoints': len(tasks), 'lambdas': list(args.lambdas),
        'model_variant': 'frozen checkpoints, post-training logit intervention',
        'protocol': 'source_val only; excluded held-out target',
        'lambda_1': 'original learned fusion; exact logits identity verified',
        'lambda_0': 'semantic-only branch; exact identity verified',
        'selection_policy': 'diagnostic only; no lambda selection based on target_test',
        'files': ['fusion_sensitivity.csv', 'fusion_grouped.csv'] +
                 (['fusion_predictions_source_only.csv'] if args.save_predictions else []),
    }
    (output / 'protocol.json').write_text(json.dumps(summary, indent=2) + '\n')
    print('\nRODA_FUSION_SENSITIVITY_PASS', flush=True)
    print('OUTPUT', output, flush=True)


if __name__ == '__main__':
    main()
