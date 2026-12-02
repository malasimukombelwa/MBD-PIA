#!/usr/bin/env python3
"""Read-only RODA source-validation branch diagnostic.

Requires the RODA-VLM project and dependencies on Narval.
This script never accesses target_test rows, never retrains, and never writes into project runs.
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


def evaluate(model, z, positions, labels, batch_size, target, seed, method):
    pred_full, pred_sem, norms_s, norms_r, gates, margins, all_codes = ([] for _ in range(7))
    logit_margin_changes = []
    with torch.inference_mode():
        for start in range(0, len(positions), batch_size):
            ids = positions[start:start + batch_size]
            x = torch.as_tensor(np.asarray(z[ids], dtype=np.float32))
            out, sem, residual = branch_forward(model, x)
            full = out['logits']
            pred_full.extend(full.argmax(1).cpu().numpy().tolist())
            pred_sem.extend(sem.argmax(1).cpu().numpy().tolist())
            norms_s.extend(sem.norm(dim=1).cpu().numpy().tolist())
            norms_r.extend(residual.norm(dim=1).cpu().numpy().tolist())
            gates.extend(out['gate'].reshape(-1).cpu().numpy().tolist())
            margins.extend((sem.topk(2, dim=1).values[:, 0] - sem.topk(2, dim=1).values[:, 1]).cpu().numpy().tolist())
            all_codes.append(out['codes'].cpu().numpy())
            # Difference in the top two semantic-class margins after adding residual logits.
            ranked = sem.topk(2, dim=1).indices
            delta = residual.gather(1, ranked[:, :1]) - residual.gather(1, ranked[:, 1:2])
            logit_margin_changes.extend(delta.reshape(-1).cpu().numpy().tolist())
    pred_full = np.asarray(pred_full)
    pred_sem = np.asarray(pred_sem)
    norms_s = np.asarray(norms_s)
    norms_r = np.asarray(norms_r)
    gates = np.asarray(gates)
    margins = np.asarray(margins)
    all_codes = np.concatenate(all_codes, axis=0)
    correct_sem = pred_sem == labels
    correct_full = pred_full == labels
    flips = pred_sem != pred_full
    corrected = ~correct_sem & correct_full
    degraded = correct_sem & ~correct_full
    ratio = norms_r / np.maximum(norms_s, 1e-12)
    result = {'target': target, 'seed': int(seed), 'method': method,
              'n': int(len(labels)), 'macro_f1_full': f1(labels, pred_full),
              'macro_f1_semantic': f1(labels, pred_sem),
              'macro_f1_delta': f1(labels, pred_full) - f1(labels, pred_sem),
              'accuracy_full': float(correct_full.mean()),
              'accuracy_semantic': float(correct_sem.mean()),
              'flip_count': int(flips.sum()), 'flip_rate': float(flips.mean()),
              'corrected_count': int(corrected.sum()),
              'degraded_count': int(degraded.sum()),
              'flips_semantic_wrong': int((flips & ~correct_sem).sum()),
              'flips_semantic_right': int((flips & correct_sem).sum()),
              'mean_semantic_logit_norm': float(norms_s.mean()),
              'mean_residual_logit_norm': float(norms_r.mean()),
              'median_residual_semantic_norm_ratio': float(np.median(ratio)),
              'mean_gate': float(gates.mean()),
              'median_gate': float(np.median(gates)),
              'gate_p10': float(np.quantile(gates, .1)),
              'gate_p90': float(np.quantile(gates, .9)),
              'median_semantic_margin': float(np.median(margins)),
              'mean_abs_residual_top2_margin_change': float(np.mean(np.abs(logit_margin_changes))),
              'source_only': True}
    usage = []
    for level in range(all_codes.shape[1]):
        stats = entropy_perplexity(all_codes[:, level], model.head.cfg['codes'])
        usage.append({'target': target, 'seed': int(seed), 'method': method,
                      'level': level + 1, 'n': len(labels), **stats})
    bins = [(-np.inf, .1, '<0.1'), (.1, .5, '0.1-0.5'), (.5, 1., '0.5-1'),
            (1., 2., '1-2'), (2., np.inf, '>=2')]
    margin_rows = []
    for lo, hi, label in bins:
        selected = (margins >= lo) & (margins < hi)
        if selected.any():
            margin_rows.append({'target': target, 'seed': int(seed), 'method': method,
                                'margin_bin': label, 'n': int(selected.sum()),
                                'flip_count': int(flips[selected].sum()),
                                'flip_rate': float(flips[selected].mean()),
                                'corrected_count': int(corrected[selected].sum()),
                                'degraded_count': int(degraded[selected].sum()),
                                'mean_gate': float(gates[selected].mean()),
                                'mean_ratio': float(ratio[selected].mean())})
    return result, usage, margin_rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--run-root', default='/project/def-missro01/RODA_VLM/runs/d343d6c21ee8a8f39711/qwen25vl3b')
    parser.add_argument('--output', default=str(Path.home() / 'roda_ablation_audit/results/multidomain'))
    parser.add_argument('--sample-cap', type=int, default=2000)
    parser.add_argument('--subset-seed', type=int, default=42)
    parser.add_argument('--batch-size', type=int, default=128)
    parser.add_argument('--targets', nargs='*', choices=list(EXPECTED), default=list(EXPECTED))
    parser.add_argument('--methods', nargs='+', choices=list(METHODS), default=list(METHODS))
    args = parser.parse_args()
    if args.sample_cap <= 0 or args.batch_size <= 0:
        parser.error('sample-cap and batch-size must be positive')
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
    results, usages, margins = [], [], []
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
        record, usage, margin = evaluate(model, z, positions, labels,
                                         args.batch_size, target, seed, method)
        record['selection_sha256'] = hashlib.sha256(positions.astype('<i8').tobytes()).hexdigest()
        results.append(record)
        usages.extend(usage)
        margins.extend(margin)
        print(f'[{i:02d}/{len(tasks)}] {target:7s} {seed} {method:12s} '
              f'n={record["n"]} delta={record["macro_f1_delta"]:+.5f} '
              f'flips={record["flip_count"]} corrections={record["corrected_count"]} '
              f'harms={record["degraded_count"]}', flush=True)
    df = pd.DataFrame(results)
    codes_df = pd.DataFrame(usages)
    bins_df = pd.DataFrame(margins)
    df.to_csv(output / 'branch_summary.csv', index=False)
    codes_df.to_csv(output / 'codebook_usage.csv', index=False)
    bins_df.to_csv(output / 'margin_bins.csv', index=False)
    # Check each method compares identical source-validation indices.
    if set(args.methods) == set(METHODS):
        assert df.groupby(['target', 'seed'])['selection_sha256'].nunique().eq(1).all()
    print('\n===== MACRO-F1 DELTA (FULL - SEMANTIC) =====')
    print(df.groupby(['target', 'method']).agg(n_seeds=('seed', 'count'),
            delta_mean=('macro_f1_delta', 'mean'), delta_std=('macro_f1_delta', 'std'),
            flip_mean=('flip_rate', 'mean'), corrected_mean=('corrected_count', 'mean'),
            degraded_mean=('degraded_count', 'mean')).round(5).to_string())
    print('\n===== CODEBOOK USAGE =====')
    print(codes_df.groupby(['method', 'level'])[
        ['usage_fraction', 'perplexity', 'max_code_frequency']].mean().round(4).to_string())
    summary = {'checkpoint_root': str(root), 'sample_cap': args.sample_cap,
               'subset_seed': args.subset_seed, 'rows': len(df),
               'model_variant': 'RODA branch intervention; NO retraining',
               'protocol': 'source_val only, excluded held-out target',
               'files': ['branch_summary.csv', 'codebook_usage.csv', 'margin_bins.csv']}
    (output / 'protocol.json').write_text(json.dumps(summary, indent=2) + '\n')
    print('\nRODA_MULTIDOMAIN_BRANCH_AUDIT_PASS', flush=True)
    print('OUTPUT', output, flush=True)


if __name__ == '__main__':
    main()
