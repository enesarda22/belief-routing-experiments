"""Verify or reproduce the five fixed Mamba-2 selections in Figure 6.

This does not select models, move the frontier, or change the heatmap sweeps.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import sys

import numpy as np
import torch
from torch.nn import functional as F

import run as experiment


HERE = Path(__file__).resolve().parent
DATA = HERE / 'data' / 'mamba2_frontier_audit.json'


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_json(path, value, exclusive=False):
    with Path(path).open('x' if exclusive else 'w') as stream:
        json.dump(value, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write('\n')


def load_bundle(path=DATA):
    bundle = json.loads(Path(path).read_text())
    selections = bundle['selections']
    if ([(s['selection']['R'], s['selection']['Hd'], s['selection']['checkpoint'])
         for s in selections] != [(8,64,12000), (16,128,12000), (32,512,12000),
                                  (64,2048,12000), (128,8192,10000)]):
        raise ValueError('Expected the five fixed Figure 6 selections')
    fresh = bundle['protocol']['fresh_evaluation']
    if (fresh['episodes'], fresh['bootstrap_replicates'], fresh['confidence_level'],
            fresh['success_threshold']) != (2048, 20000, .95, .8):
        raise ValueError('Independent evaluation protocol changed')
    cfg = experiment.load_config()
    for item in selections:
        if item['cell'] != cell_for(item['selection'], cfg):
            raise ValueError('Bundled cell differs from release training configuration')
    if bundle['training']['checkpoints'] != cfg['resource_scaling']['checkpoints']:
        raise ValueError('Historical checkpoint schedule changed')
    return bundle


def cell_for(selection, cfg):
    matches = [cell for cell in experiment.experiment_grid('resource_scaling', cfg)
               if cell['family'] == 'mamba2' and cell['R'] == selection['R']
               and cell['Hd'] == selection['Hd']
               and cell['initialization'] == selection['init_seed']
               and cell['stream_base'] == selection['stream_base']
               and cell['lr'] == selection['learning_rate']]
    if len(matches) != 1:
        raise ValueError('Frozen selection does not match the release experiment grid')
    return matches[0]


def score_and_ci(numerator, denominator, seed, replicates=20000):
    numerator, denominator = np.asarray(numerator), np.asarray(denominator)
    if (numerator.ndim != 1 or numerator.shape != denominator.shape
            or not np.isfinite(numerator).all() or not np.isfinite(denominator).all()
            or np.any(denominator <= 0)):
        raise ValueError('Invalid paired episode KL sums')
    score = float(1 - numerator.sum() / denominator.sum())
    rng, draws = np.random.default_rng(seed), np.empty(replicates)
    for start in range(0, replicates, 128):
        ids = rng.integers(0, len(numerator),
                           (min(128, replicates-start), len(numerator)))
        draws[start:start+len(ids)] = 1 - numerator[ids].sum(1) / denominator[ids].sum(1)
    return score, np.quantile(draws, [.025, .975]).tolist()


def metrics_and_terms(outputs, bank, oracle):
    """Original float64 sigmoid, KL clipping, mask, and pooled score."""
    with np.errstate(over='ignore'):
        prediction = 1 / (1 + np.exp(-outputs[..., 0].astype(np.float64)))
    mask = bank['arrived']
    model_kl = experiment.bernoulli_kl(oracle[mask], prediction[mask])
    prior_kl = experiment.bernoulli_kl(oracle[mask], np.full(int(mask.sum()), .5))
    target, probability = bank['targets'].astype(np.float64), np.clip(prediction, 1e-12, 1-1e-12)
    accuracy = float((outputs[..., 1:1+bank['R_arms']].argmax(-1)[mask]
                      == bank['src_arm'][mask]).mean())
    metrics = {
        'predictive_F_scored': float(1 - model_kl.sum()/prior_kl.sum()),
        'excess_kl_per_scored': float(model_kl.mean()),
        'bayes_gain_per_scored': float(prior_kl.mean()),
        'realized_nll_scored': float(-np.mean(target[mask]*np.log(probability[mask])
                                            +(1-target[mask])*np.log1p(-probability[mask]))),
        'brier_scored': float(((prediction[mask]-target[mask])**2).mean()),
        'retrieval_accuracy': accuracy,
        'retrieval_normalized': float(max(0., (accuracy-1/bank['R_arms'])/(1-1/bank['R_arms']))),
    }
    if not all(math.isfinite(value) for value in metrics.values()):
        raise FloatingPointError('Non-finite evaluation metrics')
    numerator, denominator = np.zeros(mask.shape), np.zeros(mask.shape)
    numerator[mask], denominator[mask] = model_kl, prior_kl
    numerator, denominator = numerator.sum(1), denominator.sum(1)
    if not math.isclose(metrics['predictive_F_scored'],
                        float(1-numerator.sum()/denominator.sum()), rel_tol=0, abs_tol=1e-12):
        raise ValueError('Episode sums disagree with original pooled score')
    return metrics, numerator, denominator, mask.sum(1)


def evaluate(model, bank, oracle, device):
    model.eval()
    outputs = []
    with torch.no_grad():
        for start in range(0, len(bank['tokens']), 16):
            tokens = torch.from_numpy(bank['tokens'][start:start+16]).to(device)
            outputs.append(model(tokens).float().cpu().numpy())
    model.train()
    return metrics_and_terms(np.concatenate(outputs), bank, oracle)


def compare(original, reproduced, tolerances):
    if set(original) != set(reproduced) or set(original) != set(tolerances):
        raise ValueError('Missing or unexpected reproduction diagnostics')
    checks = {}
    for key, expected in original.items():
        actual, tolerance = reproduced[key], tolerances[key]
        difference = abs(actual-expected)
        limit = tolerance['atol'] + tolerance['rtol']*abs(expected)
        checks[key] = {'difference': difference, 'limit': limit,
                       'passed': math.isfinite(actual) and difference <= limit}
    if 'predictive_F_scored' in original:
        checks['threshold_classification'] = {'passed':
            (original['predictive_F_scored'] >= .8) == (reproduced['predictive_F_scored'] >= .8)}
    return checks


def check_history(item, record, protocol):
    target = item['selection']['checkpoint']
    steps = {step for step in item['original_validation']['history'] if int(step) <= target}
    checks = {}
    for kind, reference in (('validation', 'history'), ('training', 'training_history')):
        if set(record[kind]) != steps:
            raise ValueError('Reproduction history does not reach the fixed selected checkpoint')
        checks[kind] = {step: compare(item['original_validation'][reference][step], metrics,
                                     protocol[kind])
                        for step, metrics in record[kind].items()}
    if not all(field['passed'] for kind in checks.values()
               for checkpoint in kind.values() for field in checkpoint.values()):
        raise ValueError('Historical scalar diagnostics did not reproduce; no fresh evaluation')
    return checks


def source_hashes():
    return {name: sha256(path) for name, path in (
        ('audit_manifest', DATA), ('audit_utility', __file__), ('experiment', HERE/'run.py'),
        ('config', HERE/'config.json'),
        ('mamba2', HERE.parents[1]/'src/tpomdp/models/practical/mamba2.py'))}


def update(model, optimizer, batch, step, cfg, device):
    tokens = torch.from_numpy(batch['tokens']).to(device)
    targets = torch.from_numpy(batch['targets']).to(device)
    arrived = torch.from_numpy(batch['arrived']).to(device)
    prediction = model(tokens).float()
    loss = F.binary_cross_entropy_with_logits(prediction[...,0][arrived], targets[arrived])
    if step <= cfg['shared_training']['source_key_auxiliary_loss_until']:
        source_arm = torch.from_numpy(batch['src_arm'].astype(np.int64)).to(device)
        loss = loss + cfg['shared_training']['source_key_auxiliary_weight'] * F.cross_entropy(
            prediction[...,1:1+cfg['task']['arms']][arrived], source_arm[arrived])
    if not torch.isfinite(loss):
        raise FloatingPointError('Non-finite training loss')
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    norm = torch.nn.utils.clip_grad_norm_(model.parameters(), cfg['shared_training']['gradient_clip'])
    if not torch.isfinite(norm):
        raise FloatingPointError('Non-finite training gradient')
    optimizer.step()
    return {'loss': float(loss.detach()), 'gradient_norm_before_clip': float(norm.detach())}


def replay_one(index, bundle, output, device):
    if (output/'STOP.json').exists():
        raise RuntimeError('An earlier replay failed; no retries or replacement selections')
    item, cfg = bundle['selections'][index], experiment.load_config()
    selection, protocol = item['selection'], bundle['protocol']['reproduction_tolerances']
    cell = cell_for(selection, cfg)
    folder = output/f'selection_{index}'
    folder.mkdir(parents=True, exist_ok=False)
    record = {'selection': selection, 'status': 'running', 'step': 0,
              'validation': {}, 'training': {}, 'source_hashes': source_hashes(),
              'environment': {'python': sys.version.split()[0],
                              'torch': str(torch.__version__), 'numpy': np.__version__,
                              'device': str(device), 'cuda': torch.version.cuda,
                              'cudnn': torch.backends.cudnn.version(),
                              'threads': torch.get_num_threads(),
                              'cudnn_benchmark': torch.backends.cudnn.benchmark,
                              'cudnn_deterministic': torch.backends.cudnn.deterministic,
                              'deterministic_algorithms': torch.are_deterministic_algorithms_enabled(),
                              'matmul_tf32': torch.backends.cuda.matmul.allow_tf32,
                              'cudnn_tf32': torch.backends.cudnn.allow_tf32,
                              'gpu': torch.cuda.get_device_name(device) if device.type=='cuda' else None}}
    write_json(folder/'attempt.json', record, exclusive=True)
    bank = experiment._task_for_cell('resource_scaling', cell, 256,
                                    cfg['resource_scaling']['validation_seed_base']+selection['R']-32, cfg)
    oracle = experiment.exact_beta_filter(bank)
    model = experiment._model_for_cell('resource_scaling', cell, bank['tokens'].shape[-1], cfg, device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=selection['learning_rate'],
                                 weight_decay=.01, betas=(.9,.999), eps=1e-8)
    try:
        for step in range(1, selection['checkpoint']+1):
            if (output/'STOP.json').exists():
                raise RuntimeError('Another replay failed; stopping without fresh evaluation')
            batch = experiment._task_for_cell('resource_scaling', cell, 32,
                                              cell['stream_base']+step, cfg)
            training = update(model, optimizer, batch, step, cfg, device)
            record['step'] = step
            if step in bundle['training']['checkpoints']:
                metrics, _, _, _ = evaluate(model, bank, oracle, device)
                record['validation'][str(step)], record['training'][str(step)] = metrics, training
                for kind, reference, actual in (('validation','history',metrics),
                                                ('training','training_history',training)):
                    checks = compare(item['original_validation'][reference][str(step)], actual, protocol[kind])
                    if not all(check['passed'] for check in checks.values()):
                        record['failed_checks'] = {'kind': kind, 'step': step, 'fields': checks}
                        raise ValueError('Historical scalar diagnostics did not reproduce')
                print(f"R={selection['R']} update={step} validation={metrics['predictive_F_scored']:.9f}", flush=True)
        record['checks'] = check_history(item, record, protocol)
        record['status'] = 'reproduction_passed'
    except BaseException as error:
        record.update(status='failed', error=str(error))
        if not (output/'STOP.json').exists():
            write_json(output/'STOP.json', {'index': index, 'error': str(error)}, exclusive=True)
        raise
    finally:
        torch.save({'model': experiment.portable(model.state_dict()),
                    'optimizer': experiment.portable(optimizer.state_dict()),
                    'step': record['step'], 'selection': selection}, folder/'checkpoint.pt')
        record['checkpoint_sha256'] = sha256(folder/'checkpoint.pt')
        write_json(folder/'reproduction.json', record)


def require_reproductions(bundle, output):
    if (output/'STOP.json').exists():
        raise RuntimeError('A replay failed; fresh evaluation is prohibited')
    records = []
    for index, item in enumerate(bundle['selections']):
        folder = output/f'selection_{index}'
        record = json.loads((folder/'reproduction.json').read_text())
        if (record['status'] != 'reproduction_passed' or record['selection'] != item['selection']
                or record['step'] != item['selection']['checkpoint']
                or record['source_hashes'] != source_hashes()
                or record['checkpoint_sha256'] != sha256(folder/'checkpoint.pt')):
            raise ValueError('Missing, changed, or unverified frozen reproduction')
        check_history(item, record, bundle['protocol']['reproduction_tolerances'])
        records.append(record)
    return records


def test_all(bundle, output, device):
    records = require_reproductions(bundle, output)  # Before generating ANY fresh bank.
    fresh, cfg, results = bundle['protocol']['fresh_evaluation'], experiment.load_config(), []
    for index, (item, record) in enumerate(zip(bundle['selections'], records)):
        selection, folder = item['selection'], output/f'selection_{index}'
        write_json(folder/'test_attempt.json', {'seed': fresh['seeds'][index],
                   'selection': selection, 'checkpoint_sha256': record['checkpoint_sha256']}, exclusive=True)
        cell = cell_for(selection, cfg)
        checkpoint = torch.load(folder/'checkpoint.pt', map_location='cpu', weights_only=True)
        if checkpoint['selection'] != selection or checkpoint['step'] != selection['checkpoint']:
            raise ValueError('Wrong frozen checkpoint identity')
        d_in = experiment.staggered_spans(cfg['task']['arms'], selection['R'], cfg)['total']
        model = experiment._model_for_cell('resource_scaling', cell, d_in, cfg, device)
        model.load_state_dict(checkpoint['model'], strict=True)
        require_reproductions(bundle, output)
        bank = experiment._task_for_cell('resource_scaling', cell, 2048, fresh['seeds'][index], cfg)
        metrics, numerator, denominator, counts = evaluate(model, bank, experiment.exact_beta_filter(bank), device)
        score, ci = score_and_ci(numerator, denominator, fresh['bootstrap_seeds'][index])
        if abs(score-metrics['predictive_F_scored']) > 1e-12:
            raise ValueError('Original score differs from saved episode terms')
        if sha256(folder/'checkpoint.pt') != record['checkpoint_sha256']:
            raise ValueError('Frozen checkpoint changed during evaluation')
        with (folder/'episode_terms.npz').open('xb') as stream:
            np.savez_compressed(stream, excess_kl_sum=numerator,
                                bayes_gain_sum=denominator, scored_token_count=counts)
        original = item['original_validation']['selected_score']
        result = {'selection': selection, 'original_validation_score': original,
                  'reproduced_validation_score': record['validation'][str(selection['checkpoint'])]['predictive_F_scored'],
                  'independent_test_score': score, 'confidence_interval_95': ci,
                  'classification_preserved': (score>=.8)==(original>=.8),
                  'test_S_ge_0_8': score>=.8, 'ci_includes_0_8': ci[0]<=.8<=ci[1],
                  'episodes': 2048, 'fresh_seed': fresh['seeds'][index],
                  'bootstrap_seed': fresh['bootstrap_seeds'][index], 'bootstrap_replicates': 20000,
                  'checkpoint_sha256': record['checkpoint_sha256'],
                  'episode_terms_sha256': sha256(folder/'episode_terms.npz')}
        write_json(folder/'independent_test.json', result, exclusive=True)
        results.append(result)
    write_json(output/'independent_test_summary.json', {'selections': results,
               'interval_scope': fresh['interval_scope'], 'frontier_reselected': False}, exclusive=True)
    return results


def verify_bundle(bundle, directory=HERE/'data'):
    path = directory/bundle['episode_terms']['file']
    if sha256(path) != bundle['episode_terms']['sha256']:
        raise ValueError('Bundled episode data checksum mismatch')
    fresh = bundle['protocol']['fresh_evaluation']
    with np.load(path, allow_pickle=False) as arrays:
        for key in ('excess_kl_sum','bayes_gain_sum','scored_token_count'):
            if arrays[key].shape != (5,2048):
                raise ValueError('Expected five banks of 2048 episodes')
        for index, item in enumerate(bundle['selections']):
            reproduced = item['reproduced_validation']
            check_history(item, {'validation': reproduced['history'],
                                 'training': reproduced['training_history']},
                          bundle['protocol']['reproduction_tolerances'])
            score, ci = score_and_ci(arrays['excess_kl_sum'][index], arrays['bayes_gain_sum'][index],
                                     fresh['bootstrap_seeds'][index])
            expected = item['independent_test']
            if (abs(score-expected['score'])>1e-12
                    or not np.allclose(ci, expected['confidence_interval_95'], rtol=0, atol=1e-12)):
                raise ValueError('Bundled score or confidence interval does not reproduce')
            if (expected['classification_preserved'] != ((score>=.8)==(item['original_validation']['selected_score']>=.8))
                    or expected['confidence_interval_crosses_0_8'] != (ci[0]<=.8<=ci[1])):
                raise ValueError('Bundled threshold interpretation changed')
            print(f"R={item['selection']['R']:3} Hd={item['selection']['Hd']:4} "
                  f"test={score:.9f} 95% CI=[{ci[0]:.9f}, {ci[1]:.9f}]")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=('verify','replay','evaluate'))
    parser.add_argument('--out', type=Path, default=Path('outputs/content_routing_frontier_audit'))
    parser.add_argument('--device', default='auto')
    parser.add_argument('--index', type=int, choices=range(5), help='Replay one frozen selection only')
    args = parser.parse_args()
    bundle = load_bundle()
    if args.command == 'verify':
        verify_bundle(bundle)
        return
    if args.index is not None and args.command != 'replay':
        parser.error('--index is available only for replay')
    reference = bundle['environment']
    torch.set_num_threads(reference['threads'])
    torch.backends.cudnn.benchmark = reference['cudnn_benchmark']
    torch.backends.cudnn.deterministic = reference['cudnn_deterministic']
    torch.use_deterministic_algorithms(reference['deterministic_algorithms'])
    experiment.configure_float32()
    device = experiment.device_from_name(args.device)
    if args.command == 'replay':
        for index in range(5) if args.index is None else [args.index]:
            replay_one(index, bundle, args.out, device)
    else:
        test_all(bundle, args.out, device)


if __name__ == '__main__':
    main()
