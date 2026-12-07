"""Paired Monte Carlo evaluation after independent operating-point calibration."""

from dataclasses import asdict
import csv
import hashlib
import json
from pathlib import Path
import platform
import subprocess
import sys
from time import perf_counter

import numpy as np
import scipy

from .aligator import detect_aol
from .bayes import BayesianConfig, detect_offline, detect_online
from .calibration import METHODS, fit_calibration
from .common import bayesian_fdr, probability
from .evidence import evidence_table
from .hazards import HazardConfig
from .metrics import bootstrap_mean, mask_metrics, onset_delays
from .simulation import SimulationConfig, deterministic_seed, simulate
from .wiser import WiserConfig, detect_wiser


def write_csv(path, rows):
    if not rows:
        return
    with Path(path).open('w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        for row in rows:
            writer.writerow({k: json.dumps(v, sort_keys=True) if isinstance(v, dict) else v for k, v in row.items()})


def experiment_configs(spec):
    if 'cases' in spec:
        cases = [SimulationConfig(**case) for case in spec['cases']]
    else:
        cases = []
        for n in spec['lengths']:
            for layout in spec['layouts']:
                if layout == 'null':
                    cases.append(SimulationConfig(n=n, layout='null', prevalence=0, delta=0,
                                                  gamma=spec.get('gamma', 0.5)))
                else:
                    for prevalence in spec['prevalences']:
                        for delta in spec['deltas']:
                            cases.append(SimulationConfig(n=n, layout=layout, prevalence=prevalence,
                                                          delta=delta, gamma=spec.get('gamma', 0.5)))
    if not cases or len(set(cases)) != len(cases):
        raise ValueError('benchmark cases must be nonempty and unique')
    return cases


def _case_id(case):
    name = f'{case.layout}_n{case.n}_pi{case.prevalence:g}_d{case.delta:g}_g{case.gamma:g}'
    return name if case.short_length == 16 else name + f'_short{case.short_length}'


def summarize(rows, seed):
    groups = {}
    keys = ('case', 'n', 'layout', 'prevalence', 'delta', 'gamma', 'method', 'level')
    for row in rows:
        key = tuple(row[name] for name in keys)
        groups.setdefault(key, []).append(row)
    summaries = []
    metrics = ('region_iou', 'region_fdp', 'region_fpr', 'region_recall', 'token_iou', 'token_fdp',
               'token_fpr', 'token_recall', 'discoveries', 'runtime_ms', 'delay', 'missed_region_fraction')
    for key, group in groups.items():
        summary = dict(zip(keys, key))
        summary['replicates'] = len(group)
        summary['candidate'] = group[0]['candidate']
        summary['abstain'] = group[0]['abstain']
        for metric in metrics:
            rng = np.random.default_rng(deterministic_seed(seed, 'bootstrap', key, metric))
            mean, low, high = bootstrap_mean([r[metric] for r in group], rng)
            label = metric.replace('_fdp', '_fdr')
            summary[label], summary[label + '_low'], summary[label + '_high'] = mean, low, high
        for target in ('region', 'token'):
            summary[target + '_mfdr'] = sum(r[target + '_fp'] for r in group) / max(sum(r['discoveries'] for r in group), 1)
        summary['total_regions'] = sum(r['region_count'] for r in group)
        summary['total_missed_regions'] = sum(r['missed_regions'] for r in group)
        summaries.append(summary)
    return summaries


def numerical_report(summaries, output):
    lines = [
        'SOFT RED–GREEN WATERMARK LOCALIZATION — NUMERICAL SUMMARY',
        'Comparators: Bayesian offline, Bayesian online, WISER, AOL (circular Aligator).',
        'Only Bayesian online is a causal detector in this benchmark.',
        'All methods use independent calibration; level denotes its empirical FDR target.',
        'Calibration maximizes region IoU subject to non-null FDR and all-null discovery probability <= target.',
        'Calibration is pooled per length/gamma; parameters are frozen before evaluation and may abstain.',
        'Finite calibration does not guarantee the same FDR on new data or every scenario.',
        'FDR = mean replicate FDP; mFDR is pooled FP / pooled discoveries; FPR has a null-position denominator.',
        'IoU(empty, empty)=1. All-null cases are separate; null recall is undefined.',
        '95% percentile bootstrap intervals resample independent evaluation documents.',
        'Runtime excludes shared evidence preparation and calibration (see metadata.json).',
        'Online delay conditions on detected regions; misses are reported separately.',
        '', 'PRIMARY CALIBRATION TARGET: 0.05', '',
    ]
    primary = [r for r in summaries if np.isclose(r['level'], 0.05)] or summaries
    for is_null in (False, True):
        lines.append('ALL-NULL CONTROLS' if is_null else 'REGION EXPERIMENTS')
        for r in primary:
            if (r['layout'] == 'null') != is_null:
                continue
            lines.append(
                f"{r['case']} | {r['method']} | B={r['replicates']} | "
                f"IoU={r['region_iou']:.4f} [{r['region_iou_low']:.4f}, {r['region_iou_high']:.4f}] | "
                f"FDR={r['region_fdr']:.4f} [{r['region_fdr_low']:.4f}, {r['region_fdr_high']:.4f}] | "
                f"FPR={r['region_fpr']:.4f} | recall={r['region_recall']:.4f} | "
                f"token IoU={r['token_iou']:.4f} | token FDR={r['token_fdr']:.4f} | ms={r['runtime_ms']:.3f}"
            )
        lines.append('')
    lines += ['All levels and uncertainties: summary.csv. Paired measurements: replicates.csv.',
              'Chosen parameters: calibration_selected.csv. Full search: calibration_candidates.csv.',
              'Calibration seeds/scenarios: calibration_sequences.csv. Figure data: figures/*.csv.']
    Path(output, 'summary.txt').write_text('\n'.join(lines) + '\n')


def _select(method, parameters, green, gamma, offline, online, aol):
    if parameters.get('abstain'):
        return np.zeros(len(green), dtype=bool)
    if method == 'bayes_offline':
        return bayesian_fdr(1 - offline.watermark_probability, parameters['level'])
    if method == 'bayes_online':
        return online.watermark_probability >= 1 - parameters['level']
    if method == 'aol':
        return (aol.scores > parameters['threshold']) & (aol.coverage > 0)
    return detect_wiser(green, gamma, WiserConfig(**parameters)).selected


def load_online_selection(path, cases, configs, levels):
    """Check frozen study provenance and coverage before any evaluation."""
    path = Path(path)
    artifact = json.loads(path.read_text())
    if artifact.get('format_version') != 1:
        raise ValueError('unsupported online-selection artifact')
    for config in configs.values():
        if artifact['bayesian'] != asdict(config):
            raise ValueError('hazard study and benchmark Bayesian configurations differ')
    for name in ('bayes.py', 'evidence.py', 'hazards.py'):
        current = hashlib.sha256(Path(__file__).with_name(name).read_bytes()).hexdigest()
        if artifact['source_sha256'][name] != current:
            raise ValueError(f'hazard selection was fitted with a different {name}')
    choices = {}
    for row in artifact['choices']:
        key = (row['n'], row['gamma'], row['level'])
        if key in choices or row['method'] != 'bayes_online':
            raise ValueError('invalid or duplicate frozen online choice')
        parameters = row['parameters']
        if not parameters.get('abstain'):
            probability(parameters['level'], 'online internal level')
            hazard = HazardConfig(**parameters['hazard'])
            if hazard.family != artifact['family']:
                raise ValueError('frozen choice disagrees with selected family')
        choices[key] = row
    required = {(c.n, c.gamma, level) for c in cases for level in levels}
    if not required.issubset(choices):
        raise ValueError('hazard selection does not cover requested lengths/gamma/levels')
    return choices, {'path': str(path), 'sha256': hashlib.sha256(path.read_bytes()).hexdigest(),
                     'artifact': artifact}


def _online_key(parameters):
    return json.dumps(parameters.get('hazard'), sort_keys=True)


def run_benchmark(spec, output, *, progress=print):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    if (output / 'metadata.json').exists():
        raise FileExistsError(f'{output} already contains a run; choose a new output directory')
    cases = experiment_configs(spec)
    replicates = spec.get('replicates', 200)
    levels = spec.get('levels', [0.01, 0.05, 0.1, 0.2])
    if not isinstance(replicates, int) or replicates < 1:
        raise ValueError('replicates must be a positive integer')
    if not levels or len(set(levels)) != len(levels):
        raise ValueError('levels must be nonempty and unique')
    for level in levels:
        probability(level, 'level', closed=False)
    example_level = 0.05 if 0.05 in levels else levels[0]
    base_seed = spec.get('seed', 20261207)
    calibration_seed = spec.get('calibration_seed', base_seed)
    configs = {case.gamma: BayesianConfig(**{**spec.get('bayesian', {}), 'gamma': case.gamma}) for case in cases}
    frozen_online, selection_provenance = None, None
    if spec.get('online_selection'):
        frozen_online, selection_provenance = load_online_selection(spec['online_selection'], cases, configs, levels)
    tables, preparation = {}, {}
    for gamma, config in configs.items():
        timer = perf_counter()
        tables[gamma] = evidence_table(config, max(c.n for c in cases if c.gamma == gamma))
        preparation[str(gamma)] = perf_counter() - timer
    try:
        revision = subprocess.run(['git', 'rev-parse', 'HEAD'], capture_output=True, text=True, check=True).stdout.strip()
        dirty = bool(subprocess.run(['git', 'status', '--porcelain'], capture_output=True, text=True, check=True).stdout)
    except (OSError, subprocess.CalledProcessError):
        revision, dirty = None, None
    calibration_spec = {'null_replicates': 100, 'signal_replicates': 200, **spec.get('calibration', {})}
    metadata = {
        'spec': spec, 'resolved_cases': [asdict(c) for c in cases], 'calibration': calibration_spec,
        'methods': list(METHODS), 'causal_methods': ['bayes_online'], 'example_level': example_level,
        'calibration_seed': calibration_seed, 'online_selection': selection_provenance,
        'bayesian': {str(g): asdict(c) for g, c in configs.items()},
        'python': sys.version, 'numpy': np.__version__, 'scipy': scipy.__version__,
        'platform': platform.platform(), 'git_revision': revision, 'git_dirty': dirty,
        'source_sha256': {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(Path(__file__).parent.glob('*.py'))},
        'evidence_preparation_seconds': preparation, 'status': 'calibrating',
        'timing': 'inference only; shared evidence preparation and independent calibration reported separately',
        'ci': '95% percentile bootstrap of independent documents, 1000 resamples',
        'wiser_reference': 'https://arxiv.org/html/2509.21160v2#A1',
        'aol_reference': 'https://github.com/XuandongZhao/llm-watermark-location/tree/87cab921dc5fcdef62ce3b6410a791d387780d2e',
        'calibration_rule': 'maximize mean non-null region IoU with non-null mean FDP and null Pr(any selection) <= target; abstain if needed',
    }
    def save_metadata():
        (output / 'metadata.json').write_text(json.dumps(metadata, indent=2) + '\n')
    save_metadata()
    calibration, candidates, manifests, selected_records, calibration_times = {}, [], [], [], {}
    for n, gamma in sorted(set((c.n, c.gamma) for c in cases)):
        progress(f'Calibrating all methods for n={n}, gamma={gamma}', flush=True)
        choices, records, manifest, seconds = fit_calibration(n, gamma, configs[gamma], tables[gamma],
            levels, calibration_seed, **calibration_spec, progress=progress,
            online_choices=None if frozen_online is None else {
                level: frozen_online[(n, gamma, level)] for level in levels})
        calibration[(n, gamma)] = choices
        candidates.extend(records)
        manifests.extend(manifest)
        selected_records.extend(choices.values())
        calibration_times[f'n{n}_gamma{gamma}'] = seconds
    write_csv(output / 'calibration_candidates.csv', candidates)
    write_csv(output / 'calibration_selected.csv', selected_records)
    write_csv(output / 'calibration_sequences.csv', manifests)
    metadata.update(status='evaluating', calibration_seconds=calibration_times)
    save_metadata()
    rows = []
    start_run = perf_counter()
    for case in cases:
        config, table = configs[case.gamma], tables[case.gamma]
        choices = calibration[(case.n, case.gamma)]
        case_id, case_started = _case_id(case), perf_counter()
        for rep in range(replicates):
            # Evaluation seed is independent of both calibration and hazard-study namespaces.
            seed = deterministic_seed(base_seed, asdict(case), rep, 'observations')
            sequence = simulate(case, np.random.default_rng(seed))
            timer = perf_counter()
            offline = detect_offline(sequence.green, config, table=table)
            offline_time = perf_counter() - timer
            online_results = {}
            for level in levels:
                params = choices[('bayes_online', level)]['parameters']
                if params.get('abstain') or _online_key(params) in online_results:
                    continue
                timer = perf_counter()
                hazard = None
                if 'hazard' in params:
                    values = HazardConfig(**params['hazard'])(np.arange(1, case.n + 1))
                    hazard = lambda lengths, values=values: values[lengths - 1]
                result = detect_online(sequence.green, config, table=table, hazard=hazard)
                online_results[_online_key(params)] = (result, perf_counter() - timer)
            example_params = choices[('bayes_online', example_level)]['parameters']
            if example_params.get('abstain'):
                # Diagnostic posterior under the documented base model; no decisions.
                online_example = detect_online(sequence.green, config, table=table)
            else:
                online_example = online_results[_online_key(example_params)][0]
            timer = perf_counter()
            aol = detect_aol(sequence.green, case.gamma)
            aol_time = perf_counter() - timer
            example_selections = {}
            for level in levels:
                for method in METHODS:
                    choice = choices[(method, level)]
                    parameters = choice['parameters']
                    online, online_time = (online_results[_online_key(parameters)]
                        if method == 'bayes_online' and not parameters.get('abstain') else (None, 0.0))
                    timer = perf_counter()
                    mask = _select(method, parameters, sequence.green, case.gamma, offline, online, aol)
                    runtime = perf_counter() - timer
                    if not parameters.get('abstain'):
                        runtime += {'bayes_offline': offline_time, 'bayes_online': online_time, 'aol': aol_time}.get(method, 0)
                    if level == example_level:
                        example_selections[method] = mask
                    region, token = mask_metrics(mask, sequence.region_mask), mask_metrics(mask, sequence.theta)
                    delays = onset_delays(mask, sequence.region_mask)
                    detected = np.isfinite(delays)
                    row = {
                        'case': case_id, 'n': case.n, 'layout': case.layout, 'prevalence': case.prevalence,
                        'delta': case.delta, 'gamma': case.gamma, 'method': method, 'level': level,
                        'replicate': rep, 'seed': seed, 'candidate': choice['candidate'],
                        'abstain': int(parameters.get('abstain', False)), 'parameters': parameters,
                        'generating_fraction': float(sequence.prevalence.mean()), 'realized_fraction': float(sequence.theta.mean()),
                        'discoveries': region['discoveries'], 'runtime_ms': 1000 * runtime,
                        'delay': float(delays[detected].mean()) if np.any(detected) else np.nan,
                        'missed_region_fraction': float(np.mean(~detected)) if delays.size else np.nan,
                        'region_count': len(delays), 'missed_regions': int(np.sum(~detected)),
                    }
                    for target, metrics in (('region', region), ('token', token)):
                        row.update({f'{target}_{key}': value for key, value in metrics.items() if key != 'discoveries'})
                    rows.append(row)
            if rep == 0:
                np.savez_compressed(output / f'example_{case_id}.npz', green=sequence.green, region=sequence.region_mask,
                    theta=sequence.theta, phi=sequence.phi,
                    cp_truth=np.r_[False, sequence.prevalence[1:] != sequence.prevalence[:-1]],
                    offline_phi=offline.phi_mean, online_phi=online_example.phi_mean,
                    offline_cp=offline.changepoint_probability, online_cp=online_example.changepoint_probability,
                    aol_scores=aol.scores, aol_coverage=aol.coverage, **example_selections)
            if (rep + 1) % 50 == 0:
                progress(f'{case_id}: {rep + 1}/{replicates} replicates', flush=True)
        progress(f'Completed {case_id} ({perf_counter() - case_started:.1f}s)', flush=True)
        write_csv(output / 'replicates.csv', rows)
    summary = summarize(rows, base_seed)
    write_csv(output / 'summary.csv', summary)
    numerical_report(summary, output)
    metadata.update(status='complete', evaluation_seconds=perf_counter() - start_run, rows=len(rows))
    save_metadata()
    return summary
