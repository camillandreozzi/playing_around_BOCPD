from itertools import product

import numpy as np
import pytest

from bocpd_watermark.bayes import BayesianConfig, detect_online
from bocpd_watermark.evidence import evidence_table
from bocpd_watermark.hazards import HazardConfig, batch_online_probabilities, hazard_grid
from bocpd_watermark.hazard_study import FAMILIES, choose_family, run_hazard_study


def test_duration_hazards_recover_probability_mass():
    r = np.arange(1, 20001)
    for h in hazard_grid():
        values = h(r)
        assert np.all((values >= 0) & (values <= 1))
        survival = np.r_[1., np.cumprod(1 - values[:-1])]
        mass = survival * values
        np.testing.assert_allclose(mass.sum(), 1, atol=1e-2 if h.family == 'weibull' else 1e-7)
        if h.family in ('constant', 'minimum', 'negative_binomial'):
            np.testing.assert_allclose(np.sum(r * mass), h.mean, rtol=1e-6)
        if h.family == 'mixture':
            expected = h.short_weight * h.short_mean + (1-h.short_weight) * h.long_mean
            np.testing.assert_allclose(np.sum(r * mass), expected, rtol=1e-6)


def test_hazard_boundary_conventions():
    h = HazardConfig(family='minimum', minimum=8, mean=32)
    np.testing.assert_array_equal(h(np.arange(1, 8)), 0)
    assert h(np.array([8]))[0] == 1/25
    r = np.arange(1, 30)
    np.testing.assert_allclose(HazardConfig(family='negative_binomial', mean=32, shape=1)(r), 1/32)
    np.testing.assert_allclose(HazardConfig(family='weibull', scale=32, shape=1)(r), -np.expm1(-1/32))
    assert np.all(np.diff(HazardConfig(family='mixture')(r)) <= 0)


def test_batched_filter_matches_canonical_for_every_family():
    rng = np.random.default_rng(17)
    data = rng.integers(0, 2, (3, 50))
    c = BayesianConfig()
    table = evidence_table(c, 50)
    hazards = [HazardConfig(family=f) for f in FAMILIES]
    hazards += [HazardConfig(family='minimum', minimum=8, mean=32)]
    batch = batch_online_probabilities(data, hazards, table)
    for i, hazard in enumerate(hazards):
        for j, row in enumerate(data):
            expected = detect_online(row, c, table=table, hazard=hazard).watermark_probability
            np.testing.assert_allclose(batch[i, j], expected, atol=1e-13, rtol=1e-12)
    changed = data.copy()
    changed[:, 20:] = 1 - changed[:, 20:]
    other = batch_online_probabilities(changed, hazards, table)
    np.testing.assert_array_equal(batch[:, :, :20], other[:, :, :20])


def test_nonconstant_filter_against_exhaustive_duration_partitions():
    # Last segment is right-censored: survival, not duration mass.
    data = np.array([1, 1, 0, 0, 1, 0])
    c = BayesianConfig()
    table = evidence_table(c, len(data))
    for hazard in (HazardConfig(family='minimum', minimum=2, mean=4), HazardConfig(family='mixture')):
        h = hazard(np.arange(1, len(data)+1))
        survival = np.r_[1., np.cumprod(1-h)]
        expected, total = 0., 0.
        for boundaries in product([False, True], repeat=len(data)-1):
            points = [0] + [i+1 for i,b in enumerate(boundaries) if b] + [len(data)]
            weight = 1.
            for start,end in zip(points[:-1], points[1:]):
                length, count = end-start, data[start:end].sum()
                weight *= survival[length-1] * (h[length-1] if end < len(data) else 1)
                weight *= np.exp(table.log_m[length,count])
            total += weight
            expected += weight * table.tail[length,count]
        actual = detect_online(data,c,table=table,hazard=hazard)
        np.testing.assert_allclose(actual.watermark_probability[-1], expected/total, atol=1e-13)


def test_family_selection_uses_errors_and_has_abstention():
    rows=[]
    for f in FAMILIES:
        for pop in ('signal','null'):
            rows.append({'n':'pooled','family':f,'level':.05,'population':pop,
                         'region_iou':.9 if f=='mixture' else .2,
                         'region_fdr':.2 if f=='mixture' else .01})
    winner,_=choose_family(rows,.05)
    assert winner['family']=='constant'
    for r in rows:
        r['region_fdr']=.2
    assert choose_family(rows,.05)[0]['family']=='abstain'


def test_study_manifest_splits_and_artifact(tmp_path):
    spec={'lengths':[8], 'levels':[.05], 'primary_level':.05, 'seed':12,
          'calibration':{'null_replicates':2,'signal_replicates':4},
          'validation':{'null_replicates':2,'signal_replicates':4}, 'batch_size':4}
    artifact=run_hazard_study(spec,tmp_path,progress=lambda *a,**k:None)
    import csv,json
    rows=list(csv.DictReader((tmp_path/'sequences.csv').open()))
    assert len({r['seed'] for r in rows})==12
    assert artifact['choices'][0]['method']=='bayes_online'
    assert json.loads((tmp_path/'metadata.json').read_text())['status']=='complete'


def test_benchmark_consumes_frozen_hazard_without_refitting(tmp_path):
    import hashlib,json
    from dataclasses import asdict
    from pathlib import Path
    from bocpd_watermark.benchmark import run_benchmark, load_online_selection
    from bocpd_watermark.simulation import SimulationConfig
    import bocpd_watermark.bayes as module
    config=BayesianConfig()
    params={'level':.2,'hazard':{'family':'minimum','mean':32,'minimum':8}}
    artifact={'format_version':1,'family':'minimum','bayesian':asdict(config),
              'source_sha256':{name:hashlib.sha256(Path(module.__file__).with_name(name).read_bytes()).hexdigest()
                               for name in ('bayes.py','evidence.py','hazards.py')},
              'choices':[{'n':64,'gamma':.5,'method':'bayes_online','level':.05,
                          'candidate':7,'parameters':params,'signal_iou':.1,'signal_fdr':.01,'null_fdr':0.}]}
    path=tmp_path/'selection.json'
    path.write_text(json.dumps(artifact))
    spec={'seed':13,'replicates':1,'lengths':[64],'layouts':['single'],'prevalences':[1.],
          'deltas':[2.],'levels':[.05], 'online_selection':str(path),
          'calibration':{'null_replicates':2,'signal_replicates':2}}
    output=tmp_path/'benchmark'
    summary=run_benchmark(spec,output,progress=lambda *a,**k:None)
    assert next(r for r in summary if r['method']=='bayes_online')['candidate']==7
    with np.load(next(output.glob('example_*.npz'))) as example:
        expected=detect_online(example['green'],config,hazard=HazardConfig(**params['hazard']))
        np.testing.assert_allclose(example['online_phi'],expected.phi_mean,atol=1e-13)
        np.testing.assert_array_equal(example['bayes_online'],expected.watermark_probability>=.8)
    artifact['source_sha256']['hazards.py']='bad'
    path.write_text(json.dumps(artifact))
    with pytest.raises(ValueError,match='different hazards.py'):
        load_online_selection(path,[SimulationConfig(n=64)],{.5:config},[.05])


@pytest.mark.parametrize('params', [{'family':'bad'}, {'mean':1}, {'family':'minimum','mean':2,'minimum':3}, {'shape':0}])
def test_invalid_hazards(params):
    with pytest.raises(ValueError):
        HazardConfig(**params)
