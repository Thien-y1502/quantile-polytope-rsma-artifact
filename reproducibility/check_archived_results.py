"""Deterministic forensic check on the *archived CSVs*, not an experiment rerun.
Run: python check_archived_results.py
"""
from pathlib import Path
import numpy as np
import pandas as pd

base = Path(__file__).parent / 'figure_data'
s = pd.read_csv(base / 'synthetic_episodes.csv')
u = pd.read_csv(base / 'upgrade_episodes.csv')
slots = pd.read_csv(base / 'upgrade_slots.csv')
assert len(s) == 240 and len(u) == 64 and len(slots) == 7680
assert s['episode_seed'].nunique() == 80 and u['channel_seed'].nunique() == 16
assert set(u['method']) == {'verified_learned', 'exact_robust_dpp', 'ppo_raw', 'ppo_verified'}

def mean(data, method, column):
    return data.loc[data['method'] == method, column].mean()

expected_s = {'verified_learned':0, 'exact_robust_dpp':.012838541666666665,
              'nonrobust_dpp':.19841145833333332}
expected_u = {'verified_learned':0, 'exact_robust_dpp':.08072916666666667,
              'ppo_raw':0, 'ppo_verified':.08072916666666667}
for name, data, expected in [('synthetic', s, expected_s), ('UMi', u, expected_u)]:
    for method, value in expected.items():
        actual = mean(data, method, 'outage_rate')
        assert abs(actual-value) <= 1e-12, (name, method, actual, value)
        print(name, method, 'outage=', f'{actual:.8f}',
              'certificate=', f'{mean(data,method,"certificate_violation"):.6f}',
              'fallback=', f'{mean(data,method,"fallback_rate"):.6f}',
              'calls=', f'{mean(data,method,"mean_lp_calls"):.2f}')
assert mean(u,'ppo_raw','certificate_violation') == 1
assert mean(u,'ppo_verified','fallback_rate') == 1
assert mean(u,'verified_learned','fallback_rate') == 0
p = u.pivot(index=['channel_seed','episode_seed','regime'], columns='method', values='outage_rate')
assert np.allclose(p['ppo_verified'],p['exact_robust_dpp'])
x = (p['exact_robust_dpp']-p['verified_learned']).to_numpy()
assert len(x) == 16 and sum(x>0) == 8 and np.isclose(x.mean(),.08072916666667)
rng = np.random.default_rng(11062026)
resample = rng.choice(x, size=(50000, len(x)), replace=True).mean(axis=1)
lo,hi=np.quantile(resample,[.025,.975])
print('UMi paired episode bootstrap 95%:', round(lo,6), round(hi,6))
assert .03 < lo < .04 and .12 < hi < .14
print('Archived-data integrity checks passed; no experiment executed.')
