"""Audit recorded outcomes; never executes model-generated code."""
from pathlib import Path
import json, re
from collections import Counter
import pandas as pd
import numpy as np
from scipy.stats import binomtest
D = Path(__file__).resolve().parents[1] / 'data'
p = pd.read_csv(D/'evalplus_task_pairs.csv')
m = json.loads((D/'evalplus_manifest.json').read_text())
assert len(p)==100 and p.task_id.nunique()==100
for ds, ids in m['selected'].items():
    assert set(p[p.dataset==ds].task_id)==set(ids) and len(ids)==50
assert p.iq3_base.sum()==96 and p.iq4_base.sum()==95
assert p.iq3_plus.sum()==84 and p.iq4_plus.sum()==86
both=int((p.iq3_plus&p.iq4_plus).sum()); neither=int((~p.iq3_plus&~p.iq4_plus).sum())
b=int((p.iq3_plus&~p.iq4_plus).sum()); c=int((~p.iq3_plus&p.iq4_plus).sum())
assert (both,neither,b,c)==(83,13,1,3)
print('EvalPlus: paired counts',both,neither,b,c,'exact p =',binomtest(b,b+c).pvalue)
rng=np.random.default_rng(42); dif=p.iq4_plus.astype(int)-p.iq3_plus.astype(int)
bs=sum(rng.choice(dif[p.dataset==ds],size=(100000,50),replace=True).sum(axis=1) for ds in ['humaneval','mbpp'])/100
print('Exploratory paired stratified bootstrap 95% percentile interval (percentage points):',100*np.quantile(bs,[.025,.975]))
ctx=json.loads((D/'context_results.json').read_text()); assert len(ctx)==40
assert len({(x['model'],x['kv'],x['context']) for x in ctx})==40
statuses=Counter(x['status'] for x in ctx); assert statuses=={'success':27,'oom':8,'insufficient_headroom':5}
ok=[x for x in ctx if x['status']=='success']
assert all(not x['summary']['safe_configuration'] and not x['code_reasoning']['passed'] for x in ok)
for x in ok:
    a=x['retrieval']['answer']
    assert all(k['value'] in a for k in x['retrieval']['needles'])
    assert len(x['retrieval']['needles'])==3
assert sum(x['retrieval']['passed_count'] for x in ok)==81
assert max(x['retrieval']['prompt_tokens'] for x in ok)==246524
print('Context:',dict(statuses),'81/81 retrieval; strict reasoning 0/27')
rs=json.loads((D/'reasoning_results.json').read_text()); assert len(rs)==108
assert len({(x['model'],x['mtp'],x['thinking_requested'],x['target_tokens'],x['task']) for x in rs})==108
truth={'pricing_dependencies':125*3*(100-20)/100*(100+18)/100+15,'configuration_dependencies':8*24*(3+1),'inventory_dependencies':240-35-12-48+9}
for x in rs:
    tags=re.findall(r'<final>\s*([-+]?\d+(?:\.\d+)?)\s*</final>',x['answer'],flags=re.I)
    assert len(tags)==1 and float(tags[0])==truth[x['task']]
    assert x['correct'] and not x['format_correct'] and x['finish_reason']!='length'
    assert x['reasoning_observed']==x['thinking_requested']
print('Follow-up: numeric 108/108, strict format 0/108; 3 distinct tasks')
print('Longest actual follow-up input:',max(x['prompt_tokens'] for x in rs))
print('Recorded draft acceptance:',sum(x['accepted_draft_tokens'] or 0 for x in rs),'/',sum(x['draft_tokens'] or 0 for x in rs))
sample_files = [
    (D / f'{model}_{ds}_samples.jsonl', ds)
    for model in ['UD-IQ3_XXS', 'UD-IQ4_XS']
    for ds in ['humaneval', 'mbpp']
]

present = [p.exists() for p, _ in sample_files]

if all(present):
    for path, ds in sample_files:
        samples = [
            json.loads(line)
            for line in path.read_text().splitlines()
        ]
        assert len(samples) == 50
        assert set(x['task_id'] for x in samples) == set(m['selected'][ds])
        assert all(x['syntax_valid'] for x in samples)
    print('All 200 recorded samples accounted for.')
elif any(present):
    raise AssertionError('Incomplete private sample collection.')
else:
    print('SKIP: Private generated code samples not distributed.')

print('No generated code was executed.')
print('PASS: source-derived analysis assertions')
