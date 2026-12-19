"""Recompute corrected CI on the saved 2,050 policy episodes, without Torch.

Input: counter_circuit_metric_audit.zip, created earlier in this conversation.
No weight loading, policy sampling, training, or GitHub operations.
"""
import argparse
from collections import defaultdict
import gzip
import hashlib
import json
from pathlib import Path
import re
import sys
import time
import zipfile

import pandas as pd

from formal_metric import FormalMetric
from native import OvercookedState
from replay import replay,normalize_state


def jsonlines(data):return [json.loads(s) for s in data.decode().splitlines() if s.strip()]
def episode_key(r):return tuple(r[k] for k in ('algorithm','checkpoint_seed','mode','episode'))
def configuration(method):return {'sp':'SP','fcp':'FCP-12','hsp':'HSP-12','cole':'COLE-25'}[method]


def corrected(trace):
    assert len(trace)==401 and len(trace[0]['state']['players'])==2
    raw={'mdp_params':[{'layout_name':'counter_circuit','cook_time':20,'num_items_for_soup':3,'delivery_reward':20}],
         'ep_states':[[s['state'] for s in trace[:-1]]],
         'ep_actions':[[s['actions'] for s in trace[:-1]]],
         'ep_rewards':[[s['task_reward'] for s in trace[:-1]]]}
    metric,validation=replay(raw,metric_class=FormalMetric)
    assert normalize_state(validation['final_state'],400)==OvercookedState.from_dict(trace[-1]['state'])
    result=metric.results()
    assert {(e['giver_event'],e['receiver_event']) for e in result['edges']}==metric.reference_edges()
    noop,nv=replay(raw,replace_failed=metric.failed_interacts,metric_class=FormalMetric)
    assert result['edges']==noop.results()['edges']
    assert validation['state_sequence_sha256']==nv['state_sequence_sha256']
    return result,validation


def groups(checkpoints,value):
    groups={}
    for method,data in checkpoints.groupby('algorithm'):
        n=(len(data)+2)//3;ordered=sorted(data[value]);lo=ordered[n-1];hi=ordered[-n]
        for row in data.to_dict('records'):
            # A tied value can occupy both cutoffs in a small group. Keep the
            # shared tie in the middle, rather than arbitrarily assigning it
            # to whichever branch is tested first.
            shared=lo==hi and row[value]==lo
            groups[(row['configuration'],row['checkpoint_seed'])]='middle' if shared else 'higher' if row[value]>=hi else 'lower' if row[value]<=lo else 'middle'
    return groups


def correlation_rows(frame,task='task_reward'):
    rows=[]
    for which in ['before','after']:
        for metric in ['ci','nci']:
            col=which+'_'+metric
            rows.append({'version':which,'metric':metric,'n':len(frame),'pearson':frame[task].corr(frame[col]),
                         'spearman':frame[task].corr(frame[col],method='spearman'),
                         'mean_task_reward':frame[task].mean(),
                         'mean_before_ci':frame.before_ci.mean(),'mean_after_ci':frame.after_ci.mean(),
                         'mean_before_nonconstructive':frame.before_nci.mean(),
                         'mean_after_nonconstructive':frame.after_nci.mean(),
                         'mean_passing_policy_ci':frame.passing_policy_ci.mean()})
    return pd.DataFrame(rows)


def aggregate(frame,by):
    grouped=frame.groupby(by,dropna=False).agg(episodes=('task_reward','size'),task_reward=('task_reward','mean'),
        before_ci=('before_ci','mean'),after_ci=('after_ci','mean'),before_nci=('before_nci','mean'),
        after_nci=('after_nci','mean'),passing_policy_ci=('passing_policy_ci','mean')).reset_index()
    grouped['ci_change']=grouped.after_ci-grouped.before_ci
    grouped['nci_change']=grouped.after_nci-grouped.before_nci
    return grouped


def mdtable(frame):
    cols=list(frame.columns)
    def fmt(v):
        if isinstance(v,float):return ('%.4f'%v).rstrip('0').rstrip('.')
        return str(v)
    return '| '+' | '.join(cols)+' |\n| '+' | '.join(['---']*len(cols))+' |\n'+'\n'.join(
        '| '+' | '.join(fmt(v) for v in row)+' |' for row in frame.itertuples(index=False,name=None))+'\n'


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('archive',type=Path)
    parser.add_argument('--output',type=Path,required=True)
    opts=parser.parse_args()
    if not opts.archive.is_file():parser.error('Attach the saved counter_circuit_metric_audit.zip first; aggregate checkpoint means cannot substitute for trajectories.')
    opts.output.mkdir(parents=True,exist_ok=False);(opts.output/'edges').mkdir()
    started=time.monotonic();rows=[];reference=[]
    with zipfile.ZipFile(opts.archive) as z:
        assert z.testzip() is None
        prefixes=[x[:-len('repaired_results/episodes.jsonl')] for x in z.namelist() if x.endswith('/repaired_results/episodes.jsonl')]
        assert len(prefixes)==1,('Expected the complete original selfplay/crossplay audit archive',prefixes)
        prefix=prefixes[0]
        oldbase={episode_key(r):r['repaired'] for r in jsonlines(z.read(prefix+'repaired_results/episodes.jsonl'))}
        selected=[n for n in z.namelist() if n.startswith(prefix) and
            re.fullmatch(r'(results|selfplay_extension|crossplay_results)/traces/[^/]+\.json\.gz',n[len(prefix):])]
        assert len(selected)==2050,('Expected 420 initial, 630 extended selfplay, and 1000 crossplay episodes',len(selected))
        for i,name in enumerate(sorted(selected)):
            data=json.loads(gzip.decompress(z.read(name)));meta=data['metadata'];trace=data['steps']
            cohort=name[len(prefix):].split('/')[0]
            result,validation=corrected(trace)
            old=oldbase[episode_key(meta)] if cohort=='results' else meta
            if cohort=='crossplay_results':
                row={k:meta[k] for k in ('player0','seed0','player1','seed1','episode')};row['cohort']='crossplay';row['mode']='sampled'
            else:
                row={k:meta[k] for k in ('algorithm','checkpoint_seed','mode','episode')}
                row['configuration']=configuration(meta['algorithm']) if cohort=='results' else meta['configuration']
                row['cohort']='selfplay'
            task=result['task_reward'];assert task==meta['task_reward']
            row.update(task_reward=task,soups=result['soups'],before_ci=old['constructive'],after_ci=result['constructive'],
                before_nci=old['nonconstructive'],after_nci=result['nonconstructive'],after_looping=result['looping'],
                after_non_goal_reaching=result['irrelevant'],passing_policy_ci=3*result['soups'],
                original_archive_member=name,failed_to_noop_invariant=True,all_predicate_pairs_verified=True)
            rows.append(row)
            with (opts.output/'episodes.jsonl').open('a') as f:f.write(json.dumps(row)+'\n')
            with gzip.open(opts.output/'edges'/('%04d.json.gz'%i),'wt') as f:
                json.dump(result['edges'],f,separators=(',',':'))
            if (i+1)%100==0:print(json.dumps({'complete':i+1,'total':2050,'seconds':round(time.monotonic()-started,1)}),flush=True)
        for name in sorted(n for n in z.namelist() if re.fullmatch(re.escape(prefix)+r'passing_reference/seed[0-9]+\.json\.gz',n)):
            data=json.loads(gzip.decompress(z.read(name)));result,validation=corrected(data['steps'])
            assert result['constructive']==3*result['soups']
            reference.append({'seed':data['metadata']['seed'],'task_reward':result['task_reward'],
                'constructive':result['constructive'],'nonconstructive':result['nonconstructive'],
                'passing_policy_ci':3*result['soups']})
    frame=pd.DataFrame(rows);frame.to_csv(opts.output/'all_2050_episodes.csv',index=False)
    sp=frame[(frame.cohort=='selfplay')&(frame['mode']=='sampled')].copy()
    greedy=frame[(frame.cohort=='selfplay')&(frame['mode']=='greedy')].copy()
    cp=frame[frame.cohort=='crossplay'].copy()
    assert len(sp)==1000 and len(greedy)==50 and len(cp)==1000
    checkpoints=aggregate(sp,['algorithm','configuration','checkpoint_seed'])
    assert len(checkpoints)==50
    oldgroup=groups(checkpoints,'before_ci');newgroup=groups(checkpoints,'after_ci')
    for name,mapping in [('previous_group',oldgroup),('corrected_group',newgroup)]:
        checkpoints[name]=[mapping[(r.configuration,r.checkpoint_seed)] for r in checkpoints.itertuples()]
        sp[name]=[mapping[(r.configuration,r.checkpoint_seed)] for r in sp.itertuples()]
    checkpoint_groups=aggregate(sp,['algorithm','corrected_group'])
    prior_groups=aggregate(sp,['algorithm','previous_group'])
    checkpoint_groups['checkpoints']=checkpoint_groups.episodes//20
    prior_groups['checkpoints']=prior_groups.episodes//20
    crosscells=aggregate(cp,['player0','player1'])
    crosspairs=aggregate(cp,['player0','seed0','player1','seed1'])
    assert len(crosscells)==100 and len(crosspairs)==500
    cp['method0']=cp.player0.str.split('-').str[0];cp['method1']=cp.player1.str.split('-').str[0]
    corr=[]
    for label,data in [('selfplay_episode',sp),('selfplay_checkpoint_mean',checkpoints),
        ('selfplay_greedy_episode',greedy),('crossplay_episode',cp),
        ('crossplay_checkpoint_pair_mean',crosspairs),('crossplay_configuration_mean',crosscells)]:
        t=correlation_rows(data);t.insert(0,'unit',label);corr.append(t)
    correlations=pd.concat(corr,ignore_index=True)
    tables={'selfplay_method_means':aggregate(sp,['algorithm']),
        'selfplay_population_means':aggregate(sp,['algorithm','configuration']),
        'higher_interdependence_checkpoints':checkpoints[checkpoints.corrected_group=='higher'],
        'lower_interdependence_checkpoints':checkpoints[checkpoints.corrected_group=='lower'],
        'middle_interdependence_checkpoints':checkpoints[checkpoints.corrected_group=='middle'],
        'all_50_checkpoint_means':checkpoints,'corrected_high_low_group_means':checkpoint_groups,
        'previous_groups_held_fixed':prior_groups,'crossplay_all_100_configuration_means':crosscells,
        'crossplay_all_500_checkpoint_pair_means':crosspairs,
        'crossplay_method_pair_means':aggregate(cp,['method0','method1']),
        'correlations_before_after':correlations,'passing_reference':pd.DataFrame(reference)}
    for name,table in tables.items():table.to_csv(opts.output/(name+'.csv'),index=False)
    lines=['# Corrected CI: self-play and cross-play rerun','',
        'The exact saved episodes are reused. No policy inference, resampling, retraining, or GitHub change occurs. Before means the previous native/ID-only CI, not a mixture of old detector variants. Nonconstructive = looping + non-goal-reaching dependencies.',
        '', 'Passing-policy CI is 3 × delivered soups = 0.15 × native task reward. It is a same-task-score reference for fixed onion passing, not a maximum CI, efficiency score or guarantee that the passing controller attains that reward within the horizon.',
        '', 'Higher/lower groups are the top/bottom ceil(n/3) checkpoints within each algorithm, with boundary ties retained. Both regrouping under corrected CI and the old groups held fixed are supplied. Every checkpoint appears in the complete tables. Sampled and greedy episodes stay separate.',
        '', 'Native states/rewards, exhaustive predicate-pair checks and failed-action-to-NOOP invariance pass for every retained episode. Pearson and Spearman correlations are descriptive; episodes sharing policies are not independent trained models.']
    for name in ['correlations_before_after','selfplay_method_means','selfplay_population_means',
        'corrected_high_low_group_means','previous_groups_held_fixed','higher_interdependence_checkpoints',
        'lower_interdependence_checkpoints','middle_interdependence_checkpoints','crossplay_method_pair_means',
        'crossplay_all_100_configuration_means','passing_reference']:
        lines.extend(['','## '+name,'',mdtable(tables[name])])
    (opts.output/'corrected_selfplay_crossplay_tables.md').write_text('\n'.join(lines)+'\n')
    (opts.output/'manifest.json').write_text(json.dumps({'input_archive':str(opts.archive),
        'archive_sha256':hashlib.sha256(opts.archive.read_bytes()).hexdigest(),'episodes':2050,
        'sampled_selfplay':1000,'greedy_selfplay':50,'sampled_crossplay':1000,
        'new_training':False,'github_changes':False,'seconds':time.monotonic()-started},indent=2))


if __name__=='__main__':main()
