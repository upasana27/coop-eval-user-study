"""Original-source reproduction attempt; no metric changes or target-based selection."""
from collections import Counter,defaultdict
import contextlib
import csv
import hashlib
import importlib.util
import io
import json
from pathlib import Path
import pickle
import statistics
import sys
import time

ROOT=Path(__file__).resolve().parent
BASE=ROOT.parent
sys.path.insert(0,str(BASE/'coop_eval_audit'))
sys.path.insert(0,str(BASE/'coop_eval_audit/source'))
import run_audit
import detect_int_user as original

# Published arXiv v3 Table 4; an explicit reference, not a fitting target.
# Tuple order: Task NonRC, Task RC, CI NonRC, CI RC, NCI NonRC, NCI RC.
PUBLISHED_ALL={
 'COLE':(76.21,56.87,1.89,11.37,6.29,2.87),
 'MEP':(50,44.10,.92,8.69,1.28,2.76),
 'HSP':(41.11,60.55,1.38,12.05,2.13,3.08),
 'FCP':(22.55,35.34,.97,7.06,.872,3.44)}
PUBLISHED_BEST={
 'COLE':(120,100,3.79,20,3,.33),
 'MEP':(80,120,1.285,24,7.47,0),
 'HSP':(80,120,3.5,25,1.25,1.667),
 'FCP':(60,100,3.667,20,1.334,3)}


def main():
    started=time.monotonic();out=ROOT/'results';out.mkdir(exist_ok=False)
    manifest=json.loads((BASE/'coop_eval_audit/input_manifest.json').read_text())
    for item in manifest['files']:
        data=(BASE/'coop_eval_audit'/item['local']).read_bytes()
        assert hashlib.sha1(b'blob '+str(len(data)).encode()+b'\0'+data).hexdigest()==item['sha'],item['path']
    linked=defaultdict(set)
    for link in json.loads((BASE/'human_metric_repair/trajectory_agent_links.json').read_text()):linked[link['file']].add(link['teammate'])
    cached={r['file']:r for r in json.loads((BASE/'coop_eval_audit/results/trajectory_results.json').read_text())}
    rows=[]
    for i,path in enumerate(sorted((BASE/'coop_eval_audit/data').glob('*.json'))):
        raw=json.loads(path.read_text());labels=linked[path.name]
        label=next(iter(labels)) if len(labels)==1 else 'ambiguous' if labels else 'unknown'
        method='HSP' if label=='PBT' else label
        human=int(path.stem.split('human=')[1])
        row={'file':path.name,'layout':raw['mdp_params'][0]['layout_name'],'method':method,'recorded_label':label,
            'human_id':human,'task_reward':run_audit.physical_reward(raw)}
        try:
            with contextlib.redirect_stdout(io.StringIO()):
                mapped=run_audit.map_json(raw)
                ac_h,ind_h,trig_h,ac_a,ind_a,trig_a=original.detect_ac_dist(mapped,human,1-human)
                values=original.detect_int(pickle.loads(pickle.dumps(mapped)),human,1-human)
            ci,nc,loop,irr,accepted_a,accepted_h,received_a,received_h=values
            row.update(ok=True,constructive=ci,nonconstructive=nc+loop+irr,looping=loop,irrelevant=irr,
                human_actions=ac_h,human_interacts=ac_h-len(ind_h),human_counter_triggers=len(trig_h),
                agent_actions=ac_a,agent_interacts=ac_a-len(ind_a),agent_counter_triggers=len(trig_a),
                accepted_human_trigger_labels=list(accepted_h),accepted_agent_trigger_labels=list(accepted_a),
                accepted_human_counter_triggers=sum(x in ('put_onion_on_counter','put_dish_on_counter','put_soup_on_counter') for x in accepted_h))
            ref=cached[path.name]['results']['user']['original']
            assert ref['ok'] and (ci,nc+loop+irr)==(ref['constructive'],ref['nonconstructive_total'])
        except Exception as error:
            row.update(ok=False,error_type=type(error).__name__,error=str(error))
            ref=cached[path.name]['results']['user']['original']
            assert not ref['ok'] and type(error).__name__==ref['error_type']
        rows.append(row)
        if (i+1)%40==0:print('Original pipeline episodes:',i+1,flush=True)
    (out/'original_episode_results.json').write_text(json.dumps(rows,indent=2))
    comparisons=[]
    for table,target in [('all_runs',PUBLISHED_ALL),('highest_task_episodes',PUBLISHED_BEST)]:
        for method in PUBLISHED_ALL:
            for k,layout in enumerate(['counter_circuit','forced_coordination']):
                available=[r for r in rows if r['layout']==layout and r['method']==method]
                included=[r for r in available if r['ok']]
                if table=='highest_task_episodes':
                    best=max(r['task_reward'] for r in included)
                    included=[r for r in included if r['task_reward']==best]
                a=statistics.mean(r['task_reward'] for r in included)
                b=statistics.mean(r['constructive'] for r in included)
                c=statistics.mean(r['nonconstructive'] for r in included)
                comparisons.append({'table':table,'method':method,'layout':layout,'public_available':len(available),
                    'original_failures':sum(not r['ok'] for r in available),'included':len(included),
                    'paper_task':target[method][k],'original_task':a,'task_difference':a-target[method][k],
                    'paper_ci':target[method][2+k],'original_ci':b,'ci_difference':b-target[method][2+k],
                    'paper_nci':target[method][4+k],'original_nci':c,'nci_difference':c-target[method][4+k],
                    'included_files':[r['file'] for r in included]})
    with (out/'paper_table_comparison.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(comparisons[0]));w.writeheader();w.writerows(comparisons)
    (out/'paper_table_comparison.json').write_text(json.dumps(comparisons,indent=2))
    linkrows=json.loads((BASE/'human_metric_repair/trajectory_agent_links.json').read_text())
    provenance={'reference':'https://arxiv.org/html/2502.06976v3#S6.T4',
        'source_commit':manifest['commit'],'input_files_verified':len(manifest['files']),
        'unique_episodes':len(rows),'original_successes':sum(r['ok'] for r in rows),
        'original_failures_retained':sum(not r['ok'] for r in rows),
        'nonempty_questionnaire_files':len(set(x['source_path'] for x in linkrows)),
        'linked_game_entries':len(linkrows),'PBT_to_HSP':'Owner-confirmed UI label mapping',
        'selection':'All unique root trajectories, grouped by actual mdp_params layout and unambiguous questionnaire method; original detector failures retained as failures.',
        'best_selection':'All maximum-native-task-reward episodes within each original-successful layout/method group; this selector is declared, not known to reproduce the paper selector.',
        'no_tuning_or_row_selection_to_fit_published_values':True,'runtime_seconds':time.monotonic()-started}
    (out/'provenance.json').write_text(json.dumps(provenance,indent=2))
    print(json.dumps(provenance,indent=2))


if __name__=='__main__':main()
