"""State-sensitive Definition 1--5 audit, retaining explicit mapping variants."""
import argparse
from collections import Counter
import functools
import gzip
import json
from pathlib import Path
import time
import traceback

from replay import replay
from formal_metric import FormalMetric

ROOT=Path(__file__).resolve().parent


def summary(result):return {k:v for k,v in result.items() if k not in ('edges','deliveries')}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--limit',type=int)
    parser.add_argument('--output',type=Path,default=ROOT/'formal_results')
    opts=parser.parse_args();opts.output.mkdir(exist_ok=False)
    (opts.output/'edges').mkdir()
    old=[json.loads(s) for s in (ROOT/'results/episodes.jsonl').read_text().splitlines()]
    if opts.limit:old=old[:opts.limit]
    started=time.monotonic();done=[]
    for i,previous in enumerate(old):
        raw=json.loads((ROOT.parent/'coop_eval_audit/data'/previous['file']).read_text())
        row={k:previous[k] for k in ('file','layout','method','human_id','task_reward','input_sha256')}
        row['legacy']=previous['legacy'];row['previous_rewrite']=previous['repaired']
        try:
            metric,validation=replay(raw,metric_class=FormalMetric)
            result=metric.results()
            actual={(e['giver_event'],e['receiver_event']) for e in result['edges']}
            assert actual==metric.reference_edges(),('Independent exhaustive predicate-pair mismatch',previous['file'])
            noop,noop_validation=replay(raw,replace_failed=metric.failed_interacts,metric_class=FormalMetric)
            assert result['edges']==noop.results()['edges']
            assert validation['state_sequence_sha256']==noop_validation['state_sequence_sha256']
            literal,literal_validation=replay(raw,metric_class=functools.partial(FormalMetric,scope='full'))
            assert {(e['giver_event'],e['receiver_event']) for e in literal.edges}==literal.reference_edges()
            prefix,_=replay(raw,include_final=False,metric_class=FormalMetric)
            row.update(ok=True,formal_object_projection=summary(result),formal_full_action=summary(literal.results()),
                without_inferred_terminal_transition=summary(prefix.results()),
                validation={k:v for k,v in validation.items() if k!='final_state'},
                failed_to_noop_invariance=True,exhaustive_definition_1_pair_check=True,
                formal_received_by_human=sum(e['category']=='constructive' and e['receiver']==row['human_id'] for e in result['edges']),
                formal_received_by_agent=sum(e['category']=='constructive' and e['receiver']!=row['human_id'] for e in result['edges']))
            with gzip.open(opts.output/'edges'/(row['file']+'.gz'),'wt') as f:
                json.dump({'edges':result['edges'],'deliveries':result['deliveries'],
                    'state_possession':[{'object':oid,'agent':agent,'history':h} for (oid,agent),h in metric.state_possession.items()],
                    'failed_actions':metric.failed_interacts},f,separators=(',',':'))
        except Exception as error:row.update(ok=False,error_type=type(error).__name__,error=str(error),traceback=traceback.format_exc())
        done.append(row)
        with (opts.output/'episodes.jsonl').open('a') as f:f.write(json.dumps(row)+'\n')
        if (i+1)%20==0 or i+1==len(old):
            print(json.dumps({'complete':i+1,'total':len(old),'ok':sum(r['ok'] for r in done),
                'seconds':round(time.monotonic()-started,1)}),flush=True)
    (opts.output/'manifest.json').write_text(json.dumps({'episodes':len(done),'valid_replays':sum(r['ok'] for r in done),
        'failures_retained':sum(not r['ok'] for r in done),'seconds':time.monotonic()-started,
        'same_state':'Object ID and contents/count/cook state, ignoring holder and position, as owner confirmed.',
        'source_scope':'Both object-projected and literal full-action effects reported; no hidden choice.',
        'same_step':'Strictly later joint timestep, as in paper Algorithm 2.',
        'physical_validation':'All stored states and native rewards; final transition also reported excluded as sensitivity.'},indent=2))


if __name__=='__main__':main()
