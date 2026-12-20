"""Summarize every evaluated checkpoint without declaring an equilibrium."""
import argparse
import csv
import json
import statistics
from collections import defaultdict
from pathlib import Path


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',type=Path,default=Path('outputs/counter_circuit'))
    args=p.parse_args();groups=defaultdict(list)
    for path in sorted(args.output.glob('*/seed*/diagnostics/episodes.jsonl')):
        for line in path.read_text().splitlines():
            r=json.loads(line)
            groups[(r['algorithm'],r['seed'],r['environment_steps'],r['mode'])].append(r)
    if not groups:
        raise ValueError('No checkpoint diagnostics found; run the evaluate command first')
    rows=[]
    for (algo,seed,step,mode),episodes in sorted(groups.items()):
        returns=[r['task_reward'] for r in episodes]
        soups=sum(r['soups'] for r in episodes)
        cross=sum(r['cross_agent_soups'] for r in episodes)
        profile='no_deliveries' if soups==0 else 'individual_production_observed' if cross==0 else 'cross_agent_production_observed'
        rows.append({'algorithm':algo,'seed':seed,'environment_steps':step,'mode':mode,
                     'episodes':len(episodes),'mean_task_reward':statistics.mean(returns),
                     'sd_task_reward':statistics.stdev(returns) if len(returns)>1 else 0,
                     'mean_counter_handoffs':statistics.mean(r['counter_handoffs'] for r in episodes),
                     'mean_delivered_onion_handoffs':statistics.mean(r['delivered_onion_handoffs'] for r in episodes),
                     'mean_ci':statistics.mean(r.get('constructive_interdependence',float('nan')) for r in episodes),
                     'mean_nci':statistics.mean(r.get('nonconstructive_interdependence',float('nan')) for r in episodes),
                     'cross_agent_soup_fraction':cross/soups if soups else None,
                     'behavior_observed':profile})
    path=args.output/'checkpoint_summary.csv'
    with path.open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    final={}
    for row in rows:
        if row['mode']=='sampled':
            key=(row['algorithm'],row['seed'])
            if key not in final or row['environment_steps']>final[key]['environment_steps']:
                final[key]=row
    print('Final sampled self-play evaluations (HSP population rows are its original training pairs):')
    for row in final.values():
        print('%-8s seed=%d reward=%.1f behavior=%s' % (row['algorithm'],row['seed'],row['mean_task_reward'],row['behavior_observed']))
    print(path)
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        fig,(learning,teaming,behavior)=plt.subplots(1,3,figsize=(15,4.2))
        for (algo,seed),last in final.items():
            if algo=='hsp-pop':
                continue
            series=[r for r in rows if r['algorithm']==algo and r['seed']==seed and r['mode']=='sampled']
            series.sort(key=lambda r:r['environment_steps'])
            line,=learning.plot([r['environment_steps'] for r in series],[r['mean_task_reward'] for r in series],label='%s s%d' % (algo,seed))
            teaming.plot([r['environment_steps'] for r in series],[r['mean_ci'] for r in series],color=line.get_color(),label='%s s%d CI' % (algo,seed))
            teaming.plot([r['environment_steps'] for r in series],[r['mean_nci'] for r in series],color=line.get_color(),linestyle='--',alpha=.65)
            valid=[r for r in series if r['cross_agent_soup_fraction'] is not None]
            behavior.scatter([r['cross_agent_soup_fraction'] for r in valid],[r['mean_task_reward'] for r in valid],s=18,color=line.get_color())
        learning.set(xlabel='Environment steps',ylabel='Mean task reward',title='Learned-agent self-play')
        learning.legend(fontsize=7)
        teaming.set(xlabel='Environment steps',ylabel='Mean interdependence count',title='Fixed CI (solid) and NCI (dashed)')
        behavior.set(xlabel='Fraction of soups with multiple contributors',ylabel='Mean task reward',title='Physical diagnostic, not the original CI metric')
        fig.tight_layout();fig.savefig(args.output/'training_diagnostics.png',dpi=180)
    except ImportError:
        print('Matplotlib unavailable; CSV was still written.')


if __name__=='__main__':
    main()
