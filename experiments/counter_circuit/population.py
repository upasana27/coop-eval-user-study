"""Build auditable frozen populations for FCP/HSP, or COLE's random slots."""
import argparse
import json
import shutil
from collections import defaultdict
from pathlib import Path
from .common import HERE, load_config, run_path, training_dir


def choose_fcp(run):
    records=[json.loads(x) for x in (run/'checkpoint_index.jsonl').read_text().splitlines() if x]
    by_step={r['environment_steps']:r for r in records}
    scores=defaultdict(list)
    for line in (run/'diagnostics/episodes.jsonl').read_text().splitlines():
        row=json.loads(line)
        if row['mode']=='sampled':
            scores[row['environment_steps']].append(row['task_reward'])
    means={step:sum(v)/len(v) for step,v in scores.items()}
    if len(means)<3 or 0 not in means:
        raise ValueError('FCP requires initial and at least two trained checkpoints evaluated with sampled actions')
    initial=0
    trained=[s for s in means if s!=0]
    best=max(trained,key=lambda s:(means[s],s))
    other=[s for s in trained if s!=best]
    middle=min(other,key=lambda s:(abs(means[s]-.5*means[best]),abs(s-best/2),s))
    return [(name,by_step[step],means[step]) for name,step in [('initial',initial),('middle',middle),('best',best)]]


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('algorithm',choices=['fcp','hsp','cole'])
    p.add_argument('--output',type=Path,default=Path('outputs/counter_circuit'))
    p.add_argument('--config',type=Path,default=HERE/'configs/pilot.json')
    args=p.parse_args();cfg=load_config(args.config);output=args.output.resolve()
    root=output/'policy_pool';root.mkdir(exist_ok=True,parents=True)
    target=root/(args.algorithm+'_train.json')
    if target.exists():
        raise FileExistsError(target)
    template=training_dir(run_path(output,'sp',cfg['sp_seeds'][0]))/'policy_config.pkl'
    if not template.exists():
        raise FileNotFoundError('Train SP first to generate an architecture template')
    configdir=root/'configs';configdir.mkdir(exist_ok=True)
    ego_template=configdir/'ego.pkl'
    if ego_template.exists() and ego_template.read_bytes()!=template.read_bytes():
        raise ValueError('Existing architecture template differs; use a fresh output directory')
    shutil.copyfile(template,ego_template)
    population={args.algorithm+'_adaptive':{'policy_config_path':'configs/ego.pkl','featurize_type':'ppo','train':True}}
    provenance=[]

    def add(name,run,record,actor_key,score=None):
        config=training_dir(run)/'policy_config.pkl'
        relative_config=Path('configs')/(run.parent.name+'_'+run.name+'.pkl')
        shutil.copyfile(config,root/relative_config)
        actor=run/record['actors'][actor_key]
        relative_actor=Path(args.algorithm)/(name+'.pt')
        (root/relative_actor.parent).mkdir(exist_ok=True)
        shutil.copyfile(actor,root/relative_actor)
        population[name]={'policy_config_path':str(relative_config),'featurize_type':'ppo','train':False,'model_path':{'actor':str(relative_actor)}}
        provenance.append({'name':name,'source_run':str(run),'source_actor':str(actor),
                           'environment_steps':record['environment_steps'],'sampled_team_return':score})

    if args.algorithm=='fcp':
        for seed in cfg['sp_seeds']:
            run=run_path(output,'sp',seed)
            if json.loads((run/'status.json').read_text())['status']!='completed':
                raise ValueError('Incomplete source run: %s' % run)
            for level,record,score in choose_fcp(run):
                add('sp%d_%s' % (seed,level),run,record,'0',score)
    elif args.algorithm=='hsp':
        for profile in range(cfg['hsp_profiles']):
            run=run_path(output,'hsp-pop',profile)
            if json.loads((run/'status.json').read_text())['status']!='completed':
                raise ValueError('Incomplete source run: %s' % run)
            records=[json.loads(x) for x in (run/'checkpoint_index.jsonl').read_text().splitlines() if x]
            record=max(records,key=lambda r:r['environment_steps'])
            add('hidden%d' % profile,run,record,'0')
    else:
        for i in range(cfg['cole']['population_size']):
            population['cole%d' % (i+1)]={'policy_config_path':'configs/ego.pkl','featurize_type':'ppo','train':False,'model_path':None}
        provenance.append({'initialization':'independent randomly initialized slots; native COLE generates/replaces partners during training'})
    if args.algorithm=='hsp':
        method='HSP-style ablation: fixed hidden-utility draws; no MEP augmentation or greedy behavior selection'
    else:
        method='FCP initial/mid-skill/best frozen SP checkpoints' if args.algorithm=='fcp' else 'native ZSC-Eval COLE'
    target.write_text(json.dumps(population,indent=2))
    (root/(args.algorithm+'_provenance.json')).write_text(json.dumps({'method':method,'partners':len(population)-1,'sources':provenance},indent=2))
    print(target)


if __name__=='__main__':
    main()
