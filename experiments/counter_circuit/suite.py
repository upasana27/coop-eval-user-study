"""Sequential local runner, or one scheduler worker, with shared configuration."""
import argparse
import json
import os
import subprocess
import sys
from pathlib import Path
from .common import HERE, load_config, run_path

PREFIX='experiments.counter_circuit.'


def call(module,*args):
    subprocess.run([sys.executable,'-m',PREFIX+module]+list(map(str,args)),check=True)


def train(algo,seed,config,output):
    run=run_path(output,algo,seed)
    if run.exists():
        status=json.loads((run/'status.json').read_text()) if (run/'status.json').exists() else {}
        manifest=json.loads((run/'manifest.json').read_text()) if (run/'manifest.json').exists() else {}
        if status.get('status')!='completed' or manifest.get('configuration')!=load_config(config):
            raise ValueError('Existing incomplete or incompatible run %s; inspect it and choose a fresh output directory' % run)
        print('Keeping completed training: %s' % run,flush=True)
    else:
        args=[algo,'--seed',seed,'--config',config,'--output',output]
        if algo in ('fcp','hsp','cole'):
            args+=['--pool',Path(output)/'policy_pool'/(algo+'_train.json')]
        call('launch',*args)
    diagnostics=run/'diagnostics'
    if not diagnostics.exists():
        args=[run]
        if algo=='hsp-pop':
            args+=['--final-only']
        call('evaluate',*args)
    elif not (diagnostics/'status.json').exists() or json.loads((diagnostics/'status.json').read_text())['status']!='completed':
        raise ValueError('Incomplete diagnostics at %s; preserve them and rerun evaluate with --destination NEW_PATH' % diagnostics)


def build(config,output,algorithms):
    for algo in algorithms:
        target=Path(output)/'policy_pool'/(algo+'_train.json')
        if not target.exists():
            call('population',algo,'--output',output,'--config',config)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('phase',choices=['all','sp','hsp-pop','pools','ego'])
    p.add_argument('--config',type=Path,default=HERE/'configs/pilot.json')
    p.add_argument('--output',type=Path,default=Path('outputs/counter_circuit'))
    p.add_argument('--index',type=int,help='Worker index for a single phase; otherwise use SLURM_ARRAY_TASK_ID')
    p.add_argument('--plan',action='store_true')
    args=p.parse_args();cfg=load_config(args.config)
    if args.plan:
        steps=cfg['training']['steps'];hidden=cfg['training']['population_steps']
        budget=(len(cfg['sp_seeds'])+3*len(cfg['ego_seeds']))*steps+cfg['hsp_profiles']*hidden
        print(json.dumps({'sp_training_seeds':cfg['sp_seeds'],'fcp_partners':3*len(cfg['sp_seeds']),
                          'hsp_hidden_utility_profiles':cfg['hsp_profiles'],
                          'ego_seeds_for_each_of_fcp_hsp_cole':cfg['ego_seeds'],
                          'steps_per_sp_or_ego':steps,'steps_per_hsp_profile':hidden,
                          'total_requested_training_environment_steps':budget,
                          'evaluation_steps_are_additional':True},indent=2));return
    if args.phase=='all':
        for seed in cfg['sp_seeds']:
            train('sp',seed,args.config,args.output)
        for profile in range(cfg['hsp_profiles']):
            train('hsp-pop',profile,args.config,args.output)
        build(args.config,args.output,['fcp','hsp','cole'])
        for algo in ['fcp','hsp','cole']:
            for seed in cfg['ego_seeds']:
                train(algo,seed,args.config,args.output)
        call('analyze','--output',args.output)
    else:
        index=args.index if args.index is not None else int(os.environ.get('SLURM_ARRAY_TASK_ID','0'))
        if index < 0:
            raise ValueError('Worker index must be nonnegative')
        if args.phase=='sp':
            train('sp',cfg['sp_seeds'][index],args.config,args.output)
        elif args.phase=='hsp-pop':
            train('hsp-pop',index,args.config,args.output)
        elif args.phase=='pools':
            build(args.config,args.output,['fcp','hsp','cole'])
        elif args.phase=='ego':
            algo=['fcp','hsp','cole'][index//len(cfg['ego_seeds'])]
            seed=cfg['ego_seeds'][index%len(cfg['ego_seeds'])]
            train(algo,seed,args.config,args.output)


if __name__=='__main__':
    main()
