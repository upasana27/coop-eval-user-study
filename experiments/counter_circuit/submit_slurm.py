"""Submit dependency-linked arrays, or print them with --dry-run."""
import argparse
import shlex
import subprocess
import sys
from pathlib import Path
from .common import HERE, ROOT, load_config


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config',type=Path,default=HERE/'configs/pilot.json')
    p.add_argument('--output',type=Path,default=ROOT/'outputs/counter_circuit')
    p.add_argument('--partition');p.add_argument('--account')
    p.add_argument('--time',default='24:00:00')
    p.add_argument('--dry-run',action='store_true')
    args=p.parse_args();cfg=load_config(args.config)
    logs=args.output.resolve()/'slurm';logs.mkdir(exist_ok=True,parents=True)
    counter=iter(range(1,10))
    def submit(phase,count=None,dependencies=(),gpu=True):
        cmd=['sbatch','--parsable','--job-name=cc_'+phase,'--chdir='+str(ROOT),
             '--output='+str(logs/(phase+'_%A_%a.log')),
             '--cpus-per-task='+('8' if gpu else '1'),
             '--mem='+('32G' if gpu else '4G'),'--time='+args.time]
        if gpu:cmd+=['--gres=gpu:1']
        if count is not None:cmd+=['--array=0-%d' % (count-1)]
        if dependencies:cmd+=['--dependency=afterok:'+':'.join(dependencies)]
        if args.partition:cmd+=['--partition='+args.partition]
        if args.account:cmd+=['--account='+args.account]
        body=[sys.executable,'-m','experiments.counter_circuit.suite',phase,
              '--config',str(args.config.resolve()),'--output',str(args.output.resolve())]
        cmd+=['--wrap',shlex.join(body)]
        print(shlex.join(cmd),flush=True)
        if args.dry_run:return 'DRY%d' % next(counter)
        return subprocess.check_output(cmd,text=True).strip().split(';')[0]
    sp=submit('sp',len(cfg['sp_seeds']))
    hidden=submit('hsp-pop',cfg['hsp_profiles'])
    pools=submit('pools',dependencies=(sp,hidden),gpu=False)
    ego=submit('ego',3*len(cfg['ego_seeds']),dependencies=(pools,))
    print('Final ego array: '+ego)
    print('After it finishes: python -m experiments.counter_circuit.analyze --output '+str(args.output))


if __name__=='__main__':
    main()
