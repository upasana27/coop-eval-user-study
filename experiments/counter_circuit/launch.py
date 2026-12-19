"""Run one seed using the upstream baseline's actual entry point."""
import argparse
import hashlib
import importlib
import json
import os
import platform
import shlex
import subprocess
import sys
from pathlib import Path
from .common import COMMIT, HERE, MODULES, backend_path, command_args, load_config, run_path


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('algorithm',choices=list(MODULES))
    p.add_argument('--seed',type=int,required=True)
    p.add_argument('--config',type=Path,default=HERE/'configs/pilot.json')
    p.add_argument('--output',type=Path,default=Path('outputs/counter_circuit'))
    p.add_argument('--backend',type=Path)
    p.add_argument('--pool',type=Path)
    p.add_argument('--dry-run',action='store_true')
    opts=p.parse_args();cfg=load_config(opts.config)
    args=command_args(opts.algorithm,opts.seed,cfg,opts.pool)
    if opts.dry_run:
        print(shlex.join([sys.executable,'-m',MODULES[opts.algorithm]]+args));return
    backend=backend_path(opts.backend)
    from .bootstrap import verify
    verify(backend)
    if not (backend/'zsceval/envs/overcooked/overcooked_ai_py/data/layouts/counter_circuit_long.layout').exists():
        raise ValueError('Run the bootstrap command first')
    run=run_path(opts.output,opts.algorithm,opts.seed)
    run.mkdir(parents=True,exist_ok=False)  # protect existing experiments
    if opts.pool is not None:
        (run/'population.json').write_bytes(opts.pool.read_bytes())
    pool_root=opts.output.resolve()/'policy_pool'
    pool_root.mkdir(parents=True,exist_ok=True)
    evolve=run/'evolving_actors';evolve.mkdir()
    os.environ['POLICY_POOL']=str(pool_root)
    os.environ['EVOLVE_ACTOR_POOL']=str(evolve)
    os.environ.setdefault('SDL_VIDEODRIVER','dummy')
    os.environ.setdefault('MPLBACKEND','Agg')
    sys.path.insert(0,str(backend))
    entry=importlib.import_module(MODULES[opts.algorithm])
    resolved=entry.parse_args(args,entry.get_config())
    assert resolved.initial_reward_shaping_factor==resolved.reward_shaping_factor==0
    assert resolved.use_hsp==(opts.algorithm=='hsp-pop')
    assert resolved.old_dynamics and not resolved.use_wandb and not resolved.use_proper_time_limits
    from zsceval.envs.overcooked.overcooked_ai_py.mdp.overcooked_mdp import SHAPED_INFOS
    from .common import EVENTS
    assert SHAPED_INFOS==EVENTS,'Hidden-utility event ordering changed'
    try:
        experiment_commit=subprocess.check_output(['git','rev-parse','HEAD'],text=True,stderr=subprocess.DEVNULL).strip()
        status=subprocess.check_output(['git','status','--porcelain'],text=True)
    except subprocess.CalledProcessError:
        experiment_commit=None;status='not a git checkout'
    import torch,numpy
    manifest={'algorithm':opts.algorithm,'seed':opts.seed,'configuration':cfg,
              'backend_commit':COMMIT,'experiment_commit':experiment_commit,'working_tree_status':status,
              'python':platform.python_version(),'torch':torch.__version__,'numpy':numpy.__version__,
              'cuda_available':torch.cuda.is_available(),'cuda_runtime':torch.version.cuda,
              'device_names':[torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())],
              'command':args,'environment_reward':'hidden utility (HSP population only)' if opts.algorithm=='hsp-pop' else 'task only',
              'layout_sha256':hashlib.sha256((HERE/'layouts/counter_circuit_long.layout').read_bytes()).hexdigest()}
    (run/'manifest.json').write_text(json.dumps(manifest,indent=2))
    (run/'pip_freeze.txt').write_text(subprocess.check_output([sys.executable,'-m','pip','freeze'],text=True))
    from loguru import logger
    logger.add(str(run/'training.log'),level='INFO')
    from .hooks import install
    install(entry,run,opts.algorithm)
    (run/'status.json').write_text(json.dumps({'status':'running'}))
    try:
        entry.main(args)
    except BaseException as error:
        (run/'status.json').write_text(json.dumps({'status':'failed','exception':repr(error)}));raise
    (run/'status.json').write_text(json.dumps({'status':'completed'}))
    print('Completed training: %s' % run)


if __name__=='__main__':
    main()
