"""Check backend installation, observation shapes, planner cache, and rewards."""
import argparse
import importlib
import os
import sys
import tempfile
from pathlib import Path
from .common import HERE, MODULES, backend_path, command_args, load_config, EVENTS


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--backend',type=Path)
    args=p.parse_args();backend=backend_path(args.backend)
    from .bootstrap import verify
    verify(backend)
    os.environ.setdefault('POLICY_POOL',str(backend/'policy_pool'))
    os.environ.setdefault('EVOLVE_ACTOR_POOL',str(backend/'evolving_actors'))
    os.environ.setdefault('SDL_VIDEODRIVER','dummy')
    os.environ.setdefault('MPLBACKEND','Agg')
    sys.path.insert(0,str(backend))
    import numpy as np,torch
    torch.set_num_threads(1)
    entry=importlib.import_module(MODULES['sp'])
    cfg=load_config(HERE/'configs/smoke.json')
    opts=entry.parse_args(command_args('sp',0,cfg),entry.get_config())
    from .hooks import guarded_class
    from zsceval.envs.overcooked.overcooked_ai_py.mdp.overcooked_mdp import SHAPED_INFOS
    assert SHAPED_INFOS==EVENTS
    # This also builds the native planner cache once, before parallel workers.
    with tempfile.TemporaryDirectory() as directory:
        env=guarded_class(entry.Overcooked)(opts,Path(directory),evaluation=True,stuck_time=0)
        env.seed(0);obs,share,available=env.reset()
        for t in [0,1,10000000]:
            env.anneal_reward_shaping_factor(t)
            assert env.reward_shaping_factor==0
        print('Actor observation:',np.asarray(obs).shape,'critic observation:',np.asarray(share).shape)
        assert env.base_mdp.width==16 and env.base_mdp.height==5
        for _ in range(8):
            env.step(np.asarray([[4],[4]]))  # native STAY action
        env.close()
    print('Torch:',torch.__version__,'NumPy:',np.__version__,'CUDA:',torch.cuda.is_available())
    print('Preflight passed. Run the smoke suite before submitting long jobs.')


if __name__=='__main__':
    main()
