"""Evaluate saved actors on task reward and physical interdependence diagnostics."""
import argparse
import copy
import json
import pickle
import sys
from pathlib import Path
from .common import backend_path, training_dir
from .lineage import Lineage


def checkpoints(run,maximum):
    rows=[json.loads(x) for x in (Path(run)/'checkpoint_index.jsonl').read_text().splitlines() if x]
    rows=list({r['environment_steps']:r for r in rows}.values())
    rows.sort(key=lambda r:r['environment_steps'])
    if len(rows)>maximum:
        indices=sorted(set(round(i*(len(rows)-1)/(maximum-1)) for i in range(maximum)))
        rows=[rows[i] for i in indices]
    return rows


def rollout(env,policies,seed,deterministic,record):
    import numpy as np
    import torch
    from zsceval.envs.overcooked.overcooked_ai_py.mdp.actions import Action
    env.seed(seed)
    obs,_,available=env.reset()
    mdp=env.base_mdp
    tracker=Lineage(mdp)
    recurrent=[np.zeros((1,p.actor._recurrent_N,p.actor.hidden_size),dtype=np.float32) for p in policies]
    masks=np.ones((1,1),dtype=np.float32)
    trace=[]
    for t in range(env.episode_length):
        actions=[]
        before=env.base_env.state
        for i,policy in enumerate(policies):
            policy.prep_rollout()
            with torch.no_grad():
                action,state=policy.act(np.asarray([obs[i]]),recurrent[i],masks,np.asarray([available[i]]),deterministic=deterministic)
            recurrent[i]=state.detach().cpu().numpy()
            actions.append(action.detach().cpu().numpy()[0])
        obs,_,rewards,dones,info,available=env.step(np.asarray(actions))
        reward=sum(info['sparse_r_by_agent'])
        assert np.allclose(np.asarray(rewards),reward)
        after=env.base_env.state
        tracker.observe(before,after,info['shaped_info_by_agent'],reward,t)
        if record:
            trace.append({'t':t,'state':copy.deepcopy(before.to_dict()),
                          'actions':[int(a[0]) for a in actions],'task_reward':reward,
                          'events':info['shaped_info_by_agent']})
        assert all(dones)==(t==env.episode_length-1)
    if record:
        trace.append({'t':env.episode_length,'state':copy.deepcopy(env.base_env.state.to_dict())})
    metrics=tracker.summary()
    summary=env._ci_logger.last_summary
    assert summary is not None and summary['complete']
    for name in ('constructive_interdependence','nonconstructive_interdependence',
                 'looping_interdependence','non_goal_reaching_interdependence'):
        metrics[name]=summary[name]
    return metrics,{'steps':trace,'transfers':tracker.transfers,'deliveries':tracker.soups}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('run',type=Path)
    p.add_argument('--backend',type=Path)
    p.add_argument('--final-only',action='store_true')
    p.add_argument('--destination',type=Path)
    args=p.parse_args();run=args.run.resolve()
    manifest=json.loads((run/'manifest.json').read_text());cfg=manifest['configuration']
    destination=args.destination or run/'diagnostics'
    destination.mkdir(parents=True,exist_ok=False)
    sys.path.insert(0,str(backend_path(args.backend)))
    import numpy as np
    import torch
    torch.set_num_threads(1)
    from zsceval.algorithms.r_mappo.algorithm.rMAPPOPolicy import R_MAPPOPolicy
    from zsceval.envs.overcooked.Overcooked_Env import Overcooked
    from .hooks import append,guarded_class
    config_path=training_dir(run)/'policy_config.pkl'
    with config_path.open('rb') as f:
        saved_args,obs_space,share_obs_space,action_space=pickle.load(f)
    env_args=copy.deepcopy(saved_args)
    env_args.algorithm_name='rmappo';env_args.use_hsp=False
    env_args.use_phi=False;env_args.use_render=False;env_args.store_traj=False
    env_args.random_index=False;env_args.random_start_prob=0
    env_args.initial_reward_shaping_factor=env_args.reward_shaping_factor=0
    env=guarded_class(Overcooked,episode_log=(run,manifest['algorithm'],'checkpoint_evaluation'))(env_args,run,evaluation=True,stuck_time=0)
    policy_args=copy.deepcopy(env_args)
    rows=checkpoints(run,cfg['evaluation']['max_checkpoints'])
    if args.final_only:
        rows=rows[-1:]
    try:
        for row in rows:
            actors=row['actors']
            paths=[run/actors[str(i)] for i in range(2)] if '0' in actors else [run/next(iter(actors.values()))]*2
            policies=[]
            for path in paths:
                policy=R_MAPPOPolicy(policy_args,obs_space,share_obs_space,action_space,device=torch.device('cpu'))
                policy.actor.load_state_dict(torch.load(path,map_location='cpu'))
                policies.append(policy)
            for mode,count in [('greedy',1),('sampled',cfg['evaluation']['sampled_episodes'])]:
                for episode in range(count):
                    seed=100000+manifest['seed']*1000+episode
                    env._ci_logger.context={'checkpoint_step':row['environment_steps'],'mode':mode,'episode':episode,'evaluation_seed':seed}
                    record=episode<cfg['evaluation']['trace_episodes']
                    metrics,trace=rollout(env,policies,seed,mode=='greedy',record)
                    result={'algorithm':manifest['algorithm'],'seed':manifest['seed'],
                            'environment_steps':row['environment_steps'],'mode':mode,
                            'episode':episode,'evaluation_seed':seed,'evaluation_pairing':'self-play' if manifest['algorithm']!='hsp-pop' else 'original hidden-utility training pair',**metrics}
                    append(destination/'episodes.jsonl',result)
                    if record:
                        path=destination/('trace_%d_%s_%d.json' % (row['environment_steps'],mode,episode))
                        path.write_text(json.dumps({'layout':'counter_circuit_long',**result,**trace},separators=(',',':')))
                print('%s step %d: %s evaluation complete' % (run.name,row['environment_steps'],mode),flush=True)
    except BaseException as error:
        (destination/'status.json').write_text(json.dumps({'status':'failed','exception':repr(error)}));raise
    finally:
        env.close()
    (destination/'status.json').write_text(json.dumps({'status':'completed'}))


if __name__=='__main__':
    main()
