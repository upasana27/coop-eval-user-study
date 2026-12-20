"""Small hooks around unchanged ZSC-Eval training loops, PPO, and rewards."""
import json
from pathlib import Path
import numpy as np


def jsonable(value):
    if isinstance(value,dict):
        return {str(k):jsonable(v) for k,v in value.items()}
    if isinstance(value,(list,tuple)):
        return [jsonable(v) for v in value]
    if isinstance(value,np.ndarray):
        return value.tolist()
    if isinstance(value,np.generic):
        return value.item()
    if isinstance(value,Path):
        return str(value)
    return value


def append(path,row):
    with Path(path).open('a') as f:
        f.write(json.dumps(jsonable(row),allow_nan=False)+'\n')


def guarded_class(base, allow_hidden=False, episode_log=None):
    class RewardCheckedOvercooked(base):
        def __init__(self,*args,**kwargs):
            self._ci_logger=None
            super().__init__(*args,**kwargs)
            assert self._initial_reward_shaping_factor==self.reward_shaping_factor==0
            assert not self.use_phi
            assert self.use_hsp==allow_hidden
            if episode_log is not None:
                from .episode_metrics import EpisodeMetrics
                self._ci_logger=EpisodeMetrics(self,*episode_log)

        def step(self,actions):
            if self._ci_logger is None:
                result=super().step(actions)
            else:
                with self._ci_logger.observe():
                    result=super().step(actions)
            _,_,rewards,_,info,_=result
            assert self.reward_shaping_factor==0
            if not allow_hidden:
                task=sum(info['sparse_r_by_agent'])
                if not np.allclose(np.asarray(rewards),task,rtol=0,atol=1e-7):
                    raise AssertionError('Learner reward differs from native team task reward')
            if self._ci_logger is not None:
                self._ci_logger.record(result)
            return result

        def reset(self,*args,**kwargs):
            choose=kwargs.get('reset_choose',args[0] if args else True)
            logger=getattr(self,'_ci_logger',None)
            if logger is not None and choose:
                logger.finish(False,'reset')
            result=super().reset(*args,**kwargs)
            if logger is not None and choose:
                logger.reset()
            return result

        def seed(self,seed):
            self._ci_environment_seed=int(seed)
            return super().seed(seed)

        def close(self):
            logger=getattr(self,'_ci_logger',None)
            if logger is not None:
                logger.finish(False,'closed')
            return getattr(super(),'close',lambda:None)()
    return RewardCheckedOvercooked


def install(entry,run,algo):
    import zsceval.runner.shared.overcooked_runner as shared
    import zsceval.runner.separated.overcooked_runner as separated

    run=Path(run)
    entry.get_base_run_dir=lambda: str(run/'backend_runs')
    entry.Overcooked=guarded_class(entry.Overcooked,algo=='hsp-pop',episode_log=(run,algo))
    original_parse=entry.parse_args
    def parse_args(*args,**kwargs):
        result=original_parse(*args,**kwargs)
        if algo=='cole':
            # Upstream parses this count as float, then uses it in slice/range.
            ratio=result.population_play_ratio
            if ratio!=int(ratio):
                raise ValueError('COLE population_play_ratio must be an integer')
            result.population_play_ratio=int(ratio)
        return result
    entry.parse_args=parse_args

    def wrap(base,separate=False):
        class RecordedRunner(base):
            def __init__(self,config):
                super().__init__(config)
                self._cc_record=config['all_args'].algorithm_name in ('mappo','rmappo')
                (run/'resolved_backend_args.json').write_text(json.dumps(jsonable(vars(self.all_args)),indent=2))
                if self._cc_record:
                    self.save(0,save_critic=True)

            def save(self,step,save_critic=True):
                super().save(step,save_critic=True)
                if separate:
                    actors={str(i):str(Path(self.save_dir)/('actor_agent%d_periodic_%d.pt' % (i,step))) for i in range(2)}
                else:
                    actor=str(Path(self.save_dir)/('actor_periodic_%d.pt' % step))
                    actors={'0':actor,'1':actor}
                actors={k:str(Path(v).relative_to(run)) for k,v in actors.items()}
                append(run/'checkpoint_index.jsonl',{'environment_steps':int(step),'actors':actors})

            def run(self):
                super().run()
                actual=int(self.num_env_steps)//self.episode_length//self.n_rollout_threads*self.episode_length*self.n_rollout_threads
                self.save(actual,save_critic=True)

            def log_env(self,infos,step):
                super().log_env(infos,step)
                append(run/'native_metrics.jsonl',{'kind':'environment','environment_steps':int(step),'metrics':infos})

            def log_train(self,infos,step):
                super().log_train(infos,step)
                append(run/'native_metrics.jsonl',{'kind':'training','environment_steps':int(step),'metrics':infos})

            def _record_pool_training(self,method):
                original_save=self.trainer.save
                def save(step,save_dir,save_critic=True):
                    original_save(step,save_dir,save_critic=True)
                    steps=self.trainer.save_steps()
                    actors={name:str(Path(save_dir)/name/('actor_periodic_%d.pt' % int(steps.get(name,0)))) for name in self.trainer.on_training}
                    actors={k:str(Path(v).relative_to(run)) for k,v in actors.items()}
                    append(run/'checkpoint_index.jsonl',{'environment_steps':int(step),'actors':actors})
                self.trainer.save=save
                self.trainer.save(0,self.save_dir)
                getattr(super(RecordedRunner,self),method)()
                actual=int(self.num_env_steps)//self.episode_length//self.n_rollout_threads*self.episode_length*self.n_rollout_threads
                self.trainer.save(actual,self.save_dir)

            def train_mep(self):
                self._record_pool_training('train_mep')

            def train_cole(self):
                self._record_pool_training('train_cole')
        return RecordedRunner

    shared.OvercookedRunner=wrap(shared.OvercookedRunner)
    separated.OvercookedRunner=wrap(separated.OvercookedRunner,True)
