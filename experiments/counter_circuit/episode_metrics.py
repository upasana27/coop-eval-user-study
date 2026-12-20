"""Log final CI/NCI for each native episode without changing rewards or RNG."""
from contextlib import contextmanager
import hashlib
import itertools
import json
import os
from pathlib import Path
import sys

from .common import ROOT, COMMIT

INSTANCES = itertools.count()


class EpisodeMetrics:
    def __init__(self, env, run, algorithm, phase=None):
        metric_root = Path(os.environ.get('CC_METRIC_ROOT', ROOT / 'analysis')).resolve()
        if not (metric_root / 'metric.py').is_file():
            raise FileNotFoundError('Fixed analysis implementation missing: %s' % metric_root)
        sys.path.insert(0, str(metric_root))
        from metric import FormalMetric
        from interactions import RESOLVE
        self.metric_type, self.resolve = FormalMetric, RESOLVE
        self.env, self.run, self.algorithm = env, Path(run), algorithm
        self.phase = phase or ('evaluation' if env.base_env.evaluation else 'training')
        manifest_path = self.run / 'manifest.json'
        manifest = json.loads(manifest_path.read_text()) if manifest_path.exists() else {}
        self.seed = manifest.get('seed')
        self.worker = '%d_%d' % (os.getpid(), next(INSTANCES))
        self.path = self.run / 'episode_metrics' / self.phase / ('worker_' + self.worker + '.jsonl')
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.metric_hash = hashlib.sha256((metric_root / 'metric.py').read_bytes()).hexdigest()
        self.episode = -1
        self.worker_steps = 0
        self.completed_episodes = 0
        self.context = {}
        self.metric = None
        self.last_summary = None
        self.reset()

    def reset(self):
        self.episode += 1
        self.mdp = self.env.base_env.mdp
        self.metric = self.metric_type(self.mdp, self.env.base_env.state.to_dict())
        self.steps, self.task_reward, self.finished = 0, 0., False
        self.last_summary = None

    @contextmanager
    def observe(self):
        if self.finished:
            raise RuntimeError('Episode must reset before another step')
        if self.env.base_env.mdp is not self.mdp:
            raise RuntimeError('MDP changed without an episode reset')
        mdp = self.mdp
        had_override = 'resolve_interacts' in mdp.__dict__
        previous = mdp.__dict__.get('resolve_interacts')
        timestep = int(self.env.base_env.state.timestep)
        calls = [0]

        def observer(agent, action, before, after, events, reward):
            self.metric.observe(timestep, agent, action, before, after, events, reward)

        def resolve(new_state, actions):
            calls[0] += 1
            if calls[0] != 1:
                raise RuntimeError('Unexpected extra physical transition during one environment step')
            return self.resolve(mdp, new_state, actions, observer)

        mdp.resolve_interacts = resolve
        try:
            yield
        finally:
            if had_override:
                mdp.resolve_interacts = previous
            else:
                del mdp.resolve_interacts
        if calls[0] != 1:
            raise RuntimeError('No native interaction resolver observed during environment step')
        self.metric.check(self.env.base_env.state.to_dict())

    def record(self, result):
        self.steps += 1
        self.worker_steps += 1
        info = result[4]
        self.task_reward += float(sum(info['sparse_r_by_agent']))
        if self.metric.reward != self.task_reward:
            raise AssertionError('CI logger task reward differs from native sparse team reward')
        if all(bool(value) for value in result[3]):
            return self.finish(True, 'terminal')
        return None

    def finish(self, complete=False, reason='reset'):
        if self.finished or not self.steps:
            return None
        result = self.metric.results()
        if complete:
            self.completed_episodes += 1
        row = dict(algorithm=self.algorithm, run_seed=self.seed, phase=self.phase,
                   worker=self.worker, episode=self.episode, episode_steps=self.steps,
                   worker_environment_steps=self.worker_steps, completed_episodes=self.completed_episodes,
                   environment_seed=getattr(self.env, '_ci_environment_seed', None),
                   complete=bool(complete), end_reason=reason, task_reward=result['task_reward'],
                   constructive_interdependence=result['constructive'],
                   nonconstructive_interdependence=result['nonconstructive'],
                   looping_interdependence=result['looping'], non_goal_reaching_interdependence=result['irrelevant'],
                   soups=result['soups'], policy_agent_index=int(getattr(self.env, 'agent_idx', 0)),
                   backend_commit=COMMIT, metric_sha256=self.metric_hash,
                   ci_used_for_optimization=False, evaluation_context=dict(self.context))
        with self.path.open('a') as stream:
            stream.write(json.dumps(row, allow_nan=False) + '\n')
        self.finished, self.last_summary = True, row
        return row
