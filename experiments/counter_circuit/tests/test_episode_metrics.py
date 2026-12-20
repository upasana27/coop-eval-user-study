"""Compare live CI logging with offline replay on the actual long layout."""
import ast
import json
import os
from pathlib import Path
import random
import sys
import tempfile
import types
import unittest

import numpy as np

from experiments.counter_circuit.common import HERE, ROOT
from experiments.counter_circuit.hooks import guarded_class


class EpisodeMetricTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        metric_root = Path(os.environ.get('CC_METRIC_ROOT', ROOT / 'analysis'))
        sys.path.insert(0, str(metric_root))
        import native
        from metric import FormalMetric
        from replay import replay
        cls.native, cls.metric_type, cls.replay = native, FormalMetric, staticmethod(replay)
        cls.layout = ast.literal_eval((HERE / 'layouts/counter_circuit_long.layout').read_text())
        native.LAYOUTS['counter_circuit_long'] = cls.layout['grid'].splitlines()

    def factory(self, run, evaluation=False, hidden=False):
        module, layout = self.native, self.layout

        class NativeEnv:
            def __init__(self):
                self._initial_reward_shaping_factor = self.reward_shaping_factor = 0
                self.use_phi = False
                self.use_hsp = hidden
                self.agent_idx = 0
                params = dict(layout)
                grid = params.pop('grid').splitlines()
                params['layout_name'] = 'counter_circuit_long'
                mdp = module.OvercookedGridworld.from_grid(grid, params)
                self.base_env = types.SimpleNamespace(mdp=mdp, state=mdp.get_standard_start_state(), evaluation=evaluation)

            def reset(self, reset_choose=True):
                if reset_choose:
                    self.base_env.state = self.base_env.mdp.get_standard_start_state()
                return None

            def step(self, actions):
                joint = tuple(module.Action.INDEX_TO_ACTION[int(a[0])] for a in actions)
                state, info = self.base_env.mdp.get_state_transition(self.base_env.state, joint)
                self.base_env.state = state
                reward = sum(info['sparse_reward_by_agent'])
                done = state.timestep >= 400
                returned = [[reward+1], [reward-1]] if hidden else [[reward], [reward]]
                return None, None, returned, [done, done], {'sparse_r_by_agent': info['sparse_reward_by_agent']}, None

            def seed(self, seed):
                return None

            def close(self):
                return None

        if run is None:
            return NativeEnv()
        return guarded_class(NativeEnv, allow_hidden=hidden, episode_log=(run, 'hsp-pop' if hidden else 'sp'))()

    def test_hidden_utility_rewards_are_preserved_but_logged_task_is_native(self):
        with tempfile.TemporaryDirectory() as temporary:
            env = self.factory(Path(temporary), hidden=True)
            for _ in range(400):
                result = env.step([[4], [4]])
                self.assertEqual(result[2], [[1], [-1]])
            row = env._ci_logger.last_summary
            self.assertEqual(row['task_reward'], 0)
            self.assertEqual(row['constructive_interdependence'], 0)
            self.assertEqual(row['worker_environment_steps'], 400)

    def test_four_native_rollouts_match_offline_ci_and_unchanged_rewards(self):
        fixture = json.loads((HERE / 'tests/reference_actions.json').read_text())
        with tempfile.TemporaryDirectory() as temporary:
            for pairing, item in fixture.items():
                with self.subTest(pairing=pairing):
                    run = Path(temporary) / pairing
                    plain, logged = self.factory(None), self.factory(run)
                    states, actions, rewards = [], [], []
                    numpy_state, python_state = np.random.get_state(), random.getstate()
                    for indices in item['actions']:
                        states.append(plain.base_env.state.to_dict())
                        first = plain.step([[a] for a in indices])
                        second = logged.step([[a] for a in indices])
                        self.assertEqual(plain.base_env.state, logged.base_env.state)
                        self.assertEqual(first, second)
                        self.assertNotIn('resolve_interacts', logged.base_env.mdp.__dict__)
                        actions.append(indices)
                        rewards.append(sum(first[4]['sparse_r_by_agent']))
                    after = np.random.get_state()
                    self.assertEqual(numpy_state[0], after[0])
                    np.testing.assert_array_equal(numpy_state[1], after[1])
                    self.assertEqual(numpy_state[2:], after[2:])
                    self.assertEqual(python_state, random.getstate())
                    params = {k: v for k, v in self.layout.items() if k != 'grid'}
                    params['layout_name'] = 'counter_circuit_long'
                    raw = dict(mdp_params=[params], ep_states=[states], ep_actions=[actions], ep_rewards=[rewards])
                    offline, validation = self.replay(raw, metric_class=self.metric_type)
                    self.assertEqual(offline.results()['edges'], logged._ci_logger.metric.results()['edges'])
                    self.assertEqual({(e['giver_event'], e['receiver_event']) for e in offline.results()['edges']}, offline.reference_edges())
                    records = [json.loads(line) for p in run.glob('episode_metrics/training/*.jsonl') for line in p.read_text().splitlines()]
                    self.assertEqual(len(records), 1)
                    row = records[0]
                    self.assertTrue(row['complete'])
                    self.assertEqual(row['episode_steps'], 400)
                    self.assertEqual(row['task_reward'], sum(rewards))
                    self.assertEqual(row['constructive_interdependence'], offline.results()['constructive'])
                    self.assertEqual(row['nonconstructive_interdependence'], offline.results()['nonconstructive'])
                    self.assertFalse(row['ci_used_for_optimization'])
                    logged.reset()
                    self.assertEqual(len([line for p in run.glob('episode_metrics/training/*.jsonl') for line in p.read_text().splitlines()]), 1)

    def test_partial_reset_and_evaluation_are_explicit_and_not_double_counted(self):
        with tempfile.TemporaryDirectory() as temporary:
            run = Path(temporary)
            env = self.factory(run, evaluation=True)
            env.seed(27)
            env.step([[4], [4]])
            env.reset(reset_choose=False)
            self.assertEqual(env._ci_logger.steps, 1)
            env.reset()
            env.close()
            records = [json.loads(line) for p in run.glob('episode_metrics/evaluation/*.jsonl') for line in p.read_text().splitlines()]
            self.assertEqual(len(records), 1)
            self.assertFalse(records[0]['complete'])
            self.assertEqual(records[0]['episode_steps'], 1)
            self.assertEqual(records[0]['environment_seed'], 27)


if __name__ == '__main__':
    unittest.main()
