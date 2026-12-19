"""Native MDP/provenance checks; do not require Gym or Torch."""
import ast
import hashlib
import importlib
import json
import sys
import tempfile
import types
import unittest
from pathlib import Path

from experiments.counter_circuit.common import HERE, EVENTS, backend_path, command_args, hidden_weights, load_config
from experiments.counter_circuit.lineage import Item, Lineage


def load_native():
    backend=backend_path()
    for package in ['zsceval','zsceval.envs','zsceval.envs.overcooked',
                    'zsceval.envs.overcooked.overcooked_ai_py',
                    'zsceval.envs.overcooked.overcooked_ai_py.mdp',
                    'zsceval.envs.overcooked.overcooked_ai_py.data']:
        module=types.ModuleType(package)
        module.__path__=[str(backend.joinpath(*package.split('.')))]
        sys.modules[package]=module
    module=importlib.import_module('zsceval.envs.overcooked.overcooked_ai_py.mdp.overcooked_mdp')
    return module


class NativeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.module=load_native()

    def mdp(self):
        params=ast.literal_eval((HERE/'layouts/counter_circuit_long.layout').read_text())
        grid=params.pop('grid').splitlines()
        params['layout_name']='counter_circuit_long'
        return self.module.OvercookedGridworld.from_grid(grid,params)

    def test_reference_rollouts(self):
        fixture=json.loads((HERE/'tests/reference_actions.json').read_text())
        for pairing,row in fixture.items():
            with self.subTest(pairing=pairing):
                mdp=self.mdp();state=mdp.get_standard_start_state();tracker=Lineage(mdp)
                digest=hashlib.sha256()
                def add(s):
                    digest.update(json.dumps(s.to_dict(),sort_keys=True,separators=(',',':')).encode())
                for t,indices in enumerate(row['actions']):
                    add(state)
                    actions=tuple(self.module.Action.INDEX_TO_ACTION[i] for i in indices)
                    new,info=mdp.get_state_transition(state,actions)
                    tracker.observe(state,new,info['shaped_info_by_agent'],sum(info['sparse_reward_by_agent']),t)
                    state=new
                add(state)
                self.assertEqual(digest.hexdigest(),row['state_sha256'])
                self.assertEqual(tracker.task_reward,row['task_reward'])
                metrics=tracker.summary()
                if pairing=='II':
                    self.assertEqual(metrics['counter_handoffs'],0)
                    self.assertEqual(metrics['self_completed_soups'],6)
                if pairing=='CC':
                    self.assertEqual(metrics['cross_agent_soups'],7)
                    self.assertEqual(metrics['delivered_onion_handoffs'],21)

    def test_same_step_handoff(self):
        mdp=self.mdp();state=mdp.get_standard_start_state()
        state.players[0].orientation=(0,-1);state.players[1].orientation=(0,1)
        state.players[0].set_object(self.module.ObjectState('onion',state.players[0].position))
        tracker=Lineage(mdp);tracker.held[0]=Item('onion',{0},set(),0)
        new,info=mdp.get_state_transition(state,('interact','interact'))
        tracker.observe(state,new,info['shaped_info_by_agent'],0,399)
        self.assertEqual(tracker.summary()['counter_handoffs'],1)
        self.assertEqual(tracker.summary()['delivered_transfer_events'],0)
        self.assertEqual(new.players[1].held_object.name,'onion')

    def pot_state(self,count):
        mdp=self.mdp();state=mdp.get_standard_start_state()
        state.players[0].position=(7,1);state.players[0].orientation=(0,-1)
        state.players[1].position=(8,1)
        state.players[0].set_object(self.module.ObjectState('onion',(7,1)))
        state.objects[(7,0)]=self.module.ObjectState('soup',(7,0),('onion',count,20 if count==3 else 0))
        tracker=Lineage(mdp);tracker.held[0]=Item('onion',{0},set(),0)
        tracker.pots[(7,0)]=[Item('onion',{1},set(),1) for _ in range(count)]
        return mdp,state,tracker

    def test_failed_full_pot_interaction_gets_no_credit(self):
        mdp,state,tracker=self.pot_state(3)
        for t in range(380,400):
            new,info=mdp.get_state_transition(state,('interact',(0,0)))
            tracker.observe(state,new,info['shaped_info_by_agent'],0,t);state=new
        self.assertEqual(tracker.added,[0,0])
        self.assertEqual(tracker.summary()['counter_handoffs'],0)

    def test_last_step_third_onion_is_kept_without_delivery_credit(self):
        mdp,state,tracker=self.pot_state(2)
        new,info=mdp.get_state_transition(state,('interact',(0,0)))
        tracker.observe(state,new,info['shaped_info_by_agent'],0,399)
        self.assertEqual(tracker.added,[1,0])
        self.assertEqual(tracker.summary()['soups'],0)

    def test_hidden_utility_vectors_and_task_only_flags(self):
        self.assertEqual(self.module.SHAPED_INFOS,EVENTS)
        profiles=[hidden_weights(i) for i in range(12)]
        self.assertEqual(len(set(profiles)),12)
        self.assertTrue(all(len(a.split(','))==len(EVENTS)+1 for a,b in profiles))
        cfg=load_config(HERE/'configs/smoke.json')
        with tempfile.TemporaryDirectory() as directory:
            pool=Path(directory)/'pool.json'
            pool.write_text(json.dumps({'ego':{},'partner':{}}))
            for algo in ['sp','hsp-pop','fcp','hsp','cole']:
                args=command_args(algo,0,cfg,pool)
                for flag in ['--initial_reward_shaping_factor','--reward_shaping_factor']:
                    self.assertEqual(args[args.index(flag)+1],'0')
                self.assertNotIn('--use_proper_time_limits',args)
                self.assertEqual('--use_hsp' in args,algo=='hsp-pop')

    def test_reward_contract_checks_nonzero_deliveries(self):
        from experiments.counter_circuit.hooks import guarded_class
        class FakeEnv:
            def __init__(self):
                self._initial_reward_shaping_factor=self.reward_shaping_factor=0
                self.use_phi=self.use_hsp=False
                self.reward=20
            def step(self,actions):
                return None,None,[[self.reward],[self.reward]],None,{'sparse_r_by_agent':[20,0]},None
        env=guarded_class(FakeEnv)()
        env.step(None)
        env.reward=21
        with self.assertRaises(AssertionError):
            env.step(None)


if __name__=='__main__':
    unittest.main()
