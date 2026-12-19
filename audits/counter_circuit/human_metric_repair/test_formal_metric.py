"""Semantic tests for predicates, state-sensitive loops, and native regressions."""
import json
from pathlib import Path
import unittest

from formal_metric import FormalMetric,classify_edge,eligible
from native import Action,Direction,ObjectState,PlayerState,make_mdp
from replay import replay
from causal_metric import RESOLVE

ROOT=Path(__file__).resolve().parent


def edge(giver_state=('soup',('o1','o2','o3'),3,0),receiver_state=('soup',('o1','o2','o3'),3,20)):
    return {'object_id':'s1','giver':0,'receiver':1,'giver_event':2,'receiver_event':10,
        'giver_state':giver_state,'receiver_state':receiver_state}


class DefinitionTests(unittest.TestCase):
    def test_definition_1_requires_all_add_predicates(self):
        self.assertFalse(eligible(frozenset(('a','b')),frozenset(('a','c'))))
        self.assertTrue(eligible(frozenset(('a','b')),frozenset(('a','b','c'))))

    def test_failed_or_empty_effect_cannot_enable_action(self):
        self.assertFalse(eligible(frozenset(),frozenset(('a',))))

    def test_returned_transformed_object_is_not_loop(self):
        e=edge();p={('s1',0):[(20,('soup',('o1','o2','o3','dish1'),3,20))]}
        self.assertEqual(classify_edge(e,p,{'s1'})['category'],'constructive')

    def test_returned_same_state_is_loop(self):
        e=edge();p={('s1',0):[(20,e['giver_state'])]}
        self.assertEqual(classify_edge(e,p,{'s1'})['category'],'looping')

    def test_receiver_prior_same_state_is_loop(self):
        e=edge();p={('s1',1):[(4,e['receiver_state'])]}
        self.assertEqual(classify_edge(e,p,{'s1'})['category'],'looping')

    def test_receiver_prior_different_state_is_allowed(self):
        e=edge();p={('s1',1):[(4,('soup',('o1',),1,0))]}
        self.assertEqual(classify_edge(e,p,{'s1'})['category'],'constructive')

    def test_no_goal_no_constructive_credit(self):
        self.assertEqual(classify_edge(edge(),{},set())['category'],'irrelevant')

    def test_time_inequalities_are_strict(self):
        e=edge();p={('s1',0):[(10,e['giver_state'])],('s1',1):[(10,e['receiver_state'])]}
        self.assertEqual(classify_edge(e,p,{'s1'})['category'],'constructive')


class NativeTests(unittest.TestCase):
    def fixture(self):
        return json.loads((ROOT.parent/'coop_eval_audit/data/5_9_2025_12_44_57_human=1.json').read_text())

    def test_documented_failed_pot_case_has_no_failed_credits(self):
        metric,validation=replay(self.fixture(),metric_class=FormalMetric)
        result=metric.results();failed={313,315,316,317,318,319}
        self.assertTrue(all((t,0) in metric.failed_interacts for t in failed))
        self.assertFalse(any(e['receiver_event']//2 in failed and e['receiver']==0 for e in result['edges']))
        # Filling 2 onions -> partner fills 3rd -> original giver gets a cooked
        # soup is a state-changing return, explicitly allowed by Definition 4.
        qualifying=[e for e in result['edges'] if e['giver_event']//2==30 and e['receiver_event']//2==44]
        self.assertEqual(len(qualifying),1)
        self.assertEqual(qualifying[0]['category'],'constructive')
        noop,other=replay(self.fixture(),replace_failed=metric.failed_interacts,metric_class=FormalMetric)
        self.assertEqual(result['edges'],noop.results()['edges'])
        self.assertEqual(validation['state_sequence_sha256'],other['state_sequence_sha256'])
        self.assertEqual({(e['giver_event'],e['receiver_event']) for e in result['edges']},metric.reference_edges())

    def test_last_third_onion_does_not_make_undelivered_goal(self):
        raw=self.fixture()
        for key in ('ep_states','ep_actions','ep_rewards'):raw[key][0]=raw[key][0][:45]
        metric,_=replay(raw,metric_class=FormalMetric)
        self.assertEqual(metric.results()['constructive'],0)
        self.assertEqual(metric.results()['task_reward'],0)

    def test_same_state_return_cycle(self):
        mdp=make_mdp({'layout_name':'counter_circuit'})
        state=mdp.get_standard_start_state()
        state.players=(PlayerState((3,3),Direction.NORTH,ObjectState('onion',(3,3))),
                       PlayerState((3,1),Direction.SOUTH))
        metric=FormalMetric(mdp,state.to_dict())
        actions=[(Action.INTERACT,Action.STAY),(Action.STAY,Action.INTERACT),
                 (Action.STAY,Action.INTERACT),(Action.INTERACT,Action.STAY)]
        for t,joint in enumerate(actions):
            new=state.deepcopy()
            def obs(agent,action,before,after,events,reward):metric.observe(t,agent,action,before,after,events,reward)
            sparse,shaped,events=RESOLVE(mdp,new,joint,obs)
            mdp.resolve_movement(new,joint,events);mdp.step_environment_effects(new);state=new
        self.assertEqual(len(metric.edges),2)
        self.assertTrue(all(e['category']=='looping' for e in metric.results()['edges']))

    def test_native_same_step_excluded_from_strict_later_timestep_definition(self):
        mdp=make_mdp({'layout_name':'counter_circuit'})
        state=mdp.get_standard_start_state()
        state.players=(PlayerState((3,3),Direction.NORTH,ObjectState('onion',(3,3))),
                       PlayerState((3,1),Direction.SOUTH))
        metric=FormalMetric(mdp,state.to_dict());new=state.deepcopy()
        def obs(agent,action,before,after,events,reward):metric.observe(0,agent,action,before,after,events,reward)
        sparse,shaped,events=RESOLVE(mdp,new,(Action.INTERACT,Action.INTERACT),obs)
        self.assertIsNone(new.players[0].held_object)
        self.assertEqual(new.players[1].held_object.name,'onion')
        self.assertEqual(metric.results()['edges'],[])


if __name__=='__main__':unittest.main(verbosity=2)
