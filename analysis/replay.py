"""Replay one raw recorded human episode without loading any learned policy."""
import copy
import hashlib
import json

from native import Action, OvercookedState, make_mdp
from interactions import RESOLVE
from metric import FormalMetric


def scalar(value):
    return sum(scalar(x) for x in value) if isinstance(value,(tuple,list)) else float(value)


def normalize_state(data,t):
    data=copy.deepcopy(data)
    data['objects']=list(data['objects'].values()) if isinstance(data['objects'],dict) else data['objects']
    data['timestep']=t
    for p in data['players']:p.setdefault('held_object',None)
    return OvercookedState.from_dict(data)


def replay(raw,replace_failed=(),include_final=True,metric_class=FormalMetric):
    assert len(raw['ep_states'])==len(raw['ep_actions'])==len(raw['ep_rewards'])==1
    mdp=make_mdp(raw['mdp_params'][0])
    recorded=raw['ep_states'][0];actions=raw['ep_actions'][0];rewards=raw['ep_rewards'][0]
    assert len(recorded)==len(actions)==len(rewards)
    state=normalize_state(recorded[0],0)
    metric=metric_class(mdp,state.to_dict())
    replaced=set(replace_failed);digest=hashlib.sha256();trace=[]
    def add(s):digest.update(json.dumps(s.to_dict(),sort_keys=True,separators=(',',':')).encode())
    limit=len(actions) if include_final else len(actions)-1
    for t in range(limit):
        assert state==normalize_state(recorded[t],t),('Recorded pre-state mismatch',t)
        add(state)
        joint=[Action.INDEX_TO_ACTION[i] for i in actions[t]]
        for agent in range(2):
            if (t,agent) in replaced:
                assert joint[agent]==Action.INTERACT
                joint[agent]=Action.STAY
        native,info=mdp.get_state_transition(state,tuple(joint))
        new=state.deepcopy()
        def observer(agent,action,before,after,events,reward):
            metric.observe(t,agent,action,before,after,events,reward)
        sparse,shaped,events=RESOLVE(mdp,new,tuple(joint),observer)
        mdp.resolve_movement(new,tuple(joint),events)
        mdp.step_environment_effects(new)
        assert new==native,('Instrumented native engine mismatch',t)
        assert events==info['shaped_info_by_agent'],('Native event mismatch',t)
        assert sum(sparse)==scalar(rewards[t]),('Recorded/native reward mismatch',t,sum(sparse),rewards[t])
        if t+1<len(recorded):
            assert new==normalize_state(recorded[t+1],t+1),('Recorded post-state mismatch',t)
        metric.check(new.to_dict())
        trace.append({'t':t,'actions':actions[t],'task_reward':sum(sparse)})
        state=new
    add(state)
    assert metric.reward==sum(scalar(r) for r in rewards[:limit])
    return metric,{'recorded_states_verified':min(limit+1,len(recorded)),
        'transitions_verified':limit,'terminal_state_reconstructed':include_final,
        'state_sequence_sha256':digest.hexdigest(),'final_state':state.to_dict()}
