"""Predicate-set implementation of Definitions 1--5, with explicit mapping.

The Overcooked mapping and object projection are specified in FORMAL_SPEC.md.
This module does not replace the earlier experimental implementation silently.
"""
from dataclasses import dataclass

from native import Action
from causal_metric import CausalMetric


@dataclass(frozen=True)
class SymbolicAction:
    event:int
    timestep:int
    agent:int
    name:str
    pre:frozenset
    add:frozenset
    delete:frozenset


def project(facts,oid):
    return frozenset(p for p in facts if p[:2]==('object',oid))


def eligible(add,pre):
    # A failed action / empty effect does not enable anything.
    return bool(add) and add.issubset(pre)


def classify_edge(edge,possessions,goal_ids):
    """Def.4 compares intrinsic states, never just object IDs or holders."""
    oid=edge['object_id'];event=edge['receiver_event']
    receiver_prior=any(t<event and state==edge['receiver_state']
        for t,state in possessions.get((oid,edge['receiver']),[]))
    giver_return=any(t>event and state==edge['giver_state']
        for t,state in possessions.get((oid,edge['giver']),[]))
    goal=oid in goal_ids
    category='looping' if receiver_prior or giver_return else 'constructive' if goal else 'irrelevant'
    return dict(edge,category=category,goal_reaching=goal,receiver_possessed_before=receiver_prior,
                giver_possesses_later=giver_return)


class FormalMetric(CausalMetric):
    def __init__(self,mdp,initial,scope='object'):
        if scope not in ('object','full'):raise ValueError(scope)
        self.scope=scope
        self.state_possession={}
        self._physical_after=initial
        self.symbolic_actions=[]
        self.required_objects={}
        self.action_object_states={}
        self.active=[]
        self.historical_actions=[]
        self.pre_by_event={}
        self.facts_before_event={}
        super().__init__(mdp,initial)

    @staticmethod
    def intrinsic(token,obj):
        # State follows the mapper's contents/count/cooking representation.
        # Holder and position deliberately do not appear.
        if token.kind!='soup':return (token.kind,None)
        return (token.kind,tuple(p.id for p in token.parts),int(obj['state'][1]),int(obj['state'][2]))

    def hold(self,token,agent,event):
        super().hold(token,agent,event)
        obj=self._physical_after['players'][agent]['held_object']
        assert obj is not None and obj['name']==token.kind
        self.state_possession.setdefault((token.id,agent),[]).append((event,self.intrinsic(token,obj)))

    def produced(self,*args):
        # Effect discovery is performed from actual symbolic add/delete sets.
        pass

    def dependency(self,*args):
        # The previous last-object-writer shortcut is intentionally disabled.
        pass

    def symbolic_state(self,physical,world,held):
        facts=set();states={};objects={}
        for agent,player in enumerate(physical['players']):
            facts.add(('agent',agent,'position',tuple(player['position'])))
            facts.add(('agent',agent,'orientation',tuple(player['orientation'])))
            if held[agent] is None:facts.add(('agent',agent,'empty_hand'))
        physical_world={tuple(o['position']):o for o in physical['objects']}
        items=[(token,physical_world[pos],('counter_or_pot',pos)) for pos,token in world.items()]
        items.extend((token,physical['players'][agent]['held_object'],('held',agent))
                     for agent,token in enumerate(held) if token is not None)
        for token,obj,location in items:
            oid=token.id
            objfacts={('object',oid,'kind',token.kind),('object',oid,'location',location)}
            if token.kind=='soup':
                objfacts.add(('object',oid,'count',int(obj['state'][1])))
                objfacts.add(('object',oid,'cook_time',int(obj['state'][2])))
                objfacts.update(('object',oid,'contains',p.id) for p in token.parts)
            facts.update(objfacts);objects[oid]=frozenset(objfacts)
            states[oid]=self.intrinsic(token,obj)
        return frozenset(facts),objects,states

    def required(self,agent,before,objects,world,held):
        player=before['players'][agent]
        target=tuple(p+o for p,o in zip(player['position'],player['orientation']))
        pre={('agent',agent,'position',tuple(player['position'])),
             ('agent',agent,'orientation',tuple(player['orientation']))}
        required={}
        if held[agent] is None:pre.add(('agent',agent,'empty_hand'))
        else:
            token=held[agent];required[token.id]=objects[token.id];pre.update(objects[token.id])
        if target in world:
            token=world[target];required[token.id]=objects[token.id];pre.update(objects[token.id])
        return frozenset(pre),required

    def observe(self,t,agent,action,before,after,events,reward):
        before_world=dict(self.world);before_held=list(self.held)
        before_facts,before_objects,before_states=self.symbolic_state(before,before_world,before_held)
        self._physical_after=after
        previous=len(self.event_log)
        super().observe(t,agent,action,before,after,events,reward)
        assert len(self.event_log)==previous+1
        if action!=Action.INTERACT or before==after:return
        event=t*2+agent
        after_facts,after_objects,after_states=self.symbolic_state(after,self.world,self.held)
        pre,required=self.required(agent,before,before_objects,before_world,before_held)
        assert pre.issubset(before_facts)
        name=next(k for k,v in events.items() if v and (k.startswith(('put_','pickup_')) or k in ('PLACEMENT_IN_POT','SOUP_PICKUP','delivery')))
        operator=SymbolicAction(event,t,agent,name,pre,after_facts-before_facts,before_facts-after_facts)
        assert operator.add.issubset(after_facts) and not (operator.delete&after_facts)
        self.symbolic_actions.append(operator)
        self.required_objects[event]=required
        self.action_object_states[event]={'before':before_states,'after':after_states}
        self.pre_by_event[event]=pre
        self.facts_before_event[event]=before_facts
        # Retain a source only while all of its relevant add facts still hold.
        surviving=[]
        for source,oid,add in self.active:
            if add.issubset(before_facts):surviving.append((source,oid,add))
        self.active=surviving
        seen_pairs=set()
        for source,oid,add in self.active:
            if source.agent==agent or source.timestep>=t or oid not in required:continue
            receiver_pre=required[oid] if self.scope=='object' else pre
            if not eligible(add,receiver_pre):continue
            pair=(source.event,event)
            if pair in seen_pairs:continue
            seen_pairs.add(pair)
            self.edges.append({'object_id':oid,'object_kind':before_states[oid][0],
                'giver_event':source.event,'receiver_event':event,'giver':source.agent,'receiver':agent,
                'giver_action':source.name,'receiver_action':name,'same_step':False,
                'giver_state':self.action_object_states[source.event]['after'][oid],
                'receiver_state':before_states[oid],
                'giver_add':tuple(sorted(add,key=repr)),'receiver_pre':tuple(sorted(receiver_pre,key=repr)),
                'definition_1_subset_verified':True})
        self.historical_actions.append(operator)
        for oid in after_objects:
            add=project(operator.add,oid) if self.scope=='object' else operator.add
            # Full-scope records remain associated with each changed object.
            if not project(operator.add,oid) or not add:continue
            self.active.append((operator,oid,add))

    def reference_edges(self):
        """Independent exhaustive action-pair check, including intervening deletes."""
        result=set()
        for receiver in self.symbolic_actions:
            for giver in self.symbolic_actions:
                if giver.timestep>=receiver.timestep or giver.agent==receiver.agent:continue
                for oid,pre in self.required_objects[receiver.event].items():
                    add=project(giver.add,oid) if self.scope=='object' else giver.add
                    if not project(giver.add,oid):continue
                    receiver_pre=pre if self.scope=='object' else receiver.pre
                    if not eligible(add,receiver_pre):continue
                    # An effect deleted and later reintroduced is a new source.
                    if any(op.event>giver.event and op.event<receiver.event and op.delete&add
                           for op in self.symbolic_actions):continue
                    # Movement/cooking can delete facts outside symbolic actions;
                    # inspect every observed successful-action boundary as well.
                    boundaries=[facts for ev,facts in self.facts_before_event.items()
                                if giver.event<ev<=receiver.event]
                    if not all(add.issubset(facts) for facts in boundaries):continue
                    result.add((giver.event,receiver.event));break
        return result

    def results(self,include_same_step=False):
        classified=[classify_edge(e,self.state_possession,self.goal_ids) for e in self.edges]
        counts={c:sum(e['category']==c for e in classified) for c in ('constructive','looping','irrelevant')}
        return {**counts,'nonconstructive':counts['looping']+counts['irrelevant'],'task_reward':self.reward,
            'soups':len(self.deliveries),'self_completed_soups':sum(len(s['contributors'])==1 for s in self.deliveries),
            'cross_agent_soups':sum(len(s['contributors'])>1 for s in self.deliveries),
            'same_step_edges':0,'same_step_constructive':0,'failed_interactions':len(self.failed_interacts),
            'edges':classified,'deliveries':self.deliveries,'definition_1_scope':self.scope}
