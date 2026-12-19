"""Successful object-precondition dependencies grounded in native microsteps.

Retains delivered-object attribution and the published flat-ID loop rules.
Object identity/state matching and effect ownership are made explicit. This
is a substantial implementation repair, not only a crash-guard patch.
"""
import ast
import copy
from dataclasses import dataclass
import inspect
import textwrap

from native import Action, OvercookedGridworld


@dataclass(frozen=True)
class Token:
    id:str
    kind:str
    parts:tuple=()

    def signature(self):
        return self.id,self.kind,tuple(x.id for x in self.parts)


@dataclass(frozen=True)
class Effect:
    event:int
    agent:int
    signature:tuple
    action:str


def observed_resolver():
    """Add an observer; preserve every original branch/continue and state update."""
    original=OvercookedGridworld.resolve_interacts
    node=ast.parse(textwrap.dedent(inspect.getsource(original))).body[0]
    node.args.args.append(ast.arg(arg='observer'))
    loop=next(n for n in node.body if isinstance(n,ast.For))
    before=ast.parse('_before = copy.deepcopy(new_state.to_dict())').body[0]
    after=ast.parse('observer(player_idx, action, _before, copy.deepcopy(new_state.to_dict()), dict(shaped_info[player_idx]), sparse_reward[player_idx])').body
    loop.body=[before,ast.Try(body=loop.body,handlers=[],orelse=[],finalbody=after)]
    module=ast.fix_missing_locations(ast.Module(body=[node],type_ignores=[]))
    scope=dict(original.__globals__)
    exec(compile(module,'native_interactions_with_observer','exec'),scope)
    return scope[node.name]


RESOLVE=observed_resolver()


class CausalMetric:
    def __init__(self,mdp,initial):
        self.mdp=mdp
        self.held=[None,None]
        self.world={}
        self.effects={}
        self.possession={}
        self.edges=[]
        self.seen=set()
        self.goal_ids=set()
        self.serial=0
        self.reward=0
        self.deliveries=[]
        self.failed_interacts=[]
        self.transfers=[]
        self.contributors={}
        self.event_log=[]
        for agent,player in enumerate(initial['players']):
            if player['held_object'] is not None:
                token=self.initial_token(player['held_object'])
                self.held[agent]=token;self.hold(token,agent,-1)
        for obj in initial['objects']:
            self.world[tuple(obj['position'])]=self.initial_token(obj)
        self.check(initial)

    def token(self,kind,parts=()):
        self.serial+=1
        token=Token('%s_%d'%(kind,self.serial),kind,tuple(parts))
        self.contributors[token.id]=set().union(*(self.contributors[p.id] for p in token.parts)) if token.parts else set()
        return token

    def initial_token(self,obj):
        parts=()
        if obj['name']=='soup':parts=tuple(self.token(obj['state'][0]) for _ in range(obj['state'][1]))
        return self.token(obj['name'],parts)

    def hold(self,token,agent,event):
        self.possession.setdefault((token.id,agent),[]).append(event)
        self.contributors[token.id].add(agent)

    def all_ids(self,token):
        ids={token.id}
        for part in token.parts:ids.update(self.all_ids(part))
        return ids

    def dependency(self,target,agent,event,action):
        token=self.world.get(target);source=self.effects.get(target)
        if token is None or source is None or source.agent==agent:return
        assert source.signature==token.signature()
        key=(source.event,event,token.id,source.signature)
        if key in self.seen:return
        self.seen.add(key)
        self.edges.append({'object_id':token.id,'object_kind':token.kind,'object_state':token.signature(),
            'giver_event':source.event,'receiver_event':event,'giver':source.agent,'receiver':agent,
            'giver_action':source.action,'receiver_action':action,'same_step':source.event//2==event//2,
            'position':target})

    def produced(self,target,agent,event,action):
        self.effects[target]=Effect(event,agent,self.world[target].signature(),action)

    def observe(self,t,agent,action,before,after,events,reward):
        event=t*2+agent;changed=before!=after
        self.event_log.append({'event':event,'agent':agent,'action':action,'success':changed})
        if action!=Action.INTERACT:
            assert not changed
            return
        if not changed:
            self.failed_interacts.append((t,agent));return
        player=before['players'][agent]
        target=tuple(p+o for p,o in zip(player['position'],player['orientation']))
        name=next((k for k,v in events.items() if v and (k.startswith(('put_','pickup_')) or k in ('PLACEMENT_IN_POT','SOUP_PICKUP','delivery'))),None)
        assert name is not None,('Unrecognized successful native action',t,agent,events)
        if name in ('pickup_onion_from_O','pickup_dish_from_D','pickup_tomato_from_T'):
            token=self.token(name.split('_')[1]);self.held[agent]=token;self.hold(token,agent,event)
        elif name.startswith('put_') and name.endswith('_on_X'):
            token=self.held[agent];assert token is not None and target not in self.world
            self.world[target]=token;self.held[agent]=None;self.produced(target,agent,event,name)
        elif name.startswith('pickup_') and name.endswith('_from_X'):
            self.dependency(target,agent,event,name)
            token=self.world.pop(target);self.effects.pop(target,None)
            self.held[agent]=token;self.hold(token,agent,event)
        elif name=='PLACEMENT_IN_POT':
            self.dependency(target,agent,event,name)
            ingredient=self.held[agent];assert ingredient is not None
            old=self.world.get(target)
            token=self.token('soup',(ingredient,)) if old is None else Token(old.id,'soup',old.parts+(ingredient,))
            if old is not None:self.contributors[token.id].update(self.contributors[ingredient.id])
            self.contributors[token.id].add(agent)
            self.world[target]=token;self.held[agent]=None;self.produced(target,agent,event,name)
        elif name=='SOUP_PICKUP':
            self.dependency(target,agent,event,name)
            pot=self.world.pop(target);dish=self.held[agent]
            assert dish is not None and dish.kind=='dish'
            token=Token(pot.id,'soup',pot.parts+(dish,))
            self.contributors[token.id].update(self.contributors[dish.id])
            self.effects.pop(target,None);self.held[agent]=token;self.hold(token,agent,event)
        elif name=='delivery':
            soup=self.held[agent];assert soup is not None and soup.kind=='soup'
            self.goal_ids.update(self.all_ids(soup));self.held[agent]=None;self.reward+=reward
            self.contributors[soup.id].add(agent)
            self.deliveries.append({'t':t,'agent':agent,'soup_id':soup.id,
                'object_ids':sorted(self.all_ids(soup)),'contributors':sorted(self.contributors[soup.id])})
        else:raise AssertionError(('Unknown native event',name))
        self.check(after)

    def check(self,state):
        def check_object(token,obj):
            assert token.kind==obj['name']
            if token.kind=='soup':assert sum(p.kind in ('onion','tomato') for p in token.parts)==obj['state'][1]
        for agent,player in enumerate(state['players']):
            token=self.held[agent];obj=player['held_object']
            assert (token is None)==(obj is None),('Held inventory mismatch',agent,state['timestep'])
            if token is not None:check_object(token,obj)
        physical={tuple(o['position']):o for o in state['objects']}
        assert set(physical)==set(self.world),('World inventory mismatch',state['timestep'])
        for position,token in self.world.items():check_object(token,physical[position])

    def results(self,include_same_step=True):
        counts={'constructive':0,'looping':0,'irrelevant':0};classified=[]
        for original in self.edges:
            if original['same_step'] and not include_same_step:continue
            edge=dict(original);oid=edge['object_id'];event=edge['receiver_event']
            prior=any(t<event for t in self.possession.get((oid,edge['receiver']),[]))
            returned=any(t>event for t in self.possession.get((oid,edge['giver']),[]))
            goal=oid in self.goal_ids
            category='looping' if prior or returned else 'constructive' if goal else 'irrelevant'
            counts[category]+=1
            edge.update(category=category,goal_reaching=goal,receiver_possessed_before=prior,giver_possesses_later=returned)
            classified.append(edge)
        return {**counts,'nonconstructive':counts['looping']+counts['irrelevant'],
            'task_reward':self.reward,'soups':len(self.deliveries),
            'self_completed_soups':sum(len(s['contributors'])==1 for s in self.deliveries),
            'cross_agent_soups':sum(len(s['contributors'])>1 for s in self.deliveries),
            'same_step_edges':sum(e['same_step'] for e in classified),
            'same_step_constructive':sum(e['same_step'] and e['category']=='constructive' for e in classified),
            'failed_interactions':len(self.failed_interacts),'edges':classified,'deliveries':self.deliveries}
