"""Physical object provenance diagnostics, not the paper's CI metric.

Only native successful interaction events update lineage. Agent 0 is processed
before agent 1, matching the backend and allowing a same-step handoff. No future
indexing or action-effect matching is used. Tracking stops at the episode end.
"""
from dataclasses import dataclass, field


@dataclass
class Item:
    kind: str
    agents: set = field(default_factory=set)
    transfers: set = field(default_factory=set)
    last_agent: int = -1


class Lineage:
    def __init__(self,mdp):
        self.mdp=mdp
        self.held=[None,None]
        self.counters={}
        self.pots={p:[] for p in mdp.get_pot_locations()}
        self.transfers=[]
        self.delivered_transfers=set()
        self.soups=[]
        self.added=[0,0]
        self.deliveries=[0,0]
        self.task_reward=0

    def observe(self,before,after,events,reward,t):
        self.task_reward+=reward
        for agent,event in enumerate(events):
            player=before.players[agent]
            target=tuple(p+o for p,o in zip(player.position,player.orientation))
            for kind,source in [('onion','O'),('tomato','T'),('dish','D')]:
                if event.get('pickup_%s_from_%s' % (kind,source),0):
                    assert self.held[agent] is None
                    self.held[agent]=Item(kind,{agent},set(),agent)
            for kind in ('onion','tomato','dish','soup'):
                if event.get('put_%s_on_X' % kind,0):
                    item=self.held[agent]
                    assert item is not None and item.kind==kind and target not in self.counters
                    item.agents.add(agent);item.last_agent=agent
                    self.counters[target]=item;self.held[agent]=None
                if event.get('pickup_%s_from_X' % kind,0):
                    item=self.counters.pop(target)
                    assert item.kind==kind and self.held[agent] is None
                    if item.last_agent!=agent:
                        transfer=len(self.transfers)
                        self.transfers.append({'id':transfer,'step':t,'from':item.last_agent,'to':agent,'kind':kind,'counter':list(target)})
                        item.transfers.add(transfer)
                    item.agents.add(agent);item.last_agent=agent
                    self.held[agent]=item
            if event.get('PLACEMENT_IN_POT',0):
                item=self.held[agent]
                assert item is not None and item.kind in ('onion','tomato')
                item.agents.add(agent)
                self.pots[target].append(item);self.held[agent]=None;self.added[agent]+=1
            if event.get('SOUP_PICKUP',0):
                dish=self.held[agent]
                assert dish is not None and dish.kind=='dish'
                ingredients=self.pots[target]
                assert len(ingredients)==self.mdp.num_items_for_soup
                components=ingredients+[dish]
                agents=set().union(*(x.agents for x in components))|{agent}
                transfers=set().union(*(x.transfers for x in components))
                self.held[agent]=Item('soup',agents,transfers,agent)
                self.pots[target]=[]
            if event.get('delivery',0):
                soup=self.held[agent]
                assert soup is not None and soup.kind=='soup'
                soup.agents.add(agent)
                self.delivered_transfers.update(soup.transfers)
                self.soups.append({'step':t,'server':agent,'contributors':sorted(soup.agents),'transfer_ids':sorted(soup.transfers)})
                self.held[agent]=None;self.deliveries[agent]+=1
        # Reconcile provenance with actual physical objects after every step.
        for agent in range(2):
            actual=after.players[agent].held_object
            token=self.held[agent]
            assert (actual is None)==(token is None),(t,agent,'held lineage mismatch')
            if token is not None:
                assert actual.name==token.kind
        for pot,items in self.pots.items():
            obj=after.objects.get(pot)
            assert len(items)==(0 if obj is None else obj.state[1]),(t,pot,'pot lineage mismatch')
        physical={p:o for p,o in after.objects.items() if p not in self.pots}
        assert set(physical)==set(self.counters),(t,'counter lineage mismatch')
        assert all(physical[p].name==o.kind for p,o in self.counters.items())
        assert self.task_reward==len(self.soups)*self.mdp.delivery_reward

    def summary(self):
        single=sum(len(s['contributors'])==1 for s in self.soups)
        return {'task_reward':self.task_reward,'soups':len(self.soups),
                'self_completed_soups':single,'cross_agent_soups':len(self.soups)-single,
                'counter_handoffs':len(self.transfers),
                'delivered_transfer_events':len(self.delivered_transfers),
                'delivered_onion_handoffs':sum(self.transfers[i]['kind']=='onion' for i in self.delivered_transfers),
                'ingredients_added_by_agent':self.added,'deliveries_by_agent':self.deliveries,
                'metric_definition':'physical-lineage-v1; not the original constructive-interdependence metric'}
