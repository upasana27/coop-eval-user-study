"""Pinned, unmodified old-dynamics engine; no Torch/Gym/UI imports needed."""
from pathlib import Path
import sys
import types

ROOT=Path(__file__).resolve().parent
VENDOR=ROOT/'vendor'
for name in ('zsceval','zsceval.envs','zsceval.envs.overcooked',
             'zsceval.envs.overcooked.overcooked_ai_py',
             'zsceval.envs.overcooked.overcooked_ai_py.mdp',
             'zsceval.envs.overcooked.overcooked_ai_py.data'):
    if name not in sys.modules:
        package=types.ModuleType(name)
        package.__path__=[str(VENDOR.joinpath(*name.split('.')))]
        sys.modules[name]=package

from zsceval.envs.overcooked.overcooked_ai_py.mdp.actions import Action, Direction
from zsceval.envs.overcooked.overcooked_ai_py.mdp.overcooked_mdp import OvercookedGridworld, OvercookedState, PlayerState, ObjectState

LAYOUTS={
 'counter_circuit':['XXXPPXXX','X  2   X','D XXXX S','X  1   X','XXXOOXXX'],
 'cramped_room':['XXPXX','O  2O','X1  X','XDXSX'],
 'forced_coordination':['XXXPX','O X2P','O1X X','D X X','XXXSX'],
}


def make_mdp(params):
    layout=params['layout_name']
    if layout not in LAYOUTS:raise ValueError('Unsupported layout: '+layout)
    allowed=('start_order_list','cook_time','num_items_for_soup','delivery_reward','rew_shaping_params')
    overrides={k:params[k] for k in allowed if k in params}
    overrides['layout_name']=layout
    return OvercookedGridworld.from_grid(LAYOUTS[layout],overrides)
