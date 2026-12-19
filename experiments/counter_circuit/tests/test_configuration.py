import argparse
import ast
import importlib.util
import json
import os
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import patch

from experiments.counter_circuit.common import HERE, backend_path, command_args, load_config
from experiments.counter_circuit import population


class ConfigurationTests(unittest.TestCase):
    def test_native_argument_parsers(self):
        root=Path(os.environ.get('CC_PARSER_TEST_ROOT',backend_path()))
        if not (root/'zsceval/config.py').exists():
            self.skipTest('Full backend parser source not present')
        package=types.ModuleType('zsceval');package.__path__=[str(root/'zsceval')]
        with patch.dict(sys.modules,{'zsceval':package}):
            modules={}
            for name,path in [('zsceval.config','zsceval/config.py'),('zsceval.overcooked_config','zsceval/overcooked_config.py')]:
                spec=importlib.util.spec_from_file_location(name,root/path)
                module=importlib.util.module_from_spec(spec);sys.modules[name]=module;spec.loader.exec_module(module)
                modules[name]=module
            over=modules['zsceval.overcooked_config'];over.OLD_LAYOUTS.append('counter_circuit_long')
            files={'sp':'train_sp.py','hsp-pop':'train_bias_agent.py','fcp':'train_adaptive.py','hsp':'train_adaptive.py','cole':'train_cole.py'}
            with tempfile.TemporaryDirectory() as directory:
                pool=Path(directory)/'pool.json';pool.write_text(json.dumps({'ego':{},'partner':{}}))
                for config in ['pilot.json','smoke.json']:
                    for algo,filename in files.items():
                        source=(root/'zsceval/scripts/overcooked/train'/filename).read_text()
                        function=next(n for n in ast.parse(source).body if isinstance(n,ast.FunctionDef) and n.name=='parse_args')
                        ns={'argparse':argparse,'get_overcooked_args':over.get_overcooked_args}
                        exec(compile(ast.Module(body=[function],type_ignores=[]),filename,'exec'),ns)
                        args=ns['parse_args'](command_args(algo,0,load_config(HERE/'configs'/config),pool),modules['zsceval.config'].get_config())
                        self.assertTrue(args.old_dynamics and args.use_recurrent_policy)
                        self.assertFalse(args.use_wandb or args.use_proper_time_limits)
                        self.assertEqual(args.initial_reward_shaping_factor,0)
                        self.assertEqual(args.reward_shaping_factor,0)
                        self.assertEqual(args.use_hsp,algo=='hsp-pop')

    def test_fcp_hsp_and_cole_population_artifacts(self):
        cfg=load_config(HERE/'configs/smoke.json')
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);config=root/'config.json';config.write_text(json.dumps(cfg))
            for algo in ['sp','hsp-pop']:
                run=root/algo/'seed0'
                native=run/'backend_runs/Overcooked/counter_circuit_long/rmappo/example/run1'
                native.mkdir(parents=True)
                (native/'policy_config.pkl').write_bytes(b'fixture-policy-config')
                (run/'status.json').write_text(json.dumps({'status':'completed'}))
                (run/'diagnostics').mkdir()
                entries=[];scores=[]
                for step,score in [(0,0),(1600,20),(3200,40),(6400,80)]:
                    actor=run/('actor_%d.pt' % step);actor.write_bytes(str(step).encode())
                    entries.append({'environment_steps':step,'actors':{'0':actor.name,'1':actor.name}})
                    scores.append({'mode':'sampled','environment_steps':step,'task_reward':score})
                (run/'checkpoint_index.jsonl').write_text(''.join(json.dumps(x)+'\n' for x in entries))
                (run/'diagnostics/episodes.jsonl').write_text(''.join(json.dumps(x)+'\n' for x in scores))
            selected=population.choose_fcp(root/'sp/seed0')
            self.assertEqual([r[1]['environment_steps'] for r in selected],[0,3200,6400])
            for algo in ['fcp','hsp','cole']:
                with patch.object(sys,'argv',['population',algo,'--config',str(config),'--output',str(root)]):
                    population.main()
                pool=json.loads((root/'policy_pool'/(algo+'_train.json')).read_text())
                self.assertTrue(pool[algo+'_adaptive']['train'])
                self.assertEqual(len(pool)-1,{'fcp':3,'hsp':1,'cole':4}[algo])
                for name,partner in pool.items():
                    self.assertTrue((root/'policy_pool'/partner['policy_config_path']).exists())
                    if name!=algo+'_adaptive':
                        self.assertFalse(partner['train'])
                        if algo=='cole':
                            self.assertIn('model_path',partner)
                            self.assertIsNone(partner['model_path'])
                        else:
                            self.assertTrue((root/'policy_pool'/partner['model_path']['actor']).exists())


if __name__=='__main__':
    unittest.main()
