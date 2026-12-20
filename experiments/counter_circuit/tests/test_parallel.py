"""Exercise GPU isolation, bounded scheduling, and failure propagation on CPU."""
import json
from pathlib import Path
import sys
import tempfile
import unittest

from experiments.counter_circuit.common import HERE, load_config
from experiments.counter_circuit.parallel import environment, run_jobs, stages, worker_command


class ParallelTests(unittest.TestCase):
    def test_seed_and_dependency_plan(self):
        cfg = load_config(HERE / 'configs/eight_gpu.json')
        preparation, final = stages(cfg)
        self.assertEqual(len(preparation), 20)
        self.assertEqual(len(final), 24)
        self.assertEqual({j[2] for j in final}, {'%s_seed%d' % (a, s) for a in ('fcp', 'hsp', 'cole') for s in range(8)})
        for key in ('sp_seeds', 'ego_seeds'):
            bad = dict(cfg, **{key: [0, 0]})
            with self.assertRaises(ValueError):
                stages(bad)

    def test_gpu_visibility_and_worker_index(self):
        env = environment('7', 1)
        self.assertEqual(env['CUDA_VISIBLE_DEVICES'], '7')
        self.assertEqual(env['OMP_NUM_THREADS'], '1')
        command = worker_command(('ego', 9, 'hsp_seed1'), Path('/config.json'), Path('/output'))
        self.assertEqual(command[command.index('--index') + 1], '9')
        self.assertIn('ego', command)

    def test_concurrent_processes_never_share_a_gpu_slot(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            # Exclusive slot files fail immediately if two live workers share
            # the same visible GPU. Ready files require both slots to overlap.
            script = (
                'import os,sys,time;from pathlib import Path;'
                'r=Path(sys.argv[1]);g=os.environ["CUDA_VISIBLE_DEVICES"];'
                'lock=r/("slot_"+g);f=lock.open("x");'
                '(r/("ready_"+g)).write_text("ready");'
                'deadline=time.monotonic()+5;'
                '\nwhile len(list(r.glob("ready_*")))<2 and time.monotonic()<deadline:time.sleep(.01)'
                '\nassert len(list(r.glob("ready_*")))==2;'
                'time.sleep(.03);f.close();lock.unlink();'
                '(r/("done_"+sys.argv[2])).write_text(g)'
            )

            def command(job, config, output):
                return [sys.executable, '-c', script, str(root), job[2]]

            jobs = [('sp', i, 'job%d' % i) for i in range(6)]
            run_jobs(jobs, ['2', '7'], root / 'config', root, root / 'logs', command_factory=command)
            self.assertEqual(len(list(root.glob('done_*'))), 6)
            self.assertEqual({p.read_text() for p in root.glob('done_*')}, {'2', '7'})
            events = [json.loads(line) for line in (root / 'logs/events.jsonl').read_text().splitlines()]
            self.assertEqual(sum(row['status'] == 'completed' for row in events), 6)

    def test_failure_prevents_later_jobs_and_terminates_other_worker(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)

            def command(job, config, output):
                if job[1] == 0:
                    return [sys.executable, '-c', 'raise SystemExit(3)']
                return [sys.executable, '-c', 'import time;time.sleep(30)']

            jobs = [('sp', i, 'job%d' % i) for i in range(4)]
            with self.assertRaisesRegex(RuntimeError, 'job0 failed'):
                run_jobs(jobs, ['0', '1'], root / 'config', root, root / 'logs', command_factory=command)
            events = [json.loads(line) for line in (root / 'logs/events.jsonl').read_text().splitlines()]
            self.assertEqual({row['job'] for row in events if row['status'] == 'started'}, {'job0', 'job1'})
            self.assertTrue(any(row['job'] == 'job1' and row['status'] == 'cancelled' for row in events))


if __name__ == '__main__':
    unittest.main()
