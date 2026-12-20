"""Run independent seeds on explicitly selected GPUs on one Linux machine."""
import argparse
from collections import deque
from datetime import datetime, timezone
import fcntl
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

from .common import HERE, ROOT, load_config

PREFIX = 'experiments.counter_circuit.'


def stages(cfg):
    for key in ('sp_seeds', 'ego_seeds'):
        seeds = cfg[key]
        if not seeds or len(set(seeds)) != len(seeds) or any(type(s) is not int or s < 0 for s in seeds):
            raise ValueError('%s must contain unique nonnegative integer seeds' % key)
    if type(cfg['hsp_profiles']) is not int or cfg['hsp_profiles'] < 1:
        raise ValueError('hsp_profiles must be positive')
    preparation = [('sp', i, 'sp_seed%d' % seed) for i, seed in enumerate(cfg['sp_seeds'])]
    preparation += [('hsp-pop', i, 'hsp_profile%d' % i) for i in range(cfg['hsp_profiles'])]
    final = [('ego', a * len(cfg['ego_seeds']) + i, '%s_seed%d' % (algo, seed))
             for a, algo in enumerate(('fcp', 'hsp', 'cole')) for i, seed in enumerate(cfg['ego_seeds'])]
    return preparation, final


def environment(gpu, threads):
    env = os.environ.copy()
    env['CUDA_VISIBLE_DEVICES'] = str(gpu)
    env['CUDA_DEVICE_ORDER'] = 'PCI_BUS_ID'
    for key in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
        env[key] = str(threads)
    env['PYTHONUNBUFFERED'] = '1'
    env.setdefault('SDL_VIDEODRIVER', 'dummy')
    env.setdefault('MPLBACKEND', 'Agg')
    return env


def worker_command(job, config, output):
    phase, index, _ = job
    return [sys.executable, '-m', PREFIX + 'suite', phase, '--index', str(index),
            '--config', str(config), '--output', str(output)]


def terminate(process):
    if process.poll() is not None:
        return
    try:
        os.killpg(process.pid, signal.SIGTERM)
    except ProcessLookupError:
        return
    try:
        process.wait(timeout=5)
    except subprocess.TimeoutExpired:
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        process.wait()


def run_jobs(jobs, gpus, config, output, logs, threads=1, command_factory=worker_command):
    """Keep at most one worker on each GPU; abort dependent work on failure."""
    pending, free, active = deque(jobs), deque(gpus), {}
    logs.mkdir(parents=True, exist_ok=False)
    events = logs / 'events.jsonl'

    def event(row):
        with events.open('a') as stream:
            stream.write(json.dumps(dict(time=time.time(), **row)) + '\n')

    try:
        while pending or active:
            while pending and free:
                job, gpu = pending.popleft(), free.popleft()
                command = command_factory(job, config, output)
                log_path = logs / (job[2] + '.log')
                stream = log_path.open('x')
                try:
                    process = subprocess.Popen(command, cwd=ROOT, env=environment(gpu, threads),
                                               stdout=stream, stderr=subprocess.STDOUT, start_new_session=True)
                except BaseException:
                    stream.close()
                    raise
                active[process.pid] = (process, gpu, job, stream)
                event(dict(status='started', job=job[2], gpu=str(gpu), pid=process.pid,
                           command=command, log=str(log_path)))
                print('START GPU %s: %s -> %s' % (gpu, job[2], log_path), flush=True)
            for pid, (process, gpu, job, stream) in list(active.items()):
                code = process.poll()
                if code is None:
                    continue
                stream.close()
                del active[pid]
                event(dict(status='completed' if code == 0 else 'failed', job=job[2], gpu=str(gpu), returncode=code))
                if code:
                    raise RuntimeError('%s failed (exit %s); inspect %s' % (job[2], code, logs / (job[2] + '.log')))
                print('DONE  GPU %s: %s' % (gpu, job[2]), flush=True)
                free.append(gpu)
            if active:
                time.sleep(0.2)
    finally:
        for process, gpu, job, stream in active.values():
            terminate(process)
            stream.close()
            event(dict(status='cancelled', job=job[2], gpu=str(gpu), returncode=process.returncode))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--gpus', nargs='+', required=True, help='CUDA device selectors, e.g. 0 1 2 3 4 5 6 7')
    parser.add_argument('--config', type=Path, default=HERE / 'configs/eight_gpu.json')
    parser.add_argument('--output', type=Path, default=ROOT / 'outputs/counter_circuit_8gpu')
    parser.add_argument('--cpu-threads', type=int, default=1, help='BLAS/OpenMP threads per worker; rollout processes are additional')
    parser.add_argument('--dry-run', action='store_true')
    args = parser.parse_args()
    if len(set(args.gpus)) != len(args.gpus) or any(not gpu or ',' in gpu for gpu in args.gpus):
        parser.error('Supply distinct, single CUDA selectors')
    if args.cpu_threads < 1:
        parser.error('--cpu-threads must be positive')
    config, output = args.config.resolve(), args.output.resolve()
    cfg = load_config(config)
    preparation, final = stages(cfg)
    plan = dict(gpus=args.gpus, maximum_concurrent_jobs=len(args.gpus),
                preparation_jobs=[job[2] for job in preparation], final_jobs=[job[2] for job in final],
                total_requested_training_environment_steps=(len(cfg['sp_seeds']) + 3 * len(cfg['ego_seeds'])) * cfg['training']['steps']
                + cfg['hsp_profiles'] * cfg['training']['population_steps'], config=str(config), output=str(output))
    print(json.dumps(plan, indent=2), flush=True)
    if args.dry_run:
        return
    def interrupted(signum, frame):
        raise KeyboardInterrupt('Received signal %s' % signum)
    signal.signal(signal.SIGTERM, interrupted)
    output.mkdir(parents=True, exist_ok=True)
    with (output / '.parallel.lock').open('a') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError('Another parallel launcher is already using %s' % output)
        # Fail before scheduling if any selected GPU is unavailable. Each worker
        # sees its assigned physical device as cuda:0 in the upstream code.
        probe = ('import torch; assert torch.cuda.is_available(), "CUDA unavailable"; '
                 'assert torch.cuda.device_count()==1, "Expected one visible GPU"; '
                 'x=torch.zeros(1,device="cuda:0"); print(torch.cuda.get_device_name(0))')
        for gpu in args.gpus:
            subprocess.run([sys.executable, '-c', probe], env=environment(gpu, args.cpu_threads), check=True)
        stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S.%fZ')
        logs = output / 'parallel_logs' / stamp
        logs.mkdir(parents=True)
        (logs / 'launch.json').write_text(json.dumps(dict(plan, configuration=cfg), indent=2))
        state = logs / 'status.json'
        state.write_text(json.dumps(dict(status='running')))
        try:
            run_jobs(preparation, args.gpus, config, output, logs / 'preparation', args.cpu_threads)
            cpu_env = environment('', args.cpu_threads)
            command = [sys.executable, '-m', PREFIX + 'suite', 'pools', '--config', str(config), '--output', str(output)]
            with (logs / 'pools.log').open('x') as stream:
                subprocess.run(command, cwd=ROOT, env=cpu_env, stdout=stream, stderr=subprocess.STDOUT, check=True)
            run_jobs(final, args.gpus, config, output, logs / 'final', args.cpu_threads)
            subprocess.run([sys.executable, '-m', PREFIX + 'analyze', '--output', str(output)],
                           cwd=ROOT, env=cpu_env, check=True)
        except BaseException as error:
            state.write_text(json.dumps(dict(status='failed', error=repr(error))))
            raise
        state.write_text(json.dumps(dict(status='completed')))
        print('All stages completed. Logs: %s' % logs, flush=True)


if __name__ == '__main__':
    main()
