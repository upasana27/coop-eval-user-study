"""Configuration and commands; deliberately importable without Torch."""
import json
import os
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
UPSTREAM = 'https://github.com/sjtu-marl/ZSC-Eval.git'
COMMIT = 'f940869afc42b688332a385892d8dbb57a190f95'
LAYOUT = 'counter_circuit_long'
MODULES = {
    'sp': 'zsceval.scripts.overcooked.train.train_sp',
    'hsp-pop': 'zsceval.scripts.overcooked.train.train_bias_agent',
    'fcp': 'zsceval.scripts.overcooked.train.train_adaptive',
    'hsp': 'zsceval.scripts.overcooked.train.train_adaptive',
    'cole': 'zsceval.scripts.overcooked.train.train_cole',
}
# Event order is asserted against the backend before any training starts.
EVENTS = ['put_onion_on_X','put_dish_on_X','put_soup_on_X',
          'pickup_onion_from_X','pickup_onion_from_O','pickup_dish_from_X',
          'pickup_dish_from_D','pickup_soup_from_X','USEFUL_DISH_PICKUP',
          'SOUP_PICKUP','PLACEMENT_IN_POT','delivery','STAY','MOVEMENT',
          'IDLE_MOVEMENT','IDLE_INTERACT_X','IDLE_INTERACT_EMPTY']


def load_config(path=None):
    return json.loads(Path(path or HERE/'configs/pilot.json').read_text())


def backend_path(path=None):
    return Path(path or os.environ.get('CC_ZSCEVAL_ROOT', ROOT/'third_party/zsc_eval_counter_circuit')).resolve()


def run_path(output, algo, seed):
    return Path(output).resolve()/algo/('seed%d' % seed)


def hidden_weights(profile):
    """Twelve fixed draws from the upstream random3 hidden-utility grid.

    This is a declared small HSP-style pool, not the published HSP population
    selection pipeline (which also uses MEP and behavior-based selection).
    """
    from itertools import product
    grid = list(product([-20,0,10], [-20,0,10], [-20,0], [-.1,0,.1], [.1,1]))
    indices = [0, 9, 19, 29, 38, 48, 58, 68, 77, 87, 97, 107]
    onion, dish, delivery, stay, task = grid[indices[profile % len(indices)]]
    w = [0.] * (len(EVENTS)+1)
    for name,value in [('pickup_onion_from_O',onion),('pickup_dish_from_D',dish),
                       ('USEFUL_DISH_PICKUP',3),('SOUP_PICKUP',5),
                       ('PLACEMENT_IN_POT',3),('delivery',delivery),('STAY',stay)]:
        w[EVENTS.index(name)] = value
    w[-1] = task
    partner = [0.] * len(EVENTS) + [1.]
    return ','.join(map(str,w)), ','.join(map(str,partner))


def command_args(algo, seed, cfg, pool=None):
    if algo not in MODULES:
        raise ValueError(algo)
    train = cfg['training']
    step_count = train['population_steps'] if algo == 'hsp-pop' else train['steps']
    envs = train['rollout_envs']
    batch = train['envs_per_worker']
    if envs <= 0 or batch <= 0 or envs % batch:
        raise ValueError('rollout_envs must be a positive multiple of envs_per_worker')
    if step_count < cfg['horizon'] * envs:
        raise ValueError('Budget is smaller than one complete PPO rollout')
    algorithm = 'cole' if algo == 'cole' else 'adaptive' if algo in ('fcp','hsp') else 'rmappo'
    args = ['--env_name','Overcooked','--algorithm_name',algorithm,
            '--layout_name',LAYOUT,'--overcooked_version','old',
            '--experiment_name','cc_%s_seed%d' % (algo,seed), '--num_agents','2',
            '--seed',str(seed),'--episode_length',str(cfg['horizon']),
            '--num_env_steps',str(step_count),'--n_training_threads','1',
            '--n_rollout_threads',str(envs),'--dummy_batch_size',str(batch),
            '--num_mini_batch','1','--ppo_epoch',str(train['ppo_epochs']),
            '--lr',str(train['lr']),'--critic_lr',str(train['lr']),
            '--entropy_coefs',str(train['entropy_start']),str(train['entropy_end']),
            '--entropy_coef_horizons','0',str(step_count),
            '--initial_reward_shaping_factor','0','--reward_shaping_factor','0',
            '--reward_shaping_horizon','0',
            '--cnn_layers_params','32,3,1,1 64,3,1,1 32,3,1,1',
            '--use_timestep_feature','--use_eval','--eval_stochastic',
            '--n_eval_rollout_threads',str(cfg['evaluation']['online_envs']),
            '--eval_interval',str(cfg['evaluation']['interval_updates']),
            '--save_interval',str(cfg['evaluation']['interval_updates']),
            '--log_interval','1','--use_wandb']
    # --use_wandb is store_false upstream: this explicitly selects local logging.
    # Recurrence is on by default; --use_recurrent_policy would TURN IT OFF.
    # --use_proper_time_limits is intentionally absent: this is a finite-horizon
    # task, so zero return after step 400 must not be replaced by a bootstrap.
    if not train['action_masks']:
        args.append('--use_available_actions')  # also store_false upstream
    if algo == 'hsp-pop':
        w0,w1 = hidden_weights(seed)
        args += ['--share_policy','--random_index','--use_hsp','--w0',w0,'--w1',w1]
    if algo in ('fcp','hsp','cole'):
        if pool is None:
            raise ValueError('A generated population JSON/YAML file is required')
        pop = json.loads(Path(pool).read_text())  # JSON is also valid YAML
        n = len(pop)-1
        if n < 1:
            raise ValueError('Population has no frozen partners')
        args += ['--stage','2','--population_size',str(n),
                 '--population_yaml_path',str(Path(pool).resolve()),
                 '--adaptive_agent_name',algo+'_adaptive',
                 '--eval_episodes',str(cfg['evaluation']['pool_episodes']),
                 '--train_env_batch','1','--eval_env_batch','1']
        # No privileged partner ID; all learned actors see the same observations.
        if algo == 'cole':
            ratio = cfg['cole']['population_play_ratio']
            if envs % (ratio+1):
                raise ValueError('COLE rollout_envs must be divisible by population_play_ratio+1')
            args += ['--algorithm_type','evolution',
                     '--population_play_ratio',str(ratio),
                     '--init_agent_ratio',str(cfg['cole']['init_agent_ratio']),
                     '--generation_interval',str(cfg['cole']['generation_interval']),
                     '--num_generation',str(2*n),
                     '--prioritized_alpha',str(cfg['cole']['prioritized_alpha'])]
    return args


def training_dir(run):
    candidates = list(Path(run).glob('backend_runs/Overcooked/*/*/*/run1'))
    if len(candidates) != 1:
        raise ValueError('Expected one backend run1 directory in %s; found %s' % (run,candidates))
    return candidates[0]
