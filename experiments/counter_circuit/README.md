# Task-reward training on elongated Counter Circuit

This experiment lives on the **coop-training** branch of **coop-eval-user-study** and uses a separate, pinned ZSC-Eval backend. It tests SP, FCP, an HSP-style population baseline, and COLE on **one** 16 × 5 Counter Circuit layout. The first question is whether successful task-only training settles on individual production despite a better interdependent reference strategy. No interdependence bonus is used in the final learner's environment reward.

## Quick start on the lab server

Run these commands from the coop-eval-user-study repository root, on Linux. Use a separate environment from the legacy user-study code. The CUDA 11.8 environment needs a compatible NVIDIA driver; the native tests do not need a GPU.

```bash
conda env create -f experiments/counter_circuit/environment.yml
conda activate coop-cc
python -m pip install -r experiments/counter_circuit/requirements.txt
python -m experiments.counter_circuit.bootstrap
python -m experiments.counter_circuit.preflight
python -m unittest discover -s experiments/counter_circuit/tests -v
```

`bootstrap` fetches ZSC-Eval commit `f940869afc42b688332a385892d8dbb57a190f95` into `third_party/zsc_eval_counter_circuit`, copies the layout, and registers it as an old-dynamics layout. It refuses another backend commit or unrelated tracked modifications. It does not install or change the legacy user-study packages. Do not run the root `pip install -e .` in this environment. Importing the backend is handled by the experiment entry points. To use a different checkout location, export `CC_ZSCEVAL_ROOT=/absolute/path` before bootstrap and all subsequent commands.

The preflight builds the native planner cache once, checks the 16 × 5 geometry and observation construction, and checks that annealing leaves reward shaping at zero. The first planner build may take time.

**Run the short end-to-end smoke suite before long jobs:**

```bash
python -m experiments.counter_circuit.suite all \
  --config experiments/counter_circuit/configs/smoke.json \
  --output outputs/counter_circuit_smoke
python -m experiments.counter_circuit.smoke_check \
  --output outputs/counter_circuit_smoke
```

This trains one tiny run of every stage, builds all three populations, evaluates saved actors, and checks that actors changed and contain finite parameters. It does not test convergence. Existing incomplete or incompatible outputs are never silently overwritten; inspect them and choose a fresh output root for a retry.

## Run the pilot

Inspect the requested compute budget first:

```bash
python -m experiments.counter_circuit.suite all --plan
```

The default pilot uses four seeds per final method, 20 million environment steps per SP/ego run, and 12 HSP utility profiles with 10 million steps each: **440 million requested training environment steps in total**, plus evaluations. Requested budgets are rounded down to complete PPO rollout batches. This is a configurable pilot, not a tuned reproduction of the original ZSC-Eval benchmark. Start with the smoke suite and a single SP seed if server time is limited.

For a sequential run on one allocated GPU:

```bash
python -m experiments.counter_circuit.suite all \
  --output outputs/counter_circuit
```

For a Slurm cluster, activate `coop-cc` and bootstrap/preflight on a suitable node first. Then inspect the submission commands:

```bash
python -m experiments.counter_circuit.submit_slurm --dry-run
python -m experiments.counter_circuit.submit_slurm
# Add --partition YOUR_PARTITION and --account YOUR_ACCOUNT if needed.
```

The scheduler submits SP and HSP population arrays, a dependent pool-building job, and a dependent array for FCP/HSP/COLE egos. Each training job requests one GPU, 8 CPU cores, 32 GB RAM, and 24 hours by default; adapt `--time` and the submission script to your cluster. The activated Python interpreter and environment are inherited. The pool-building job requests no GPU. Failed dependencies prevent downstream launches. Array tasks use the seed lists in the same configuration file.

To customize budgets or seed counts, copy `configs/pilot.json` and pass `--config YOUR_CONFIG.json` consistently to every command. Training checkpoints include actors and critics but **not a complete optimizer/environment state for resuming interrupted training**. Completed stages can be reused by rerunning the suite; interrupted training requires inspection and a fresh run directory.

For a single initial SP experiment:

```bash
python -m experiments.counter_circuit.launch sp --seed 0
python -m experiments.counter_circuit.evaluate outputs/counter_circuit/sp/seed0
python -m experiments.counter_circuit.analyze
```

## Methods and reward scope

| Method | Partner preparation | Final learner's environment reward |
| --- | --- | --- |
| SP | Jointly train a shared recurrent MAPPO policy from scratch | Native team task reward only |
| FCP | Freeze initial, approximately half-best-score, and best-evaluated SP checkpoints from each of 4 seeds: 12 partners | Native team task reward only |
| HSP-style | Learn 12 partners with fixed hidden-utility draws from ZSC-Eval's Counter Circuit reward grid; use each biased actor's final checkpoint | Native team task reward only |
| COLE | Start with random policy slots and use the native COLE generation, selection, and replacement loop | Native team task reward only |

SP and FCP are task-only throughout. **HSP population construction is deliberately not task-only**: it uses hand-specified reward preferences to learn diverse partners. Those partners are learned policies, not scripted cooperative players. This small HSP-style baseline does not implement the published full HSP pool pipeline, which also involves MEP augmentation and behavior-based selection. Label it accordingly in any reported results. It is a comparison against an existing diversity mechanism, not evidence that pure task reward discovered cooperation. The hidden utility vectors are explicit in `common.hidden_weights` and each run manifest.

For FCP, “best” means highest sampled team return among the evaluated saved checkpoints, breaking ties toward the later checkpoint. “Middle” is the distinct checkpoint closest to half that return. If all scores are zero or the levels do not separate, these are **not demonstrated skill levels**; the recorded source scores expose this degeneracy. Do not interpret an all-zero population as independent task completion.

All methods reuse ZSC-Eval's native training entry points, PPO implementation, observations, action masks, and transition dynamics. The final learner has no privileged partner ID. Policies are recurrent, use the explicit timestep feature, and train for a finite 400-step horizon. PPO's ordinary entropy regularizer is retained with a declared coefficient schedule; “task-only” describes the environment reward, not absence of PPO regularization.

The hooks enforce both `initial_reward_shaping_factor=0` and `reward_shaping_factor=0`, including after annealing, and compare each returned learner reward with the native team sparse reward at every transition. A delivery worth 20 is a team score of 20, even though both learners receive it. HSP's stage-one hidden utility is the sole declared exception. Logging and metrics never feed back into rewards.

Compatibility details are explicit: upstream `--use_recurrent_policy` and `--use_wandb` are **store_false** flags, so enabling recurrence means omitting the former, while disabling cloud logging means passing the latter. COLE's population-play count is converted from the upstream float parser to an integer because its native code uses the value in slices and ranges. No original metric/detector files are modified.

## What the diagnostics measure

Every run stores its configuration, backend and experiment commits, working tree status, package versions, GPU information, logs, initial checkpoint, periodic actor/critic checkpoints, and final checkpoint. Native training and evaluation statistics are copied to JSONL without changing the loops. FCP/HSP native online evaluations are against their training populations; COLE's online evaluation follows its evolving pool.

After training, `evaluate` loads up to 12 saved checkpoints and tests the learned policy **against itself** with greedy actions and with 20 sampled episodes, at fixed standard starting positions. HSP population diagnostics use the two original training actors instead. Evaluation is a separate process and cannot consume training RNG state. Full state/action/event trajectories are retained for the first two episodes per action-selection mode at each evaluated checkpoint.

The physical-lineage diagnostics track successful object pickups, placements, pot additions, plating, and deliveries. They include same-step transfers, ignore failed interactions with full pots, and need no future array indexing. They record:

- Task reward, soups delivered, and ingredients/deliveries by each agent.
- Successful counter handoffs and handoffs whose object lineage reaches a delivered soup.
- Soups produced by one contributor versus multiple contributors, including cooperation through a common pot or dish rather than a counter handoff.

**These are audit diagnostics, not a replacement implementation of the paper's constructive-interdependence metric.** Lineage establishes successful participation; it does not establish efficiency or exclude unnecessary handoff loops. Saved trajectories support running a corrected original detector later. The existing paper detector is not used to classify these new results while its reported bugs remain unresolved.

After runs finish:

```bash
python -m experiments.counter_circuit.analyze --output outputs/counter_circuit
```

This writes `checkpoint_summary.csv` and a learning/behavior figure. It separates zero-delivery episodes from successful individual production. No test automatically declares that a learner is “stuck” or at an equilibrium. Look for a persistent reward plateau, successful individual production across checkpoints/seeds, low interdependence confirmed by trajectory inspection, and a demonstrably better interdependent policy under comparable evaluation. Low return alone is insufficient. Self-play and performance against a fixed or evolving partner population answer different questions and should be reported separately.

The previous scripted pilot on this layout obtained CC=150, II=120, CI=40, IC=60 mean team reward over 400 steps. Those scripts used a shared navigation planner; these learned agents do not. The scripted values are attainable reference points under that controller, not proven optima or targets that learned policies must match. The larger layout has not been shown to create a deeper dip than the original layout by a controlled comparison.

## Validation status

Preparation checks in this session passed: Python syntax (including Python 3.9 grammar), all ten algorithm/config combinations against native argument parsers, and six native MDP/provenance tests. The latter replay all 1,600 saved reference transitions, verify full state-sequence hashes and rewards, exercise a same-step handoff, a repeated failed full-pot interaction, and a last-step third onion, and test the reward contract at a nonzero delivery. Pool generation and scheduler dependencies have separate fixture checks.

**No PPO/GPU training or conda environment solve was run in the preparation environment.** The server preflight and end-to-end smoke suite are supplied for that validation. Native tests passing do not establish that training converges, that a policy is independent, or that any original paper result has been reproduced.
