# Interdependencies in Human-agent teams
This repository is the official implementation of Who is Helping Whom? Analyzing Inter-dependencies to Evaluate Cooperation in Human-AI Teaming. This is forked from https://github.com/liyang619/COLE-Platform.git.

## Requirements

Install [PantheonRL](https://github.com/Stanford-ILIAD/PantheonRL) in this repo
 ```shell
    conda create -n overcooked-vis python=3.7
    conda activate overcooked-vis
    pip install -r requirements.txt
    pip install -e .
```

Install mpi4py

```shell
conda install mpi4py
```

Install PyTorch (based on your CUDA version): https://pytorch.org/
(You don't actually need the GPU version to run the game)


Install human_aware_rl and its dependencies: overcooked_ai, baselines & stable_baselines
 ```shell
    cd overcookedgym/human_aware_rl
    pip install -e .
    cd overcooked_ai
    pip install -e .
    cd ..
    cd stable-baselines
    pip install -e .
    cd ..
    cd baselines
    pip install -e .
```


## How to load models for user study

You can get pretrained trained models [here](). For conducting the user study, folder named models has to be put at /overcookedgym/overcooked-flask/ and data has to be put at /overcookedgym/overcooked-flask/. 

**Note:** The layout names in code and google drive are not aligned with the layout names in the paper. Here is the mapping:

```code
PYTHON_LAYOUT_NAME_TO_ENV_NAME = {
    "unident_s": "Asymmetric Advantages",
    "simple": "Cramped Room",
    "random1": "Coordination Ring",
    "random0": "Forced Coordination",
    "random3": "Counter Circuit"
}
```

In addition, you can load your own models if they are trained using the [Human-Aware-RL](https://github.com/HumanCompatibleAI/human_aware_rl/tree/neurips2019) framework. 
Agents are loaded using the `get_agent_from_saved_model()` method, which loads tensorflow predictor models (`.pb` files), so you should save your agents in this style if you wish to load them into our framework. You can reference to the `save` method in `human_aware_rl/pbt/pbt.py` for saving agents that can be loaded.

To load your own models, you need to put them in the `./models` folder in a named folder (the folder names need to be the same for all layouts), and the models would be loaded upon starting the server. For example. If your algo is named `ABC`, then the folder structure should look like this:
```
-- models
  | --  simple
       | -- SP        <---- Baseline 1 
       | -- PBT       <---- Baseline 2
          ...
       | -- ABC       <---- Your Algorithm
  | --  unident_s
       | -- SP        <---- Baseline 1 
       | -- PBT       <---- Baseline 2
          ...
       | -- ABC       <---- Your Algorithm
  | --  random1
       | -- SP        <---- Baseline 1 
       | -- PBT       <---- Baseline 2
          ...
       | -- ABC       <---- Your Algorithm
  ...
```
## How to run user study

```shell
python overcookedgym/overcooked-flask/app.py --trajs_savepath ./trajs --ckpts ./models
```

- `--ckpts`: Folder containing all the AI models to be loaded. Default is `./models`.
- `--port`: The port where you run the server process.
- `--trajs_savepath`: Optional trajectory save path, default is `./trajs`.
- `--questionnaire_savepath`: Optional questionnaire save path, default is `./questionnaire`.
- `--ip`: Default is LOCALHOST, we **recommend you replace it with your public network IP**, because of a known bug of Flask that may cause extreme lag when playing the game. The same applies when debugging, you should visit your machine's IP in your browser instead of LOCALHOST.
---
## How to analyse trajectories

The trajectories from the user study are collected in `/overcookedgym/overcooked-flask/models` in JSON format.  To prepare these for analysis using the proposed metrics, we have to convert them to pickle (`.pkl`) format using the script:  
`overcookedgym/overcooked-flask/analysis/trail_to_pkl.py`.
### **Purpose**

- **Input:** JSON trajectory files generated from human gameplay (found in `/overcookedgym/overcooked-flask/models`).
- **Output:** Corresponding pickle (`.pkl`) files, stored in the same location as their original JSON files.
- **Use case:** The `.pkl` format is required for subsequent analysis scripts that evaluate performance using custom metrics.
### **Command-Line Arguments**
- `directory` (required):  
  **Type:** `str`  
  The path to the directory containing the JSON trajectory files (all subdirectories are processed). (e.g, '/user_study/' )

#### Example usage:
```bash
python trail_to_pkl.py /overcookedgym/overcooked-flask/data/user_study/
```
---

After converting trajectories to `.pkl` format, the next step is to use the mapping code to obtain a grounded, symbolic (PDDL-style) trajectory. This is done using:

`overcookedgym/overcooked-flask/analysis/rl_to_pddl.py`

### **Purpose:**  
- Converts low-level trajectory pickle files into a sequence of symbolic grid states and action logs.
- Each action log contains symbolic actions, preconditions, and effects suitable for PDDL-based planning and analysis.
- Outputs a new `.pkl` file containing snapshots and logs for further symbolic or logic-based analysis.

### **Required arguments:**  
- `--layout_name`: Name of the Overcooked layout (`counter_circuit`, `cramped_room`, or `forced_coordination`).
- `--input_directory`: Directory containing `.pkl` trajectory files (from previous conversion).
- `--output_directory`: Directory to save symbolic `.pkl` files.
- `--single`: (optional) If set, processes only a single hardcoded file for debugging.

#### **Example usage:**  
```bash
python rl_to_pddl.py --input_directory 'user_study/fcp/forced_coordination/' \
 --output_directory 'user_study/fcp/forced_coordination/' \
 --layout_name 'forced_coordination'
```

This command processes all `.pkl` files in the input directory and saves the symbolic results in the output directory. Each output file contains:
- `"snapshots"`: symbolic grid states per timestep
- `"action_logs"`: symbolic actions with preconditions and effects per timestep

---
A domain-agnostic analysis module for detecting and categorizing interdependent interactions between agents in multi-agent environments.
Given a sequence of environment states ("snapshots") and corresponding action logs (as PDDL traces, generated by the mapping module), `overcookedgym/overcooked-flask/analysis/detect_int_user.py`) provides a framework for identifying and classifying interdependencies.

### **Purpose**

- **Detection:** Dynamically tracks the effects of each agent's actions across timesteps, maintaining effect lists for each agent.
- **Interdependence Identification:** At each timestep, the algorithm checks whether the preconditions for one agent’s action are satisfied by the effects of the other agent’s prior actions—thereby detecting interdependent events.
- **Categorization:** Each detected interdependence is classified as one of:
  - **Constructive:** The object or state transferred leads to progress toward the task goal.
  - **Looping:** The same object is repeatedly exchanged between agents without any change in state.
  - **Irrelevant:** The object or interaction does not contribute to the goal.
  - **Non-constructive:** The interdependence does not aid in achieving the goal or is redundant.
- **Domain-Agnostic:** By relying on a consistent PDDL-style symbolic schema, the module can be readily applied to different domains (as long as the environment logs are mapped accordingly).

### **Required arguments**

- `--directory`: Path to the directory containing processed symbolic `.pkl` trajectory files (output of the mapping module).
- `--is_forced` (optional, bool): If set, enables special handling for forced coordination layouts (affects output CSV structure).

#### **Example usage**
```bash
python detect_int_user.py --directory user_study/fcp/counter_circuit/
```

#### **Output**

- For each trajectory file, outputs CSV files (`obj_results.csv`, `traj_obj_results.csv`, etc.) with counts and lists of each type of interdependence detected and the action distribution for each agent, enabling quantitative and qualitative analysis.
---

## Results

### ZSC Agent paired with Cooperative Partner

| Agent | Task Reward | Int<sub>cons</sub> | Int<sub>non-cons</sub> | %P<sub>tot-sub</sub><sup>trig</sup> | %P<sub>trig</sub><sup>not-trig-acc</sup> |
|-------|-------------|-------------------|-----------------------|-------------------------------------|------------------------------------------|
| COLE  | 36          | 0.6               | 1.2                   | 38.5                                | 88.88                                    |
| MEP   | 43.33       | 1.834             | 1.667                 | 41.28                               | 75.55                                    |
| HSP   | 0           | 0                 | 0.5                   | 28.57                               | 100.0                                    |
| FCP   | 0           | 0                 | 0.167                 | 21.79                               | 100.0                                    |

**Table:** ZSC Agents paired with a scripted coordination policy.

- %P<sub>tot-sub</sub><sup>trig</sup>: Interdependencies triggered by the scripted agents  
- %P<sub>trig</sub><sup>not-trig-acc</sup>: Triggered interdependencies not accepted by the ZSC agents  
- Task and teaming scores are averaged across 20 runs with the scripted agent.

---

### Task vs Teaming Performance of ZSC Agents paired with Human Teammates

We evaluate human–AI teams in Counter Circuit (Non-RC) and Forced Coordination (RC). Task reward, constructive interdependence and non-constructive interdependence are recomputed using the updated detector. Non-constructive interdependence is the sum of looping and non-goal-reaching dependencies.

#### Counter Circuit (Non-RC)

| Agent | Episodes | Task Reward | Int<sub>cons</sub> | Int<sub>non-cons</sub> | Int<sub>cons</sub><sup>coop</sup> |
| --- | --- | --- | --- | --- | --- |
| COLE | 19 | 86.32 | 5.05 | 2.00 | 12.95 |
| MEP | 23 | 53.04 | 2.35 | 1.91 | 7.96 |
| HSP | 20 | 51.00 | 4.15 | 2.15 | 7.65 |
| FCP | 27 | 27.41 | 1.74 | 1.00 | 4.11 |

We observe that similar task rewards can accompany different levels of constructive interdependence. MEP and HSP achieve task rewards of 53.04 and 51.00, respectively, but differ in constructive interdependence (2.35 vs. 4.15). COLE achieves the highest task reward of 86.32, while its constructive interdependence is 5.05, compared with 12.95 under the passing-policy reference. These results highlight that task performance alone does not fully characterize the interdependent behavior arising in human–AI teams.

#### Forced Coordination (RC)

| Agent | Episodes | Task Reward | Int<sub>cons</sub> | Int<sub>non-cons</sub> |
| --- | --- | --- | --- | --- |
| COLE | 18 | 62.22 | 12.44 | 2.56 |
| MEP | 22 | 53.64 | 10.68 | 2.68 |
| HSP | 20 | 60.00 | 12.00 | 3.20 |
| FCP | 24 | 39.17 | 7.83 | 3.29 |

In Forced Coordination, higher average task rewards are accompanied by higher constructive interdependence. COLE achieves a task reward of 62.22 with constructive interdependence of 12.44, followed by HSP with task reward 60 and constructive interdependence 12. MEP and FCP achieve task rewards of 53.64 and 39.17, accompanied by constructive interdependence of 10.68 and 7.83.

| Agent | %H-sub<sub>tot-sub</sub><sup>trig</sup> (Non-RC) | %H-sub<sub>tot-sub</sub><sup>trig</sup> (RC) | %H-sub<sub>trig</sub><sup>not trig-acc</sup> (Non-RC) | %H-sub<sub>trig</sub><sup>not trig-acc</sup> (RC) |
|-------|----------------------------------|-------------------------------|---------------------------------------------|------------------------------------|
| COLE  | 60.28                            | 45.28                        | 70.05                                       | 38.34                             |
| MEP   | 66.82                            | 43.57                        | 82.39                                       | 39.82                             |
| HSP   | 52.22                            | 42.92                        | 80.85                                       | 40.58                             |
| FCP   | 48.30                            | 43.62                        | 98.41                                       | 36.84                             |

**Table:** Analysis of triggered vs accepted interdependencies for the human player.

- %H-sub<sub>tot-sub</sub><sup>trig</sup>: Interdependencies triggered by the human partner  
- %H-sub<sub>trig</sub><sup>not trig-acc</sup>: Triggered interdependencies not accepted by the ZSC agents

---


### Task vs Teaming Performance of Best-Performing Human–AI Teams

For each algorithm and layout, we select all episodes tied for the highest task reward and average their interdependence counts. The number of tied episodes is shown in each row.

#### Counter Circuit (Non-RC)

| Agent | Episodes | Task Reward | Int<sub>cons</sub> | Int<sub>non-cons</sub> | Int<sub>cons</sub><sup>coop</sup> |
| --- | --- | --- | --- | --- | --- |
| COLE | 2 | 120.00 | 7.50 | 3.00 | 18.00 |
| MEP | 3 | 80.00 | 3.67 | 1.33 | 12.00 |
| HSP | 3 | 80.00 | 7.67 | 2.33 | 12.00 |
| FCP | 4 | 60.00 | 3.25 | 1.00 | 9.00 |

Among the highest-scoring human–AI teams, MEP and HSP both achieve task reward 80, but differ substantially in constructive interdependence (3.67 vs. 7.67). COLE achieves task reward 120 with constructive interdependence 7.50, compared with the passing-policy reference of 18. Thus, even among the highest-task-reward episodes, task performance alone does not identify the degree of interdependence between teammates.

#### Forced Coordination (RC)

| Agent | Episodes | Task Reward | Int<sub>cons</sub> | Int<sub>non-cons</sub> |
| --- | --- | --- | --- | --- |
| COLE | 2 | 100.00 | 20.00 | 2.50 |
| MEP | 1 | 120.00 | 24.00 | 1.00 |
| HSP | 1 | 120.00 | 24.00 | 1.00 |
| FCP | 3 | 100.00 | 20.00 | 3.00 |

The best-performing MEP and HSP teams each achieve task reward 120 with constructive interdependence 24. COLE and FCP each achieve task reward 100 with constructive interdependence 20. These RC results show alignment between task performance and constructive interdependence in the highest-scoring episodes.

| Agent | %H-sub<sub>tot-sub</sub><sup>trig</sup> RC | %H-sub<sub>tot-sub</sub><sup>trig</sup> Non-RC | %H-sub<sub>trig</sub><sup>not trig-acc</sup> RC | %H-sub<sub>trig</sub><sup>not trig-acc</sup> Non-RC |
|-------|-------------------------------------------|-----------------------------------------------|---------------------------------------------------|-----------------------------------------------------|
| COLE  | 40.58                                     | 35.89                                         | 11.76                                             | 5.01                                                |
| MEP   | 59.10                                     | 46.57                                         | 82.39                                             | 0.20                                                |
| HSP   | 28.67                                     | 49.27                                         | 33.34                                             | 20.58                                               |
| FCP   | 44.62                                     | 48.68                                         | 80.17                                             | 18.92                                               |

**Table:** Analysis of triggered vs accepted interdependencies for the best ZSC Agent–human team.

- %H-sub<sub>tot-sub</sub><sup>trig</sup>: Interdependencies triggered by the human partner  
- %H-sub<sub>trig</sub><sup>not trig-acc</sup>: Triggered interdependencies not accepted by the ZSC agents 



### Additional Agent–Agent Evaluations in Counter Circuit (Non-RC)

We evaluate released SP, FCP, HSP and COLE checkpoints in the original Counter Circuit layout (`random3`) with a 400-step episode horizon. FCP and HSP use populations 12, 24 and 36; COLE uses populations 25, 50 and 75. Five checkpoint IDs are evaluated per configuration.

#### Calculating the Passing-Policy Reference

We compare observed constructive interdependence with the interdependence associated with the specified passing strategy at the same task reward. In this strategy, one agent supplies onions through the middle counter, while its teammate receives the onions, cooks the soup and delivers it. Each delivered soup involves three constructive onion handoffs and earns 20 task-reward points.

```text
Delivered soups = Task Reward / 20
Passing-policy reference = 3 × Delivered soups = 0.15 × Task Reward
```

For example, task reward 200 corresponds to ten delivered soups and a passing-policy reference of 30 constructive interdependencies. The same calculation applies to average task rewards.

#### Self-Play: Averages across All Checkpoints

| Agent | Checkpoint IDs | Task Reward | Int<sub>cons</sub> | Int<sub>non-cons</sub> | Int<sub>cons</sub><sup>coop</sup> |
| --- | --- | --- | --- | --- | --- |
| SP | SP: 1–5 | 186.40 | 20.30 | 4.82 | 27.96 |
| FCP | FCP-12/24/36: 1–5 each | 147.80 | 10.44 | 1.76 | 22.17 |
| HSP | HSP-12/24/36: 1–5 each | 124.27 | 13.71 | 3.14 | 18.64 |
| COLE | COLE-25/50/75: 1–5 each | 229.67 | 23.21 | 6.50 | 34.45 |

We observe that higher task reward does not necessarily correspond to higher constructive interdependence. FCP achieves a task reward of 147.80, exceeding HSP's 124.27, but exhibits lower constructive interdependence (10.44 vs. 13.71). COLE achieves the highest average task reward of 229.67, while its constructive interdependence of 23.21 remains below the passing-policy reference of 34.45. These comparisons reveal differences between task performance and the interdependence exhibited by the team.

#### Self-Play: Higher- and Lower-Interdependence Checkpoints

Checkpoints are ranked by mean constructive interdependence within each algorithm across its tested populations. Higher and lower groups use the top/bottom ceil(n/3), retaining boundary ties. A tie spanning both cutoffs is placed in the middle. All checkpoints are scored before grouping and are included in the preceding table.

| Agent | Group | Checkpoint IDs | Checkpoints | Task Reward | Int<sub>cons</sub> | Int<sub>non-cons</sub> | Int<sub>cons</sub><sup>coop</sup> |
| --- | --- | --- | --- | --- | --- | --- | --- |
| SP | Higher | SP: 5 | 1 | 194.00 | 29.10 | 10.55 | 29.10 |
| SP | Lower | SP: 2 | 1 | 198.00 | 15.40 | 4.45 | 29.70 |
| FCP | Higher | FCP-12: 5; FCP-24: 4, 5; FCP-36: 2, 5 | 5 | 142.00 | 12.42 | 2.34 | 21.30 |
| FCP | Lower | FCP-12: 1, 4; FCP-24: 2; FCP-36: 1, 4 | 5 | 144.20 | 8.64 | 1.51 | 21.63 |
| HSP | Higher | HSP-12: 1, 2; HSP-24: 3; HSP-36: 4, 5 | 5 | 133.00 | 16.15 | 3.72 | 19.95 |
| HSP | Lower | HSP-12: 3, 5; HSP-24: 1, 2; HSP-36: 1 | 5 | 111.00 | 11.37 | 2.82 | 16.65 |
| COLE | Higher | COLE-50: 1, 2; COLE-75: 1, 3, 5 | 5 | 244.00 | 34.17 | 12.05 | 36.60 |
| COLE | Lower | COLE-25: 2, 3, 4; COLE-50: 4; COLE-75: 4 | 5 | 203.20 | 11.91 | 1.47 | 30.48 |

SP achieves similar task rewards across the higher- and lower-interdependence groups—194 and 198—but differs substantially in constructive interdependence (29.10 vs. 15.40). FCP's lower-interdependence group also achieves slightly higher task reward (144.20 vs. 142.00), despite lower constructive interdependence (8.64 vs. 12.42). Similar task outcomes can therefore arise from strategies with substantially different levels of interdependence.

#### Self-Play: Higher and Lower Groups Combined

The following averages combine all higher- and lower-group checkpoints, with equal weight per checkpoint. Middle checkpoints remain included in the all-checkpoint table.

| Agent | Checkpoint IDs | Task Reward | Int<sub>cons</sub> | Int<sub>non-cons</sub> | Int<sub>cons</sub><sup>coop</sup> |
| --- | --- | --- | --- | --- | --- |
| SP | SP: 2, 5 | 196.00 | 22.25 | 7.50 | 29.40 |
| FCP | FCP-12: 1, 4, 5; FCP-24: 2, 4, 5; FCP-36: 1, 2, 4, 5 | 143.10 | 10.53 | 1.93 | 21.47 |
| HSP | HSP-12: 1, 2, 3, 5; HSP-24: 1, 2, 3; HSP-36: 1, 4, 5 | 122.00 | 13.76 | 3.27 | 18.30 |
| COLE | COLE-25: 2, 3, 4; COLE-50: 1, 2, 4; COLE-75: 1, 3, 4, 5 | 223.60 | 23.04 | 6.76 | 33.54 |

After combining the higher and lower groups, FCP still achieves higher task reward than HSP (143.10 vs. 122.00), but lower constructive interdependence (10.53 vs. 13.76). For all four algorithms, the combined-group mean remains below its passing-policy reference.

#### Individual Checkpoint Comparisons

| Configuration | Checkpoint ID | Task Reward | Int<sub>cons</sub> | Int<sub>non-cons</sub> | Int<sub>cons</sub><sup>coop</sup> |
| --- | --- | --- | --- | --- | --- |
| SP | 2 | 198.00 | 15.40 | 4.45 | 29.70 |
| SP | 5 | 194.00 | 29.10 | 10.55 | 29.10 |
| COLE-75 | 4 | 220.00 | 3.15 | 0.00 | 33.00 |
| COLE-75 | 3 | 280.00 | 37.00 | 10.80 | 42.00 |
| COLE-75 | 5 | 280.00 | 37.00 | 10.85 | 42.00 |

COLE-75 checkpoint 4 achieves task reward 220 with constructive interdependence 3.15, substantially below the passing-policy reference of 33. By comparison, checkpoints 3 and 5 each achieve task reward 280 with constructive interdependence 37. SP provides a comparison at nearly identical task rewards: checkpoint 2 achieves 198 with constructive interdependence 15.40, whereas checkpoint 5 achieves 194 with constructive interdependence 29.10. These examples illustrate why task reward alone cannot identify the interdependent strategy arising within a team.

#### Cross-Play Partner Checkpoint Sets

Cross-play partner groups use each checkpoint's mean team constructive interdependence across its cross-play appearances, ranked within its algorithm using the same grouping rule. H contains 17 higher-interdependence checkpoints, L contains 18 lower-interdependence checkpoints, and M contains 15 middle checkpoints. The additional lower-group FCP checkpoint is a boundary tie.

| Configuration | H: Higher partner IDs | L: Lower partner IDs | M: Middle partner IDs | ALL partner IDs |
| --- | --- | --- | --- | --- |
| SP | 2, 4 | 3, 5 | 1 | 1, 2, 3, 4, 5 |
| FCP-12 | 4, 5 | 1, 2, 3 | — | 1, 2, 3, 4, 5 |
| FCP-24 | 5 | 1, 4 | 2, 3 | 1, 2, 3, 4, 5 |
| FCP-36 | 1, 5 | 3 | 2, 4 | 1, 2, 3, 4, 5 |
| HSP-12 | 2, 3 | 1, 4, 5 | — | 1, 2, 3, 4, 5 |
| HSP-24 | 3, 4 | 1 | 2, 5 | 1, 2, 3, 4, 5 |
| HSP-36 | 4 | 1 | 2, 3, 5 | 1, 2, 3, 4, 5 |
| COLE-25 | 3 | 4, 5 | 1, 2 | 1, 2, 3, 4, 5 |
| COLE-50 | 1, 2, 3 | 4 | 5 | 1, 2, 3, 4, 5 |
| COLE-75 | 3 | 2, 4 | 1, 5 | 1, 2, 3, 4, 5 |

#### Cross-Play with Higher-Interdependence Partners

| Agent | Checkpoint IDs | Partner checkpoint set | Task Reward | Int<sub>cons</sub> | Int<sub>non-cons</sub> | Int<sub>cons</sub><sup>coop</sup> |
| --- | --- | --- | --- | --- | --- | --- |
| SP | SP: 1–5 | H | 137.65 | 12.88 | 3.07 | 20.65 |
| FCP | FCP-12/24/36: 1–5 each | H | 152.25 | 11.56 | 2.44 | 22.84 |
| HSP | HSP-12/24/36: 1–5 each | H | 137.84 | 12.84 | 3.25 | 20.68 |
| COLE | COLE-25/50/75: 1–5 each | H | 161.47 | 11.86 | 3.45 | 24.22 |

When paired with higher-interdependence partners, FCP achieves higher task reward than HSP (152.25 vs. 137.84), but lower constructive interdependence (11.56 vs. 12.84). COLE achieves the highest task reward of 161.47, while its constructive interdependence of 11.86 remains below the passing-policy reference of 24.22. Thus, stronger task performance does not necessarily indicate greater interdependence within this partner group.

#### Cross-Play with Lower-Interdependence Partners

| Agent | Checkpoint IDs | Partner checkpoint set | Task Reward | Int<sub>cons</sub> | Int<sub>non-cons</sub> | Int<sub>cons</sub><sup>coop</sup> |
| --- | --- | --- | --- | --- | --- | --- |
| SP | SP: 1–5 | L | 115.83 | 8.74 | 2.07 | 17.38 |
| FCP | FCP-12/24/36: 1–5 each | L | 150.83 | 10.15 | 2.09 | 22.63 |
| HSP | HSP-12/24/36: 1–5 each | L | 139.91 | 12.01 | 2.42 | 20.99 |
| COLE | COLE-25/50/75: 1–5 each | L | 148.52 | 9.38 | 2.68 | 22.28 |

With lower-interdependence partners, FCP achieves task reward 150.83, exceeding HSP's 139.91, but exhibits lower constructive interdependence (10.15 vs. 12.01). COLE achieves task reward 148.52 with constructive interdependence 9.38, compared with a passing-policy reference of 22.28. These results further illustrate how task performance can obscure differences in teaming performance.

#### Cross-Play Averaged across All Tested Partners

| Agent | Checkpoint IDs | Partner checkpoint set | Task Reward | Int<sub>cons</sub> | Int<sub>non-cons</sub> | Int<sub>cons</sub><sup>coop</sup> |
| --- | --- | --- | --- | --- | --- | --- |
| SP | SP: 1–5 | ALL | 126.80 | 10.76 | 2.54 | 19.02 |
| FCP | FCP-12/24/36: 1–5 each | ALL | 150.30 | 10.83 | 2.28 | 22.55 |
| HSP | HSP-12/24/36: 1–5 each | ALL | 137.17 | 12.43 | 2.93 | 20.58 |
| COLE | COLE-25/50/75: 1–5 each | ALL | 156.33 | 10.91 | 3.11 | 23.45 |

Averaging across all tested partners preserves this distinction. COLE and FCP achieve higher task rewards than HSP (156.33 and 150.30 vs. 137.17), while exhibiting lower constructive interdependence (10.91 and 10.83 vs. 12.43). Their constructive interdependence remains below the corresponding passing-policy references of 23.45 and 22.55. Consequently, ranking the algorithms by task reward gives a different ordering from ranking them by constructive interdependence.

Each cross-play row averages team outcomes for the focal algorithm with the specified partner set, pooling both player positions.

#### Checkpoint Paths

The checkpoint IDs in the tables refer to the released policy pool `Leoxxxxh/ZSC-Eval-policy_pool` at revision `a39b45a326c6fb9c4aee79550903a7de702c6974`. Paths are relative to its `random3/` directory:

```text
SP:       fcp/s1/sp/sp{ID}_final_actor.pt
FCP-{N}:  fcp/s2/fcp-S2-s{N}/{ID}.pt       N = 12, 24, 36
HSP-{N}:  hsp/s2/hsp-S2-s{N}/{ID}.pt       N = 12, 24, 36
COLE-{N}: cole/s2/cole-S2-s{N}/{ID}.pt     N = 25, 50, 75
ID = 1, 2, 3, 4, 5
```

The engine and actor code use ZSC-Eval revision `f940869afc42b688332a385892d8dbb57a190f95`. Released checkpoint IDs are not assumed to be independent training seeds.

### Conclusion

Our evaluations show that these agents do not always engage in interdependent behavior when paired with human partners attempting to initiate cooperation or with other learned agents. In Non-RC settings, similar task rewards can accompany substantially different levels of constructive interdependence, highlighting that task performance alone does not establish whether agents recognize and complement their partners' cooperative actions.

Evaluating agents solely through shared task reward can obscure how work is organized within the team. Similar task outcomes may arise from agents acting independently or engaging in an interdependent division of labor. Consequently, high task reward can give the impression that agents have learned to cooperate without establishing which cooperative behaviors they exhibit. This distinction is particularly relevant in settings where an interdependent strategy is desirable and constitutes the best-performing equilibrium, but independent strategies remain feasible.

Our interdependence metric makes a particular form of cooperation observable by identifying when one agent's action enables another's action and contributes to the shared goal. It provides a symbolic, higher-level characterization of the coupling between teammates' actions, allowing us to examine how agents rely on one another beyond their aggregate task performance. Measuring this coupling is useful both when interdependence is beneficial and when it introduces unnecessary coordination costs. By examining interdependence alongside task performance across different task structures and partner behaviors, we can investigate when a division of labor improves team outcomes and when working independently is preferable.


## Fixed analysis and saved trajectories

The fixed interdependence implementation is in [analysis](analysis/). Recorded trajectories and checkpoint metadata are in [trajectories](trajectories/). To analyse the saved human–AI, self-play, cross-play, and passing-reference trajectories:

```bash
python -m pip install -r analysis/requirements.txt
python analysis/analyse.py trajectories --output analysis_results.jsonl
```


## Task-reward training on elongated Counter Circuit

The `coop-training` branch includes the longer-layout SP, FCP, HSP-style, and COLE experiment setup. See [the setup and lab-server commands](experiments/counter_circuit/README.md). This is a training setup; no training results on the new layout are reported.
