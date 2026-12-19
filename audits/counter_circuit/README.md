# Counter Circuit and human–AI evaluation data

This directory contains the data and analysis behind the updated repository tables. `policy_results/` contains the recorded agent–agent results, before/after metric comparisons, correlations, checkpoint groups, and dependency edges. `human_results/` contains the human–AI reanalysis, comparisons with the published tables, and episode-level results. The original scripted-partner and trigger/acceptance tables are unchanged.

The policy evaluation contains 1,000 sampled self-play episodes, 50 separate greedy checks, and 1,000 sampled cross-play episodes. `checkpoints.json` identifies the 50 checkpoint files and their recorded hashes. `original_evaluation_manifests.json` preserves the evaluation configurations, including action selection and pairings. `trajectories/` contains all 2,050 recorded policy trajectories and 10 passing-controller trajectories in ZIP parts; its manifest records the original input archive and individual member hashes. These are saved-trajectory reanalyses, not newly sampled 100-episode-per-checkpoint runs.

`human_inputs.zip` contains the 190 public study trajectories, the original analysis sources and cached results, and method labels needed for reproduction. It contains no questionnaire responses. `human_method_labels.json` records the labels used for aggregation; the study interface label PBT denotes HSP. The method averages include 89 Counter Circuit and 84 unambiguously labelled Forced Coordination episodes. Two further Forced Coordination episodes with ambiguous or missing labels and 15 Cramped Room episodes remain in the episode-level data.

## Metric and passing reference

`human_metric_repair/FORMAL_SPEC.md` describes the metric. It compares object-specific effects and preconditions, requires a strictly later timestep, and compares object identity and contents/cooking state when checking loops, ignoring holder and position. Native replay filters unsuccessful interactions. Non-constructive interdependence is the sum of looping and non-goal-reaching interdependencies. The retained dependency edges make the counts inspectable.

For the specified Counter Circuit passing pattern, three onion handoffs contribute three constructive interdependencies per delivered soup worth 20 task reward. Thus the reference column is `3 * task_reward / 20`. This is a pattern-specific reference, not a universal maximum. The 10 recorded reference-controller trajectories each obtain task reward 200, CI 30, and NCI 6. Unfinished soups contribute no constructive credit; task reward alone does not determine NCI. This reference is not applied to Forced Coordination.

## Reproduce the analysis

Use Python 3.12 with NumPy, pandas, SciPy, and Matplotlib. PyTorch and policy weights are unnecessary for rescoring these saved trajectories. The five vendored native-engine files are pinned in `human_metric_repair/vendor_manifest.json` and retain the upstream license.

From this directory, restore the public inputs and run the human analysis:

```bash
python -m zipfile -e human_inputs.zip .
python publication_reproduction/reproduce_original.py
python human_metric_repair/run_formal_audit.py
python -m unittest discover -s human_metric_repair -p test_formal_metric.py -v
```

Restore inputs into a fresh checkout; the extraction command writes the bundled input paths. The audit creates `human_metric_repair/formal_results/` and refuses to overwrite an existing audit directory.

Verify and combine the policy archives, then recompute the policy tables:

```bash
python assemble_policy_archive.py --output policy_input.zip
python human_metric_repair/rerun_saved_policy_archive.py policy_input.zip --output rerun_policy_results
python human_metric_repair/make_policy_report.py rerun_policy_results
```

`sha256_manifest.json` records the distributed audit files. `policy_results/manifest.json` and `validation_summary.json` preserve the completed run's checks. Higher/lower checkpoint groups are descriptive groups selected from the same recorded games; all-partner averages include the middle group and weight the recorded pairings. The tested cross-play grid covers 100 configuration pairs and 500 checkpoint pairs, rather than all 2,500 possible checkpoint pairs. The originally released trigger/acceptance percentages have not been recomputed here.
