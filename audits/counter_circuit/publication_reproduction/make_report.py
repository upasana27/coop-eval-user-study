"""Show differences openly; never choose a cohort to fit publication values."""
import csv
import json
from pathlib import Path
import statistics

ROOT=Path(__file__).resolve().parent
BASE=ROOT.parent


def table(columns,rows):
    def fmt(x):
        return ('%.3f'%x).rstrip('0').rstrip('.') if isinstance(x,float) else str(x)
    return '| '+' | '.join(columns)+' |\n| '+' | '.join(['---']*len(columns))+' |\n'+'\n'.join('| '+' | '.join(fmt(x) for x in row)+' |' for row in rows)+'\n'


def main():
    out=ROOT/'results';comp=json.loads((out/'paper_table_comparison.json').read_text())
    original=json.loads((out/'original_episode_results.json').read_text())
    formal=[json.loads(s) for s in (BASE/'human_metric_repair/formal_results/episodes.jsonl').read_text().splitlines()]
    assert len(formal)==190 and all(r['ok'] and r['failed_to_noop_invariance'] and r['exhaustive_definition_1_pair_check'] for r in formal)
    provenance=json.loads((out/'provenance.json').read_text())
    lines=['# Human–AI publication-table reproduction and state-sensitive CI audit','',
        'Status: no GitHub branch, commit, pull request or push was made in this work. The original-source reproduction was run before evaluating the state-sensitive variants. Exact reproduction of the publication tables has NOT been established.',
        '', '## Publication reference and corpus', '',
        'Reference: https://arxiv.org/html/2502.06976v3, Table 4(a–c), dated 17 January 2026. The paper and README disagree in some cells; this report uses the paper version explicitly. It does not silently mix their values.',
        '', 'The unmodified source is from upasana27/coop-eval-user-study at b7bf48b9d8ccb6cb47e43a370c56e13513a97257. All 195 original source/raw-trajectory files were verified against their Git blob identifiers. The repository has 397 trajectory JSON copies but only 190 distinct contents. All 190 unique root trajectories are included once: Counter Circuit 89, Forced Coordination 86, Cramped Room 15.',
        '', 'The questionnaire-to-trajectory join yields 175 game entries across 14 nonempty questionnaire files. It identifies all 89 Counter Circuit methods; Forced Coordination has 84 unambiguous labels, one conflicting label and one missing label. Cramped Room has no linked method labels. The owner confirmed that the PBT interface label means HSP; the raw label is retained. Questionnaire demographics, names and phone numbers are not included in this package.',
        '', '## Original pipeline first: Table 4(a)', '',
        'The following uses the original mapper and original detector, with no metric fixes. The original detector completes 172/190 episodes and fails on 18; failures are recorded, not silently lost. Each row averages only the corresponding original-successful episodes, matching the released detector’s exclusion behavior. Task reward is read from the native recorded rewards. The exact publication inclusion list and averaging procedure are not available, so these are reproducibility comparisons, not replacement publication tables.']
    for layout,title in [('counter_circuit','Counter Circuit / Non-RC'),('forced_coordination','Forced Coordination / RC')]:
        group=[x for x in comp if x['table']=='all_runs' and x['layout']==layout]
        lines.extend(['','### '+title,'',table(['Agent','Public available','Original analysed','Paper task','Rerun task','Paper CI','Rerun CI','Paper NCI','Rerun NCI'],
            [[x['method'],x['public_available'],x['included'],x['paper_task'],x['original_task'],x['paper_ci'],x['original_ci'],x['paper_nci'],x['original_nci']] for x in group])])
    lines.extend(['','Differences in task means exist before any CI correction, so the rewrite cannot explain all discrepancies with the publication. This does not identify the cause: the original publication cohort, source revision, aggregate CSVs, participant weighting and exclusions must be established. We do not search for or select a subset that happens to reproduce target values.',
        '', '## Table 4(b): declared highest-task selector', '',
        'The paper’s exact “top-performing team” selector is not specified in the released analysis scripts. For transparency, this attempt selects all maximum-native-task episodes among the original-successful files of each method/layout. The included filenames are saved in paper_table_comparison.json/CSV. This is a declared reconstruction attempt, not a claim that it is the publication selector.'])
    for layout,title in [('counter_circuit','Counter Circuit / Non-RC'),('forced_coordination','Forced Coordination / RC')]:
        group=[x for x in comp if x['table']=='highest_task_episodes' and x['layout']==layout]
        lines.extend(['','### '+title,'',table(['Agent','Selected n','Paper task','Rerun task','Paper CI','Rerun CI','Paper NCI','Rerun NCI'],
            [[x['method'],x['included'],x['paper_task'],x['original_task'],x['paper_ci'],x['original_ci'],x['paper_nci'],x['original_nci']] for x in group])])
    rates=[]
    for layout in ['counter_circuit','forced_coordination']:
        for method in ['COLE','MEP','HSP','FCP']:
            rows=[r for r in original if r['ok'] and r['layout']==layout and r['method']==method]
            h=sum(r['human_interacts'] for r in rows);tr=sum(r['human_counter_triggers'] for r in rows)
            accepted=sum(r['accepted_human_counter_triggers'] for r in rows)
            macrotr=[100*r['human_counter_triggers']/r['human_interacts'] for r in rows if r['human_interacts']]
            macroun=[100*(r['human_counter_triggers']-r['accepted_human_counter_triggers'])/r['human_counter_triggers'] for r in rows if r['human_counter_triggers']]
            rates.append({'layout':layout,'method':method,'n':len(rows),'human_interacts':h,'human_counter_triggers':tr,
                'accepted_human_counter_trigger_labels':accepted,
                'candidate_micro_trigger_percent':100*tr/h if h else None,
                'candidate_macro_trigger_percent':statistics.mean(macrotr) if macrotr else None,
                'candidate_micro_unaccepted_percent':100*(tr-accepted)/tr if tr else None,
                'candidate_macro_unaccepted_percent':statistics.mean(macroun) if macroun else None,
                'zero_trigger_episode_count':sum(not r['human_counter_triggers'] for r in rows)})
    with (out/'candidate_trigger_aggregations.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rates[0]));writer.writeheader();writer.writerows(rates)
    lines.extend(['','## Table 4(c): what is and is not reconstructed','',
        'The original per-episode trigger/action counts and accepted-trigger action labels are retained in original_episode_results.json. Candidate macro and micro rate calculations are provided in candidate_trigger_aggregations.csv, with their denominators and zero-trigger counts. Counter triggers here are the three put-on-counter action labels enumerated by the released detect_ac_dist function. Accepted counts are restricted to those same action labels.',
        '', 'The release does not contain the aggregate analysis script or inclusion list that generated Table 4(c). Therefore neither averaging rates across episodes versus taking ratios of sums, nor treatment of zero denominators, nor the exact participant cohort is established. The CLI also optionally filters Forced Coordination action-distribution outputs to human player 0. None of these alternatives is silently chosen to claim exact reproduction.',
        '', '## State-sensitive formal-check implementation','',
        'The owner confirmed that “same state” compares object ID and contents/cooking state, ignoring holder and position. The new implementation records immutable state-specific possession history; it no longer rejects a returned transformed soup merely because its ID is unchanged. It constructs explicit pre/add/delete predicate sets from validated native interactions, uses a nonempty add-set subset test, and retains all qualifying action pairs with no intervening deletion. It does not use the prior single-last-writer shortcut.',
        '', 'The paper leaves the domain-specific mapping F to the mapping module. The owner has now confirmed the object-specific effect/precondition interpretation used in the onion example, rather than the entire operator including the giver’s hand-state effects. That object projection is the primary result. Literal whole-action matching is retained only as a sensitivity diagnostic and gives zero CI with the complete hand-state mapping.',
        '', 'FORMAL_SPEC.md documents the mapping. The detector applies Definitions 1–5 relative to that declared mapping and the two owner-confirmed choices. This is not a claim that the abstract text uniquely specifies every predicate in F, or that the publication’s original analysis cohort and aggregation have been recovered exactly.',
        '', '### Same-episode comparison across versions',''])
    table_rows=[]
    for layout in ['counter_circuit','forced_coordination']:
        for method in ['COLE','MEP','HSP','FCP']:
            g=[r for r in formal if r['layout']==layout and r['method']==method]
            table_rows.append({'layout':layout,'method':method,'n':len(g),
                'task_reward':statistics.mean(r['task_reward'] for r in g),
                'released_crash_guard_ci':statistics.mean(r['legacy']['user']['bounded_and_null']['constructive'] for r in g),
                'previous_id_only_rewrite_ci':statistics.mean(r['previous_rewrite']['constructive'] for r in g),
                'state_sensitive_object_projection_ci':statistics.mean(r['formal_object_projection']['constructive'] for r in g),
                'state_sensitive_object_projection_nci':statistics.mean(r['formal_object_projection']['nonconstructive'] for r in g),
                'literal_whole_action_ci':statistics.mean(r['formal_full_action']['constructive'] for r in g)})
    with (out/'same_episode_ci_versions.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(table_rows[0]));writer.writeheader();writer.writerows(table_rows)
    lines.append(table(['Layout','Agent','n','Task','Released + guards CI','Earlier rewrite CI','State-sensitive object CI'],
        [[r['layout'],r['method'],r['n'],r['task_reward'],r['released_crash_guard_ci'],r['previous_id_only_rewrite_ci'],r['state_sensitive_object_projection_ci']] for r in table_rows]))
    lines.extend(['','## Validation and limits','',
        '- All 190 native replays pass with recorded states and rewards verified. Every predicted dependency’s add-set is checked against the receiver preconditions.',
        '- A separate exhaustive action-pair implementation agrees with every dependency pair in all 190 episodes, for both object-projected and full-action interpretations.',
        '- Replacing every failed interaction with a NOOP preserves each complete physical state-sequence hash and the state-sensitive dependency edges/counts.',
        '- Twelve semantic/native regression tests pass: complete subset matching; empty-effect rejection; changed-state return allowed; same-state return rejected; receiver prior-state rules; strict temporal inequalities; goal attribution; the reported repeated full-pot attempts; final-step undelivered onions; a real unchanged-object return cycle; and same-step exclusion under the paper’s later-timestep rule.',
        '- Excluding the reconstructed last transition changes no constructive count in any episode. No episodes are excluded from the native/formal rerun.',
        '- No new policy training or learned-agent evaluation is part of this work. The original user-study participants, paper cohort, model weights and original training graph are not recovered by this audit.',
        '', 'Physical replay correctness does not alone prove a unique intended symbolic abstraction. This report makes that abstraction and every comparison cohort explicit. The earlier claims that the rewrite was already formally equivalent, or that these numbers alone settled the paper’s claims, were premature.',
        '', '## Remaining information needed for exact reproduction','',
        '1. The published per-table filename inclusion list, original aggregate CSVs, or confirmed participant/episode weighting and exclusion rules.',
        '2. The original predicate/aggregation configuration, if an exact numerical rather than tolerance-based reproduction is required. Object-specific effect matching and state-sensitive loop checks are now owner-confirmed.',
        '3. For Table 4(c), the aggregation/denominator rule and whether human-player filtering was applied.',
        '', 'All source revisions, per-file checksums, failure rows, declared selectors, and filenames used in every reconstructed row are included in the package.'])
    from reproduce_original import PUBLISHED_ALL,PUBLISHED_BEST
    comparisons=[]
    for label,targets in [('all_runs',PUBLISHED_ALL),('highest_task_episodes',PUBLISHED_BEST)]:
        for layout,k in [('counter_circuit',0),('forced_coordination',1)]:
            for method in targets:
                selected=[r for r in formal if r['layout']==layout and r['method']==method]
                if label=='highest_task_episodes':
                    best=max(r['task_reward'] for r in selected)
                    selected=[r for r in selected if r['task_reward']==best]
                task=statistics.mean(r['task_reward'] for r in selected)
                ci=statistics.mean(r['formal_object_projection']['constructive'] for r in selected)
                nci=statistics.mean(r['formal_object_projection']['nonconstructive'] for r in selected)
                target=targets[method]
                comparisons.append({'table':label,'layout':layout,'method':method,'episodes':len(selected),
                    'paper_task':target[k],'rerun_task':task,'task_difference':task-target[k],
                    'task_within_2':abs(task-target[k])<=2,
                    'paper_ci':target[2+k],'rerun_ci':ci,'ci_difference':ci-target[2+k],
                    'ci_within_2':abs(ci-target[2+k])<=2,
                    'paper_nci':target[4+k],'rerun_nci':nci,
                    'nci_difference':nci-target[4+k],'nci_within_2':abs(nci-target[4+k])<=2,
                    'selected_files':[r['file'] for r in selected]})
    with (out/'definition_aligned_human_ai_tables.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(comparisons[0]));writer.writeheader();writer.writerows(comparisons)
    (out/'definition_aligned_human_ai_tables.json').write_text(json.dumps(comparisons,indent=2))
    lines.extend(['','## Owner-specified ±2 CI tolerance','',
        'The owner specified ±2 as acceptable. We apply that tolerance explicitly to CI and report task differences separately; a CI tolerance does not make task differences disappear. No selection or parameter was changed to bring a cell inside the tolerance.',
        '', 'All eight original-pipeline average CI cells are within ±2 of Table 4(a). With the state-sensitive object-specific implementation, six of eight average CI cells are within ±2. Counter Circuit COLE and HSP exceed that CI tolerance. For the declared best-episode selector, five of eight corrected CI cells are within ±2; Counter Circuit COLE, MEP and HSP exceed it. These larger changes are not described as “close enough.”'])
    for name in ['all_runs','highest_task_episodes']:
        selected=[r for r in comparisons if r['table']==name]
        lines.extend(['','### '+name,'',table(['Layout','Agent','n','Paper task','Rerun task','Paper CI','State-sensitive CI','CI difference','Within ±2 CI'],
            [[r['layout'],r['method'],r['episodes'],r['paper_task'],r['rerun_task'],r['paper_ci'],r['rerun_ci'],r['ci_difference'],r['ci_within_2']] for r in selected])])
    (ROOT/'human_ai_table_reproduction.md').write_text('\n'.join(lines)+'\n')
    print('Wrote original-source comparisons and conditional state-sensitive results')


if __name__=='__main__':main()
