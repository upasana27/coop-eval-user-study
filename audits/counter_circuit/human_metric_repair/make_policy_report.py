"""Full presentation of a completed corrected self-play/cross-play rerun."""
import argparse
import base64
import html
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from rerun_saved_policy_archive import aggregate,groups,correlation_rows,mdtable

ORDER={'sp':0,'fcp':1,'hsp':2,'cole':3}


def clean(table):
    table=table.copy()
    if 'algorithm' in table:
        table['_order']=table.algorithm.str.lower().map(ORDER)
        by=['_order']+[x for x in ['configuration','checkpoint_seed','corrected_group'] if x in table]
        table=table.sort_values(by).drop(columns='_order')
        table['algorithm']=table.algorithm.str.upper()
    for seed in ['checkpoint_seed','seed0','seed1']:
        if seed in table:table[seed]=table[seed].astype(int)
    return table.round(3)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('results',type=Path)
    args=parser.parse_args();root=args.results
    manifest=json.loads((root/'manifest.json').read_text())
    episodes=pd.read_csv(root/'all_2050_episodes.csv')
    assert len(episodes)==2050 and episodes.failed_to_noop_invariant.all() and episodes.all_predicate_pairs_verified.all()
    sp=episodes[(episodes.cohort=='selfplay')&(episodes['mode']=='sampled')].copy()
    greedy=episodes[(episodes.cohort=='selfplay')&(episodes['mode']=='greedy')].copy()
    cp=episodes[episodes.cohort=='crossplay'].copy()
    for a in [sp,greedy]:a['checkpoint_seed']=a.checkpoint_seed.astype(int)
    checkpoint=pd.read_csv(root/'all_50_checkpoint_means.csv')
    # Rebuild derived membership only; never rescore or select episodes here.
    for groupcol,value in [('previous_group','before_ci'),('corrected_group','after_ci')]:
        membership=groups(checkpoint,value)
        for frame in [checkpoint,sp]:
            frame[groupcol]=[membership[(r.configuration,r.checkpoint_seed)] for r in frame.itertuples()]
    derived={'all_50_checkpoint_means':checkpoint,
        'higher_interdependence_checkpoints':checkpoint[checkpoint.corrected_group=='higher'],
        'lower_interdependence_checkpoints':checkpoint[checkpoint.corrected_group=='lower'],
        'middle_interdependence_checkpoints':checkpoint[checkpoint.corrected_group=='middle']}
    for name,groupcol in [('corrected_high_low_group_means','corrected_group'),('previous_groups_held_fixed','previous_group')]:
        table=aggregate(sp,['algorithm',groupcol]);table['checkpoints']=table.episodes//20;derived[name]=table
    for name,frame in derived.items():clean(frame).to_csv(root/(name+'.csv'),index=False)
    cells=pd.read_csv(root/'crossplay_all_100_configuration_means.csv')
    # Partner-balanced team outcomes for each cross-play participant checkpoint.
    appearances=[]
    for seat in (0,1):
        a=cp[['task_reward','before_ci','after_ci','before_nci','after_nci','passing_policy_ci','player%d'%seat,'seed%d'%seat]].copy()
        a=a.rename(columns={'player%d'%seat:'configuration','seed%d'%seat:'checkpoint_seed'})
        a['algorithm']=a.configuration.str.split('-').str[0].str.lower()
        a.checkpoint_seed=a.checkpoint_seed.astype(int);appearances.append(a)
    app=pd.concat(appearances,ignore_index=True)
    profile=aggregate(app,['algorithm','configuration','checkpoint_seed'])
    assert len(profile)==50 and (profile.episodes==40).all()
    grouping=groups(profile,'after_ci')
    profile['corrected_group']=[grouping[(r.configuration,r.checkpoint_seed)] for r in profile.itertuples()]
    app['corrected_group']=[grouping[(r.configuration,r.checkpoint_seed)] for r in app.itertuples()]
    extra={
        'crossplay_checkpoint_profiles':profile,
        'crossplay_higher_checkpoint_profiles':profile[profile.corrected_group=='higher'],
        'crossplay_lower_checkpoint_profiles':profile[profile.corrected_group=='lower'],
        'crossplay_middle_checkpoint_profiles':profile[profile.corrected_group=='middle'],
        'crossplay_profile_groups':aggregate(app,['algorithm','corrected_group']),
        'selfplay_greedy_method_means':aggregate(greedy,['algorithm']),
        'selfplay_greedy_checkpoint_means':aggregate(greedy,['algorithm','configuration','checkpoint_seed'])}
    for name,frame in extra.items():clean(frame).to_csv(root/(name+'.csv'),index=False)
    palette={'sp':'#4477aa','fcp':'#cc8833','hsp':'#228855','cole':'#9955aa'}
    fig,axes=plt.subplots(2,2,figsize=(12,9),constrained_layout=True)
    for row,data,groupcol,title in [(0,checkpoint,'algorithm','Self-play: 50 checkpoint means'),
                                  (1,cells,'player0','Cross-play: 100 configuration means')]:
        maximum=max(200,data.task_reward.max())*1.08
        ymax=max(30,.15*maximum,data.before_ci.max(),data.after_ci.max())*1.08
        for col,version in enumerate(['before','after']):
            ax=axes[row,col]
            for label,d in data.groupby(groupcol):
                method=label.split('-')[0].lower()
                ax.scatter(d.task_reward,d[version+'_ci'],color=palette[method],alpha=.7,s=34,label=method.upper())
            x=np.array([0,maximum]);ax.plot(x,.15*x,'--',color='#777777',linewidth=1,label='3 CI per delivered soup')
            ax.scatter([200],[30],marker='*',color='black',s=140,label='Fixed passing reference',zorder=5)
            ax.set(title=title+' — '+('previous CI' if col==0 else 'corrected CI'),xlabel='Mean native task reward',ylabel='Mean constructive interdependence',xlim=(0,maximum),ylim=(0,ymax))
            ax.grid(alpha=.2)
    handles,labels=axes[0,0].get_legend_handles_labels()
    # Cross-play color identifies the first seat's method, rather than causal credit.
    fig.legend(handles,labels,ncol=3,loc='outside lower center',fontsize=9)
    fig.savefig(root/'corrected_policy_correlations.png',dpi=180);plt.close(fig)
    corr=pd.read_csv(root/'correlations_before_after.csv')
    compact=[]
    for unit in corr.unit.unique():
        r=corr[(corr.unit==unit)&(corr.metric=='ci')].set_index('version')
        compact.append({'unit':unit,'n':int(r.loc['after','n']),
            'pearson_before':r.loc['before','pearson'],'pearson_after':r.loc['after','pearson'],
            'pearson_change':r.loc['after','pearson']-r.loc['before','pearson'],
            'spearman_before':r.loc['before','spearman'],'spearman_after':r.loc['after','spearman'],
            'mean_task_reward':r.loc['after','mean_task_reward'],
            'mean_ci_before':r.loc['after','mean_before_ci'],'mean_ci_after':r.loc['after','mean_after_ci'],
            'mean_nci_before':r.loc['after','mean_before_nonconstructive'],'mean_nci_after':r.loc['after','mean_after_nonconstructive'],
            'mean_passing_ci':r.loc['after','mean_passing_policy_ci']})
    compact=pd.DataFrame(compact);compact.to_csv(root/'correlation_changes_summary.csv',index=False)
    # Variation across released checkpoint IDs is distinct from repeated
    # sampled episodes of a fixed checkpoint. Do not call these 50 independent
    # training runs: IDs can belong to shared populations or training stages.
    variance=[]
    for config,part in sp.groupby('configuration'):
        per=part.groupby('checkpoint_seed')[['task_reward','before_ci','after_ci','before_nci','after_nci','passing_policy_ci']].mean()
        row={'configuration':config,'algorithm':part.algorithm.iloc[0],
             'checkpoints':len(per),'sampled_episodes_per_checkpoint':int(part.groupby('checkpoint_seed').size().min())}
        for column in per:
            row[column+'_mean']=per[column].mean()
            row[column+'_sd_across_checkpoints']=per[column].std(ddof=1)
            row[column+'_min_checkpoint_mean']=per[column].min()
            row[column+'_max_checkpoint_mean']=per[column].max()
            row[column+'_pooled_within_checkpoint_sd']=np.sqrt(part.groupby('checkpoint_seed')[column].var(ddof=1).mean())
        variance.append(row)
    variance=pd.DataFrame(variance);variance.to_csv(root/'selfplay_checkpoint_and_episode_variability.csv',index=False)
    pair_variance=[]
    crosspairs=pd.read_csv(root/'crossplay_all_500_checkpoint_pair_means.csv')
    for (left,right),part in crosspairs.groupby(['player0','player1']):
        row={'player0':left,'player1':right,'checkpoint_pairs':len(part),'episodes_per_pair':2}
        for column in ['task_reward','before_ci','after_ci','before_nci','after_nci','passing_policy_ci']:
            row[column+'_mean']=part[column].mean();row[column+'_sd_across_pair_means']=part[column].std(ddof=1)
        pair_variance.append(row)
    pair_variance=pd.DataFrame(pair_variance)
    pair_variance.to_csv(root/'crossplay_checkpoint_pair_variability.csv',index=False)
    paper={'cole':(120,10.23,6.58),'hsp':(120,1.82,12.32),'fcp':(60,0,0)}
    comparisons=[]
    for scope,data in [('all_tested_populations',aggregate(sp,['algorithm'])),('specific_population',aggregate(sp,['algorithm','configuration']))]:
        for row in data.to_dict('records'):
            method=row['algorithm']
            if method not in paper:continue
            task,ci,nci=paper[method]
            comparisons.append({'scope':scope,**row,'paper_task_reward':task,'paper_ci':ci,'paper_nci':nci,
                'task_difference_from_paper':row['task_reward']-task,
                'corrected_ci_difference_from_paper':row['after_ci']-ci,
                'corrected_nci_difference_from_paper':row['after_nci']-nci,
                'ci_within_requested_plus_minus_2':abs(row['after_ci']-ci)<=2,
                'paper_source':'https://arxiv.org/html/2502.06976v3#S6.T2'})
    comparisons=pd.DataFrame(comparisons);comparisons.to_csv(root/'paper_table2_selfplay_comparison.csv',index=False)
    sections=[
        ('Correlation changes',compact),
        ('Self-play method averages',pd.read_csv(root/'selfplay_method_means.csv')),
        ('Self-play populations',pd.read_csv(root/'selfplay_population_means.csv')),
        ('Paper Table 2: same-layout numerical comparison, configurations not matched',comparisons),
        ('Self-play variability across five checkpoint IDs and within each checkpoint',variance),
        ('Self-play higher/lower groups, reranked by corrected CI',pd.read_csv(root/'corrected_high_low_group_means.csv')),
        ('Self-play groups held fixed from the previous report',pd.read_csv(root/'previous_groups_held_fixed.csv')),
        ('Higher-interdependence self-play checkpoints',pd.read_csv(root/'higher_interdependence_checkpoints.csv')),
        ('Lower-interdependence self-play checkpoints',pd.read_csv(root/'lower_interdependence_checkpoints.csv')),
        ('Middle-interdependence self-play checkpoints',pd.read_csv(root/'middle_interdependence_checkpoints.csv')),
        ('All 50 self-play checkpoints',checkpoint),
        ('Cross-play method-pair averages',pd.read_csv(root/'crossplay_method_pair_means.csv')),
        ('All 100 cross-play configuration pairs',cells),
        ('Cross-play variability across five checkpoint pairs per configuration cell',pair_variance),
        ('Cross-play higher/lower checkpoint profiles',extra['crossplay_profile_groups']),
        ('Higher cross-play checkpoint profiles',extra['crossplay_higher_checkpoint_profiles']),
        ('Lower cross-play checkpoint profiles',extra['crossplay_lower_checkpoint_profiles']),
        ('All 50 cross-play checkpoint profiles',profile),
        ('Greedy self-play method averages — sensitivity only',extra['selfplay_greedy_method_means']),
        ('All 50 greedy self-play checkpoints',extra['selfplay_greedy_checkpoint_means']),
        ('Actual passing-reference runs',pd.read_csv(root/'passing_reference.csv')),
        ('All 500 trained-checkpoint cross-play pairs',pd.read_csv(root/'crossplay_all_500_checkpoint_pair_means.csv'))]
    notes=[
        'All 2,050 saved policy episodes were reanalysed: 1,000 sampled self-play episodes, 50 greedy self-play checks, and 1,000 sampled cross-play episodes. No policy was retrained, resampled or rerun in the environment for inference. Task rewards and all recorded physical states are unchanged.',
        'Before = the native ID-only loop implementation used for the earlier reported self-play/cross-play correlations. After = object-specific predicate matching and state-sensitive loop tests, as confirmed by the owner. The full domain grounding is in FORMAL_SPEC.md. This is a comparison on identical episodes, not the old crash-prone detector or a changed sample.',
        'CI = constructive action-dependency pairs. NCI = looping plus non-goal-reaching pairs. These are counts of formal action pairs, not percentages or necessarily counts of unique handoffs. Additional pairs that fail the loop test can increase NCI even when gameplay is unchanged. Old and new NCI are both retained.',
        'Passing CI = three constructive onion handoffs per delivered soup = 0.15 × native task reward. It asks how many CI the same delivered soups would involve under the fixed bottom-supplier/upper-cook passing pattern. It is not a maximum CI, an efficiency score, a cooperation percentage, or a guarantee that the reference controller achieves every compared task reward in 400 steps. Its NCI cannot be inferred from task reward.',
        'Each sampled self-play checkpoint has 20 episodes; each configuration has five checkpoints. Higher and lower groups use the top/bottom ceil(n/3) within each method, retaining boundary ties. If a tie spans both cutoffs, it is placed in the middle, leaving strictly lower and higher values in their respective groups. This occurs for SP: checkpoint 2 is lower, checkpoint 5 higher, checkpoints 1/3/4 middle. Regrouped results and previous membership held fixed are separate so selection changes remain visible.',
        'Cross-play covers all 100 ordered configuration cells and 500 trained-checkpoint pairs, two episodes per pair. Within each configuration cell, all five left checkpoint IDs are paired with the next cyclic right ID. Both seats and all 50 policies are covered. This is a complete predeclared grid slice, not all 2,500 possible policy pairs.',
        'Cross-play checkpoint profiles average TEAM outcomes over the 40 balanced partner/seat appearances containing that checkpoint. They are contextual profiles, not a measurement of that checkpoint’s individual causal contribution. Each team episode appears in the profiles of both participants, so profiles are not independent samples.',
        'Every episode passes all native states/reward checks, an exhaustive predicate-pair comparison and the failed-interaction-to-NOOP invariant. The passing reference is also replayed. Correlations are descriptive Pearson/Spearman values at the stated aggregation level, with no claim of statistical significance; repeated episodes share trained policies.',
        'Paper comparison: Table 2 Counter Circuit/Non-RC reports COLE (task 120, CI 10.23, NCI 6.58), HSP (120, 1.82, 12.32), FCP (60, 0, 0). These rows are compared to every tested population and their pooled means. The original publication checkpoint/configuration selection is not established, so this is not an exact replication. SP has no paper row; MEP has no runs in this archive. Agent-agent cross-play is not the human-proxy experiment in Table 3. Task-reward discrepancies already existed before the CI correction.',
        'Five released checkpoint IDs per configuration are available in the saved experiment; their independence as training seeds is not established. Across-checkpoint SD/ranges and pooled within-checkpoint episode SD are reported separately. Cross-play cell SD is over five pair means, each based on only two episodes. More sampled episodes reduce action-sampling uncertainty but cannot add independent trained policies.',
        'Expanded evaluation plan: 100 freshly sampled episodes per self-play checkpoint (5,000 total), with 200 as an explicit alternative (10,000). A practical first cross-play expansion uses 20 fresh episodes per trained-checkpoint pair, hence 100 per configuration cell and 10,000 total. One hundred per trained pair instead means 50,000 total. These are proposed new inference runs, not results: this workspace lacks the pretrained model weights and Torch. No bootstrap or replayed trajectory is counted as a new episode.',
        'No GitHub branches, commits, pull requests or pushes were created.']
    md=['# Corrected self-play and cross-play: all tables','']
    md.extend(note+'\n' for note in notes)
    for title,data in sections:md.extend(['','## '+title,'',mdtable(clean(data))])
    (root/'all_corrected_policy_tables.md').write_text('\n'.join(md)+'\n')
    style='''body{font:16px/1.5 system-ui,sans-serif;margin:auto;max-width:1500px;padding:24px;color:#182335;background:#f8fafc}h1{font-size:30px}h2{font-size:22px}p{max-width:1050px}nav{padding:16px;background:#eaf0f7;border-radius:8px}nav a{display:inline-block;margin:4px 12px 4px 0}section{margin:28px 0;padding:18px;background:white;border:1px solid #dde4ec;border-radius:10px}.scroll{overflow:auto;max-height:700px}table{border-collapse:collapse;white-space:nowrap;width:100%;font-size:13px}th,td{padding:8px 10px;text-align:right;border-bottom:1px solid #e4e9f0}th{background:#edf2f7;position:sticky;top:0;cursor:pointer}td:first-child,th:first-child{text-align:left}tr:nth-child(even){background:#f8fafc}input{font:inherit;padding:7px 10px;margin:0 0 12px;border:1px solid #bbc7d6;border-radius:5px}img{max-width:100%;height:auto}.note{background:#eaf0f7;padding:14px;border-radius:6px}'''
    body=['<!doctype html><html><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>Corrected self-play and cross-play</title><style>'+style+'</style></head><body>',
        '<h1>Corrected self-play and cross-play</h1>', '<p class="note">2,050 identical saved episodes · corrected CI and non-constructive counts · no training or GitHub pushes</p>']
    body.extend('<p>'+html.escape(note)+'</p>' for note in notes)
    body.append('<nav>'+''.join('<a href="#s%d">%s</a>'%(i,html.escape(title)) for i,(title,_) in enumerate(sections))+'</nav>')
    encoded=base64.b64encode((root/'corrected_policy_correlations.png').read_bytes()).decode()
    body.append('<img alt="Previous and corrected CI against task reward for all checkpoints and configuration pairs" src="data:image/png;base64,'+encoded+'">')
    for i,(title,data) in enumerate(sections):
        body.extend(['<section id="s%d"><h2>%s</h2>'%(i,html.escape(title)),
            '<input type="search" aria-label="Filter table" placeholder="Filter this table" oninput="filterTable(this)">',
            '<div class="scroll">'+clean(data).to_html(index=False,border=0,float_format=lambda x:f'{x:.3f}')+'</div></section>'])
    body.append('''<script>function filterTable(input){let term=input.value.toLowerCase();input.parentNode.querySelectorAll('tbody tr').forEach(row=>row.hidden=!row.textContent.toLowerCase().includes(term));}document.querySelectorAll('th').forEach(th=>th.onclick=()=>{let table=th.closest('table'),index=Array.from(th.parentNode.children).indexOf(th),body=table.tBodies[0],ascending=th.dataset.direction!=='up';Array.from(body.rows).sort((a,b)=>{let x=a.cells[index].textContent.trim(),y=b.cells[index].textContent.trim(),nx=Number(x),ny=Number(y),v=x!==''&&y!==''&&!isNaN(nx)&&!isNaN(ny)?nx-ny:x.localeCompare(y);return ascending?v:-v;}).forEach(row=>body.appendChild(row));th.dataset.direction=ascending?'up':'down';});</script></body></html>''')
    (root/'all_corrected_policy_tables.html').write_text('\n'.join(body))
    print(json.dumps({'episodes':len(episodes),'tables':len(sections),'reference_runs':len(pd.read_csv(root/'passing_reference.csv')),
        'correlations':compact.to_dict('records')},indent=2))


if __name__=='__main__':main()
