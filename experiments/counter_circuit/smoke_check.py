"""Check that the short suite produced finite, updated policies and diagnostics."""
import argparse
import json
from pathlib import Path
from .evaluate import checkpoints


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',type=Path,default=Path('outputs/counter_circuit_smoke'))
    args=p.parse_args()
    import torch
    results=[]
    for algo in ['sp','hsp-pop','fcp','hsp','cole']:
        run=args.output/algo/'seed0'
        assert json.loads((run/'status.json').read_text())['status']=='completed',run
        assert json.loads((run/'diagnostics/status.json').read_text())['status']=='completed',run
        episode_rows=[json.loads(line) for path in (run/'episode_metrics/training').glob('*.jsonl') for line in path.read_text().splitlines()]
        assert episode_rows and any(r['complete'] for r in episode_rows),'No complete episode CI logs: '+str(run)
        for r in episode_rows:
            assert r['nonconstructive_interdependence']==r['looping_interdependence']+r['non_goal_reaching_interdependence']
            assert r['ci_used_for_optimization'] is False
        diagnostics=[json.loads(line) for line in (run/'diagnostics/episodes.jsonl').read_text().splitlines()]
        assert diagnostics and all('constructive_interdependence' in r and 'nonconstructive_interdependence' in r for r in diagnostics)
        rows=checkpoints(run,100000)
        assert rows[0]['environment_steps']==0 and rows[-1]['environment_steps']>0
        for name,path in rows[-1]['actors'].items():
            final=torch.load(run/path,map_location='cpu')
            initial=torch.load(run/rows[0]['actors'][name],map_location='cpu')
            assert all(torch.isfinite(x).all() for x in final.values())
            assert any(not torch.equal(final[k],initial[k]) for k in final),'Actor did not update: '+str(run)
        results.append({'algorithm':algo,'status':'passed','final_environment_steps':rows[-1]['environment_steps']})
    (args.output/'smoke_validation.json').write_text(json.dumps(results,indent=2))
    print(json.dumps(results,indent=2))


if __name__=='__main__':
    main()
