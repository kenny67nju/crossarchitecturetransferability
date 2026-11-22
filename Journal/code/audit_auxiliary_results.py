"""Independent result-level checks for complete supports and selection rules."""
from datetime import datetime
import hashlib
import json
from pathlib import Path
from zoneinfo import ZoneInfo
import numpy as np
import pandas as pd

J=Path(__file__).resolve().parents[1];R=J/'results/auxiliary_20261121';M=J/'results/rebuild_20261121_local'


def main():
    checks=[]
    def check(ok,label):
        if not ok:raise AssertionError(label)
        checks.append(label)
    manifest=json.loads((R/'download_manifest.json').read_text())
    for name,expected in manifest.items():
        check(hashlib.sha256((R/name).read_bytes()).hexdigest()==expected,'download '+name)
    base=pd.read_csv(M/'reconstructed_cells.csv');small=pd.read_csv(R/'small_pool_scores.csv');full=pd.read_csv(R/'full_pool_controls.csv')
    check(base.groupby('pool').size().to_dict()=={'MV':595,'VTAB':168,'EX':510},'main complete supports')
    for pool,count in [('MV',119),('VTAB',24),('EX',51)]:
        check(full[full.pool==pool].groupby('task').candidate.nunique().eq(count).all(),'control support '+pool)
    controls=pd.read_csv(R/'control_selections.csv')
    for v in controls.itertuples():
        frame=full if v.method in full.columns else small
        g=frame[(frame.pool==v.pool)&(frame.task==v.task)].sort_values('candidate')
        scores=g[v.method].to_numpy();winner=g.iloc[int(np.argmax(scores))]
        check(winner.candidate==v.candidate and abs(g.lp_acc.max()-winner.lp_acc-v.regret)<1e-12,'flat '+v.pool+' '+v.task+' '+v.method)
    mv=small[small.pool=='MV'];canon=mv.groupby('arch').candidate.min().to_dict()
    check(canon==json.loads((R/'canonical_representatives.json').read_text()),'canonical representatives')
    stages={'S4_RankMe_RankMe':('reff','reff'),'S5_SSR_RankMe':('ssr','reff'),'S6_SSR_SSR':('ssr','ssr'),
            'S7_UID_RankMe':('rankme_uid','reff'),'S8_Hridge_RankMe':('ridge_hscore','reff'),'S9_Fisher_RankMe':('legacy_fisher','reff'),'Trunc256_RankMe':('trunc256','reff')}
    selections=pd.read_csv(R/'two_stage_selections.csv')
    for v in selections.itertuples():
        if v.method not in stages:continue
        g=mv[mv.task==v.task].sort_values('candidate');s1,s2=stages[v.method]
        representatives=g[g.candidate.isin(canon.values())]
        family=g[g.arch==representatives.iloc[np.argmax(representatives[s1])].arch]
        winner=family.iloc[np.argmax(family[s2])]
        check(winner.candidate==v.candidate and abs(v.regret-(g.lp_acc.max()-winner.lp_acc))<1e-12,'pipeline '+v.method+' '+v.task)
        check(v.evaluations==35+len(family) and v.reuse==34+len(family),'cost '+v.method+' '+v.task)
    config=json.loads((R/'protocol.json').read_text())['protocol']
    for p in (R/'models').glob('*.json'):
        m=json.loads(p.read_text());cells={c['task']:c for c in m['cells']}
        align={(g['task'],g['setting'].removeprefix('reference_')):g['sa_k'] for g in m['geometry_notes'] if g['setting'].startswith('reference_')}
        for row in m['reference_rows']:
            refs=[t for t in config['reference_sets'][row['setting']] if t!=row['task']]
            check(refs==row['references'] and row['task'] not in refs,'reference exclusion '+m['candidate']+' '+row['task']+' '+row['setting'])
            sa=np.median([align[(row['task'],t)] for t in refs]);score=np.log(cells[row['task']]['reff'])-np.log(max(sa,1e-12))
            check(abs(score-row['score'])<1e-12,'reference score '+m['candidate']+' '+row['task']+' '+row['setting'])
        check(not any(g['ambiguous'] for g in m['geometry_notes']),'strict geometry '+m['candidate'])
    aliases=json.loads((R/'encoder_identity_audit.json').read_text())
    for pool in aliases:
        old=pd.read_csv(M/'complete_pool_units.csv');old=old[old.pool==pool['pool']].set_index('task')
        for t in pool['task_results']:
            check(abs(t['rankme_regret']-old.loc[t['task'],'rankme_regret'])<1e-12 and abs(t['ssr_regret']-old.loc[t['task'],'ssr_regret'])<1e-12,'alias-insensitive main selection '+pool['pool']+' '+t['task'])
    frozen=json.loads((J/'results/original_camera_ready_integrity_20261121.json').read_text())
    originals={}
    for name,entry in frozen['files'].items():
        digest=hashlib.sha256((J.parent/name).read_bytes()).hexdigest();originals[name]=dict(sha256=digest,unchanged=digest==entry['sha256']);check(digest==entry['sha256'],'original frozen '+name)
    result=dict(passed=True,checked_at=datetime.now(ZoneInfo('Asia/Shanghai')).isoformat(),n_checks=len(checks),checks=checks,original_camera_ready=originals,
                scope='Downloaded artifact integrity, complete supports, flat/two-stage selections and costs, target-disjoint reference medians, strict geometry, alias sensitivity; reference features independently audited on server.')
    (R/'result_audit.json').write_text(json.dumps(result,indent=2)+'\n');print('AUXILIARY_AUDIT_PASSED',len(checks))


if __name__=='__main__':main()
